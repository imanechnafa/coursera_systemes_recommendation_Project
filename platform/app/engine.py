"""Couche Modèle : charge le moteur hybride sérialisé (export du notebook 09) et sert les recommandations.

Hybridation servie (bras B) :
  * Switching    : aucun signal -> popularité ; thèmes d'onboarding seulement -> tour utilisateur sans identifiant
                   alimentée par les cours des thèmes choisis (pseudo-historique) ; historique -> cas général ;
  * Feature Comb.: tour utilisateur = MLP(moyenne des descripteurs des cours appréciés) en NumPy ;
  * Cascade      : index ANN (FAISS HNSW) -> candidats ∪ candidats Item-CF -> score pondéré -> MMR ;
  * Weighted     : alpha * z(Two-Tower + biais appris en ligne) + (1 - alpha) * z(Item-CF).
Bras A (baseline) : Item-CF sur l'historique ; sans historique -> popularité dans les thèmes choisis.
"""
import json, os, threading
import numpy as np
import pandas as pd

try:
    import faiss
except ImportError:  # la plateforme fonctionne aussi sans FAISS (recherche exacte NumPy)
    faiss = None


def user_signal(events):
    """Transforme les événements bruts en poids implicites par cours (Transform de l'ETL, réutilisé en ligne).
    Le « piège du clic » (chap. 1) est neutralisé : un clic seul pèse très peu, le temps de consultation,
    la note et la complétion pèsent davantage, et des clics répétés sans note ni complétion ne s'additionnent pas."""
    w, excl, clicks = {}, set(), {}
    for e in events:
        i, t, v = int(e["course_idx"]), e["type"], e["value"]
        if t == "rating":
            w[i] = w.get(i, 0) + (float(v) - 3) / 2; excl.add(i)
        elif t == "complete":
            w[i] = w.get(i, 0) + 1.0; excl.add(i)
        elif t == "dwell" and v is not None and float(v) >= 30:
            w[i] = w.get(i, 0) + 0.5
        elif t == "click":
            clicks[i] = clicks.get(i, 0) + 1; excl.add(i)
        elif t == "not_interested":
            w[i] = w.get(i, 0) - 1.0; excl.add(i)
    for i, c in clicks.items():
        w[i] = w.get(i, 0) + 0.1  # au plus +0.1, quel que soit le nombre de clics
    return w, excl


class Engine:
    def __init__(self, art_dir):
        self.dir = art_dir
        self.lock = threading.RLock()
        cfg = json.load(open(os.path.join(art_dir, "config.json")))
        self.cfg = cfg
        self.items = pd.read_csv(os.path.join(art_dir, "items.csv"))
        self.items["themes"] = self.items["themes"].fillna("Autres")
        self.n = len(self.items)
        self.course2idx = {c: i for i, c in enumerate(self.items["course_id"])}
        self.F = np.load(os.path.join(art_dir, "item_features.npy")).astype(np.float32)
        self.V = np.load(os.path.join(art_dir, "item_vectors.npy")).astype(np.float32)
        self.sim = np.load(os.path.join(art_dir, "content_sim.npy")).astype(np.float32)
        self.cooc_off = np.load(os.path.join(art_dir, "cooc.npy")).astype(np.float32)
        self.counts_off = np.load(os.path.join(art_dir, "item_counts.npy")).astype(np.float32)
        t = np.load(os.path.join(art_dir, "user_tower.npz"))
        self.tower = {k: t[k] for k in t.files}
        self.train_stats = json.load(open(os.path.join(art_dir, "train_stats.json")))
        self.offline = json.load(open(os.path.join(art_dir, "offline_metrics.json")))
        self.eval_sample = json.load(open(os.path.join(art_dir, "eval_sample.json")))
        self.theme_items = {}
        for i, ts in enumerate(self.items["themes"]):
            for th in ts.split("|"):
                self.theme_items.setdefault(th, []).append(i)
        self.base_version = cfg["model_version"]
        self.etl_version = 0
        self.live_bias = np.zeros(self.n, np.float32)
        self.cooc_live = np.zeros((self.n, self.n), np.float32)
        self.counts_live = np.zeros(self.n, np.float32)
        self.index = None
        if faiss is not None:
            self.index = faiss.IndexHNSWFlat(self.V.shape[1], 32, faiss.METRIC_INNER_PRODUCT)
            self.index.hnsw.efConstruction = 80; self.index.add(self.V); self.index.hnsw.efSearch = 64
        self._load_live_state()
        self._refresh_cf()

    # ---- état appris en ligne (mis à jour par l'ETL) ------------------------
    @property
    def model_version(self):
        return f"{self.base_version}+etl{self.etl_version}"

    def _live_path(self):
        return os.path.join(self.dir, "live_state.npz")

    def _load_live_state(self):
        p = self._live_path()
        if os.path.exists(p):
            s = np.load(p)
            if s["live_bias"].shape[0] == self.n:
                self.live_bias, self.cooc_live, self.counts_live = s["live_bias"], s["cooc_live"], s["counts_live"]
                self.etl_version = int(s["etl_version"])

    def save_live_state(self):
        np.savez(self._live_path(), live_bias=self.live_bias, cooc_live=self.cooc_live,
                 counts_live=self.counts_live, etl_version=self.etl_version)

    def update_live(self, live_bias, cooc_live, counts_live):
        with self.lock:
            self.live_bias, self.cooc_live, self.counts_live = live_bias, cooc_live, counts_live
            self.etl_version += 1
            self._refresh_cf(); self.save_live_state()

    def _refresh_cf(self, live_weight=5.0):
        """Item-CF = cosinus sur les co-occurrences (Coursera + interactions TN/TA, ces dernières surpondérées)."""
        co = self.cooc_off + live_weight * self.cooc_live
        cnt = self.counts_off + live_weight * self.counts_live
        nrm = np.sqrt(np.maximum(cnt, 1e-9))
        s = co / nrm[:, None] / nrm[None, :]
        np.fill_diagonal(s, 0)
        self.itemcf = s.astype(np.float32)
        self.popularity = cnt

    # ---- tour utilisateur NumPy ---------------------------------------------
    def user_vector(self, hist_idx, hist_w, n_hist):
        hm = (self.F[hist_idx] * hist_w[:, None]).sum(0) / max(hist_w.sum(), 1e-9)
        x = np.concatenate([hm, [np.log1p(n_hist)]]).astype(np.float32)
        tw = self.tower
        h = np.maximum(x @ tw["W1"] + tw["b1"], 0) @ tw["W2"] + tw["b2"]
        return (h / (np.linalg.norm(h) + 1e-12)).astype(np.float32)

    @staticmethod
    def _z(a):
        return (a - a.mean()) / (a.std() + 1e-9)

    def _mmr(self, cand, rel, k, lam):
        rel = np.asarray(rel, float); lo, hi = rel.min(), rel.max()
        rel = (rel - lo) / (hi - lo) if hi > lo else np.ones_like(rel)
        chosen, maxsim, avail = [], np.full(len(cand), -np.inf), np.ones(len(cand), bool)
        for _ in range(min(k, len(cand))):
            val = np.where(avail, lam * rel - (1 - lam) * np.where(np.isfinite(maxsim), maxsim, 0), -np.inf)
            j = int(val.argmax()); chosen.append(int(cand[j])); avail[j] = False
            maxsim = np.maximum(maxsim, self.sim[cand, cand[j]])
        return chosen

    # ---- recommandation -----------------------------------------------------
    def recommend(self, user, events, k=10, lam=0.7, arm="B"):
        with self.lock:
            w, excl = user_signal(events)
            pos = {i: v for i, v in w.items() if v > 0}
            themes = [t for t in user.get("themes", []) if t in self.theme_items]
            mask = np.zeros(self.n, bool)
            if excl: mask[list(excl)] = True
            if arm == "A":
                return self._baseline(pos, themes, mask, k)
            return self._hybrid(pos, themes, mask, k, lam)

    def _baseline(self, pos, themes, mask, k):
        if pos:
            idx = np.array(list(pos)); wts = np.array(list(pos.values()), np.float32)
            s = (self.itemcf[idx] * wts[:, None]).sum(0); strategy = "Item-CF"
        else:
            s = np.log1p(self.popularity).copy(); strategy = "Popularité"
            if themes:
                th = np.zeros(self.n, bool); [th.__setitem__(self.theme_items[t], True) for t in themes]
                s = s + 100 * th; strategy = "Popularité dans vos thèmes"
        s = np.where(mask, -np.inf, s)
        top = np.argsort(-s)[:k]
        return [self._item(i, float(s[i]), self._explain_baseline(i, pos, themes, strategy)) for i in top], strategy

    def _hybrid(self, pos, themes, mask, k, lam):
        c = self.cfg; alpha, n_cand = c["alpha"], c["n_cand"]
        if pos:
            idx = np.array(list(pos)); wts = np.array(list(pos.values()), np.float32)
            u = self.user_vector(idx, wts, len(idx)); strategy = "Hybride (historique)"
            cf = (self.itemcf[idx] * wts[:, None]).sum(0)
        elif themes:  # Switching : cold-start utilisateur -> pseudo-historique issu de l'onboarding
            idx = np.unique(np.concatenate([np.array(self.theme_items[t])[np.argsort(-self.popularity[self.theme_items[t]])[:20]]
                                            for t in themes]))
            u = self.user_vector(idx, np.ones(len(idx), np.float32), 1); strategy = "Hybride (thèmes d'onboarding)"
            cf = np.zeros(self.n, np.float32); alpha = 1.0
        else:
            s = np.where(mask, -np.inf, np.log1p(self.popularity)); top = np.argsort(-s)[:k]
            return [self._item(i, float(s[i]), ["Très suivi par les apprenants (aucun profil encore)"]) for i in top], "Popularité (aucun signal)"
        tt = self.V @ u / self.tower["tau"] + self.live_bias
        if self.index is not None:  # génération de candidats par ANN (FAISS HNSW)
            _, ann = self.index.search(u[None], min(self.n, n_cand + int(mask.sum())))
            c_tt = ann[0][ann[0] >= 0]
        else:
            c_tt = np.argsort(-tt)[: n_cand + int(mask.sum())]
        c_cf = np.argsort(-cf)[:n_cand] if alpha < 1 else np.array([], int)
        cand = np.unique(np.concatenate([c_tt, c_cf])).astype(int)
        cand = cand[~mask[cand]]
        if len(cand) == 0:
            return [], strategy
        score = alpha * self._z(tt[cand]) + (1 - alpha) * self._z(cf[cand])
        chosen = self._mmr(cand, score, k, lam) if lam < 1 else list(cand[np.argsort(-score)[:k]])
        pure = set(cand[np.argsort(-score)[:k]].tolist())
        smap = dict(zip(cand.tolist(), score.tolist()))
        return [self._item(i, smap[i], self._explain(i, pos, themes, i not in pure)) for i in chosen], strategy

    # ---- explications (XAI) -------------------------------------------------
    def _explain(self, i, pos, themes, diversified):
        out = []
        if pos:
            h = np.array([j for j in pos if pos[j] > 0])
            if len(h):
                j = int(h[np.argmax(self.itemcf[i, h] + 0.5 * self.sim[i, h])])
                out.append(f"Proche de « {self.items.at[j, 'name']} » que vous avez apprécié")
        ts = [t for t in self.items.at[i, "themes"].split("|") if t in themes]
        if ts:
            out.append("Correspond à votre intérêt : " + ", ".join(ts))
        if self.items.at[i, "train_mean_rating"] >= 4.7 and self.popularity[i] > np.percentile(self.popularity, 75):
            out.append(f"Très bien noté par les apprenants ({self.items.at[i, 'train_mean_rating']:.1f}/5)")
        if diversified:
            out.append("Ajouté pour diversifier votre liste (MMR)")
        return out or ["Profil d'apprentissage proche du vôtre (Two-Tower)"]

    def _explain_baseline(self, i, pos, themes, strategy):
        if strategy == "Item-CF" and pos:
            h = np.array(list(pos)); j = int(h[np.argmax(self.itemcf[i, h])])
            return [f"Souvent suivi avec « {self.items.at[j, 'name']} »"]
        return [strategy]

    def _item(self, i, score, why):
        r = self.items.iloc[i]
        return {"course_idx": int(i), "course_id": r["course_id"], "name": r["name"], "institution": r["institution"],
                "url": r["course_url"], "language": r["language"], "themes": r["themes"].split("|"),
                "score": round(float(score), 4), "why": why}

    # ---- courbe lambda en direct (échantillon offline) ----------------------
    def lambda_curve(self, lams=(1.0, 0.9, 0.7, 0.5, 0.3), k=10):
        res = {l: {"ndcg": [], "ild": []} for l in lams}
        iu = np.triu_indices(k, 1)
        for s in self.eval_sample[:300]:
            h = np.array(s["history"]); t = s["target"]
            if len(h) == 0:
                continue
            mask = np.zeros(self.n, bool); mask[h] = True
            for l in lams:
                recs, _ = self._hybrid({int(j): 1.0 for j in h}, [], mask, k, l)
                ids = [r["course_idx"] for r in recs]
                rank = ids.index(t) + 1 if t in ids else 0
                res[l]["ndcg"].append(1 / np.log2(rank + 1) if rank else 0.0)
                if len(ids) == k:
                    a = np.array(ids); res[l]["ild"].append(1 - self.sim[a[iu[0]], a[iu[1]]].mean())
        return [{"lambda": l, "nDCG@10": float(np.mean(v["ndcg"])), "ILD@10": float(np.mean(v["ild"]))} for l, v in res.items()]
