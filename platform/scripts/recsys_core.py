"""recsys_core — coeur du système de recommandation hybride (Piste 2).

Module unique partagé par :
  * le notebook 09 (les régions ci-dessous y sont recopiées cellule par cellule) ;
  * le script de ré-entraînement complet de la plateforme (platform/scripts/retrain_full.py).

Chaque bloc "# region NOM" / "# endregion" correspond à une cellule du notebook.
"""
# region IMPORTS
import os, re, glob, json, time, math, warnings
import numpy as np
import pandas as pd
from scipy import sparse, stats
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
warnings.filterwarnings("ignore")
# endregion


# region DATA
def find_csvs(data_dir):
    """Trouve les deux CSV du dataset Kaggle (avis et cours) dans data_dir."""
    csvs = glob.glob(os.path.join(data_dir, "**", "*.csv"), recursive=True)
    rev = [p for p in csvs if os.path.basename(p).lower().endswith("reviews.csv")]
    cou = [p for p in csvs if os.path.basename(p).lower().endswith("courses.csv")]
    if not rev or not cou:
        raise FileNotFoundError(f"CSV introuvables dans {data_dir} : {csvs}")
    return rev[0], cou[0]


def load_coursera(data_dir):
    """Charge et nettoie le dataset, avec les mêmes règles que les notebooks 02 et 03.

    Retourne (interactions, catalog) :
      interactions : une ligne par couple (user_id, course_id), l'avis le plus récent,
                     avec rating, review_date et review_text ;
      catalog      : un cours par course_id (name, institution, course_url).
    """
    rp, cp = find_csvs(data_dir)
    reviews = pd.read_csv(rp, low_memory=False)
    courses = pd.read_csv(cp, low_memory=False)
    reviews.columns = reviews.columns.str.strip().str.lower()
    courses.columns = courses.columns.str.strip().str.lower()
    n_raw = len(reviews)
    reviews = reviews.drop_duplicates().copy()
    n_dedup = len(reviews)
    reviews["user_id"] = reviews["reviewers"].astype("string").str.strip()
    reviews["course_id"] = reviews["course_id"].astype("string").str.strip()
    reviews["rating"] = pd.to_numeric(reviews["rating"], errors="coerce")
    reviews["review_date"] = pd.to_datetime(reviews["date_reviews"], errors="coerce", format="mixed")
    reviews["review_text"] = reviews["reviews"].fillna("").astype(str)
    reviews = reviews.dropna(subset=["user_id", "course_id", "rating", "review_date"])
    reviews = reviews[reviews["rating"].between(1, 5) & reviews["user_id"].ne("") & reviews["course_id"].ne("")]
    reviews["user_id"] = reviews["user_id"].astype(str)
    reviews["course_id"] = reviews["course_id"].astype(str)

    courses = courses.drop_duplicates(subset=["course_id"]).copy()
    courses["course_id"] = courses["course_id"].astype(str).str.strip()
    for c in ["name", "institution", "course_url"]:
        courses[c] = courses.get(c, "").fillna("").astype(str) if c in courses else ""
    catalog = courses.sort_values("course_id").reset_index(drop=True)[["course_id", "name", "institution", "course_url"]]

    inter = (reviews.sort_values("review_date")
             .drop_duplicates(["user_id", "course_id"], keep="last"))
    inter = inter[inter["course_id"].isin(set(catalog["course_id"]))]
    inter = inter[["user_id", "course_id", "rating", "review_date", "review_text"]].reset_index(drop=True)
    stats_ = {"avis_bruts": int(n_raw), "doublons_exacts_supprimes": int(n_raw - n_dedup),
              "interactions_uniques": int(len(inter)), "utilisateurs": int(inter.user_id.nunique()),
              "cours_catalogue": int(len(catalog)), "cours_avec_avis": int(inter.course_id.nunique()),
              "sparsite": float(1 - len(inter) / (inter.user_id.nunique() * len(catalog)))}
    return inter, catalog, stats_
# endregion


# region SPLITS
def split_leave_last(inter, min_rating=4):
    """Protocole des notebooks 02-05 (conservé pour la continuité) :
    pour chaque utilisateur avec >= 2 cours, son dernier avis va au test s'il est noté >= 4.
    Limite : le train d'un utilisateur peut contenir des avis postérieurs au test d'un autre."""
    inter = inter.sort_values(["user_id", "review_date"])
    counts = inter.groupby("user_id")["course_id"].transform("count")
    eligible = inter[counts >= 2]
    test_all = eligible.groupby("user_id", sort=False).tail(1)
    train = eligible.drop(test_all.index)
    test = test_all[test_all["rating"] >= min_rating]
    train = train[train["user_id"].isin(set(test["user_id"]))].copy()
    truth = dict(zip(test["user_id"], test["course_id"]))
    return {"name": "leave_last", "train": train, "truth": truth, "cutoff": None}


def split_global_cutoff(inter, quantile=0.9, min_rating=4):
    """Split temporel STRICT (exigence de l'énoncé) : une date de coupure T commune à tous.
    * train = toutes les interactions datées < T (tous les utilisateurs) ;
    * test  = pour chaque utilisateur ayant un historique avant T, son PREMIER cours
              noté >= 4 après T et absent de son historique.
    Aucune information postérieure à T n'est utilisée pour apprendre ou pour construire
    les features (popularité, textes d'avis, co-occurrences)."""
    T = inter["review_date"].quantile(quantile)
    train = inter[inter["review_date"] < T].copy()
    after = inter[(inter["review_date"] >= T) & (inter["rating"] >= min_rating)]
    after = after[after["user_id"].isin(set(train["user_id"]))]
    seen_pairs = set(zip(train["user_id"], train["course_id"]))
    after = after[[(u, c) not in seen_pairs for u, c in zip(after["user_id"], after["course_id"])]]
    first = after.sort_values(["review_date", "course_id"]).drop_duplicates("user_id", keep="first")
    truth = dict(zip(first["user_id"], first["course_id"]))
    return {"name": "global_cutoff", "train": train, "truth": truth, "cutoff": str(T.date())}


def encode_split(split, catalog):
    """Encode utilisateurs / cours en indices et construit les structures communes à tous les modèles."""
    train = split["train"]
    items = catalog["course_id"].tolist()
    item2idx = {c: i for i, c in enumerate(items)}
    users = sorted(train["user_id"].unique())
    user2idx = {u: i for i, u in enumerate(users)}
    tr = train.assign(u=train["user_id"].map(user2idx), i=train["course_id"].map(item2idx))
    R = sparse.csr_matrix((tr["rating"].astype(np.float32), (tr["u"], tr["i"])), shape=(len(users), len(items)))
    B = R.copy(); B.data[:] = 1.0
    test_users = sorted(u for u, c in split["truth"].items() if u in user2idx and c in item2idx)
    test_uidx = np.array([user2idx[u] for u in test_users], dtype=np.int64)
    target = np.array([item2idx[split["truth"][u]] for u in test_users], dtype=np.int64)
    assert all(B[ui, t] == 0 for ui, t in zip(test_uidx[:2000], target[:2000])), "fuite : cible déjà vue en train"
    return dict(split, items=items, item2idx=item2idx, users=users, user2idx=user2idx,
                tr=tr, R=R, B=B, test_users=test_users, test_uidx=test_uidx, target=target)
# endregion


# region FEATURES
THEMES = {
    "Data science & IA": ["data", "machine learning", "deep learning", "neural", "ai ", "ai-", "artificial intelligence",
                           "statistic", "analytics", "sql", "tensorflow", "regression", "big data", "nlp", "datos"],
    "Programmation & informatique": ["python", "java", "programming", "web", "javascript", "html", "algorithm", "software",
                                     "computer", "cloud", "linux", "c++", "android", "security", "cyber", "network", "it support",
                                     "technical support", "programación", "git"],
    "Business & management": ["business", "marketing", "finance", "financial", "management", "leadership", "accounting",
                              "entrepreneur", "strategy", "negotiation", "project", "excel", "economics", "investment", "negocios"],
    "Santé & bien-être": ["health", "nutrition", "psychology", "medicine", "medical", "well-being", "epidemiology", "mind",
                          "anatomy", "covid", "food", "salud", "clinical", "brain", "mental"],
    "Langues & communication": ["english", "writing", "grammar", "chinese", "spanish", "communication", "speak", "language",
                                "french", "korean", "inglés", "public speaking"],
    "Sciences & mathématiques": ["physics", "chemistry", "biology", "astronomy", "climate", "mathematics", "math", "calculus",
                                 "genetics", "science", "quantum", "algebra", "ecology"],
    "Sciences humaines & arts": ["history", "philosophy", "music", "art", "literature", "law", "guitar", "photography",
                                 "design", "religion", "indigenous", "culture", "film", "game"],
    "Éducation & apprentissage": ["teaching", "learning", "education", "instructional", "classroom", "pedagog", "teacher",
                                  "learn", "aprender", "enseñanza"],
}
THEME_NAMES = list(THEMES)

_LANG_RULES = [
    ("ru", re.compile(r"[\u0400-\u04FF]")), ("zh", re.compile(r"[\u4e00-\u9fff]")),
    ("ar", re.compile(r"[\u0600-\u06FF]")),
]
_LANG_WORDS = {
    "es": {"de", "la", "el", "para", "y", "en", "los", "las", "introducción", "del", "con", "una", "cómo"},
    "fr": {"et", "le", "les", "des", "pour", "du", "à", "une", "introduction à", "l'", "au"},
    "pt": {"e", "para", "do", "da", "dos", "com", "uma", "introdução", "ção"},
}


def detect_language(text):
    """Détection de langue volontairement simple (titres courts) : script puis mots-outils."""
    for lang, rx in _LANG_RULES:
        if rx.search(text):
            return lang
    toks = set(re.findall(r"[a-zà-öø-ÿ']+", text.lower()))
    scores = {l: len(toks & w) for l, w in _LANG_WORDS.items()}
    if re.search(r"ción|ñ", text.lower()): scores["es"] += 2
    if re.search(r"ção|ões", text.lower()): scores["pt"] += 2
    if re.search(r"\bà\b|é|è|ê", text.lower()) and scores["es"] == 0: scores["fr"] += 1
    best = max(scores, key=scores.get)
    return best if scores[best] >= 1 else "en"


def course_themes(name):
    n = " " + name.lower() + " "
    return [t for t, kws in THEMES.items() if any(k in n for k in kws)] or ["Autres"]


def build_item_features(catalog, train, n_meta=32, n_rev=32, max_reviews_per_course=300, seed=42):
    """Construit les descripteurs pédagogiques des cours UNIQUEMENT à partir du train.

    Blocs (Feature Combination, Piste 2) :
      1. TF-IDF(nom + institution) réduit par SVD        -> contenu du cours
      2. TF-IDF(textes des avis du train) réduit par SVD -> ce que les apprenants en disent
      3. popularité log et note moyenne du train          -> signal collaboratif agrégé
      4. thèmes (multi-hot) et langue (one-hot)           -> métadonnées pédagogiques
    Retourne F (n_items x d) standardisé, la similarité de contenu (pour MMR / ILD) et une table de métadonnées.
    """
    items = catalog["course_id"].tolist()
    meta_txt = (catalog["name"] + " " + catalog["institution"]).tolist()
    Xm = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1).fit_transform(meta_txt)
    k1 = max(2, min(n_meta, Xm.shape[1] - 1, len(items) - 1))
    meta_svd = TruncatedSVD(k1, random_state=seed).fit_transform(Xm)

    rng = np.random.default_rng(seed)
    grp = train.groupby("course_id")["review_text"].apply(list).to_dict()
    rev_txt = []
    for c in items:
        txts = grp.get(c, [])
        if len(txts) > max_reviews_per_course:
            txts = list(rng.choice(txts, max_reviews_per_course, replace=False))
        rev_txt.append(" ".join(map(str, txts)))
    if any(rev_txt):
        Xr = TfidfVectorizer(stop_words="english", max_features=20000, sublinear_tf=True, min_df=2).fit_transform(rev_txt)
        k2 = max(2, min(n_rev, Xr.shape[1] - 1, len(items) - 1))
        rev_svd = TruncatedSVD(k2, random_state=seed).fit_transform(Xr)
    else:
        rev_svd = np.zeros((len(items), 2))

    cnt = train.groupby("course_id").size().reindex(items, fill_value=0).to_numpy(float)
    mean_r = train.groupby("course_id")["rating"].mean().reindex(items).fillna(train["rating"].mean()).to_numpy(float)
    langs = [detect_language(n) for n in catalog["name"]]
    lang_codes = ["en", "es", "fr", "pt", "ru", "zh", "ar"]
    L = np.array([[l == c for c in lang_codes] for l in langs], dtype=float)
    th = [course_themes(n) for n in catalog["name"]]
    Th = np.array([[t in ts for t in THEME_NAMES] for ts in th], dtype=float)

    def z(a):
        a = np.asarray(a, float)
        return (a - a.mean(0)) / (a.std(0) + 1e-8)

    F = np.hstack([z(meta_svd), z(rev_svd), z(np.log1p(cnt))[:, None], z(mean_r)[:, None], Th, L]).astype(np.float32)
    C = np.hstack([meta_svd / (np.linalg.norm(meta_svd, axis=1, keepdims=True) + 1e-9),
                   rev_svd / (np.linalg.norm(rev_svd, axis=1, keepdims=True) + 1e-9), 0.7 * Th])
    C = C / (np.linalg.norm(C, axis=1, keepdims=True) + 1e-9)
    content_sim = np.clip(C @ C.T, -1, 1).astype(np.float32)
    meta = catalog.assign(language=langs, themes=["|".join(t) for t in th], train_count=cnt.astype(int),
                          train_mean_rating=mean_r.round(3))
    return F, content_sim, meta, Xm
# endregion


# region BASELINES
def topk_from_scores(scores, B_rows, k=10):
    """Top-K en excluant les cours déjà vus (B_rows : lignes binaires du train)."""
    s = np.array(scores, dtype=np.float32, copy=True)
    s[B_rows.nonzero()] = -np.inf
    idx = np.argpartition(-s, k, axis=1)[:, :k]
    order = np.take_along_axis(s, idx, 1).argsort(1)[:, ::-1]
    return np.take_along_axis(idx, order, 1)


def run_baselines(E, Xmeta, k=10, batch=4096, seed=42):
    """Popularity, Item-Based CF, SVD, TF-IDF — même protocole de classement pour tous :
    tout le catalogue est classé, puis les cours vus en train sont exclus."""
    R, B, tr, U = E["R"], E["B"], E["tr"], E["test_uidx"]
    n_items = R.shape[1]
    pop = np.asarray(B.sum(0)).ravel()
    Bt = B.T.tocsr()
    norms = np.sqrt(np.asarray(Bt.multiply(Bt).sum(1)).ravel()) + 1e-9
    co = (Bt @ Bt.T).toarray().astype(np.float32)          # co-occurrences cours-cours (réutilisées par la plateforme)
    item_sim = co / norms[:, None] / norms[None, :]
    np.fill_diagonal(item_sim, 0)
    svd = TruncatedSVD(n_components=min(50, n_items - 1), random_state=seed)
    Uf = svd.fit_transform(R); Vf = svd.components_.T
    Xd = Xmeta.toarray()
    out = {m: [] for m in ["Popularity", "Item-Based CF", "SVD", "TF-IDF"]}
    cf_scores_test = np.zeros((len(U), n_items), np.float32)
    for s in range(0, len(U), batch):
        ub = U[s:s + batch]; Bb = B[ub]; Rb = R[ub]
        out["Popularity"].append(topk_from_scores(np.tile(pop, (len(ub), 1)), Bb, k))
        cf = np.asarray(Bb @ item_sim); cf_scores_test[s:s + batch] = cf
        out["Item-Based CF"].append(topk_from_scores(cf, Bb, k))
        out["SVD"].append(topk_from_scores(Uf[ub] @ Vf.T, Bb, k))
        W = Rb.copy(); W.data = np.where(W.data >= 4, W.data - 2.5, 0.1)
        prof = np.asarray(W @ Xd) / (np.asarray(W.sum(1)) + 1e-9)
        out["TF-IDF"].append(topk_from_scores(prof @ Xd.T, Bb, k))
    recs = {m: np.vstack(v) for m, v in out.items()}
    aux = {"popularity": pop.astype(np.float32), "itemcf_sim": item_sim.astype(np.float32),
           "cooc": co, "item_counts": np.asarray(B.sum(0)).ravel().astype(np.float32),
           "cf_scores_test": cf_scores_test}
    return recs, aux
# endregion


# region TWO_TOWER
import torch
import torch.nn as nn
import torch.nn.functional as Fnn


class HybridTwoTower(nn.Module):
    """Two-Tower hybride (Feature Combination).

    Tour cours  : e_i = normalise( MLP_item(F_i) + emb_id_cours[i] )
    Tour user   : e_u = normalise( MLP_user([moyenne des F de son historique, log(1+n)]) + emb_id_user[u] )
    Score       : s(u,i) = e_u . e_i / tau      (produit scalaire -> compatible ANN, sans biais)

    L'« ID dropout » remplace aléatoirement l'embedding d'identifiant par zéro pendant
    l'entraînement : le modèle apprend à recommander à partir des seules features,
    ce qui rend possible le cold-start (nouvel étudiant de la plateforme, cours sans avis).
    use_features=False donne la variante « ID seul », use_ids=False la variante « features seules ».
    """

    def __init__(self, n_users, n_items, d_feat, dim=64, hidden=128, tau=0.1,
                 id_dropout=0.3, use_features=True, use_ids=True):
        super().__init__()
        self.tau, self.p, self.use_f, self.use_id = tau, id_dropout, use_features, use_ids
        self.item_mlp = nn.Sequential(nn.Linear(d_feat, hidden), nn.ReLU(), nn.Linear(hidden, dim))
        self.user_mlp = nn.Sequential(nn.Linear(d_feat + 1, hidden), nn.ReLU(), nn.Linear(hidden, dim))
        self.item_id = nn.Embedding(n_items, dim); self.user_id = nn.Embedding(n_users, dim)
        nn.init.normal_(self.item_id.weight, std=0.05); nn.init.normal_(self.user_id.weight, std=0.05)

    def _mask(self, n, device):
        if not self.training or self.p == 0:
            return torch.ones(n, 1, device=device)
        return (torch.rand(n, 1, device=device) > self.p).float()

    def items(self, Fi):
        x = torch.zeros(Fi.shape[0], self.item_id.weight.shape[1], device=Fi.device)
        if self.use_f: x = x + self.item_mlp(Fi)
        if self.use_id: x = x + self.item_id.weight * self._mask(Fi.shape[0], Fi.device)
        return Fnn.normalize(x, dim=-1)

    def users(self, hist, hlen, uidx):
        x = torch.zeros(hist.shape[0], self.user_id.weight.shape[1], device=hist.device)
        if self.use_f: x = x + self.user_mlp(torch.cat([hist, torch.log1p(hlen)[:, None]], 1))
        if self.use_id: x = x + self.user_id(uidx) * self._mask(hist.shape[0], hist.device)
        return Fnn.normalize(x, dim=-1)


def user_history_features(B, F, rows=None):
    """Moyenne des features des cours de l'historique (et longueur d'historique)."""
    Bs = B if rows is None else B[rows]
    n = np.asarray(Bs.sum(1)).ravel().astype(np.float32)
    S = np.asarray(Bs @ F, dtype=np.float32)
    return S / np.maximum(n, 1)[:, None], n


def train_two_tower(E, F, dim=64, hidden=128, epochs=12, batch=1024, lr=2e-3, wd=1e-6, tau=0.1,
                    id_dropout=0.3, use_features=True, use_ids=True, val_frac=0.05, patience=2, id_l2=1e-3,
                    seed=42, device=None, verbose=True):
    """Entraînement IMPLICITE avec softmax complet sur les 623 cours.

    Pour chaque interaction (u, i) du train : maximiser P(i | u) parmi tous les cours.
    Les autres cours déjà vus par u sont masqués (ce ne sont pas des négatifs).
    L'historique utilisé comme feature exclut i (« leave-one-out ») : le modèle ne peut pas
    lire la réponse dans sa propre entrée.
    Validation : 5 % des interactions (HitRate@10 interne), arrêt anticipé.
    """
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    B, tr = E["B"], E["tr"]
    n_users, n_items = B.shape
    u_all = tr["u"].to_numpy(np.int64); i_all = tr["i"].to_numpy(np.int64)
    perm = rng.permutation(len(u_all)); n_val = int(len(perm) * val_frac)
    val_idx, tr_idx = perm[:n_val], perm[n_val:]
    S_all = np.asarray(B @ F, dtype=np.float32); n_all = np.asarray(B.sum(1)).ravel().astype(np.float32)
    Ft = torch.tensor(F, device=device)
    model = HybridTwoTower(n_users, n_items, F.shape[1], dim, hidden, tau, id_dropout, use_features, use_ids).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    Bcsr = B.tocsr()

    def batch_tensors(idx):
        u, i = u_all[idx], i_all[idx]
        n_loo = n_all[u] - 1
        hist = (S_all[u] - F[i]) / np.maximum(n_loo, 1)[:, None]
        hist[n_loo == 0] = 0
        mask = Bcsr[u].toarray().astype(bool); mask[np.arange(len(i)), i] = False
        T = lambda a, dt=torch.float32: torch.tensor(a, dtype=dt, device=device)
        return T(hist), T(n_loo), T(u, torch.long), T(i, torch.long), torch.tensor(mask, device=device)

    def logits_for(idx):
        h, nl, u, i, m = batch_tensors(idx)
        lo = model.users(h, nl, u) @ model.items(Ft).T / model.tau
        return lo.masked_fill(m, -1e9), i

    best, best_state, bad, hist_log = -1, None, 0, []
    for ep in range(epochs):
        model.train(); t0 = time.time(); rng.shuffle(tr_idx); tot = 0.0
        for s in range(0, len(tr_idx), batch):
            lo, i = logits_for(tr_idx[s:s + batch])
            loss = Fnn.cross_entropy(lo, i)
            if use_ids and id_l2 > 0:  # pénalité L2 sur les embeddings d'identifiant du batch (limite la mémorisation)
                ub = torch.tensor(u_all[tr_idx[s:s + batch]], device=device)
                loss = loss + id_l2 * (model.user_id(ub).pow(2).sum(1).mean() + model.item_id(i).pow(2).sum(1).mean())
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item() * len(i)
        model.eval(); hits = 0
        with torch.no_grad():
            for s in range(0, len(val_idx), 4096):
                lo, i = logits_for(val_idx[s:s + 4096])
                hits += (lo.topk(10, 1).indices == i[:, None]).any(1).sum().item()
        vh = hits / max(len(val_idx), 1)
        hist_log.append({"epoch": ep + 1, "train_loss": tot / len(tr_idx), "val_hit@10": vh, "sec": time.time() - t0})
        if verbose: print(f"  époque {ep+1:2d}  perte={tot/len(tr_idx):.4f}  val HR@10={vh:.4f}  ({time.time()-t0:.1f}s)")
        if vh > best + 1e-4:
            best, bad = vh, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience: break
    model.load_state_dict(best_state); model.eval()
    return model, pd.DataFrame(hist_log)


@torch.no_grad()
def two_tower_vectors(model, E, F, uidx):
    """Vecteurs cours (tous) et utilisateurs (uidx), en numpy."""
    dev = next(model.parameters()).device
    V = model.items(torch.tensor(F, device=dev)).cpu().numpy()
    H, n = user_history_features(E["B"], F, uidx)
    U = model.users(torch.tensor(H, device=dev), torch.tensor(n, device=dev),
                    torch.tensor(uidx, dtype=torch.long, device=dev)).cpu().numpy()
    return U.astype(np.float32), V.astype(np.float32)


def export_user_tower(model):
    """Poids de la tour utilisateur (partie features) pour un service sans PyTorch."""
    sd = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
    return {"W1": sd["user_mlp.0.weight"].T, "b1": sd["user_mlp.0.bias"],
            "W2": sd["user_mlp.2.weight"].T, "b2": sd["user_mlp.2.bias"], "tau": np.float32(model.tau)}


def numpy_user_vector(tower, hist_mean, n_hist):
    """Même calcul que HybridTwoTower.users pour un utilisateur sans identifiant appris (cold-start)."""
    x = np.concatenate([hist_mean, [np.log1p(n_hist)]]).astype(np.float32)
    h = np.maximum(x @ tower["W1"] + tower["b1"], 0) @ tower["W2"] + tower["b2"]
    return h / (np.linalg.norm(h) + 1e-12)
# endregion


# region HYBRID_MMR
def zscore_rows(S):
    return (S - S.mean(1, keepdims=True)) / (S.std(1, keepdims=True) + 1e-9)


def mmr_select(cand, rel, sim, k=10, lam=0.7):
    """MMR vectorisé : i* = argmax lambda*rel(i) - (1-lambda)*max_{j in L} sim(i,j).
    rel est normalisé min-max sur les candidats pour être sur la même échelle que sim."""
    rel = np.asarray(rel, np.float64)
    lo, hi = rel.min(), rel.max()
    rel = (rel - lo) / (hi - lo) if hi > lo else np.ones_like(rel)
    chosen, maxsim = [], np.full(len(cand), -np.inf)
    avail = np.ones(len(cand), bool)
    for _ in range(min(k, len(cand))):
        red = np.where(np.isfinite(maxsim), maxsim, 0.0)
        val = np.where(avail, lam * rel - (1 - lam) * red, -np.inf)
        j = int(val.argmax()); chosen.append(cand[j]); avail[j] = False
        maxsim = np.maximum(maxsim, sim[cand, cand[j]])
    return np.array(chosen)


def hybrid_recommend(tt_scores, cf_scores, B_rows, sim, k=10, alpha=0.5, n_cand=50, lam=0.7):
    """Cascade finale :
    1. génération de candidats : top-n_cand Two-Tower (via ANN) UNION top-n_cand Item-CF ;
    2. score pondéré (Weighted) : alpha*z(Two-Tower) + (1-alpha)*z(Item-CF) ;
    3. re-ranking MMR (diversité) -> Top-K.
    alpha=1 : Two-Tower seul ; lam=1 : sans diversification."""
    tt = np.array(tt_scores, np.float32, copy=True); cf = np.array(cf_scores, np.float32, copy=True)
    seen = B_rows.nonzero(); tt[seen] = -np.inf; cf[seen] = -np.inf
    zt = zscore_rows(np.where(np.isfinite(tt), tt, np.nan_to_num(tt, neginf=0)))
    zc = zscore_rows(np.where(np.isfinite(cf), cf, np.nan_to_num(cf, neginf=0)))
    final = alpha * zt + (1 - alpha) * zc
    final[seen] = -np.inf
    out = np.zeros((len(tt), k), dtype=np.int64)
    for r in range(len(tt)):
        c1 = np.argpartition(-tt[r], n_cand)[:n_cand] if alpha > 0 else np.array([], int)
        c2 = np.argpartition(-cf[r], n_cand)[:n_cand] if alpha < 1 else np.array([], int)
        cand = np.unique(np.concatenate([c1, c2]))
        cand = cand[np.isfinite(final[r, cand])]
        if lam >= 1:
            out[r] = cand[np.argsort(-final[r, cand])[:k]]
        else:
            out[r] = mmr_select(cand, final[r, cand], sim, k, lam)
    return out
# endregion


# region METRICS
def evaluate(recs, target, sim, popularity, n_items, theme_matrix=None, k=10):
    """Métriques au Top-K (une cible positive par utilisateur).
    nDCG avec la formule du cours (2^rel - 1) / log2(i+1) ; IDCG = 1 avec une seule cible.
    Retourne (moyennes, tableau par utilisateur)."""
    R = recs[:, :k]
    hit_pos = (R == target[:, None])
    hit = hit_pos.any(1).astype(float)
    rank = np.where(hit > 0, hit_pos.argmax(1) + 1, 0)
    ndcg = np.where(hit > 0, 1 / np.log2(rank + 1), 0.0)
    mrr = np.where(hit > 0, 1 / np.maximum(rank, 1), 0.0)
    iu = np.triu_indices(k, 1)
    ild = 1 - sim[R[:, iu[0]], R[:, iu[1]]].mean(1)
    p = popularity / max(popularity.sum(), 1)
    nov = -np.log2(np.maximum(p[R], 1 / max(popularity.sum(), 1))).mean(1)
    m = {f"Precision@{k}": hit.mean() / k, f"Recall@{k}": hit.mean(), f"nDCG@{k}": ndcg.mean(),
         f"HitRate@{k}": hit.mean(), f"MRR@{k}": mrr.mean(), f"Coverage@{k}": len(np.unique(R)) / n_items,
         f"ILD@{k}": ild.mean(), f"Novelty@{k}": nov.mean()}
    if theme_matrix is not None:
        m[f"Thèmes distincts@{k}"] = (theme_matrix[R].sum(1) > 0).sum(1).mean()
    expo = np.bincount(R.ravel(), minlength=n_items).astype(float)
    srt = np.sort(expo); n = len(srt)
    m["Gini exposition"] = float((2 * np.arange(1, n + 1) - n - 1).dot(srt) / (n * srt.sum() + 1e-9))
    per_user = pd.DataFrame({"hit": hit, "ndcg": ndcg, "mrr": mrr, "ild": ild})
    return {kk: float(v) for kk, v in m.items()}, per_user


def paired_tests(a, b, name_a, name_b):
    """Test t apparié sur nDCG par utilisateur + d de Cohen + test exact de McNemar sur les hits."""
    d = a["ndcg"].to_numpy() - b["ndcg"].to_numpy()
    t, p = stats.ttest_rel(a["ndcg"], b["ndcg"])
    cohen = d.mean() / (d.std(ddof=1) + 1e-12)
    n10 = int(((a["hit"] == 1) & (b["hit"] == 0)).sum()); n01 = int(((a["hit"] == 0) & (b["hit"] == 1)).sum())
    p_mc = stats.binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 > 0 else 1.0
    return {"comparaison": f"{name_a} vs {name_b}", "diff_nDCG": float(d.mean()), "t": float(t), "p_value_t": float(p),
            "d_Cohen": float(cohen), "gagnés": n10, "perdus": n01, "p_value_McNemar": float(p_mc)}
# endregion


# region ANN
def ann_benchmark(V, Q, k=10, n_latency=500, seed=0):
    """Compare recherche exacte et index ANN (FAISS Flat / HNSW / IVF, Annoy, ScaNN si installé).
    V : vecteurs cours (normalisés), Q : vecteurs requêtes. Mesures : temps de construction,
    rappel@k par rapport à l'exact, latence d'une requête unitaire (P50, P95) en ms."""
    import faiss
    rng = np.random.default_rng(seed)
    V = np.ascontiguousarray(V, np.float32); Q = np.ascontiguousarray(Q, np.float32)
    exact = np.argsort(-(Q @ V.T), 1)[:, :k]
    lat_q = Q[rng.choice(len(Q), min(n_latency, len(Q)), replace=False)]
    rows = []

    def bench(name, build, search):
        t0 = time.perf_counter(); idx = build(); tb = time.perf_counter() - t0
        got = search(idx, Q)
        rec = np.mean([len(set(g) & set(e)) / k for g, e in zip(got, exact)])
        lats = []
        for q in lat_q:
            t = time.perf_counter(); search(idx, q[None]); lats.append((time.perf_counter() - t) * 1000)
        rows.append({"Méthode": name, "N cours": len(V), "Construction (s)": tb, f"Rappel@{k} vs exact": rec,
                     "Latence P50 (ms)": np.percentile(lats, 50), "Latence P95 (ms)": np.percentile(lats, 95)})

    d = V.shape[1]; keep = []
    bench("NumPy exact (matmul)", lambda: V, lambda ix, q: np.argsort(-(q @ ix.T), 1)[:, :k])

    def fs(ix, q): return ix.search(q, k)[1]
    def flat():
        ix = faiss.IndexFlatIP(d); ix.add(V); return ix
    bench("FAISS IndexFlatIP (exact)", flat, fs)
    for ef in [16, 64]:
        def hnsw(ef=ef):
            ix = faiss.IndexHNSWFlat(d, 32, faiss.METRIC_INNER_PRODUCT); ix.hnsw.efConstruction = 80
            ix.add(V); ix.hnsw.efSearch = ef; return ix
        bench(f"FAISS HNSW (M=32, efSearch={ef})", hnsw, fs)
    nlist = max(4, int(np.sqrt(len(V))))
    for nprobe in [1, max(2, nlist // 8)]:
        def ivf(nprobe=nprobe):
            q = faiss.IndexFlatIP(d); ix = faiss.IndexIVFFlat(q, d, nlist, faiss.METRIC_INNER_PRODUCT)
            ix.train(V); ix.add(V); ix.nprobe = nprobe; keep.append(q); return ix  # garder le quantizer en vie
        bench(f"FAISS IVF (nlist={nlist}, nprobe={nprobe})", ivf, fs)
    try:
        from annoy import AnnoyIndex
        for nt in [10, 50]:
            def ann(nt=nt):
                ix = AnnoyIndex(d, "angular")
                for j, v in enumerate(V): ix.add_item(j, v)
                ix.build(nt, n_jobs=1); return ix
            bench(f"Annoy ({nt} arbres)", ann, lambda ix, q: [ix.get_nns_by_vector(x, k) for x in q])
    except ImportError:
        print("Annoy non installé : ignoré.")
    try:
        import scann
        def sc():
            return scann.scann_ops_pybind.builder(V, k, "dot_product").tree(
                num_leaves=nlist, num_leaves_to_search=max(2, nlist // 4), training_sample_size=len(V)
            ).score_ah(2, anisotropic_quantization_threshold=0.2).reorder(50).build()
        bench("ScaNN (tree + AH)", sc, lambda ix, q: ix.search_batched(q)[0])
    except Exception:
        print("ScaNN non disponible dans cet environnement : ignoré.")
    return pd.DataFrame(rows)
# endregion
