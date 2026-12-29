"""Pipeline ETL et ré-entraînement incrémental (boucle de production du chapitre 5).

Extract   : interactions réelles TN/TA de l'entrepôt PostgreSQL (les données synthétiques sont exclues par défaut)
Transform : poids implicites (note, complétion, temps de consultation, clic plafonné, « pas pour moi »)
Load      : feature store versionné (profil de chaque utilisateur, statistiques en ligne de chaque cours)
Train     : 1) co-occurrences et popularité en ligne -> Item-CF actualisé ;
            2) biais de cours appris en ligne : quelques pas de descente de gradient sur la log-vraisemblance
               softmax des cours appréciés, utilisateurs représentés par la tour Two-Tower (sans identifiant).
Le ré-entraînement COMPLET du Two-Tower (PyTorch) se fait hors ligne avec scripts/retrain_full.py.
"""
import json, time
import numpy as np
from .engine import user_signal


def run_etl(store, engine, include_synthetic=False, steps=60, lr=0.5, l2=0.05):
    t0 = time.time()
    _, run_id = store.x("INSERT INTO etl_runs(started_at,status) VALUES(%s,%s) RETURNING run_id", (t0, "running"))
    try:
        src = "('real','synthetic')" if include_synthetic else "('real')"
        events = store.q(f"SELECT user_id, course_idx, type, value, ts FROM interactions WHERE source IN {src} ORDER BY ts")
        users = {u["user_id"]: u for u in store.q(f"SELECT user_id, cohort, themes FROM users WHERE source IN {src}")}
        by_user = {}
        for e in events:
            by_user.setdefault(e["user_id"], []).append(e)
        n = engine.n
        counts = np.zeros(n, np.float32); cooc = np.zeros((n, n), np.float32)
        pos_sets = []
        for uid, ev in by_user.items():
            w, excl = user_signal(ev)
            pos = {i: v for i, v in w.items() if v > 0}
            store.put_features("user", uid, run_id, {
                "n_events": len(ev), "n_positive": len(pos), "positives": {str(k): round(v, 3) for k, v in pos.items()},
                "excluded": sorted(int(i) for i in excl), "cohort": users.get(uid, {}).get("cohort"),
                "themes": json.loads(users.get(uid, {}).get("themes") or "[]")})
            if pos:
                idx = np.array(list(pos)); counts[idx] += 1
                cooc[np.ix_(idx, idx)] += 1
                pos_sets.append((idx, np.array(list(pos.values()), np.float32)))
        np.fill_diagonal(cooc, 0)
        for i in np.nonzero(counts)[0]:
            store.put_features("item", engine.items.at[int(i), "course_id"], run_id,
                               {"live_positive_users": int(counts[i]), "offline_count": float(engine.counts_off[i])})

        bias = engine.live_bias.copy()
        loss_hist = []
        if pos_sets:
            U = np.stack([engine.user_vector(idx, w, len(idx)) for idx, w in pos_sets])
            base_logits = U @ engine.V.T / engine.tower["tau"]
            target = np.zeros_like(base_logits)
            for r, (idx, w) in enumerate(pos_sets):
                target[r, idx] = w / w.sum()
            for _ in range(steps):
                lo = base_logits + bias; lo -= lo.max(1, keepdims=True)
                p = np.exp(lo); p /= p.sum(1, keepdims=True)
                loss_hist.append(float(-(target * np.log(p + 1e-12)).sum(1).mean()))
                grad = (p - target).mean(0) + l2 * bias
                bias -= lr * grad
        engine.update_live(bias.astype(np.float32), cooc, counts)
        details = {"users": len(by_user), "users_with_positive": len(pos_sets), "items_touched": int((counts > 0).sum()),
                   "loss_start": loss_hist[0] if loss_hist else None, "loss_end": loss_hist[-1] if loss_hist else None,
                   "include_synthetic": include_synthetic, "duration_s": round(time.time() - t0, 3)}
        store.x("UPDATE etl_runs SET finished_at=%s, status=%s, n_interactions=%s, model_version=%s, details=%s WHERE run_id=%s",
                (time.time(), "success", len(events), engine.model_version, json.dumps(details), run_id))
        return {"run_id": run_id, "status": "success", "model_version": engine.model_version, **details}
    except Exception as exc:  # l'échec est journalisé et visible dans le tableau de bord
        store.x("UPDATE etl_runs SET finished_at=%s, status=%s, details=%s WHERE run_id=%s",
                (time.time(), "failed", json.dumps({"error": repr(exc)}), run_id))
        raise
