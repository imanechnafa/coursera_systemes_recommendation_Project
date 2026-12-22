"""Agents simulés (personas d'apprenants SIE) — énoncé §3.2.

Usages : amorcer la plateforme, tester le cold-start, mesurer la latence sous charge, faire une démo du tableau de bord.
Toutes les données produites sont marquées source='synthetic' et sont rapportées SÉPARÉMENT des données réelles
(le tableau de bord affiche « Étudiants réels » par défaut ; l'ETL les exclut par défaut).

Limites (à discuter dans le rapport) : comportements homogènes (préférences tirées d'une loi de Dirichlet sur les thèmes),
bruit humain mal reproduit, « piège du clic » simulé de façon schématique (une part fixe d'agents reclique sans noter).

Exemple : python scripts/simulate_agents.py --url http://localhost:8000 --token change-me --agents 40 --steps 8
"""
import argparse, random, time
import httpx
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000"); ap.add_argument("--token", default="change-me")
    ap.add_argument("--agents", type=int, default=30); ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--trap", type=float, default=0.15)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed); random.seed(a.seed)
    c = httpx.Client(base_url=a.url, timeout=30)
    themes = [t["theme"] for t in c.get("/api/themes").json()]
    lat = []
    for n in range(a.agents):
        pref = dict(zip(themes, rng.dirichlet(np.full(len(themes), 0.5))))
        chosen = sorted(pref, key=pref.get, reverse=True)[:rng.integers(3, 6)]
        trap = rng.random() < a.trap
        u = c.post("/api/register", json={"consent": True, "cohort": random.choice(["TN", "TA"]), "themes": chosen, "source": "synthetic"},
                   headers={"X-Admin-Token": a.token}).json()
        uid = u["user_id"]
        for _ in range(a.steps):
            t0 = time.perf_counter(); r = c.get(f"/recommend/{uid}").json(); lat.append((time.perf_counter() - t0) * 1000)
            eid = r["exposure_id"]
            for pos, it in enumerate(r["items"]):
                aff = sum(pref.get(t, 0) for t in it["themes"]) * len(themes) / 2
                if rng.random() > min(0.9, 0.08 + 0.35 * aff / (1 + 0.15 * pos)):
                    continue
                fb = lambda t, v=None: c.post("/feedback", json={"user_id": uid, "course_id": it["course_id"], "type": t, "value": v,
                                                                   "exposure_id": eid, "position": pos})
                fb("click")
                if trap:  # piège du clic : clics répétés, consultation brève, aucune note
                    fb("click"); fb("click"); fb("dwell", float(rng.integers(3, 15))); continue
                fb("quiz_pre", float(rng.integers(1, 4)))
                fb("dwell", float(rng.gamma(2, 40)))
                rating = int(np.clip(round(rng.normal(3.2 + 1.2 * min(aff, 1.5), 0.8)), 1, 5)); fb("rating", rating)
                if rating >= 4 and rng.random() < 0.5:
                    fb("complete"); fb("quiz_post", float(min(5, rng.integers(2, 6))))
                break
            if rng.random() < 0.3:
                c.post("/feedback", json={"user_id": uid, "course_id": "__liste__", "type": "satisfaction", "value": float(rng.integers(2, 6)), "exposure_id": eid})
        print(f"agent {n+1}/{a.agents} {uid} bras {u['arm']}{' (piège du clic)' if trap else ''}")
    print(f"Latence client /recommend : P50={np.percentile(lat,50):.1f} ms  P95={np.percentile(lat,95):.1f} ms  (n={len(lat)})")


if __name__ == "__main__":
    main()
