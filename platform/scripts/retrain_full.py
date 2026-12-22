"""Ré-entraînement COMPLET du Two-Tower hybride (hors ligne, PyTorch), avec les interactions TN/TA réelles.

1. Télécharger l'export pseudonymisé depuis le tableau de bord (/admin/export) -> export_pseudonymise.zip
2. python scripts/retrain_full.py --coursera <dossier CSV Kaggle> --export export_pseudonymise.zip --out artifacts_v2
3. Remplacer le contenu de artifacts/ par artifacts_v2/ et redémarrer le service (nouvelle version du modèle).

Les interactions réelles positives (note >= 4, complétion, consultation >= 30 s) sont ajoutées comme interactions
supplémentaires (utilisateurs préfixés « live: ») au jeu Coursera, puis le modèle est ré-entraîné de zéro.
Les métriques offline existantes (offline_metrics.json) et l'échantillon d'évaluation sont recopiés depuis --previous.
"""
import argparse, json, os, shutil, sys, time, zipfile
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from recsys_core import (load_coursera, encode_split, build_item_features, train_two_tower, export_user_tower, torch)

ap = argparse.ArgumentParser()
ap.add_argument("--coursera", required=True); ap.add_argument("--export", required=True)
ap.add_argument("--previous", default=os.path.join(os.path.dirname(__file__), "..", "artifacts"))
ap.add_argument("--out", default="artifacts_v2"); ap.add_argument("--epochs", type=int, default=15)
a = ap.parse_args()

inter, catalog, _ = load_coursera(a.coursera)
with zipfile.ZipFile(a.export) as z:
    live = pd.read_csv(z.open("interactions.csv"))
live = live[live["source"] == "real"]
pos = live[((live["type"] == "rating") & (live["value"] >= 4)) | (live["type"] == "complete") |
           ((live["type"] == "dwell") & (live["value"] >= 30))]
pos = pos[pos["course_id"].isin(set(catalog["course_id"]))].drop_duplicates(["user_id", "course_id"])
add = pd.DataFrame({"user_id": "live:" + pos["user_id"].astype(str), "course_id": pos["course_id"], "rating": 5.0,
                    "review_date": pd.to_datetime(pos["ts"], unit="s"), "review_text": ""})
full = pd.concat([inter, add], ignore_index=True)
print(f"Coursera : {len(inter)} interactions · ajout TN/TA : {len(add)} interactions positives réelles")

E = encode_split({"name": "full", "train": full, "truth": {}, "cutoff": None}, catalog)
F, sim, meta, _ = build_item_features(catalog, full)
model, hist = train_two_tower(E, F, epochs=a.epochs)
os.makedirs(a.out, exist_ok=True)
with torch.no_grad():
    V = model.items(torch.tensor(F, device=next(model.parameters()).device)).cpu().numpy().astype(np.float32)
np.savez(os.path.join(a.out, "user_tower.npz"), **export_user_tower(model))
np.save(os.path.join(a.out, "item_vectors.npy"), V); np.save(os.path.join(a.out, "item_features.npy"), F)
np.save(os.path.join(a.out, "content_sim.npy"), sim)
Bt = E["B"].T.tocsr(); np.save(os.path.join(a.out, "cooc.npy"), (Bt @ Bt.T).toarray().astype(np.float32))
counts = np.asarray(E["B"].sum(0)).ravel().astype(np.float32); np.save(os.path.join(a.out, "item_counts.npy"), counts)
meta.to_csv(os.path.join(a.out, "items.csv"), index=False)
for f in ["offline_metrics.json", "eval_sample.json"]:
    shutil.copy(os.path.join(a.previous, f), os.path.join(a.out, f))
cfg = json.load(open(os.path.join(a.previous, "config.json")))
cfg.update(model_version=time.strftime("hybrid-%Y%m%d-%H%M") + "-full", live_interactions=int(len(add)))
json.dump(cfg, open(os.path.join(a.out, "config.json"), "w"), ensure_ascii=False, indent=2)
json.dump({"rating_hist": full["rating"].round().value_counts(normalize=True).reindex([1, 2, 3, 4, 5], fill_value=0).tolist(),
           "item_pop_share": (counts / counts.sum()).tolist(), "hist_len_mean": float(np.asarray(E["B"].sum(1)).mean())},
          open(os.path.join(a.out, "train_stats.json"), "w"))
print("Nouveaux artefacts :", a.out, "| version", cfg["model_version"])
