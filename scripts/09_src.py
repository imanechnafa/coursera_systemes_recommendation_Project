# %% [markdown]
# # Notebook 09 — Pipeline hybride complet : split strict, Two-Tower hybride, MMR, benchmark ANN
# ## Projet SR : Coursera Reviews — Piste 2 (passage à l'échelle et recherche vectorielle)
#
# Ce notebook **remplace et corrige** les notebooks 03 à 05. Il évalue **tous les modèles avec exactement le même protocole**, dans une seule exécution.
#
# | Point faible des versions précédentes | Correction dans ce notebook |
# |---|---|
# | Two-Tower « ID seul » : ce n'est pas une Feature Combination (exigence de la Piste 2) | Tours **hybrides** : métadonnées pédagogiques (titre, institution, thèmes, langue), **textes des avis** et historique entrent dans les deux tours |
# | Régression MSE sur des notes presque toutes égales à 5 → aucun signal de classement, les biais de popularité dominent | Entraînement **implicite** par softmax complet sur les 623 cours (on apprend à *classer*, pas à prédire une note) |
# | Split « dernier avis par utilisateur » : le train peut contenir des avis postérieurs au test d'un autre utilisateur | **Split temporel strict à date de coupure globale** (protocole principal) ; l'ancien protocole est conservé à titre de comparaison |
# | Benchmark ANN absent (FAISS `IndexFlatIP` exact seulement) | Benchmark **exact / FAISS Flat / HNSW / IVF / Annoy / ScaNN** : rappel, latence P50/P95, test de montée en charge à 100 000 cours |
# | MRR, ILD et Novelty absents pour les baselines | Toutes les métriques pour tous les modèles + **tests statistiques appariés** |
# | MMR et ILD calculés sur les embeddings du modèle évalué | Similarité **de contenu indépendante du modèle** (titre, avis, thèmes) → la diversité mesurée est thématique et comparable entre modèles |
#
# **Architecture retenue (justification détaillée dans le rapport)** — les quatre patrons d'hybridation du chapitre 3 :
# 1. **Feature Combination** : les deux tours combinent identifiant et descripteurs de contenu ;
# 2. **Weighted** : score final = α·Two-Tower + (1−α)·Item-CF (scores standardisés par utilisateur) ;
# 3. **Cascade** : ANN (top-50 candidats) → score pondéré → re-ranking **MMR** ;
# 4. **Switching** (côté plateforme) : nouvel étudiant sans historique → tour utilisateur sans identifiant, alimentée par les thèmes choisis à l'inscription ; sans aucune information → popularité.

# %% [markdown]
# ## 0. Configuration
# Mets `QUICK = True` pour un test rapide (moins d'époques). Sur Colab, le dataset est récupéré avec KaggleHub et les résultats sont enregistrés dans Google Drive (`MyDrive/SR_Coursera/hybrid_results`).

# %%
# !pip -q install kagglehub faiss-cpu annoy   # (décommenter sur Colab si nécessaire ; ScaNN est facultatif : !pip -q install scann)
import os, sys, json, time
QUICK = os.environ.get("QUICK", "0") == "1"
SEED, K = 42, 10
EPOCHS = 4 if QUICK else 15
ALPHA = 0.5          # poids du Two-Tower dans le score pondéré, fixé A PRIORI (non choisi sur le test)
LAMBDA_MMR = 0.7     # compromis pertinence / diversité, fixé a priori ; voir la courbe en section 9
N_CAND = 50          # candidats par source avant re-ranking
CUTOFF_QUANTILE = 0.9
FINAL_REFIT = True   # ré-entraîne le modèle de production sur toutes les interactions avant export

try:
    from google.colab import drive, userdata
    drive.mount("/content/drive")
    IN_COLAB = True
    tok = userdata.get("KAGGLE_API_TOKEN") if hasattr(userdata, "get") else None
    if tok: os.environ["KAGGLE_API_TOKEN"] = tok
except Exception:
    IN_COLAB = False

DATA_SOURCE = os.environ.get("COURSERA_DATA_SOURCE", "synthetic").strip().lower()
if IN_COLAB:
    import kagglehub
    DATA_DIR = kagglehub.dataset_download("imuhammad/course-reviews-on-coursera")
    OUT_DIR = "/content/drive/MyDrive/SR_Coursera/hybrid_results"
    DATA_SOURCE = "coursera"
else:  # exécution locale (ex. test sur données synthétiques)
    DATA_DIR = os.environ.get("COURSERA_DATA_DIR", "data")
    OUT_DIR = os.environ.get("OUT_DIR", "hybrid_results")
os.makedirs(OUT_DIR, exist_ok=True)
ART_DIR = os.path.join(OUT_DIR, "platform_artifacts"); os.makedirs(ART_DIR, exist_ok=True)
print("Données :", DATA_DIR, "| Sorties :", OUT_DIR, "| QUICK :", QUICK)

# %% [markdown]
# ## 1. Imports

# %% include IMPORTS

# %%
import matplotlib.pyplot as plt
try:
    from IPython.display import display, Markdown
except ImportError:
    display = print
np.random.seed(SEED)

# %% [markdown]
# ## 2. Chargement et nettoyage
# Mêmes règles que les notebooks 02 et 03 : suppression des doublons exacts, notes comprises entre 1 et 5, dates valides, **un seul avis par couple (utilisateur, cours)** (le plus récent). Le texte de l'avis est conservé : il alimente la tour cours.

# %% include DATA

# %%
inter, catalog, data_stats = load_coursera(DATA_DIR)
display(pd.DataFrame([data_stats]).T.rename(columns={0: "Valeur"}))
hist_len = inter.groupby("user_id").size()
print("Part des utilisateurs avec un seul avis :", f"{(hist_len == 1).mean():.1%}")
print("Utilisateur le plus actif :", hist_len.max(), "avis (homonymies probables : le champ reviewers est un nom affiché)")

# %% [markdown]
# ## 3. Protocoles d'évaluation
# **Protocole principal : coupure globale.** La date T est le 90ᵉ percentile des dates d'avis. Tout ce qui précède T sert à l'apprentissage, aux features et aux co-occurrences. La cible de chaque utilisateur est son **premier** cours noté ≥ 4 après T et absent de son historique. Aucune donnée future n'est utilisée : c'est le « split temporel strict » demandé par l'énoncé.
#
# **Protocole secondaire : dernier avis par utilisateur** (celui des notebooks 02 à 05). Il est gardé pour la continuité avec les résultats déjà présentés, mais il contient une fuite temporelle *inter-utilisateurs*.

# %% include SPLITS

# %%
splits = {"global_cutoff": split_global_cutoff(inter, CUTOFF_QUANTILE), "leave_last": split_leave_last(inter)}
enc = {k: encode_split(v, catalog) for k, v in splits.items()}
display(pd.DataFrame({k: {"date de coupure": E["cutoff"], "interactions train": len(E["tr"]),
                          "utilisateurs train": len(E["users"]), "utilisateurs évalués": len(E["test_users"]),
                          "cours cibles distincts": len(set(E["target"]))} for k, E in enc.items()}))

# %% [markdown]
# ## 4. Descripteurs pédagogiques des cours (Feature Combination)
# Construits **uniquement à partir du train** de chaque protocole : sinon, la popularité ou le texte des avis futurs fuiraient dans les features.
#
# * **Langue** : détection simple sur le titre. Elle sert aux indicateurs d'équité d'exposition par langue (multilinguisme, contexte marocain).
# * **Thèmes** : correspondance par mots-clés sur le titre. Ils servent à la diversité disciplinaire et à l'onboarding de la plateforme.
# * La **similarité de contenu** (cosinus sur titre, avis et thèmes) sert pour MMR et ILD, pour tous les modèles.

# %% include FEATURES

# %%
feats = {k: build_item_features(catalog, E["tr"]) for k, E in enc.items()}
F, content_sim, item_meta, Xmeta = feats["global_cutoff"]
theme_mat = {k: np.array([[t in s.split("|") for t in THEME_NAMES] for s in v[2]["themes"]], float) for k, v in feats.items()}
print("Dimension des descripteurs :", F.shape)
display(item_meta["language"].value_counts().rename("cours par langue").to_frame())
display(item_meta["themes"].str.split("|").explode().value_counts().rename("cours par thème").to_frame())

# %% [markdown]
# ## 5. Baselines (chapitres 1 à 3)
# Popularité, Item-Based CF (cosinus sur la matrice binaire), SVD (50 facteurs) et TF-IDF (titre + institution). Protocole de classement identique pour tous : **tout le catalogue est classé, puis les cours déjà vus sont exclus**.

# %% include BASELINES

# %%
base = {}
for k, E in enc.items():
    t0 = time.time(); base[k] = run_baselines(E, feats[k][3], K); print(k, f"{time.time()-t0:.1f}s")

# %% [markdown]
# ## 6. Two-Tower hybride
# Trois variantes sont entraînées sur le protocole principal (**étude d'ablation**) :
# * **ID seul** : le modèle des notebooks 03-04, mais entraîné en implicite ;
# * **Features seules** : aucun identifiant, donc entièrement utilisable en cold-start ;
# * **Hybride** : identifiants + features, avec ID dropout.
#
# Le softmax est **complet** sur les 623 cours : avec un catalogue de cette taille, l'échantillonnage de négatifs est inutile et n'introduit aucun biais.

# %% include TWO_TOWER

# %%
variants = {"Two-Tower ID seul": dict(use_features=False, use_ids=True, id_dropout=0.0),
            "Two-Tower features seules": dict(use_features=True, use_ids=False),
            "Two-Tower hybride": dict(use_features=True, use_ids=True, id_dropout=0.3)}
models, histories, tt_scores = {}, {}, {}
E = enc["global_cutoff"]
for name, kw in variants.items():
    print(name)
    m, h = train_two_tower(E, F, epochs=EPOCHS, seed=SEED, **kw)
    models[name], histories[name] = m, h
    U, V = two_tower_vectors(m, E, F, E["test_uidx"])
    tt_scores[name] = (U, V)
# Protocole secondaire : modèle hybride uniquement
E2 = enc["leave_last"]; F2 = feats["leave_last"][0]
print("Two-Tower hybride (protocole leave_last)")
m2, _ = train_two_tower(E2, F2, epochs=EPOCHS, seed=SEED, **variants["Two-Tower hybride"])
tt_ll = two_tower_vectors(m2, E2, F2, E2["test_uidx"])

fig, ax = plt.subplots(figsize=(7, 4))
for n, h in histories.items(): ax.plot(h["epoch"], h["val_hit@10"], marker="o", label=n)
ax.set_xlabel("Époque"); ax.set_ylabel("HitRate@10 (validation interne)"); ax.legend(); ax.grid(alpha=.3)
ax.set_title("Apprentissage des variantes Two-Tower"); plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "fig_training.png"), dpi=160); plt.show()

# %% [markdown]
# ## 7. Système hybride final : cascade ANN → pondération → MMR

# %% include HYBRID_MMR

# %% include METRICS

# %%
def full_table(pkey, tt_dict, lam=LAMBDA_MMR, alpha=ALPHA):
    E = enc[pkey]; recs, aux = base[pkey]; sim = feats[pkey][1]; Th = theme_mat[pkey]
    Brows = E["B"][E["test_uidx"]]; n_items = len(E["items"])
    rows, per_user, all_recs = {}, {}, {}
    def add(name, R):
        m, pu = evaluate(R, E["target"], sim, aux["popularity"], n_items, Th, K)
        rows[name], per_user[name], all_recs[name] = m, pu, R
    for n, R in recs.items(): add(n, R)
    for n, (U, V) in tt_dict.items():
        add(n, hybrid_recommend(U @ V.T, aux["cf_scores_test"], Brows, sim, K, alpha=1.0, lam=1.0, n_cand=N_CAND))
    U, V = tt_dict["Two-Tower hybride"]
    S = U @ V.T
    add("Two-Tower hybride + MMR", hybrid_recommend(S, aux["cf_scores_test"], Brows, sim, K, 1.0, N_CAND, lam))
    add("Hybride pondéré (TT+CF)", hybrid_recommend(S, aux["cf_scores_test"], Brows, sim, K, alpha, N_CAND, 1.0))
    add("Hybride pondéré + MMR (système final)", hybrid_recommend(S, aux["cf_scores_test"], Brows, sim, K, alpha, N_CAND, lam))
    return pd.DataFrame(rows).T, per_user, all_recs

t0 = time.time()
table_main, pu_main, recs_main = full_table("global_cutoff", tt_scores)
table_ll, pu_ll, _ = full_table("leave_last", {"Two-Tower hybride": tt_ll})
print(f"Évaluation : {time.time()-t0:.0f}s")
print("Protocole principal (coupure globale)"); display(table_main.round(4))
print("Protocole secondaire (dernier avis par utilisateur)"); display(table_ll.round(4))
table_main.to_csv(os.path.join(OUT_DIR, "comparaison_coupure_globale.csv"))
table_ll.to_csv(os.path.join(OUT_DIR, "comparaison_leave_last.csv"))

# %% [markdown]
# ## 8. Tests statistiques
# Test *t* apparié sur le nDCG@10 par utilisateur, **d de Cohen** (taille d'effet) et test exact de **McNemar** sur les hits. On compare le système final à la meilleure baseline et à ses propres composants.

# %%
best_base = table_main.loc[["Popularity", "Item-Based CF", "SVD", "TF-IDF"], f"nDCG@{K}"].idxmax()
final = "Hybride pondéré + MMR (système final)"
tests = pd.DataFrame([paired_tests(pu_main[a], pu_main[b], a, b) for a, b in [
    (final, best_base), ("Two-Tower hybride", "Two-Tower ID seul"),
    ("Hybride pondéré (TT+CF)", "Two-Tower hybride"), (final, "Hybride pondéré (TT+CF)")]])
display(tests.round(4)); tests.to_csv(os.path.join(OUT_DIR, "tests_statistiques.csv"), index=False)

# %% [markdown]
# ## 9. Compromis pertinence / diversité (λ du MMR) et sensibilité à α
# La courbe λ est le résultat à présenter à l'oral. La sensibilité à α est une **analyse a posteriori sur le test** : elle ne sert pas à choisir α, qui a été fixé a priori à 0,5.

# %%
E = enc["global_cutoff"]; recs_b, aux = base["global_cutoff"]; Brows = E["B"][E["test_uidx"]]
U, V = tt_scores["Two-Tower hybride"]; S = U @ V.T
lam_rows = []
for lam in [1.0, 0.9, 0.7, 0.5, 0.3]:
    R = hybrid_recommend(S, aux["cf_scores_test"], Brows, content_sim, K, ALPHA, N_CAND, lam)
    m, _ = evaluate(R, E["target"], content_sim, aux["popularity"], len(E["items"]), theme_mat["global_cutoff"], K)
    lam_rows.append(dict(m, **{"λ": lam}))
lam_df = pd.DataFrame(lam_rows).set_index("λ"); display(lam_df.round(4))
alpha_rows = []
for a in [0.0, 0.25, 0.5, 0.75, 1.0]:
    R = hybrid_recommend(S, aux["cf_scores_test"], Brows, content_sim, K, a, N_CAND, 1.0)
    m, _ = evaluate(R, E["target"], content_sim, aux["popularity"], len(E["items"]), None, K)
    alpha_rows.append({"α": a, f"nDCG@{K}": m[f"nDCG@{K}"], f"Coverage@{K}": m[f"Coverage@{K}"], f"ILD@{K}": m[f"ILD@{K}"]})
alpha_df = pd.DataFrame(alpha_rows).set_index("α"); display(alpha_df.round(4))
lam_df.to_csv(os.path.join(OUT_DIR, "mmr_lambda.csv")); alpha_df.to_csv(os.path.join(OUT_DIR, "sensibilite_alpha.csv"))

fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
ax[0].plot(lam_df[f"ILD@{K}"], lam_df[f"nDCG@{K}"], marker="o")
for l, r in lam_df.iterrows(): ax[0].annotate(f"λ={l}", (r[f"ILD@{K}"], r[f"nDCG@{K}"]), textcoords="offset points", xytext=(5, 5))
ax[0].set_xlabel("ILD@10 (diversité de contenu)"); ax[0].set_ylabel("nDCG@10"); ax[0].set_title("MMR : pertinence vs diversité"); ax[0].grid(alpha=.3)
ax[1].plot(alpha_df.index, alpha_df[f"nDCG@{K}"], marker="o", label="nDCG@10")
ax2 = ax[1].twinx(); ax2.plot(alpha_df.index, alpha_df[f"Coverage@{K}"], marker="s", color="tab:orange", label="Coverage@10")
ax[1].set_xlabel("α (0 = Item-CF seul, 1 = Two-Tower seul)"); ax[1].set_ylabel("nDCG@10"); ax2.set_ylabel("Coverage@10")
ax[1].set_title("Sensibilité du mélange pondéré (a posteriori)"); ax[1].grid(alpha=.3)
plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, "fig_lambda_alpha.png"), dpi=160); plt.show()

# %% [markdown]
# ## 10. Sparsité et cold-start : performance selon la longueur d'historique
# Le Two-Tower hybride doit surtout aider les utilisateurs au **petit historique** : c'est là que les features compensent la sparsité.

# %%
E = enc["global_cutoff"]
n_hist = np.asarray(E["B"][E["test_uidx"]].sum(1)).ravel()
bucket = pd.cut(n_hist, [0, 1, 3, 10_000], labels=["1 cours", "2-3 cours", "4+ cours"])
item_cnt = np.asarray(E["B"].sum(0)).ravel()
rare = pd.Series(item_cnt[E["target"]] <= np.percentile(item_cnt, 50)).map({True: "cible peu populaire", False: "cible populaire"})
show = ["Popularity", "Item-Based CF", "Two-Tower ID seul", "Two-Tower features seules", "Two-Tower hybride", final]
cold = pd.concat({
    "Longueur d'historique": pd.DataFrame({m: pu_main[m]["ndcg"].groupby(bucket.astype(str)).mean() for m in show}),
    "Popularité de la cible": pd.DataFrame({m: pu_main[m]["ndcg"].groupby(rare.values).mean() for m in show})})
cold["utilisateurs"] = list(pd.Series(bucket.astype(str)).value_counts().reindex(cold.loc["Longueur d'historique"].index)) + \
                       list(rare.value_counts().reindex(cold.loc["Popularité de la cible"].index))
print("nDCG@10 par segment"); display(cold.round(4)); cold.to_csv(os.path.join(OUT_DIR, "segments_coldstart.csv"))

# %% [markdown]
# ## 11. Benchmark ANN (cœur de la Piste 2)
# Deux échelles :
# 1. **Catalogue réel (623 cours)** : la recherche exacte suffit. On vérifie que les index ANN ne dégradent pas le rappel.
# 2. **Montée en charge simulée (100 000 cours)** : chaque cours est dupliqué avec un bruit gaussien, puis re-normalisé. On mesure le gain de latence des index approximatifs. C'est un test de scalabilité, pas de pertinence.

# %% include ANN

# %%
U, V = tt_scores["Two-Tower hybride"]
Q = U[np.random.default_rng(0).choice(len(U), min(2000, len(U)), replace=False)]
ann_small = ann_benchmark(V, Q, K)
rng = np.random.default_rng(1)
N_BIG = 20_000 if QUICK else 100_000
Vbig = V[rng.integers(0, len(V), N_BIG)] + rng.normal(0, 0.15, (N_BIG, V.shape[1])).astype(np.float32)
Vbig /= np.linalg.norm(Vbig, axis=1, keepdims=True)
ann_big = ann_benchmark(Vbig.astype(np.float32), Q[:1000], K, n_latency=300)
ann_df = pd.concat([ann_small, ann_big], ignore_index=True)
display(ann_df.round(4)); ann_df.to_csv(os.path.join(OUT_DIR, "benchmark_ann.csv"), index=False)

fig, ax = plt.subplots(figsize=(8, 5))
for n, g in ann_big.groupby("Méthode"):
    ax.scatter(g["Latence P95 (ms)"], g[f"Rappel@{K} vs exact"], s=60); ax.annotate(n, (g["Latence P95 (ms)"].iloc[0], g[f"Rappel@{K} vs exact"].iloc[0]), fontsize=8)
ax.set_xscale("log"); ax.set_xlabel("Latence P95 d'une requête (ms, échelle log)"); ax.set_ylabel("Rappel@10 vs recherche exacte")
ax.set_title(f"Benchmark ANN — {N_BIG:,} cours simulés".replace(",", " ")); ax.grid(alpha=.3); plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "fig_ann.png"), dpi=160); plt.show()

# %% [markdown]
# ## 12. Latence de bout en bout du service (cible : P95 < 100 ms)
# On simule exactement le chemin de la plateforme : tour utilisateur en NumPy (sans PyTorch) → recherche ANN (FAISS HNSW) → score Item-CF → pondération → MMR.

# %%
import faiss
E = enc["global_cutoff"]; aux = base["global_cutoff"][1]
tower = export_user_tower(models["Two-Tower hybride"])
hnsw = faiss.IndexHNSWFlat(V.shape[1], 32, faiss.METRIC_INNER_PRODUCT); hnsw.add(V); hnsw.hnsw.efSearch = 64
lat = []
for r in np.random.default_rng(2).choice(len(E["test_uidx"]), 500, replace=False):
    t = time.perf_counter()
    row = E["B"][E["test_uidx"][r]]; hist = row.indices
    u = numpy_user_vector(tower, F[hist].mean(0), len(hist))
    _, cand_tt = hnsw.search(u[None].astype(np.float32), N_CAND + len(hist))
    cf = row @ aux["itemcf_sim"]
    tt_full = V @ u
    _ = hybrid_recommend(tt_full[None], np.asarray(cf).reshape(1, -1), row, content_sim, K, ALPHA, N_CAND, LAMBDA_MMR)
    lat.append((time.perf_counter() - t) * 1000)
lat_stats = {"P50 (ms)": float(np.percentile(lat, 50)), "P95 (ms)": float(np.percentile(lat, 95)), "max (ms)": float(np.max(lat))}
print("Latence de bout en bout :", {k: round(v, 2) for k, v in lat_stats.items()})

# %% [markdown]
# ## 13. Graphique de comparaison et export des artefacts de la plateforme

# %%
cols = [f"nDCG@{K}", f"MRR@{K}", f"Recall@{K}"]
ax = table_main[cols].plot(kind="barh", figsize=(9, 6)); ax.set_title("Coupure globale — pertinence au Top-10"); ax.grid(alpha=.3, axis="x")
plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, "fig_pertinence.png"), dpi=160); plt.show()
cols = [f"Coverage@{K}", f"ILD@{K}", "Gini exposition"]
ax = table_main[cols].plot(kind="barh", figsize=(9, 6)); ax.set_title("Coupure globale — couverture, diversité, concentration"); ax.grid(alpha=.3, axis="x")
plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, "fig_diversite.png"), dpi=160); plt.show()

# %%
# Modèle de production : ré-entraîné sur TOUTES les interactions (aucune évaluation n'est faite sur ce modèle).
if FINAL_REFIT:
    E_full = encode_split({"name": "full", "train": inter, "truth": {}, "cutoff": None}, catalog)
    F_full, sim_full, meta_full, X_full = build_item_features(catalog, inter)
    print("Ré-entraînement du modèle de production sur", len(inter), "interactions")
    prod_model, _ = train_two_tower(E_full, F_full, epochs=EPOCHS, seed=SEED, **variants["Two-Tower hybride"])
    Bt = E_full["B"].T.tocsr(); cooc = (Bt @ Bt.T).toarray().astype(np.float32); counts = np.asarray(E_full["B"].sum(0)).ravel()
    tr_prod = inter
else:
    E_full, F_full, sim_full, meta_full = enc["global_cutoff"], F, content_sim, item_meta
    prod_model = models["Two-Tower hybride"]; cooc, counts = base["global_cutoff"][1]["cooc"], base["global_cutoff"][1]["item_counts"]
    tr_prod = enc["global_cutoff"]["tr"]
with torch.no_grad():
    V_prod = prod_model.items(torch.tensor(F_full, device=next(prod_model.parameters()).device)).cpu().numpy().astype(np.float32)
tw = export_user_tower(prod_model)
np.savez(os.path.join(ART_DIR, "user_tower.npz"), **tw)
np.save(os.path.join(ART_DIR, "item_vectors.npy"), V_prod)
np.save(os.path.join(ART_DIR, "item_features.npy"), F_full)
np.save(os.path.join(ART_DIR, "content_sim.npy"), sim_full)
np.save(os.path.join(ART_DIR, "cooc.npy"), cooc)
np.save(os.path.join(ART_DIR, "item_counts.npy"), counts.astype(np.float32))
meta_full.to_csv(os.path.join(ART_DIR, "items.csv"), index=False)

# Échantillon offline pour la courbe λ en direct dans le tableau de bord (tour sans identifiant, comme en cold-start)
E = enc["global_cutoff"]; rs = np.random.default_rng(3).choice(len(E["test_uidx"]), min(800, len(E["test_uidx"])), replace=False)
sample = [{"history": E["B"][E["test_uidx"][r]].indices.tolist(), "target": int(E["target"][r])} for r in rs]
json.dump(sample, open(os.path.join(ART_DIR, "eval_sample.json"), "w"))

rating_hist = tr_prod["rating"].round().value_counts(normalize=True).reindex([1, 2, 3, 4, 5], fill_value=0).tolist()
pop_share = (counts / counts.sum()).tolist()
config = {"model_version": time.strftime("hybrid-%Y%m%d-%H%M"), "alpha": ALPHA, "lambda_mmr": LAMBDA_MMR, "n_cand": N_CAND,
          "k": K, "tau": float(tw["tau"]), "protocol_eval": "global_cutoff", "cutoff": enc["global_cutoff"]["cutoff"],
          "final_refit": FINAL_REFIT, "themes": THEME_NAMES, "synthetic_data": DATA_SOURCE != "coursera"}
json.dump(config, open(os.path.join(ART_DIR, "config.json"), "w"), ensure_ascii=False, indent=2)
json.dump({"rating_hist": rating_hist, "item_pop_share": pop_share,
           "hist_len_mean": float(np.asarray(E_full["B"].sum(1)).mean())}, open(os.path.join(ART_DIR, "train_stats.json"), "w"))
offline = {"protocole_principal": table_main.round(5).reset_index().rename(columns={"index": "Modèle"}).to_dict("records"),
           "protocole_leave_last": table_ll.round(5).reset_index().rename(columns={"index": "Modèle"}).to_dict("records"),
           "tests": tests.round(5).to_dict("records"), "lambda": lam_df.round(5).reset_index().to_dict("records"),
           "ann": ann_df.round(4).to_dict("records"), "latence_bout_en_bout": lat_stats, "donnees": data_stats,
           "protocoles": {k: {"cutoff": E["cutoff"], "train": len(E["tr"]), "test_users": len(E["test_users"])} for k, E in enc.items()}}
json.dump(offline, open(os.path.join(ART_DIR, "offline_metrics.json"), "w"), ensure_ascii=False, indent=2, default=float)

# Vérification : la tour NumPy reproduit la tour PyTorch (partie features)
with torch.no_grad():
    h, n = user_history_features(E_full["B"], F_full, np.arange(5))
    pm = prod_model; was = pm.use_id; pm.use_id = False
    dev = next(pm.parameters()).device
    ref = pm.users(torch.tensor(h, device=dev), torch.tensor(n, device=dev), torch.zeros(5, dtype=torch.long, device=dev)).cpu().numpy(); pm.use_id = was
np.testing.assert_allclose(ref, np.stack([numpy_user_vector(tw, h[i], n[i]) for i in range(5)]), atol=1e-4)
import shutil
zip_path = shutil.make_archive(os.path.join(OUT_DIR, "platform_artifacts"), "zip", ART_DIR)
print("Artefacts exportés :", sorted(os.listdir(ART_DIR))); print("Archive :", zip_path)

# %% [markdown]
# ## 14. Lecture des résultats (à reporter dans le rapport)
# Les tableaux ci-dessus contiennent les **valeurs réelles**. Points d'interprétation :
# * **Hybridation** : l'ablation (ID seul / features seules / hybride) et le segment « 1 cours d'historique » montrent ce que les features apportent face à la sparsité et au cold-start.
# * **Weighted** : le mélange avec Item-CF combine la force de la co-occurrence (meilleure baseline) avec la généralisation du Two-Tower. Le test de McNemar indique si l'écart avec Item-CF est significatif.
# * **MMR** : la courbe λ quantifie le coût en nDCG de chaque gain de diversité thématique (ILD de contenu). λ = 0,7 est un compromis fixé a priori.
# * **ANN** : avec 623 cours, la recherche exacte est déjà sous la milliseconde. L'intérêt de HNSW et IVF apparaît à 100 000 cours, avec un rappel proche de 1.
# * **Limites** : identifiants `reviewers` non uniques (homonymies), avis déclaratifs (une note n'est pas un apprentissage), détection de langue et de thèmes heuristique, catalogue anglophone à plus de 85 %.
