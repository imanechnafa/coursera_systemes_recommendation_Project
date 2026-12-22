# Système de recommandation éducatif hybride — Piste 2 (Two-Tower + ANN)
Mini-projet M2 SIE — ENS Meknès — Coursera Reviews

## Contenu du dépôt

```
notebooks/
  01_Data_Exploration_Coursera.ipynb        (existant) analyse exploratoire, sparsité
  02_Baselines_Coursera.ipynb               (existant) Popularity, Item-CF, SVD, TF-IDF
  03 … 08                                   (existants) première version Two-Tower ID seul, MMR, API Colab, démo
  09_Pipeline_Hybride_Complet.ipynb         NOUVEAU — protocole unique et définitif :
                                              split temporel strict, baselines, Two-Tower hybride (ablation),
                                              pondération + MMR, tests statistiques, cold-start, benchmark ANN,
                                              latence, export des artefacts de la plateforme
src/recsys_core.py                          code du notebook 09 (source unique, aussi utilisé par la plateforme)
scripts/09_src.py + scripts/build_notebook.py  génèrent le .ipynb à partir de src/recsys_core.py
platform/                                   plateforme déployable (FastAPI + front + tableau de bord admin)
  app/main.py        API REST : /recommend/{user_id}, /feedback, /admin/metrics, ETL, λ, export, droits 09-08
  app/engine.py      couche modèle : tour utilisateur NumPy, index FAISS HNSW, Item-CF, MMR, explications
  app/store.py       entrepôt SQLite : interactions, expositions, journaux, feature store versionné, ETL
  app/etl.py         ETL + ré-entraînement incrémental (co-occurrences, popularité, biais appris en ligne)
  app/metrics.py     tous les indicateurs du tableau de bord (classement, A/B, diversité, éducatif, équité, dérive)
  app/static/        interface étudiant (index.html) et tableau de bord admin (admin.html)
  scripts/simulate_agents.py   agents simulés (données marquées « synthetic », rapportées séparément)
  scripts/retrain_full.py      ré-entraînement complet PyTorch avec les interactions réelles TN/TA
  Dockerfile, requirements.txt
scripts/make_synthetic_coursera.py          faux dataset au format Kaggle (tests uniquement, sans valeur scientifique)
```

## Étapes (dans l'ordre)

### 1. Exécuter le notebook 09 sur Colab (≈ 20 à 40 min)
1. Ouvrir `notebooks/09_Pipeline_Hybride_Complet.ipynb` dans Colab (Exécution > Modifier le type d'exécution > GPU T4 : facultatif, mais plus rapide).
2. Décommenter la ligne `!pip -q install kagglehub faiss-cpu annoy` de la première cellule de code.
3. Exécution > Tout exécuter. Autoriser l'accès à Google Drive.
4. Résultats dans `MyDrive/SR_Coursera/hybrid_results/` : tableaux CSV, figures PNG et **`platform_artifacts.zip`**.

### 2. Préparer la plateforme
```bash
cd platform
unzip /chemin/vers/platform_artifacts.zip -d artifacts/
pip install -r requirements.txt
ADMIN_TOKEN="un-secret-long" uvicorn app.main:app --port 8000
```
- Interface étudiant : http://localhost:8000/ · Tableau de bord : http://localhost:8000/admin
- Vérifier que le bandeau orange « artefacts SYNTHÉTIQUES » n'apparaît **pas** : sinon, ce sont les artefacts de test et non ceux de Coursera.

### 3. Mettre en ligne (Hugging Face Spaces, gratuit, sans carte bancaire)
1. Créer un compte sur huggingface.co, puis New Space > SDK **Docker** > Blank > Public.
2. Envoyer le contenu du dossier `platform/` (artefacts compris) dans le dépôt du Space. Ajouter en tête du `README.md` du Space :
   ```
   ---
   title: Reco M2 SIE
   sdk: docker
   app_port: 7860
   ---
   ```
3. Settings > Variables and secrets : ajouter le secret `ADMIN_TOKEN`.
4. L'adresse publique a la forme `https://<compte>-<space>.hf.space`.

**Persistance :** sur l'offre gratuite, le disque est effacé à chaque redémarrage du Space. Télécharger l'export depuis le tableau de bord (« Exporter les données pseudonymisées ») au moins une fois par jour, et **avant** toute modification du Space. Alternative : Render (Web Service Docker), avec les mêmes contraintes sur l'offre gratuite.

### 4. Collecte terrain (objectif : 20 à 30 étudiants, 150 à 250 interactions)
- Diffuser le lien aux promotions TN et TA avec une consigne courte : « 10 minutes : créez votre profil, ouvrez 3 cours recommandés, notez-les, notez aussi des cours déjà suivis dans l'onglet Explorer ».
- Les étudiants ne donnent aucun nom : ils reçoivent un code `SIE-XXXX-XXXX`.
- L'ETL tourne toutes les 30 minutes (bouton manuel dans le tableau de bord).

### 5. Ré-entraînement complet avec les données réelles (facultatif, la veille du dépôt)
```bash
pip install -r requirements-retrain.txt
python scripts/retrain_full.py --coursera <dossier CSV Kaggle> --export export_pseudonymise.zip --out artifacts_v2
```

## Démonstration (5 min de soutenance)
1. Parcours étudiant : consentement → cohorte + thèmes → recommandations expliquées → ouvrir, noter, terminer.
2. Tableau de bord : nouvelles interactions en direct, ligne A/B, latence P95.
3. Faire glisser λ de 0,7 à 0,3, puis Appliquer : actualiser la page étudiant et montrer une liste plus diversifiée (ILD).
4. Lancer l'ETL : la version du modèle passe à `+etlN` et la perte d'entraînement s'affiche.
5. Montrer « Mes données » → Réinitialiser l'historique (Loi 09-08).

Pour une démo hors connexion : `python scripts/simulate_agents.py --url http://localhost:8000 --token <ADMIN_TOKEN> --agents 30`, puis choisir « Agents simulés » dans le tableau de bord. Préciser à l'oral que ce sont des données simulées.
