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
  app/store.py       entrepôt PostgreSQL : interactions, expositions, journaux, feature store versionné, ETL
  app/etl.py         ETL PostgreSQL + ré-entraînement incrémental (co-occurrences, popularité, biais appris en ligne)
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
export DATABASE_URL="postgresql://... (Neon, sslmode=require)"
export ADMIN_TOKEN="un-secret-long"
uvicorn app.main:app --port 8000
```
- Interface étudiant : http://localhost:8000/ · Tableau de bord : http://localhost:8000/admin
- Vérifier que le bandeau orange « artefacts SYNTHÉTIQUES » n'apparaît **pas** : sinon, ce sont les artefacts de test et non ceux de Coursera.

### 3. Mettre en ligne gratuitement avec Render et Neon
1. Créer une base PostgreSQL Neon et copier son URL de connexion poolée (`postgresql://...`, SSL activé).
2. Dans Render > service > **Environment**, ajouter `DATABASE_URL` avec cette URL et `ADMIN_TOKEN` avec un secret administrateur aléatoire. Ne pas enregistrer ces valeurs dans Git.
3. Déployer. L'application crée idempotemment les tables PostgreSQL au démarrage. Vérifier `/health`, puis la page `/admin`.
4. Pour reprendre une base SQLite locale, suivre [NEON_MIGRATION_GUIDE.md](./NEON_MIGRATION_GUIDE.md) et migrer vers une base Neon vide avant d'envoyer le trafic Render.

Render Free a un système de fichiers éphémère, mais la base Neon conserve les données hors du service Render. L'application refuse de démarrer sans `DATABASE_URL` PostgreSQL ou sans `ADMIN_TOKEN` explicite.

**Données Render Free déjà collectées :** elles ne sont récupérables que si le fichier SQLite correspondant existe encore ou si une sauvegarde a été faite. Le fichier `platform/data/platform.db` local n'est pas automatiquement celui du conteneur Render. L'export pseudonymisé du tableau de bord est une archive CSV, pas un fichier SQLite importable par le script de migration.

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
