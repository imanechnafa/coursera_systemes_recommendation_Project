# Migration de SQLite vers Neon PostgreSQL

## Architecture

Avant : FastAPI écrit les utilisateurs, interactions, expositions, journaux, paramètres et résultats ETL dans `platform.db`. Le disque d'un service Render Free étant éphémère, cette base locale peut disparaître au redémarrage.

Après : FastAPI utilise PostgreSQL via psycopg 3 et la variable `DATABASE_URL`. Neon héberge la base hors du conteneur Render. Le modèle Two-Tower, FAISS, MMR, les routes et les interfaces ne changent pas.

Le pool psycopg est borné à cinq connexions et se reconnecte après les interruptions réseau. Les tables sont créées avec `CREATE TABLE IF NOT EXISTS` au démarrage. Les appels d'écriture sont transactionnels. L'URL de la base et le mot de passe ne sont jamais écrits dans le dépôt.

## Fichiers modifiés

- `platform/app/store.py` : schéma PostgreSQL, pool psycopg, paramètres `%s`, écritures et lecture.
- `platform/app/main.py` : `DATABASE_URL` et `ADMIN_TOKEN` obligatoires, contrôle DB dans `/health`, fermeture du pool.
- `platform/app/metrics.py` et `platform/app/etl.py` : paramètres PostgreSQL et identifiant `RETURNING`.
- `platform/scripts/migrate_sqlite_to_neon.py` : transfert SQLite en lecture seule, rapport par table, vérification des comptes et synchronisation des séquences.
- `platform/tests/test_postgres_persistence.py` : tests d'intégration PostgreSQL.
- `platform/requirements.txt` et `platform/Dockerfile` : psycopg 3 et suppression du chemin DB local.
- `README.md` : instructions de déploiement mises à jour.

## Schéma

Les huit tables sont conservées : `users`, `interactions`, `exposures`, `request_log`, `feature_store`, `etl_runs`, `settings` et `deletion_log`. Leurs colonnes, clés primaires, valeurs nulles, identifiants et index SQLite sont conservés. Le schéma SQLite d'origine ne définissait pas de clés étrangères; la migration ne crée donc pas de contrainte nouvelle. Les identifiants auto-incrémentés sont des colonnes PostgreSQL `IDENTITY`.

`store.q()` et `store.x()` restent les méthodes de lecture et d'écriture utilisées par l'application. Les méthodes métier (`create_user`, `add_interaction`, `add_exposure`, `user_interactions`, `reset_history`, `delete_user`, settings et feature store) sont conservées.

## Tests locaux

Les tests d'intégration utilisent exclusivement `TEST_DATABASE_URL`, qui doit viser une base PostgreSQL **dédiée aux tests**, dont le nom contient `test`. Ils ne lisent jamais `DATABASE_URL` pour les tests et refusent un nom de base qui ne respecte pas cette règle. Le test de migration crée puis supprime uniquement un schéma temporaire `migration_test_*` dans cette base de test.

Depuis `platform`, dans PowerShell :

```powershell
..\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:TEST_DATABASE_URL = Read-Host "URL PostgreSQL locale de la base dédiée aux tests"
..\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Ne fournissez jamais l'URL Neon de production à `TEST_DATABASE_URL`. Les tests couvrent le pool et les écritures après réouverture, les interactions/expositions, les upserts, la remise à zéro, les identifiants, la migration avec identifiants existants, la synchronisation des séquences, la détection d'une cible non vide, l'API feedback, le tableau de bord, l'export et une requête de recommandations.

## Créer et configurer Neon

1. Créez un projet PostgreSQL dans Neon et choisissez une région proche de Render.
2. Créez/choisissez une base et un rôle applicatif.
3. Copiez l'URL de connexion **poolée** fournie par Neon. Elle commence par `postgresql://` et doit conserver les paramètres SSL fournis (par exemple `sslmode=require`).
4. Ne publiez pas cette URL : elle contient un mot de passe.

## Migrer une ancienne base SQLite

La migration ne modifie jamais le fichier SQLite source. Faites d'abord une copie de sauvegarde de ce fichier. Le fichier local du dépôt se trouve habituellement dans `platform/data/platform.db`; il n'est pas nécessairement la base qui se trouvait dans le conteneur Render.

À partir du dossier `platform`, fournissez `DATABASE_URL` à votre session locale sans l'ajouter à un fichier versionné, puis lancez :

```powershell
..\.venv\Scripts\python.exe -m scripts.migrate_sqlite_to_neon --sqlite .\data\platform.db
```

La cible doit être vide. Le script crée le schéma s'il manque, transfère les huit tables dans une transaction, conserve les clés et valeurs nulles, synchronise les séquences d'identifiants et affiche les nombres de lignes comparés. Si une table cible contient déjà des lignes, le script s'arrête sans écraser ni fusionner de données.

Après une migration réussie, vérifiez les comptes sans refaire la copie :

```powershell
..\.venv\Scripts\python.exe -m scripts.migrate_sqlite_to_neon --sqlite .\data\platform.db --verify-only
```

`--verify-only` n'ajoute ni ne modifie les données. N'exécutez pas deux migrations vers la même base remplie; utilisez la vérification pour contrôler la première.

### Limite des anciennes données Render Free

Le script a besoin d'un fichier `.db` SQLite accessible localement. Il ne peut pas récupérer un fichier qui existait uniquement sur le disque éphémère Render. L'endpoint d'export actuel produit une archive CSV pseudonymisée, pas une base SQLite importable. Si l'ancienne base du conteneur n'a jamais été sauvegardée et n'est plus accessible, ses données ne peuvent pas être reconstituées par cette migration; les nouvelles données seront persistantes une fois Neon configuré.

## Déployer sur Render Free

1. Poussez les modifications du projet vers le dépôt connecté au service Render.
2. Dans Render > service > **Environment**, ajoutez :
   - `DATABASE_URL` : l'URL poolée Neon avec paramètres SSL.
   - `ADMIN_TOKEN` : un secret administrateur aléatoire, différent de `change-me`.
3. Choisissez **Save, rebuild, and deploy**.
4. Vérifiez `https://<votre-service>.onrender.com/health`. Un statut HTTP 200 indique que l'API et la base répondent; en l'absence de connexion, le service ne démarre pas normalement.
5. Ouvrez `/admin`, connectez-vous avec `ADMIN_TOKEN`, créez un utilisateur étudiant de test et envoyez une interaction.
6. Vérifiez le compteur **Interactions**, redémarrez ou redéployez le service, puis vérifiez à nouveau le compteur et l'historique du même code étudiant.

Neon n'est pas connecté à Render tant que vous n'avez pas ajouté `DATABASE_URL` dans les variables Render. Sans cette variable ou sans `ADMIN_TOKEN`, l'application échoue volontairement au démarrage; elle ne revient pas silencieusement à SQLite.

## Sauvegarde et restauration

- Conservez une copie intacte de chaque base SQLite source.
- Pour les données Neon, créez périodiquement une sauvegarde avec `pg_dump` ou utilisez les outils de sauvegarde/restauration disponibles dans votre projet Neon. Vérifiez les limites et la rétention associées à votre offre.
- L'export pseudonymisé `/admin/export` est une archive CSV utile pour l'analyse et le ré-entraînement, mais n'est pas un instantané PostgreSQL restaurable.
- Avant une restauration, utilisez une base Neon séparée et vérifiez les nombres de lignes. N'écrasez pas la base active sans sauvegarde et procédure de bascule validées.
