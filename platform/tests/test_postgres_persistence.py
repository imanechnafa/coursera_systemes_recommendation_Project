import json
import os
import sqlite3
import tempfile
import unittest
import uuid
import zipfile
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

import psycopg
from psycopg import sql
from psycopg.conninfo import conninfo_to_dict, make_conninfo
from psycopg.rows import dict_row

from app.store import Store
from scripts.migrate_sqlite_to_neon import TABLES, migrate_sqlite

TEST_DATABASE_URL = os.environ.get("TEST_DATABASE_URL")
if TEST_DATABASE_URL:
    TEST_DATABASE_NAME = conninfo_to_dict(TEST_DATABASE_URL).get("dbname", "")
    if "test" not in TEST_DATABASE_NAME.lower():
        raise RuntimeError("TEST_DATABASE_URL must point to a dedicated database with 'test' in its name.")


SQLITE_SCHEMA = """
CREATE TABLE users(user_id TEXT PRIMARY KEY, cohort TEXT, arm TEXT, themes TEXT, consent_version TEXT,
  consent_at TEXT, created_at TEXT, source TEXT DEFAULT 'real');
CREATE TABLE interactions(id INTEGER PRIMARY KEY AUTOINCREMENT, user_id TEXT, course_idx INTEGER, type TEXT,
  value REAL, exposure_id TEXT, position INTEGER, ts REAL, source TEXT DEFAULT 'real');
CREATE INDEX ix_inter_user ON interactions(user_id);
CREATE INDEX ix_inter_ts ON interactions(ts);
CREATE TABLE exposures(exposure_id TEXT PRIMARY KEY, user_id TEXT, arm TEXT, model_version TEXT, lam REAL,
  items TEXT, latency_ms REAL, ts REAL, source TEXT DEFAULT 'real', cached INTEGER DEFAULT 0);
CREATE INDEX ix_expo_user ON exposures(user_id);
CREATE TABLE request_log(id INTEGER PRIMARY KEY AUTOINCREMENT, endpoint TEXT, status INTEGER, latency_ms REAL, ts REAL);
CREATE TABLE feature_store(entity_type TEXT, entity_id TEXT, version INTEGER, features TEXT, updated_at REAL,
  PRIMARY KEY(entity_type, entity_id, version));
CREATE TABLE etl_runs(run_id INTEGER PRIMARY KEY AUTOINCREMENT, started_at REAL, finished_at REAL, status TEXT,
  n_interactions INTEGER, model_version TEXT, details TEXT);
CREATE TABLE settings(key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE deletion_log(ts REAL, kind TEXT, n_rows INTEGER);
"""


@unittest.skipUnless(TEST_DATABASE_URL, "Set TEST_DATABASE_URL to a dedicated local PostgreSQL test database.")
class PostgresStoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.store = Store(TEST_DATABASE_URL)

    @classmethod
    def tearDownClass(cls):
        cls.store.close()

    def setUp(self):
        self.uid = self.store.create_user("TN", ["test"], "test-v1", "A")

    def tearDown(self):
        self.store.delete_user(self.uid)

    def test_interactions_exposures_and_user_survive_new_store_pool(self):
        exposure_id = self.store.add_exposure(self.uid, "A", "test-model", 0.7, [1, 2], 4.2, "real", False)
        self.store.add_interaction(self.uid, 1, "click", None, exposure_id, 0, "real")

        reopened = Store(TEST_DATABASE_URL)
        try:
            self.assertEqual(self.store.get_user(self.uid)["user_id"], reopened.get_user(self.uid)["user_id"])
            self.assertEqual(reopened.user_interactions(self.uid)[0]["exposure_id"], exposure_id)
            self.assertEqual(
                reopened.q("SELECT items FROM exposures WHERE exposure_id=%s", (exposure_id,))[0]["items"],
                "[1, 2]",
            )
        finally:
            reopened.close()

    def test_upserts_and_identity_returning(self):
        self.store.put_features("user", self.uid, 1, {"events": 1})
        self.store.put_features("user", self.uid, 1, {"events": 2})
        self.assertEqual(self.store.latest_features("user", self.uid), ({"events": 2}, 1))

        key = "test-" + uuid.uuid4().hex
        self.store.set_setting(key, {"enabled": True})
        self.store.set_setting(key, {"enabled": False})
        self.assertEqual(self.store.get_setting(key), {"enabled": False})
        self.store.x("DELETE FROM settings WHERE key=%s", (key,))

        _, run_id = self.store.x(
            "INSERT INTO etl_runs(started_at,status) VALUES(%s,%s) RETURNING run_id",
            (1.0, "test"),
        )
        self.assertIsInstance(run_id, int)
        self.store.x("DELETE FROM etl_runs WHERE run_id=%s", (run_id,))

    def test_history_reset_and_account_delete_are_persisted(self):
        self.store.add_exposure(self.uid, "A", "test-model", 0.7, [1], 1.0, "real", False)
        self.store.add_interaction(self.uid, 1, "rating", 5, None, None, "real")
        self.store.put_features("user", self.uid, 1, {"positive": 1})
        self.assertGreaterEqual(self.store.reset_history(self.uid), 3)
        self.assertEqual(self.store.user_interactions(self.uid), [])
        self.assertIsNone(self.store.latest_features("user", self.uid)[0])

    def test_history_reset_rolls_back_if_a_later_delete_fails(self):
        self.store.add_interaction(self.uid, 1, "click", None, None, None, "real")
        execute = Store._execute
        calls = 0

        def fail_after_first_delete(conn, statement, args=()):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise RuntimeError("simulated database failure")
            return execute(conn, statement, args)

        with patch.object(self.store, "_execute", side_effect=fail_after_first_delete):
            with self.assertRaisesRegex(RuntimeError, "simulated database failure"):
                self.store.reset_history(self.uid)

        self.assertEqual(len(self.store.user_interactions(self.uid)), 1)


@unittest.skipUnless(TEST_DATABASE_URL, "Set TEST_DATABASE_URL to a dedicated local PostgreSQL test database.")
class SQLiteMigrationTests(unittest.TestCase):
    def test_migrate_preserves_rows_ids_and_refuses_nonempty_target(self):
        schema = "migration_test_" + uuid.uuid4().hex
        with tempfile.TemporaryDirectory() as tmp:
            source_path = Path(tmp) / "source.db"
            source = sqlite3.connect(source_path)
            source.executescript(SQLITE_SCHEMA)
            source.execute(
                "INSERT INTO users VALUES(?,?,?,?,?,?,?,?)",
                ("SIE-TEST-0001", "TN", "A", '["Python"]', "v1", "2026-01-01", "2026-01-01", "real"),
            )
            source.execute(
                "INSERT INTO interactions VALUES(?,?,?,?,?,?,?,?,?)",
                (7, "SIE-TEST-0001", 3, "rating", 5.0, None, None, 1.0, "real"),
            )
            source.execute(
                "INSERT INTO exposures VALUES(?,?,?,?,?,?,?,?,?,?)",
                ("expo-test", "SIE-TEST-0001", "A", "v1", 0.7, "[3]", 2.5, 1.0, "real", 0),
            )
            source.execute("INSERT INTO request_log VALUES(?,?,?,?,?)", (11, "/recommend", 200, 2.5, 1.0))
            source.execute(
                "INSERT INTO feature_store VALUES(?,?,?,?,?)",
                ("user", "SIE-TEST-0001", 2, '{"n_events":1}', 1.0),
            )
            source.execute("INSERT INTO etl_runs VALUES(?,?,?,?,?,?,?)", (4, 1.0, 2.0, "success", 1, "v1", "{}"))
            source.execute("INSERT INTO settings VALUES(?,?)", ("lambda", "0.7"))
            source.execute("INSERT INTO deletion_log VALUES(?,?,?)", (3.0, "reset_history", 1))
            source.commit()
            source.close()

            with psycopg.connect(TEST_DATABASE_URL, row_factory=dict_row, prepare_threshold=None) as admin:
                admin.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
            dsn = make_conninfo(TEST_DATABASE_URL, options=f"-csearch_path={schema}")
            try:
                with psycopg.connect(dsn, row_factory=dict_row, prepare_threshold=None) as conn:
                    with conn.transaction():
                        report = migrate_sqlite(source_path, conn)
                    self.assertTrue(all(row["match"] for row in report.values()))
                    self.assertEqual(set(report), set(TABLES))
                    self.assertEqual(conn.execute("SELECT id FROM interactions").fetchone()["id"], 7)
                    self.assertEqual(conn.execute("SELECT user_id FROM users").fetchone()["user_id"], "SIE-TEST-0001")
                    with conn.transaction():
                        verified = migrate_sqlite(source_path, conn, verify_only=True)
                    self.assertTrue(all(row["match"] for row in verified.values()))
                    next_run = conn.execute(
                        "INSERT INTO etl_runs(started_at,status) VALUES(%s,%s) RETURNING run_id",
                        (4.0, "test"),
                    ).fetchone()["run_id"]
                    self.assertEqual(next_run, 5)
                    with self.assertRaisesRegex(RuntimeError, "base PostgreSQL n'est pas vide"):
                        with conn.transaction():
                            migrate_sqlite(source_path, conn)
                    self.assertEqual(conn.execute("SELECT COUNT(*) AS n FROM users").fetchone()["n"], 1)
            finally:
                with psycopg.connect(TEST_DATABASE_URL, row_factory=dict_row) as admin:
                    admin.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema)))


@unittest.skipUnless(TEST_DATABASE_URL, "Set TEST_DATABASE_URL to a dedicated local PostgreSQL test database.")
class ApiPersistenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ["DATABASE_URL"] = TEST_DATABASE_URL
        os.environ["ADMIN_TOKEN"] = "local-test-admin-token"
        from fastapi.testclient import TestClient
        from app.main import app, engine, store

        cls.TestClient = TestClient
        cls.app = app
        cls.engine = engine
        cls.store = store

    def test_feedback_health_dashboard_and_export_use_postgres(self):
        before = self.store.q("SELECT COUNT(*) AS n FROM interactions WHERE source='real'")[0]["n"]
        themes = [theme for theme in self.engine.theme_items if theme != "Autres"][:3]
        with self.TestClient(self.app) as client:
            self.assertEqual(client.get("/health").status_code, 200)
            registered = client.post(
                "/api/register",
                json={"consent": True, "cohort": "TN", "themes": themes},
            )
            self.assertEqual(registered.status_code, 200, registered.text)
            user_id = registered.json()["user_id"]
            recommendation = client.get(f"/recommend/{user_id}?k=5")
            self.assertEqual(recommendation.status_code, 200, recommendation.text)
            rec = recommendation.json()
            self.assertEqual(len(rec["items"]), 5)
            course_id = rec["items"][0]["course_id"]
            feedback = client.post(
                "/feedback",
                json={
                    "user_id": user_id,
                    "course_id": course_id,
                    "type": "rating",
                    "value": 5,
                    "exposure_id": rec["exposure_id"],
                    "position": 0,
                },
            )
            self.assertEqual(feedback.status_code, 200, feedback.text)
            self.assertEqual(len(self.store.user_interactions(user_id)), 1)
            history = client.get(f"/api/me/{user_id}")
            self.assertEqual(history.status_code, 200, history.text)
            self.assertEqual(history.json()["history"][0]["events"][0]["type"], "rating")

            dashboard = client.get("/admin/metrics", headers={"X-Admin-Token": "local-test-admin-token"})
            self.assertEqual(dashboard.status_code, 200, dashboard.text)
            self.assertEqual(dashboard.json()["kpi"]["interactions"], before + 1)

            export = client.get("/admin/export", headers={"X-Admin-Token": "local-test-admin-token"})
            self.assertEqual(export.status_code, 200, export.text)
            with zipfile.ZipFile(BytesIO(export.content)) as archive:
                self.assertIn("interactions.csv", archive.namelist())
                self.assertIn("users.csv", archive.namelist())
            self.store.delete_user(user_id)
