"""Couche de persistance (SQLite) : entrepôt de traces, journaux, feature store versionné.

Tables
  users          : comptes PSEUDONYMES (code aléatoire, aucun nom ni e-mail), cohorte TN/TA, bras A/B, consentement
  interactions   : événements horodatés (clic, temps de consultation, note, complétion, auto-évaluation, satisfaction…)
  exposures      : listes servies (journal d'exposition) avec bras, version du modèle, lambda, latence
  request_log    : temps de réponse de chaque appel d'API (monitoring)
  feature_store  : profils utilisateurs et descripteurs d'items versionnés par exécution ETL
  etl_runs       : historique des cycles ETL / ré-entraînement
  settings       : paramètres modifiables en direct (lambda MMR…)
  deletion_log   : trace ANONYME des suppressions (date, nombre de lignes), pour l'audit Loi 09-08
"""
import json, os, sqlite3, threading, time, uuid
from contextlib import contextmanager

SCHEMA = """
CREATE TABLE IF NOT EXISTS users(
  user_id TEXT PRIMARY KEY, cohort TEXT, arm TEXT, themes TEXT, consent_version TEXT,
  consent_at TEXT, created_at TEXT, source TEXT DEFAULT 'real');
CREATE TABLE IF NOT EXISTS interactions(
  id INTEGER PRIMARY KEY AUTOINCREMENT, user_id TEXT, course_idx INTEGER, type TEXT, value REAL,
  exposure_id TEXT, position INTEGER, ts REAL, source TEXT DEFAULT 'real');
CREATE INDEX IF NOT EXISTS ix_inter_user ON interactions(user_id);
CREATE INDEX IF NOT EXISTS ix_inter_ts ON interactions(ts);
CREATE TABLE IF NOT EXISTS exposures(
  exposure_id TEXT PRIMARY KEY, user_id TEXT, arm TEXT, model_version TEXT, lam REAL, items TEXT,
  latency_ms REAL, ts REAL, source TEXT DEFAULT 'real', cached INTEGER DEFAULT 0);
CREATE INDEX IF NOT EXISTS ix_expo_user ON exposures(user_id);
CREATE TABLE IF NOT EXISTS request_log(
  id INTEGER PRIMARY KEY AUTOINCREMENT, endpoint TEXT, status INTEGER, latency_ms REAL, ts REAL);
CREATE TABLE IF NOT EXISTS feature_store(
  entity_type TEXT, entity_id TEXT, version INTEGER, features TEXT, updated_at REAL,
  PRIMARY KEY(entity_type, entity_id, version));
CREATE TABLE IF NOT EXISTS etl_runs(
  run_id INTEGER PRIMARY KEY AUTOINCREMENT, started_at REAL, finished_at REAL, status TEXT,
  n_interactions INTEGER, model_version TEXT, details TEXT);
CREATE TABLE IF NOT EXISTS settings(key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS deletion_log(ts REAL, kind TEXT, n_rows INTEGER);
"""

INTERACTION_TYPES = {"click", "dwell", "rating", "complete", "not_interested", "quiz_pre", "quiz_post", "satisfaction"}


class Store:
    def __init__(self, path):
        self.path = path
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self._lock = threading.Lock()
        with self.conn() as c:
            c.executescript(SCHEMA)

    @contextmanager
    def conn(self):
        c = sqlite3.connect(self.path, timeout=30, check_same_thread=False)
        c.row_factory = sqlite3.Row
        c.execute("PRAGMA journal_mode=WAL")
        try:
            yield c
            c.commit()
        finally:
            c.close()

    def q(self, sql, args=()):
        with self.conn() as c:
            return [dict(r) for r in c.execute(sql, args).fetchall()]

    def x(self, sql, args=()):
        with self._lock, self.conn() as c:
            cur = c.execute(sql, args)
            return cur.rowcount, cur.lastrowid

    # ---- utilisateurs -------------------------------------------------------
    def new_user_code(self):
        alphabet = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"  # sans caractères ambigus (0/O, 1/I)
        while True:
            raw = uuid.uuid4().int
            code = "SIE-" + "".join(alphabet[(raw >> (5 * i)) & 31] for i in range(4)) + "-" + \
                   "".join(alphabet[(raw >> (5 * i + 40)) & 31] for i in range(4))
            if not self.get_user(code):
                return code

    def create_user(self, cohort, themes, consent_version, arm, source="real"):
        uid = self.new_user_code(); now = time.strftime("%Y-%m-%dT%H:%M:%S")
        self.x("INSERT INTO users VALUES(?,?,?,?,?,?,?,?)",
               (uid, cohort, arm, json.dumps(themes, ensure_ascii=False), consent_version, now, now, source))
        return uid

    def get_user(self, uid):
        r = self.q("SELECT * FROM users WHERE user_id=?", (uid,))
        if not r:
            return None
        r[0]["themes"] = json.loads(r[0]["themes"] or "[]")
        return r[0]

    def update_themes(self, uid, themes):
        self.x("UPDATE users SET themes=? WHERE user_id=?", (json.dumps(themes, ensure_ascii=False), uid))

    # ---- événements ---------------------------------------------------------
    def add_interaction(self, uid, course_idx, type_, value, exposure_id, position, source):
        assert type_ in INTERACTION_TYPES
        self.x("INSERT INTO interactions(user_id,course_idx,type,value,exposure_id,position,ts,source) VALUES(?,?,?,?,?,?,?,?)",
               (uid, course_idx, type_, value, exposure_id, position, time.time(), source))

    def user_interactions(self, uid):
        return self.q("SELECT course_idx,type,value,ts,exposure_id FROM interactions WHERE user_id=? ORDER BY ts", (uid,))

    def add_exposure(self, uid, arm, model_version, lam, items, latency_ms, source, cached):
        eid = uuid.uuid4().hex[:16]
        self.x("INSERT INTO exposures VALUES(?,?,?,?,?,?,?,?,?,?)",
               (eid, uid, arm, model_version, lam, json.dumps(items), latency_ms, time.time(), source, int(cached)))
        return eid

    def log_request(self, endpoint, status, latency_ms):
        self.x("INSERT INTO request_log(endpoint,status,latency_ms,ts) VALUES(?,?,?,?)", (endpoint, status, latency_ms, time.time()))

    # ---- droits des personnes (Loi 09-08) ------------------------------------
    def reset_history(self, uid):
        n1, _ = self.x("DELETE FROM interactions WHERE user_id=?", (uid,))
        n2, _ = self.x("DELETE FROM exposures WHERE user_id=?", (uid,))
        n3, _ = self.x("DELETE FROM feature_store WHERE entity_type='user' AND entity_id=?", (uid,))
        self.x("INSERT INTO deletion_log VALUES(?,?,?)", (time.time(), "reset_history", n1 + n2 + n3))
        return n1 + n2 + n3

    def delete_user(self, uid):
        n = self.reset_history(uid)
        m, _ = self.x("DELETE FROM users WHERE user_id=?", (uid,))
        self.x("INSERT INTO deletion_log VALUES(?,?,?)", (time.time(), "delete_account", m))
        return n + m

    # ---- paramètres et feature store ----------------------------------------
    def get_setting(self, key, default=None):
        r = self.q("SELECT value FROM settings WHERE key=?", (key,))
        return json.loads(r[0]["value"]) if r else default

    def set_setting(self, key, value):
        self.x("INSERT INTO settings VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value", (key, json.dumps(value)))

    def put_features(self, entity_type, entity_id, version, features):
        self.x("INSERT OR REPLACE INTO feature_store VALUES(?,?,?,?,?)",
               (entity_type, entity_id, version, json.dumps(features, ensure_ascii=False), time.time()))

    def latest_features(self, entity_type, entity_id):
        r = self.q("SELECT features, version FROM feature_store WHERE entity_type=? AND entity_id=? ORDER BY version DESC LIMIT 1",
                   (entity_type, entity_id))
        return (json.loads(r[0]["features"]), r[0]["version"]) if r else (None, None)
