"""API REST (FastAPI) de la plateforme de recommandation éducative hybride — M2 SIE.

Points d'accès exigés par l'énoncé :
  GET  /recommend/{user_id}   Top-K personnalisé (cours vus exclus, cache Top-K, latence journalisée)
  POST /feedback              feedbacks explicites (note, auto-évaluation, satisfaction) et implicites (clic, temps, complétion)
  GET  /admin/metrics         indicateurs temps réel du tableau de bord (jeton administrateur)
Autres : inscription avec consentement (Loi 09-08), réinitialisation / suppression des données, catalogue,
ETL / ré-entraînement, réglage de lambda, export pseudonymisé, santé du service.
"""
import csv, hashlib, io, json, os, threading, time, zipfile
from contextlib import asynccontextmanager
from typing import List, Optional
from fastapi import FastAPI, HTTPException, Header, Query, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .engine import Engine
from .store import Store, INTERACTION_TYPES
from . import metrics as M
from .etl import run_etl

BASE = os.path.dirname(os.path.abspath(__file__))
ART_DIR = os.environ.get("ARTIFACT_DIR", os.path.join(BASE, "..", "artifacts"))
DATABASE_URL = os.environ.get("DATABASE_URL")
if not DATABASE_URL or not DATABASE_URL.startswith(("postgres://", "postgresql://")):
    raise RuntimeError("DATABASE_URL doit contenir une URL PostgreSQL Neon.")
ADMIN_TOKEN = os.environ.get("ADMIN_TOKEN")
if not ADMIN_TOKEN or ADMIN_TOKEN == "change-me":
    raise RuntimeError("ADMIN_TOKEN doit être défini avec un secret administrateur non par défaut.")
ETL_INTERVAL_MIN = float(os.environ.get("ETL_INTERVAL_MIN", "30"))
CACHE_TTL = float(os.environ.get("CACHE_TTL_S", "300"))
CONSENT_VERSION = "v1-2026-12"

store = Store(DATABASE_URL)
engine = Engine(ART_DIR)


@asynccontextmanager
async def lifespan(_app):
    yield
    store.close()


app = FastAPI(title="Recommandation éducative hybride — M2 SIE", version="1.0", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=os.path.join(BASE, "static")), name="static")

_cache, _hist_version, _cache_lock = {}, {}, threading.Lock()


# ------------------------------------------------------------------ utilitaires
@app.middleware("http")
async def timing(request: Request, call_next):
    t0 = time.perf_counter()
    resp = await call_next(request)
    path = request.url.path
    if not path.startswith("/static"):
        ep = "/recommend" if path.startswith("/recommend/") else path
        store.log_request(ep, resp.status_code, (time.perf_counter() - t0) * 1000)
    return resp


def require_admin(token):
    if token != ADMIN_TOKEN:
        raise HTTPException(401, "Jeton administrateur invalide")


def get_user_or_404(uid):
    u = store.get_user(uid)
    if not u:
        raise HTTPException(404, "Code utilisateur inconnu")
    return u


def assign_arm(uid):
    """Affectation A/B déterministe et équilibrée (hachage du code pseudonyme)."""
    return "A" if int(hashlib.sha256(uid.encode()).hexdigest(), 16) % 2 == 0 else "B"


def bump(uid):
    with _cache_lock:
        _hist_version[uid] = _hist_version.get(uid, 0) + 1


# ------------------------------------------------------------------ schémas
class Register(BaseModel):
    consent: bool
    cohort: str = Field(pattern="^(TN|TA)$")
    themes: List[str] = Field(default_factory=list, max_length=5)
    source: str = "real"


class Feedback(BaseModel):
    user_id: str
    course_id: str
    type: str
    value: Optional[float] = None
    exposure_id: Optional[str] = None
    position: Optional[int] = None


class LambdaIn(BaseModel):
    value: float = Field(ge=0.0, le=1.0)


# ------------------------------------------------------------------ pages
@app.get("/")
def student_page():
    return FileResponse(os.path.join(BASE, "static", "index.html"))


@app.get("/admin")
def admin_page():
    return FileResponse(os.path.join(BASE, "static", "admin.html"))


@app.get("/health")
def health():
    store.check()
    return {"status": "ok", "model_version": engine.model_version, "courses": engine.n,
            "synthetic_artifacts": bool(engine.cfg.get("synthetic_data"))}


# ------------------------------------------------------------------ étudiants
@app.get("/api/themes")
def themes():
    return [{"theme": t, "courses": len(v)} for t, v in engine.theme_items.items() if t != "Autres"]


@app.post("/api/register")
def register(r: Register, x_admin_token: Optional[str] = Header(None)):
    if not r.consent:
        raise HTTPException(400, "Le consentement éclairé est requis pour participer")
    if r.source != "real":
        require_admin(x_admin_token)  # seuls les agents de simulation (avec jeton) créent des comptes synthétiques
    th = [t for t in r.themes if t in engine.theme_items]
    if not 3 <= len(th) <= 5 and r.source == "real":
        raise HTTPException(400, "Choisissez entre 3 et 5 thèmes")
    uid = store.create_user(r.cohort, th, CONSENT_VERSION, "?", r.source)
    arm = assign_arm(uid)
    store.x("UPDATE users SET arm=%s WHERE user_id=%s", (arm, uid))
    return {"user_id": uid, "arm": arm, "cohort": r.cohort, "themes": th}


@app.get("/api/me/{user_id}")
def me(user_id: str):
    u = get_user_or_404(user_id)
    ev = store.user_interactions(user_id)
    hist = {}
    for e in ev:
        h = hist.setdefault(e["course_idx"], {"course_idx": e["course_idx"], "events": []})
        h["events"].append({"type": e["type"], "value": e["value"], "ts": e["ts"]})
    for h in hist.values():
        it = engine.items.iloc[h["course_idx"]]; h["name"], h["course_id"] = it["name"], it["course_id"]
    return {"user_id": user_id, "cohort": u["cohort"], "themes": u["themes"], "consent_at": u["consent_at"],
            "consent_version": u["consent_version"], "history": list(hist.values())}


@app.put("/api/me/{user_id}/themes")
def set_themes(user_id: str, themes: List[str]):
    get_user_or_404(user_id)
    store.update_themes(user_id, [t for t in themes if t in engine.theme_items][:5]); bump(user_id)
    return {"ok": True}


@app.delete("/api/me/{user_id}/history")
def reset_history(user_id: str):
    get_user_or_404(user_id); n = store.reset_history(user_id); bump(user_id)
    return {"deleted_rows": n}


@app.delete("/api/me/{user_id}")
def delete_account(user_id: str):
    get_user_or_404(user_id); n = store.delete_user(user_id); bump(user_id)
    return {"deleted_rows": n}


@app.get("/api/courses")
def courses(q: str = "", theme: str = "", limit: int = Query(30, le=100)):
    df = engine.items
    m = df["name"].str.contains(q, case=False, regex=False) | df["institution"].str.contains(q, case=False, regex=False) if q else df["name"].notna()
    if theme:
        m &= df["themes"].str.contains(theme, regex=False)
    sub = df[m].assign(p=engine.popularity[m.to_numpy()]).sort_values("p", ascending=False).head(limit)
    return [engine._item(int(i), 0.0, []) for i in sub.index]


@app.get("/recommend/{user_id}")
def recommend(user_id: str, k: int = Query(10, ge=1, le=20)):
    t0 = time.perf_counter()
    u = get_user_or_404(user_id)
    lam = float(store.get_setting("lambda", engine.cfg["lambda_mmr"]))
    key = (user_id, k, lam, engine.model_version, _hist_version.get(user_id, 0), tuple(u["themes"]))
    with _cache_lock:
        hit = _cache.get(key)
    cached = bool(hit and time.time() - hit[0] < CACHE_TTL)
    if cached:
        items, strategy = hit[1], hit[2]
    else:
        items, strategy = engine.recommend(u, store.user_interactions(user_id), k, lam, u["arm"])
        with _cache_lock:
            _cache[key] = (time.time(), items, strategy)
            if len(_cache) > 5000:
                _cache.clear()
    latency = (time.perf_counter() - t0) * 1000
    eid = store.add_exposure(user_id, u["arm"], engine.model_version, lam, [i["course_idx"] for i in items], latency, u["source"], cached)
    return {"user_id": user_id, "exposure_id": eid, "arm": u["arm"], "strategy": strategy, "lambda": lam,
            "model_version": engine.model_version, "cached": cached, "latency_ms": round(latency, 2), "items": items}


@app.post("/feedback")
def feedback(f: Feedback):
    u = get_user_or_404(f.user_id)
    if f.type not in INTERACTION_TYPES:
        raise HTTPException(400, f"Type inconnu ; attendus : {sorted(INTERACTION_TYPES)}")
    idx = engine.course2idx.get(f.course_id)
    if idx is None and f.type != "satisfaction":
        raise HTTPException(404, "Cours inconnu")
    if f.type in ("rating", "satisfaction", "quiz_pre", "quiz_post") and not (f.value is not None and 1 <= f.value <= 5):
        raise HTTPException(400, "Valeur attendue entre 1 et 5")
    store.add_interaction(f.user_id, -1 if idx is None else idx, f.type, f.value, f.exposure_id, f.position, u["source"])
    if f.type != "dwell":
        bump(f.user_id)
    return {"ok": True}


# ------------------------------------------------------------------ administration
@app.get("/admin/metrics")
def admin_metrics(source: str = "real", x_admin_token: Optional[str] = Header(None), token: Optional[str] = None):
    require_admin(x_admin_token or token)
    return JSONResponse(json.loads(json.dumps(M.compute(store, engine, source), default=float)))


@app.post("/admin/lambda")
def set_lambda(v: LambdaIn, x_admin_token: Optional[str] = Header(None)):
    require_admin(x_admin_token); store.set_setting("lambda", v.value)
    return {"lambda": v.value}


_curve = {}


@app.get("/admin/lambda_curve")
def lambda_curve(x_admin_token: Optional[str] = Header(None)):
    require_admin(x_admin_token)
    if _curve.get("v") != engine.model_version:
        _curve.update(v=engine.model_version, data=engine.lambda_curve())
    return _curve["data"]


@app.post("/admin/etl")
def etl_now(include_synthetic: bool = False, x_admin_token: Optional[str] = Header(None)):
    require_admin(x_admin_token)
    res = run_etl(store, engine, include_synthetic)
    with _cache_lock:
        _cache.clear()
    return res


@app.get("/admin/export")
def export(x_admin_token: Optional[str] = Header(None), token: Optional[str] = None):
    """Export pour l'entrepôt / le ré-entraînement complet : identifiants re-hachés (pseudonymisation renforcée)."""
    require_admin(x_admin_token or token)
    salt = os.environ.get("EXPORT_SALT", ADMIN_TOKEN)
    h = lambda u: hashlib.sha256((salt + u).encode()).hexdigest()[:16]
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for table, cols in [("users", ["user_id", "cohort", "arm", "themes", "consent_version", "created_at", "source"]),
                            ("interactions", ["user_id", "course_idx", "type", "value", "exposure_id", "position", "ts", "source"]),
                            ("exposures", ["exposure_id", "user_id", "arm", "model_version", "lam", "items", "latency_ms", "ts", "source", "cached"])]:
            s = io.StringIO(); w = csv.writer(s); w.writerow(cols + (["course_id"] if table == "interactions" else []))
            for r in store.q(f"SELECT {','.join(cols)} FROM {table}"):
                r["user_id"] = h(r["user_id"])
                row = [r[c] for c in cols]
                if table == "interactions":
                    row.append(engine.items.at[r["course_idx"], "course_id"] if r["course_idx"] >= 0 else "")
                w.writerow(row)
            z.writestr(f"{table}.csv", s.getvalue())
    buf.seek(0)
    return StreamingResponse(buf, media_type="application/zip", headers={"Content-Disposition": "attachment; filename=export_pseudonymise.zip"})


# ------------------------------------------------------------------ ETL périodique
def _etl_loop():
    while True:
        time.sleep(ETL_INTERVAL_MIN * 60)
        try:
            run_etl(store, engine)
            with _cache_lock:
                _cache.clear()
        except Exception:
            pass  # l'échec est enregistré dans etl_runs et signalé dans le tableau de bord


if ETL_INTERVAL_MIN > 0:
    threading.Thread(target=_etl_loop, daemon=True).start()


def _warm_curve():  # pré-calcule la courbe lambda au démarrage pour un affichage immédiat
    try:
        _curve.update(v=engine.model_version, data=engine.lambda_curve())
    except Exception:
        pass


threading.Thread(target=_warm_curve, daemon=True).start()
