"""Calcul des indicateurs du tableau de bord administrateur, directement depuis les journaux.

Toutes les métriques sont filtrées par source ('real' par défaut) : les résultats réels (étudiants TN/TA)
et simulés (agents) sont rapportés SÉPARÉMENT, comme l'exige l'énoncé (§3.2).
"""
import json, math, time
import numpy as np
from scipy import stats

POS_WINDOW = 7 * 24 * 3600  # une interaction positive compte pour une exposition si elle arrive dans les 7 jours


def _positive(e):
    return (e["type"] == "rating" and (e["value"] or 0) >= 4) or e["type"] == "complete" or \
           (e["type"] == "dwell" and (e["value"] or 0) >= 30)


def _psi(expected, observed):
    e = np.asarray(expected, float) + 1e-4; o = np.asarray(observed, float) + 1e-4
    e /= e.sum(); o /= o.sum()
    return float(((o - e) * np.log(o / e)).sum())


def _level(psi):
    return "stable" if psi < 0.1 else ("dérive modérée" if psi < 0.25 else "dérive forte")


def _cohen_d(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 2 or len(b) < 2:
        return None
    sp = math.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    return float((b.mean() - a.mean()) / sp) if sp > 0 else 0.0


def compute(store, engine, source="real", k=10):
    src = ("real", "synthetic") if source == "all" else (source,)
    ph = ",".join(["%s"] * len(src))
    users = {u["user_id"]: u for u in store.q(f"SELECT user_id, cohort, arm, themes, created_at FROM users WHERE source IN ({ph})", src)}
    events = store.q(f"SELECT user_id, course_idx, type, value, exposure_id, ts FROM interactions WHERE source IN ({ph}) ORDER BY ts", src)
    expos = store.q(f"SELECT exposure_id, user_id, arm, lam, items, latency_ms, ts, cached FROM exposures WHERE source IN ({ph}) ORDER BY ts", src)
    for x in expos:
        x["items"] = json.loads(x["items"])
    ev_by_user, pos_by_user = {}, {}
    for e in events:
        ev_by_user.setdefault(e["user_id"], []).append(e)
        if _positive(e):
            pos_by_user.setdefault(e["user_id"], []).append((e["ts"], e["course_idx"]))
    n_items = engine.n
    themes_of = [t.split("|") for t in engine.items["themes"]]
    lang_of = engine.items["language"].tolist()
    cohort_of = {u: users[u]["cohort"] for u in users}

    # ---------- qualité de classement en ligne, par bras A/B ----------
    per_arm, per_user_hit, per_user_ctr = {}, {}, {}
    clicks_by_expo = {}
    for e in events:
        if e["type"] == "click" and e["exposure_id"]:
            clicks_by_expo.setdefault(e["exposure_id"], set()).add(e["course_idx"])
    iu = np.triu_indices(k, 1)
    for x in expos:
        L = x["items"][:k]; arm = x["arm"]
        rel = {i for ts, i in pos_by_user.get(x["user_id"], []) if x["ts"] < ts <= x["ts"] + POS_WINDOW}
        hits = [j for j, i in enumerate(L) if i in rel]
        a = per_arm.setdefault(arm, {"P": [], "R": [], "nDCG": [], "HR": [], "MRR": [], "CTR": [], "ILD": [], "served": [], "nov": [], "themes": []})
        a["P"].append(len(hits) / k); a["HR"].append(1.0 if hits else 0.0)
        a["MRR"].append(1 / (hits[0] + 1) if hits else 0.0)
        dcg = sum(1 / math.log2(j + 2) for j in hits); idcg = sum(1 / math.log2(j + 2) for j in range(min(len(rel), k)))
        a["nDCG"].append(dcg / idcg if idcg else 0.0)
        if rel: a["R"].append(len(hits) / len(rel))
        a["CTR"].append(1.0 if clicks_by_expo.get(x["exposure_id"]) else 0.0)
        if len(L) == k:
            arr = np.array(L); a["ILD"].append(float(1 - engine.sim[arr[iu[0]], arr[iu[1]]].mean()))
        a["served"].extend(L)
        p = engine.popularity / engine.popularity.sum()
        a["nov"].append(float(np.mean(-np.log2(np.maximum(p[L], 1e-9))))) if L else None
        a["themes"].append(len({t for i in L for t in themes_of[i]}))
        per_user_hit.setdefault(arm, {}).setdefault(x["user_id"], []).append(a["HR"][-1])
        per_user_ctr.setdefault(arm, {}).setdefault(x["user_id"], []).append(a["CTR"][-1])
    online = {}
    for arm, a in sorted(per_arm.items()):
        expo_counts = np.bincount(a["served"], minlength=n_items).astype(float); s = np.sort(expo_counts); m = len(s)
        gini = float((2 * np.arange(1, m + 1) - m - 1).dot(s) / (m * s.sum())) if s.sum() else None
        online[arm] = {"expositions": len(a["P"]), f"Precision@{k}": np.mean(a["P"]), f"Recall@{k}": np.mean(a["R"]) if a["R"] else None,
                       f"nDCG@{k}": np.mean(a["nDCG"]), f"HR@{k}": np.mean(a["HR"]), "MRR": np.mean(a["MRR"]), "CTR": np.mean(a["CTR"]),
                       f"ILD@{k}": np.mean(a["ILD"]) if a["ILD"] else None, "Coverage": len(set(a["served"])) / n_items,
                       "Novelty": np.mean(a["nov"]) if a["nov"] else None, "Thèmes distincts": np.mean(a["themes"]), "Gini exposition": gini}

    # ---------- A/B test (unité = utilisateur) ----------
    ab = {}
    for metric, table in [("HR@10 par utilisateur", per_user_hit), ("CTR par utilisateur", per_user_ctr)]:
        A = [np.mean(v) for v in table.get("A", {}).values()]; B = [np.mean(v) for v in table.get("B", {}).values()]
        if len(A) >= 2 and len(B) >= 2:
            t, p = stats.ttest_ind(B, A, equal_var=False)
            ab[metric] = {"n_A": len(A), "n_B": len(B), "moyenne_A": float(np.mean(A)), "moyenne_B": float(np.mean(B)),
                          "t": float(t) if np.isfinite(t) else None, "p_value": float(p) if np.isfinite(p) else None, "d_Cohen": _cohen_d(A, B)}
        else:
            ab[metric] = {"n_A": len(A), "n_B": len(B), "note": "au moins 2 utilisateurs par bras nécessaires"}

    # ---------- métriques métier éducatives, par cohorte ----------
    def edu(cohort):
        us = [u for u in users if cohort in (None, cohort_of.get(u))]
        ev = [e for u in us for e in ev_by_user.get(u, [])]
        rec_clicks = {(e["user_id"], e["course_idx"]) for e in ev if e["type"] == "click" and e["exposure_id"]}
        rec_done = {(e["user_id"], e["course_idx"]) for e in ev if e["type"] == "complete" and (e["user_id"], e["course_idx"]) in rec_clicks}
        pre, post = {}, {}
        for e in ev:
            if e["type"] == "quiz_pre": pre[(e["user_id"], e["course_idx"])] = e["value"]
            if e["type"] == "quiz_post": post[(e["user_id"], e["course_idx"])] = e["value"]
        prog = [post[kk] - pre[kk] for kk in post if kk in pre]
        sat = [e["value"] for e in ev if e["type"] == "satisfaction"]
        ent = []
        for u in us:
            th = [t for ts, i in pos_by_user.get(u, []) for t in themes_of[i]]
            if len(th) >= 2:
                _, c = np.unique(th, return_counts=True); p = c / c.sum()
                ent.append(float(-(p * np.log(p)).sum() / math.log(max(len(engine.theme_items), 2))))
        clicks = {}
        for e in ev:
            if e["type"] == "click": clicks[(e["user_id"], e["course_idx"])] = clicks.get((e["user_id"], e["course_idx"]), 0) + 1
        posset = {(u, i) for u in us for ts, i in pos_by_user.get(u, [])}
        trap = [kk for kk, c in clicks.items() if c >= 3 and kk not in posset]
        return {"utilisateurs": len(us), "interactions": len(ev),
                "taux de complétion des recommandations": len(rec_done) / len(rec_clicks) if rec_clicks else None,
                "progression auto-évaluée (post − pré)": float(np.mean(prog)) if prog else None, "n progression": len(prog),
                "satisfaction déclarée (1-5)": float(np.mean(sat)) if sat else None, "n satisfaction": len(sat),
                "diversité disciplinaire (entropie normalisée)": float(np.mean(ent)) if ent else None,
                "piège du clic : paires ≥3 clics sans signal positif": len(trap),
                "piège du clic : part des paires cliquées": len(trap) / len(clicks) if clicks else None}
    education = {"Tous": edu(None), "TN": edu("TN"), "TA": edu("TA")}

    # ---------- équité et exposition ----------
    served_all = [i for x in expos for i in x["items"][:k]]
    langs = sorted(set(lang_of)); cat_share = {l: lang_of.count(l) / n_items for l in langs}
    exp_lang = {l: 0 for l in langs}
    for i in served_all: exp_lang[lang_of[i]] += 1
    tot = max(len(served_all), 1)
    lang_tab = [{"langue": l, "part catalogue": cat_share[l], "part exposition": exp_lang[l] / tot,
                 "ratio exposition/catalogue": (exp_lang[l] / tot) / cat_share[l] if cat_share[l] else None} for l in langs]
    th_names = sorted({t for ts in themes_of for t in ts})
    th_cat = {t: sum(t in ts for ts in themes_of) / n_items for t in th_names}
    th_exp = {t: 0 for t in th_names}
    for i in served_all:
        for t in themes_of[i]: th_exp[t] += 1
    tot_t = max(sum(th_exp.values()), 1)
    theme_tab = [{"thème": t, "part catalogue": th_cat[t], "part exposition": th_exp[t] / tot_t} for t in th_names]
    fairness = {"par_langue": lang_tab, "par_theme": theme_tab}
    # Parité statistique : P(succès d'une exposition | cohorte) ; Égalité des chances : TPR = part des cours appréciés
    # qui avaient été recommandés à l'utilisateur AVANT qu'il ne les consomme.
    first_expo = {}
    for x in expos:
        for i in x["items"][:k]:
            first_expo.setdefault((x["user_id"], i), x["ts"])
    for arm in sorted(per_arm):
        row = {}
        for c in ["TN", "TA"]:
            hr = [h for x, h in zip([x for x in expos if x["arm"] == arm], per_arm[arm]["HR"]) if cohort_of.get(x["user_id"]) == c]
            pos = [(u, i, ts) for u in users if cohort_of.get(u) == c and users[u]["arm"] == arm for ts, i in pos_by_user.get(u, [])]
            tp = [1.0 if first_expo.get((u, i), 1e18) < ts else 0.0 for u, i, ts in pos]
            row[c] = {"P(succès|exposition)": float(np.mean(hr)) if hr else None, "TPR": float(np.mean(tp)) if tp else None, "n_expo": len(hr)}
        spd = (row["TN"]["P(succès|exposition)"] - row["TA"]["P(succès|exposition)"]) if None not in (row["TN"]["P(succès|exposition)"], row["TA"]["P(succès|exposition)"]) else None
        eod = (row["TN"]["TPR"] - row["TA"]["TPR"]) if None not in (row["TN"]["TPR"], row["TA"]["TPR"]) else None
        fairness.setdefault("cohortes", {})[arm] = {**row, "écart parité statistique (TN−TA)": spd, "écart égalité des chances (TN−TA)": eod}

    # ---------- monitoring opérationnel ----------
    req = store.q("SELECT latency_ms, ts FROM request_log WHERE endpoint='/recommend' ORDER BY id DESC LIMIT 2000")
    lat = np.array([r["latency_ms"] for r in req]) if req else np.array([])
    now = time.time()
    series = []
    for m in range(30, -1, -1):
        lo, hi = now - (m + 1) * 60, now - m * 60
        l = [r["latency_ms"] for r in req if lo < r["ts"] <= hi]
        series.append({"t": time.strftime("%H:%M", time.localtime(hi)), "interactions": sum(lo < e["ts"] <= hi for e in events),
                       "requêtes": len(l), "p95_ms": float(np.percentile(l, 95)) if l else None})
    ops = {"latence moyenne (ms)": float(lat.mean()) if len(lat) else None,
           "latence P50 (ms)": float(np.percentile(lat, 50)) if len(lat) else None,
           "latence P95 (ms)": float(np.percentile(lat, 95)) if len(lat) else None,
           "part des requêtes < 100 ms": float((lat < 100).mean()) if len(lat) else None,
           "requêtes mesurées": int(len(lat)), "interactions (5 dernières min)": sum(e["ts"] > now - 300 for e in events),
           "série": series}

    # ---------- dérive ----------
    alerts = []
    ratings = [round(e["value"]) for e in events if e["type"] == "rating" and e["value"]]
    drift = {}
    if len(ratings) >= 20:
        obs = np.bincount(np.clip(ratings, 1, 5), minlength=6)[1:]
        v = _psi(engine.train_stats["rating_hist"], obs); drift["Data drift (PSI notes vs Coursera)"] = {"psi": v, "niveau": _level(v)}
    consumed = [i for u in pos_by_user for ts, i in pos_by_user[u]]
    if len(consumed) >= 20:
        share = np.array(engine.train_stats["item_pop_share"]); order = np.argsort(-share)
        dec = np.zeros(n_items, int); dec[order] = np.minimum(np.arange(n_items) * 10 // n_items, 9)
        exp = np.bincount(dec, weights=share, minlength=10); obs = np.bincount(dec[consumed], minlength=10)
        v = _psi(exp, obs); drift["Feature drift (popularité des cours consommés)"] = {"psi": v, "niveau": _level(v)}
    seq = [(x["ts"], 1.0 if {i for ts, i in pos_by_user.get(x["user_id"], []) if x["ts"] < ts <= x["ts"] + POS_WINDOW} & set(x["items"][:k]) else 0.0) for x in expos]
    if len(seq) >= 40:
        half = len(seq) // 2; a = [s for _, s in seq[:half]]; b = [s for _, s in seq[half:]]
        p1, p2 = np.mean(a), np.mean(b); pp = (sum(a) + sum(b)) / len(seq)
        se = math.sqrt(pp * (1 - pp) * (1 / len(a) + 1 / len(b))) or 1e-9
        z = (p2 - p1) / se; pv = float(2 * (1 - stats.norm.cdf(abs(z))))
        drift["Concept drift (taux de succès 1re vs 2e moitié)"] = {"avant": float(p1), "après": float(p2), "p_value": pv,
                                                                     "niveau": "dérive significative" if pv < 0.05 and p2 < p1 else "stable"}
    for kname, v in drift.items():
        if v["niveau"] not in ("stable",):
            alerts.append(f"{kname} : {v['niveau']}")
    if ops["latence P95 (ms)"] and ops["latence P95 (ms)"] > 100:
        alerts.append(f"Latence P95 {ops['latence P95 (ms)']:.0f} ms > 100 ms")
    etl = store.q("SELECT * FROM etl_runs ORDER BY run_id DESC LIMIT 8")
    for r in etl:
        r["details"] = json.loads(r["details"]) if r["details"] else {}
    if etl and etl[0]["status"] == "failed":
        alerts.append("Dernier cycle ETL en échec")

    cohorts = {c: sum(1 for u in users.values() if u["cohort"] == c) for c in ["TN", "TA"]}
    arms = {a: sum(1 for u in users.values() if u["arm"] == a) for a in ["A", "B"]}
    return {"source": source, "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"), "model_version": engine.model_version,
            "synthetic_artifacts": bool(engine.cfg.get("synthetic_data")), "lambda": store.get_setting("lambda", engine.cfg["lambda_mmr"]),
            "kpi": {"utilisateurs": len(users), "cohortes": cohorts, "bras": arms, "interactions": len(events), "expositions": len(expos)},
            "online": online, "ab_test": ab, "education": education, "fairness": fairness, "ops": ops, "drift": drift,
            "alerts": alerts, "etl": etl, "offline": engine.offline}
