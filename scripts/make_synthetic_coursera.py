"""Génère un faux dataset au format exact de Kaggle 'course-reviews-on-coursera'
(Coursera_reviews.csv, Coursera_courses.csv) pour tester le code hors Colab.
Les résultats obtenus sur ces données n'ont AUCUNE valeur scientifique."""
import sys, numpy as np, pandas as pd, os
out = sys.argv[1]; os.makedirs(out, exist_ok=True)
rng = np.random.default_rng(0)
themes = {
 "data": ["Data Science", "Machine Learning", "Deep Learning", "Statistics", "SQL", "Analytics"],
 "prog": ["Python", "Java", "Web Development", "JavaScript", "Algorithms", "Programming"],
 "biz": ["Marketing", "Finance", "Management", "Leadership", "Accounting", "Business"],
 "health": ["Health", "Nutrition", "Psychology", "Medicine", "Well-Being", "Epidemiology"],
 "lang": ["English", "Writing", "Grammar", "Chinese", "Spanish", "Communication"],
 "sci": ["Physics", "Chemistry", "Biology", "Astronomy", "Climate", "Mathematics"],
 "hum": ["History", "Philosophy", "Music", "Art", "Literature", "Law"],
 "edu": ["Teaching", "Learning", "Education", "Instructional Design", "Classroom", "Pedagogy"],
}
inst = ["Stanford University","University of Michigan","Google","IBM","Yale University","DeepLearning.AI",
        "Universidad Nacional Autónoma de México","HEC Paris","University of London","Duke University"]
rows=[]; tkeys=list(themes)
for i in range(600):
    t = tkeys[i % len(tkeys)]; kw = rng.choice(themes[t], 2, replace=False)
    if rng.random() < 0.07:
        name = f"Introducción a {kw[0]} para la {kw[1]}"
    elif rng.random() < 0.04:
        name = f"Introduction à {kw[0]} et {kw[1]}"
    else:
        name = f"{kw[0]} {rng.choice(['Fundamentals','for Everyone','Specialization','Essentials','Advanced'])} {i}"
    cid = name.lower().replace(" ","-").replace("é","e").replace("à","a").replace("ó","o")+f"-{i}"
    rows.append((name, rng.choice(inst), f"https://www.coursera.org/learn/{cid}", cid, t))
courses = pd.DataFrame(rows, columns=["name","institution","course_url","course_id","theme"])
th_idx = {t: np.where(courses.theme==t)[0] for t in tkeys}
pop = rng.zipf(1.6, len(courses)).astype(float); pop = np.minimum(pop, 300)
first = ["John","Maria","Mohammed","Ana","Li","Fatima","David","Sara","Youssef","Emma","Ahmed","Lucas"]
n_users = 120000; rev=[]
dates = pd.date_range("2015-06-01","2021-02-01",freq="D")
dprob = np.linspace(0.2,1.5,len(dates)); dprob/=dprob.sum()
for u in range(n_users):
    pref = rng.dirichlet(np.full(len(tkeys),0.3))
    n = min(1+rng.geometric(0.45)-1 + (rng.random()<0.5), 25)
    name = f"By {rng.choice(first)} {chr(65+rng.integers(26))}" + (f" {u%997}" if rng.random()<0.8 else "")
    d0 = rng.choice(len(dates), p=dprob)
    for k in range(n):
        t = tkeys[rng.choice(len(tkeys), p=pref)]; cand = th_idx[t]
        p = pop[cand]/pop[cand].sum(); c = cand[rng.choice(len(cand), p=p)]
        r = int(np.clip(round(rng.normal(4.6 if courses.theme[c]==t else 4.0, 0.8)),1,5))
        d = dates[min(len(dates)-1, d0 + k*rng.integers(5,90))]
        txt = f"Great course about {' '.join(rng.choice(themes[courses.theme[c]],2))}. " + rng.choice(["Very useful.","Too hard.","Clear explanations.","Loved the assignments."])
        rev.append((txt, name, d.strftime("%b %d, %Y"), r, courses.course_id[c]))
reviews = pd.DataFrame(rev, columns=["reviews","reviewers","date_reviews","rating","course_id"])
reviews = pd.concat([reviews, reviews.sample(frac=0.5, random_state=0)])  # doublons exacts comme dans Kaggle
reviews.to_csv(f"{out}/Coursera_reviews.csv", index=False)
courses.drop(columns="theme").to_csv(f"{out}/Coursera_courses.csv", index=False)
print(reviews.shape, courses.shape)
