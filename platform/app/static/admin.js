// Tableau de bord administrateur temps réel
const $ = s => document.querySelector(s);
let TOK = null, charts = {}, timer = null, lamTouched = false;
const ss = {get(k){try{return sessionStorage.getItem(k)}catch(e){return null}}, set(k,v){try{sessionStorage.setItem(k,v)}catch(e){}}};
function toast(m){const t=$("#toast");t.textContent=m;t.classList.add("show");setTimeout(()=>t.classList.remove("show"),2500)}
async function api(p,o={}){const r=await fetch(p,{...o,headers:{"Content-Type":"application/json","X-Admin-Token":TOK}});if(!r.ok)throw new Error((await r.json()).detail||r.status);return r.json()}
const f=(v,d=3)=>v==null||Number.isNaN(v)?"—":(typeof v==="number"?(Number.isInteger(v)||Math.abs(v)>=100?v.toFixed(0):v.toFixed(d)):v);
const pct=v=>v==null?"—":(100*v).toFixed(1)+" %";
function table(rows,cols,opts={}){if(!rows||!rows.length)return`<p class="muted small">${opts.empty||"Pas encore de données."}</p>`;
  cols=cols||Object.keys(rows[0]);return`<div style="overflow:auto"><table><thead><tr>${cols.map(c=>`<th class="${typeof rows[0][c]==="number"?"num":""}">${c}</th>`).join("")}</tr></thead><tbody>${
  rows.map(r=>`<tr${opts.hl&&opts.hl(r)?' style="background:#eef6ff;font-weight:600"':""}>${cols.map(c=>`<td class="${typeof r[c]==="number"?"num":""}">${typeof r[c]==="number"?f(r[c],opts.d??4):(r[c]??"—")}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`}
function kv(o){return table(Object.entries(o).filter(([k,v])=>typeof v!=="object").map(([k,v])=>({Indicateur:k,Valeur:v})),null,{d:3})}
function chart(id,cfg){if(charts[id]){charts[id].data=cfg.data;charts[id].update("none");return}charts[id]=new Chart($(id),{...cfg,options:{responsive:true,maintainAspectRatio:false,animation:false,...cfg.options}})}

async function refresh(){
  let m;try{m=await api("/admin/metrics?source="+$("#source").value)}catch(e){toast(e.message);return}
  $("#stamp").textContent=`Mis à jour ${m.generated_at} · modèle ${m.model_version} · source : ${m.source}`;
  $("#banner").innerHTML=m.synthetic_artifacts?`<div class="banner"><b>Attention :</b> les artefacts chargés proviennent de données SYNTHÉTIQUES de test. Remplacez-les par l'export du notebook 09 exécuté sur Coursera avant d'ouvrir la plateforme aux étudiants.</div>`:"";
  const K=m.kpi,o=m.ops;
  $("#kpis").innerHTML=[["Participants",K.utilisateurs,`TN ${K.cohortes.TN} · TA ${K.cohortes.TA}`],["Bras A / B",`${K.bras.A} / ${K.bras.B}`,"affectation aléatoire"],["Interactions",K.interactions,`${o["interactions (5 dernières min)"]} sur 5 min`],
    ["Expositions",K.expositions,"listes servies"],["Latence P95",o["latence P95 (ms)"]==null?"—":o["latence P95 (ms)"].toFixed(1)+" ms","seuil : 100 ms"],["< 100 ms",pct(o["part des requêtes < 100 ms"]),`${o["requêtes mesurées"]} requêtes`]]
    .map(([l,v,s])=>`<div class="kpi"><div class="l">${l}</div><div class="v">${v}</div><div class="l">${s}</div></div>`).join("");
  $("#alerts").innerHTML=m.alerts.length?`<h2>Alertes</h2>${m.alerts.map(a=>`<div class="alert">${a}</div>`).join("")}`:`<div class="okbox">Aucune alerte : latence, dérive et ETL dans les seuils.</div>`;
  const off=m.offline.protocole_principal.map(r=>{const o={Modèle:r["Modèle"]};["nDCG@10","MRR@10","HitRate@10","Precision@10","Coverage@10","ILD@10","Novelty@10","Gini exposition"].forEach(c=>o[c]=r[c]);return o});
  const d=m.offline.donnees||{};
  $("#dataset").innerHTML=`<h3>Jeu de données — notebook 09</h3>`+table([
    {Mesure:"Avis bruts",Valeur:d.avis_bruts},
    {Mesure:"Doublons exacts supprimés",Valeur:d.doublons_exacts_supprimes},
    {Mesure:"Interactions uniques",Valeur:d.interactions_uniques},
    {Mesure:"Utilisateurs",Valeur:d.utilisateurs},
    {Mesure:"Cours au catalogue",Valeur:d.cours_catalogue},
    {Mesure:"Cours avec avis",Valeur:d.cours_avec_avis},
    {Mesure:"Sparsité",Valeur:d.sparsite==null?"—":`${(100*d.sparsite).toFixed(2)} %`}
  ],["Mesure","Valeur"],{empty:"Statistiques du notebook 09 indisponibles."});
  $("#offline").innerHTML=table(off,null,{hl:r=>/système final/.test(r["Modèle"])})+(m.offline.tests?`<h3>Tests statistiques (offline)</h3>`+table(m.offline.tests.map(t=>({Comparaison:t.comparaison,"Δ nDCG":t.diff_nDCG,"p (t apparié)":t.p_value_t,"d de Cohen":t.d_Cohen,"p (McNemar)":t.p_value_McNemar}))):"");
  $("#online").innerHTML=table(Object.entries(m.online).map(([a,v])=>({Bras:a==="A"?"A — baseline":"B — hybride + MMR",...v})),null,{empty:"Aucune exposition pour cette source."});
  $("#ab").innerHTML=table(Object.entries(m.ab_test).map(([k,v])=>({Métrique:k,"n A":v.n_A,"n B":v.n_B,"moy. A":v.moyenne_A,"moy. B":v.moyenne_B,t:v.t,"p-value":v.p_value,"d Cohen":v.d_Cohen})));
  if(!lamTouched){$("#lam").value=m.lambda;$("#lamv").textContent=(+m.lambda).toFixed(2)}
  const ed=m.education,keys=Object.keys(ed.Tous);
  $("#edu").innerHTML=table(keys.map(k=>({Indicateur:k,Tous:ed.Tous[k],TN:ed.TN[k],TA:ed.TA[k]})),null,{d:3});
  const fc=m.fairness.cohortes||{};
  $("#fair-c").innerHTML=table(Object.entries(fc).map(([a,v])=>({Bras:a,"P(succès) TN":v.TN["P(succès|exposition)"],"P(succès) TA":v.TA["P(succès|exposition)"],"Écart parité":v["écart parité statistique (TN−TA)"],"TPR TN":v.TN.TPR,"TPR TA":v.TA.TPR,"Écart égalité des chances":v["écart égalité des chances (TN−TA)"]})),null,{empty:"Pas encore d'expositions."})+
    `<p class="muted small">Parité statistique : écart de taux de succès des listes entre cohortes. Égalité des chances : écart de TPR (part des cours appréciés qui avaient été recommandés avant d'être consommés).</p>`;
  chart("#c-lang",{type:"bar",data:{labels:m.fairness.par_langue.map(r=>r.langue.toUpperCase()),datasets:[{label:"Part du catalogue",data:m.fairness.par_langue.map(r=>r["part catalogue"]),backgroundColor:"#b9c6d8"},{label:"Part de l'exposition",data:m.fairness.par_langue.map(r=>r["part exposition"]),backgroundColor:"#1f5fa8"}]},options:{scales:{y:{ticks:{callback:v=>(v*100).toFixed(0)+" %"}}}}});
  chart("#c-theme",{type:"bar",data:{labels:m.fairness.par_theme.map(r=>r.thème),datasets:[{label:"Catalogue",data:m.fairness.par_theme.map(r=>r["part catalogue"]),backgroundColor:"#b9c6d8"},{label:"Exposition",data:m.fairness.par_theme.map(r=>r["part exposition"]),backgroundColor:"#1f5fa8"}]},options:{indexAxis:"y"}});
  const s=o.série;
  $("#ops").innerHTML=kv({"Latence moyenne (ms)":o["latence moyenne (ms)"],"Latence P50 (ms)":o["latence P50 (ms)"],"Latence P95 (ms)":o["latence P95 (ms)"],"Modèle servi":m.model_version});
  chart("#c-ops",{type:"bar",data:{labels:s.map(x=>x.t),datasets:[{type:"bar",label:"Interactions / min",data:s.map(x=>x.interactions),backgroundColor:"#9fb7d6",yAxisID:"y"},{type:"line",label:"Latence P95 (ms)",data:s.map(x=>x.p95_ms),borderColor:"#b3261e",yAxisID:"y1",spanGaps:true}]},
    options:{scales:{y:{position:"left",title:{display:true,text:"interactions"}},y1:{position:"right",title:{display:true,text:"ms"},grid:{drawOnChartArea:false}}}}});
  $("#drift").innerHTML=table(Object.entries(m.drift).map(([k,v])=>({Indicateur:k,"PSI / p-value":v.psi??v.p_value,Niveau:v.niveau})),null,{empty:"Pas assez de données pour mesurer la dérive (≥ 20 notes ou cours consommés, ≥ 40 expositions)."});
  $("#etlt").innerHTML=table(m.etl.map(r=>({"N°":r.run_id,"Début":new Date(r.started_at*1000).toLocaleTimeString("fr-FR"),Statut:r.status,"Interactions":r.n_interactions,"Version":r.model_version,"Durée (s)":r.details.duration_s,"Perte début → fin":r.details.loss_start==null?"—":`${r.details.loss_start.toFixed(3)} → ${r.details.loss_end.toFixed(3)}`})),null,{empty:"Aucun cycle ETL pour l'instant."});
}
async function lamCurve(){try{const c=await api("/admin/lambda_curve");
  chart("#c-lam",{type:"scatter",data:{datasets:[{label:"λ (ILD@10, nDCG@10)",data:c.map(r=>({x:r["ILD@10"],y:r["nDCG@10"],l:r.lambda})),showLine:true,borderColor:"#1f5fa8",backgroundColor:"#1f5fa8",pointRadius:5}]},
    options:{plugins:{tooltip:{callbacks:{label:x=>`λ=${x.raw.l} · ILD=${x.raw.x.toFixed(3)} · nDCG=${x.raw.y.toFixed(3)}`}}},scales:{x:{title:{display:true,text:"ILD@10 (diversité)"}},y:{title:{display:true,text:"nDCG@10"}}}}})}catch(e){}}
function start(){$("#login").classList.add("hidden");$("#dash").classList.remove("hidden");refresh();lamCurve();
  clearInterval(timer);timer=setInterval(()=>{if($("#auto").checked)refresh()},5000)}
$("#go").onclick=async()=>{TOK=$("#tok").value.trim();try{await api("/admin/metrics");ss.set("tok",TOK);start()}catch(e){toast("Jeton refusé")}};
$("#source").onchange=refresh;
$("#lam").oninput=e=>{lamTouched=true;$("#lamv").textContent=(+e.target.value).toFixed(2)};
$("#lamset").onclick=async()=>{await api("/admin/lambda",{method:"POST",body:JSON.stringify({value:+$("#lam").value})});lamTouched=false;toast("λ appliqué : "+$("#lam").value);refresh()};
$("#etl").onclick=async()=>{$("#etl").disabled=true;try{const r=await api("/admin/etl",{method:"POST"});toast(`ETL terminé : ${r.model_version}`);refresh();lamCurve()}catch(e){toast("Échec ETL : "+e.message)}$("#etl").disabled=false};
$("#exp").onclick=e=>{e.preventDefault();window.open("/admin/export?token="+encodeURIComponent(TOK))};
TOK=ss.get("tok");if(TOK)api("/admin/metrics").then(start).catch(()=>{});
