// Interface étudiant : consentement -> onboarding -> recommandations expliquées -> feedbacks -> droits sur les données
const $ = s => document.querySelector(s), $$ = s => [...document.querySelectorAll(s)];
const store = {get(k){try{return localStorage.getItem(k)}catch(e){return null}}, set(k,v){try{localStorage.setItem(k,v)}catch(e){}}, del(k){try{localStorage.removeItem(k)}catch(e){}}};
let ME = null, LAST = null, THEMES = [], opened = null;

function toast(m){const t=$("#toast");t.textContent=m;t.classList.add("show");setTimeout(()=>t.classList.remove("show"),2200)}
async function api(path, opt={}){const r=await fetch(path,{headers:{"Content-Type":"application/json"},...opt});
  if(!r.ok){let d="";try{d=(await r.json()).detail}catch(e){} throw new Error(typeof d==="string"?d:"Erreur "+r.status)} return r.json()}
function show(id){["#s-consent","#s-onboard","#s-code","#s-app"].forEach(s=>$(s).classList.toggle("hidden",s!==id))}
function fb(course_id,type,value=null,extra={}){return api("/feedback",{method:"POST",body:JSON.stringify({user_id:ME.user_id,course_id,type,value,...extra})})}
function stars(el,cb,val=0){el.innerHTML="";for(let i=1;i<=5;i++){const s=document.createElement("span");s.textContent="★";s.className=i<=val?"on":"";
  s.onclick=()=>{[...el.children].forEach((c,j)=>c.className=j<i?"on":"");cb(i)};el.appendChild(s)}}
function chips(el,items,multi,selected,onchange){el.innerHTML="";items.forEach(v=>{const c=document.createElement("span");c.className="chip"+(selected.includes(v)?" on":"");c.textContent=v;
  c.onclick=()=>{if(!multi)[...el.children].forEach(x=>x.classList.remove("on"));c.classList.toggle("on");onchange([...el.children].filter(x=>x.classList.contains("on")).map(x=>x.textContent))};el.appendChild(c)})}
function esc(s){return String(s).replace(/[&<>"]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]))}

// Auto-évaluation (mini-quiz) avant / après un cours
function quiz(title,text){return new Promise(res=>{const d=$("#quiz");let v=0;$("#quiz-title").textContent=title;$("#quiz-text").textContent=text;$("#quiz-ok").disabled=true;
  stars($("#quiz-stars"),i=>{v=i;$("#quiz-ok").disabled=false});d.onclose=()=>res(d.returnValue==="ok"?v:null);d.showModal()})}

function card(it,pos,withWhy){
  const el=document.createElement("div");el.className="rec";
  el.innerHTML=`<div class="t">${esc(it.name)}</div><div class="meta">${esc(it.institution)}</div>
   <div>${it.themes.map(t=>`<span class="badge">${esc(t)}</span>`).join("")}<span class="badge">${it.language.toUpperCase()}</span></div>
   ${withWhy?`<div class="why"><b>Pourquoi ce cours ?</b><ul>${it.why.map(w=>`<li>${esc(w)}</li>`).join("")}</ul></div>`:""}
   <div class="row"><button class="primary act-open">Ouvrir le cours</button><span class="stars"></span></div>
   <div class="row"><button class="act-done">J'ai terminé</button><button class="act-no">Pas pour moi</button></div>`;
  const extra=LAST&&withWhy?{exposure_id:LAST.exposure_id,position:pos}:{};
  el.querySelector(".act-open").onclick=async()=>{
    await fb(it.course_id,"click",null,extra);
    const k="pre_"+it.course_id;if(!store.get(k)){const v=await quiz("Avant de commencer","Votre niveau actuel sur le sujet de « "+it.name+" » ?");if(v){await fb(it.course_id,"quiz_pre",v,extra);store.set(k,"1")}}
    opened={id:it.course_id,t:Date.now(),extra};window.open(it.url,"_blank","noopener")};
  stars(el.querySelector(".stars"),async v=>{await fb(it.course_id,"rating",v,extra);toast("Note enregistrée : "+v+"/5")});
  el.querySelector(".act-done").onclick=async()=>{await fb(it.course_id,"complete",null,extra);
    const v=await quiz("Bravo !","Votre niveau maintenant sur le sujet de « "+it.name+" » ?");if(v)await fb(it.course_id,"quiz_post",v,extra);toast("Complétion enregistrée")};
  el.querySelector(".act-no").onclick=async()=>{await fb(it.course_id,"not_interested",null,extra);el.style.opacity=.4;toast("Ce cours ne vous sera plus proposé")};
  return el}

// Temps de consultation : mesuré au retour sur l'onglet après l'ouverture d'un cours
document.addEventListener("visibilitychange",async()=>{if(document.visibilityState==="visible"&&opened){const s=Math.round((Date.now()-opened.t)/1000);const o=opened;opened=null;
  if(s>=3)await fb(o.id,"dwell",s,o.extra)}});

async function loadRecs(){const r=await api("/recommend/"+encodeURIComponent(ME.user_id)+"?k=10");LAST=r;
  $("#strategy").textContent=`Méthode : ${r.strategy}`;const g=$("#recs");g.innerHTML="";r.items.forEach((it,i)=>g.appendChild(card(it,i,true)));
  stars($("#sat"),async v=>{await fb("__liste__","satisfaction",v,{exposure_id:r.exposure_id});toast("Merci pour votre avis")})}
async function loadCatalog(){const q=encodeURIComponent($("#q").value),t=encodeURIComponent($("#qtheme").value);
  const r=await api(`/api/courses?q=${q}&theme=${t}&limit=30`);const g=$("#catalog");g.innerHTML="";r.forEach((it,i)=>g.appendChild(card(it,i,false)))}
async function loadMe(){const m=await api("/api/me/"+encodeURIComponent(ME.user_id));ME={...ME,...m};
  $("#me-code").textContent=m.user_id;$("#me-cohort").textContent=m.cohort;$("#me-consent").textContent=`${m.consent_version}, le ${m.consent_at.replace("T"," à ")}`;
  let sel=[...m.themes];chips($("#me-themes"),THEMES,true,sel,v=>sel=v);$("#save-themes").onclick=async()=>{if(sel.length<3||sel.length>5)return toast("Choisissez 3 à 5 thèmes");
    await api(`/api/me/${encodeURIComponent(ME.user_id)}/themes`,{method:"PUT",body:JSON.stringify(sel)});toast("Thèmes enregistrés")};
  const lab={click:"ouvert",dwell:"consulté",rating:"noté",complete:"terminé",not_interested:"écarté",quiz_pre:"niveau avant",quiz_post:"niveau après",satisfaction:"satisfaction"};
  $("#me-hist").innerHTML=m.history.filter(h=>h.course_idx>=0).map(h=>`<tr><td>${esc(h.name)}</td><td>${h.events.map(e=>lab[e.type]+(e.value!=null?" ("+(e.type==="dwell"?e.value+" s":e.value)+")":"")).join(", ")}</td></tr>`).join("")||`<tr><td colspan=2 class="muted">Aucune activité pour l'instant.</td></tr>`}

function enterApp(){show("#s-app");$("#who").textContent=`${ME.user_id} · ${ME.cohort}`;$("#logout").classList.remove("hidden");loadRecs()}
async function login(code){try{const m=await api("/api/me/"+encodeURIComponent(code.trim().toUpperCase()));ME=m;store.set("sie_code",m.user_id);enterApp()}catch(e){store.del("sie_code");toast(e.message);show("#s-consent")}}

(async function init(){
  THEMES=(await api("/api/themes")).map(t=>t.theme);
  THEMES.forEach(t=>{const o=document.createElement("option");o.value=o.textContent=t;$("#qtheme").appendChild(o)});
  $("#consent-ok").onchange=e=>$("#consent-next").disabled=!e.target.checked;
  $("#consent-next").onclick=()=>show("#s-onboard");
  $("#login-btn").onclick=()=>login($("#login-code").value);
  let cohort=null,themes=[];const upd=()=>{$("#onboard-go").disabled=!(cohort&&themes.length>=3&&themes.length<=5);$("#onboard-msg").textContent=`${themes.length} thème(s) choisi(s)`};
  $$("#cohort .chip").forEach(c=>c.onclick=()=>{$$("#cohort .chip").forEach(x=>x.classList.remove("on"));c.classList.add("on");cohort=c.dataset.v;upd()});
  chips($("#themes"),THEMES,true,[],v=>{themes=v;upd()});
  $("#onboard-go").onclick=async()=>{try{const r=await api("/api/register",{method:"POST",body:JSON.stringify({consent:true,cohort,themes})});
    ME=r;store.set("sie_code",r.user_id);$("#code").textContent=r.user_id;show("#s-code")}catch(e){toast(e.message)}};
  $("#code-ok").onclick=enterApp;
  $$(".tabs button").forEach(b=>b.onclick=()=>{$$(".tabs button").forEach(x=>x.classList.toggle("on",x===b));["recs","cat","me"].forEach(t=>$("#t-"+t).classList.toggle("hidden",t!==b.dataset.tab));
    if(b.dataset.tab==="cat")loadCatalog();if(b.dataset.tab==="me")loadMe();if(b.dataset.tab==="recs")loadRecs()});
  $("#refresh").onclick=loadRecs;$("#qgo").onclick=loadCatalog;$("#q").onkeydown=e=>{if(e.key==="Enter")loadCatalog()};
  $("#logout").onclick=()=>{store.del("sie_code");location.reload()};
  $("#reset").onclick=async()=>{if(!confirm("Effacer tout votre historique ? Cette action est définitive."))return;await api(`/api/me/${encodeURIComponent(ME.user_id)}/history`,{method:"DELETE"});toast("Historique effacé");loadMe()};
  $("#delete").onclick=async()=>{if(!confirm("Supprimer votre compte et toutes vos données ? Cette action est définitive."))return;await api(`/api/me/${encodeURIComponent(ME.user_id)}`,{method:"DELETE"});store.del("sie_code");alert("Compte et données supprimés.");location.reload()};
  const saved=store.get("sie_code");if(saved)login(saved);else show("#s-consent");
})();
