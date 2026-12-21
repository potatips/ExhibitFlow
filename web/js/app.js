"use strict";
const $=s=>document.querySelector(s), $$=s=>[...document.querySelectorAll(s)];
const clamp=(v,a,b)=>Math.min(b,Math.max(a,v)), sleep=ms=>new Promise(r=>setTimeout(r,ms));
const fmt=t=>{t=Math.max(0,t|0);return Math.floor(t/60)+':'+String(t%60).padStart(2,'0')};
const esc=s=>String(s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const UI_FONT='"Be Vietnam Pro",system-ui,-apple-system,sans-serif';
const BEH={
  touching:{c:'#A36800',t:'Touching exhibit'}, holding:{c:'#C95214',t:'Holding / lifting'}, stealing:{c:'#C2272D',t:'Suspected theft'},
  candidate:{c:'#5542C4',t:'Needs review'}, normal:{c:'#636C74',t:'Normal'}
};
const evColor=e=>e.decision==='ANOMALY'?(BEH[e.behavior]||BEH.stealing).c:e.decision==='CANDIDATE'?BEH.candidate.c:BEH.normal.c;
const evLabel=e=>e.decision==='ANOMALY'?(BEH[e.behavior]||BEH.stealing).t:e.decision==='CANDIDATE'?BEH.candidate.t:BEH.normal.t;

/* ---------- Dữ liệu mẫu (cùng schema backend sẽ trả) ---------- */
function makeMock(D=60){
  const k=D/60, S=v=>v*k;
  const arts=[{id:1,name:'Bat Trang ceramic vase',fx:.2,fy:.35},{id:2,name:'Cham statue',fx:.78,fy:.3},
              {id:3,name:'Lacquer painting',fx:.25,fy:.78},{id:4,name:'Bronze drum',fx:.75,fy:.75}];
  const P={
    1:[[0,.5,.97],[8,.5,.6],[20,.55,.55],[36,.8,.65],[40,.75,.82],[43,.75,.82],[52,.5,.7],[60,.15,.97]],
    2:[[2,.05,.9],[10,.2,.6],[14,.2,.42],[19,.2,.42],[28,.45,.4],[36,.6,.3],[44,.95,.5]],
    3:[[8,.95,.9],[16,.85,.6],[22,.75,.82],[26,.75,.82],[34,.5,.9],[42,.3,.95],[48,.1,.97]],
    4:[[18,.05,.5],[26,.15,.7],[31,.25,.85],[38,.25,.85],[46,.45,.6],[56,.5,.97]],
    5:[[30,.6,.97],[38,.7,.6],[47,.78,.37],[53,.78,.37],[56,.92,.6],[60,.99,.9]],
    6:[[0,.9,.5],[12,.6,.45],[24,.5,.3],[40,.35,.45],[60,.05,.5]],
    7:[[34,.1,.95],[44,.35,.55],[58,.6,.4]]};
  const tracks=Object.entries(P).map(([id,w])=>({id:+id,pts:w.map(p=>[S(p[0]),p[1],p[2]])}));
  const ev=(id,track,art,a,b,behavior,decision,conf,reason)=>({id,track,art,start:S(a),end:S(b),behavior,decision,conf,reason,review:null});
  const events=[
    ev(1,2,1,14,19,'touching','ANOMALY',.91,'Right hand placed on ceramic vase body for about 5 seconds; no touch-allowed signage in zone.'),
    ev(2,4,3,31,38,'holding','ANOMALY',.87,'Visitor lifted the painting frame off the mount with both hands for several seconds.'),
    ev(3,5,2,47,53,'stealing','ANOMALY',.93,'Visitor placed a small object into a jacket pocket, looking around before leaving quickly.'),
    ev(4,3,4,22,26,'uncertain','CANDIDATE',.52,'Hand is near the bronze drum but partially occluded; insufficient certainty to conclude.'),
    ev(5,1,4,40,43,'normal','NORMAL',.88,'Standing and pointing toward the exhibit without physical contact.')];
  return {meta:{sequence_id:'demo_01',camera_id:'cam_01',duration:D,fps:25,floor:{w:8,h:6,unit:'m'}},arts,tracks,events};
}

/* ---------- Thống kê dừng chân theo hiện vật (cho quản lý trưng bày; không liên quan cảnh báo) ---------- */
const MAP_EX_OPTS={reach:0.12,still:0.03,minStop:1.0};
function exMetaById(){
  const m=new Map();
  for(const a of (DATA&&DATA.arts)||[])m.set(a.id,a);
  return m;
}
function eventExhibitsFromData(){
  if(!(DATA&&DATA.real&&DATA.arts&&DATA.arts.length))return [];
  const nw=(DATA.meta&&(DATA.meta.nw||DATA.meta.width))||960;
  const nh=(DATA.meta&&DATA.meta.height&&DATA.meta.width)?(DATA.meta.height*(nw/DATA.meta.width)):540;
  return DATA.arts.map((a,idx)=>{
    const hasBox=Array.isArray(a.box)&&a.box.length===4;
    const x=hasBox?clamp(((a.box[0]+a.box[2])/2)/nw,0,1):(idx+0.5)/DATA.arts.length;
    const y=hasBox?clamp(a.box[3]/nh,0,1):0.5;
    return{id:a.id,label:a.name||'',pedestal:!!a.pedestal,x,y};
  });
}
function exData(){
  if(S.running&&S.progress<100){
    if(typeof MAP!=='undefined'&&MAP&&MAP.hist&&MAP.hist.length&&MAP.arts&&MAP.arts.length){
      const key=`${MAP.hist.length}:${MAP.arts.length}`;
      if(!MAP.liveEx||MAP.liveEx.key!==key){
        const meta=exMetaById();
        const exhibits=MAP.arts.map(a=>{const m=meta.get(a.id);return{id:a.id,label:a.label||(m&&m.name)||'',pedestal:a.pedestal!=null?!!a.pedestal:!!(m&&m.pedestal),x:a.x,y:a.y}});
        MAP.liveEx={key,exhibits,stats:EFExhibits.stats(MAP.hist,exhibits,MAP_EX_OPTS),layoutRec:null};
      }
      const curAn=typeof ensureRealAnalytics==='function'?ensureRealAnalytics():null;
      const dz=(curAn&&curAn.an&&curAn.an.space&&curAn.an.space.deadZoneClusters)||[];
      const dur=MAP.hist[MAP.hist.length-1].t||0;
      return{stats:MAP.liveEx.stats,isMetric:false,duration:dur,frames:MAP.hist,exhibits:MAP.liveEx.exhibits,bounds:[0,0,1,1],deadZones:dz,opts:MAP_EX_OPTS,cache:MAP.liveEx,source:'live'};
    }
    return null;
  }
  if(typeof SITEDATA!=='undefined'&&SITEDATA&&SITEDATA.exhibits&&SITEDATA.exhibits.length){
    const stats=SITEDATA.exStats||(SITEDATA.exStats=EFExhibits.stats(SITEDATA.frames,SITEDATA.exhibits));
    const dz=(SITEDATA.analytics&&SITEDATA.analytics.space&&SITEDATA.analytics.space.deadZoneClusters)||[];
    return{stats,isMetric:true,duration:SITEDATA.duration||0,frames:SITEDATA.frames,exhibits:SITEDATA.exhibits,bounds:SITEDATA.bounds,deadZones:dz,opts:{},cache:SITEDATA,source:'site'};
  }
  if(typeof MAP!=='undefined'&&MAP&&MAP.keys&&MAP.keys.length&&MAP.arts&&MAP.arts.length){
    if(!MAP.exFrames){
      MAP.exFrames=(MAP.series&&MAP.series.frames)||MAP.keys.map(k=>({t:k/MAP.fps,people:MAP.frames[k].map(q=>({id:q[0],x:q[1],y:q[2]}))}));
      const meta=exMetaById();
      MAP.exExhibits=MAP.arts.map(a=>{const m=meta.get(a.id);return{id:a.id,label:a.label||(m&&m.name)||'',pedestal:a.pedestal!=null?!!a.pedestal:!!(m&&m.pedestal),x:a.x,y:a.y}});
    }
    if(!MAP.exStats)MAP.exStats=EFExhibits.stats(MAP.exFrames,MAP.exExhibits,MAP_EX_OPTS);
    if(!MAP.analytics&&typeof ensureRealAnalytics==='function')ensureRealAnalytics();
    const dz=(MAP.analytics&&MAP.analytics.space&&MAP.analytics.space.deadZoneClusters)||[];
    const dur=MAP.keys.length?(MAP.keys[MAP.keys.length-1]/Math.max(MAP.fps||25,1)):(D||0);
    if(MAP.exStats.rows.some(r=>r.totalSec>0)||!(DATA&&DATA.real&&DATA.events&&DATA.events.length)){
      return{stats:MAP.exStats,isMetric:false,duration:dur,frames:MAP.exFrames,exhibits:MAP.exExhibits,bounds:[0,0,1,1],deadZones:dz,opts:MAP_EX_OPTS,cache:MAP,source:'map'};
    }
  }
  if(DATA&&DATA.real&&DATA.arts&&DATA.arts.length&&typeof EFExhibits.fromEvents==='function'){
    if(!DATA.eventEx){
      const exhibits=eventExhibitsFromData();
      const totalVisitors=Math.max((DATA.raw&&DATA.raw.summary&&DATA.raw.summary.n_people_tracks)||0,(typeof MAP!=='undefined'&&MAP&&MAP.exStats&&MAP.exStats.visitors)||0);
      const evStats=EFExhibits.fromEvents(DATA.events||[],exhibits,{totalVisitors});
      DATA.eventEx={exhibits,evStats,layoutRec:null};
    }
    const dz=(typeof MAP!=='undefined'&&MAP&&MAP.analytics&&MAP.analytics.space&&MAP.analytics.space.deadZoneClusters)||[];
    const dur=D||(DATA.meta&&DATA.meta.duration)||0;
    return{stats:{visitors:DATA.eventEx.evStats.visitors,rows:DATA.eventEx.evStats.rows},isMetric:false,duration:dur,frames:DATA.eventEx.evStats.frames,exhibits:DATA.eventEx.exhibits,bounds:[0,0,1,1],deadZones:dz,opts:{reach:0.05,still:0.03,minStop:1.0,clusterDist:0.22},cache:DATA.eventEx,source:'events'};
  }
  if(DATA&&!DATA.real&&S.loaded&&DATA.arts&&DATA.arts.length&&DATA.tracks&&DATA.tracks.length){
    if(!DATA.exFrames){
      const dt=.5,frames=[];
      for(let t=0;t<=D+1e-6;t+=dt)frames.push({t:+t.toFixed(3),people:activeAt(t).map(p=>({id:p.id,x:p.fx,y:p.fy}))});
      DATA.exFrames=frames;
      DATA.exExhibits=DATA.arts.map(a=>({id:a.id,label:a.name||'',pedestal:!!a.pedestal,x:a.fx,y:a.fy}));
    }
    if(!DATA.exStats)DATA.exStats=EFExhibits.stats(DATA.exFrames,DATA.exExhibits,MAP_EX_OPTS);
    if(!DATA.analytics&&typeof ensureDemoAnalytics==='function')ensureDemoAnalytics();
    const dz=(DATA.analytics&&DATA.analytics.space&&DATA.analytics.space.deadZoneClusters)||[];
    return{stats:DATA.exStats,isMetric:false,duration:D||0,frames:DATA.exFrames,exhibits:DATA.exExhibits,bounds:[0,0,1,1],deadZones:dz,opts:MAP_EX_OPTS,cache:DATA,source:'demo'};
  }
  return null;
}
function renderLayoutRecs(){
  const box=$('#exLayoutCard');if(!box||typeof EFLayoutRec==='undefined')return;
  const info=exData();box.hidden=!info;if(!info)return;
  const rec=info.cache.layoutRec||(info.cache.layoutRec=EFLayoutRec.recommend({
    frames:info.frames,exhibits:info.exhibits,stats:info.stats,
    deadZones:info.deadZones,bounds:info.bounds,isMetric:info.isMetric
  },info.opts));
  const badge=$('#exLayoutBadge');
  if(rec.status==='imbalanced'){badge.className='status-tag warn';badge.textContent='Needs Rebalancing'}
  else if(rec.status==='balanced'){badge.className='status-tag ok';badge.textContent='Well Balanced'}
  else{badge.className='status-tag';badge.textContent='Limited Data'}
  $('#exLayoutSummary').innerHTML=[
    `<span class="exlayout-chip">Balance <b>${rec.balanceScore}/100</b></span>`,
    `<span class="exlayout-chip hot"><b>${rec.hotCount}</b> Hot</span>`,
    `<span class="exlayout-chip cold"><b>${rec.coldCount}</b> Cold</span>`,
    `<span class="exlayout-chip">Peak <b>${rec.peakConcurrent}</b> concurrent</span>`
  ].join('');
  const list=$('#exLayoutList');
  if(rec.status==='insufficient_exhibits'){
    list.innerHTML='<div class="exlayout-state">At least 2 mapped exhibits are required to generate rearrangement recommendations.</div>';
  }else if(rec.status==='no_stops'){
    list.innerHTML='<div class="exlayout-state">No visitor stops have been recorded at exhibits yet.</div>';
  }else if(rec.status==='balanced'||!rec.recommendations.length){
    list.innerHTML=`<div class="exlayout-state ok">Visitor dwell is well balanced across exhibits (Balance ${rec.balanceScore}/100). No layout changes needed.</div>`;
  }else{
    const typeLabel={swap:'Swap / Interleave',relocate:'Relocate to Open Zone',spread:'Spacing & Signage'};
    const priLabel={high:'High',medium:'Medium',low:'Low'};
    list.innerHTML=rec.recommendations.map(r=>`
      <div class="exrec">
        <div class="exrec-top">
          <span class="exrec-act act-${esc(r.type)}">${esc(typeLabel[r.type]||r.type)}</span>
          <span class="exrec-pri pri-${esc(r.priority)}">${esc(priLabel[r.priority]||r.priority)}</span>
        </div>
        <div class="exrec-title">${esc(r.title)}</div>
        <p class="exrec-reason">${esc(r.reason)}</p>
        <p class="exrec-impact">${esc(r.expectedImpact)}</p>
        ${r.crossTypeWarning?`<p class="exrec-warn">${esc(r.crossTypeWarning)}</p>`:''}
      </div>`).join('');
  }
  $('#exLayoutNote').textContent=`Computed from peak concurrent visitors, stop dwell share across ${rec.totalExhibits} exhibits, spatial clustering, and dead-zone availability${info.source==='events'?' (camera interaction fallback)':''}.`;
}
function renderExStats(){
  const box=$('#exStats');if(!box){renderLayoutRecs();return}
  const info=exData();box.hidden=!info;if(!info){renderLayoutRecs();return}
  const {stats:d,isMetric,duration}=info;
  $('#exRows').innerHTML=d.rows.filter(r=>r.totalSec).map(r=>`<tr><td><b>#${r.id}</b><small>${esc(EFExhibits.kind(r))}</small></td><td>${r.visitors.length} · ${Math.round(r.share*100)}%<small>${r.visitors.map(v=>'#'+v).join(', ')}</small></td><td class="num">${r.totalSec.toFixed(1)} s</td><td class="num">${r.avgSec.toFixed(1)} s</td><td>${EFExhibits.level(r,d.rows)}</td></tr>`).join('');
  const none=d.rows.filter(r=>!r.totalSec).map(r=>'#'+r.id);
  if(!d.rows.some(r=>r.totalSec))$('#exRows').innerHTML='<tr class="none"><td colspan="5">No visitors have stopped in front of exhibits yet.</td></tr>';
  $('#exNone').textContent=none.length?`No stops yet (${none.length} exhibits): ${none.join(', ')}`:'';
  const scopeDesc=isMetric?`within ${EFExhibits.REACH} m in front of the exhibit`:`around the exhibit on the 2D map`;
  $('#exNote').textContent=info.source==='events'
    ?`Estimated from camera interaction events (2D wall-projection fallback) · ${d.visitors} visitors, video ${duration.toFixed(0)} s.`
    :`Estimated from map position: visitor stationary ${scopeDesc} for at least ${EFExhibits.MIN_STOP} s (gaze direction unknown) · ${d.visitors} visitors, video ${duration.toFixed(0)} s.`;
  renderLayoutRecs();
}
if($('#exCsv'))$('#exCsv').onclick=()=>{
  const info=exData();if(!info)return;
  const d=info.stats;
  const rows=[['exhibit','type','stop_visitors','visitors','visitor_share','total_sec','avg_sec','attention_level'],
    ...d.rows.map(r=>[r.id,EFExhibits.kind(r),r.visitors.length,r.visitors.join(' '),r.share.toFixed(2),r.totalSec.toFixed(1),r.avgSec.toFixed(1),EFExhibits.level(r,d.rows)])];
  const csv='\ufeff'+rows.map(r=>r.map(v=>'"'+String(v).replace(/"/g,'""')+'"').join(',')).join('\n');
  const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([csv],{type:'text/csv;charset=utf-8'}));a.download='exhibitflow_dwell.csv';a.click();
};

/* ---------- Convert pipeline result.json to web data ---------- */
function fromResult(res,imgFor,clipFor){
  const v=res.video,fps=v.fps||25,nw=(((res.config||{}).thresholds||{}).CFG||{}).width||960;
  const arts=(res.artifacts||[]).map(a=>({id:a.id,name:a.label||('Exhibit '+a.id),box:a.box,pedestal:!!a.pedestal}));
  const al=Object.fromEntries((res.alerts||[]).map(a=>[a.event_id,a]));
  const why={NORMAL:'No anomalous behavior detected.',CANDIDATE:'Uncertain behavior, needs review.',ANOMALY:'Anomalous behavior detected.'};
  const events=(res.events||[]).map(e=>{const a=al[e.event_id];
    return{id:e.event_id,task:e.task||null,track:e.track_id,art:e.artifact_id,start:e.start_time_s,end:e.end_time_s,onset:EFPlay.alarmOnset(e,a),
      behavior:e.decision==='CANDIDATE'?'uncertain':e.behavior,decision:e.decision,conf:e.vlm_confidence==null?(a?a.confidence:null):e.vlm_confidence,
      reason:(a&&a.evidence)||e.vlm_evidence||why[e.decision]||'',review:null,img:imgFor?imgFor(e):null,clipUrl:clipFor?clipFor(e):null}});
  return{real:true,raw:res,meta:{sequence_id:v.key,camera_id:v.name,duration:v.n_frames/fps,fps,width:v.width,height:v.height,nw},arts,tracks:[],events};
}

/* ---------- Tính toán dẫn xuất ---------- */
let DATA=null, D=60, DER=null;
function posAt(tr,t){const p=tr.pts;if(t<p[0][0]||t>p[p.length-1][0])return null;
  let i=1;while(i<p.length-1&&p[i][0]<t)i++;const a=p[i-1],b=p[i],u=b[0]===a[0]?0:(t-a[0])/(b[0]-a[0]);
  return{fx:a[1]+(b[1]-a[1])*u+Math.sin(t*1.7+tr.id)*.004,fy:a[2]+(b[2]-a[2])*u+Math.cos(t*1.3+tr.id)*.004}}
function activeAt(t){const o=[];for(const tr of DATA.tracks){const p=posAt(tr,t);if(p)o.push({id:tr.id,...p})}return o}
function derive(){
  const W=48,H=36,heat=new Float32Array(W*H),dwell={},journey={},occ=[];
  DATA.arts.forEach(a=>dwell[a.id]={total:0,vis:new Set()});
  for(const tr of DATA.tracks){journey[tr.id]=[];const seen={};
    for(let t=tr.pts[0][0];t<=tr.pts[tr.pts.length-1][0];t+=.5*D/60){const p=posAt(tr,t);if(!p)continue;
      const gx=p.fx*(W-1),gy=p.fy*(H-1);
      for(let y=Math.max(0,gy-3|0);y<Math.min(H,gy+4);y++)for(let x=Math.max(0,gx-3|0);x<Math.min(W,gx+4);x++)heat[y*W+x]+=Math.exp(-((x-gx)**2+(y-gy)**2)/3);
      for(const a of DATA.arts)if(Math.hypot(p.fx-a.fx,p.fy-(a.fy+.07))<.1){dwell[a.id].total+=.5*D/60;dwell[a.id].vis.add(tr.id);
        (seen[a.id]=seen[a.id]||{art:a.id,t0:t,dur:0}).dur+=.5*D/60}}
    journey[tr.id]=Object.values(seen).filter(s=>s.dur>=2*D/60).sort((a,b)=>a.t0-b.t0)}
  for(let t=0;t<D;t+=D/60)occ.push(activeAt(t).length);
  let mx=1e-6;heat.forEach(v=>mx=Math.max(mx,v));
  DER={W,H,heat,mx,dwell,journey,occ};
}

/* ---------- Vẽ chung ---------- */
function fit(c){const r=c.getBoundingClientRect(),d=window.devicePixelRatio||1,w=Math.round(r.width*d),h=Math.round(r.height*d);
  if(c.width!==w||c.height!==h){c.width=w;c.height=h}const x=c.getContext('2d');x.setTransform(d,0,0,d,0,0);return{x,w:r.width,h:r.height}}
const proj=(fx,fy)=>{const s=.45+.55*fy;return{x:.5+(fx-.5)*s,y:.24+.7*fy,s}};
function rr(x,X,Y,W,H,R){x.beginPath();x.roundRect(X,Y,W,H,R)}
function activeEvents(t){return EFPlay.activeEventsAt(DATA.events,t)}
const eventStart=e=>e.onset!=null?e.onset:e.start;
const camName=()=>CAMRES.length>1&&CAMIDX>=0?`CAM ${CAMIDX+1}`:'';
const artCam=()=>DATA.raw&&DATA.raw.artifact_global?'':camName();
const artName=id=>{const a=DATA.arts.find(a=>a.id===id);return a?a.name:''};
const artFull=id=>EFPlay.artText(id,artName(id),artCam());
const bannerText=e=>`Visitor #${e.track}: ${EFPlay.actionText(evLabel(e),e.art,artCam())}${artName(e.art)?' — '+artName(e.art):''}`;

function drawReal(t){
  const {x,w,h}=fit($('#scene'));if(w<30||h<30)return;x.clearRect(0,0,w,h);
  const M=DATA.meta,hasVid=!!S.videoURL,vw=(hasVid&&vid.videoWidth)||M.width,vh=(hasVid&&vid.videoHeight)||M.height;
  const sc=Math.min(w/vw,h/vh),ox=(w-vw*sc)/2,oy=(h-vh*sc)/2,k=vw*sc/M.nw;
  if(!hasVid){x.fillStyle='#141A20';x.fillRect(ox,oy,vw*sc,vh*sc);x.fillStyle='#A9B4BA';x.font='500 13px '+UI_FONT;x.textAlign='center';
    x.fillText('No video selected — showing alerts and exhibit positions only',w/2,h/2);x.textAlign='left'}
  const aev=activeEvents(t);
  for(const a of DATA.arts){const e=aev.find(e=>e.art===a.id&&e.decision!=='NORMAL'),n=aev.find(e=>e.art===a.id);
    if((!S.layers.art&&!e)||(a.pedestal&&!e))continue;
    const [x1,y1,x2,y2]=a.box,X=ox+x1*k,Y=oy+y1*k,col=e?evColor(e):n?'#636C74':'#1B64B8';
    x.strokeStyle=col;x.lineWidth=e?3:2;x.strokeRect(X,Y,(x2-x1)*k,(y2-y1)*k);
    if(S.layers.labels||e){const txt=e?`${a.name} · ${evLabel(e)}`:a.name;x.font='600 11px '+UI_FONT;const tw=x.measureText(txt).width+10;
      x.fillStyle=col;x.fillRect(X,Y-18,tw,18);x.fillStyle='#fff';x.fillText(txt,X+5,Y-5)}}
}
function drawScene(t){
  if(DATA.real)return drawReal(t);
  const {x,w,h}=fit($('#scene')),hasVid=!!S.videoURL;
  if(w<30||h<30)return;
  x.clearRect(0,0,w,h);
  if(!hasVid){
    x.fillStyle='#111920';x.fillRect(0,0,w,h);
    const g=x.createLinearGradient(0,0,0,h*.26);g.addColorStop(0,'#1f2b34');g.addColorStop(1,'#2a3843');x.fillStyle=g;x.fillRect(0,0,w,h*.24);
    const f=x.createLinearGradient(0,h*.24,0,h);f.addColorStop(0,'#18232b');f.addColorStop(1,'#111920');x.fillStyle=f;x.fillRect(0,h*.24,w,h);
    x.strokeStyle='rgba(255,255,255,.05)';x.lineWidth=1;
    for(let i=0;i<=10;i++){const a=proj(i/10,0),b=proj(i/10,1);x.beginPath();x.moveTo(a.x*w,a.y*h);x.lineTo(b.x*w,b.y*h);x.stroke()}
    for(let j=0;j<=8;j++){const a=proj(0,j/8),b=proj(1,j/8);x.beginPath();x.moveTo(a.x*w,a.y*h);x.lineTo(b.x*w,b.y*h);x.stroke()}
    for(const a of DATA.arts){const p=proj(a.fx,a.fy),pw=w*.075*p.s,ph=h*.11*p.s;
      x.fillStyle='#33434f';x.fillRect(p.x*w-pw/2,p.y*h-ph,pw,ph);x.fillStyle='#cbd5ee';
      x.beginPath();x.ellipse(p.x*w,p.y*h-ph-pw*.28,pw*.3,pw*.34,0,0,7);x.fill()}
  }
  const act=activeAt(t),aev=activeEvents(t),L=S.layers;
  // vẽ silhouette khi chưa có video thật
  const boxOf=p=>{const q=proj(p.fx,p.fy),bh=h*.34*q.s,bw=bh*.42;return{x:q.x*w-bw/2,y:q.y*h-bh,w:bw,h:bh,fx:q.x*w,fy:q.y*h}};
  if(!hasVid)for(const p of act){const b=boxOf(p);x.fillStyle='rgba(165,180,210,.28)';rr(x,b.x+b.w*.12,b.y+b.h*.18,b.w*.76,b.h*.8,b.w*.3);x.fill();
    x.beginPath();x.arc(b.x+b.w/2,b.y+b.h*.09,b.w*.2,0,7);x.fill()}
  if(L.art)for(const a of DATA.arts){const p=proj(a.fx,a.fy),pw=w*.085*p.s,ph=h*.15*p.s;x.strokeStyle='#1B64B8';x.lineWidth=2;
    x.strokeRect(p.x*w-pw/2,p.y*h-ph-pw*.3,pw,ph+pw*.3);x.fillStyle='#5B9BEA';x.font='600 11px '+UI_FONT;x.fillText('A'+a.id+' '+a.name,p.x*w-pw/2,p.y*h-ph-pw*.3-5)}
  for(const p of act){const b=boxOf(p),e=aev.find(e=>e.track===p.id&&e.decision!=='NORMAL');
    const col=e?evColor(e):'#2EB872';
    if(L.skel){skeleton(x,b,p,e,t,col)}
    if(L.boxes){x.strokeStyle=col;x.lineWidth=e?3:2;x.strokeRect(b.x,b.y,b.w,b.h);
      if(L.labels){const txt='Visitor #'+p.id+(e?' · '+(e.decision==='CANDIDATE'?'?':BEH[e.behavior].t)+' '+(e.conf*100|0)+'%':'');
        x.font='600 11px '+UI_FONT;const tw=x.measureText(txt).width+10;x.fillStyle=col;x.fillRect(b.x,b.y-18,tw,18);x.fillStyle='#fff';x.fillText(txt,b.x+5,b.y-5)}}}
}
function skeleton(x,b,p,e,t,col){
  const sw=Math.sin(t*6+p.id)*.06,K={h:[.5,.09],n:[.5,.2],ls:[.28,.23],rs:[.72,.23],le:[.2,.42],re:[.8,.42],lw:[.22,.58],rw:[.78,.58],lh:[.38,.55],rh:[.62,.55],lk:[.4+sw,.77],rk:[.6-sw,.77],la:[.4-sw,.97],ra:[.6+sw,.97]};
  const P={};for(const k in K)P[k]=[b.x+K[k][0]*b.w,b.y+K[k][1]*b.h];
  if(e){const a=DATA.arts.find(a=>a.id===e.art),q=proj(a.fx,a.fy),W=x.canvas.width/(window.devicePixelRatio||1),H=x.canvas.height/(window.devicePixelRatio||1);
    const u=Math.min(1,(t-e.start)/1.2),tx=q.x*W,ty=q.y*H-H*.1*q.s;
    P.rw=[P.rw[0]+(tx-P.rw[0])*u,P.rw[1]+(ty-P.rw[1])*u];P.re=[(P.rs[0]+P.rw[0])/2+8,(P.rs[1]+P.rw[1])/2]}
  x.strokeStyle=col;x.lineWidth=2;x.lineCap='round';
  [['n','ls'],['n','rs'],['ls','le'],['le','lw'],['rs','re'],['re','rw'],['ls','lh'],['rs','rh'],['lh','rh'],['lh','lk'],['lk','la'],['rh','rk'],['rk','ra']].forEach(([a,c])=>{x.beginPath();x.moveTo(...P[a]);x.lineTo(...P[c]);x.stroke()});
  x.fillStyle='#fff';for(const k in P){x.beginPath();x.arc(P[k][0],P[k][1],2.2,0,7);x.fill()}
  if(e){x.fillStyle=col;x.beginPath();x.arc(P.rw[0],P.rw[1],6,0,7);x.fill()}
}

function floorRect(w,h){const pad=14,ar=4/3;let W=Math.max(10,w-pad*2),H=W/ar;if(H>Math.max(10,h-pad*2)){H=Math.max(10,h-pad*2);W=H*ar}return{x:(w-W)/2,y:(h-H)/2,w:W,h:H}}
function drawMap(c,o){
  const {x,w,h}=fit(c);if(w<30||h<30)return;
  const R=floorRect(w,h),X=fx=>R.x+fx*R.w,Y=fy=>R.y+fy*R.h;
  x.clearRect(0,0,w,h);
  x.fillStyle='#FFFFFF';rr(x,R.x,R.y,R.w,R.h,6);x.fill();x.strokeStyle='#39424A';x.lineWidth=1.75;x.stroke();
  x.strokeStyle='rgba(18,21,24,.065)';x.lineWidth=1;for(let i=1;i<8;i++){x.beginPath();x.moveTo(X(i/8),R.y);x.lineTo(X(i/8),R.y+R.h);x.stroke()}
  for(let j=1;j<6;j++){x.beginPath();x.moveTo(R.x,Y(j/6));x.lineTo(R.x+R.w,Y(j/6));x.stroke()}
  x.strokeStyle='#39424A';x.lineWidth=2.5;x.beginPath();x.moveTo(X(.5),R.y);x.lineTo(X(.5),Y(.14));x.moveTo(X(.5),Y(.26));x.lineTo(X(.5),Y(.5));x.stroke(); // vách ngăn + cửa
  if(o.heat){const cw=R.w/DER.W,ch=R.h/DER.H;for(let j=0;j<DER.H;j++)for(let i=0;i<DER.W;i++){const v=DER.heat[j*DER.W+i]/DER.mx;if(v<.04)continue;
    x.fillStyle=`hsla(${30-v*22},92%,${50+v*12}%,${.1+v*.5})`;x.fillRect(R.x+i*cw-cw/2,R.y+j*ch-ch/2,cw+1,ch+1)}}
  // camera + FOV
  const cx=X(.5),cy=R.y+R.h+1;x.fillStyle='rgba(232,93,26,.065)';x.beginPath();x.moveTo(cx,cy);x.lineTo(X(.02),Y(.0));x.lineTo(X(.98),Y(.0));x.closePath();x.fill();
  x.fillStyle='#E85D1A';x.beginPath();x.arc(cx,Math.min(cy,R.y+R.h),5.5,0,7);x.fill();
  x.strokeStyle='#FFFFFF';x.lineWidth=1.5;x.stroke();
  for(const a of DATA.arts){if(o.zones){x.setLineDash([4,4]);x.strokeStyle='rgba(27,100,184,.38)';x.lineWidth=1.2;x.beginPath();x.arc(X(a.fx),Y(a.fy),R.w*.1,0,7);x.stroke();x.setLineDash([])}
    x.fillStyle='#1B64B8';rr(x,X(a.fx)-6,Y(a.fy)-6,12,12,3);x.fill();x.font='600 10.5px '+UI_FONT;x.textAlign='center';const nw=x.measureText(a.name).width+12;
    x.fillStyle='rgba(255,255,255,.94)';rr(x,X(a.fx)-nw/2,Y(a.fy)-29,nw,17,4);x.fill();x.strokeStyle='rgba(18,21,24,.12)';x.lineWidth=1;x.stroke();
    x.fillStyle='#121518';x.fillText(a.name,X(a.fx),Y(a.fy)-17);x.textAlign='left'}
  if(o.path){const tr=DATA.tracks.find(t=>t.id===o.path);x.strokeStyle='#E85D1A';x.lineWidth=3;x.lineJoin='round';x.beginPath();
    tr.pts.forEach((p,i)=>i?x.lineTo(X(p[1]),Y(p[2])):x.moveTo(X(p[1]),Y(p[2])));x.stroke();
    const s=tr.pts[0];x.fillStyle='#157347';x.beginPath();x.arc(X(s[1]),Y(s[2]),6,0,7);x.fill();
    DER.journey[o.path].forEach((s,i)=>{const a=DATA.arts.find(a=>a.id===s.art);x.fillStyle='#E85D1A';x.beginPath();x.arc(X(a.fx),Y(a.fy+.07),11,0,7);x.fill();x.fillStyle='#FFFFFF';x.font='700 11.5px '+UI_FONT;x.textAlign='center';x.fillText(i+1,X(a.fx),Y(a.fy+.07)+4);x.textAlign='left'})}
  if(o.live){const t=o.t,aev=activeEvents(t);
    for(const tr of DATA.tracks){const p=posAt(tr,t);if(!p)continue;
      if(o.trails){x.strokeStyle='rgba(21,115,71,.42)';x.lineWidth=2;x.beginPath();let st=false;
        for(let u=Math.max(tr.pts[0][0],t-6*D/60);u<=t;u+=.4*D/60){const q=posAt(tr,u);if(!q)continue;st?x.lineTo(X(q.fx),Y(q.fy)):(x.moveTo(X(q.fx),Y(q.fy)),st=true)}x.stroke()}
      const e=aev.find(e=>e.track===tr.id&&e.decision!=='NORMAL'),col=e?evColor(e):'#157347';
      if(e){const r=10+(Math.sin(t*8)+1)*5;x.strokeStyle=col;x.lineWidth=1.8;x.globalAlpha=.55;x.beginPath();x.arc(X(p.fx),Y(p.fy),r,0,7);x.stroke();x.globalAlpha=1}
      x.fillStyle=col;x.beginPath();x.arc(X(p.fx),Y(p.fy),5.5,0,7);x.fill();x.strokeStyle='#FFFFFF';x.lineWidth=1.5;x.stroke();x.fillStyle='#121518';x.font='600 10.5px '+UI_FONT;x.fillText('#'+tr.id,X(p.fx)+9,Y(p.fy)+3.5)}}
}

/* ===================== Dashboard ===================== */
const CFG=window.EF_CONFIG||{demo:false};
const S={t:0,playing:false,speed:1,videoURL:null,file:null,filter:'all',loaded:false,running:false,cancel:false,jobId:null,
  progress:0,srcName:'',liveStream:false,rtGpu:true,rtVlm:false,layers:{boxes:true,skel:false,labels:true,art:false},mlayers:{trails:true,zones:true,heat:false,all:false},mapTab:'events',mapViewMode:'combined',heatMode:'presence'};
const vid=$('#vid');
let LIVE=null;
let JOBS_FILTER='all';
let globalSSE=null;
S.mode=(()=>{try{return localStorage.getItem('ef_mode')==='rt'?'rt':'batch'}catch{return 'batch'}})();S.liveSim=false;
S.rtGpu=(()=>{try{return localStorage.getItem('ef_rt_gpu')!=='0'}catch{return true}})();
S.rtVlm=(()=>{try{return localStorage.getItem('ef_rt_vlm')==='1'}catch{return false}})();
const EMPTY={meta:{duration:60,camera_id:'',width:1280,height:720,nw:960},arts:[],tracks:[],events:[]};

/* ---------- Backend ---------- */
const NGROK_H={'ngrok-skip-browser-warning':'1'};
async function errText(r){try{const j=await r.json();return j.detail||JSON.stringify(j)}catch{return r.status+' '+r.statusText}}
let sseErrorCount=0;
let sseFallbackPolling=false;

const API={
  direct:(()=>{try{return localStorage.getItem('ef_direct')==='1'}catch{return false}})(),
  base:(()=>{
    try{
      if(localStorage.getItem('ef_direct')==='1')return '';
      const stored=localStorage.getItem('ef_api');
      if(stored!==null&&stored!=='')return stored;
      if(location.protocol!=='file:')return '';
      return '';
    }catch{return ''}
  })(),
  key:(()=>{
    try{
      return (sessionStorage.getItem('ef_be_key')||localStorage.getItem('ef_be_key')||'').trim();
    }catch{return ''}
  })(),
  rememberKey:(()=>{
    try{return localStorage.getItem('ef_be_remember_key')==='1'}catch{return false}
  })(),
  ok:false,
  authRequired:false,
  authenticated:true,
  authError:false,
  streamTicket:'',
  streamTicketExpiresAt:0,
  _connState:'',
  _pingSeq:0,
  _sessionEpoch:0,
  _gpuSeq:0,
  _gpuOnline:false,
  _gpuUrl:'',
  _gpuCliMode:'full',
  _sitesNeedRetry:false,

  isReady(){return this.ok&&(!this.authRequired||this.authenticated)},

  async f(p,o={}){
    const headers={...NGROK_H,...(o.headers||{})};
    if(this.key){
      headers['Authorization']='Bearer '+this.key;
    }
    const url=(p.startsWith('http://')||p.startsWith('https://'))?p:(this.base+p);
    const r=await fetch(url,{...o,headers});
    if(r.status===401){
      this._pingSeq++;
      this._sessionEpoch++;
      this.authRequired=true;
      this.authError=true;
      this.authenticated=false;
      this.streamTicket='';
      this.streamTicketExpiresAt=0;
      this._gpuOnline=false;
      this._gpuUrl='';
      this._sitesNeedRetry=false;
      this._connState='auth';
      disconnectGlobalSSE();
      updateChipAndBanner({ok:true,auth_required:true,authenticated:false});
      const bmsg=$('#beMsg');if(bmsg){bmsg.textContent='access key required';bmsg.style.color='var(--steal)'}
      const gmsg=$('#gpuMsg');if(gmsg){gmsg.textContent='waiting for backend auth';gmsg.style.color='var(--muted)'}
      if(typeof loadSites==='function')loadSites();
      throw EFErr.httpError(401,'Unauthenticated: Backend Access Key (API Key) required');
    }
    if(!r.ok)throw EFErr.httpError(r.status,await errText(r));
    return r;
  },

  async ensureStreamTicket(){
    if(!this.authRequired)return "";
    if(this.streamTicket&&this.streamTicketExpiresAt&&Date.now()<this.streamTicketExpiresAt-60000){
      return this.streamTicket;
    }
    if(!this.isReady())return "";
    try{
      const r=await this.f('/api/auth/stream-token',{method:'POST'});
      const j=await r.json();
      this.authRequired=!!j.auth_required;
      if(!this.authRequired){
        this.streamTicket="";
        return "";
      }
      this.streamTicket=j.ticket||"";
      this.streamTicketExpiresAt=j.expires_at?(j.expires_at*1000):(Date.now()+(j.expires_in||600)*1000);
      return this.streamTicket;
    }catch{
      return this.streamTicket||"";
    }
  },

  async mediaUrl(path){
    if(!path)return '';
    const base=this.base||'';
    let url=(path.startsWith('http://')||path.startsWith('https://')||path.startsWith('blob:')||path.startsWith('data:'))?path:(base+(path.startsWith('/')?'':'/')+path);
    if(url.startsWith('blob:')||url.startsWith('data:'))return url;
    if(!this.authRequired)return url;
    const ticket=await this.ensureStreamTicket();
    if(!ticket)return url;
    const sep=url.includes('?')?'&':'?';
    return url+sep+'st='+encodeURIComponent(ticket);
  },

  async wsUrl(path){
    const httpUrl=await this.mediaUrl(path);
    if(!httpUrl)return '';
    if(httpUrl.startsWith('https://'))return 'wss://'+httpUrl.slice(8);
    if(httpUrl.startsWith('http://'))return 'ws://'+httpUrl.slice(7);
    const proto=(typeof location!=='undefined'&&location.protocol==='https:')?'wss://':'ws://';
    const host=(typeof location!=='undefined'&&location.host)||'127.0.0.1';
    return proto+host+(httpUrl.startsWith('/')?'':'/')+httpUrl;
  },

  async ping(forceRefresh=false){
    const pingSeq=++this._pingSeq;
    const startGpuSeq=this._gpuSeq;
    let nextOk=false,health=null;
    let nextAuthRequired=false,nextAuthenticated=true,nextAuthError=false;
    const headers={...NGROK_H};
    if(this.key)headers['Authorization']='Bearer '+this.key;

    try{
      const target=(this.base||'')+'/api/health';
      const r=await fetch(target,{headers,signal:AbortSignal.timeout(6000)});
      if(r.ok){
        health=await r.json();
        if(health&&typeof health==='object'&&health.ok===true){
          nextOk=true;
          nextAuthRequired=!!health.auth_required;
          nextAuthenticated=health.authenticated!==false;
          nextAuthError=nextAuthRequired&&!nextAuthenticated;
        }
      }
    }catch{}

    if(pingSeq!==this._pingSeq)return;

    this.ok=nextOk;
    if(nextOk){
      this.authRequired=nextAuthRequired;
      this.authenticated=nextAuthenticated;
      this.authError=nextAuthError;
    }else{
      this.authError=false;
    }

    const c=$('#beChip');
    const bmsg=$('#beMsg');
    const nextState=(!this.ok||!health)?'offline':(this.authRequired&&!this.authenticated)?'auth':'ready';
    const stateChanged=nextState!==this._connState;
    this._connState=nextState;

    if(nextState==='offline'){
      if(stateChanged)this._sessionEpoch++;
      this.authError=false;
      this._gpuOnline=false;
      this._gpuUrl='';
      this._sitesNeedRetry=false;
      c.classList.remove('ok','warn','bad');
      c.classList.add('bad');c.querySelector('span').textContent='Backend disconnected';
      c.title='Open Settings to connect backend';
      if(bmsg){
        bmsg.textContent=this.direct?'Same-origin backend not responding':(this.base?'unable to connect':'not connected (enter Backend URL)');
        bmsg.style.color='var(--muted)';
      }
      const gmsg=$('#gpuMsg');if(gmsg){gmsg.textContent='backend not connected';gmsg.style.color='var(--muted)'}
      disconnectGlobalSSE();
      updateChipAndBanner(null);
      if((stateChanged||forceRefresh)&&typeof loadSites==='function')loadSites();
      if((stateChanged||forceRefresh)&&typeof loadJobs==='function')loadJobs();
    }else if(nextState==='auth'){
      if(stateChanged)this._sessionEpoch++;
      this.streamTicket='';
      this.streamTicketExpiresAt=0;
      this._gpuOnline=false;
      this._gpuUrl='';
      this._sitesNeedRetry=false;
      c.classList.remove('ok','warn','bad');
      c.classList.add('bad');c.querySelector('span').textContent='Backend auth required';
      c.title='Open Settings to enter Backend Access Key (API Key)';
      if(bmsg){bmsg.textContent='access key required';bmsg.style.color='var(--steal)'}
      const gmsg=$('#gpuMsg');if(gmsg){gmsg.textContent='waiting for backend auth';gmsg.style.color='var(--muted)'}
      disconnectGlobalSSE();
      updateChipAndBanner(health);
      if((stateChanged||forceRefresh)&&typeof loadSites==='function')loadSites();
      if((stateChanged||forceRefresh)&&typeof loadJobs==='function')loadJobs();
    }else{
      const gpuStale=this._gpuSeq!==startGpuSeq;
      if(bmsg){bmsg.textContent='connected ✓';bmsg.style.color='var(--ok)'}
      let gpuCameOnline=false;
      if(!gpuStale){
        gpuCameOnline=syncGpuStatus(health.gpu);
        updateChipAndBanner(health);
      }
      if(typeof showDetConf==='function')showDetConf(health);if(typeof showVlmSync==='function')showVlmSync(health);
      connectGlobalSSE();
      if(stateChanged||forceRefresh){
        loadGpuConfig();
        if(typeof loadSites==='function')loadSites();
        if(typeof loadJobs==='function')loadJobs();
      }else if((!gpuStale&&gpuCameOnline)||(this._sitesNeedRetry&&this._gpuOnline)){
        if(typeof loadSites==='function')loadSites();
      }
    }
    pollSystem();
  },
  async system(){return (await this.f('/api/system')).json()},
  async start(fd){return (await (await this.f('/api/jobs',{method:'POST',body:fd})).json()).job_id},
  async job(id){return (await this.f(`/api/jobs/${id}`)).json()},
  async result(id){return (await this.f(`/api/jobs/${id}/result`)).json()},
  async cancel(id){try{await this.f(`/api/jobs/${id}/cancel`,{method:'POST'})}catch{}},
  async finish(id){try{await this.f(`/api/jobs/${id}/finish`,{method:'POST'})}catch{}},
  async blob(id,p){try{return URL.createObjectURL(await (await this.f(`/api/jobs/${id}/${p}`)).blob())}catch{return null}}
};

function updateChipAndBanner(health){
  const c=$('#beChip');
  const banner=$('#connBanner');
  const bText=$('#connBannerText');

  if(!API.ok||!health){
    c.className='chip bad';
    c.querySelector('span').textContent='Backend disconnected';
    c.title='Open Settings to connect backend';
    if(banner){
      banner.hidden=false;
      banner.className='conn-banner bad';
      if(bText)bText.textContent='Backend disconnected or Cloudflare Tunnel URL changed. Check the backend/launch.py terminal, copy the new HTTPS URL, and paste it in Settings.';
    }
    return;
  }

  if(API.authRequired&&!API.authenticated){
    c.className='chip bad';
    c.querySelector('span').textContent='Backend auth required';
    c.title='Open Settings to enter Backend Access Key (API Key)';
    if(banner){
      banner.hidden=false;
      banner.className='conn-banner bad';
      if(bText)bText.textContent='Backend server requires authentication. Please enter the Backend Access Key (API Key) in Settings.';
    }
    return;
  }

  const gpu=health.gpu||{};
  const isGpuOnline=!!gpu.online;
  const modelsState=(gpu.models&&gpu.models.state)||'';
  const isGpuReady=(gpu.ready!==undefined)?!!gpu.ready:(isGpuOnline&&(gpu.demo||(modelsState==='ready')||(!!gpu.busy&&modelsState!=='error')));

  c.classList.remove('ok','warn','bad');

  if(!isGpuOnline){
    c.classList.add('warn');
    c.querySelector('span').textContent='Backend ready · GPU offline';
    c.title='History review and alerts still work while GPU is offline. Click to configure GPU.';
    if(banner){
      banner.hidden=false;
      banner.className='conn-banner warn';
      if(bText)bText.textContent='GPU Worker is offline or its URL changed. Analysis history and alerts still work normally. To analyze new videos, check the GPU worker or update its URL in Settings.';
    }
  }else if(gpu.busy&&modelsState!=='error'){
    c.classList.add('ok');
    c.querySelector('span').textContent='Backend + GPU ready (GPU busy)';
    c.title=`GPU Worker is processing a task at ${gpu.url||'remote'}`;
    if(banner)banner.hidden=true;
  }else if(!isGpuReady){
    c.classList.add('warn');
    const mMsg=(gpu.models&&gpu.models.msg)||'';
    if(modelsState==='loading'){
      c.querySelector('span').textContent='Backend ready · GPU loading models';
      c.title=`GPU Worker: ${mMsg||'downloading & warming up models'}`;
      if(banner){
        banner.hidden=false;
        banner.className='conn-banner warn';
        if(bText)bText.textContent=`GPU Worker is loading models (${mMsg||'please wait…'}).`;
      }
    }else if(modelsState==='idle'){
      c.querySelector('span').textContent='Backend ready · GPU idle (models unloaded)';
      c.title='GPU Worker is online but models have not been loaded yet';
      if(banner){
        banner.hidden=false;
        banner.className='conn-banner warn';
        if(bText)bText.textContent='GPU Worker has not loaded models yet (idle state).';
      }
    }else{
      c.querySelector('span').textContent='Backend ready · GPU model error';
      c.title=`GPU Worker: ${mMsg||'model loading error'}`;
      if(banner){
        banner.hidden=false;
        banner.className='conn-banner warn';
        if(bText)bText.textContent=`GPU Worker failed to load models (${mMsg||'check GPU_server logs'}).`;
      }
    }
  }else{
    c.classList.add('ok');
    let txt='Backend + GPU ready';
    if(gpu.busy)txt='Backend + GPU ready (GPU busy)';
    else if(gpu.demo)txt='Backend + GPU ready (Demo)';
    c.querySelector('span').textContent=txt;
    c.title=`GPU Worker online at ${gpu.url||'remote'}`+(health.queue_length!=null?` · Queue: ${health.queue_length}`:'');
    if(banner)banner.hidden=true;
  }

  const msg=$('#gpuMsg');
  if(msg){
    if(isGpuOnline){
      msg.textContent='online ✓'+(gpu.demo?' (demo)':gpu.busy?' (busy)':'')+(gpu.url?' · '+gpu.url:'');
      msg.style.color='var(--ok)';
    }else{
      const errTxt=formatGpuError(gpu.error);
      msg.textContent='offline ✗'+(errTxt?' ('+errTxt+')':'');
      msg.style.color='var(--warn)';
    }
  }
}

function formatGpuError(raw){
  if(!raw)return '';
  const s=String(raw).trim();
  if(!s)return '';
  const low=s.toLowerCase();
  if(low.startsWith('<!doctype')||low.startsWith('<html')||/<html[\s>]/i.test(s.slice(0,512))){
    const cfCode=(s.match(/errorCode:\s*(\d+)/i)||s.match(/<span[^>]*>\s*Error\s*<\/span>\s*<span[^>]*>\s*(\d+)\s*<\/span>/i)||[])[1];
    if(cfCode||/cloudflare tunnel/i.test(s)){
      return cfCode
        ?`Cloudflare Tunnel disconnected (Error ${cfCode} — GPU Worker offline or stale tunnel URL)`
        :'Cloudflare Tunnel failed to reach GPU Worker';
    }
    const titleMatch=s.match(/<title[^>]*>([\s\S]*?)<\/title>/i);
    const title=titleMatch?titleMatch[1].replace(/\s+/g,' ').trim():'';
    return title?title.slice(0,140):'GPU Worker returned an HTML error page';
  }
  const clean=s.replace(/\s+/g,' ').trim();
  return clean.length>220?clean.slice(0,217)+'...':clean;
}

async function loadGpuConfig(){
  if(!API.isReady())return;
  const epoch=API._sessionEpoch;
  try{
    const cfg=await(await API.f('/api/config/gpu')).json();
    if(epoch!==API._sessionEpoch||!API.isReady())return;
    const urlInput=$('#gpuUrl');const tokInput=$('#gpuToken');
    if(urlInput&&document.activeElement!==urlInput){
      const nextVal=cfg.url||'';
      if(!urlInput.value||urlInput.value===nextVal||urlInput.value===(urlInput.dataset.syncedUrl||'')){
        urlInput.value=nextVal;
      }
      urlInput.dataset.syncedUrl=nextVal;
    }
    if(tokInput){
      tokInput.placeholder=cfg.has_token?'saved (enter new value to change)':'GPU security token';
      tokInput.value='';
    }
  }catch{}
}

function syncGpuStatus(gpu){
  const g=gpu||{};
  const nextOnline=!!g.online;
  const nextUrl=(g.url||'').trim().replace(/\/+$/,'');
  const becameOnline=nextOnline&&(!API._gpuOnline||(!!nextUrl&&!!API._gpuUrl&&nextUrl!==API._gpuUrl));
  API._gpuOnline=nextOnline;
  if(nextUrl||!nextOnline)API._gpuUrl=nextUrl;
  if(g.cli_mode)API._gpuCliMode=g.cli_mode;
  else if(!nextOnline)API._gpuCliMode='full';
  if(typeof renderRealtimeSettingsUI==='function')renderRealtimeSettingsUI();
  return becameOnline;
}

let _sseConnecting=false;
let _sseEpoch=0;
async function connectGlobalSSE(){
  if(!API.isReady()||typeof EventSource==='undefined'){disconnectGlobalSSE();return}
  if(globalSSE||_sseConnecting||sseFallbackPolling)return;
  const epoch=++_sseEpoch;
  _sseConnecting=true;
  try{
    const url=await API.mediaUrl('/api/events');
    if(epoch!==_sseEpoch||!API.isReady()||sseFallbackPolling||globalSSE)return;
    const es=new EventSource(url);
    globalSSE=es;
    es.onopen=()=>{if(globalSSE===es)sseErrorCount=0};
    es.addEventListener('gpu_status',e=>{
      if(globalSSE!==es)return;
      try{
        const gpu=JSON.parse(e.data);
        updateChipAndGpuUI(gpu);
      }catch{}
    });
    es.addEventListener('job_update',e=>{
      if(globalSSE!==es)return;
      try{
        if(typeof loadJobs==='function')loadJobs();
      }catch{}
    });
    es.addEventListener('alert_reviewed',e=>{
      if(globalSSE!==es)return;
      try{const evData=JSON.parse(e.data);applyAlertReviewLive(evData)}catch{}
    });
    es.onerror=()=>{
      if(globalSSE!==es)return;
      sseErrorCount++;
      if(sseErrorCount>=3){
        sseFallbackPolling=true;
        disconnectGlobalSSE();
      }
    };
  }catch{if(epoch===_sseEpoch)globalSSE=null}
  finally{if(epoch===_sseEpoch)_sseConnecting=false}
}
function disconnectGlobalSSE(){
  _sseEpoch++;
  _sseConnecting=false;
  if(globalSSE){try{globalSSE.close()}catch{}globalSSE=null}
}
function updateChipAndGpuUI(gpu,forceSites=false){
  if(!API.isReady()){
    updateChipAndBanner(API.ok?{ok:true,authenticated:API.authenticated,auth_required:API.authRequired}:null);
    return null;
  }
  API._gpuSeq++;
  updateChipAndBanner({ok:true,authenticated:API.authenticated,auth_required:API.authRequired,gpu});
  const becameOnline=syncGpuStatus(gpu);
  const isOnline=!!(gpu&&gpu.online);
  if((becameOnline||((forceSites||API._sitesNeedRetry)&&isOnline))&&typeof loadSites==='function'){
    return loadSites();
  }
  return null;
}
function applyAlertReviewLive(evData){
  if(!evData)return;
  if(DATA&&DATA.events){
    const ev=DATA.events.find(x=>String(x.id)===String(evData.event_id)||String(x.alert_id)===String(evData.alert_id)||(S.jobId&&`${S.jobId}:${x.id}`===String(evData.alert_id)));
    if(ev)ev.review=evData.review;
  }
  renderAlerts();
}

/* ---------- Nhật ký, trạng thái ---------- */
/* Bỏ dòng thanh tiến trình tải model (tqdm / huggingface: "Fetching 1 files: 100%|███| …") */
const noisyLog=l=>/\d+%\||it\/s|s\/it|^Fetching \d+ files|\[\d+:\d+<|[█▏▎▍▌▋▊▉]/.test(l);
/* Chỉ hiện tên bước đang chạy (không hiện log thô của pipeline như [DMA] ..., đường dẫn checkpoint) */
function stageLine(j,seen){if(j.status==='running'&&!seen.has('run')){seen.add('run');logLine('Analyzing video…')}}
function logLine(m,isErr){const el=$('#srcmsg');el.textContent=m;el.className='srcmsg'+((isErr||/^(Error|No |Camera |Missing|Failed)/i.test(m))?' err':'')}
function setStatus(t){$('#vstat').textContent=t}
function setBusy(b){S.running=b;$('#modeSel').classList.toggle('lock',b);$('#runBtn').disabled=b;$('#stopBtn').disabled=!b;$('#uploadBtn').disabled=b;$('#src').disabled=b;$('#camSel').disabled=b;$('#camUrl').disabled=b;if(b){$('#runBtn').textContent='Running…';$('#stopBtn').textContent='Stop'}else{S.forceCancel=false;$('#stopBtn').textContent='Stop';if($('#forceCancelBtn'))$('#forceCancelBtn').hidden=true;applySourceUI();if(typeof renderExStats==='function')renderExStats()}if(typeof renderCalBox==='function')renderCalBox()}

/* ---------- System status ---------- */
let SYS=null;const sim={cpu:6,ram:2.4,gpu:0,vram:.3};
const ring=(pct,main,sub,label,col)=>`<div class="ring"><svg viewBox="0 0 80 80"><circle cx="40" cy="40" r="34" class="rbg"/><circle cx="40" cy="40" r="34" class="rfg" style="stroke:${col};stroke-dasharray:${(clamp(pct,0,100)/100*213.6).toFixed(1)} 213.6"/></svg><div class="rtxt"><b>${main}</b><small>${esc(sub)}</small></div><span>${label}</span></div>`;
function renderSystem(){
  if(!$('#rings'))return;                    // System status card removed from page
  const c=SYS&&SYS.cpu,r=SYS&&SYS.ram,g=SYS&&SYS.gpus&&SYS.gpus[0],na='—';
  $('#rings').innerHTML=[
    ring(c?c.pct:0,c?c.pct.toFixed(1)+'%':na,c?'load '+c.load:'','CPU','#5B9BEA'),
    ring(r?r.used_gb/r.total_gb*100:0,r?r.used_gb+' GB':na,r?'/ '+r.total_gb+' GB':'','RAM','#7B6CE0'),
    ring(g?g.util:0,g?Math.round(g.util)+'%':na,g?g.name:'','GPU','#2E9B6A'),
    ring(g?g.mem_used_gb/g.mem_total_gb*100:0,g?g.mem_used_gb+' GB':na,g?'/ '+g.mem_total_gb+' GB':'','VRAM','#E0601C')].join('');
  $('#sysTag').textContent=SYS?(API.ok?'':'simulated'):'no data yet'}
async function pollSystem(){
  if(!$('#rings'))return;
  if(API.isReady()){try{SYS=await API.system()}catch{SYS=null}}
  else if(CFG.demo){const j=(v,a,b,s)=>clamp(v+(Math.random()-.5)*s,a,b),busy=S.running;
    sim.cpu=j(sim.cpu,busy?40:2,busy?85:12,6);sim.ram=j(sim.ram,2,busy?9:3.5,.4);sim.gpu=j(sim.gpu,busy?30:0,busy?95:3,10);sim.vram=j(sim.vram,busy?4:.3,busy?12:.6,.5);
    SYS={cpu:{pct:+sim.cpu.toFixed(1),load:+(sim.cpu/25).toFixed(2)},ram:{used_gb:+sim.ram.toFixed(1),total_gb:33.7},gpus:[{name:'Tesla T4',util:sim.gpu,mem_used_gb:+sim.vram.toFixed(1),mem_total_gb:15}]}}
  else SYS=null;
  renderSystem()}

/* ---------- Data rendering ---------- */
const LEVEL={stealing:['High','hi'],holding:['Medium','mid'],touching:['Low','lo']};
function listEvents(){if(!S.liveSim)return DATA.events;
  return DATA.events.filter(e=>e.start<=S.t).map(e=>e.end<=S.t?e:{...e,decision:'CANDIDATE',behavior:'uncertain',conf:null,reason:'Touching (waiting for verdict)',provisional:true})}
function renderKpis(){
  const ev=listEvents(),an=ev.filter(e=>e.decision==='ANOMALY').length,cand=ev.filter(e=>e.decision==='CANDIDATE').length;
  const pct=clamp(Math.round(S.progress),0,100);
  const srcText=S.srcName||'No source selected';
  const evSub=ev.length?(cand?`${an} anomalies · ${cand} need review`:`${an} anomalies in session`):'No events recorded yet';
  let alertTag='<span class="kpi-tag idle">Pending</span>',alertSub='No session data yet';
  if(an){alertTag='<span class="kpi-tag">Needs review</span>';alertSub='Exhibit tampering detected'}
  else if(S.running){alertTag='<span class="kpi-tag warn">Processing</span>';alertSub='Scanning frames'}
  else if(S.loaded){alertTag='<span class="kpi-tag">Normal</span>';alertSub='No anomalous behavior'}
  $('#kpis').innerHTML=[
    `<div class="kpi"><div class="kpi-head"><small>Video Source</small></div><b class="kpi-val sm${S.srcName?'':' muted'}" title="${esc(srcText)}">${esc(srcText)}</b><span class="kpi-sub">${S.mode==='rt'?'Realtime mode':'Video file mode'}</span></div>`,
    `<div class="kpi"><div class="kpi-head"><small>Processing Progress</small></div><b class="kpi-val">${pct}%</b><div class="kpi-bar"><i style="width:${pct}%"></i></div></div>`,
    `<div class="kpi${an?' red':''}"><div class="kpi-head"><small>Anomaly Alerts</small>${alertTag}</div><b class="kpi-val">${an}</b><span class="kpi-sub">${alertSub}</span></div>`,
    `<div class="kpi"><div class="kpi-head"><small>Total Events</small></div><b class="kpi-val">${ev.length}</b><span class="kpi-sub">${evSub}</span></div>`
  ].join('')}
function thumb(e){const c=document.createElement('canvas');c.width=240;c.height=150;const x=c.getContext('2d'),col=evColor(e);
  x.fillStyle='#18232b';x.fillRect(0,0,240,150);x.fillStyle='#1d2740';x.fillRect(0,0,240,40);
  x.fillStyle='#33434f';x.fillRect(130,70,50,60);x.fillStyle='#cbd5ee';x.beginPath();x.ellipse(155,64,15,17,0,0,7);x.fill();
  x.fillStyle='rgba(165,180,210,.4)';rr(x,70,40,42,95,14);x.fill();x.beginPath();x.arc(91,36,11,0,7);x.fill();
  x.strokeStyle=col;x.lineWidth=3;x.strokeRect(62,22,58,118);x.strokeStyle='#5B9BEA';x.strokeRect(122,44,66,92);
  x.strokeStyle=col;x.lineWidth=4;x.beginPath();x.moveTo(108,78);x.lineTo(138,76);x.stroke();return c.toDataURL()}
let _noImgCache='';
function noImg(){if(_noImgCache)return _noImgCache;const c=document.createElement('canvas');c.width=240;c.height=150;const x=c.getContext('2d');x.fillStyle='#141A20';x.fillRect(0,0,240,150);
  x.fillStyle='#9AA4AD';x.font='500 12.5px '+UI_FONT;x.textAlign='center';x.fillText('No evidence image',120,78);return (_noImgCache=c.toDataURL())}
function reviewBadge(rv){return rv==='ok'?'<span class="st ok">✓ Confirmed</span>':'<span class="st no">Dismissed</span>'}
async function renderAlerts(){
  const box=$('#alerts');
  if(!box)return;
  const list=listEvents().filter(e=>S.filter==='all'||e.decision===S.filter);
  if(!list.length){box.innerHTML='<p class="note empty">No alerts yet.</p>';return}
  box.innerHTML=list.map(e=>{
    const lab=e.provisional?'Touching':evLabel(e),col=e.provisional?'#C98A00':evColor(e);
    if(!e.img)e.img=DATA.real?noImg():thumb(e);
    const reasonText=(e.reason||'').trim();
    const whyHtml=reasonText?`<div class="why">“${esc(reasonText)}”</div>`:'';
    const t0=eventStart(e);
    const seekBtn=`<button type="button" class="btn sm" data-seek="${t0}">Replay</button>`;
    const rvPart=e.review?reviewBadge(e.review)
      :(e.decision==='NORMAL'||e.provisional)?'':`<button type="button" class="btn sm" data-rv="ok" data-id="${e.id}">Confirm</button><button type="button" class="btn sm" data-rv="no" data-id="${e.id}">Dismiss</button>`;
    return`<div class="al" data-id="${e.id}" style="--c:${col}"><img src="${e.img}" data-seek="${t0}" alt="" onerror="this.onerror=null;this.src=noImg()">
      <div><div class="hd"><span class="badge">${lab}</span><b>Visitor #${e.track}</b><span class="meta">→ ${esc(artFull(e.art))}</span></div>
      <div class="meta">${fmt(t0)}–${fmt(e.end)} · Confidence ${e.conf==null?'—':((e.conf*100)|0)+'%'}</div>
      ${whyHtml}<div class="acts">${seekBtn}${rvPart}</div></div></div>`}).join('');
}
function renderTimeline(){const tl=$('#tl');tl.querySelectorAll('.seg').forEach(n=>n.remove());
  const seg=(e,from,to,col,label)=>{const d=document.createElement('div');d.className='seg';d.style.cssText=`left:${from/D*100}%;width:${(to-from)/D*100}%;background:${col}`;d.title=`#${e.track} ${label}`;d.dataset.seek=from;tl.append(d)};
  listEvents().forEach(e=>{
    if(e.onset!=null){const wait={...e,decision:'CANDIDATE',behavior:'uncertain'};seg(e,e.start,e.onset,evColor(wait),EFPlay.actionText(evLabel(wait),e.art,artCam()))}
    seg(e,eventStart(e),e.end,evColor(e),EFPlay.actionText(evLabel(e),e.art,artCam()))});
  const o=DER.occ;if(DATA.real||!o.length||Math.max(...o)===0){$('#occ').innerHTML='';return}
  const m=Math.max(...o),pts=o.map((v,i)=>`${i/(o.length-1)*100},${100-v/m*70-4}`).join(' ');
  $('#occ').setAttribute('viewBox','0 0 100 100');$('#occ').innerHTML=`<polyline points="0,100 ${pts} 100,100" fill="rgba(25,35,43,.07)" stroke="rgba(25,35,43,.4)" stroke-width=".8" vector-effect="non-scaling-stroke"/>`}
function renderAll(){renderKpis();renderAlerts();renderTimeline();renderExStats();if(typeof renderAnalytics==='function')renderAnalytics()}

const MASK_EDIT={mode:'add',busy:false,arts:[],hoverId:null,drag:null,pendingPt:null,fetchedFor:null,presetCheckedFor:null,presetExists:false,presetCount:0,frozen:false,frozenCanvas:null,refRect:null};
function isLiveMaskReady(){return !!(S.jobId&&LIVE&&!LIVE.preview)}
function syncMaskEditorUI(){
  const ready=isLiveMaskReady();
  const st=$('#maskEditorStatus');
  if(st)st.textContent=ready?(MASK_EDIT.frozen?'Frozen frame · editing enabled':'Live · editing enabled'):'No active Realtime GPU session';
  ['#maskModeAdd','#maskModeDel','#maskFreezeBtn','#maskResegBtn','#maskClearBtn','#maskSavePresetBtn'].forEach(sel=>{
    const el=$(sel);if(el)el.disabled=!ready;
  });
  if($('#maskLoadPresetBtn'))$('#maskLoadPresetBtn').disabled=!(ready&&MASK_EDIT.presetExists);
  if($('#maskModeAdd'))$('#maskModeAdd').classList.toggle('on',MASK_EDIT.mode==='add');
  if($('#maskModeDel'))$('#maskModeDel').classList.toggle('on',MASK_EDIT.mode==='del');
  const fb=$('#maskFreezeBtn');
  if(fb){fb.setAttribute('aria-pressed',MASK_EDIT.frozen?'true':'false');fb.textContent=MASK_EDIT.frozen?'Unfreeze (Live)':'Freeze Frame'}
  const rc=$('#maskRefCanvas');
  if(rc){rc.classList.toggle('active',ready);rc.classList.toggle('del',ready&&MASK_EDIT.mode==='del')}
  if($('#maskCountPill'))$('#maskCountPill').textContent=`${MASK_EDIT.arts.length} exhibit${MASK_EDIT.arts.length===1?'':'s'}`;
}
function resetMaskEditor(){
  MASK_EDIT.mode='add';MASK_EDIT.busy=false;MASK_EDIT.arts=[];MASK_EDIT.hoverId=null;MASK_EDIT.drag=null;MASK_EDIT.pendingPt=null;MASK_EDIT.fetchedFor=null;MASK_EDIT.presetCheckedFor=null;MASK_EDIT.presetExists=false;MASK_EDIT.presetCount=0;MASK_EDIT.frozen=false;MASK_EDIT.frozenCanvas=null;MASK_EDIT.refRect=null;
  if($('#maskLoadPresetBtn'))$('#maskLoadPresetBtn').textContent='Load Preset';
  renderMaskChips();
  syncMaskEditorUI();
}
function hideLive(){if(LIVE&&LIVE._wsClose){try{LIVE._wsClose()}catch{}}LIVE=null;resetMaskEditor();const img=$('#liveimg');img.onload=null;img.onerror=null;img.hidden=true;$('#rthud').hidden=true;const u=img.src;if(u&&u.startsWith('blob:'))URL.revokeObjectURL(u);img.removeAttribute('src')}
function loadData(data,videoURL,opts={}){
  hideLive();S.liveSim=false;
  DATA=data;D=data.meta.duration;derive();S.t=0;S.loaded=true;S.filter='all';
  if(videoURL&&videoURL!==S.videoURL){S.videoURL=videoURL;vid.src=videoURL}
  vid.hidden=!S.videoURL;$('#vmsg').hidden=true;
  document.body.classList.toggle('real',!!data.real);
  S.layers.art=data.real?!opts.liveVideo:false;S.layers.labels=true;
  $$('#layers [data-l="art"]').forEach(b=>b.classList.toggle('on',S.layers.art));
  $$('#layers [data-l="labels"]').forEach(b=>b.classList.toggle('on',S.layers.labels));
  $('#map').hidden=false;$('#mapNote').hidden=true;
  S.srcName=opts.name||(data.real?data.meta.camera_id:(S.file?S.file.name:'Sample data'));
  $$('#filters .tg').forEach(b=>b.classList.toggle('on',b.dataset.f==='all'));
  setPlaying(false);renderAll()}
function resetData(){resetMap();hideLive();S.liveSim=false;DATA=EMPTY;D=60;derive();S.loaded=false;S.t=0;document.body.classList.remove('real');$('#map').hidden=false;$('#mapNote').hidden=true;setPlaying(false);renderAll()}

/* ---------- Map 2D thật (multicam-2d-floorplan-tracker qua backend): ảnh map + vị trí người / hiện vật ---------- */
const MAP0=()=>({ver:-1,img:null,people:[],arts:[],frames:null,keys:null,fps:25,shown:0,hist:[],flagged:new Map(),series:null,part:null,heat:null,analytics:null,exStats:null,exFrames:null,exExhibits:null,layoutRec:null,liveDots:null,liveAnAt:0,liveAnLen:0,liveEx:null});
let MAP=MAP0();
function resetMap(){MAP=MAP0();if(typeof SITEDATA!=='undefined')SITEDATA=null}
const newLiveDots=()=>({cam:null,dots:new Map(),trails:new Map(),flagged:new Map(),at:0});
function feedLiveDots(box,people,cam,events,hasFrame){
  if(!box||!hasFrame)return;
  const ld=box.liveDots||(box.liveDots=newLiveDots());
  if(cam&&ld.cam&&cam!==ld.cam){ld.dots.clear();ld.trails.clear();ld.flagged.clear()}
  if(cam)ld.cam=cam;
  const now=performance.now(),seen=new Set();ld.at=now;
  for(const e of events||[]){if(e.id!=null&&!ld.flagged.has(e.id))ld.flagged.set(e.id,e.behavior||'touching')}
  for(const p of people||[]){
    if(!Number.isFinite(p.x)||!Number.isFinite(p.y))continue;
    seen.add(p.id);
    const cur=ld.dots.get(p.id);
    if(!cur)ld.dots.set(p.id,{x:p.x,y:p.y,tx:p.x,ty:p.y,t:now,seen:now,state:p.state||'idle'});
    else{cur.tx=p.x;cur.ty=p.y;cur.seen=now;cur.state=p.state||cur.state}
    if(p.state==='alert'&&!ld.flagged.has(p.id))ld.flagged.set(p.id,'stealing');
    const tr=ld.trails.get(p.id)||[];const lp=tr[tr.length-1];
    if(!lp||Math.hypot(p.x-lp[0],p.y-lp[1])>0.01){tr.push([p.x,p.y]);if(tr.length>240)tr.shift();ld.trails.set(p.id,tr)}
  }
  for(const[id,d]of ld.dots)if(!seen.has(id)&&now-d.seen>380)ld.dots.delete(id);
}
function liveSceneFromDots(ld){
  if(!ld)return null;
  const now=performance.now();
  for(const d of ld.dots.values()){
    const dt=Math.min(0.1,(now-(d.t||now))/1000);d.t=now;
    const a=1-Math.exp(-dt/0.075);
    d.x+=(d.tx-d.x)*a;d.y+=(d.ty-d.y)*a;
  }
  const mode=S.mapViewMode||'combined';
  if(mode==='trails'){
    const trails=[];
    for(const[id,beh]of ld.flagged){
      const d=ld.dots.get(id),tr=ld.trails.get(id)||[];
      const pts=tr.length?tr.map(q=>[q[0],q[1]]):[];
      if(d)pts.push([d.x,d.y]);
      if(pts.length)trails.push({id,behavior:beh,pts});
    }
    return{filtered:true,people:[],trails};
  }
  const people=[];
  for(const[id,d]of ld.dots){
    const beh=ld.flagged.get(id);
    people.push(beh?{id,x:d.x,y:d.y,behavior:beh}:{id,x:d.x,y:d.y});
  }
  return{filtered:false,combined:true,people,trails:[],flaggedCount:ld.flagged.size};
}
async function pollMap(id,alive,full){
  try{const d=await(await API.f(`/api/jobs/${id}/map/data${full?'?full=1':''}`)).json();
    if(!alive()&&!full)return;
    if(d.has_map&&d.version!==MAP.ver){const u=await API.blob(id,'map');if(u){const im=new Image();im.onload=()=>{MAP.img=im};im.src=u;MAP.ver=d.version}}
    const prevArts=MAP.arts.length;
    MAP.people=d.people||[];MAP.arts=d.artifacts||[];MAP.fps=d.fps||MAP.fps;
    const artsChanged=MAP.arts.length!==prevArts;
    if(artsChanged)MAP.part=null;
    if(!full&&d.frame>=0){const t=d.frame/MAP.fps,last=MAP.hist[MAP.hist.length-1];
      if(!last||t>last.t){MAP.hist.push({t,people:MAP.people.map(p=>({id:p.id,x:p.x,y:p.y}))});
        for(const p of MAP.people)if(p.state==='alert'&&!MAP.flagged.has(p.id))MAP.flagged.set(p.id,{id:p.id,behavior:'stealing',start:t})}
      feedLiveDots(MAP,MAP.people,null,null,d.has_frame!==false);
      if(MAP.hist.length>0&&(MAP.hist.length!==MAP.liveAnLen||artsChanged)){
        const now=performance.now();
        if(!MAP.liveAnAt||now-MAP.liveAnAt>=2000){
          MAP.liveAnAt=now;MAP.liveAnLen=MAP.hist.length;
          if(typeof renderAnalytics==='function')renderAnalytics();
          if(typeof renderExStats==='function')renderExStats();
        }
      }
    }
    if(full&&d.frames){MAP.frames=d.frames;MAP.keys=Object.keys(d.frames).map(Number).sort((a,b)=>a-b);MAP.series=null;MAP.part=null;MAP.heat=null;MAP.analytics=null;MAP.exStats=null;MAP.exFrames=null;MAP.exExhibits=null;MAP.layoutRec=null;if(typeof renderAnalytics==='function')renderAnalytics();if(typeof renderExStats==='function')renderExStats()}
  }catch(err){console.warn('pollMap error:',err)}}
async function mapLoop(id,alive){while(alive()){await pollMap(id,alive,false);await sleep(LIVE?150:1000)}}
function mapScene(t){
  const done=!LIVE&&!!MAP.keys&&MAP.keys.length>0;
  if(done){
    if(!MAP.series){const frames=MAP.keys.map(k=>({t:k/MAP.fps,people:MAP.frames[k].map(q=>({id:q[0],x:q[1],y:q[2]}))}));
      MAP.series={frames,tracks:EFPlay.buildTracks(frames)}}
    const events=DATA.events.filter(e=>e.decision==='ANOMALY').map(e=>({id:e.track,behavior:e.behavior,start:eventStart(e)}));
    return{frames:MAP.series.frames,tracks:MAP.series.tracks,events,t:S.videoURL?t:Infinity,live:false}}
  const frames=MAP.hist,last=frames[frames.length-1],live=!!LIVE||S.running;
  return{frames,tracks:EFPlay.buildTracks(frames),events:[...MAP.flagged.values()],t:live||!S.videoURL?(last?last.t:0):t,live}}
function smoothTrailPts(pts){
  if(!pts||pts.length<3)return pts||[];
  let cur=pts;
  for(let pass=0;pass<2;pass++){
    const nxt=[cur[0]];
    for(let i=1;i<cur.length-1;i++){
      nxt.push([(cur[i-1][0]+cur[i][0]*2+cur[i+1][0])/4,(cur[i-1][1]+cur[i][1]*2+cur[i+1][1])/4]);
    }
    nxt.push(cur[cur.length-1]);
    cur=nxt;
  }
  return cur;
}
function drawScenePeople(x,scene,X,Y,ink,metricStroke,clipBox){
  if(clipBox){x.save();x.beginPath();x.roundRect(clipBox[0],clipBox[1],clipBox[2],clipBox[3],6);x.clip()}
  if(!scene.filtered){
    for(const p of scene.people){
      const px=X(p.x),py=Y(p.y),isFlag=!!p.behavior,col=isFlag?(BEHC[p.behavior]||BEHC.stealing):'#3DDC97',r=isFlag?7:5;
      x.fillStyle=col;x.beginPath();x.arc(px,py,r,0,7);x.fill();
      if(isFlag){x.strokeStyle='#0B0F13';x.lineWidth=1.5;x.stroke()}
      else if(metricStroke){x.strokeStyle='#0B5D3B';x.lineWidth=1.5;x.stroke()}
      x.fillStyle=ink;x.font='600 10px '+UI_FONT;x.textAlign='left';x.fillText('#'+p.id,px+9,py+3)}
    MAP.shown=scene.people.length;MAP.unit='people'}
  else{
    for(const r of scene.trails)drawPersonPath(x,smoothTrailPts(r.pts.map(q=>[X(q[0]),Y(q[1])])),BEHC[r.behavior]||BEHC.stealing,
      String(r.id).startsWith('e')?'':'#'+r.id,ink,S.mlayers.trails);
    MAP.shown=scene.trails.length;MAP.unit='anomalies'}
  if(clipBox)x.restore()}
/* một người trên map: cả đường đi trong suốt video + MỘT chấm ở vị trí cuối cùng của người đó. pts = [[px,py],...] theo điểm ảnh canvas */
function drawPersonPath(x,pts,col,label,ink,showPath){
  if(!pts.length)return;
  if(showPath&&pts.length>1){x.strokeStyle=col;x.globalAlpha=.85;x.lineWidth=2.5;x.lineJoin='round';x.lineCap='round';x.beginPath();
    pts.forEach((q,i)=>i?x.lineTo(q[0],q[1]):x.moveTo(q[0],q[1]));x.stroke();x.globalAlpha=1}
  const[px,py]=pts[pts.length-1];x.fillStyle=col;x.beginPath();x.arc(px,py,7,0,7);x.fill();x.strokeStyle='#0B0F13';x.lineWidth=1.5;x.stroke();
  if(label){x.fillStyle=ink;x.font='600 11px '+UI_FONT;x.textAlign='left';x.fillText(label,px+10,py+4)}}
function drawRealBase(c){
  const {x,w,h}=fit(c);if(w<30||h<30)return null;x.clearRect(0,0,w,h);
  const im=MAP.img,pad=10,s=Math.min((w-pad*2)/im.naturalWidth,(h-pad*2)/im.naturalHeight),iw=im.naturalWidth*s,ih=im.naturalHeight*s,ox=(w-iw)/2,oy=(h-ih)/2;
  x.save();x.beginPath();x.roundRect(ox,oy,iw,ih,6);x.clip();x.drawImage(im,ox,oy,iw,ih);x.restore();
  x.strokeStyle='rgba(18,21,24,.12)';x.lineWidth=1;x.beginPath();x.roundRect(ox,oy,iw,ih,6);x.stroke();
  return{x,w,h,iw,ih,ox,oy,X:v=>ox+v*iw,Y:v=>oy+v*ih}}
function drawRealMap(c,t){
  const b=drawRealBase(c);if(!b)return;
  const X_=v=>b.X(clamp(v,0,1)),Y_=v=>b.Y(clamp(v,0,1)),clipBox=[b.ox,b.oy,b.iw,b.ih];
  if(LIVE&&MAP.liveDots){const sc=liveSceneFromDots(MAP.liveDots);if(sc){drawScenePeople(b.x,sc,X_,Y_,'#111214',true,clipBox);return}}
  const m=mapScene(t);
  drawScenePeople(b.x,EFPlay.sceneAt(m.tracks,m.events,m.t,S.mapViewMode),X_,Y_,'#111214',true,clipBox)}
const mapOnHold=()=>S.running&&((!LIVE&&S.mode==='batch'&&!camMode())||(LIVE&&!LIVE.hasFrame)||(LIVE&&LIVE.preview));
function drawMapHold(c){const {x,w,h}=fit(c);if(w<30||h<30)return false;x.clearRect(0,0,w,h);x.fillStyle='#F7F8F6';x.fillRect(0,0,w,h);
  drawCanvasNotice(x,w,h,(LIVE&&LIVE.preview)?'GPU Off — recording camera video (no AI analysis)':'Processing video…');MAP.shown=0;MAP.unit='people';setMapInfo('');return false}
function drawMapPanel(t,c=$('#map')){   // true nếu đã vẽ map thật; false thì vẽ khung giữ chỗ như cũ
  if(mapOnHold())return drawMapHold(c);
  if(typeof SITEDATA!=='undefined'&&SITEDATA){drawSiteMap(c,t);return true}
  if(MAP.img&&MAP.img.complete&&MAP.img.naturalWidth){
    if(S.mapTab==='heat'){drawRealHeat(c,t);return true}
    if(S.mapTab==='bottleneck'||S.mapTab==='flow'||S.mapTab==='deadzone'){drawRealOverlay(c,S.mapTab,t);return true}
    drawRealMap(c,t);setMapInfo('');
    return true}
  if(S.mapTab!=='events'){
    if(S.loaded&&!DATA.real&&DATA.tracks&&DATA.tracks.length){drawDemoOverlay(c,S.mapTab);return false}
    const {x,w,h}=fit(c);x.clearRect(0,0,w,h);x.fillStyle='#F7F8F6';x.fillRect(0,0,w,h);
    x.strokeStyle='rgba(18,21,24,.06)';x.lineWidth=1;
    for(let gx=24;gx<w;gx+=32){x.beginPath();x.moveTo(gx,0);x.lineTo(gx,h);x.stroke()}
    for(let gy=24;gy<h;gy+=32){x.beginPath();x.moveTo(0,gy);x.lineTo(w,gy);x.stroke()}
    x.fillStyle='#555E66';x.font='500 13px '+UI_FONT;x.textAlign='center';
    x.fillText('No trajectory data yet — analyze a video to view this layer.',w/2,h/2);MAP.shown=0;setMapInfo('');return false}
  drawMap(c,DATA.real?{live:false,t:0,...S.mlayers}:{live:S.loaded,t,...S.mlayers});setMapInfo('');return false}
let _infoId='mapInfo';function setMapInfo(s){const el=$('#'+_infoId);if(el&&el.textContent!==s)el.textContent=s}
/* 4 khung phân tích: vẽ lại cùng các hàm của map chính, mỗi khung một canvas và một dòng chú thích. Nội dung không đổi theo
   thời gian phát nên chỉ vẽ lại vài lần mỗi giây. */
const MAP_PANELS=[['heat','mapHeat','infoHeat'],['flow','mapFlow','infoFlow']];
let _panelsAt=0;
function drawMapPanels(t){
  const now=performance.now();if(now-_panelsAt<400)return;_panelsAt=now;
  const keep={tab:S.mapTab,shown:MAP.shown,unit:MAP.unit};
  for(const[tab,cid,iid]of MAP_PANELS){const c=$('#'+cid);if(!c||!c.clientWidth)continue;S.mapTab=tab;_infoId=iid;drawMapPanel(t,c)}
  S.mapTab=keep.tab;_infoId='mapInfo';MAP.shown=keep.shown;MAP.unit=keep.unit}

/* ---------- Phát lại ---------- */
function setPlaying(p){if(p&&LIVE&&!S.liveSim)return;S.playing=p;$('#play').textContent=p?'⏸':'▶';if(S.videoURL)p?vid.play().catch(()=>{}):vid.pause()}
function seek(t){if(LIVE&&!S.liveSim)return;S.t=clamp(t,0,D);if(S.videoURL)vid.currentTime=S.t}
vid.addEventListener('loadedmetadata',()=>{if(!S.loaded&&vid.duration)D=vid.duration});
let last=performance.now();
function tick(now){
  try{
    const dt=(now-last)/1000;last=now;
    if(S.videoURL)S.t=vid.currentTime||0;else if(S.playing&&(!LIVE||S.liveSim)){S.t+=dt*S.speed;if(S.t>=D){S.t=D;setPlaying(false)}}
    paint();
  }finally{
    requestAnimationFrame(tick);
  }
}
function paint(){
  if($('#v-dash').hidden){if(!$('#v-set').hidden)drawMaskEditorFrame();return}
  const t=S.t,L=$('#live'),tl=$('#tl');
  const hasTimeline=S.loaded||!!S.videoURL||!!LIVE;
  if(tl){tl.setAttribute('aria-valuemax',String(Math.round(hasTimeline?D:0)));tl.setAttribute('aria-valuenow',String(Math.round(hasTimeline?t:0)))}
  if(LIVE){const {x,w,h}=fit($('#scene'));if(w>=30&&h>=30)x.clearRect(0,0,w,h);
    $('#ph').style.left=(D?t/D*100:0)+'%';$('#time').textContent=fmt(t)+' / '+fmt(D);L.hidden=false;
    if(LIVE.banner&&performance.now()<LIVE.banner.until){L.className='live '+LIVE.banner.cls;L.textContent=LIVE.banner.text}else{L.className='live grn';L.textContent='● LIVE'}
    {const m=drawMapPanel(t);$('#mapCount').textContent=(m?MAP.shown:0)+' '+(MAP.unit||'people');drawMapPanels(t)}
    return}
  if(S.loaded)drawScene(t);else{const {x,w,h}=fit($('#scene'));if(w>=30&&h>=30)x.clearRect(0,0,w,h)}
  const hasMap=drawMapPanel(t);
  $('#ph').style.left=(hasTimeline&&D?t/D*100:0)+'%';$('#time').textContent=hasTimeline?(fmt(t)+' / '+fmt(D)):'0:00 / 0:00';
  if(!S.loaded)L.hidden=true;else{L.hidden=false;
    const aev=activeEvents(t).filter(e=>e.decision!=='NORMAL'),an=aev.find(e=>e.decision==='ANOMALY'),ca=aev.find(e=>e.decision==='CANDIDATE');
    if(an){L.className='live red';L.textContent=bannerText(an)}
    else if(ca){L.className='live yel';L.textContent=EFPlay.actionText(`Visitor #${ca.track} needs review`,ca.art,artCam())}
    else{L.className='live grn';L.textContent='● Normal'}}
  $('#mapCount').textContent=hasMap?MAP.shown+' '+(MAP.unit||'people'):DATA.real?'0 people':(S.loaded?activeAt(t).length:0)+' people';
  drawMapPanels(t);
  const act=S.loaded?activeEvents(t):[];
  $$('#alerts .al').forEach(el=>el.classList.toggle('act',act.some(e=>e.id==el.dataset.id&&e.decision!=='NORMAL')))}

/* ---------- Run analysis ---------- */
const DEMO_STEPS=[['Startup & model loading',['Load YOLOX detector','Load ByteTrack-DMA-LTC tracker']],['Exhibit segmentation',['MM-Grounding-DINO: 4 exhibits','SAM2.1 masks ready']],
  ['Load VLM',['Qwen3-VL-8B Q4_K_M ready']],['Video analysis',['Tracking: 7 tracks','Detected 5 touch events','VLM: touching 0.91','VLM: holding 0.87','VLM: stealing 0.93','VLM: uncertain 0.52']],['Write results',['Export result.json']]];
function stopped(){setStatus('Stopped');logLine('Stopped.')}
async function runDemo(){
  setStatus('Running (simulation)');logLine('Demo mode: showing sample data.');
  const dur=S.videoURL&&vid.duration?Math.round(vid.duration)||60:60;
  for(let i=0;i<DEMO_STEPS.length;i++){const [name,subs]=DEMO_STEPS[i];logLine(name);
    for(let k=0;k<subs.length;k++){if(S.cancel)return stopped();logLine('  '+subs[k]);S.progress=(i+(k+1)/subs.length)/DEMO_STEPS.length*95;renderKpis();await sleep(450)}}
  if(S.cancel)return stopped();
  S.progress=100;loadData(makeMock(dur),S.videoURL,{name:S.file?S.file.name:'Sample data'});setStatus('Completed (sample data)');logLine('Completed.')}
async function connectLiveWebSocket(wsPath,img,opts={}){
  const{isAlive,onFrame,onServerError,onFallback,onDisconnect}=opts;
  if(typeof WebSocket==='undefined'){if(onFallback)onFallback();return null}
  const url=await API.wsUrl(wsPath);
  if(!url||(isAlive&&!isAlive())){if(onFallback&&(!isAlive||isAlive()))onFallback();return null}
  let gotAny=false,closed=false,serverErr='',busy=false,pendingBlob=null,curBlobUrl='';
  const ws=new WebSocket(url);
  ws.binaryType='blob';
  const cleanupImgs=()=>{
    img.onload=null;img.onerror=null;
    if(curBlobUrl){try{URL.revokeObjectURL(curBlobUrl)}catch{};curBlobUrl=''}
  };
  const closeFn=()=>{
    if(closed)return;
    closed=true;pendingBlob=null;cleanupImgs();
    try{if(ws.readyState===0||ws.readyState===1)ws.close()}catch{}
  };
  const pumpNext=()=>{
    if(closed||(isAlive&&!isAlive())){closeFn();return}
    if(pendingBlob){const next=pendingBlob;pendingBlob=null;renderBlob(next)}
  };
  const renderBlob=(blob)=>{
    if(closed||(isAlive&&!isAlive()))return;
    if(busy){pendingBlob=blob;return}
    busy=true;
    const u=URL.createObjectURL(blob);
    img.onload=()=>{
      const prev=curBlobUrl;curBlobUrl=u;
      if(prev&&prev!==u){try{URL.revokeObjectURL(prev)}catch{}}
      busy=false;
      if(closed||(isAlive&&!isAlive()))return;
      if(!gotAny)gotAny=true;
      if(onFrame)onFrame();
      try{if(ws.readyState===1)ws.send('a')}catch{}
      pumpNext();
    };
    img.onerror=()=>{
      try{URL.revokeObjectURL(u)}catch{}
      busy=false;
      pumpNext();
    };
    img.src=u;
  };
  ws.onmessage=(ev)=>{
    if(closed||(isAlive&&!isAlive())){closeFn();return}
    if(typeof ev.data==='string'){
      try{
        const j=JSON.parse(ev.data);
        if(j&&j.error){serverErr=j.error;if(onServerError)onServerError(serverErr)}
      }catch{}
      return;
    }
    if(ev.data instanceof Blob)renderBlob(ev.data);
  };
  ws.onclose=()=>{
    if(closed||(isAlive&&!isAlive())){closeFn();return}
    closed=true;pendingBlob=null;img.onload=null;img.onerror=null;
    if(serverErr)return;
    if(!gotAny){if(onFallback)onFallback()}
    else if(onDisconnect){onDisconnect()}
  };
  ws.onerror=()=>{};
  return closeFn;
}
async function attachLiveStream(streamPath,snapPath,isAlive){
  const img=$('#liveimg');let mjpegFailed=false,gotFrame=false,polling=false,retries=0;
  const framesPoll=async()=>{
    if(polling)return;polling=true;
    while(isAlive()&&mjpegFailed){
      try{
        const u=await blobUrl(snapPath);
        if(u&&isAlive()){
          const old=img.src;img.src=u;
          if(old&&old.startsWith('blob:'))URL.revokeObjectURL(old);
        }
      }catch{}
      await sleep(45);
    }
  };
  const fallback=()=>{
    if(!mjpegFailed&&isAlive()){
      mjpegFailed=true;
      img.removeAttribute('src');
      framesPoll();
    }
  };
  const startMjpegAndPoll=async()=>{
    let streamUrl=await API.mediaUrl(streamPath);
    if(!isAlive())return;
    img.onload=()=>{if(img.naturalWidth>0){gotFrame=true;if(isAlive()&&LIVE)LIVE.hasFrame=true}};
    img.onerror=()=>{
      if(!isAlive()||mjpegFailed)return;
      if(!gotFrame&&retries<2){
        retries++;
        setTimeout(async()=>{
          if(!isAlive()||mjpegFailed||gotFrame)return;
          streamUrl=await API.mediaUrl(streamPath);
          if(isAlive()&&!mjpegFailed&&!gotFrame)img.src=streamUrl;
        },1000);
        return;
      }
      fallback();
    };
    img.src=streamUrl;
    setTimeout(()=>{if(!gotFrame&&isAlive())fallback()},30000);
  };
  const wsPath=streamPath.replace(/\/stream(\?|$)/,'/ws$1');
  if(wsPath!==streamPath&&typeof WebSocket!=='undefined'){
    const closer=await connectLiveWebSocket(wsPath,img,{
      isAlive,
      onFrame:()=>{gotFrame=true;if(isAlive()&&LIVE)LIVE.hasFrame=true},
      onFallback:()=>{if(isAlive()&&!gotFrame)startMjpegAndPoll()},
      onDisconnect:()=>{if(isAlive())startMjpegAndPoll()}
    });
    if(closer&&isAlive()&&LIVE)LIVE._wsClose=closer;
    return;
  }
  await startMjpegAndPoll();
}
async function resolveJobVideoURL(id){
  return API.mediaUrl(`/api/jobs/${id}/video`);
}
async function runLive(src){
  const liveOnly=!!S.liveStream;
  const fd=new FormData();if(S.file)fd.append('video',S.file);else fd.append('source',src);
  fd.append('options',JSON.stringify({conf:+$('#conf').value,render_live:true,realtime:liveOnly,drop_frames:!liveOnly}));
  setStatus(liveOnly?'Live: starting':'Submitting request');logLine(S.file?'Uploading video to backend…':'Sending path / URL to backend…');
  const resSubmit=await(await API.f('/api/jobs',{method:'POST',body:fd})).json();
  const id=resSubmit.job_id;S.jobId=id;const seen=new Set();let key=null;
  let stop=false,mine=null;
  resetMap();
  if(liveOnly){
    prepareLiveView(S.file?S.file.name:(src.split(/[\/]/).pop()||'Live video'));
    LIVE={id,after:0,meta:null,banner:null,hasFrame:false};mine=LIVE;
    mapLoop(id,()=>!stop&&LIVE===mine);
    attachLiveStream(`/api/jobs/${id}/live/stream`,`/api/jobs/${id}/live`,()=>!stop&&LIVE===mine);
  }else{
    mapLoop(id,()=>S.running&&S.jobId===id);
  }

  let jobSSE=null;let lastJobData=null;
  if(typeof EventSource!=='undefined'){
    try{
      jobSSE=new EventSource(await API.mediaUrl('/api/jobs/'+id+'/events'));
      jobSSE.addEventListener('status',e=>{try{lastJobData=JSON.parse(e.data)}catch{}});
      jobSSE.addEventListener('job_update',e=>{try{lastJobData=JSON.parse(e.data)}catch{}});
      if(liveOnly)jobSSE.addEventListener('live',e=>{try{const le=JSON.parse(e.data);if(le&&LIVE===mine)applyLive(le)}catch{}});
      jobSSE.addEventListener('done',e=>{try{lastJobData=JSON.parse(e.data)}catch{}});
    }catch{}
  }

  try{
    for(;;){
      if(S.cancel){if(jobSSE)jobSSE.close();await API.cancel(id);stop=true;if(liveOnly)LIVE=null;return stopped()}
      let j=lastJobData;
      if(!j||(j.status!=='done'&&j.status!=='error'&&j.status!=='cancelled')){
        try{j=await API.job(id)}catch{}
      }
      if(j){
        if(j.status==='queued'){
          setStatus(`Queued (#${j.queue_position||1})`);
          logLine(`Queued (#${j.queue_position||1}) waiting for GPU…`);
          S.progress=5;renderKpis();
        }else if(j.status==='running'){
          setStatus(liveOnly&&j.stage>=3?'LIVE · processing':'Running');
          S.progress=(Math.max(0,j.stage)+(j.progress||0))/((j.stages&&j.stages.length)||5)*100;
          stageLine(j,seen);renderKpis();
        }else if(j.status==='syncing'){
          setStatus('Syncing');
          logLine('Syncing results to backend…');
          S.progress=98;renderKpis();
        }else if(j.status==='done'){
          key=j.key;break;
        }else if(j.status==='error'){
          throw new Error(j.error||'Processing failed');
        }else if(j.status==='cancelled'){
          stop=true;if(liveOnly)LIVE=null;return stopped();
        }
      }
      if(liveOnly&&mine){
        let le=null;try{le=await(await API.f(`/api/jobs/${id}/live/events?after=${mine.after}`)).json()}catch{}
        if(le&&LIVE===mine)applyLive(le);
        await sleep(900);
      }else{
        await sleep(1500);
      }
    }
  }catch(e){stop=true;if(liveOnly)LIVE=null;throw e}
  finally{if(jobSSE)jobSSE.close()}

  stop=true;if(liveOnly)LIVE=null;
  const res=await API.result(id);
  let savedAlerts=[];
  try{
    const alRes=await(await API.f(`/api/alerts?job_id=${id}&limit=500`)).json();
    savedAlerts=alRes.items||[];
  }catch{}
  const alertMap=new Map();
  savedAlerts.forEach(a=>{if(a.event_id!=null)alertMap.set(String(a.event_id),a)});

  const imgs={},clips={};
  await Promise.all((res.events||[]).filter(e=>e.task||alertMap.has(String(e.event_id))).map(async e=>{
    const a=alertMap.get(String(e.event_id));
    if(a&&a.img_url)imgs[e.event_id]=await API.mediaUrl(a.img_url);
    else if(e.task)imgs[e.event_id]=await API.blob(id,`files/${key}/vlm_inputs/${e.task}/sheet.jpg`);
    if(a&&a.clip_url)clips[e.event_id]=a.clip_url;
    else if(e.task||e.event_id!=null)clips[e.event_id]=`/api/jobs/${id}/alerts/${encodeURIComponent(e.task||e.event_id)}/clip`;
  }));

  const videoURL=await resolveJobVideoURL(id);
  S.progress=100;
  await pollMap(id,()=>true,true);
  const dataObj=fromResult(res,e=>imgs[e.event_id],e=>clips[e.event_id]||null);
  await Promise.all((dataObj.events||[]).map(async e=>{
    const a=alertMap.get(String(e.id));
    if(a&&a.review)e.review=a.review;
    if(a&&a.img_url&&!imgs[e.id])e.img=await API.mediaUrl(a.img_url);
    if(a&&a.clip_url)e.clipUrl=a.clip_url;
  }));

  loadData(dataObj,videoURL,{liveVideo:true,name:S.file?S.file.name:(src.split(/[\/]/).pop()||undefined)});
  setStatus('Completed');logLine('Completed.');
  if(typeof loadJobs==='function')loadJobs();
  return true;
}

/* ---------- Realtime ---------- */
function prepareLiveView(name){
  const d0=(S.videoURL&&Number.isFinite(vid.duration)&&vid.duration>0)?vid.duration:60;
  S.videoURL=null;vid.removeAttribute('src');vid.hidden=true;$('#vmsg').hidden=true;
  $('#liveimg').removeAttribute('src');$('#liveimg').hidden=false;$('#rthud').hidden=true;
  DATA={real:true,raw:null,meta:{duration:d0,camera_id:name,width:960,height:540,nw:960},arts:[],tracks:[],events:[]};D=d0;derive();
  S.loaded=true;S.t=0;S.filter='all';document.body.classList.add('real');S.srcName=name;
  $('#map').hidden=false;$('#mapNote').hidden=true;setPlaying(false);renderAll()}
function applyLive(le){
  const L=LIVE;if(!L)return;
  if(le.meta&&!L.meta){L.meta=le.meta;
    DATA.arts=(le.meta.artifacts||[]).map(a=>({id:a.id,name:a.label||('Exhibit '+a.id),box:a.box,pedestal:!!a.pedestal}));
    D=le.meta.n_frames/le.meta.fps;DATA.meta.duration=D;derive()}
  for(const e of le.events||[]){L.after=Math.max(L.after,e.seq);
    if(e.kind==='contact'){
      DATA.events.push({id:'c'+e.seq,track:e.track,art:e.artifact,start:e.t_s,end:e.t_s+.5,behavior:'uncertain',decision:'CANDIDATE',conf:null,
        reason:'Touching (waiting for verdict)',provisional:true,review:null,img:null});
      logLine(`Touch: Visitor #${e.track} → exhibit ${e.artifact}`)}
    else if(e.kind==='vlm'){
      const art=(e.artifacts||[])[0],i=DATA.events.findIndex(x=>x.provisional&&x.track===e.track&&x.art===art);
      const clipRef=e.task||e.seq;
      const clipUrl=(S.jobId&&clipRef!=null&&(e.decision==='ANOMALY'||e.decision==='CANDIDATE'))?`/api/jobs/${S.jobId}/alerts/${encodeURIComponent(clipRef)}/clip`:null;
      const row={id:'v'+e.seq,seq:e.seq,task:e.task||null,track:e.track,art,start:e.start_s!=null?e.start_s:(i>=0?DATA.events[i].start:S.t),end:e.end_s!=null?e.end_s:S.t,
        behavior:e.decision==='ANOMALY'?(e.behavior||'touching'):e.decision==='CANDIDATE'?'uncertain':'normal',decision:e.decision,conf:e.confidence,
        reason:e.evidence||(e.decision==='NORMAL'?'No anomalous behavior detected.':e.decision==='ANOMALY'?'Anomalous behavior detected.':'Uncertain behavior, needs review.'),
        review:null,img:null,hasClip:!!e.clip_ready,clipUrl};
      if(i>=0)DATA.events.splice(i,1,row);else DATA.events.push(row);
      if(S.jobId&&(e.has_sheet||e.task)&&e.seq!=null){
        const sheetRef=e.task||e.seq;
        API.mediaUrl(`/api/jobs/${S.jobId}/alerts/${encodeURIComponent(sheetRef)}/sheet`).then(u=>{
          if(u&&LIVE===L){row.img=u;renderAlerts()}
        }).catch(()=>{});
      }
      logLine(`Event: ${e.label||e.decision}${e.confidence==null?'':' '+e.confidence} (Visitor #${e.track})`);
      if(e.decision==='ANOMALY')L.banner={text:bannerText(row),cls:'red',until:performance.now()+8000}}}
  const st=le.status;
  if(st){S.t=(L.hasFrame||st.frame>0)?(st.t_s||0):0;S.progress=st.n_frames?Math.max(0,st.frame)/st.n_frames*100:0}
  renderAll()}
function effectiveRealtimeMode(){
  if(S.rtVlm)return 'full';
  return API._gpuCliMode==='tracking'?'tracking':'tracking_seg';
}
async function streamMjpegViaFetch(url,img,isAlive,onFrame,signal){
  const headers={...NGROK_H};
  if(API.key)headers['Authorization']='Bearer '+API.key;
  const r=await fetch(url,{headers,signal});
  if(r.status===404)return{ok:false,msg:'Preview endpoint not found (404) — restart backend server (python backend/launch.py) to load the latest update.'};
  if(!r.ok)return{ok:false,msg:'Camera preview failed: '+(await errText(r))};
  const ct=(r.headers.get('content-type')||'').toLowerCase();
  if(!ct.includes('multipart/x-mixed-replace')||!r.body)return{ok:false,msg:'Backend returned unexpected response ('+(ct||'empty')+'). Restart backend or check camera URL.'};
  const reader=r.body.getReader();
  let buf=new Uint8Array(0),got=false;
  const append=(chunk)=>{const next=new Uint8Array(buf.length+chunk.length);next.set(buf);next.set(chunk,buf.length);buf=next};
  const findPair=(b0,b1,from=0)=>{for(let i=from;i<buf.length-1;i++)if(buf[i]===b0&&buf[i+1]===b1)return i;return -1};
  try{
    while(isAlive()){
      const{done,value}=await reader.read();
      if(done)break;
      if(value&&value.length)append(value);
      for(;;){
        const soi=findPair(0xff,0xd8,0);
        if(soi<0){buf=new Uint8Array(0);break}
        if(soi>0)buf=buf.slice(soi);
        const eoi=findPair(0xff,0xd9,2);
        if(eoi<0)break;
        const jpg=buf.slice(0,eoi+2);
        buf=buf.slice(eoi+2);
        const blobUrl=URL.createObjectURL(new Blob([jpg],{type:'image/jpeg'}));
        const prev=img.src;
        img.src=blobUrl;
        if(prev&&prev.startsWith('blob:'))URL.revokeObjectURL(prev);
        got=true;onFrame();
      }
    }
  }finally{try{reader.cancel()}catch{}}
  return{ok:got,msg:got?'Camera preview stream disconnected.':'Camera preview stream closed with no frames.'};
}
async function runRealtimePreview(src,cam){
  const name=cam?camChoice().name:src;
  resetMap();
  setStatus('Camera: starting');
  logLine('Realtime (GPU Off): connecting to camera and starting video recording…');
  const startRes=await(await API.f('/api/realtime/preview/jobs',{
    method:'POST',
    headers:{'Content-Type':'application/json'},
    body:JSON.stringify({source:src,name})
  })).json();
  const id=startRes.job_id;
  S.jobId=id;
  if(S.cancel){await API.cancel(id);hideLive();return stopped()}
  if(typeof loadJobs==='function')loadJobs();

  prepareLiveView(name);
  LIVE={id,preview:true,after:0,meta:null,banner:{text:'● REC · GPU OFF',cls:'grn',until:Infinity},hasFrame:false};
  const mine=LIVE;
  const img=$('#liveimg');
  let gotFrame=false,firstFrameAt=0,streamErr=false,errDetail='',fallbackActive=false;
  const ac=new AbortController();
  const markConnected=()=>{
    if(LIVE!==mine)return;
    if(!gotFrame){
      firstFrameAt=Date.now();
      logLine('Camera stream connected (GPU Off — recording video without GPU).');
    }
    gotFrame=true;mine.hasFrame=true;
    setStatus('Recording · LIVE (GPU Off)');
  };
  const previewUrl=await API.mediaUrl(`/api/realtime/preview/stream?source=${encodeURIComponent(src)}&job_id=${encodeURIComponent(id)}`);
  if(S.cancel||LIVE!==mine){
    await API.cancel(id);hideLive();return stopped();
  }
  const startMjpegFallback=()=>{
    if(S.cancel||LIVE!==mine||fallbackActive)return;
    fallbackActive=true;
    img.onload=()=>{if(LIVE===mine&&img.naturalWidth>0)markConnected()};
    img.onerror=()=>{
      if(LIVE!==mine)return;
      img.onload=null;img.onerror=null;img.removeAttribute('src');
      streamMjpegViaFetch(previewUrl,img,()=>!S.cancel&&LIVE===mine,markConnected,ac.signal)
        .then(res=>{
          if(S.cancel||LIVE!==mine)return;
          errDetail=res.msg||'Could not open camera preview stream.';
          streamErr=true;
        })
        .catch(e=>{
          if(S.cancel||LIVE!==mine||(e&&e.name==='AbortError'))return;
          errDetail='Cannot reach backend for camera preview: '+((e&&e.message)||'network error');
          streamErr=true;
        });
    };
    img.src=previewUrl;
  };
  const wsCloser=await connectLiveWebSocket(`/api/realtime/preview/ws?source=${encodeURIComponent(src)}&job_id=${encodeURIComponent(id)}`,img,{
    isAlive:()=>!S.cancel&&LIVE===mine,
    onFrame:markConnected,
    onServerError:(msg)=>{if(!S.cancel&&LIVE===mine){errDetail='Camera preview failed: '+msg;streamErr=true}},
    onFallback:startMjpegFallback,
    onDisconnect:()=>{if(!S.cancel&&LIVE===mine){errDetail='Camera preview stream disconnected.';streamErr=true}}
  });
  if(wsCloser)mine._wsClose=wsCloser;
  if(S.cancel||LIVE!==mine){if(wsCloser)wsCloser();await API.cancel(id);hideLive();return stopped()}
  const startedAt=Date.now();
  let finalized=false;
  try{
    while(!S.cancel&&!streamErr&&LIVE===mine){
      if(gotFrame&&firstFrameAt){
        S.t=(Date.now()-firstFrameAt)/1000;
        if(S.t>D)D=Math.ceil(S.t);
      }else if(!gotFrame&&!fallbackActive&&Date.now()-startedAt>30000){
        errDetail='Timed out waiting for camera preview frames. Check RTSP URL and camera reachability.';
        streamErr=true;break;
      }
      await sleep(200);
    }
    if(mine._wsClose){mine._wsClose();mine._wsClose=null}
    ac.abort();

    if(S.cancel||(streamErr&&gotFrame)){
      const wasDisconnect=streamErr&&gotFrame&&!S.cancel;
      S.cancel=false;
      setStatus('Finalizing…');
      logLine(wasDisconnect?'Camera stream disconnected; saving recorded video…':'Stopping camera and saving recorded video…');
      await API.finish(id);
      let j=null;
      for(;;){
        if(S.cancel){
          await API.cancel(id);
          hideLive();
          if(typeof loadJobs==='function')loadJobs();
          return stopped();
        }
        try{j=await API.job(id)}catch{}
        if(j&&(j.status==='done'||j.status==='error'||j.status==='cancelled'))break;
        await sleep(300);
      }
      if(j.status==='error')throw new Error(j.error||'Failed to save recorded video');
      if(j.status==='cancelled'){hideLive();if(typeof loadJobs==='function')loadJobs();return stopped()}
      const res=await API.result(id);
      const videoURL=await API.mediaUrl(`/api/jobs/${id}/video`);
      S.progress=100;
      const dataObj=fromResult(res);
      dataObj.isRealtime=true;
      loadData(dataObj,videoURL,{liveVideo:false,name});
      setStatus('Completed');
      logLine('Recording saved (GPU Off). Ready to replay.');
      finalized=true;
      if(typeof loadJobs==='function')loadJobs();
      return;
    }

    if(streamErr){
      await API.cancel(id);
      throw EFErr.userError(errDetail||'Could not open camera preview stream. Check the RTSP URL and camera reachability.');
    }
  }finally{
    if(mine._wsClose)mine._wsClose();
    ac.abort();
    if(!finalized&&LIVE===mine)hideLive();
  }
}
async function runDemoPreview(cam){
  const name=cam?camChoice().name:'Camera Preview';
  prepareLiveView(name);
  LIVE={id:'preview-demo',preview:true,after:0,meta:null,banner:{text:'● REC · GPU OFF',cls:'grn',until:Infinity},hasFrame:true};
  setStatus('Recording · LIVE (GPU Off)');
  logLine('Demo recording (GPU Off): showing simulated camera feed without GPU processing.');
  const c=document.createElement('canvas');c.width=640;c.height=360;
  const ctx=c.getContext('2d');
  let recorder=null;const chunks=[];
  if(typeof c.captureStream==='function'&&typeof MediaRecorder!=='undefined'){
    try{
      recorder=new MediaRecorder(c.captureStream(5));
      recorder.ondataavailable=e=>{if(e.data&&e.data.size)chunks.push(e.data)};
      recorder.start(250);
    }catch{recorder=null}
  }
  const startedAt=Date.now();
  let f=0;
  try{
    while(!S.cancel){
      ctx.fillStyle='#1c2128';ctx.fillRect(0,0,640,360);
      ctx.fillStyle='#2b3440';ctx.fillRect(0,220,640,140);
      ctx.fillStyle='#3b82f6';ctx.fillRect(150,140,70,110);ctx.fillRect(360,150,70,100);
      ctx.fillStyle='#e5e7eb';ctx.font='600 14px '+UI_FONT;
      ctx.fillText(`CAMERA RECORD (GPU OFF) · ${name} · #${++f}`,18,28);
      $('#liveimg').src=c.toDataURL('image/jpeg',0.75);
      S.t=(Date.now()-startedAt)/1000;
      await sleep(200);
    }
    if(recorder&&recorder.state!=='inactive'){
      const blob=await new Promise(resolve=>{
        recorder.onstop=()=>resolve(new Blob(chunks,{type:recorder.mimeType||'video/webm'}));
        recorder.stop();
      });
      if(blob.size>0){
        const dur=Math.max(1,(Date.now()-startedAt)/1000);
        const blobUrl=URL.createObjectURL(blob);
        loadData({real:true,raw:null,meta:{sequence_id:'demo-rec',camera_id:name,duration:dur,fps:5,width:640,height:360,nw:640},arts:[],tracks:[],events:[]},blobUrl,{liveVideo:false,name});
        setStatus('Completed (demo recording)');
        logLine('Demo recording saved in browser memory for replay.');
        return;
      }
    }
    return stopped();
  }finally{
    if(recorder&&recorder.state!=='inactive'){try{recorder.stop()}catch{}}
    if(LIVE&&LIVE.id==='preview-demo')hideLive();
  }
}
async function runRealtime(src,cam){
  const pipelineMode=effectiveRealtimeMode();
  const calFile=cam?rtCalFile():null;
  const fd=new FormData();if(!cam&&S.file)fd.append('video',S.file);else fd.append('source',src);
  if(calFile)fd.append('calibration',calFile);
  fd.append('options',JSON.stringify({conf:+$('#conf').value,realtime:true,camera:!!cam,pipeline_mode:pipelineMode,vlm_enabled:!!S.rtVlm,camera_name:cam?camChoice().name:undefined,camera_key:cam?rtCamKey():undefined}));
  setStatus('Realtime: starting');logLine(`Realtime (${pipelineMode}${calFile?`, calibrated: ${calFile.name}`:''}): sending request to backend…`);
  const resSubmit=await(await API.f('/api/jobs',{method:'POST',body:fd})).json();
  const id=resSubmit.job_id;S.jobId=id;
  prepareLiveView(cam?camChoice().name:(S.file?S.file.name:src));LIVE={id,after:0,meta:null,banner:null,hasFrame:false};const mine=LIVE;resetMap();mapLoop(id,()=>LIVE===mine);

  let stop=false;
  attachLiveStream(`/api/jobs/${id}/live/stream`,`/api/jobs/${id}/live`,()=>!stop&&LIVE===mine);

  let jobSSE=null;let lastJobData=null;
  if(typeof EventSource!=='undefined'){
    try{
      jobSSE=new EventSource(await API.mediaUrl('/api/jobs/'+id+'/events'));
      jobSSE.addEventListener('status',e=>{try{lastJobData=JSON.parse(e.data)}catch{}});
      jobSSE.addEventListener('job_update',e=>{try{lastJobData=JSON.parse(e.data)}catch{}});
      jobSSE.addEventListener('live',e=>{try{const le=JSON.parse(e.data);if(le&&LIVE===mine)applyLive(le)}catch{}});
      jobSSE.addEventListener('done',e=>{try{lastJobData=JSON.parse(e.data)}catch{}});
    }catch{}
  }

  const seen=new Set();let key=null,finishing=false,curStatus='queued',forceCancelled=false;
  try{
    for(;;){
      if(S.forceCancel){
        forceCancelled=true;S.forceCancel=false;S.cancel=false;
        if(jobSSE)jobSSE.close();
        setStatus('Cancelling…');logLine('Force cancelling (raw recording on backend will be preserved)…');
        await API.cancel(id);
        for(let w=0;w<15;w++){
          try{const j2=await API.job(id);if(j2&&(j2.status==='cancelled'||j2.status==='done'||j2.status==='error'))break}catch{}
          await sleep(250);
        }
        stop=true;LIVE=null;
        if(typeof loadJobs==='function')loadJobs();
        return stopped();
      }
      if(S.cancel){
        if(finishing){
          S.cancel=false;
        }else if(cam&&curStatus==='running'){
          finishing=true;S.cancel=false;
          $('#stopBtn').disabled=true;$('#stopBtn').textContent='Saving…';
          if($('#forceCancelBtn'))$('#forceCancelBtn').hidden=false;
          setStatus('Finalizing…');logLine('Stopping camera stream and saving results & alert clips…');
          await API.finish(id);
        }else{
          if(jobSSE)jobSSE.close();await API.cancel(id);stop=true;LIVE=null;return stopped();
        }
      }
      if(LIVE===mine&&LIVE.hasFrame&&S.jobId===id&&MASK_EDIT.fetchedFor!==id){
        MASK_EDIT.fetchedFor=id;
        syncMaskEditorUI();
        refreshLiveMasks().catch(()=>{});
        if(src&&MASK_EDIT.presetCheckedFor!==id){MASK_EDIT.presetCheckedFor=id;checkCameraPreset(src).catch(()=>{})}
      }
      let j=lastJobData;
      if(!j||(j.status!=='done'&&j.status!=='error'&&j.status!=='cancelled')){
        try{j=await API.job(id)}catch{}
      }
      if(j){
        curStatus=j.status||curStatus;
        if(j.status==='queued'){
          setStatus(`Queued (#${j.queue_position||1})`);
          logLine(`Queued (#${j.queue_position||1}) waiting for GPU…`);
        }else if(j.status==='running'){
          stageLine(j,seen);
          if(finishing)setStatus('Finalizing…');
          else if(j.stage>=3||j.status==='done')setStatus(`Realtime · LIVE (${pipelineMode})`);
        }else if(j.status==='syncing'){
          setStatus('Syncing');logLine('Syncing results to backend…');
        }else if(j.status==='done'){
          key=j.key;break;
        }else if(j.status==='error'){
          throw new Error(j.error||'Processing failed');
        }else if(j.status==='cancelled'){
          stop=true;LIVE=null;return stopped();
        }
      }
      let le=null;try{le=await(await API.f(`/api/jobs/${id}/live/events?after=${mine.after}`)).json()}catch{}
      if(le&&LIVE===mine)applyLive(le);
      await sleep(1000);
    }
  }catch(e){stop=true;LIVE=null;throw e}
  finally{if(jobSSE)jobSSE.close()}

  stop=true;
  const res=await API.result(id);
  let savedAlerts=[];
  try{
    const alRes=await(await API.f(`/api/alerts?job_id=${id}&limit=500`)).json();
    savedAlerts=alRes.items||[];
  }catch{}
  const alertMap=new Map();
  savedAlerts.forEach(a=>{if(a.event_id!=null)alertMap.set(String(a.event_id),a)});

  const imgs={},clips={};
  await Promise.all((res.events||[]).filter(e=>e.task||alertMap.has(String(e.event_id))).map(async e=>{
    const a=alertMap.get(String(e.event_id));
    if(a&&a.img_url)imgs[e.event_id]=await API.mediaUrl(a.img_url);
    else if(e.task)imgs[e.event_id]=await API.blob(id,`files/${key}/vlm_inputs/${e.task}/sheet.jpg`);
    if(a&&a.clip_url)clips[e.event_id]=a.clip_url;
    else if(e.task||e.event_id!=null)clips[e.event_id]=`/api/jobs/${id}/alerts/${encodeURIComponent(e.task||e.event_id)}/clip`;
  }));

  const videoURL=await API.mediaUrl(`/api/jobs/${id}/video`);
  S.progress=100;
  await pollMap(id,()=>true,true);
  const dataObj=fromResult(res,e=>imgs[e.event_id],e=>clips[e.event_id]||null);
  dataObj.isRealtime=true;
  await Promise.all((dataObj.events||[]).map(async e=>{
    const a=alertMap.get(String(e.id));
    if(a&&a.review)e.review=a.review;
    if(a&&a.img_url&&!imgs[e.id])e.img=await API.mediaUrl(a.img_url);
    if(a&&a.clip_url)e.clipUrl=a.clip_url;
  }));

  loadData(dataObj,videoURL,{liveVideo:false,name:S.file?S.file.name:(src.split(/[\/]/).pop()||undefined)});
  setStatus('Completed');logLine('Realtime complete: replaced provisional list with final results.');
  if(typeof loadJobs==='function')loadJobs();
}
async function runDemoRealtime(cam){
  if(cam){S.videoURL=null;vid.removeAttribute('src')}
  setStatus(cam?'Camera (simulation)':'Realtime (simulation)');logLine('Demo mode: simulating realtime, alerts appear progressively with video time.');
  const dur=S.videoURL&&vid.duration?Math.round(vid.duration)||60:60;
  loadData(makeMock(dur),S.videoURL,{name:cam?camChoice().name:(S.file?S.file.name:'Sample data')});
  S.liveSim=true;S.progress=0;S.t=0;if(S.videoURL)vid.currentTime=0;setPlaying(true);renderAll();
  while(S.t<D-.05&&!S.cancel){S.progress=S.t/D*100;renderAll();await sleep(500)}
  setPlaying(false);
  if(S.cancel){S.progress=S.t/D*100;renderKpis();return stopped()}
  S.liveSim=false;S.progress=100;renderAll();setStatus('Completed (simulation)');logLine('Completed.')}
function setMode(m){S.mode=m;try{localStorage.setItem('ef_mode',m)}catch{}
  $$('#modeSel .tg').forEach(b=>b.classList.toggle('on',b.dataset.mode===m));
  applySourceUI();renderCalBox();renderKpis()}
$('#modeSel').onclick=e=>{const b=e.target.closest('[data-mode]');if(b&&!S.running)setMode(b.dataset.mode)};

async function startAnalysis(){
  if(S.running)return;
  const cam=camMode(),src=cam?camChoice().url:$('#src').value.trim();
  if(cam&&!src&&!CFG.demo){setStatus('Missing camera URL');logLine('Camera missing URL: go to Settings → Camera List to enter it (e.g. rtsp://...).');return}
  if(!cam&&!S.file&&!src){setStatus('No video selected');logLine('No video selected: click Upload Video or enter a path / URL.');return}
  if(API.ok&&API.authRequired&&!API.authenticated){setStatus('Backend auth required');logLine('Backend not authenticated: go to Settings to enter the Backend Access Key (API Key).');return}
  setPlaying(false);S.cancel=false;S.progress=0;setBusy(true);renderKpis();
  try{
    if(cam&&!S.rtGpu){
      if(API.isReady())await runRealtimePreview(src,cam);
      else if(CFG.demo)await runDemoPreview(cam);
      else{setStatus('Disconnected');logLine('Backend not connected. Go to Settings to enter the server URL, or enable "Run directly on backend server" if opened from the server itself.')}
    }else if(API.isReady()&&!cam&&S.mode==='batch'&&S.files.length>=1&&($('#siteSel').value||calOn()))await runSite(S.files,$('#siteSel').value||'__custom__');
    else if(API.isReady()&&!cam&&S.mode==='batch'&&S.files.length>1)await runMulti(S.files);
    else if(API.isReady())await(S.mode==='rt'?runRealtime(src,cam):runLive(src));
    else if(CFG.demo)await((S.mode==='rt'||S.liveStream)?runDemoRealtime(cam):runDemo());
    else{setStatus('Disconnected');logLine('Backend not connected. Go to Settings to enter the server URL, or enable "Run directly on backend server" if opened from the server itself.')}
  }catch(err){console.error(err);resetMap();hideLive();logLine(EFErr.friendly(err),true);setStatus('Please try again')}
  finally{setBusy(false);autoPlay();pollSystem()}}
function autoPlay(){if(S.mode!=='batch'||camMode()||S.cancel||!S.videoURL||S.progress<100)return;seek(0);setPlaying(true)}

/* ---------- Nhiều camera: mỗi video chạy riêng, mỗi camera một tab (video, cảnh báo, map riêng) ---------- */
S.files=[];let CAMRES=[],CAMIDX=-1;
function camSnap(name){return{name,data:DATA,videoURL:S.videoURL,map:MAP}}
function renderCamTabs(){const el=$('#camTabs');el.hidden=CAMRES.length<2;
  el.innerHTML=CAMRES.map((c,i)=>{const n=c.data.events.filter(e=>e.decision==='ANOMALY').length;
    return`<button type="button" class="tg${i===CAMIDX?' on':''}" data-cam="${i}" title="${esc(c.name)}">${esc(c.label||('CAM '+(i+1)))}${n?` · ${n}`:''}</button>`}).join('')}
function showCam(i){const c=CAMRES[i];if(!c)return;CAMIDX=i;MAP=c.map;
  loadData(c.data,c.videoURL,{liveVideo:true,name:c.name});S.srcName=c.name;renderKpis();renderCamTabs()}
$('#camTabs').onclick=e=>{const b=e.target.closest('[data-cam]');if(b&&!S.running)showCam(+b.dataset.cam)};
async function runMulti(files){
  CAMRES=[];CAMIDX=-1;renderCamTabs();
  for(let i=0;i<files.length;i++){
    if(S.cancel)break;
    S.file=files[i];S.srcName=files[i].name;S.progress=0;renderKpis();
    logLine(`[Camera ${i+1}/${files.length}] ${files[i].name}`);setStatus(`Camera ${i+1}/${files.length}`);
    const ok=await runLive('');
    if(!ok||S.cancel)break;
    CAMRES.push(camSnap(files[i].name));CAMIDX=CAMRES.length-1;renderCamTabs()}
  if(CAMRES.length){showCam(0);setStatus(CAMRES.length>1?`Completed ${CAMRES.length} cameras`:'Completed');logLine(CAMRES.length>1?`Completed ${CAMRES.length} cameras: click CAM 1, CAM 2... to view each camera.`:'Completed.')}}

/* ---------- Calibrated sites: merge multiple cameras into ONE floorplan (multicam-2d-floorplan-tracker) ---------- */
const SITE_COLORS=['#5B9BEA','#3DDC97','#FFA040','#B388FF','#FF6B8A','#4DD0E1','#FFD54F'];
let SITES=[],SITEDATA=null,_sitesReqId=0;
async function loadSites(){const s=$('#siteSel');if(!s)return;
  const reqId=++_sitesReqId,prevVal=s.value;
  if(!API.isReady()){
    API._sitesNeedRetry=false;
    SITES=[];
    s.innerHTML='<option value="">Site: none (separate map per camera)</option>';
    s.hidden=true;
    if(s.value!==prevVal&&typeof renderCalBox==='function')renderCalBox();
    return;
  }
  let next;
  try{next=await(await API.f('/api/sites')).json()}catch{
    if(reqId!==_sitesReqId)return;
    if(API.isReady())API._sitesNeedRetry=true;
    return;
  }
  if(reqId!==_sitesReqId||!API.isReady())return;
  API._sitesNeedRetry=false;
  SITES=Array.isArray(next)?next:[];
  s.innerHTML='<option value="">Site: none (separate map per camera)</option>'+SITES.map(x=>`<option value="${esc(x.site_id)}">${esc(x.name)}</option>`).join('');
  s.hidden=!SITES.length;
  let saved='';try{saved=localStorage.getItem('ef_site')||''}catch{}
  const pick=prevVal||saved;
  if(pick&&SITES.some(x=>x.site_id===pick))s.value=pick;
  if(s.value!==prevVal&&typeof renderCalBox==='function')renderCalBox()}
$('#siteSel').onchange=()=>{try{localStorage.setItem('ef_site',$('#siteSel').value)}catch{}renderCalBox()};
async function loadImg(path){const u=await blobUrl(path);if(!u)return null;return new Promise(r=>{const im=new Image();im.onload=()=>r(im);im.onerror=()=>r(null);im.src=u})}
async function blobUrl(path){try{return URL.createObjectURL(await(await API.f(path)).blob())}catch{return null}}
function assignCams(files,site){          // assign video files to cameras by filename number (cam1, C2...), then in order
  const free=[...site.cameras],out=[],rest=[];
  for(const f of files){const m=f.name.match(/(?:^|[^a-z0-9])c(?:am)?[ _-]?(\d+)/i),id=m&&'C'+m[1],i=id?free.indexOf(id):-1;
    if(i>=0){out.push({cam:id,file:f});free.splice(i,1)}else rest.push(f)}
  for(const f of rest){if(!free.length)break;out.push({cam:free.shift(),file:f})}
  return out.sort((a,b)=>site.cameras.indexOf(a.cam)-site.cameras.indexOf(b.cam))}
async function runSite(files,siteId){
  const custom=siteId==='__custom__';           // custom calibration: name cameras by video order
  let site,map;
  if(custom){const ids=files.map((_,i)=>'C'+(i+1));
    site={site_id:siteId,name:'Custom calibration',cameras:ids,labels:Object.fromEntries(files.map((f,i)=>[ids[i],`CAM ${i+1} · ${f.name}`]))};
    map=files.map((f,i)=>({cam:ids[i],file:f}))}
  else{site=SITES.find(s=>s.site_id===siteId);map=assignCams(files,site)}
  if(!map.length)throw EFErr.userError('Could not assign videos to this site’s cameras');
  if(files.length>map.length)logLine(`Site ${site.name} has only ${site.cameras.length} cameras: skipped ${files.length-map.length} extra video(s).`);
  CAMRES=[];CAMIDX=-1;renderCamTabs();resetMap();
  const fd=new FormData();fd.append('site',siteId);fd.append('events','1');fd.append('live',S.liveStream?'1':'0');
  if(custom){if(S.cal.all)fd.append('calib_all',S.cal.all);
    map.forEach((m,i)=>{fd.append('cam_'+i,m.file);fd.append('label_'+i,site.labels[m.cam]);if(S.cal.per[i])fd.append('calib_'+i,S.cal.per[i])})}
  else map.forEach(m=>fd.append(m.cam,m.file));
  logLine(map.map(m=>`${site.labels[m.cam]||m.cam} ← ${m.file.name}`).join(' · '));setStatus('Stitching cameras');
  const id=(await(await API.f('/api/site-jobs',{method:'POST',body:fd})).json()).job_id;S.jobId=id;resetMap();
  let siteLive=null,siteStop=false;
  try{for(;;){
    if(S.cancel){siteStop=true;if(LIVE===siteLive)LIVE=null;resetMap();logLine('Stopped. Server is still finishing the active stitching batch.');return stopped()}
    const j=await(await API.f('/api/site-jobs/'+id)).json();
    if(j.status==='queued'){
      setStatus(`Queued (#${j.queue_position||1})`);
      logLine(`Queued (#${j.queue_position||1}) waiting for GPU…`);
    }else if(j.status==='syncing'){
      setStatus('Syncing');
      logLine('Syncing camera stitching results…');
    }else if(j.status==='running'){
      setStatus(S.liveStream&&j.stage>=2?'LIVE · analyzing cameras':'Stitching cameras');
      const stageFrac=(j.stage===2&&j.progress!=null)?(2+j.progress):(j.stage+.5);
      S.progress=stageFrac/(j.stages&&j.stages.length?j.stages.length:3)*100;renderKpis();
      if(S.liveStream&&j.stage>=2&&!siteLive){
        prepareLiveView(site.name);LIVE={id,after:0,meta:null,banner:null,hasFrame:false};siteLive=LIVE;
        siteMapLoop(id,()=>!siteStop&&LIVE===siteLive);
        attachLiveStream(`/api/site-jobs/${id}/live/stream`,`/api/site-jobs/${id}/live`,()=>!siteStop&&LIVE===siteLive);
      }
    }
    if(j.status==='error')throw new Error(j.error);
    if(j.status==='done')break;
    await sleep(1500)}
  }catch(err){siteStop=true;if(LIVE===siteLive)LIVE=null;resetMap();throw err}
  siteStop=true;if(LIVE===siteLive)LIVE=null;
  const res=await(await API.f(`/api/site-jobs/${id}/result`)).json();
  await setSiteData(res,id);
  const dur=res.frames.length/(res.fps||1);
  for(const m of map){
    const evs=SITEDATA.events.filter(e=>e.cams.includes(m.cam)).map(e=>({id:e.id,track:e.person_id!=null?e.person_id:'?',art:e.artifact!=null?e.artifact:'?',start:e.t0,end:e.t1,
      behavior:e.behavior,decision:'ANOMALY',conf:e.conf,reason:e.evidence||'Engine detected anomalous behavior.',review:null,img:null,
      clipUrl:`/api/site-jobs/${id}/cams/${encodeURIComponent(m.cam)}/alerts/${encodeURIComponent(e.id)}/clip`}));
    let data={real:true,raw:null,meta:{duration:dur,camera_id:m.file.name,width:1920,height:1080,nw:960},arts:[],tracks:[],events:evs};
    try{
      const camRes=await(await API.f(`/api/site-jobs/${id}/result/${m.cam}`)).json(),imgs={};
      await Promise.all((camRes.events||[]).filter(e=>e.task).map(async e=>{imgs[e.event_id]=await API.mediaUrl(`/api/site-jobs/${id}/files/${m.cam}/vlm_inputs/${e.task}/sheet.jpg`)}));
      data=fromResult(camRes,e=>imgs[e.event_id],e=>`/api/site-jobs/${id}/cams/${encodeURIComponent(m.cam)}/alerts/${encodeURIComponent(e.task||e.event_id)}/clip`);
    }catch(err){console.warn('Could not read result.json for',m.cam,err)}
    const camVideoURL=await API.mediaUrl(`/api/site-jobs/${id}/video/${m.cam}`);
    CAMRES.push({name:m.file.name,label:site.labels[m.cam]||m.cam,cam:m.cam,data,videoURL:camVideoURL,map:MAP})}
  S.progress=100;
  showCam(0);setStatus(`Completed ${CAMRES.length} cameras`);
  const ids=new Set(res.frames.flatMap(f=>f.people.map(p=>p.id)));
  const eng=SITEDATA.engine.map(e=>`${(site.labels[e.cam]||e.cam).split(' · ')[0]}: ${e.tracks} tracked, ${e.contact_s}s contact, ${e.alerts} anomalies`).join(' · ');
  logLine(`Completed: merged ${CAMRES.length} cameras into one shared map, ${ids.size} visitors (shared IDs)`+(res.events!==undefined?`, ${SITEDATA.events.length} anomalous behaviors.`:'.')
    +(eng&&!SITEDATA.events.length?` Engine stats → ${eng}.`:'')+(SITEDATA.err?` Note: ${SITEDATA.err}`:'')+(res.map_source==='fallback'?` Note: could not reconstruct floorplan, drawing grid${res.map_note?' ('+String(res.map_note).slice(0,90)+')':''}.`:''));
  if(typeof loadJobs==='function')loadJobs();
  return true}
async function siteMapLoop(id,alive){
  let inited=false;
  while(alive()){
    try{
      const d=await(await API.f(`/api/site-jobs/${id}/map/data${inited?'':'?init=1'}`)).json();
      if(!alive())return;
      if(d&&d.ready){
        if(!inited&&Array.isArray(d.frames)){
          const sd=buildSiteData(d);
          sd.liveT=typeof d.t==='number'?d.t:0;sd.liveEvs=new Map();
          try{sd.heat=computeSiteHeat(sd)}catch{}
          sd.view=computeSiteView(sd);
          try{if(sd.heat)sd.analytics=EFAnalytics.computeMuseumAnalytics({heatmap:sd.heat,cams:sd.cams,exhibits:sd.artifacts})}catch{}
          SITEDATA=sd;inited=true;
          if(typeof renderAnalytics==='function')renderAnalytics();
          if(d.has_map)loadImg(`/api/site-jobs/${id}/map`).then(im=>{if(alive()&&SITEDATA===sd&&im){sd.mapImg=im;sd.view=computeSiteView(sd)}});
        }
        if(SITEDATA&&d.has_frame!==false){
          if(typeof d.t==='number')SITEDATA.liveT=d.t;
          if(Array.isArray(d.people))feedLiveDots(SITEDATA,d.people,d.cam||null,d.events,true);
          if(Array.isArray(d.events)&&d.events.length){
            const evMap=SITEDATA.liveEvs||(SITEDATA.liveEvs=new Map());
            for(const e of d.events){
              if(e.id==null)continue;
              const prev=evMap.get(e.id);
              if(!prev||e.start<prev.start)evMap.set(e.id,{id:e.id,behavior:e.behavior||'touching',start:e.start});
            }
            SITEDATA.evs=[...evMap.values()];
          }
        }
      }
    }catch{}
    await sleep(150);
  }
}
function siteTime(t){
  if(LIVE&&SITEDATA&&SITEDATA.liveT!=null)return SITEDATA.liveT;
  return S.videoURL?t:Infinity;
}
function buildSiteData(res){
  const d={bounds:res.bounds,cams:res.cameras,frames:res.frames,fps:res.fps,events:res.events||[],artifacts:res.artifacts||[],err:res.events_error||null,engine:res.engine||[],mapSource:res.map_source||'',mapNote:res.map_note||null,exhibits:res.exhibits||[]};
  d.tracks=EFPlay.buildTracks(d.frames);
  d.evs=d.events.map((e,i)=>{if(e.person_id!=null)return{id:e.person_id,behavior:e.behavior,start:e.t0};
    const key='e'+i,path=e.path&&e.path.length?e.path:[[e.t0,e.x,e.y]];d.tracks.set(key,path);return{id:key,behavior:e.behavior,start:e.t0}});
  d.duration=d.frames.length?d.frames[d.frames.length-1].t:0;
  return d}
async function setSiteData(res,id){
  const d=buildSiteData(res);
  if(res.map)d.mapImg=await loadImg(`/api/site-jobs/${id}/map`);
  SITEDATA=d;d.heat=computeSiteHeat();d.view=computeSiteView();
  d.analytics=EFAnalytics.computeMuseumAnalytics({heatmap:d.heat,cams:d.cams,exhibits:d.artifacts});
  return d}
function siteHeatAt(T){
  const D_=SITEDATA,part=EFPlay.framesUpTo(D_.frames,T);
  if(part.length===D_.frames.length)return{heat:D_.heat,an:D_.analytics};
  if(D_.part&&D_.part.n===part.length)return D_.part;
  const still=new Set(D_.heat.analytics.filteredStaticIds),caps={};
  for(const[k,m]of Object.entries(D_.heat.modes))caps[k]=m.cap;
  const heat=EFHeat.computeSiteHeat({...D_,bounds:siteRoomBounds(),frames:part.map(f=>({t:f.t,people:f.people.filter(p=>!still.has(p.id))}))},{filterStatic:false,caps});
  heat.analytics.filteredStaticIds=D_.heat.analytics.filteredStaticIds;
  let an=null;
  return D_.part={n:part.length,heat,get an(){return an||(an=EFAnalytics.computeMuseumAnalytics({heatmap:heat,cams:D_.cams,exhibits:D_.artifacts}))}}}
function siteFrameAt(t){const F=SITEDATA.frames;let lo=0,hi=F.length-1;if(!F.length||t<F[0].t)return -1;
  while(lo<hi){const m=(lo+hi+1)>>1;F[m].t<=t?lo=m:hi=m-1}return lo}
/* nền map ghép: sàn, lưới 5 m, vùng nhìn thấy của từng camera (dùng chung cho tab hành vi và tab heatmap) */
function siteBase(c){
  const {x,w,h}=fit(c);if(w<30||h<30)return null;x.clearRect(0,0,w,h);const D_=SITEDATA,[x0,y0,x1,y1]=D_.view||D_.bounds,pad=12;
  const sc=Math.min((w-pad*2)/(x1-x0),(h-pad*2)/(y1-y0)),ox=(w-(x1-x0)*sc)/2,oy=(h-(y1-y0)*sc)/2,X=v=>ox+(v-x0)*sc,Y=v=>oy+(y1-v)*sc;
  if(D_.mapImg){                                  // mặt bằng do repo multicam-2d-floorplan-tracker dựng: vẽ người / hành vi lên chính ảnh này
    x.save();x.beginPath();x.roundRect(ox,oy,(x1-x0)*sc,(y1-y0)*sc,6);x.clip();x.drawImage(D_.mapImg,ox,oy,(x1-x0)*sc,(y1-y0)*sc);x.restore()}
  else{
    x.fillStyle='#FFFFFF';x.beginPath();x.roundRect(ox,oy,(x1-x0)*sc,(y1-y0)*sc,6);x.fill();
    x.strokeStyle='rgba(17,18,20,.08)';x.lineWidth=1;
    for(let g=Math.ceil(x0/5)*5;g<x1;g+=5){x.beginPath();x.moveTo(X(g),oy);x.lineTo(X(g),oy+(y1-y0)*sc);x.stroke()}
    for(let g=Math.ceil(y0/5)*5;g<y1;g+=5){x.beginPath();x.moveTo(ox,Y(g));x.lineTo(ox+(x1-x0)*sc,Y(g));x.stroke()}}
  return{x,w,h,X,Y,ox,oy,sc,D_,ink:'#111214'}}
function siteCams(B,heat){
  if(B.D_.mapImg)return;
  const {x,X,Y,D_,ox,oy,sc}=B,active=CAMRES[CAMIDX]&&CAMRES[CAMIDX].cam,[vx0,vy0,vx1,vy1]=D_.view||D_.bounds;
  x.save();x.beginPath();x.rect(ox,oy,(vx1-vx0)*sc,(vy1-vy0)*sc);x.clip();
  D_.cams.forEach((cm,i)=>{const col=SITE_COLORS[i%SITE_COLORS.length],on=cm.id===active;
    x.beginPath();cm.fov.forEach((p,k)=>k?x.lineTo(X(p[0]),Y(p[1])):x.moveTo(X(p[0]),Y(p[1])));x.closePath();
    if(!heat){x.globalAlpha=on?.28:.13;x.fillStyle=col;x.fill()}
    x.globalAlpha=on?.9:.45;x.strokeStyle=col;x.lineWidth=on?2:1;x.stroke();x.globalAlpha=1;
    x.fillStyle=col;x.beginPath();x.arc(X(cm.center[0]),Y(cm.center[1]),6,0,7);x.fill();
    x.fillStyle='#121518';x.font='600 11px '+UI_FONT;x.textAlign='left';x.fillText(cm.id,X(cm.center[0])+9,Y(cm.center[1])+4)});
  x.restore()}
const BEHC={stealing:'#FF4D4D',holding:'#FF7A1A',touching:'#FFB020'};
/* gộp sự kiện theo người: một người chạm nhiều lần vẫn chỉ một đường đi + một chấm, màu theo hành vi nặng nhất */
function sitePeopleTouched(events){
  const rank={touching:1,holding:2,stealing:3},by=new Map();
  for(const e of events){const key=e.person_id!=null?'p'+e.person_id:e.id,r=rank[e.behavior]||3,path=e.path&&e.path.length?e.path:[[e.t0,e.x,e.y]];
    const o=by.get(key);
    if(!o)by.set(key,{id:e.person_id,r,behavior:e.behavior,path});
    else{if(r>o.r){o.r=r;o.behavior=e.behavior}if(path.length>o.path.length)o.path=path}}
  return[...by.values()]}
/* map chỉ hiện NGƯỜI CHẠM hiện vật: cả đường đi trong suốt video + một chấm ở vị trí cuối */
function drawSiteMap(c,t){
  const B=siteBase(c);if(!B)return;const {x,w,h,X,Y,D_,ox,oy,sc}=B,T=siteTime(t);
  if(S.mapTab==='heat'){drawSiteHeat(B,T);return}
  if(S.mapTab==='bottleneck'||S.mapTab==='flow'||S.mapTab==='deadzone'){drawSiteOverlay(B,S.mapTab,T);return}
  siteCams(B,false);
  const vb=D_.view||D_.bounds,rb=siteRoomBounds(D_);
  const X_=v=>X(clamp(v,rb[0],rb[2])),Y_=v=>Y(clamp(v,rb[1],rb[3])),clipBox=[ox,oy,(vb[2]-vb[0])*sc,(vb[3]-vb[1])*sc];
  const scene=(LIVE&&D_.liveDots)?liveSceneFromDots(D_.liveDots):EFPlay.sceneAt(D_.tracks,D_.evs,T,S.mapViewMode);
  drawScenePeople(x,scene,X_,Y_,B.ink,!!D_.mapImg,clipBox);
  if(D_.err){x.fillStyle='#555E66';x.font='500 13px '+UI_FONT;x.textAlign='center';x.fillText('Behavior analysis failed, please try again',w/2,h-18)}
  const nAnom=scene.filtered?scene.trails.length:(scene.flaggedCount||0);
  setMapInfo(scene.filtered?`${scene.trails.length} anomalies · ${D_.events.length} behaviors`
    :D_.err?'Behavior analysis unavailable, please try again':`${scene.people.length} people${nAnom?` · ${nAnom} anomalies`:D_.events.length?'':' · no anomalous behavior'}`)}

/* ---------- Heatmap: density, visitor count & dwell analysis (see js/heatmap.js) ---------- */
const HEATRAMP=EFHeat.HEATRAMP;
const heatColor=EFHeat.heatColor;
function heatLegend(x,w,h,modeData){const gx=16,gy=h-24,gw=152;const gr=x.createLinearGradient(gx,0,gx+gw,0);HEATRAMP.forEach(([p,c])=>gr.addColorStop(p,`rgb(${c})`));
  const label=modeData&&modeData.meta?modeData.meta.label:'Density';
  x.fillStyle='rgba(18,21,24,.84)';rr(x,gx-8,gy-19,gw+16,34,5);x.fill();
  x.fillStyle=gr;rr(x,gx,gy,gw,6,3);x.fill();
  x.fillStyle='#F4F6F5';x.font='600 10px '+UI_FONT;x.textAlign='left';x.fillText('Low',gx,gy-6);
  x.textAlign='center';x.fillStyle='#B5BEC6';x.fillText(label,gx+gw/2,gy-6);
  x.textAlign='right';x.fillStyle='#F4F6F5';x.fillText('High',gx,gy-6)}
function heatPeakSummary(modeName,pk,coordText,cams,filteredCount){
  const parts=[`${EFHeat.MODE_META[modeName].peakLabel} ≈ ${coordText}`];
  if(cams&&cams.length)parts.push('zone '+cams.join(', '));
  if(modeName==='visitors')parts.push(`${pk.uniqueVisitors} visitors · ~${Math.round(pk.presenceSec)}s`);
  else if(modeName==='dwell')parts.push(`${pk.uniqueVisitors} visitors · ~${Math.round(pk.dwellSec)}s dwell (avg ${pk.avgDwellSec.toFixed(1)}s/visitor)`);
  else parts.push(`${pk.uniqueVisitors} visitors · ~${Math.round(pk.presenceSec)}s presence`);
  if(filteredCount>0)parts.push(`filtered ${filteredCount} static noise`);
  return parts.join(' · ')}
function drawHotspotMarkers(x,w,hotspots,toX,toY,ink){      // chỉ vòng đánh dấu, không ghi chữ trên bản đồ (chú thích nằm ở dòng dưới tab)
  hotspots.forEach((hs,idx)=>{
    const cx=toX(hs.x),cy=toY(hs.y),r=idx===0?13:9;
    x.globalAlpha=idx===0?1:.72;
    x.strokeStyle='rgba(255,255,255,.92)';x.lineWidth=idx===0?4:3;
    x.beginPath();x.arc(cx,cy,r,0,7);x.stroke();
    x.strokeStyle=ink||'#121518';x.lineWidth=idx===0?2:1.5;
    x.beginPath();x.arc(cx,cy,r,0,7);x.stroke();x.globalAlpha=1})}
function drawCanvasNotice(x,w,h,msg){
  x.save();x.font='500 12.5px '+UI_FONT;
  const tw=Math.min(w-32,x.measureText(msg).width+28),bh=34,bx=(w-tw)/2,by=(h-bh)/2;
  x.fillStyle='rgba(18,21,24,.84)';rr(x,bx,by,tw,bh,6);x.fill();
  x.fillStyle='#F4F6F5';x.textAlign='center';x.fillText(msg,w/2,by+21,tw-16);
  x.textAlign='left';x.restore()}
/* vùng tính heatmap / phân tích = phòng (bao các vùng nhìn camera), không tính lề và tiêu đề của ảnh mặt bằng */
function siteRoomBounds(D_=SITEDATA){
  const pts=(D_.cams||[]).flatMap(c=>c.fov||[]);if(pts.length<3)return D_.bounds;
  let x0=1e9,y0=1e9,x1=-1e9,y1=-1e9;for(const[a,b]of pts){if(a<x0)x0=a;if(a>x1)x1=a;if(b<y0)y0=b;if(b>y1)y1=b}
  const B=D_.bounds,m=.3;return[Math.max(B[0],x0-m),Math.max(B[1],y0-m),Math.min(B[2],x1+m),Math.min(B[3],y1+m)]}
function computeSiteHeat(D_=SITEDATA){return EFHeat.computeSiteHeat({...D_,bounds:siteRoomBounds(D_)})}
function computeSiteView(D_=SITEDATA){                   // khung nhìn thu gọn quanh người, camera và hành vi (không vẽ cả vùng đệm rộng của map)
  const B=D_.bounds;if(D_.mapImg)return B;let x0=1e9,y0=1e9,x1=-1e9,y1=-1e9,n=0;
  const add=(a,b)=>{if(a<x0)x0=a;if(a>x1)x1=a;if(b<y0)y0=b;if(b>y1)y1=b;n++};
  for(const f of D_.frames)for(const p of f.people)add(p.x,p.y);
  for(const e of D_.events||[]){add(e.x,e.y);for(const q of e.path||[])add(q[1],q[2])}
  for(const c of D_.cams)add(c.center[0],c.center[1]);
  if(!n)return B;
  const m=Math.max(3,.12*Math.max(x1-x0,y1-y0)),minS=14;
  x0-=m;x1+=m;y0-=m;y1+=m;
  if(x1-x0<minS){const c=(x0+x1)/2;x0=c-minS/2;x1=c+minS/2}
  if(y1-y0<minS){const c=(y0+y1)/2;y0=c-minS/2;y1=c+minS/2}
  return[Math.max(B[0],x0),Math.max(B[1],y0),Math.min(B[2],x1),Math.min(B[3],y1)]}
function pointInPoly(px,py,P){let ins=false;for(let i=0,j=P.length-1;i<P.length;j=i++){const[a,b]=P[i],[c,d]=P[j];if((b>py)!==(d>py)&&px<(c-a)*(py-b)/(d-b)+a)ins=!ins}return ins}
function heatEmptyMsg(H,modeName){
  const filt=H&&H.analytics&&H.analytics.filteredStaticIds?H.analytics.filteredStaticIds.length:0;
  if(H&&H.people===0&&filt>0)return `Filtered ${filt} static tracks (no moving visitors)`;
  return modeName==='dwell'?'No sustained dwell stops recorded yet':'No visitors recorded yet to plot heatmap'}
function drawSiteHeat(B,T){
  const modeName=S.heatMode||'presence';
  if(modeName==='deadzone'){drawSiteOverlay(B,'deadzone',Infinity);return}
  const {x,w,h,X,Y,ox,oy,sc,D_}=B,H=siteHeatAt(T).heat,M=H&&H.modes&&H.modes[modeName],[x0,y0]=(H&&H.bounds)||D_.bounds,[vx0,vy0,vx1,vy1]=D_.view||D_.bounds;
  if(!H||!M||!M.canvas||!M.peak){siteCams(B,true);x.fillStyle='#555E66';x.font='500 13px '+UI_FONT;x.textAlign='center';
    const msg=heatEmptyMsg(H,modeName);x.fillText(msg,w/2,h/2);
    MAP.shown=H?H.people:0;MAP.unit='people';setMapInfo(H&&H.people===0&&H.analytics.filteredStaticIds.length?msg:'');return}
  x.save();x.beginPath();x.roundRect(ox,oy,(vx1-vx0)*sc,(vy1-vy0)*sc,6);x.clip();x.imageSmoothingEnabled=true;
  x.drawImage(M.canvas,X(x0),Y(y0+H.ny*H.cell),H.nx*H.cell*sc,H.ny*H.cell*sc);x.restore();
  siteCams(B,true);
  drawHotspotMarkers(x,w,M.hotspots,X,Y,B.ink);
  heatLegend(x,w,h,M);
  const cams=D_.cams.filter(cm=>pointInPoly(M.peak.x,M.peak.y,cm.fov)).map(cm=>cm.id);
  MAP.shown=H.people;MAP.unit='people';
  setMapInfo(heatPeakSummary(modeName,M.peak,`(${M.peak.x.toFixed(1)}; ${M.peak.y.toFixed(1)}) m`,cams,H.analytics.filteredStaticIds.length))}
const FRAME_HEAT={cell:1/64,sigma:.03,peakRadius:.05,yUp:false,isMetric:false};
function realHeatAt(t){
  const m=mapScene(t),part=EFPlay.framesUpTo(m.frames,m.t),done=!m.live;
  if(!part.length)return null;
  if(done){if(!MAP.heat)MAP.heat=EFHeat.computeFrameHeat(MAP.frames,MAP.keys,MAP.fps);
    if(part.length===m.frames.length){if(!MAP.analytics)MAP.analytics=EFAnalytics.computeMuseumAnalytics({heatmap:MAP.heat,exhibits:MAP.arts});return{heat:MAP.heat,an:MAP.analytics}}}
  const key=(done?'d':'l')+part.length;
  if(MAP.part&&MAP.part.key===key)return MAP.part;
  let opts={...FRAME_HEAT},frames=part;
  if(done){const still=new Set(MAP.heat.analytics.filteredStaticIds),caps={};
    for(const[k,v]of Object.entries(MAP.heat.modes))caps[k]=v.cap;
    frames=part.map(f=>({t:f.t,people:f.people.filter(p=>!still.has(p.id))}));opts={...opts,fps:MAP.fps,filterStatic:false,caps}}
  const heat=EFHeat.computeHeatmap(frames,[0,0,1,1],opts);
  let an=null;
  return MAP.part={key,heat,get an(){return an||(an=EFAnalytics.computeMuseumAnalytics({heatmap:heat,exhibits:MAP.arts}))}}}
function drawRealHeat(c,t){                // map 1 camera của dashboard (toạ độ 0-1 của ảnh map): heatmap tích luỹ theo video
  const modeName=S.heatMode||'presence';
  if(modeName==='deadzone'){drawRealOverlay(c,'deadzone',t);return}
  const b=drawRealBase(c);if(!b)return;
  const {x,w,h,iw,ih,ox,oy,X,Y}=b,cur=realHeatAt(t);
  if(!cur){x.fillStyle='#555E66';x.font='500 13px '+UI_FONT;x.textAlign='center';
    x.fillText('Waiting for first person position…',w/2,h/2);MAP.shown=0;MAP.unit='people';setMapInfo('');return}
  const H=cur.heat,M=H&&H.modes&&H.modes[modeName];
  MAP.shown=H?H.people:0;MAP.unit='people';
  if(!M||!M.canvas||!M.peak){const msg=heatEmptyMsg(H,modeName);drawCanvasNotice(x,w,h,msg);setMapInfo(msg);return}
  x.save();x.beginPath();x.roundRect(ox,oy,iw,ih,6);x.clip();x.imageSmoothingEnabled=true;x.drawImage(M.canvas,ox,oy,iw,ih);x.restore();
  drawHotspotMarkers(x,w,M.hotspots,X,Y);
  heatLegend(x,w,h,M);
  setMapInfo(heatPeakSummary(modeName,M.peak,`(${(M.peak.x*100).toFixed(0)}%, ${(M.peak.y*100).toFixed(0)}%)`,null,H.analytics.filteredStaticIds.length))}

/* ---------- Spatial & Visitor Behavior Analytics (Proposals 1, 2, 4, 5, 7 — js/museum_analytics.js) ---------- */
function ensureDemoAnalytics(){
  if(!DATA||DATA.real||!S.loaded||!DATA.tracks||!DATA.tracks.length)return null;
  if(!DATA.heat){
    const dt=.5,frames=[];
    for(let t=0;t<=D+1e-6;t+=dt){
      const people=activeAt(t).map(p=>({id:p.id,x:p.fx,y:p.fy}));
      frames.push({t:+t.toFixed(3),people})}
    DATA.heat=EFHeat.computeHeatmap(frames,[0,0,1,1],{cell:1/48,sigma:.035,peakRadius:.06,yUp:false,isMetric:false,fps:2})}
  if(!DATA.analytics){
    DATA.analytics=EFAnalytics.computeMuseumAnalytics({heatmap:DATA.heat,exhibits:DATA.arts})}
  return{heat:DATA.heat,an:DATA.analytics,label:'Sample data (demo)',isMetric:false}}
function ensureRealAnalytics(){
  if(MAP.keys&&MAP.keys.length){
    if(!MAP.heat)MAP.heat=EFHeat.computeFrameHeat(MAP.frames,MAP.keys,MAP.fps);
    if(!MAP.analytics)MAP.analytics=EFAnalytics.computeMuseumAnalytics({heatmap:MAP.heat,exhibits:MAP.arts});
    return{heat:MAP.heat,an:MAP.analytics,label:'2D Map (1 camera)',isMetric:false};
  }
  if(MAP.hist&&MAP.hist.length){
    const cur=realHeatAt(Infinity);
    if(cur&&cur.an)return{heat:cur.heat,an:cur.an,label:'2D Map (Realtime · LIVE)',isMetric:false};
  }
  return null;
}
function currentAnalytics(){
  if(typeof EFAnalytics==='undefined')return null;
  if(typeof SITEDATA!=='undefined'&&SITEDATA&&SITEDATA.heat){
    if(!SITEDATA.analytics)SITEDATA.analytics=EFAnalytics.computeMuseumAnalytics({heatmap:SITEDATA.heat,cams:SITEDATA.cams,exhibits:SITEDATA.artifacts||[]});
    return{heat:SITEDATA.heat,an:SITEDATA.analytics,label:'Multi-camera stitched map (m)',isMetric:true}}
  const r=ensureRealAnalytics();if(r)return r;
  return ensureDemoAnalytics()}

function drawArrowHead(x,x1,y1,x2,y2,sz){
  const ang=Math.atan2(y2-y1,x2-x1);
  x.beginPath();x.moveTo(x2,y2);
  x.lineTo(x2-sz*Math.cos(ang-Math.PI/6),y2-sz*Math.sin(ang-Math.PI/6));
  x.lineTo(x2-sz*Math.cos(ang+Math.PI/6),y2-sz*Math.sin(ang+Math.PI/6));
  x.closePath();x.fill()}

function drawOverlayLayer(x,w,h,tab,an,heat,toX,toY,drawGridCanvas,isMetric,isDark=false){
  const coordFmt=(px,py)=>isMetric?`(${px.toFixed(1)}; ${py.toFixed(1)}) m`:`(${(px*100).toFixed(0)}%, ${(py*100).toFixed(0)}%)`;
  if(tab==='bottleneck'){
    const bn=an.bottleneck;
    if(bn&&bn.canvas)drawGridCanvas(bn.canvas);
    const hs=(bn&&bn.hotspots)||[];
    hs.forEach((b,idx)=>{
      const px=toX(b.x),py=toY(b.y);
      x.strokeStyle=idx===0?'#FF4D79':'rgba(255,176,32,.9)';x.lineWidth=idx===0?2.5:1.8;
      x.beginPath();x.arc(px,py,idx===0?14:10,0,7);x.stroke();
      const txt=`Bottleneck #${idx+1} · ${b.peakConcurrent} visitors (-${Math.round(b.speedDropPct*100)}% speed)`;
      x.font='600 10.5px '+UI_FONT;x.textAlign='left';
      const tw=x.measureText(txt).width,lx=Math.max(8,Math.min(px+16,w-tw-10)),ly=Math.max(py-10,16);
      x.fillStyle='rgba(8,11,14,.84)';x.fillRect(lx-4,ly-11,tw+8,15);
      x.fillStyle=idx===0?'#FF8FA8':'#FFD480';x.fillText(txt,lx,ly)});
    MAP.shown=hs.length;MAP.unit='bottlenecks';
    setMapInfo(hs.length?`${hs.length} bottleneck(s) · peak at ${coordFmt(hs[0].x,hs[0].y)} (${hs[0].peakConcurrent} visitors, -${Math.round(hs[0].speedDropPct*100)}% speed)`:'No bottlenecks detected (density & speed normal)');
    return}
  if(tab==='flow'){
    const fl=an.flow;
    // Zone-to-zone transition arcs
    const trs=(fl&&fl.transitions)||[];
    const maxCnt=trs.length?trs[0].count:1;
    trs.slice(0,8).forEach(tr=>{
      const x1=toX(tr.fromX),y1=toY(tr.fromY),x2=toX(tr.toX),y2=toY(tr.toY);
      x.strokeStyle=isDark?'rgba(255,148,77,.82)':'rgba(232,93,26,.72)';
      x.fillStyle=isDark?'#FF944D':'#E85D1A';
      x.lineWidth=1.75+2.8*(tr.count/maxCnt);
      x.beginPath();x.moveTo(x1,y1);x.lineTo(x2,y2);x.stroke();
      drawArrowHead(x,x1,y1,x2,y2,7.5)});
    // Dominant flow vectors
    const vecs=(fl&&fl.vectors)||[];
    const maxVis=vecs.reduce((m,v)=>Math.max(m,v.visitors),1);
    const vecRgb=isDark?'96,204,255':'27,100,184';
    vecs.forEach(v=>{
      const cx=toX(v.x),cy=toY(v.y);
      const ex=toX(v.x+v.ux*(fl.cellW*.38)),ey=toY(v.y+v.uy*(fl.cellH*.38));
      const alpha=(isDark?.55:.48)+.42*(v.visitors/maxVis);
      x.strokeStyle=`rgba(${vecRgb},${alpha.toFixed(2)})`;x.fillStyle=`rgba(${vecRgb},${alpha.toFixed(2)})`;
      x.lineWidth=1.5+1.5*(v.alignment||.5);
      x.beginPath();x.moveTo(cx,cy);x.lineTo(ex,ey);x.stroke();
      drawArrowHead(x,cx,cy,ex,ey,5.8)});
    MAP.shown=vecs.length;MAP.unit='flow vectors';
    setMapInfo(vecs.length?`Movement flow: ${vecs.length} dominant vectors`+(trs.length?` · strongest ${trs[0].fromName} → ${trs[0].toName} (${trs[0].count} trips)`:''):'Not enough movement steps to draw flow');
    return}
  if(tab==='deadzone'){
    const sp=an.space;
    if(sp&&sp.canvas)drawGridCanvas(sp.canvas);
    const cls=(sp&&sp.deadZoneClusters)||[];
    cls.slice(0,4).forEach((cl,idx)=>{
      const px=toX(cl.cx),py=toY(cl.cy);
      x.strokeStyle='#7AB8FF';x.lineWidth=1.6;x.setLineDash([4,3]);
      x.beginPath();x.arc(px,py,11,0,7);x.stroke();x.setLineDash([]);
      const pct=Math.round(cl.areaPctOfObserved*100);
      const txt=`Dead zone #${idx+1} (${pct}%`+(cl.areaSqM!=null?` · ${cl.areaSqM.toFixed(1)} m²`:'')+')';
      x.font='600 10.5px '+UI_FONT;x.textAlign='left';
      const tw=x.measureText(txt).width,lx=Math.max(8,Math.min(px+13,w-tw-10)),ly=Math.max(py-8,16);
      x.fillStyle='rgba(8,11,14,.84)';x.fillRect(lx-4,ly-11,tw+8,15);
      x.fillStyle='#9EC8FF';x.fillText(txt,lx,ly)});
    MAP.shown=Math.round((sp?sp.activeAreaRatio:0)*100);MAP.unit='% utilization';
    setMapInfo(sp?`Space utilization: ${Math.round(sp.activeAreaRatio*100)}% active · ${Math.round(sp.deadAreaRatio*100)}% dead zone (${cls.length} large clusters)`:'No spatial data yet')}
}

function drawSiteOverlay(B,tab,T){
  const {x,w,h,X,Y,ox,oy,sc,D_}=B,cur=siteHeatAt(tab==='deadzone'?Infinity:T),H=cur.heat,[x0,y0]=H.bounds||D_.bounds,[vx0,vy0,vx1,vy1]=D_.view||D_.bounds;
  const drawGrid=cv=>{x.save();x.beginPath();x.roundRect(ox,oy,(vx1-vx0)*sc,(vy1-vy0)*sc,6);x.clip();x.imageSmoothingEnabled=true;
    x.drawImage(cv,X(x0),Y(y0+H.ny*H.cell),H.nx*H.cell*sc,H.ny*H.cell*sc);x.restore()};
  drawOverlayLayer(x,w,h,tab,cur.an,H,X,Y,drawGrid,true);
  siteCams(B,true)}

function drawRealOverlay(c,tab,t){
  const b=drawRealBase(c);if(!b)return;
  const {x,w,h,iw,ih,ox,oy,X,Y}=b;
  const cur=realHeatAt(tab==='deadzone'&&!LIVE&&MAP.keys&&MAP.keys.length?Infinity:t);
  if(!cur){x.fillStyle='#555E66';x.font='500 13px '+UI_FONT;x.textAlign='center';
    x.fillText('Waiting for first person position…',w/2,h/2);setMapInfo('');return}
  const drawGrid=cv=>{x.save();x.beginPath();x.roundRect(ox,oy,iw,ih,6);x.clip();x.imageSmoothingEnabled=true;x.drawImage(cv,ox,oy,iw,ih);x.restore()};
  drawOverlayLayer(x,w,h,tab,cur.an,cur.heat,X,Y,drawGrid,false,false)}

function drawDemoOverlay(c,tab){
  const cur=ensureDemoAnalytics();
  if(!cur)return;
  const {x,w,h}=fit(c);if(w<30||h<30)return;
  drawMap(c,{live:false,t:0,trails:false,zones:true,heat:false,all:false});
  const R=floorRect(w,h),toX=fx=>R.x+fx*R.w,toY=fy=>R.y+fy*R.h;
  const drawGrid=cv=>{x.save();x.beginPath();x.roundRect(R.x,R.y,R.w,R.h,6);x.clip();x.imageSmoothingEnabled=true;x.drawImage(cv,R.x,R.y,R.w,R.h);x.restore()};
  if(tab==='heat'){
    const modeName=S.heatMode||'presence';
    if(modeName==='deadzone'){drawOverlayLayer(x,w,h,'deadzone',cur.an,cur.heat,toX,toY,drawGrid,false);return}
    const M=cur.heat.modes[modeName];
    if(M&&M.canvas&&M.peak){drawGrid(M.canvas);drawHotspotMarkers(x,w,M.hotspots,toX,toY);heatLegend(x,w,h,M);
      setMapInfo(heatPeakSummary(modeName,M.peak,`(${(M.peak.x*100).toFixed(0)}%, ${(M.peak.y*100).toFixed(0)}%)`,null,cur.heat.analytics.filteredStaticIds.length))}
    else{const msg=heatEmptyMsg(cur.heat,modeName);drawCanvasNotice(x,w,h,msg);setMapInfo(msg)}
    return}
  drawOverlayLayer(x,w,h,tab,cur.an,cur.heat,toX,toY,drawGrid,false)}

function drawAttractionMatrix(an){
  const c=$('#anMatrix');if(!c)return;
  const {x,w,h}=fit(c);if(w<10||h<10)return;
  x.clearRect(0,0,w,h);
  const padL=38,padR=16,padT=16,padB=28,pw=Math.max(40,w-padL-padR),ph=Math.max(40,h-padT-padB);
  const items=(an&&an.attraction&&an.attraction.items)||[];
  const thrA=an&&an.attraction?an.attraction.thresholds.attractionPower:.35;
  const thrH=an&&an.attraction?an.attraction.thresholds.holdingPowerSec:10;
  const maxH=Math.max(thrH*2.2,...items.map(it=>it.holdingPowerSec*1.15),20);
  const X=a=>padL+clamp(a,0,1)*pw,Y=s=>padT+(1-clamp(s/maxH,0,1))*ph;
  const tx=X(thrA),ty=Y(thrH);
  // 4 shaded quadrants
  x.fillStyle='rgba(61,220,151,.08)';x.fillRect(tx,padT,padL+pw-tx,ty-padT);         // Ngôi sao
  x.fillStyle='rgba(255,176,32,.07)';x.fillRect(tx,ty,padL+pw-tx,padT+ph-ty);        // Lướt nhanh
  x.fillStyle='rgba(91,155,234,.08)';x.fillRect(padL,padT,tx-padL,ty-padT);          // Viên ngọc ẩn
  x.fillStyle='rgba(148,160,172,.05)';x.fillRect(padL,ty,tx-padL,padT+ph-ty);        // Vùng lạnh
  // Axes & thresholds
  x.strokeStyle='rgba(17,18,20,.18)';x.lineWidth=1;x.strokeRect(padL,padT,pw,ph);
  x.setLineDash([4,4]);x.strokeStyle='rgba(17,18,20,.32)';
  x.beginPath();x.moveTo(tx,padT);x.lineTo(tx,padT+ph);x.moveTo(padL,ty);x.lineTo(padL+pw,ty);x.stroke();x.setLineDash([]);
  // Quadrant labels
  x.font='600 10px '+UI_FONT;x.fillStyle='#157347';x.textAlign='right';x.fillText('Star',padL+pw-5,padT+12);
  x.fillStyle='#9A6000';x.fillText('Skim',padL+pw-5,padT+ph-5);
  x.fillStyle='#1B64B8';x.textAlign='left';x.fillText('Hidden Gem',padL+5,padT+12);
  x.fillStyle='#555E66';x.fillText('Cold Zone',padL+5,padT+ph-5);
  // Axis captions
  x.fillStyle='#555E66';x.font='10px '+UI_FONT;x.textAlign='center';
  x.fillText('Attraction Power (% visitors stopping ≥ 3s)',padL+pw/2,h-7);
  x.save();x.translate(12,padT+ph/2);x.rotate(-Math.PI/2);x.fillText('Holding (s)',0,0);x.restore();
  // Plot items
  if(!items.length){x.fillStyle='#555E66';x.font='12px '+UI_FONT;x.textAlign='center';x.fillText('No exhibit / zone data yet',padL+pw/2,padT+ph/2);return}
  const placed=[];
  items.forEach(it=>{
    const px=X(it.attractionPower),py=Y(it.holdingPowerSec),col=it.quadrantMeta.color;
    x.fillStyle=col;x.beginPath();x.arc(px,py,6,0,7);x.fill();
    x.strokeStyle='#FFFFFF';x.lineWidth=1.5;x.stroke();
    x.fillStyle='#121518';x.font='600 10.5px '+UI_FONT;
    const rightSide=px<=padL+pw*.72;
    const tw=x.measureText(it.name).width;
    const lx=rightSide?Math.min(px+9,padL+pw-tw-2):Math.max(px-9,padL+tw+2);
    let ly=clamp(py+3.5,padT+12,padT+ph-4);
    for(let tries=0;tries<6;tries++){
      const hit=placed.some(b=>Math.abs(b.y-ly)<12&&((rightSide?lx:lx-tw)<b.x2+4)&&((rightSide?lx+tw:lx)>b.x1-4));
      if(!hit)break;
      ly=clamp(ly+(tries%2===0?-13:13)*(Math.floor(tries/2)+1),padT+12,padT+ph-4)}
    placed.push({x1:rightSide?lx:lx-tw,x2:rightSide?lx+tw:lx,y:ly});
    x.textAlign=rightSide?'left':'right';
    x.fillText(it.name,lx,ly)})}

function drawFatigueChart(an){
  const c=$('#anFatigueChart');if(!c)return;
  const {x,w,h}=fit(c);if(w<10||h<10)return;
  x.clearRect(0,0,w,h);
  const ft=an&&an.fatigue,qs=(ft&&ft.quartiles)||[];
  const padL=34,padR=34,padT=18,padB=26,pw=Math.max(40,w-padL-padR),ph=Math.max(40,h-padT-padB);
  x.strokeStyle='rgba(17,18,20,.14)';x.lineWidth=1;x.strokeRect(padL,padT,pw,ph);
  if(!ft||!ft.eligibleVisitors){
    x.fillStyle='#555E66';x.font='12px '+UI_FONT;x.textAlign='center';
    x.fillText(`Need visitor visits ≥ ${ft?ft.minTrackSec:60}s to plot museum fatigue curve`,w/2,h/2);return}
  const maxSpd=Math.max(...qs.map(q=>q.avgSpeed),.1)*1.25;
  const bw=pw/4;
  // Bars = stopRatio (0..100%)
  qs.forEach((q,i)=>{
    const cx=padL+bw*(i+.5),barW=Math.min(34,bw*.45),bh=clamp(q.stopRatio,0,1)*ph;
    const isOnset=ft.onsetQuartile===q.quartile;
    x.fillStyle=isOnset?'rgba(255,176,32,.48)':'rgba(61,220,151,.35)';
    x.fillRect(cx-barW/2,padT+ph-bh,barW,bh);
    x.strokeStyle=isOnset?'#FFB020':'#3DDC97';x.lineWidth=1.2;
    x.strokeRect(cx-barW/2,padT+ph-bh,barW,bh);
    x.fillStyle='#3A4048';x.font='600 10.5px '+UI_FONT;x.textAlign='center';
    x.fillText('Q'+q.quartile,cx,h-8);
    x.fillStyle='#157347';x.font='10px '+UI_FONT;
    x.fillText(Math.round(q.stopRatio*100)+'%',cx,Math.max(padT+10,padT+ph-bh-4))});
  // Line = avgSpeed
  x.strokeStyle='#E85D1A';x.lineWidth=2.2;x.beginPath();
  qs.forEach((q,i)=>{const cx=padL+bw*(i+.5),cy=padT+(1-q.avgSpeed/maxSpd)*ph;i?x.lineTo(cx,cy):x.moveTo(cx,cy)});x.stroke();
  qs.forEach((q,i)=>{const cx=padL+bw*(i+.5),cy=padT+(1-q.avgSpeed/maxSpd)*ph;
    x.fillStyle='#E85D1A';x.beginPath();x.arc(cx,cy,4,0,7);x.fill();
    x.fillStyle='#C4490E';x.font='10px '+UI_FONT;x.textAlign='center';x.fillText(q.avgSpeed.toFixed(2),cx,Math.max(padT+10,cy-7))});
  // Mini legend
  x.font='10px '+UI_FONT;x.textAlign='left';x.fillStyle='#157347';x.fillText('■ Stop rate (%)',padL+4,padT-5);
  x.textAlign='right';x.fillStyle='#E85D1A';x.fillText('● Avg speed',padL+pw-4,padT-5)}

function renderAnalytics(){
  if(!$('#analyticsSec'))return;
  const cur=currentAnalytics();
  const expBtn=$('#anExportBtn');
  if(!cur||!cur.an){
    $('#anMeta').textContent='No trajectory data yet';
    if(expBtn)expBtn.disabled=true;
    $('#anAttrTag').textContent='Attraction vs. Holding';
    $('#anAttrList').innerHTML='<p class="note empty">Run video analysis to compute Attraction Power &amp; Holding Power.</p>';
    $('#anArchTag').textContent='0 visitors';
    $('#anArchetypes').innerHTML='<p class="note empty">No visitor data yet.</p>';
    $('#anFatigueBadge').className='an-banner';
    $('#anFatigueBadge').textContent='No data yet to evaluate museum fatigue onset & skip rate.';
    $('#anTransitions').innerHTML='';
    if($('#anSpaceKpis'))$('#anSpaceKpis').innerHTML='<div class="an-mk"><small>Active Floor</small><b>—</b></div><div class="an-mk"><small>Dead Zones</small><b>—</b></div><div class="an-mk"><small>Bottlenecks</small><b>—</b></div>';
    if($('#anBottleneckList'))$('#anBottleneckList').innerHTML='<p class="note empty">No space utilization or bottleneck data yet.</p>';
    drawAttractionMatrix(null);drawFatigueChart(null);return}

  const {an,label,isMetric}=cur;
  if(expBtn)expBtn.disabled=false;
  $('#anMeta').textContent=`${label} · ${an.meta.totalVisitors} anonymous visitors · ${Math.round(an.meta.durationSec)}s`;

  // 1. Attraction vs Holding Matrix
  const at=an.attraction;
  $('#anAttrTag').textContent=`${at.source==='exhibits'?'Exhibits':'Auto zones'} · Avg ${Math.round(at.summary.avgAttractionPower*100)}% / ${at.summary.avgHoldingPowerSec.toFixed(1)}s`;
  drawAttractionMatrix(an);
  $('#anAttrList').innerHTML=at.items.length?at.items.map(it=>{
    const q=it.quadrantMeta;
    return`<div class="an-row" title="${esc(q.advice)}"><b title="${esc(it.name)}">${esc(it.name)}</b><span class="num">Attract ${Math.round(it.attractionPower*100)}% (${it.stoppers}/${it.passers})</span><span class="num">Hold ${it.holdingPowerSec.toFixed(1)}s</span><span class="an-q q-${esc(it.quadrant)}">${esc(q.label)}</span><span class="an-advice">${esc(q.advice)}</span></div>`}).join('')
    :'<p class="note empty">No exhibits or zones recorded.</p>';

  // 7. Visitor Archetypes (Verón & Levasseur)
  const ar=an.archetypes;
  $('#anArchTag').textContent=`${ar.total} visitors`+(ar.dominantMeta?` · Dominant: ${ar.dominantMeta.label}`:'');
  $('#anArchetypes').innerHTML=['ant','butterfly','fish','grasshopper'].map(key=>{
    const m=ar.meta[key],cnt=ar.counts[key],pct=Math.round((ar.shares[key]||0)*100);
    const sub=ar.visitors.filter(v=>v.archetype===key);
    const avgStop=sub.length?Math.round(sub.reduce((s,v)=>s+v.stopRatio,0)/sub.length*100):0;
    const avgCov=sub.length?Math.round(sub.reduce((s,v)=>s+v.coverage,0)/sub.length*100):0;
    return`<div class="an-arch-item"><div class="an-arch-top"><b><i class="an-arch-dot" style="background:${m.color}"></i>${esc(m.label)}</b><span>${cnt} visitors (${pct}%)</span></div><div class="an-bar"><i style="width:${pct}%;background:${m.color}"></i></div><div class="an-arch-desc"><span>${esc(m.desc)}</span><span>${sub.length?`Stop ${avgStop}% · Cover ${avgCov}%`:'—'}</span></div></div>`}).join('');

  // 4. Museum Fatigue + Skip Rate + Transitions
  const ft=an.fatigue,sk=an.skipRate,fl=an.flow;
  $('#anFatigueTag').textContent=`Avg skip ${Math.round(sk.avgPasserSkipRate*100)}%`;
  const fb=$('#anFatigueBadge');
  if(!ft.eligibleVisitors){fb.className='an-banner';fb.textContent=`Not enough long-stay visitors (≥ ${ft.minTrackSec}s) to detect museum fatigue onset.`}
  else if(ft.detected){fb.className='an-banner warn';fb.textContent=`Museum fatigue detected from Q${ft.onsetQuartile||4} (~${ft.onsetProgressPct||75}% of visit${ft.onsetAvgTimeSec!=null?', ~'+Math.round(ft.onsetAvgTimeSec)+'s':''}): speed +${Math.round(ft.speedIncreasePct*100)}%, stop rate -${Math.round(ft.stopDropPct*100)}%.`}
  else{fb.className='an-banner ok';fb.textContent=`Steady viewing pace across ${ft.eligibleVisitors} visitors (avg ${Math.round(ft.avgEligibleVisitSec)}s/visitor) · Avg exhibit skip rate ${Math.round(sk.avgPasserSkipRate*100)}%.`}
  drawFatigueChart(an);
  $('#anTransitions').innerHTML=fl.transitions.length
    ?fl.transitions.slice(0,5).map(t=>`<span class="an-chip">${esc(t.fromName)} → ${esc(t.toName)} (${t.count})</span>`).join('')
    :'<span class="note" style="margin:0">No zone-to-zone transitions recorded yet.</span>';

  // 2 & 5. Space Utilization + Dead Zones + Bottlenecks
  if($('#anSpaceKpis')&&$('#anBottleneckList')){
    const sp=an.space,bn=an.bottleneck,coordFmt=(px,py)=>isMetric?`(${px.toFixed(1)}; ${py.toFixed(1)}) m`:`(${(px*100).toFixed(0)}%, ${(py*100).toFixed(0)}%)`;
    $('#anSpaceKpis').innerHTML=`<div class="an-mk"><small>Active Floor</small><b style="color:var(--ok)">${Math.round(sp.activeAreaRatio*100)}%</b></div><div class="an-mk"><small>Dead Zones</small><b style="color:var(--art)">${Math.round(sp.deadAreaRatio*100)}%</b></div><div class="an-mk"><small>Bottlenecks</small><b style="color:${bn.summary.count?'var(--steal)':'var(--muted)'}">${bn.summary.count}</b></div>`;
    const rows=[];
    bn.hotspots.forEach((b,i)=>{
      rows.push(`<div class="an-row"><b>Bottleneck #${i+1} · ${coordFmt(b.x,b.y)}</b><span class="num">${b.peakConcurrent} visitors</span><span class="num">-${Math.round(b.speedDropPct*100)}% speed</span><span class="an-q q-cong">Congested</span></div>`)});
    sp.deadZoneClusters.slice(0,3).forEach((cl,i)=>{
      rows.push(`<div class="an-row"><b>Dead Zone #${i+1} · ${coordFmt(cl.cx,cl.cy)}</b><span class="num">${Math.round(cl.areaPctOfObserved*100)}% floor</span><span class="num">${cl.areaSqM!=null?cl.areaSqM.toFixed(1)+' m²':cl.cellCount+' cells'}</span><span class="an-q q-dead">0 visitors</span></div>`)});
    $('#anBottleneckList').innerHTML=rows.length?rows.join(''):'<p class="note empty">No significant congestion bottlenecks or dead-zone clusters detected.</p>';
  }}

function redrawAnalyticsCharts(){
  const cur=currentAnalytics();
  drawAttractionMatrix(cur&&cur.an?cur.an:null);
  drawFatigueChart(cur&&cur.an?cur.an:null)}
let _anResizeTimer=0;
window.addEventListener('resize',()=>{clearTimeout(_anResizeTimer);_anResizeTimer=setTimeout(()=>{if(!$('#v-dash').hidden)redrawAnalyticsCharts()},120)});

$$('[data-mapjump]').forEach(btn=>{btn.onclick=()=>{
  if(btn.dataset.mapjump==='deadzone'){
    const hm=$('#heatModes [data-hm="deadzone"]');if(hm)hm.click();
    const p=$('#panel-mapHeat');if(p)p.scrollIntoView({behavior:'smooth',block:'center'});
  }}});
if($('#anExportBtn'))$('#anExportBtn').onclick=()=>{
  const cur=currentAnalytics();if(!cur||!cur.an)return;
  const clean=JSON.parse(JSON.stringify(cur.an,(k,v)=>{
    if(k==='grid'||k==='norm'||k==='deadMask'||k==='observedMask'||k==='peakConcurrentGrid'||k==='avgSpeedGrid'||k==='canvas')return undefined;
    return v}));
  const a=document.createElement('a');
  const url=URL.createObjectURL(new Blob([JSON.stringify(clean,null,2)],{type:'application/json'}));
  a.href=url;a.download='exhibitflow_museum_analytics.json';a.click();
  setTimeout(()=>URL.revokeObjectURL(url),1000)};

/* ---------- Hiệu chuẩn camera tự nhập: mỗi video một file JSON (K, R, t), hoặc một file chung cho cả các camera ---------- */
S.cal={per:{},all:null,rt:{}};
const calOn=()=>!!S.cal.all||Object.keys(S.cal.per).length>0;
const rtCamKey=()=>($('#camSel')&&$('#camSel').value)||'__url';
const rtCalFile=()=>(S.cal.rt&&S.cal.rt[rtCamKey()])||null;
function renderCalBox(){const box=$('#calBox');if(!box)return;
  if(S.mode==='rt'){
    box.hidden=false;
    if($('#calTitle'))$('#calTitle').textContent='Camera Calibration';
    if($('#calHint'))$('#calHint').textContent=S.rtGpu
      ?'Upload a JSON calibration file (K, R, t) for this camera to project live tracks onto a calibrated 2D floorplan.'
      :'GPU processing is off (raw recording only). Enable GPU in Settings to use camera calibration.';
    $('#calRows').hidden=false;$('#calAllRow').hidden=true;
    const camName=camChoice().name,rf=rtCalFile();
    $('#calRows').innerHTML=`<div class="calrow"><span title="${esc(camName)}">${esc(camName)}</span><input type="file" accept=".json,application/json" data-cal="rt" hidden><button class="btn sm" type="button" data-calbtn="rt">Select calibration</button><em class="${rf?'ok':''}">${rf?esc(rf.name):'not selected'}</em>${rf?`<button class="calx" type="button" data-calclr="rt" title="Remove calibration" aria-label="Remove calibration">×</button>`:''}</div>`;
    box.querySelectorAll('button').forEach(b=>b.disabled=!!S.running);
    return;
  }
  const preset=!!$('#siteSel').value;
  if($('#calTitle'))$('#calTitle').textContent='Multi-Camera Calibration';
  if($('#calHint'))$('#calHint').textContent='Upload a JSON calibration file per camera or one shared file to fuse views onto a common floorplan.';
  const show=S.mode==='batch'&&S.files.length>=1;box.hidden=!show;if(!show)return;
  $('#calRows').hidden=preset;$('#calAllRow').hidden=preset;
  $('#calRows').innerHTML=S.files.map((f,i)=>`<div class="calrow"><span title="${esc(f.name)}">CAM ${i+1} · ${esc(f.name)}</span><input type="file" accept=".json,application/json" data-cal="${i}" hidden><button class="btn sm" type="button" data-calbtn="${i}">Select calibration</button><em class="${S.cal.per[i]?'ok':''}">${S.cal.per[i]?esc(S.cal.per[i].name):'not selected'}</em>${S.cal.per[i]?`<button class="calx" type="button" data-calclr="${i}" title="Remove calibration CAM ${i+1}" aria-label="Remove calibration CAM ${i+1}">×</button>`:''}</div>`).join('');
  const a=$('#calAllName');a.textContent=S.cal.all?S.cal.all.name:'not selected';a.className=S.cal.all?'ok':'';
  if($('#calAllClr'))$('#calAllClr').hidden=!S.cal.all;
  box.querySelectorAll('button').forEach(b=>b.disabled=!!S.running)}
$('#calRows').onclick=e=>{const x=e.target.closest('[data-calclr]');if(x){if(x.dataset.calclr==='rt'){if(S.cal.rt)delete S.cal.rt[rtCamKey()]}else delete S.cal.per[x.dataset.calclr];renderCalBox();return}
  const b=e.target.closest('[data-calbtn]');if(b)$(`#calRows [data-cal="${b.dataset.calbtn}"]`).click()};
$('#calRows').onchange=e=>{const i=e.target.dataset.cal;if(i==null)return;
  if(i==='rt'){S.cal.rt=S.cal.rt||{};if(e.target.files[0])S.cal.rt[rtCamKey()]=e.target.files[0];else delete S.cal.rt[rtCamKey()];renderCalBox();return}
  if(e.target.files[0])S.cal.per[i]=e.target.files[0];else delete S.cal.per[i];renderCalBox()};
$('#calAllBtn').onclick=()=>$('#calAll').click();
$('#calAll').onchange=e=>{S.cal.all=e.target.files[0]||null;renderCalBox()};
if($('#calAllClr'))$('#calAllClr').onclick=()=>{S.cal.all=null;$('#calAll').value='';renderCalBox()};

/* ---------- Map tabs: events | heatmap | bottleneck | flow | deadzone ---------- */
const _hm=$('#heatModes');if(_hm)_hm.onclick=e=>{const b=e.target.closest('[data-hm]');if(!b)return;S.heatMode=b.dataset.hm;$$('#heatModes .tg').forEach(x=>x.classList.toggle('on',x===b));_panelsAt=0};

/* ---------- Upload ---------- */
function setFile(f){if(!f)return;S.file=f;$('#src').value=f.name;
  S.videoURL=URL.createObjectURL(f);vid.src=S.videoURL;vid.hidden=false;$('#vmsg').hidden=true;
  resetData();S.srcName=f.name;setStatus('Video selected');renderKpis();logLine('Video selected: '+f.name)}
$('#uploadBtn').onclick=()=>$('#file').click();
$('#file').onchange=e=>{const fs=[...e.target.files];S.files=fs;CAMRES=[];CAMIDX=-1;renderCamTabs();
  if(fs.length>1){S.file=fs[0];$('#src').value=`${fs.length} videos: ${fs.map(f=>f.name).join(', ')}`;S.videoURL=URL.createObjectURL(fs[0]);vid.src=S.videoURL;vid.hidden=false;$('#vmsg').hidden=true;
    resetData();S.srcName=`${fs.length} cameras`;setStatus(`Selected ${fs.length} videos`);renderKpis();logLine(`Selected ${fs.length} videos: each video runs as one camera, results appear in tabs CAM 1, CAM 2...`)}
  else setFile(fs[0]);
  S.cal.per={};renderCalBox()};
$('#src').oninput=()=>{S.file=null;S.files=[];renderCalBox()};
$('#runBtn').onclick=startAnalysis;
$('#stopBtn').onclick=()=>{S.cancel=true;logLine('Stopping…')};
if($('#forceCancelBtn'))$('#forceCancelBtn').onclick=()=>{S.forceCancel=true;logLine('Force cancelling…')};

/* ---------- Live Interactive SAM Mask Editor ---------- */
function getRenderedImageRect(img,canvas){
  const cw=canvas.clientWidth||canvas.width,ch=canvas.clientHeight||canvas.height;
  const nw=(img&&img.naturalWidth)||0,nh=(img&&img.naturalHeight)||0;
  if(!nw||!nh)return{ox:0,oy:0,rw:cw,rh:ch};
  const s=Math.min(cw/nw,ch/nh),rw=nw*s,rh=nh*s;
  return{ox:(cw-rw)/2,oy:(ch-rh)/2,rw,rh};
}
function pointInPoly(px,py,poly){
  let inside=false;
  for(let i=0,j=poly.length-1;i<poly.length;j=i++){
    const xi=poly[i][0],yi=poly[i][1],xj=poly[j][0],yj=poly[j][1];
    if(((yi>py)!==(yj>py))&&(px<(xj-xi)*(py-yi)/((yj-yi)||1e-9)+xi))inside=!inside;
  }
  return inside;
}
function hitTestMask(nx,ny){
  for(let k=MASK_EDIT.arts.length-1;k>=0;k--){
    const a=MASK_EDIT.arts[k];
    for(const poly of (a.contours_norm||[])){
      if(poly.length>=3&&pointInPoly(nx,ny,poly))return a.id;
    }
    const b=a.box_norm;
    if(b&&b.length===4&&nx>=b[0]&&nx<=b[2]&&ny>=b[1]&&ny<=b[3])return a.id;
  }
  return null;
}
function renderMaskChips(){
  const box=$('#maskChipList');if(!box)return;
  if(!MASK_EDIT.arts.length){box.innerHTML='';return}
  box.innerHTML=MASK_EDIT.arts.map(a=>`<span class="mask-chip${a.removed?' removed':''}" data-mask-id="${a.id}">#${a.id}${a.removed?' (removed)':''}<button type="button" class="mask-chip-del" data-del-mask="${a.id}" title="Remove exhibit #${a.id}" aria-label="Remove exhibit #${a.id}">×</button></span>`).join('');
}
function setMaskData(data){
  MASK_EDIT.arts=(data&&Array.isArray(data.artifacts))?data.artifacts:[];
  renderMaskChips();
  syncMaskEditorUI();
}
async function refreshLiveMasks(){
  if(!isLiveMaskReady())return;
  const data=await(await API.f(`/api/jobs/${S.jobId}/masks`)).json();
  setMaskData(data);
}
async function checkCameraPreset(src){
  const btn=$('#maskLoadPresetBtn');if(!btn)return;
  const info=await(await API.f(`/api/camera-presets?source=${encodeURIComponent(src)}`)).json();
  MASK_EDIT.presetExists=!!(info&&info.exists);
  MASK_EDIT.presetCount=(info&&info.count)||0;
  btn.textContent=MASK_EDIT.presetExists?`Load Preset (${MASK_EDIT.presetCount})`:'Load Preset';
  syncMaskEditorUI();
}
function setMaskEditMode(mode){
  MASK_EDIT.mode=mode==='del'?'del':'add';
  syncMaskEditorUI();
}
async function deleteLiveMask(aid){
  if(!isLiveMaskReady()||MASK_EDIT.busy)return;
  MASK_EDIT.busy=true;
  try{const data=await(await API.f(`/api/jobs/${S.jobId}/masks/${aid}`,{method:'DELETE'})).json();setMaskData(data);logLine(`Removed mask #${aid}.`)}
  catch(err){logLine('Remove mask failed: '+err.message,true)}finally{MASK_EDIT.busy=false}
}
function drawMaskOverlayOnRect(x,rect){
  for(const a of MASK_EDIT.arts){
    const isHover=MASK_EDIT.hoverId===a.id;
    const isRemoved=!!a.removed;
    x.save();
    if(isRemoved&&!isHover){
      x.setLineDash([4,4]);
      x.fillStyle='rgba(148,163,184,0.12)';
      x.strokeStyle='#94a3b8';
    }else{
      x.fillStyle=isHover?'rgba(239,68,68,0.28)':'rgba(56,189,248,0.16)';
      x.strokeStyle=isHover?'#ef4444':'#38bdf8';
    }
    x.lineWidth=isHover?2.5:1.5;
    for(const poly of (a.contours_norm||[])){
      if(poly.length<3)continue;
      x.beginPath();
      poly.forEach((pt,idx)=>{
        const px=rect.ox+pt[0]*rect.rw,py=rect.oy+pt[1]*rect.rh;
        if(idx===0)x.moveTo(px,py);else x.lineTo(px,py);
      });
      x.closePath();x.fill();x.stroke();
    }
    const b=a.box_norm;
    if(b&&b.length===4){
      const lx=rect.ox+b[0]*rect.rw,ly=rect.oy+b[1]*rect.rh;
      x.font='600 11px '+UI_FONT;
      const tag=isRemoved?`#${a.id} (removed)`:`#${a.id}`;const tw=x.measureText(tag).width+8;
      x.fillStyle=isHover?'#ef4444':(isRemoved?'#64748b':'#0284c7');x.fillRect(lx,Math.max(0,ly-16),tw,15);
      x.fillStyle='#fff';x.fillText(tag,lx+4,Math.max(11,ly-5));
    }
    x.restore();
  }
  if(MASK_EDIT.drag){
    const d=MASK_EDIT.drag;
    const x1=rect.ox+Math.min(d.x0,d.x1)*rect.rw,y1=rect.oy+Math.min(d.y0,d.y1)*rect.rh;
    const bw=Math.abs(d.x1-d.x0)*rect.rw,bh=Math.abs(d.y1-d.y0)*rect.rh;
    x.save();x.setLineDash([5,4]);x.strokeStyle='#f59e0b';x.lineWidth=2;x.strokeRect(x1,y1,bw,bh);x.restore();
  }
  if(MASK_EDIT.pendingPt){
    const px=rect.ox+MASK_EDIT.pendingPt.x*rect.rw,py=rect.oy+MASK_EDIT.pendingPt.y*rect.rh;
    x.save();x.strokeStyle='#f59e0b';x.lineWidth=2;x.beginPath();x.arc(px,py,10,0,Math.PI*2);x.stroke();x.restore();
  }
}
function drawMaskEditorFrame(){
  const rc=$('#maskRefCanvas'),empty=$('#maskRefEmpty');if(!rc)return;
  const {x,w,h}=fit(rc);
  if(w<30||h<30)return;
  const liveImg=$('#liveimg');
  const src=(MASK_EDIT.frozen&&MASK_EDIT.frozenCanvas)?MASK_EDIT.frozenCanvas:(isLiveMaskReady()&&liveImg&&liveImg.naturalWidth>0?liveImg:null);
  if(!src){
    x.clearRect(0,0,w,h);
    MASK_EDIT.refRect=null;
    if(empty)empty.hidden=false;
    return;
  }
  if(empty)empty.hidden=true;
  const sw=src.naturalWidth||src.width||w,sh=src.naturalHeight||src.height||h;
  const scale=Math.min(w/sw,h/sh);
  const rw=sw*scale,rh=sh*scale,ox=(w-rw)/2,oy=(h-rh)/2;
  const rect={ox,oy,rw,rh,cw:w,ch:h};
  MASK_EDIT.refRect=rect;
  x.fillStyle='#0f172a';x.fillRect(0,0,w,h);
  try{x.drawImage(src,ox,oy,rw,rh)}catch{}
  drawMaskOverlayOnRect(x,rect);
  if(MASK_EDIT.frozen){
    x.save();
    x.font='600 11px '+UI_FONT;
    const label='FROZEN';const tw=x.measureText(label).width+12;
    x.fillStyle='rgba(245,158,11,0.9)';x.fillRect(Math.max(0,ox+rw-tw-8),oy+8,tw,18);
    x.fillStyle='#0f172a';x.fillText(label,Math.max(6,ox+rw-tw-2),oy+20);
    x.restore();
  }
}
if($('#maskModeAdd'))$('#maskModeAdd').onclick=()=>setMaskEditMode('add');
if($('#maskModeDel'))$('#maskModeDel').onclick=()=>setMaskEditMode('del');
if($('#maskFreezeBtn'))$('#maskFreezeBtn').onclick=()=>{
  if(!isLiveMaskReady())return;
  if(MASK_EDIT.frozen){
    MASK_EDIT.frozen=false;MASK_EDIT.frozenCanvas=null;
  }else{
    const img=$('#liveimg');
    if(!img||!img.naturalWidth){logLine('No live frame available to freeze yet.',true);return}
    const c=document.createElement('canvas');c.width=img.naturalWidth;c.height=img.naturalHeight;
    c.getContext('2d').drawImage(img,0,0);
    MASK_EDIT.frozenCanvas=c;MASK_EDIT.frozen=true;
  }
  syncMaskEditorUI();
  drawMaskEditorFrame();
};
if($('#maskResegBtn'))$('#maskResegBtn').onclick=async()=>{
  if(!isLiveMaskReady()||MASK_EDIT.busy)return;
  MASK_EDIT.busy=true;logLine('Re-running auto-segmentation on current live frame…');
  try{const data=await(await API.f(`/api/jobs/${S.jobId}/masks/resegment`,{method:'POST'})).json();setMaskData(data);logLine(`Segmentation updated: ${data.count} exhibits.`)}
  catch(err){logLine('Re-segment failed: '+err.message,true)}finally{MASK_EDIT.busy=false}
};
if($('#maskClearBtn'))$('#maskClearBtn').onclick=async()=>{
  if(!isLiveMaskReady()||MASK_EDIT.busy)return;
  MASK_EDIT.busy=true;
  try{const data=await(await API.f(`/api/jobs/${S.jobId}/masks/clear`,{method:'POST'})).json();setMaskData(data);logLine('Cleared all exhibit masks.')}
  catch(err){logLine('Clear masks failed: '+err.message,true)}finally{MASK_EDIT.busy=false}
};
if($('#maskSavePresetBtn'))$('#maskSavePresetBtn').onclick=async()=>{
  if(!isLiveMaskReady()||MASK_EDIT.busy)return;
  MASK_EDIT.busy=true;
  try{
    const res=await(await API.f(`/api/jobs/${S.jobId}/masks/preset/save`,{method:'POST'})).json();
    logLine(`Saved camera mask preset (${res.count} exhibits).`);
    MASK_EDIT.presetExists=true;MASK_EDIT.presetCount=res.count||0;
    const btn=$('#maskLoadPresetBtn');if(btn)btn.textContent=`Load Preset (${MASK_EDIT.presetCount})`;
    syncMaskEditorUI();
  }catch(err){logLine('Save preset failed: '+err.message,true)}finally{MASK_EDIT.busy=false}
};
if($('#maskLoadPresetBtn'))$('#maskLoadPresetBtn').onclick=async()=>{
  if(!isLiveMaskReady()||MASK_EDIT.busy)return;
  MASK_EDIT.busy=true;
  try{const data=await(await API.f(`/api/jobs/${S.jobId}/masks/preset/load`,{method:'POST'})).json();setMaskData(data);logLine(`Loaded camera preset (${data.count} exhibits).`)}
  catch(err){logLine('Load preset failed: '+err.message,true)}finally{MASK_EDIT.busy=false}
};
if($('#maskChipList')){
  const cl=$('#maskChipList');
  cl.addEventListener('mouseover',ev=>{
    const chip=ev.target.closest('[data-mask-id]');
    MASK_EDIT.hoverId=chip?Number(chip.dataset.maskId):null;
  });
  cl.addEventListener('mouseleave',()=>{MASK_EDIT.hoverId=null});
  cl.addEventListener('click',ev=>{
    const btn=ev.target.closest('[data-del-mask]');
    if(btn)deleteLiveMask(Number(btn.dataset.delMask));
  });
}
(function wireLiveMaskPointer(){
  const sc=$('#maskRefCanvas');if(!sc)return;
  const toNorm=(ev)=>{
    const r=sc.getBoundingClientRect();
    const imgRect=MASK_EDIT.refRect||{ox:0,oy:0,rw:r.width||1,rh:r.height||1};
    const cx=ev.clientX-r.left,cy=ev.clientY-r.top;
    const nx=(cx-imgRect.ox)/(imgRect.rw||1),ny=(cy-imgRect.oy)/(imgRect.rh||1);
    return{nx:clamp(nx,0,1),ny:clamp(ny,0,1),inImg:nx>=0&&nx<=1&&ny>=0&&ny<=1,cx,cy};
  };
  sc.addEventListener('contextmenu',ev=>{if(isLiveMaskReady())ev.preventDefault()});
  sc.addEventListener('pointerdown',async ev=>{
    if(!isLiveMaskReady()||MASK_EDIT.busy)return;
    const p=toNorm(ev);if(!p.inImg)return;
    if(ev.button===2||MASK_EDIT.mode==='del'){
      const hit=hitTestMask(p.nx,p.ny);
      if(hit!=null)await deleteLiveMask(hit);
      return;
    }
    if(ev.button===0){
      MASK_EDIT.drag={x0:p.nx,y0:p.ny,x1:p.nx,y1:p.ny,cx0:p.cx,cy0:p.cy};
      try{sc.setPointerCapture(ev.pointerId)}catch{}
    }
  });
  sc.addEventListener('pointermove',ev=>{
    if(!isLiveMaskReady())return;
    const p=toNorm(ev);
    if(MASK_EDIT.drag){MASK_EDIT.drag.x1=p.nx;MASK_EDIT.drag.y1=p.ny;return}
    MASK_EDIT.hoverId=p.inImg?hitTestMask(p.nx,p.ny):null;
  });
  sc.addEventListener('pointerleave',()=>{if(!MASK_EDIT.drag)MASK_EDIT.hoverId=null});
  sc.addEventListener('pointerup',async ev=>{
    if(!MASK_EDIT.drag)return;
    const d=MASK_EDIT.drag;MASK_EDIT.drag=null;
    try{sc.releasePointerCapture(ev.pointerId)}catch{}
    if(!isLiveMaskReady()||MASK_EDIT.busy)return;
    const p=toNorm(ev);
    const distPx=Math.hypot(p.cx-d.cx0,p.cy-d.cy0);
    MASK_EDIT.busy=true;
    try{
      let body;
      if(distPx>=8){
        body={mode:'box',x1:Math.min(d.x0,p.nx),y1:Math.min(d.y0,p.ny),x2:Math.max(d.x0,p.nx),y2:Math.max(d.y0,p.ny)};
      }else{
        MASK_EDIT.pendingPt={x:d.x0,y:d.y0};
        body={mode:'point',x:d.x0,y:d.y0};
      }
      const data=await(await API.f(`/api/jobs/${S.jobId}/masks/add`,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)})).json();
      setMaskData(data);logLine(`Added SAM mask (${data.count} exhibits).`);
    }catch(err){logLine('Add mask failed: '+err.message,true)}
    finally{MASK_EDIT.pendingPt=null;MASK_EDIT.busy=false}
  });
})();
syncMaskEditorUI();

/* ---------- Analysis History & Replay ---------- */
async function loadJobs(){
  const box=$('#jobsList');
  if(!box)return;
  if(!API.ok){
    box.innerHTML='<p class="note">Backend not connected. Open Settings to connect to a server and view analysis history.</p>';
    return;
  }
  if(API.authRequired&&!API.authenticated){
    box.innerHTML='<p class="note">Backend server requires authentication. Open Settings to enter the Backend Access Key (API Key).</p>';
    return;
  }
  try{
    let url='/api/jobs?limit=50';
    if(JOBS_FILTER==='done')url+='&status=done';
    else if(JOBS_FILTER==='active')url+='&status=active';
    else if(JOBS_FILTER==='error')url+='&status=error,cancelled';
    const r=await(await API.f(url)).json();
    const items=r.items||[];
    if(!items.length){
      box.innerHTML='<p class="note empty">No analysis jobs yet.</p>';
      return;
    }
    box.innerHTML=`
      <table class="jobs-table">
        <thead>
          <tr>
            <th>Name / Source</th>
            <th>Type</th>
            <th>Status</th>
            <th>Alerts</th>
            <th>Time</th>
            <th>Actions</th>
          </tr>
        </thead>
        <tbody>
          ${items.map(j=>{
            const isSite=j.job_type==='site';
            const typeLabel=isSite?'Multi-cam':'Single cam';
            let stCls='done',stText='Completed';
            if(j.status==='running'){stCls='running';stText='Running'}
            else if(j.status==='queued'){stCls='queued';stText=`Queued #${j.queue_position||1}`}
            else if(j.status==='syncing'){stCls='syncing';stText='Syncing'}
            else if(j.status==='error'){stCls='error';stText='Error'}
            else if(j.status==='cancelled'){stCls='cancelled';stText='Stopped'}
            const tStr=j.created_at?new Date(j.created_at*1000).toLocaleString('en-US'):'—';
            const canReplay=j.status==='done';
            const canDelete=j.status!=='running'&&j.status!=='syncing';
            const jobName=j.name||j.job_id;
            return `
              <tr data-job-id="${esc(j.job_id)}">
                <td class="job-name-cell"><b title="${esc(jobName)}">${esc(jobName)}</b></td>
                <td data-label="Type">${typeLabel}</td>
                <td data-label="Status"><span class="job-pill ${stCls}">${stText}</span></td>
                <td data-label="Alerts">${j.n_alerts!=null?j.n_alerts:'—'}</td>
                <td data-label="Time"><small>${tStr}</small></td>
                <td class="job-acts-cell">
                  <div class="jobs-acts">
                    <button type="button" class="btn sm" data-job-act="replay" data-job-id="${esc(j.job_id)}" ${canReplay?'':'disabled'}>Replay</button>
                    <button type="button" class="btn sm" data-job-act="delete" data-job-id="${esc(j.job_id)}" ${canDelete?'':'disabled'}>Delete</button>
                  </div>
                </td>
              </tr>
            `;
          }).join('')}
        </tbody>
      </table>
    `;
  }catch(err){
    box.innerHTML=`<p class="note err">Could not load history: ${esc(err.message)}</p>`;
  }
}

async function replayJob(jobId){
  if(S.running){
    alert('An analysis task is currently running. Please wait or click Stop before replaying.');
    return;
  }
  logLine(`Loading analysis data for job ${jobId}…`);
  try{
    const job=await API.job(jobId);
    if(job.status!=='done'){
      alert(`Job ${jobId} is not finished yet (${job.status})`);
      return;
    }
    S.jobId=jobId;
    if(job.job_type==='site')await replaySiteJob(job);
    else await replaySingleJob(job);
    window.scrollTo({top:0,behavior:'smooth'});
  }catch(err){
    logLine(`Replay load error: ${err.message}`);
    alert(`Cannot replay job: ${err.message}`);
  }
}

async function replaySingleJob(job){
  const id=job.job_id;
  const res=await API.result(id);
  let savedAlerts=[];
  try{
    const alRes=await(await API.f(`/api/alerts?job_id=${id}&limit=500`)).json();
    savedAlerts=alRes.items||[];
  }catch{}
  const alertMap=new Map();
  savedAlerts.forEach(a=>{if(a.event_id!=null)alertMap.set(String(a.event_id),a)});

  const imgs={},clips={};
  await Promise.all((res.events||[]).filter(e=>e.task||alertMap.has(String(e.event_id))).map(async e=>{
    const a=alertMap.get(String(e.event_id));
    if(a&&a.img_url)imgs[e.event_id]=await API.mediaUrl(a.img_url);
    else if(e.task)imgs[e.event_id]=await API.blob(id,`files/${job.key||(res.video&&res.video.key)}/vlm_inputs/${e.task}/sheet.jpg`);
    if(a&&a.clip_url)clips[e.event_id]=a.clip_url;
    else if(e.task||e.event_id!=null)clips[e.event_id]=`/api/jobs/${id}/alerts/${encodeURIComponent(e.task||e.event_id)}/clip`;
  }));

  const videoURL=await API.mediaUrl(`/api/jobs/${id}/video`);
  S.progress=100;
  resetMap();CAMRES=[];CAMIDX=-1;renderCamTabs();
  const dataObj=fromResult(res,e=>imgs[e.event_id],e=>clips[e.event_id]||null);
  dataObj.isRealtime=!!job.realtime;
  await Promise.all((dataObj.events||[]).map(async e=>{
    const a=alertMap.get(String(e.id));
    if(a&&a.review)e.review=a.review;
    if(a&&a.img_url&&!imgs[e.id])e.img=await API.mediaUrl(a.img_url);
    if(a&&a.clip_url)e.clipUrl=a.clip_url;
  }));

  loadData(dataObj,videoURL,{liveVideo:false,name:job.name||('Replay: '+id)});
  await pollMap(id,()=>true,true);
  setStatus(`Completed (Replay: ${job.name||id})`);
  logLine(`Loaded replay results for job ${job.name||id}.`);
}

async function replaySiteJob(job){
  const id=job.job_id;
  const res=await(await API.f(`/api/site-jobs/${id}/result`)).json();
  await setSiteData(res,id);
  const dur=(res.frames&&res.frames.length)?(res.frames.length/(res.fps||1)):60;

  let savedAlerts=[];
  try{
    const alRes=await(await API.f(`/api/alerts?job_id=${id}&limit=500`)).json();
    savedAlerts=alRes.items||[];
  }catch{}

  CAMRES=[];CAMIDX=-1;renderCamTabs();
  const cams=res.cameras||[];
  for(const cm of cams){
    const camId=cm.id||cm;
    const evs=await Promise.all((SITEDATA.events||[]).filter(e=>e.cams&&e.cams.includes(camId)).map(async e=>{
      const a=savedAlerts.find(x=>String(x.event_id)===String(e.id));
      return{
        id:e.id,track:e.person_id!=null?e.person_id:'?',art:e.artifact!=null?e.artifact:'?',
        start:e.t0,end:e.t1,behavior:e.behavior,decision:'ANOMALY',conf:e.conf,
        reason:e.evidence||'Engine detected anomalous behavior.',review:a?a.review:null,
        img:a&&a.img_url?await API.mediaUrl(a.img_url):null,
        clipUrl:`/api/site-jobs/${id}/cams/${encodeURIComponent(camId)}/alerts/${encodeURIComponent(e.id)}/clip`
      };
    }));
    let data={real:true,raw:null,meta:{duration:dur,camera_id:cm.label||`Camera ${camId}`,width:1920,height:1080,nw:960},arts:[],tracks:[],events:evs};
    try{
      const camRes=await(await API.f(`/api/site-jobs/${id}/result/${camId}`)).json(),imgs={};
      await Promise.all((camRes.events||[]).filter(e=>e.task).map(async e=>{imgs[e.event_id]=await API.mediaUrl(`/api/site-jobs/${id}/files/${camId}/vlm_inputs/${e.task}/sheet.jpg`)}));
      data=fromResult(camRes,e=>imgs[e.event_id],e=>`/api/site-jobs/${id}/cams/${encodeURIComponent(camId)}/alerts/${encodeURIComponent(e.task||e.event_id)}/clip`);
      data.events.forEach(ev=>{
        const a=savedAlerts.find(x=>String(x.event_id)===String(ev.id)&&(!x.cam||x.cam===camId));
        if(a&&a.review)ev.review=a.review;
      });
    }catch{}
    const camVideoURL=await API.mediaUrl(`/api/site-jobs/${id}/video/${camId}`);
    CAMRES.push({name:`Camera ${camId}`,label:cm.label||camId,cam:camId,data,videoURL:camVideoURL,map:MAP});
  }
  S.progress=100;
  if(CAMRES.length)showCam(0);
  setStatus(`Completed (${CAMRES.length} cameras) · Replay: ${job.name||id}`);
  logLine(`Restored multi-camera stitched site replay (${CAMRES.length} cameras).`);
}

/* ---------- UI controls ---------- */
function setView(v){['dash','set'].forEach(k=>$('#v-'+k).hidden=k!==v);$$('#tabs .tab').forEach(b=>b.classList.toggle('on',b.dataset.view===v));const vt=$('#viewTitle');if(vt)vt.textContent=v==='set'?'System Settings':'Gallery Monitoring';window.scrollTo(0,0);if(v==='dash'){_panelsAt=0;requestAnimationFrame(()=>{paint();if(typeof redrawAnalyticsCharts==='function')redrawAnalyticsCharts()})}else if(v==='set'){syncMaskEditorUI();if(isLiveMaskReady())refreshLiveMasks().catch(()=>{});requestAnimationFrame(drawMaskEditorFrame)}}
$('#tabs').onclick=e=>{const b=e.target.closest('[data-view]');if(b)setView(b.dataset.view)};
$('#beChip').onclick=()=>setView('set');
$('#refreshBtn').onclick=()=>API.ping(true);
$('#play').onclick=()=>{if(S.t>=D-.05)seek(0);setPlaying(!S.playing)};
$('#speed').onchange=e=>{S.speed=+e.target.value;vid.playbackRate=S.speed};
$('#layers').onclick=e=>{const b=e.target.closest('[data-l]');if(!b)return;S.layers[b.dataset.l]=!S.layers[b.dataset.l];b.classList.toggle('on')};
$('#tl').onclick=e=>{if(e.target.dataset.seek)return seek(+e.target.dataset.seek);const r=$('#tl').getBoundingClientRect();seek((e.clientX-r.left)/r.width*D)};
$('#tl').onkeydown=e=>{
  if(!S.loaded&&!S.videoURL)return;
  if(e.key==='ArrowLeft'){e.preventDefault();seek(S.t-5)}
  else if(e.key==='ArrowRight'){e.preventDefault();seek(S.t+5)}
  else if(e.key==='Home'){e.preventDefault();seek(0)}
  else if(e.key==='End'){e.preventDefault();seek(D)}
};

$('#filters').onclick=e=>{const b=e.target.closest('[data-f]');if(!b)return;S.filter=b.dataset.f;$$('#filters .tg').forEach(x=>x.classList.toggle('on',x===b));renderAlerts()};

const _mvm=$('#mapViewModes');
if(_mvm)_mvm.onclick=e=>{const b=e.target.closest('[data-mode]');if(!b)return;S.mapViewMode=b.dataset.mode==='trails'?'trails':'combined';$$('#mapViewModes .tg').forEach(x=>x.classList.toggle('on',x===b));const m=drawMapPanel(S.t);if($('#mapCount'))$('#mapCount').textContent=(m?MAP.shown:0)+' '+(MAP.unit||'people')};
const _jf=$('#jobsFilters');
if(_jf)_jf.onclick=e=>{const b=e.target.closest('[data-jf]');if(!b)return;JOBS_FILTER=b.dataset.jf;$$('#jobsFilters .tg').forEach(x=>x.classList.toggle('on',x===b));loadJobs()};
const _jrb=$('#jobsRefreshBtn');
if(_jrb)_jrb.onclick=()=>loadJobs();
const _jl=$('#jobsList');
if(_jl)_jl.onclick=async e=>{
  const b=e.target.closest('[data-job-act]');if(!b)return;
  const act=b.dataset.jobAct,jid=b.dataset.jobId;
  if(act==='replay')replayJob(jid);
  else if(act==='delete'){
    if(!confirm('Are you sure you want to delete this analysis job?'))return;
    try{await API.f(`/api/jobs/${jid}`,{method:'DELETE'});loadJobs()}catch(err){alert('Failed to delete job: '+err.message)}
  }
};

function closeAlertClipModal(){
  const modal=$('#clipModal');if(!modal||modal.hidden)return;
  const v=$('#clipModalVideo');
  if(v){v.pause();v.onerror=null;v.onloadeddata=null;const u=v.src;v.removeAttribute('src');if(u&&u.startsWith('blob:'))URL.revokeObjectURL(u);v.load()}
  modal.hidden=true;
}
async function openAlertClipModal(ev){
  const modal=$('#clipModal');if(!modal||!ev)return;
  const v=$('#clipModalVideo'),msg=$('#clipModalMsg'),badge=$('#clipModalBadge'),title=$('#clipModalTitle'),meta=$('#clipModalMeta'),reason=$('#clipModalReason');
  badge.textContent=ev.provisional?'Touching':evLabel(ev);
  badge.style.background=ev.provisional?'#C98A00':evColor(ev);
  title.textContent=`Visitor #${ev.track} → ${artFull(ev.art)}`;
  meta.textContent=`${fmt(eventStart(ev))}–${fmt(ev.end)}${ev.conf==null?'':' · '+((ev.conf*100)|0)+'%'}`;
  if(reason){
    const r=(ev.reason||'').trim();
    reason.textContent=r;reason.hidden=!r;
  }
  msg.hidden=false;msg.textContent='Loading alert clip…';
  v.hidden=true;v.onerror=null;v.onloadeddata=null;const oldU=v.src;v.removeAttribute('src');
  if(oldU&&oldU.startsWith('blob:'))URL.revokeObjectURL(oldU);
  modal.hidden=false;

  if(ev.provisional&&!ev.clipUrl&&!ev.task){
    msg.textContent='Clip is being recorded — wait a moment for analysis to finish.';
    return;
  }

  const ref=ev.task||(ev.seq!=null?ev.seq:ev.id);
  const isSite=(typeof SITEDATA!=='undefined'&&SITEDATA);
  const activeCam=(isSite&&typeof CAMRES!=='undefined'&&CAMRES[CAMIDX])?CAMRES[CAMIDX].cam:null;
  const defaultClipPath=(S.jobId&&ref!=null)
    ?(activeCam?`/api/site-jobs/${S.jobId}/cams/${encodeURIComponent(activeCam)}/alerts/${encodeURIComponent(ref)}/clip`:`/api/jobs/${S.jobId}/alerts/${encodeURIComponent(ref)}/clip`)
    :null;
  const rawPath=ev.clipUrl||defaultClipPath;
  if(!rawPath){
    msg.textContent='No video clip was exported for this alert.';
    return;
  }
  let clipSrc=rawPath;
  try{clipSrc=await API.mediaUrl(rawPath)}catch{}
  if(modal.hidden)return;

  let retried=false,blobTried=false;
  v.onloadeddata=()=>{if(!modal.hidden){msg.hidden=true;v.hidden=false;v.play().catch(()=>{})}};
  v.onerror=async()=>{
    if(modal.hidden)return;
    if(!blobTried){
      blobTried=true;
      try{
        const r=await API.f(rawPath);
        if(modal.hidden)return;
        const b=await r.blob();
        if(modal.hidden)return;
        const bu=URL.createObjectURL(b);
        v.src=bu;
        return;
      }catch(err){
        if(modal.hidden)return;
        const detail=(err&&err.message)||'';
        if(!retried){
          retried=true;
          msg.hidden=false;msg.textContent='Preparing alert clip…';v.hidden=true;
          await sleep(900);
          if(modal.hidden)return;
          try{
            const r2=await API.f(rawPath);
            if(modal.hidden)return;
            const b2=await r2.blob();
            if(modal.hidden)return;
            v.src=URL.createObjectURL(b2);
            return;
          }catch(err2){
            if(modal.hidden)return;
            v.hidden=true;msg.hidden=false;
            msg.textContent=((err2&&err2.message)||detail||'Alert video clip is unavailable or still encoding.');
            return;
          }
        }
        v.hidden=true;msg.hidden=false;
        msg.textContent=detail||'Alert video clip is unavailable or still encoding.';
        return;
      }
    }
    v.hidden=true;msg.hidden=false;
    msg.textContent='Alert video clip is unavailable or still encoding.';
  };
  v.src=clipSrc;
}
if($('#clipModalClose'))$('#clipModalClose').onclick=closeAlertClipModal;
if($('#clipModal'))$('#clipModal').onclick=e=>{if(e.target===$('#clipModal'))closeAlertClipModal()};
document.addEventListener('keydown',e=>{if(e.key==='Escape'&&$('#clipModal')&&!$('#clipModal').hidden)closeAlertClipModal()});

$('#alerts').onclick=async e=>{
  const rv=e.target.closest('[data-rv]');
  if(rv){
    const ev=DATA&&DATA.events?DATA.events.find(x=>x.id==rv.dataset.id):null;
    if(ev){
      const reviewVal=rv.dataset.rv;ev.review=reviewVal;renderAlerts();
      if(API.isReady()){
        const alertId=ev.alert_id||(S.jobId?`${S.jobId}:${ev.id}`:null);
        if(alertId){
          try{await API.f(`/api/alerts/${encodeURIComponent(alertId)}`,{method:'PATCH',headers:{'Content-Type':'application/json'},body:JSON.stringify({review:reviewVal})})}catch{}
        }
      }
    }
    return;
  }
  const sk=e.target.closest('[data-seek]')||(!e.target.closest('button,a')?e.target.closest('.al'):null);
  if(sk){
    const alEl=sk.closest('.al');
    const ev=alEl&&DATA&&DATA.events?DATA.events.find(x=>String(x.id)===String(alEl.dataset.id)):null;
    const hasBackendClip=!!(ev&&(ev.clipUrl||(API.isReady()&&S.jobId&&(ev.task||ev.seq!=null||ev.id!=null))));
    if(ev&&(hasBackendClip||S.mode==='rt'||LIVE||(DATA&&DATA.isRealtime)||!S.videoURL)){
      openAlertClipModal(ev);
      return;
    }
    const t0=ev?eventStart(ev):+sk.dataset.seek;
    if(Number.isFinite(t0))seek(t0);
    const stage=$('.stage-wrap')||$('#vid');
    if(stage&&typeof stage.scrollIntoView==='function')stage.scrollIntoView({behavior:'smooth',block:'center'});
    if(S.videoURL&&!S.playing)setPlaying(true);
    return;
  }
};

$('#csvBtn').onclick=()=>{
  const rows=[['id','start_s','end_s','visitor','artifact_id','camera','exhibit','behavior','decision','confidence','review','vlm_note']];
  const list=S.filter==='all'?DATA.events:DATA.events.filter(e=>e.decision===S.filter);
  list.forEach(e=>{const a=DATA.arts.find(a=>a.id===e.art);
    rows.push([e.id,e.start.toFixed(2),e.end.toFixed(2),e.track,e.art,camName(),a?a.name:e.art,e.behavior,e.decision,e.conf==null?'':e.conf,e.review||'',e.reason])});
  const csv='﻿'+rows.map(r=>r.map(v=>`"${String(v).replace(/"/g,'""')}"`).join(',')).join('\r\n');
  const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([csv],{type:'text/csv;charset=utf-8'}));a.download='exhibitflow_alerts.csv';a.click()};
document.addEventListener('keydown',e=>{if(e.code==='Space'&&!$('#v-dash').hidden&&!/SELECT|INPUT|BUTTON|TEXTAREA/.test(e.target.tagName)){e.preventDefault();$('#play').click()}});

/* ---------- Settings: kết nối, nhập kết quả ---------- */
function applyDirectUI(){
  $('#beDirect').checked=API.direct;
  $('#beUrl').disabled=API.direct;
  $('#beOff').disabled=API.direct;
  $('#beUrl').value=API.direct?'':(API.base||(()=>{try{return localStorage.getItem('ef_api')||''}catch{return ''}})());
  const beKeyInput=$('#beKey');
  if(beKeyInput)beKeyInput.value=API.key||'';
  const beRemInput=$('#beRememberKey');
  if(beRemInput)beRemInput.checked=API.rememberKey;
}
$('#beDirect').onchange=async()=>{
  API.direct=$('#beDirect').checked;
  try{localStorage.setItem('ef_direct',API.direct?'1':'0')}catch{}
  API.base=API.direct?'':(()=>{try{return localStorage.getItem('ef_api')||''}catch{return ''}})();
  API._pingSeq++;
  API._sessionEpoch++;
  API.ok=false;
  API._gpuOnline=false;
  API._gpuUrl='';
  API._sitesNeedRetry=false;
  disconnectGlobalSSE();
  applyDirectUI();
  await API.ping(true);
};
applyDirectUI();
$('#beBtn').onclick=async()=>{
  if(!API.direct){
    API.base=$('#beUrl').value.trim().replace(/\/+$/,'');
    try{localStorage.setItem('ef_api',API.base)}catch{}
  }
  const keyInput=$('#beKey');
  const remInput=$('#beRememberKey');
  API.key=(keyInput?keyInput.value:'').trim();
  API.rememberKey=remInput?remInput.checked:false;
  try{
    localStorage.setItem('ef_be_remember_key',API.rememberKey?'1':'0');
    if(API.rememberKey){
      localStorage.setItem('ef_be_key',API.key);
      sessionStorage.removeItem('ef_be_key');
    }else{
      sessionStorage.setItem('ef_be_key',API.key);
      localStorage.removeItem('ef_be_key');
    }
  }catch{}
  API._pingSeq++;
  API._sessionEpoch++;
  API.ok=false;
  API._gpuOnline=false;
  API._gpuUrl='';
  API._sitesNeedRetry=false;
  API.streamTicket='';
  API.streamTicketExpiresAt=0;
  sseErrorCount=0;
  sseFallbackPolling=false;
  disconnectGlobalSSE();
  await API.ping(true);
};
$('#beOff').onclick=async()=>{
  API.base='';
  API.key='';
  API._pingSeq++;
  API._sessionEpoch++;
  API.ok=false;
  API._gpuOnline=false;
  API._gpuUrl='';
  API._sitesNeedRetry=false;
  API.streamTicket='';
  API.streamTicketExpiresAt=0;
  sseErrorCount=0;
  sseFallbackPolling=false;
  $('#beUrl').value='';
  if($('#beKey'))$('#beKey').value='';
  try{
    localStorage.removeItem('ef_api');
    localStorage.removeItem('ef_be_key');
    sessionStorage.removeItem('ef_be_key');
  }catch{}
  disconnectGlobalSSE();
  await API.ping(true);
};
const _cbb=$('#connBannerBtn');
if(_cbb)_cbb.onclick=()=>setView('set');
function bindNum(sl,num,onSet,dec){if(!sl||!num)return;const clamp=v=>Math.min(+sl.max,Math.max(+sl.min,v));
  sl.addEventListener('input',()=>{num.value=(+sl.value).toFixed(dec);onSet(+sl.value)});
  const commit=()=>{const v=parseFloat(String(num.value).replace(',','.'));if(!isFinite(v)){num.value=(+sl.value).toFixed(dec);return}
    const c=clamp(Math.round(v*100)/100);sl.value=c;num.value=c.toFixed(dec);onSet(c)};
  num.addEventListener('change',commit);num.addEventListener('keydown',e=>{if(e.key==='Enter'){commit();num.blur()}})}
bindNum($('#conf'),$('#confN'),()=>{},2);
function showDetConf(o){const el=$('#detConf');if(!el||o==null)return;const eff=typeof o==='object'?o.det_conf_effective:o,def=typeof o==='object'?o.det_conf_default:null;
  if(eff==null)return;el.value=eff;if($('#detN'))$('#detN').value=(+eff).toFixed(2);if($('#detV'))$('#detV').textContent=(def!=null&&Math.abs(eff-def)<1e-9)?'(default)':''}
async function postDetConf(v){const r=await(await API.f('/api/config',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({det_conf:v})})).json();showDetConf(r);return r}
let detTimer=0;
bindNum($('#detConf'),$('#detN'),v=>{if($('#detV'))$('#detV').textContent='';clearTimeout(detTimer);
  detTimer=setTimeout(async()=>{try{await postDetConf(v);logLine('Person detection threshold = '+v.toFixed(2))}catch(err){logLine('Failed to set threshold: '+err.message,true)}},400)},2);
if($('#detReset'))$('#detReset').onclick=async()=>{try{await postDetConf(null);logLine('Person detection threshold reset to engine default.')}catch(err){logLine('Failed to reset threshold: '+err.message,true)}};

/* vlm_sync: on = pause video stream waiting for VLM reply per clip (accurate timing but slower); default off */
function renderVlmSyncBtn(on){S.vlmSync=!!on;const b=$('#vlmSyncBtn');if(!b)return;b.setAttribute('aria-pressed',String(S.vlmSync));b.classList.toggle('pri',S.vlmSync);b.textContent=S.vlmSync?'On':'Off'}
function showVlmSync(o){if(o&&typeof o==='object'&&typeof o.vlm_sync==='boolean')renderVlmSyncBtn(o.vlm_sync)}
async function postVlmSync(v){const r=await(await API.f('/api/config',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({vlm_sync:!!v})})).json();showVlmSync(r);return r}
if($('#vlmSyncBtn'))$('#vlmSyncBtn').onclick=async()=>{const prev=!!S.vlmSync,next=!prev;renderVlmSyncBtn(next);
  if(!API.ok)return;
  try{await postVlmSync(next);logLine('Sync wait for VLM (vlm_sync): '+(S.vlmSync?'On':'Off'))}catch(err){renderVlmSyncBtn(prev);logLine('Failed to set vlm_sync: '+err.message,true)}};
renderVlmSyncBtn(false);

/* liveStream: on = stream annotated frames (with bbox, ID, alerts) live to screen while processing */
function renderLiveModeBtn(on){S.liveStream=!!on;const b=$('#liveModeBtn');if(!b)return;b.setAttribute('aria-pressed',String(S.liveStream));b.classList.toggle('pri',S.liveStream);b.textContent=S.liveStream?'On':'Off'}
if($('#liveModeBtn'))$('#liveModeBtn').onclick=()=>{const next=!S.liveStream;renderLiveModeBtn(next);try{localStorage.setItem('ef_live_stream',next?'1':'0')}catch{}logLine('Live stream while processing (Live): '+(next?'On':'Off'))};
renderLiveModeBtn((()=>{try{return localStorage.getItem('ef_live_stream')==='1'}catch{return false}})());

/* Realtime Settings: rtGpu (Off = raw RTSP connection check without GPU), rtVlm (Off = tracking or tracking_seg depending on GPU CLI mode) */
function renderRealtimeSettingsUI(){
  const gb=$('#rtGpuBtn'),vb=$('#rtVlmBtn'),tag=$('#rtModeTag');
  if(gb){gb.setAttribute('aria-pressed',String(!!S.rtGpu));gb.classList.toggle('pri',!!S.rtGpu);gb.textContent=S.rtGpu?'On':'Off'}
  if(vb){
    vb.setAttribute('aria-pressed',String(!!S.rtVlm));
    vb.classList.toggle('pri',!!S.rtVlm);
    vb.textContent=S.rtVlm?'On':'Off';
    vb.disabled=!S.rtGpu;
  }
  if(tag){
    const cli=API._gpuCliMode||'full';
    if(!S.rtGpu)tag.textContent='Record only (GPU Off)';
    else if(S.rtVlm)tag.textContent='full (Tracking + Seg + VLM)';
    else tag.textContent=cli==='tracking'?'tracking (CLI: tracking)':`tracking_seg (CLI: ${cli})`;
  }
}
if($('#rtGpuBtn'))$('#rtGpuBtn').onclick=()=>{
  S.rtGpu=!S.rtGpu;
  try{localStorage.setItem('ef_rt_gpu',S.rtGpu?'1':'0')}catch{}
  renderRealtimeSettingsUI();
  applySourceUI();
  logLine('Realtime GPU processing: '+(S.rtGpu?'On':'Off (record only)'));
};
async function postVlmEnabled(v){return(await API.f('/api/config',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({vlm_enabled:!!v})})).json()}
if($('#rtVlmBtn'))$('#rtVlmBtn').onclick=async()=>{
  const next=!S.rtVlm;
  S.rtVlm=next;
  try{localStorage.setItem('ef_rt_vlm',S.rtVlm?'1':'0')}catch{}
  renderRealtimeSettingsUI();
  const modeLabel=S.rtVlm?'On (full)':'Off ('+(API._gpuCliMode==='tracking'?'tracking':'tracking_seg')+')';
  if(API.isReady()&&S.running){
    try{
      const r=await postVlmEnabled(next);
      logLine('Realtime VLM analysis: '+modeLabel+(r&&r.applied_now===false?' (will apply on next start)':' (applied to running stream)'));
    }catch(err){
      logLine('Realtime VLM analysis: '+modeLabel+' (failed to update running stream: '+err.message+')',true);
    }
  }else{
    logLine('Realtime VLM analysis: '+modeLabel);
  }
};
renderRealtimeSettingsUI();

const _gsb=$('#gpuSaveBtn');
if(_gsb)_gsb.onclick=async()=>{
  if(!API.ok){alert('Please connect to the Backend before configuring the GPU Worker.');return}
  if(API.authRequired&&!API.authenticated){alert('Please authenticate the Backend (enter API Key) before configuring the GPU Worker.');return}
  _gsb.disabled=true;_gsb.textContent='Saving…';
  const epoch=API._sessionEpoch;
  const url=$('#gpuUrl').value.trim(),token=$('#gpuToken').value.trim(),payload={url};
  if(token)payload.token=token;
  try{
    const res=await(await API.f('/api/config/gpu',{method:'PUT',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)})).json();
    if(epoch!==API._sessionEpoch||!API.isReady())return;
    $('#gpuUrl').dataset.syncedUrl=res.url||'';
    $('#gpuToken').value='';
    if(res.has_token)$('#gpuToken').placeholder='saved (enter new value to change)';
    await updateChipAndGpuUI(res.gpu,true);
    logLine(res.gpu&&res.gpu.online?'GPU Worker connected successfully.':'Configuration saved, but GPU Worker is currently offline.');
  }catch(err){alert('Failed to save GPU config: '+err.message)}
  finally{_gsb.disabled=false;_gsb.textContent='Save & Test'}
};

/* ---------- Camera (Realtime) ---------- */
let CAMS=(()=>{try{const v=JSON.parse(localStorage.getItem('ef_cams')||'null');if(Array.isArray(v)&&v.length)return v}catch{}return[{name:'CAM 1 · Main Hall',url:''},{name:'CAM 2 · Ceramics Room',url:''}]})();
const saveCams=()=>{try{localStorage.setItem('ef_cams',JSON.stringify(CAMS))}catch{}};
const camMode=()=>S.mode==='rt';          // Realtime = camera
function camChoice(){const v=$('#camSel').value;if(v==='__url')return{name:'Camera (URL)',url:$('#camUrl').value.trim()};return CAMS[+v.slice(1)]||{name:'Camera',url:''}}
function renderCams(){
  const cur=$('#camSel').value;
  $('#camSel').innerHTML=CAMS.map((c,i)=>`<option value="c${i}">${esc(c.name)}</option>`).join('')+'<option value="__url">Enter another URL…</option>';
  if([...$('#camSel').options].some(o=>o.value===cur))$('#camSel').value=cur;
  $('#camList').innerHTML=CAMS.map((c,i)=>`<div class="camrow"><b>${esc(c.name)}</b><small class="${c.url?'has-url':''}">${esc(c.url||'no URL set')}</small><button type="button" class="btn sm" data-del="${i}">Delete</button></div>`).join('')||'<p class="note">No cameras added.</p>';
  applySourceUI()}
function applySourceUI(){
  const rt=S.mode==='rt',cam=camMode();
  $('#srcFile').hidden=cam;$('#srcCam').hidden=!cam;$('#camUrl').hidden=!(cam&&$('#camSel').value==='__url');
  $('#runBtn').textContent=rt?(S.rtGpu?'Start':'Record'):'Analyze';
  $('#vtitle').textContent=cam?`Live camera: ${camChoice().name}${S.rtGpu?'':' (Record · GPU Off)'}`:'Analysis';
  if(typeof renderCalBox==='function')renderCalBox()}
$('#camSel').onchange=applySourceUI;
$('#camAdd').onclick=()=>{const name=$('#camName').value.trim(),url=$('#camAddUrl').value.trim();if(!name)return;CAMS.push({name,url});saveCams();$('#camName').value='';$('#camAddUrl').value='';renderCams()};
$('#camList').onclick=e=>{const b=e.target.closest('[data-del]');if(!b)return;CAMS.splice(+b.dataset.del,1);S.cal.rt={};saveCams();renderCams()};

/* ---------- Startup ---------- */
resetData();renderSystem();setStatus('Idle');renderCams();setMode(S.mode);loadJobs();
logLine('Ready.'+(CFG.demo?' Demo mode: sample data will be used when no backend is connected.':''));
setInterval(()=>{$('#clock').textContent=new Date().toLocaleString('en-US')},1000);$('#clock').textContent=new Date().toLocaleString('en-US');
setInterval(pollSystem,3000);
setInterval(async()=>{
  await API.ping();
  if(sseFallbackPolling&&API.isReady()&&typeof loadJobs==='function'){
    loadJobs();
  }
},5000);
API.ping();requestAnimationFrame(tick);

/* ---------- Navigation drawer ---------- */
(()=>{const app=$('.app'),btn=$('#menuBtn'),scrim=$('#scrim');
  const set=o=>{app.classList.toggle('open',o);scrim.hidden=!o;btn.setAttribute('aria-expanded',o);btn.setAttribute('aria-label',o?'Close menu':'Open menu');
    if(o){const t=$('#tabs .tab.on')||$('#tabs .tab');t&&t.focus()}else if(document.activeElement&&document.activeElement.closest('.side'))btn.focus()};
  btn.onclick=()=>set(!app.classList.contains('open'));
  scrim.onclick=()=>set(false);
  document.addEventListener('keydown',e=>{if(e.key==='Escape'&&app.classList.contains('open'))set(false)});
  $('#tabs').addEventListener('click',e=>{if(e.target.closest('[data-view]'))set(false)});
})();
