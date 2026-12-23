"use strict";
const $ = id => document.getElementById(id);
const fmt = value => Number(value).toLocaleString("tr-TR");
const pct = value => "%" + (value * 100).toLocaleString("tr-TR", {minimumFractionDigits:2, maximumFractionDigits:2});
const decimal = value => Number(value).toFixed(4);
let state = null, pollTimer = null, requesting = false;
const actionIds = ["loadBtn","trainBtn","testBtn","refreshTrain","refreshTest","predictBtn","downloadReport"];
const phaseNames = {idle:"Hazır",loading:"Veri yükleniyor",training:"Eğitiliyor",testing:"Test ediliyor"};

async function api(url, method = "GET", body) {
  const response = await fetch(url, {method, ...(body ? {headers:{"Content-Type":"application/json"},body:JSON.stringify(body)} : {})});
  if (!response.ok) {
    let detail = "İşlem başarısız: HTTP " + response.status;
    try { const data = await response.json(); if (typeof data.detail === "string") detail = data.detail; } catch {}
    throw new Error(detail);
  }
  return response.json();
}

function make(tag, cls, text) {
  const el = document.createElement(tag);
  if (cls) el.className = cls;
  if (text !== undefined) el.textContent = text;
  return el;
}

function empty(container, message) {
  container.replaceChildren(make("div","empty",message));
}

function drawDigit(canvas, pixels) {
  const ctx = canvas.getContext("2d");
  const image = ctx.createImageData(28,28);
  for (let i=0;i<784;i++) {
    const v = pixels[i];
    image.data[i*4] = v; image.data[i*4+1] = v; image.data[i*4+2] = v; image.data[i*4+3]=255;
  }
  ctx.putImageData(image,0,0);
}

function renderSamples(container, samples, predictions=false) {
  if (!samples.length) { empty(container, predictions ? "Test sonuçları burada görüntülenecek." : "MNIST'i yükleyerek örnek görüntüleri incele."); return; }
  container.replaceChildren();
  for (const sample of samples) {
    const div = make("div","sample");
    const c = document.createElement("canvas");
    c.width=28; c.height=28; c.setAttribute("role","img"); c.setAttribute("aria-label","Gerçek etiket: "+sample.label);
    drawDigit(c,sample.pixels); div.append(c);
    if (predictions) {
      div.append(make("b","",sample.label+" → "+sample.prediction),
        make("small","","Gerçek → Tahmin"),
        make("span","tag "+(sample.label===sample.prediction?"green":"red"),sample.label===sample.prediction?"✓ Doğru":"✕ Yanlış"),
        make("small","",pct(sample.confidence)+" güven"));
    } else {
      div.append(make("b","",sample.label),make("small","","Etiket"));
    }
    div.title="MNIST indeks: "+sample.index;
    container.append(div);
  }
}

function row(values, target) {
  const tr = document.createElement("tr");
  for (const value of values) tr.append(make("td","",String(value)));
  target.append(tr);
}

function renderCharts(history) {
  chart($("accuracyChart"),history,"accuracy","#59e6b6");
  chart($("lossChart"),history,"loss","#79a7ff");
}
function chart(canvas, history, type, color) {
  const rect = canvas.getBoundingClientRect();
  const width = Math.max(260,rect.width), height = Math.max(190,rect.height);
  const dpr = window.devicePixelRatio || 1;
  canvas.width=Math.round(width*dpr); canvas.height=Math.round(height*dpr);
  const ctx=canvas.getContext("2d"); ctx.scale(dpr,dpr);
  const left=52,right=18,top=18,bottom=36,gw=width-left-right,gh=height-top-bottom;
  const acc=type==="accuracy";
  let lo=acc?Math.min(0.9,Math.floor(Math.min(1,...history.map(x=>x.accuracy))*10)/10):0;
  let hi=acc?1:Math.max(.1,Math.ceil(Math.max(0,...history.map(x=>x.loss))*10)/10);
  if (hi<=lo) lo=0;
  const yp=v=>top+gh*(hi-v)/(hi-lo), xp=e=>left+(e-1)*gw/4;
  ctx.font="11px system-ui,sans-serif";ctx.textBaseline="middle";
  for(let i=0;i<=4;i++){
    const value=lo+(hi-lo)*i/4,y=yp(value);
    ctx.strokeStyle="#2a394d";ctx.lineWidth=1;ctx.beginPath();ctx.moveTo(left,y);ctx.lineTo(width-right,y);ctx.stroke();
    ctx.fillStyle="#9aaabe";ctx.textAlign="right";ctx.fillText(acc?(value*100).toFixed(1)+"%":value.toFixed(3),left-7,y);
  }
  ctx.textAlign="center";
  for(let e=1;e<=5;e++){ctx.fillStyle="#9aaabe";ctx.fillText(""+e,xp(e),height-bottom+13);}
  ctx.fillText("Epoch",left+gw/2,height-6);
  if(!history.length){ctx.fillStyle="#b2bed0";ctx.font="13px system-ui";ctx.fillText("Eğitim bekleniyor",left+gw/2,top+gh/2);return;}
  const points=history.map(h=>[xp(h.epoch),yp(h[type])]);
  const gradient=ctx.createLinearGradient(0,top,0,height-bottom);
  gradient.addColorStop(0,color+"3c");gradient.addColorStop(1,color+"00");
  ctx.beginPath();ctx.moveTo(points[0][0],height-bottom);for(const [x,y] of points)ctx.lineTo(x,y);ctx.lineTo(points.at(-1)[0],height-bottom);ctx.closePath();ctx.fillStyle=gradient;ctx.fill();
  ctx.beginPath();points.forEach(([x,y],i)=>i?ctx.lineTo(x,y):ctx.moveTo(x,y));ctx.lineWidth=2.6;ctx.strokeStyle=color;ctx.stroke();
  for(const [x,y] of points){ctx.beginPath();ctx.arc(x,y,4,0,Math.PI*2);ctx.fillStyle=color;ctx.fill();ctx.lineWidth=1.4;ctx.strokeStyle="#151e2b";ctx.stroke();}
}
function renderMatrix(matrix) {
  const container=$("matrix");
  if (!matrix) { empty(container,"Test tamamlandığında karışıklık matrisi gösterilecek.");return; }
  const grid=make("div","confusion");
  grid.setAttribute("role","table");grid.setAttribute("aria-label","Gerçek sınıf ve tahmin sınıfı karışıklık matrisi");
  grid.append(make("div","matrix-cell label","↓ / →"));
  for(let i=0;i<10;i++)grid.append(make("div","matrix-cell label",i));
  const max=Math.max(...matrix.flat());
  for(let i=0;i<10;i++){
    grid.append(make("div","matrix-cell label",i));
    for(let j=0;j<10;j++){
      let c=make("div","matrix-cell",matrix[i][j]);
      let intensity=matrix[i][j]/max;
      c.style.background=i===j?"rgba(43, 176, 137, "+(.07+intensity*.67)+")":"rgba(240, 116, 131, "+(.035+Math.min(.77,matrix[i][j]/20*.6))+")";
      c.title="Gerçek "+i+", tahmin "+j+": "+matrix[i][j];
      grid.append(c);
    }
  }
  container.replaceChildren(grid);
}

function updateButtons() {
  if(!state){actionIds.forEach(id=>$(id).disabled=true);return;}
  const busy = state.phase!=="idle" || requesting;
  $("loadBtn").disabled=busy||state.dataset_loaded;
  $("loadBtn").textContent=state.dataset_loaded?"✓ MNIST yüklendi":"MNIST'i yükle ↓";
  $("trainBtn").disabled=busy||!state.dataset_loaded;
  $("testBtn").disabled=busy||!state.dataset_loaded||!state.model_ready;
  $("refreshTrain").disabled=busy||!state.dataset_loaded;
  $("refreshTest").disabled=busy||!state.dataset_loaded||!state.model_ready;
  $("predictBtn").disabled=busy||!state.model_ready;
  $("downloadReport").disabled=!state.test||busy;
}
function render(s) {
  state=s;
  $("statusLabel").textContent=phaseNames[s.phase]||s.phase;
  $("statusDot").className="dot"+(s.phase!=="idle"?" busy":"");
  $("processMessage").textContent=s.message;
  $("progressFill").style.width=Math.round(s.progress*100)+"%";
  $("processPct").textContent=s.progress ? Math.round(s.progress*100)+"%" : "—";
  $("errorMessage").hidden=!s.error; $("errorMessage").textContent=s.error;
  $("testAcc").textContent=s.test?pct(s.test.accuracy):"—";
  $("testLoss").textContent=s.test?decimal(s.test.loss):"—";
  $("testCorrect").textContent=s.test?fmt(s.test.correct)+" / "+fmt(s.test.total)+" doğru tahmin":"Test henüz yapılmadı";
  $("paramBadge").textContent=fmt(s.params)+" parametre";$("totalParams").textContent=fmt(s.params);
  $("layerTable").replaceChildren();
  s.layers.forEach(layer=>row([layer.name,layer.input+" → "+layer.output,layer.activation,fmt(layer.params)],$("layerTable")));
  renderSamples($("datasetSamples"),s.dataset_samples);
  renderSamples($("testSamples"),s.predictions,true);
  if(s.predictions.length>0){
    const first=s.predictions[0];drawDigit($("heroDigit"),first.pixels);$("heroPred").textContent=first.prediction;
  } else if(s.dataset_samples.length>0) {
    drawDigit($("heroDigit"),s.dataset_samples[0].pixels);$("heroPred").textContent="?";
  }
  const last=s.history.at(-1); $("lastAccuracy").textContent=last?pct(last.accuracy):"—"; $("lastLoss").textContent=last?decimal(last.loss):"—";
  $("historyTable").replaceChildren();
  if(s.history.length) s.history.forEach(rowData=>row([rowData.epoch+" / 5",pct(rowData.accuracy),decimal(rowData.loss)],$("historyTable")));
  else {const tr=make("tr"),td=make("td","muted","Henüz eğitim yapılmadı.");td.colSpan=3;tr.append(td);$("historyTable").append(tr);}
  renderCharts(s.history);
  renderMatrix(s.test?.confusion);
  updateButtons();
}
function schedule() {
  clearTimeout(pollTimer);
  if(state?.phase!=="idle") pollTimer=setTimeout(refresh,750);
}
async function refresh() {
  try {render(await api("/api/state"));schedule();}
  catch(error) {
    $("statusLabel").textContent="Bağlantı yok";$("statusDot").className="dot offline";$("processMessage").textContent="Yerel sunucuya bağlanılamadı.";
    $("errorMessage").hidden=false;$("errorMessage").textContent=error.message;state=null;updateButtons();
    clearTimeout(pollTimer);pollTimer=setTimeout(refresh,2500);
  }
}
async function action(url) {
  requesting=true;updateButtons();
  try {render(await api(url,"POST"));schedule();}
  catch(error){$("errorMessage").hidden=false;$("errorMessage").textContent=error.message;}
  finally{requesting=false;updateButtons();}
}
$("loadBtn").onclick=()=>action("/api/dataset/load");
$("trainBtn").onclick=()=>action("/api/train");
$("testBtn").onclick=()=>action("/api/test");
$("refreshTrain").onclick=()=>action("/api/samples/train");
$("refreshTest").onclick=()=>action("/api/samples/test");
$("downloadReport").onclick=()=>{window.location.href="/api/report";};

// Rakam çizme: işaretçiyi tuvale göre ölçekle; MNIST biçimine (20×20 içinde 28×28) dönüştür.
const dc=$("drawCanvas"), dctx=dc.getContext("2d",{willReadFrequently:true});
let drawing=false;
function clearDrawing(){
  dctx.fillStyle="#000";dctx.fillRect(0,0,280,280);
  $("drawPrediction").textContent="—";$("drawConfidence").textContent="Çizim bekleniyor";$("drawError").textContent="";
  renderProbabilities(Array(10).fill(0),-1);
}
function coords(e){let r=dc.getBoundingClientRect();return [(e.clientX-r.left)*280/r.width,(e.clientY-r.top)*280/r.height];}
dc.addEventListener("pointerdown",e=>{
  e.preventDefault();dc.setPointerCapture(e.pointerId);drawing=true;
  const [x,y]=coords(e);dctx.strokeStyle="#fff";dctx.fillStyle="#fff";dctx.lineWidth=20;dctx.lineJoin="round";dctx.lineCap="round";
  dctx.beginPath();dctx.arc(x,y,10,0,2*Math.PI);dctx.fill();dctx.beginPath();dctx.moveTo(x,y);
});
dc.addEventListener("pointermove",e=>{if(!drawing)return;e.preventDefault();dctx.lineTo(...coords(e));dctx.stroke();});
for(const event of ["pointerup","pointercancel","lostpointercapture"])dc.addEventListener(event,()=>{drawing=false;});
$("clearBtn").onclick=clearDrawing;
function preprocess() {
  const data=dctx.getImageData(0,0,280,280).data;
  let x0=280,y0=280,x1=-1,y1=-1;
  for(let y=0;y<280;y++)for(let x=0;x<280;x++)if(data[(y*280+x)*4]>30){x0=Math.min(x0,x);x1=Math.max(x1,x);y0=Math.min(y0,y);y1=Math.max(y1,y);}
  if(x1<0)throw new Error("Lütfen önce bir rakam çizin.");
  const temp=document.createElement("canvas");temp.width=temp.height=28;const tctx=temp.getContext("2d",{willReadFrequently:true});
  tctx.fillStyle="black";tctx.fillRect(0,0,28,28);
  const w=x1-x0+1,h=y1-y0+1,scale=20/Math.max(w,h);
  tctx.drawImage(dc,x0,y0,w,h,(28-w*scale)/2,(28-h*scale)/2,w*scale,h*scale);
  const raw=tctx.getImageData(0,0,28,28).data;let mass=0,mx=0,my=0;
  for(let y=0;y<28;y++)for(let x=0;x<28;x++){let v=raw[(y*28+x)*4];mass+=v;mx+=x*v;my+=y*v;}
  if(mass>0){
    const copy=document.createElement("canvas");copy.width=copy.height=28;copy.getContext("2d").drawImage(temp,0,0);
    tctx.fillStyle="black";tctx.fillRect(0,0,28,28);tctx.drawImage(copy,Math.round(13.5-mx/mass),Math.round(13.5-my/mass));
  }
  const pixels=tctx.getImageData(0,0,28,28).data;
  return Array.from({length:784},(_,i)=>pixels[i*4]/255);
}
function renderProbabilities(probabilities,best){
  const list=$("probabilities");list.replaceChildren();
  probabilities.forEach((prob,i)=>{
    const row=make("div","prob-row"),track=make("div","prob-track"),bar=make("div",i===best?"best":"");
    bar.style.width=(prob*100)+"%";track.append(bar);
    row.append(make("span","",i),track,make("span","",pct(prob)));list.append(row);
  });
}
$("predictBtn").onclick=async()=>{
  $("drawError").textContent="";
  requesting=true;updateButtons();
  try{const result=await api("/api/predict","POST",{pixels:preprocess()});$("drawPrediction").textContent=result.prediction;$("drawConfidence").textContent=pct(result.confidence)+" güven";renderProbabilities(result.probabilities,result.prediction);}
  catch(error){$("drawError").textContent=error.message;}
  finally{requesting=false;updateButtons();}
};
document.querySelectorAll(".nav-item").forEach(link=>link.addEventListener("click",()=>{document.querySelectorAll(".nav-item").forEach(a=>a.classList.toggle("active",a===link));}));
let resizeTimer;
window.addEventListener("resize",()=>{clearTimeout(resizeTimer);resizeTimer=setTimeout(()=>{if(state)renderCharts(state.history);},100);});
clearDrawing();updateButtons();refresh();
