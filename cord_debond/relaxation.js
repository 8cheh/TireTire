"use strict";
// Shares the chart, CSV and tab controls with the axial pull-out lab.
const holdForm=$("holdInputs");
const yangURL="https://etheses.bham.ac.uk/id/eprint/3072/1/Yang11PhD.pdf#page=108";
let holdResult, holdRequest=0, holdModel, holdPick;

function showRelaxationStudy(d){
  $("modelLegend").textContent="三支路拟合";
  $("singleLegend").hidden=false;
  $("singleLegend").textContent="10% 应变实测";
  $("study").textContent="胎面胶 · 归一化应力松弛";
  $("scores").innerHTML=d.spectra.map((s,i)=>
    metric((i+1)+" 支路 · 留出误差",fmt(100*s.mae,3),"百分点")).join("");
  graph($("benchmarkPlot"),{series:[
      {xy:d.rows.map(r=>[r.x,r.other]),color:"#8395ac",dashed:true},
      {xy:d.rows.map(r=>[r.x,r.prediction])}],
    markers:d.rows.map(r=>({xy:[r.x,r.actual],fit:r.fit})),
    ymin:.72,xlabel:"保持时间 (s)",ylabel:"归一化应力"});
  $("table").innerHTML=`<table class="prony"><thead><tr><th>支路</th><th>时间常数 (s)</th><th>20% 留出</th><th>跨至 10%</th></tr></thead><tbody>`+
    d.spectra.map((s,i)=>`<tr><td>${i+1}</td><td>${s.times.join(" / ")}</td><td>${fmt(100*s.mae,3)}</td><td>${fmt(100*s.other_mae,3)}</td></tr>`).join("")+
    '</tbody></table><p>表中均为平均绝对误差，单位为百分点。橙色标记和空心标记来自 20% 应变曲线。</p>';
  $("source").innerHTML=`<p><a href="${yangURL}">Yang (2011) · 图 3.11 ↗</a>　从 20% 应变曲线近似读取 27 点。奇数序号的 14 点用于拟合，其余 13 点用于比较。10% 应变曲线的 27 点全部用于跨应变检查。</p>
    <p>用正系数广义 Maxwell 模型，在 1 至 1024 s 的倍增网格上选择时间常数。四支路在同一曲线的误差最小，三支路与它相差不到一个读图像素。换到 10% 应变时，两支路的误差略小。此处检验胶料的松弛形状，未验证抽出力。</p>`;
  $("sampleExport").disabled=false;
}

function holdOptions(){
  const form=new FormData(holdForm);
  const options={inputs:result.inputs,spectrum:form.get("spectrum")};
  for(const name of ["ramp","hold","travel"])options[name]=Number(form.get(name));
  if(options.spectrum==="custom"){
    for(const name of ["fractions","times"]){
      options[name]=String(form.get(name)).trim().split(/[,，\s]+/).map(Number);
    }
  }
  return options;
}

function displayHold(){
  if(!holdResult || $("holdLab").hidden)return;
  const d=holdResult, a=d.points[d.ramp_end], b=d.points.at(-1);
  const pts=d.points.slice(d.ramp_end);
  const point=pts[+$("holdSlider").value];
  const time=q=>q.time_s-a.time_s;
  const rowsFor=key=>pts.map(q=>[time(q),q[key]]);
  const elapsed=time(point);
  $("holdMetrics").innerHTML=metric("开始保持",fmt(a.force_N,3),"N")+
    metric("保持结束",fmt(b.force_N,3),"N")+
    metric("保持期间降幅",fmt(100*(1-b.force_N/a.force_N)),"%")+
    metric("总黏性耗散",nlabel(b.dissipated_mJ),"mJ");
  $("holdStage").textContent="横梁固定 "+nlabel(a.travel_mm)+" mm";
  $("holdCursor").textContent="已保持 "+nlabel(elapsed)+" s　·　"+fmt(point.force_N,4)+" N";
  $("holdEnergy").textContent="储能 "+nlabel(point.stored_mJ)+" mJ";
  holdPick=graph($("holdPlot"),{series:[
      {xy:rowsFor("elastic_N"),color:"#8395ac",dashed:true},{xy:rowsFor("force_N")}],
    cursor:[elapsed,point.force_N],ymin:Math.max(0,b.force_N-.15*(a.elastic_N-b.force_N)-.01*a.elastic_N),
    xlabel:"保持时间 (s)",ylabel:"拉力 (N)"});
  $("holdDetails").innerHTML=metric("试验端位移",fmt(point.end_mm,5),"mm")+
    metric("机架、外露段与支承端",fmt(point.frame_mm+point.free_mm+point.support_mm,5),"mm")+
    metric("最大橡胶剪应变",fmt(point.max_rubber_shear_strain*100),"%");
  const ramp=d.points.slice(0,d.ramp_end+1);
  graph($("rampPlot"),{series:[
      {xy:ramp.map(q=>[q.time_s,q.elastic_N]),color:"#8395ac",dashed:true},
      {xy:ramp.map(q=>[q.time_s,q.force_N])}],
    xlabel:"加载时间 (s)",ylabel:"拉力 (N)"});
  $("spectrumTable").innerHTML=`<table><thead><tr><th>支路</th><th>瞬时模量份额</th><th>时间常数 (s)</th></tr></thead><tbody>`+
    d.fractions.map((g,i)=>`<tr><td>${i+1}</td><td>${fmt(100*g,3)}%</td><td>${d.times[i]}</td></tr>`).join("")+"</tbody></table>";
  $("spectralSource").innerHTML=d.spectrum==="custom"?"采用本次输入的松弛谱。":
    d.spectrum.startsWith("yang")?`<a href="${yangURL}">Yang (2011) · 图 3.11 ↗</a>　由 20% 应变的胎面胶读图点拟合。`:
    '<a href="https://doi.org/10.1177/0954407018795278">Nyaaba 等 · 表 1 ↗</a>　取原文拉伸松弛谱的归一化份额，在此近似用于剪切。';
  $("holdCheck").textContent=`初始表观刚度 ${fmt(d.instantaneous)} N/mm，长期刚度 ${fmt(d.relaxed)} N/mm。每端 ${d.nodes} 节点，端点刚度相对误差 ${d.mesh_error.toExponential(1)}，最大力不平衡 ${d.balance.toExponential(1)} N。`;
}

async function runHold(){
  if(!result)return;
  const id=++holdRequest, current=result, options=holdOptions();
  $("holdMessage").textContent="正在计算…";
  $("holdRun").disabled=$("holdExport").disabled=true;
  try{
    const r=await fetch("/api/relaxation",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(options)});
    const data=await r.json();
    if(id!==holdRequest || result!==current)return;
    if(!r.ok)throw Error(data.error);
    holdResult=data;
    holdModel=current;
    $("holdResults").hidden=false;
    $("holdSlider").value=100;
    $("holdExport").disabled=false;
    displayHold();
    $("holdMessage").textContent="";
  }catch(e){
    if(id===holdRequest){
      $("holdMessage").textContent=e.message;
      $("holdResults").hidden=true;
      holdResult=null;
    }
  }finally{
    if(id===holdRequest)$("holdRun").disabled=false;
  }
}

function openHold(){
  if(!result){
    $("holdSample").textContent="请先在抽出试验中计算有效试样。";
    return;
  }
  const s=result.inputs;
  $("holdSample").textContent=`沿用已计算试样 · 埋长 ${s.length} mm · 外露 ${s.free_length} mm · 支承端 ${s.support_length} mm · ${s.temperature_c} °C`;
  if(holdModel!==result || !holdResult){
    $("holdResults").hidden=true;
    runHold();
  }else displayHold();
}

holdForm.onsubmit=e=>{e.preventDefault();runHold()};
holdForm.oninput=()=>{
  holdRequest++;
  $("holdRun").disabled=false;
  $("holdExport").disabled=true;
  $("holdMessage").textContent="参数已更改，请重新计算。";
  $("customSpectrum").hidden=$("spectrum").value!=="custom";
};
$("spectrum").onchange=()=>{if($("spectrum").value!=="custom")runHold()};
$("editSample").onclick=()=>setTab("lab");
$("viewSpectra").onclick=()=>{$("dataset").value="relaxation";setTab("data")};
$("holdSlider").oninput=displayHold;
$("holdPlot").onclick=e=>{
  if(!holdResult)return;
  const box=$("holdPlot").getBoundingClientRect();
  const pts=holdResult.points.slice(holdResult.ramp_end);
  const distances=pts.map(p=>holdPick(e.clientX-box.left,e.clientY-box.top,
    {travel:p.time_s-pts[0].time_s,f:p.force_N}));
  $("holdSlider").value=distances.indexOf(Math.min(...distances));
  displayHold();
};
$("holdExport").onclick=()=>{
  const d=holdResult, params=holdModel.inputs;
  const columns=Object.keys(d.points[0]);
  const extra=d.fractions.flatMap((_,i)=>["g"+(i+1),"tau"+(i+1)+"_s"]);
  csv("TireTire-relaxation",[
    [...columns,"spectrum",...extra,...Object.keys(params)],
    ...d.points.map(p=>[...columns.map(k=>p[k]),d.spectrum,
      ...d.fractions.flatMap((g,i)=>[g,d.times[i]]),...Object.values(params)])]);
};
new ResizeObserver(displayHold).observe($("holdLab"));
