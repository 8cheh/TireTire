"use strict";
// Keep raw measurements local. Recompute only after a deliberate form submission.
let fitRequest=0, fitResult, usingSimulation=false;
function resetFit(){
  fitRequest++;
  fitResult=null;
  $("fitResult").hidden=true;
  $("fitMessage").textContent="";
  $("identify").disabled=false;
  if(usingSimulation){
    $("fitRows").value=$("fitForce").value=$("fitTravel").value="";
    usingSimulation=false;
  }
}
function readTail(text){
  const lines=text.trim().replace(/^\uFEFF/,"").split(/\r?\n/).filter(s=>s.trim());
  const split=s=>s.trim().split(/[,，\t]/).map(x=>x.trim());
  if(!lines.length)throw Error("请先粘贴降力段记录。");
  let a=0,b=1,stage=-1;
  const first=split(lines[0]);
  if(first.includes("travel_mm") && first.includes("force_N")){
    a=first.indexOf("travel_mm");
    b=first.indexOf("force_N");
    stage=first.indexOf("stage");
    lines.shift();
  }
  const travel=[],force=[];
  for(const [i,line] of lines.entries()){
    const cols=split(line);
    if(stage>=0 && cols[stage]!=="withdrawal")continue;
    if(!cols[a] || !cols[b] || !Number.isFinite(+cols[a]) || !Number.isFinite(+cols[b])){
      throw Error("第 "+(i+1)+" 行缺少数值。请检查表头和分隔符。");
    }
    travel.push(+cols[a]);
    force.push(+cols[b]);
  }
  if(travel.length<3)throw Error("有效尾段少于 3 点。请检查是否启用有限抽出以及是否有正摩擦力。");
  return {travel,force};
}
function fitPlot(){
  if(!fitResult || fitResult.method!=="tail" || !$("identifyPanel").open || $("lab").hidden)return;
  const pts=fitResult.rows;
  const xmin=Math.min(...pts.map(p=>Math.min(p.travel,p.predicted)));
  graph($("fitPlot"),{
    series:[{xy:pts.map(p=>[p.predicted,p.force]).sort((a,b)=>a[0]-b[0])}],
    markers:pts.map(r=>({xy:[r.travel,r.force],fit:r.fit})),
    xmin,xlabel:"横梁位移 (mm)",ylabel:"尾段拉力 (N)"});
}
function renderFit(){
  const d=fitResult, tail=d.method==="tail";
  $("fitResult").hidden=false;
  $("fitPlot").hidden=$("fitExport").hidden=!tail;
  $("applyFit").hidden=tail || !d.reference;
  const sim=usingSimulation?"模拟值自检，仅验证求解与反演的一致性。":"";
  if(tail){
    $("fitValues").innerHTML=metric("残余剪应力 μp",fmt(d.residual,4),"MPa")+
      metric("外推零力行程",fmt(d.exit_travel,3),"mm")+
      metric("标定位移均方根误差",nlabel(d.rms_mm),"mm");
    $("fitNotes").textContent=sim+"空心点用于标定，实线为恒定摩擦模型。"+
      (d.holdout_mae===null?"本次没有留出记录。":"橙色留出点的位移平均绝对误差为 "+nlabel(d.holdout_mae)+" mm。")+
      "若残差随行程持续变化，请检查接触压力、磨损与夹具滑动。";
    fitPlot();
  }else{
    $("fitValues").innerHTML=metric("当前橡胶剪切模量",fmt(d.rubber_g,4),"MPa")+
      metric("当前等效断裂能",fmt(d.energy,4),"N/mm")+
      metric("支承端位移",fmt(d.support_mm,4),"mm");
    $("fitNotes").textContent=sim+"峰值力和行程均已用于反演。请用独立试样复核。"+
      (d.reference?"填入时会换算成 25 °C 干燥参考值。":"参考值超出页面输入范围，仅显示工作状态的估计。");
  }
}
$("fitForm").oninput=e=>{
  if(e.target.id!=="method")usingSimulation=false;
  resetFit();
};
$("method").onchange=()=>{
  const peak=$("method").value==="peak";
  $("fitPeak").hidden=!peak;
  $("fitTail").hidden=peak;
};
$("useComputed").onclick=()=>{
  resetFit();
  if(result?.inputs.radial_coupling){
    $("fitMessage").textContent="恒压反演需要先关闭径向耦合并重新计算。";
    return;
  }
  if(!result)return;
  if($("method").value==="peak"){
    if(!result.properties.jump || result.properties.limit_reached ||
        Math.abs(result.points[peakIndex].u-result.properties.onset)>1e-8){
      $("fitMessage").textContent="当前峰值不在等功转变点。可用「低断裂能」预设自检。";
      return;
    }
    $("fitForce").value=result.points[peakIndex].f;
    $("fitTravel").value=result.points[peakIndex].travel;
  }else{
    const pts=result.points.filter(q=>q.stage==="withdrawal" && q.f>0);
    if(pts.length<3){
      $("fitMessage").textContent="请先选择「有限抽出」预设，或提供有正摩擦的抽离记录。";
      return;
    }
    $("fitRows").value=pts.map(p=>p.travel+","+p.f).join("\n");
  }
  usingSimulation=true;
  $("fitMessage").textContent="已填入模拟值，仅用于自检。";
};
$("fitForm").onsubmit=async e=>{
  e.preventDefault();
  const id=++fitRequest;
  $("identify").disabled=true;
  $("fitResult").hidden=true;
  try{
    if(!result)throw Error("请先计算试样。");
    const method=$("method").value;
    const values=method==="peak"?{force:$("fitForce").valueAsNumber,travel:$("fitTravel").valueAsNumber}:readTail($("fitRows").value);
    const response=await fetch("/api/identify",{method:"POST",headers:{"Content-Type":"application/json"},
      body:JSON.stringify({inputs:result.inputs,method,...values})});
    const data=await response.json();
    if(id!==fitRequest)return;
    if(!response.ok)throw Error(data.error);
    fitResult=data;
    $("fitMessage").textContent="";
    renderFit();
  }catch(error){
    if(id===fitRequest)$("fitMessage").textContent=error.message;
  }finally{
    if(id===fitRequest)$("identify").disabled=false;
  }
};
$("applyFit").onclick=()=>{
  if(!fitResult?.reference)return;
  const active={...result.inputs,...fitResult.reference};
  for(const k of Object.keys(defaults))input.elements.namedItem(k).value=active[k];
  input.elements.namedItem("finite").checked=active.finite;
  $("radialCoupling").value=String(active.radial_coupling);
  $("preset").value="custom";
  run();
};
$("fitExport").onclick=()=>csv("TireTire-tail-fit",[
  ["travel_mm","force_N","predicted_travel_mm","error_mm","fit","residual_MPa"],
  ...fitResult.rows.map(r=>[r.travel,r.force,r.predicted,r.predicted-r.travel,+r.fit,fitResult.residual])]);
new ResizeObserver(fitPlot).observe($("identifyPanel"));
