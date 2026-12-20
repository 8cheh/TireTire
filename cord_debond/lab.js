"use strict";
const $ = id => document.getElementById(id);
const fmt = (v, n=2) => Number(v).toFixed(n);
const teal = "#007a74", rust = "#c95626", steel = "#334f67", gold = "#d99229";
const groups = [
  ["几何结构", ["radius","帘线半径 · mm",.3], ["length","埋入长度 · mm",80],
    ["layer","黏合胶厚度 · mm",.1], ["outer_radius","夹持外半径 · mm",1], ["fill","有效金属面积比",.8]],
  ["试验机与外露段", ["free_length","外露长度 · mm",0], ["frame_compliance","机架柔度 · mm/kN",0],
    ["free_ea","外露段 EA · N（0 跟随）",0]],
  ["环境条件", ["temperature_c","温度 · °C",25], ["pressure_mpa","法向压力 · MPa",0],
    ["relative_humidity","相对湿度 · 0–1",0]],
  ["材料与界面", ["layer_g","胶层剪切模量 · MPa",4], ["rubber_g","橡胶剪切模量 · MPa",2],
    ["strength","内聚强度 · MPa",6.5], ["energy","断裂能 · N/mm",4], ["mu","摩擦系数",.3],
    ["stiffness","界面刚度 · MPa/mm",8000], ["steel_e","钢材模量 · MPa",200000]]
];
const defaults = Object.fromEntries(groups.flatMap(([, ...list]) => list.map(([k,,v])=>[k,v])));
const presets = {demo:{}, fixture:{free_length:50,frame_compliance:.1}, bare:{layer:0}, press:{pressure_mpa:8}, brittle:{energy:0.5}};
const small = matchMedia("(max-width:720px)");
$("parameters").innerHTML = groups.map(([name, ...items], i) =>
  `<details ${!small.matches && i<2 ? "open":""}><summary>${name}</summary>` +
  items.map(([key, title, value]) =>
    `<label>${title}<input name="${key}" type="number" step="any" required value="${value}"></label>`
  ).join("")+"</details>").join("");
let result, reference, benchmarks, peakIndex, selection, request = 0, pick;
const input = $("inputs");
const rows = items => items.map(([k,v])=>`<div class="between"><span>${k}</span><b>${v}</b></div>`).join("");
const metric = (title,v,unit) => `<div><span>${title}</span><b>${v} <small>${unit}</small></b></div>`;
const nlabel = v => String(Number(v.toPrecision(3)));
const peakOf = pts => pts.reduce((idx,p,i)=>p.f>pts[idx].f ? i : idx, 0);

function graph(node, {series, xlabel, ylabel, markers=[], bands=[], cursor, xmin=0}) {
  const w = Math.max(244,node.clientWidth), h=node.clientHeight;
  const left=52, right=w-15, top=26, bottom=h-35;
  const points=series.flatMap(s=>s.xy).concat(markers.map(m=>m.xy));
  const xmax=Math.max(...points.map(p=>p[0]),1e-9);
  const maxY=Math.max(...points.map(p=>p[1]));
  const ymax=maxY<1e-10 ? 1 : maxY*1.09;
  const X=x=>left+(right-left)*(x-xmin)/(xmax-xmin);
  const Y=y=>bottom-(bottom-top)*y/ymax;
  const label=(x,y,s,anchor="start")=>`<text x="${x}" y="${y}" text-anchor="${anchor}" fill="#536b7c" font-size="11">${s}</text>`;
  const line=(x1,y1,x2,y2,color="#dfe7eb",dash="")=>
    `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="${color}" stroke-dasharray="${dash||'none'}"/>`;
  let svg=label(left,13,ylabel)+label((left+right)/2,h-2,xlabel,"middle");
  for (const [a,b,color] of bands) {
    svg+=`<rect x="${X(a)}" y="${top}" width="${Math.max(0,X(b)-X(a))}" height="${bottom-top}" fill="${color}" />`;
  }
  const count=w<390 ? 3 : 5;
  for(let i=0;i<=4;i++){
    const y=ymax*i/4;
    svg+=line(left,Y(y),right,Y(y))+label(left-7,Y(y)+4,nlabel(y),"end");
  }
  for(let i=0;i<=count;i++){
    const x=xmin+(xmax-xmin)*i/count;
    svg+=label(X(x),bottom+16,nlabel(x),i===count?"end":"middle");
  }
  for (const {xy,color=teal,dashed=false} of series){
    const d=xy.map(([x,y],i)=>
      `${!i || (Math.abs(xy[i-1][0]-x)<1e-12 && Math.abs(xy[i-1][1]-y)>1e-8)?"M":"L"}${X(x)},${Y(y)}`).join(" ");
    svg+=`<path d="${d}" fill="none" stroke="${color}" stroke-width="${dashed?2:2.6}" stroke-linejoin="round" stroke-linecap="round" stroke-dasharray="${dashed?'5 5':'none'}"/>`;
  }
  if(cursor){
    const xy=series.at(-1).xy;
    const j=xy.findIndex(([x,y],i)=>i>0 && Math.abs(xy[i-1][0]-x)<1e-12 &&
      xy[i-1][1]-y>ymax*.03);
    if(j>0){
      const x=X(xy[j][0]), a=Y(xy[j-1][1]), b=Y(xy[j][1]);
      svg+=line(x,a,x,b,rust,"2 5");
      if(b-a>30)svg+=label(x-7,(a+b)/2+4,"突跳","end");
    }
  }
  for(const {xy:[x,y],fit} of markers){
    svg+=`<circle cx="${X(x)}" cy="${Y(y)}" r="4.5" fill="${fit?'white':rust}" stroke="${fit?teal:'white'}" stroke-width="2"/>`;
  }
  if(cursor){
    const x=X(cursor[0]), y=Y(cursor[1]);
    svg+=line(x,top,x,bottom,steel,"3 4")+`<circle cx="${x}" cy="${y}" r="8" fill="none" stroke="${steel}" stroke-width="1.6"/>`;
  }
  node.innerHTML=`<svg viewBox="0 0 ${w} ${h}" role="img" aria-label="${ylabel} 随 ${xlabel} 的变化">${svg}</svg>`;
  return (x,y,pt)=>Math.hypot(X(pt.travel)-x,Y(pt.f)-y);
}

function section(s){
  const r=66*s.radius/s.outer_radius, mid=66*(s.radius+s.layer)/s.outer_radius;
  const disk=(radius,fill)=>`<circle cx="79" cy="88" r="${radius}" fill="${fill}"/>`;
  const callout=(x,y,yy,text)=>`<path d="M${x} ${y} L152 ${yy} h12" fill="none" stroke="#859ba8"/>
    <text x="170" y="${yy+4}" fill="#334f67" font-size="12">${text}</text>`;
  let strands="";
  if(r>12)for(let i=0;i<6;i++){
    strands+=`<circle cx="${79+r*.60*Math.cos(i*Math.PI/3)}" cy="${88+r*.60*Math.sin(i*Math.PI/3)}" r="${.246*r}" fill="#8ca8b7"/>`;
  }
  $("section").innerHTML=`<svg viewBox="0 0 260 176" role="img" aria-label="帘线、黏合胶层与橡胶横截面示意">
    <defs><pattern id="hatch" width="7" height="7" patternUnits="userSpaceOnUse" patternTransform="rotate(35)"><line y2="7" stroke="#a9d8d0" stroke-width="2"/></pattern></defs>
    ${disk(69,'#2e897f')}${disk(66,'#d6efe9')}${disk(66,'url(#hatch)')}
    ${disk(mid,gold)}${disk(r,steel)}${strands}${disk(.25*r,'#c1d5df')}
    ${callout(79+(mid+66)*.35,88-(mid+66)*.35,27,'橡胶基体')}
    ${s.layer?callout(79+(mid+r)*.46,88-(mid+r)*.19,66,'黏合胶层'):''}
    ${callout(79+r,88,105,'内聚界面')}${callout(79,88,144,'钢帘线')}
  </svg>`;
}

function update(){
  if(!result || $("lab").hidden)return;
  const pts=result.points, p=pts[selection], peak=pts[peakIndex], L=result.inputs.length;
  const colors=[steel,gold,teal,"#7164ac","#b35835"];
  $("stage").textContent=p.stage==="elastic"?"弹性传力":p.stage==="sliding"?"整段脱粘":p.b<L?"脱粘扩展":"界面软化";
  $("cursor").textContent=`${fmt(p.travel,4)} mm　·　${fmt(p.f)} N`;
  $("step").textContent=`${selection+1} / ${pts.length}`;
  $("slider").value=selection;
  $("prev").disabled=selection===0;
  $("next").disabled=selection===pts.length-1;
  const line=d=>d.points.map(q=>[q.travel,q.f]);
  const series=reference?[{xy:line(reference),color:"#8395ac",dashed:true}]:[];
  series.push({xy:line(result)});
  $("refLabel").hidden=!reference;
  pick=graph($("forcePlot"),{series,xlabel:"横梁位移 (mm)",ylabel:"抽出力 (N)",
    markers:[{xy:[peak.travel,peak.f]}],cursor:[p.travel,p.f]});
  const parts=[["界面滑移",p.slip.at(-1)],["黏合胶剪切",p.layer.at(-1)],["橡胶剪切",p.rubber.at(-1)]];
  if(result.inputs.free_length)parts.push(["外露段伸长",p.free_mm]);
  if(result.inputs.frame_compliance)parts.push(["机架与夹具",p.frame_mm]);
  $("shares").innerHTML=parts.map(([,v],i)=>`<span style="background:${colors[i]};width:${p.travel?100*v/p.travel:0}%"></span>`).join("");
  $("split").innerHTML=parts.map(([title,v],i)=>`<div class="splitrow"><i style="background:${colors[i]}"></i>${title}<b>${fmt(v,5)}</b></div>`).join("");
  $("rigInfo").innerHTML=metric("当前抽出端位移",fmt(p.u,4),"mm")+
    metric("当前横梁位移",fmt(p.travel,4),"mm")+
    metric("突跳释放量 · 全路径",fmt(result.properties.release_mj,2),"mJ");
  $("zoneNames").innerHTML=[["完好",p.a],["软化",p.b-p.a],["滑移",L-p.b]]
    .map(([t,v])=>`<span>${t} ${fmt(v)} mm</span>`).join("");
  const field=$("field");
  graph($("fieldPlot"),{series:[{xy:p.z.map((z,i)=>[z,p[field.value][i]])}],
    bands:[[0,p.a,"#edf8f6"],[p.a,p.b,"#fff3dc"],[p.b,L,"#fcece5"]],
    ylabel:field.selectedOptions[0].textContent,xlabel:"轴向位置 (mm)"});
}

function display(){
  const p=result.properties, pts=result.points;
  peakIndex=peakOf(pts);
  const peak=pts[peakIndex];
  $("metrics").innerHTML=metric("路径峰值",fmt(peak.f,1),"N")+metric("峰值横梁位移",fmt(peak.travel,3),"mm")+
    metric("滑动尾力",fmt(pts.at(-1).f,1),"N")+metric("初始表观刚度",fmt(p.apparent_stiffness,1),"N/mm");
  $("properties").innerHTML=rows([
    ["试样初始刚度",fmt(p.initial_stiffness,2)+" N/mm"],["传递长度",fmt(p.transfer,2)+" mm"],
    ["外部总柔度",fmt(1000*p.external_c,4)+" mm/kN"],["外露段 EA",fmt(result.inputs.free_ea||p.EA,0)+" N"],
    ["局部路径",p.jump?"等功突跳":"连续软化"],["轴向刚度 EA",fmt(p.EA,0)+" N"],
    ["有效切向刚度",fmt(p.K,3)+" MPa/mm"],["起始端位移",fmt(p.onset,5)+" mm"],
    ["局部转变应力",fmt(p.effective,3)+" MPa"],["内聚强度",fmt(p.tau,3)+" MPa"],
    ["断裂能",fmt(p.G,3)+" N/mm"],["残余剪应力",fmt(p.residual,3)+" MPa"],
    ["胶层柔度",fmt(p.ca,5)+" mm/MPa"],["橡胶柔度",fmt(p.cm,5)+" mm/MPa"]]);
  $("balance").textContent="最大力平衡误差 "+result.balance.toExponential(1)+" N";
  $("slider").max=pts.length-1;
  $("pin").disabled=$("export").disabled=$("profileExport").disabled=false;
  section(result.inputs);
  select(peakIndex);
}
function select(i){
  if(!result)return;
  selection=Math.max(0,Math.min(result.points.length-1,i));
  update();
}
$("forcePlot").onclick=e=>{
  if(!result)return;
  const box=$("forcePlot").getBoundingClientRect();
  const dist=result.points.map(p=>pick(e.clientX-box.left,e.clientY-box.top,p));
  select(dist.indexOf(Math.min(...dist)));
};
$("slider").oninput=e=>select(+e.target.value);
$("prev").onclick=()=>select(selection-1);
$("next").onclick=()=>select(selection+1);
$("last").onclick=()=>select(result.points.length-1);
$("peak").onclick=()=>select(peakIndex);
$("onset").onclick=()=>select(result.points.findIndex(p=>p.u>=result.properties.onset));
$("pin").onclick=()=>{
  reference=reference?null:result;
  $("pin").textContent=reference?"清除对比":"固定对比曲线";
  update();
};
function csv(name, rows){
  const blob=new Blob([rows.map(r=>r.join(",")).join("\r\n")],{type:"text/csv;charset=utf-8"});
  const link=document.createElement("a");
  link.href=URL.createObjectURL(blob);
  link.download=name+".csv";
  link.click();
  setTimeout(()=>URL.revokeObjectURL(link.href),2000);
}
$("export").onclick=()=>csv("TireTire-pullout",[
  ["step","end_mm","force_N","intact_mm","softening_mm","debond_mm","slip_mm","layer_mm","rubber_mm","travel_mm","free_mm","frame_mm","internal_work_mJ",...Object.keys(result.inputs)],
  ...result.points.map((p,i)=>[i+1,p.u,p.f,p.a,p.b-p.a,result.inputs.length-p.b,p.slip.at(-1),
    p.layer.at(-1),p.rubber.at(-1),p.travel,p.free_mm,p.frame_mm,p.work_mj,...Object.values(result.inputs)])]);
$("profileExport").onclick=()=>{
  const p=result.points[selection];
  csv("TireTire-profile-"+(selection+1),[
    ["step","end_mm","z_mm","axial_N","traction_MPa","u_mm","slip_mm","layer_mm","rubber_mm","softening"],
    ...p.z.map((z,i)=>[selection+1,p.u,z,p.axial[i],p.traction[i],p.displacement[i],p.slip[i],
      p.layer[i],p.rubber[i],p.softening[i]])]);
};
async function run(){
  const id=++request;
  $("message").textContent="正在计算…";
  $("run").disabled=true;
  const inputs=Object.fromEntries(Object.keys(defaults).map(k=>[k, input.elements.namedItem(k).valueAsNumber]));
  try{
    const r=await fetch("/api/layers",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(inputs)});
    const data=await r.json();
    if(id!==request)return;
    if(!r.ok)throw Error(data.error);
    result=data;
    display();
    $("message").textContent="";
  }catch(e){
    if(id===request)$("message").textContent=e.message+(result?"。仍显示上次结果。":"");
  }finally{
    if(id===request)$("run").disabled=false;
  }
}
input.onsubmit=e=>{e.preventDefault();run()};
input.oninput=e=>{
  if(e.target.type==="number"){
    request++;
    $("run").disabled=false;
    $("preset").value="custom";
    $("message").textContent="参数已更改，请重新计算。";
  }
};
function preset(key){
  $("preset").value=key;
  const values={...defaults,...presets[key]};
  for(const k of Object.keys(values))input.elements.namedItem(k).value=values[k];
  run();
}
$("preset").onchange=e=>preset(e.target.value);
$("reset").onclick=()=>preset("demo");
$("field").onchange=update;

function study(){
  const id=$("dataset").value;
  return id==="cord"?benchmarks.tension:id==="belt"?benchmarks.belt:benchmarks.tire.find(d=>d.temperature===+id);
}
function compare(){
  if(!benchmarks || $("data").hidden)return;
  const d=study(), cord=d===benchmarks.tension, belt=d===benchmarks.belt;
  const unit=cord||belt?"N":"MPa", axis=cord?"伸长率 (%)":belt?"埋入长度 (mm)":"浸泡时间 (天)";
  $("modelLegend").textContent=cord?"三段刚度":"模型";
  $("singleLegend").hidden=!cord;
  $("study").textContent=cord?"多股裸帘线 · 轴向拉伸":belt?"钢丝绳输送带 · 埋长外推":"全钢子午线轮胎 · 水热老化插值";
  $("scores").innerHTML=metric("留出点",d.n,"个")+metric("平均绝对误差",fmt(d.mae,3),unit)+
    metric("均方根误差",fmt(d.rmse,3),unit)+metric("平均绝对百分比误差",fmt(d.mape),"%");
  const series=[{xy:d.rows.map(r=>[r.x,r.prediction])}];
  if(cord){
    const [a,b]=d.knots_pct,[k1,k2]=d.slopes;
    series[0].xy.unshift([0,0],[a,k1*a/100],[b,(k1*a+k2*(b-a))/100]);
    series[0].xy.sort((p,q)=>p[0]-q[0]);
    series.unshift({xy:[[0,0],...d.rows.map(r=>[r.x,r.linear])],color:"#8395ac",dashed:true});
  }
  graph($("benchmarkPlot"),{series,
    xmin:belt?45:0,markers:d.rows.map(r=>({xy:[r.x,r.actual],fit:r.fit})),
    xlabel:axis,ylabel:cord?"拉力 (N)":belt?"抽出峰值 (N)":"表观界面剪切强度 (MPa)"});
  $("table").innerHTML=`<table><thead><tr><th>${cord?"伸长 %":belt?"mm":"天"}</th><th>实测 · ${unit}</th><th>模型 · ${unit}</th><th>相对偏差</th></tr></thead><tbody>`+
    d.rows.map(r=>`<tr><td>${cord?fmt(r.x):r.x}</td><td>${fmt(r.actual)}</td><td>${fmt(r.prediction)}</td><td class="${r.fit?"fit":""}">${r.fit?"标定":fmt(100*(r.prediction/r.actual-1))+"%"}</td></tr>`).join("")+
    "</tbody></table>";
  $("source").innerHTML=cord?
    `<p><a href="https://www.nipponsteel.com/en/tech/report/nsc/pdf/103-21.pdf#page=3">Fujita 等 (2013) · 图 8、9 ↗</a>　试样 A，5 × 4 × 0.11 mm 裸帘线。16 个近似读图点中，9 个用于标定，7 个用于比较。</p>
    <p>留出点平均绝对误差分别为单段 ${fmt(d.linear_mae)} N、两段 ${fmt(d.two_mae)} N、三段 ${fmt(d.mae)} N。拟合转折在 ${d.knots_pct.map(v=>fmt(v)+"%").join(" 和 ")}，轴向刚度依次约为 ${d.slopes.map(v=>fmt(v,0)).join("、")} N。</p>
    <p>这是裸帘线单调拉伸的形状对照。试验未提供卸载曲线，不能把整条曲线直接用于已硫化试样。首页只使用指定工作段的弹性刚度。</p>`:belt?
    `<p><a href="https://doi.org/10.1155/2019/6926413">Li 等 (2019) · 表 1 ↗</a>　ST630 单绳输送带试样，采用实测列。只用 50 mm 标定有效断裂能 ${fmt(d.energy)} N/mm，固定其余参数后推算 70、80、100 mm。</p>
    <p>按长度正比外推的平均绝对误差为 ${fmt(d.linear_mae)} N。半径与胶层参数含假设，结果仅检验埋长趋势，不能代替轮胎试样验证。</p>`:
    `<p><a href="https://doi.org/10.3390/polym14153098">Jiang 等 (2022) · 图 11 ↗</a>　埋长 25 mm，去离子水浸泡，图中点为近似读数。每 14 天反演一次有效断裂能，对中间天数线性插值再计算强度。90 °C 第 35 天点位遮挡，已排除。</p>
    <p>本组直接对强度插值的平均绝对误差为 ${fmt(d.linear_mae,3)} MPa。三组共 ${benchmarks.tire_errors.n} 个留出点，平均绝对误差 ${fmt(benchmarks.tire_errors.mae,3)} MPa。温度指浸泡条件。插值依赖已知端点，不能预测其他胶料或未知时段的寿命。</p>`;
  $("sampleExport").disabled=false;
}
$("sampleExport").onclick=()=>{
  const d=study();
  if(d===benchmarks.tension)return csv("Fujita-A",[
    ["strain_pct","measured_N","single_N","two_segment_N","three_segment_N","fit"],
    ...d.rows.map(r=>[r.x,r.actual,r.linear,r.two,r.prediction,+r.fit])]);
  csv(d.temperature?"Jiang-"+d.temperature:"Li-belt",[
    d.temperature?["day","observed_MPa","estimated_MPa","fit","effective_G_N_mm"]:
      ["length_mm","observed_N","estimated_N","fit","effective_G_N_mm"],
    ...d.rows.map(r=>[r.x,r.actual,r.prediction,+r.fit,r.energy??d.energy])]);
};
function tab(data){
  $("data").hidden=!data;
  $("lab").hidden=data;
  $("labTab").setAttribute("aria-pressed",String(!data));
  $("dataTab").setAttribute("aria-pressed",String(data));
  if(!data)return update();
  if(benchmarks)return compare();
  fetch("/api/benchmarks").then(r=>r.json()).then(d=>{benchmarks=d;compare()})
    .catch(()=>{$("study").textContent="对照数据载入失败，请检查服务后重新选择此页。"});
}
$("dataset").onchange=compare;
$("dataTab").onclick=()=>tab(true);
$("labTab").onclick=()=>tab(false);
new ResizeObserver(()=>{update();compare()}).observe(document.querySelector("main"));
run();
