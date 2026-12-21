"use strict";
const $ = id => document.getElementById(id);
const fmt = (v, n=2) => Number(v).toFixed(n);
const teal = "#007a74", rust = "#c95626", steel = "#334f67", gold = "#d99229";
const groups = [
  ["几何结构", ["radius","帘线半径 · mm",.3], ["length","埋入长度 · mm",80],
    ["layer","黏合胶厚度 · mm",.1], ["outer_radius","夹持外半径 · mm",1], ["fill","有效金属面积比",.8]],
  ["试验机与外露段", ["free_length","外露长度 · mm",0], ["frame_compliance","机架柔度 · mm/kN",0],
    ["free_ea","外露段 EA · N（0 跟随）",0], ["support_length","支承端埋长 · mm",0],
    ["force_limit","帘线极限拉力 · N",0]],
  ["环境条件", ["temperature_c","温度 · °C",25], ["pressure_mpa","法向压力 · MPa",0],
    ["relative_humidity","相对湿度 · 0–1",0]],
  ["材料与界面", ["layer_g","胶层剪切模量 · MPa",4], ["rubber_g","橡胶剪切模量 · MPa",2],
    ["strength","内聚强度 · MPa",6.5], ["energy","断裂能 · N/mm",4], ["mu","摩擦系数",.3],
    ["stiffness","界面刚度 · MPa/mm",8000], ["steel_e","钢材模量 · MPa",200000]]
];
const defaults = Object.fromEntries(groups.flatMap(([, ...list]) => list.map(([k,,v])=>[k,v])));
const presets = {
  demo:{}, fixture:{free_length:50,frame_compliance:.1}, bare:{layer:0},
  double:{length:25,support_length:50,free_length:20}, exit:{pressure_mpa:8,finite:true},
  limit:{force_limit:600}, press:{pressure_mpa:8}, brittle:{energy:0.5}
};
const small = matchMedia("(max-width:720px)");
$("parameters").innerHTML = groups.map(([name, ...items], i) =>
  `<details ${!small.matches && i<2 ? "open":""}><summary>${name}</summary>` +
  items.map(([key, title, value]) =>
    `<label>${title}<input name="${key}" type="number" step="any" required value="${value}"></label>`
  ).join("")+"</details>").join("");
let result, reference, benchmarks, peakIndex, selection, request = 0, pick;
let wide = false, showSupport = false, firstTail = -1, jumpIndex = -1;
const input = $("inputs");
const rows = items => items.map(([k,v])=>`<div class="between"><span>${k}</span><b>${v}</b></div>`).join("");
const metric = (title,v,unit) => `<div><span>${title}</span><b>${v} <small>${unit}</small></b></div>`;
const nlabel = v => String(Number(v.toPrecision(3)));
const peakOf = pts => pts.reduce((idx,p,i)=>p.f>pts[idx].f ? i : idx, 0);

function graph(node, {series, xlabel, ylabel, markers=[], bands=[], cursor, xmin=0,ymin=0}) {
  const w = Math.max(244,node.clientWidth), h=node.clientHeight;
  const left=52, right=w-15, top=26, bottom=h-35;
  const points=series.flatMap(s=>s.xy).concat(markers.map(m=>m.xy));
  const xmax=Math.max(...points.map(p=>p[0]),1e-9);
  const maxY=Math.max(...points.map(p=>p[1]??0));
  const ymax=maxY<1e-10 ? 1 : maxY+.09*Math.max(maxY-ymin,1e-12);
  const X=x=>left+(right-left)*(x-xmin)/(xmax-xmin);
  const Y=y=>bottom-(bottom-top)*(y-ymin)/(ymax-ymin);
  const label=(x,y,s,anchor="start")=>`<text x="${x}" y="${y}" text-anchor="${anchor}" fill="#536b7c" font-size="11">${s}</text>`;
  const line=(x1,y1,x2,y2,color="#dfe7eb",dash="")=>
    `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="${color}" stroke-dasharray="${dash||'none'}"/>`;
  let svg=label(left,13,ylabel)+label((left+right)/2,h-2,xlabel,"middle");
  for (const [a,b,color] of bands) {
    svg+=`<rect x="${X(a)}" y="${top}" width="${Math.max(0,X(b)-X(a))}" height="${bottom-top}" fill="${color}" />`;
  }
  const count=xmin===-30 ? 7 : w<390 ? 3 : 5;
  for(let i=0;i<=4;i++){
    const y=ymin+(ymax-ymin)*i/4;
    svg+=line(left,Y(y),right,Y(y))+label(left-7,Y(y)+4,nlabel(y),"end");
  }
  for(let i=0;i<=count;i++){
    const x=xmin+(xmax-xmin)*i/count;
    svg+=label(X(x),bottom+16,nlabel(x),i===count?"end":"middle");
  }
  for (const {xy,color=teal,dashed=false} of series){
    const d=xy.map(([x,y],i)=>y===null?"":
      `${!i || xy[i-1][1]===null || (Math.abs(xy[i-1][0]-x)<1e-12 && Math.abs(xy[i-1][1]-y)>1e-8)?"M":"L"}${X(x)},${Y(y)}`).join(" ");
    svg+=`<path d="${d}" fill="none" stroke="${color}" stroke-width="${dashed?2:2.6}" stroke-linejoin="round" stroke-linecap="round" stroke-dasharray="${dashed?'5 5':'none'}"/>`;
  }
  if(cursor){
    const xy=series.at(-1).xy;
    const j=xy.findIndex(([x,y],i)=>i>0 && Math.abs(xy[i-1][0]-x)<1e-12 &&
      xy[i-1][1]-y>ymax*.03);
    if(j>0){
      const x=X(xy[j][0]), a=Y(xy[j-1][1]), b=Y(xy[j][1]);
      svg+=line(x,a,x,b,rust,"2 5");
      if(b-a>30 && x>left+38)svg+=label(x-7,(a+b)/2+4,"突跳","end");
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

function activeButton(id,on){
  $(id).setAttribute("aria-pressed", String(on));
}

function drawSpecimen(p){
  const s=result.inputs, prop=result.properties, H=s.support_length>0;
  $("specimenCard").hidden=!(H || s.finite || s.force_limit);
  if($("specimenCard").hidden)return;
  $("geometryTitle").textContent=H?"H 形试样传力路径":"抽出过程";
  const W=Math.max(260,$("longitudinal").clientWidth), y=52;
  const a=14, b=H ? .42*W : .7*W, c=.62*W, d=W-14;
  const scale=(b-a)/s.length, start=a+scale*p.withdrawn_mm;
  const box=(lo,hi,color)=>`<rect x="${lo}" y="28" width="${hi-lo}" height="48" rx="5" fill="${color}"/>`;
  const span=(lo,hi,color,width)=>`<line x1="${lo}" y1="${y}" x2="${hi}" y2="${y}" stroke="${color}" stroke-width="${width}"/>`;
  const label=(x,y,t)=>`<text x="${x}" y="${y}" text-anchor="middle" fill="#425e6a" font-size="${W<460?10:12}">${t}</text>`;
  const at=z=>start+scale*z;
  const support=H?box(c,d,"#ddf1ee")+span(c,d,teal,15)
    +label((c+d)/2,17,"支承端 "+fmt(s.support_length,1)+" mm")
    +label((c+d)/2,95,fmt(p.support_mm,3)+" mm"):"";
  const grip=H?c:d;
  const extreme=p.stage==="out";
  $("longitudinal").innerHTML=`<svg viewBox="0 0 ${W} 106" role="img" aria-label="试验端、外露段及支承示意图">
    ${box(a,b,"#e5eff2")}${span(a,b,"#c2d0d5",10)}${support}
    ${span(start,at(p.a),teal,15)}${span(at(p.a),at(p.b),gold,15)}${span(at(p.b),b,rust,15)}
    ${span(start,d,steel,6)}${span(start,d,"#a4b9c8",1.5)}
    ${label((a+b)/2,17,"试验端 "+fmt(s.length,1)+" mm")}
    ${label((a+b)/2,95,extreme?"已离开胶块":"接触 "+fmt(p.contact_mm,2)+" mm")}
    ${label((b+grip)/2,17,(H && W<480?"":"外露 ")+fmt(s.free_length+p.withdrawn_mm,1)+" mm")}
    ${label((b+grip)/2,95,fmt(p.f,1)+" N")}
    <path d="M${b+5} 39 H${grip-7} l-6 -4 m6 4 l-6 4" fill="none" stroke="#49677b" stroke-width="1.6"/>
  </svg>`;
  const info=[];
  if(H)info.push(["支承端位移",fmt(p.support_mm,4),"mm"],["支承端峰值利用率",fmt(prop.support_ratio*100,1),"%"]);
  if(s.finite)info.push(["已抽离长度",fmt(p.withdrawn_mm,2),"mm"],["抽离阶段摩擦功",fmt(p.energy?.sliding??0,1),"mJ"]);
  if(s.force_limit)info.push(["给定极限拉力",fmt(s.force_limit,1),"N"]);
  $("contactInfo").innerHTML=info.map(args=>metric(...args)).join("");
  const notes=[];
  if(prop.limit_reached)notes.push("已在第一次达到给定拉力时停止。图中未模拟断裂后的运动。");
  else if(s.force_limit)notes.push("本次路径未达到给定的帘线拉力上限。");
  if(H)notes.push("两端串联传递相同拉力，支承端保持弹性。利用率按转变位移计算。");
  if(prop.tail_reference_mm!==null)notes.push(`整段脱粘时以名义埋长计接触。尖端位移基准 ${fmt(prop.tail_reference_mm,3)} mm，未扣除先前的接触迁移。`);
  $("modelWarning").textContent=notes.join(" ");
}

function visibleLine(d){
  if(!wide && firstTail>=0){
    const last=result.points[firstTail].travel;
    return d.points.filter(p=>p.travel<=last).map(p=>[p.travel,p.f]);
  }
  return d.points.map(p=>[p.travel,p.f]);
}

function update(){
  if(!result || $("lab").hidden)return;
  const pts=result.points, p=pts[selection], peak=pts[peakIndex], L=result.inputs.length;
  const colors=[steel,gold,teal,"#7164ac","#b35835","#367aab"];
  const stage={elastic:"弹性传力",sliding:"整段脱粘",limit:"达到拉力上限",withdrawal:"接触缩短",out:"完全抽出"};
  $("stage").textContent=stage[p.stage]??(p.b<L?"脱粘扩展":"界面软化");
  $("cursor").textContent=`${fmt(p.travel,4)} mm　·　${fmt(p.f)} N`;
  $("step").textContent=`${selection+1} / ${pts.length}`;
  $("slider").value=selection;
  $("prev").disabled=selection===0;
  $("next").disabled=selection===pts.length-1;
  if(firstTail>=0 && selection>firstTail)wide=true;
  activeButton("full",wide);
  activeButton("zoom",!wide);
  const series=reference?[{xy:visibleLine(reference),color:"#8395ac",dashed:true}]:[];
  series.push({xy:visibleLine(result)});
  $("refLabel").hidden=!reference;
  pick=graph($("forcePlot"),{series,xlabel:"横梁位移 (mm)",ylabel:"抽出力 (N)",
    markers:[{xy:[peak.travel,peak.f]}],cursor:[p.travel,p.f]});
  const parts=p.energy?[
      ["尖端位移",p.displacement[0]],["原埋入段伸长",Math.max(0,p.u-p.displacement[0])]
    ]:[["界面滑移",p.slip.at(-1)],["黏合胶剪切",p.layer.at(-1)],["橡胶剪切",p.rubber.at(-1)]];
  if(result.inputs.free_length)parts.push(["外露段伸长",p.free_mm]);
  if(result.inputs.frame_compliance)parts.push(["机架与夹具",p.frame_mm]);
  if(result.inputs.support_length)parts.push(["支承端变形",p.support_mm]);
  $("shares").innerHTML=parts.map(([,v],i)=>`<span style="background:${colors[i]};width:${p.travel?100*v/p.travel:0}%"></span>`).join("");
  $("split").innerHTML=parts.map(([title,v],i)=>`<div class="splitrow"><i style="background:${colors[i]}"></i>${title}<b>${fmt(v,5)}</b></div>`).join("");
  $("rigInfo").innerHTML=metric(p.energy?"原抽出端位移":"当前抽出端位移",fmt(p.u,4),"mm")+
    metric("当前横梁位移",fmt(p.travel,4),"mm")+
    metric("突跳释放量 · 全路径",fmt(result.properties.release_mj,2),"mJ");
  drawSpecimen(p);
  activeButton("trial",!showSupport);
  activeButton("support",showSupport);
  const q=showSupport?p.support:p;
  const zones=showSupport?[["完好",result.inputs.support_length]]:p.energy?
    [["接触滑移",p.contact_mm],["已离开",p.withdrawn_mm]]:[["完好",p.a],["软化",p.b-p.a],["滑移",L-p.b]];
  $("zoneNames").innerHTML=zones.map(([t,v])=>`<span>${t} ${fmt(v)} mm</span>`).join("");
  $("zoneNames").classList.toggle("tail",!!p.energy && !showSupport);
  $("loadedEnd").textContent=showSupport?"间隙端 →":p.energy?"原抽出端 →":"抽出端 →";
  const field=$("field");
  const bands=showSupport?[[0,result.inputs.support_length,"#edf8f6"]]:p.energy?
    [[0,p.contact_mm,"#fcece5"],[p.contact_mm,L,"#edf1f4"]]:
    [[0,p.a,"#edf8f6"],[p.a,p.b,"#fff3dc"],[p.b,L,"#fcece5"]];
  if(q[field.value].every(v=>v===null)){
    $("fieldPlot").innerHTML='<p class="empty">已完全离开胶块，界面滑移不再适用。</p>';
  }else{
    graph($("fieldPlot"),{series:[{xy:q.z.map((z,i)=>[z,q[field.value][i]])}],
      bands,ylabel:field.selectedOptions[0].textContent,xlabel:"初始轴向位置 (mm)"});
  }
}

function display(){
  const p=result.properties, pts=result.points;
  showSupport=false;
  wide=false;
  firstTail=pts.findIndex(q=>q.energy);
  jumpIndex=pts.findIndex((q,i)=>i>0 && q.travel===pts[i-1].travel && q.f<pts[i-1].f);
  $("jumpTo").hidden=jumpIndex<0;
  $("rangeTools").hidden=$("half").hidden=firstTail<0 || firstTail===pts.length-1;
  $("sideTools").hidden=!result.inputs.support_length;
  $("peakLabel").textContent=$("peak").textContent=p.limit_reached?"上限":"峰值";
  $("onset").disabled=p.limit_reached && pts.at(-1).u<p.onset;
  peakIndex=peakOf(pts);
  const peak=pts[peakIndex];
  $("metrics").innerHTML=metric("路径峰值",fmt(peak.f,1),"N")+metric("峰值横梁位移",fmt(peak.travel,3),"mm")+
    metric(p.limit_reached?"终止行程":firstTail>=0?"末步拉力":"滑动尾力",
      p.limit_reached?fmt(pts.at(-1).travel,3):fmt(pts.at(-1).f,1),p.limit_reached?"mm":"N")+
    metric("初始表观刚度",fmt(p.apparent_stiffness,1),"N/mm");
  $("properties").innerHTML=rows([
    ["试样初始刚度",fmt(p.initial_stiffness,2)+" N/mm"],["传递长度",fmt(p.transfer,2)+" mm"],
    ["外部总柔度",fmt(1000*p.external_c,4)+" mm/kN"],["外露段 EA",fmt(result.inputs.free_ea||p.EA,0)+" N"],
    ["支承端柔度",fmt(1000*p.support_c,4)+" mm/kN"],["固定埋长摩擦力",fmt(p.slide_force)+" N"],
    ["局部路径",p.jump?"等功突跳":"连续软化"],["轴向刚度 EA",fmt(p.EA,0)+" N"],
    ["有效切向刚度",fmt(p.K,3)+" MPa/mm"],["起始端位移",fmt(p.onset,5)+" mm"],
    ["局部转变应力",fmt(p.effective,3)+" MPa"],["内聚强度",fmt(p.tau,3)+" MPa"],
    ["断裂能",fmt(p.G,3)+" N/mm"],["残余剪应力",fmt(p.residual,3)+" MPa"],
    ["胶层柔度",fmt(p.ca,5)+" mm/MPa"],["橡胶柔度",fmt(p.cm,5)+" mm/MPa"],
    ["径向耦合状态",p.radial_enabled?(p.radial_boundary==="fixed"?"已计入（外壁夹持）":"已计入（外壁自由）"):"未计入（仅审计参考）"],
    ["热失配附加压力",(p.thermal_pressure_mpa>=0?"+":"")+fmt(p.thermal_pressure_mpa,4)+" MPa"],
    ["峰值泊松压力变化",fmt(p.poisson_pressure_peak_mpa,4)+" MPa"],
    ["峰值等效法向压力",fmt(p.effective_pressure_peak_mpa,4)+" MPa"]]);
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
  const dist=result.points.map((p,i)=>!wide && firstTail>=0 && i>firstTail?Infinity:pick(e.clientX-box.left,e.clientY-box.top,p));
  select(dist.indexOf(Math.min(...dist)));
};
$("slider").oninput=e=>select(+e.target.value);
$("prev").onclick=()=>select(selection-1);
$("next").onclick=()=>select(selection+1);
$("last").onclick=()=>select(result.points.length-1);
$("peak").onclick=$("zoom").onclick=()=>{wide=false;select(peakIndex)};
$("full").onclick=()=>{wide=true;update()};
$("trial").onclick=()=>{showSupport=false;update()};
$("support").onclick=()=>{showSupport=true;update()};
$("jumpTo").onclick=()=>select(selection===jumpIndex-1?jumpIndex:jumpIndex-1);
$("half").onclick=()=>{
  const error=result.points.map(p=>Math.abs(p.withdrawn_mm-result.inputs.length/2));
  select(error.indexOf(Math.min(...error)));
};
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
  ["step","end_mm","force_N","intact_mm","softening_mm","debond_mm","slip_mm","layer_mm","rubber_mm","travel_mm","free_mm","frame_mm","internal_work_mJ",...Object.keys(result.inputs),
    "support_mm","contact_mm","withdrawn_mm","withdrawal_friction_mJ","edge_release_mJ","stage"],
  ...result.points.map((p,i)=>[i+1,p.u,p.f,p.a,p.b-p.a,result.inputs.length-p.b,p.slip.at(-1),
    p.layer.at(-1),p.rubber.at(-1),p.travel,p.free_mm,p.frame_mm,p.work_mj,...Object.values(result.inputs),
    p.support_mm,p.contact_mm,p.withdrawn_mm,p.energy?.sliding,p.energy?.edge_release,p.stage])]);
$("profileExport").onclick=()=>{
  const r=result.points[selection], p=showSupport?r.support:r;
  csv("TireTire-"+(showSupport?"support-":"profile-")+(selection+1),[
    ["step","end_mm","z_mm","axial_N","traction_MPa","u_mm","slip_mm","layer_mm","rubber_mm","softening","side","in_contact"],
    ...p.z.map((z,i)=>[selection+1,showSupport?r.support_mm:r.u,z,p.axial[i],p.traction[i],p.displacement[i],p.slip[i],
      p.layer[i],p.rubber[i],p.softening[i],showSupport?"support":"trial",+(p.slip[i]!==null)])]);
};
async function run(){
  const id=++request;
  $("message").textContent="正在计算…";
  $("run").disabled=true;
  const inputs=Object.fromEntries(Object.keys(defaults).map(k=>[k, input.elements.namedItem(k).valueAsNumber]));
  inputs.radial_coupling=Number($("radialCoupling").value);
  inputs.finite=input.elements.namedItem("finite").checked;
  try{
    const r=await fetch("/api/layers",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(inputs)});
    const data=await r.json();
    if(id!==request)return;
    if(!r.ok)throw Error(data.error);
    result=data;
    resetFit();
    display();
    if(!$("holdLab").hidden)openHold();
    $("message").textContent="";
  }catch(e){
    if(id===request)$("message").textContent=e.message+(result?"。仍显示上次结果。":"");
  }finally{
    if(id===request)$("run").disabled=false;
  }
}
input.onsubmit=e=>{e.preventDefault();run()};
input.oninput=e=>{
  if(e.target.type==="number" || e.target.type==="checkbox"){
    request++;
    $("run").disabled=false;
    $("preset").value="custom";
    $("message").textContent="参数已更改，请重新计算。";
  }
};
function preset(key){
  $("preset").value=key;
  const values={...defaults,...presets[key]};
  for(const k of Object.keys(defaults))input.elements.namedItem(k).value=values[k];
  input.elements.namedItem("finite").checked=!!values.finite;
  $("radialCoupling").value="0";
  run();
}
$("radialCoupling").onchange=()=>{$("preset").value="custom";run()};
$("preset").onchange=e=>preset(e.target.value);
$("reset").onclick=()=>preset("demo");
$("field").onchange=update;

function study(){
  const id=$("dataset").value;
  if(id==="h")return benchmarks.h;
  if(id==="relaxation")return benchmarks.relaxation;
  return id==="cord"?benchmarks.tension:id==="belt"?benchmarks.belt:benchmarks.tire.find(d=>d.temperature===+id);
}

function hComparison(d){
  $("modelLegend").textContent="双端模型";
  $("singleLegend").hidden=false;
  $("singleLegend").textContent="原温度系数";
  $("study").textContent="ST1600 · H 形试样温度对照";
  $("scores").innerHTML=metric("留出温度",d.n,"个")+
    metric("模型平均绝对误差",fmt(d.mae),"N/mm")+
    metric("直接插值误差",fmt(d.linear_mae),"N/mm")+
    metric("原温度系数误差",fmt(d.demo_mae),"N/mm");
  graph($("benchmarkPlot"),{series:[
      {xy:d.rows.map(r=>[r.x,r.demo]),color:"#8395ac",dashed:true},
      {xy:d.rows.map(r=>[r.x,r.prediction])}],
    xmin:-30,markers:d.rows.map(r=>({xy:[r.x,r.actual],fit:r.fit})),
    xlabel:"试验温度 (°C)",ylabel:"单位埋长峰值力 (N/mm)"});
  $("table").innerHTML=`<table><thead><tr><th>°C</th><th>读图</th><th>模型</th><th>直接插值</th><th>偏差</th></tr></thead><tbody>`+
    d.rows.map(r=>`<tr><td>${r.x}</td><td>${fmt(r.actual,1)}</td><td>${fmt(r.prediction,1)}</td><td>${r.fit?"—":fmt(r.linear,1)}</td><td class="${r.fit?"fit":""}">${r.fit?"标定":fmt(100*(r.prediction/r.actual-1),1)+"%"}</td></tr>`).join("")+"</tbody></table>";
  $("source").innerHTML=`<p><a href="https://doi.org/10.1063/5.0090434">Chen、Li 与 Liu (2022) · 图 1、3–5、9(c) ↗</a>　H 形输送带试样，两端埋长 25 / 50 mm，间隙 20 mm，拉伸速度 50 mm/min。图中读数为近似值。纵轴为峰值力除以 25 mm，单位 N/mm。</p>
    <p>用 8 个温度的峰值和对应行程反演等效橡胶剪切模量和断裂能，在中间温度对两参数插值。直接插值使用同样 8 个峰值。原温度系数仅以 0 °C 为锚点。7 个独立温度只参与评分。</p>
    <p>双端模型与直接插值的误差之差小于读图精度。两端的位移分解依赖等效几何和弹性支承假设，不能将该组参数直接套给轮胎。</p>`;
  $("sampleExport").disabled=false;
}
function compare(){
  if(!benchmarks || $("data").hidden)return;
  const d=study(), cord=d===benchmarks.tension, belt=d===benchmarks.belt;
  if(d===benchmarks.h)return hComparison(d);
  if(d===benchmarks.relaxation)return showRelaxationStudy(d);
  $("singleLegend").textContent="单刚度";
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
  if(d===benchmarks.relaxation)return csv("Yang-tread",[
    ["time_s","observed_20pct","observed_10pct","fit_20pct","one","two","three","four"],
    ...d.rows.map(r=>[r.x,r.actual,r.other,+r.fit,...r.estimates])]);
  if(d===benchmarks.h)return csv("Chen-ST1600",[
    ["temperature_C","measured_N_per_mm","model_N_per_mm","direct_N_per_mm","demo_N_per_mm","fit",
      "peak_travel_read_mm","peak_travel_model_mm","support_mm","same_material_one_end_mm","Gm_MPa","GII_N_per_mm"],
    ...d.rows.map(r=>[r.x,r.actual,r.prediction,r.linear,r.demo,+r.fit,r.observed_travel,r.travel,
      r.support_mm,r.single_travel,r.rubber_g,r.energy])]);
  if(d===benchmarks.tension)return csv("Fujita-A",[
    ["strain_pct","measured_N","single_N","two_segment_N","three_segment_N","fit"],
    ...d.rows.map(r=>[r.x,r.actual,r.linear,r.two,r.prediction,+r.fit])]);
  csv(d.temperature?"Jiang-"+d.temperature:"Li-belt",[
    d.temperature?["day","observed_MPa","estimated_MPa","fit","effective_G_N_mm"]:
      ["length_mm","observed_N","estimated_N","fit","effective_G_N_mm"],
    ...d.rows.map(r=>[r.x,r.actual,r.prediction,+r.fit,r.energy??d.energy])]);
};
const tireGroups = [
  ["断面几何与载荷", ["rim_radius_mm","轮辋半径 · mm",285.75], ["section_width_mm","断面宽度 · mm",295],
    ["aspect_ratio","扁平比",0.80], ["belt_half_width_mm","带束半宽 W · mm",115],
    ["crown_transverse_radius_mm","胎冠横向曲率半径 · mm",340],
    ["inflation_pressure_mpa","充气内压 · MPa",0.85], ["speed_kmh","行驶速度 · km/h",80],
    ["vertical_load_kn","垂向载荷 · kN（仅印痕估算）",30]],
  ["带束层与层间胶", ["cord_angle_deg","带束帘线角 ±θ · °",20], ["skim_thickness_mm","层间胶厚 hs · mm",0.8],
    ["skim_shear_mpa","层间胶模量 Gs · MPa",2.5], ["interlaminar_toughness_n_per_mm","层间韧性 Gc · N/mm",3.5],
    ["interlaminar_pressure_mpa","层间法向压力 pn · MPa",0.31], ["friction_mu","裂面摩擦系数 μ",0.30],
    ["delamination_mm","端部脱层长度 a · mm",0], ["temperature_c","温度 · °C",25],
    ["relative_humidity","相对湿度 · 0–1",0]]
];
const tireDefaults = Object.fromEntries(tireGroups.flatMap(([, ...list]) => list.map(([k,,v])=>[k,v])));
const tirePresets = {
  tbr: {},
  pcr: {rim_radius_mm:203.2, section_width_mm:205, aspect_ratio:0.55, belt_half_width_mm:80,
    crown_transverse_radius_mm:260, inflation_pressure_mpa:0.25, speed_kmh:120, vertical_load_kn:5,
    cord_angle_deg:22, skim_thickness_mm:0.6, skim_shear_mpa:2.0, interlaminar_toughness_n_per_mm:2.5,
    interlaminar_pressure_mpa:0.09, friction_mu:0.30, delamination_mm:0, temperature_c:25, relative_humidity:0},
  tbr_hot: {temperature_c:85, relative_humidity:0.7, delamination_mm:15, speed_kmh:100, interlaminar_pressure_mpa:0.85}
};
$("tireParameters").innerHTML = tireGroups.map(([name, ...items]) =>
  `<details open><summary>${name}</summary>` +
  items.map(([key, title, value]) =>
    `<label>${title}<input name="${key}" type="number" step="any" required value="${value}"></label>`
  ).join("")+"</details>").join("");
let tireResult;
const tireForm = $("tireInputs");

function drawTireSection(sec){
  const node = $("tireSectionPlot");
  const w = Math.max(244, node.clientWidth), h = node.clientHeight;
  const cy = sec.crown_y_mm, cr = sec.crown_r_mm, sy = sec.sidewall_y_mm, sr = sec.sidewall_r_mm;
  const allY = [...cy, ...sy], allR = [...cr, ...sr];
  const maxY = Math.max(...allY) * 1.15;
  const minR = Math.min(...allR) * 0.96, maxR = Math.max(...allR) * 1.03;
  const pad = 26;
  const scale = Math.min((w - 2*pad) / (2 * maxY), (h - 2*pad) / (maxR - minR));
  const cx = w / 2, baseY = h - pad;
  const X = y => cx + y * scale;
  const Y = r => baseY - (r - minR) * scale;
  const pathOf = (ys, rs, sign) => ys.map((y, i) => `${i?"L":"M"}${X(sign*y).toFixed(1)},${Y(rs[i]).toFixed(1)}`).join(" ");
  let svg = `<line x1="${cx}" y1="12" x2="${cx}" y2="${h-12}" stroke="#dfe7eb" stroke-dasharray="4 4"/>`;
  for (const sgn of [-1, 1]) {
    svg += `<path d="${pathOf(sy, sr, sgn)}" fill="none" stroke="${steel}" stroke-width="3" stroke-linecap="round"/>`;
    svg += `<path d="${pathOf(cy, cr, sgn)}" fill="none" stroke="${teal}" stroke-width="4.2" stroke-linecap="round"/>`;
    svg += `<circle cx="${X(sgn*sy.at(-1))}" cy="${Y(sr.at(-1))}" r="4.5" fill="${rust}"/>`;
  }
  svg += `<text x="${cx}" y="18" text-anchor="middle" fill="#536b7c" font-size="11">带束冠部(青) · 胎侧膜平衡(蓝灰) · 胎圈(橙)</text>`;
  node.innerHTML = `<svg viewBox="0 0 ${w} ${h}" role="img" aria-label="真空胎半断面轮廓">${svg}</svg>`;
}

function renderTire(){
  if (!tireResult || $("tire").hidden) return;
  const s = tireResult.section.summary, b = tireResult.belt_edge;
  $("tireMetrics").innerHTML =
    metric("胎体单帘线张力", fmt(s.carcass_cord_tension_n, 1), "N") +
    metric("带束周向张力 Nθ", fmt(s.belt_hoop_resultant_n_per_mm, 1), "N/mm") +
    metric("带束边缘剪应力", fmt(b.peak_interlaminar_shear_mpa, 2), "MPa") +
    metric("起裂安全系数 Gc/G", fmt(b.safety_factor_onset, 2), "倍");
  const W = b.y_mm.at(-1), bonded = W - b.delamination_mm;
  $("beltEdgeBadge").textContent = b.energy_release_rate_n_per_mm >= b.toughness_n_per_mm ? "G ≥ Gc · 临界扩展" : "G < Gc · 亚临界";
  $("beltDecayRead").textContent = `剪切衰减长度 ${fmt(b.decay_length_mm, 1)} mm · 周向应变 ${fmt(100*b.hoop_strain, 3)}%`;
  graph($("beltShearPlot"), {
    series: [{xy: b.y_mm.map((y, i) => [y, Math.abs(b.interlaminar_shear_mpa[i])]), color: rust}],
    bands: [[0, bonded, "#edf8f6"], [bonded, W, "#fcece5"]],
    xlabel: "距胎冠中心 y (mm)", ylabel: "|层间周向剪应力 τxz| (MPa)"
  });
  drawTireSection(tireResult.section);
  $("tireSectionNote").textContent = `外径半径 ${fmt(s.outer_radius_mm,1)} mm · 离心附加压 ${fmt(s.centrifugal_pressure_mpa,3)} MPa · 接地面均压 ${fmt(s.footprint_contact_pressure_mpa,2)} MPa`;
  graph($("beltEnergyPlot"), {
    series: [
      {xy: [[0, b.toughness_n_per_mm], [b.curve_delamination_mm.at(-1), b.toughness_n_per_mm]], color: rust, dashed: true},
      {xy: b.curve_delamination_mm.map((a, i) => [a, b.curve_g_n_per_mm[i]]), color: teal}
    ],
    markers: [{xy: [b.delamination_mm, b.energy_release_rate_n_per_mm], fit: false}],
    xlabel: "带束端部脱层长度 a (mm)", ylabel: "能量释放率 G / 韧性 Gc (N/mm)"
  });
  $("beltSafetyRead").textContent = `当前 G = ${fmt(b.energy_release_rate_n_per_mm, 3)} N/mm · 韧性 Gc = ${fmt(b.toughness_n_per_mm, 2)} N/mm · 临界 Nθ = ${fmt(b.critical_hoop_resultant_n_per_mm, 1)} N/mm`;
  $("tireProperties").innerHTML = rows([
    ["胎体冠部经向合力 Nφ", fmt(s.carcass_n_phi_crown_n_per_mm, 2)+" N/mm"],
    ["胎体胎圈经向合力 Nφ", fmt(s.carcass_n_phi_bead_n_per_mm, 2)+" N/mm"],
    ["胎冠层间平衡法向压", fmt(s.crown_interbelt_pressure_mpa, 3)+" MPa"],
    ["断面平衡残差", s.max_equilibrium_residual_n.toExponential(1)+" N"],
    ["接地印痕估算面积（仅由 Fz）", fmt(s.footprint_area_mm2, 0)+" mm²"],
    ["单层带束 A11 / A66", `${fmt(b.A11_n_per_mm, 0)} / ${fmt(b.A66_n_per_mm, 0)} N/mm`],
    ["拉剪耦合刚度 A16", fmt(b.A16_n_per_mm, 0)+" N/mm"],
    ["当前层间胶 Gs", fmt(b.skim_shear_mpa, 3)+" MPa"],
    ["裂面法向压 / 摩擦 τf", `${fmt(b.interlaminar_pressure_mpa, 2)} MPa / ${fmt(b.interlaminar_friction_mpa, 3)} MPa`],
    ["脱层粘滑分界 y_stick", fmt(b.stick_position_mm, 2)+" mm"],
    ["起裂临界周向应变", fmt(100*b.critical_strain_onset, 3)+" %"]
  ]);
}

async function runTire(){
  $("tireMessage").textContent = "正在计算…";
  $("tireRun").disabled = true;
  const payload = Object.fromEntries(Object.keys(tireDefaults).map(k => [k, tireForm.elements.namedItem(k).valueAsNumber]));
  try {
    const r = await fetch("/api/tire_structure", {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(payload)});
    const data = await r.json();
    if (!r.ok) throw Error(data.error);
    tireResult = data;
    renderTire();
    $("tireMessage").textContent = "";
  } catch (e) {
    $("tireMessage").textContent = e.message;
  } finally {
    $("tireRun").disabled = false;
  }
}
function applyTirePreset(key){
  $("tirePreset").value = key;
  const vals = {...tireDefaults, ...tirePresets[key]};
  for (const k of Object.keys(vals)) tireForm.elements.namedItem(k).value = vals[k];
  runTire();
}
tireForm.onsubmit = e => { e.preventDefault(); runTire(); };
$("tirePreset").onchange = e => applyTirePreset(e.target.value);
$("tireReset").onclick = () => applyTirePreset("tbr");

function setTab(mode){
  for(const [key,panel] of Object.entries({lab:"lab",tire:"tire",hold:"holdLab",data:"data"})){
    $(panel).hidden=mode!==key;
    activeButton(key+"Tab",mode===key);
  }
  if(mode==="lab")return update();
  if(mode==="tire")return tireResult ? renderTire() : runTire();
  if(mode==="hold")return openHold();
  if(benchmarks)return compare();
  fetch("/api/benchmarks").then(r=>r.json()).then(d=>{benchmarks=d;compare()})
    .catch(()=>{$("study").textContent="对照数据载入失败，请检查服务后重新选择此页。"});
}
$("dataset").onchange=compare;
$("dataTab").onclick=()=>setTab("data");
$("tireTab").onclick=()=>setTab("tire");
$("labTab").onclick=()=>setTab("lab");
new ResizeObserver(()=>{update();renderTire();compare()}).observe(document.querySelector("main"));
$("holdTab").onclick=()=>setTab("hold");
window.addEventListener("DOMContentLoaded",run,{once:true});
