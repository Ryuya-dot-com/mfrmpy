// All four views use the same calibration and the same palette selection.
const {curves,fit,raters,colors:inks}=series;
const curveKind=$("curve-kind"), eta=$("eta"), statistic=$("statistic"), level=$("level");
const pages=[...document.querySelectorAll("main article")];
const paletteInputs=[...document.querySelectorAll("select.palette")];
const chartIn=key=>$("plot-"+key).querySelector("svg");
const narrow=window.matchMedia("screen and (max-width: 43rem)");
const wide=new Map(Object.keys(series.compact).map(key=>[key,chartIn(key).cloneNode(true)]));
const format=(v,d=3)=>v.toFixed(d).replace("-","−");
const signed=v=>(v>0?"+":"")+format(v);
let active="wright";

function reading(id,heading,rows,note){
  const title=document.createElement("h2"), table=document.createElement("table");
  title.textContent=heading;
  for(const [label,value,strong,bar] of rows){
    const row=table.insertRow(), head=document.createElement("th");
    head.scope="row";
    head.textContent=label;
    row.append(head);
    if(strong)row.className="emphasis";
    if(bar){
      const cell=row.insertCell(), sample=document.createElement("span");
      cell.className="bar";
      sample.style.cssText="background:"+bar.color+";width:"+bar.width+"%";
      cell.append(sample);
    }
    row.insertCell().textContent=value;
  }
  const text=document.createElement("p");
  text.textContent=note;
  $(id).replaceChildren(title,table,text);
}
function guide(plot,tag,attrs){
  const node=document.createElementNS(svgNS,tag);
  for(const [k,v] of Object.entries(attrs))node.setAttribute(k,v);
  node.setAttribute("class","guide");
  node.setAttribute("pointer-events","none");
  node.setAttribute("aria-hidden","true");
  plot.append(node);
}
function mark(plot,id){
  plot.querySelector(".guide")?.remove();
  const point=$(id).querySelector("use");
  guide(plot,"circle",{cx:point.getAttribute("x"),cy:point.getAttribute("y"),r:7.7,
    fill:"none",stroke:"#182c39","stroke-width":1.1});
}
function scrollIntoPlot(plot,x){
  const viewport=plot.closest(".graph"), width=viewport.clientWidth;
  if(!width || viewport.scrollWidth===width)return;
  const pos=x*plot.getBoundingClientRect().width/plot.viewBox.baseVal.width;
  if(pos<viewport.scrollLeft+16 || pos>viewport.scrollLeft+width-16)
    viewport.scrollLeft=pos-width/2;
}
function updateCurve(follow=false){
  const kind=curveKind.value;
  for(const key of ["category","expected","information"])$("plot-"+key).hidden=key!==kind;
  const plot=chartIn(kind), row=curves[Number(eta.value)];
  const box=plot.querySelector("clipPath rect");
  const x=Number(box.getAttribute("x"))+Number(box.getAttribute("width"))*eta.value/eta.max;
  const y=Number(box.getAttribute("y")), height=Number(box.getAttribute("height"));
  plot.querySelectorAll(".guide").forEach(n=>n.remove());
  guide(plot,"line",{x1:x,x2:x,y1:y,y2:y+height,stroke:"#182c39","stroke-width":.95});
  $("eta-label").textContent=format(row.Logits,2)+" logits";
  eta.setAttribute("aria-valuetext",$("eta-label").textContent);
  const palette=inks[$("palette").value];
  const rows=[];
  $("score").disabled=kind!=="category";
  for(let i=0;i<6;i++){
    const match=$("score").value==="all"||$("score").value===String(i);
    const opacity=match?"1":".16";
    $("category-score-"+i).setAttribute("opacity",opacity);
    if(kind==="category"&&match){
      guide(plot,"circle",{cx:x,cy:y+(1-row[i])*height,r:3.5,stroke:"white","stroke-width":.8,fill:palette[i]});
    }
    rows.push(["Score "+i,format(row[i]),String(i)===$("score").value&&kind==="category",
      {color:palette[i],width:100*row[i]}]);
  }
  if(kind!=="category"){
    const key=kind==="expected"?"Expected":"Information";
    const max=kind==="expected"?5:1.08*Math.max(...curves.map(c=>c.Information));
    guide(plot,"circle",{cx:x,cy:y+(1-row[key]/max)*height,r:4,stroke:"white","stroke-width":1,fill:palette[2]});
  }
  const label={category:"Each curve gives the probability of one score.",
    expected:"The curve gives the expected score on the original 0–5 scale.",
    information:"The curve gives Fisher information for a single rating at each net predictor."}[kind];
  $("category-caption").querySelector("span").textContent=label+
    " Dotted vertical lines mark the five step offsets, where adjacent scores have equal probability.";
  reading("curve-reading","At "+$("eta-label").textContent, rows,
    "Expected score "+format(row.Expected)+". Information per rating "+format(row.Information)+".");
  if(follow)scrollIntoPlot(plot,x);
}
for(let i=0;i<6;i++)$("score").add(new Option("Score "+i,i));
eta.oninput=()=>updateCurve(true);
curveKind.onchange=()=>updateCurve(true);
$("score").onchange=()=>updateCurve();
function probeCurve(e){
  const box=chartIn(curveKind.value).querySelector("clipPath rect");
  const pt=new DOMPoint(e.clientX,e.clientY).matrixTransform(box.getScreenCTM().inverse());
  const b=box.getBBox();
  if(pt.x<b.x||pt.x>b.x+b.width||pt.y<b.y||pt.y>b.y+b.height)return;
  eta.value=String(Math.round(eta.max*(pt.x-b.x)/b.width));
  updateCurve();
}
const curveGraph=$("category").querySelector(".graph");
curveGraph.onclick=probeCurve;
curveGraph.onpointermove=e=>{if(e.pointerType==="mouse"&&e.buttons===1)probeCurve(e)};

function fitOptions(){
  const previous=level.value;
  level.replaceChildren(new Option("All levels","all"));
  for(const [i,row] of fit.entries()){
    if($("facet").value==="all" || $("facet").value===row.Facet)level.add(new Option(row.Level,i));
  }
  if([...level.options].some(o=>o.value===previous))level.value=previous;
}
function updateFit(follow=false){
  const key=statistic.value, col=key==="infit"?"Infit":"Outfit";
  const plot=chartIn(key), facet=$("facet").value;
  for(const name of ["infit","outfit"])$("plot-"+name).hidden=name!==key;
  plot.querySelector(".guide")?.remove();
  const current=[];
  for(const [i,row] of fit.entries()){
    const node=$(key+"-level-"+i), match=facet==="all"||row.Facet===facet;
    node.setAttribute("opacity",match?"1":".12");
    node.setAttribute("aria-pressed",String(level.value===String(i)));
    if(match)current.push(row);
  }
  if(level.value==="all"){
    const values=current.map(r=>r[col]);
    reading("fit-reading",facet==="all"?"All facets":facet,[
      ["Levels",String(current.length)],["Minimum",format(Math.min(...values))],
      ["Maximum",format(Math.max(...values))],["Reference","1.000"]
    ],"Select a point or a level to compare Infit and Outfit for the same measure.");
  }else{
    const row=fit[Number(level.value)], id=key+"-level-"+level.value;
    mark(plot,id);
    if(follow)scrollIntoPlot(plot,Number($(id).querySelector("use").getAttribute("x")));
    reading("fit-reading",row.Facet+" · "+row.Level,[
      ["Ratings",row.Ratings],["Measure",format(row.Logits)+" logits"],
      ["Infit",format(row.Infit),key==="infit"],["Outfit",format(row.Outfit),key==="outfit"]
    ],col+" is "+format(Math.abs(row[col]-1))+(row[col]<1?" below":" above")+" the reference value of 1.");
  }
}
$("facet").onchange=()=>{fitOptions();updateFit(true)};
level.onchange=statistic.onchange=()=>updateFit(true);
function selectLevel(i){
  if($("facet").value!=="all"&&$("facet").value!==fit[i].Facet){
    $("facet").value="all";
    fitOptions();
  }
  level.value=String(i)===level.value?"all":String(i);
  updateFit();
}

function updateSeverity(follow=false){
  const i=Number($("rater").value), j=Number($("reference").value);
  const a=raters[i], b=raters[j], plot=chartIn("severity");
  for(let k=0;k<raters.length;k++){
    $("severity-rater-"+k).setAttribute("aria-pressed",String(i===k));
  }
  mark(plot,"severity-rater-"+i);
  if(follow)scrollIntoPlot(plot,Number($("severity-rater-"+i).querySelector("use").getAttribute("x")));
  const difference=a.Logits-b.Logits;
  reading("severity-reading",a.Level+" compared with "+b.Level,[
    [a.Level+" severity",format(a.Logits)],[b.Level+" severity",format(b.Logits)],
    [a.Level+" − "+b.Level,signed(difference),true]
  ],a.Level+" is estimated to be "+format(Math.abs(difference))+" logits "+
    (difference>0?"more":"less")+" severe than "+b.Level+". Each rater contributed "+a.Ratings+" ratings.");
}
for(const [i,row] of raters.entries()){
  $("rater").add(new Option(row.Level,i));
  $("reference").add(new Option(row.Level,i));
}
function changePair(which,value){
  const other=which===$("rater")?$("reference"):$("rater");
  if(value===other.value)other.value=which.dataset.last;
  which.value=value;
  for(const input of [which,other])input.dataset.last=input.value;
  updateSeverity(true);
}
for(const input of [$("rater"),$("reference")])input.onchange=()=>changePair(input,input.value);

function pointButtons(key,prefix,rows,select){
  for(const [i,row] of rows.entries()){
    const node=$(key+"-"+prefix+i);
    node.setAttribute("role","button");
    node.setAttribute("aria-label",row.Facet+" "+row.Level+", "+format(row.Logits)+" logits"+
      (key==="severity"?"":", "+key+" "+format(key==="infit"?row.Infit:row.Outfit)));
    node.setAttribute("tabindex",i===0?"0":"-1");
    node.onclick=()=>select(i);
    node.onfocus=()=>{
      chartIn(key).querySelector('[tabindex="0"]')?.setAttribute("tabindex","-1");
      node.setAttribute("tabindex","0");
    };
    node.onkeydown=e=>{
      if(["Enter"," "].includes(e.key)){e.preventDefault();select(i)}
      const delta={ArrowRight:1,ArrowLeft:-1,ArrowDown:1,ArrowUp:-1}[e.key];
      if(delta){
        e.preventDefault();
        $(key+"-"+prefix+((i+delta+rows.length)%rows.length)).focus();
      }
    };
  }
}
function installPoints(){
  for(const name of ["infit","outfit"])pointButtons(name,"level-",fit,selectLevel);
  pointButtons("severity","rater-",raters,i=>changePair($("rater"),String(i)));
}
installPoints();

function syncPalette(name){
  $("palette").value=name;
  for(const input of paletteInputs)input.value=name;
  // Change only the series inks. Keep typography and axes at print contrast.
  const replacements=new Map(inks.viridis.map((color,i)=>[color,inks[name][i]]));
  for(const el of document.querySelectorAll(".graph [style]")){
    if(!el.dataset.ink)el.dataset.ink=el.getAttribute("style");
    el.setAttribute("style",el.dataset.ink.replace(/#[0-9a-f]{6}\b/g,c=>replacements.get(c)||c));
  }
}
for(const input of paletteInputs)input.innerHTML=$("palette").innerHTML;
for(const input of [$("palette"),...paletteInputs]){
  input.onchange=()=>{
    syncPalette(input.value);
    draw();
    updateCurve();
  };
}
function resetExtra(key){
  if(key==="category"){
    eta.value="100";curveKind.value="category";$("score").value="all";updateCurve(true);
  }else if(key==="fit"){
    statistic.value="infit";$("facet").value="all";level.value="all";fitOptions();updateFit();
  }else{
    $("rater").value=String(raters.length-1);$("reference").value="0";
    for(const input of [$("rater"),$("reference")])input.dataset.last=input.value;
    updateSeverity();
  }
}
for(const form of document.querySelectorAll(".tools")){
  form.hidden=false;
  const reset=form.querySelector("button");
  reset.onclick=()=>{syncPalette("viridis");draw();resetExtra(reset.dataset.reset);updateCurve()};
  resetExtra(reset.dataset.reset);
}

// A narrow legend needs two rows. Switch renderings without changing the
// selected level, net predictor or calibration, including after printing.
let compact=false;
function layoutCharts(useCompact){
  if(compact===useCompact)return;
  compact=useCompact;
  for(const [key,original] of wide){
    const container=$("plot-"+key);
    if(compact)container.innerHTML=series.compact[key];
    else container.replaceChildren(original.cloneNode(true));
    container.closest(".graph").classList.toggle("compact",compact);
  }
  installPoints();
  syncPalette($("palette").value);
  updateCurve();updateFit();updateSeverity();
}
narrow.addEventListener("change",()=>layoutCharts(narrow.matches));
window.addEventListener("beforeprint",()=>layoutCharts(false));
window.addEventListener("afterprint",()=>layoutCharts(narrow.matches));
layoutCharts(narrow.matches);

function route(){
  const hash=location.hash.slice(1);
  const target=$(hash);
  const page=target?.closest("article")||$(hash==="top"?active:"wright");
  active=page.id;
  for(const item of pages)item.hidden=item!==page;
  for(const a of $("figures").querySelectorAll("a")){
    if(a.hash==="#"+active)a.setAttribute("aria-current","page");
    else a.removeAttribute("aria-current");
  }
  const prefix=active==="wright"?"":active+"-";
  $("method-link").href="#"+prefix+"methods";
  $("estimate-link").href="#"+prefix+"estimates";
  $("estimate-link").textContent=active==="category"?"Predictions":"Estimates";
  document.title=page.querySelector("h1").textContent+" | mfrmpy";
  if(hash===prefix+"estimates")target.querySelector("details").open=true;
  if(hash===prefix+"methods"||hash===prefix+"estimates")target.scrollIntoView();
  else window.scrollTo(0,0);
  if(active==="wright")alignAxis();
}
document.documentElement.classList.add("interactive");
window.addEventListener("hashchange",route);
document.querySelector("footer a").onclick=e=>{
  e.preventDefault();
  if(location.hash==="#"+active)route();
  else location.hash=active;
};
$("estimate-link").onclick=()=>$(active).querySelector("details").open=true;
$("download").onclick=()=>{
  if(active==="wright"){saveWright();return}
  const key=active==="fit"?statistic.value:active==="category"?curveKind.value:"severity";
  const svg=chartIn(key).cloneNode(true);
  for(const node of svg.querySelectorAll("[data-ink], [role=button]")){
    for(const attr of ["data-ink","role","tabindex","aria-pressed","aria-label"])node.removeAttribute(attr);
  }
  const readout=$(active).querySelector(".readout");
  const note=[...readout.querySelectorAll("h2,tr,p")].map(n=>[...n.cells||[]].map(c=>c.textContent).join(" ")||n.textContent).join(". ");
  saveDiagram(svg,key+"-"+$("palette").value,$(active+"-caption").textContent+" "+note);
};
route();
