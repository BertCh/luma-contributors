import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{a as t,i as n,n as r,o as i,r as a,t as o}from"./landscape-CGOzFU2C.js";import{d as s,n as c}from"./construction-snapshot-DoJVhTks.js";import{a as l}from"./graph-chunk-dispatch-DLy3DHz3.js";import{t as u}from"./gpu-raster-patch-metrics-Cc3y2r-5.js";import{a as d,i as f}from"./patch-labels-BHuV5y_K.js";import{t as p}from"./wgsl-kernel-nodes-fscJqtt3.js";import{a as m,p as h,u as g}from"./recipe-utils-DY_eMIKQ.js";import{o as _}from"./sorted-segment-sums-CXGMYNg_.js";import{t as v}from"./gpu-reduction-3lRYdrui.js";import{C as y,O as b,_ as x,j as S}from"./gpu-contributor-utils-OuVhDNj4.js";import{n as C}from"./define-run-CmSjKmXo.js";import{B as w}from"./pointer-overlay-BrluZLp7.js";import{t as T}from"./land-cover-BPhuhVkD.js";import{t as E}from"./readout-CxDHoRA7.js";import{Ja as D}from"./entry-preview-BpX85BBF.js";function O(e,t){let{id:n,width:r,height:i,classCount:a,cellSize:o,patches:c,patchClasses:l}=t,h=l.length,g=s(e,`${n}-dense-labels`,`uint32`,r*i),_=s(e,`${n}-pixel-counts`,`uint32`,h),v=s(e,`${n}-perimeters`,`float32`,h),y=s(e,`${n}-patch-like-sides`,`uint32`,h),b=s(e,`${n}-class-cells`,`uint32`,a),x=s(e,`${n}-class-like-sides`,`uint32`,a),S=t.countBackground===!1?s(e,`${n}-perimeter-sides`,`uint32x2`,h):void 0;e.add(m(e,{id:`${n}-dense-labels`,operation:n,invocationCount:r*i,bindings:[{name:`patches`,view:c,type:`u32`,access:`read`},{name:`labels`,view:g,type:`u32`,access:`read_write`}],body:`let owner=patches[patchesOffset+index];
labels[labelsOffset+index]=select(0u,owner+1u,owner<${h}u);`})),e.add(new u({id:`${n}-raster-patches`,grid:{width:r,height:i,pixelInterpretation:`area`,affine:[o[0],0,0,0,o[1],0]},labels:g,countRasterBorder:t.countBoundary,output:{pixelCounts:_,...S?{}:{perimeters:v}}}).getCommandNodes(e));for(let[r,i]of[[`patch-like-sides`,y],[`class-cells`,b],[`class-like-sides`,x],[`class-adjacency`,t.classAdjacency],...S?[[`perimeter-sides`,S]]:[]])e.add(p(e,{id:`${n}-${r}-clear`,operation:n,view:i,type:`u32`,value:`0u`}));return e.add(m(e,{id:`${n}-raster-side-counts`,operation:n,invocationCount:d(r,i),bindings:[{name:`keys`,view:g,type:`u32`,access:`read`},{name:`classes`,view:l,type:`u32`,access:`read`},{name:`patchLikeSides`,view:y,type:`atomic<u32>`,access:`read_write`},{name:`classCells`,view:b,type:`atomic<u32>`,access:`read_write`},{name:`classLikeSides`,view:x,type:`atomic<u32>`,access:`read_write`},{name:`adjacency`,view:t.classAdjacency,type:`atomic<u32>`,access:`read_write`},...S?[{name:`perimeterSides`,view:S,type:`atomic<u32>`,access:`read_write`}]:[]],declarations:`const WIDTH:u32=${r}u;
fn getClass(key:u32)->u32 {
  if(key==0u){return 0xffffffffu;}
  let category=classes[classesOffset+key-1u];
  return select(category,0xffffffffu,category==${t.backgroundClass??4294967295}u);
}`,body:f(r,{declareRunState:`var likeSides=0u;var sides=vec2<u32>(0u);`,onRunStart:`likeSides=0u;sides=vec2<u32>(0u);`,onPixel:`let category=getClass(key);
let directions=array<vec2<i32>,4>(vec2<i32>(-1,0),vec2<i32>(1,0),vec2<i32>(0,-1),vec2<i32>(0,1));
for(var direction=0u;direction<4u;direction++){
  let adjacent=vec2<i32>(i32(column),i32(row))+directions[direction];
  let exterior=any(adjacent < vec2<i32>(0))||adjacent.x>=${r}||adjacent.y>=${i};
  var neighbor=0u;
  if(!exterior){neighbor=keys[keysOffset+u32(adjacent.y)*WIDTH+u32(adjacent.x)];}
  let neighborClass=getClass(neighbor);
  likeSides+=u32(neighborClass==category);
  if(category<${a}u&&neighborClass<${a}u&&neighborClass!=category){
    atomicAdd(&adjacency[adjacencyOffset+category*${a}u+neighborClass],1u);
  }
  ${S?`let countContact=select(neighborClass<${a}u,${t.countBoundary!==!1},exterior);
  if(neighbor!=key&&countContact){sides[select(1u,0u,direction<2u)]+=1u;}`:``}
}`,onRun:`let owner=runKey-1u;
atomicAdd(&patchLikeSides[patchLikeSidesOffset+owner],likeSides);
let category=getClass(runKey);
if(category<${a}u){
  atomicAdd(&classCells[classCellsOffset+category],runEnd-runStart);
  atomicAdd(&classLikeSides[classLikeSidesOffset+category],likeSides);
  atomicAdd(&adjacency[adjacencyOffset+category*${a}u+category],likeSides);
}
${S?`atomicAdd(&perimeterSides[perimeterSidesOffset+2u*owner],sides.x);
atomicAdd(&perimeterSides[perimeterSidesOffset+2u*owner+1u],sides.y);`:``}`})})),e.add(m(e,{id:`${n}-patch-summary`,operation:n,invocationCount:h,bindings:[{name:`pixelCounts`,view:_,type:`u32`,access:`read`},{name:`patchLikeSides`,view:y,type:`u32`,access:`read`},...S?[{name:`perimeterSides`,view:S,type:`u32`,access:`read`}]:[{name:`perimeters`,view:v,type:`f32`,access:`read`}],{name:`output`,view:t.patchMetrics,type:`f32`,access:`read_write`}],body:`let cells=pixelCounts[pixelCountsOffset+index];
let perimeter=${S?`f32(perimeterSides[perimeterSidesOffset+2u*index])*${o[1]}+f32(perimeterSides[perimeterSidesOffset+2u*index+1u])*${o[0]}`:`perimeters[perimetersOffset+index]`};
output[outputOffset+4u*index]=f32(cells)*${o[0]*o[1]};
output[outputOffset+4u*index+1u]=perimeter;
output[outputOffset+4u*index+2u]=f32(cells);
output[outputOffset+4u*index+3u]=f32(patchLikeSides[patchLikeSidesOffset+index]);`})),{classCells:b,classLikeSides:x}}var k=1073741823;function A(o,u){let d=n(o,u.id??`landscape-metrics`,u),f=c(d,[`id`,`patches`,`denseLabels`,`patchClasses`,`width`,`height`,`classCount`,`cellSize`,`connectivity`,`reconcilePatches`,`countBoundary`,`countBackground`,`backgroundClass`,`contagionWeighting`,`output`]),p=f.id??`landscape-metrics`;e(p,f.contagionWeighting===void 0||f.contagionWeighting===`area`||f.contagionWeighting===`adjacency`,`contagionWeighting must be 'area' or 'adjacency'`),S(f.patches,[`uint32`],`${p} patches`),S(f.patchClasses,[`uint32`],`${p} patchClasses`),l(o,p,{patches:f.patches,patchClasses:f.patchClasses});let{width:C,height:w,classCount:T,cellSize:E}=f,D=C*w,A=f.patchClasses.length;e(p,Number.isSafeInteger(C)&&C>0&&Number.isSafeInteger(w)&&w>0,`width and height must be positive integers`),e(p,f.patches.length===D,`patches must have width times height rows`),e(p,A>0,`patchClasses must have at least 1 row`),x(p,`classCount`,T,1,256),e(p,E.length===2&&E.every(e=>Number.isFinite(Math.fround(e))&&Math.fround(e)>0),`cellSize must have 2 positive finite float32 entries`),e(p,f.connectivity===4||f.connectivity===8,`connectivity must be 4 or 8`),b(p,`width times height`,D,k),y(o.device,p,`raster labels`,D*4,`reduce the raster size`),y(o.device,p,`patch metrics`,A*16,`reduce the patch count`);let j=c(f.output??{},[`patchMetrics`,`classMetrics`,`classAdjacency`,`aggregation`,`landscape`,`landscapeAggregation`,`landscapeCohesion`,`reconciledPatches`,`patchParents`]);h(o,p,[f.patches,f.patchClasses],Object.values(j??{}));for(let[e,t,n]of[[`patchMetrics`,`float32x4`,A],[`classMetrics`,`float32x4`,T],[`classAdjacency`,`uint32`,T*T],[`aggregation`,`float32`,T],[`landscape`,`float32x4`,1],[`landscapeAggregation`,`float32`,1],[`landscapeCohesion`,`float32`,1],[`reconciledPatches`,`uint32`,D],[`patchParents`,`uint32`,A]]){let r=j[e];r&&g(o,`${p} output.${e}`,t,n,r)}l(o,p,j),i(o,p,f,Object.values(j));let M=a(o,p,f),N=f.reconcilePatches?r(o,{...f,patches:M,id:p,output:{patches:j?.reconciledPatches,parents:j?.patchParents}}):void 0,P=N?.patches??M,F=g(o,`${p}-patches`,`float32x4`,A,j?.patchMetrics),I=g(o,`${p}-classes`,`float32x4`,T,j?.classMetrics),L=g(o,`${p}-adjacency`,`uint32`,T*T,j?.classAdjacency),R=g(o,`${p}-aggregation`,`float32`,T,j?.aggregation),z=g(o,`${p}-landscape`,`float32x4`,1,j?.landscape),B=g(o,`${p}-landscape-aggregation`,`float32`,1,j?.landscapeAggregation),V=g(o,`${p}-landscape-cohesion`,`float32`,1,j?.landscapeCohesion),{classCells:H,classLikeSides:U}=O(o,{...f,id:p,patches:P,patchMetrics:F,classAdjacency:L}),W=s(o,`${p}-valid-cell-count`,`uint32`,1);o.add(new v({id:`${p}-valid-cell-count`,input:H,output:W,operation:`sum`}).getCommandNodes(o));let G=s(o,`${p}-class-keys`,`uint32`,A),K=[`perimeter`,`squared-area`,`weighted-perimeter`].map(e=>({name:e,contributions:s(o,`${p}-class-${e}-terms`,`float32`,A),output:s(o,`${p}-class-${e}-sums`,`float32`,T)}));o.add(m(o,{id:`${p}-class-terms`,operation:p,invocationCount:A,bindings:[{name:`patches`,view:F,type:`f32`,access:`read`},{name:`classes`,view:f.patchClasses,type:`u32`,access:`read`},{name:`keys`,view:G,type:`u32`,access:`read_write`},...K.map((e,t)=>({name:`terms${t}`,view:e.contributions,type:`f32`,access:`read_write`}))],body:`let category=classes[classesOffset+index];
keys[keysOffset+index]=select(category,0xffffffffu,category==${f.backgroundClass??4294967295}u);
let area=patches[patchesOffset+4u*index];
let perimeter=patches[patchesOffset+4u*index+1u];
let cells=patches[patchesOffset+4u*index+2u];
terms0[terms0Offset+index]=perimeter;
terms1[terms1Offset+index]=area*area;
terms2[terms2Offset+index]=perimeter*sqrt(cells);`})),o.add(_(o,{id:`${p}-class-sums`,operation:p,segmentCount:T,segmentKeys:G,reductions:K})),o.add(m(o,{id:`${p}-class-summary`,operation:p,invocationCount:T,declarations:`
fn writeOutput(row:u32,value:vec4<f32>){output[outputOffset+row*4u+0u]=value[0u];output[outputOffset+row*4u+1u]=value[1u];output[outputOffset+row*4u+2u]=value[2u];output[outputOffset+row*4u+3u]=value[3u];}
`,bindings:[{name:`classCells`,view:H,type:`u32`,access:`read`},{name:`classLikeSides`,view:U,type:`u32`,access:`read`},{name:`totalCellCount`,view:W,type:`u32`,access:`read`},...K.map((e,t)=>({name:`sums${t}`,view:e.output,type:`f32`,access:`read`})),{name:`output`,view:I,type:`f32`,access:`read_write`},{name:`aggregation`,view:R,type:`f32`,access:`read_write`}],body:`let cells=classCells[classCellsOffset+index];
let likeSides=classLikeSides[classLikeSidesOffset+index];
let totalCells=totalCellCount[totalCellCountOffset];
let area=f32(cells)*${E[0]*E[1]};
let perimeter=sums0[sums0Offset+index];
let squaredArea=sums1[sums1Offset+index];
let weightedPerimeter=sums2[sums2Offset+index];
let missing=bitcast<f32>(0x7fc00000u | (index & 0u));var cohesion=missing;var mesh=missing;
if(totalCells>0u){mesh=squaredArea/(f32(totalCells)*${E[0]*E[1]});}
if(weightedPerimeter>0.0&&totalCells>1u){cohesion=100.0*(1.0-perimeter/weightedPerimeter)/(1.0-inverseSqrt(f32(totalCells)));}
var side=min(u32(sqrt(f32(cells))),65535u);
while(side*side>cells){side-=1u;}
while(side<65535u&&(side+1u)*(side+1u)<=cells){side+=1u;}
let remainder=cells-side*side;
var shortfall=0u;if(remainder>0u){shortfall=select(2u,1u,remainder<=side);}
let maximum=2.0*f32(cells-side)-f32(shortfall);
var aggregate=missing;if(maximum>0.0){aggregate=100.0*f32(likeSides)/(2.0*maximum);}
writeOutput(index,vec4<f32>(area,perimeter,mesh,cohesion));aggregation[aggregationOffset+index]=aggregate;`})),o.add(m(o,{id:`${p}-landscape-summary`,operation:p,invocationCount:1,declarations:`
fn readClasses(row:u32)->vec4<f32>{return vec4<f32>(classes[classesOffset+row*4u+0u],classes[classesOffset+row*4u+1u],classes[classesOffset+row*4u+2u],classes[classesOffset+row*4u+3u]);}
fn readOutput(row:u32)->vec4<f32>{return vec4<f32>(output[outputOffset+row*4u+0u],output[outputOffset+row*4u+1u],output[outputOffset+row*4u+2u],output[outputOffset+row*4u+3u]);}
fn writeOutput(row:u32,value:vec4<f32>){output[outputOffset+row*4u+0u]=value[0u];output[outputOffset+row*4u+1u]=value[1u];output[outputOffset+row*4u+2u]=value[2u];output[outputOffset+row*4u+3u]=value[3u];}
`,bindings:[{name:`classes`,view:I,type:`f32`,access:`read`},{name:`adjacency`,view:L,type:`u32`,access:`read`},{name:`output`,view:z,type:`f32`,access:`read_write`}],body:`var area=0.0;var mesh=0.0;var present=0.0;
for(var category=0u;category<${T}u;category++){let values=readClasses(category);area+=values.x;mesh+=values.z;present+=f32(values.x>0.0);}
var entropy=0.0;var adjacencyComplete=true;var totalAdjacency=0.0;for(var pair=0u;pair<${T*T}u;pair++){totalAdjacency+=f32(adjacency[adjacencyOffset+pair]);}
for(var sourceClass=0u;sourceClass<${T}u;sourceClass++){
 var total=0.0;for(var targetClass=0u;targetClass<${T}u;targetClass++){total+=f32(adjacency[adjacencyOffset+sourceClass*${T}u+targetClass]);}
 let proportion=readClasses(sourceClass).x/area;
 if(proportion>0.0&&total==0.0){adjacencyComplete=false;}
 for(var targetClass=0u;targetClass<${T}u;targetClass++){let probability=${f.contagionWeighting===`adjacency`?`f32(adjacency[adjacencyOffset+sourceClass*`+T+`u+targetClass])/totalAdjacency`:`proportion*f32(adjacency[adjacencyOffset+sourceClass*`+T+`u+targetClass])/total`};if(probability>0.0){entropy+=probability*log(probability);}}
}
var contagion=bitcast<f32>(0x7fc00000u | (index & 0u));if(present>1.0&&adjacencyComplete){contagion=100.0*(1.0+entropy/(2.0*log(present)));}
writeOutput(0u,vec4<f32>(contagion,mesh,area,present));`}));let q=s(o,`${p}-cell-terms`,`float32`,A),J=s(o,`${p}-perimeter-terms`,`float32`,A),Y=s(o,`${p}-weighted-terms`,`float32`,A),X=s(o,`${p}-cell-total`,`float32`,1),Z=s(o,`${p}-perimeter-total`,`float32`,1),Q=s(o,`${p}-weighted-total`,`float32`,1);o.add(m(o,{id:`${p}-landscape-patch-terms`,operation:p,invocationCount:A,bindings:[{name:`patches`,view:F,type:`f32`,access:`read`},{name:`patchClasses`,view:f.patchClasses,type:`u32`,access:`read`},{name:`cellTerms`,view:q,type:`f32`,access:`read_write`},{name:`perimeterTerms`,view:J,type:`f32`,access:`read_write`},{name:`weightedTerms`,view:Y,type:`f32`,access:`read_write`}],body:`let category=patchClasses[patchClassesOffset+index];
let counted=category<${T}u&&category!=${f.backgroundClass??4294967295}u;
let patchCells=patches[patchesOffset+4u*index+2u];
let patchPerimeter=patches[patchesOffset+4u*index+1u];
cellTerms[cellTermsOffset+index]=select(0.0,patchCells,counted);
perimeterTerms[perimeterTermsOffset+index]=select(0.0,patchPerimeter,counted);
weightedTerms[weightedTermsOffset+index]=select(0.0,patchPerimeter*sqrt(patchCells),counted);`}));for(let[e,t,n]of[[`cells`,q,X],[`perimeter`,J,Z],[`weighted-perimeter`,Y,Q]])o.add(new v({id:`${p}-landscape-${e}-sum`,input:t,output:n,operation:`sum`}).getCommandNodes(o));return o.add(m(o,{id:`${p}-landscape-aggregation-cohesion`,operation:p,invocationCount:1,bindings:[{name:`cellTotal`,view:X,type:`f32`,access:`read`},{name:`perimeterTotal`,view:Z,type:`f32`,access:`read`},{name:`weightedTotal`,view:Q,type:`f32`,access:`read`},{name:`classes`,view:I,type:`f32`,access:`read`},{name:`aggregation`,view:R,type:`f32`,access:`read`},{name:`landscapeAggregation`,view:B,type:`f32`,access:`read_write`},{name:`landscapeCohesion`,view:V,type:`f32`,access:`read_write`}],body:`let cells=cellTotal[cellTotalOffset];
let perimeter=perimeterTotal[perimeterTotalOffset];
let weightedPerimeter=weightedTotal[weightedTotalOffset];
var weightedAggregation=0.0;
var area=0.0;
for(var category=0u;category<${T}u;category++){
  let classArea=classes[classesOffset+4u*category];
  let aggregate=aggregation[aggregationOffset+category];
  area+=classArea;
  // The pinned landscapemetrics landscape convention omits undefined single-cell class indices.
  if(classArea>0.0&&aggregate>=0.0){weightedAggregation+=classArea*aggregate;}
}
let missing=bitcast<f32>(0x7fc00000u | (index & 0u));
var aggregate=missing;
var cohesion=missing;
if(area>0.0){aggregate=weightedAggregation/area;}
if(cells>1.0&&weightedPerimeter>0.0){cohesion=100.0*(1.0-perimeter/weightedPerimeter)/(1.0-inverseSqrt(cells));}
landscapeAggregation[landscapeAggregationOffset]=aggregate;
landscapeCohesion[landscapeCohesionOffset]=cohesion;`})),t(o,p,f,[F,I,L,R,z,B,V,...N?[N.patches,N.parents]:[]]),{inputStatus:f.denseLabels?.status,outputs:{patchMetrics:F,classMetrics:I,classAdjacency:L,aggregation:R,landscape:z,landscapeAggregation:B,landscapeCohesion:V},provenance:{patches:M,denseLabels:f.denseLabels,reconciledPatches:N?.patches,patchParents:N?.parents,patchClasses:f.patchClasses,connectivity:f.connectivity,adjacency:4,cellSize:E,countBoundary:f.countBoundary!==!1,countBackground:f.countBackground!==!1,backgroundClass:f.backgroundClass,contagionWeighting:f.contagionWeighting??`area`}}}var j=64,M=36,N=C({parameters:D,caption:`Class adjacency and aggregation of the Hyde Park WorldCover landscape.`,createInputs:async()=>({...await T(),focus:{buffer:null,className:-1}}),build(e,{getCoverClass:t},n){let r=o(t,j,M,n.grain,n.classCount),i=A(e.graph,{patches:e.upload(`patches`,`uint32`,r.patches).view,patchClasses:e.upload(`patch-classes`,`uint32`,r.patchClasses).view,width:j,height:M,classCount:n.classCount,cellSize:[r.cellSizeMeters,r.cellSizeMeters],connectivity:4});return{outputs:{classValues:r.classes,highlight:e.allocate(`highlight`,`uint32`,r.classes.length),classes:e.upload(`classes`,`uint32`,r.classes),adjacency:E(e,`adjacency`,i.outputs.classAdjacency),aggregation:E(e,`aggregation`,i.outputs.aggregation)},update:()=>void 0}},rebuildOn:[`classCount`,`grain`],interaction:{kind:`probe`,hint:`hover a class`,rest:[.5,.5],resolve(e,{inputs:t,outputs:n,world:r,peek:i}){let a=w(j,M,[0,0,r.width,r.height],e.x,e.y),o=n.classValues[a.index];(t.focus.buffer!==n.highlight||t.focus.className!==o)&&(t.focus={buffer:n.highlight,className:o},n.highlight.write(Uint32Array.from(n.classValues,e=>e===o?e:4294967295)));let s=i(n.aggregation);return{glyphs:[{shape:`crosshair`,at:[e.x,e.y]}],readout:`class ${o} · aggregation ${s?s[o].toFixed(2):`...`}`}}},draw:({outputs:e})=>[{layer:`raster`,values:e.classes,columns:j,rows:M,alpha:.4},{layer:`raster`,values:e.highlight,columns:j,rows:M},{layer:`chart`,kind:`bars`,values:e.adjacency,ramp:`sequential`,rectangle:[.04,.05,.48,.34]},{layer:`chart`,kind:`bars`,values:e.aggregation,ramp:`sequential`,rectangle:[.56,.05,.96,.34]}]});export{N as default};