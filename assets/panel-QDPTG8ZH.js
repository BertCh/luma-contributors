import{s as e}from"./wgsl-kernel-nodes-fscJqtt3.js";import{d as t}from"./construction-snapshot-DoJVhTks.js";import{n}from"./define-run-CmSjKmXo.js";import{C as r,_ as i}from"./gpu-contributor-utils-OuVhDNj4.js";import{a}from"./graph-chunk-dispatch-DLy3DHz3.js";import{r as o}from"./wgsl-common-BKrfDSni.js";import{t as s}from"./addition-rounding-error-wgsl-JFCqC7qh.js";import{t as c}from"./rounded-difference-wgsl-DgXXQtNj.js";import{t as l}from"./multiplication-rounding-error-wgsl-P721A62W.js";import{i as u}from"./regression-row-tiles-DVPh92kO.js";import{a as d,l as f}from"./pointer-overlay-BrluZLp7.js";import{t as p}from"./kernel-Cm8qeQQI.js";import{_ as m,c as h,d as g,f as _,i as v,l as y,r as b,s as x,u as S,v as C}from"./regression-Dh9q1Z7f.js";var w=`${c}
${s}
${l}
fn addPanelCenters(first: vec2<f32>, second: vec2<f32>) -> vec2<f32> {
  let high = first.x + second.x;
  let low = first.y + second.y + getAdditionRoundingError(first.x, second.x, high);
  let combined = high + low;
  return vec2<f32>(combined, getAdditionRoundingError(high, low, combined));
}`;function T(e,t,n,r=`unit`){let{tileCount:i}=u(r===`time`?e:t),a=(r===`time`?t:e)*(n+1);return{partialLength:a*i*2,meanLength:a*2+1,tileCount:i}}function E(n,s){let{entityCount:c,periodCount:l,predictorCount:d,id:f}=s,p=s.effects===`time`,m=p?l:c,h=p?c:l,{partialLength:g,meanLength:_,tileCount:v}=T(c,l,d,s.effects);a(n,f,{predictors:s.predictors,response:s.response,overflow:s.overflow,outputPredictors:s.output.predictors,outputResponse:s.output.response,outputMeans:s.output.means});let{tileRowCount:y}=u(h),b=2**-Math.ceil(Math.log2(h)),x=h*b;for(let[e,t]of[[`panel mean partials`,g],[`panel means`,_]])r(n.device,f,e,t*4,`reduce panel dimensions`);let S=t(n,`${f}-mean-partials`,`float32`,g);s.output.means&&i(f,`output.means.length`,s.output.means.length,_,_);let C=s.output.means??t(n,`${f}-means`,`float32`,_),E=[{name:`sourcePredictors`,view:s.predictors,type:`f32`,access:`read`},{name:`sourceResponse`,view:s.response,type:`f32`,access:`read`}],D=`${w}
fn readPanelValue(entity: u32, period: u32, component: u32) -> f32 {
  let row = ${p?`entity * ${c}u + period`:`period * ${c}u + entity`};
  if (component == 0u) { return sourceResponse[sourceResponseOffset + row]; }
  return sourcePredictors[sourcePredictorsOffset + row * ${d}u + component - 1u];
}`;return[e(n,{id:`${f}-mean-initialize`,operation:`GPUSpatialPanelErrorMaximumLikelihood`,variant:`within-mean-initialize`,invocationCount:1,bindings:[{name:`means`,view:C,type:`f32`,access:`read_write`}],body:`means[meansOffset + ${_-1}u] = 0.0;`}),e(n,{id:`${f}-mean-tiles`,operation:`GPUSpatialPanelErrorMaximumLikelihood`,variant:`within-mean-tiles`,invocationCount:g/2,workgroupSize:64,bindings:[...E,{name:`means`,view:C,type:`f32`,access:`read`},{name:`partial`,view:S,type:`f32`,access:`read_write`}],declarations:D,body:`let tile = index % ${v}u;
let column = index / ${v}u;
let entity = column / ${d+1}u;
let component = column % ${d+1}u;
let runtimeZero = bitcast<u32>(means[meansOffset + ${_-1}u]);
var total = vec2<f32>(0.0);
for (var period = tile * ${y}u; period < min((tile + 1u) * ${y}u, ${h}u); period++) {
  let value = getRoundedDifference(readPanelValue(entity, period, component) * ${b}, 0.0, runtimeZero);
  total = addPanelCenters(total, vec2<f32>(value, 0.0));
}
partial[partialOffset + index * 2u] = total.x;
partial[partialOffset + index * 2u + 1u] = total.y;`}),e(n,{id:`${f}-mean-merge`,operation:`GPUSpatialPanelErrorMaximumLikelihood`,variant:`within-mean-merge`,invocationCount:(_-1)/2,workgroupSize:64,bindings:[{name:`partial`,view:S,type:`f32`,access:`read`},{name:`means`,view:C,type:`f32`,access:`read_write`}],declarations:w,body:`var levels: array<vec2<f32>, 32>;
var depth = 0u;
for (var tile = 0u; tile < ${v}u; tile++) {
  let start = partialOffset + (index * ${v}u + tile) * 2u;
  var centerBlock = vec2<f32>(partial[start], partial[start + 1u]);
  var carry = tile;
  for (var level = 0u; level < 32u; level++) {
    if ((carry & 1u) == 0u) { break; }
    depth--;
    centerBlock = addPanelCenters(levels[depth], centerBlock);
    carry >>= 1u;
  }
  levels[depth] = centerBlock;
  depth++;
}
var total = vec2<f32>(0.0);
for (var level = 0u; level < 32u; level++) {
  if (depth == 0u) { break; }
  depth--;
  total = addPanelCenters(levels[depth], total);
}
let high = total.x / ${x};
let product = high * ${x};
let runtimeZero = bitcast<u32>(means[meansOffset + ${_-1}u]);
let remainder = getRoundedDifference(total.x, product, runtimeZero)
  - getMultiplicationRoundingError(high, ${x}, product) + total.y;
means[meansOffset + index * 2u] = high;
means[meansOffset + index * 2u + 1u] = remainder / ${x};`}),e(n,{id:`${f}-within`,operation:`GPUSpatialPanelErrorMaximumLikelihood`,variant:p?`time-demean`:`unit-demean`,invocationCount:m*h,workgroupSize:64,bindings:[...E,{name:`means`,view:C,type:`f32`,access:`read`},{name:`predictors`,view:s.output.predictors,type:`f32`,access:`read_write`},{name:`response`,view:s.output.response,type:`f32`,access:`read_write`},...s.overflow?[{name:`overflow`,view:s.overflow,type:`u32`,access:`read`}]:[]],declarations:`${D}\n${o}`,body:`let entity = ${p?`index / ${c}u`:`index % ${c}u`};
let period = ${p?`index % ${c}u`:`index / ${c}u`};
let runtimeZero = bitcast<u32>(means[meansOffset + ${_-1}u]);
for (var component = 0u; component < ${d+1}u; component++) {
  let center = meansOffset + (entity * ${d+1}u + component) * 2u;
  let spread = getRoundedDifference(readPanelValue(entity, period, component), means[center], runtimeZero);
  let centered = getRoundedDifference(spread, means[center + 1u], runtimeZero);
  if (component == 0u) { response[responseOffset + index] = centered; }
  else { predictors[predictorsOffset + index * ${d}u + component - 1u] = centered; }
}
${s.overflow?`if (overflow[overflowOffset] != 0u) { response[responseOffset + index] = getNaN(); }`:``}`})]}function D(e,t){let n=e.tracts.count,r=new Float32Array(t*n*2);for(let i=0;i<t;i++)for(let t=0;t<n;t++){let a=.35*e.normals[(t*5+i*11)%n],o=(i*n+t)*2;r[o]=e.predictors[t*2]+a;let s=.35*e.normals[(t*3+i*7+1)%n];r[o+1]=e.predictors[t*2+1]+s}return r}function O(e){return n({parameters:e.parameters,caption:e.caption,rebuildOn:e.rebuildOn,interaction:d(e.parameters,{kind:`time`,hint:`step through periods`,x:`period`,decorate:(t,n,{outputs:r,peek:i,world:a})=>{let o=e.parameters.find(e=>e.id===`period`),s=i(r.panel.estimates),c=Array.from({length:6},(e,n)=>{let r=o?f(o,n+1)*a.width:0,i=n+1===t.period;return{shape:`line`,from:[r,.02*a.height],to:[r,(i?.08:.045)*a.height]}}),l=e.process===`lag`?`rho`:`lambda`;return{glyphs:c,readout:`period ${t.period} of 6 · ${l} ${s?s[3].toFixed(2):`-`} (true ${t.strength})`}}}),createInputs:({random:e,world:t})=>{let n=y(e,t,5);return{inputs:n,panelPredictors:D(n,6)}},build(t,{inputs:n,panelPredictors:r},i){let a=n.tracts.count,o=a*6,s=C(t,n.weights),c=t.upload(`predictors`,`float32`,r),l=t.allocate(`response`,`float32`,o),u=t.allocate(`residuals`,`float32`,o),d=e.addOperation({builder:t,values:i,weights:s.input,predictors:c,response:l,entityCount:a,periodCount:6,residuals:u}),f=t.allocate(`period-index`,`uint32`,1),g=t.allocate(`period-residuals`,`float32`,a);p(t,{id:`period-residuals`,invocationCount:a,bindings:[{name:`residuals`,buffer:u,access:`read`},{name:`periodIndex`,buffer:f,access:`read`},{name:`shown`,buffer:g,access:`read_write`}],declarations:`const ENTITY_COUNT: u32 = ${a}u;`,body:`shown[shownOffset + index] = residuals[residualsOffset + periodIndex[periodIndexOffset] * ENTITY_COUNT + index];`});let _=h(t,d.source,d.columnCount,d.truthOf(0),d.truthOf(0).length===4?e.process===`lag`?v:b:void 0);return{outputs:{mesh:m(t,n),residuals:g,panel:_},update:t=>{f.write(Uint32Array.of(Math.max(0,Math.min(6,t.period)-1)));let i=t.strength,s=t.unitEffects??0,c=Float32Array.from({length:a},(e,t)=>s*(n.tracts.values[t]-.5)*3),u=new Float32Array(o);for(let o=0;o<6;o++){let s={...n,predictors:r.subarray(o*a*2,(o+1)*a*2),normals:n.normals.map((e,t)=>n.normals[(t+o*17)%a])},l=S(s,{noise:t.noise??.4,...e.process===`lag`?{lagRho:i}:{errorLambda:i},coefficients:e=>{let t=c[e];return[x[0]+t,x[1],x[2]]}});u.set(l,o*a)}l.write(u),_.truth.write(Float32Array.from(d.truthOf(i)))}}},draw:({inputs:e,outputs:t,world:n,theme:r})=>[..._(e.inputs,t.mesh,t.residuals),...g(t.panel,{world:n,ink:r.ink})]})}export{E as n,T as r,O as t};