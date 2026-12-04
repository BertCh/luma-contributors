import{t as e}from"./regression-output-dispatches-BS2cuspK.js";import{n as t}from"./construction-snapshot-DoJVhTks.js";import{i as n}from"./spatial-likelihood-allocations-tqj8KK4u.js";import{a as r}from"./graph-chunk-dispatch-DLy3DHz3.js";import{s as i}from"./wgsl-kernel-nodes-fscJqtt3.js";import{p as a,r as o,u as s}from"./wgsl-common-BKrfDSni.js";import{D as c,N as l,_ as u,f as d,j as f,w as p}from"./gpu-contributor-utils-OuVhDNj4.js";import{n as m,r as h}from"./spatial-regression-solve-BI7Ti-Za.js";import{n as g,t as _}from"./regime-moments-BxXxrX4G.js";import{t as v}from"./regression-row-tiles-DVPh92kO.js";import{t as y}from"./rounded-difference-wgsl-DgXXQtNj.js";import{n as b,t as x}from"./centered-regression-prediction-pXjnms-4.js";import{n as S}from"./define-run-CmSjKmXo.js";import{ki as C}from"./entry-preview-BpX85BBF.js";import{_ as w,c as T,d as E,l as D,m as O,s as k,u as A}from"./regression-Dh9q1Z7f.js";import{c as j,r as M}from"./probes-COAb6WT6.js";var N=11,P=4096,F=class{props;id;constructor(n){this.props=n;let r=t(n,[`id`,`predictors`,`predictorCount`,`response`,`regimes`,`regimeCount`,`mask`,`output`]);this.props=Object.freeze({...r,output:t(r.output,[`coefficients`,`fitted`,`status`,`counts`])}),n=this.props,this.id=n.id??`spatial-regime-regression`;let i=n.response.length;u(this.id,`predictorCount`,n.predictorCount,1,N),u(this.id,`regimeCount`,n.regimeCount,1,P),u(this.id,`response rows`,i,1,v);for(let[e,t,r,a]of[[`predictors`,n.predictors,`float32`,i*n.predictorCount],[`response`,n.response,`float32`,i],[`regimes`,n.regimes,`uint32`,i],[`mask`,n.mask,`uint32`,i],[`output.coefficients`,n.output.coefficients,`float32`,n.regimeCount*(n.predictorCount+1)],[`output.fitted`,n.output.fitted,`float32`,i],[`output.status`,n.output.status,`uint32`,n.regimeCount],[`output.counts`,n.output.counts,`uint32`,n.regimeCount]])t&&(f(t,[r],this.id),l(this.id,e,t,a));e(this.id,n.output,[[`coefficients`,`status`,`counts`],{read:[`coefficients`,`status`],write:[`fitted`]}]),p(this.id,Object.values(n.output),[n.predictors,n.response,n.regimes,n.mask])}getCommandNodes(e){let{props:t,id:l}=this,u=t.response.length,f=t.predictorCount;if(r(e,l,{predictors:t.predictors,response:t.response,regimes:t.regimes,mask:t.mask,...t.output}),n(e.device,l,{"regime row sorting and radix/scan scratch":u,"regime offsets":t.regimeCount+1,"regime moments":t.regimeCount*g(f)}),u>d(e.device,4*f))throw Error(`${l}: invalid regime regression shape`);let p=[{name:`predictors`,view:t.predictors,type:`f32`,access:`read`},{name:`response`,view:t.response,type:`f32`,access:`read`},{name:`regimes`,view:t.regimes,type:`u32`,access:`read`},...t.mask?[{name:`mask`,view:t.mask,type:`u32`,access:`read`}]:[]];c(l,e,[...p.map(e=>e.view),...Object.values(t.output)]);let v=`${o}\n${s}
fn included(row: u32) -> bool {
  ${t.mask?`if (mask[maskOffset + row] == 0u) { return false; }`:``}
  if (!isFiniteBits(response[responseOffset + row]) || regimes[regimesOffset + row] >= ${t.regimeCount}u) { return false; }
  for (var column = 0u; column < ${f}u; column++) { if (!isFiniteBits(predictors[predictorsOffset + row * ${f}u + column])) { return false; } }
  return true;
}`,{nodes:S,views:C}=_(e,{id:l,operation:`GPUSpatialRegimeRegression`,predictors:t.predictors,predictorCount:f,response:t.response,regimes:t.regimes,regimeCount:t.regimeCount,mask:t.mask}),w=f+1,T=g(f);return[...S,i(e,{id:`${l}-fit`,operation:`GPUSpatialRegimeRegression`,variant:`fit`,invocationCount:t.regimeCount,bindings:[{name:`segmentOffsets`,view:C.segmentOffsets,type:`u32`,access:`read`},{name:`moments`,view:C.moments,type:`f32`,access:`read`},{name:`coefficients`,view:t.output.coefficients,type:`f32`,access:`read_write`},{name:`status`,view:t.output.status,type:`u32`,access:`read_write`},{name:`counts`,view:t.output.counts,type:`u32`,access:`read_write`}],declarations:`${o}\n${s}\n${a}\n${m(f)}\n${h(f)}
const D: u32 = ${w}u;
${y}
fn momentAt(base: u32, first: u32, second: u32, count: u32) -> f32 {
  let low = min(first, second);
  let high = max(first, second);
  let deviations = base + ${w+w*(w+1)/2}u;
  // Fix the quotient before multiplying: the product of two deviation sums can overflow
  // even when the corrected moment fits in f32. The first segment offset is a runtime zero.
  let secondCorrection = getRoundedDifference(moments[deviations + second] / max(f32(count), 1.0), 0.0, segmentOffsets[segmentOffsetsOffset]);
  return moments[base + D + low * (2u * D - low + 1u) / 2u + (high - low)]
    - moments[deviations + first] * secondCorrection;
}`,body:`let count = segmentOffsets[segmentOffsetsOffset + index + 1u] - segmentOffsets[segmentOffsetsOffset + index];
let base = momentsOffset + index * ${T}u;
counts[countsOffset + index] = count;
for (var column = 0u; column < ${f+1}u; column++) { coefficients[coefficientsOffset + index * ${f+1}u + column] = getNaN(); }
status[statusOffset + index] = 1u; if (count <= ${f}u) { return; }
var matrix: array<f32, ${f*f}>; var right: array<f32, ${f}>;
for (var column = 0u; column < ${f}u; column++) {
  right[column] = momentAt(base, column, ${f}u, count);
  for (var other = 0u; other <= column; other++) { matrix[column * ${f}u + other] = momentAt(base, column, other, count); }
}
let responseMean = moments[base + ${f}u];
status[statusOffset + index] = 2u; if (!choleskyFactorLimited_${f}(&matrix)) { return; }
choleskySolve_${f}(&matrix, &right);
let deviations = base + ${w+w*(w+1)/2}u;
var intercept = responseMean;
var correction = moments[deviations + ${f}u] / f32(count);
let runtimeZero = segmentOffsets[segmentOffsetsOffset];
for (var column = 0u; column < ${f}u; column++) {
  if (!isFiniteBits(right[column])) { return; }
  intercept = getRoundedDifference(intercept, moments[base + column] * right[column], runtimeZero);
  correction -= right[column] * (moments[deviations + column] / f32(count));
}
intercept += correction;
if (!isFiniteBits(intercept)) { return; }
coefficients[coefficientsOffset + index * ${f+1}u] = intercept;
for (var column = 0u; column < ${f}u; column++) { coefficients[coefficientsOffset + index * ${f+1}u + column + 1u] = right[column]; }
status[statusOffset + index] = 0u;`}),i(e,{id:`${l}-predict`,operation:`GPUSpatialRegimeRegression`,variant:`predict`,invocationCount:u,bindings:[...p,{name:`coefficients`,view:t.output.coefficients,type:`f32`,access:`read`},{name:`moments`,view:C.moments,type:`f32`,access:`read`},{name:`segmentOffsets`,view:C.segmentOffsets,type:`u32`,access:`read`},{name:`fitted`,view:t.output.fitted,type:`f32`,access:`read_write`}],declarations:`${v}\n${y}\n${x}`,body:`var value = getNaN();
if (included(index)) {
  let regime = regimes[regimesOffset + index];
  let base = coefficientsOffset + regime * ${f+1}u;
  if (!isFiniteBits(coefficients[base])) { fitted[fittedOffset + index] = value; return; }
  let momentBase = momentsOffset + regime * ${T}u;
  let deviations = momentBase + ${w+w*(w+1)/2}u;
  let count = f32(segmentOffsets[segmentOffsetsOffset + regime + 1u] - segmentOffsets[segmentOffsetsOffset + regime]);
  var correction = moments[deviations + ${f}u] / count;
  for (var column = 0u; column < ${f}u; column++) {
    correction -= coefficients[base + column + 1u] * moments[deviations + column] / count;
  }
  // The first sorted segment starts at zero; reading it keeps differences rounded on Metal.
  ${b({predictorCount:f,predictor:`predictors[predictorsOffset + index * `+f+`u + column]`,mean:`moments[momentBase + column]`,slope:`coefficients[base + column + 1u]`,runtimeZero:`segmentOffsets[segmentOffsetsOffset]`})}
  value = getCenteredRegressionPrediction(moments[momentBase + ${f}u], centeredContribution, correction, segmentOffsets[segmentOffsetsOffset]);
}
fitted[fittedOffset + index] = value;`})]}};function I(e,t){return[k[0]+.6*e*t,k[1]-1.1*e*t,k[2]+.9*e*t]}var L=S({parameters:C,caption:`Fitted values per regime and the per-regime coefficients against the truth.`,createInputs:({random:e,world:t})=>D(e,t),build(e,t,n){let r=t.tracts.count,i=n.regimeCount,a=e=>Math.min(i-1,Math.floor(t.tracts.centers[e*2]/t.mapWidth*i)),o=e.upload(`predictors`,`float32`,t.predictors),s=e.allocate(`response`,`float32`,r),c=e.upload(`regimes`,`uint32`,Uint32Array.from({length:r},(e,t)=>a(t))),l=e.allocate(`coefficients`,`float32`,i*3),u=e.allocate(`fitted`,`float32`,r);e.graph.add(new F({predictors:o.view,predictorCount:2,response:s.view,regimes:c.view,regimeCount:i,output:{coefficients:l.view,fitted:u.view,status:e.allocate(`status`,`uint32`,i).view,counts:e.allocate(`counts`,`uint32`,i).view}}));let d=T(e,l,1,Array.from({length:i*3},()=>0));return{outputs:{mesh:w(e,t),fitted:u,panel:d},update:e=>{s.write(A(t,{noise:e.noise,coefficients:t=>I(a(t),e.contrast)})),d.truth.write(Float32Array.from({length:i*3},(t,n)=>I(Math.floor(n/3),e.contrast)[n%3]))}}},rebuildOn:[`regimeCount`],interaction:{kind:`probe`,hint:`hover a regime`,rest:[.3,.5],resolve(e,{inputs:t,outputs:n,values:r,peek:i}){let a=M(t.tracts,e.x,e.y),o=i(n.panel.estimates);if(a<0||!o)return{};let s=r.regimeCount,c=Math.min(s-1,Math.floor(t.tracts.centers[a*2]/t.mapWidth*s)),l=t.mapWidth/s,u=I(c,r.contrast)[1];return{focus:c,glyphs:[{shape:`box`,minimum:[c*l,.02],maximum:[(c+1)*l,.98]},j(t.tracts,a)],readout:`regime ${c+1} of ${s} · x1 slope ${o[c*3+1].toFixed(2)} (true ${u.toFixed(2)})`}}},draw:({inputs:e,outputs:t,theme:n})=>[...O(e,t.mesh,t.fitted,{ramp:`sequential`,range:[-2,4]}),...E(t.panel,{ink:n.ink})]});export{L as default};