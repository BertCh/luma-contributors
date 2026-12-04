import{s as e}from"./wgsl-kernel-nodes-fscJqtt3.js";import{D as t,_ as n,j as r,w as i}from"./gpu-contributor-utils-OuVhDNj4.js";import{r as a,u as o}from"./wgsl-common-BKrfDSni.js";import{a as s,c,n as l,t as u}from"./gpu-chunked-spatial-weights-CffV9fvY.js";import{r as d}from"./chunked-weights-kernels-ClytEkIa.js";import{t as f}from"./regression-construction-snapshot-DjcPjanX.js";import{i as p,r as m}from"./gwr-scalability-utils-BLP4NZ7k.js";import{t as h}from"./rounded-difference-wgsl-DgXXQtNj.js";import{a as g,o as _}from"./regression-weights-completeness-IaNDD53t.js";import{n as v,r as y,t as b}from"./local-collinearity-wgsl-CKjcBBZN.js";import{n as x}from"./define-run-CmSjKmXo.js";import{o as S}from"./inputs-whB07slW.js";import{Qi as C}from"./entry-preview-BpX85BBF.js";import{_ as w,l as T,m as E,n as D}from"./regression-Dh9q1Z7f.js";import{c as O,r as k}from"./probes-COAb6WT6.js";import{_ as A,a as j,w as M}from"./weights-D9RRnpbk.js";var N=b.toExponential(),P=v.toExponential();function F(e){let t=l(e);return[{status:e.status,capacity:t.reduce((e,t)=>e+t.weights.neighbors.length,0)},...t.map(e=>({status:e.weights.status,capacity:e.weights.neighbors.length}))].filter((e,t,n)=>!n.slice(0,t).some(t=>t.status===e.status&&t.capacity===e.capacity))}function I(e){return F(e).flatMap(({status:e})=>[e?.requiredCount,e?.count])}var L=class{props;id;constructor(e){this.props=e,e=f(e,[`id`,`weights`,`predictors`,`predictorCount`,`mask`,`output`],[`varianceInflationFactors`,`conditionNumbers`,`designConditionNumbers`,`varianceDecomposition`,`status`],`local-collinearity`,[],`scalar`),this.props=e,this.id=e.id??`local-collinearity`;for(let t of I(e.weights))t&&(r(t,[`uint32`],`${this.id} weights status count`),n(this.id,`weights status count length`,t.length,1));let t=c(this.id,e.weights),a=e.predictorCount;if(n(this.id,`predictorCount`,a,1,12),!!e.output.designConditionNumbers!=!!e.output.varianceDecomposition)throw Error(`${this.id}: design diagnostics outputs must be paired`);for(let[n,i,o]of[[e.predictors,`float32`,t*a],[e.mask,`uint32`,t],[e.output.varianceInflationFactors,`float32`,t*a],[e.output.conditionNumbers,`float32`,t],[e.output.designConditionNumbers,`float32`,t],[e.output.varianceDecomposition,`float32`,t*(a+1)],[e.output.status,`uint32`,t]])if(n&&(r(n,[i],this.id),n.length!==o))throw Error(`${this.id}: shape mismatch`);i(this.id,Object.values(e.output),[e.predictors,e.mask,...s(e.weights,!0),...I(e.weights)]),p(this.id,Object.values(e.output),[{writes:[e.output.varianceInflationFactors,e.output.conditionNumbers,e.output.status]},{writes:[e.output.designConditionNumbers,e.output.varianceDecomposition,e.output.status]}])}getCommandNodes(n){let{id:r,props:i}=this,c=i.predictorCount,l=u(i.weights),f=l.reduce((e,t)=>e+t.rowCount,0);t(r,n,[i.predictors,i.mask,...s(i.weights,!0),...I(i.weights),...Object.values(i.output)]),m(n.device,r,[i.predictors,i.mask,...s(i.weights,!0),...I(i.weights),...Object.values(i.output)],[[`weights loss`,4]]);let p=[...l.map(t=>e(n,{id:`${r}-fit${t.idSuffix}`,operation:`GPULocalCollinearity`,variant:`weighted-correlation`,invocationCount:t.rowCount,bindings:[{name:`offsets`,view:t.weights.offsets,type:`u32`,access:`read`},{name:`neighbors`,view:t.weights.neighbors,type:`u32`,access:`read`},{name:`weights`,view:t.weights.weights,type:`f32`,access:`read`},{name:`predictors`,view:i.predictors,type:`f32`,access:`read`},...i.mask?[{name:`mask`,view:i.mask,type:`u32`,access:`read`}]:[],{name:`inflation`,view:i.output.varianceInflationFactors,type:`f32`,access:`read_write`},{name:`condition`,view:i.output.conditionNumbers,type:`f32`,access:`read_write`},{name:`status`,view:i.output.status,type:`u32`,access:`read_write`}],declarations:`${t.constantsWGSL}
${a}\n${o}\n${h}\n${y(c)}
fn included(row: u32) -> bool {
  if (row >= ${f}u) { return false; }
  ${i.mask?`if (mask[maskOffset + row] == 0u) { return false; }`:``}
  for (var column = 0u; column < ${c}u; column++) {
    if (!isFiniteBits(predictors[predictorsOffset + row * ${c}u + column])) { return false; }
  }
  return true;
}`,body:d(r,t,e=>`status[statusOffset + index] = 1u;
condition[conditionOffset + index] = getNaN();
for (var column = 0u; column < ${c}u; column++) {
  inflation[inflationOffset + index * ${c}u + column] = getNaN();
}
let slotBegin = ${e(`index`)};
let slotEnd = ${e(`index`,1)};
var means: array<f32, ${c}>;
var anchors: array<f32, ${c}>;
let runtimeZero = offsets[offsetsOffset];
var total = 0.0;
var count = 0u;
for (var slot = slotBegin; slot < slotEnd; slot++) {
  let neighbor = neighbors[neighborsOffset + slot];
  let weight = weights[weightsOffset + slot];
  if (!included(neighbor) || !(weight > 0.0)) { continue; }
  total += weight;
  count++;
  for (var column = 0u; column < ${c}u; column++) {
    let value = predictors[predictorsOffset + neighbor * ${c}u + column];
    if (count == 1u) { anchors[column] = value; }
    let difference = getRoundedDifference(value, anchors[column], runtimeZero);
    means[column] += weight / total * (difference - means[column]);
  }
}
if (count <= ${c}u) { return; }
status[statusOffset + index] = 2u;
var correlation: array<f32, ${c*c}>;
for (var slot = slotBegin; slot < slotEnd; slot++) {
  let neighbor = neighbors[neighborsOffset + slot];
  let weight = weights[weightsOffset + slot];
  if (!included(neighbor) || !(weight > 0.0)) { continue; }
  for (var first = 0u; first < ${c}u; first++) {
    let firstValue = getRoundedDifference(predictors[predictorsOffset + neighbor * ${c}u + first], anchors[first], runtimeZero) - means[first];
    for (var second = 0u; second < ${c}u; second++) {
      correlation[first * ${c}u + second] += weight * firstValue * (getRoundedDifference(predictors[predictorsOffset + neighbor * ${c}u + second], anchors[second], runtimeZero) - means[second]);
    }
  }
}
var scale: array<f32, ${c}>;
for (var column = 0u; column < ${c}u; column++) {
  let diagonal = correlation[column * ${c+1}u];
  if (!(diagonal > 0.0) || !isFiniteBits(diagonal)) { return; }
  scale[column] = inverseSqrt(diagonal);
}
// Condition number from the singular values of the scaled, weighted, centered design (streaming QR).
var factor: array<f32, ${c*c}>;
for (var slot = slotBegin; slot < slotEnd; slot++) {
  let neighbor = neighbors[neighborsOffset + slot];
  let weight = weights[weightsOffset + slot];
  if (!included(neighbor) || !(weight > 0.0)) { continue; }
  var designRow: array<f32, ${c}>;
  for (var column = 0u; column < ${c}u; column++) {
    designRow[column] = sqrt(weight) * (getRoundedDifference(predictors[predictorsOffset + neighbor * ${c}u + column], anchors[column], runtimeZero) - means[column]) * scale[column];
  }
  updateDesignFactor_${c}(&factor, &designRow);
}
var vectors: array<f32, ${c*c}>;
var singularValues: array<f32, ${c}>;
if (!getDesignSingularValues_${c}(&factor, &vectors, &singularValues)) { status[statusOffset + index] = 3u; return; }
var smallest = 3.402823e38;
var largest = 0.0;
for (var column = 0u; column < ${c}u; column++) {
  smallest = min(smallest, singularValues[column]);
  largest = max(largest, singularValues[column]);
}
if (!(smallest > largest * ${P}) || !isFiniteBits(largest)) {
  condition[conditionOffset + index] = ${N};
  return;
}
condition[conditionOffset + index] = largest / smallest;
// Columns of the scaled design have unit norm, so the inflation is the inverse diagonal of R^T R.
for (var column = 0u; column < ${c}u; column++) {
  inflation[inflationOffset + index * ${c}u + column] = getDesignFactorInverseDiagonal_${c}(&factor, column);
}
status[statusOffset + index] = 0u;`)}))];if(i.output.designConditionNumbers&&i.output.varianceDecomposition){let t=c+1;p.push(...l.map(s=>e(n,{id:`${r}-variance-decomposition${s.idSuffix}`,operation:`GPULocalCollinearity`,variant:`mgwr-design-variance-decomposition`,invocationCount:s.rowCount,bindings:[{name:`offsets`,view:s.weights.offsets,type:`u32`,access:`read`},{name:`neighbors`,view:s.weights.neighbors,type:`u32`,access:`read`},{name:`weights`,view:s.weights.weights,type:`f32`,access:`read`},{name:`predictors`,view:i.predictors,type:`f32`,access:`read`},...i.mask?[{name:`mask`,view:i.mask,type:`u32`,access:`read`}]:[],{name:`condition`,view:i.output.designConditionNumbers,type:`f32`,access:`read_write`},{name:`proportions`,view:i.output.varianceDecomposition,type:`f32`,access:`read_write`},{name:`status`,view:i.output.status,type:`u32`,access:`read_write`}],declarations:`${a}\n${o}\n${y(t)}${s.constantsWGSL?`\n${s.constantsWGSL}`:``}
fn getDesignRow(neighbor: u32, values: ptr<function, array<f32, ${t}>>) -> bool {
  if (neighbor >= ${f}u) { return false; }
  ${i.mask?`if (mask[maskOffset + neighbor] == 0u) { return false; }`:``}
  (*values)[0] = 1.0;
  for (var column = 0u; column < ${c}u; column++) {
    let value = predictors[predictorsOffset + neighbor * ${c}u + column];
    if (!isFiniteBits(value)) { return false; }
    (*values)[column + 1u] = value;
  }
  return true;
}`,body:d(r,s,e=>`condition[conditionOffset + index] = getNaN();
for (var column = 0u; column < ${t}u; column++) {
  proportions[proportionsOffset + index * ${t}u + column] = getNaN();
}
if (status[statusOffset + index] != 0u) { return; }
let slotBegin = ${e(`index`)};
let slotEnd = ${e(`index`,1)};
// mgwr weights each design row by w (not sqrt(w)); columns are scaled to unit norm.
var scale: array<f32, ${t}>;
for (var slot = slotBegin; slot < slotEnd; slot++) {
  let weight = weights[weightsOffset + slot];
  var values: array<f32, ${t}>;
  if (!(weight > 0.0) || !getDesignRow(neighbors[neighborsOffset + slot], &values)) { continue; }
  for (var column = 0u; column < ${t}u; column++) { scale[column] += weight * weight * values[column] * values[column]; }
}
for (var column = 0u; column < ${t}u; column++) {
  if (!(scale[column] > 0.0) || !isFiniteBits(scale[column])) { status[statusOffset + index] = 2u; return; }
  scale[column] = inverseSqrt(scale[column]);
}
var factor: array<f32, ${t*t}>;
for (var slot = slotBegin; slot < slotEnd; slot++) {
  let weight = weights[weightsOffset + slot];
  var values: array<f32, ${t}>;
  if (!(weight > 0.0) || !getDesignRow(neighbors[neighborsOffset + slot], &values)) { continue; }
  for (var column = 0u; column < ${t}u; column++) { values[column] *= weight * scale[column]; }
  updateDesignFactor_${t}(&factor, &values);
}
var vectors: array<f32, ${t*t}>;
var singularValues: array<f32, ${t}>;
if (!getDesignSingularValues_${t}(&factor, &vectors, &singularValues)) { status[statusOffset + index] = 3u; return; }
var smallest = 0u;
var largest = 0.0;
for (var column = 0u; column < ${t}u; column++) {
  if (singularValues[column] < singularValues[smallest]) { smallest = column; }
  largest = max(largest, singularValues[column]);
}
let minimum = singularValues[smallest];
if (!(minimum > largest * ${P}) || !isFiniteBits(largest)) {
  condition[conditionOffset + index] = ${N};
  status[statusOffset + index] = 2u;
  return;
}
condition[conditionOffset + index] = largest / minimum;
// Belsley proportions of each coefficient's variance at the smallest singular value.
for (var column = 0u; column < ${t}u; column++) {
  var total = 0.0;
  for (var component = 0u; component < ${t}u; component++) {
    let value = vectors[component * ${t}u + column];
    total += value * value / (singularValues[component] * singularValues[component]);
  }
  let loading = vectors[smallest * ${t}u + column];
  proportions[proportionsOffset + index * ${t}u + column] = (loading * loading / (minimum * minimum)) / total;
}`)})))}p.push(..._(n,r,i.weights,{...i.output,status:void 0}));let v=g(n,`${r}-local-status`,i.weights);return p.push(...v.nodes),v.loss&&p.push(e(n,{id:`${r}-incomplete-status`,operation:`GPULocalCollinearity`,variant:`incomplete-input`,invocationCount:f,bindings:[{name:`loss`,view:v.loss,type:`u32`,access:`read`},{name:`status`,view:i.output.status,type:`u32`,access:`read_write`}],body:`if (loss[lossOffset] != 0u) { status[statusOffset + index] = 1u; }`})),p}},R=x({parameters:C,caption:`Local variance inflation (left) and condition number (right).`,createInputs:({random:e,world:t})=>T(e,t,10,D),build(e,t,n){let r=t.tracts.count,i=e.allocate(`predictors`,`float32`,r*2),a=M(e,`neighborhood`,S(t.tracts.centers,n.neighbors)),o=e.allocate(`vif`,`float32`,r*2),s=e.allocate(`condition-numbers`,`float32`,r);return e.graph.add(new L({weights:a.input,predictors:i.view,predictorCount:2,output:{varianceInflationFactors:o.view,conditionNumbers:s.view,status:e.allocate(`status`,`uint32`,r).view}})),{outputs:{meshes:[w(e,t),w(e,t,t.mapWidth*1.14)],inflation:j(e,`inflation`,o,2,0,r),conditionNumbers:s,weights:a},update:e=>{let n=new Float32Array(r*2);for(let i=0;i<r;i++){let r=t.tracts.centers[i*2]/t.mapWidth,a=Math.min(1,Math.max(0,r))*e.collinearity,o=t.predictors[i*2];n[i*2]=o,n[i*2+1]=a*o+(1-a)*t.predictors[i*2+1]}i.write(n)}}},rebuildOn:[`neighbors`],interaction:{kind:`probe`,hint:`hover a tract`,rest:[.3,.5],resolve(e,{inputs:t,outputs:n,values:r,peek:i}){let a=t.mapWidth*1.14,o=e.x>a-.02,s=k(t.tracts,e.x,e.y,o?a:0),c=i(n.inflation),l=i(n.conditionNumbers),u=A(i,n.weights,s);return s<0||!c||!l||!u?{}:{focus:s,glyphs:[O(t.tracts,s),O(t.tracts,s,a),...Array.from(u,e=>O(t.tracts,e,0,!0)),...Array.from(u,e=>O(t.tracts,e,a,!0))],readout:`VIF ${c[s].toFixed(1)} · condition ${l[s].toFixed(1)} · window ${r.neighbors}`}}},draw:({inputs:e,outputs:t})=>[...E(e,t.meshes[0],t.inflation,{ramp:`sequential`,logarithmic:!0,range:[-1.5,3]}),...E(e,t.meshes[1],t.conditionNumbers,{ramp:`sequential`,range:[-4,12]})]});export{R as default};