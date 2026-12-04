import{a as e,c as t,d as n,l as r,o as i,r as a,s as o,t as s,u as c}from"./vecchia-likelihood-nodes-DvJEw3Wr.js";import{n as l}from"./interpolation-neighborhood-loss-C4tVwHjt.js";import{t as u}from"./interpolation-construction-snapshot-DqTGU9hp.js";import{i as d,n as f,t as p}from"./interpolation-view-validation-C5WhSIZb.js";import{a as m}from"./graph-chunk-dispatch-DLy3DHz3.js";import{C as h,N as g,_}from"./gpu-contributor-utils-OuVhDNj4.js";import{b as v,s as y}from"./spatial-context-DmS4L1rK.js";import{t as b}from"./variogram-model-DN5u-RtI.js";import{n as x}from"./gpu-prediction-utils-C-tbUrS-.js";import{p as ee,r as S}from"./wgsl-common-BKrfDSni.js";import{s as C,u as w}from"./wgsl-kernel-nodes-fscJqtt3.js";import{n as T}from"./equilibrated-solve-wgsl-BSumuJHj.js";import{a as E}from"./prediction-covariance-DcPzDAd4.js";import{n as D}from"./define-run-CmSjKmXo.js";import{c as O}from"./pointer-overlay-BrluZLp7.js";import{a as k,i as te,n as ne,r as re}from"./rain-BPTWkQeX.js";import{a as ie,i as A,n as ae,o as j,r as M,s as N,t as P}from"./surface-DkZ_rHAp.js";import{Zr as F}from"./entry-preview-BpX85BBF.js";var I=`GPUVecchiaFisherScoring`,L=32,R=3,z=Object.freeze({...y,measure:`distance`}),B=class{id;spatialContext;props;rowCount;constructor(e){c(e.id??`vecchia-fisher-scoring`,e,!0,!1);let t=e;this.props=e=u(e,[`id`,`neighborCount`,`neighborhoodOffsets`,`neighborhoods`,`observations`,`output`,`parameters`,`positions`,`spatialContext`],[`siteTerms`,`siteStatus`,`totals`,`status`]),this.props=e=r(t,()=>e);let n=l(e.id??`vecchia-fisher-scoring`,e);this.id=e.id??`vecchia-fisher-scoring`,this.spatialContext=v(this.id,e.spatialContext,z);let{id:i}=this,{positions:o,observations:s,neighborhoodOffsets:m,neighborhoods:h,parameters:y,output:b}=e;this.rowCount=o.length,b.neighborhoodStatus&&g(i,`output.neighborhoodStatus`,b.neighborhoodStatus,3),_(i,`neighborCount`,e.neighborCount,1,L),g(i,`observations`,s,this.rowCount),g(i,`neighborhoodOffsets`,m,this.rowCount+1),g(i,`parameters`,y,a),g(i,`output.siteTerms`,b.siteTerms,this.rowCount*10),g(i,`output.siteStatus`,b.siteStatus,this.rowCount),g(i,`output.totals`,b.totals,20),g(i,`output.status`,b.status,3),p(i,b,[{write:{siteTerms:b.siteTerms,siteStatus:b.siteStatus,status:b.status}},{read:{status:b.status},write:{totals:b.totals}},{write:{totals:b.totals,neighborhoodStatus:b.neighborhoodStatus}}]),f(i,Object.values(b),[o,s,m,h,y,...n]),d(i,[o,s,m,h,y,...n],[b.siteTerms,b.siteStatus,b.totals,b.status,...b.neighborhoodStatus?[b.neighborhoodStatus]:[]])}getCommandNodes(e){let{id:n,props:r,rowCount:i}=this;m(e,n,{positions:r.positions,observations:r.observations,neighborhoodOffsets:r.neighborhoodOffsets,neighborhoods:r.neighborhoods,parameters:r.parameters,...Object.fromEntries(l(n,r).map((e,t)=>[`neighborhoodLoss${t}`,e])),...r.output}),h(e.device,n,`fixed-point words`,120,`reduce the likelihood cell count`),h(e.device,n,`fixed-point scale`,4,`use a device with storage bindings`);let{positions:a,observations:o,neighborhoodOffsets:c,neighborhoods:u,parameters:d,output:f,neighborCount:p}=r,g=[{name:`positions`,view:a,type:`f32`,access:`read`},{name:`observations`,view:o,type:`f32`,access:`read`},{name:`offsets`,view:c,type:`u32`,access:`read`},{name:`neighbors`,view:u,type:`u32`,access:`read`},{name:`params`,view:d,type:`f32`,access:`read`},{name:`siteTerms`,view:f.siteTerms,type:`f32`,access:`read_write`},{name:`siteStatus`,view:f.siteStatus,type:`u32`,access:`read_write`},{name:`counters`,view:f.status,type:`atomic<u32>`,access:`read_write`}];return[C(e,{id:`${n}-clear-counts`,operation:I,variant:`clear-counts`,bindings:[{name:`counters`,view:f.status,type:`u32`,access:`read_write`}],invocationCount:3,workgroupSize:4,body:`counters[countersOffset + index] = 0u;`}),C(e,{id:`${n}-site-terms`,operation:I,variant:`fisher-site-terms`,bindings:g,invocationCount:i,workgroupSize:32,declarations:`${x({positions:2,observations:4})}
${S}
${ee}
${T(p)}
${E(1,1)}
const NEIGHBOR_COUNT: u32 = ${p}u;
const SAMPLE_COUNT: u32 = ${a.length}u;
const PARAMETER_COUNT: u32 = ${R}u;
const CELL_COUNT: u32 = 10u;
const LOG_TWO_PI: f32 = ${w(Math.log(2*Math.PI))};
const MATERN_3_2_RANGE_FACTOR: f32 = ${w(b)};
var<private> sitePositions: array<vec2<f32>, ${p}>;
var<private> siteValues: array<f32, ${p}>;
var<private> siteErrors: array<f32, ${p}>;
var<private> weightsB: array<f32, ${p}>;
var<private> crossK: array<f32, ${p}>;
var<private> solvedW: array<f32, ${R*p}>;
var<private> rawV: array<f32, ${R*p}>;
var<private> dd: array<f32, ${R}>;
var<private> rd: array<f32, ${R}>;
fn correlationRangeDerivative(modelCode: u32, scaled: f32) -> f32 {
  // -t dR/dt of the effective-range correlation; other codes produce NaN and a status 3.
  if (modelCode == 1u) { let a = 3.0 * scaled; return a * exp(-a); }
  if (modelCode == 3u) { let a = MATERN_3_2_RANGE_FACTOR * scaled; return a * a * exp(-a); }
  return getNaN();
}
fn parameterDerivative(parameterIndex: u32, first: vec2<f32>, second: vec2<f32>) -> f32 {
  let values = covarianceStructures[0];
  let separation = distance(first, second) / values.w;
  let coincident = all(first == second);
  if (parameterIndex == 0u) { return values.z * covarianceCorrelation(u32(values.x), separation); }
  if (parameterIndex == 1u) { return values.z * correlationRangeDerivative(u32(values.x), separation); }
  return select(0.0, values.y, coincident);
}
fn fillSystem(count: u32, covarianceScale: f32) {
  for (var row = 0u; row < count; row++) {
    for (var column = 0u; column < count; column++) {
      matrix[row * SYSTEM_CAPACITY + column] = crossCovariance(sitePositions[row], sitePositions[column], 0u, 0u) / covarianceScale;
    }
    matrix[row * SYSTEM_CAPACITY + row] += siteErrors[row] / covarianceScale;
  }
}`,body:`for (var cell = 0u; cell < CELL_COUNT; cell++) { siteTerms[siteTermsOffset + index * CELL_COUNT + cell] = getNaN(); }
let observation = read_observations(index);
if (!(observation.w > 0.0) || !isFiniteValue(observation.x) || !isFiniteValue(observation.y) || observation.y < 0.0) {
  siteStatus[siteStatusOffset + index] = 1u;
  atomicAdd(&counters[countersOffset + 1u], 1u);
  return;
}
siteStatus[siteStatusOffset + index] = 2u;
if (!loadCovarianceParameters()) { atomicAdd(&counters[countersOffset], 1u); return; }
let covarianceScale = params[paramsOffset];
let sitePosition = read_positions(index);
if (!isFiniteValue(sitePosition.x) || !isFiniteValue(sitePosition.y)) { atomicAdd(&counters[countersOffset], 1u); return; }
var count = 0u;
for (var slot = offsets[offsetsOffset + index]; slot < offsets[offsetsOffset + index + 1u] && count < NEIGHBOR_COUNT; slot++) {
  let sample = neighbors[neighborsOffset + slot];
  if (sample >= SAMPLE_COUNT) { continue; }
  let neighborObservation = read_observations(sample);
  let neighborPosition = read_positions(sample);
  if (!(neighborObservation.w > 0.0) || !isFiniteValue(neighborObservation.x) || !isFiniteValue(neighborObservation.y) || neighborObservation.y < 0.0 || !isFiniteValue(neighborPosition.x) || !isFiniteValue(neighborPosition.y)) { continue; }
  sitePositions[count] = neighborPosition;
  siteValues[count] = neighborObservation.x;
  siteErrors[count] = neighborObservation.y;
  count++;
}
if (count > 0u) {
  fillSystem(count, covarianceScale);
  for (var row = 0u; row < count; row++) {
    crossK[row] = crossCovariance(sitePositions[row], sitePosition, 0u, 0u);
    right[row] = crossK[row] / covarianceScale;
  }
  if (!solveSystem(count)) { atomicAdd(&counters[countersOffset], 1u); return; }
  for (var row = 0u; row < count; row++) { weightsB[row] = solution[row]; }
}
var conditionalVariance = crossCovariance(sitePosition, sitePosition, 0u, 0u) + observation.y;
var prediction = 0.0;
for (var row = 0u; row < count; row++) {
  conditionalVariance -= weightsB[row] * crossK[row];
  prediction += weightsB[row] * siteValues[row];
}
let residual = observation.x - prediction;
let variance = conditionalVariance;
if (!(variance > 0.0) || !isFiniteValue(variance)) { siteStatus[siteStatusOffset + index] = 3u; atomicAdd(&counters[countersOffset], 1u); return; }
for (var parameter = 0u; parameter < PARAMETER_COUNT; parameter++) {
  var dvariance = parameterDerivative(parameter, sitePosition, sitePosition);
  for (var row = 0u; row < count; row++) {
    let dk = parameterDerivative(parameter, sitePositions[row], sitePosition);
    var vectorV = dk;
    for (var column = 0u; column < count; column++) {
      vectorV -= parameterDerivative(parameter, sitePositions[row], sitePositions[column]) * weightsB[column];
    }
    rawV[parameter * NEIGHBOR_COUNT + row] = vectorV;
    dvariance -= (dk + vectorV) * weightsB[row];
  }
  dd[parameter] = dvariance;
  if (count > 0u) {
    fillSystem(count, covarianceScale);
    for (var row = 0u; row < count; row++) { right[row] = rawV[parameter * NEIGHBOR_COUNT + row] / covarianceScale; }
    if (!solveSystem(count)) { atomicAdd(&counters[countersOffset], 1u); return; }
    var quadraticW = 0.0;
    for (var row = 0u; row < count; row++) {
      solvedW[parameter * NEIGHBOR_COUNT + row] = solution[row];
      quadraticW += solution[row] * siteValues[row];
    }
    rd[parameter] = -quadraticW;
  } else {
    rd[parameter] = 0.0;
  }
}
let standardized = residual * residual / variance;
let logLikelihood = -0.5 * (LOG_TWO_PI + log(variance) + standardized);
var output: array<f32, 10>;
output[0] = logLikelihood;
for (var first = 0u; first < PARAMETER_COUNT; first++) {
  output[1u + first] = -0.5 * (dd[first] / variance) * (1.0 - standardized) - residual * rd[first] / variance;
}
var cell = 1u + PARAMETER_COUNT;
for (var first = 0u; first < PARAMETER_COUNT; first++) {
  for (var second = first; second < PARAMETER_COUNT; second++) {
    var quadratic = 0.0;
    for (var row = 0u; row < count; row++) {
      quadratic += rawV[first * NEIGHBOR_COUNT + row] * solvedW[second * NEIGHBOR_COUNT + row];
    }
    output[cell] = 0.5 * dd[first] * dd[second] / (variance * variance) + quadratic / variance;
    cell += 1u;
  }
}
for (var entry = 0u; entry < CELL_COUNT; entry++) {
  if (!isFiniteValue(output[entry])) { siteStatus[siteStatusOffset + index] = 3u; atomicAdd(&counters[countersOffset], 1u); return; }
}
for (var entry = 0u; entry < CELL_COUNT; entry++) { siteTerms[siteTermsOffset + index * CELL_COUNT + entry] = output[entry]; }
siteStatus[siteStatusOffset + index] = 0u;
atomicAdd(&counters[countersOffset + 2u], 1u);`}),...s(e,{id:n,operation:I,rowCount:i,cellCount:10,terms:f.siteTerms,counters:f.status,totals:f.totals}),...t(e,n,r.neighborhoodStatus,f.totals,f.neighborhoodStatus)]}};function V(e,t){let r=n(`getVecchiaFisherEvaluation`,`totals`,e,20,`float32`);t=n(`getVecchiaFisherEvaluation`,`status`,t,3,`uint32`);let i=e=>r[e*2]+r[e*2+1];return{logLikelihood:t[0]>0?NaN:i(0),score:[i(1),i(2),i(3)],information:[i(4),i(5),i(6),i(7),i(8),i(9)],failedSiteCount:t[0],excludedSiteCount:t[1],usedSiteCount:t[2]}}var H=420,U=10,W=16,G=14,K=[`exponential`,`matern-3/2`],q={parameter:F[0],logarithmic:!0},J={parameter:F[1],logarithmic:!0},oe=10,Y=2.5;function X(e,t,n){let r=K[e.model];return{model:r,range:t,sill:n,nugget:r===`exponential`?Math.max(e.nugget,1e-4):Math.max(e.nugget,.0011*n)}}function Z(e){let t=X(e,e.range,e.sill).nugget;return t===e.nugget?``:` · nugget ${O(t,4)}`}function Q(e,t,n,r){let i=e.allocate(`${t}-parameters`,`float32`,a),o=e.allocate(`${t}-site-terms`,`float32`,n*10),s=e.allocate(`${t}-totals`,`float32`,20),c=e.allocate(`${t}-status`,`uint32`,3);return e.graph.add(new B({id:t,positions:r.positions.view,observations:r.observations.view,neighborhoodOffsets:r.offsets.view,neighborhoods:r.neighbors.view,neighborCount:U,parameters:i.view,output:{siteTerms:o.view,siteStatus:e.allocate(`${t}-site-status`,`uint32`,n).view,totals:s.view,status:c.view}})),{parameterBuffer:i,siteTerms:o,totals:s,status:c}}function se({random:e,world:t}){let n=re(e,t,H),r=i({positions:n.positions,neighborCount:U,order:o(n.positions)});return{...n,sets:r,segments:ne(n.positions,r.offsets,r.neighbors),mesh:P(n.panel,W,G),rangeSamples:A(q,W),sillSamples:A(J,G),surfaceCache:{key:``,values:new Float32Array,maximum:{index:-1,value:NaN}}}}function ce(t,n){let r={positions:t.upload(`positions`,`float32x2`,n.positions),observations:t.upload(`observations`,`float32x4`,k(n.residuals)),offsets:t.upload(`offsets`,`uint32`,n.sets.offsets),neighbors:t.upload(`neighbors`,`uint32`,n.sets.neighbors)},i=Q(t,`fisher`,n.count,r),a=Q(t,`fisher-sweep`,n.count,r);return{outputs:{...i,sweepParameters:a.parameterBuffer,sweepTotals:a.totals,sweepTarget:t.allocate(`sweep-target`,`float32`,448),positions:r.positions,meshPositions:t.upload(`mesh-positions`,`float32x2`,n.mesh.positions),meshIndices:t.upload(`mesh-indices`,`uint32`,n.mesh.indices),meshOwners:t.upload(`mesh-owners`,`uint32`,n.mesh.owners)},update:t=>i.parameterBuffer.write(e(X(t,t.range,t.sill)))}}function le(e,t){let n=V(e,t);if(!Number.isFinite(n.logLikelihood))return null;let[r,i,,a]=n.information,[o,s]=n.score,c=r*a-i*i,l=[(a*o-i*s)/c,(r*s-i*o)/c];return l.every(Number.isFinite)?{evaluation:n,step:l}:null}var $=D({parameters:F,caption:`Fisher scoring on the Vecchia likelihood of Helene log rainfall: the arrow is one step from the pointer.`,createInputs:se,build:ce,async afterRun({device:t,compiled:n,inputs:r,outputs:i,values:a,upload:o}){let s=r.surfaceCache,c=`${a.model}|${a.nugget}`;if(s.key!==c){let o=await N({device:t,compiled:n,pointCount:224,prepare:t=>i.sweepParameters.write(e(X(a,r.rangeSamples[t%W],r.sillSamples[Math.floor(t/W)]))),source:i.sweepTotals,destination:i.sweepTarget,length:2}),l=Float32Array.from({length:224},(e,t)=>o[t*2]+o[t*2+1]);s.key=c,s.values=l,s.maximum=M(l)}let l=Float32Array.from(s.values,e=>Number.isFinite(e)?Math.max(e-s.maximum.value,-40):NaN),u=await i.siteTerms.buffer.readAsync(),d=new Float32Array(u.buffer,u.byteOffset,r.count*10),f=Float32Array.from({length:r.count},(e,t)=>d[t*10]);return{surface:o(`surface`,`float32`,l),terms:o(`terms`,`float32`,f),links:o(`links`,`float32x4`,te(r.segments,r.sets.offsets,f,oe)),maximum:s.maximum}},interaction:ae({hint:`start a scoring step`,rectangle:({inputs:e})=>e.panel,x:q,y:J,decorate(e,{inputs:t,outputs:n,peek:r}){let i=j(t.panel,q,J,e.range,e.sill),a=[ie(t.panel),{shape:`dot`,at:i}],{maximum:o}=t.surfaceCache;o.index>=0&&a.push({shape:`ring`,at:j(t.panel,q,J,t.rangeSamples[o.index%W],t.sillSamples[Math.floor(o.index/W)]),radius:.03});let s=r(n.totals),c=r(n.status),l=s&&c?le(s,c):null;if(!l)return{glyphs:a,spotlight:null,readout:`range ${e.range} · sill ${e.sill}${Z(e)}`};let[u,d]=l.step,f=Math.hypot(u,d),p=f>Y?Y/f:1,m=e.range*Math.exp(d*p),h=e.sill*Math.exp(u*p);return a.push({shape:`arrow`,from:i,to:j(t.panel,q,J,m,h)}),{glyphs:a,spotlight:null,readout:`logL ${O(l.evaluation.logLikelihood,1)}${p<1?` · step clipped`:``} · step to range ${O(e.range*Math.exp(d),2)}, sill ${O(e.sill*Math.exp(u),2)}${Z(e)}`}}}),draw:({inputs:e,outputs:t,extra:n})=>[...n?[{layer:`lines`,context:!0,segments:n.links,alpha:.7},{layer:`dots`,positions:t.positions,values:n.terms,ramp:`sequential`,range:[-3,.5],radius:5},{layer:`polygons`,positions:t.meshPositions,indices:t.meshIndices,owners:t.meshOwners,values:n.surface,triangleCount:e.mesh.triangleCount,ramp:`sequential`,range:[-40,0],bands:12}]:[]]});export{$ as default};