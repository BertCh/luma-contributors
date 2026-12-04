import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{s as t,u as n}from"./wgsl-kernel-nodes-fscJqtt3.js";import{d as r,n as i}from"./construction-snapshot-DoJVhTks.js";import{C as a,T as o,_ as s,v as c,x as l}from"./gpu-contributor-utils-OuVhDNj4.js";import{n as u}from"./packed-readback-DQonB8Q8.js";import{c as d,i as f,r as p,s as m}from"./fixed-point-accumulator-UHrsJ1AF.js";import{a as h}from"./raster-time-series-chunks-iSY6cphH.js";import{a as g,c as _,l as v,n as y,r as b}from"./raster-irregular-date-axis-Bqk9QQVS.js";import{n as x}from"./raster-binding-validation-DX5ukTOn.js";import{a as S,o as C,r as w,s as T,t as E}from"./raster-kernel-utils-DFXVd3el.js";import{i as D}from"./gpu-raster-streaming-accumulator-BVYYsgHi.js";import{n as O}from"./ndvi-DIf_Zj5G.js";import{t as k}from"./acquisitions-DNu4xV9j.js";function A(e,t,r,i=!1){let a=Math.ceil(Math.log2(e)),o=`values[valuesOffset + ${t} * ${e}u + slice] - anchor`,s=i?`(${o}) * temporalWeights[temporalWeightsOffset + slice]`:o,c=i?`getFixedPointFloat(total, meanUnitExponent)`:`getFixedPointFloat(total, meanUnitExponent - ${a}) * ${n(2**a/e)}`;return`let firstValue = values[valuesOffset + ${t} * ${e}u];
var lowest = firstValue;
var highest = firstValue;
for (var slice = 0u; slice < ${e}u; slice++) {
  let source = ${t} * ${e}u + slice;
  let value = values[valuesOffset + source];
  if (!finite(value) || abs(value) > limit ${r?`|| mask[maskOffset + source] == 0u`:``}) { kept = false; break; }
  lowest = min(lowest, value);
  highest = max(highest, value);
}
var anchor = 0.0;
if ((firstValue > 0.0 && lowest >= firstValue * 0.5 && highest * 0.5 <= firstValue) ||
    (firstValue < 0.0 && lowest * 0.5 >= firstValue && highest <= firstValue * 0.5)) { anchor = firstValue; }
let meanUnitExponent = getFixedPointUnitExponent(getFixedPointExponentBits(limit), ${d(e)}u);
var total = vec3<u32>(0u);
if (kept) {
  for (var slice = 0u; slice < ${e}u; slice++) {
    total = addFixedPoint(total, quantizeFixedPoint(${s}, meanUnitExponent));
  }
}
let meanOffset = ${c};`}var j=`
fn getRasterTemporalCenteredValue(sampleValue: f32, sampleAnchor: f32,
  sampleMeanOffset: f32, encodingExponent: i32) -> f32 {
  let displacement = quantizeFixedPoint(sampleValue - sampleAnchor, encodingExponent);
  let offsetWords = quantizeFixedPoint(sampleMeanOffset, encodingExponent);
  return getFixedPointFloat(addFixedPoint(displacement, negateFixedPoint(offsetWords)), encodingExponent);
}`;function M(e,n,i,o,s,c){let l=o*(1+(c?.count??0));a(e.device,n,`temporal weights and modes scratch`,l*Float32Array.BYTES_PER_ELEMENT,`reduce sliceCount or modeCount`);let u=r(e,`${n}-date-weights`,`float32`,l);return{node:t(e,{id:`${n}-prepare-date-weights`,operation:i,variant:`date-weights`,invocationCount:o,bindings:[g(s),S(`temporalWeights`,u,!0),...c?[S(`temporalModes`,c.values)]:[]],declarations:y,body:`let last = ${o-1}u;
let previous = index - select(0u, 1u, index > 0u);
let following = min(index + 1u, last);
let span = timeWordsDifferenceToF32(rasterAxisWords(last), rasterAxisWords(0u));
let width = timeWordsDifferenceToF32(rasterAxisWords(following), rasterAxisWords(previous));
let weight = 0.5 * (width / span);
temporalWeights[temporalWeightsOffset + index] = weight;
${c?`let squareRootWeight = sqrt(weight);
for (var mode = 0u; mode < ${c.count}u; mode++) {
  let modeEntry = mode * ${o}u + index;
  temporalWeights[temporalWeightsOffset + ${o}u + modeEntry] =
    squareRootWeight * temporalModes[temporalModesOffset + modeEntry];
}`:``}`}),temporalWeights:u}}var N=256,P=16776960,F=2**62;function I(e){let t=new Uint32Array(new Float32Array([e]).buffer)[0];return Math.max(t>>>23&255,1)}function L(t,n,r=new Float32Array(2)){let i=`getGPURasterSnapshotCovarianceParameterValues`;e(i,r.length>=2,`target must hold at least 2 float32 words; received ${r.length}`),l(i,`maximumValueMagnitude`,t.maximumValueMagnitude,0,F);let a=t.maximumValueMagnitude;return r[0]=I(4*a*a*1.0000005)-127+1+d(n)-95,r[1]=a,r}var R=class{props;id;estimatedCommandNodeCount;entryCount;blockCount;constructor(t){this.props=t;let n=i(t,[`id`,`cellCount`,`sliceCount`,`dateAxis`,`values`,`mask`,`weights`,`parameters`,`output`]),r=n.id??`raster-snapshot-covariance`;this.id=r;let a=n.dateAxis===void 0?void 0:b(r,n.dateAxis);t=Object.freeze({...n,dateAxis:a,output:n.output&&i(n.output,[`covarianceWords`,`keptCellCount`])}),this.props=t,o(r,t,{values:{required:!0,viewType:`data`,formats:[`float32`]},mask:{required:!1,viewType:`data`,formats:[`uint32`]},weights:{required:!1,viewType:`data`,formats:[`float32`]},parameters:{required:!0,viewType:`data`,formats:[`float32`]},"output.covarianceWords":{required:!0,viewType:`data`,formats:[`uint32`]},"output.keptCellCount":{required:!0,viewType:`data`,formats:[`uint32`]}});let{cellCount:l,sliceCount:u}=t;s(r,`cellCount`,l),s(r,`sliceCount`,u,2,256),a&&_(r,a,u),this.entryCount=u*(u+1)/2,this.blockCount=Math.ceil(l/N),e(r,this.blockCount*this.entryCount<=P,`accumulation invocations (cellCount ${l}, sliceCount ${u}) must be at most ${P}`);let d=l*u;if(s(r,`cellCount times sliceCount`,d),e(r,[t.values,t.mask].every(e=>!e||e.length>=d),`values and mask must hold cellCount times sliceCount entries`),e(r,!t.weights||t.weights.length>=l,`weights must hold one entry per cell`),e(r,t.output.covarianceWords.length>=this.entryCount*3,`output.covarianceWords must hold three words per entry of the upper triangle`),e(r,t.output.keptCellCount.length>=1,`output.keptCellCount must hold one entry`),e(r,t.parameters.length>=2,`parameters must hold 2 entries`),this.estimatedCommandNodeCount=4+Number(l>0)+Number(!!a),c(r,this.estimatedCommandNodeCount),a){let e=this.getInputs();h(r,[...e,a.acquisitionTimes],this.getOutputs(),[{inputs:[a.acquisitionTimes],outputs:[]},{inputs:e,outputs:[]},{inputs:[t.values,t.parameters,...t.weights?[t.weights]:[]],outputs:[t.output.covarianceWords]},{inputs:[],outputs:[t.output.keptCellCount]}])}else T(r,this.getInputs(),this.getOutputs())}getInputs(){let{values:e,mask:t,weights:n,parameters:r}=this.props;return[e,r,...t?[t]:[],...n?[n]:[]]}getOutputs(){let{covarianceWords:e,keptCellCount:t}=this.props.output;return[e,t]}getCommandNodes(e){let{props:n,id:i,entryCount:a,blockCount:o}=this,{cellCount:s,sliceCount:c,values:l,mask:u,weights:h,parameters:g,output:_,dateAxis:y}=n;C(i,e,this.getInputs(),this.getOutputs()),y&&(v(i,e,y),x(e,i,[y.acquisitionTimes],{"cell centering scratch per binding":s*Float32Array.BYTES_PER_ELEMENT}));let b=y?M(e,i,`GPURasterSnapshotCovariance`,c,y):void 0,T=r(e,`${i}-means`,`float32`,s),D=r(e,`${i}-anchors`,`float32`,s),O=r(e,`${i}-kept`,`uint32`,s),k=h?`weights[weightsOffset + cell]`:`1.0`,P=b?[S(`temporalWeights`,b.temporalWeights)]:[];return[...b?[b.node]:[],t(e,{id:`${i}-cell-means`,operation:`GPURasterSnapshotCovariance`,invocationCount:s,workgroupSize:64,bindings:[S(`values`,l),S(`parameters`,g),...u?[S(`mask`,u)]:[],...h?[S(`weights`,h)]:[],...P,S(`cellMeans`,T,!0),S(`cellAnchors`,D,!0),S(`cellKept`,O,!0)],declarations:`${E}
${p}`,body:`let cell = index;
let limit = parameters[parametersOffset + 1u];
var kept = finite(limit) && limit >= 0.0 && limit <= ${F}.0 &&
  ${k} > 0.0 && ${k} <= 1.0;
${A(c,`cell`,!!u,!!b)}
cellMeans[cellMeansOffset + cell] = select(0.0, meanOffset, kept);
cellAnchors[cellAnchorsOffset + cell] = anchor;
cellKept[cellKeptOffset + cell] = select(0u, 1u, kept);`}),f(e,{id:`${i}-clear`,operation:`GPURasterSnapshotCovariance`,words:_.covarianceWords}),t(e,{id:`${i}-accumulate`,operation:`GPURasterSnapshotCovariance`,invocationCount:o*a,workgroupSize:N,bindings:[S(`values`,l),S(`parameters`,g),...h?[S(`weights`,h)]:[],...P,S(`cellMeans`,T),S(`cellAnchors`,D),S(`cellKept`,O),{name:`covarianceWords`,view:_.covarianceWords,type:`atomic<u32>`,access:`read_write`}],declarations:`${p}
${m(`covarianceWords`)}
${j}`,body:`let entry = index % ${a}u;
let cellBlock = index / ${a}u;
var row = 0u;
var remaining = entry;
while (remaining >= ${c}u - row) { remaining -= ${c}u - row; row++; }
let column = row + remaining;
let unitExponent = i32(parameters[parametersOffset]);
let meanUnitExponent = getFixedPointUnitExponent(getFixedPointExponentBits(parameters[parametersOffset + 1u]), ${d(c)}u);
var total = vec3<u32>(0u);
let firstCell = cellBlock * ${N}u;
let endCell = min(firstCell + ${N}u, ${s}u);
for (var cell = firstCell; cell < endCell; cell++) {
  if (cellKept[cellKeptOffset + cell] == 0u) { continue; }
  let meanOffset = cellMeans[cellMeansOffset + cell];
  let anchor = cellAnchors[cellAnchorsOffset + cell];
  let rowAnomaly = getRasterTemporalCenteredValue(values[valuesOffset + cell * ${c}u + row], anchor, meanOffset, meanUnitExponent);
  let columnAnomaly = getRasterTemporalCenteredValue(values[valuesOffset + cell * ${c}u + column], anchor, meanOffset, meanUnitExponent);
  let term = (${k}) * ${b?`(rowAnomaly * sqrt(temporalWeights[temporalWeightsOffset + row])) * (columnAnomaly * sqrt(temporalWeights[temporalWeightsOffset + column]))`:`rowAnomaly * columnAnomaly`};
  total = addFixedPoint(total, quantizeFixedPoint(term, unitExponent));
}
addFixedPointToCovarianceWords(entry, total);`}),...w(e,{id:`${i}-kept-count`,operation:`GPURasterSnapshotCovariance`,values:O,count:s,condition:`value != 0u`,output:_.keptCellCount})]}},z=64,B=450;function V(e,t,n){s(`getGPURasterSnapshotCovarianceMatrix`,`sliceCount`,t,1);let r=t*(t+1)/2,i=u(e,r*3),a=D(i.subarray(0,r*3),n),o=new Float64Array(t*t),c=0;for(let e=0;e<t;e++)for(let n=e;n<t;n++)o[e*t+n]=a[c],o[n*t+e]=a[c],c++;return o}function H(t,n,r,i=`sample`){let a=`getGPURasterSnapshotEOFDecomposition`;s(a,`modeCount`,r,1,n),e(a,i===`sample`||i===`normalized-quadrature`,`normalization must be 'sample' or 'normalized-quadrature'`);let o=n,c=Float64Array.from(t),l=0;for(let e of c)l=Math.max(l,Math.abs(e));let u=Math.floor(Math.log2(l||1)),d=Math.max(-450,Math.min(u,B)),f=Number.isFinite(u)?2**(u-d):1,p=Math.min(f,1),m=2*o;Number.isFinite(l)&&l>Number.MAX_VALUE/m&&(p=2**Math.ceil(Math.log2(m)));let h=new Map;if(p>1)for(let e=0;e<o;e++){let t=e*o,n=c[t+e];n/p*p!==n&&c.subarray(t,t+o).every((t,n)=>n===e||t===0)&&h.set(e,n)}if(p!==1)for(let e=0;e<c.length;e++)c[e]/=p;let g=new Float64Array(o*o);for(let e=0;e<o;e++)g[e*o+e]=1;let _=f/p,v=0;for(let e of c){let t=e/_;v+=t*t}for(let e=0;e<z;e++){let e=0;for(let t=0;t<o;t++)for(let n=t+1;n<o;n++)e+=(c[t*o+n]/_)**2;if(e<=1e-28*v)break;for(let e=0;e<o-1;e++)for(let t=e+1;t<o;t++)U(c,g,o,e,t)}let y=Array.from({length:o},(e,t)=>t).sort((e,t)=>{let n=c[e*o+e],r=c[t*o+t],i=r-n;if(i!==0||h.size===0)return i;let a=h.get(e)??n*p;return(h.get(t)??r*p)-a}),b=new Float32Array(r),x=new Float64Array(r),S=new Float64Array(r),C=new Float32Array(r*o),w=Math.sqrt(p),T=i===`normalized-quadrature`?1:Math.max(n-1,1),E=T/p,D=0;for(let e=0;e<o;e++)D+=Math.max(c[e*o+e],0);for(let e=0;e<r;e++){let t=y[e],n=Math.max(c[t*o+t],0),r=h.get(t);if(r===void 0)b[e]=Math.sqrt(n)*w,x[e]=n/E;else{let t=Math.max(r,0);b[e]=Math.sqrt(t),x[e]=t/T}S[e]=D>0?n/D:0;let i=0;for(let e=0;e<o;e++)Math.abs(g[e*o+t])>Math.abs(g[i*o+t])&&(i=e);let a=g[i*o+t]<0?-1:1;for(let n=0;n<o;n++)C[e*o+n]=a*g[n*o+t]}return{singularValues:b,explainedVariance:x,explainedVarianceRatio:S,temporalModes:C}}function U(e,t,n,r,i){let a=e[r*n+i];if(a===0)return;let o=e[r*n+r],s=e[i*n+i],c=(s-o)/(2*a),l=Math.sign(c||1)/(Math.abs(c)+Math.sqrt(1+c*c)),u=1/Math.sqrt(1+l*l),d=l*u;e[r*n+r]=o-l*a,e[i*n+i]=s+l*a,e[r*n+i]=0,e[i*n+r]=0;for(let a=0;a<n;a++){if(a!==r&&a!==i){let t=e[a*n+r],o=e[a*n+i],s=u*t-d*o,c=d*t+u*o;e[a*n+r]=s,e[r*n+a]=s,e[a*n+i]=c,e[i*n+a]=c}let o=t[a*n+r],s=t[a*n+i];t[a*n+r]=u*o-d*s,t[a*n+i]=d*o+u*s}}var W=k.length;async function G(e,t,n){let r=Math.max(8,Math.round(t*e)),i=Array.from({length:W},(e,t)=>t);return{columns:r,rows:t,cellCount:r*t,observations:await O(r,t,i,n)}}function K(e,t){let n=new Float32Array(e.cellCount*t);for(let r=0;r<e.cellCount;r++)for(let i=0;i<t;i++)n[r*t+i]=e.observations[r*W+i];return n}function q(e,t,n,r){let i=new Float64Array(n*n),a=new Float64Array(n),o=0;for(let s=0;s<t;s++){let t=0,c=!0;for(let i=0;i<n;i++){let a=e[s*n+i];if(!Number.isFinite(a)||Math.abs(a)>r){c=!1;break}t+=a/n}if(c){o++;for(let r=0;r<n;r++)a[r]=e[s*n+r]-t;for(let e=0;e<n;e++)for(let t=0;t<n;t++)i[e*n+t]+=a[e]*a[t]}}return{matrix:i,keptCellCount:o}}export{H as a,L as c,A as d,V as i,M as l,q as n,R as o,K as r,F as s,G as t,j as u};