import{o as e,r as t}from"./analysis-validation-error-CvcPbFHS.js";import{i as n,t as r}from"./gpu-dispatch-utils-Bq7ZJYzD.js";import{m as i,n as a,y as o}from"./construction-snapshot-DoJVhTks.js";import{n as s,u as c}from"./wgsl-common-BKrfDSni.js";import{_ as l,u,v as d,w as f,x as p}from"./gpu-contributor-utils-OuVhDNj4.js";import{s as m}from"./wgsl-kernel-nodes-fscJqtt3.js";import{a as h,i as g,n as _,o as v,r as y,t as b}from"./graph-chunk-dispatch-DLy3DHz3.js";import{n as x}from"./define-run-CmSjKmXo.js";import{c as S}from"./pointer-overlay-BrluZLp7.js";import{n as C}from"./forecast-nPuSjw5g.js";import{a as w,i as T,n as E,o as D,r as O,s as k,t as A}from"./surface-DkZ_rHAp.js";import{ai as j}from"./entry-preview-BpX85BBF.js";function M(e,n,r,i){t(e,!r||n.brierThreshold!==void 0,`brierThreshold is required with output.brierScore to define the event; supply a finite threshold`);let a=Math.fround(n.brierThreshold??0);p(e,`brierThreshold`,a);let o=Math.fround(n.intervalAlpha??.05);return t(e,Number.isFinite(o)&&o>=2*2**-126&&o<1,`intervalAlpha must have a normal float32 half-tail and be below 1 after float32 rounding; use a value in [2^-125, 1) representable in float32`),{brierThreshold:a,intervalAlpha:o,intervalMultiplier:i?P(o):0}}function N(e,t){return e.reduce((e,n)=>e*t+n,0)}function P(e){let t=e/2,n=t-.5;if(Math.abs(n)<=.425){let e=.180625-n*n;return-n*N([2509.0809287301227,33430.57558358813,67265.7709270087,45921.95393154987,13731.69376550946,1971.5909503065513,133.14166789178438,3.3871328727963665],e)/N([5226.495278852855,28729.085735721943,39307.89580009271,21213.794301586597,5394.196021424751,687.1870074920579,42.31333070160091,1],e)}let r=Math.sqrt(-Math.log(t));return r<=5?N([.0007745450142783414,.022723844989269184,.2417807251774506,1.2704582524523684,3.6478483247632045,5.769497221460691,4.630337846156546,1.4234371107496835],r-1.6)/N([1.0507500716444169e-9,.0005475938084995345,.015198666563616459,.14810397642748008,.6897673349851,1.6763848301838038,2.053191626637759,1],r-1.6):N([2.0103343992922881e-7,27115555687434876e-21,.0012426609473880784,.026532189526576124,.2965605718285049,1.7848265399172913,5.463784911164114,6.657904643501103],r-5)/N([20442631033899397e-31,1.421511758316446e-7,18463183175100545e-21,.0007868691311456133,.014875361290850615,.1369298809227358,.5998322065558879,1],r-5)}var F=256,I=16777216,L=class{id;props;estimatedCommandNodeCount;chunkPlan;chunked;scoreOptions;constructor(e){let n=a(e,[`id`,`means`,`variances`,`observations`,`output`,`brierThreshold`,`intervalAlpha`]),r=n.id??`gaussian-predictive-scores`;t(r,n.output!=null&&typeof n.output==`object`,`output.crps is required; supply an output map with one float32 row per mean`);let i=Object.freeze({...n,output:a(n.output,[`crps`,`logScore`,`brierScore`,`intervalScore`])});this.id=i.id??`gaussian-predictive-scores`,this.props=i,t(r,i.output.crps!=null,`output.crps is required; supply one float32 row per mean`),this.scoreOptions=M(r,i,!!i.output.brierScore,!!i.output.intervalScore);for(let[e,t]of[[`means`,i.means],[`variances`,i.variances],[`observations`,i.observations],...Object.entries(i.output).filter(([,e])=>e!==void 0).map(([e,t])=>[`output.${e}`,t])])for(let n of u(t))o(n,[`float32`],`${r} ${e}`);let s=i.means.length;l(r,`means.length`,s,1,b),t(r,i.variances.length>=s&&i.observations.length>=s&&Object.values(i.output).every(e=>!e||e.length>=s),`variances, observations and every requested output need one row per mean`),this.chunked=[i.means,i.variances,i.observations,...Object.values(i.output).filter(e=>e!==void 0)].some(e=>!(`buffer`in e)),this.chunkPlan=y(r,this.chunked?{means:i.means,variances:i.variances,observations:i.observations,...Object.fromEntries(Object.entries(i.output).filter(([,e])=>e!==void 0))}:{means:i.means}),g(r,i.output),this.estimatedCommandNodeCount=1+this.chunkPlan.nonemptyChunkCount,d(r,this.estimatedCommandNodeCount),f(r,Object.values(i.output),[i.means,i.variances,i.observations])}getCommandNodes(t){let{id:a,props:o}=this;v(t,a,this.chunkPlan),h(t,a,{means:o.means,variances:o.variances,observations:o.observations,...o.output});let l=[`logScore`,`brierScore`,`intervalScore`].filter(e=>o.output[e]!==void 0),d=l.length===0?``:`
  let meanValue = means[meansOffset + index];
  let observation = observations[observationsOffset + index];
  let validMoments = isFiniteBits(meanValue) && isFiniteBits(observation) && isFiniteBits(variance) && variance >= 0.0;
  let scoreNaN = bitcast<f32>(0x7fc00000u | (index & 0u));
  ${o.output.logScore?`var logarithmic = scoreNaN;
  if (validMoments && variance > 0.0) {
    let deviation = sqrt(variance);
    let standardized = error / deviation;
    logarithmic = 0.9189385332046727 + log(deviation) + 0.5 * standardized * standardized;
  }
  logScore[logScoreOffset + index] = logarithmic;`:``}
  ${o.output.brierScore?`var brier = scoreNaN;
  if (validMoments) {
    let eventOccurs = observation > f32(${this.scoreOptions.brierThreshold});
    let thresholdDifference = select(meanValue - f32(${this.scoreOptions.brierThreshold}), f32(${this.scoreOptions.brierThreshold}) - meanValue, eventOccurs);
    var difference = select(0.0, 1.0, (meanValue > f32(${this.scoreOptions.brierThreshold})) != eventOccurs);
    if (variance > 0.0) {
      let deviation = sqrt(variance);
      var smallTail = 0.0;
      // Beyond ten standard deviations the squared tail is below float32 range.
      // Guard first so extreme finite inputs need no overflowing standardization.
      if (abs(thresholdDifference) <= 10.0 * deviation) {
        smallTail = 0.5 * erfcValue(abs(thresholdDifference / deviation) * 0.7071067812);
      }
      difference = select(1.0 - smallTail, smallTail, thresholdDifference <= 0.0);
    }
    brier = difference * difference;
  }
  brierScore[brierScoreOffset + index] = brier;`:``}
  ${o.output.intervalScore?`var interval = scoreNaN;
  if (validMoments) {
    let halfWidth = f32(${this.scoreOptions.intervalMultiplier}) * sqrt(variance);
    // Centered form avoids subtracting rounded large-offset interval endpoints.
    let penalty = max(abs(error) - halfWidth, 0.0);
    interval = 2.0 * halfWidth + (2.0 / f32(${this.scoreOptions.intervalAlpha})) * penalty;
  }
  intervalScore[intervalScoreOffset + index] = interval;`:``}`,f={id:`${a}-crps`,operation:`GPUGaussianPredictiveScores`,variant:`crps-normal`,bindings:[{name:`means`,view:u(o.means)[0],type:`f32`,access:`read`},{name:`variances`,view:u(o.variances)[0],type:`f32`,access:`read`},{name:`observations`,view:u(o.observations)[0],type:`f32`,access:`read`},{name:`crps`,view:u(o.output.crps)[0],type:`f32`,access:`read_write`},...l.map(e=>({name:e,view:u(o.output[e])[0],type:`f32`,access:`read_write`}))],invocationCount:o.means.length,declarations:`${l.length?c:``}
${o.output.brierScore?s:``}
const INVERSE_SQRT_PI: f32 = 0.5641895835;
const SQRT_TWO_OVER_PI: f32 = 0.7978845608;
// erf(x) for x >= 0: the positive series below 4, 1 above.
fn errorFunction(x: f32) -> f32 {
  if (x > 4.0) { return 1.0; }
  var term = x;
  var sum = x;
  let doubledSquare = 2.0 * x * x;
  for (var n = 1u; n < 160u; n++) {
    term = term * doubledSquare / f32(2u * n + 1u);
    sum += term;
    if (term < 1.0e-9 * sum) { break; }
  }
  return 1.1283791671 * exp(-x * x) * sum;
}`,body:`let variance = variances[variancesOffset + index];
  let error = observations[observationsOffset + index] - means[meansOffset + index];
  var score = bitcast<f32>(0x7fc00000u | (index & 0u));
  if (variance == 0.0) {
    score = abs(error);
  } else if (variance > 0.0) {
    let deviation = sqrt(variance);
    let absoluteError = abs(error);
    // Match the erf cutoff before division; the ratio may exceed the float32 range.
    if (absoluteError > 5.6568542495 * deviation) {
      score = absoluteError - deviation * INVERSE_SQRT_PI;
    } else {
      let standardizedError = absoluteError / deviation;
      score = absoluteError * errorFunction(standardizedError * 0.7071067812) +
        deviation * (SQRT_TWO_OVER_PI * exp(-0.5 * standardizedError * standardizedError) - INVERSE_SQRT_PI);
    }
  }
  crps[crpsOffset + index] = score;${d}`};if(!this.chunked)return[m(t,f)];let p=this.chunkPlan.chunks.map(e=>r(a,e.length,F,t.device.limits.maxComputeWorkgroupsPerDimension)),g=`
@group(0) @binding(0) var<storage, read> chunkParameters: array<u32>;
${f.bindings.map((e,t)=>`@group(0) @binding(${t+1}) var<storage, ${e.access}> ${e.name}: array<${e.type}>;`).join(`
`)}
${f.declarations}
@compute @workgroup_size(${F})
fn main(@builtin(workgroup_id) workgroupId: vec3u,
        @builtin(num_workgroups) workgroupCount: vec3u,
        @builtin(local_invocation_index) localInvocationIndex: u32) {
  ${f.bindings.map(e=>`_ = &${e.name};`).join(`
  `)}
  let workgroupIndex = (workgroupId.z * workgroupCount.y + workgroupId.y) * workgroupCount.x + workgroupId.x;
  if (workgroupIndex >= ${I}u) { return; }
  let index = workgroupIndex * ${F}u + localInvocationIndex;
  let rowCount = chunkParameters[1];
  if (index >= rowCount) { return; }
  ${f.bindings.map(e=>`let ${e.name}Offset = arrayLength(&${e.name}) - rowCount;`).join(`
  `)}
  ${f.body}
}`,{slots:y,nodes:b}=_(t,{id:`${a}-chunks`,plan:this.chunkPlan});return[...b,...this.chunkPlan.chunks.filter(e=>e.length>0).map(t=>{let r=y[t.chunkIndex],o=f.bindings.map(e=>({...e,view:t.views[e.name]}));return e({id:`${a}-crps-${t.chunkIndex}`,workload:{operation:`GPUGaussianPredictiveScores`,variant:`crps-normal`,commandCount:1,maximumInvocationCount:t.length,maximumWorkgroupCount:p[t.chunkIndex].x*p[t.chunkIndex].y*p[t.chunkIndex].z},resources:[{buffer:r,usage:`storage-read`},...o.map(e=>({buffer:e.view,usage:e.access===`read`?`storage-read`:`storage-read-write`}))],compile:({device:e})=>{let a=new n(e,{id:`gaussian-predictive-scores-chunk`,source:g,shaderLayout:{bindings:[{name:`chunkParameters`,group:0,location:0,type:`read-only-storage`},...o.map((e,t)=>({name:e.name,group:0,location:t+1,type:e.access===`read`?`read-only-storage`:`storage`}))]}});return{encode:({computePass:e,getBuffer:n})=>a.dispatch(e,{bindings:{chunkParameters:i(r,n),...Object.fromEntries(o.map(e=>[e.name,i(e.view,n)]))},...p[t.chunkIndex]}),destroy:()=>a.destroy()}}})})]}},R=360,z=16,B=14,V={parameter:j[0],logarithmic:!0},H={parameter:j[1]},U=2;function W({random:e,world:t}){let n=C(e,t,R);return{...n,mesh:A(n.panel,z,B),spreadSamples:T(V,z),biasSamples:T(H,B),surfaceCache:{key:``,values:new Float32Array,minimum:{index:-1,value:NaN}}}}function G(e,t,n,r){let i=new Float32Array(e.count),a=new Float32Array(e.count);for(let o=0;o<e.count;o++){i[o]=e.baseline[o]+n;let s=t*Math.exp(r*e.baseline[o]);a[o]=s*s}return{means:i,variances:a}}function K(e,t,n,r){let i=e.allocate(`${t}-means`,`float32`,n.count),a=e.allocate(`${t}-variances`,`float32`,n.count),o=e.allocate(`${t}-crps`,`float32`,n.count);return e.graph.add(new L({id:t,means:i.view,variances:a.view,observations:r.view,output:{crps:o.view}})),{means:i,variances:a,crps:o}}function q(e,t){let n=e.upload(`observations`,`float32`,t.residuals),r=K(e,`gaussian-scores`,t,n),i=K(e,`gaussian-scores-sweep`,t,n);return{outputs:{crps:r.crps,sweep:i,sweepTarget:e.allocate(`sweep-target`,`float32`,224*t.count),positions:e.upload(`positions`,`float32x2`,t.positions),meshPositions:e.upload(`mesh-positions`,`float32x2`,t.mesh.positions),meshIndices:e.upload(`mesh-indices`,`uint32`,t.mesh.indices),meshOwners:e.upload(`mesh-owners`,`uint32`,t.mesh.owners)},update(e){let n=G(t,e.spread,e.bias,e.wetSpread);r.means.write(n.means),r.variances.write(n.variances)}}}var J=x({parameters:j,caption:`Gaussian CRPS of Helene day-two rain at Carolina stations; mean = day-one rain + bias, sd = spread (scenario). Right: mean CRPS over (spread, bias).`,createInputs:W,build:q,async afterRun({device:e,compiled:t,inputs:n,outputs:r,values:i,upload:a}){let o=n.surfaceCache,s=String(i.wetSpread);if(o.key!==s){let a=await k({device:e,compiled:t,pointCount:224,prepare:e=>{let t=G(n,n.spreadSamples[e%z],n.biasSamples[Math.floor(e/z)],i.wetSpread);r.sweep.means.write(t.means),r.sweep.variances.write(t.variances)},source:r.sweep.crps,destination:r.sweepTarget,length:n.count}),c=Float32Array.from({length:224},(e,t)=>{let r=0;for(let e=0;e<n.count;e++)r+=a[t*n.count+e];return r/n.count});o.key=s,o.values=c;let l=O(Float32Array.from(c,e=>-e));o.minimum={index:l.index,value:-l.value}}return{surface:a(`surface`,`float32`,Float32Array.from(o.values,e=>Number.isFinite(e)?Math.min(e-o.minimum.value,U):NaN))}},interaction:E({hint:`predictive sd and bias`,rectangle:({inputs:e})=>e.panel,x:V,y:H,decorate(e,{inputs:t,outputs:n,peek:r}){let i=[w(t.panel),{shape:`crosshair`,at:D(t.panel,V,H,e.spread,e.bias)}],{minimum:a}=t.surfaceCache;if(a.index>=0){let e=t.spreadSamples[a.index%z],n=t.biasSamples[Math.floor(a.index/z)];i.push({shape:`ring`,at:D(t.panel,V,H,e,n),radius:.03})}let o=r(n.crps),s=0;if(o){for(let e=0;e<t.count;e++)s+=o[e];s/=t.count}return{glyphs:i,spotlight:null,readout:o?`sd ${S(e.spread,1)} · bias ${S(e.bias,1)} · CRPS ${S(s,2)}${a.index>=0?` (best ${S(a.value,2)})`:``}`:`sd ${e.spread} · bias ${e.bias}`}}}),draw:({inputs:e,outputs:t,extra:n})=>[{layer:`dots`,positions:t.positions,values:t.crps,ramp:`sequential`,range:[0,2],radius:5},...n?[{layer:`polygons`,positions:t.meshPositions,indices:t.meshIndices,owners:t.meshOwners,values:n.surface,triangleCount:e.mesh.triangleCount,ramp:`sequential`,range:[0,U],bands:12}]:[]]});export{J as default};