import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{C as t,D as n,I as r,N as i,O as a,_ as o,j as s,v as c,w as l,x as u}from"./gpu-contributor-utils-OuVhDNj4.js";import{d,n as f,r as p}from"./construction-snapshot-DoJVhTks.js";import{i as m,l as h,r as g,s as _,t as v}from"./fixed-point-accumulator-UHrsJ1AF.js";import{a as y,s as b}from"./graph-chunk-dispatch-DLy3DHz3.js";import{u as x}from"./graph-k_NDdRny.js";import{c as S,i as C,t as w}from"./splat-frame-port-TZgT9z1c.js";import{s as T}from"./splat-limits-CvlJG0xx.js";import{p as E,r as D}from"./wgsl-common-BKrfDSni.js";import{d as O,s as k,t as A}from"./wgsl-kernel-nodes-fscJqtt3.js";import{n as j,r as M}from"./splat-composite-nodes-fbUvS-qP.js";var N=`gpu-splat-feature-lifting`,P={minimumAlpha:0,minimumSimilarity:1,minimumMaskVote:2,maskLogitThreshold:3},F=65536;function I(e={},t=N){let n=e.minimumAlpha??.00392156862745098,r=e.minimumSimilarity??.5,i=e.minimumMaskVote??.5,a=e.maskLogitThreshold??0;return u(t,`minimumAlpha`,n,0,1),u(t,`minimumSimilarity`,r,-1,1),u(t,`minimumMaskVote`,i,0,1),u(t,`maskLogitThreshold`,a),Float32Array.of(n,r,i,a)}var L=`GPUSplatFeatureLifting`,R=3,z=2,B=`${F}.0`;function V(e,n){let{id:r,views:i,settings:a,rowCount:s,scratchWords:c,mode:l,featureCount:u}=n,f=l===`feature`?u+z:1;for(let[n,i]of[[`accumulation scratch`,c],[`settings and status scratch`,Math.max(f,4)]]){let a=i*4;t(e.device,r,n,a,`reduce the Gaussian row count or featureCount`),o(r,`${n} byteLength`,a,0,e.device.limits.maxBufferSize,`device.limits.maxBufferSize`)}let{parameters:p,nodes:h}=b(e,`${r}-settings`,a),g=d(e,`${r}-prepared`,`float32`,f),_=d(e,`${r}-loss`,`uint32`,R),v=d(e,`${r}-frame-loss`,`uint32`,1),y=d(e,`${r}-frame-precision`,`uint32`,1),x=s?d(e,`${r}-accumulation`,`uint32`,c):void 0;h.push(A(e,{id:`${r}-clear-loss`,operation:L,view:_,type:`u32`,value:`0u`}),U(e,n,p,g)),x&&h.push(m(e,{id:`${r}-clear-accumulation`,operation:L,words:x}));for(let[t,a]of i.entries()){let i=`${r}-view-${t}`,o=a.frame.sceneRows.length?x:void 0,s=M({id:i,operation:L,frame:a.frame,parameters:o?p:void 0,maximumTileSplats:n.maximumTileSplats,candidateOverflow:v,precisionStatus:{precisionCullCount:y},...o?H(n,a,o):{},finish:``});h.push(...j(e,o?s:{...s,walk:void 0}),W(e,i,_,v,y,a.complete))}return x&&h.push(G(e,n,p,g,x)),h.push(K(e,n,g,_,x)),h}function H(e,t,n){let{mode:r,featureCount:i,weightUnit:a,featureUnit:o}=e,s=`
if (!isFiniteValue(readParameters(${P.minimumAlpha}u))
  || readParameters(${P.minimumAlpha}u) < 0.0
  || readParameters(${P.minimumAlpha}u) > 1.0) { return; }
${t.complete?`if (readImageComplete(0u) != 1u) { return; }`:``}
${t.validity?`if (readPixelValidity(index) == 0u) { return; }`:``}`,c=r===`feature`?`
let pixelBase = index * ${i}u;
for (var component = 0u; component < ${i}u; component++) {
  let componentValue = readPixelValues(pixelBase + component);
  if (!isFiniteValue(componentValue) || abs(componentValue) > ${B}) {
    return;
  }
}`:t.values.format===`uint32`?`let foreground = readPixelValues(index) != 0u;`:`
let logit = readPixelValues(index);
let logitThreshold = readParameters(${P.maskLogitThreshold}u);
if (!isFiniteValue(logit) || !isFiniteValue(logitThreshold)) { return; }
let foreground = logit > logitThreshold;`,l=r===`feature`?`
  for (var component = 0u; component < ${i}u; component++) {
    let featureValue = readPixelValues(pixelBase + component);
    let quantizedFeature = quantizeFixedPoint(weight * featureValue, ${o});
    let nonzeroFeature = (bitcast<u32>(featureValue) & 0x7fffffffu) != 0u;
    lostTerm = lostTerm || (nonzeroFeature && all(quantizedFeature == vec3u(0u)));
    addFixedPointToScratch(channelBase + 1u + component, quantizedFeature);
  }`:`
  if (foreground) {
    addFixedPointToScratch(channelBase + 1u, quantizedWeight);
  }`;return{inputs:{pixelValues:t.values,...t.validity?{pixelValidity:t.validity}:{},...t.complete?{imageComplete:t.complete}:{}},atomicOutputs:{scratch:n},declarations:`${E}
${g}
${_(`scratch`)}`,initialize:`${s}
${c}`,visit:`
if (weight > 0.0) {
  let channelBase = row * ${i+1}u;
  let quantizedWeight = quantizeFixedPoint(weight, ${a});
  var lostTerm = all(quantizedWeight == vec3u(0u));
  addFixedPointToScratch(channelBase, quantizedWeight);${l}
  if (lostTerm) { atomicOr(&scratch[scratchOffset + ${e.scratchWords-1}u], 1u); }
}`}}function U(e,t,n,r){let{featureCount:i,mode:a,query:o}=t,s=a===`feature`,c=h(1,i),l=!s&&t.views.some(e=>e.values.format===`float32`),u=s?P.minimumSimilarity:P.minimumMaskVote;return k(e,{id:`${t.id}-prepare`,operation:L,invocationCount:1,bindings:[O(`parameters`,n),O(`prepared`,r,`read_write`),...o?[O(`queryVector`,o)]:[]],declarations:s?`${E}\n${g}`:E,body:`
prepared[preparedOffset] = 0.0;
let alphaThreshold = parameters[parametersOffset + ${P.minimumAlpha}u];
let scoreThreshold = parameters[parametersOffset + ${u}u];
if (!isFiniteValue(alphaThreshold) || alphaThreshold < 0.0 || alphaThreshold > 1.0
  || !isFiniteValue(scoreThreshold) || scoreThreshold < ${s?`-1.0`:`0.0`}
  || scoreThreshold > 1.0) { return; }
${l?`let logitThreshold = parameters[parametersOffset + ${P.maskLogitThreshold}u];
if (!isFiniteValue(logitThreshold)) { return; }`:``}
${s?`
var queryScale = 0.0;
for (var component = 0u; component < ${i}u; component++) {
  let componentValue = queryVector[queryVectorOffset + component];
  if (!isFiniteValue(componentValue) || abs(componentValue) > ${B}) {
    return;
  }
  queryScale = max(queryScale, abs(componentValue));
}
if (!(queryScale > 0.0)) { return; }
queryScale = max(queryScale, 0x1p-126f);
var squaredNorm = vec3u(0u);
for (var component = 0u; component < ${i}u; component++) {
  let scaledComponent = queryVector[queryVectorOffset + component] / queryScale;
  squaredNorm = addFixedPoint(squaredNorm,
    quantizeFixedPoint(scaledComponent * scaledComponent, ${c}));
  prepared[preparedOffset + ${z}u + component] = scaledComponent;
}
let decodedNorm = getFixedPointFloat(squaredNorm, ${c});
if (!(decodedNorm > 0.0)) { return; }
prepared[preparedOffset + 1u] = sqrt(decodedNorm);`:``}
prepared[preparedOffset] = 1.0;`})}function W(e,t,n,r,i,a){return k(e,{id:`${t}-merge-loss`,operation:L,invocationCount:1,bindings:[O(`loss`,n,`read_write`),O(`frameLoss`,r),O(`framePrecision`,i),...a?[O(`imageComplete`,a)]:[]],body:`
loss[lossOffset] |= frameLoss[frameLossOffset];
loss[lossOffset + 1u] += framePrecision[framePrecisionOffset];
${a?`loss[lossOffset + 2u] |= select(0u, 1u, imageComplete[imageCompleteOffset] != 1u);`:``}`})}function G(e,t,n,r,i){let{id:a,rowCount:o,featureCount:s,weightUnit:c,featureUnit:l,output:u,mode:d}=t,f=d===`feature`,p=h(1,s),m=f?P.minimumSimilarity:P.minimumMaskVote,_=f?`
let meanBase = meanOffset + index * ${s}u;
var meanScale = 0.0;
for (var component = 0u; component < ${s}u; component++) {
  var componentMean = getNaN();
  if (observed) {
    let weightedSum = readSum(channelBase + 1u + component, ${l});
    componentMean = weightedSum / totalWeight;
    meanScale = max(meanScale, abs(componentMean));
  }
  mean[meanBase + component] = componentMean;
}
if (canClassify && meanScale > 0.0) {
  var dotProduct = vec3u(0u);
  var squaredNorm = vec3u(0u);
  for (var component = 0u; component < ${s}u; component++) {
    let scaledMean = mean[meanBase + component] / meanScale;
    let scaledQuery = prepared[preparedOffset + ${z}u + component];
    dotProduct = addFixedPoint(dotProduct,
      quantizeFixedPoint(scaledMean * scaledQuery, ${p}));
    squaredNorm = addFixedPoint(squaredNorm,
      quantizeFixedPoint(scaledMean * scaledMean, ${p}));
  }
  let decodedDotProduct = getFixedPointFloat(dotProduct, ${p});
  let meanNorm = sqrt(getFixedPointFloat(squaredNorm, ${p}));
  score = clamp(decodedDotProduct / (meanNorm * prepared[preparedOffset + 1u]), -1.0, 1.0);
}`:`
if (canClassify) {
  score = clamp(readSum(channelBase + 1u, ${c}) / totalWeight, 0.0, 1.0);
}`;return k(e,{id:`${a}-publish-rows`,operation:L,invocationCount:o,bindings:[O(`scratch`,i),O(`prepared`,r),O(`parameters`,n),O(`weightSum`,u.weightSum,`read_write`),O(`scores`,u.scores,`read_write`),O(`labels`,u.labels,`read_write`),O(`validity`,u.validity,`read_write`),...u.mean?[O(`mean`,u.mean,`read_write`)]:[]],declarations:`
${g}
${D}
${E}
fn readSum(cell: u32, unitExponent: i32) -> f32 {
  let base = scratchOffset + cell * 3u;
  let words = vec3u(scratch[base], scratch[base + 1u], scratch[base + 2u]);
  return getFixedPointFloat(words, unitExponent);
}`,body:`
let channelBase = index * ${s+1}u;
let totalWeight = readSum(channelBase, ${c});
let observed = totalWeight > 0.0;
let canClassify = observed && prepared[preparedOffset] == 1.0;
var score = getNaN();
${_}
let classified = isFiniteValue(score);
var label = 0xffffffffu;
if (classified) {
  label = select(0u, 1u, score >= parameters[parametersOffset + ${m}u]);
}
weightSum[weightSumOffset + index] = totalWeight;
scores[scoresOffset + index] = score;
labels[labelsOffset + index] = label;
validity[validityOffset + index] = select(0u, 1u, classified);`})}function K(e,t,n,r,i){let{status:a}=t.output;return k(e,{id:`${t.id}-publish-status`,operation:L,invocationCount:1,bindings:[O(`prepared`,n),O(`loss`,r),O(`candidateOverflow`,a.candidateOverflow,`read_write`),O(`precisionCullCount`,a.precisionCullCount,`read_write`),O(`inputIncomplete`,a.inputIncomplete,`read_write`),O(`complete`,a.complete,`read_write`),...i?[O(`scratch`,i)]:[],...a.approximation?[O(`approximation`,a.approximation,`read_write`)]:[]],body:`
let capacityLoss = loss[lossOffset];
let precisionLoss = loss[lossOffset + 1u];
let incompleteSource = loss[lossOffset + 2u];
let numericalLoss = ${i?`scratch[scratchOffset + ${t.scratchWords-1}u]`:`0u`};
candidateOverflow[candidateOverflowOffset] = capacityLoss;
precisionCullCount[precisionCullCountOffset] = precisionLoss;
inputIncomplete[inputIncompleteOffset] = incompleteSource;
${a.approximation?`approximation[approximationOffset] = numericalLoss;`:``}
complete[completeOffset] = select(0u, 1u,
  prepared[preparedOffset] == 1.0
  && (capacityLoss | precisionLoss | incompleteSource | numericalLoss) == 0u);`})}var q=1024,J=4294967232,Y=[`candidateOverflow`,`precisionCullCount`,`inputIncomplete`,`complete`,`approximation`],X=[[`weightSum`,`float32`],[`scores`,`float32`],[`labels`,`uint32`],[`validity`,`uint32`]],Z=class{id;estimatedCommandNodeCount;plan;graphViews;bindingViews;constructor(t){let n=f(t,[`id`,`mode`,`views`,`featureCount`,`query`,`parameters`,`maximumTileSplats`,`minimumAlpha`,`minimumSimilarity`,`minimumMaskVote`,`maskLogitThreshold`,`output`]),u=n.id??`gpu-splat-feature-lifting`;this.id=u;let d=n.mode;e(u,d===`feature`||d===`mask`,`mode must be 'feature' or 'mask'`);let m=n.views;e(u,Array.isArray(m),`views must be an array`);let g=m.length;o(u,`views count`,g,1,64,`GPU_SPLAT_FEATURE_LIFTING_MAXIMUM_VIEW_COUNT`);let _=Array.from({length:g},(e,t)=>m[t]),y=n.maximumTileSplats??4096;o(u,`maximumTileSplats`,y,1,T,`GPU_SPLAT_MAXIMUM_TILE_SPLATS`);let b={parameters:n.parameters},E={...b},D=n.query,O=d===`feature`?n.featureCount??0:1;d===`feature`?(o(u,`featureCount`,O,1,q,`GPU_SPLAT_FEATURE_LIFTING_MAXIMUM_FEATURE_COUNT`),e(u,D!=null,`query must be a packed float32 feature vector`),s(D,[`float32`],`${u} query`),i(u,`query`,D,O),b.query=E.query=D):(e(u,D===void 0,`query requires mode 'feature'`),e(u,n.featureCount===void 0,`featureCount requires mode 'feature'`));let k=n.parameters??I(n,u);n.parameters&&(s(n.parameters,[`float32`],`${u} parameters`),i(u,`parameters`,n.parameters,4));let A=0,j=0,M=w(u),N=new WeakMap,P=_.map((t,n)=>{let r=`views[${n}]`;e(u,typeof t==`object`&&!!t&&!Array.isArray(t),`${r} must be given as an object`);let c=f(t,[`frame`,`values`,`validity`,`status`]);e(u,c.frame!=null&&typeof c.frame==`object`&&!Array.isArray(c.frame),`${r}.frame must be given as an object`);let l=f(c.frame,[`width`,`height`,`tileSize`,`rowCount`,`cameraKind`,`cameraParameters`,`records`,`tileOffsets`,`sceneRows`,`status`]);o(u,`${r}.frame.rowCount`,l.rowCount,0,x,`GPU_SPLAT_FRAME_MAXIMUM_ROW_COUNT`);let p=N.get(l.status);p===void 0&&(p=C(u,l.status),N.set(l.status,p));let{frame:m}=S(u,{...l,status:p});e(u,m.cameraKind===`perspective`||m.cameraKind===`orthographic`,`${r}.frame.cameraKind must be 'perspective' or 'orthographic'`),n===0&&(j=m.rowCount),e(u,m.rowCount===j,`${r}.frame.rowCount must match views[0] (${j})`);let h=m.width*m.height;A+=h;let g=h*O;a(u,`${r}.values word count`,g,J),s(c.values,d===`feature`?[`float32`]:[`float32`,`uint32`],`${u} ${r}.values`),i(u,`${r}.values`,c.values,g),c.validity!==void 0&&(s(c.validity,[`uint32`],`${u} ${r}.validity`),i(u,`${r}.validity`,c.validity,h));let _=M(`${r}.status`,c.status,[`complete`]);c.status!==void 0&&e(u,_.complete!==void 0,`${r}.status.complete must be given`);for(let[e,t]of Object.entries(_))b[`${r}.status.${e}`]=t;E[`${r}.status.complete`]=_.complete;let v=j>0&&m.sceneRows.length>0;for(let e of[`cameraParameters`,`records`,`tileOffsets`,`sceneRows`])b[`${r}.frame.${e}`]=m[e],v&&e!==`cameraParameters`&&(E[`${r}.frame.${e}`]=m[e]);for(let[e,t]of Object.entries(p))b[`${r}.frame.status.${e}`]=t;return E[`${r}.frame.status.overflow`]=m.status.overflow,E[`${r}.frame.status.precisionCullCount`]=m.status.precisionCullCount,b[`${r}.values`]=c.values,b[`${r}.validity`]=c.validity,v&&(E[`${r}.values`]=c.values,E[`${r}.validity`]=c.validity),{frame:m,values:c.values,validity:c.validity,complete:_.complete}});o(u,`sum of view width * height`,A,1,v,`FIXED_POINT_MAXIMUM_TERM_COUNT`);let L=j*(O+1)*3+Number(j>0);a(u,`accumulation scratch word count`,L,J),e(u,n.output!=null&&typeof n.output==`object`&&!Array.isArray(n.output),`output must be given as an object`);let R=f(n.output,[`weightSum`,`scores`,`labels`,`validity`,`mean`,`status`]);e(u,R.status!=null&&typeof R.status==`object`&&!Array.isArray(R.status),`output.status must be given as an object`);let z=p(u,R.status,Y),B={...R,status:z},V={};for(let[e,t]of X){let n=`output.${e}`,r=B[e];s(r,[t],`${u} ${n}`),i(u,n,r,j),V[n]=r,j>0&&(E[n]=r)}if(d===`feature`){let t=B.mean;e(u,t!=null,`output.mean must be a packed float32 feature matrix`),s(t,[`float32`],`${u} output.mean`),i(u,`output.mean`,t,j*O),V[`output.mean`]=t,j>0&&(E[`output.mean`]=t)}else e(u,B.mean===void 0,`output.mean requires mode 'feature'`);for(let t of Y){let n=`output.status.${t}`,r=z[t];r===void 0?e(u,t===`approximation`,`${n} must be a packed uint32 scalar`):(s(r,[`uint32`],`${u} ${n}`),i(u,n,r,1),V[n]=E[n]=r)}l(u,V,b);let H=new Map;for(let[t,n]of Object.entries(V)){let i=r(n),a=H.get(i);e(u,a===void 0,`${t} must use a different buffer from ${a}`),H.set(i,t)}this.plan={id:u,mode:d,views:P,query:D,output:B,settings:k,maximumTileSplats:y,rowCount:j,featureCount:O,scratchWords:L,weightUnit:h(1,A),featureUnit:h(d===`feature`?F:1,A)},this.graphViews=[...Object.values(b),...Object.values(V)],this.bindingViews=E,this.estimatedCommandNodeCount=P.length*4+3+Number(!n.parameters)+(j>0?2:0),c(u,this.estimatedCommandNodeCount)}getCommandNodes(e){return n(this.id,e,this.graphViews),y(e,this.id,this.bindingViews),V(e,this.plan)}};export{q as n,I as r,Z as t};