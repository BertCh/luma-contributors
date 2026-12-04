import{g as e,n as t,r as n}from"./construction-snapshot-DoJVhTks.js";import{r}from"./analysis-validation-error-CvcPbFHS.js";import{C as i,D as a,N as o,O as s,_ as c,j as l,v as u,w as d}from"./gpu-contributor-utils-OuVhDNj4.js";import{r as f}from"./object-detection-parameters-DjXN5atB.js";import{rt as p}from"./dist-DkmyNt-b.js";import{b as m}from"./spatial-context-DmS4L1rK.js";import{i as h}from"./graph-chunk-dispatch-DLy3DHz3.js";import{a as g,i as _,n as v,r as y}from"./gpu-image-object-detection-mJvspIvX.js";import{u as b}from"./wgsl-kernel-nodes-fscJqtt3.js";import{p as x}from"./wgsl-common-BKrfDSni.js";import{n as S}from"./define-run-CmSjKmXo.js";import{o as C,s as w}from"./labels-DCti69jO.js";import{As as T}from"./entry-preview-BpX85BBF.js";var E=`dfine-object-detection-head`,D=4194304,O={queryCount:300,inputSize:640};function k(e,t){return r(e,t===`nano`||t===`small`,`model must be 'nano' or 'small'`),{...O,hiddenWidth:t===`nano`?128:256}}function A(e){let{model:n,classCount:r=80,maximumBufferBytes:i=D}=t(e,[`model`,`classCount`,`maximumBufferBytes`]);return j(E,k(E,n),r,i)}function j(e,{hiddenWidth:t},n,r){c(e,`classCount`,n,1,256),c(e,`weights.maximumBufferBytes`,r,4,D);let i=[0],a={},o=(t,...n)=>{let o=n.reduce((e,t)=>e*t,1);s(e,`weights.${t} bytes`,o*4,r);let c=i.length-1,l=Math.ceil(i[c]/64)*64;(l+o)*4>r&&(c=i.push(0)-1,l=0),a[t]={buffer:c,offset:l,shape:n},i[c]=l+o},l=(e,t,n)=>{o(`${e}.weight`,t,n),o(`${e}.bias`,n)},u=(e,n)=>{l(`${e}.layers.0`,t,t),l(`${e}.layers.1`,t,t),l(`${e}.layers.2`,t,n)};u(`pre_bbox_head`,4);for(let e=0;e<3;e++)u(`dec_bbox_head.${e}`,132);l(`dec_score_head.2`,t,n);let d=`decoder.lqe_layers.2.reg_conf`;return l(`${d}.layers.0`,20,64),l(`${d}.layers.1`,64,1),{maximumBufferBytes:r,bufferLengths:i,tensors:a}}var M=4,N=.5*M,P=-1,F=-5,I=16,ee=Array.from({length:33},(e,t)=>{let n=t-I,r=Math.abs(n)===I?4:Math.expm1(Math.log1p(N)*Math.abs(n)/(I-1));return b(Math.sign(n)*r)});function L(e,{queryCount:t,hiddenWidth:n},r,i,a){let o=e.integers(`invalid-head`,1);e.dispatch(`clear-invalid-head`,1,[[`invalid`,o,`read_write`]],`invalid[invalidOffset] = 0u;`);let s=(n,r,i,a)=>{let s=e.linear(n,r,[t,i,a],o);return e.write(`head-relu`,s.length,[[`source`,s]],`destination[destinationOffset + index] = max(source[sourceOffset + index], 0.0);`)},c=(r,i,a)=>{let c=s(`${r}.layers.0`,i,n,n),l=s(`${r}.layers.1`,c,n,n);return e.linear(`${r}.layers.2`,l,[t,n,a],o)},l=c(`pre_bbox_head`,i[0],4),u=e.write(`initial-reference-boxes`,l.length,[[`anchors`,a],[`deltas`,l]],`
let anchor = anchors[anchorsOffset + index];
let delta = deltas[deltasOffset + index];
var probability = ${P}.0;
if (isFiniteValue(anchor) && anchor >= 0.0 && anchor <= 1.0 && isFiniteValue(delta)) {
  let logOdds = log(max(anchor, 1e-5)) - log(max(1.0 - anchor, 1e-5));
  let logit = logOdds + delta;
  let tail = exp(-abs(logit));
  probability = select(tail, 1.0, logit >= 0.0) / (1.0 + tail);
}
destination[destinationOffset + index] = probability;
`,x),d=c(`dec_bbox_head.0`,i[0],132);for(let t=1;t<3;t++){let n=e.sum(i[t],i[t-1]),r=c(`dec_bbox_head.${t}`,n,132);d=e.sum(r,d)}let f=e.floats(`corner-distances`,t*4),p=e.floats(`quality-features`,t*20);e.dispatch(`integrate-corner-distributions`,f.length,[[`distributions`,d],[`distances`,f,`read_write`],[`qualityFeatures`,p,`read_write`]],`
let firstBin = distributionsOffset + index * 33u;
let firstStatistic = qualityFeaturesOffset + index * 5u;
var largest = distributions[firstBin];
// contract-allow: single-invocation bounded D-FINE checkpoint axis of 33 bins per side.
for (var binIndex = 0u; binIndex < 33u; binIndex++) {
  let logit = distributions[firstBin + binIndex];
  if (!isFiniteValue(logit)) {
    distances[distancesOffset + index] = ${F}.0;
    qualityFeatures[firstStatistic] = 0.0;
    qualityFeatures[firstStatistic + 1u] = 0.0;
    qualityFeatures[firstStatistic + 2u] = 0.0;
    qualityFeatures[firstStatistic + 3u] = 0.0;
    qualityFeatures[firstStatistic + 4u] = 0.0;
    return;
  }
  largest = max(largest, logit);
}
var mass = 0.0;
var moment = 0.0;
var topMasses = vec4f(0.0);
// contract-allow: single-invocation bounded D-FINE checkpoint axis of 33 bins per side.
for (var binIndex = 0u; binIndex < 33u; binIndex++) {
  let relativeMass = exp(distributions[firstBin + binIndex] - largest);
  mass += relativeMass;
  moment += relativeMass * DFINE_PROJECTION[binIndex];
  topMasses = max(topMasses, min(vec4f(1.0, topMasses.xyz), vec4f(relativeMass)));
}
let topProbabilities = topMasses / mass;
distances[distancesOffset + index] = moment / mass;
qualityFeatures[firstStatistic] = topProbabilities.x;
qualityFeatures[firstStatistic + 1u] = topProbabilities.y;
qualityFeatures[firstStatistic + 2u] = topProbabilities.z;
qualityFeatures[firstStatistic + 3u] = topProbabilities.w;
qualityFeatures[firstStatistic + 4u] = dot(topProbabilities, vec4f(0.25));
`,`
${x}
const DFINE_PROJECTION = array<f32, 33>(${ee.join(`, `)});
`);let m=e.floats(`dfine-decoded-boxes`,t*4);e.dispatch(`decode-corner-distances`,t,[[`initialBoxes`,u],[`distances`,f],[`boxes`,m,`read_write`]],`
let referenceWord = initialBoxesOffset + index * 4u;
let distanceWord = distancesOffset + index * 4u;
let outputWord = boxesOffset + index * 4u;
let center = vec2f(initialBoxes[referenceWord], initialBoxes[referenceWord + 1u]);
let extent = vec2f(initialBoxes[referenceWord + 2u], initialBoxes[referenceWord + 3u]);
let nearCorrection = vec2f(distances[distanceWord], distances[distanceWord + 1u]);
let farCorrection = vec2f(distances[distanceWord + 2u], distances[distanceWord + 3u]);
if (any(center == vec2f(${P}.0)) ||
    any(extent == vec2f(${P}.0)) ||
    any(nearCorrection == vec2f(${F}.0)) ||
    any(farCorrection == vec2f(${F}.0))) {
  // The publisher counts the zero extent as invalid and still ranks the query's scores.
  boxes[outputWord] = 0.0;
  boxes[outputWord + 1u] = 0.0;
  boxes[outputWord + 2u] = 0.0;
  boxes[outputWord + 3u] = 0.0;
  return;
}
let unit = extent / ${M}.0;
let nearCorner = center - (vec2f(${M/2}.0) + nearCorrection) * unit;
let farCorner = center + (vec2f(${M/2}.0) + farCorrection) * unit;
let refinedCenter = 0.5 * (nearCorner + farCorner);
let refinedExtent = farCorner - nearCorner;
boxes[outputWord] = refinedCenter.x;
boxes[outputWord + 1u] = refinedCenter.y;
boxes[outputWord + 2u] = refinedExtent.x;
boxes[outputWord + 3u] = refinedExtent.y;
`);let h=`dec_score_head.2`;e.dispatch(`check-score-bias`,r,[[`scoreBias`,e.weight(`${h}.bias`)],[`invalid`,o,`atomic`]],`
if (!isFiniteValue(scoreBias[scoreBiasOffset + index])) {
  atomicOr(&invalid[invalidOffset], 1u);
}
`,x);let g=e.linear(h,i[2],[t,n,r],o),_=`decoder.lqe_layers.2.reg_conf`,v=s(`${_}.layers.0`,p,20,64),y=e.linear(`${_}.layers.1`,v,[t,64,1],o);return{boxes:m,logits:e.write(`quality-adjusted-class-logits`,g.length,[[`classLogits`,g],[`quality`,y]],`
destination[destinationOffset + index] =
  classLogits[classLogitsOffset + index] + quality[qualityOffset + index / ${r}u];
`),invalid:o}}var te=8,ne=256,re=8192,R=new WeakMap,z=class{id;estimatedCommandNodeCount;plan;cache=new WeakMap;constructor(e){this.plan=B(e),this.id=this.plan.id,this.estimatedCommandNodeCount=this.plan.estimatedCommandNodeCount}getCommandNodes(e){let t=this.cache.get(e);if(t)return t;let{id:n,device:o,inputs:s,outputs:c,largestScratchBytes:l}=this.plan,u=[...Object.values(s),...Object.values(c)];r(n,e.device===o,`graph.device must match device`),a(n,e,u),i(e.device,n,`largest planned scratch`,l,`reduce classCount or select nano`);let d=R.get(e)??0;R.set(e,d+1);let f=new g(e,n,this.plan.layout,this.plan.weightViews,`${E}-scratch-${d}`),{boxes:p,logits:m,invalid:h}=L(f,this.plan.topology,this.plan.classCount,this.plan.decoderQueries,this.plan.referenceBoxes);_(f,this.plan,p,m,h);let v=Object.freeze(f.nodes);return this.cache.set(e,v),v}};function B(a){let{id:f=E,device:g,grid:_,spatialContext:b,model:x,classCount:S=80,decoderQueries:C,referenceBoxes:w,weights:T,parameters:O,output:A}=t(a,[`id`,`device`,`grid`,`spatialContext`,`model`,`classCount`,`decoderQueries`,`referenceBoxes`,`weights`,`parameters`,`output`]);r(f,g?.type===`webgpu`,`device must support WebGPU compute`);let M=k(f,x),{queryCount:N,hiddenWidth:P}=M,{pixelInterpretation:F}=y(f,_,M,m(f,b));r(f,!!T,`weights must supply packed float32 buffers`);let{buffers:I,maximumBufferBytes:ee=D}=t(T,[`buffers`,`maximumBufferBytes`]),L=j(f,M,S,ee);r(f,Array.isArray(I),`weights.buffers must be an array of packed float32 shards`);let R=[...I];o(f,`weights.buffers`,R,L.bufferLengths.length),r(f,Array.isArray(C),`decoderQueries must be an array of packed float32 views`);let z=[...C];o(f,`decoderQueries`,z,3);let{limits:B}=g,V=(t,n,a,c)=>{l(n,[a],{id:f,contributor:`GPUDFineObjectDetectionHead`},t),o(f,t,n,c),r(f,(n.buffer.usage&p.STORAGE)!==0,`${t} buffer usage must include Buffer.STORAGE`);let u=e(n)*4,d=n.byteOffset-u,m=u+n.rowByteLength*c;return r(f,d%B.minStorageBufferOffsetAlignment===0,`${t} binding offset must be a multiple of ${B.minStorageBufferOffsetAlignment}`),s(f,`${t} binding end`,d+m,n.buffer.byteLength),s(f,`${t} buffer bytes`,n.buffer.byteLength,B.maxBufferSize,`maxBufferSize`),i(g,f,t,m,`reduce the tensor or its shard size`),n},H={referenceBoxes:V(`referenceBoxes`,w,`float32`,N*4),parameters:V(`parameters`,O,`float32`,7)};for(let[e,t]of z.entries()){let n=`decoderQueries[${e}]`;H[n]=V(n,t,`float32`,N*P)}for(let[e,t]of R.entries()){let n=`weights.buffers[${e}]`;H[n]=V(n,t,`float32`,L.bufferLengths[e]),r(f,t.byteOffset%256==0,`${n}.byteOffset must be aligned to 256 bytes`)}r(f,!!A,`output must supply detection columns and status`);let{boxes:U,pixelBoxes:W,scores:G,classIds:K,queryIds:q,status:J}=t(A,[`boxes`,`pixelBoxes`,`scores`,`classIds`,`queryIds`,`status`]);r(f,!!U,`output.boxes must be a packed float32x4 view`);let Y=U.length;c(f,`output.boxes capacity`,Y,1,N),r(f,!!J,`output.status must supply the named scalar views`);let X=n(f,J,v),Z={"output.boxes":V(`output.boxes`,U,`float32x4`,Y),"output.scores":V(`output.scores`,G,`float32`,Y),"output.classIds":V(`output.classIds`,K,`uint32`,Y),"output.queryIds":V(`output.queryIds`,q,`uint32`,Y)};for(let e of v)Z[`output.status.${e}`]=V(`output.status.${e}`,X[e],`uint32`,1);h(f,Z,{strictAlignedBindings:!0}),W!==void 0&&(Z[`output.pixelBoxes`]=V(`output.pixelBoxes`,W,`float32x4`,Y),h(f,Z,{separateDispatches:!0})),d(f,Z,H);let Q=Math.ceil(Math.log2(N*S)),ie=Math.max(N*P,N*132,2**Q),$=ie*4;i(g,f,`largest planned scratch`,$,`reduce classCount or select nano`),s(f,`largest planned scratch bytes`,$,B.maxBufferSize,`maxBufferSize`),s(f,`kernel storage bindings`,te,B.maxStorageBuffersPerShaderStage),s(f,`kernel bindings per group`,te,B.maxBindingsPerBindGroup),s(f,`workgroup width`,ne,B.maxComputeWorkgroupSizeX),s(f,`kernel bind groups`,1,B.maxBindGroups),s(f,`workgroup height`,1,B.maxComputeWorkgroupSizeY),s(f,`workgroup depth`,1,B.maxComputeWorkgroupSizeZ),s(f,`workgroup invocations`,ne,B.maxComputeInvocationsPerWorkgroup),s(f,`workgroup memory bytes`,re,B.maxComputeWorkgroupStorageSize),s(f,`planned dispatch workgroups`,Math.ceil(ie/64),B.maxComputeWorkgroupsPerDimension**3);let ae=132+Q*(Q+1)/2+Number(W!==void 0);return u(f,ae),{id:f,device:g,topology:M,classCount:S,inputs:H,outputs:Z,layout:L,weightViews:R,decoderQueries:z,referenceBoxes:w,parameters:O,pointPixels:F===`point`,output:{boxes:U,pixelBoxes:W,scores:G,classIds:K,queryIds:q,status:X},largestScratchBytes:$,estimatedCommandNodeCount:ae}}var V=640,H=300,U=128,W=2,G=132,K=8e4,q=[[.23,.25,.25,.18,8.3],[.51,.29,.18,.24,7.2],[.89,.23,.24,.19,6.5],[.19,.54,.2,.17,6],[.53,.56,.25,.15,5.45],[.79,.49,.16,.2,5],[.26,.77,.23,.14,4.5],[.58,.83,.18,.17,4.1],[.82,.79,.21,.15,3.6]];function J(e,t,n,r,i){e.push(t,n,r,n,r,n,r,i),e.push(r,i,t,i,t,i,t,n)}function Y(){let e=A({model:`nano`,classCount:W,maximumBufferBytes:K}),t=e.bufferLengths.map(e=>new Float32Array(e)),n=(n,r,i)=>{let{buffer:a,offset:o}=e.tensors[n];t[a][o+r]=i};for(let e of[`pre_bbox_head`,`dec_bbox_head.0`,`dec_bbox_head.1`,`dec_bbox_head.2`])n(`${e}.layers.0.weight`,0,1),n(`${e}.layers.1.weight`,1,1);n(`pre_bbox_head.layers.0.bias`,0,-1),n(`pre_bbox_head.layers.2.weight`,4,.18),n(`dec_bbox_head.0.layers.2.weight`,G,Math.log(2)),n(`dec_bbox_head.1.layers.2.weight`,197,Math.log(2)),n(`dec_bbox_head.2.layers.2.weight`,230,Math.log(2)),n(`dec_bbox_head.2.layers.2.bias`,130,Math.log(2));for(let e=0;e<W;e++)n(`dec_score_head.2.weight`,(126+e)*W+e,1),n(`dec_score_head.2.bias`,e,-5);let r=`decoder.lqe_layers.2.reg_conf`;return n(`${r}.layers.0.weight`,0,1),n(`${r}.layers.1.weight`,0,1),t}var X=S({parameters:T,rebuildOn:[`outputCapacity`],caption:`D-FINE Nano with synthetic decoder tensors and illustrative, hand-set weights.`,createInputs({world:e}){let t={width:V,height:V,affine:[e.width/V,0,0,0,-1/V,1],pixelInterpretation:`area`},n=Array.from({length:3},()=>new Float32Array(H*U)),r=new Float32Array(H*4),i=[];for(let e=0;e<H;e++)r.set([.5,.5,.2,.2],e*4);for(let[t,[a,o,s,c,l]]of q.entries()){r.set([a,o,s,c],t*4);let u=t*U;n[0][u]=1.5+t%3*.75,n[1][u]=.75,n[2][u]=1.25,n[2][u+U-W+t%W]=l,J(i,(a-s/2)*e.width,1-o-c/2,Math.min(1,a+s/2)*e.width,1-o+c/2)}return{grid:t,decoderQueries:n,references:r,outlines:Float32Array.from(i)}},build(e,t,{outputCapacity:n}){let r=e.allocate(`parameters`,`float32`,7),i=e.allocate(`boxes`,`float32x4`,n),a=e.allocate(`scores`,`float32`,n),o=e.allocate(`class-ids`,`uint32`,n),s=e.allocate(`count`,`uint32`,1),c=e.allocate(`required-count`,`uint32`,1);return e.graph.add(new z({device:e.device,model:`nano`,grid:t.grid,classCount:W,decoderQueries:t.decoderQueries.map((t,n)=>e.upload(`decoder-queries-${n}`,`float32`,t).view),referenceBoxes:e.upload(`references`,`float32`,t.references).view,weights:{buffers:Y().map((t,n)=>e.upload(`weight-shard-${n}`,`float32`,t).view),maximumBufferBytes:K},parameters:r.view,output:{boxes:i.view,scores:a.view,classIds:o.view,queryIds:e.allocate(`query-ids`,`uint32`,n).view,status:{count:s.view,requiredCount:c.view,overflow:e.allocate(`overflow`,`uint32`,1).view,invalidCount:e.allocate(`invalid-count`,`uint32`,1).view,complete:e.allocate(`complete`,`uint32`,1).view}}})),{outputs:{boxes:i,scores:a,classIds:o,count:s,requiredCount:c,references:e.upload(`reference-outlines`,`float32x4`,t.outlines)},update:({scoreThreshold:e})=>r.write(f(t.grid,e))}},async afterRun({outputs:e,upload:t}){let[n,r,[i]]=await Promise.all([C(e.boxes),w(e.classIds),w(e.count)]),a=Array.from({length:W},()=>[]);for(let e=0;e<i;e++){let[t,i,o,s]=n.subarray(4*e,4*e+4);J(a[r[e]],t,i,o,s)}return a.map((e,n)=>e.length?t(`class-${n}-outlines`,`float32x4`,Float32Array.from(e)):null)},interaction:{kind:`probe`,hint:`inspect a box`,rest:[.23,.25],resolve(e,{outputs:t,peek:n}){let r=n(t.count)?.[0],i=n(t.requiredCount)?.[0],a=n(t.boxes),o=n(t.scores),s=n(t.classIds);if(r===void 0||i===void 0||!a||!o||!s)return{readout:`Reading detections`};for(let t=0;t<r;t++){let[n,r,i,c]=a.subarray(4*t,4*t+4);if(e.x>=n&&e.x<=i&&e.y>=r&&e.y<=c)return{glyphs:[{shape:`box`,minimum:[n,r],maximum:[i,c]}],readout:`Class ${s[t]} · score ${o[t].toFixed(2)}`}}return{glyphs:[{shape:`crosshair`,at:[e.x,e.y]}],readout:`${r} of ${i} boxes`}}},draw:({outputs:e,extra:t,theme:n})=>[{layer:`lines`,context:!0,segments:e.references,radius:.003},...(t??[]).flatMap((e,t)=>e?[{layer:`lines`,segments:e,color:[...n.categories[t],1],radius:.005}]:[])]});export{X as default};