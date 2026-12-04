import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{_ as t,i as n,v as r,x as i}from"./gpu-contributor-utils-OuVhDNj4.js";import{a,c as o,d as s,l as c,o as l,p as u,s as d,t as f,u as p}from"./model-tensor-kernels-vzxGNIY4.js";import{d as m,n as h,r as g}from"./construction-snapshot-DoJVhTks.js";import{t as _}from"./raster-band-CkYV6eRc.js";import{a as v}from"./graph-chunk-dispatch-DLy3DHz3.js";import{d as y,s as b}from"./wgsl-kernel-nodes-fscJqtt3.js";import{t as x}from"./prediction-confidence-wgsl-Bb9PZfl2.js";import{t as S}from"./gpu-similarity-search-PfFPTnbJ.js";import{o as C}from"./wgsl-common-BKrfDSni.js";import{a as w,t as T}from"./raster-embedding-common-D8pfdFa1.js";import{n as E}from"./define-run-CmSjKmXo.js";import{B as D,V as O,l as k,s as A,u as j}from"./pointer-overlay-BrluZLp7.js";import{ls as M}from"./entry-preview-BpX85BBF.js";var N=`model-mask-decoder`,P=4294967295;function F({confidenceThreshold:e=0}={}){return i(N,`confidenceThreshold`,e,0,1),new Float32Array([e])}var I=`-0x1.8p125f`,L=`0x1p125f`,R=`-0x1.4p125f`;function z(n,r,i,a){e(n,typeof r==`object`&&!!r,`nearestClassMean must supply embeddings, classMeans and dimensions`);let o=h(r,[`dimensions`,`embeddings`,`classMeans`,`classMeanValidity`]),{dimensions:l,embeddings:u,classMeans:d,classMeanValidity:f}=o;t(n,`nearestClassMean.dimensions`,l,1,T);let p=s(n,`nearestClassMean.embeddings element count`,i,1,l);return c(n,`nearestClassMean.embeddings`,u,`float32`,p),c(n,`nearestClassMean.classMeans`,d,`float32`,a*l),f!==void 0&&c(n,`nearestClassMean.classMeanValidity`,f,`uint32`,a),o}function B(e,t,r,i,{nearestClassMean:a,layout:s}){let{embeddings:c,classMeans:l,classMeanValidity:u,dimensions:d}=a,{predictionSize:f,predictionWordCount:p}=r,h=f[0]*f[1];o(t,e.device,{"nearestClassMean prediction logits":p*Float32Array.BYTES_PER_ELEMENT,"nearestClassMean search scores":p*Float32Array.BYTES_PER_ELEMENT,"nearestClassMean search IDs":p*Uint32Array.BYTES_PER_ELEMENT,"nearestClassMean search counts and query validity":h*Uint32Array.BYTES_PER_ELEMENT,"nearestClassMean class validity and range flags":i*Uint32Array.BYTES_PER_ELEMENT});let g=`${t}-internal-class-mean`,_=m(e,`${g}-query-validity`,`uint32`,h),v=m(e,`${g}-mean-validity`,`uint32`,i),x=m(e,`${g}-unsafe-means`,`uint32`,i),C=m(e,`${g}-ids`,`uint32`,p),T=m(e,`${g}-scores`,`float32`,p),E=m(e,`${g}-results`,`uint32`,h),D=m(e,`${g}-candidates`,`uint32`,h),O=m(e,`${g}-logits`,`float32`,p),k=b(e,{id:`${t}-check-class-mean-components`,operation:N,variant:`nearest-class-mean-component-range`,invocationCount:Math.max(h,i),workgroupSize:64,bindings:[y(`embeddings`,c),y(`classMeans`,l),...u?[y(`classMeanValidity`,u)]:[],y(`queryValidity`,_,`read_write`),y(`meanValidity`,v,`read_write`),y(`unsafeMeans`,x,`read_write`)],...V(h,i,d,!!u)}),A=new S({id:`${g}-search`,dataset:w(l,i,d,v),queries:w(c,h,d,_),outputIds:C,outputScores:T,resultCounts:E,candidateCounts:D,k:i,metric:`squared-euclidean`});return{nodes:[k,...n(e,()=>A.addToGraph(e)),b(e,{id:`${t}-scatter-class-mean-logits`,operation:N,variant:`nearest-class-mean`,invocationCount:h,workgroupSize:64,bindings:[y(`matchIds`,C),y(`matchScores`,T),y(`resultCounts`,E),y(`candidateCounts`,D),y(`unsafeMeans`,x),y(`predictions`,O,`read_write`)],...H(s,h,i)})],predictions:O}}function V(e,t,n,r){return{declarations:`
const DIMENSIONS = ${n}u;
const MAXIMUM_COMPONENT = ${Math.fround(2**62*Math.sqrt(3/n)).toExponential()}f;
`,body:`
let rowStart = index * DIMENSIONS;
let maximumComponentBits = bitcast<u32>(MAXIMUM_COMPONENT);
if (index < ${e}u) {
  var largestComponent = 0u;
  for (var dimension = 0u; dimension < DIMENSIONS; dimension++) {
    let componentBits = bitcast<u32>(embeddings[embeddingsOffset + rowStart + dimension]);
    largestComponent = max(largestComponent, componentBits & 0x7fffffffu);
  }
  queryValidity[queryValidityOffset + index] = u32(largestComponent <= maximumComponentBits);
}
if (index < ${t}u) {
  var largestComponent = 0u;
  for (var dimension = 0u; dimension < DIMENSIONS; dimension++) {
    let componentBits = bitcast<u32>(classMeans[classMeansOffset + rowStart + dimension]);
    largestComponent = max(largestComponent, componentBits & 0x7fffffffu);
  }
  let available = largestComponent < 0x7f800000u${r?` && classMeanValidity[classMeanValidityOffset + index] != 0u`:``};
  let withinRange = largestComponent <= maximumComponentBits;
  meanValidity[meanValidityOffset + index] = u32(available && withinRange);
  unsafeMeans[unsafeMeansOffset + index] = u32(available && !withinRange);
}
`}}function H(e,t,n){return{declarations:`
${C}
const CLASS_COUNT = ${n}u;
fn predictionAddress(cell: u32, classIndex: u32) -> u32 {
  return predictionsOffset + ${e===`NHWC`?`cell * CLASS_COUNT + classIndex`:`classIndex * ${t}u + cell`};
}`,body:`
let resultCount = resultCounts[resultCountsOffset + index];
let candidateCount = candidateCounts[candidateCountsOffset + index];
let matchStart = index * CLASS_COUNT;
var valid = resultCount > 0u && resultCount == candidateCount;
for (var classIndex = 0u; classIndex < CLASS_COUNT; classIndex++) {
  valid = valid && unsafeMeans[unsafeMeansOffset + classIndex] == 0u;
}
if (valid) {
  // Admitted distances are finite, nonnegative and sorted ascending. Check the
  // largest accumulated score so every available class has the same tap support.
  let largestDistance = matchScores[matchScoresOffset + matchStart + resultCount - 1u];
  valid = (bitcast<u32>(largestDistance) & 0x7fffffffu) <= bitcast<u32>(${L});
}
let fillValue = select(getQuietNaN(index), ${I}, valid);
for (var classIndex = 0u; classIndex < CLASS_COUNT; classIndex++) {
  predictions[predictionAddress(index, classIndex)] = fillValue;
}
if (valid) {
  for (var rank = 0u; rank < resultCount; rank++) {
    let sortedAddress = matchStart + rank;
    let classIndex = matchIds[matchIdsOffset + sortedAddress];
    predictions[predictionAddress(index, classIndex)] = -matchScores[matchScoresOffset + sortedAddress];
  }
}
`}}function U(e,t,n,r,i,a=!1){return{declarations:`
${x(e,t,1,!0,{compensateLogitTail:!0})}
const RANK_COUNT = ${n}u;
const UNKNOWN_LABEL = ${P}u;

fn readClassLogit(cell: u32, classIndex: u32) -> f32 {
  return predictions[predictionsOffset + classIndex * CELL_COUNT + cell];
}${a?`
fn maskClassProbability(value: f32, tail: f32, rank: u32) -> f32 {
  if (rank == 0u && tail <= 0x1p-16f) {
    // Write 1/(1+tail) as 1-tail/(1+tail) near one. Keep the denominator residual in
    // the small deficit, where correction is possible before rounding the probability.
    let denominator = 1.0 + tail;
    let residual = getAdditionRoundingError(1.0, tail, denominator);
    let deficit = tail / denominator;
    // The residual is within one denominator ULP. Its squared relative contribution is below f32 precision.
    let correctedDeficit = deficit - deficit * (residual / denominator);
    // Below one the spacing is 2^-24. Round the deficit to that grid directly so
    // a compiler cannot simplify the complement back into the rounded reciprocal.
    let stepsBelowOne = u32(round(correctedDeficit * 0x1p24f));
    return bitcast<f32>(0x3f800000u - stepsBelowOne);
  }
  let normalized = memberProbability(value, tail);
  return normalized.x + normalized.y;
}
`:``}
`,body:`
let threshold = ${r?`parameters[parametersOffset]`:`0.0`};
let validParameters = finite(threshold) && threshold >= 0.0 && threshold <= 1.0;
if (index == 0u) {
  complete[completeOffset] = u32(validParameters${i?` && predictionComplete[predictionCompleteOffset] == 1u`:``});
}

// Raster mapping writes NaN in every plane when the mapped pixel is unavailable.
let prediction = loadMember(index, 0u, 1.0);
var label = UNKNOWN_LABEL;
if (validParameters && prediction.valid) {
  var rankedClasses: array<u32, RANK_COUNT>;
  var retainedCount = 0u;
  for (var classIndex = 0u; classIndex < CLASS_COUNT; classIndex++) {
    // Use the original logits. Finite unequal scores can have equal rounded probabilities.
    let score = readClassLogit(index, classIndex);
    ${a?`if (score < ${R}) { continue; }`:``}
    var position = retainedCount;
    for (; position > 0u; position--) {
      let previousClass = rankedClasses[position - 1u];
      if (score <= readClassLogit(index, previousClass)) { break; }
      if (position < RANK_COUNT) { rankedClasses[position] = previousClass; }
    }
    if (position < RANK_COUNT) { rankedClasses[position] = classIndex; }
    retainedCount = min(retainedCount + 1u, RANK_COUNT);
  }
  for (var rank = 0u; rank < ${a?`retainedCount`:`RANK_COUNT`}; rank++) {
    let classIndex = rankedClasses[rank];
    ${a?`let probability = maskClassProbability(prediction.values[classIndex], prediction.exponentialTail, rank);`:`let normalized = memberProbability(prediction.values[classIndex], prediction.exponentialTail);
    let probability = normalized.x + normalized.y;`}
    let address = rank * CELL_COUNT + index;
    topClassIds[topClassIdsOffset + address] = classIndex;
    topProbabilities[topProbabilitiesOffset + address] = probability;
    if (rank == 0u && probability >= threshold) { label = classIndex; }
  }${a?`
  for (var rank = retainedCount; rank < RANK_COUNT; rank++) {
    let address = rank * CELL_COUNT + index;
    topClassIds[topClassIdsOffset + address] = UNKNOWN_LABEL;
    topProbabilities[topProbabilitiesOffset + address] = missing();
  }`:``}
} else {
  for (var rank = 0u; rank < RANK_COUNT; rank++) {
    let address = rank * CELL_COUNT + index;
    topClassIds[topClassIdsOffset + address] = UNKNOWN_LABEL;
    topProbabilities[topProbabilitiesOffset + address] = missing();
  }
}
classIds[classIdsOffset + index] = label;
validity[validityOffset + index] = u32(label != UNKNOWN_LABEL);
`}}var W=class{id;estimatedCommandNodeCount;geometry;classNames;classIdBand;graph;cellCount;logitCount;validity;mappingKernel;decodeKernel;predictionInput;mappingInputs;decodeBindings;callerViews;isHalf;constructor(n){let i=h(n,[`id`,`device`,`model`,`memoryBudgetBytes`,`geometry`,`predictions`,`nearestClassMean`,`inputValidity`,`predictionValidity`,`sourceValidity`,`predictionStatus`,`method`,`topK`,`parameters`,`output`]),o=i.id??`model-mask-decoder`,{device:f}=i;e(o,!!i.geometry,`geometry must supply sourceGrid and modelSize`);let p=h(i.geometry,[`sourceGrid`,`modelSize`]),{geometry:m,model:v}=u(o,p.sourceGrid,i.model,f,p.modelSize,i.memoryBudgetBytes),b=v.output;e(o,b.kind===`logit`,`model.output.kind must be logit`);let x=b.classNames.length;t(o,`model.output.classNames count`,x,1,32);let S=i.topK===void 0?1:i.topK;t(o,`topK`,S,1,x);let C=i.method===void 0?`bilinear`:i.method;e(o,C===`nearest`||C===`bilinear`,`method must be nearest or bilinear`),e(o,!!i.output,`output must supply classIds, validity, ranked views and status.complete`);let w=h(i.output,[`classIds`,`validity`,`topClassIds`,`topProbabilities`,`status`]);e(o,!!w.status,`output.status must supply complete`);let{complete:T}=g(o,w.status,[`complete`]),{sourceGrid:E,tensorGrid:D,predictionSize:O,predictionWordCount:k}=m,A=E.width*E.height,j=s(o,`mapped logit element count`,E.width,E.height,x),M=s(o,`ranked output element count`,E.width,E.height,S),{predictions:N,inputValidity:F,predictionValidity:I,sourceValidity:L,parameters:R}=i,B=O[0]*O[1],V;i.nearestClassMean===void 0?(e(o,N!==void 0,`predictions must supply the logit view when nearestClassMean is omitted`),c(o,`predictions`,N,b.dtype===`float32`?`float32`:`uint32`,k),this.predictionInput={predictions:N}):(e(o,N===void 0,`predictions must be omitted with nearestClassMean`),e(o,b.dtype===`float32`,`model.output.dtype must be float32 with nearestClassMean`),V=z(o,i.nearestClassMean,B,x),this.predictionInput={nearestClassMean:V,layout:b.layout});let H;i.predictionStatus!==void 0&&(e(o,!!i.predictionStatus,`predictionStatus must supply complete`),H=h(i.predictionStatus,[`complete`]).complete,c(o,`predictionStatus.complete`,H,`uint32`,1)),c(o,`inputValidity`,F,`uint32`,D.width*D.height),I!==void 0&&c(o,`predictionValidity`,I,`uint32`,B),L!==void 0&&c(o,`sourceValidity`,L,`uint32`,A),R!==void 0&&c(o,`parameters`,R,`float32`,1),c(o,`output.classIds`,w.classIds,`uint32`,A),c(o,`output.validity`,w.validity,`uint32`,A),c(o,`output.topClassIds`,w.topClassIds,`uint32`,M),c(o,`output.topProbabilities`,w.topProbabilities,`float32`,M),c(o,`output.status.complete`,T,`uint32`,1);let W=w.classIds.buffer.graph,G={predictions:N,"nearestClassMean.embeddings":V?.embeddings,"nearestClassMean.classMeans":V?.classMeans,"nearestClassMean.classMeanValidity":V?.classMeanValidity,inputValidity:F,predictionValidity:I,sourceValidity:L,parameters:R,"predictionStatus.complete":H},K={"output.classIds":w.classIds,"output.validity":w.validity,"output.topClassIds":w.topClassIds,"output.topProbabilities":w.topProbabilities,"output.status.complete":T};for(let[t,n]of Object.entries({...G,...K}))e(o,n===void 0||n.buffer.graph===W,`${t} must belong to the graph of output.classIds`);this.callerViews=d(o,f,W,G,K);let q=H?[y(`predictionComplete`,H)]:[];this.mappingInputs=[y(`inputValidity`,F),...I?[y(`predictionValidity`,I)]:[],...L?[y(`sourceValidity`,L)]:[],...q],this.decodeBindings=[...R?[y(`parameters`,R)]:[],...q,y(`classIds`,w.classIds,`read_write`),y(`validity`,w.validity,`read_write`),y(`topClassIds`,w.topClassIds,`read_write`),y(`topProbabilities`,w.topProbabilities,`read_write`),y(`complete`,T,`read_write`)],l(o,f,V?Math.max(A,B,x):A,Math.max(this.mappingInputs.length+3,this.decodeBindings.length+1,V?7:0)),this.estimatedCommandNodeCount=2+(V?9:0),V&&r(o,this.estimatedCommandNodeCount),this.mappingKernel=a({geometry:m,outputStride:b.outputStride,channelCount:x,layout:b.layout,dtype:b.dtype,method:C,probability:!1,softmax:!1,hasRasterValues:!0,hasClassIds:!1,hasSourceValidity:!!L,hasPredictionValidity:!!I,hasPredictionComplete:!!H}),this.decodeKernel=U(A,x,S,!!R,!!H,!!V),this.id=o,this.graph=W,this.geometry=m,this.classNames=b.classNames,this.cellCount=A,this.logitCount=j,this.validity=w.validity,this.isHalf=b.dtype===`float16`,this.classIdBand=_(w.classIds,E,{id:`classId`,validity:w.validity,noDataValue:P})}getCommandNodes(t){let{id:n,cellCount:r,logitCount:i}=this;e(n,t===this.graph,`graph must match the graph of the caller views`),v(t,n,this.callerViews),o(n,t.device,{"mapped logits":i*Float32Array.BYTES_PER_ELEMENT});let{predictionInput:a}=this,{predictions:s,nodes:c}=`predictions`in a?{predictions:a.predictions,nodes:[]}:B(t,n,this.geometry,this.classNames.length,a),l=m(t,`${n}-internal-mapped-logits`,`float32`,i);return[...c,b(t,{id:`${n}-map-logits`,operation:N,variant:`tensor-output-rasterize`,invocationCount:r,workgroupSize:64,modules:this.isHalf?[f]:void 0,bindings:[y(`predictions`,s),...this.mappingInputs,y(`rasterValues`,l,`read_write`),y(`pixelValidity`,this.validity,`read_write`)],...this.mappingKernel}),b(t,{id:`${n}-decode-mask`,operation:N,variant:`rank-and-threshold`,invocationCount:r,workgroupSize:64,bindings:[y(`predictions`,l),...this.decodeBindings],...this.decodeKernel})]}},G=80,K=48,q=3840,J=[20,12],Y=[11,6],X=[`water`,`field`,`forest`],Z=2,ee=[`nearest`,`bilinear`],Q=A(M,`confidenceThreshold`),te={width:G,height:K,affine:[2,.4,400,.4,-2,600],pixelInterpretation:`area`,coordinateReferenceSystem:{authority:`local`}},$={id:`illustrative-mask-logits`,task:`land cover segmentation`,input:{bands:[{name:`source`,normalization:{kind:`min-max`,minimum:0,maximum:1}}],layout:`NCHW`,dtype:`float32`,tileSize:J,paddingMultiple:4,padding:`zero`,receptiveField:[1,1],recommendedHalo:[0,0]},output:{kind:`logit`,dtype:`float32`,layout:`NCHW`,outputStride:2,classNames:X,predictionGrid:{kind:`explicit`,origin:[-2,.5],extent:Y}},weights:{format:`safetensors`},license:`MIT`,estimateMemory:()=>({weightsBytes:0,peakActivationBytes:0})},ne=E({parameters:M,rebuildOn:[`method`],caption:`Synthetic logits on a translated grid. Muted cells are unknown.`,createInputs(){let[e,t]=Y,n=e*t,[r,i]=J,a=new Uint32Array(r*i).fill(1);for(let e=0;e<3;e++)a.fill(0,e*r,e*r+3-e);let o=new Float32Array(X.length*n);for(let r=0;r<n;r++){let i=(r%e-1)/(e-2),a=Math.floor(r/e)/(t-1),s=Math.abs(i-.48-.14*Math.sin(6.4*a)),c=1.6*Math.sin(7*i+5*a);o[r]=5.2-34*s,o[n+r]=2.6+c,o[2*n+r]=2.6-c}let s=new Uint32Array(n).fill(1);return s[2*e+8]=0,{inputValidity:a,predictions:o,predictionValidity:s}},build(e,t,n){let{device:r,graph:i}=e,a=p(te,$,J),o=e.upload(`input-validity`,`uint32`,t.inputValidity),s=e.allocate(`confidence-threshold`,`float32`,1),c=e.allocate(`class-ids`,`uint32`,q),l=e.allocate(`top-probabilities`,`float32`,Z*q);return i.add(new W({device:r,model:$,geometry:a,predictions:e.upload(`predictions`,`float32`,t.predictions).view,inputValidity:o.view,predictionValidity:e.upload(`prediction-validity`,`uint32`,t.predictionValidity).view,method:ee[n.method],topK:Z,parameters:s.view,output:{classIds:c.view,validity:e.allocate(`validity`,`uint32`,q).view,topClassIds:e.allocate(`top-class-ids`,`uint32`,Z*q).view,topProbabilities:l.view,status:{complete:e.allocate(`complete`,`uint32`,1).view}}})),{outputs:{inputValidity:o,classIds:c,topProbabilities:l},update:({confidenceThreshold:e})=>s.write(F({confidenceThreshold:e}))}},interaction:{kind:`level`,hint:`slide confidence cutoff`,rest:[k(Q,Q.default),.5],resolve(e,{outputs:t,world:n,peek:r}){let i=j(Q,e.unitX),a=[0,0,n.width,n.height],o=D(G,K,a,e.x,e.y),s=r(t.topProbabilities)?.[o.index],c=s!==void 0&&Number.isFinite(s)?` · p ${s.toFixed(2)}`:``;return{values:{confidenceThreshold:i},glyphs:[{shape:`crosshair`,at:O(G,K,a,o.column,o.row)}],readout:`Cutoff ${i.toFixed(2)}${c}`}}},draw:({outputs:e})=>[{layer:`raster`,context:!0,values:e.inputValidity,columns:J[0],rows:J[1],ramp:`grey`,range:[0,1],alpha:.25},{layer:`raster`,values:e.classIds,columns:G,rows:K,ramp:`categorical`,range:[0,X.length-1]}]});export{ne as default};