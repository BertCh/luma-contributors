import{t as e}from"./gpu-raster-DyQ7IG51.js";import{t}from"./gpu-adam-step-DXERoAHf.js";import{d as n,n as r,r as i}from"./construction-snapshot-DoJVhTks.js";import{i as a,o,t as s}from"./fitting-utils-gmvZEPcI.js";import{C as c,O as l,_ as u,v as d,w as f}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as p,i as m}from"./graph-chunk-dispatch-DLy3DHz3.js";import{a as h,n as g}from"./raster-grid-metadata-DO6MhI3g.js";import{rt as _}from"./dist-DkmyNt-b.js";import{t as v}from"./gpu-reduction-3lRYdrui.js";import{c as y,i as b,t as x}from"./gpu-dense-network-BZMaqTP6.js";import{t as S}from"./gpu-fitting-gradient-sums-oUjbBfEA.js";import{r as C}from"./analysis-validation-error-CvcPbFHS.js";import{c as w,s as T,t as E}from"./wgsl-kernel-nodes-fscJqtt3.js";import{a as D,t as O}from"./raster-kernel-utils-DFXVd3el.js";import{i as k,t as A}from"./raster-embedding-common-D8pfdFa1.js";import{n as j}from"./define-run-CmSjKmXo.js";import{B as M,V as N}from"./pointer-overlay-BrluZLp7.js";import{Zo as P}from"./entry-preview-BpX85BBF.js";var ee=`
${O}
fn embeddingHeadSoftmaxTerm(logit: f32, largest: f32) -> f32 {
  // Terms below the float32 subnormal range round to zero. This also handles a
  // negative overflow in the difference of two individually finite logits.
  let difference = logit - largest;
  if (difference < -104.0) { return 0.0; }
  return exp(difference);
}
`,te=`
fn embeddingHeadLinearValueInRange(value: f32) -> bool {
  // At most 1024 products of magnitude 2^112, plus a bias of magnitude 2^56.
  return (bitcast<u32>(value) & 0x7fffffffu) <= bitcast<u32>(0x1p56f);
}
`,ne=`
fn embeddingHeadLogOnePlus(value: f32) -> f32 {
  if (value > 0.125) { return log(1.0 + value); }
  // For 0 <= value <= 1/8 the eight-term alternating series has relative
  // truncation error below 8e-9. It also preserves tails smaller than one ulp at 1.
  let upper = 1.0 / 5.0 + value * (-1.0 / 6.0 + value * (1.0 / 7.0 - value / 8.0));
  return value * (1.0 + value * (-0.5 + value * (1.0 / 3.0 + value * (-0.25 + value * upper))));
}
`,re=`GPURasterEmbeddingHead`;function ie(e,r,i,a,o){let{layout:s,layers:c,kind:l}=i,{inputWidth:u,outputWidth:d,parameterCount:f}=s,{vectors:p,validity:m,pixelRows:h,targets:g,initialWeights:y,maximumIterations:w,output:k}=o,{weights:A,lossHistory:j,status:M}=k,N=h.length,P=l===`classification`,ie=P&&c.length===1,F=ie?`embeddingHeadLinearValueInRange`:`finite`,ae=ie?te:``,I=(t,i)=>n(e,`${r}-${t}`,`float32`,i),L=(t,i)=>n(e,`${r}-${t}`,`uint32`,i),R=t=>T(e,{...t,operation:re}),z=I(`first-moment`,f),B=I(`second-moment`,f),V=I(`dense-controls`,b(c.length)),H=I(`labelled-vectors`,N*u),U=L(`included`,N),W=L(`valid-count`,1),oe=L(`representative-rows`,N),se=L(`representative-row`,1),G=I(`scores`,N*d),ce=I(`output-adjoints`,N*d),le=I(`row-losses`,N),ue=I(`summed-loss`,1),de=I(`certified-loss`,1),fe=L(`forward-complete`,1),K=L(`optimizer-invalid`,1),q=[R({id:`${r}-reset`,variant:`reset-model-moments-history-and-status`,invocationCount:Math.max(f,w+1),bindings:[D(`initialWeights`,y),D(`weights`,A,!0),D(`firstMoment`,z,!0),D(`secondMoment`,B,!0),D(`lossHistory`,j,!0),D(`iterations`,M.iterationCount,!0),D(`converged`,M.converged,!0),D(`limited`,M.iterationLimitReached,!0)],declarations:O,body:`if (index < ${f}u) {
    weights[weightsOffset + index] = initialWeights[initialWeightsOffset + index];
    firstMoment[firstMomentOffset + index] = 0.0;
    secondMoment[secondMomentOffset + index] = 0.0;
  }
  if (index <= ${w}u) { lossHistory[lossHistoryOffset + index] = missing(); }
  if (index == 0u) {
    iterations[iterationsOffset] = 0u;
    converged[convergedOffset] = 0u;
    limited[limitedOffset] = 0u;
  }`}),E(e,{id:`${r}-initialize-dense-controls`,operation:re,view:V,type:`f32`,value:`1.0`}),R({id:`${r}-gather-labelled-pixels`,variant:`gather-finite-labelled-embeddings`,invocationCount:N,bindings:[D(`pixelRows`,h),D(`targets`,g),D(`vectors`,p),...m?[D(`mask`,m)]:[],D(`included`,U,!0),D(`representativeRows`,oe,!0)],declarations:O+ae,body:`let pixel = pixelRows[pixelRowsOffset + index];
  var usable = pixel < ${a}u;
  ${m?`if (usable) { usable = mask[maskOffset + pixel] != 0u; }`:``}
  ${P?`usable = usable && targets[targetsOffset + index] < ${d}u;`:`for (var channel = 0u; channel < ${d}u; channel++) {
    if (!finite(targets[targetsOffset + index * ${d}u + channel])) { usable = false; break; }
  }`}
  if (usable) {
    for (var dimension = 0u; dimension < ${u}u; dimension++) {
      if (!${F}(vectors[vectorsOffset + pixel * ${u}u + dimension])) { usable = false; break; }
    }
  }
  included[includedOffset + index] = u32(usable);
  representativeRows[representativeRowsOffset + index] = select(0xffffffffu, index, usable);`}),...new v({id:`${r}-count-labelled-pixels`,input:U,output:W,operation:`sum`}).getCommandNodes(e),...new v({id:`${r}-first-labelled-pixel`,input:oe,output:se,operation:`min`}).getCommandNodes(e),R({id:`${r}-prepare-labelled-vectors`,variant:`pad-excluded-rows-with-a-valid-embedding`,invocationCount:N*u,bindings:[D(`vectors`,p),D(`pixelRows`,h),D(`included`,U),D(`representative`,se),D(`validCount`,W),D(`rows`,H,!0)],body:`if (validCount[validCountOffset] == 0u) { return; }
  let row = index / ${u}u;
  let observation = select(representative[representativeOffset], row, included[includedOffset + row] != 0u);
  let pixel = pixelRows[pixelRowsOffset + observation];
  rows[rowsOffset + index] = vectors[vectorsOffset + pixel * ${u}u + index % ${u}u];`})],pe=new x({id:`${r}-forward`,rowCount:N,inputWidth:u,layers:c,inputs:H,parameters:A,controls:V,output:{predictions:G,status:{complete:fe}}}).getCommandNodes(e),me=R({id:`${r}-objective`,variant:P?`cross-entropy-and-adjoint`:`mean-square-and-adjoint`,invocationCount:N,bindings:[D(`scores`,G),D(`targets`,g),D(`validCount`,W),D(`included`,U),D(`rowLosses`,le,!0),D(`adjoints`,ce,!0)],declarations:ee+(P?ne:``),body:`let start = index * ${d}u;
  if (included[includedOffset + index] == 0u) {
    rowLosses[rowLossesOffset + index] = 0.0;
    for (var channel = 0u; channel < ${d}u; channel++) {
      adjoints[adjointsOffset + start + channel] = 0.0;
    }
    return;
  }
  ${P?`let classIndex = targets[targetsOffset + index];
  var peakIndex = 0u;
  var largest = scores[scoresOffset + start];
  for (var channel = 1u; channel < ${d}u; channel++) {
    let logit = scores[scoresOffset + start + channel];
    if (logit > largest) { largest = logit; peakIndex = channel; }
  }
  var nonPeakMass = 0.0;
  for (var channel = 0u; channel < ${d}u; channel++) {
    if (channel != peakIndex) {
      nonPeakMass += embeddingHeadSoftmaxTerm(scores[scoresOffset + start + channel], largest);
    }
  }
  let inverseCount = 1.0 / f32(validCount[validCountOffset]);
  let correct = scores[scoresOffset + start + classIndex];
  let margin = largest - correct;
  var meanMargin = margin * inverseCount;
  if (!finite(margin)) { meanMargin = largest * inverseCount - correct * inverseCount; }
  rowLosses[rowLossesOffset + index] = embeddingHeadLogOnePlus(nonPeakMass) * inverseCount + meanMargin;
  let adjointScale = inverseCount / (1.0 + nonPeakMass);
  var otherClassMass = 0.0;
  for (var channel = 0u; channel < ${d}u; channel++) {
    if (channel != classIndex) {
      let mass = embeddingHeadSoftmaxTerm(scores[scoresOffset + start + channel], largest);
      adjoints[adjointsOffset + start + channel] = mass * adjointScale;
      otherClassMass += mass;
    }
  }
  adjoints[adjointsOffset + start + classIndex] = -otherClassMass * adjointScale;
  `:`let termCount = f32(validCount[validCountOffset] * ${d}u);
  let rootTermCount = sqrt(termCount);
  var rowLoss = 0.0;
  for (var channel = 0u; channel < ${d}u; channel++) {
    let residual = scores[scoresOffset + start + channel] - targets[targetsOffset + start + channel];
    let scaled = residual / rootTermCount;
    rowLoss += scaled * scaled;
    adjoints[adjointsOffset + start + channel] = (residual / termCount) * 2.0;
  }
  rowLosses[rowLossesOffset + index] = rowLoss;`}`}),he=new S({id:`${r}-loss-sum`,rowCount:N,parameterCount:1,gradients:le,output:{sums:ue}}).getCommandNodes(e),ge=R({id:`${r}-certify-loss`,variant:`certify-finite-model-objective`,invocationCount:1,bindings:[D(`summedLoss`,ue),D(`forwardComplete`,fe),D(`loss`,de,!0)],declarations:O,body:`let objective = summedLoss[summedLossOffset];
  let usable = forwardComplete[forwardCompleteOffset] == 1u && finite(objective);
  loss[lossOffset] = select(missing(), objective, usable);`}),_e=[...pe,me,...he,ge],ve=[],J,Y;if(w>0){let n=I(`parameter-gradients`,f),i=new x({id:`${r}-backward`,rowCount:N,inputWidth:u,layers:c,inputs:H,parameters:A,controls:V,output:{predictions:I(`backward-predictions`,N*d),status:{complete:L(`backward-complete`,1)}},backward:{outputGradients:ce,parameterGradients:n,inputGradients:I(`input-gradients`,N*u)}}).getCommandNodes(e);[J,Y]=new t({id:`${r}-adam`,gradients:n,loss:de,parameters:o.adamParameters,maximumIterations:w,output:{weights:A,firstMoment:z,secondMoment:B,lossHistory:j,status:{iterationCount:M.iterationCount,converged:M.converged,iterationLimitReached:M.iterationLimitReached,invalidCount:K}}}).getCommandNodes(e),ve=[..._e,...i,R({id:`${r}-check-parameter-gradients`,variant:`check-finite-parameter-gradients`,invocationCount:f,bindings:[D(`gradients`,n),{name:`invalid`,view:K,type:`atomic<u32>`,access:`read_write`}],declarations:O,body:`if (!finite(gradients[gradientsOffset + index])) { atomicStore(&invalid[invalidOffset], 1u); }`})]}let ye=R({id:`${r}-check-optimizer`,variant:`check-finite-optimizer-state`,invocationCount:f,bindings:[D(`weights`,A),D(`firstMoment`,z),D(`secondMoment`,B),{name:`invalid`,view:K,type:`atomic<u32>`,access:`read_write`}],declarations:O+ae,body:`if (!(${F}(weights[weightsOffset + index]) &&
    finite(firstMoment[firstMomentOffset + index]) && finite(secondMoment[secondMomentOffset + index]))) {
    atomicStore(&invalid[invalidOffset], 1u);
  }`}),be=[..._e,...ve,ye,...J?[J]:[]],xe=[...new Set(be.map(t=>{let n=t.workload?.maximumWorkgroupCount??0;return C(r,t.type===`compute`&&!t.condition&&t.workload?.commandCount===1&&n>0&&n<=e.device.limits.maxComputeWorkgroupsPerDimension,`fit pass ${t.id} must use one ungated 1-D dispatch within maxComputeWorkgroupsPerDimension`),n}))],X=xe.length,Se=X*Math.ceil((w+1)/2),Z=[`even`,`odd`].map(t=>n(e,`${r}-${t}-round-dispatch`,`uint32`,3*Se,_.STORAGE|_.INDIRECT)),Ce=`const ROUND_GROUPS = array<u32, ${X}>(${xe.map(e=>`${e}u`).join(`, `)});`,we=Y?.condition,Q=we?.source===`gpu`?e.createDataView(we.buffer,{format:`uint32`,length:3,byteOffset:we.byteOffset}):void 0;C(r,!Y||Q!==void 0,`GPUAdamStep must supply one writable indirect dispatch`),q.push(E(e,{id:`${r}-reset-invalid`,operation:re,view:K,type:`u32`,value:`0u`}),ye,R({id:`${r}-initialize-gate`,variant:`clear-all-rounds-and-arm-first-if-usable`,invocationCount:Se,bindings:[D(`validCount`,W),D(`invalid`,K),D(`evenDispatch`,Z[0],!0),D(`oddDispatch`,Z[1],!0),...Q?[D(`adamDispatch`,Q,!0)]:[]],declarations:Ce,body:`let nonempty = validCount[validCountOffset] != 0u;
  var groups = 0u;
  if (nonempty && invalid[invalidOffset] == 0u && index < ${X}u) {
    groups = ROUND_GROUPS[index];
  }
  let word = index * 3u;
  evenDispatch[evenDispatchOffset + word] = groups;
  oddDispatch[oddDispatchOffset + word] = 0u;
  evenDispatch[evenDispatchOffset + word + 1u] = 1u;
  oddDispatch[oddDispatchOffset + word + 1u] = 1u;
  evenDispatch[evenDispatchOffset + word + 2u] = 1u;
  oddDispatch[oddDispatchOffset + word + 2u] = 1u;
  ${Q?`if (index == 0u) {
    adamDispatch[adamDispatchOffset] = 0u;
    adamDispatch[adamDispatchOffset + 1u] = 1u;
    adamDispatch[adamDispatchOffset + 2u] = 1u;
  }`:``}`}));function $(e,t){let n=`${e.id}-round-${t}`,i=xe.indexOf(e.workload?.maximumWorkgroupCount??0);C(r,e.type===`compute`&&i>=0,`fit pass ${e.id} must have a round dispatch slot`);let a=Z[t%2],o=3*(Math.floor(t/2)*X+i);return{...e,id:n,condition:{id:`${n}-dispatch`,source:`gpu`,mode:`indirect`,buffer:a.buffer,byteOffset:a.byteOffset+4*o},resources:[...e.resources??[],{buffer:a,usage:`indirect`}]}}if(J&&Y&&Q)for(let e=0;e<w;e++){let t=e+1,n=Z[t%2],i=3*Math.floor(t/2)*X,a=R({id:`${r}-gate-next`,variant:`arm-next-round-if-still-fitting`,invocationCount:X,bindings:[D(`converged`,M.converged),D(`invalid`,K),D(`nextDispatch`,n,!0),D(`adamDispatch`,Q,!0)],declarations:Ce+`
override NEXT_ROUND_WORD: u32;`,constants:{NEXT_ROUND_WORD:i},body:`if (converged[convergedOffset] == 0u && invalid[invalidOffset] == 0u) {
    nextDispatch[nextDispatchOffset + NEXT_ROUND_WORD + index * 3u] = ROUND_GROUPS[index];
  }
  // Each round starts with the shared Adam update disabled, even if control is skipped.
  if (index == 0u) { adamDispatch[adamDispatchOffset] = 0u; }`});q.push(...ve.map(t=>$(t,e)),$(J,e),{...Y,id:`${Y.id}-round-${e}`},$(ye,e),$(a,e))}return q.push(..._e.map(e=>$(e,w))),J&&q.push($(J,w)),q.push(R({id:`${r}-publish-fit-status`,variant:`publish-fit-status-and-invalid-label-count`,invocationCount:1,bindings:[D(`invalid`,K),D(`validCount`,W),D(`complete`,M.complete,!0),D(`invalidCount`,M.invalidCount,!0),D(`converged`,M.converged,!0),D(`limited`,M.iterationLimitReached,!0),...w===0?[D(`loss`,de),D(`history`,j,!0)]:[]],declarations:O,body:`let count = validCount[validCountOffset];
  var usable = count != 0u && invalid[invalidOffset] == 0u;
  ${w===0?`if (usable) {
    let value = loss[lossOffset];
    usable = finite(value);
    history[historyOffset] = select(missing(), value, usable);
  }
  limited[limitedOffset] = u32(usable);`:``}
  complete[completeOffset] = u32(usable);
  invalidCount[invalidCountOffset] = ${N}u - count;
  if (!usable) {
    converged[convergedOffset] = 0u;
    limited[limitedOffset] = 0u;
  }`})),q}var F=`GPURasterEmbeddingHead`;function ae(e,t,r,i,a){let{layout:o,layers:s,kind:c}=r,{inputWidth:l,outputWidth:u,parameterCount:d}=o,{weights:f,vectors:p,validity:m,fitComplete:h,validityOutput:g,completeOutput:_,labels:v,bands:y}=a,S=c===`classification`&&s.length===1,C=S?`embeddingHeadLinearValueInRange`:`finite`,w=S?te:``,A=[T(e,{id:`${t}-initialize-complete`,operation:F,variant:`initialize-model-certificate`,invocationCount:1,bindings:[...h?[D(`fitComplete`,h)]:[],D(`complete`,_,!0)],body:`complete[completeOffset] = ${h?`u32(fitComplete[fitCompleteOffset] == 1u)`:`1u`};`}),T(e,{id:`${t}-check-weights`,operation:F,variant:`check-model-weight-range`,invocationCount:d,bindings:[D(`weights`,f),{name:`complete`,view:_,type:`atomic<u32>`,access:`read_write`}],declarations:O+w,body:`if (!${C}(weights[weightsOffset + index])) { atomicStore(&complete[completeOffset], 0u); }`})],j=n(e,`${t}-scores`,`float32`,i*u),M=n(e,`${t}-dense-complete`,`uint32`,1),N=n(e,`${t}-dense-controls`,`float32`,b(s.length)),P=v?n(e,`${t}-probabilities`,`float32`,i*u):j;A.push(E(e,{id:`${t}-initialize-dense-controls`,operation:F,view:N,type:`f32`,value:`1.0`}),...new x({id:`${t}-dense`,rowCount:i,inputWidth:l,layers:s,inputs:p,parameters:f,controls:N,output:{predictions:j,status:{complete:M}}}).getCommandNodes(e),T(e,{id:`${t}-resolve-dense`,operation:F,variant:v?`softmax-and-labels`:`regression-validity`,invocationCount:i,bindings:[D(`vectors`,p),...m?[D(`mask`,m)]:[],D(`scores`,j),D(`complete`,_),D(`validity`,g,!0),...v?[D(`probabilities`,P,!0),D(`labels`,v,!0)]:[]],declarations:ee+w,body:`var usable = complete[completeOffset] == 1u${m?` && mask[maskOffset + index] != 0u`:``};
  if (usable) {
    for (var dimension = 0u; dimension < ${l}u; dimension++) {
      if (!${C}(vectors[vectorsOffset + index * ${l}u + dimension])) { usable = false; break; }
    }
  }
  let rowStart = scoresOffset + index * ${u}u;
  var best = 0u;
  if (usable) {
    for (var channel = 0u; channel < ${u}u; channel++) {
      let logit = scores[rowStart + channel];
      if (!finite(logit)) { usable = false; break; }
      if (logit > scores[rowStart + best]) { best = channel; }
    }
  }
  validity[validityOffset + index] = u32(usable);
  ${v?`labels[labelsOffset + index] = select(${k}u, best, usable);
  if (!usable) { return; }
  let largest = scores[rowStart + best];
  var mass = 0.0;
  for (var channel = 0u; channel < ${u}u; channel++) {
    mass += embeddingHeadSoftmaxTerm(scores[rowStart + channel], largest);
  }
  for (var channel = 0u; channel < ${u}u; channel++) {
    probabilities[probabilitiesOffset + index * ${u}u + channel] =
      embeddingHeadSoftmaxTerm(scores[rowStart + channel], largest) / mass;
  }`:``}`}));for(let[n,r]of y.entries())A.push(T(e,{id:`${t}-publish-band-${n}`,operation:F,variant:`publish-raster-band`,invocationCount:i,bindings:[D(`validity`,g),D(`values`,P),D(`band`,r,!0)],declarations:O+`
override BAND_INDEX: u32;`,constants:{BAND_INDEX:n},body:`var value = missing();
  if (validity[validityOffset + index] != 0u) {
    value = values[valuesOffset + index * ${u}u + BAND_INDEX];
  }
  band[bandOffset + index] = value;`}));return A}var I=`raster-embedding-head`,L=1048576,R=4096,z=2,B=64,V=256,H=268435456;function U(e){return W(I,e).layout}function W(e,t){C(e,!!t,`model must supply dimensions and kind`);let{dimensions:n,hiddenWidths:i,kind:a}=r(t,[`dimensions`,`hiddenWidths`,`kind`]);u(e,`model.dimensions`,n,1,A),C(e,a===`classification`||a===`regression`,`model.kind must be classification or regression`);let o=a===`classification`?t.classCount:t.bandCount;u(e,a===`classification`?`model.classCount`:`model.bandCount`,o,1,64),C(e,i===void 0||Array.isArray(i),`model.hiddenWidths must be an array of zero to two widths when supplied`);let s=Array.from(i??[]);u(e,`model.hiddenWidths.length`,s.length,0,z);let c=s.map((t,n)=>(u(e,`model.hiddenWidths[${n}]`,t,1,B),Object.freeze({width:t,activation:`relu`})));c.push(Object.freeze({width:o,activation:`identity`}));let l=y(e,n,c);return Object.freeze({kind:a,layers:Object.freeze(c),layout:l})}function oe(e,t,n){let{kind:r,layout:i,layers:o}=t,c=i.layers.reduce((e,t)=>e+t.inputWidth*t.width,0);l(e,`inference multiplyAccumulateCount`,n*c,a);let u=o.reduce((e,t)=>e+t.width,0),d=b(o.length),f=n*(2*u+(r===`classification`?i.outputWidth:0))+d+1,p=Math.max(d,n*Math.max(...o.map(e=>e.width)));return l(e,`inference scratch binding byteLength`,p*4,s),l(e,`inference scratchByteLength`,f*4,H),{largestScratchWords:p,maximumGatedWorkgroupCount:0,estimatedCommandNodeCount:6+2*o.length+i.outputWidth}}function se(e,t,n,r){let{layout:i,layers:o}=t,s=i.layers.reduce((e,t)=>e+t.inputWidth*t.width,0);l(e,`fit multiplyAccumulateCount`,n*s*(4*r+1),a);let c=Math.ceil(n/256),u=Math.ceil(Math.log2(c)),d=Math.max(i.inputWidth,...o.map(e=>e.width)),f=Math.max(...i.layers.map(e=>e.width*(e.inputWidth+1))),p=Math.max(n*d,c*f),m=Math.max(Math.ceil(n/16)*Math.ceil(d/16),Math.ceil(p/w(p))),h=2+2*o.length+1+(1+u)+1,g=2+2*o.length+o.length*(3+u)+o.length-1,_=3*(r>0?h+g+3:h+1)*Math.ceil((r+1)/2),v=n>V?2:1;return{largestScratchWords:Math.max(n*d,i.parameterCount,c*2*f,_),maximumGatedWorkgroupCount:m,estimatedCommandNodeCount:10+2*v+h+Number(r>0)+r*(h+g+5)}}var G=[`complete`,`invalidCount`,`iterationCount`,`converged`,`iterationLimitReached`],ce=class{id;grid;raster;layout;estimatedCommandNodeCount;snapshot;plan;pixelCount;largestScratchWords;maximumGatedWorkgroupCount;views;constructor(t){let{mode:n,grid:a,vectors:s,validity:c,model:p,output:_,id:v=I}=r(t,[`mode`,`grid`,`vectors`,`validity`,`model`,`output`,`id`]);this.id=v,C(v,n===`inference`||n===`fit`,`mode must be inference or fit`),C(v,!!a,`grid must supply dimensions and affine`);let y=r(a,[`width`,`height`,`affine`,`pixelInterpretation`,`coordinateReferenceSystem`,`level`,`levelZeroOrigin`]);C(v,Array.isArray(y.affine),`grid.affine must contain six finite coefficients`),C(v,y.levelZeroOrigin===void 0||Array.isArray(y.levelZeroOrigin),`grid.levelZeroOrigin must contain two finite coordinates`),this.grid=g(y),this.pixelCount=h(v,this.grid),l(v,`grid pixel count`,this.pixelCount,L);let[b,x,,S,w]=this.grid.affine,T=b*w-x*S;C(v,Number.isFinite(T)&&T!==0,`grid.affine must be invertible`),C(v,this.grid.pixelInterpretation===`area`||this.grid.pixelInterpretation===`point`,`grid.pixelInterpretation must be area or point`),C(v,this.grid.level===void 0||Number.isSafeInteger(this.grid.level)&&this.grid.level>=0,`grid.level must be a non-negative integer`),C(v,this.grid.levelZeroOrigin===void 0||this.grid.levelZeroOrigin.length===2&&this.grid.levelZeroOrigin.every(Number.isFinite),`grid.levelZeroOrigin must contain two finite coordinates`);let{pixelCount:E}=this,D=W(v,p),{kind:O,layout:k}=D;this.plan=D,this.layout=k;let A={vectors:s,validity:c},j={};o(v,`vectors`,s,`float32`,E*k.inputWidth),c!==void 0&&o(v,`validity`,c,`uint32`,E);let M=_?.status;if(C(v,typeof M==`object`&&!!M,`output.status must supply the declared uint32 scalars`),n===`inference`){let{weights:a,fitComplete:l}=r(t,[`weights`,`fitComplete`]),u=_,{validity:d}=r(u,[`validity`]),{complete:p}=i(v,M,[`complete`]),m=O===`classification`?`probabilities`:`values`,h=O===`classification`?u.probabilities:u.values,g=O===`classification`?u.labels:void 0,y=Array.isArray(h)?Object.freeze(Array.from(h)):void 0;C(v,y!==void 0&&y.length===k.outputWidth,`output.${m} must contain ${k.outputWidth} band views`),o(v,`weights`,a,`float32`,k.parameterCount),l!==void 0&&o(v,`fitComplete`,l,`uint32`,1),o(v,`output.validity`,d,`uint32`,E),o(v,`output.status.complete`,p,`uint32`,1),O===`classification`&&(C(v,g!==void 0,`output.labels must be a uint32 view`),o(v,`output.labels`,g,`uint32`,E),j[`output.labels`]=g);let b={},x=y.map((e,t)=>{let n=`output.${m}[${t}]`;return o(v,n,e,`float32`,E),b[n]=e,Object.freeze({id:O===`classification`?`probability-${t}`:`regression-${t}`,format:`float32`,storage:Object.freeze({kind:`buffer`,values:e}),validity:d})});g&&x.push(Object.freeze({id:`labels`,format:`uint32`,storage:Object.freeze({kind:`buffer`,values:g}),validity:d})),Object.assign(A,{weights:a,fitComplete:l}),Object.assign(j,b,{"output.validity":d,"output.status.complete":p}),f(v,b,{"output.validity":d}),f(v,{"output.validity":d,"output.labels":g},{"output.status.complete":p}),this.raster=new e({id:`${v}-raster`,metadata:this.grid,bands:Object.freeze(x)}),this.snapshot={mode:n,props:{vectors:s,validity:c,weights:a,fitComplete:l,validityOutput:d,completeOutput:p,labels:g,bands:y}}}else{let{pixelRows:e,targets:a,initialWeights:l,adamParameters:d,maximumIterations:p}=r(t,[`pixelRows`,`targets`,`initialWeights`,`adamParameters`,`maximumIterations`]),{weights:m,lossHistory:h}=r(_,[`weights`,`lossHistory`]),g=i(v,M,G);u(v,`maximumIterations`,p,0,64);let y=e?.length??0;u(v,`pixelRows.length`,y,1,R),o(v,`pixelRows`,e,`uint32`,y),o(v,`targets`,a,O===`classification`?`uint32`:`float32`,O===`classification`?y:y*k.outputWidth),o(v,`initialWeights`,l,`float32`,k.parameterCount),o(v,`adamParameters`,d,`float32`,6),o(v,`output.weights`,m,`float32`,k.parameterCount),o(v,`output.lossHistory`,h,`float32`,p+1);for(let e of G){let t=g[e];o(v,`output.status.${e}`,t,`uint32`,1),j[`output.status.${e}`]=t}f(v,{"output.weights":m},{"output.status.iterationCount":g.iterationCount}),Object.assign(A,{pixelRows:e,targets:a,initialWeights:l,adamParameters:d}),Object.assign(j,{"output.weights":m,"output.lossHistory":h}),this.snapshot={mode:n,props:{vectors:s,validity:c,pixelRows:e,targets:a,initialWeights:l,adamParameters:d,maximumIterations:p,output:{weights:m,lossHistory:h,status:g}}}}m(v,j),f(v,j,A),this.views={...A,...j};let N=this.snapshot.mode===`inference`?oe(v,D,E):se(v,D,this.snapshot.props.pixelRows.length,this.snapshot.props.maximumIterations);this.largestScratchWords=N.largestScratchWords,this.maximumGatedWorkgroupCount=N.maximumGatedWorkgroupCount,this.estimatedCommandNodeCount=N.estimatedCommandNodeCount,d(v,this.estimatedCommandNodeCount)}getCommandNodes(e){let{id:t,pixelCount:n,plan:r,snapshot:i}=this;p(e,t,this.views);let{limits:a}=e.device;for(let[e,n]of Object.entries(this.views))n&&l(t,`${e} buffer byteLength`,n.buffer.byteLength,a.maxBufferSize);let o=i.mode===`fit`,s=this.largestScratchWords*4;return c(e.device,t,`embedding head scratch`,s,`reduce the raster tile, label count or layer width`),l(t,`scratch buffer byteLength`,s,a.maxBufferSize),u(t,`maxComputeWorkgroupSizeX`,a.maxComputeWorkgroupSizeX,256,4294967295),u(t,`maxComputeInvocationsPerWorkgroup`,a.maxComputeInvocationsPerWorkgroup,256,4294967295),u(t,`maxStorageBuffersPerShaderStage`,a.maxStorageBuffersPerShaderStage,o?8:r.kind===`classification`?7:5,4294967295),u(t,`maxComputeWorkgroupSizeY`,a.maxComputeWorkgroupSizeY,16,4294967295),u(t,`maxComputeWorkgroupStorageSize`,a.maxComputeWorkgroupStorageSize,o?3072:2048,4294967295),o&&l(t,`fit gated workgroup count`,this.maximumGatedWorkgroupCount,a.maxComputeWorkgroupsPerDimension),i.mode===`inference`?ae(e,t,r,n,i.props):ie(e,t,r,n,i.props)}},le=j({parameters:P,rebuildOn:[`model.classCount`,`model.hiddenWidths`],caption:`Class labels from synthetic embeddings and deterministic illustrative weights. Supply trained weights for real predictions.`,createInputs({aspect:e}){let t=Math.max(24,Math.min(144,Math.round(48*e))),n=48*t,r=new Float32Array(n*2),i=new Float32Array(n),a=new Uint32Array(n);for(let e=0;e<n;e++){let n=2*((e%t+.5)/t)-1,o=1-2*((Math.floor(e/t)+.5)/48);a[e]=Number((n+.64)**2+(o-.55)**2>.11**2);let s=n+.3*Math.sin(4*o+n);r[e*2]=s,r[e*2+1]=o+.36*Math.sin(5*n-o),i[e]=a[e]?s:NaN}return{columns:t,rows:48,pixelCount:n,vectors:r,firstFeature:i,validity:a,aspect:e}},build(e,t,n){let{columns:r,rows:i,pixelCount:a,aspect:o}=t,s=n[`model.classCount`],c=n[`model.hiddenWidths`]===1,l={kind:`classification`,dimensions:2,classCount:s,hiddenWidths:c?[4]:[]},u=U(l),d=new Float32Array(u.parameterCount);c&&d.set([1,-1,0,0,0,0,1,-1],u.layers[0].weightOffset);let f=c?[[2.4,0,1.7,0],[0,2.4,0,1.7],[0,0,1.1,1.1]]:[[2.4,0],[-2.4,0],[0,1.8]],p=c?[-.6,-.6,.05]:[0,0,.2],m=u.layers[u.layers.length-1];for(let e=0;e<s;e++){for(let t=0;t<m.inputWidth;t++)d[m.weightOffset+t*s+e]=f[e][t];d[m.biasOffset+e]=p[e]}let h=Array.from({length:s},(t,n)=>e.allocate(`probability-${n}`,`float32`,a)),g=e.allocate(`labels`,`uint32`,a);return e.graph.add(new ce({mode:`inference`,grid:{width:r,height:i,affine:[o/r,0,0,0,-1/i,1],pixelInterpretation:`area`},model:l,vectors:e.upload(`vectors`,`float32`,t.vectors).view,validity:e.upload(`input-validity`,`uint32`,t.validity).view,weights:e.upload(`illustrative-weights`,`float32`,d).view,output:{probabilities:h.map(e=>e.view),labels:g.view,validity:e.allocate(`output-validity`,`uint32`,a).view,status:{complete:e.allocate(`complete`,`uint32`,1).view}}})),{outputs:{firstFeature:e.upload(`first-feature`,`float32`,t.firstFeature),labels:g,probabilities:h}}},interaction:{kind:`probe`,hint:`probe a pixel`,rest:[.52,.53],resolve(e,{inputs:{columns:t,rows:n},outputs:r,world:i,peek:a}){let o=[0,0,i.width,i.height],{column:s,row:c,index:l}=M(t,n,o,e.x,e.y),u=N(t,n,o,s,c),d=a(r.labels)?.[l],f=r.probabilities.map(e=>a(e)?.[l]),p=d===void 0?void 0:f[d],m=d===4294967295?`No data`:p===void 0?`Reading class probabilities`:`Class ${d} · ${Math.round(100*p)}%`;return{glyphs:[{shape:`crosshair`,at:u}],readout:m}}},draw:({inputs:{columns:e,rows:t},outputs:n})=>[{layer:`raster`,context:!0,values:n.firstFeature,columns:e,rows:t,ramp:`diverging`,range:[-1.3,1.3]},{layer:`raster`,values:n.labels,columns:e,rows:t}]});export{le as default};