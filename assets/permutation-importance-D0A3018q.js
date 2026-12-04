import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{C as t,F as n,N as r,O as i,P as a,_ as o,j as s,v as c,w as l}from"./gpu-contributor-utils-OuVhDNj4.js";import{d as u,n as d,r as f}from"./construction-snapshot-DoJVhTks.js";import{a as p,i as m}from"./graph-chunk-dispatch-DLy3DHz3.js";import{t as h}from"./addition-rounding-error-wgsl-JFCqC7qh.js";import{a as ee,c as g,i as te,o as _,r as v,s as y}from"./fixed-point-accumulator-UHrsJ1AF.js";import{t as b}from"./multiplication-rounding-error-wgsl-P721A62W.js";import{p as x,r as S}from"./wgsl-common-BKrfDSni.js";import{n as C,t as w}from"./philox-random-CF1QEW4n.js";import{t as T}from"./gpu-reduction-3lRYdrui.js";import{t as E}from"./gpu-sort-DJW-ayr2.js";import{d as D,s as O}from"./wgsl-kernel-nodes-fscJqtt3.js";import{t as k}from"./compensated-sum-wgsl-BN0GHFR_.js";import{n as A}from"./define-run-CmSjKmXo.js";import{M as j,N as M,z as N}from"./pointer-overlay-BrluZLp7.js";import{n as P,o as F}from"./text-fVlFSh6m.js";import{Eh as ne}from"./entry-preview-BpX85BBF.js";var I=`GPUPermutationImportance`,re=1048576,L=16777216,ie=w.fittingMinibatchOrder.id;function R(e){return o(I,`seed[0]`,e[0],0,4294967295),o(I,`seed[1]`,e[1],0,4294967295),Uint32Array.of(e[0],e[1])}var z=16777216,B=(2-2**-23)*2**127;function V(e){return{accuracy:1,mae:4,mse:6}[e]}function ae(e,t){if(e===`accuracy`)return{restoreFactor:Math.fround(1/t),scoreLimit:t};let n=Math.ceil(Math.log2(t)),r=2**-(e===`mse`?n+1:2*n+1),i=e===`mse`?r**2:r,a=Math.fround(1/(t*i)),o=Math.fround(B/a);return Number.isFinite(Math.fround(o*a))||(o=Math.fround(o*(1-2**-24))),{residualScale:r,restoreFactor:a,scoreLimit:o}}function oe(e,t){let n=e!==`accuracy`,r=t&&n,i=V(e),a=`
${x}
${r?h:``}
${r&&e===`mse`?b:``}
override SCORE_LIMIT: f32;
${n?`override RESIDUAL_SCALE: f32;`:``}
`,o=e===`accuracy`?`
  usable = usable && predicted >= 0.0 && observed >= 0.0 &&
    predicted < ${z}.0 && observed < ${z}.0 &&
    floor(predicted) == predicted && floor(observed) == observed;`:``,s={accuracy:`loss = select(1.0, 0.0, predicted == observed);`,mae:`loss = abs(residual);`,mse:`if (abs(residual) < 18446744073709551616.0) { loss = residual * residual; }`}[e],c=r?`var terms: array<f32, ${i}>;
  let before = baselinePredictions[baselinePredictionsOffset + index];
  if (usable && predicted != before) {
    let previous = before * RESIDUAL_SCALE;
    let previousResidual = previous - scaledObserved;
    let residualError = getAdditionRoundingError(scaledPrediction, -scaledObserved, residual);
    let previousError = getAdditionRoundingError(previous, -scaledObserved, previousResidual);
    // Keep the two losses and their corrections separate until the signed integer reduction.
    terms[0] = loss;
    terms[1] = -baselineLoss;
    ${e===`mse`?`terms[2] = residualError * (2.0 * residual + residualError);
    terms[3] = -previousError * (2.0 * previousResidual + previousError);
    terms[4] = getMultiplicationRoundingError(residual, residual, loss);
    terms[5] = -getMultiplicationRoundingError(previousResidual, previousResidual, baselineLoss);`:`terms[2] = select(-residualError, residualError, residual >= 0.0);
    terms[3] = select(previousError, -previousError, previousResidual >= 0.0);`}
  }
  let changeBase = changesOffset + index * ${i}u;
  for (var term = 0u; term < ${i}u; term++) {
    changes[changeBase + term] = terms[term];
  }`:`changes[changesOffset + index] = select(0.0, loss - baselineLoss, usable);`;return{declarations:a,body:`let predicted = predictions[predictionsOffset + index];
  let observed = targets[targetsOffset + index];
  var usable = isFiniteValue(predicted) && isFiniteValue(observed);${o}
  ${n?`let scaledPrediction = predicted * RESIDUAL_SCALE;
  let scaledObserved = observed * RESIDUAL_SCALE;
  var residual = 0.0;`:``}
  var loss = -1.0;
  if (usable) {
    ${n?`residual = scaledPrediction - scaledObserved;`:``}
    ${s}
  }
  usable = loss >= 0.0 && loss <= SCORE_LIMIT;
  ${t?`let baselineLoss = baselineLosses[baselineLossesOffset + index];
  usable = usable && baselineLoss >= 0.0;
  ${c}`:`baselineLosses[baselineLossesOffset + index] = select(-1.0, loss, usable);`}
  losses[lossesOffset + index] = select(0.0, loss, usable);
  ${e===`mse`?`// Flag a potentially flushed square so an all-zero reduction cannot certify it.
  let couldUnderflow = predicted != observed && loss < 0x1p-126f;
  rowStatuses[rowStatusesOffset + index] = select(2u, select(0u, 1u, couldUnderflow), usable);`:`rowStatuses[rowStatusesOffset + index] = select(2u, 0u, usable);`}`}}var se=`${S}
${x}`,ce={declarations:`${v}
${y(`sumWords`)}
override HEADROOM_BITS: u32;
override CHANGE_TERM_COUNT: u32;
var<workgroup> partialChanges: array<vec3<u32>, 256>;`,body:`let unitExponent = getFixedPointUnitExponent(scale[scaleOffset], HEADROOM_BITS);
  var subtotal = vec3<u32>(0u);
  if (index < INVOCATION_COUNT) {
    let start = changesOffset + index * CHANGE_TERM_COUNT;
    for (var term = 0u; term < ${V(`mse`)}u; term++) {
      if (term == CHANGE_TERM_COUNT) { break; }
      subtotal = addFixedPoint(subtotal, quantizeFixedPoint(changes[start + term], unitExponent));
    }
  }
  partialChanges[localInvocationIndex] = subtotal;
  workgroupBarrier();
  for (var stride = 128u; stride > 0u; stride = stride >> 1u) {
    if (localInvocationIndex < stride) {
      partialChanges[localInvocationIndex] = addFixedPoint(
        partialChanges[localInvocationIndex], partialChanges[localInvocationIndex + stride]);
    }
    workgroupBarrier();
  }
  if (localInvocationIndex == 0u) {
    addFixedPointToSumWords(0u, partialChanges[0]);
  }`},le=`
  let baseline = trialChanges[trialChangesOffset];
  if (index == 0u) { baselineScore[baselineScoreOffset] = baseline; }
  let featureBase = trialChangesOffset + 1u + index * REPEAT_COUNT;
  var usable = isFiniteValue(baseline);
  var minimumChange = 3.402823466e+38;
  var maximumChange = -3.402823466e+38;
  for (var repeatIndex = 0u; repeatIndex < 64u; repeatIndex++) {
    if (repeatIndex == REPEAT_COUNT) { break; }
    let change = trialChanges[featureBase + repeatIndex];
    if (!isFiniteValue(change)) {
      usable = false;
      break;
    }
    minimumChange = min(minimumChange, change);
    maximumChange = max(maximumChange, change);
  }
  var meanIncrease = getNaN();
  var deviation = getNaN();
  if (usable) {
    meanIncrease = minimumChange;
    deviation = 0.0;
    let changeRange = maximumChange - minimumChange;
    if (changeRange > 0.0) {
      // Compute the variance on [0, 1] before restoring the score scale.
      var normalizedMean = 0.0;
      var squaredDeviations = 0.0;
      for (var repeatIndex = 0u; repeatIndex < 64u; repeatIndex++) {
        if (repeatIndex == REPEAT_COUNT) { break; }
        let normalized = (trialChanges[featureBase + repeatIndex] - minimumChange) / changeRange;
        let delta = normalized - normalizedMean;
        normalizedMean += delta / f32(repeatIndex + 1u);
        squaredDeviations += delta * (normalized - normalizedMean);
      }
      meanIncrease += changeRange * normalizedMean;
      deviation = changeRange * sqrt(max(0.0, squaredDeviations / f32(REPEAT_COUNT)));
    }
    usable = abs(meanIncrease) <= SCORE_LIMIT && deviation <= SCORE_LIMIT;
    if (usable) {
      meanIncrease *= SCORE_RESTORE;
      deviation *= SCORE_RESTORE;
    }
  }
  // Publish one representation of zero for unchanged predictions.
  let canonicalMean = select(meanIncrease, 0.0, meanIncrease == 0.0);
  mean[meanOffset + index] = select(getNaN(), canonicalMean, usable);
  standardDeviation[standardDeviationOffset + index] = select(getNaN(), deviation, usable);
  validity[validityOffset + index] = select(0u, 1u, usable);`,H=new WeakMap;function U(e,t,n){let{rowCount:r,featureCount:i,repeatCount:a,features:s,targets:c,parameters:l,blockIds:d,output:f,predictor:p}=n,m=H.get(e)?.get(t)??0,h=m===0?t:`${t}-retry-${m}`,v=[],y=(t,n,i=r)=>u(e,`${h}-${t}`,n,i),b=y(`predictions`,`float32`),x=y(`baseline-predictions`,`float32`),w=y(`permuted-features`,`float32`,r*i),k=y(`losses`,`float32`),A=y(`baseline-losses`,`float32`),j=n.metric!==`accuracy`,M=V(n.metric),N=r*M,P=y(`changes`,`float32`,N),F=j&&{scale:y(`change-scale`,`uint32`,1),words:y(`change-words`,`uint32`,3)},ne=y(`row-statuses`,`uint32`),re=y(`reduced-score`,`float32`,1),L=y(`reduced-change`,`float32`,1),R=y(`score-status`,`uint32`,1),z=y(`trial-changes`,`float32`,1+i*a),B=y(`row-ids`,`uint32`),U=y(`random-keys`,`uint32`),W=y(`ordered-keys`,`uint32`),G=y(`random-rows`,`uint32`),K=d&&{keys:d,canonicalKeys:y(`canonical-block-keys`,`uint32`),canonicalRows:y(`canonical-block-rows`,`uint32`),randomBlockKeys:y(`random-block-keys`,`uint32`),shuffledRows:y(`shuffled-block-rows`,`uint32`)},q=(t,n)=>{v.push(O(e,{...n,id:`${h}-${t}`,operation:I}))},J=(e,t)=>D(e,t),Y=(e,t)=>D(e,t,`read_write`),X=(t,n,r,i,a)=>v.push(...new E({id:`${h}-${t}`,keys:n,values:r,outputKeys:i,outputValues:a}).getCommandNodes(e)),{residualScale:Z,restoreFactor:ue,scoreLimit:Q}=ae(n.metric,r),$=(t,n,r,i=`sum`)=>v.push(...new T({id:`${h}-${t}`,input:n,output:r,operation:i}).getCommandNodes(e)),de=t=>{if(!F){$(`reduce-change-${t}`,P,L);return}let{scale:n,words:i}=F,a=`${h}-reduce-change-${t}`,o=I;v.push(..._(e,{id:`${a}-scale`,operation:o,values:P,scale:n}),te(e,{id:`${a}-clear`,operation:o,words:i})),q(`accumulate-change-${t}`,{variant:`accumulate-regression-change`,invocationCount:r,workgroupSize:256,guardIndex:!1,bindings:[J(`changes`,P),J(`scale`,n),D(`sumWords`,i,`atomic`)],constants:{HEADROOM_BITS:g(N),CHANGE_TERM_COUNT:M},...ce}),v.push(ee(e,{id:`${a}-decode`,operation:o,words:i,scale:n,maximumTermCount:N,output:L}))},fe=(a,s)=>{let l=s!==0,u=`${h}-prediction-${s}`,d=l?b:x;try{let n=p.getCommandNodes(e,{id:u,features:a,predictions:d,rowCount:r,featureCount:i});o(t,`predictor request ${u} command node count`,n.length,1,p.estimatedCommandNodeCount),v.push(...n)}catch(n){let r=H.get(e)??new Map;throw r.set(t,m+1),H.set(e,r),n}q(`score-rows-${s}`,{variant:`score-rows-${n.metric}-${l?`paired`:`baseline`}`,invocationCount:r,bindings:[J(`predictions`,d),J(`targets`,c),Y(`losses`,k),Y(`rowStatuses`,ne),...l?[J(`baselineLosses`,A),Y(`changes`,P)]:[Y(`baselineLosses`,A)],...l&&Z!==void 0?[J(`baselinePredictions`,x)]:[]],constants:{SCORE_LIMIT:Q,...Z===void 0?{}:{RESIDUAL_SCALE:Z}},...oe(n.metric,l)}),$(`reduce-score-${s}`,k,re),$(`reduce-status-${s}`,ne,R,`max`),l&&de(s),q(`store-score-${s}`,{variant:l?`store-trial-change`:`store-baseline-score`,invocationCount:1,bindings:[J(`reducedScore`,re),J(`scoreStatus`,R),Y(`trialChanges`,z),...l?[J(`reducedChange`,L)]:[]],declarations:`${S}
override SCORE_LIMIT: f32;
${l?`override TRIAL_INDEX: u32;`:`override SCORE_RESTORE: f32;`}`,constants:{SCORE_LIMIT:Q,...l?{TRIAL_INDEX:s}:{SCORE_RESTORE:ue}},body:`let score = reducedScore[reducedScoreOffset];
  let rowStatus = scoreStatus[scoreStatusOffset];
  var result = getNaN();
  if ((rowStatus == 0u || (rowStatus == 1u && score > 0.0)) && score <= SCORE_LIMIT) {
    ${l?`result = reducedChange[reducedChangeOffset];`:`result = score * SCORE_RESTORE;`}
  }
  trialChanges[trialChangesOffset${l?` + TRIAL_INDEX`:``}] = result;`})};q(`copy-features`,{variant:`copy-features`,invocationCount:r*i,bindings:[J(`features`,s),Y(`permutedFeatures`,w)],body:`permutedFeatures[permutedFeaturesOffset + index] = features[featuresOffset + index];`}),q(`row-indices`,{variant:`row-indices`,invocationCount:r,bindings:[Y(`rowIds`,B)],body:`rowIds[rowIdsOffset + index] = index;`}),K&&X(`sort-canonical-blocks`,K.keys,B,K.canonicalKeys,K.canonicalRows),fe(s,0);for(let e=0;e<i;e++){for(let t=0;t<a;t++){let n=1+e*a+t;q(`random-keys-${n}`,{variant:`philox-row-keys`,invocationCount:r,bindings:[J(`parameters`,l),Y(`randomKeys`,U)],declarations:`${C}\noverride FEATURE_INDEX: u32;\noverride REPEAT_INDEX: u32;`,constants:{FEATURE_INDEX:e,REPEAT_INDEX:t},body:`let seed = vec2<u32>(parameters[parametersOffset], parameters[parametersOffset + 1u]);
  randomKeys[randomKeysOffset + index] = philox4x32(
    vec4<u32>(index, REPEAT_INDEX, FEATURE_INDEX + 1u, ${ie}u), seed).x;`}),X(`sort-random-${n}`,U,B,W,G),K&&(q(`random-block-keys-${n}`,{variant:`random-block-keys`,invocationCount:r,bindings:[J(`randomRows`,G),J(`blockIds`,K.keys),Y(`randomBlockKeys`,K.randomBlockKeys)],body:`let sourceRow = randomRows[randomRowsOffset + index];
  randomBlockKeys[randomBlockKeysOffset + index] = blockIds[blockIdsOffset + sourceRow];`}),X(`sort-shuffled-blocks-${n}`,K.randomBlockKeys,G,W,K.shuffledRows)),q(`permute-${n}`,{variant:K?`permute-within-block`:`permute-global`,invocationCount:r,bindings:[J(`features`,s),J(`shuffledRows`,K?.shuffledRows??G),Y(`permutedFeatures`,w),...K?[J(`canonicalRows`,K.canonicalRows),J(`canonicalKeys`,K.canonicalKeys)]:[]],declarations:`override FEATURE_OFFSET: u32;`,constants:{FEATURE_OFFSET:e*r},body:`let shuffledRow = shuffledRows[shuffledRowsOffset + index];
  ${K?`let destinationRow = canonicalRows[canonicalRowsOffset + index];
  let hasBlock = canonicalKeys[canonicalKeysOffset + index] != 0xffffffffu;
  let sourceRow = select(destinationRow, shuffledRow, hasBlock);`:`let destinationRow = index;
  let sourceRow = shuffledRow;`}
  permutedFeatures[permutedFeaturesOffset + FEATURE_OFFSET + destinationRow] =
    features[featuresOffset + FEATURE_OFFSET + sourceRow];`}),fe(w,n)}e+1<i&&q(`restore-feature-${e}`,{variant:`restore-feature`,invocationCount:r,bindings:[J(`features`,s),Y(`permutedFeatures`,w)],declarations:`override FEATURE_OFFSET: u32;`,constants:{FEATURE_OFFSET:e*r},body:`let element = FEATURE_OFFSET + index;
  permutedFeatures[permutedFeaturesOffset + element] = features[featuresOffset + element];`})}return q(`summarize`,{variant:`summarize-repeats`,invocationCount:i,bindings:[J(`trialChanges`,z),Y(`baselineScore`,f.baselineScore),Y(`mean`,f.mean),Y(`standardDeviation`,f.standardDeviation),Y(`validity`,f.validity)],declarations:`${se}
override REPEAT_COUNT: u32;
override SCORE_LIMIT: f32;
override SCORE_RESTORE: f32;`,constants:{REPEAT_COUNT:a,SCORE_LIMIT:Q,SCORE_RESTORE:ue},body:le}),v.push(...new T({id:`${h}-complete`,input:f.validity,output:f.status.complete,operation:`min`}).getCommandNodes(e)),v}function W(e,t,n,i,a){s(n,[i],`${e} ${t}`),r(e,t,n,a)}var G=256,K=128,q=2,J=5,Y=[`id`,`rowCount`,`featureCount`,`repeatCount`,`metric`,`features`,`targets`,`blockIds`,`parameters`,`predictor`,`output`],X=[`baselineScore`,`mean`,`standardDeviation`,`validity`,`status`],Z=class{id;estimatedCommandNodeCount;props;inputViews;outputViews;constructor(t){let{output:r,predictor:s,...u}=d(t,Y),p=u.id??`GPUPermutationImportance`;this.id=p,e(p,r!=null,`output must contain baselineScore, mean, standardDeviation, validity and status`);let{status:h,...ee}=d(r,X);e(p,h!=null,`output.status must contain complete`);let g=Object.freeze({...ee,status:f(p,h,[`complete`])}),te=s?.getCommandNodes;e(p,typeof te==`function`,`predictor.getCommandNodes must be a function`);let _=Object.freeze({estimatedCommandNodeCount:s.estimatedCommandNodeCount,inputViews:Object.freeze({...s.inputViews}),validateShape:s.validateShape?.bind(s),validateDevice:s.validateDevice?.bind(s),getCommandNodes:te.bind(s)});this.props=Object.freeze({...u,output:g,predictor:_});let{rowCount:v,featureCount:y,repeatCount:b,metric:x,features:S,targets:C,blockIds:w,parameters:T}=this.props;o(p,`rowCount`,v,1,re),o(p,`featureCount`,y,1,256),o(p,`repeatCount`,b,1,64),i(p,`rowCount * featureCount * repeatCount work`,v*y*b,L),e(p,x===`mse`||x===`mae`||x===`accuracy`,`metric must be mse, mae or accuracy`),o(p,`predictor.estimatedCommandNodeCount`,_.estimatedCommandNodeCount);let E=v<=G?q:J,D=v<=G?1:K,O=_.estimatedCommandNodeCount+2+2*E,k=O+(x===`accuracy`?E:5),A=2+D+(w?1+D:0);this.estimatedCommandNodeCount=2+(w?D:0)+O+y*b*(A+k)+(y-1)+1+q,c(p,this.estimatedCommandNodeCount),W(p,`features`,S,`float32`,v*y),W(p,`targets`,C,`float32`,v),w!==void 0&&W(p,`blockIds`,w,`uint32`,v),W(p,`parameters`,T,`uint32`,2),W(p,`output.baselineScore`,g.baselineScore,`float32`,1),W(p,`output.mean`,g.mean,`float32`,y),W(p,`output.standardDeviation`,g.standardDeviation,`float32`,y),W(p,`output.validity`,g.validity,`uint32`,y),W(p,`output.status.complete`,g.status.complete,`uint32`,1),_.validateShape?.({id:p,rowCount:v,featureCount:y}),this.inputViews={features:S,targets:C,blockIds:w,parameters:T,...Object.fromEntries(Object.entries(_.inputViews).map(([e,t])=>[`predictor.${e}`,t]))},this.outputViews={"output.baselineScore":g.baselineScore,"output.mean":g.mean,"output.standardDeviation":g.standardDeviation,"output.validity":g.validity,"output.status.complete":g.status.complete},m(p,this.outputViews);let j=new Map;for(let[t,r]of Object.entries(this.outputViews)){let i=r.buffer;if(!i.defaultBuffer)continue;let a=n(i.defaultBuffer),o=a.handle,s=typeof o==`object`&&o||typeof o==`function`?o:a,c=j.get(s);c?e(p,c.handle===i,`${t} and ${c.name} must use one graph handle for their shared default buffer`):j.set(s,{name:t,handle:i})}l(p,this.outputViews,this.inputViews),a(p,{"output.status.complete":g.status.complete},{"output.validity":g.validity})}getCommandNodes(e){let{id:n,props:r}=this,{rowCount:a,featureCount:o,repeatCount:s,predictor:c,metric:l}=r;p(e,n,{...this.inputViews,...this.outputViews});let{limits:u}=e.device;i(n,`storage bindings`,l===`accuracy`?6:7,u.maxStorageBuffersPerShaderStage),i(n,`workgroupSize`,256,Math.min(u.maxComputeWorkgroupSizeX,u.maxComputeInvocationsPerWorkgroup));for(let[r,c]of[[`permuted features scratch`,a*o],[`sort and scoring row scratch`,a],[`score change terms scratch`,a*V(l)],[`trial changes scratch`,1+o*s]]){let a=c*Float32Array.BYTES_PER_ELEMENT;t(e.device,n,r,a,`reduce rowCount, featureCount or repeatCount`),i(n,`${r} bytes`,a,e.device.limits.maxBufferSize)}return c.validateDevice?.(e,{id:n,rowCount:a,featureCount:o}),U(e,n,r)}};function ue(e){let t=d(e,[`coefficients`,`intercept`]),{coefficients:n,intercept:r}=t;return Object.freeze({inputViews:t,estimatedCommandNodeCount:1,validateShape({id:e,featureCount:t}){W(e,`predictor.coefficients`,n,`float32`,t),W(e,`predictor.intercept`,r,`float32`,1)},getCommandNodes(e,{id:t,features:i,predictions:a,rowCount:o,featureCount:s}){return[O(e,{id:t,operation:`GPUPermutationImportance`,variant:`linear-prediction`,invocationCount:o,bindings:[D(`features`,i),D(`coefficients`,n),D(`intercept`,r),D(`predictions`,a,`read_write`)],declarations:`${k}
override ROW_COUNT: u32;
override FEATURE_COUNT: u32;`,constants:{ROW_COUNT:o,FEATURE_COUNT:s},body:`var prediction = vec2<f32>(intercept[interceptOffset], 0.0);
  // One bounded dot product per row, with coefficients in feature order.
  for (var featureIndex = 0u; featureIndex < 256u; featureIndex++) {
    if (featureIndex == FEATURE_COUNT) { break; }
    let coefficient = coefficients[coefficientsOffset + featureIndex];
    if (coefficient != 0.0) {
      let term = coefficient * features[featuresOffset + featureIndex * ROW_COUNT + index];
      addCompensated(&prediction, term);
    }
  }
  predictions[predictionsOffset + index] = getCompensated(prediction);`})]}})}var Q=[`Signal`,`Unused`,`Block`],$=[.08,.24,.94,.86],de=[0,850],fe=A({parameters:ne,caption:`Illustrative linear model. Within-block shuffling preserves the Block feature.`,createInputs({world:e}){let t=[0,1,3,2,7,6,4,5],n=[6,3,4,1,9,12,15,18],r=t.map((e,t)=>t%2?-2:9),i=Float32Array.of(7,0,1),a=Float32Array.from(t,(e,t)=>i[0]*e+i[2]*r[t]+3+(t%2?1:-1)),o=Q.map((t,n)=>N($,e,(n+.5)/Q.length)),s=M(o.flatMap(e=>[e,0]));return{features:Float32Array.from([...t,...n,...r]),targets:a,coefficients:i,intercept:3,globalBlockIds:new Uint32Array(t.length),spatialBlockIds:Uint32Array.from(t,(e,t)=>t%2),centers:o,probe:s,selected:0}},build(e,t,n){let r=t.targets.length,i=Q.length,a=e.allocate(`block-ids`,`uint32`,r),o=e.allocate(`mean`,`float32`,i),s=e.allocate(`standard-deviation`,`float32`,i);return e.graph.add(new Z({rowCount:r,featureCount:i,repeatCount:n.repeatCount,metric:`mse`,features:e.upload(`features`,`float32`,t.features).view,targets:e.upload(`targets`,`float32`,t.targets).view,blockIds:a.view,parameters:e.upload(`seed`,`uint32`,R([4275878552,2309737967])).view,predictor:ue({coefficients:e.upload(`coefficients`,`float32`,t.coefficients).view,intercept:e.upload(`intercept`,`float32`,Float32Array.of(t.intercept)).view}),output:{baselineScore:e.allocate(`baseline-score`,`float32`,1).view,mean:o.view,standardDeviation:s.view,validity:e.allocate(`validity`,`uint32`,i).view,status:{complete:e.allocate(`complete`,`uint32`,1).view}}})),{outputs:{mean:o,standardDeviation:s},update:e=>a.write(e.blockIds===0?t.globalBlockIds:t.spatialBlockIds)}},rebuildOn:[`repeatCount`],interaction:{kind:`probe`,hint:`inspect a feature`,rest:[$[0]+($[2]-$[0])/(2*Q.length),.5],resolve(e,{inputs:t,outputs:n,world:r,peek:i}){let a=j(t.probe,e.x,0,t.selected);t.selected=a;let o=i(n.mean)?.[a],s=i(n.standardDeviation)?.[a],c=t.centers[a],l=($[2]-$[0])*r.width*.42/Q.length,u=r.height*$[1];return{spotlight:{at:[c,r.height*.51],radius:Math.min(r.width*.16,r.height*.32)},glyphs:[{shape:`line`,from:[c-l,u],to:[c+l,u]}],readout:o===void 0||s===void 0?Q[a]:`${Q[a]} · ΔMSE ${o.toFixed(1)} ± ${s.toFixed(1)} SD`}}},draw:({outputs:e,world:t})=>{let{grid:n,...r}=P({rectangle:F(t,$),x:{categories:Q},y:{range:de,ticks:[0,250,500,750],title:`Mean ΔMSE`}});return[{layer:`text`,...n},{layer:`chart`,kind:`bars`,values:e.mean,range:de,rectangle:$},{layer:`text`,...r}]}});export{fe as default};