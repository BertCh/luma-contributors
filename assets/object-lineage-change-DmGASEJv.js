import{l as e,t}from"./feature-conflation-types-zt-FtY8P.js";import{r as n}from"./analysis-validation-error-CvcPbFHS.js";import{a as r,i,n as a,r as o,t as s}from"./gpu-object-lineage-B_Rn2Z3L.js";import{rt as c}from"./dist-DkmyNt-b.js";import{t as l}from"./validate-writable-import-handles-G4nkyxoD.js";import{d as u,n as d,r as f}from"./construction-snapshot-DoJVhTks.js";import{i as p}from"./graph-chunk-dispatch-DLy3DHz3.js";import{D as m,N as h,O as g,P as _,_ as v,j as y,v as b,w as x}from"./gpu-contributor-utils-OuVhDNj4.js";import{n as S,t as C}from"./gpu-bayesian-change-accumulation-BvoEAbn7.js";import{t as w}from"./spatial-join-binding-preflight-8KO5o4BF.js";import{t as T}from"./gpu-gather-B0Pk5qPs.js";import{t as E}from"./gpu-uint32-gather-BYA6opaB.js";import{s as D,t as O,x as k}from"./wgsl-kernel-nodes-fscJqtt3.js";import{t as A}from"./binary-search-wgsl-KqEjkes6.js";import{n as j}from"./define-run-CmSjKmXo.js";import{M,N,V as P}from"./pointer-overlay-BrluZLp7.js";import{l_ as F}from"./entry-preview-BpX85BBF.js";var I=`GPUObjectLineageChange`,L=Object.freeze({invalid:0,beforeBirth:1,occluded:2,missed:3,observed:4}),R=[`invalidCount`,`complete`,`approximation`,`inputIncomplete`],z=1+R.length,B=8388608,V=`
const NO_ROW: u32 = ${r}u;
// At most 262,144 observations × 64 ordinal epochs, distinct from the missing key.
const EPOCH_STRIDE: u32 = 64u;
`,ee=`
  let objectId = historyObjectIds[historyObjectIdsOffset + index];
  let epoch = historyEpochs[historyEpochsOffset + index];
  historyKeys[historyKeysOffset + index] = select(
    objectId * EPOCH_STRIDE + epoch, NO_ROW, objectId == NO_ROW);`,H=`
const INVALID: u32 = ${L.invalid}u;
const BEFORE_BIRTH: u32 = ${L.beforeBirth}u;
const OCCLUDED: u32 = ${L.occluded}u;
const MISSED: u32 = ${L.missed}u;
const OBSERVED: u32 = ${L.observed}u;
`,U=`
const ONE_PROBABILITY_WORD: u32 = 0x3f800000u;

// Unsigned words preserve nonnegative float32 order, including subnormals. Canonicalize -0.
fn getProbabilityWord(word: u32) -> u32 {
  return select(word, 0u, word == 0x80000000u);
}

fn getChangeEpochThresholds() -> vec2u {
  return vec2u(getProbabilityWord(parameters[parametersOffset]),
    getProbabilityWord(parameters[parametersOffset + 1u]));
}

fn areChangeEpochThresholdsValid(thresholds: vec2u) -> bool {
  return thresholds.y < thresholds.x && thresholds.x <= ONE_PROBABILITY_WORD;
}
`,te=`
${H}
${U}
const NO_EPOCH: u32 = ${r}u;
`;function ne(e,t,n){return`
  let thresholds = getChangeEpochThresholds();
  var firstOnset = NO_EPOCH;
  var firstReversal = NO_EPOCH;
  if (areChangeEpochThresholdsValid(thresholds)) {
    let seriesStart = index * ${e}u;
    for (var epoch = 0u; epoch < ${e}u; epoch += 1u) {
      let slot = seriesStart + epoch;
      let state = observationStates[observationStatesOffset + slot];
      if ((state != OBSERVED && state != MISSED) || validity[validityOffset + slot] == 0u) {
        continue;
      }
      let change = getProbabilityWord(posterior[posteriorOffset + 4u * slot + 3u]);
      if (firstOnset == NO_EPOCH) {
        if (change >= thresholds.x) {
          firstOnset = epoch;
          ${n?``:`break;`}
        }
      } else if (change <= thresholds.y) {
        firstReversal = epoch;
        break;
      }
    }
  }
  ${t?`onsetEpoch[onsetEpochOffset + index] = firstOnset;`:``}
  ${n?`reversalEpoch[reversalEpochOffset + index] = firstReversal;`:``}
`}var W=`
${V}
${H}

fn writeSlot(slot: u32, state: u32, observationRow: u32) {
  observationStates[observationStatesOffset + slot] = state;
  observationRows[observationRowsOffset + slot] = observationRow;
}
`;function re(e,t){return`
  let objectId = objectIds[objectIdsOffset + index / ${e}u];
  if (objectId >= ${t}u) {
    writeSlot(index, INVALID, NO_ROW);
    return;
  }
  let key = objectId * EPOCH_STRIDE + index % ${e}u;
  let position = lowerBoundHistoryKeys(0u, ${t}u, key);
  let surveyed = coverageMask[coverageMaskOffset + index] != 0u;
  if (position < ${t}u) {
    let nextKey = historyKeys[historyKeysOffset + position];
    if (nextKey == key) {
      if (surveyed) {
        writeSlot(index, OBSERVED, historyRows[historyRowsOffset + position]);
      } else {
        writeSlot(index, OCCLUDED, NO_ROW);
      }
      return;
    }
  }
  if (position > 0u && historyKeys[historyKeysOffset + position - 1u] / EPOCH_STRIDE == objectId) {
    writeSlot(index, select(OCCLUDED, MISSED, surveyed), NO_ROW);
    return;
  }
  if (position < ${t}u &&
      historyKeys[historyKeysOffset + position] / EPOCH_STRIDE == objectId) {
    writeSlot(index, BEFORE_BIRTH, NO_ROW);
    return;
  }
  writeSlot(index, INVALID, NO_ROW);`}var ie=W+A(`historyKeys`),ae=`
const INVALID_LIKELIHOODS: vec3u = vec3u(0x7fc00000u);
const NEUTRAL_LIKELIHOODS: vec3u = vec3u(0x3f800000u);

fn writeLikelihoods(slot: u32, words: vec3u) {
  let destination = likelihoodsOffset + 3u * slot;
  likelihoods[destination] = words.x;
  likelihoods[destination + 1u] = words.y;
  likelihoods[destination + 2u] = words.z;
}
`,oe=`
${V}
${H}
${ae}

fn isZeroFactor(word: u32) -> bool {
  return (word & 0x7fffffffu) == 0u;
}

fn isProbability(word: u32) -> bool {
  return isZeroFactor(word) || word <= 0x3f800000u;
}

fn areProbabilities(words: vec3u) -> bool {
  return isProbability(words.x) && isProbability(words.y) && isProbability(words.z);
}

fn isSupportedProduct(first: u32, second: u32, product: u32) -> bool {
  // A zero input represents impossible evidence. Two positive inputs must not acquire
  // that meaning through floating-point underflow or flushing a subnormal product.
  return isZeroFactor(first) || isZeroFactor(second) ||
    (product >= ${B}u && product <= 0x3f800000u);
}
`;function se(e,t){return`
  let state = observationStates[observationStatesOffset + index];
  if (state == BEFORE_BIRTH || state == OCCLUDED) {
    writeLikelihoods(index, NEUTRAL_LIKELIHOODS);
    return;
  }
  if (state == MISSED) {
    let address = missedLikelihoodsOffset + 3u * (index / ${e}u);
    writeLikelihoods(index, vec3u(missedLikelihoods[address], missedLikelihoods[address + 1u],
      missedLikelihoods[address + 2u]));
    return;
  }
  let observationRow = observationRows[observationRowsOffset + index];
  if (state != OBSERVED || observationRow >= ${t}u) {
    writeLikelihoods(index, INVALID_LIKELIHOODS);
    return;
  }
  let appearanceAddress = appearanceEvidenceOffset + 3u * index;
  let appearance = vec3u(appearanceEvidence[appearanceAddress],
    appearanceEvidence[appearanceAddress + 1u], appearanceEvidence[appearanceAddress + 2u]);
  if (semanticLabels[semanticLabelsOffset + index] == NO_ROW) {
    // The Bayesian contributor validates the original float32 words, including subnormals.
    writeLikelihoods(index, appearance);
    return;
  }
  let semanticAddress = semanticLikelihoodsOffset + 3u * observationRow;
  let semantics = vec3u(semanticLikelihoods[semanticAddress], semanticLikelihoods[semanticAddress + 1u],
    semanticLikelihoods[semanticAddress + 2u]);
  if (!areProbabilities(appearance) || !areProbabilities(semantics)) {
    writeLikelihoods(index, INVALID_LIKELIHOODS);
    return;
  }
  let product = bitcast<vec3u>(bitcast<vec3f>(appearance) * bitcast<vec3f>(semantics));
  let supported = isSupportedProduct(appearance.x, semantics.x, product.x) &&
    isSupportedProduct(appearance.y, semantics.y, product.y) &&
    isSupportedProduct(appearance.z, semantics.z, product.z);
  writeLikelihoods(index, select(INVALID_LIKELIHOODS, product, supported));`}function ce(e,t,n){let{lineage:a,output:s,epochCount:c,mask:l,parameters:d}=n,{history:f}=a,{status:p,onsetEpoch:m,reversalEpoch:h}=s,g=l.length,_=f.objectIds.length,v=[],y=(n,r)=>{v.push(D(e,{id:`${t}-${n}`,operation:I,variant:n,...r}))},b=d?[o(`parameters`,d)]:[],x=d?U:void 0,S=d?` && areChangeEpochThresholdsValid(getChangeEpochThresholds())`:``,w=[o(`lineageComplete`,a.status.complete),i(`complete`,p.complete),i(`inputIncomplete`,p.inputIncomplete),...b];if(g===0)return y(`empty-status`,{bindings:[...w,i(`invalidCount`,p.invalidCount),i(`approximation`,p.approximation)],invocationCount:1,declarations:x,body:`
  let certified = lineageComplete[lineageCompleteOffset] == 1u;
  complete[completeOffset] = u32(certified${S});
  inputIncomplete[inputIncompleteOffset] = u32(!certified);
  invalidCount[invalidCountOffset] = 0u;
  approximation[approximationOffset] = 0u;`}),v;let A=[i(`observationRows`,s.observationRows),i(`observationStates`,s.observationStates)],j=`${t}-internal-`,M=(t,n,r)=>k(j+t,t=>u(e,t,n,r));if(_>0){let e=M(`history-keys`,`uint32`,_);y(`pack-keys`,{bindings:[o(`historyObjectIds`,f.objectIds),o(`historyEpochs`,f.epochs),i(`historyKeys`,e)],invocationCount:_,declarations:V,body:ee}),y(`lookup-history`,{bindings:[o(`objectIds`,n.objectIds),o(`coverageMask`,l),o(`historyKeys`,e),o(`historyRows`,f.observationRows),...A],invocationCount:g,declarations:ie,body:re(c,_)})}else y(`lookup-empty-history`,{bindings:A,invocationCount:g,declarations:W,body:`writeSlot(index, INVALID, NO_ROW);`});_>0?v.push(...new E({id:`${t}-gather-semantics`,source:n.semanticLabels,indices:s.observationRows,output:s.semanticLabels,invalidValue:r}).getCommandNodes(e),...new T({id:`${t}-gather-appearance`,source:n.appearanceEvidence,indices:s.observationRows,output:s.appearanceEvidence}).getCommandNodes(e)):v.push(O(e,{id:`${t}-gather-semantics`,operation:I,view:s.semanticLabels,type:`u32`,value:`${r}u`}),O(e,{id:`${t}-gather-appearance`,operation:I,view:s.appearanceEvidence,type:`f32`,value:`0.0`}));let N=M(`likelihoods`,`float32x3`,g),P=i(`likelihoods`,N);_>0?y(`combine-likelihoods`,{bindings:[o(`observationRows`,s.observationRows),o(`observationStates`,s.observationStates),o(`semanticLabels`,s.semanticLabels),o(`appearanceEvidence`,s.appearanceEvidence),o(`semanticLikelihoods`,n.semanticLikelihoods),o(`missedLikelihoods`,n.missedLikelihoods),P],invocationCount:g,declarations:oe,body:se(c,_)}):y(`empty-history-likelihoods`,{bindings:[P],invocationCount:g,declarations:ae,body:`writeLikelihoods(index, INVALID_LIKELIHOODS);`});let F=M(`bayesian-complete`,`uint32`,1),L=j+`bayesian`,R=new C({id:L,epochCount:c,priors:n.priors,likelihoods:N,output:{posterior:s.posterior,validity:s.validity,status:{complete:F,approximation:p.approximation,invalidCount:p.invalidCount}}});return v.push(...R.getCommandNodes(e)),d&&y(`change-epochs`,{bindings:[...b,o(`observationStates`,s.observationStates),o(`validity`,s.validity),o(`posterior`,s.posterior),...m?[i(`onsetEpoch`,m)]:[],...h?[i(`reversalEpoch`,h)]:[]],invocationCount:n.objectIds.length,declarations:te,body:ne(c,m!==void 0,h!==void 0)}),y(`publish-status`,{bindings:[...w,o(`bayesianComplete`,F)],invocationCount:1,declarations:x,body:`
  let certified = lineageComplete[lineageCompleteOffset] == 1u;
  complete[completeOffset] =
    u32(certified && bayesianComplete[bayesianCompleteOffset] == 1u${S});
  inputIncomplete[inputIncompleteOffset] = u32(!certified);`}),v}function G(e,t,r){n(e,typeof r==`object`&&!!r&&!Array.isArray(r),`${t} must be a record`)}var le=class{id;estimatedCommandNodeCount;props;views;activeViews;constructor(e){G(I,`props`,e);let t=d(e,[`id`,`epochCount`,`lineage`,`objectIds`,`priors`,`semanticLabels`,`semanticLikelihoods`,`appearanceEvidence`,`missedLikelihoods`,`mask`,`parameters`,`output`]),r=t.id??`GPUObjectLineageChange`,i={id:r,contributor:I};v(r,`epochCount`,t.epochCount,1,64),G(r,`lineage`,t.lineage);let o=d(t.lineage,[`history`,`status`]);G(r,`lineage.history`,o.history),G(r,`lineage.status`,o.status);let s=d(o.history,[`objectIds`,`observationRows`,`epochs`]),u=d(o.status,[`complete`]),m=Object.freeze({history:s,status:u});G(r,`output`,t.output);let C=d(t.output,[`observationRows`,`semanticLabels`,`appearanceEvidence`,`observationStates`,`posterior`,`validity`,`onsetEpoch`,`reversalEpoch`,`status`]);G(r,`output.status`,C.status);let w=f(i,C.status,R),T=Object.freeze({...C,status:w}),E=(e,t,a,o)=>{y(t,[a],i,e),o!==void 0&&h(r,e,t,o),n(r,(t.buffer.usage&c.STORAGE)!==0,`${e} buffer usage must include Buffer.STORAGE`)};E(`lineage.history.objectIds`,s.objectIds,`uint32`);let D=s.objectIds.length;g(r,`lineage.history.objectIds.length`,D,a),E(`lineage.history.observationRows`,s.observationRows,`uint32`,D),E(`lineage.history.epochs`,s.epochs,`uint32`,D),E(`lineage.status.complete`,u.complete,`uint32`,1),E(`objectIds`,t.objectIds,`uint32`);let O=t.objectIds.length,k=O*t.epochCount;g(r,`objectIds.length × epochCount`,k,S),E(`priors`,t.priors,`float32x3`,O),E(`missedLikelihoods`,t.missedLikelihoods,`float32x3`,O),E(`mask`,t.mask,`uint32`,k),E(`semanticLabels`,t.semanticLabels,`uint32`,D),E(`semanticLikelihoods`,t.semanticLikelihoods,`float32x3`,D),E(`appearanceEvidence`,t.appearanceEvidence,`float32x3`,D),E(`output.observationRows`,T.observationRows,`uint32`,k),E(`output.semanticLabels`,T.semanticLabels,`uint32`,k),E(`output.appearanceEvidence`,T.appearanceEvidence,`float32x3`,k),E(`output.observationStates`,T.observationStates,`uint32`,k),E(`output.posterior`,T.posterior,`float32x4`,k),E(`output.validity`,T.validity,`uint32`,k);let A={"output.onsetEpoch":T.onsetEpoch,"output.reversalEpoch":T.reversalEpoch},j=T.onsetEpoch!==void 0||T.reversalEpoch!==void 0;n(r,t.parameters!==void 0===j,`parameters must be supplied exactly when output.onsetEpoch or output.reversalEpoch is requested`),t.parameters!==void 0&&E(`parameters`,t.parameters,`float32`,2);for(let[e,t]of Object.entries(A))t!==void 0&&E(e,t,`uint32`,O);for(let e of R)E(`output.status.${e}`,w[e],`uint32`,1);let M={"lineage.status.complete":u.complete,parameters:t.parameters},N={...M,priors:t.priors},P={...N,"lineage.history.objectIds":s.objectIds,"lineage.history.observationRows":s.observationRows,"lineage.history.epochs":s.epochs,objectIds:t.objectIds,missedLikelihoods:t.missedLikelihoods,mask:t.mask,semanticLabels:t.semanticLabels,semanticLikelihoods:t.semanticLikelihoods,appearanceEvidence:t.appearanceEvidence},F={"output.semanticLabels":T.semanticLabels,"output.appearanceEvidence":T.appearanceEvidence},L={"output.status.invalidCount":w.invalidCount,"output.status.approximation":w.approximation,"output.status.complete":w.complete,"output.status.inputIncomplete":w.inputIncomplete},z={...F,"output.observationRows":T.observationRows,"output.observationStates":T.observationStates,"output.posterior":T.posterior,"output.validity":T.validity,...A,...L},B=k===0?L:z,V=k===0?M:D===0?N:P;if(x(r,B,V),p(r,z,{separateDispatches:!0}),k===0)p(r,L,{strictAlignedBindings:!0});else{D>0&&x(r,F,{"output.observationRows":T.observationRows}),j&&(_(r,A,{"output.observationStates":T.observationStates,"output.posterior":T.posterior,"output.validity":T.validity}),p(r,A,{strictAlignedBindings:!0}));let e=[{"output.observationRows":T.observationRows,"output.observationStates":T.observationStates},{"output.posterior":T.posterior,"output.validity":T.validity},{"output.status.invalidCount":w.invalidCount,"output.status.approximation":w.approximation},{"output.status.complete":w.complete,"output.status.inputIncomplete":w.inputIncomplete}];for(let t of e)p(r,t,{strictAlignedBindings:!0})}l(r,B,V),this.id=r,this.props=Object.freeze({...t,lineage:m,output:T}),this.views=Object.freeze({...P,...z}),this.activeViews=Object.freeze({...V,...B}),this.estimatedCommandNodeCount=k===0?1:33+Number(j),b(r,this.estimatedCommandNodeCount)}getCommandNodes(e){let{id:t,props:n,views:r}=this,i=n.mask.length;m(t,e,Object.values(r)),g(t,`storage bindings per pass`,i===0?z+Number(n.parameters!==void 0):8,e.device.limits.maxStorageBuffersPerShaderStage,`device.limits.maxStorageBuffersPerShaderStage`),i>0&&g(t,`gather and scan workgroup size`,256,Math.min(e.device.limits.maxComputeWorkgroupSizeX,e.device.limits.maxComputeInvocationsPerWorkgroup),`device compute workgroup limits`);let a=n.lineage.history.objectIds.length,o={};return i>0&&(a>0&&(o[`history key scratch`]=a*Uint32Array.BYTES_PER_ELEMENT),o[`Bayesian likelihood scratch`]=i*3*Float32Array.BYTES_PER_ELEMENT),w(e,t,this.activeViews,o),ce(e,t,n)}},K=[[8],[4,4],[8],[8],[],[8]],ue=[[12],[8,8],[12],[12],[],[12]],de=[[[0,0],[0,1]],[[0,0],[1,0]],[[0,0]],[],[]],q=K.length,J=K.flat().length,Y=[0,2,5],X=Y.length*q,Z=t,Q=r,fe=[`unknown ID`,`before birth`,`occluded`,`surveyed miss`,`observed`],pe=[.87,.22,.75],$=[8,8,12,8,12,8];function me(t,n){let r=K[n].length,i=K[n+1].length,a=de[n],o=a.length>0,s=(e,r)=>(r.length?t.upload(`transition-${n}-${e}`,`uint32`,Uint32Array.from(r)):t.allocate(`transition-${n}-${e}`,`uint32`,0)).view,c=(e,t,r)=>({matchRows:s(`${e}-match`,Array(t).fill(n===2?0:Q)),componentRows:s(`${e}-component`,Array(t).fill(o?0:Q)),changeClasses:s(`${e}-class`,Array(t).fill(r)),validity:s(`${e}-validity`,Array(t).fill(1))}),l=o?t.upload(`transition-${n}-scores`,`float32x3`,Float32Array.from(a.flatMap(()=>[n===2?1:.5,1,.9]))):t.allocate(`transition-${n}-scores`,`float32x3`,0),u=[Z.split,Z.merged,Z.unchanged].at(n);return{parameters:t.upload(`transition-${n}-parameters`,`float32`,e({minimumGroupIoU:.25})).view,conflation:{leftRows:s(`left-rows`,a.map(([e])=>e)),rightRows:s(`right-rows`,a.map(([,e])=>e)),scores:l.view,left:c(`left`,r,u??Z.removed),right:c(`right`,i,u??Z.added),status:{count:s(`count`,[a.length]),requiredCount:s(`required-count`,[a.length]),overflow:s(`overflow`,[0]),complete:s(`complete`,[1]),approximation:s(`approximation`,[0])}}}}function he(e){let t=(t,n=1)=>e.allocate(`lineage-${t}`,`uint32`,n).view,n=(t,n)=>(n.length?e.upload(t,`float32`,Float32Array.from(n)):e.allocate(t,`float32`,0)).view,r={objectIds:t(`ids`,J),history:{objectIds:t(`history-ids`,J),observationRows:t(`history-rows`,J),epochs:t(`history-epochs`,J),geometryMetrics:e.allocate(`lineage-metrics`,`float32x2`,J).view,validity:t(`history-validity`,J)},events:{epochs:t(`event-epochs`,16),eventTypes:t(`event-types`,16),sourceObservationRows:t(`event-sources`,16),destinationObservationRows:t(`event-destinations`,16),confidence:e.allocate(`lineage-event-confidence`,`float32`,16).view},status:{count:t(`event-count`),requiredCount:t(`event-required-count`),overflow:t(`event-overflow`),invalidCount:t(`invalid-count`),complete:t(`complete`),inputIncomplete:t(`input-incomplete`),approximation:t(`approximation`)}};return e.graph.add(new s({epochs:K.map((e,t)=>({areas:n(`epoch-${t}-areas`,e),lengths:n(`epoch-${t}-perimeters`,ue[t])})),transitions:de.map((t,n)=>me(e,n)),output:r})),r}var ge=j({parameters:F,caption:`Object IDs run down the grid and surveys run across. Color shows the probability of change after each survey.`,createInputs({world:e}){let t=new Float32Array(X*2);for(let n=0;n<X;n++)t.set(P(q,Y.length,[0,0,e.width,e.height],n%q,Math.floor(n/q)),n*2);return{cellIndex:N(t),hoveredRow:-1}},build(e){let t=he(e),n=(t,n=1)=>e.allocate(t,`uint32`,n),r=e.allocate(`priors`,`float32x3`,Y.length),i=n(`mask`,X),a=e.allocate(`posterior`,`float32x4`,X),o=n(`observation-states`,X),s=n(`labels`,X),c=new Uint32Array(X).fill(1),l=c.slice();l[2]=0;let u=new Float32Array(Y.length*3),d=Float32Array.from($.flatMap(e=>{let t=e===12?[.25,.8,.97]:[.95,.8,.3];return pe.map((e,n)=>e*t[n])})),f=Float32Array.from($.flatMap(e=>e===12?[.3,1,.95]:[.95,1,.6])),p=Float32Array.from(Y.flatMap(()=>pe.map(e=>1-e)));return e.graph.add(new le({epochCount:q,lineage:t,objectIds:e.upload(`selected-ids`,`uint32`,Uint32Array.from(Y)).view,priors:r.view,missedLikelihoods:e.upload(`missed-likelihoods`,`float32x3`,p).view,mask:i.view,semanticLabels:e.upload(`source-labels`,`uint32`,Uint32Array.from($)).view,semanticLikelihoods:e.upload(`semantic-likelihoods`,`float32x3`,f).view,appearanceEvidence:e.upload(`source-appearance`,`float32x3`,d).view,output:{observationRows:n(`observation-rows`,X).view,observationStates:o.view,semanticLabels:s.view,appearanceEvidence:e.allocate(`appearance`,`float32x3`,X).view,posterior:a.view,validity:n(`validity`,X).view,status:{invalidCount:n(`invalid-count`).view,complete:n(`complete`).view,inputIncomplete:n(`input-incomplete`).view,approximation:n(`approximation`).view}}})),{outputs:{posterior:a,states:o,labels:s},update(e){let t=e.priors;for(let e=0;e<Y.length;e++)u.set([1-t,.6*t,.4*t],e*3);r.write(u),i.write(e.mask===1?l:c)}}},async afterRun({outputs:e,read:t,upload:n}){let r=await t(e.posterior),i=new Float32Array(r.buffer,r.byteOffset,r.byteLength/4);return n(`change-probability`,`float32`,Float32Array.from({length:X},(e,t)=>i[t*4+3]))},interaction:{kind:`probe`,hint:`inspect a survey`,rest:[2.5/q,.5/Y.length],resolve(e,{inputs:t,outputs:n,world:r,peek:i}){let a=M(t.cellIndex,e.x,e.y,t.hoveredRow);t.hoveredRow=a;let o=a%q,s=Math.floor(a/q),c=i(n.posterior)?.[a*4+3],l=i(n.states)?.[a],u=i(n.labels)?.[a];return{glyphs:[{shape:`box`,minimum:[o*r.width/q,1-(s+1)/Y.length],maximum:[(o+1)*r.width/q,1-s/Y.length],dashed:l===L.occluded}],spotlight:null,readout:(c===void 0||!Number.isFinite(c)?``:`${Math.round(c*100)}% change · `)+`ID ${Y[s]} · survey ${o+1}`+(l===void 0?``:` · ${fe[l]}`)+(u===void 0||u===Q?``:` · label ${u}`)}}},draw:({extra:e})=>[{layer:`raster`,values:e,columns:q,rows:Y.length,range:[0,1]}]});export{ge as default};