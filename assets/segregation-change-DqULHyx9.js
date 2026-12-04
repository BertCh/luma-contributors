import{n as e,r as t,t as n}from"./gpu-segregation-BlU4YmsC.js";import{t as r}from"./validate-writable-import-handles-G4nkyxoD.js";import{n as i,r as a}from"./analysis-validation-error-CvcPbFHS.js";import{d as o,n as s,r as c}from"./construction-snapshot-DoJVhTks.js";import{i as l,s as u}from"./graph-chunk-dispatch-DLy3DHz3.js";import{D as d,N as f,O as p,P as m,_ as h,j as g,v as _,w as v}from"./gpu-contributor-utils-OuVhDNj4.js";import{t as y}from"./spatial-statistics-bindings-Du05cp3H.js";import{c as b}from"./spatial-weights-PUAK1p6Y.js";import{o as ee}from"./weights-construction-snapshot-BSTQgOz3.js";import{t as x}from"./gpu-reduction-3lRYdrui.js";import{t as S}from"./permutation-random-DeOcgHca.js";import{t as C}from"./permutation-shuffle-zu7WXW69.js";import{n as w,t as T}from"./philox-random-CF1QEW4n.js";import{p as te,r as E}from"./wgsl-common-BKrfDSni.js";import{d as D,s as O,t as k}from"./wgsl-kernel-nodes-fscJqtt3.js";import{t as A}from"./counter-random-stream-kernels-8i3rYjhA.js";import{n as j}from"./define-run-CmSjKmXo.js";import{a as M}from"./pointer-overlay-BrluZLp7.js";import{n as N,o as P}from"./text-fVlFSh6m.js";import{t as F}from"./convert-CetlEYhY.js";import{Km as I}from"./entry-preview-BpX85BBF.js";var ne=1024,L=1024,R=1397049088;function z(e,t){return 1+2*(1+e+t)}var B=`GPUSegregationChange`,V=`
${A}
fn getPersonAllocationWord(seedWord: u32, endpoint: u32, slot: u32, replicate: u32, attempt: u32) -> u32 {
  return counterRandomUint32(CounterRandomKey(
    seedWord, ${R}u + endpoint, slot, replicate, attempt
  ));
}
`,H=`
override UNIT_COUNT: u32;
override GROUP_COUNT: u32;
const UNUSABLE: u32 = 0xffffffffu;

fn getMarginStart(endpoint: u32) -> u32 {
  return marginsOffset + 1u + endpoint * (1u + UNIT_COUNT + GROUP_COUNT);
}
`;function U(e,t,n,r,i,a=V){let{id:s,props:c,unitCount:l}=t,{groupCount:u,populations:d}=c,f=o(e,`${s}-person-allocation-margins`,`uint32`,z(l,u));return{prepare:O(e,{id:`${s}-person-allocation-prepare`,operation:B,variant:`person-allocation-prepare`,bindings:[{name:`baseline`,view:d[0],type:`u32`,access:`read`},{name:`finalPopulation`,view:d[3],type:`u32`,access:`read`},D(`seed`,n),D(`margins`,f,`read_write`),D(`usedSeed`,i.seed,`read_write`),D(`drawCount`,i.drawCount,`read_write`),D(`marginIssues`,i.marginIssues,`read_write`)],invocationCount:2,workgroupSize:2,constants:{UNIT_COUNT:l,GROUP_COUNT:u,REPLICATES:r},declarations:`${H}
override REPLICATES: u32;

fn getObservedCountBits(endpoint: u32, tableIndex: u32) -> u32 {
  if (endpoint == 0u) {
    return baseline[baselineOffset + tableIndex];
  }
  return finalPopulation[finalPopulationOffset + tableIndex];
}
`,body:`
  if (index == 0u) {
    let seedWord = seed[seedOffset];
    margins[marginsOffset] = seedWord;
    usedSeed[usedSeedOffset] = seedWord;
    drawCount[drawCountOffset] = REPLICATES;
  }
  let marginStart = getMarginStart(index);
  var issues = 0u;
  // Each term is at most 1024. Even 1024 units with 16 terms each sum safely in u32.
  var populationCount = 0u;
  var groupSizes: array<u32, 16>;
  for (var unit = 0u; unit < UNIT_COUNT; unit++) {
    var unitSize = 0u;
    for (var group = 0u; group < GROUP_COUNT; group++) {
      let observedBits = getObservedCountBits(index, unit * GROUP_COUNT + group);
      let magnitude = observedBits & 0x7fffffffu;
      if (magnitude == 0u) { continue; } // Both signed zeros contribute no people.
      if (magnitude < 0x00800000u || magnitude >= 0x7f800000u || observedBits != magnitude) {
        issues |= 1u;
        continue;
      }
      let observedCount = bitcast<f32>(observedBits);
      if (observedCount != floor(observedCount)) {
        issues |= 1u;
        continue;
      }
      if (observedCount > ${L}.0) {
        issues |= 2u;
        continue;
      }
      let personCount = u32(observedCount);
      unitSize += personCount;
      groupSizes[group] += personCount;
    }
    margins[marginStart + 1u + unit] = unitSize;
    populationCount += unitSize;
  }
  for (var group = 0u; group < GROUP_COUNT; group++) {
    margins[marginStart + 1u + UNIT_COUNT + group] = groupSizes[group];
  }
  if (populationCount > ${L}u) {
    issues |= 2u;
  }
  margins[marginStart] = select(populationCount, UNUSABLE, issues != 0u);
  marginIssues[marginIssuesOffset + index] = issues;
`}),createDraw:(t,n,r)=>O(e,{id:`${s}-draw-${t}-person-allocation`,operation:B,variant:`person-allocation`,bindings:[D(`margins`,f),D(`firstPopulation`,n,`read_write`),D(`lastPopulation`,r,`read_write`),D(`allocationValidity`,i.validity,`read_write`)],invocationCount:2,workgroupSize:2,constants:{UNIT_COUNT:l,GROUP_COUNT:u,REPLICATE:t},declarations:`${a}
${E}
${H}
override REPLICATE: u32;

fn getUniformTicket(seedWord: u32, endpoint: u32, slot: u32, remaining: u32) -> u32 {
  if (remaining == 1u) { return 0u; }
  // Drop the short prefix so each residue has exactly floor(2^32 / remaining) preimages.
  let rejectBelow = (0u - remaining) % remaining;
  for (var attempt = 0u; attempt < 4u; attempt++) {
    let word = getPersonAllocationWord(seedWord, endpoint, slot, REPLICATE, attempt);
    if (word >= rejectBelow) { return word % remaining; }
  }
  return UNUSABLE;
}

fn writePopulationCount(endpoint: u32, tableIndex: u32, value: f32) {
  if (endpoint == 0u) {
    firstPopulation[firstPopulationOffset + tableIndex] = value;
  } else {
    lastPopulation[lastPopulationOffset + tableIndex] = value;
  }
}
`,body:`
  let seedWord = margins[marginsOffset];
  let marginStart = getMarginStart(index);
  let populationCount = margins[marginStart];
  var usable = populationCount != UNUSABLE;
  var remainingGroups: array<u32, 16>;
  for (var group = 0u; group < GROUP_COUNT; group++) {
    remainingGroups[group] = margins[marginStart + 1u + UNIT_COUNT + group];
  }
  var slot = 0u;
  for (var unit = 0u; unit < UNIT_COUNT; unit++) {
    var groupCounts: array<u32, 16>;
    if (usable) {
      let unitSize = margins[marginStart + 1u + unit];
      for (var person = 0u; person < unitSize; person++) {
        var ticket = getUniformTicket(seedWord, index, slot, populationCount - slot);
        if (ticket == UNUSABLE) {
          usable = false;
          break;
        }
        // The group intervals partition [0, populationCount - slot). Remove the chosen person.
        for (var group = 0u; group < GROUP_COUNT; group++) {
          let groupSize = remainingGroups[group];
          if (ticket < groupSize) {
            remainingGroups[group] -= 1u;
            groupCounts[group] += 1u;
            break;
          }
          ticket -= groupSize;
        }
        slot += 1u;
      }
    }
    for (var group = 0u; group < GROUP_COUNT; group++) {
      writePopulationCount(index, unit * GROUP_COUNT + group, f32(groupCounts[group]));
    }
  }
  // GPUSegregation's existing invalid-unit diagnostic withholds the entire failed endpoint.
  if (!usable) { writePopulationCount(index, 0u, getNaN()); }
  allocationValidity[allocationValidityOffset + 2u * REPLICATE + index] = u32(usable);
`})}}var W=`GPUSegregationChange`,G=E+te,K=`
fn getFiniteDifference(firstValue: f32, lastValue: f32) -> f32 {
  if (!isFiniteValue(firstValue) || !isFiniteValue(lastValue)) {
    return getNaN();
  }
  return lastValue - firstValue;
}`,q=`
fn getObservedChange(valueIndex: u32) -> f32 {
  return getFiniteDifference(
    indices[indicesOffset + valueIndex],
    indices[indicesOffset + 3u * INVOCATION_COUNT + valueIndex]
  );
}`,re=128;function J(e,t){return D(e,t,`read_write`)}function Y(e,t,n){return`
fn ${e}(valueIndex: u32) -> bool {
  let rowStart = ${t}Offset + valueIndex - valueIndex % ${n}u;
  var hasPositiveShare = false;
  for (var member = 0u; member < ${n}u; member++) {
    let share = ${t}[rowStart + member];
    if (!isFiniteValue(share) || share < 0.0 || share > 1.0) {
      return false;
    }
    hasPositiveShare = hasPositiveShare || share > 0.0;
  }
  return hasPositiveShare;
}`}function ie(e,t,n,r,i,a,o){let{id:s,props:c,unitCount:l}=t,u=c.randomization?.model===`pooled-row-permutation`,d=u?S+C(T.permutationShuffle.id):o?E:w,f=u?`let pooledCount = 2u * UNIT_COUNT;
  loadSwapOrNotRounds(
    vec2<u32>(seed[seedOffset], 0u), REPLICATE, pooledCount,
    localInvocationIndex, ${re}u
  );
  workgroupBarrier();
  if (index >= INVOCATION_COUNT) { return; }
  let firstSource = getSwapOrNotPermutationIndex(index, pooledCount);
  let lastSource = getSwapOrNotPermutationIndex(index + UNIT_COUNT, pooledCount);`:`let swap = ${o?`swaps[swapsOffset + REPLICATE * UNIT_COUNT + index]`:`philox4x32(vec4<u32>(index, REPLICATE, 0u, 0u),
    vec2<u32>(seed[seedOffset], ${T.segregationPairedExchange.id}u)).x & 1u`};
  let firstSource = index + select(0u, UNIT_COUNT, swap == 1u);
  let lastSource = index + select(UNIT_COUNT, 0u, swap == 1u);`;return O(e,{id:`${s}-draw-${n}-exchange`,operation:W,variant:u?`pooled-row-permutation`:`paired-support-label-exchange`,bindings:[D(`baseline`,c.populations[0]),D(`finalPopulation`,c.populations[3]),...a?[D(`seed`,a)]:[],...o?[D(`swaps`,o)]:[],J(`firstPopulation`,r),J(`lastPopulation`,i)],invocationCount:l,...u?{guardIndex:!1,workgroupSize:re}:{},constants:{UNIT_COUNT:l,GROUP_COUNT:c.groupCount,REPLICATE:n},declarations:`${d}
override UNIT_COUNT: u32;
override GROUP_COUNT: u32;
override REPLICATE: u32;
fn getSourceCount(sourceRow: u32, member: u32) -> f32 {
  if (sourceRow < UNIT_COUNT) {
    return baseline[baselineOffset + sourceRow * GROUP_COUNT + member];
  }
  return finalPopulation[finalPopulationOffset + (sourceRow - UNIT_COUNT) * GROUP_COUNT + member];
}`,body:`${f}
  for (var member = 0u; member < GROUP_COUNT; member++) {
    let destination = index * GROUP_COUNT + member;
    ${o?`if (swap > 1u) {
      firstPopulation[firstPopulationOffset + destination] = getNaN();
      lastPopulation[lastPopulationOffset + destination] = getNaN();
      continue;
    }`:``}
    firstPopulation[firstPopulationOffset + destination] = getSourceCount(firstSource, member);
    lastPopulation[lastPopulationOffset + destination] = getSourceCount(lastSource, member);
  }`})}function ae(e,r,i,a){let{id:s,props:c,scope:l,valueCount:d}=r,{groupCount:f,scales:p,spatialForm:m,populations:h,output:g,randomization:_}=c,v=u(e,`${s}-parameters`,i),y=[...v.nodes],b=t(f),ee=p.length*b.stride,S=o(e,`${s}-checked-parameters`,`float32`,2),C=o(e,`${s}-parameter-issues`,`uint32`,1);y.push(O(e,{id:`${s}-validate-parameters`,operation:W,variant:`validate-parameters`,bindings:[D(`parameters`,v.parameters),J(`checkedParameters`,S),J(`parameterIssues`,C)],invocationCount:1,declarations:te,body:`let selfWeight = parameters[parametersOffset];
  let aversion = parameters[parametersOffset + 1u];
  let validSelfWeight = isFiniteValue(selfWeight) && selfWeight >= 0.0;
  let validAversion = isFiniteValue(aversion) && aversion > 0.0 && aversion < 1.0;
  checkedParameters[checkedParametersOffset] = select(1.0, selfWeight, validSelfWeight);
  checkedParameters[checkedParametersOffset + 1u] = select(0.5, aversion, validAversion);
  parameterIssues[parameterIssuesOffset] = u32(!validSelfWeight) | (u32(!validAversion) << 1u);`}));let w=p.reduce((e,t,n)=>t?e|1<<n:e,0),T=d/p.length,E=`
fn hasUsableParameters(valueIndex: u32) -> bool {
  let issues = parameterIssues[parameterIssuesOffset];
  let scale = valueIndex / ${T}u;
  let column = valueIndex % ${T}u;
  let weighted = ((${w}u >> scale) & 1u) != 0u;
  let usesSelfWeight = weighted${l===`global`&&m!==`smoothed-population`?` && column != ${b.diversity}u`:``};
  let usesAversion = ${l===`global`?`column >= ${b.atkinson}u && column < ${b.atkinson+f}u`:`false`};
  return (!usesSelfWeight || (issues & 1u) == 0u) &&
    (!usesAversion || (issues & 2u) == 0u);
}`,A=l===`localEnvironment`,j=t=>{let n=`${s}-${t}`,r=o(e,`${n}-indices`,`float32`,ee),i=o(e,`${n}-invalid-count`,`uint32`,1);if(l===`global`)return{values:r,invalidCount:i,output:{indices:r,invalidUnitCount:i}};let a=o(e,`${n}-local`,`float32`,d);return{values:a,invalidCount:i,output:{indices:r,invalidUnitCount:i,[l]:a}}},M=j(`first-evaluation`),N=(t,r,i)=>{let a=new n({id:`${s}-${t}`,groupCount:f,groupCounts:r,scales:p,spatialForm:m,parameters:S,output:i.output});y.push(...a.getCommandNodes(e))};for(let[t,n]of h.entries())N(`scenario-${t}`,n,M),y.push(O(e,{id:`${s}-scenario-${t}-publish`,operation:W,variant:`publish-scenario`,bindings:[D(`values`,M.values),D(`invalidCount`,M.invalidCount),D(`parameterIssues`,C),J(`indices`,g.indices),J(`validity`,g.validity)],invocationCount:d,constants:{SCENARIO:t},declarations:G+E+`
override SCENARIO: u32;`+(A?Y(`hasUsableShares`,`values`,f):``),body:`let value = values[valuesOffset + index];
  let valid = invalidCount[invalidCountOffset] == 0u && isFiniteValue(value) &&
    hasUsableParameters(index)${A?` && hasUsableShares(index)`:``};
  let destination = SCENARIO * INVOCATION_COUNT + index;
  indices[indicesOffset + destination] = select(getNaN(), value, valid);
  validity[validityOffset + destination] = u32(valid);`}));let P=o(e,`${s}-complete-rows`,`uint32`,d);y.push(O(e,{id:`${s}-shapley`,operation:W,variant:`shapley`,bindings:[D(`indices`,g.indices),J(`decomposition`,g.decomposition),J(`completeRows`,P)],invocationCount:d,declarations:G+K+q,body:`let baseline = indices[indicesOffset + index];
  let compositionOnly = indices[indicesOffset + INVOCATION_COUNT + index];
  let spatialOnly = indices[indicesOffset + 2u * INVOCATION_COUNT + index];
  let finalValue = indices[indicesOffset + 3u * INVOCATION_COUNT + index];
  let change = getObservedChange(index);
  let validChange = isFiniteValue(change);
  var composition = getNaN();
  var spatial = getNaN();
  var residual = getNaN();
  var valid = false;
  if (validChange && isFiniteValue(compositionOnly) && isFiniteValue(spatialOnly)) {
    composition = 0.5 * ((compositionOnly - baseline) + (finalValue - spatialOnly));
    spatial = 0.5 * ((spatialOnly - baseline) + (finalValue - compositionOnly));
    residual = change - composition - spatial;
    valid = isFiniteValue(composition) && isFiniteValue(spatial) && isFiniteValue(residual);
  }
  let destination = decompositionOffset + 4u * index;
  decomposition[destination] = select(getNaN(), change, validChange);
  decomposition[destination + 1u] = select(getNaN(), composition, valid);
  decomposition[destination + 2u] = select(getNaN(), spatial, valid);
  decomposition[destination + 3u] = select(getNaN(), residual, valid);
  completeRows[completeRowsOffset + index] = u32(valid);`}));let F=g.randomization;if(_&&F){let{replicates:t,swaps:n,seed:i}=_,c=i===void 0?void 0:u(e,`${s}-seed`,typeof i==`number`?Uint32Array.of(i):i);c&&y.push(...c.nodes);let l=o(e,`${s}-first-draw-population`,`float32`,h[0].length),p=o(e,`${s}-last-draw-population`,`float32`,h[0].length),m=_.model===`person-allocation`&&c&&F.personAllocation?U(e,r,c.parameters,t,F.personAllocation,a):void 0;m&&y.push(m.prepare);let v=j(`last-evaluation`),b=o(e,`${s}-draw-counts`,`uint32x2`,d);y.push(k(e,{id:`${s}-clear-draw-counts`,operation:W,view:b,type:`u32`,value:`0u`}));for(let i=0;i<t;i++)y.push(m?m.createDraw(i,l,p):ie(e,r,i,l,p,c?.parameters,n)),N(`draw-${i}-first`,l,M),N(`draw-${i}-last`,p,v),y.push(O(e,{id:`${s}-draw-${i}-collect`,operation:W,variant:`collect-draw`,bindings:[D(`firstValues`,M.values),D(`lastValues`,v.values),D(`firstInvalid`,M.invalidCount),D(`lastInvalid`,v.invalidCount),D(`parameterIssues`,C),D(`indices`,g.indices),J(`distribution`,F.distribution),J(`counts`,b)],invocationCount:d,constants:{REPLICATE:i},declarations:G+K+q+E+`
override REPLICATE: u32;`+(A?Y(`hasFirstShares`,`firstValues`,f)+Y(`hasLastShares`,`lastValues`,f):``),body:`var difference = getNaN();
  if (firstInvalid[firstInvalidOffset] == 0u && lastInvalid[lastInvalidOffset] == 0u &&
      hasUsableParameters(index)${A?` && hasFirstShares(index) && hasLastShares(index)`:``}) {
    difference = getFiniteDifference(firstValues[firstValuesOffset + index], lastValues[lastValuesOffset + index]);
  }
  let valid = isFiniteValue(difference);
  distribution[distributionOffset + REPLICATE * INVOCATION_COUNT + index] =
    select(getNaN(), difference, valid);
  let observed = getObservedChange(index);
  let extreme = valid && isFiniteValue(observed) && abs(difference) >= abs(observed);
  let destination = countsOffset + 2u * index;
  counts[destination] += u32(valid);
  counts[destination + 1u] += u32(extreme);`}));y.push(O(e,{id:`${s}-inference`,operation:W,variant:`publish-inference`,bindings:[D(`indices`,g.indices),D(`counts`,b),J(`pValue`,F.pValue),J(`validCount`,F.validCount),J(`extremeCount`,F.extremeCount),J(`completeRows`,P)],invocationCount:d,constants:{REPLICATES:t},declarations:G+K+q+`
override REPLICATES: u32;`,body:`let observed = getObservedChange(index);
  let valid = counts[countsOffset + 2u * index];
  let extreme = counts[countsOffset + 2u * index + 1u];
  let defined = isFiniteValue(observed) && valid == REPLICATES;
  pValue[pValueOffset + index] = select(getNaN(), f32(1u + extreme) / f32(1u + REPLICATES), defined);
  validCount[validCountOffset + index] = valid;
  extremeCount[extremeCountOffset + index] = extreme;
  completeRows[completeRowsOffset + index] &= u32(defined);`}))}return y.push(...new x({id:`${s}-complete`,input:P,output:g.status.complete,operation:`min`}).getCommandNodes(e)),g.status.approximation&&y.push(k(e,{id:`${s}-approximation`,operation:W,view:g.status.approximation,type:`u32`,value:_?`1u`:`0u`})),y}function oe(e,n,r,i=1){switch(e){case`global`:return i*t(r).stride;case`localEntropy`:case`localTheil`:return i*n;case`localEnvironment`:case`localDissimilarity`:return i*n*r}}var se=65536,ce=17,le=18,ue=13,X=256;function Z(e,t,n,r,i){g(n,[r],`${e} ${t}`),f(e,t,n,i)}var de=class{id;unitCount;valueCount;estimatedCommandNodeCount;scope;props;parameterValues;views;constructor(t){let n=s(t,[`id`,`groupCount`,`scales`,`spatialForm`,`parameters`,`selfWeight`,`atkinsonInequalityAversion`,`populations`,`supportId`,`counterfactualMethod`,`scope`,`randomization`,`output`]),o=n.id??`GPUSegregationChange`;this.id=o;let{groupCount:u,parameters:d,spatialForm:f,supportId:y,counterfactualMethod:x}=n,S=n.scope===void 0?`global`:n.scope;h(o,`groupCount`,u,2,16),i(o,`scope`,S,[`global`,`localEnvironment`,`localEntropy`,`localDissimilarity`,`localTheil`]),this.scope=S,a(o,f===void 0||f===`environment`||f===`smoothed-population`,`spatialForm must be environment or smoothed-population`),a(o,typeof y==`string`&&y.trim().length>0,`supportId must be a nonempty string`),a(o,typeof x==`string`&&x.trim().length>0,`counterfactualMethod must be a nonempty string`),this.parameterValues=e(n,o),d!==void 0&&Z(o,`parameters`,d,`float32`,2),a(o,Array.isArray(n.populations)&&n.populations.length===4,`populations must have four entries`);let[C,w,T,te]=n.populations,E=Object.freeze([C,w,T,te]);g(E[0],[`float32`],`${o} populations[0]`);let D=E[0].length/u;h(o,`populations[0].length / groupCount`,D,1,se),this.unitCount=D;for(let e=1;e<E.length;e++)Z(o,`populations[${e}]`,E[e],`float32`,D*u);let O=n.scales===void 0?[null]:n.scales;a(o,Array.isArray(O),`scales must be an array of CSR weights or null`),h(o,`scales.length`,O.length,1,16);let k=Object.freeze(Array.from(O,(e,t)=>{if(e===null)return null;let n=`scales[${t}]`;a(o,typeof e==`object`,`${n} must be CSR weights or null`);let r=ee(e);a(o,b(o,r,n)===D,`${n} must have exactly ${D} rows`);for(let e of[`complete`,`converged`,`iterationLimitReached`,`requiredCount`,`unresolvedCount`])a(o,r.status?.[e]===void 0,`${n}.status.${e} is unsupported; supply CSR with only overflow and candidateOverflow loss flags`);return r})),A=oe(S,D,u,k.length);this.valueCount=A;let j=n.randomization;a(o,j===void 0||typeof j==`object`&&!!j,`randomization must be an options object when supplied`);let M=j&&s(j,[`model`,`replicates`,`seed`,`swaps`]),N=M?.replicates??0;if(M){let{model:e,seed:t,swaps:n}=M;h(o,`randomization.replicates`,M.replicates,1,128),i(o,`randomization.model`,e,[`paired-support-label-exchange`,`pooled-row-permutation`,`person-allocation`]),e===`person-allocation`&&p(o,`unitCount for randomization.model person-allocation`,D,ne),n===void 0?(a(o,t!==void 0,`randomization.seed is required when swaps are absent`),typeof t==`number`?h(o,`randomization.seed`,t,0,4294967295):Z(o,`randomization.seed`,t,`uint32`,1)):(a(o,e===`paired-support-label-exchange`,`randomization.swaps requires the paired-support-label-exchange model`),a(o,t===void 0,`randomization.swaps and randomization.seed are mutually exclusive`),Z(o,`randomization.swaps`,n,`uint32`,D*N))}this.estimatedCommandNodeCount=ce+(4+2*N)*(le+ue*k.length)+2*N+Number(M?.model===`person-allocation`),_(o,this.estimatedCommandNodeCount),a(o,n.output!==null&&typeof n.output==`object`,`output must contain caller-owned result views`);let P=s(n.output,[`indices`,`validity`,`decomposition`,`randomization`,`status`]);a(o,P.status!==null&&typeof P.status==`object`,`output.status must contain complete`);let F=c(o,P.status,[`complete`,`approximation`]),I=P.randomization;a(o,M?typeof I==`object`&&!!I:I===void 0,`output.randomization must be supplied exactly when randomization is supplied`);let L=I&&s(I,[`distribution`,`pValue`,`validCount`,`extremeCount`,`personAllocation`]),R=L?.personAllocation,z=`output.randomization.personAllocation`;a(o,M?.model===`person-allocation`?typeof R==`object`&&!!R:R===void 0,`${z} must be supplied exactly for randomization.model person-allocation`);let B=R&&c(o,R,[`seed`,`drawCount`,`marginIssues`,`validity`],z),V=L&&(B?Object.freeze({...L,personAllocation:B}):L),H=Object.freeze({...P,randomization:V,status:F});Z(o,`output.indices`,H.indices,`float32`,4*A),Z(o,`output.validity`,H.validity,`uint32`,4*A),Z(o,`output.decomposition`,H.decomposition,`float32x4`,A),Z(o,`output.status.complete`,F.complete,`uint32`,1),F.approximation!==void 0&&Z(o,`output.status.approximation`,F.approximation,`uint32`,1),V&&(Z(o,`output.randomization.distribution`,V.distribution,`float32`,N*A),Z(o,`output.randomization.pValue`,V.pValue,`float32`,A),Z(o,`output.randomization.validCount`,V.validCount,`uint32`,A),Z(o,`output.randomization.extremeCount`,V.extremeCount,`uint32`,A)),B&&(Z(o,`${z}.seed`,B.seed,`uint32`,1),Z(o,`${z}.drawCount`,B.drawCount,`uint32`,1),Z(o,`${z}.marginIssues`,B.marginIssues,`uint32`,2),Z(o,`${z}.validity`,B.validity,`uint32`,2*N));let U=M?.seed,W={"populations[0]":E[0],"populations[1]":E[1],"populations[2]":E[2],"populations[3]":E[3],parameters:d,"randomization.seed":typeof U==`number`?void 0:U,"randomization.swaps":M?.swaps,...Object.fromEntries(k.flatMap((e,t)=>e?[[`scales[${t}].offsets`,e.offsets],[`scales[${t}].neighbors`,e.neighbors],[`scales[${t}].weights`,e.weights],[`scales[${t}].status.overflow`,e.status?.overflow],[`scales[${t}].status.candidateOverflow`,e.status?.candidateOverflow]]:[]))},G={"output.indices":H.indices,"output.validity":H.validity,"output.decomposition":H.decomposition,"output.randomization.distribution":V?.distribution,"output.randomization.pValue":V?.pValue,"output.randomization.validCount":V?.validCount,"output.randomization.extremeCount":V?.extremeCount,[`${z}.seed`]:B?.seed,[`${z}.drawCount`]:B?.drawCount,[`${z}.marginIssues`]:B?.marginIssues,[`${z}.validity`]:B?.validity,"output.status.complete":F.complete,"output.status.approximation":F.approximation};v(o,G,W),r(o,G,W),l(o,G,{separateDispatches:!0}),l(o,{"output.indices":H.indices,"output.validity":H.validity}),l(o,{"output.randomization.pValue":V?.pValue,"output.randomization.validCount":V?.validCount,"output.randomization.extremeCount":V?.extremeCount}),B&&l(o,{[`${z}.seed`]:B.seed,[`${z}.drawCount`]:B.drawCount,[`${z}.marginIssues`]:B.marginIssues}),m(o,{"output.decomposition":H.decomposition,"output.randomization.distribution":V?.distribution,"output.randomization.pValue":V?.pValue,"output.randomization.validCount":V?.validCount,"output.randomization.extremeCount":V?.extremeCount},{"output.indices":H.indices}),this.views=[...Object.values(W),...Object.values(G)],this.props=Object.freeze({...n,populations:E,scales:k,output:H,randomization:M})}getCommandNodes(e){let{id:n,props:r,unitCount:i,valueCount:a}=this,{groupCount:o,scales:s}=r,c=3+2*o+o*o,{limits:l}=e.device;p(n,`index workgroup size`,X,l.maxComputeWorkgroupSizeX,`maxComputeWorkgroupSizeX`),p(n,`index workgroup size`,X,l.maxComputeInvocationsPerWorkgroup,`maxComputeInvocationsPerWorkgroup`);let u=Math.max(r.randomization?8:5,...s.map(e=>e?7+Number(!!(e.status?.overflow||e.status?.candidateOverflow)):0));return p(n,`storage bindings`,u,l.maxStorageBuffersPerShaderStage),d(n,e,this.views),y(e,n,r,{"population scratch":i*o*4,"index scratch":s.length*t(o).stride*4,"index environment scratch":(i*(o+1)+1)*4,"index term partials":c*Math.ceil(i/X)*4,"index sums":s.length*c*4,"index totals":s.length*(o+1)*4,"completeness scratch":a*4,...r.randomization?{"randomization count scratch":a*8}:{},...r.randomization?.model===`person-allocation`?{"person-allocation margin scratch":z(i,o)*Uint32Array.BYTES_PER_ELEMENT}:{}}),ae(e,this,r.parameters??this.parameterValues)}},fe=2,pe=3,Q=8,me=t(fe).dissimilarity,he=[`paired-support-label-exchange`,`pooled-row-permutation`],ge=[.1,.25,.46,.85],_e=[.61,.25,.97,.85],ve=[0,.6],$=[-.6,.6],ye=j({parameters:I,caption:`Three synthetic units. Compare the Shapley contributions to dissimilarity change with eight null draws.`,createInputs:()=>[Float32Array.of(5,5,5,5,5,5),Float32Array.of(7,3,4,6,4,6),Float32Array.of(6,4,4,6,5,5),Float32Array.of(9,1,2,8,4,6)],build(t,[n,r,i,a],o){let s=oe(`global`,pe,fe),c=t.allocate(`settings`,`float32`,2),l=t.allocate(`decomposition`,`float32x4`,s),u=t.allocate(`distribution`,`float32`,Q*s),d=t.allocate(`p-value`,`float32`,s);return t.graph.add(new de({populations:[t.upload(`baseline`,`float32`,n).view,t.upload(`composition-only`,`float32`,r).view,t.upload(`spatial-only`,`float32`,i).view,t.upload(`final-population`,`float32`,a).view],groupCount:fe,supportId:`three-synthetic-units`,counterfactualMethod:`illustrative-supplied-tables`,spatialForm:`smoothed-population`,scales:[{offsets:t.upload(`offsets`,`uint32`,Uint32Array.of(0,1,2,3)).view,neighbors:t.upload(`neighbors`,`uint32`,Uint32Array.of(1,2,0)).view,weights:t.upload(`weights`,`float32`,Float32Array.of(1,1,1)).view}],parameters:c.view,randomization:{model:he[o[`randomization.model`]],replicates:Q,seed:7},output:{indices:t.allocate(`indices`,`float32`,4*s).view,validity:t.allocate(`validity`,`uint32`,4*s).view,decomposition:l.view,randomization:{distribution:u.view,pValue:d.view,validCount:t.allocate(`valid-count`,`uint32`,s).view,extremeCount:t.allocate(`extreme-count`,`uint32`,s).view},status:{complete:t.allocate(`complete`,`uint32`,1).view}}})),{outputs:{components:F(t,`dissimilarity-components`,l,3,{offset:4*me,stride:1}),draws:F(t,`dissimilarity-draws`,u,Q,{offset:me,stride:s}),drawNumbers:t.upload(`draw-numbers`,`float32`,Float32Array.from({length:Q},(e,t)=>t+1)),pValue:d},update:({selfWeight:t})=>c.write(e({selfWeight:t}))}},rebuildOn:[`randomization.model`],interaction:M(I,{kind:`level`,hint:`vary self weight`,x:`selfWeight`,decorate({selfWeight:e},t,{outputs:n,world:r,peek:i}){let a=i(n.components)?.[0],o=i(n.pValue)?.[me],[s,c,l,u]=P(r,_e),d=c+(u-c)*((a??0)-$[0])/($[1]-$[0]);return{glyphs:a===void 0?[]:[{shape:`line`,from:[s,d],to:[l,d]}],readout:`ΔD ${a?.toFixed(2)??`…`} · p ${o?.toFixed(2)??`…`} · selfWeight ${e}`}}}),draw:({outputs:e,world:t})=>{let{grid:n,...r}=N({rectangle:P(t,ge),x:{categories:[`Total`,`Mix`,`Place`]},y:{range:ve,ticks:[0,.3,.6],title:`Change in D`}}),{grid:i,...a}=N({rectangle:P(t,_e),x:{range:[.5,8.5],ticks:[1,Q]},y:{range:$,ticks:[-.6,0,.6],title:`Null draws`}});return[{layer:`text`,...n},{layer:`text`,...i},{layer:`chart`,kind:`bars`,values:e.components,range:ve,rectangle:ge},{layer:`chart`,kind:`scatter`,values:e.draws,xValues:e.drawNumbers,xRange:[.5,8.5],range:$,rectangle:_e},{layer:`text`,...r},{layer:`text`,...a}]}});export{ye as default};