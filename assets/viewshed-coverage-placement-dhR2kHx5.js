import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{d as t,n,r}from"./construction-snapshot-DoJVhTks.js";import{a as i,i as a}from"./graph-chunk-dispatch-DLy3DHz3.js";import{C as o,D as s,F as c,N as l,O as u,P as d,_ as f,j as p,v as m,w as h,y as g}from"./gpu-contributor-utils-OuVhDNj4.js";import{c as _,o as v,r as y,s as b,t as x,u as S}from"./wgsl-kernel-nodes-fscJqtt3.js";import{t as C}from"./prepared-recipe-BXtVhXfU.js";import{t as w}from"./recipe-builder-1vyvzFhJ.js";import{c as T,d as E,r as D}from"./raster-band-utils-CSuUYOxG.js";import{i as O,n as k,t as A}from"./gpu-terrain-viewshed-Du1TuDba.js";import{a as j,n as M}from"./raster-grid-metadata-DO6MhI3g.js";import{n as N}from"./uint64-wgsl-j3I60ZlC.js";import{t as P}from"./raster-band-CkYV6eRc.js";import{t as F}from"./gpu-raster-grid-Czdi1kaA.js";import{n as I}from"./define-run-CmSjKmXo.js";import{B as L,M as R,N as z,V as B}from"./pointer-overlay-BrluZLp7.js";import{o as V,s as H}from"./terrain-CcCFv0Z5.js";import{b as U}from"./entry-preview-BpX85BBF.js";var W=4096,G=2**20,K=2**22,ee=2**24,te=2**-100,ne=2**100;function q(e){return f(`GPUViewshedCoveragePlacement`,`costBudget`,e,0),new Uint32Array([e])}var re=`
const WEIGHT_LIMB_COUNT = 8u;
struct CoverageWeight {
  words: array<u32, WEIGHT_LIMB_COUNT>,
}

fn addCoverageWeights(first: CoverageWeight, second: CoverageWeight) -> CoverageWeight {
  var result = first;
  var addend = second;
  var carry = 0u;
  for (var limb = 0u; limb < WEIGHT_LIMB_COUNT; limb++) {
    let word = result.words[limb];
    let sum = word + addend.words[limb];
    let withCarry = sum + carry;
    carry = select(0u, 1u, sum < word || withCarry < sum);
    result.words[limb] = withCarry;
  }
  return result;
}
`,ie=`
fn getWordWeight(visible: u32, word: u32) -> CoverageWeight {
  var bits = visible;
  var total: CoverageWeight;
  // A packed word has at most 32 visible targets.
  while (bits != 0u) {
    let bit = firstTrailingBit(bits);
    bits &= bits - 1u;
    let weightBits = bitcast<u32>(weights[weightsOffset + word * 32u + bit]);
    if ((weightBits & 0x7fffffffu) == 0u) { continue; }
    // The biased exponent of 2^-100 is 27. At that exponent the mantissa needs no shift.
    let shift = (weightBits >> 23u) - 27u;
    let mantissa = (weightBits & 0x7fffffu) | 0x800000u;
    let wordShift = shift % 32u;
    var low = mantissa << wordShift;
    var high = select(mantissa >> ((32u - wordShift) % 32u), 0u, wordShift == 0u);
    for (var limb = shift / 32u; limb < WEIGHT_LIMB_COUNT && (low | high) != 0u; limb++) {
      let sum = total.words[limb] + low;
      low = high + select(0u, 1u, sum < total.words[limb]);
      high = 0u;
      total.words[limb] = sum;
    }
  }
  return total;
}
`,ae=`
fn getWordWeight(visible: u32, word: u32) -> CoverageWeight {
  var total: CoverageWeight;
  total.words[0] = countOneBits(visible);
  return total;
}
`,oe=`
var<workgroup> coverageWeights: array<CoverageWeight, WORKGROUP_SIZE>;
`,J=`
  coverageWeights[localInvocationIndex] = partialSum;
  workgroupBarrier();
  for (var stride = WORKGROUP_SIZE / 2u; stride > 0u; stride >>= 1u) {
    if (localInvocationIndex < stride) {
      coverageWeights[localInvocationIndex] = addCoverageWeights(
        coverageWeights[localInvocationIndex], coverageWeights[localInvocationIndex + stride]);
    }
    workgroupBarrier();
  }
`,Y=`
fn loadCoverageWeight(weightIndex: u32) -> CoverageWeight {
  var value: CoverageWeight;
  for (var limb = 0u; limb < WEIGHT_LIMB_COUNT; limb++) {
    value.words[limb] = weightInput[weightInputOffset + weightIndex * WEIGHT_LIMB_COUNT + limb];
  }
  return value;
}
`,se=`
fn storeCoverageWeight(weightIndex: u32, weight: CoverageWeight) {
  var value = weight;
  for (var limb = 0u; limb < WEIGHT_LIMB_COUNT; limb++) {
    weightOutput[weightOutputOffset + weightIndex * WEIGHT_LIMB_COUNT + limb] = value.words[limb];
  }
}
`,ce=`
fn compareCoverageRatios(first: CoverageWeight, second: CoverageWeight,
    firstCost: u32, secondCost: u32) -> i32 {
  var left = first;
  var right = second;
  for (var end = WEIGHT_LIMB_COUNT; end > 0u; end--) {
    let limb = end - 1u;
    if (left.words[limb] != right.words[limb]) {
      return select(-1i, 1i, left.words[limb] > right.words[limb]);
    }
  }
  return 0i;
}
`,le=N+`
fn compareCoverageRatios(first: CoverageWeight, second: CoverageWeight,
    firstCost: u32, secondCost: u32) -> i32 {
  var left = first;
  var right = second;
  var leftCarry = 0u;
  var rightCarry = 0u;
  var order = 0i;
  for (var limb = 0u; limb < WEIGHT_LIMB_COUNT; limb++) {
    let leftProduct = addUint64(multiplyUint32Wide(left.words[limb], secondCost), vec2u(0u, leftCarry));
    let rightProduct = addUint64(multiplyUint32Wide(right.words[limb], firstCost), vec2u(0u, rightCarry));
    leftCarry = leftProduct.x;
    rightCarry = rightProduct.x;
    if (leftProduct.y != rightProduct.y) {
      order = select(-1i, 1i, leftProduct.y > rightProduct.y);
    }
  }
  if (leftCarry != rightCarry) { return select(-1i, 1i, leftCarry > rightCarry); }
  return order;
}
`,ue=`
fn roundCoverageWeight(weight: CoverageWeight) -> f32 {
  var value = weight;
  for (var end = WEIGHT_LIMB_COUNT; end > 0u; end--) {
    let limb = end - 1u;
    let highWord = value.words[limb];
    if (highWord == 0u) { continue; }
    let highBit = limb * 32u + firstLeadingBit(highWord);
    let exponentBits = u32(i32(highBit) + WEIGHT_UNIT_EXPONENT + 127i) << 23u;
    if (highBit <= 23u) {
      let mantissa = value.words[0] << (23u - highBit);
      return bitcast<f32>(exponentBits + (mantissa & 0x7fffffu));
    }
    let shift = highBit - 23u;
    let lowLimb = shift / 32u;
    let lowShift = shift % 32u;
    var mantissa = value.words[lowLimb] >> lowShift;
    if (lowShift != 0u && lowLimb + 1u < WEIGHT_LIMB_COUNT) {
      mantissa |= value.words[lowLimb + 1u] << (32u - lowShift);
    }
    let halfLimb = (shift - 1u) / 32u;
    let halfMask = 1u << ((shift - 1u) % 32u);
    let halfway = (value.words[halfLimb] & halfMask) != 0u;
    var sticky = (value.words[halfLimb] & (halfMask - 1u)) != 0u;
    for (var lower = 0u; lower < halfLimb; lower++) {
      sticky = sticky || value.words[lower] != 0u;
    }
    let roundUp = halfway && (sticky || (mantissa & 1u) != 0u);
    // Carry out of the rounded mantissa increments the exponent.
    return bitcast<f32>(exponentBits + (mantissa & 0x7fffffu) + select(0u, 1u, roundUp));
  }
  return 0.0;
}
`,X=`GPUViewshedCoveragePlacement`,de=6,fe=`
const PICK_COUNT = 0u;
const INVALID_COUNT = 1u;
const REMAINING_COST = 2u;
const STOPPED = 3u;
const LIMIT_REACHED = 4u;
const CHOSEN = 5u;
const NO_CANDIDATE = 0xffffffffu;
`;function Z(e,{id:n,props:r,wordCount:i,tilesPerCandidate:a,maximumIterations:s,roundCount:c}){let{candidateCount:l,targetCount:d,targetWeights:f,fixedSites:p,costs:m,parameters:h,output:g}=r,C=p?.length??0,w=l*256,T=w*a,E=[[T,256],[w,256],[256,256],[i]],D=a*8,O=l*D,{limits:k}=e.device;u(n,`storage bindings per shader stage`,m&&s>0?7:6,k.maxStorageBuffersPerShaderStage,`maxStorageBuffersPerShaderStage`),u(n,`workgroup size`,256,k.maxComputeWorkgroupSizeX,`maxComputeWorkgroupSizeX`),u(n,`workgroup invocations`,256,k.maxComputeInvocationsPerWorkgroup,`maxComputeInvocationsPerWorkgroup`),u(n,`workgroup storage bytes`,256*(8+(c?2:0))*Uint32Array.BYTES_PER_ELEMENT,k.maxComputeWorkgroupStorageSize,`maxComputeWorkgroupStorageSize`);let A=Math.max(l,d);u(n,`dispatch workgroups`,Math.max(Math.ceil(A/_(A)),a*(c?l:1)),k.maxComputeWorkgroupsPerDimension**3,`maxComputeWorkgroupsPerDimension cubed`);let j=Uint32Array.BYTES_PER_ELEMENT*Math.max(de,l,i,c?O:D,c?3*E.length:0);o(e.device,n,`placement scratch`,j,`reduce candidateCount or targetCount`),u(n,`placement scratch bytes`,j,k.maxBufferSize);let M=t(e,`${n}-state`,`uint32`,de),N=t(e,`${n}-selected`,`uint32`,l),P=t(e,`${n}-covered`,`uint32`,i),F=t(e,`${n}-covered-tile-weights`,`uint32`,D),I=c?v(e,{id:`${n}-round-gates`,operation:X,shapes:E}):void 0,L=`
const CANDIDATE_COUNT = ${l}u;
const TARGET_COUNT = ${d}u;
const WORD_COUNT = ${i}u;
const FIXED_COUNT = ${C}u;
const TILES_PER_CANDIDATE = ${a}u;
const WORKGROUP_SIZE = 256u;
const WEIGHT_UNIT_EXPONENT = ${f?`-123i`:`0i`};
${fe}
fn getWordMask(word: u32) -> u32 {
  let lastWordMask = 0xffffffffu >> ((32u - TARGET_COUNT % 32u) % 32u);
  return select(0xffffffffu, lastWordMask, word == WORD_COUNT - 1u);
}
`,R=L+re,z=R+oe,B=f?ie:ae,V=m?le:ce,H=(t,r)=>b(e,{id:`${n}-${t}`,operation:X,variant:t,...r}),U=(e,t,n=`u32`)=>({name:e,view:t,type:n,access:`read`}),W=(e,t,n=`u32`)=>({name:e,view:t,type:n,access:`read_write`}),G=U(`masks`,r.visibilityMasks),K=f?[U(`weights`,f,`f32`)]:[],q=p&&C>0?[U(`fixedSites`,p)]:[],Z=m?[U(`costs`,m)]:[],Q=[H(`initialize`,{invocationCount:1,bindings:[W(`state`,M),...h?[U(`parameters`,h)]:[]],declarations:L,body:`
  state[stateOffset + PICK_COUNT] = 0u;
  state[stateOffset + INVALID_COUNT] = 0u;
  state[stateOffset + REMAINING_COST] = ${h?`parameters[parametersOffset]`:`0u`};
  state[stateOffset + STOPPED] = 0u;
  state[stateOffset + LIMIT_REACHED] = 0u;
  state[stateOffset + CHOSEN] = NO_CANDIDATE;`}),x(e,{id:`${n}-clear-selected`,operation:X,view:N,type:`u32`,value:`0u`})];if((K.length||Z.length||q.length)&&Q.push(H(`validate-inputs`,{invocationCount:Math.max(f?d:0,m?l:0,C),bindings:[W(`state`,M,`atomic<u32>`),...q.length?[W(`selected`,N,`atomic<u32>`)]:[],...K,...Z,...q],declarations:L,body:`
  var invalid = 0u;${f?`
  if (index < TARGET_COUNT) {
    // Check bits before any floating-point operation can flush an invalid tiny weight.
    let bits = bitcast<u32>(weights[weightsOffset + index]);
    if ((bits & 0x7fffffffu) != 0u &&
        (bits < bitcast<u32>(${S(te)}) ||
         bits > bitcast<u32>(${S(ne)}))) {
      invalid += 1u;
    }
  }`:``}${m?`
  if (index < CANDIDATE_COUNT) {
    let cost = costs[costsOffset + index];
    if (cost == 0u || cost > ${ee}u) { invalid += 1u; }
  }`:``}${q.length?`
  if (index < FIXED_COUNT) {
    let candidate = fixedSites[fixedSitesOffset + index];
    if (candidate >= CANDIDATE_COUNT) {
      invalid += 1u;
    } else if (atomicExchange(&selected[selectedOffset + candidate], 1u) != 0u) {
      invalid += 1u;
    }
  }`:``}
  if (invalid != 0u) { atomicAdd(&state[stateOffset + INVALID_COUNT], invalid); }`})),Q.push(H(`seed`,{invocationCount:i,bindings:[G,U(`state`,M),W(`covered`,P),...q,...I?[I.binding]:[]],declarations:L,body:`
  let accepted = state[stateOffset + INVALID_COUNT] == 0u;
  var visible = 0u;${q.length?`
  if (accepted) {
    for (var fixedIndex = 0u; fixedIndex < FIXED_COUNT; fixedIndex++) {
      let candidate = fixedSites[fixedSitesOffset + fixedIndex];
      visible |= masks[masksOffset + candidate * WORD_COUNT + index];
    }
  }`:``}
  covered[coveredOffset + index] = visible & getWordMask(index);${I?`
  if (index == 0u) {
    if (accepted) { ${I.armWGSL} } else { ${I.disarmWGSL} }
  }`:``}`})),I){let r=t(e,`${n}-tile-totals`,`uint32`,O),a=t(e,`${n}-scores`,`uint32`,l*8),o=t(e,`${n}-proposed`,`uint32`,2);for(let e=0;e<c;e++){Q.push(H(`score-tiles-${e}`,{invocationCount:T,workgroupSize:256,guardIndex:!1,...I.getGate(0),bindings:[G,U(`covered`,P),U(`selected`,N),W(`weightOutput`,r),...K],declarations:z+B+se,body:`
  let tile = index / WORKGROUP_SIZE;
  let candidate = tile / TILES_PER_CANDIDATE;
  let word = (tile % TILES_PER_CANDIDATE) * WORKGROUP_SIZE + localInvocationIndex;
  var partialSum: CoverageWeight;
  if (candidate < CANDIDATE_COUNT && word < WORD_COUNT && selected[selectedOffset + candidate] == 0u) {
    let visible = masks[masksOffset + candidate * WORD_COUNT + word];
    let newlyVisible = visible & ~covered[coveredOffset + word] & getWordMask(word);
    partialSum = getWordWeight(newlyVisible, word);
  }
  ${J}
  if (localInvocationIndex == 0u && candidate < CANDIDATE_COUNT) {
    storeCoverageWeight(tile, coverageWeights[0]);
  }`}),H(`score-candidates-${e}`,{invocationCount:w,workgroupSize:256,guardIndex:!1,...I.getGate(1),bindings:[U(`weightInput`,r),W(`weightOutput`,a)],declarations:z+Y+se,body:`
  let candidate = index / WORKGROUP_SIZE;
  var partialSum: CoverageWeight;
  if (candidate < CANDIDATE_COUNT && localInvocationIndex < TILES_PER_CANDIDATE) {
    partialSum = loadCoverageWeight(candidate * TILES_PER_CANDIDATE + localInvocationIndex);
  }
  ${J}
  if (localInvocationIndex == 0u && candidate < CANDIDATE_COUNT) {
    storeCoverageWeight(candidate, coverageWeights[0]);
  }`}),H(`choose-${e}`,{invocationCount:256,workgroupSize:256,guardIndex:!1,...I.getGate(2),bindings:[U(`weightInput`,a),W(`proposed`,o),...m?[U(`state`,M)]:[],...Z],declarations:R+Y+V+ue+pe,body:me(!!m)}));let t=e===s;Q.push(H(`commit-${e}`,{invocationCount:1,bindings:[W(`state`,M),U(`proposed`,o),I.binding,...t?[]:[W(`selected`,N),W(`chosenSites`,g.ids),W(`marginalGains`,g.marginalGains,`f32`),...Z]],declarations:L,body:`
  if (state[stateOffset + INVALID_COUNT] != 0u || state[stateOffset + STOPPED] != 0u) { return; }
  let candidate = proposed[proposedOffset];
  if (candidate == NO_CANDIDATE) {
    state[stateOffset + STOPPED] = 1u;
    ${I.disarmWGSL}
    return;
  }${t?`
  state[stateOffset + LIMIT_REACHED] = 1u;`:`
  let pickIndex = state[stateOffset + PICK_COUNT];
  chosenSites[chosenSitesOffset + pickIndex] = candidate;
  marginalGains[marginalGainsOffset + pickIndex] = bitcast<f32>(proposed[proposedOffset + 1u]);
  selected[selectedOffset + candidate] = 1u;
  state[stateOffset + CHOSEN] = candidate;
  state[stateOffset + PICK_COUNT] = pickIndex + 1u;${m?`
  state[stateOffset + REMAINING_COST] -= costs[costsOffset + candidate];`:``}`}`})),t||Q.push(H(`update-${e}`,{invocationCount:i,...I.getGate(3),bindings:[G,U(`state`,M),W(`covered`,P)],declarations:L,body:`
  let candidate = state[stateOffset + CHOSEN];
  covered[coveredOffset + index] |=
    masks[masksOffset + candidate * WORD_COUNT + index] & getWordMask(index);`}))}}return Q.push(H(`coverage-counts`,{invocationCount:d,bindings:[G,U(`state`,M),W(`coverageCounts`,g.coverageCounts),...q,...s>0?[U(`chosenSites`,g.ids)]:[]],declarations:L,body:`
  var count = 0u;
  if (state[stateOffset + INVALID_COUNT] == 0u) {
    let word = index / 32u;
    let bitMask = 1u << (index % 32u);${q.length?`
    for (var fixedIndex = 0u; fixedIndex < FIXED_COUNT; fixedIndex++) {
      let candidate = fixedSites[fixedSitesOffset + fixedIndex];
      count += select(0u, 1u, (masks[masksOffset + candidate * WORD_COUNT + word] & bitMask) != 0u);
    }`:``}${s>0?`
    let pickCount = min(state[stateOffset + PICK_COUNT], ${s}u);
    for (var pickIndex = 0u; pickIndex < pickCount; pickIndex++) {
      let candidate = chosenSites[chosenSitesOffset + pickIndex];
      count += select(0u, 1u, (masks[masksOffset + candidate * WORD_COUNT + word] & bitMask) != 0u);
    }`:``}
  }
  coverageCounts[coverageCountsOffset + index] = count;`}),H(`covered-tile-weights`,{invocationCount:a*256,workgroupSize:256,guardIndex:!1,bindings:[U(`covered`,P),W(`weightOutput`,F),...K],declarations:z+B+se,body:`
  let tile = index / WORKGROUP_SIZE;
  var partialSum: CoverageWeight;
  if (index < WORD_COUNT) {
    partialSum = getWordWeight(covered[coveredOffset + index], index);
  }
  ${J}
  if (localInvocationIndex == 0u && tile < TILES_PER_CANDIDATE) {
    storeCoverageWeight(tile, coverageWeights[0]);
  }`}),H(`covered-weight`,{invocationCount:256,workgroupSize:256,guardIndex:!1,bindings:[U(`weightInput`,F),W(`coveredWeight`,g.coveredWeight,`f32`)],declarations:z+Y+ue,body:`
  var partialSum: CoverageWeight;
  if (localInvocationIndex < TILES_PER_CANDIDATE) {
    partialSum = loadCoverageWeight(localInvocationIndex);
  }
  ${J}
  if (localInvocationIndex == 0u) {
    coveredWeight[coveredWeightOffset] = roundCoverageWeight(coverageWeights[0]);
  }`}),y(e,{id:`${n}-publish-cardinality`,operation:X,requiredCount:e.createDataView(M.buffer,{format:`uint32`,length:1}),output:g,extraCounts:[g.status.iterationCount]}),H(`publish-status`,{invocationCount:1,bindings:[U(`state`,M),W(`invalidCount`,g.status.invalidCount),W(`complete`,g.status.complete),W(`converged`,g.status.converged),W(`approximation`,g.status.approximation),W(`iterationLimitReached`,g.status.iterationLimitReached)],declarations:L,body:`
  let rejected = state[stateOffset + INVALID_COUNT];
  let limited = state[stateOffset + LIMIT_REACHED];
  let finished = select(0u, 1u, rejected == 0u && limited == 0u);
  invalidCount[invalidCountOffset] = rejected;
  complete[completeOffset] = finished;
  converged[convergedOffset] = finished;
  approximation[approximationOffset] = select(0u, 1u, rejected == 0u);
  iterationLimitReached[iterationLimitReachedOffset] = limited;`})),Q}var pe=`
struct CoverageChoice {
  gain: CoverageWeight,
  candidate: u32,
  cost: u32,
}
var<workgroup> choices: array<CoverageChoice, WORKGROUP_SIZE>;
fn isBetterCoverageChoice(first: CoverageChoice, second: CoverageChoice) -> bool {
  let order = compareCoverageRatios(first.gain, second.gain, first.cost, second.cost);
  // A zero-gain candidate cannot replace the sentinel.
  return order > 0i || (order == 0i &&
    second.candidate != NO_CANDIDATE && first.candidate < second.candidate);
}
`;function me(e){return`
  var zero: CoverageWeight;
  var best = CoverageChoice(zero, NO_CANDIDATE, 1u);
  // The host cap of 4096 candidates gives each lane at most 16 comparisons.
  for (var candidate = localInvocationIndex; candidate < CANDIDATE_COUNT; candidate += WORKGROUP_SIZE) {
    ${e?`
    let cost = costs[costsOffset + candidate];
    if (cost > state[stateOffset + REMAINING_COST]) { continue; }
    let next = CoverageChoice(loadCoverageWeight(candidate), candidate, cost);`:`
    let next = CoverageChoice(loadCoverageWeight(candidate), candidate, 1u);`}
    if (isBetterCoverageChoice(next, best)) { best = next; }
  }
  choices[localInvocationIndex] = best;
  workgroupBarrier();
  for (var stride = WORKGROUP_SIZE / 2u; stride > 0u; stride = stride / 2u) {
    if (localInvocationIndex < stride &&
        isBetterCoverageChoice(choices[localInvocationIndex + stride], choices[localInvocationIndex])) {
      choices[localInvocationIndex] = choices[localInvocationIndex + stride];
    }
    workgroupBarrier();
  }
  if (localInvocationIndex == 0u) {
    proposed[proposedOffset] = choices[0].candidate;
    proposed[proposedOffset + 1u] = bitcast<u32>(roundCoverageWeight(choices[0].gain));
  }
`}var Q=[`complete`,`iterationCount`,`converged`,`iterationLimitReached`,`approximation`,`invalidCount`],he=[`count`,`requiredCount`,`overflow`,...Q],ge=class{id;estimatedCommandNodeCount;props;wordCount;tilesPerCandidate;maximumIterations;roundCount;constructor(t){let i=n(t,[`id`,`candidateCount`,`targetCount`,`visibilityMasks`,`targetWeights`,`maximumSiteCount`,`fixedSites`,`costs`,`parameters`,`maximumIterations`,`output`]),o=i.id??`GPUViewshedCoveragePlacement`;e(o,!!i.output&&typeof i.output==`object`,`output must be an object with caller-owned destinations`);let s=n(i.output,[`ids`,`marginalGains`,`coveredWeight`,`coverageCounts`,`status`]);e(o,!!s.status&&typeof s.status==`object`,`output.status must be an object with named scalar destinations`);let c=r(o,s.status,he),_=Object.freeze({...i,output:Object.freeze({...s,status:c})}),{candidateCount:v,targetCount:y,maximumSiteCount:b,fixedSites:x,costs:S,parameters:C}=_;f(o,`candidateCount`,v,1,W),f(o,`targetCount`,y,1,G),f(o,`maximumSiteCount`,b,0,Math.min(v,64)),x&&u(o,`fixedSites.length`,x.length,b);let w=b-(x?.length??0),T=_.maximumIterations??w;f(o,`maximumIterations`,T,0,w),e(o,!!S==!!C,`costs and parameters must be supplied together`);let E=Math.ceil(y/32),D=v*E;u(o,`visibilityMasks required length`,D,K);let O=(e,t,n,r)=>{p(t,[n],`${o} ${e}`),r!==void 0&&l(o,e,t,r)};O(`visibilityMasks`,_.visibilityMasks,`uint32`,D),_.targetWeights&&O(`targetWeights`,_.targetWeights,`float32`,y),x&&O(`fixedSites`,x,`uint32`),S&&O(`costs`,S,`uint32`,v),C&&O(`parameters`,C,`uint32`,1),g(o,_.output),l(o,`output.ids`,s.ids,w),l(o,`output.status.requiredCount`,c.requiredCount,1),O(`output.marginalGains`,s.marginalGains,`float32`,w),O(`output.coveredWeight`,s.coveredWeight,`float32`,1),O(`output.coverageCounts`,s.coverageCounts,`uint32`,y);for(let e of Q)O(`output.status.${e}`,c[e],`uint32`,1);let k=$(_.output);a(o,k,{separateDispatches:!0}),T>0&&(a(o,{"output.ids":s.ids,"output.marginalGains":s.marginalGains}),d(o,{"output.coverageCounts":s.coverageCounts},{"output.ids":s.ids})),a(o,{"output.status.count":c.count,"output.status.requiredCount":c.requiredCount,"output.status.overflow":c.overflow,"output.status.iterationCount":c.iterationCount}),a(o,{"output.status.invalidCount":c.invalidCount,"output.status.complete":c.complete,"output.status.converged":c.converged,"output.status.approximation":c.approximation,"output.status.iterationLimitReached":c.iterationLimitReached}),h(o,k,_e(_)),ve(o,$(_.output,T>0)),this.roundCount=T+Number(T<w);let A=!!(_.targetWeights||S||x?.length);this.estimatedCommandNodeCount=8+Number(A)+5*T+4*(this.roundCount-T),m(o,this.estimatedCommandNodeCount),this.id=o,this.props=_,this.wordCount=E,this.tilesPerCandidate=Math.ceil(E/256),this.maximumIterations=T}getCommandNodes(e){let{id:t,props:n,wordCount:r,tilesPerCandidate:a,maximumIterations:o,roundCount:c}=this,l=_e(n);return s(t,e,[...Object.values(l),...Object.values($(n.output))]),i(e,t,{...l,fixedSites:l.fixedSites?.length?l.fixedSites:void 0,...$(n.output,o>0)}),Z(e,{id:t,props:n,wordCount:r,tilesPerCandidate:a,maximumIterations:o,roundCount:c})}};function _e(e){let{visibilityMasks:t,targetWeights:n,fixedSites:r,costs:i,parameters:a}=e;return{visibilityMasks:t,targetWeights:n,fixedSites:r,costs:i,parameters:a}}function $(e,t=!0){let{ids:n,marginalGains:r,coveredWeight:i,coverageCounts:a,status:o}=e;return{...t?{"output.ids":n,"output.marginalGains":r}:{},"output.coveredWeight":i,"output.coverageCounts":a,...Object.fromEntries(he.map(e=>[`output.status.${e}`,o[e]]))}}function ve(t,n){let r=new Map;for(let[i,a]of Object.entries(n)){let n=a?.buffer;if(!n?.defaultBuffer)continue;let o=c(n.defaultBuffer),s=o.handle,l=typeof s==`object`&&s||typeof s==`function`?s:o,u=r.get(l);u?e(t,u.handle===n,`${i} and ${u.name} must use one graph handle for their shared default buffer`):r.set(l,{name:i,handle:n})}}var ye=2**27,be=6;function xe(e,t){return C(e,t,Se)}function Se(r,a){let c=n(a,[`id`,`grid`,`elevation`,`cellSizeMode`,`heightReference`,`observerVerticalDatum`,`elevationVerticalDatum`,`toleranceParameters`,`candidateParameters`,`output`]),d=c.id??`GPUViewshedCoverageMasksRecipe`;e(d,Array.isArray(c.candidateParameters),`candidateParameters must be an array of observer parameter views`),e(d,!!c.output&&typeof c.output==`object`,`output must be an object with a visibilityMasks destination`);let g=c.candidateParameters.length;f(d,`candidateParameters.length`,g,1,32);let _=M(c.grid),v=Object.freeze(T(c.elevation)),{cellSizeMode:y,heightReference:x,observerVerticalDatum:S,elevationVerticalDatum:C,toleranceParameters:O}=c,N=[...c.candidateParameters],P=n(c.output,[`visibilityMasks`]),F=j(d,_);u(d,`grid cell count`,F,G),u(d,`grid worst-case samples per candidate`,F*Math.max(_.width,_.height),ye),m(d,g*be);let I=Math.ceil(F/32),{visibilityMasks:L}=P;p(L,[`uint32`],`${d} output.visibilityMasks`),l(d,`output.visibilityMasks`,L,g*I);let R=[...D(v),...N,O];h(d,{"output.visibilityMasks":L},R),E(d,r,v,[]),s(d,r,[...R,L]),i(r,d,{"output.visibilityMasks":L}),o(r.device,d,`visibility scratch`,4*F,`use a smaller grid`);let z=t(r,`${d}-visibility`,`uint32`,F),B=new w(r),V=[];for(let[e,t]of N.entries()){let n=`pack-candidate-${e}`;B.add(new A({id:`${d}-candidate-${e}`,grid:_,elevation:v,parameters:t,cellSizeMode:y,heightReference:x,observerVerticalDatum:S,elevationVerticalDatum:C,toleranceParameters:O,output:{visibility:z}})),B.addGlue(n,b(r,{id:`${d}-pack-${e}`,operation:`GPUViewshedCoveragePlacement`,variant:`pack-viewshed-mask`,invocationCount:I,bindings:[{name:`codes`,view:z,type:`u32`,access:`read`},{name:`masks`,view:L,type:`u32`,access:`read_write`}],declarations:`
override CANDIDATE_INDEX: u32;
const TARGET_COUNT = ${F}u;
const VISIBLE_CODE = ${k.visible}u;
`,constants:{CANDIDATE_INDEX:e},body:`
  var packed = 0u;
  for (var bit = 0u; bit < 32u; bit++) {
    let targetIndex = index * 32u + bit;
    if (targetIndex < TARGET_COUNT && codes[codesOffset + targetIndex] == VISIBLE_CODE) {
      packed |= 1u << bit;
    }
  }
  masks[masksOffset + CANDIDATE_INDEX * INVOCATION_COUNT + index] = packed;`})),V.push({stage:`viewshed-candidate-${e}`,status:{}},{stage:n,status:{}})}return{contributors:B.contributors,outputs:P,intermediates:{},status:{stages:V}}}var Ce=[[.2,.7],[.17,.24],[.38,.44],[.43,.8],[.57,.2],[.65,.58],[.83,.34],[.84,.79]],we=[[0,0,0,0],[.1,.61,.63,1],[.37,.82,.66,1],[.92,.78,.38,1],[.97,.63,.31,1],[.98,.52,.32,1]],Te=I({parameters:U,rebuildOn:[`maximumSiteCount`],buildCache:4,caption:`Synthetic ridge. Color shows coverage overlap. White dots mark new picks.`,createInputs({world:e,aspect:t}){let n=Math.max(20,Math.min(72,Math.round(32*t))),r=F({width:n,height:32,cellSize:25,origin:[0,800]}),i=[0,0,e.width,e.height],a=Ce.map(([t,r])=>L(n,32,i,t*e.width,(1-r)*e.height)),o=Float32Array.from(a.flatMap(e=>B(n,32,i,e.column,e.row))),s=Float32Array.from({length:n*32},(e,t)=>{let r=t%n/n,i=Math.floor(t/n)/32,a=(r-.5-.06*Math.sin(i*2*Math.PI))/.065;return 65*Math.exp(-(a**2))*(.68+.32*Math.cos(i*2*Math.PI)**2)});return{grid:r,columns:n,rows:32,cells:a,positions:o,elevation:s,weights:Float32Array.from(s,(e,t)=>t%n/n>.63?3:1),siteIndex:z(o),fixedSite:0}},build(e,t,{maximumSiteCount:n}){let{grid:r,elevation:i,positions:a,weights:o,cells:s}=t,c=i.length,l=s.length,u=e.upload(`elevation`,`float32`,i),d=e.upload(`candidates`,`float32x2`,a),{outputs:{visibilityMasks:f}}=xe(e.graph,{grid:r,elevation:P(u.view,r),candidateParameters:s.map(({column:t,row:n},i)=>e.upload(`observer-${i}`,`float32`,O({observer:[t,n],observerHeight:8,maximumDistance:400},r)).view),output:{visibilityMasks:e.allocate(`masks`,`uint32`,l*Math.ceil(c/32)).view}}),p=e.allocate(`fixed-sites`,`uint32`,1),m=e.allocate(`cost-budget`,`uint32`,1),h=e.allocate(`ids`,`uint32`,n-1),g=e.allocate(`covered-weight`,`float32`,1),_=e.allocate(`coverage-counts`,`uint32`,c),v=e.allocate(`count`,`uint32`,1),y=t=>e.allocate(t,`uint32`,1).view;return e.graph.add(new ge({candidateCount:l,targetCount:c,visibilityMasks:f,maximumSiteCount:n,targetWeights:e.upload(`weights`,`float32`,o).view,fixedSites:p.view,costs:e.upload(`costs`,`uint32`,Uint32Array.of(2,3,2,3,3,2,4,3)).view,parameters:m.view,output:{ids:h.view,marginalGains:e.allocate(`marginal-gains`,`float32`,n-1).view,coveredWeight:g.view,coverageCounts:_.view,status:{count:v.view,requiredCount:y(`required-count`),overflow:y(`overflow`),complete:y(`complete`),iterationCount:y(`iteration-count`),converged:y(`converged`),iterationLimitReached:y(`iteration-limit-reached`),approximation:y(`approximation`),invalidCount:y(`invalid-count`)}}})),{outputs:{elevation:u,candidates:d,ids:h,count:v,coverageCounts:_,coveredWeight:g},update({costBudget:e}){p.write(Uint32Array.of(t.fixedSite)),m.write(q(e))}}},async afterRun({outputs:e,inputs:t,upload:n}){let[r,i]=await Promise.all([e.ids.buffer.readAsync(),e.count.buffer.readAsync()]),a=new Uint32Array(r.slice().buffer),[o]=new Uint32Array(i.slice().buffer);return o===0?null:n(`selected-sites`,`float32x2`,Float32Array.from({length:2*o},(e,n)=>t.positions[2*a[Math.floor(n/2)]+n%2]))},interaction:{kind:`place`,hint:`pin an observer`,rest:Ce[0],resolve(e,{inputs:t,outputs:n,peek:r}){let i=R(t.siteIndex,e.x,e.y,t.fixedSite),a=i!==t.fixedSite;t.fixedSite=i;let o=r(n.coveredWeight)?.[0];return{rerun:a,glyphs:[{shape:`crosshair`,at:[t.positions[2*i],t.positions[2*i+1]]}],readout:`Fixed ${i+1}${o===void 0?``:` · weight ${o}`}`}}},draw:({inputs:e,outputs:t,extra:n})=>[V(e,t.elevation),{layer:`dots`,context:!0,positions:t.candidates,radius:3},H(e,t.coverageCounts,{categories:we,alpha:.76}),...n?[{layer:`dots`,positions:n,radius:5,color:[1,1,1,1]}]:[]]});export{Te as default};