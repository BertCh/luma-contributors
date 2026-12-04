import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{d as t,n,r}from"./construction-snapshot-DoJVhTks.js";import{b as i}from"./spatial-context-DmS4L1rK.js";import{C as a,D as o,N as s,_ as c,j as l,v as u,w as d,y as f}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as p,i as m}from"./graph-chunk-dispatch-DLy3DHz3.js";import{n as h,r as g,t as _}from"./parallel-merge-tree-Btuof_LX.js";import{i as v,t as y}from"./gpu-neighbor-search-CG2NB6EB.js";import{d as b,o as x}from"./wgsl-kernel-nodes-fscJqtt3.js";import{n as S,r as C,t as w}from"./exact-planar-squared-distance-wgsl-B6XHGgBv.js";import{t as T}from"./gpu-scan-DYqXBYCv.js";import{t as E}from"./gpu-compaction-By9Qv3eQ.js";import{t as D}from"./binary-search-wgsl-KqEjkes6.js";import{t as O}from"./stable-lexicographic-index-sort-ClOq9Obb.js";import{n as k}from"./neighbor-search-parameters-DdzPmJPP.js";import{t as A}from"./scaled-planar-distance-wgsl-BTfGg91B.js";import{n as j}from"./uint64-wgsl-j3I60ZlC.js";import{n as M}from"./define-run-CmSjKmXo.js";import{d as N,s as P}from"./pointer-overlay-BrluZLp7.js";import{t as ee}from"./kernel-C81WZCjN.js";import{nm as F}from"./entry-preview-BpX85BBF.js";var I=`GPUPointMinimumSpanningForest`,L=2**16,te=2**24,ne=2048,R=2**61;function z(t={}){let{distanceThreshold:n=1/0,verificationRadius:r=0}=t;return e(I,typeof n==`number`&&n>=0&&(n===1/0||Number.isFinite(Math.fround(n))),`distanceThreshold must be a nonnegative finite float32 or +Infinity`),e(I,typeof r==`number`&&r>=0&&Number.isFinite(Math.fround(r)),`verificationRadius must be a nonnegative finite float32`),Float32Array.of(n,r)}var B=60,re=123,ie=new Uint32Array(Float32Array.of(R).buffer)[0];function V(e){let t=Math.ceil(Math.sqrt(e/16));return[t,t]}function ae(e,n,r,i){let{nodes:a,createWordView:o,appendKernel:s}=_(e,n,I),c=t(e,`${n}-scaled-positions`,`float32x2`,r.length),l=o(`exponent-range`,2),u=o(`precision-limited`,1),d={name:`positions`,view:r,type:`u32`,access:`read`},f=`${w}${C}
fn isPointInDomain(words: vec2<u32>) -> bool {
  return all((words & vec2<u32>(0x7fffffffu)) <= vec2<u32>(${ie}u));
}`;return s(`clear-exponents`,1,[b(`exponentRange`,l,`read_write`)],`exponentRange[exponentRangeOffset] = NONE; exponentRange[exponentRangeOffset + 1u] = 0u;`),s(`measure-exponents`,r.length,[d,b(`exponentRange`,l,`atomic`)],`let words = getPointWords(index);
if (!isPointInDomain(words)) { return; }
updateExponentRange(words.x);
updateExponentRange(words.y);`,`${f}
fn updateExponentRange(bits: u32) {
  let significand = getWordSignificand(bits);
  if (significand == 0u) { return; }
  let wordExponent = getWordExponent(bits);
  atomicMin(&exponentRange[exponentRangeOffset], wordExponent + countTrailingZeros(significand));
  atomicMax(&exponentRange[exponentRangeOffset + 1u], wordExponent + 31u - countLeadingZeros(significand));
}`),s(`scale-search-positions`,r.length,[d,b(`exponentRange`,l),{name:`scaledPositions`,view:c,type:`u32`,access:`read_write`}],`let words = getPointWords(index);
let word = scaledPositionsOffset + 2u * index;
if (!isPointInDomain(words)) {
  scaledPositions[word] = 0x7fc00000u;
  scaledPositions[word + 1u] = 0x7fc00000u;
  return;
}
let highest = exponentRange[exponentRangeOffset + 1u];
scaledPositions[word] = scaleCoordinate(words.x, highest);
scaledPositions[word + 1u] = scaleCoordinate(words.y, highest);`,`${f}
fn scaleCoordinate(bits: u32, highest: u32) -> u32 {
  let significand = getWordSignificand(bits);
  if (significand == 0u) { return 0u; }
  let exponent = i32(getWordExponent(bits)) - i32(highest) + ${B}i;
  if (exponent + i32(31u - countLeadingZeros(significand)) < -126i) { return 0u; }
  // Normalize the mantissa before scaling so even the largest power itself stays finite.
  let magnitude = ldexp(ldexp(f32(significand), -23i), exponent + 23i);
  return bitcast<u32>(magnitude) | (bits & 0x80000000u);
}`),s(`check-search-precision`,1,[b(`exponentRange`,l),b(`precisionLimited`,u,`read_write`)],`let lowest = exponentRange[exponentRangeOffset];
let highest = exponentRange[exponentRangeOffset + 1u];
precisionLimited[precisionLimitedOffset] = select(0u, 1u,
  ${i<r.length-1} && lowest != NONE && highest - lowest > ${re}u
);`),{nodes:a,scaledPositions:c,exponentRange:l,precisionLimited:u}}function H(e,t){return Math.min(t+Number(t<e-1),256)}function oe(e,t){let{id:n,neighborCount:r,searchNeighborCount:i,positions:a,scaledPositions:o,offsets:s,neighbors:c,precisionLimited:l}=t,u=a.length,d=i>r,{nodes:f,createWordView:p,appendKernel:m}=_(e,n,I),h=p(`counts`,u+1),g=p(`dropped-slots`,u);if(m(`check-neighbor-boundary`,u+1,[{name:`positions`,view:a,type:`u32`,access:`read`},{name:`scaledPositions`,view:o,type:`u32`,access:`read`},b(`offsets`,s),b(`neighbors`,c),b(`counts`,h,`read_write`),b(`droppedSlots`,g,`read_write`),b(`precisionLimited`,l,`atomic`)],`if (index == ${u}u) {
  counts[countsOffset + index] = 0u;
  return;
}
let start = offsets[offsetsOffset + index];
let end = offsets[offsetsOffset + index + 1u];
let count = end - start;
counts[countsOffset + index] = min(count, ${r}u);
droppedSlots[droppedSlotsOffset + index] = NONE;
if (count ${d?`<=`:`<`} ${r}u) { return; }
let query = readScaledPoint(index);
var dropped = NONE;
${d?`
var furthestKey = 0u;
var boundaryKey = 0u;
// Search emits the row in ascending neighbor ID order, so the last equal key loses the tie.
for (var slot = start; slot < end; slot++) {
  let key = getSearchSquaredKey(query, readNeighbor(slot));
  if (key >= furthestKey) {
    boundaryKey = furthestKey;
    furthestKey = key;
    dropped = slot;
  } else {
    boundaryKey = max(boundaryKey, key);
  }
}
droppedSlots[droppedSlotsOffset + index] = dropped;
if (isBeyondSearchMargin(furthestKey, boundaryKey)) { return; }
`:``}
if (atomicLoad(&precisionLimited[precisionLimitedOffset]) != 0u) { return; }
// A close boundary (or k at the search limit) requires checking omitted rows. Only
// candidates whose rounded distance can cross the boundary need an exact comparison.
let originalQuery = getPointWords(index);
var worstKey = 0u;
var worstNeighbor = NONE;
var worstSquared: ForestSquaredDistance;
for (var slot = start; slot < end; slot++) {
  if (slot == dropped) { continue; }
  let neighbor = readNeighbor(slot);
  let key = getSearchSquaredKey(query, neighbor);
  if (isBeyondSearchMargin(worstKey, key)) { continue; }
  var squared = getForestSquaredDistance(originalQuery, getPointWords(neighbor));
  let comparison = compareForestSquaredDistances(&squared, &worstSquared);
  if (worstNeighbor == NONE || comparison >= 0i) {
    worstNeighbor = neighbor;
    worstKey = key;
    worstSquared = squared;
  }
}
for (var neighbor = 0u; neighbor < ${u}u; neighbor++) {
  if (neighbor == index || !isAdmittedNeighbor(neighbor) ||
      isBeyondSearchMargin(getSearchSquaredKey(query, neighbor), worstKey) ||
      isRetainedNeighbor(neighbor, start, end, dropped)) { continue; }
  var squared = getForestSquaredDistance(originalQuery, getPointWords(neighbor));
  let comparison = compareForestSquaredDistances(&squared, &worstSquared);
  if (comparison < 0i || (comparison == 0i && neighbor < worstNeighbor)) {
    atomicOr(&precisionLimited[precisionLimitedOffset], 1u);
    return;
  }
}`,`${S}
fn readNeighbor(slot: u32) -> u32 { return neighbors[neighborsOffset + slot]; }
fn readScaledPoint(point: u32) -> vec2<f32> {
  let word = scaledPositionsOffset + 2u * point;
  return bitcast<vec2<f32>>(vec2<u32>(scaledPositions[word], scaledPositions[word + 1u]));
}
fn isAdmittedNeighbor(point: u32) -> bool {
  // Coordinate scaling writes this sentinel to both words of every invalid row.
  return scaledPositions[scaledPositionsOffset + 2u * point] != 0x7fc00000u;
}
fn getSearchSquaredKey(query: vec2<f32>, neighbor: u32) -> u32 {
  let delta = readScaledPoint(neighbor) - query;
  return bitcast<u32>(delta.x * delta.x + delta.y * delta.y);
}
fn isBeyondSearchMargin(further: u32, nearer: u32) -> bool {
  // Within the admitted search exponent span, each nonzero delta and square is normal.
  // 32 ULPs covers both evaluations' subtraction, squaring, addition and possible fusion.
  return further > nearer + 32u;
}
fn isRetainedNeighbor(neighbor: u32, start: u32, end: u32, dropped: u32) -> bool {
  var low = start;
  var high = end;
  while (low < high) {
    let middle = low + (high - low) / 2u;
    if (readNeighbor(middle) < neighbor) { low = middle + 1u; }
    else { high = middle; }
  }
  return low < end && low != dropped && readNeighbor(low) == neighbor;
}`),!d)return{nodes:f,offsets:s};let v=p(`retained-offsets`,u+1);return f.push(...new T({id:`${n}-retained-scan`,input:h,output:v,mode:`exclusive`}).getCommandNodes(e)),{nodes:f,offsets:v,droppedSlots:g}}var U=`
fn getLowerEndpoint(endpointsKey: u32) -> u32 { return endpointsKey >> 16u; }
fn getHigherEndpoint(endpointsKey: u32) -> u32 { return endpointsKey & 0xffffu; }
`,W=`
${S}
${A}

fn getCoordinateValue(bits: u32) -> PlanarDistanceValue {
  let significand = f32(getWordSignificand(bits));
  let signedSignificand = select(significand, -significand, (bits & 0x80000000u) != 0u);
  return getPlanarDistanceValue(signedSignificand, i32(getWordExponent(bits)) - 149i);
}

fn estimatePointDistanceKey(firstWords: vec2<u32>, secondWords: vec2<u32>) -> u32 {
  let delta = PlanarDistanceVector(
    addPlanarDistanceValues(getCoordinateValue(firstWords.x), negatePlanarDistanceValue(getCoordinateValue(secondWords.x))),
    addPlanarDistanceValues(getCoordinateValue(firstWords.y), negatePlanarDistanceValue(getCoordinateValue(secondWords.y)))
  );
  let distanceValue = getPlanarDistanceVectorLength(delta);
  if (distanceValue.significand == 0.0) { return 0u; }
  if (distanceValue.exponent < -125i) {
    return u32(round(ldexp(distanceValue.significand, distanceValue.exponent + 149i)));
  }
  return bitcast<u32>(convertPlanarDistanceValue(distanceValue));
}

fn compareSquaredMidpoint(squared: ptr<function, ForestSquaredDistance>, lower: u32) -> i32 {
  // The float32 above lower is one ULP away, including across binade boundaries and at zero.
  let significand = 2u * getWordSignificand(lower) + 1u;
  var midpointSquared: ForestSquaredDistance;
  accumulateForestProduct(&midpointSquared, multiplyUint32Wide(significand, significand),
    2u * getWordExponent(lower), false);
  return compareForestSquaredDistances(squared, &midpointSquared);
}

fn getPointDistanceKey(first: u32, second: u32) -> u32 {
  let firstWords = getPointWords(first);
  let secondWords = getPointWords(second);
  if (all(firstWords == secondWords)) { return 0u; }
  var key = estimatePointDistanceKey(firstWords, secondWords);
  var squared = getForestSquaredDistance(firstWords, secondWords);
  while (key > 0u) {
    let comparison = compareSquaredMidpoint(&squared, key - 1u);
    if (comparison > 0i || (comparison == 0i && (key & 1u) == 0u)) { break; }
    key--;
  }
  loop {
    let comparison = compareSquaredMidpoint(&squared, key);
    if (comparison < 0i || (comparison == 0i && (key & 1u) == 0u)) { break; }
    key++;
  }
  return key;
}
`,G=`
fn getDistanceKey(bits: u32) -> u32 {
  return select(bits, 0u, bits == 0x80000000u);
}
`,K=R,se=k({mode:`knn`,bounds:[-K,-K,K,K],maximumDistance:2**63});function ce(e,n,r,i,a){let{nodes:o,createWordView:s,appendKernel:c}=_(e,n,I),l=Math.max(a,1),u=s(`endpoints`,l),d=s(`weight-keys`,l),f=s(`indices`,l),p=s(`invalid-count`,1),m=s(`candidate-overflow`,1),h,g,v=[b(`endpoints`,u,`read_write`),b(`weightKeys`,d,`read_write`),b(`indices`,f,`read_write`)],x=`
indices[indicesOffset + index] = index;
endpoints[endpointsOffset + index] = NONE;
weightKeys[weightKeysOffset + index] = NONE;
`,S=`endpoints[endpointsOffset + index] = (min(first, second) << 16u) | max(first, second);`;if(r.kind===`points`){let a=ae(e,`${n}-points`,r.positions,r.neighborCount);o.push(...a.nodes),h=a.exponentRange,g=a.precisionLimited;let u=H(i,r.neighborCount),d=i*u,f=s(`csr-offsets`,i+1),_=s(`csr-neighbors`,d),C=t(e,`${n}-csr-weights`,`float32`,d),w=t(e,`${n}-neighbor-parameters`,`float32`,12),T=new Uint32Array(se.buffer);c(`initialize-neighbor-parameters`,1,[b(`neighborParameters`,w,`read_write`)],Array.from(T,(e,t)=>`neighborParameters[neighborParametersOffset + ${t}u] = bitcast<f32>(${e}u);`).join(`
`)),o.push(...new y({id:`${n}-neighbors`,positions:a.scaledPositions,spatialContext:r.spatialContext,parameters:w,mode:`knn`,neighborCount:u,gridSize:V(i),searchStructure:`grid`,weightTransform:`binary`,output:{offsets:f,neighbors:_,weights:C,status:{overflow:m,invalidCount:p}}}).getCommandNodes(e));let E=r.neighborCount<i-1?oe(e,{id:`${n}-boundary`,neighborCount:r.neighborCount,searchNeighborCount:u,positions:r.positions,scaledPositions:a.scaledPositions,offsets:f,neighbors:_,precisionLimited:g}):{nodes:[],offsets:f};o.push(...E.nodes);let{offsets:O,droppedSlots:k}=E;c(`points-to-edge-keys`,l,[b(`offsets`,O),b(`neighbors`,_),...k?[b(`searchOffsets`,f),b(`droppedSlots`,k)]:[],{name:`positions`,view:r.positions,type:`u32`,access:`read`},...v],`${x}
if (index >= offsets[offsetsOffset + ${i}u]) { return; }
let first = upperBoundOffsets(1u, ${i}u, index) - 1u;
${k?`
let searchSlot = searchOffsets[searchOffsetsOffset + first] + index - offsets[offsetsOffset + first];
let source = searchSlot + u32(searchSlot >= droppedSlots[droppedSlotsOffset + first]);`:`let source = index;`}
let second = neighbors[neighborsOffset + source];
${S}
weightKeys[weightKeysOffset + index] = getPointDistanceKey(min(first, second), max(first, second));`,`${D(`offsets`)}${W}`)}else c(`clear-input-status`,1,[b(`invalidCount`,p,`read_write`),b(`candidateOverflow`,m,`read_write`)],`invalidCount[invalidCountOffset] = 0u; candidateOverflow[candidateOverflowOffset] = 0u;`),c(`edge-list-to-keys`,l,a===0?v:[...v,b(`inputEndpoints`,r.endpoints),{name:`inputWeights`,view:r.weights,type:`u32`,access:`read`},b(`invalidCount`,p,`atomic`)],a===0?x:`${x}
let first = inputEndpoints[inputEndpointsOffset + 2u * index];
let second = inputEndpoints[inputEndpointsOffset + 2u * index + 1u];
let weight = getDistanceKey(inputWeights[inputWeightsOffset + index]);
if (max(first, second) >= ${i}u || weight >= 0x7f800000u) {
  atomicAdd(&invalidCount[invalidCountOffset], 1u);
  return;
}
if (first == second) { return; }
${S}
weightKeys[weightKeysOffset + index] = weight;`,G);let C=O(e,{id:`${n}-rank`,operation:I,indices:f,indicesAreIdentity:!0,keys:[{view:d},{view:u}]});return o.push(...C.nodes),{nodes:o,candidateCount:l,endpoints:u,indices:f,invalidCount:p,candidateOverflow:m,exponentRange:h,precisionLimited:g,sortedIndices:C.sortedIndices,sortedWeights:C.sortedPrimaryKeys}}function le(e,t){let{id:n,vertexCount:r,maximumIterations:i,endpoints:a,sortedIndices:o,sortedWeights:s}=t,{nodes:c,createWordView:l,appendKernel:u}=_(e,n,I),d=o.length,f=l(`flags`,d),p=l(`components`,r),m=l(`best-edge`,r),h=l(`parents`,r),g=l(`grandparents`,r),v=l(`progress`,2),y=[b(`endpoints`,a),b(`sortedIndices`,o),b(`sortedWeights`,s),b(`component`,p)],S=`
let endpointsKey = endpoints[endpointsOffset + sortedIndices[sortedIndicesOffset + edgeRank]];
let first = component[componentOffset + getLowerEndpoint(endpointsKey)];
let second = component[componentOffset + getHigherEndpoint(endpointsKey)];
`,C=`
let edgeRank = index;
if (sortedWeights[sortedWeightsOffset + edgeRank] == NONE) { return; }
${S}
if (first == second) { return; }
`,w=[...y,b(`progress`,v,`atomic`)],T=`${C}\natomicOr(&progress[progressOffset], 1u);`;u(`initialize-components`,r,[b(`component`,p,`read_write`)],`component[componentOffset + index] = index;`),u(`initialize-flags`,d,[b(`flags`,f,`read_write`)],`flags[flagsOffset + index] = 0u;`),u(`initialize-progress`,1,[b(`progress`,v,`read_write`)],`progress[progressOffset] = 0u; progress[progressOffset + 1u] = 0u;`),u(`initial-crossing-edges`,d,w,T,U);let E=i>0?x(e,{id:`${n}-dispatch`,operation:I,shapes:[[d],[r]]}):void 0;for(let e=0;E&&e<i;e++){u(`gate-${e}`,1,[b(`progress`,v,`read_write`),E.binding],`if (progress[progressOffset] != 0u) {
  ${E.armWGSL}
  progress[progressOffset + 1u] = progress[progressOffset + 1u] + 1u;
} else {
  ${E.disarmWGSL}
}
progress[progressOffset] = 0u;`),u(`clear-choices-${e}`,r,[b(`bestEdge`,m,`read_write`)],`bestEdge[bestEdgeOffset + index] = NONE;`,``,E.getGate(1)),u(`choose-edges-${e}`,d,[...y,b(`bestEdge`,m,`atomic`)],`${C}
atomicMin(&bestEdge[bestEdgeOffset + first], edgeRank);
atomicMin(&bestEdge[bestEdgeOffset + second], edgeRank);`,U,E.getGate(0)),u(`hook-${e}`,r,[...y.filter(e=>e.name!==`sortedWeights`),b(`bestEdge`,m),b(`parentOut`,h,`read_write`),b(`flags`,f,`atomic`)],`var parent = index;
let edgeRank = bestEdge[bestEdgeOffset + index];
if (edgeRank != NONE) {
  ${S}
  parent = select(first, second, first == index);
  if (index < parent && bestEdge[bestEdgeOffset + parent] == edgeRank) { parent = index; }
  atomicOr(&flags[flagsOffset + edgeRank], 1u);
}
parentOut[parentOutOffset + index] = parent;`,U,E.getGate(1));let t=h,n=g,i=Math.max(0,Math.ceil(Math.log2(Math.ceil(r/2**e))));for(let a=0;a<i;a++)u(`jump-${e}-${a}`,r,[b(`parentIn`,t),b(`parentOut`,n,`read_write`)],`parentOut[parentOutOffset + index] = parentIn[parentInOffset + parentIn[parentInOffset + index]];`,``,E.getGate(1)),[t,n]=[n,t];u(`relabel-${e}`,r,[b(`parents`,t),b(`component`,p,`read_write`)],`component[componentOffset + index] = parents[parentsOffset + component[componentOffset + index]];`,``,E.getGate(1)),u(`crossing-edges-${e}`,d,w,T,U,E.getGate(0))}return{nodes:c,flags:f,progress:v}}function ue(e,t){let{id:n,vertexCount:r,maximumForestEdges:i,compactRanks:a,total:o,endpoints:s,sortedIndices:c,sortedWeights:l,parameters:u,clusterLabels:d}=t,f=r+i,{nodes:p,parents:m,createWordView:h,appendKernel:_,appendJumpNodes:v}=g(e,{id:n,operation:I,nodeCount:f,edgeCount:i,boundedSplicing:!0,edgeBindings:[b(`compactRanks`,a),b(`total`,o),b(`endpoints`,s),b(`sortedIndices`,c)],declarations:U,edgeBody:`if (index >= total[totalOffset]) { return; }
let node = ${r}u + index;
let rank = compactRanks[compactRanksOffset + index];
let endpointsKey = endpoints[endpointsOffset + sortedIndices[sortedIndicesOffset + rank]];
let firstEndpoint = getLowerEndpoint(endpointsKey);
let secondEndpoint = getHigherEndpoint(endpointsKey);`}),y=h(`selected-weight-keys`,i);_(`selected-weights`,y.length,[b(`compactRanks`,a),b(`total`,o),b(`sortedWeights`,l),b(`weights`,y,`read_write`)],`weights[weightsOffset + index] = NONE;
if (index < total[totalOffset]) {
  weights[weightsOffset + index] = sortedWeights[sortedWeightsOffset + compactRanks[compactRanksOffset + index]];
}`);let x=h(`cut-parents`,f),S=h(`least-vertex`,f),C=`
let parent = parents[parentsOffset + index];
var next = index;
if (parent != NONE && threshold <= 0x7f800000u) {
  if (weights[weightsOffset + parent - ${r}u] <= threshold) { next = parent; }
}
`;return _(`threshold-parents`,f,[{name:`parameters`,view:u,type:`u32`,access:`read`},b(`parents`,m),b(`weights`,y),b(`cutParents`,x,`read_write`),b(`leastVertex`,S,`read_write`)],`let threshold = getDistanceKey(parameters[parametersOffset]);
${C}
cutParents[cutParentsOffset + index] = next;
leastVertex[leastVertexOffset + index] = NONE;`,G),v(`threshold-root`,f,1,Math.ceil(Math.log2(f)),x,`let parent = table[tableOffset + index];
let grandparent = table[tableOffset + parent];
scratch[scratchOffset + index] = grandparent;
if (grandparent != parent) { atomicOr(&pending[pendingOffset], 1u); }`),_(`threshold-minimum`,r,[b(`cutParents`,x),b(`leastVertex`,S,`atomic`)],`atomicMin(&leastVertex[leastVertexOffset + cutParents[cutParentsOffset + index]], index);`),_(`threshold-labels`,r,[{name:`parameters`,view:u,type:`u32`,access:`read`},b(`cutParents`,x),b(`leastVertex`,S),b(`clusterLabels`,d,`read_write`)],`let threshold = getDistanceKey(parameters[parametersOffset]);
clusterLabels[clusterLabelsOffset + index] = select(
  NONE, leastVertex[leastVertexOffset + cutParents[cutParentsOffset + index]], threshold <= 0x7f800000u
);`,G),{nodes:p,nodeCount:f,parents:m}}var de=29,q=`
${j}
${w}
${C}

fn getLatticeCoordinate(bits: u32) -> i32 {
  let significand = getWordSignificand(bits);
  if (significand == 0u) { return 0i; }
  let shift = i32(getWordExponent(bits)) - i32(verificationState[verificationStateOffset + 3u]);
  var magnitude = significand;
  if (shift < 0i) { magnitude >>= u32(-shift); }
  else { magnitude <<= u32(shift); }
  return select(i32(magnitude), -i32(magnitude), (bits & 0x80000000u) != 0u);
}

fn getSquaredLatticeDistance(first: u32, second: u32) -> vec2<u32> {
  let firstWords = getPointWords(first);
  let secondWords = getPointWords(second);
  let deltaX = u32(abs(getLatticeCoordinate(firstWords.x) - getLatticeCoordinate(secondWords.x)));
  let deltaY = u32(abs(getLatticeCoordinate(firstWords.y) - getLatticeCoordinate(secondWords.y)));
  return addUint64(multiplyUint32Wide(deltaX, deltaX), multiplyUint32Wide(deltaY, deltaY));
}
`,J=`
fn readExactWeight(edge: u32) -> vec2<u32> {
  let word = exactKeysOffset + 2u * edge;
  return vec2<u32>(exactKeys[word], exactKeys[word + 1u]);
}
fn readRadiusSquared() -> vec2<u32> {
  return vec2<u32>(verificationState[verificationStateOffset + 1u], verificationState[verificationStateOffset + 2u]);
}
`;function fe(e,t){let{id:n,vertexCount:r,nodeCount:i,positions:a,parameters:o,parents:s,exponentRange:c,compactRanks:l,total:u,endpoints:d,sortedIndices:f,invalidCount:p}=t,{nodes:m,createWordView:h,appendKernel:g}=_(e,n,I),v=Math.max(1,Math.ceil(Math.log2(i))),y=Math.max(1,i-r),x=h(`exact-keys`,2*y),S=h(`ancestors`,i*v),C=h(`state`,5),T=h(`violation`,1),E=b(`verificationState`,C),D={name:`positions`,view:a,type:`u32`,access:`read`};g(`prepare-exact-radius`,1,[{name:`parameters`,view:o,type:`u32`,access:`read`},b(`exponentRange`,c),b(`invalidCount`,p),b(`verificationState`,C,`read_write`),b(`violation`,T,`read_write`)],`verificationState[verificationStateOffset] = 0u;
verificationState[verificationStateOffset + 4u] = 0u;
violation[violationOffset] = 0u;
let radiusBits = parameters[parametersOffset + 1u];
let radius = select(radiusBits, 0u, radiusBits == 0x80000000u);
let lowest = exponentRange[exponentRangeOffset];
let highest = exponentRange[exponentRangeOffset + 1u];
if (radius >= 0x7f800000u || invalidCount[invalidCountOffset] != 0u ||
    (lowest != NONE && highest - lowest > ${de}u)) { return; }
let quantum = select(lowest, 149u, lowest == NONE);
let radiusSquared = getRadiusSquared(radius, quantum);
verificationState[verificationStateOffset] = 1u;
verificationState[verificationStateOffset + 1u] = radiusSquared.x;
verificationState[verificationStateOffset + 2u] = radiusSquared.y;
verificationState[verificationStateOffset + 3u] = quantum;`,`${j}
${w}
fn getRadiusSquared(radius: u32, quantum: u32) -> vec2<u32> {
  let significand = getWordSignificand(radius);
  if (significand == 0u) { return vec2<u32>(0u); }
  let square = multiplyUint32Wide(significand, significand);
  let shift = 2i * (i32(getWordExponent(radius)) - i32(quantum));
  if (shift < 0i) { return shiftRightUint64(square, u32(-shift)); }
  let bitLength = select(32u - countLeadingZeros(square.y), 64u - countLeadingZeros(square.x), square.x != 0u);
  if (bitLength + u32(shift) > 64u) { return vec2<u32>(0xffffffffu); }
  return shiftLeftUint64(square, u32(shift));
}`),g(`exact-edge-keys`,y,[D,E,b(`total`,u),b(`compactRanks`,l),b(`sortedIndices`,f),b(`endpoints`,d),b(`exactKeys`,x,`read_write`)],`if (index >= total[totalOffset] || verificationState[verificationStateOffset] == 0u) { return; }
let rank = compactRanks[compactRanksOffset + index];
let endpointsKey = endpoints[endpointsOffset + sortedIndices[sortedIndicesOffset + rank]];
let squared = getSquaredLatticeDistance(getLowerEndpoint(endpointsKey), getHigherEndpoint(endpointsKey));
exactKeys[exactKeysOffset + 2u * index] = squared.x;
exactKeys[exactKeysOffset + 2u * index + 1u] = squared.y;`,`${q}${U}`),g(`check-exact-edge-order`,y,[E,b(`total`,u),b(`exactKeys`,x),b(`violation`,T,`atomic`)],`if (index == 0u || index >= total[totalOffset] || verificationState[verificationStateOffset] == 0u) { return; }
if (isLessUint64(readExactWeight(index), readExactWeight(index - 1u))) {
  atomicOr(&violation[violationOffset], 1u);
}`,`${j}${J}`),g(`check-radius-coverage`,1,[b(`verificationState`,C,`read_write`),b(`total`,u),b(`exactKeys`,x)],`if (verificationState[verificationStateOffset] == 0u) { return; }
let forestEdges = total[totalOffset];
var coversMaximum = true;
if (forestEdges > 0u) {
  coversMaximum = isLessOrEqualUint64(readExactWeight(forestEdges - 1u), readRadiusSquared());
}
verificationState[verificationStateOffset + 4u] = u32(coversMaximum);`,`${j}${J}`),g(`seed-ancestors`,i,[b(`parents`,s),b(`ancestors`,S,`read_write`)],`let parent = parents[parentsOffset + index];
ancestors[ancestorsOffset + index] = select(parent, index, parent == NONE);`);for(let e=1;e<v;e++){let t=i*(e-1),n=i*e;g(`lift-ancestors-${e}`,i,[b(`ancestors`,S,`read_write`)],`let previous = ancestors[ancestorsOffset + ${t}u + index];
ancestors[ancestorsOffset + ${n}u + index] =
  ancestors[ancestorsOffset + ${t}u + previous];`)}return g(`check-radius-cut`,r*r,[D,E,b(`ancestors`,S),b(`exactKeys`,x),b(`violation`,T,`atomic`)],`let first = index / ${r}u;
let second = index % ${r}u;
if (first >= second || verificationState[verificationStateOffset] == 0u || atomicLoad(&violation[violationOffset]) != 0u) { return; }
let squaredDistance = getSquaredLatticeDistance(first, second);
if (isLessOrEqualUint64(squaredDistance, readRadiusSquared()) &&
    getCutRoot(first, squaredDistance) != getCutRoot(second, squaredDistance)) {
  atomicOr(&violation[violationOffset], 1u);
}`,`${q}${J}
fn getCutRoot(vertex: u32, cutoff: vec2<u32>) -> u32 {
  var root = vertex;
  for (var remaining = ${v}u; remaining > 0u; remaining--) {
    let ancestor = ancestors[ancestorsOffset + (remaining - 1u) * ${i}u + root];
    if (ancestor >= ${r}u &&
        isLessOrEqualUint64(readExactWeight(ancestor - ${r}u), cutoff)) {
      root = ancestor;
    }
  }
  return root;
}`),{nodes:m,verificationState:C,violation:T}}function pe(e,t){let{id:n,input:r,output:i,parameters:a,vertexCount:o,edgeCount:s,maximumIterations:c}=t,{status:l}=i,u=ce(e,`${n}-candidates`,r,o,s),{candidateCount:d,endpoints:f,indices:p,sortedIndices:m,sortedWeights:h,invalidCount:g,candidateOverflow:v,exponentRange:y,precisionLimited:x}=u,S=le(e,{id:`${n}-boruvka`,vertexCount:o,maximumIterations:c,endpoints:f,sortedIndices:m,sortedWeights:h}),{nodes:C,createWordView:w,appendKernel:T}=_(e,n,I),D=w(`compact-ranks`,d),O=w(`forest-edge-total`,1);C.push(...u.nodes,...S.nodes,...new E({id:`${n}-compact-ranks`,input:p,flags:S.flags,output:D,count:O}).getCommandNodes(e));let k=ue(e,{id:`${n}-tree`,vertexCount:o,maximumForestEdges:Math.min(o-1,s),compactRanks:D,total:O,endpoints:f,sortedIndices:m,sortedWeights:h,parameters:a,clusterLabels:i.clusterLabels});C.push(...k.nodes);let A=i.ids.length,j=b(`total`,O),M={name:`parameters`,view:a,type:`u32`,access:`read`},N=[b(`progress`,S.progress),b(`invalidCount`,g),b(`candidateOverflow`,v)];if(T(`publish-counts`,1,[j,b(`count`,l.count,`read_write`),b(`requiredCount`,l.requiredCount,`read_write`),b(`overflow`,l.overflow,`read_write`),b(`componentCount`,l.componentCount,`read_write`)],`let forestEdges = total[totalOffset];
count[countOffset] = min(forestEdges, ${A}u);
requiredCount[requiredCountOffset] = forestEdges;
overflow[overflowOffset] = select(0u, 1u, forestEdges > ${A}u);
componentCount[componentCountOffset] = ${o}u - forestEdges;`),T(`publish-diagnostics`,1,[...N,b(`outIterationCount`,l.iterationCount,`read_write`),b(`outConverged`,l.converged,`read_write`),b(`outIterationLimitReached`,l.iterationLimitReached,`read_write`),b(`outInvalidCount`,l.invalidCount,`read_write`),b(`outCandidateOverflow`,l.candidateOverflow,`read_write`)],`outIterationCount[outIterationCountOffset] = progress[progressOffset + 1u];
outConverged[outConvergedOffset] = 1u - progress[progressOffset];
outIterationLimitReached[outIterationLimitReachedOffset] = progress[progressOffset];
outInvalidCount[outInvalidCountOffset] = invalidCount[invalidCountOffset];
outCandidateOverflow[outCandidateOverflowOffset] = candidateOverflow[candidateOverflowOffset];`),T(`publish-completeness`,1,[M,j,...N,...x?[b(`precisionLimited`,x)]:[],b(`complete`,l.complete,`read_write`)],`let admissible = getDistanceKey(parameters[parametersOffset]) <= 0x7f800000u;
complete[completeOffset] = select(0u, 1u,
  admissible && total[totalOffset] <= ${A}u && progress[progressOffset] == 0u &&
  invalidCount[invalidCountOffset] == 0u && candidateOverflow[candidateOverflowOffset] == 0u
  ${x?`&& precisionLimited[precisionLimitedOffset] == 0u`:``}
);`,G),A>0){let e=[j,b(`compactRanks`,D),b(`sortedWeights`,h)],t=`if (index >= total[totalOffset]) { return; }
let rank = compactRanks[compactRanksOffset + index];`;T(`publish-edges`,A,[...e,b(`sortedIndices`,m),b(`endpoints`,f),b(`outputIds`,i.ids,`read_write`),b(`outputEndpoints`,i.endpoints,`read_write`),{name:`outputWeights`,view:i.weights,type:`u32`,access:`read_write`}],`${t}
let source = sortedIndices[sortedIndicesOffset + rank];
let endpointsKey = endpoints[endpointsOffset + source];
outputIds[outputIdsOffset + index] = source;
outputEndpoints[outputEndpointsOffset + 2u * index] = getLowerEndpoint(endpointsKey);
outputEndpoints[outputEndpointsOffset + 2u * index + 1u] = getHigherEndpoint(endpointsKey);
outputWeights[outputWeightsOffset + index] = sortedWeights[sortedWeightsOffset + rank];`,U),T(`publish-persistence`,A,[...e,{name:`persistencePairs`,view:i.persistencePairs,type:`u32`,access:`read_write`}],`${t}
persistencePairs[persistencePairsOffset + 2u * index] = 0u;
persistencePairs[persistencePairsOffset + 2u * index + 1u] = sortedWeights[sortedWeightsOffset + rank];`)}let P=b(`approximation`,l.approximation,`read_write`);if(r.kind===`points`&&r.verification&&y){let{nodeCount:t,parents:i}=k,s=fe(e,{id:`${n}-verify`,vertexCount:o,nodeCount:t,positions:r.positions,parameters:a,parents:i,exponentRange:y,compactRanks:D,total:O,endpoints:f,sortedIndices:m,invalidCount:g});C.push(...s.nodes);let c=w(`verification-eligible`,1);T(`verification-eligibility`,1,[...N,b(`eligible`,c,`read_write`)],`eligible[eligibleOffset] = select(0u, 1u, progress[progressOffset] == 0u &&
  invalidCount[invalidCountOffset] == 0u && candidateOverflow[candidateOverflowOffset] == 0u);`),T(`publish-certificates`,1,[j,b(`verificationState`,s.verificationState),b(`eligible`,c),b(`violation`,s.violation),b(`cutPropertyVerified`,l.cutPropertyVerified,`read_write`),b(`euclideanVerified`,l.euclideanMinimumSpanningTreeVerified,`read_write`),P],`let cutVerified = verificationState[verificationStateOffset] != 0u &&
  eligible[eligibleOffset] != 0u && violation[violationOffset] == 0u;
let forestEdges = total[totalOffset];
let coversMaximum = verificationState[verificationStateOffset + 4u] != 0u;
let euclidean = cutVerified && forestEdges == ${o-1}u && coversMaximum;
cutPropertyVerified[cutPropertyVerifiedOffset] = select(0u, 1u, cutVerified);
euclideanVerified[euclideanVerifiedOffset] = select(0u, 1u, euclidean);
approximation[approximationOffset] = select(1u, 0u, euclidean);`)}else T(`publish-approximation`,1,[P],`approximation[approximationOffset] = ${+(r.kind===`points`)}u;`);return C}var Y=[`count`,`requiredCount`,`overflow`,`candidateOverflow`,`componentCount`,`invalidCount`,`iterationCount`,`converged`,`iterationLimitReached`,`approximation`,`complete`,`cutPropertyVerified`,`euclideanMinimumSpanningTreeVerified`],me=320,he=256,ge=6,_e=32,ve=class{id;estimatedCommandNodeCount;props;vertexCount;edgeCount;maximumIterations;constructor(t){let a=n(t,[`id`,`input`,`parameters`,`maximumIterations`,`output`]),o=a.id??`GPUPointMinimumSpanningForest`,p=a.input,g=p?.kind;e(o,g===`points`||g===`edges`,`input.kind must be 'points' or 'edges'`);let _=g===`points`?{kind:`points`,...n(p,[`positions`,`spatialContext`,`neighborCount`,`verification`])}:{kind:`edges`,...n(p,[`vertexCount`,`endpoints`,`weights`])};e(o,!!a.output,`output must contain the caller-owned result views`);let v=n(a.output,[`ids`,`endpoints`,`weights`,`persistencePairs`,`clusterLabels`,`status`]);e(o,!!v.status,`output.status must contain the named uint32 scalars`);let y=Object.freeze({...v,status:r(o,v.status,Y)});l(a.parameters,[`float32`],`${o} parameters`),s(o,`parameters`,a.parameters,2);let b,x,S=_.kind===`points`&&_.verification===`radius-cut`;_.kind===`points`?(l(_.positions,[`float32x2`],`${o} input.positions`),b=_.positions.length,c(o,`input.positions length`,b,1,L),c(o,`input.neighborCount`,_.neighborCount,1,256),e(o,_.verification===void 0||S,`input.verification must be omitted or 'radius-cut'`),S&&c(o,`input.positions length with radius-cut verification`,b,1,ne),e(o,_.spatialContext===void 0||_.spatialContext?.coordinateSpace===`planar`,`input.spatialContext.coordinateSpace must be 'planar'`),_.spatialContext=i(o,_.spatialContext,{coordinateSpaces:[`planar`],measure:`distance`}),_.neighborCount=Math.min(_.neighborCount,Math.max(1,b-1)),x=b*_.neighborCount):(b=_.vertexCount,c(o,`input.vertexCount`,b,1,L),l(_.endpoints,[`uint32x2`],`${o} input.endpoints`),l(_.weights,[`float32`],`${o} input.weights`),x=_.endpoints.length,s(o,`input.weights`,_.weights,x)),c(o,`input edge capacity`,x,0,te);let C=Math.ceil(Math.log2(b))+1,w=a.maximumIterations??C;c(o,`maximumIterations`,w,0,C),f(o,y);for(let e of[`endpoints`,`persistencePairs`,`weights`,`clusterLabels`])l(y[e],[{endpoints:`uint32x2`,persistencePairs:`float32x2`,weights:`float32`,clusterLabels:`uint32`}[e]],`${o} output.${e}`),s(o,`output.${e}`,y[e],e===`clusterLabels`?b:y.ids.length);for(let t of Y){let n=t===`cutPropertyVerified`||t===`euclideanMinimumSpanningTreeVerified`,r=y.status[t];n&&!S?e(o,r===void 0,`output.status.${t} requires input.verification 'radius-cut'`):(s(o,`output.status.${t}`,r,1),l(r,[`uint32`],`${o} output.status.${t}`))}let T=Object.freeze({...a,input:Object.freeze(_),output:y}),{inputs:E,outputs:D}=X(T);m(o,D),d(o,D,E),this.id=o,this.props=T,this.vertexCount=b,this.edgeCount=x,this.maximumIterations=w,this.estimatedCommandNodeCount=me+(_.kind===`points`?he:0)+w*(ge+C)+_e+2*h(2*b)+4*C,u(o,this.estimatedCommandNodeCount)}getCommandNodes(t){let{id:n,props:r,vertexCount:i,edgeCount:s,maximumIterations:c}=this,{inputs:l,outputs:u}=X(r),d={...l,...u};if(o(n,t,Object.values(d)),p(t,n,d),r.input.kind===`points`){let a=H(i,r.input.neighborCount),o=v({mode:`knn`,searchStructure:`grid`,targetRowCount:i,gridSize:V(i),neighborCount:a,includeInvalidCount:!0,distanceCapacity:i*a},t.device.limits);for(let t of o.constraints)e(n,t.satisfied,`input.positions kNN ${t.name} needs ${t.received} bytes; device limit ${t.maximum}`)}for(let[o,c]of[[`edge scratch`,Math.max(1,s)*4],[`merge tree child table`,(i+Math.min(i-1,s))*8],[`verification ancestor table`,r.input.kind===`points`&&r.input.verification?2*i*(Math.ceil(Math.log2(2*i))+1)*4:0]])a(t.device,n,o,c,`reduce the input size or neighborCount`),e(n,c<=t.device.limits.maxBufferSize,`${o} needs ${c} bytes; device maxBufferSize is ${t.device.limits.maxBufferSize}`);return pe(t,{...r,id:n,vertexCount:i,edgeCount:s,maximumIterations:c})}};function X(e){let{input:t,output:n,parameters:r}=e;return{inputs:{parameters:r,...t.kind===`points`?{"input.positions":t.positions}:{"input.endpoints":t.endpoints,"input.weights":t.weights}},outputs:{"output.ids":n.ids,"output.endpoints":n.endpoints,"output.weights":n.weights,"output.persistencePairs":n.persistencePairs,"output.clusterLabels":n.clusterLabels,...Object.fromEntries(Y.map(e=>[`output.status.${e}`,n.status[e]]))}}}var Z=[[-.53,-.17],[-.56,-.02],[-.48,.1],[-.35,.14],[-.32,-.09],[-.27,.04],[.26,-.12],[.29,.05],[.38,.17],[.53,.14],[.6,.01],[.5,-.13]],Q=P(F,`distanceThreshold`),$=.5,ye=M({parameters:F,rebuildOn:[`neighborCount`],caption:`Gray lines show the full forest. Colored points and links show the clusters at the distance cutoff.`,createInputs({world:e,pixelRows:t=540}){let n=Math.min(1,e.width/1.4),r=Float32Array.from(Z.flatMap(([t,r])=>[e.width/2+t*n,.5+r*n]));return{positions:r,anchor:[r[4],r[5]],symbolScale:Math.max(.4,t/540)}},build(e,t,n){let r=e.upload(`points`,`float32x2`,t.positions),i=r.length-1,a=e.allocate(`parameters`,`float32`,2),o=e.allocate(`endpoints`,`uint32x2`,i),s=e.allocate(`cluster-labels`,`uint32`,r.length),c=e.allocate(`count`,`uint32`,1),l=t=>e.allocate(t,`uint32`,1).view;e.graph.add(new ve({input:{kind:`points`,positions:r.view,neighborCount:n.neighborCount},parameters:a.view,output:{ids:e.allocate(`ids`,`uint32`,i).view,endpoints:o.view,weights:e.allocate(`weights`,`float32`,i).view,persistencePairs:e.allocate(`persistence-pairs`,`float32x2`,i).view,clusterLabels:s.view,status:{count:c.view,requiredCount:l(`required-count`),overflow:l(`overflow`),candidateOverflow:l(`candidate-overflow`),componentCount:l(`component-count`),invalidCount:l(`invalid-count`),iterationCount:l(`iteration-count`),converged:l(`converged`),iterationLimitReached:l(`iteration-limit-reached`),approximation:l(`approximation`),complete:l(`complete`)}}}));let u=e.allocate(`segments`,`float32x4`,i),d=e.allocate(`cluster-edges`,`uint32x2`,i);return ee(e,{id:`draw-forest-edges`,invocationCount:i,bindings:[{name:`points`,buffer:r,access:`read`},{name:`endpoints`,buffer:o,access:`read`},{name:`edgeCount`,buffer:c,access:`read`},{name:`clusterLabels`,buffer:s,access:`read`},{name:`segments`,buffer:u,access:`read_write`},{name:`clusterEdges`,buffer:d,access:`read_write`}],body:`
  // A zero-length segment draws nothing, including slots left over from a previous run.
  clusterEdges[clusterEdgesOffset + index] = vec2u(0u);
  if (index < edgeCount[edgeCountOffset]) {
    let endpointsRow = endpoints[endpointsOffset + index];
    segments[segmentsOffset + index] = vec4f(
      points[pointsOffset + endpointsRow.x], points[pointsOffset + endpointsRow.y]
    );
    let firstLabel = clusterLabels[clusterLabelsOffset + endpointsRow.x];
    let secondLabel = clusterLabels[clusterLabelsOffset + endpointsRow.y];
    if (firstLabel == secondLabel && firstLabel != 0xffffffffu) {
      clusterEdges[clusterEdgesOffset + index] = endpointsRow;
    }
  }`}),{outputs:{points:r,clusterLabels:s,clusterEdges:d,segments:u,count:c},update:e=>a.write(z({distanceThreshold:e.distanceThreshold}))}},interaction:{kind:`reach`,hint:`set cluster cutoff`,rest:({inputs:{anchor:e},toUnit:t})=>t([e[0]+Q.default/$,e[1]]),resolve(e,{inputs:{anchor:t},outputs:n,peek:r}){let i=N(Q,Math.hypot(e.x-t[0],e.y-t[1])*$),a=r(n.clusterLabels),o=a&&new Set(a).size;return{values:{distanceThreshold:i},glyphs:[{shape:`ring`,at:t,radius:i}],readout:`distanceThreshold ${i.toFixed(2)}${o===null?``:` · clusters ${o}`}`}}},draw:({inputs:{symbolScale:e},outputs:t})=>[{layer:`dots`,context:!0,positions:t.points,radius:5*e},{layer:`lines`,segments:t.segments,count:t.count,radius:4*e,alpha:.65},{layer:`segments`,nodes:t.points,edges:t.clusterEdges,values:t.clusterLabels,range:[0,1],radius:6*e},{layer:`dots`,positions:t.points,values:t.clusterLabels,range:[0,1],radius:11*e}]});export{ye as default};