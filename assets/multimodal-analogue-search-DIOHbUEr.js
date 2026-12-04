import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{C as t,N as n,O as r,P as i,_ as a,j as o,v as s,w as c,x as l}from"./gpu-contributor-utils-OuVhDNj4.js";import{t as u}from"./validate-writable-import-handles-G4nkyxoD.js";import{d,n as f,r as p}from"./construction-snapshot-DoJVhTks.js";import{a as m,i as h}from"./graph-chunk-dispatch-DLy3DHz3.js";import{a as g,b as _,v}from"./spatial-context-DmS4L1rK.js";import{t as y}from"./gpu-segmented-reduction-CKOHljCl.js";import{t as b}from"./gpu-sort-DJW-ayr2.js";import{t as x}from"./scaled-planar-distance-wgsl-BTfGg91B.js";import{t as S}from"./scaled-quotient-wgsl-UDyhQag6.js";import{p as C,r as w}from"./wgsl-common-BKrfDSni.js";import{d as T,s as E,u as D}from"./wgsl-kernel-nodes-fscJqtt3.js";import{t as O}from"./geodesic-wgsl-BfTTZBab.js";import{n as k}from"./define-run-CmSjKmXo.js";import{M as A,N as j}from"./pointer-overlay-BrluZLp7.js";import{n as M}from"./gather-45TOX1fq.js";import{Nr as N}from"./entry-preview-BpX85BBF.js";var P=65536,F=4096,I=1048576,L=67108864,R=2**-126;function z(e){return a(`GPUMultimodalAnalogueSearch`,`blockCount`,e,1,8),1+e}function B(t,n,r){let i=`GPUMultimodalAnalogueSearch`,a=z(n),o=r??new Float32Array(a);e(i,o.length>=a,`destination must hold at least ${a} float32 values`);let{weights:s,exclusionRadius:c=0}=t;e(i,s===void 0||s.length===n,`weights must have ${n} entries`);let u=[c,...Array.from({length:n},(e,t)=>s===void 0?1:s[t])];for(let[t,n]of u.entries()){let r=t===0?`exclusionRadius`:`weights[${t-1}]`;l(i,r,n,0),e(i,n===0||n>0&&Math.fround(n)>=R,`${r} must be zero or positive normal float32`)}return o.set(u),o}var V={...g,metricsByCoordinateSpace:{planar:[`native`],"longitude-latitude":[`great-circle`]},measure:`distance`},H=2**126;function U(t,n,i=256,o=8){e(t,Array.isArray(n),`blocks must be an array`);let s=n.length;a(t,`blocks length`,s,1,o);let c=0,l=Array.from({length:s},(r,o)=>{let s=n[o],l=`blocks[${o}]`;e(t,typeof s==`object`&&!!s,`${l} must be a block descriptor`);let u=f(s,[`columnCount`,`metric`]);return a(t,`${l}.columnCount`,u.columnCount,1,i),e(t,u.metric===`cosine`||u.metric===`euclidean`,`${l}.metric must be 'cosine' or 'euclidean'`),c+=u.columnCount,u});return r(t,`total blocks columnCount`,c,i),{blocks:Object.freeze(l),columnCount:c}}function W(e,t){let n=_(`${e} spatialContext`,t,V),r=n.coordinateSpace===`longitude-latitude`?v(n):void 0;return r!==void 0&&l(e,`spatialContext.sphereRadius`,r,R,H),{spatialContext:n,sphereRadius:r}}var G=`GPUMultimodalAnalogueSearch`,K=T,q=(e,t)=>T(e,t,`read_write`);function J(e){return`array<u32, ${e.length}>(${e.map(e=>`${e}u`).join(`, `)})`}function Y(e,t,n,r){let{rowCount:i,queryCount:a,pairCount:o,columnCount:s,blocks:c,standardizedColumns:l}=r,{queryIds:u,positions:f,parameters:p,mask:m,regionMask:h,blockMask:g,resultCapacity:_,output:v}=n,y=c.length,x=`
const ROW_COUNT: u32 = ${i}u;
const COLUMN_COUNT: u32 = ${s}u;
const BLOCK_COUNT: u32 = ${y}u;
const BLOCK_STARTS = ${J(c.map(e=>e.firstColumn))};
const BLOCK_ENDS = ${J(c.map(e=>e.endColumn))};
const BLOCK_IS_COSINE = ${J(c.map(e=>+(e.metric===`cosine`)))};
`,O=[],k=(n,r,i,a,o)=>{O.push(E(e,{id:`${t}-${n}`,operation:G,variant:n,invocationCount:r,bindings:i,declarations:a,body:o}))},A=(n,r,i)=>d(e,`${t}-${n}`,r,i),j=A(`block-validity`,`uint32`,i*y),M=A(`prepared-values`,`float32`,i*s);k(`prepare-blocks`,i*y,[K(`featureValues`,n.values),...g?[K(`blockMask`,g)]:[],q(`blockValidity`,j),q(`preparedValues`,M)],x+C+S,`
  let row = index % ROW_COUNT;
  let blockIndex = index / ROW_COUNT;
  let firstColumn = BLOCK_STARTS[blockIndex];
  let endColumn = BLOCK_ENDS[blockIndex];
  let rowStart = row * COLUMN_COUNT;
  let isCosine = BLOCK_IS_COSINE[blockIndex] != 0u;
  blockValidity[blockValidityOffset + index] = 0u;
  ${g?`if (blockMask[blockMaskOffset + row * BLOCK_COUNT + blockIndex] == 0u) { return; }`:``}
  var maximumMagnitude = 0.0;
  for (var column = firstColumn; column < endColumn; column++) {
    let value = featureValues[featureValuesOffset + rowStart + column];
    if (!isFiniteValue(value)) { return; }
    maximumMagnitude = max(maximumMagnitude, abs(value));
  }
  if (isCosine && maximumMagnitude == 0.0) {
    // No prepared values are needed for zero embeddings.
    blockValidity[blockValidityOffset + index] = 2u;
    return;
  }
  var norm = 1.0;
  if (isCosine) {
    var sumOfSquares = 0.0;
    for (var column = firstColumn; column < endColumn; column++) {
      let value = featureValues[featureValuesOffset + rowStart + column];
      let scaled = getScaledQuotient(value, maximumMagnitude, 1.0, 0);
      sumOfSquares += scaled * scaled;
    }
    norm = sqrt(sumOfSquares);
  }
  for (var column = firstColumn; column < endColumn; column++) {
    var value = featureValues[featureValuesOffset + rowStart + column];
    if (isCosine) { value = getScaledQuotient(value, maximumMagnitude, norm, 0); }
    preparedValues[preparedValuesOffset + rowStart + column] = value;
  }
  blockValidity[blockValidityOffset + index] = 1u;
`);let N=l.length?ne(e,t,r,M,j,k,O):void 0,P=c.map((e,t)=>`  usable = usable && isUsableParameter(parameters[parametersOffset + ${t+1}u]);`).join(`
`);k(`check-parameters`,1,[K(`parameters`,p),q(`completeStatus`,v.status.complete)],`
const MINIMUM_NORMAL: f32 = ${D(R)};
${C}
fn isUsableParameter(value: f32) -> bool {
  let isZero = (bitcast<u32>(value) & 0x7fffffffu) == 0u;
  return isZero || (isFiniteValue(value) && value >= MINIMUM_NORMAL);
}`,`
  let radius = parameters[parametersOffset];
  var usable = isUsableParameter(radius)${f?``:` && radius == 0.0`};
${P}
  completeStatus[completeStatusOffset] = select(0u, 1u, usable);
`);let F=A(`pair-scores`,`uint32`,o),I=A(`pair-ids`,`uint32`,o);k(`filter-pairs`,o,[K(`queries`,u),K(`completeStatus`,v.status.complete),...m?[K(`candidateMask`,m)]:[],...h?[K(`regionMask`,h)]:[],...f?[K(`positions`,f),K(`parameters`,p)]:[],q(`pairScores`,F),q(`pairIds`,I)],`const ROW_COUNT: u32 = ${i}u;
${f?ee(r.sphereRadius):``}`,`
  pairIds[pairIdsOffset + index] = index;
  pairScores[pairScoresOffset + index] = 0xffffffffu;
  if (completeStatus[completeStatusOffset] == 0u) { return; }
  let candidate = index % ROW_COUNT;
  let queryRow = queries[queriesOffset + index / ROW_COUNT];
  if (queryRow >= ROW_COUNT || queryRow == candidate) { return; }
  ${m?`if (candidateMask[candidateMaskOffset + candidate] == 0u) { return; }`:``}
  ${h?`if (regionMask[regionMaskOffset + index] == 0u) { return; }`:``}
  ${f?`
  let radius = parameters[parametersOffset];
  if (radius > 0.0 && !isOutsideRadius(queryRow, candidate, radius)) { return; }`:``}
  pairScores[pairScoresOffset + index] = 0u;
`);let L=[K(`preparedValues`,M),K(`blockValidity`,j),K(`parameters`,p),...N?[K(`columnStatistics`,N)]:[]],z=x+te(r);k(`score-pairs`,o,[...L,K(`queries`,u),q(`pairScores`,F),...N?[T(`completeStatus`,v.status.complete,`atomic`)]:[]],z,`
  let scoreIndex = pairScoresOffset + index;
  if (pairScores[scoreIndex] == MISSING_ID) { return; }
  pairScores[scoreIndex] = MISSING_ID;
  let candidate = index % ROW_COUNT;
  let queryRow = queries[queriesOffset + index / ROW_COUNT];
  let weights = getWeightNormalization(queryRow, candidate);
  if (weights.x == 0.0) { return; }
  var distance = 0.0;
  ${N?`var normUnderflow = false;`:``}
  for (var blockIndex = 0u; blockIndex < BLOCK_COUNT; blockIndex++) {
    let weight = getSharedWeight(queryRow, candidate, blockIndex);
    if (weight > 0.0) {
      let contribution = getContribution(queryRow, candidate, blockIndex, weight, weights);
      distance += contribution.value;
      ${N?`normUnderflow = normUnderflow || contribution.normUnderflow;`:``}
    }
  }
  ${N?`
  if (normUnderflow) { atomicStore(&completeStatus[completeStatusOffset], 0u); }`:``}
  if (isFiniteValue(distance)) {
    // Non-negative floats order by their bits. Clear the sign of zero for a single tie key.
    pairScores[scoreIndex] = bitcast<u32>(distance) & 0x7fffffffu;
  }
`);let B=A(`sorted-scores`,`uint32`,o),V=A(`sorted-pairs`,`uint32`,o);O.push(...new b({id:`${t}-sort-by-score`,keys:F,values:I,outputKeys:B,outputValues:V}).getCommandNodes(e));let H=V;if(a>1){let n=A(`query-keys`,`uint32`,o);H=A(`query-major-pairs`,`uint32`,o),k(`get-query-keys`,o,[K(`sortedPairs`,V),q(`queryKeys`,n)],`const ROW_COUNT: u32 = ${i}u;`,`queryKeys[queryKeysOffset + index] = sortedPairs[sortedPairsOffset + index] / ROW_COUNT;`),O.push(...new b({id:`${t}-group-by-query`,keys:n,values:V,outputKeys:B,outputValues:H,keyBits:Math.ceil(Math.log2(a))}).getCommandNodes(e))}let U=a*_,W=`const RESULT_CAPACITY: u32 = ${_}u;`;return k(`publish-results`,U,[K(`queryMajorPairs`,H),K(`pairScores`,F),q(`topIds`,v.topIds),q(`distances`,v.distances),q(`resultValidity`,v.validity),q(`counts`,v.counts)],`
const ROW_COUNT: u32 = ${i}u;
const MISSING_ID: u32 = 0xffffffffu;
${W}
${w}
fn getScoreKey(position: u32) -> u32 {
  let pairIndex = queryMajorPairs[queryMajorPairsOffset + position];
  return pairScores[pairScoresOffset + pairIndex];
}`,`
  let query = index / RESULT_CAPACITY;
  let rank = index % RESULT_CAPACITY;
  let position = query * ROW_COUNT + rank;
  let pairIndex = queryMajorPairs[queryMajorPairsOffset + position];
  let key = pairScores[pairScoresOffset + pairIndex];
  let valid = key != MISSING_ID;
  topIds[topIdsOffset + index] = select(MISSING_ID, pairIndex % ROW_COUNT, valid);
  distances[distancesOffset + index] = select(getNaN(), bitcast<f32>(key), valid);
  resultValidity[resultValidityOffset + index] = select(0u, 1u, valid);
  // A single invocation owns the count: rank zero if empty, otherwise the last filled rank.
  if (!valid) {
    if (rank == 0u) { counts[countsOffset + query] = 0u; }
  } else if (rank + 1u == RESULT_CAPACITY || getScoreKey(position + 1u) == MISSING_ID) {
    counts[countsOffset + query] = rank + 1u;
  }
`),k(`explain-results`,U,[...L,K(`queries`,u),K(`topIds`,v.topIds),q(`contributions`,v.contributions)],z+W+w,`
  let candidate = topIds[topIdsOffset + index];
  let queryRow = queries[queriesOffset + index / RESULT_CAPACITY];
  var weights = vec2f(0.0);
  if (candidate != MISSING_ID) { weights = getWeightNormalization(queryRow, candidate); }
  for (var blockIndex = 0u; blockIndex < BLOCK_COUNT; blockIndex++) {
    var contribution = getNaN();
    if (candidate != MISSING_ID) {
      let weight = getSharedWeight(queryRow, candidate, blockIndex);
      if (weight > 0.0) { contribution = getContribution(queryRow, candidate, blockIndex, weight, weights).value; }
    }
    contributions[contributionsOffset + index * BLOCK_COUNT + blockIndex] = contribution;
  }
`),O}function ee(e){let t=e===void 0;return`
${C}
${t?x:O}
fn getPosition(row: u32) -> vec2f {
  let start = positionsOffset + row * 2u;
  return vec2f(positions[start], positions[start + 1u]);
}
fn isOutsideRadius(queryRow: u32, candidate: u32, radius: f32) -> bool {
  let first = getPosition(queryRow);
  let second = getPosition(candidate);
  if (!isFiniteValue(first.x) || !isFiniteValue(first.y) ||
      !isFiniteValue(second.x) || !isFiniteValue(second.y)) { return false; }
  ${t?`
  let distance = getPlanarDistanceVectorLength(getPlanarDistanceVector(first, second));
  let limit = getPlanarDistanceValue(radius, 0);
  if (distance.significand == 0.0) { return false; }
  return distance.exponent > limit.exponent ||
    (distance.exponent == limit.exponent && distance.significand > limit.significand);
`:`
  if (abs(first.y) > 90.0 || abs(second.y) > 90.0) { return false; }
  return geodesicHaversineDistance(first, second, ${D(e)}) > radius;
`}
}
`}function te({blocks:e,standardizedColumns:t}){return`
const MISSING_ID: u32 = 0xffffffffu;
struct BlockDistance {
  value: f32,
  normUnderflow: bool,
}
${S}
${C}
${t.length?`
// Float32 bits of 2^-63, the square root of the smallest normal float32.
const MINIMUM_NORMAL_SQUARE_ROOT_BITS: u32 = 0x20000000u;
const BLOCK_STAT_STARTS = ${J(e.map(e=>e.firstStandardizedColumn))};
fn getStandardizedDifference(first: f32, second: f32, column: u32) -> f32 {
  let statisticsStart = columnStatisticsOffset + column * 2u;
  let scale = columnStatistics[statisticsStart];
  let deviation = columnStatistics[statisticsStart + 1u];
  if (deviation == 0.0) { return 0.0; }
  // Same-sign subtraction is safe even if the original values are near the float32 limit.
  if ((first < 0.0) == (second < 0.0)) {
    return getScaledQuotient(first - second, scale, deviation, 0);
  }
  let firstScaled = getScaledQuotient(first, scale, 1.0, 0);
  let secondScaled = getScaledQuotient(second, scale, 1.0, 0);
  return (firstScaled - secondScaled) / deviation;
}
`:``}
fn getBlockValidity(row: u32, blockIndex: u32) -> u32 {
  return blockValidity[blockValidityOffset + blockIndex * ROW_COUNT + row];
}
fn getSharedWeight(firstRow: u32, secondRow: u32, blockIndex: u32) -> f32 {
  let present = getBlockValidity(firstRow, blockIndex) != 0u && getBlockValidity(secondRow, blockIndex) != 0u;
  return select(0.0, parameters[parametersOffset + 1u + blockIndex], present);
}
fn getWeightNormalization(firstRow: u32, secondRow: u32) -> vec2f {
  var maximumWeight = 0.0;
  for (var blockIndex = 0u; blockIndex < BLOCK_COUNT; blockIndex++) {
    maximumWeight = max(maximumWeight, getSharedWeight(firstRow, secondRow, blockIndex));
  }
  var weightSum = 0.0;
  if (maximumWeight > 0.0) {
    for (var blockIndex = 0u; blockIndex < BLOCK_COUNT; blockIndex++) {
      weightSum += getScaledQuotient(getSharedWeight(firstRow, secondRow, blockIndex), maximumWeight, 1.0, 0);
    }
  }
  return vec2f(maximumWeight, weightSum);
}
fn getBlockDistance(firstRow: u32, secondRow: u32, blockIndex: u32) -> BlockDistance {
  let isCosine = BLOCK_IS_COSINE[blockIndex] != 0u;
  let firstValidity = getBlockValidity(firstRow, blockIndex);
  let secondValidity = getBlockValidity(secondRow, blockIndex);
  if (firstValidity == 2u || secondValidity == 2u) {
    return BlockDistance(select(1.0, 0.0, firstValidity == secondValidity), false);
  }
  let firstColumn = BLOCK_STARTS[blockIndex];
  let endColumn = BLOCK_ENDS[blockIndex];
  let firstStart = preparedValuesOffset + firstRow * COLUMN_COUNT;
  let secondStart = preparedValuesOffset + secondRow * COLUMN_COUNT;
  var sumOfSquares = 0.0;
  ${t.length?`var largestDifferenceBits = 0u;`:``}
  for (var column = firstColumn; column < endColumn; column++) {
    let first = preparedValues[firstStart + column];
    let second = preparedValues[secondStart + column];
    ${t.length?`
    var difference: f32;
    if (!isCosine) {
      let standardizedColumn = BLOCK_STAT_STARTS[blockIndex] + column - firstColumn;
      difference = getStandardizedDifference(first, second, standardizedColumn);
      largestDifferenceBits = max(largestDifferenceBits, bitcast<u32>(difference) & 0x7fffffffu);
    } else {
      difference = first - second;
    }`:`let difference = first - second;`}
    sumOfSquares += difference * difference;
  }
  // Half the squared chord distance between unit vectors equals one minus their dot product.
  if (isCosine) { return BlockDistance(min(2.0, 0.5 * sumOfSquares), false); }
  return BlockDistance(
    sqrt(sumOfSquares),
    ${t.length?`largestDifferenceBits != 0u && largestDifferenceBits < MINIMUM_NORMAL_SQUARE_ROOT_BITS`:`false`}
  );
}
fn getContribution(firstRow: u32, secondRow: u32, blockIndex: u32, weight: f32, normalization: vec2f) -> BlockDistance {
  let fraction = getScaledQuotient(weight, normalization.x, normalization.y, 0);
  let distance = getBlockDistance(firstRow, secondRow, blockIndex);
  return BlockDistance(fraction * distance.value, distance.normUnderflow);
}
`}function ne(e,t,n,r,i,a,o){let{rowCount:s,columnCount:c,blocks:l,standardizedColumns:u}=n,f=l.length,p=u.length,m=s*p,h=(n,r,i)=>d(e,`${t}-${n}`,r,i),g=h(`column-offsets`,`uint32`,p+1),_=h(`block-offsets`,`uint32`,f+1);a(`set-statistic-offsets`,Math.max(p,f)+1,[q(`columnOffsets`,g),q(`blockOffsets`,_)],``,`
  let start = index * ${s}u;
  if (index <= ${p}u) { columnOffsets[columnOffsetsOffset + index] = start; }
  if (index <= ${f}u) { blockOffsets[blockOffsetsOffset + index] = start; }
`);let v=h(`block-counts`,`uint32`,f);o.push(...new y({id:`${t}-count-valid-blocks`,input:i,output:v,segmentOffsets:_,operation:`sum`}).getCommandNodes(e));let b=h(`minimum-terms`,`float32`,m),x=h(`maximum-terms`,`float32`,m),C=h(`minima`,`float32`,p),w=h(`maxima`,`float32`,p),T=h(`sums`,`float32`,p),E=h(`squared-sums`,`float32`,p),D=h(`column-statistics`,`float32`,p*2),O=`
const ROW_COUNT: u32 = ${s}u;
const COLUMN_COUNT: u32 = ${c}u;
const SOURCE_COLUMNS = ${J(u.map(e=>e.column))};
const COLUMN_BLOCKS = ${J(u.map(e=>e.block))};
`,k=`
  let column = index / ROW_COUNT;
  let row = index % ROW_COUNT;
  let blockIndex = COLUMN_BLOCKS[column];
  let usable = blockValidity[blockValidityOffset + blockIndex * ROW_COUNT + row] != 0u;
`,A=`preparedValues[preparedValuesOffset + row * COLUMN_COUNT + SOURCE_COLUMNS[column]]`;a(`prepare-extrema`,m,[K(`preparedValues`,r),K(`blockValidity`,i),q(`minimumTerms`,b),q(`maximumTerms`,x)],O,`
  ${k}
  var minimumValue = 3.402823466e+38;
  var maximumValue = -3.402823466e+38;
  if (usable) {
    minimumValue = ${A};
    maximumValue = minimumValue;
  }
  minimumTerms[minimumTermsOffset + index] = minimumValue;
  maximumTerms[maximumTermsOffset + index] = maximumValue;
`);let j=(n,r,i,a)=>{o.push(...new y({id:`${t}-${n}`,input:r,output:i,segmentOffsets:g,operation:a}).getCommandNodes(e))};j(`reduce-minimum`,b,C,`min`),j(`reduce-maximum`,x,w,`max`);let M=[K(`minima`,C),K(`maxima`,w)],N=`
fn getColumnRange(column: u32) -> vec2f {
  let lower = minima[minimaOffset + column];
  let upper = maxima[maximaOffset + column];
  let origin = select(0.0, lower, (lower < 0.0) == (upper < 0.0));
  return vec2f(origin, max(abs(lower - origin), abs(upper - origin)));
}
`,P=b;a(`normalize-columns`,m,[K(`preparedValues`,r),K(`blockValidity`,i),...M,q(`normalized`,P)],O+N+S,`
  ${k}
  var value = 0.0;
  if (usable) {
    let bounds = getColumnRange(column);
    if (bounds.y > 0.0) { value = getScaledQuotient(${A} - bounds.x, bounds.y, 1.0, 0); }
  }
  normalized[normalizedOffset + index] = value;
`),j(`reduce-column-sum`,P,T,`sum`);let F=x;return a(`center-columns`,m,[K(`normalized`,P),K(`blockValidity`,i),K(`blockCounts`,v),K(`columnSums`,T),q(`squaredTerms`,F)],O,`
  ${k}
  var squared = 0.0;
  if (usable) {
    let count = blockCounts[blockCountsOffset + blockIndex];
    let mean = columnSums[columnSumsOffset + column] / f32(count);
    let difference = normalized[normalizedOffset + index] - mean;
    squared = difference * difference;
  }
  squaredTerms[squaredTermsOffset + index] = squared;
`),j(`reduce-column-squared-sum`,F,E,`sum`),a(`finish-column-statistics`,p,[...M,K(`blockCounts`,v),K(`squaredSums`,E),q(`columnStatistics`,D)],O+N,`
  let count = blockCounts[blockCountsOffset + COLUMN_BLOCKS[index]];
  let bounds = getColumnRange(index);
  let start = columnStatisticsOffset + index * 2u;
  columnStatistics[start] = bounds.y;
  columnStatistics[start + 1u] = sqrt(squaredSums[squaredSumsOffset + index] / f32(max(count, 1u)));
`),D}var re=128,ie=17;function X(e,t,r,i,a){o(r,[i],{id:e,contributor:G},t),n(e,t,r,a)}var ae=class{id;estimatedCommandNodeCount;props;shape;constructor(t){let n=f(t,[`id`,`values`,`blocks`,`queryIds`,`blockMask`,`mask`,`regionMask`,`positions`,`spatialContext`,`parameters`,`resultCapacity`,`maximumPairCount`,`output`]),l=n.id??`multimodal-analogue-search`,d={id:l,contributor:G};this.id=l;let{blocks:m,columnCount:g}=U(l,n.blocks),_=m.length,v=0,y=[],b=m.map((e,t)=>{let n=v,r=y.length;if(v+=e.columnCount,e.metric===`euclidean`)for(let e=n;e<v;e++)y.push({column:e,block:t});return{...e,firstColumn:n,endColumn:v,firstStandardizedColumn:r}});o(n.values,[`float32`],d,`values`);let x=n.values.length/g;e(l,Number.isInteger(x),`values length must be a multiple of the total columnCount (${g})`),a(l,`values rowCount`,x,1,P),o(n.queryIds,[`uint32`],d,`queryIds`);let S=n.queryIds.length;a(l,`queryIds length`,S,1,F);let C=x*S;a(l,`maximumPairCount`,n.maximumPairCount,1,I),r(l,`values rowCount times queryIds length (maximumPairCount)`,C,n.maximumPairCount),r(l,`values rowCount times queryIds length times total columnCount`,C*g,L),a(l,`resultCapacity`,n.resultCapacity,1,Math.min(x,256)),n.blockMask!==void 0&&X(l,`blockMask`,n.blockMask,`uint32`,x*_),n.mask!==void 0&&X(l,`mask`,n.mask,`uint32`,x),n.regionMask!==void 0&&X(l,`regionMask`,n.regionMask,`uint32`,C),n.positions!==void 0&&X(l,`positions`,n.positions,`float32x2`,x),X(l,`parameters`,n.parameters,`float32`,z(_));let{spatialContext:w,sphereRadius:T}=W(l,n.spatialContext);e(l,n.output!==null&&typeof n.output==`object`,`output must be a port map`);let E=f(n.output,[`topIds`,`distances`,`validity`,`counts`,`contributions`,`status`]);e(l,E.status!==null&&typeof E.status==`object`,`output.status must declare complete`);let D={...E,status:p(l,E.status,[`complete`])},O=S*n.resultCapacity;X(l,`output.topIds`,D.topIds,`uint32`,O),X(l,`output.distances`,D.distances,`float32`,O),X(l,`output.validity`,D.validity,`uint32`,O),X(l,`output.counts`,D.counts,`uint32`,S),X(l,`output.contributions`,D.contributions,`float32`,O*_),X(l,`output.status.complete`,D.status.complete,`uint32`,1);let k={"output.topIds":D.topIds,"output.distances":D.distances,"output.validity":D.validity,"output.counts":D.counts,"output.contributions":D.contributions,"output.status.complete":D.status.complete},A={values:n.values,queryIds:n.queryIds,blockMask:n.blockMask,mask:n.mask,regionMask:n.regionMask,positions:n.positions,parameters:n.parameters};h(l,k,{separateDispatches:!0}),h(l,{"output.topIds":D.topIds,"output.distances":D.distances,"output.validity":D.validity,"output.counts":D.counts},{strictAlignedBindings:!0}),i(l,{"output.contributions":D.contributions},{"output.topIds":D.topIds}),c(l,k,A),u(l,k,A),this.props={...n,output:D,spatialContext:w,blocks:b},this.shape={rowCount:x,queryCount:S,pairCount:C,columnCount:g,blocks:b,standardizedColumns:y,sphereRadius:T},this.estimatedCommandNodeCount=ie+(S>1?2:1)*re,s(l,this.estimatedCommandNodeCount)}getCommandNodes(e){let{id:n,props:i,shape:a}=this,o=4+Number(!!i.mask)+Number(!!i.regionMask)+(i.positions?2:0),s=a.standardizedColumns.length?7:6;r(n,`storage bindings per shader stage`,Math.max(o,s),e.device.limits.maxStorageBuffersPerShaderStage),m(e,n,{values:i.values,queryIds:i.queryIds,mask:i.mask,regionMask:i.regionMask,blockMask:i.blockMask,positions:i.positions,parameters:i.parameters,"output.topIds":i.output.topIds,"output.distances":i.output.distances,"output.validity":i.output.validity,"output.counts":i.output.counts,"output.contributions":i.output.contributions,"output.status.complete":i.output.status.complete});for(let[i,o,s]of[[`feature scratch`,a.rowCount*a.columnCount,`reduce values rowCount or blocks columnCount`],[`pair and sort scratch`,a.pairCount,`reduce values rowCount or queryIds length`],[`statistics scratch`,Math.max(a.standardizedColumns.length*2,a.blocks.length+1),`reduce blocks columnCount or length`]]){let a=o*4;t(e.device,n,i,a,s),r(n,`${i} byteLength`,a,e.device.limits.maxBufferSize)}return Y(e,n,i,a)}},Z=[{columnCount:2,metric:`cosine`},{columnCount:1,metric:`euclidean`},{columnCount:1,metric:`euclidean`}],oe=4,Q=48,$=8,se=19,ce=k({parameters:N,caption:`Synthetic places. The strongest colors mark the closest matches in feature space. The ring excludes nearby places.`,createInputs({random:e,world:t,pixelRows:n=540}){let r=new Float32Array(96),i=new Float32Array(192),a=new Uint32Array(Z.length*Q).fill(1);for(let n=0;n<Q;n++){let o=n%8,s=Math.floor(n/8);r.set([t.width*(.1+.8*(o+.25*e())/7.25),.18+.67*(s+.25*e())/5.25],2*n);let c=2*Math.PI*((2*o+s)%7)/7;i.set([Math.cos(c),Math.sin(c),o+e(),s+e()],oe*n),n%7==0&&(a[n*Z.length+2]=0)}return{positions:r,values:i,blockMask:a,matchRadius:n*.035,index:j(r),queryIds:Uint32Array.of(se)}},build(e,t){let n=e.upload(`positions`,`float32x2`,t.positions),r=e.upload(`query-ids`,`uint32`,t.queryIds),i=e.allocate(`parameters`,`float32`,z(Z.length)),a=e.allocate(`top-ids`,`uint32`,$),o=e.allocate(`distances`,`float32`,$),s=e.allocate(`contributions`,`float32`,$*Z.length),c=e.allocate(`counts`,`uint32`,1);return e.graph.add(new ae({values:e.upload(`values`,`float32`,t.values).view,blockMask:e.upload(`block-mask`,`uint32`,t.blockMask).view,blocks:Z,positions:n.view,queryIds:r.view,parameters:i.view,resultCapacity:$,maximumPairCount:Q,output:{topIds:a.view,distances:o.view,contributions:s.view,counts:c.view,validity:e.allocate(`validity`,`uint32`,$).view,status:{complete:e.allocate(`complete`,`uint32`,1).view}}})),{outputs:{positions:n,distances:o,contributions:s,counts:c,matches:M(e,a,n,`matches`)},update(e){r.write(t.queryIds),i.write(B({exclusionRadius:e.exclusionRadius,weights:[e[`weights[0]`],1,1]},Z.length))}}},interaction:{kind:`place`,hint:`pick a place`,rest:({inputs:e,toUnit:t})=>t([e.positions[38],e.positions[39]]),resolve(e,{inputs:t,outputs:n,values:r,peek:i}){let a=t.queryIds[0],o=A(t.index,e.x,e.y,a);t.queryIds[0]=o;let s=[t.positions[o*2],t.positions[o*2+1]],c=i(n.counts)?.[0],l=i(n.contributions)?.subarray(0,Z.length),u=c&&l?` · best match terms (embedding / morphology / indicator) ${Array.from(l,e=>Number.isFinite(e)?e.toFixed(2):`—`).join(` / `)}`:``;return{rerun:o!==a,glyphs:[{shape:`crosshair`,at:s},...r.exclusionRadius>0?[{shape:`ring`,at:s,radius:r.exclusionRadius}]:[]],readout:`place ${o+1} · ${c??`…`} matches${u}`}}},draw:({inputs:e,outputs:t})=>[{layer:`dots`,context:!0,positions:t.positions,radius:3.5},{layer:`dots`,positions:t.matches,values:t.distances,radius:e.matchRadius,ramp:`sequential`,range:[2,0]}]});export{ce as default};