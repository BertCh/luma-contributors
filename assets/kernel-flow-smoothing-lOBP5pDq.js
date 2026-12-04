import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{d as t,n,r}from"./construction-snapshot-DoJVhTks.js";import{a as i,o as a,s as o}from"./network-view-utils-Byx8CXxa.js";import{a as s,b as c,h as l}from"./spatial-context-DmS4L1rK.js";import{N as u,O as d,_ as f,j as p,v as m,x as h}from"./gpu-contributor-utils-OuVhDNj4.js";import{c as g,d as _,m as v,s as y,t as b}from"./wgsl-kernel-nodes-fscJqtt3.js";import{o as x}from"./movement-common-CynR-2Ys.js";import{t as S}from"./gpu-segmented-sort-Ts6e2qA_.js";import{i as C,r as w}from"./radiation-flow-model-nodes-D4OKAtOH.js";import{n as T}from"./define-run-CmSjKmXo.js";import{n as E,r as D,t as O}from"./tract-flows-DfuhIN4X.js";import{t as k}from"./zone-kernels-CW3nkx96.js";import{kp as A}from"./entry-preview-BpX85BBF.js";var j=2048;Math.ceil(j/256);var M=10,N=`
const WORD_COUNT: u32 = ${M}u;
alias ExactSum = array<u32, ${M}>;

fn addTermLimb(total: ptr<function, ExactSum>, firstWord: u32, value: u32, subtract: bool) {
  var addend = value;
  for (var word = firstWord; word < WORD_COUNT && addend != 0u; word++) {
    let previous = (*total)[word];
    let result = select(previous + addend, previous - addend, subtract);
    (*total)[word] = result;
    addend = u32(select(result < previous, previous < addend, subtract));
  }
}

fn addFiniteTerm(total: ptr<function, ExactSum>, bits: u32) {
  let magnitude = bits & 0x7fffffffu;
  let exponent = magnitude >> 23u;
  let significand = (magnitude & 0x7fffffu) | select(0u, 0x800000u, exponent != 0u);
  let shift = max(exponent, 1u) - 1u;
  let word = shift / 32u;
  let offset = shift % 32u;
  let subtract = bits >> 31u != 0u;
  addTermLimb(total, word, significand << offset, subtract);
  if (offset != 0u) {
    addTermLimb(total, word + 1u, significand >> (32u - offset), subtract);
  }
}

fn addFlowSmoothingTerm(total: ptr<function, ExactSum>, bits: u32) -> u32 {
  let magnitude = bits & 0x7fffffffu;
  if (magnitude == 0u) { return 0u; }
  if (magnitude > 0x7f800000u) { return 4u; }
  if (magnitude == 0x7f800000u) { return 1u << (bits >> 31u); }
  addFiniteTerm(total, bits);
  return 0u;
}
`,P=`
override ZONE_COUNT: u32;
override BLOCK_COUNT: u32;
const BLOCK_WIDTH: u32 = 256u;
const MAXIMUM_DISTANCE_KEY: u32 = 0x7f800000u;
const NO_RADIUS: u32 = 0xffffffffu;
const SUMMARY_WORD_COUNT: u32 = 11u;
${N}

fn meetsNeighborhoodSize(total: ptr<function, ExactSum>, flags: u32, sizeBits: u32) -> bool {
  let sizeMagnitude = sizeBits & 0x7fffffffu;
  if (sizeMagnitude > 0x7f800000u || flags >= 3u) { return false; }
  if (flags == 1u) { return true; }
  if (sizeMagnitude == 0x7f800000u) { return sizeBits >> 31u != 0u; }
  return flags == 0u && ((*total)[WORD_COUNT - 1u] >> 31u) == 0u;
}

fn readLocationWeight(rank: u32) -> u32 {
  let zone = sortedDestinations[sortedDestinationsOffset + rank];
  return locationWeights[locationWeightsOffset + zone];
}
`,ee=`
  let rowStart = (index / BLOCK_COUNT) * ZONE_COUNT;
  let firstRank = rowStart + (index % BLOCK_COUNT) * BLOCK_WIDTH;
  let end = min(firstRank + BLOCK_WIDTH, rowStart + ZONE_COUNT);
  var total: ExactSum;
  var flags = 0u;
  for (var step = 0u; step < BLOCK_WIDTH; step++) {
    let rank = firstRank + step;
    if (rank >= end || sortedDistances[sortedDistancesOffset + rank] > MAXIMUM_DISTANCE_KEY) {
      break;
    }
    flags |= addFlowSmoothingTerm(&total, readLocationWeight(rank));
  }
  let summaryStart = summariesOffset + index * SUMMARY_WORD_COUNT;
  for (var word = 0u; word < WORD_COUNT; word++) {
    summaries[summaryStart + word] = total[word];
  }
  summaries[summaryStart + WORD_COUNT] = flags;
`,F=`
  let blockIndex = index % BLOCK_COUNT;
  let firstBlock = index - blockIndex;
  let rowStart = (index / BLOCK_COUNT) * ZONE_COUNT;
  let rowEnd = rowStart + ZONE_COUNT;
  let firstRank = rowStart + blockIndex * BLOCK_WIDTH;
  let end = min(firstRank + BLOCK_WIDTH, rowEnd);
  let sizeBits = parameters[parametersOffset];
  var total: ExactSum;
  var flags = 0u;
  if ((sizeBits & 0x7fffffffu) < 0x7f800000u) {
    addFiniteTerm(&total, sizeBits ^ 0x80000000u);
  }
  // Add the exact totals of earlier blocks, including a partial tie crossing this block's start.
  for (var earlier = 0u; earlier < 8u; earlier++) {
    if (earlier >= blockIndex) { break; }
    let summaryStart = summariesOffset + (firstBlock + earlier) * SUMMARY_WORD_COUNT;
    flags |= summaries[summaryStart + WORD_COUNT];
    var carry = 0u;
    for (var word = 0u; word < WORD_COUNT; word++) {
      let previous = total[word];
      let combined = previous + summaries[summaryStart + word];
      let result = combined + carry;
      total[word] = result;
      carry = u32(combined < previous || result < combined);
    }
  }
  var best = NO_RADIUS;
  var farthest = 0u;
  for (var step = 0u; step < BLOCK_WIDTH; step++) {
    let rank = firstRank + step;
    if (rank >= end) { break; }
    let distanceKey = sortedDistances[sortedDistancesOffset + rank];
    if (distanceKey > MAXIMUM_DISTANCE_KEY) { break; }
    farthest = distanceKey;
    flags |= addFlowSmoothingTerm(&total, readLocationWeight(rank));
    // Test only full shells. Looking one key into the next block is safe within the origin row.
    if (best == NO_RADIUS &&
        (rank + 1u == rowEnd || sortedDistances[sortedDistancesOffset + rank + 1u] != distanceKey) &&
        meetsNeighborhoodSize(&total, flags, sizeBits)) {
      best = distanceKey;
    }
  }
  candidates[candidatesOffset + index * 2u] = best;
  candidates[candidatesOffset + index * 2u + 1u] = farthest;
`;function I(e){return`
  const MAXIMUM_FLOAT: f32 = 0x1.fffffep127;
  // A power of two preserves large significands and leaves room for ${2**(e-1)} terms.
  const SCALE_DOWN: f32 = 0x1p-${e};
  const SCALE_UP: f32 = 0x1p${e};
  const SCALED_LIMIT: f32 = MAXIMUM_FLOAT * SCALE_DOWN;`}var L=`      // Weights are at most one. Overflow requires a large same-sign weighted addition.
      if (valueScale == 1.0 && max(abs(sum), abs(value)) >= 0x1p127) {
        let weightedValue = weight * value;
        let largerMagnitude = max(abs(sum), abs(weightedValue));
        let sameSign = (sum > 0.0 && weightedValue > 0.0) ||
          (sum < 0.0 && weightedValue < 0.0);
        // Subtracting the larger magnitude from the limit is exact in this range.
        // Include equality to cover rounding if the multiply and add are fused.
        if (sameSign && largerMagnitude >= 0x1p127 && largerMagnitude <= MAXIMUM_FLOAT &&
            min(abs(sum), abs(weightedValue)) >= MAXIMUM_FLOAT - largerMagnitude) {
          valueScale = SCALE_DOWN;
          sum = sum * valueScale;
        }
      }
      if (valueScale == 1.0) {
        sum = sum + weight * value;
      } else {
        sum = sum + weight * (value * valueScale);
        // Once the numerator fits again, keep subsequent small terms at full precision.
        if (abs(sum) <= SCALED_LIMIT) {
          sum = sum * SCALE_UP;
          valueScale = 1.0;
        }
      }`,R=`  var mean = sum / total;
  if (valueScale != 1.0 && (bitcast<u32>(mean) & 0x7fffffffu) < 0x7f800000u) {
    // Rounding in the quotient can overshoot the largest representable finite mean.
    mean = clamp(mean, -SCALED_LIMIT, SCALED_LIMIT) * SCALE_UP;
  }`,z=`
  let zone = index / BLOCK_COUNT;
  let blockStart = (index % BLOCK_COUNT) * BLOCK_WIDTH;
  let blockEnd = min(blockStart + BLOCK_WIDTH, ZONE_COUNT);
  let weightRow = kernelWeightsOffset + zone * ZONE_COUNT;
  var first = blockEnd;
  var end = blockEnd;
  for (var step = 0u; step < BLOCK_WIDTH; step++) {
    let neighbour = blockStart + step;
    if (neighbour >= blockEnd) { break; }
    if (kernelWeights[weightRow + neighbour] != 0.0) {
      first = neighbour;
      end = neighbour + 1u;
      break;
    }
  }
  // Search backwards only to the first hit. Empty blocks retain first == end.
  for (var step = 0u; step < BLOCK_WIDTH; step++) {
    let neighbour = blockEnd - 1u - step;
    if (neighbour <= first) { break; }
    if (kernelWeights[weightRow + neighbour] != 0.0) {
      end = neighbour + 1u;
      break;
    }
  }
  support[supportOffset + index * 2u] = first;
  support[supportOffset + index * 2u + 1u] = end;
`,B=`
override FIRST_ORIGIN: u32;
override BLOCK: u32;
const MEAN_STATE_WORD_COUNT: u32 = 12u;
${N}

fn getFlowMeanBits(sum: ptr<function, ExactSum>, denominator: f32, flags: u32) -> u32 {
  let denominatorBits = bitcast<u32>(denominator) & 0x7fffffffu;
  if (denominatorBits == 0u || denominatorBits >= 0x7f800000u || flags >= 3u) {
    return 0x7fc00000u;
  }
  if (flags != 0u) { return select(0x7f800000u, 0xff800000u, flags == 2u); }

  let sign = (*sum)[WORD_COUNT - 1u] & 0x80000000u;
  if (sign != 0u) {
    var carry = 1u;
    for (var word = 0u; word < WORD_COUNT; word++) {
      let inverted = ~(*sum)[word];
      let magnitude = inverted + carry;
      (*sum)[word] = magnitude;
      carry = u32(magnitude < inverted);
    }
  }
  var upperWord = WORD_COUNT;
  for (var remaining = WORD_COUNT; remaining > 0u; remaining--) {
    if ((*sum)[remaining - 1u] != 0u) {
      upperWord = remaining - 1u;
      break;
    }
  }
  if (upperWord == WORD_COUNT) { return 0u; }

  // Normalize before converting so even a numerator outside float32 range can be divided.
  let leading = firstLeadingBit((*sum)[upperWord]);
  let leftShift = 31u - leading;
  var normalized = (*sum)[upperWord] << leftShift;
  var wholeLowerWords = upperWord;
  var sticky = false;
  if (leftShift != 0u && upperWord > 0u) {
    wholeLowerWords = upperWord - 1u;
    let lower = (*sum)[wholeLowerWords];
    normalized |= lower >> (32u - leftShift);
    sticky = (lower << leftShift) != 0u;
  }
  for (var word = 0u; word < WORD_COUNT; word++) {
    if (word >= wholeLowerWords || sticky) { break; }
    sticky = (*sum)[word] != 0u;
  }
  let leadingSignificand = normalized >> 8u;
  let roundingBits = normalized & 255u;
  let roundedSignificand = leadingSignificand +
    u32(roundingBits > 128u || (roundingBits == 128u && (sticky || (leadingSignificand & 1u) != 0u)));
  let quotient = frexp((f32(roundedSignificand) * 0x1p-24) / denominator);
  let exponent = i32(upperWord * 32u + leading) - 148 + quotient.exp;
  let fraction = bitcast<u32>(quotient.fract) & 0x7fffffu;
  // The mathematical mean lies within the finite input range. Clamp a rounded overshoot.
  if (exponent > 128) { return sign | 0x7f7fffffu; }
  if (exponent >= -125) { return sign | (u32(exponent + 126) << 23u) | fraction; }
  if (exponent < -149) { return sign; }
  // Pack subnormals explicitly; ordinary f32 arithmetic can flush their result to zero.
  let significand = fraction | 0x800000u;
  let shift = u32(-125 - exponent);
  let rounded = significand >> shift;
  let halfway = 1u << (shift - 1u);
  let remainder = significand & ((1u << shift) - 1u);
  return sign | (rounded + u32(remainder > halfway || (remainder == halfway && (rounded & 1u) != 0u)));
}
`;function V(e){let t=e===`origins`;return`
  let localOrigin = index / ZONE_COUNT;
  let destination = index % ZONE_COUNT;
  let weightZone = ${t?`FIRST_ORIGIN + localOrigin`:`destination`};
  let weightRow = kernelWeightsOffset + weightZone * ZONE_COUNT;
  let supportWord = supportOffset + (weightZone * BLOCK_COUNT + BLOCK) * 2u;
  let first = support[supportWord];
  let end = support[supportWord + 1u];
  let stateWord = meanStateOffset + index * MEAN_STATE_WORD_COUNT;
  var sum: ExactSum;
  var denominator = 0.0;
  var flags = 0u;
  if (BLOCK != 0u) {
    for (var word = 0u; word < WORD_COUNT; word++) {
      sum[word] = meanState[stateWord + word];
    }
    flags = meanState[stateWord + WORD_COUNT];
    denominator = bitcast<f32>(meanState[stateWord + WORD_COUNT + 1u]);
  }
  for (var step = 0u; step < BLOCK_WIDTH; step++) {
    let neighbour = first + step;
    if (neighbour >= end) { break; }
    let weight = kernelWeights[weightRow + neighbour];
    denominator += weight;
    if (weight != 0.0) {
      let valueBits = values[valuesOffset + ${t?`neighbour * ZONE_COUNT + destination`:`localOrigin * ZONE_COUNT + neighbour`}];
      // A unit weight preserves the input word. A nonzero Gaussian leaves the class and sign
      // of NaN and infinity unchanged, so no floating-point multiplication is needed for them.
      var termBits = valueBits;
      if (weight != 1.0 && (valueBits & 0x7fffffffu) < 0x7f800000u) {
        termBits = bitcast<u32>(weight * bitcast<f32>(valueBits));
      }
      flags |= addFlowSmoothingTerm(&sum, termBits);
    }
  }
  if (BLOCK + 1u == BLOCK_COUNT) {
    means[meansOffset + ${t?`index`:`FIRST_ORIGIN * ZONE_COUNT + index`}] = getFlowMeanBits(&sum, denominator, flags);
  } else {
    for (var word = 0u; word < WORD_COUNT; word++) {
      meanState[stateWord + word] = sum[word];
    }
    meanState[stateWord + WORD_COUNT] = flags;
    meanState[stateWord + WORD_COUNT + 1u] = bitcast<u32>(denominator);
  }
`}var H=64,U=6,W=Uint32Array.BYTES_PER_ELEMENT;function G(e){let t=Math.min(H,e),n=t*e,r=Math.ceil(e/256),i=t*r,a=Math.ceil(Math.log2(e/256));return{zoneCount:e,tileOriginCount:t,tilePairCount:n,blockCount:r,tileBlockCount:i,commandNodeCount:1+Math.ceil(e/t)*(12+a+2*r),scratchByteLengths:{"zoneCount-derived tile distance keys":n*W,"zoneCount-derived tile distance zone IDs":n*W,"zoneCount-derived exact block totals":i*11*W,"zoneCount-derived tile radius candidates":i*2*W,"zoneCount-derived weight support":e*r*2*W,"zoneCount-derived tile weighted state":n*12*W,"zoneCount-derived tile origin means":n*W}}}function K(e,t,n,r,i){let{limits:a}=e.device;d(t,`flows and output required storage bindings`,Math.max(U,r),a.maxStorageBuffersPerShaderStage),d(t,`zoneCount-derived local sort workgroup storage bytes`,512*W,a.maxComputeWorkgroupStorageSize),d(t,`zoneCount-derived dense buffer byteLength`,n.zoneCount**2*W,a.maxBufferSize);let o=n.tileOriginCount*Math.ceil(n.zoneCount/256)*256;v(e,{id:`${t} zoneCount-derived local sort`,operation:t,bindings:[],invocationCount:o,workgroupSize:256});let s=Math.max(n.zoneCount**2,i);v(e,{id:`${t} zoneCount-derived dispatch`,operation:t,bindings:[],invocationCount:s,workgroupSize:g(s)})}function q(e,t){let n=[];for(let r=0;r<t;r++)for(let t=0;t<e;t+=256){let i=r*e+t;n.push({keysOffset:i,valuesOffset:i,outputKeysOffset:i,outputValuesOffset:i,length:Math.min(256,e-t)})}return n}function J(e,n){let{id:r,operation:i,plan:a,positions:o,locationWeights:s,parameters:c,radii:l,distanceSource:u}=n,{zoneCount:d,tileOriginCount:f,tilePairCount:p,blockCount:m,tileBlockCount:h}=a,g=t(e,`${r}-radius-summaries`,`uint32`,h*11),v=t(e,`${r}-radius-candidates`,`uint32x2`,h),b=n=>({distances:t(e,`${r}-distance-keys-${n}`,`uint32`,p),destinations:t(e,`${r}-distance-zones-${n}`,`uint32`,p)}),x=b(0),T=b(1),E=[],D={ZONE_COUNT:d,BLOCK_COUNT:m};for(let t=0;t<d;t+=f){let n=`${r}-radius-tile-${t}`,a=Math.min(f,d-t),p=a*d,h=a*m;E.push(y(e,{id:`${n}-keys`,operation:i,variant:`tiled-distance-keys`,invocationCount:p,constants:{ZONE_COUNT:d,FIRST_ORIGIN:t},bindings:[_(`positions`,o),_(`distances`,x.distances,`read_write`),_(`destinations`,x.destinations,`read_write`)],declarations:`${u}
override ZONE_COUNT: u32;
override FIRST_ORIGIN: u32;`,body:`
  let origin = FIRST_ORIGIN + index / ZONE_COUNT;
  let destination = index % ZONE_COUNT;
  let distanceKey = bitcast<u32>(rowDistance(origin, destination)) & 0x7fffffffu;
  // Nonnegative distances sort in unsigned bit order; either zero maps to the same key.
  distances[distancesOffset + index] = distanceKey;
  destinations[destinationsOffset + index] = destination;`}),...new S({id:`${n}-local-sort`,keys:x.distances,values:x.destinations,outputKeys:T.distances,outputValues:T.destinations,segments:q(d,a)}).getCommandNodes(e));let b=T,O=x;for(let t=256;t<d;t*=2)E.push(y(e,{id:`${n}-merge-${t}`,operation:i,variant:`tiled-distance-merge`,invocationCount:p,constants:{ZONE_COUNT:d,RUN_WIDTH:t},bindings:[_(`sortedDistances`,b.distances),_(`sortedDestinations`,b.destinations),_(`mergedDistances`,O.distances,`read_write`),_(`mergedDestinations`,O.destinations,`read_write`)],declarations:C,body:w})),[b,O]=[O,b];let k=[_(`sortedDistances`,b.distances),_(`sortedDestinations`,b.destinations),{name:`locationWeights`,view:s,type:`u32`,access:`read`}];E.push(y(e,{id:`${n}-summaries`,operation:i,variant:`tiled-radius-summaries`,invocationCount:h,constants:D,bindings:[...k,_(`summaries`,g,`read_write`)],declarations:P,body:ee}),y(e,{id:`${n}-first-shells`,operation:i,variant:`tiled-radius-candidates`,invocationCount:h,constants:D,bindings:[...k,{name:`parameters`,view:c,type:`u32`,access:`read`},_(`summaries`,g),_(`candidates`,v,`read_write`)],declarations:P,body:F}),y(e,{id:`${n}-publish`,operation:i,variant:`tiled-radius-publish`,invocationCount:a,constants:{BLOCK_COUNT:m,FIRST_ORIGIN:t},bindings:[_(`candidates`,v),_(`radii`,l,`read_write`)],declarations:`override BLOCK_COUNT: u32;
override FIRST_ORIGIN: u32;`,body:`
  var best = 0xffffffffu;
  var farthest = 0u;
  for (var blockIndex = 0u; blockIndex < 8u; blockIndex++) {
    if (blockIndex >= BLOCK_COUNT) { break; }
    let word = candidatesOffset + (index * BLOCK_COUNT + blockIndex) * 2u;
    best = min(best, candidates[word]);
    farthest = max(farthest, candidates[word + 1u]);
  }
  radii[radiiOffset + FIRST_ORIGIN + index] = bitcast<f32>(select(best, farthest, best == 0xffffffffu));`}))}return E}function Y(e,n){let{id:r,operation:i,plan:a,kernelWeights:o,matrix:s,smoothed:c}=n,{zoneCount:l,tileOriginCount:u,tilePairCount:d,blockCount:f}=a,p=t(e,`${r}-weight-support`,`uint32x2`,l*f),m=t(e,`${r}-tile-weighted-state`,`uint32`,d*12),h=t(e,`${r}-tile-origin-means`,`float32`,d),g=`
override ZONE_COUNT: u32;
override BLOCK_COUNT: u32;
const BLOCK_WIDTH: u32 = 256u;`,v={ZONE_COUNT:l,BLOCK_COUNT:f},b=_(`kernelWeights`,o),x=[y(e,{id:`${r}-tiled-weight-support`,operation:i,variant:`tiled-weight-support`,invocationCount:l*f,constants:v,bindings:[b,_(`support`,p,`read_write`)],declarations:g,body:z})];for(let t=0;t<l;t+=u){let n=Math.min(u,l-t);for(let a of[`origins`,`destinations`]){let o=a===`origins`,u=[b,_(`support`,p),{name:`values`,view:o?s:h,type:`u32`,access:`read`},_(`meanState`,m,`read_write`),{name:`means`,view:o?h:c,type:`u32`,access:`read_write`}];for(let o=0;o<f;o++)x.push(y(e,{id:`${r}-mean-tile-${t}-${a}-${o}`,operation:i,variant:`tiled-${a}`,invocationCount:n*l,constants:{...v,FIRST_ORIGIN:t,BLOCK:o},bindings:u,declarations:`${g}
${B}`,body:V(a)}))}}return x}var X=`GPUKernelFlowSmoothing`,Z=`
fn addWeight(total: ptr<function, array<u32, 9>>, magnitude: u32) {
  let exponent = magnitude >> 23u;
  let significand = (magnitude & 0x7fffffu) | select(0u, 0x800000u, exponent != 0u);
  let shift = max(exponent, 1u) - 1u;
  let word = shift / 32u;
  let offset = shift % 32u;
  let low = significand << offset;
  let high = select(0u, significand >> ((32u - offset) % 32u), offset != 0u);
  let previousLow = (*total)[word];
  (*total)[word] = previousLow + low;
  var addend = high + u32((*total)[word] < previousLow);
  for (var nextWord = word + 1u; nextWord < 9u && addend != 0u; nextWord++) {
    let previous = (*total)[nextWord];
    (*total)[nextWord] = previous + addend;
    addend = u32((*total)[nextWord] < previous);
  }
}

fn meetsExactSize(center: u32, radius: f32, sizeBits: u32, approximateResult: bool) -> bool {
  let sizeMagnitude = sizeBits & 0x7fffffffu;
  if (sizeMagnitude >= 0x7f800000u) { return approximateResult; }
  var positive: array<u32, 9>;
  var negative: array<u32, 9>;
  // Compare sum(weights) - size to zero.
  if (sizeBits >> 31u == 0u) {
    addWeight(&negative, sizeMagnitude);
  } else {
    addWeight(&positive, sizeMagnitude);
  }
  for (var zone = 0u; zone < ZONE_COUNT; zone++) {
    if (rowDistance(center, zone) <= radius) {
      let bits = locationWeights[locationWeightsOffset + zone];
      let magnitude = bits & 0x7fffffffu;
      if (magnitude >= 0x7f800000u) { return approximateResult; }
      if (bits >> 31u == 0u) {
        addWeight(&positive, magnitude);
      } else {
        addWeight(&negative, magnitude);
      }
    }
  }
  for (var remaining = 9u; remaining > 0u; remaining--) {
    let word = remaining - 1u;
    if (positive[word] != negative[word]) { return positive[word] > negative[word]; }
  }
  return true;
}
`;function Q(e,t,n){return`${I(11)}
  let origin = index / ZONE_COUNT;
  let destination = index % ZONE_COUNT;
  var sum = 0.0;
  var total = 0.0;
  var valueScale = 1.0;
  for (var neighbour = 0u; neighbour < ZONE_COUNT; neighbour = neighbour + 1u) {
    let weight = kernelWeights[kernelWeightsOffset + ${e} * ZONE_COUNT + neighbour];
    total = total + weight;
    if (weight != 0.0) {
      let value = ${t};
${L}
    }
  }
${R}
  ${n} = mean;`}var te=1024,ne=j;function re(e,t=new Float32Array(4)){if(t.length<4)throw Error(`${X} parameter target must hold 4 elements`);let n=e.bandwidthRatio??.5;return h(X,`neighborhoodSize`,e.neighborhoodSize),h(X,`bandwidthRatio`,n,Number.MIN_VALUE),t.set([e.neighborhoodSize,n,0,0]),t}var ie=class{id;zoneCount;spatialContext;estimatedCommandNodeCount;props;tiledPlan;constructor(t){let n=ae(t),r=n.id??`kernel-flow-smoothing`;this.spatialContext=c(r,n.spatialContext,s),p(n.positions,[`float32x2`],`${r} positions`),this.zoneCount=n.positions.length,f(r,`zoneCount`,this.zoneCount,1),d(r,`zoneCount`,this.zoneCount,ne),p(n.locationWeights,[`float32`],`${r} locationWeights`),u(r,`locationWeights`,n.locationWeights,this.zoneCount),p(n.parameters,[`float32`],`${r} parameters`),e(r,n.parameters.length>=4,`parameters must contain 4 float32 rows`);let{flows:a,output:l}=n,h=this.zoneCount*this.zoneCount;if(a.kind===`matrix`)p(a.matrix,[`float32`],`${r} flows.matrix`),u(r,`flows.matrix`,a.matrix,h);else{e(r,a.kind===`pairs`,`flows.kind must be 'matrix' or 'pairs'`),p(a.originZoneIds,[`uint32`],`${r} flows.originZoneIds`),p(a.destinationZoneIds,[`uint32`],`${r} flows.destinationZoneIds`),p(a.weights,[`float32`],`${r} flows.weights`),e(r,a.status!==null&&typeof a.status==`object`||a.completeness===`known-complete`,`flows requires producer status or completeness: 'known-complete' with count`),e(r,a.completeness===void 0||a.completeness===`known-complete`,`flows.completeness must be 'known-complete'`),e(r,!a.status||a.completeness===void 0&&a.count===void 0,`flows.status must not conflict with imported counts or completeness`),a.status!==void 0&&(e(r,a.status!==null&&typeof a.status==`object`,`flows.status must be a producer status object with count and overflow views`),e(r,!!(a.status?.count&&a.status?.overflow),`flows.status requires count and overflow views`),e(r,a.status?.completeness===void 0||a.status.completeness===`no-candidate-loss`,`flows.status.completeness must be 'no-candidate-loss'`));for(let[t,n]of $(a)){let i=a.status?`flows.status.${t}`:`flows.count`;p(n,[`uint32`],{id:r,contributor:X},i),a.status?u(r,i,n,1):e(r,n.length>=1,`flows.count must have at least 1 uint32 row`)}u(r,`flows.destinationZoneIds`,a.destinationZoneIds,a.originZoneIds.length),u(r,`flows.weights`,a.weights,a.originZoneIds.length),e(r,!!(a.status?.count??a.count),`flows.count must have at least 1 uint32 row`)}p(l.smoothed,[`float32`],`${r} output.smoothed`),u(r,`output.smoothed`,l.smoothed,h),l.radii&&(p(l.radii,[`float32`],`${r} output.radii`),u(r,`output.radii`,l.radii,this.zoneCount)),l.status&&(p(l.status.complete,[`uint32`],`${r} output.status.complete`),u(r,`output.status.complete`,l.status.complete,1)),o(r,{...n.output,status:void 0,complete:l.status?.complete},[]),i(r,[l.smoothed,l.radii,l.status?.complete],[n.positions,n.locationWeights,n.parameters,...a.kind===`matrix`?[a.matrix]:[a.originZoneIds,a.destinationZoneIds,a.weights,...$(a).map(([,e])=>e)]]);let g=this.zoneCount>te?G(this.zoneCount):void 0,_=(g?.commandNodeCount??3)+1+(a.kind===`pairs`?2:0)+Number(!!l.status||a.kind===`pairs`);m(r,_),this.estimatedCommandNodeCount=_,this.tiledPlan=g,this.id=r,this.props=Object.freeze({...n,...n.spatialContext?{spatialContext:this.spatialContext}:{}})}getCommandNodes(e){let{id:n,props:r,zoneCount:i,tiledPlan:o}=this,{flows:s,output:c}=r;a(n,e,[r.positions,r.locationWeights,r.parameters,c.smoothed,c.radii,c.status?.complete,...s.kind===`matrix`?[s.matrix]:[s.originZoneIds,s.destinationZoneIds,s.weights,...$(s).map(([,e])=>e)]],{radii:i*4,kernelWeights:i*i*4,denseMatrix:s.kind===`pairs`?i*i*4:4,...o?.scratchByteLengths??{rowSmoothed:i*i*4}});let u=i*i;o&&K(e,n,o,(s.kind===`pairs`?$(s).length:0)+1,s.kind===`pairs`?s.originZoneIds.length:0);let d=c.radii??t(e,`${n}-radii`,`float32`,i),f=t(e,`${n}-kernel`,`float32`,u),p=o?void 0:t(e,`${n}-rows`,`float32`,u),m=[],h;s.kind===`matrix`?h=s.matrix:(h=t(e,`${n}-dense`,`float32`,u),m.push(b(e,{id:`${n}-dense-reset`,operation:X,view:h,type:`f32`,value:`0.0`}),y(e,{id:`${n}-dense-scatter`,operation:X,variant:`scatter`,invocationCount:s.originZoneIds.length,bindings:[{name:`originZoneIds`,view:s.originZoneIds,type:`u32`,access:`read`},{name:`destinationZoneIds`,view:s.destinationZoneIds,type:`u32`,access:`read`},{name:`weights`,view:s.weights,type:`f32`,access:`read`},{name:`pairCount`,view:s.status?.count??s.count,type:`u32`,access:`read`},{name:`dense`,view:h,type:`f32`,access:`read_write`}],body:`
  let origin = originZoneIds[originZoneIdsOffset + index];
  let destination = destinationZoneIds[destinationZoneIdsOffset + index];
  let weight = weights[weightsOffset + index];
  let isFinite = (bitcast<u32>(weight) & 0x7f800000u) != 0x7f800000u;
  if (index < pairCount[pairCountOffset] && origin < ${i}u && destination < ${i}u) {
    dense[denseOffset + origin * ${i}u + destination] = select(0.0, weight, isFinite);
  }`})));let g=x(l(this.spatialContext));o?m.push(...J(e,{id:n,operation:X,plan:o,positions:r.positions,locationWeights:r.locationWeights,parameters:r.parameters,radii:d,distanceSource:g})):m.push(y(e,{id:`${n}-radii`,operation:X,variant:`radii`,invocationCount:i,bindings:[{name:`positions`,view:r.positions,type:`f32`,access:`read`},{name:`locationWeights`,view:r.locationWeights,type:`u32`,access:`read`},{name:`parameters`,view:r.parameters,type:`u32`,access:`read`},{name:`radii`,view:d,type:`f32`,access:`read_write`}],declarations:`${g}
const ZONE_COUNT: u32 = ${i}u;
${Z}`,body:`
  let sizeBits = parameters[parametersOffset];
  let size = bitcast<f32>(sizeBits);
  var best = -1.0;
  var farthest = 0.0;
  for (var candidate = 0u; candidate < ZONE_COUNT; candidate = candidate + 1u) {
    let radius = rowDistance(index, candidate);
    farthest = max(farthest, radius);
    if (best >= 0.0 && radius >= best) { continue; }
    var weight = 0.0;
    var absoluteWeight = 0.0;
    var needsExactSum = false;
    for (var zone = 0u; zone < ZONE_COUNT; zone = zone + 1u) {
      if (rowDistance(index, zone) <= radius) {
        let bits = locationWeights[locationWeightsOffset + zone];
        let magnitude = bits & 0x7fffffffu;
        if (magnitude > bitcast<u32>(0x1p127 / f32(ZONE_COUNT)) && magnitude < 0x7f800000u) {
          needsExactSum = true;
          break;
        }
        let value = bitcast<f32>(bits);
        weight = weight + value;
        absoluteWeight = absoluteWeight + abs(value);
      }
    }
    // Allow for accumulated rounding, the rounded comparison difference and subnormal flushing.
    // Halve the distance to the threshold and the bound so the difference cannot overflow.
    let roundingBound = f32(ZONE_COUNT) * (0x1p-22 * absoluteWeight + 0x1p-125);
    var meetsSize = weight >= size;
    if (needsExactSum || abs(0.5 * weight - 0.5 * size) <= 0.5 * roundingBound) {
      meetsSize = meetsExactSize(index, radius, sizeBits, meetsSize);
    }
    if (meetsSize && (best < 0.0 || radius < best)) {
      best = radius;
    }
  }
  radii[radiiOffset + index] = select(farthest, best, best >= 0.0);`})),m.push(y(e,{id:`${n}-kernel`,operation:X,variant:`weights`,invocationCount:u,bindings:[{name:`positions`,view:r.positions,type:`f32`,access:`read`},{name:`parameters`,view:r.parameters,type:`f32`,access:`read`},{name:`radii`,view:d,type:`f32`,access:`read`},{name:`kernelWeights`,view:f,type:`f32`,access:`read_write`}],declarations:`${g}
const ZONE_COUNT: u32 = ${i}u;
const RADIUS_MEMBERSHIP_MARGIN: f32 = 1.000001;`,body:`
  let zone = index / ZONE_COUNT;
  let neighbour = index % ZONE_COUNT;
  let distance = rowDistance(zone, neighbour);
  let radius = radii[radiiOffset + zone];
  let sigma = radius * parameters[parametersOffset + 1u];
  var weight = 0.0;
  // The radius is a distance the radii kernel computed in another pipeline. A compiler may round
  // the same expression differently there (fused multiply-add), so the zone that defines the
  // radius is admitted with a margin of a few rounding steps instead of an exact comparison.
  // The zone itself (and any coincident zone) has weight one before any division: a tiny
  // positive sigma can square to zero in float32 (NET-112). The other weights use the scaled
  // ratio distance / sigma, which overflows to infinity (weight 0) rather than dividing by zero;
  // sigma 0 with a positive distance is the Gaussian's narrow limit, weight 0.
  if (distance <= radius * RADIUS_MEMBERSHIP_MARGIN) {
    if (distance == 0.0) {
      weight = 1.0;
    } else if (sigma > 0.0) {
      let scaled = distance / sigma;
      weight = exp(-0.5 * scaled * scaled);
    }
  }
  kernelWeights[kernelWeightsOffset + index] = weight;`})),o?m.push(...Y(e,{id:n,operation:X,plan:o,kernelWeights:f,matrix:h,smoothed:c.smoothed})):p&&m.push(y(e,{id:`${n}-rows`,operation:X,variant:`origins`,invocationCount:u,bindings:[{name:`kernelWeights`,view:f,type:`f32`,access:`read`},{name:`matrix`,view:h,type:`f32`,access:`read`},{name:`rowSmoothed`,view:p,type:`f32`,access:`read_write`}],declarations:`const ZONE_COUNT: u32 = ${i}u;`,body:Q(`origin`,`matrix[matrixOffset + neighbour * ZONE_COUNT + destination]`,`rowSmoothed[rowSmoothedOffset + index]`)}),y(e,{id:`${n}-columns`,operation:X,variant:`destinations`,invocationCount:u,bindings:[{name:`kernelWeights`,view:f,type:`f32`,access:`read`},{name:`rowSmoothed`,view:p,type:`f32`,access:`read`},{name:`smoothed`,view:c.smoothed,type:`f32`,access:`read_write`}],declarations:`const ZONE_COUNT: u32 = ${i}u;`,body:Q(`destination`,`rowSmoothed[rowSmoothedOffset + origin * ZONE_COUNT + neighbour]`,`smoothed[smoothedOffset + index]`)}));let _=s.kind===`pairs`?$(s):[],v=s.kind===`matrix`?`true`:[`count[countOffset] <= ${s.originZoneIds.length}u`,..._.flatMap(([e])=>e===`count`?[]:e===`complete`?[`inputComplete[inputCompleteOffset] != 0u`]:[`${e}[${e}Offset] == 0u`]),...s.status&&!s.status.candidateOverflow&&!s.status.pairOverflow&&s.status.completeness!==`no-candidate-loss`?[`false`]:[]].join(` && `);return(c.status||s.kind===`pairs`)&&m.push(y(e,{id:`${n}-completeness`,operation:X,variant:`completeness`,invocationCount:c.status?1:u,bindings:[..._.map(([e,t])=>({name:e===`complete`?`inputComplete`:e,view:t,type:`u32`,access:`read`})),...c.status?[]:[{name:`smoothed`,view:c.smoothed,type:`f32`,access:`read_write`}],...c.status?[{name:`complete`,view:c.status.complete,type:`u32`,access:`read_write`}]:[]],body:`let isComplete = ${v};
${c.status?`if (index == 0u) { complete[completeOffset] = select(0u, 1u, isComplete); }`:`if (!isComplete) { var missingBits = 0x7fc00000u; smoothed[smoothedOffset + index] = bitcast<f32>(missingBits); }`}`})),m}};function $(e){if(e.status)return[`count`,`overflow`,`candidateOverflow`,`pairOverflow`,`complete`].map(t=>[t,e.status?.[t]]).filter(e=>e[1]!==void 0);let t=e.count;return t?[[`count`,t]]:[]}function ae(e){let t=n(e,[`id`,`spatialContext`,`positions`,`locationWeights`,`flows`,`parameters`,`output`]),{flows:i}=t,a=n(i,[`kind`]),o=a.kind===`matrix`?{...a,...n(i,[`matrix`])}:{...a,...n(i,[`originZoneIds`,`destinationZoneIds`,`weights`,`count`,`completeness`,`status`])},s=n(t.output,[`smoothed`,`radii`,`status`]);return Object.freeze({...t,flows:Object.freeze({...o,...o.kind===`pairs`&&o.status&&typeof o.status==`object`?{status:n(o.status,[`count`,`overflow`,`candidateOverflow`,`pairOverflow`,`complete`,`completeness`])}:{}}),output:Object.freeze({...s,...s.status?{status:r(t.id??`kernel-flow-smoothing`,s.status,[`complete`])}:{}})})}function oe({world:e}){let t=O(e);return{flows:t,origin:E(t),restOrigin:E(t)}}var se=T({parameters:A,caption:`Flows out of one Chicago tract after kernel smoothing of the 1,200 largest tract-to-tract flows (LODES, 2021): each is re-estimated from neighboring origins and destinations, and pairs not listed count as zero.`,createInputs:oe,build(e,t){let{flows:n}=t,r=e.upload(`positions`,`float32x2`,n.positions),i=e.allocate(`parameters`,`float32`,4),a=e.allocate(`smoothed`,`float32`,n.zoneCount**2),o=e.allocate(`radii`,`float32`,n.zoneCount);e.graph.add(new ie({positions:r.view,locationWeights:e.upload(`location-weights`,`float32`,new Float32Array(n.zoneCount).fill(1)).view,flows:{kind:`pairs`,originZoneIds:e.upload(`origin-zones`,`uint32`,n.origins).view,destinationZoneIds:e.upload(`destination-zones`,`uint32`,n.destinations).view,weights:e.upload(`weights`,`float32`,n.jobs).view,completeness:`known-complete`,count:e.upload(`pair-count`,`uint32`,Uint32Array.of(n.jobs.length)).view},parameters:i.view,output:{smoothed:a.view,radii:o.view}}));let s=e.allocate(`selection`,`uint32`,1);return{outputs:{row:k(e,{id:`origin`,matrix:a,zoneCount:n.zoneCount,selection:s}),smoothed:a,radii:o,positions:r,lines:e.upload(`flow-lines`,`float32x4`,n.segments)},update:e=>{i.write(re({neighborhoodSize:e.neighborhoodSize,bandwidthRatio:e.bandwidthRatio})),s.write(Uint32Array.of(t.origin))}}},interaction:{kind:`probe`,hint:`hover an origin tract`,rest:({inputs:e,toUnit:t})=>t([e.flows.positions[e.restOrigin*2],e.flows.positions[e.restOrigin*2+1]]),resolve(e,{inputs:t,outputs:n,peek:r}){let{flows:i}=t,a=D(i,e.x,e.y),o=a!==t.origin;t.origin=a;let s=[i.positions[a*2],i.positions[a*2+1]],c=[{shape:`dot`,at:s}],l=i.flowsByOrigin[a][0];for(let e of i.flowsByOrigin[a].slice(0,6)){let t=i.destinations[e];c.push({shape:`arrow`,from:s,to:[i.positions[t*2],i.positions[t*2+1]]})}let u=r(n.radii),d=r(n.smoothed),f=`origin ${a}`;if(u&&l!==void 0){let e=i.destinations[l],t=[i.positions[e*2],i.positions[e*2+1]];c.push({shape:`ring`,at:s,radius:u[a],dashed:!0},{shape:`ring`,at:t,radius:u[e],dashed:!0});let n=0;for(let e=0;e<i.zoneCount;e++)Math.hypot(i.positions[e*2]-s[0],i.positions[e*2+1]-s[1])<=u[a]&&n++;let r=d?d[a*i.zoneCount+e]:NaN;f+=` · top flow raw ${Math.round(i.jobs[l])} → smoothed ${Number.isFinite(r)?r.toFixed(1):`…`} · pools ${n} tracts at the origin`}return{rerun:o,spotlight:null,glyphs:c,readout:f}}},draw:({inputs:e,outputs:t})=>[{layer:`lines`,context:!0,segments:t.lines,radius:.8,color:[.5,.55,.65,.06]},{layer:`dots`,context:!0,positions:t.positions,radius:3.5},{layer:`dots`,positions:t.positions,values:t.row,count:e.flows.zoneCount,logarithmic:!0,range:[0,6],radius:6}]});export{se as default};