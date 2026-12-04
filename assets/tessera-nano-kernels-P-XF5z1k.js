import{p as e,s as t}from"./wgsl-common-BKrfDSni.js";import{t as n}from"./tessera-nano-parameters-iFC1zmx-.js";var r=`288230376151711744.0`,i=[1633.0042,1341.109,1539.5536,3054.8269,3117.4658,2004.1648,2694.7275,2945.1504,2266.6079,1657.3094],a=[1999.4603,2014.7549,1929.2201,1754.2493,1649.9807,1936.8988,1748.6041,1708.6991,1207.525,1108.6046],o=[5909.3921,3405.0322],s=[1507.175,1531.2615],c=[5816.1382,3277.7576],l=[1554.6475,1546.4733];function u(e,t,n){if(!n)return`return value;`;let r=e=>e.map(e=>Math.fround(e)).join(`, `);return`
    let mean = array<f32, ${e.length}>(${r(e)});
    let deviation = array<f32, ${t.length}>(${r(t)});
    return (value - mean[channel]) / deviation[channel];`}function d(t){let{optical:n,useOpticalMask:r,useAscendingMask:d,useDescendingMask:f,opticalCount:p,ascendingCount:m,descendingCount:h,capacity:g,standardize:_}=t,v=n?11:3,y=+!n,b=n?p:m+h,x=n&&!r,S=`getPaddedIndex(token, count, length)`,C=`
fn readObservation(pixel: u32, observation: u32, channel: u32) -> f32 {
  return opticalFrames[opticalFramesOffset + (pixel * ${p}u + observation) * 11u + channel];
}
${r?`
fn isObserved(pixel: u32, observation: u32) -> bool {
  return opticalMask[opticalMaskOffset + pixel * ${p}u + observation] != 0u;
}`:``}
fn standardizeBand(observation: u32, channel: u32, value: f32) -> f32 {
  ${u(i,a,_)}
}`,w=`
fn readObservation(pixel: u32, observation: u32, channel: u32) -> f32 {
  ${m?`
  if (observation < ${m}u) {
    return ascendingFrames[ascendingFramesOffset + (pixel * ${m}u + observation) * 3u + channel];
  }`:``}
  ${h?`
  return descendingFrames[descendingFramesOffset + (pixel * ${h}u + observation - ${m}u) * 3u + channel];`:`return 0.0;`}
}
fn isObserved(pixel: u32, observation: u32) -> bool {
  ${d?`
  if (observation < ${m}u) {
    return ascendingMask[ascendingMaskOffset + pixel * ${m}u + observation] != 0u;
  }`:``}
  ${f?`
  if (observation >= ${m}u) {
    return descendingMask[descendingMaskOffset + pixel * ${h}u + observation - ${m}u] != 0u;
  }`:``}
  let verticalCoPolarization = readObservation(pixel, observation, 0u);
  let verticalCrossPolarization = readObservation(pixel, observation, 1u);
  return !isFiniteValue(verticalCoPolarization) || !isFiniteValue(verticalCrossPolarization) ||
    verticalCoPolarization != 0.0 || verticalCrossPolarization != 0.0;
}
fn standardizeBand(observation: u32, channel: u32, value: f32) -> f32 {
  if (observation < ${m}u) {
    ${u(o,s,_)}
  }
  ${u(c,l,_)}
}`;return b===0?{declarations:``,body:`
  counts[countsOffset + index] = 0u;
  invalidObservations[invalidObservationsOffset + 2u * index + ${y}u] = 0u;
  days[daysOffset + index] = 0.0;
  for (var channel = 0u; channel < ${v-1}u; channel++) {
    bands[bandsOffset + index * ${v-1}u + channel] = 0.0;
  }`}:{declarations:`
${n?C:w}
${e}
const OBSERVATION_COUNT = ${b}u;
const TOKEN_CAPACITY = ${g}u;
const MODEL_SEQUENCE_LIMIT = 256u;

// NumPy floors binary64 linspace samples. Only exactly integral rational positions can
// cross an integer due to its rounding. For a step in [1, 2), the division residue is
// numerator * (2^52 mod 255) mod 255. Compare the resulting error with half the gap to
// the previous representable value. The last sample is set explicitly by linspace.
fn getSubsampleIndex(token: u32, count: u32, length: u32) -> u32 {
  let numerator = token * (count - 1u);
  let denominator = length - 1u;
  let position = numerator / denominator;
  if (count > MODEL_SEQUENCE_LIMIT && count <= 510u &&
      token > 0u && token < denominator && numerator % denominator == 0u) {
    let residue = ((count - 1u) * 16u) % 255u;
    if (residue > 0u && residue < 128u) {
      let previousPower = 1u << (31u - countLeadingZeros(position - 1u));
      if (2u * token * residue > 255u * previousPower) { return position - 1u; }
    }
  }
  return position;
}

// Append the middle index of each NumPy array_split group, or repeat cyclically.
fn getPaddedIndex(token: u32, count: u32, length: u32) -> u32 {
  if (count >= length) { return getSubsampleIndex(token, count, length); }
  if (token < count) { return token; }
  let extra = length - count;
  let group = token - count;
  if (extra > count) { return group % count; }
  let base = count / extra;
  let remainder = count % extra;
  let groupSize = base + u32(group < remainder);
  return group * base + min(group, remainder) + groupSize / 2u;
}`,body:`
  ${x?`let count = OBSERVATION_COUNT;`:`
  // A stable walk over one bounded pixel history, never over raster rows.
  var selected: array<u32, 512>;
  var count = 0u;
  for (var observation = 0u; observation < OBSERVATION_COUNT; observation++) {
    if (isObserved(index, observation)) {
      selected[count] = observation;
      count += 1u;
    }
  }`}
  let length = min(MODEL_SEQUENCE_LIMIT, ((count + 7u) / 8u) * 8u);
  counts[countsOffset + index] = length;
  var validObservations = true;
  for (var token = 0u; token < TOKEN_CAPACITY; token++) {
    let row = index * TOKEN_CAPACITY + token;
    var observation = 0u;
    var day = 0.0;
    if (token < length) {
      observation = ${x?S:`selected[${S}]`};
      let observedDay = readObservation(index, observation, ${v-1}u);
      let validDay = isFiniteValue(observedDay) && observedDay >= 1.0 && observedDay <= 365.0 &&
        observedDay == floor(observedDay);
      validObservations = validDay && validObservations;
      day = select(0.0, observedDay, validDay);
    }
    days[daysOffset + row] = day;
    for (var channel = 0u; channel < ${v-1}u; channel++) {
      var value = 0.0;
      if (token < length) {
        let raw = readObservation(index, observation, channel);
        let finiteRaw = isFiniteValue(raw);
        validObservations = finiteRaw && validObservations;
        value = standardizeBand(observation, channel, select(0.0, raw, finiteRaw));
      }
      let finiteBand = isFiniteValue(value);
      validObservations = finiteBand && validObservations;
      bands[bandsOffset + row * ${v-1}u + channel] = select(0.0, value, finiteBand);
    }
  }
  invalidObservations[invalidObservationsOffset + 2u * index + ${y}u] = u32(!validObservations);`}}function f(e){let{width:t}=n;return`
  let channel = index % ${t}u;
  let row = index / ${t}u;
  let day = days[daysOffset + row];
  let pairedChannel = channel & 0xfffffffeu;
  let phase = day * exp(f32(pairedChannel) * (-9.210340371976184 / ${t}.0));
  let position = select(sin(phase), cos(phase), channel % 2u == 1u);
  values[valuesOffset + index] = (values[valuesOffset + index] + weights[weightsOffset + ${e}u + channel]) + position;`}function p(e,t,n){return`
  let value = values[valuesOffset + index] + weights[weightsOffset + ${t}u + index % ${e}u];
  values[valuesOffset + index] = ${n?`select(value, 0.0, value < 0.0)`:`value`};`}function m(e,t,r){let{width:i,headWidth:a,headCount:o}=n;return`
  let token = index / ${o}u;
  let headBase = (index % ${o}u) * ${a}u;
  let base = valuesOffset + token * ${3*i}u + headBase;
  let bias = weightsOffset + ${e}u + headBase;
  var queryMagnitude = 0.0;
  var keyMagnitude = 0.0;
  for (var channel = 0u; channel < ${a}u; channel++) {
    queryMagnitude = max(queryMagnitude, abs(values[base + channel] + weights[bias + channel]));
    keyMagnitude = max(keyMagnitude, abs(values[base + ${i}u + channel] + weights[bias + ${i}u + channel]));
  }
  let queryDivisor = ${_(`queryMagnitude`)};
  let keyDivisor = ${_(`keyMagnitude`)};
  var querySquares = 0.0;
  var keySquares = 0.0;
  for (var channel = 0u; channel < ${a}u; channel++) {
    let query = (values[base + channel] + weights[bias + channel]) / queryDivisor;
    let key = (values[base + ${i}u + channel] + weights[bias + ${i}u + channel]) / keyDivisor;
    querySquares += query * query;
    keySquares += key * key;
  }
  // PyTorch RMSNorm defaults to float32 machine epsilon for float32 inference.
  let epsilon = 1.1920928955078125e-7;
  let queryScale = inverseSqrt(querySquares / ${a}.0 + epsilon / queryDivisor / queryDivisor);
  let keyScale = inverseSqrt(keySquares / ${a}.0 + epsilon / keyDivisor / keyDivisor);
  for (var channel = 0u; channel < ${a}u; channel++) {
    let query = (values[base + channel] + weights[bias + channel]) / queryDivisor;
    let key = (values[base + ${i}u + channel] + weights[bias + ${i}u + channel]) / keyDivisor;
    values[base + channel] = query * queryScale * weights[weightsOffset + ${t}u + channel];
    values[base + ${i}u + channel] = key * keyScale * weights[weightsOffset + ${r}u + channel];
    values[base + ${2*i}u + channel] += weights[bias + ${2*i}u + channel];
  }`}function h(e){return`
const TOKEN_CAPACITY = ${e}u;
const ATTENTION_LANES = 64u;
const NEGATIVE_FLOAT_LIMIT = -3.4028234663852886e38;
var<workgroup> scores: array<f32, TOKEN_CAPACITY>;
var<workgroup> maxima: array<f32, ATTENTION_LANES>;
var<workgroup> totals: array<f32, ATTENTION_LANES>;

fn softmax(lane: u32, tokenCount: u32, laneMaximum: f32) -> f32 {
  maxima[lane] = laneMaximum;
  workgroupBarrier();
  for (var width = ATTENTION_LANES / 2u; width > 0u; width /= 2u) {
    if (lane < width) { maxima[lane] = max(maxima[lane], maxima[lane + width]); }
    workgroupBarrier();
  }
  var laneTotal = 0.0;
  for (var token = lane; token < tokenCount; token += ATTENTION_LANES) {
    let weight = exp(scores[token] - maxima[0]);
    scores[token] = weight;
    laneTotal += weight;
  }
  totals[lane] = laneTotal;
  workgroupBarrier();
  for (var width = ATTENTION_LANES / 2u; width > 0u; width /= 2u) {
    if (lane < width) { totals[lane] += totals[lane + width]; }
    workgroupBarrier();
  }
  return totals[0];
}`}function g(){let{width:e,headWidth:t,headCount:r}=n;return`
  if (workgroupIndex >= INVOCATION_COUNT / ATTENTION_LANES) { return; }
  let lane = localInvocationIndex;
  let pixel = workgroupIndex / (TOKEN_CAPACITY * ${r}u);
  let head = workgroupIndex % ${r}u;
  let query = (workgroupIndex / ${r}u) % TOKEN_CAPACITY;
  let tokenCount = max(counts[countsOffset + pixel], 1u);
  let pixelRow = pixel * TOKEN_CAPACITY;
  let headBase = head * ${t}u;
  let queryBase = projectionsOffset + (pixelRow + query) * ${3*e}u + headBase;
  var laneMaximum = NEGATIVE_FLOAT_LIMIT;
  if (query < tokenCount) {
    for (var key = lane; key < tokenCount; key += ATTENTION_LANES) {
      let keyBase = projectionsOffset + (pixelRow + key) * ${3*e}u + ${e}u + headBase;
      var dotProduct = 0.0;
      for (var channel = 0u; channel < ${t}u; channel++) {
        dotProduct += projections[queryBase + channel] * projections[keyBase + channel];
      }
      let score = dotProduct * inverseSqrt(${t}.0);
      scores[key] = score;
      laneMaximum = max(laneMaximum, score);
    }
  }
  let activeKeys = select(0u, tokenCount, query < tokenCount);
  let total = softmax(lane, activeKeys, laneMaximum);
  if (lane < ${t}u) {
    var weighted = 0.0;
    for (var key = 0u; key < activeKeys; key++) {
      let valueBase = projectionsOffset + (pixelRow + key) * ${3*e}u + ${2*e}u + headBase;
      weighted += (scores[key] / total) * projections[valueBase + lane];
    }
    attention[attentionOffset + (pixelRow + query) * ${e}u + headBase + lane] = weighted;
  }`}function _(e){return`select(1.0, ${e} * 0.125, ${e} > ${r})`}function v(e){return`
  let relativeMean = sum / f32(${e});
  var magnitude = 0.0;
  for (var channel = 0u; channel < ${e}; channel++) {
    row[channel] -= relativeMean;
    magnitude = max(magnitude, abs(row[channel]));
  }
  let divisor = ${_(`magnitude`)};
  var squares = 0.0;
  for (var channel = 0u; channel < ${e}; channel++) {
    row[channel] /= divisor;
    squares += row[channel] * row[channel];
  }
  let multiplier = inverseSqrt(squares / f32(${e}) + 1e-5 / divisor / divisor);`}function y(e){let{width:t,bias:n,gain:r,shift:i,residual:a,relu:o}=e;return`
  let base = valuesOffset + index * ${t}u;
  var anchor = 0.0;
  var sum = 0.0;
  var row: array<f32, ${t}>;
  for (var channel = 0u; channel < ${t}u; channel++) {
    let projected = values[base + channel] + weights[weightsOffset + ${n}u + channel];
    let value = projected ${a?`+ residual[residualOffset + index * ${t}u + channel]`:``};
    if (channel == 0u) { anchor = value; }
    row[channel] = value - anchor;
    sum += row[channel];
  }
  ${v(`${t}u`)}
  for (var channel = 0u; channel < ${t}u; channel++) {
    let normalized = row[channel] * multiplier * weights[weightsOffset + ${r}u + channel];
    let value = normalized + weights[weightsOffset + ${i}u + channel];
    values[base + channel] = ${o?`select(value, 0.0, value < 0.0)`:`value`};
  }`}function b(e,t){let{width:r,fusionInputWidth:i}=n;return`
  if (workgroupIndex >= INVOCATION_COUNT / ATTENTION_LANES) { return; }
  let lane = localInvocationIndex;
  let pixel = workgroupIndex;
  let tokenCount = max(1u, counts[countsOffset + pixel]);
  let pixelRow = pixel * TOKEN_CAPACITY;
  var laneMaximum = NEGATIVE_FLOAT_LIMIT;
  for (var token = lane; token < tokenCount; token += ATTENTION_LANES) {
    let score = poolLogits[poolLogitsOffset + pixelRow + token] + weights[weightsOffset + ${t}u];
    scores[token] = score;
    laneMaximum = max(laneMaximum, score);
  }
  let total = softmax(lane, tokenCount, laneMaximum);
  for (var channel = lane; channel < ${r}u; channel += ATTENTION_LANES) {
    var pooled = 0.0;
    for (var token = 0u; token < tokenCount; token++) {
      pooled += (scores[token] / total) * values[valuesOffset + (pixelRow + token) * ${r}u + channel];
    }
    fused[fusedOffset + pixel * ${i}u + ${e}u + channel] =
      select(pooled, values[valuesOffset + pixelRow * ${r}u + channel], tokenCount == 1u);
  }`}function x(n){return{declarations:`
${e}
${t}
const EMBEDDING_WIDTH = 128u;`,body:`
  let base = index * EMBEDDING_WIDTH;
  let observed = opticalCounts[opticalCountsOffset + index] + radarCounts[radarCountsOffset + index] > 0u;
  let flagBase = invalidObservationsOffset + 2u * index;
  var usable = observed && (invalidObservations[flagBase] | invalidObservations[flagBase + 1u]) == 0u;
  var row: array<f32, EMBEDDING_WIDTH>;
  var anchor = 0.0;
  var sum = 0.0;
  for (var channel = 0u; channel < EMBEDDING_WIDTH; channel++) {
    let value = values[valuesOffset + base + channel] + weights[weightsOffset + ${n}u + channel];
    if (channel == 0u) { anchor = value; }
    row[channel] = value - anchor;
    usable = isFiniteValue(value) && usable;
    sum += row[channel];
  }
  ${v(`EMBEDDING_WIDTH`)}
  usable = usable && isFiniteValue(squares);
  for (var channel = 0u; channel < EMBEDDING_WIDTH; channel++) {
    vectors[vectorsOffset + base + channel] = select(getQuietNaN(), row[channel] * multiplier, usable);
  }
  validity[validityOffset + index] = u32(usable);
  invalid[invalidOffset + index] = u32(!usable);`}}function S(){return{declarations:`
const EMBEDDING_WIDTH = 128u;
const WORD_COUNT = 32u;

// NumPy rounds halfway cases to the nearest even signed code.
fn encodeByte(value: f32) -> u32 {
  let magnitude = min(abs(value), 127.0);
  let whole = floor(magnitude);
  let fraction = magnitude - whole;
  let increment = fraction > 0.5 || (fraction == 0.5 && u32(whole) % 2u == 1u);
  let code = i32(whole + f32(u32(increment))) * select(1, -1, value < 0.0);
  return bitcast<u32>(code) & 255u;
}`,body:`
  let usable = validity[validityOffset + index] != 0u;
  let base = vectorsOffset + index * EMBEDDING_WIDTH;
  var scale = 0.0;
  if (usable) {
    var maximum = 1e-12;
    for (var channel = 0u; channel < EMBEDDING_WIDTH; channel++) {
      maximum = max(maximum, abs(vectors[base + channel]));
    }
    scale = maximum / 127.0;
  }
  scales[scalesOffset + index] = scale;
  for (var word = 0u; word < WORD_COUNT; word++) {
    var packed = 0x80808080u;
    if (usable) {
      packed = 0u;
      for (var lane = 0u; lane < 4u; lane++) {
        packed |= encodeByte(vectors[base + word * 4u + lane] / scale) << (lane * 8u);
      }
    }
    words[wordsOffset + index * WORD_COUNT + word] = packed;
  }`}}export{b as a,S as c,d as i,m as l,p as n,f as o,y as r,x as s,g as t,h as u};