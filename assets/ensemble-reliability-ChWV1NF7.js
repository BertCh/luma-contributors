import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{C as t,D as n,M as r,N as i,O as a,_ as o,j as s,v as c,w as l,x as u}from"./gpu-contributor-utils-OuVhDNj4.js";import{d,n as f}from"./construction-snapshot-DoJVhTks.js";import{a as p,i as m}from"./graph-chunk-dispatch-DLy3DHz3.js";import{t as h}from"./gpu-histogram-DnBGJTMB.js";import{t as g}from"./binary-search-wgsl-KqEjkes6.js";import{n as _}from"./incomplete-gamma-wgsl-viF5CiZB.js";import{i as v,o as y,t as b}from"./sorted-segment-sums-CXGMYNg_.js";import{m as x,n as S,p as C,r as w,t as T}from"./wgsl-common-BKrfDSni.js";import{s as E}from"./wgsl-kernel-nodes-fscJqtt3.js";import{n as D,t as O}from"./philox-random-CF1QEW4n.js";import{n as k}from"./define-run-CmSjKmXo.js";import{a as A}from"./pointer-overlay-BrluZLp7.js";import{c as j,n as M,o as N}from"./text-fVlFSh6m.js";import{Uh as P}from"./entry-preview-BpX85BBF.js";var F=`ensemble-reliability`,ee=2**20,I=2**50,L=2**-64,R=2**-20,z=Object.freeze({insufficientData:0,calibrated:1,underDispersed:2,overDispersed:3,otherMiscalibration:4,invalidParameters:5});function te(t){let n=F,{threshold:r,spreadBinWidth:i,significance:a=.05,seed:s=0}=t;u(n,`threshold (float32)`,r),u(n,`spreadBinWidth (float32)`,i,L,I);let c=typeof a==`number`?Math.fround(a):NaN;e(n,c>=R&&c<1,`significance (float32) must be in [${R}, 1)`),o(n,`seed`,s,0,4294967295);let l=new Uint32Array(4);return new Float32Array(l.buffer).set([r,i,c]),l[3]=s,l}var ne=O.ensembleReliabilityRankTie.id,B=`
${C}
fn validReliabilitySettings(thresholdWord: u32, widthWord: u32, significanceWord: u32) -> bool {
  let width = bitcast<f32>(widthWord);
  let significance = bitcast<f32>(significanceWord);
  return (thresholdWord & 0x7f800000u) != 0x7f800000u
    && isFiniteValue(width) && width >= ${L}
    && width <= ${I}.0
    && isFiniteValue(significance) && significance >= ${R}
    && significance < 1.0;
}
`,V=`
fn getReliabilityValueKey(word: u32) -> u32 {
  if ((word & 0x7fffffffu) == 0u) { return 0x80000000u; }
  return select(word ^ 0x80000000u, ~word, (word & 0x80000000u) != 0u);
}
`,H=`
// Fourteen signed base-2^16 limbs cover the exact float32 grid (unit 2^-149) up to
// a weighted score numerator of 2^65. The sum of absolute weights is at most 2^15,
// even for the empirical score with 128 members. A raw limb holds at most 2^15 * 65535
// units in magnitude. Carries in [-32768, 32767] also fit in i32 when added to a limb.
const RELIABILITY_LIMB_COUNT: u32 = 14u;
alias ReliabilityTotal = array<i32, RELIABILITY_LIMB_COUNT>;

fn addReliabilityValue(total: ptr<function, ReliabilityTotal>, bits: u32, weight: i32) {
  let magnitude = bits & 0x7fffffffu;
  let exponent = magnitude >> 23u;
  let significand = (magnitude & 0x7fffffu) | select(0u, 0x800000u, exponent != 0u);
  let offset = max(exponent, 1u) - 1u;
  let limb = offset / 16u;
  let shift = offset % 16u;
  let signedWeight = select(weight, -weight, bits >> 31u != 0u);
  let shifted = significand << shift;
  (*total)[limb] += signedWeight * i32(shifted & 0xffffu);
  (*total)[limb + 1u] += signedWeight * i32(shifted >> 16u);
  if (shift > 8u) {
    (*total)[limb + 2u] += signedWeight * i32(significand >> (32u - shift));
  }
}

fn getReliabilityQuotient(total: ptr<function, ReliabilityTotal>, divisor: f32) -> f32 {
  var carry = 0i;
  for (var limb = 0u; limb < RELIABILITY_LIMB_COUNT; limb++) {
    carry = ((*total)[limb] + carry) >> 16u;
  }
  let sign = select(1i, -1i, carry < 0i);
  // Carry the magnitude and keep the three most significant limbs, without materializing a
  // second array. This delays float conversion until every signed term has been combined.
  var highestLimb = 0u;
  var leading = vec3<u32>(0u);
  var previous = vec2<u32>(0u);
  carry = 0i;
  for (var limb = 0u; limb < RELIABILITY_LIMB_COUNT; limb++) {
    let units = sign * (*total)[limb] + carry;
    carry = units >> 16u;
    let digit = bitcast<u32>(units) & 0xffffu;
    if (digit != 0u) {
      highestLimb = limb;
      leading = vec3<u32>(digit, previous);
    }
    previous = vec2<u32>(digit, previous.x);
  }
  if (leading.x == 0u) { return 0.0; }
  let significand = f32(leading.x) + ldexp(f32(leading.y), -16) + ldexp(f32(leading.z), -32);
  let highestBit = firstLeadingBit(leading.x);
  let fraction = ldexp(significand, -i32(highestBit)) / divisor;
  let exponent = i32(highestLimb * 16u + highestBit) - 149i;
  return f32(sign) * ldexp(fraction, exponent);
}
`,re=`
${D}
${V}
${T}
${H}

fn validReliabilityValue(word: u32) -> bool {
  return (word & 0x7fffffffu) <= bitcast<u32>(${I}.0);
}

fn getReliabilityAverage(total: ptr<function, ReliabilityTotal>) -> f32 {
  return getReliabilityQuotient(total, f32(MEMBER_COUNT));
}

// Rejection sampling removes modulo bias. One Philox block supplies four candidates;
// report a rejected cell if all four land in the short residue (less than 2^-99 probability).
fn getReliabilityRank(cell: u32, seed: u32, below: u32, tied: u32) -> u32 {
  if (tied == 0u) { return below; }
  let choices = tied + 1u;
  let rejectionSize = (0xffffffffu - choices + 1u) % choices;
  let words = philox4x32(vec4<u32>(cell, 0u, 0u, 0u), vec2<u32>(seed, RANK_TIE_PURPOSE));
  for (var candidate = 0u; candidate < 4u; candidate++) {
    let word = words[candidate];
    if (word >= rejectionSize) { return below + word % choices; }
  }
  return INVALID_RANK;
}

fn getGaussianCRPS(error: f32, spread: f32) -> f32 {
  const INVERSE_SQRT_PI: f32 = 0.5641895835477563;
  if (spread == 0.0 || error >= 10.0 * spread) {
    return error - spread * INVERSE_SQRT_PI;
  }
  let standardized = error / spread;
  let erf = 1.0 - erfcValue(standardized * 0.7071067811865476);
  let densityTerm = 0.7978845608028654 * exp(-0.5 * standardized * standardized);
  return max(0.0, error * erf + spread * (densityTerm - INVERSE_SQRT_PI));
}
`,U=`GPUEnsembleReliability`;function ie(e,t,n){let{cellCount:r,memberCount:i,spreadBinCount:a,probabilityBinCount:o,ensemble:s,observations:c,parameters:l,mask:u,output:f}=n,p=i+1,m=p,y=d(e,`${t}-ranks`,`uint32`,r),C=d(e,`${t}-votes`,`uint32`,r),T=d(e,`${t}-moments`,`float32`,r*4),D=d(e,`${t}-rank-counts`,`uint32`,p+1),O=d(e,`${t}-spread-keys`,`uint32`,r),k=d(e,`${t}-probability-keys`,`uint32`,r),A=d(e,`${t}-spread-edges`,`float32`,a),j=d(e,`${t}-spread-scales`,`uint32`,2*a),M=d(e,`${t}-contributions`,`float32`,r*4),N=t=>e.createDataView(M.buffer,{format:`float32`,length:r,byteOffset:t*4,byteStride:16}),P=[E(e,{id:`${t}-cells`,operation:U,variant:`cells`,bindings:[{name:`ensemble`,view:s,type:`u32`,access:`read`},{name:`observations`,view:c,type:`u32`,access:`read`},{name:`parameters`,view:l,type:`u32`,access:`read`},...u?[{name:`mask`,view:u,type:`u32`,access:`read`}]:[],{name:`ranks`,view:y,type:`u32`,access:`read_write`},{name:`votes`,view:C,type:`u32`,access:`read_write`},{name:`moments`,view:T,type:`f32`,access:`read_write`}],invocationCount:r,declarations:`
${S}
${B}
const MEMBER_COUNT: u32 = ${i}u;
const CELL_COUNT: u32 = ${r}u;
const INVALID_RANK: u32 = ${m}u;
const RANK_TIE_PURPOSE: u32 = ${ne}u;
${re}
fn writeReliabilityMoments(row: u32, values: vec4<f32>) {
  let base = momentsOffset + row * 4u;
  moments[base] = values.x;
  moments[base + 1u] = values.y;
  moments[base + 2u] = values.z;
  moments[base + 3u] = values.w;
}

fn getReliabilitySpread(cell: u32, minimumKey: u32, maximumKey: u32) -> f32 {
  let anchor = decodeOrderedKey(minimumKey);
  let scale = decodeOrderedKey(maximumKey) - anchor;
  if (scale == 0.0) { return 0.0; }

  // Use the same anchor and scale for every permutation. Sum both passes on the exact
  // float32 grid so that rounding in the reduction cannot move a cell across a bin edge.
  var total: ReliabilityTotal;
  for (var member = 0u; member < MEMBER_COUNT; member++) {
    let value = bitcast<f32>(ensemble[ensembleOffset + member * CELL_COUNT + cell]);
    let centered = (value - anchor) / scale;
    addReliabilityValue(&total, bitcast<u32>(centered), 1i);
  }
  let normalizedMean = getReliabilityAverage(&total);
  total = ReliabilityTotal();
  for (var member = 0u; member < MEMBER_COUNT; member++) {
    let value = bitcast<f32>(ensemble[ensembleOffset + member * CELL_COUNT + cell]);
    let difference = (value - anchor) / scale - normalizedMean;
    addReliabilityValue(&total, bitcast<u32>(difference * difference), 1i);
  }
  return sqrt(getReliabilityAverage(&total)) * scale;
}`,body:`
  ranks[ranksOffset + index] = 0xffffffffu;
  votes[votesOffset + index] = 0u;
  writeReliabilityMoments(index, vec4<f32>(0.0));
  ${u?`if (mask[maskOffset + index] == 0u) { return; }`:``}
  if (!validReliabilitySettings(parameters[parametersOffset], parameters[parametersOffset + 1u],
      parameters[parametersOffset + 2u])) { return; }
  let observed = observations[observationsOffset + index];
  if (!validReliabilityValue(observed)) {
    ranks[ranksOffset + index] = INVALID_RANK;
    return;
  }
  let observedKey = getReliabilityValueKey(observed);
  let thresholdKey = getReliabilityValueKey(parameters[parametersOffset]);
  var below = 0u;
  var tied = 0u;
  var exceedances = 0u;
  var minimumKey = 0xffffffffu;
  var maximumKey = 0u;
  var memberTotal: ReliabilityTotal;
  for (var member = 0u; member < MEMBER_COUNT; member++) {
    let value = ensemble[ensembleOffset + member * CELL_COUNT + index];
    if (!validReliabilityValue(value)) {
      ranks[ranksOffset + index] = INVALID_RANK;
      return;
    }
    let valueKey = getReliabilityValueKey(value);
    below += u32(valueKey < observedKey);
    tied += u32(valueKey == observedKey);
    exceedances += u32(valueKey > thresholdKey);
    minimumKey = min(minimumKey, valueKey);
    maximumKey = max(maximumKey, valueKey);
    addReliabilityValue(&memberTotal, value, 1i);
  }
  let rank = getReliabilityRank(index, parameters[parametersOffset + 3u], below, tied);
  if (rank == INVALID_RANK) {
    ranks[ranksOffset + index] = INVALID_RANK;
    return;
  }
  let mean = getReliabilityAverage(&memberTotal);
  addReliabilityValue(&memberTotal, observed, -i32(MEMBER_COUNT));
  let error = abs(getReliabilityAverage(&memberTotal));
  let spread = getReliabilitySpread(index, minimumKey, maximumKey);
  ranks[ranksOffset + index] = rank;
  votes[votesOffset + index] = exceedances | (u32(observedKey > thresholdKey) << 31u);
  writeReliabilityMoments(index,
    vec4<f32>(mean, spread, getGaussianCRPS(error, spread), error)); `}),E(e,{id:`${t}-empirical-crps`,operation:U,variant:`empirical-crps`,bindings:[{name:`ensemble`,view:s,type:`u32`,access:`read`},{name:`observations`,view:c,type:`u32`,access:`read`},{name:`ranks`,view:y,type:`u32`,access:`read`},{name:`empiricalCRPS`,view:f.empiricalCRPS,type:`f32`,access:`read_write`}],workgroupSize:64,invocationCount:r*64,guardIndex:!1,declarations:`
${w}
${V}
${H}
const CELL_COUNT: u32 = ${r}u;
const MEMBER_COUNT: u32 = ${i}u;
var<workgroup> memberWords: array<u32, MEMBER_COUNT>;
var<workgroup> scoreTotals: array<ReliabilityTotal, 64>;
`,body:`
  let cell = index / 64u;
  let lane = localInvocationIndex;
  var observationRank = 0xffffffffu;
  if (cell < CELL_COUNT) { observationRank = ranks[ranksOffset + cell]; }
  let valid = observationRank <= MEMBER_COUNT;
  if (valid) {
    for (var member = lane; member < MEMBER_COUNT; member += 64u) {
      memberWords[member] = ensemble[ensembleOffset + member * CELL_COUNT + cell];
    }
  }
  workgroupBarrier();
  var total: ReliabilityTotal;
  if (valid) {
    for (var member = lane; member < MEMBER_COUNT; member += 64u) {
      let word = memberWords[member];
      let key = getReliabilityValueKey(word);
      var rank = 0u;
      for (var other = 0u; other < MEMBER_COUNT; other++) {
        let otherKey = getReliabilityValueKey(memberWords[other]);
        rank += u32(otherKey < key || (otherKey == key && other < member));
      }
      // In the squared-CDF integral, the left interval's width adds its weight to
      // this breakpoint and the right interval subtracts its weight. The difference
      // of consecutive squared integer counts gives an odd weight for each member.
      // The observation can occupy any position among tied members: their gaps are zero.
      let weight = select(2i * i32(MEMBER_COUNT - rank) - 1i, -2i * i32(rank) - 1i,
        rank < observationRank);
      addReliabilityValue(&total, word, weight);
    }
    if (lane == 0u) {
      let weight = i32(MEMBER_COUNT) * (2i * i32(observationRank) - i32(MEMBER_COUNT));
      addReliabilityValue(&total, observations[observationsOffset + cell], weight);
    }
  }
  scoreTotals[lane] = total;
  workgroupBarrier();
  for (var stride = 32u; stride > 0u; stride /= 2u) {
    if (lane < stride) {
      for (var limb = 0u; limb < RELIABILITY_LIMB_COUNT; limb++) {
        scoreTotals[lane][limb] += scoreTotals[lane + stride][limb];
      }
    }
    workgroupBarrier();
  }
  if (lane == 0u && cell < CELL_COUNT) {
    var score = getNaN();
    if (valid) {
      var numerator = scoreTotals[0];
      score = getReliabilityQuotient(&numerator, f32(MEMBER_COUNT * MEMBER_COUNT));
    }
    empiricalCRPS[empiricalCRPSOffset + cell] = score;
  } `}),E(e,{id:`${t}-publish-cells`,operation:U,variant:`publish-cells`,bindings:[{name:`ranks`,view:y,type:`u32`,access:`read`},{name:`moments`,view:T,type:`f32`,access:`read`},{name:`validity`,view:f.validity,type:`u32`,access:`read_write`},{name:`mean`,view:f.mean,type:`f32`,access:`read_write`},{name:`spread`,view:f.standardDeviation,type:`f32`,access:`read_write`},{name:`gaussianCRPS`,view:f.gaussianCRPS,type:`f32`,access:`read_write`}],invocationCount:r,declarations:w,body:`
  let valid = ranks[ranksOffset + index] < ${p}u;
  let momentBase = momentsOffset + index * 4u;
  let missing = getNaN();
  validity[validityOffset + index] = u32(valid);
  mean[meanOffset + index] = select(missing, moments[momentBase], valid);
  spread[spreadOffset + index] = select(missing, moments[momentBase + 1u], valid);
  gaussianCRPS[gaussianCRPSOffset + index] = select(missing, moments[momentBase + 2u], valid); `}),...new h({id:`${t}-rank-histogram`,input:y,domain:[0,m],output:D}).getCommandNodes(e),E(e,{id:`${t}-prepare-spread-bins`,operation:U,variant:`prepare-spread-bins`,bindings:[{name:`parameters`,view:l,type:`u32`,access:`read`},{name:`spreadEdges`,view:A,type:`f32`,access:`read_write`},{name:`spreadScales`,view:j,type:`u32`,access:`read_write`}],invocationCount:a,declarations:B,body:`
  let width = bitcast<f32>(parameters[parametersOffset + 1u]);
  var edge = 0.0;
  if (validReliabilitySettings(parameters[parametersOffset], parameters[parametersOffset + 1u],
      parameters[parametersOffset + 2u])) {
    edge = f32(index) * width;
  }
  spreadEdges[spreadEdgesOffset + index] = edge;
  spreadScales[spreadScalesOffset + index * 2u] = 0u;
  spreadScales[spreadScalesOffset + index * 2u + 1u] = 0u; `}),E(e,{id:`${t}-classify-bins`,operation:U,variant:`classify-bins`,bindings:[{name:`ranks`,view:y,type:`u32`,access:`read`},{name:`votes`,view:C,type:`u32`,access:`read`},{name:`moments`,view:T,type:`f32`,access:`read`},{name:`spreadEdges`,view:A,type:`f32`,access:`read`},{name:`spreadScales`,view:j,type:`atomic<u32>`,access:`read_write`},{name:`spreadKeys`,view:O,type:`u32`,access:`read_write`},{name:`probabilityKeys`,view:k,type:`u32`,access:`read_write`},{name:`contributions`,view:M,type:`f32`,access:`read_write`}],invocationCount:r,declarations:g(`spreadEdges`,`f32`),body:`
  let contributionBase = contributionsOffset + index * 4u;
  if (ranks[ranksOffset + index] >= ${p}u) {
    spreadKeys[spreadKeysOffset + index] = 0xffffffffu;
    probabilityKeys[probabilityKeysOffset + index] = 0xffffffffu;
    contributions[contributionBase] = 0.0;
    contributions[contributionBase + 1u] = 0.0;
    contributions[contributionBase + 2u] = 0.0;
    contributions[contributionBase + 3u] = 0.0;
    return;
  }
  let momentBase = momentsOffset + index * 4u;
  let spread = moments[momentBase + 1u];
  let error = moments[momentBase + 3u];
  let spreadBin = upperBoundSpreadEdges(1u, ${a}u, spread) - 1u;
  let vote = votes[votesOffset + index];
  let exceedances = vote & 0x7fffffffu;
  let probabilityBin = min(${o-1}u, exceedances * ${o}u / ${i}u);
  // On nonnegative floats, unsigned bit order preserves the exact maxima independent of scheduling.
  atomicMax(&spreadScales[spreadScalesOffset + spreadBin * 2u], bitcast<u32>(abs(spread)));
  atomicMax(&spreadScales[spreadScalesOffset + spreadBin * 2u + 1u], bitcast<u32>(error));
  spreadKeys[spreadKeysOffset + index] = spreadBin;
  probabilityKeys[probabilityKeysOffset + index] = probabilityBin;
  contributions[contributionBase] = spread;
  contributions[contributionBase + 1u] = error;
  contributions[contributionBase + 2u] = f32(exceedances) / f32(${i}u);
  contributions[contributionBase + 3u] = f32(vote >> 31u); `}),E(e,{id:`${t}-scale-spread-terms`,operation:U,variant:`scale-spread-terms`,bindings:[{name:`spreadKeys`,view:O,type:`u32`,access:`read`},{name:`spreadScales`,view:j,type:`u32`,access:`read`},{name:`contributions`,view:M,type:`f32`,access:`read_write`}],invocationCount:r,declarations:`
fn getScaledSquare(value: f32, scaleWord: u32) -> f32 {
  let scale = bitcast<f32>(scaleWord);
  if (scale == 0.0) { return 0.0; }
  let ratio = value / scale;
  return ratio * ratio;
}`,body:`
  let bin = spreadKeys[spreadKeysOffset + index];
  if (bin >= ${a}u) { return; }
  let scaleBase = spreadScalesOffset + bin * 2u;
  let contributionBase = contributionsOffset + index * 4u;
  contributions[contributionBase] =
    getScaledSquare(contributions[contributionBase], spreadScales[scaleBase]);
  contributions[contributionBase + 1u] =
    getScaledSquare(contributions[contributionBase + 1u], spreadScales[scaleBase + 1u]); `})];P.push(...W(e,`${t}-spread-skill`,O,f.spreadSkill.cellCount,N(0),N(1),f.spreadSkill.rootMeanSquareSpread,f.spreadSkill.rootMeanSquaredError,j),...W(e,`${t}-reliability`,k,f.reliability.cellCount,N(2),N(3),f.reliability.meanProbability,f.reliability.observedFrequency));let F=d(e,`${t}-verdict-words`,`uint32`,4);return P.push(E(e,{id:`${t}-rank-test`,operation:U,variant:`rank-test`,bindings:[{name:`rankCounts`,view:D,type:`u32`,access:`read`},{name:`parameters`,view:l,type:`u32`,access:`read`},{name:`rankHistogram`,view:f.rankHistogram,type:`u32`,access:`read_write`},{name:`verdictWords`,view:F,type:`u32`,access:`read_write`},{name:`chiSquareStatistic`,view:f.chiSquareStatistic,type:`f32`,access:`read_write`},{name:`pValue`,view:f.pValue,type:`f32`,access:`read_write`}],workgroupSize:256,invocationCount:256,guardIndex:!1,declarations:`
${w}
${x}
${_}
${B}
${b}
var<workgroup> rankStatistics: array<vec4<f32>, 256>;
const RANK_COUNT: u32 = ${p}u;
const MEMBER_COUNT: f32 = ${i}.0;
const MINIMUM_EXPECTED_COUNT: f32 = 5.0;`,body:`
  let rank = localInvocationIndex;
  var frequency = 0u;
  if (rank < RANK_COUNT) {
    frequency = rankCounts[rankCountsOffset + rank];
    rankHistogram[rankHistogramOffset + rank] = frequency;
  }
  // Counts and all tree partials are exact in f32 under the maximum cell count.
  let partialSum = f32(frequency);
  ${v()}
  let count = u32(partialSums[0]);
  let expected = f32(count) / f32(RANK_COUNT);
  var terms = vec4<f32>(0.0);
  let uniformRankVariance = MEMBER_COUNT * (MEMBER_COUNT + 2.0) / 12.0;
  if (rank < RANK_COUNT) {
    // The centered quadratic weights sum to zero and are orthogonal to a linear rank tilt.
    let centeredRank = f32(rank) - 0.5 * MEMBER_COUNT;
    let weight = centeredRank * centeredRank - uniformRankVariance;
    let deviation = f32(frequency) - expected;
    terms = vec4<f32>(deviation * deviation, weight * deviation, weight * weight,
      centeredRank * deviation);
  }
  rankStatistics[rank] = terms;
  workgroupBarrier();
  for (var stride = 128u; stride > 0u; stride /= 2u) {
    if (rank < stride) {
      rankStatistics[rank] += rankStatistics[rank + stride];
    }
    workgroupBarrier();
  }
  if (rank != 0u) { return; }
  let invalidCount = rankCounts[rankCountsOffset + RANK_COUNT];
  let validSettings = validReliabilitySettings(parameters[parametersOffset],
    parameters[parametersOffset + 1u], parameters[parametersOffset + 2u]);
  var verdict = ${z.insufficientData}u;
  var statistic = getNaN();
  var probability = getNaN();
  if (!validSettings) {
    verdict = ${z.invalidParameters}u;
  } else if (count > 0u) {
    let summary = rankStatistics[0];
    statistic = summary.x / expected;
    if (count >= RANK_COUNT * u32(MINIMUM_EXPECTED_COUNT)) {
      probability = getChiSquareSurvivalValue(statistic, MEMBER_COUNT);
      let significance = bitcast<f32>(parameters[parametersOffset + 2u]);
      verdict = ${z.calibrated}u;
      if (probability < significance) {
        let contrastStatistic = summary.y * summary.y / (expected * summary.z);
        let contrastProbability = getChiSquareSurvivalValue(contrastStatistic, 1.0);
        let linearStatistic = summary.w * summary.w / (f32(count) * uniformRankVariance);
        let linearProbability = getChiSquareSurvivalValue(linearStatistic, 1.0);
        verdict = ${z.otherMiscalibration}u;
        if (contrastProbability < significance && linearProbability >= significance) {
          verdict = select(${z.overDispersed}u,
            ${z.underDispersed}u, summary.y > 0.0);
        }
      }
    }
  }
  chiSquareStatistic[chiSquareStatisticOffset] = statistic;
  pValue[pValueOffset] = probability;
  verdictWords[verdictWordsOffset] = verdict;
  verdictWords[verdictWordsOffset + 1u] = u32(validSettings && invalidCount == 0u);
  verdictWords[verdictWordsOffset + 2u] = count;
  verdictWords[verdictWordsOffset + 3u] = invalidCount; `}),E(e,{id:`${t}-publish-status`,operation:U,variant:`publish-status`,bindings:[{name:`verdictWords`,view:F,type:`u32`,access:`read`},{name:`verdict`,view:f.status.verdict,type:`u32`,access:`read_write`},{name:`complete`,view:f.status.complete,type:`u32`,access:`read_write`},{name:`validCount`,view:f.status.validCount,type:`u32`,access:`read_write`},{name:`invalidCount`,view:f.status.invalidCount,type:`u32`,access:`read_write`},{name:`approximation`,view:f.status.approximation,type:`u32`,access:`read_write`}],invocationCount:1,body:`
  verdict[verdictOffset] = verdictWords[verdictWordsOffset];
  complete[completeOffset] = verdictWords[verdictWordsOffset + 1u];
  validCount[validCountOffset] = verdictWords[verdictWordsOffset + 2u];
  invalidCount[invalidCountOffset] = verdictWords[verdictWordsOffset + 3u];
  approximation[approximationOffset] = 1u; `})),P}function W(e,t,n,r,i,a,o,s,c){let l=r.length,u=d(e,`${t}-histogram`,`uint32`,l),f=d(e,`${t}-first-sums`,`float32`,l),p=d(e,`${t}-second-sums`,`float32`,l);return[...new h({id:`${t}-counts`,input:n,domain:[0,Math.max(1,l-1)],output:u}).getCommandNodes(e),...y(e,{id:t,operation:U,segmentCount:l,segmentKeys:n,reductions:[{name:`first`,contributions:i,output:f},{name:`second`,contributions:a,output:p}]}),E(e,{id:`${t}-publish`,operation:U,variant:c?`spread-skill`:`reliability`,bindings:[{name:`histogram`,view:u,type:`u32`,access:`read`},{name:`firstSums`,view:f,type:`f32`,access:`read`},{name:`secondSums`,view:p,type:`f32`,access:`read`},...c?[{name:`scales`,view:c,type:`u32`,access:`read`}]:[],{name:`counts`,view:r,type:`u32`,access:`read_write`},{name:`firstOutput`,view:o,type:`f32`,access:`read_write`},{name:`secondOutput`,view:s,type:`f32`,access:`read_write`}],invocationCount:l,declarations:w,body:`
  let count = histogram[histogramOffset + index];
  counts[countsOffset + index] = count;
  if (count == 0u) {
    firstOutput[firstOutputOffset + index] = getNaN();
    secondOutput[secondOutputOffset + index] = getNaN();
    return;
  }
  let firstMean = firstSums[firstSumsOffset + index] / f32(count);
  let secondMean = secondSums[secondSumsOffset + index] / f32(count);
  ${c?`
  let scaleBase = scalesOffset + index * 2u;
  firstOutput[firstOutputOffset + index] = sqrt(firstMean) * bitcast<f32>(scales[scaleBase]);
  secondOutput[secondOutputOffset + index] = sqrt(secondMean) * bitcast<f32>(scales[scaleBase + 1u]);
  `:`
  firstOutput[firstOutputOffset + index] = firstMean;
  secondOutput[secondOutputOffset + index] = secondMean;
  `}`})]}var G=[`validity`,`mean`,`standardDeviation`,`empiricalCRPS`,`gaussianCRPS`],K=[`cellCount`,`rootMeanSquareSpread`,`rootMeanSquaredError`],q=[`cellCount`,`meanProbability`,`observedFrequency`],J=[`complete`,`approximation`,`invalidCount`,`validCount`,`verdict`],Y=[`chiSquareStatistic`,`pValue`],ae=1024,oe=class{id;estimatedCommandNodeCount=ae;props;views;constructor(t){let n=f(t,[`id`,`ensemble`,`observations`,`mask`,`memberCount`,`cellCount`,`spreadBinCount`,`probabilityBinCount`,`parameters`,`output`]),a=n.id??`ensemble-reliability`;this.id=a;let{memberCount:u,cellCount:d,spreadBinCount:p,probabilityBinCount:h}=n;o(a,`memberCount`,u,2,128),o(a,`cellCount`,d,1,ee),o(a,`spreadBinCount`,p,1,64),o(a,`probabilityBinCount`,h,1,64),c(a,this.estimatedCommandNodeCount);let g=n.output;e(a,g!=null,`output must provide the required views`);let _=f(g,[...G,...Y,`rankHistogram`,`spreadSkill`,`reliability`,`status`]);e(a,_.spreadSkill!=null,`output.spreadSkill must provide the required views`),e(a,_.reliability!=null,`output.reliability must provide the required views`),e(a,_.status!=null,`output.status must provide the required views`),r(a,_.status,J,e=>`output.status.${String(e)} is unsupported`);let v=Object.freeze({..._,spreadSkill:f(_.spreadSkill,K),reliability:f(_.reliability,q),status:f(_.status,J)}),y={ensemble:n.ensemble,observations:n.observations,mask:n.mask,parameters:n.parameters},b=(e,t,n,r)=>{s(t,[n],`${a} ${e}`,a),i(a,e,t,r)};b(`ensemble`,y.ensemble,`float32`,u*d),b(`observations`,y.observations,`float32`,d),b(`parameters`,y.parameters,`uint32`,4),y.mask!==void 0&&b(`mask`,y.mask,`uint32`,d);let x={},S=(e,t,n,r)=>{let i=`output.${e}`;b(i,t,n,r),x[i]=t};for(let e of G)S(e,v[e],e===`validity`?`uint32`:`float32`,d);S(`rankHistogram`,v.rankHistogram,`uint32`,u+1);for(let e of K)S(`spreadSkill.${e}`,v.spreadSkill[e],e===`cellCount`?`uint32`:`float32`,p);for(let e of q)S(`reliability.${e}`,v.reliability[e],e===`cellCount`?`uint32`:`float32`,h);for(let e of Y)S(e,v[e],`float32`,1);for(let e of J)S(`status.${e}`,v.status[e],`uint32`,1);l(a,x,y),m(a,x,{strictAlignedBindings:!0}),this.views={...y,...x},this.props=Object.freeze({...n,output:v})}getCommandNodes(e){let{id:r,props:i}=this;n(r,e,Object.values(this.views)),p(e,r,this.views);for(let[n,o,s]of[[`private rank histogram`,i.memberCount+2,`reduce memberCount`],[`cell scratch`,i.cellCount*4,`reduce cellCount`],[`spread scale scratch`,i.spreadBinCount*2,`reduce spreadBinCount`],[`diagram segment offsets`,Math.max(i.spreadBinCount,i.probabilityBinCount)+1,`reduce diagram bin counts`]]){let i=o*4;t(e.device,r,n,i,s),a(r,`${n} byteLength`,i,e.device.limits.maxBufferSize)}return a(r,`storage bindings per kernel`,8,e.device.limits.maxStorageBuffersPerShaderStage),ie(e,r,i)}},X={cellCount:1024,memberCount:8,spreadBinCount:6,probabilityBinCount:8},Z=[.1,.26,.46,.9],Q=[.61,.26,.97,.9],$=[0,1],se=[0,1.5],ce=[0,2],le=14,ue=k({parameters:P,caption:`Eight synthetic Gaussian forecasts per cell with spread scaled to 70% of observations.`,createInputs({random:e}){let t=()=>Math.sqrt(-2*Math.log(1-e()))*Math.cos(2*Math.PI*e());return{observations:Float32Array.from({length:X.cellCount},t),ensemble:Float32Array.from({length:X.cellCount*X.memberCount},()=>.7*t())}},build(e,t){let{cellCount:n,memberCount:r,spreadBinCount:i,probabilityBinCount:a}=X,o=e.allocate(`parameters`,`uint32`,4),s=e.allocate(`mean-probability`,`float32`,a),c=e.allocate(`observed-frequency`,`float32`,a),l=e.allocate(`rms-spread`,`float32`,i),u=e.allocate(`rmse`,`float32`,i);return e.graph.add(new oe({...X,ensemble:e.upload(`ensemble`,`float32`,t.ensemble).view,observations:e.upload(`observations`,`float32`,t.observations).view,parameters:o.view,output:{validity:e.allocate(`validity`,`uint32`,n).view,mean:e.allocate(`mean`,`float32`,n).view,standardDeviation:e.allocate(`standard-deviation`,`float32`,n).view,empiricalCRPS:e.allocate(`empirical-crps`,`float32`,n).view,gaussianCRPS:e.allocate(`gaussian-crps`,`float32`,n).view,rankHistogram:e.allocate(`rank-histogram`,`uint32`,r+1).view,spreadSkill:{cellCount:e.allocate(`spread-count`,`uint32`,i).view,rootMeanSquareSpread:l.view,rootMeanSquaredError:u.view},reliability:{cellCount:e.allocate(`probability-count`,`uint32`,a).view,meanProbability:s.view,observedFrequency:c.view},chiSquareStatistic:e.allocate(`chi-square`,`float32`,1).view,pValue:e.allocate(`p-value`,`float32`,1).view,status:{complete:e.allocate(`complete`,`uint32`,1).view,approximation:e.allocate(`approximation`,`uint32`,1).view,invalidCount:e.allocate(`invalid-count`,`uint32`,1).view,validCount:e.allocate(`valid-count`,`uint32`,1).view,verdict:e.allocate(`verdict`,`uint32`,1).view}}})),{outputs:{meanProbability:s,observedFrequency:c,rootMeanSquareSpread:l,rootMeanSquaredError:u},update:({threshold:e,spreadBinWidth:t})=>o.write(te({threshold:e,spreadBinWidth:t}))}},interaction:A(P,{kind:`pad`,hint:`threshold right, bin width up`,x:`threshold`,y:`spreadBinWidth`,decorate:(e,t)=>({glyphs:[{shape:`crosshair`,at:[t.x,t.y]}]})}),draw:({outputs:e,theme:t,world:n})=>{let r=M({rectangle:N(n,Z),x:{range:$,ticks:[0,.5,1],title:`Forecast probability`},y:{range:$,ticks:[0,.5,1],title:`Observed frequency`}}),i=M({rectangle:N(n,Q),x:{range:se,ticks:[0,.5,1,1.5],title:`RMS spread`},y:{range:ce,ticks:[0,1,2],title:`RMSE`}});return[{layer:`text`,context:!0,...j(r.grid,i.grid)},{layer:`chart`,kind:`scatter`,values:e.observedFrequency,xValues:e.meanProbability,xRange:$,range:$,rectangle:Z,color:[...t.categories[0],1],radius:le},{layer:`chart`,kind:`scatter`,values:e.rootMeanSquaredError,xValues:e.rootMeanSquareSpread,xRange:se,range:ce,rectangle:Q,color:[...t.categories[1],1],radius:le},{layer:`text`,context:!0,...j(r,i)}]}});export{ue as default};