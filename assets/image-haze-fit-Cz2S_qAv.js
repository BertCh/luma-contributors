import{C as e,D as t,M as n,N as r,O as i,_ as a,i as o,j as s,v as c,w as l,x as u}from"./gpu-contributor-utils-OuVhDNj4.js";import{r as d}from"./analysis-validation-error-CvcPbFHS.js";import{p as f,r as p}from"./wgsl-common-BKrfDSni.js";import{rt as m}from"./dist-DkmyNt-b.js";import{d as h,g,n as _}from"./construction-snapshot-DoJVhTks.js";import{i as v}from"./graph-chunk-dispatch-DLy3DHz3.js";import{c as y,o as b,s as ee,t as x,u as S}from"./wgsl-kernel-nodes-fscJqtt3.js";import{a as C}from"./raster-grid-metadata-DO6MhI3g.js";import{t as te}from"./gpu-histogram-DnBGJTMB.js";import{n as ne}from"./gpu-raster-morphology-DMWgd1kG.js";import{c as w,l as re,r as T,s as E}from"./fixed-point-accumulator-UHrsJ1AF.js";import{n as D}from"./uint64-wgsl-j3I60ZlC.js";import{n as O}from"./define-run-CmSjKmXo.js";import{o as k,r as A,s as j}from"./gestures-1xRYRQUE.js";import{Cs as M}from"./entry-preview-BpX85BBF.js";var N=10,P=2**24,F=2**-126,I=(2-2**-23)*2**127,L=Math.fround(1e-6),R=Math.fround(1e-12),z=1e3;function ie(e={}){let t=`image-haze-fit`,{minimumRange:n=200,maximumRange:r=15e4,minimumTransmission:i=.05,minimumExtinction:o=1e-7,maximumExtinction:s=.001,minimumSkyCount:c=20,minimumBandCount:l=40,minimumTailCount:f=5,maximumLogRangeJump:p=.12,fitTolerance:m=.001}=e;u(t,`parameters.minimumRange`,n,F,I),u(t,`parameters.maximumRange`,r,F,I),d(t,Math.fround(Math.log(Math.fround(r)))>Math.fround(Math.log(Math.fround(n))),`parameters.maximumRange must have a greater float32 log than parameters.minimumRange`),u(t,`parameters.minimumTransmission`,i,L,1),u(t,`parameters.minimumExtinction`,o,R,z),u(t,`parameters.maximumExtinction`,s,R,z),d(t,Math.fround(Math.log(Math.fround(s)))>Math.fround(Math.log(Math.fround(o))),`parameters.maximumExtinction must have a greater float32 log than parameters.minimumExtinction`),a(t,`parameters.minimumSkyCount`,c,1,P),a(t,`parameters.minimumBandCount`,l,1,P),a(t,`parameters.minimumTailCount`,f,1,P),u(t,`parameters.maximumLogRangeJump`,p,0,I),u(t,`parameters.fitTolerance`,m,0,1);let h=new Float32Array(33);return h.set([n,r,i,o,s,c,l,f,p,m]),B(h),h}function B(e){let t=new Uint32Array(e.buffer),n=t[0],r=t[1],i=Math.log(e[0]),a=Math.log(e[1])-i,o=V(n),s=V(r),c=new Float32Array(1),l=new Uint32Array(c.buffer);for(let e=1;e<24;e++){let u=o**BigInt(24-e)*s**BigInt(e),d=e=>V(e)**BigInt(24)>=u;c[0]=Math.exp(i+e/24*a);let f=Math.min(r,Math.max(n+1,l[0]));for(;!d(f);)f++;for(;f>n+1&&d(f-1);)f--;t[N+e-1]=f}}function V(e){return BigInt(e&8388607|8388608)<<BigInt((e>>>23)-1)}var H=`
${f}
const MINIMUM_RANGE: u32 = 0u;
const MAXIMUM_RANGE: u32 = 1u;
const MINIMUM_TRANSMISSION: u32 = 2u;
const MINIMUM_EXTINCTION: u32 = 3u;
const MAXIMUM_EXTINCTION: u32 = 4u;
const MINIMUM_SKY_COUNT: u32 = 5u;
const MINIMUM_BAND_COUNT: u32 = 6u;
const MINIMUM_TAIL_COUNT: u32 = 7u;
const MAXIMUM_LOG_RANGE_JUMP: u32 = 8u;
const FIT_TOLERANCE: u32 = 9u;
const BAND_CUTOFF_OFFSET: u32 = ${N}u;
fn parameter(word: u32) -> f32 { return parameters[parametersOffset + word]; }
fn validHazeParameters() -> bool {
  for (var word = 0u; word < BAND_CUTOFF_OFFSET; word++) {
    if (!isFiniteValue(parameter(word))) { return false; }
  }
  if (parameter(MINIMUM_RANGE) < ${F} ||
      parameter(MAXIMUM_RANGE) <= parameter(MINIMUM_RANGE) ||
      parameter(MINIMUM_TRANSMISSION) < ${L} ||
      parameter(MINIMUM_TRANSMISSION) > 1.0 ||
      parameter(MINIMUM_EXTINCTION) < ${R} ||
      parameter(MAXIMUM_EXTINCTION) > ${z}.0 ||
      parameter(MAXIMUM_EXTINCTION) <= parameter(MINIMUM_EXTINCTION) ||
      parameter(MAXIMUM_LOG_RANGE_JUMP) < 0.0 ||
      parameter(FIT_TOLERANCE) < 0.0 || parameter(FIT_TOLERANCE) > 1.0) { return false; }
  for (var word = MINIMUM_SKY_COUNT; word <= MINIMUM_TAIL_COUNT; word++) {
    let count = parameter(word);
    if (count < 1.0 || count > ${P}.0 || count != floor(count)) { return false; }
  }
  let minimumRange = parameter(MINIMUM_RANGE);
  let maximumRange = parameter(MAXIMUM_RANGE);
  var previous = minimumRange;
  for (var word = BAND_CUTOFF_OFFSET; word < 33u; word++) {
    let cutoff = parameter(word);
    if (!(cutoff > minimumRange && cutoff >= previous && cutoff <= maximumRange)) { return false; }
    previous = cutoff;
  }
  return log(maximumRange) > log(minimumRange) &&
    log(parameter(MAXIMUM_EXTINCTION)) > log(parameter(MINIMUM_EXTINCTION));
}
`,ae=`
const FIT_BAND_COUNT: u32 = 0u;
const FIT_ITERATION_COUNT: u32 = 1u;
const FIT_CONVERGED: u32 = 2u;
const FIT_AIRLIGHT: u32 = 3u;
const FIT_PRIOR: u32 = 6u;
const FIT_PREVIOUS: u32 = 7u;
const FIT_PARAMETERS_VALID: u32 = 13u;
const FIT_AVAILABLE: u32 = 14u;
const SEARCH_CANDIDATE_COUNT: u32 = 65u;
const GOLDEN_FRACTION: f32 = 0.61803398875;
const FIT_MINIMUM_DENOMINATOR: f32 = 1e-12;
// Require several float32 epsilons of contrast at the channel's own airlight.
const FIT_RELATIVE_CONTRAST_MARGIN: f32 = 4.768371582e-7;
// Allow 32 float32 epsilons when comparing two evaluations of a 24-term score.
const FIT_SCORE_ROUNDING_MARGIN: f32 = 3.814697266e-6;
// Fixed refinement work per channel within one robust round on the 24-band table.
const SEARCH_REFINEMENTS: u32 = 28u;
fn transmission(distance: f32, extinction: f32) -> f32 {
  if (distance > 80.0 / extinction) { return 0.0; }
  return exp(-extinction * distance);
}
fn lostLight(distance: f32, extinction: f32, transmitted: f32) -> f32 {
  var lost = 1.0 - transmitted;
  if (transmitted > 0.0) {
    let depth = extinction * distance;
    if (depth < 0.125) {
      // Sixth-order Taylor series for -expm1(-depth), without subtracting near one.
      lost = depth * (1.0 - depth * (0.5 - depth * (1.0 / 6.0 -
        depth * (1.0 / 24.0 - depth * (1.0 / 120.0 - depth / 720.0)))));
    }
  }
  return lost;
}
fn extinctionSignal(distance: f32, lower: f32, upper: f32) -> f32 {
  let lowerTransmission = transmission(distance, lower);
  let upperTransmission = transmission(distance, upper);
  if (lowerTransmission > 0.5) {
    return lostLight(distance, upper, upperTransmission) - lostLight(distance, lower, lowerTransmission);
  }
  return lowerTransmission - upperTransmission;
}
fn fitResidual(response: f32, dark: f32, airlight: f32, transmitted: f32, lost: f32) -> f32 {
  let contrast = airlight - dark;
  var residual = (response - airlight) + contrast * transmitted;
  if (transmitted > 0.5) { residual = (response - dark) - contrast * lost; }
  return residual;
}
`;function oe(e,t){return`
  let hasSky = brightCount[brightCountOffset] != 0u;
  let parametersValid = validHazeParameters();
  let defaultAirlight = vec3<f32>(0.62, 0.70, 0.80);
  var airlight = defaultAirlight;
  if (hasSky) {
    for (var channel = 0u; channel < 3u; channel++) {
      airlight[channel] = bitcast<f32>(ranks[ranksOffset + 2u * (DARK_RANK_COUNT + channel)]);
    }
  }
  var bandCount = 0u;
  var darkMinimum = vec3<f32>(1.0);
  var sensitive = vec3<bool>(false);
  let minimumExtinction = parameter(MINIMUM_EXTINCTION);
  let maximumExtinction = parameter(MAXIMUM_EXTINCTION);
  for (var band = 0u; band < BAND_COUNT; band++) {
    let base = bandsOffset + BAND_WORDS * band;
    let weight = select(0.0, bands[base + BAND_WEIGHT], parametersValid);
    if (weight > 0.0) {
      bandCount++;
      for (var channel = 0u; channel < 3u; channel++) {
        darkMinimum[channel] = min(darkMinimum[channel], bands[base + BAND_INTENSITY + channel]);
        let distance = bands[base + channel];
        sensitive[channel] = sensitive[channel] ||
          extinctionSignal(distance, minimumExtinction, maximumExtinction) > 0.0;
      }
    }
    for (var channel = 0u; channel < 3u; channel++) {
      weights[weightsOffset + channel * BAND_COUNT + band] = weight;
    }
  }
  for (var channel = 0u; channel < 3u; channel++) {
    state[stateOffset + FIT_AIRLIGHT + channel] = select(getNaN(), airlight[channel], parametersValid);
    state[stateOffset + FIT_PREVIOUS + 2u * channel] = 0.0;
    state[stateOffset + FIT_PREVIOUS + 2u * channel + 1u] = 0.0;
  }
  // Four epsilons cover the sum decode and division errors. Per-tail quantization
  // adds at most 2^-33 of the mean: the upper rank contributes at least once and
  // both the accumulator headroom and the population are bounded by the grid size.
  let hasContrast = all(airlight - darkMinimum > FIT_RELATIVE_CONTRAST_MARGIN * airlight);
  let available = parametersValid && bandCount >= 3u && hasContrast && all(sensitive);
  state[stateOffset + FIT_BAND_COUNT] = f32(bandCount);
  state[stateOffset + FIT_ITERATION_COUNT] = 0.0;
  state[stateOffset + FIT_CONVERGED] = 0.0;
  state[stateOffset + FIT_PRIOR] = -1.0;
  state[stateOffset + FIT_PARAMETERS_VALID] = select(0.0, 1.0, parametersValid);
  state[stateOffset + FIT_AVAILABLE] = select(0.0, 1.0, available);
  ${e}
  if (!available) { ${t} }
`}var se=`
fn logExtinctionAt(candidate: u32) -> f32 {
  let lower = log(parameter(MINIMUM_EXTINCTION));
  let upper = log(parameter(MAXIMUM_EXTINCTION));
  return mix(lower, upper, f32(candidate) / f32(SEARCH_CANDIDATE_COUNT - 1u));
}
fn extinctionAtLog(logExtinction: f32) -> f32 {
  let lower = parameter(MINIMUM_EXTINCTION);
  let upper = parameter(MAXIMUM_EXTINCTION);
  if (logExtinction <= log(lower)) { return lower; }
  if (logExtinction >= log(upper)) { return upper; }
  return clamp(exp(logExtinction), lower, upper);
}

// The third component is half the objective's slope with respect to log extinction.
fn fitAt(channel: u32, logExtinction: f32, computeSlope: bool) -> vec3<f32> {
  let extinction = extinctionAtLog(logExtinction);
  let airlight = state[stateOffset + FIT_AIRLIGHT + channel];
  let prior = state[stateOffset + FIT_PRIOR];
  var numerator = 0.0;
  var denominator = 0.0;
  var weightSum = 0.0;
  var transmissions: array<f32, BAND_COUNT>;
  var lostFractions: array<f32, BAND_COUNT>;
  for (var band = 0u; band < BAND_COUNT; band++) {
    let weight = weights[weightsOffset + channel * BAND_COUNT + band];
    if (weight > 0.0) {
      let base = bandsOffset + BAND_WORDS * band;
      let response = bands[base + BAND_INTENSITY + channel];
      let distance = bands[base + channel];
      let transmitted = transmission(distance, extinction);
      let lost = lostLight(distance, extinction, transmitted);
      transmissions[band] = transmitted;
      lostFractions[band] = lost;
      numerator += weight * transmitted * fitResidual(response, 0.0, airlight, transmitted, lost);
      denominator += weight * transmitted * transmitted;
      weightSum += weight;
    }
  }
  if (prior >= 0.0) {
    let priorWeight = 0.5 * weightSum;
    numerator += priorWeight * prior;
    denominator += priorWeight;
  }
  var dark = 0.0;
  if (denominator > FIT_MINIMUM_DENOMINATOR) {
    dark = clamp(numerator / denominator, 0.0, airlight);
  }
  let contrast = airlight - dark;
  var objective = 0.0;
  var directSlope = 0.0;
  var darkSlopeNumerator = 0.0;
  var residualTransmissionSum = 0.0;
  for (var band = 0u; band < BAND_COUNT; band++) {
    let weight = weights[weightsOffset + channel * BAND_COUNT + band];
    if (weight > 0.0) {
      let base = bandsOffset + BAND_WORDS * band;
      let response = bands[base + BAND_INTENSITY + channel];
      let transmitted = transmissions[band];
      let residual = fitResidual(response, dark, airlight, transmitted, lostFractions[band]);
      if (bands[base + channel] > 1.0 / parameter(MINIMUM_EXTINCTION)) {
        // For thick bands subtract the candidate-independent (response - airlight)^2
        // before accumulation, so the transmission-dependent terms survive rounding.
        let correction = contrast * transmitted;
        objective += weight * correction * (2.0 * (response - airlight) + correction);
      } else {
        objective += weight * residual * residual;
      }
      if (computeSlope && transmitted > 0.0) {
        let transmissionSlope = -(extinction * bands[base + channel]) * transmitted;
        let weightedResidual = weight * residual;
        directSlope += weightedResidual * contrast * transmissionSlope;
        residualTransmissionSum += weightedResidual * transmitted;
        // For the interior profiled dark value, accumulate numerator' - dark * denominator'.
        darkSlopeNumerator += weight * transmissionSlope * (residual + contrast * transmitted);
      }
    }
  }
  // A clamped dark value or Rigi's small-denominator zero branch has zero dark slope.
  var darkSlope = 0.0;
  if (dark > 0.0 && dark < airlight) {
    darkSlope = darkSlopeNumerator / denominator;
  }
  return vec3<f32>(objective, dark, directSlope - darkSlope * residualTransmissionSum);
}
`,ce=`
  let channel = index / SEARCH_CANDIDATE_COUNT;
  let candidate = index % SEARCH_CANDIDATE_COUNT;
  let fit = fitAt(channel, logExtinctionAt(candidate), false);
  scores[scoresOffset + index] = fit.x;
`,le=`
  let base = scoresOffset + index * SEARCH_CANDIDATE_COUNT;
  var best = 0u;
  for (var candidate = 1u; candidate < SEARCH_CANDIDATE_COUNT; candidate++) {
    if (scores[base + candidate] < scores[base + best]) { best = candidate; }
  }
  var lower = logExtinctionAt(best - min(best, 1u));
  var upper = logExtinctionAt(min(best + 1u, SEARCH_CANDIDATE_COUNT - 1u));
  var chosen = logExtinctionAt(best);
  var chosenFit = fitAt(index, chosen, false);
  let lowerFit = fitAt(index, lower, true);
  let upperFit = fitAt(index, upper, true);
  if (lowerFit.z < 0.0 && upperFit.z > 0.0) {
    // Near a minimum with nonzero residuals, differences between objective values can round to
    // zero even when the extinction difference materially changes dehazing at large ranges.
    for (var refinement = 0u; refinement < SEARCH_REFINEMENTS; refinement++) {
      let middle = 0.5 * (lower + upper);
      if (middle == lower || middle == upper) { break; }
      let midpointFit = fitAt(index, middle, true);
      if (midpointFit.z < 0.0) { lower = middle; }
      else { upper = middle; }
    }
    let midpoint = 0.5 * (lower + upper);
    let midpointFit = fitAt(index, midpoint, false);
    if (midpointFit.x - chosenFit.x <= FIT_SCORE_ROUNDING_MARGIN * max(abs(chosenFit.x), abs(midpointFit.x))) {
      chosen = midpoint;
      chosenFit = midpointFit;
    }
  } else {
    // Keep the objective search when the bracket has no interior slope sign change, including
    // solutions at either requested extinction bound.
    var first = upper - GOLDEN_FRACTION * (upper - lower);
    var second = lower + GOLDEN_FRACTION * (upper - lower);
    var firstFit = fitAt(index, first, false);
    var secondFit = fitAt(index, second, false);
    for (var refinement = 0u; refinement < SEARCH_REFINEMENTS; refinement++) {
      if (firstFit.x <= secondFit.x) {
        upper = second;
        second = first;
        secondFit = firstFit;
        first = upper - GOLDEN_FRACTION * (upper - lower);
        firstFit = fitAt(index, first, false);
      } else {
        lower = first;
        first = second;
        firstFit = secondFit;
        second = lower + GOLDEN_FRACTION * (upper - lower);
        secondFit = fitAt(index, second, false);
      }
    }
    let midpoint = 0.5 * (lower + upper);
    let midpointFit = fitAt(index, midpoint, false);
    if (midpointFit.x < chosenFit.x) {
      chosen = midpoint;
      chosenFit = midpointFit;
    }
  }
  coefficients[coefficientsOffset + 2u * index] = extinctionAtLog(chosen);
  coefficients[coefficientsOffset + 2u * index + 1u] = chosenFit.y;
`;function ue(e){return`
  if (state[stateOffset + FIT_AVAILABLE] == 0.0 || state[stateOffset + FIT_CONVERGED] != 0.0) { return; }
  let iteration = state[stateOffset + FIT_ITERATION_COUNT] + 1.0;
  state[stateOffset + FIT_ITERATION_COUNT] = iteration;
  let lower = parameter(MINIMUM_EXTINCTION);
  let upper = parameter(MAXIMUM_EXTINCTION);
  var change = 0.0;
  var prior = 0.0;
  for (var channel = 0u; channel < 3u; channel++) {
    let extinction = coefficients[coefficientsOffset + 2u * channel];
    let dark = coefficients[coefficientsOffset + 2u * channel + 1u];
    let contrast = state[stateOffset + FIT_AIRLIGHT + channel] - dark;
    // A dark radiance clamped to airlight gives a constant prediction, even if
    // transmission itself varies with extinction.
    var sensitive = false;
    if (contrast > 0.0) {
      for (var band = 0u; band < BAND_COUNT; band++) {
        let base = bandsOffset + BAND_WORDS * band;
        if (bands[base + BAND_WEIGHT] > 0.0 &&
            contrast * extinctionSignal(bands[base + channel], lower, upper) > 0.0) {
          sensitive = true;
          break;
        }
      }
    }
    if (!sensitive) {
      state[stateOffset + FIT_AVAILABLE] = 0.0;
      ${e}
      return;
    }
    let previous = stateOffset + FIT_PREVIOUS + 2u * channel;
    change = max(change, abs(extinction - state[previous]) / extinction);
    change = max(change, abs(dark - state[previous + 1u]));
    state[previous] = extinction;
    state[previous + 1u] = dark;
    prior += dark;
  }
  state[stateOffset + FIT_PRIOR] = prior / 3.0;
  if (iteration >= 2.0 && change <= parameter(FIT_TOLERANCE)) {
    state[stateOffset + FIT_CONVERGED] = 1.0;
    ${e}
    return;
  }

  // Insertion into a bounded residual table yields Rigi's upper median absolute residual.
  var ordered: array<f32, 3u * BAND_COUNT>;
  var residuals: array<f32, 3u * BAND_COUNT>;
  var count = 0u;
  for (var channel = 0u; channel < 3u; channel++) {
    let extinction = coefficients[coefficientsOffset + 2u * channel];
    let dark = coefficients[coefficientsOffset + 2u * channel + 1u];
    let airlight = state[stateOffset + FIT_AIRLIGHT + channel];
    for (var band = 0u; band < BAND_COUNT; band++) {
      let base = bandsOffset + BAND_WORDS * band;
      if (bands[base + BAND_WEIGHT] > 0.0) {
        let distance = bands[base + channel];
        let transmitted = transmission(distance, extinction);
        let residual = abs(fitResidual(bands[base + BAND_INTENSITY + channel], dark, airlight,
          transmitted, lostLight(distance, extinction, transmitted)));
        residuals[channel * BAND_COUNT + band] = residual;
        var position = count;
        // This table has exactly 3 * BAND_COUNT slots, independent of image dimensions.
        for (var shift = 0u; shift < 3u * BAND_COUNT; shift++) {
          if (position == 0u) { break; }
          if (ordered[position - 1u] <= residual) { break; }
          ordered[position] = ordered[position - 1u];
          position--;
        }
        ordered[position] = residual;
        count++;
      }
    }
  }
  let scale = 2.5 * max(0.01, 1.4826 * ordered[count / 2u]);
  for (var channel = 0u; channel < 3u; channel++) {
    for (var band = 0u; band < BAND_COUNT; band++) {
      let baseWeight = bands[bandsOffset + BAND_WORDS * band + BAND_WEIGHT];
      if (baseWeight > 0.0) {
        let relative = residuals[channel * BAND_COUNT + band] / scale;
        weights[weightsOffset + channel * BAND_COUNT + band] = baseWeight / (1.0 + relative * relative);
      }
    }
  }
`}var de=`
  let source = samplesOffset + 4u * index;
  let destination = dehazedOffset + 3u * index;
  let distance = samples[source + 3u];
  let sourceValid = min(min(samples[source], samples[source + 1u]), min(samples[source + 2u], distance)) >= 0.0;
  let fitted = state[stateOffset + FIT_AVAILABLE] != 0.0 && state[stateOffset + FIT_ITERATION_COUNT] > 0.0;
  let valid = sourceValid && state[stateOffset + FIT_PARAMETERS_VALID] != 0.0 &&
    (distance == 0.0 || fitted);
  let floor = parameter(MINIMUM_TRANSMISSION);
  validity[validityOffset + index] = select(0u, 1u, valid);
  for (var channel = 0u; channel < 3u; channel++) {
    var recovered = getNaN();
    if (valid) {
      recovered = samples[source + channel];
      if (distance > 0.0 && floor < 1.0) {
        let airlight = state[stateOffset + FIT_AIRLIGHT + channel];
        let extinction = state[stateOffset + FIT_PREVIOUS + 2u * channel];
        let unfloored = transmission(distance, extinction);
        let transmitted = max(floor, unfloored);
        if (transmitted > 0.5) {
          let lost = min(1.0 - floor, lostLight(distance, extinction, unfloored));
          if (lost > 0.0) { recovered += (recovered - airlight) * (lost / transmitted); }
        } else {
          recovered = airlight + (recovered - airlight) / transmitted;
        }
      }
    }
    dehazed[destination + channel] = recovered;
  }
`,fe=28,pe=6,U=`
const BAND_COUNT: u32 = 24u;
const BAND_WORDS: u32 = 7u;
// The table stores three channel distances, their shared weight, then three channel means.
const BAND_WEIGHT: u32 = 3u;
const BAND_INTENSITY: u32 = 4u;
const SKY_GROUP: u32 = 24u;
const PREFERRED_SKY_GROUP: u32 = 25u;
const INVALID_GROUP: u32 = 26u;
const EXCLUDED_GROUP: u32 = 27u;
const DARK_RANK_COUNT: u32 = 144u;
const DIGIT_COUNT: u32 = 256u;
const SKY_KEY_WORDS: u32 = ${pe}u;
const INACTIVE_RANK: u32 = 0xffffffffu;
// Integer percentile arithmetic without multiplying the whole population.
fn rankFloor(population: u32, numerator: u32, denominator: u32) -> u32 {
  return (population / denominator) * numerator + ((population % denominator) * numerator) / denominator;
}
`;function me(e,t,n,r,i,a){return`
  let raw = inputValues[inputValuesOffset + index];
  var value = -1.0;
  if (true
      ${a?`&& cameraRangeComplete[cameraRangeCompleteOffset] == 1u`:``}
      ${i?`&& inputValidity[inputValidityOffset + index] != 0u`:``}) {
    ${a?`if (bitcast<u32>(raw) == 0x7f800000u && skyMask[skyMaskOffset + index] != 0u) {
      value = 0.0;
    } else `:``}if (isFiniteValue(raw)
        ${r===void 0?``:`&& raw != ${S(r)}`}) {
      let calibrated = ${t===1&&n===0?`raw`:`raw * ${S(t)} + ${S(n)}`};
      if (isFiniteValue(calibrated) && calibrated >= 0.0 ${e<3?`&& calibrated <= 1.0`:``}) {
        // Canonical positive zero maintains the unsigned float-bit ordering used for ranks.
        value = select(calibrated, 0.0, bitcast<u32>(calibrated) == 0x80000000u);
      }
    }
  }
  samples[samplesOffset + 4u * index + ${e}u] = value;
`}var he=`
override IMAGE_WIDTH: u32;
override IMAGE_HEIGHT: u32;
fn rangeAt(row: u32) -> f32 { return samples[samplesOffset + 4u * row + 3u]; }
fn separates(firstLogRange: f32, secondRange: f32, threshold: f32) -> bool {
  if (secondRange <= 0.0) { return true; }
  return abs(log(secondRange) - firstLogRange) > threshold;
}
`,ge=`
  let threshold = parameter(MAXIMUM_LOG_RANGE_JUMP);
  var edge = false;
  if (threshold > 0.0 && isFiniteValue(threshold)) {
    let distance = rangeAt(index);
    if (distance <= 0.0) {
      edge = true;
    } else {
      let row = index / IMAGE_WIDTH;
      let column = index % IMAGE_WIDTH;
      let logDistance = log(distance);
      if (column > 0u) { edge = separates(logDistance, rangeAt(index - 1u), threshold); }
      if (column + 1u < IMAGE_WIDTH) {
        edge = edge || separates(logDistance, rangeAt(index + 1u), threshold);
      }
      if (row > 0u) { edge = edge || separates(logDistance, rangeAt(index - IMAGE_WIDTH), threshold); }
      if (row + 1u < IMAGE_HEIGHT) {
        edge = edge || separates(logDistance, rangeAt(index + IMAGE_WIDTH), threshold);
      }
    }
  }
  edges[edgesOffset + index] = select(0u, 1u, edge);
`;function _e(e,t){return`
  let sampleBase = samplesOffset + 4u * index;
  let distance = samples[sampleBase + 3u];
  let minimumRange = parameter(MINIMUM_RANGE);
  let maximumRange = parameter(MAXIMUM_RANGE);
  var group = EXCLUDED_GROUP;
  if (min(min(samples[sampleBase], samples[sampleBase + 1u]), min(samples[sampleBase + 2u], distance)) < 0.0) {
    group = INVALID_GROUP;
  } else if (${e?`mask[maskOffset + index] != 0u`:`true`}) {
    if (distance == 0.0) {
      group = ${t?`select(SKY_GROUP, PREFERRED_SKY_GROUP, skyMask[skyMaskOffset + index] != 0u)`:`SKY_GROUP`};
    } else if (edges[edgesOffset + index] == 0u &&
               minimumRange > 0.0 && isFiniteValue(maximumRange) &&
               distance >= minimumRange && distance < maximumRange) {
      var lower = 0u;
      var upper = BAND_COUNT;
      while (lower + 1u < upper) {
        let middle = (lower + upper) / 2u;
        if (distance >= parameter(BAND_CUTOFF_OFFSET + middle - 1u)) { lower = middle; }
        else { upper = middle; }
      }
      group = lower;
    }
  }
  groups[groupsOffset + index] = group;
`}var ve=`
${D}
// The exact integer in units of 2^-149, stored least significant word first.
alias SkyKey = array<u32, SKY_KEY_WORDS>;
fn addWeightedSkyKey(key: SkyKey, value: f32, weight: u32) -> SkyKey {
  let bits = bitcast<u32>(value);
  let exponent = bits >> 23u;
  let significand = (bits & 0x7fffffu) | select(0x800000u, 0u, exponent == 0u);
  let weighted = multiplyUint32Wide(significand, weight);
  let shift = max(exponent, 1u) - 1u;
  let first = shift / 32u;
  let bit = shift % 32u;
  let shifted = shiftLeftUint64(weighted, bit);
  var addends: SkyKey;
  addends[first] = shifted.y;
  addends[first + 1u] = shifted.x;
  addends[first + 2u] = shiftRightUint64(weighted, 64u - bit).y;
  var sum = key;
  var carry = 0u;
  for (var word = first; word < SKY_KEY_WORDS; word++) {
    let partial = sum[word] + addends[word];
    let result = partial + carry;
    carry = select(0u, 1u, partial < sum[word] || result < partial);
    sum[word] = result;
  }
  return sum;
}
fn luminanceKey(sampleBase: u32) -> SkyKey {
  var key: SkyKey;
  key = addWeightedSkyKey(key, samples[sampleBase], 2126u);
  key = addWeightedSkyKey(key, samples[sampleBase + 1u], 7152u);
  return addWeightedSkyKey(key, samples[sampleBase + 2u], 722u);
}
fn belongsToSky(group: u32, selectedSky: u32) -> bool {
  let preferredSky = group == PREFERRED_SKY_GROUP;
  return (selectedSky == PREFERRED_SKY_GROUP && preferredSky) ||
    (selectedSky == SKY_GROUP && (group == SKY_GROUP || preferredSky));
}
`,ye=`
  var selectedSky = EXCLUDED_GROUP;
  var population = 0u;
  if (validHazeParameters()) {
    let preferred = counts[countsOffset + PREFERRED_SKY_GROUP];
    let total = preferred + counts[countsOffset + SKY_GROUP];
    let minimum = u32(parameter(MINIMUM_SKY_COUNT));
    if (preferred >= minimum) {
      selectedSky = PREFERRED_SKY_GROUP;
      population = preferred;
    } else if (total >= minimum) {
      selectedSky = SKY_GROUP;
      population = total;
    }
  }
  skyChoice[skyChoiceOffset] = selectedSky;
  for (var word = 0u; word < SKY_KEY_WORDS; word++) { ranks[ranksOffset + word] = 0u; }
  ranks[ranksOffset + SKY_KEY_WORDS] = select(rankFloor(population, 2u, 5u), INACTIVE_RANK, population == 0u);
`,be=`
fn passesSkyCutoff(sampleBase: u32) -> bool {
  var key = luminanceKey(sampleBase);
  for (var remaining = SKY_KEY_WORDS; remaining > 0u; remaining--) {
    let word = remaining - 1u;
    let cutoff = skyRanks[skyRanksOffset + word];
    if (key[word] != cutoff) { return key[word] > cutoff; }
  }
  return true;
}
`,xe=`
  let group = groups[groupsOffset + index];
  if (belongsToSky(group, skyChoice[skyChoiceOffset]) &&
      passesSkyCutoff(samplesOffset + 4u * index)) {
    atomicAdd(&brightCount[brightCountOffset], 1u);
  }
`,Se=`
  var wanted = INACTIVE_RANK;
  if (index < DARK_RANK_COUNT) {
    let population = counts[countsOffset + index / 6u];
    if (population > 0u) {
      let last = population - 1u;
      // Ceil the lower percentile rank and floor the upper rank. The inclusive value
      // interval admits all ties at the selected boundaries without rounding interpolation.
      let lower = rankFloor(last, 1u, 100u) + select(0u, 1u, last % 100u != 0u);
      let upper = rankFloor(last, 9u, 100u);
      wanted = select(lower, upper, index % 2u == 1u);
    }
  } else {
    let population = brightCount[brightCountOffset];
    wanted = select(population / 2u, INACTIVE_RANK, population == 0u);
  }
  ranks[ranksOffset + 2u * index] = 0u;
  ranks[ranksOffset + 2u * index + 1u] = wanted;
`,Ce=`
override DIGIT_SHIFT: u32;
fn digitPrefixMask() -> u32 {
  return ~((255u << DIGIT_SHIFT) | ((1u << DIGIT_SHIFT) - 1u));
}
`,we=`
fn accumulateDigit(selection: u32, value: u32) {
  let state = ranksOffset + 2u * selection;
  let prefix = ranks[state];
  let enabled = ranks[state + 1u] != INACTIVE_RANK;
  if (enabled && ((value & digitPrefixMask()) == prefix)) {
    let digit = (value >> DIGIT_SHIFT) & 255u;
    atomicAdd(&histogram[histogramOffset + selection * DIGIT_COUNT + digit], 1u);
  }
}
`,Te=`
  if (!belongsToSky(groups[groupsOffset + index], skyChoice[skyChoiceOffset]) ||
      ranks[ranksOffset + SKY_KEY_WORDS] == INACTIVE_RANK) { return; }
  var key = luminanceKey(samplesOffset + 4u * index);
  for (var word = SKY_WORD + 1u; word < SKY_KEY_WORDS; word++) {
    if (key[word] != ranks[ranksOffset + word]) { return; }
  }
  let word = key[SKY_WORD];
  if ((word & digitPrefixMask()) == ranks[ranksOffset + SKY_WORD]) {
    atomicAdd(&histogram[histogramOffset + ((word >> DIGIT_SHIFT) & 255u)], 1u);
  }
`,Ee=`
  let group = groups[groupsOffset + index];
  let sampleBase = samplesOffset + 4u * index;
  if (group < BAND_COUNT) {
    for (var channel = 0u; channel < 3u; channel++) {
      let value = bitcast<u32>(samples[sampleBase + channel]);
      let selection = group * 6u + 2u * channel;
      accumulateDigit(selection, value);
      // Both ranks of a band/channel share the first digit histogram.
      if (DIGIT_SHIFT != 24u) { accumulateDigit(selection + 1u, value); }
    }
  } else if (belongsToSky(group, skyChoice[skyChoiceOffset]) &&
             passesSkyCutoff(sampleBase)) {
    for (var channel = 0u; channel < 3u; channel++) {
      accumulateDigit(DARK_RANK_COUNT + channel, bitcast<u32>(samples[sampleBase + channel]));
    }
  }
`;function De(e){return`
  let state = ranksOffset + ${e?`0u`:`index * 2u`};
  let rankIndex = state + ${e?`SKY_KEY_WORDS`:`1u`};
  let wordIndex = state${e?` + SKY_WORD`:``};
  var remaining = ranks[rankIndex];
  if (remaining == INACTIVE_RANK) { return; }
  let selection = ${e?`index`:`select(index, index - index % 2u, DIGIT_SHIFT == 24u && index < DARK_RANK_COUNT)`};
  let first = histogramOffset + selection * DIGIT_COUNT;
  for (var digit = 0u; digit < DIGIT_COUNT; digit++) {
    let population = histogram[first + digit];
    if (remaining < population) {
      ranks[wordIndex] |= digit << DIGIT_SHIFT;
      ranks[rankIndex] = remaining;
      break;
    }
    remaining -= population;
  }
`}function Oe(e,t){return`
${T}
const LOG_DISTANCE_UNIT_EXPONENT: i32 = ${e}i;
fn intensityUnitExponent(upperBits: u32) -> i32 {
  return getFixedPointUnitExponent(upperBits >> 23u, ${t}u);
}
`}function ke(e,t){return`
${Oe(e,t)}
${E(`statistics`)}
`}var Ae=`
  let group = groups[groupsOffset + index];
  if (group >= BAND_COUNT) { return; }
  let sampleBase = samplesOffset + 4u * index;
  let logDistance = log(samples[sampleBase + 3u]);
  for (var channel = 0u; channel < 3u; channel++) {
    let first = ranksOffset + (group * 6u + 2u * channel) * 2u;
    let intensity = samples[sampleBase + channel];
    let intensityKey = bitcast<u32>(intensity);
    if (intensityKey >= ranks[first] && intensityKey <= ranks[first + 2u]) {
      // The first 3 words per group store counts. Each 6-word block after the count array
      // stores two sums. Pass cells, not word indices, to the shared three-word accumulator.
      let cell = group * 3u + channel;
      atomicAdd(&statistics[statisticsOffset + cell], 1u);
      let unit = intensityUnitExponent(ranks[first + 2u]);
      addFixedPointToStatistics(BAND_COUNT + 2u * cell, quantizeFixedPoint(intensity, unit));
      addFixedPointToStatistics(BAND_COUNT + 2u * cell + 1u, quantizeFixedPoint(logDistance, LOG_DISTANCE_UNIT_EXPONENT));
    }
  }
`;function je(e,t){return`
${Oe(e,t)}
fn readSum(cell: u32, unitExponent: i32) -> f32 {
  let base = statisticsOffset + 3u * cell;
  let value = vec3<u32>(statistics[base], statistics[base + 1u], statistics[base + 2u]);
  return getFixedPointFloat(value, unitExponent);
}
`}var Me=`
  let destination = bandsOffset + index * BAND_WORDS;
  if (!validHazeParameters()) {
    bands[destination + BAND_WEIGHT] = 0.0;
    return;
  }
  let population = counts[countsOffset + index];
  var total = 0u;
  for (var band = 0u; band < BAND_COUNT; band++) {
    total += counts[countsOffset + band];
  }
  // round(0.002 * total), expressed as integer division without overflow.
  let minimumBandCount = max(u32(parameter(MINIMUM_BAND_COUNT)), (total + 250u) / 500u);
  var usable = population >= minimumBandCount;
  for (var channel = 0u; channel < 3u; channel++) {
    let cell = index * 3u + channel;
    let selected = statistics[statisticsOffset + cell];
    usable = usable && selected >= u32(parameter(MINIMUM_TAIL_COUNT));
    let divisor = f32(max(1u, selected));
    let first = ranksOffset + 4u * cell;
    let lowerBits = ranks[first];
    let upperBits = ranks[first + 2u];
    let lower = bitcast<f32>(lowerBits);
    let upper = bitcast<f32>(upperBits);
    var mean = upper;
    if (lowerBits != upperBits) {
      // Decode in units of the upper rank's power of two before dividing, so a dim
      // sum need not round in the subnormal range before forming its mean.
      let exponent = i32(max(upperBits >> 23u, 1u)) - 127i;
      let unit = intensityUnitExponent(upperBits);
      let normalized = readSum(BAND_COUNT + 2u * cell, unit - exponent);
      mean = clamp(ldexp(normalized / divisor, exponent), lower, upper);
    }
    bands[destination + BAND_INTENSITY + channel] = mean;
    let distance = exp(readSum(BAND_COUNT + 2u * cell + 1u, LOG_DISTANCE_UNIT_EXPONENT) / divisor);
    bands[destination + channel] = distance;
    usable = usable && isFiniteValue(distance);
  }
  bands[destination + BAND_WEIGHT] = select(0.0, sqrt(f32(population)), usable);
`,Ne=`GPUImageHazeFit`,Pe=[24,16,8,0],Fe=Array.from({length:21},(e,t)=>8*(20-t)),W=U+ae+H;function G(e,t){return{name:e,view:t,type:`f32`,access:`read`}}function K(e,t){return{name:e,view:t,type:`f32`,access:`read_write`}}function q(e,t){return{name:e,view:t,type:`u32`,access:`read`}}function J(e,t,n=!1){return{name:e,view:t,type:n?`atomic<u32>`:`u32`,access:`read_write`}}function Ie(e,t){let{id:n,pixelCount:r,width:i,height:a,depthEdgeRadius:s,maximumIterations:c,output:l}=t,u=[],d=(t,r)=>u.push(ee(e,{id:`${n}-${t}`,operation:Ne,workgroupSize:64,...r})),m=(t,r)=>h(e,`${n}-${t}`,`float32`,r),g=(t,r)=>h(e,`${n}-${t}`,`uint32`,r),_=(t,r,i=r.length)=>u.push(x(e,{id:`${n}-${t}`,operation:Ne,view:r,type:`u32`,value:`0u`,componentCount:i})),v=m(`samples`,4*r),y=g(`edges`,r),S=g(`groups`,r),C=g(`group-counts`,fe),T=G(`parameters`,t.parameters);t.bands.forEach((e,n)=>{let i=n===3?t.cameraRange:void 0;d(`load-band-${n}`,{invocationCount:r,bindings:[G(`inputValues`,e.values),K(`samples`,v),...e.validity?[q(`inputValidity`,e.validity)]:[],...i?[q(`cameraRangeComplete`,i.complete),q(`skyMask`,i.sky)]:[]],declarations:f,body:me(n,e.scale,e.offset,e.noDataValue,!!e.validity,!!i)})}),d(`depth-edges`,{invocationCount:r,bindings:[G(`samples`,v),T,J(`edges`,y)],declarations:H+he,constants:{IMAGE_WIDTH:i,IMAGE_HEIGHT:a},body:ge});let E=y;if(s>0){E=g(`expanded-edges`,r);let t=g(`expanded-edge-validity`,r),c=new ne({id:`${n}-expand-depth-edges`,width:i,height:a,radius:s,mode:`binary`,structuringElement:`square`,input:{id:`depth-edges`,format:`uint32`,storage:{kind:`buffer`,values:y}},output:E,outputValidity:t});u.push(...o(e,()=>c.addToGraph(e)))}d(`classify-samples`,{invocationCount:r,bindings:[G(`samples`,v),T,q(`edges`,E),J(`groups`,S),...t.mask?[q(`mask`,t.mask)]:[],...t.skyMask?[q(`skyMask`,t.skyMask)]:[]],declarations:U+H,body:_e(!!t.mask,!!t.skyMask)}),u.push(...new te({id:`${n}-cohort-histogram`,input:S,output:C,domain:[0,fe]}).getCommandNodes(e));let D=g(`sky-choice`,1),O=g(`sky-luminance-rank`,pe+1),k=g(`rgb-ranks`,294),A=g(`rank-histogram`,37632),j=g(`bright-sky-count`,1);d(`prepare-sky-rank`,{invocationCount:1,bindings:[q(`counts`,C),T,J(`skyChoice`,D),J(`ranks`,O)],declarations:U+H,body:ye});let M=[G(`samples`,v),q(`groups`,S),q(`skyChoice`,D)];for(let e of[`luminance`,`rgb`]){e===`rgb`&&(_(`reset-bright-count`,j),d(`count-bright-sky`,{invocationCount:r,bindings:[...M,q(`skyRanks`,O),J(`brightCount`,j,!0)],declarations:U+ve+be,body:xe}),d(`prepare-rgb-ranks`,{invocationCount:147,bindings:[q(`counts`,C),q(`brightCount`,j),J(`ranks`,k)],declarations:U,body:Se}));let t=e===`luminance`,n=t?1:147,i=t?O:k,a=t?`override SKY_WORD: u32;`:``;for(let o of t?Fe:Pe){let s={DIGIT_SHIFT:o%32,...t?{SKY_WORD:Math.floor(o/32)}:{}},c=`${e}-digit-${o}`;_(`${c}-reset`,A,n*256),d(`${c}-histogram`,{invocationCount:r,bindings:[...M,q(`ranks`,i),J(`histogram`,A,!0),...t?[]:[q(`skyRanks`,O)]],declarations:U+ve+Ce+(t?a:be+we),constants:s,body:t?Te:Ee}),d(`${c}-select`,{invocationCount:n,bindings:[J(`ranks`,i),q(`histogram`,A)],declarations:U+`override DIGIT_SHIFT: u32;`+a,constants:s,body:De(t)})}}let N=g(`dark-tail-statistics`,504),P=m(`dark-band-table`,168),F=re(90,r),I=w(r);_(`reset-dark-tail-statistics`,N),d(`accumulate-dark-tail-statistics`,{invocationCount:r,bindings:[G(`samples`,v),q(`groups`,S),q(`ranks`,k),J(`statistics`,N,!0)],declarations:U+ke(F,I),body:Ae}),d(`summarize-distance-bands`,{invocationCount:24,bindings:[q(`statistics`,N),q(`counts`,C),q(`ranks`,k),T,K(`bands`,P)],declarations:U+H+je(F,I),body:Me});let L=m(`fit-state`,15),R=m(`weights`,72),z=m(`coefficients`,6),ie=m(`search-scores`,195),B=b(e,{id:`${n}-fit-gate`,operation:Ne,shapes:[[195,64],[3,64]]});d(`initialize-fit`,{invocationCount:1,bindings:[G(`bands`,P),q(`ranks`,k),q(`brightCount`,j),T,K(`state`,L),K(`weights`,R),B.binding],declarations:W+p,body:oe(B.armWGSL,B.disarmWGSL)});let V=[T,G(`state`,L),G(`bands`,P),G(`weights`,R)];for(let e=0;e<c;e++)d(`score-extinction-${e}`,{invocationCount:195,...B.getGate(0),bindings:[...V,K(`scores`,ie)],declarations:W+se,body:ce}),d(`refine-extinction-${e}`,{invocationCount:3,...B.getGate(1),bindings:[...V,G(`scores`,ie),K(`coefficients`,z)],declarations:W+se,body:le}),d(`update-robust-fit-${e}`,{invocationCount:1,bindings:[T,G(`bands`,P),G(`coefficients`,z),K(`state`,L),K(`weights`,R),B.binding],declarations:W,body:ue(B.disarmWGSL)});d(`publish-coefficients`,{invocationCount:3,bindings:[G(`state`,L),K(`airlight`,l.airlight),K(`extinction`,l.extinction),...l.darkRadiance?[K(`darkRadiance`,l.darkRadiance)]:[]],declarations:ae+p,body:`
      let fitted = state[stateOffset + FIT_AVAILABLE] != 0.0 && state[stateOffset + FIT_ITERATION_COUNT] > 0.0;
      airlight[airlightOffset + index] = state[stateOffset + FIT_AIRLIGHT + index];
      extinction[extinctionOffset + index] = select(getNaN(), state[stateOffset + FIT_PREVIOUS + 2u * index], fitted);
      ${l.darkRadiance?`darkRadiance[darkRadianceOffset + index] = select(getNaN(), state[stateOffset + FIT_PREVIOUS + 2u * index + 1u], fitted);`:``}
    `}),d(`dehaze`,{invocationCount:r,bindings:[G(`state`,L),T,G(`samples`,v),K(`dehazed`,l.dehazed),J(`validity`,l.validity)],declarations:W+p,body:de});let Oe=[[`skySampleCount`,l.skySampleCount,`brightCount[brightCountOffset]`],[`bandCount`,l.bandCount,`u32(state[stateOffset + FIT_BAND_COUNT])`],[`approximation`,l.status?.approximation,`1u`],[`invalidCount`,l.status?.invalidCount,`counts[countsOffset + INVALID_GROUP]`]],Ie=[[`complete`,l.status?.complete,`select(0u, 1u, converged && brightCount[brightCountOffset] > 0u)`],[`iterationCount`,l.status?.iterationCount,`iterationCount`],[`converged`,l.status?.converged,`select(0u, 1u, converged)`],[`iterationLimitReached`,l.status?.iterationLimitReached,`select(0u, 1u, state[stateOffset + FIT_AVAILABLE] != 0.0 && iterationCount > 0u && !converged)`]];for(let[e,t]of[[`diagnostics`,Oe],[`iteration-status`,Ie]]){let n=t.flatMap(([e,t,n])=>t?[{field:e,view:t,expression:n}]:[]);n.length>0&&d(e,{invocationCount:1,bindings:[G(`state`,L),q(`brightCount`,j),q(`counts`,C),...n.map(({field:e,view:t})=>J(`${e}Out`,t))],declarations:U+ae,body:`
          let iterationCount = u32(state[stateOffset + FIT_ITERATION_COUNT]);
          let converged = state[stateOffset + FIT_CONVERGED] > 0.0;
          ${n.map(({field:e,expression:t})=>`${e}Out[${e}OutOffset] = ${t};`).join(`
`)}
        `})}return u}var Le=4294967295,Re=8,Y=8,ze=32,X=[`approximation`,`complete`,`iterationCount`,`converged`,`iterationLimitReached`,`invalidCount`],Be=class{id;estimatedCommandNodeCount;plan;constructor(e){this.plan=Ve(e),this.id=this.plan.id,this.estimatedCommandNodeCount=this.plan.estimatedCommandNodeCount}getCommandNodes(n){let{id:r,device:i,namedInputs:a,namedOutputs:o,requiredScratchBindingBytes:s}=this.plan;return d(r,n.device===i,`device must match the target graph device`),e(n.device,r,`haze fit scratch`,s,`use the construction device with its validated limits`),t(r,n,[...Object.values(a),...Object.values(o)]),Ie(n,this.plan)}};function Ve(e){let t=_(e,[`id`,`device`,`grid`,`image`,`range`,`mask`,`skyMask`,`cameraRangeComplete`,`parameters`,`depthEdgeRadius`,`maximumIterations`,`output`]),r=t.id??`image-haze-fit`,{device:o,mask:s,skyMask:u,cameraRangeComplete:f,parameters:p}=t;d(r,o?.type===`webgpu`,`device must support WebGPU`),d(r,!!t.grid,`grid must supply width, height and affine`);let{width:m,height:h,affine:g,pixelInterpretation:y}=_(t.grid,[`width`,`height`,`affine`,`pixelInterpretation`]);d(r,!!g,`grid must supply width, height and affine`);let b=C(r,{width:m,height:h,affine:g,pixelInterpretation:y});i(r,`grid sample word count`,4*b,Le);let ee=t.depthEdgeRadius??Math.min(Re,Math.max(1,Math.round(3*m/1024))),x=t.maximumIterations??4;a(r,`depthEdgeRadius`,ee,0,Re),a(r,`maximumIterations`,x,1,ze),d(r,!!t.image,`image must supply red, green and blue bands`);let{red:S,green:te,blue:ne}=_(t.image,[`red`,`green`,`blue`]),w={mask:s,skyMask:u,cameraRangeComplete:f,parameters:p},re=[[`image.red`,S],[`image.green`,te],[`image.blue`,ne],[`range`,t.range]].map(([e,t])=>{let n=He(r,o,e,t,b);return w[`${e}.storage.values`]=n.values,w[`${e}.validity`]=n.validity,n});Z(r,o,`parameters`,p,`float32`,33),s!==void 0&&Z(r,o,`mask`,s,`uint32`,b),u!==void 0&&Z(r,o,`skyMask`,u,`uint32`,b);let T;f!==void 0&&(d(r,u!=null,`cameraRangeComplete requires skyMask`),Z(r,o,`cameraRangeComplete`,f,`uint32`,1),T={complete:f,sky:u}),d(r,!!t.output,`output must supply airlight, extinction, dehazed and validity views`);let E=_(t.output,[`airlight`,`extinction`,`dehazed`,`validity`,`darkRadiance`,`skySampleCount`,`bandCount`,`status`]),D=E.status;D!==void 0&&(d(r,typeof D==`object`&&!!D,`output.status must map supported names to scalar views`),n(r,D,X,e=>`output.status.${String(e)} must be one of ${X.join(`, `)}`));let O=D&&_(D,X),k={...E,status:O},A={};for(let[e,t,n,i]of[[`airlight`,`float32`,3,!1],[`extinction`,`float32`,3,!1],[`dehazed`,`float32x3`,b,!1],[`validity`,`uint32`,b,!1],[`darkRadiance`,`float32`,3,!0],[`skySampleCount`,`uint32`,1,!0],[`bandCount`,`uint32`,1,!0]])i&&k[e]===void 0||(Z(r,o,`output.${e}`,k[e],t,n),A[`output.${e}`]=k[e]);for(let e of X){let t=O?.[e];t!==void 0&&(Z(r,o,`output.status.${e}`,t,`uint32`,1),A[`output.status.${e}`]=t)}v(r,A,{strictAlignedBindings:!0}),l(r,A,w);let j=Ue(r,o,m,h,b,ee),M=38+3*(25+x);return c(r,M),{id:r,device:o,width:m,height:h,pixelCount:b,bands:re,depthEdgeRadius:ee,maximumIterations:x,parameters:p,mask:s,skyMask:u,cameraRange:T,output:k,namedInputs:w,namedOutputs:A,requiredScratchBindingBytes:j,estimatedCommandNodeCount:M}}function He(e,t,n,r,i){d(e,!!r,`${n} must supply a packed float32 buffer band`);let a=_(r,[`format`,`storage`,`validity`,`noDataValue`,`scale`,`offset`]);d(e,a.format===`float32`&&a.storage?.kind===`buffer`,`${n} must be a packed float32 buffer band`);let{values:o}=_(a.storage,[`values`]);Z(e,t,`${n}.storage.values`,o,`float32`,i),a.validity!==void 0&&Z(e,t,`${n}.validity`,a.validity,`uint32`,i);let s=Number.isNaN(a.noDataValue)?void 0:a.noDataValue;return s!==void 0&&u(e,`${n}.noDataValue`,s),u(e,`${n}.scale`,a.scale??1),u(e,`${n}.offset`,a.offset??0),{values:o,validity:a.validity,noDataValue:s,scale:a.scale??1,offset:a.offset??0}}function Z(t,n,a,o,c,l){d(t,o!=null,`${a} must supply a packed ${c} view`),s(o,[c],`${t} ${a}`,t),r(t,a,o,l),d(t,(o.buffer.usage&m.STORAGE)!==0,`${a} buffer usage must include Buffer.STORAGE`);let u=g(o)*Uint32Array.BYTES_PER_ELEMENT+o.length*o.rowByteLength;e(n,t,a,u,`reduce the bound view length`),i(t,`${a} buffer bytes`,o.buffer.byteLength,n.limits.maxBufferSize,`device.limits.maxBufferSize`)}function Ue(t,n,r,a,o,s){let{limits:c}=n;d(t,c.maxStorageBuffersPerShaderStage>=7,`device.limits.maxStorageBuffersPerShaderStage must be at least 7`),d(t,c.maxComputeWorkgroupSizeX>=256&&c.maxComputeInvocationsPerWorkgroup>=256,`device workgroup size X and invocations per workgroup must be at least 256 for GPUHistogram`);let l=c.maxComputeWorkgroupsPerDimension;i(t,`grid dispatch workgroups`,Math.ceil(o/64),l**3,`device.limits.maxComputeWorkgroupsPerDimension cubed`);let u=37632;i(t,`percentile histogram clear workgroups`,Math.ceil(u/y(u)),l**3,`device.limits.maxComputeWorkgroupsPerDimension cubed`),s>0&&(d(t,c.maxComputeWorkgroupSizeY>=Y,`device.limits.maxComputeWorkgroupSizeY must be at least 8 for depth edge dilation`),i(t,`grid.width dilation workgroups`,Math.ceil(r/Y),l),i(t,`grid.height dilation workgroups`,Math.ceil(a/Y),l));let f=Math.max(fe*4,s>0?8*(Y+2*s)**2:0);i(t,`device workgroup scratch bytes`,f,c.maxComputeWorkgroupStorageSize);for(let[r,a]of[[`grid sample scratch`,16*o],[`percentile histogram scratch`,4*u]])e(n,t,r,a,`use a device with a larger limit or reduce grid dimensions`),i(t,`${r} bytes`,a,c.maxBufferSize,`device.limits.maxBufferSize`);return Math.max(16*o,4*u)}var Q={width:96,height:54,affine:[1,0,0,0,-1,54],pixelInterpretation:`area`},We={columns:Q.width,rows:Q.height},$=Q.width*Q.height,Ge=[9500,6300,4e3,2580,1610,1e3,655,420,255,145],Ke=[.55,.7,.85],qe=[11e-5,185e-6,31e-5],Je=[.035,.045,.05],Ye=O({parameters:M,createInputs({random:e}){let t=Ke.map(()=>new Float32Array($)),n=new Float32Array($*3),r=new Float32Array($),i=new Uint32Array($);for(let a=0;a<Q.width;a++){let o=Math.round(17+3*Math.cos(a/10)-4*Math.sin(a/19));for(let s=0;s<Q.height;s++){let c=s*Q.width+a,l=(s-o)/(Q.height-o),u=l<0?0:Ge[Math.floor(l*Ge.length)],d=Math.sin(a*.26+s*.17)+.38*Math.sin(a*.81),f=Math.abs(a-(61+11*Math.sin(s/7)))<1+4*l?[.055,.24,.31]:[.15,.31,.13],p=.7+.3*Math.sin(a*.12+s*.53)+.16*e(),m=.09*Math.exp(-(((a-27)/13)**2+((s-9)/2.5)**2));r[c]=u,i[c]=Number(s<5);for(let e=0;e<t.length;e++){let r=Ke[e],i=d<-.65?Je[e]:f[e]*p,a=Math.exp(-qe[e]*u),o=u?r+(i-r)*a:r+(s<5?0:m);t[e][c]=o,n[3*c+e]=o}}}return{image:t,colors:n,range:r,skyMask:i}},build(e,{image:t,colors:n,range:r,skyMask:i}){let a=(t,n)=>({id:t,format:`float32`,storage:{kind:`buffer`,values:e.upload(t,`float32`,n).view}}),o=e.allocate(`settings`,`float32`,33),s=e.allocate(`dehazed`,`float32x3`,$),c=e.allocate(`band-count`,`uint32`,1);return e.graph.add(new Be({device:e.device,grid:Q,image:{red:a(`red`,t[0]),green:a(`green`,t[1]),blue:a(`blue`,t[2])},range:a(`range`,r),skyMask:e.upload(`sky-mask`,`uint32`,i).view,parameters:o.view,output:{airlight:e.allocate(`airlight`,`float32`,3).view,extinction:e.allocate(`extinction`,`float32`,3).view,dehazed:s.view,validity:e.allocate(`validity`,`uint32`,$).view,bandCount:c.view}})),{outputs:{source:e.upload(`hazy-rgb`,`float32x3`,n),dehazed:s,bandCount:c},update:({minimumTransmission:e,maximumExtinction:t})=>o.write(ie({minimumRange:100,maximumRange:12e3,maximumLogRangeJump:0,minimumTransmission:e,maximumExtinction:t}))}},interaction:{kind:`swipe`,hint:`compare haze removal`,rest:[.5,.5],resolve(e,{inputs:t,outputs:n,peek:r,world:i}){let{index:a}=A(We,i,e),o=t.range[a],s=r(n.bandCount)?.[0],c=o===0?`Sky`:`${(o/1e3).toFixed(2)} km`;return j(e,s===void 0?`Hazy / recovered`:`${c} · ${s} fit bands`)}},draw:({outputs:e,interaction:t,world:n})=>{let r=k(t,n);return[{layer:`image`,context:!0,alpha:1,colors:e.source,...We,smoothing:!0,clip:{side:`left`,x:r}},{layer:`image`,colors:e.dehazed,...We,smoothing:!0,clip:{side:`right`,x:r}}]}});export{Ye as default};