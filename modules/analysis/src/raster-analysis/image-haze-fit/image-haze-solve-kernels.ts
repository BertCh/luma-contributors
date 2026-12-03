// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import {HAZE_SEARCH_CANDIDATE_COUNT} from './image-haze-fit-parameters';

export const HAZE_FIT_STATE_WORD_COUNT = 15;
export const HAZE_COEFFICIENT_WORD_COUNT = 2;

export const HAZE_FIT_STATE_WGSL = /* wgsl */ `
const FIT_BAND_COUNT: u32 = 0u;
const FIT_ITERATION_COUNT: u32 = 1u;
const FIT_CONVERGED: u32 = 2u;
const FIT_AIRLIGHT: u32 = 3u;
const FIT_PRIOR: u32 = 6u;
const FIT_PREVIOUS: u32 = 7u;
const FIT_PARAMETERS_VALID: u32 = 13u;
const FIT_AVAILABLE: u32 = 14u;
const SEARCH_CANDIDATE_COUNT: u32 = ${HAZE_SEARCH_CANDIDATE_COUNT}u;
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
`;

export function getHazeFitInitBody(armWGSL: string, disarmWGSL: string): string {
  return /* wgsl */ `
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
  ${armWGSL}
  if (!available) { ${disarmWGSL} }
`;
}

/** Objective and profiled dark radiance; the grey prior is applied to J, as in Rigi. */
export const HAZE_OBJECTIVE_WGSL = /* wgsl */ `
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
`;

export const HAZE_SCORE_BODY = /* wgsl */ `
  let channel = index / SEARCH_CANDIDATE_COUNT;
  let candidate = index % SEARCH_CANDIDATE_COUNT;
  let fit = fitAt(channel, logExtinctionAt(candidate), false);
  scores[scoresOffset + index] = fit.x;
`;

export const HAZE_REFINE_BODY = /* wgsl */ `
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
`;

export function getHazeReweightBody(disarmWGSL: string): string {
  return /* wgsl */ `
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
      ${disarmWGSL}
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
    ${disarmWGSL}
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
`;
}

export const HAZE_DEHAZE_BODY = /* wgsl */ `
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
`;
