// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {FORCING_SCHEDULE_MINIMUM_POSITIVE_TIME} from './forcing-schedule-parameters';

export const FORCING_SCHEDULE_CLOCK_WGSL = /* wgsl */ `
const INVALID_KNOT: u32 = 0xffffffffu;
const MINIMUM_NORMAL_FLOAT32: f32 = ${FORCING_SCHEDULE_MINIMUM_POSITIVE_TIME};

fn isForcingElapsedTime(value: f32) -> bool {
  let bits = bitcast<u32>(value);
  // Accept signed zeros and positive, normal, finite times. Inspect the bits before arithmetic.
  return (bits & 0x7fffffffu) == 0u || (bits >= 0x00800000u && bits < 0x7f800000u);
}
`;

export const FORCING_SCHEDULE_BRACKET_WGSL =
  FORCING_SCHEDULE_CLOCK_WGSL + GET_NAN_WGSL + '\noverride KNOT_COUNT: u32;';

export function getSelectForcingKnotBody(linear: boolean): string {
  return /* wgsl */ `
  let knotTime = timestamps[timestampsOffset + index];
  var choice = INVALID_KNOT;
  if (isForcingElapsedTime(knotTime)) {
    var ordered = true;
    if (index > 0u) {
      let previousTime = timestamps[timestampsOffset + index - 1u];
      ordered = ${linear ? 'knotTime - previousTime >= MINIMUM_NORMAL_FLOAT32' : 'knotTime > previousTime'};
    }
    if (ordered) {
      // Code zero is before coverage, and INVALID_KNOT wins over every one-based index.
      choice = select(0u, index + 1u, knotTime <= settings[settingsOffset]);
    }
  }
  knotChoices[knotChoicesOffset + index] = choice;
`;
}

export function getResolveForcingBracketBody(linear: boolean): string {
  return /* wgsl */ `
  let query = settings[settingsOffset];
  let usableTime = isForcingElapsedTime(query);
  elapsedTime[elapsedTimeOffset] = select(getNaN(), query, usableTime);

  var lowerKnot = INVALID_KNOT;
  var upperKnot = INVALID_KNOT;
  var lowerWeight = 1.0;
  var upperWeight = 0.0;
  let choice = axisChoice[axisChoiceOffset];
  let lastTime = timestamps[timestampsOffset + KNOT_COUNT - 1u];
  if (usableTime && choice != 0u && choice != INVALID_KNOT && query <= lastTime) {
    lowerKnot = choice - 1u;
    upperKnot = lowerKnot;
    ${
      linear
        ? /* wgsl */ `
    let lowerTime = timestamps[timestampsOffset + lowerKnot];
    if (query > lowerTime) {
      // Strictly after the selected knot and no later than the final knot, so there is a successor.
      upperKnot = lowerKnot + 1u;
      let upperTime = timestamps[timestampsOffset + upperKnot];
      let interval = upperTime - lowerTime;
      let lowerDistance = upperTime - query;
      let upperDistance = query - lowerTime;
      lowerWeight = lowerDistance / interval;
      upperWeight = upperDistance / interval;
      // A subnormal distance or weight can flush before a large forcing value is multiplied in.
      if (min(lowerDistance, upperDistance) < MINIMUM_NORMAL_FLOAT32 ||
          min(lowerWeight, upperWeight) < MINIMUM_NORMAL_FLOAT32) {
        lowerKnot = INVALID_KNOT;
        upperKnot = INVALID_KNOT;
      }
    }`
        : ''
    }
  }
  bracket[bracketOffset] = lowerKnot;
  bracket[bracketOffset + 1u] = upperKnot;
  bracket[bracketOffset + 2u] = bitcast<u32>(lowerWeight);
  bracket[bracketOffset + 3u] = bitcast<u32>(upperWeight);
`;
}

export function getForcingSampleDeclarations(hasValidity: boolean): string {
  return /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
${GET_NAN_WGSL}
const INVALID_KNOT: u32 = 0xffffffffu;
override KNOT_STRIDE: u32;

fn getForcingValue(knot: u32, cell: u32) -> f32 {
  let row = knot * KNOT_STRIDE + cell;
  ${
    hasValidity
      ? /* wgsl */ `
  if (sourceValidity[sourceValidityOffset + row] == 0u) {
    return getNaN();
  }`
      : ''
  }
  return sourceValues[sourceValuesOffset + row];
}
`;
}

export function getSampleForcingBody(gridded: boolean, linear: boolean): string {
  return /* wgsl */ `
  let lowerKnot = bracket[bracketOffset];
  var result = getNaN();
  if (lowerKnot != INVALID_KNOT) {
    let cell = ${gridded ? 'index' : '0u'};
    let lowerValue = getForcingValue(lowerKnot, cell);
    result = lowerValue;
    ${
      linear
        ? /* wgsl */ `
    let upperKnot = bracket[bracketOffset + 1u];
    if (upperKnot != lowerKnot) {
      let upperValue = getForcingValue(upperKnot, cell);
      result = getNaN();
      if (isFiniteValue(lowerValue) && isFiniteValue(upperValue)) {
        let lowerWeight = bitcast<f32>(bracket[bracketOffset + 2u]);
        let upperWeight = bitcast<f32>(bracket[bracketOffset + 3u]);
        // Independently weighted endpoints avoid overflow in the difference of opposite signs.
        // Clamp roundoff to the original finite endpoint range.
        result = clamp(lowerValue * lowerWeight + upperValue * upperWeight,
          min(lowerValue, upperValue), max(lowerValue, upperValue));
      }
    }`
        : ''
    }
  }
  let usable = isFiniteValue(result);
  sampledValues[sampledValuesOffset + index] = select(getNaN(), result, usable);
  validity[validityOffset + index] = select(0u, 1u, usable);
  invalidCells[invalidCellsOffset + index] = select(1u, 0u, usable);
`;
}

export const FORCING_SCHEDULE_STATUS_BODY = /* wgsl */ `
  let missing = invalidTotal[invalidTotalOffset];
  invalidCount[invalidCountOffset] = missing;
  complete[completeOffset] = select(0u, 1u, missing == 0u);
`;
