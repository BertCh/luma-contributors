// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';

export function getTesseraRadarPackWGSL(options: {
  convertLinearPower: boolean;
  hasVerticalValidity: boolean;
  hasCrossValidity: boolean;
  hasVerticalNoData: boolean;
  hasCrossNoData: boolean;
  lastAcquisition: boolean;
}) {
  return {
    declarations: /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
override ACQUISITION_COUNT: u32;
override ACQUISITION_INDEX: u32;
${options.hasVerticalNoData ? 'override VERTICAL_NO_DATA: f32;' : ''}
${options.hasCrossNoData ? 'override CROSS_NO_DATA: f32;' : ''}
${
  options.convertLinearPower
    ? /* wgsl */ `
fn encodeTesseraPower(power: f32) -> f32 {
  // At and below the lower clipping threshold the result is zero, including zero power.
  if (power <= 0.0031622776601683794) { return 0.0; }
  return clamp(10000.0 + 1204.1199826559248 * log2(power), 0.0, 32767.0);
}
`
    : ''
}
`,
    body: /* wgsl */ `
let day = calendar[calendarOffset + ACQUISITION_INDEX];
let verticalPower = verticalValues[verticalValuesOffset + index];
let crossPolarized = crossValues[crossValuesOffset + index];
let usable = day >= 1u && day <= 365u && isFiniteValue(verticalPower) && isFiniteValue(crossPolarized)
  ${options.hasVerticalValidity ? '&& verticalValidity[verticalValidityOffset + index] != 0u' : ''}
  ${options.hasCrossValidity ? '&& crossValidity[crossValidityOffset + index] != 0u' : ''}
  ${options.hasVerticalNoData ? '&& verticalPower != VERTICAL_NO_DATA' : ''}
  ${options.hasCrossNoData ? '&& crossPolarized != CROSS_NO_DATA' : ''}
  ${options.convertLinearPower ? '&& verticalPower >= 0.0 && crossPolarized >= 0.0' : ''};
let slot = index * ACQUISITION_COUNT + ACQUISITION_INDEX;
let first = observationsOffset + slot * 3u;
var verticalModelValue = 0.0;
var crossModelValue = 0.0;
if (usable) {
  verticalModelValue = ${options.convertLinearPower ? 'encodeTesseraPower(verticalPower)' : 'verticalPower'};
  crossModelValue = ${options.convertLinearPower ? 'encodeTesseraPower(crossPolarized)' : 'crossPolarized'};
}
observations[first] = verticalModelValue;
observations[first + 1u] = crossModelValue;
observations[first + 2u] = select(0.0, f32(day), usable);
mask[maskOffset + slot] = u32(usable);
${options.lastAcquisition ? 'if (index == 0u) { isComplete[isCompleteOffset] = 1u; }' : ''}
`
  };
}
