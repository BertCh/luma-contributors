// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {WKTCRSNode} from '@math.gl/geospatial/crs';
import {validateRequirement} from '../kernels/gpu-contributor-utils';

export const WKT_ANGULAR_UNIT_NAMES =
  /^(?:deg(?:ree)?s?|rad(?:ian)?s?|grad(?:ian)?s?|gon|arc[- ]?(?:second|minute)s?|°)$/i;

/** Reads units on the stored coordinate system and its direct axes. @internal */
export function getWKTLinearUnitFactors(
  id: string,
  system: WKTCRSNode,
  invalidUnitMessage: string
): number[] {
  const axes = system.values.flatMap(value =>
    value.type === 'node' && value.keyword.toUpperCase() === 'AXIS' ? value.values : []
  );
  return [...system.values, ...axes].flatMap(value => {
    if (value.type !== 'node' || !/UNIT$/i.test(value.keyword)) return [];
    const [name, factor] = value.values;
    validateRequirement(
      id,
      /^(?:LENGTHUNIT|UNIT)$/i.test(value.keyword) &&
        name?.type === 'string' &&
        !WKT_ANGULAR_UNIT_NAMES.test(name.value.trim()) &&
        factor?.type === 'number' &&
        Number.isFinite(factor.value) &&
        factor.value > 0,
      invalidUnitMessage
    );
    return [factor.value];
  });
}
