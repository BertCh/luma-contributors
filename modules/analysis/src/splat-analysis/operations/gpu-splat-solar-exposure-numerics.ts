// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {ADDITION_ROUNDING_ERROR_WGSL} from '../../analysis-core/kernels/addition-rounding-error-wgsl';
import {
  SPLAT_DIRECTION_STATUS,
  type SplatDirectionTransmittancePlan
} from './splat-direction-transmittance-nodes';

/** Two-word running sum with its rounding helper for the separate direction reducer. @internal */
export const SOLAR_SUM_WGSL = /* wgsl */ `
${ADDITION_ROUNDING_ERROR_WGSL}
fn addSolarTerm(total: vec2f, term: f32) -> vec2f {
  let next = total.x + term;
  return vec2f(next, total.y + getAdditionRoundingError(total.x, term, next));
}
`;

/**
 * Publishes the shared segment product and carries the sunlit decision in the sample's sector bit.
 * @internal
 */
export function getSolarExposureRayPlan(
  plan: SplatDirectionTransmittancePlan,
  hasDirections: boolean,
  classifySunlit: boolean
): SplatDirectionTransmittancePlan['ray'] {
  return {
    ...plan.ray,
    hasCandidates: hasDirections && plan.ray.hasCandidates,
    includeSegmentOpacity: false,
    finish: /* wgsl */ `
let code = select(0u, ${SPLAT_DIRECTION_STATUS.invalidTarget}u, invalidRay) |
  select(0u, ${SPLAT_DIRECTION_STATUS.outsideGrid}u, outsideGrid) |
  select(0u, ${SPLAT_DIRECTION_STATUS.truncatedWalk}u, truncated);
${
  classifySunlit
    ? 'let sunlit = u32(!rayLess(segmentTransparency, vec2f(readParameters(3u), 0.0)));'
    : 'let sunlit = 0u;'
}
writeDirectionSamples(index, vec4f(segmentTransmittance, sampleWeight, incidence, f32(code | (sunlit << 3u))));
`
  };
}
