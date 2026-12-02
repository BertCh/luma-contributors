// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWGSLFloatLiteral} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';

function getSHNormalizer(numerator: number, denominator: number): string {
  return getWGSLFloatLiteral(Math.sqrt(numerator / (denominator * Math.PI)));
}

/**
 * Normalized real SH, evaluated from the Cartesian forms of the associated Legendre functions.
 * Within band l the order is m = -l,...,+l. Negative m uses sine, positive m uses cosine,
 * both with the Condon–Shortley (-1)^|m| phase. The input direction is on the unit sphere.
 * @internal
 */
export const SPLAT_SH_BASIS_WGSL = /* wgsl */ `
fn getSplatSHBasis(basisIndex: u32, direction: vec3f) -> f32 {
  let horizontalSquared = direction.xy * direction.xy;
  let radiusSquared = horizontalSquared.x + horizontalSquared.y;
  let heightSquared = direction.z * direction.z;
  let azimuthDifference = horizontalSquared.x - horizontalSquared.y;
  switch basisIndex {
    case 0u: { return ${getSHNormalizer(1, 4)}; }
    case 1u: { return -${getSHNormalizer(3, 4)} * direction.y; }
    case 2u: { return ${getSHNormalizer(3, 4)} * direction.z; }
    case 3u: { return -${getSHNormalizer(3, 4)} * direction.x; }
    case 4u: { return ${getSHNormalizer(15, 4)} * direction.x * direction.y; }
    case 5u: { return -${getSHNormalizer(15, 4)} * direction.y * direction.z; }
    case 6u: { return ${getSHNormalizer(5, 16)} * (2.0 * heightSquared - radiusSquared); }
    case 7u: { return -${getSHNormalizer(15, 4)} * direction.x * direction.z; }
    case 8u: { return ${getSHNormalizer(15, 16)} * azimuthDifference; }
    case 9u: { return -${getSHNormalizer(35, 32)} * direction.y * (3.0 * horizontalSquared.x - horizontalSquared.y); }
    case 10u: { return ${getSHNormalizer(105, 4)} * direction.x * direction.y * direction.z; }
    case 11u: { return -${getSHNormalizer(21, 32)} * direction.y * (4.0 * heightSquared - radiusSquared); }
    case 12u: { return ${getSHNormalizer(7, 16)} * direction.z * (2.0 * heightSquared - 3.0 * radiusSquared); }
    case 13u: { return -${getSHNormalizer(21, 32)} * direction.x * (4.0 * heightSquared - radiusSquared); }
    case 14u: { return ${getSHNormalizer(105, 16)} * azimuthDifference * direction.z; }
    case 15u: { return ${getSHNormalizer(35, 32)} * direction.x * (3.0 * horizontalSquared.y - horizontalSquared.x); }
    default: { return 0.0; }
  }
}
`;

/** Shared row validity helpers. @internal */
export const SPLAT_SH_ROW_WGSL = /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
${GET_NAN_WGSL}

fn isSplatSHVectorFinite(value: vec3f) -> bool {
  return isFiniteValue(value.x) && isFiniteValue(value.y) && isFiniteValue(value.z);
}
`;
