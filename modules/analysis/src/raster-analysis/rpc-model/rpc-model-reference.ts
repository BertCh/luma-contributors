// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getRPC00BLocalImageOffset,
  normalizeRPC00BGround,
  snapshotRPC00BModel,
  snapshotRPC00BOptions,
  type RPC00BForwardOptions,
  type RPC00BGround,
  type RPC00BLineSample,
  type RPC00BModel
} from './rpc-model-parameters';
import {evaluateRPC00BBasis, evaluateRPCAxis} from './rpc-model-polynomials';

export type RPC00BResult = {
  lineSample: RPC00BLineSample;
  /** Zero means that either image coordinate failed. Both coordinates are then NaN. */
  validity: 0 | 1;
};

function invalidRPC00BResult(): RPC00BResult {
  return {lineSample: [NaN, NaN], validity: 0};
}

/**
 * Validate and snapshot a camera, then evaluate absolute ellipsoidal ground points in binary64.
 * Coordinates follow the requested image convention and are relative to imageOrigin.
 * The numerator sum and the sum of absolute denominator contributions must stay finite in
 * binary64. A row that overflows these intermediates returns validity zero and two NaNs, even
 * when the mathematical ratio is finite.
 *
 * What differs from the GPU contributor:
 * - Normalization is part of this evaluator and uses binary64.
 * - The reference evaluates the supplied rational polynomials, then applies the image scale and
 *   tile-relative offset. The GPU evaluates prepacked local polynomials in float32 and rejects
 *   denominators within its roundoff bound in addition to the supplied tolerance.
 */
export function createRPC00BReference(
  model: RPC00BModel,
  options: RPC00BForwardOptions = {}
): (ground: RPC00BGround) => RPC00BResult {
  const camera = snapshotRPC00BModel(model);
  const {imageOrigin, pixelShift, denominatorTolerance} = snapshotRPC00BOptions(options);
  const localImageOffset = getRPC00BLocalImageOffset(camera.imageOffset, imageOrigin, pixelShift);
  return ground => {
    const [longitude, latitude, height] = normalizeRPC00BGround(camera, ground);
    if (!Number.isFinite(longitude) || !Number.isFinite(latitude) || !Number.isFinite(height)) {
      return invalidRPC00BResult();
    }
    const basis = evaluateRPC00BBasis(longitude, latitude, height);
    if (basis.some(([value]) => !Number.isFinite(value))) return invalidRPC00BResult();
    const line = evaluateRPCAxis(
      basis,
      camera.lineNumerator,
      camera.lineDenominator,
      denominatorTolerance,
      camera.imageScale[0],
      localImageOffset[0]
    );
    const sample = evaluateRPCAxis(
      basis,
      camera.sampleNumerator,
      camera.sampleDenominator,
      denominatorTolerance,
      camera.imageScale[1],
      localImageOffset[1]
    );
    return line && sample
      ? {lineSample: [line.value, sample.value], validity: 1}
      : invalidRPC00BResult();
  };
}
