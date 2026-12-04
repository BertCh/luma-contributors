// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWGSLFloatLiteral} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {getRectangleScanWGSL} from '../spatial-interpolation/grid-neighbor-scan';
import {getDensityNeighborBoundsWGSL} from './density-neighbor-wgsl';
import {GPU_KERNEL_DENSITY_PARAMETER_LENGTH} from './gpu-kernel-density';

/** A smaller local bandwidth can square to a value that a float32 device flushes to zero. */
const ADAPTIVE_MINIMUM_LOCAL_BANDWIDTH = 2 ** -63;
/** Exclusive support-radius limit: the square of 2^64 exceeds finite float32. */
const ADAPTIVE_MAXIMUM_LOCAL_RADIUS = 2 ** 64;

/** Validate parameters read from resident storage, including values produced on the GPU. */
export const ADAPTIVE_PARAMETER_VALIDITY_WGSL = /* wgsl */ `
fn validAdaptiveParameters(bandwidth: f32, sensitivity: f32) -> bool {
  return isFiniteValue(bandwidth) && bandwidth > 0.0 && isFiniteValue(sensitivity) &&
    sensitivity >= 0.0 && sensitivity <= 1.0;
}`;

/** Check encoded bandwidth against the chosen kernel and factor clamp on the chunked route. */
export const ADAPTIVE_CHUNK_PARAMETER_VALIDITY_WGSL = /* wgsl */ `
fn validChunkedAdaptiveParameters(bandwidth: f32, sensitivity: f32) -> bool {
  let minimumLocalBandwidth = bandwidth * (1.0 / FACTOR_LIMIT);
  let maximumLocalRadius = SUPPORT_FACTOR * (bandwidth * FACTOR_LIMIT);
  return validAdaptiveParameters(bandwidth, sensitivity) &&
    minimumLocalBandwidth >= ${getWGSLFloatLiteral(ADAPTIVE_MINIMUM_LOCAL_BANDWIDTH)} &&
    maximumLocalRadius < ${getWGSLFloatLiteral(ADAPTIVE_MAXIMUM_LOCAL_RADIUS)};
}`;

/** Reads sensitivity from the word following the fixed density parameters. */
export const ADAPTIVE_SENSITIVITY_WGSL = `params[paramsOffset + ${GPU_KERNEL_DENSITY_PARAMETER_LENGTH}u]`;

/** Evaluate eligibility once for both the pilot and the final gather. */
export function getAdaptivePointWeightsWGSL(weighted: boolean, masked: boolean): string {
  return `let position = vec2f(positions[positionsOffset + 2u * index], positions[positionsOffset + 2u * index + 1u]);
  let weight = ${weighted ? 'inputWeights[inputWeightsOffset + index]' : '1.0'};
  let included = isFiniteValue(position.x) && isFiniteValue(position.y) &&
    all(position >= DOMAIN_MIN) && all(position <= DOMAIN_MAX) &&
    isFiniteValue(weight) && weight >= 0.0${masked ? ' && rowMask[rowMaskOffset + index] != 0u' : ''};
  pointWeights[pointWeightsOffset + index] = select(0.0, weight, included);`;
}

/** One contribution to the pilot at an eligible query point. */
export function getAdaptivePilotContributionWGSL(sourceRow: string): string {
  return `let pointWeight = pointWeights[pointWeightsOffset + ${sourceRow}];
        if (!(pointWeight > 0.0)) {
          continue;
        }
        let delta = vec2f(positions[positionsOffset + 2u * ${sourceRow}], positions[positionsOffset + 2u * ${sourceRow} + 1u]) - center;
        let distanceSquared = dot(delta, delta);
        if (!(distanceSquared < supportSquared)) {
          continue;
        }
        total += pointWeight * getKernelValue(distanceSquared, bandwidth);`;
}

/** Finalize the per-point bandwidth after the global reductions. */
export const ADAPTIVE_POINT_BANDWIDTH_WGSL = `let own = pointWeights[pointWeightsOffset + index];
  let pilotValue = pilot[pilotOffset + index];
  let bandwidth = params[paramsOffset + 4u];
  let sensitivity = ${ADAPTIVE_SENSITIVITY_WGSL};
  if (!(own > 0.0) || !(pilotValue > 0.0)) {
    bandwidths[bandwidthsOffset + index] = 0.0;
    return;
  }
  let logMean = logSum[logSumOffset] / weightSum[weightSumOffset];
  // (pilot / g)^(-alpha) = exp(-alpha (ln pilot - ln g)) keeps the ratio out of f32 overflow.
  let factor = clamp(exp(-sensitivity * (log(pilotValue) - logMean)), 1.0 / FACTOR_LIMIT, FACTOR_LIMIT);
  bandwidths[bandwidthsOffset + index] = bandwidth * factor;`;

/** Cell center and frame validity used for every raster contribution and final publication. */
export function getAdaptiveRasterFrameWGSL(chunked: boolean): string {
  const validParameters = chunked ? 'validChunkedAdaptiveParameters' : 'validAdaptiveParameters';
  const radius = chunked
    ? 'SUPPORT_FACTOR * (globalBandwidth * FACTOR_LIMIT)'
    : 'SUPPORT_FACTOR * globalBandwidth * FACTOR_LIMIT';
  return `let column = index % WIDTH;
  let rasterRow = index / WIDTH;
  let gridStart = vec2f(params[paramsOffset], params[paramsOffset + 1u]);
  let gridEnd = vec2f(params[paramsOffset + 2u], params[paramsOffset + 3u]);
  let globalBandwidth = params[paramsOffset + 4u];
  let cellSize = (gridEnd - gridStart) / vec2f(f32(WIDTH), f32(HEIGHT));
  let cellOffset = (vec2f(f32(column), f32(rasterRow)) + vec2f(0.5)) * cellSize;
  let center = gridStart + cellOffset;
  let radius = ${radius};
  let valid = isFiniteValue(center.x) && isFiniteValue(center.y) &&
    ${validParameters}(globalBandwidth, ${ADAPTIVE_SENSITIVITY_WGSL}) &&
    all(gridEnd != gridStart);`;
}

/** Traverse an outward-rounded support square using the local raster cell offset. */
export function getAdaptiveRasterScanWGSL(): string {
  const visit = getAdaptiveRasterContributionWGSL('sourceRow', true);
  return `let expandedRadius = roundDensityEndpointOut(radius, true);
    let queryMin = getDensityQueryEdge(gridStart, cellOffset - vec2f(expandedRadius), false);
    let queryMax = getDensityQueryEdge(gridStart, cellOffset + vec2f(expandedRadius), true);
    if (all(queryMax >= DOMAIN_MIN) && all(queryMin <= DOMAIN_MAX)) {
      ${getDensityNeighborBoundsWGSL()}
      ${getRectangleScanWGSL(visit).replace(/\bsample\b/g, 'sourceRow')}
    }`;
}

/** One contribution using the source point's own final bandwidth. */
export function getAdaptiveRasterContributionWGSL(sourceRow: string, chunked = false): string {
  const position = `vec2f(positions[positionsOffset + 2u * ${sourceRow}], positions[positionsOffset + 2u * ${sourceRow} + 1u])`;
  const distanceOffset = chunked
    ? `// Keep the grid-relative subtraction ahead of the cell offset on fast-math backends.
        let localBits = bitcast<vec2u>(${position} - gridStart);
        let magnitude = bitcast<vec2f>(localBits & vec2u(0x7fffffffu));
        let delta = select(magnitude - cellOffset, -magnitude - cellOffset,
          (localBits & vec2u(0x80000000u)) != vec2u(0u));`
    : `let delta = (${position} - gridStart) - cellOffset;`;
  return `let pointWeight = pointWeights[pointWeightsOffset + ${sourceRow}];
        if (!(pointWeight > 0.0)) {
          continue;
        }
        let pointBandwidth = bandwidths[bandwidthsOffset + ${sourceRow}];
        let pointRadius = SUPPORT_FACTOR * pointBandwidth;
        ${distanceOffset}
        let distanceSquared = dot(delta, delta);
        if (!(distanceSquared < pointRadius * pointRadius)) {
          continue;
        }
        total += pointWeight * getKernelValue(distanceSquared, pointBandwidth);`;
}

/** Publish intensity or normalize once by the total weight across the complete input. */
export function getAdaptiveRasterResultWGSL(probability: boolean): string {
  return `var result = select(getNaN(), total, valid);
  ${
    probability
      ? `if (valid) {
    let totalWeight = weightSum[weightSumOffset];
    result = select(getNaN(), result / totalWeight, totalWeight > 0.0);
  }`
      : ''
  }
  valuesOut[valuesOutOffset + index] = result;`;
}
