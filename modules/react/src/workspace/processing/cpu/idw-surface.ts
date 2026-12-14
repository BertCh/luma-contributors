// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {greatCircleDistance} from '../../../map/projection';
import {validateInterpolationGrid} from '../points-interpolation';
import {yieldPointWork} from '../points-grid';
import type {ToolImplementation} from '../types';
import {
  createQueryCenters,
  getInterpolationMetadata,
  getQueryBatchSize,
  prepareInterpolation,
  publishInterpolation
} from './cp-1-interpolation';

const idwSurface: ToolImplementation = {
  difference:
    'CPU great-circle distances and weighted sums use float64 arithmetic. Predictions or radius-boundary support can differ at rounding limits.',
  async run(input) {
    const prepared = prepareInterpolation(input);
    const {grid, observations, searchRadius, minimumNeighborCount} = prepared;
    validateInterpolationGrid(grid, false);
    const taper = Boolean(input.values['fade']);
    const {getGPUInverseDistanceWeightingParameterValues} = await import(
      '@luma-contributors/analysis/gpu-spatial-analysis'
    );
    const parameters = getGPUInverseDistanceWeightingParameterValues(
      {
        searchRadius,
        minimumNeighborCount,
        power: Number(input.values['power']),
        taper: taper ? 'modified-shepard' : 'none'
      },
      getInterpolationMetadata(grid)
    );
    const radius = parameters[4];
    const power = parameters[5];
    const minimum = Math.max(1, parameters[7]);
    const queryCenter = createQueryCenters(grid, parameters, true);
    const batchSize = getQueryBatchSize(observations.length);
    const predictions = new Float32Array(grid.size).fill(NaN);
    const counts = new Uint32Array(grid.size);
    for (let index = 0; index < grid.size; index++) {
      if (index % batchSize === 0)
        await yieldPointWork(input, index / grid.size, 'Interpolating sample values');
      if (!(power >= 0 && Number.isFinite(power))) break;
      const center = queryCenter(index);
      let exact: number | undefined;
      let maximumLogWeight = -Infinity;
      let weightTotal = 0;
      let weightedTotal = 0;
      for (const {point, value} of observations) {
        const distance = greatCircleDistance(center, point);
        const roundedDistance = Math.fround(distance);
        if (roundedDistance > radius) continue;
        counts[index]++;
        if (distance === 0) exact ??= value;
        if (distance === 0 || exact !== undefined || (taper && roundedDistance >= radius)) continue;
        // Normalize by the largest weight to keep even a nearly coincident sample finite.
        const logWeight =
          power *
          (taper ? Math.log1p(-distance / radius) - Math.log(distance) : -Math.log(distance));
        if (logWeight > maximumLogWeight) {
          const scale = Math.exp(maximumLogWeight - logWeight);
          weightTotal = weightTotal * scale + 1;
          weightedTotal = weightedTotal * scale + value;
          maximumLogWeight = logWeight;
        } else {
          const weight = Math.exp(logWeight - maximumLogWeight);
          weightTotal += weight;
          weightedTotal += weight * value;
        }
      }
      if (exact !== undefined) predictions[index] = exact;
      else if (counts[index] >= minimum && weightTotal > 0)
        predictions[index] = weightedTotal / weightTotal;
    }
    const dataset = publishInterpolation(input, prepared, {predictions, counts});
    input.progress?.(1, 'Interpolated sample values');
    return dataset;
  }
};

export default idwSurface;
