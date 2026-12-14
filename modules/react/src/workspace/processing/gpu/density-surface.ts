// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core/api';
import {EARTH_CIRCUMFERENCE_METERS} from '../../../map/projection';
import {collectObservations, createPointGrid, gridResult} from '../points-grid';
import type {ToolImplementation, ToolInput, ToolRun, ToolValues} from '../types';
import {createWorkflowBudget} from '../workflow-model';
import {requirePointDevice, runPointGraph, validatePointGraphCapacity} from './gp-1-graph';
import {checkStatusWord, packRegularGrid, readFloat32Buffer, readUint32Buffer} from './pack';

const CONTRIBUTOR = 'GPUKernelDensity';
const KILOMETERS_PER_DEGREE = EARTH_CIRCUMFERENCE_METERS / 360000;
const POINT_CELL_PAIR_LIMIT = 30_000_000;

function prepareDensitySelection({layer, rows, values}: ToolInput & {values: ToolValues}) {
  const field = String(values['weight'] || '');
  const {observations, skipped} = collectObservations(layer, rows, {field});
  const bandwidth = Number(values['bandwidth']);
  if (!(bandwidth > 0 && Number.isFinite(bandwidth)))
    throw new Error('Choose a positive bandwidth.');
  const grid = createPointGrid(observations, Number(values['resolution']));
  if (grid.size * observations.length > POINT_CELL_PAIR_LIMIT)
    throw new Error(
      'GPUKernelDensity exceeds the 30 million point–cell pair limit. Reduce the resolution or filter the selection.'
    );
  return {field, observations, skipped, bandwidth, grid};
}

function encodeDensityWeight(value: number) {
  if (value < 0) throw new Error('Density weights must be nonnegative.');
  const rounded = Math.fround(value);
  if (!Number.isFinite(rounded) || (value > 0 && rounded < 2 ** -126))
    throw new Error(
      'Density weight is outside the normal float32 range. Choose CPU or rescale the weights.'
    );
  return rounded;
}

export function packDensityInput(run: ToolRun, device: Device) {
  const {field, observations, skipped, bandwidth, grid} = prepareDensitySelection(run);
  if (run.outputLimits) {
    // One row and two feature fields (cell name and intensity) per grid cell.
    createWorkflowBudget(run.outputLimits).check(grid.size, grid.size * (1 + 2 * 2));
  }
  const count = observations.length;
  const side = Math.ceil(Math.sqrt(count));
  const indexCells = side ** 2;
  validatePointGraphCapacity(
    device,
    CONTRIBUTOR,
    indexCells,
    Math.max(count * 8, (indexCells + 1) * 4, grid.size * 4, 36),
    count * 256 + indexCells * 32 + grid.size * 16
  );

  const {width, height, spacing} = packRegularGrid(grid);
  const [west, south, east, north] = grid.bounds;
  const longitudeScale = KILOMETERS_PER_DEGREE * Math.cos(((north + south) * Math.PI) / 360);
  const northKilometers = (north - south) * KILOMETERS_PER_DEGREE;
  const eastKilometers = (east - west) * longitudeScale;
  const positions = new Float32Array(2 * count);
  const weights = field ? new Float32Array(count) : undefined;
  for (const [
    index,
    {
      point: [longitude, latitude],
      value
    }
  ] of observations.entries()) {
    positions[2 * index] = (longitude - west) * longitudeScale;
    positions[2 * index + 1] = (latitude - south) * KILOMETERS_PER_DEGREE;
    if (weights) weights[index] = encodeDensityWeight(value);
  }
  return {
    bandwidth,
    count,
    field,
    grid,
    positions,
    weights,
    skipped,
    indexGridSize: [side, side] as const,
    indexBounds: [0, 0, Math.fround(eastKilometers), Math.fround(northKilometers)] as const,
    raster: {
      width,
      height,
      affine: [
        spacing[0] * longitudeScale,
        0,
        0,
        0,
        -spacing[1] * KILOMETERS_PER_DEGREE,
        northKilometers
      ],
      pixelInterpretation: 'area'
    } as const
  };
}

export function publishDensity(
  run: ToolRun,
  input: ReturnType<typeof packDensityInput>,
  density: Float32Array
) {
  const {bandwidth, count, field, grid, skipped} = input;
  const metric = field ? 'Weight per km²' : 'Events per km²';
  let hasPositiveIntensity = false;
  const dataset = gridResult(
    grid,
    run,
    'Kernel density',
    metric,
    [
      `WebGPU ${CONTRIBUTOR}`,
      'Gaussian kernel',
      bandwidth + ' km bandwidth',
      field || 'Equal weights',
      count + ' observations',
      skipped + ' skipped',
      'Local planar distances, five-bandwidth cutoff, no edge correction'
    ].join(' · '),
    index => {
      const value = density[index];
      if (!Number.isFinite(value) || value < 0)
        throw new Error(
          'GPUKernelDensity produced invalid intensity. Choose CPU, reduce the weights or increase bandwidth.'
        );
      if (value > 0) hasPositiveIntensity = true;
      return {[metric]: value};
    },
    false,
    [metric]
  );
  if (!hasPositiveIntensity)
    throw new Error(
      'No measurable WebGPU intensity. Choose CPU, check the weights, increase bandwidth or use a finer grid.'
    );
  return dataset;
}

const densitySurface: ToolImplementation = {
  contributors: [CONTRIBUTOR],
  supports(input) {
    try {
      const {field, observations} = prepareDensitySelection(input);
      if (field) for (const {value} of observations) encodeDensityWeight(value);
      return true;
    } catch {
      return false;
    }
  },
  difference:
    'WebGPU uses a local float32 plane scaled at the grid’s midpoint latitude, so distances can differ across a large region. It cuts off the Gaussian after five bandwidths, so distant cells can be zero.',
  async run(run) {
    const device = requirePointDevice(run, CONTRIBUTOR);
    const {signal, progress} = run;
    progress?.(0.15, 'Packing density observations');
    const input = packDensityInput(run, device);
    const {GPUKernelDensity, getGPUKernelDensityParameterValues} = await import(
      '@luma-contributors/analysis/gpu-spatial-analysis'
    );
    const parameterValues = getGPUKernelDensityParameterValues(
      {bandwidth: input.bandwidth},
      input.raster
    );
    progress?.(0.45, 'Smoothing events on WebGPU');
    const density = await runPointGraph(
      device,
      signal,
      'atlas-density',
      ({graph, storage}) => {
        const values = storage('intensity', 'float32', input.grid.size);
        const invalid = storage('invalid-count', 'uint32', 1);
        graph.add(
          new GPUKernelDensity({
            positions: storage('positions', 'float32x2', input.positions).view,
            weights: input.weights && storage('weights', 'float32', input.weights).view,
            parameters: storage('parameters', 'float32', parameterValues).view,
            grid: input.raster,
            indexBounds: input.indexBounds,
            indexGridSize: input.indexGridSize,
            kernel: 'gaussian',
            method: 'exact',
            edgeCorrection: 'none',
            normalization: 'intensity',
            output: {values: values.view, status: {invalidCount: invalid.view}}
          })
        );
        return {values, invalid};
      },
      async ({values, invalid}) => {
        progress?.(0.8, 'Reading density cells');
        checkStatusWord(
          await readUint32Buffer(invalid.buffer, signal, 1),
          'GPUKernelDensity excluded observations'
        );
        return readFloat32Buffer(values.buffer, signal, input.grid.size);
      }
    );
    return publishDensity(run, input, density);
  }
};

export default densitySurface;
