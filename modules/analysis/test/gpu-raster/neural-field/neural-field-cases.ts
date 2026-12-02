// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getGPUAdamStepParameterValues} from '../../../src/analysis-core/kernels/adam-step-parameters';
import {
  getGPURasterNeuralFieldGridParameterValues,
  initializeGPURasterNeuralField,
  type GPURasterNeuralFieldModel
} from '../../../src/raster-analysis/neural-field';
import {
  makeUnitRasterGrid,
  sampleAnalyticRaster,
  type ReferenceFit
} from './neural-field-reference';

export function makeMaskedNeuralFieldCase() {
  const grid = makeUnitRasterGrid(4, 1);
  const model: GPURasterNeuralFieldModel = {
    encoding: {kind: 'siren'},
    hiddenWidths: [2],
    bandCount: 2
  };
  const initialization = initializeGPURasterNeuralField(model);
  initialization.initialWeights.fill(0);
  const fit: ReferenceFit = {
    ...initialization,
    model,
    width: grid.width,
    height: grid.height,
    gridParameters: getGPURasterNeuralFieldGridParameterValues(grid),
    bands: [
      {values: Float32Array.of(0.5, 200, NaN, 50), scale: 2},
      {
        values: Float32Array.of(-1, 500, 777, -999),
        validity: Uint32Array.of(1, 0, 1, 1),
        noDataValue: -999
      }
    ],
    batchSize: 4,
    maximumIterations: 2,
    adamParameters: getGPUAdamStepParameterValues({learningRate: 0.25, beta1: 0, beta2: 0})
  };
  return {grid, fit};
}

export function makeMinibatchNeuralFieldCase() {
  const grid = makeUnitRasterGrid(4, 2);
  const model: GPURasterNeuralFieldModel = {
    encoding: {kind: 'fourier', frequencyCount: 2},
    hiddenWidths: [],
    bandCount: 1
  };
  const initialization = initializeGPURasterNeuralField(model, {
    seed: [77, 253],
    frequencyScale: 0.45
  });
  const fit: ReferenceFit = {
    ...initialization,
    model,
    width: grid.width,
    height: grid.height,
    gridParameters: getGPURasterNeuralFieldGridParameterValues(grid),
    bands: [
      {
        values: Float32Array.of(0.1, 0.65, -15, 0.21, 0.13, 0.97, 0.22, 0.004),
        validity: Uint32Array.of(1, 1, 0, 1, 1, 1, 1, 1)
      }
    ],
    batchSize: 3,
    maximumIterations: 6,
    adamParameters: getGPUAdamStepParameterValues({learningRate: 0.04, tolerance: 100})
  };
  return {grid, fit};
}

const PLANE_MODEL: GPURasterNeuralFieldModel = {
  encoding: {kind: 'siren'},
  hiddenWidths: [12],
  bandCount: 1
};
const FOURIER_MODEL: GPURasterNeuralFieldModel = {
  encoding: {kind: 'fourier', frequencyCount: 16},
  hiddenWidths: [],
  bandCount: 1
};

export const ANALYTIC_NEURAL_FIELD_CASES = [
  {
    name: 'plane',
    model: PLANE_MODEL,
    steps: 95,
    learningRate: 0.008,
    minimumPSNR: 30,
    field: (column: number, row: number) => 0.5 + 0.24 * column - 0.19 * row
  },
  {
    name: 'sine',
    model: FOURIER_MODEL,
    steps: 140,
    learningRate: 0.022,
    minimumPSNR: 25,
    field: (column: number, row: number) =>
      0.5 + 0.35 * Math.sin(2 * Math.PI * (0.62 * column + 0.35 * row))
  },
  {
    name: 'Gaussian bump',
    model: FOURIER_MODEL,
    steps: 140,
    learningRate: 0.022,
    minimumPSNR: 25,
    field: (column: number, row: number) =>
      0.1 + 0.75 * Math.exp(-4.4 * ((column - 0.11) ** 2 + (row + 0.13) ** 2))
  }
] as const;

export function makeAnalyticNeuralFieldCase(
  settings: (typeof ANALYTIC_NEURAL_FIELD_CASES)[number]
) {
  const {name, model, field, steps, learningRate, minimumPSNR} = settings;
  const grid = makeUnitRasterGrid(8, 8);
  const decodeGrid = makeUnitRasterGrid(16, 16);
  const initialization = initializeGPURasterNeuralField(model, {
    seed: [92, 19],
    ...(model.encoding.kind === 'siren' ? {sineFrequency: 3} : {frequencyScale: 0.53})
  });
  if (model.encoding.kind === 'fourier') initialization.initialWeights.fill(0);
  const samples = sampleAnalyticRaster(grid, field);
  const fit: ReferenceFit = {
    ...initialization,
    model,
    width: grid.width,
    height: grid.height,
    gridParameters: getGPURasterNeuralFieldGridParameterValues(grid),
    bands: [{values: samples}],
    batchSize: samples.length,
    maximumIterations: steps,
    adamParameters: getGPUAdamStepParameterValues({learningRate})
  };
  return {
    name,
    grid,
    fit,
    decodeGrid,
    minimumPSNR,
    decodeParameters: getGPURasterNeuralFieldGridParameterValues(decodeGrid, grid),
    expected: sampleAnalyticRaster(decodeGrid, field)
  };
}

export function makeSingleBandNeuralFieldCase(values: Float32Array, validity?: Uint32Array) {
  const grid = makeUnitRasterGrid(values.length, 1);
  const model: GPURasterNeuralFieldModel = {
    encoding: {kind: 'siren'},
    hiddenWidths: [1],
    bandCount: 1
  };
  const initialization = initializeGPURasterNeuralField(model, {sineFrequency: 1});
  initialization.initialWeights.fill(0);
  const fit: ReferenceFit = {
    ...initialization,
    model,
    width: grid.width,
    height: grid.height,
    gridParameters: getGPURasterNeuralFieldGridParameterValues(grid),
    bands: [{values, validity}],
    batchSize: values.length,
    maximumIterations: 1,
    adamParameters: getGPUAdamStepParameterValues()
  };
  return {grid, fit};
}

export function makeSirenPaddingCase() {
  const {grid, fit} = makeSingleBandNeuralFieldCase(Float32Array.of(0, 0), Uint32Array.of(1, 0));
  // Sine phase is zero at the left cell and 130 at the old padding coordinate x = 0.
  fit.initialWeights.set([260, 0, 130, 1, 0]);
  return {grid, fit};
}
