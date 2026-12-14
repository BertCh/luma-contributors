// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import type {MapFeature} from '../src/map/features';
import poissonRegression from '../src/workspace/processing/gpu/poisson-regression';
import probitRegression from '../src/workspace/processing/gpu/probit-regression';
import regression from '../src/workspace/processing/gpu/regression';
import spatialRegression from '../src/workspace/processing/gpu/spatial-regression';
import {runOutcomeModel, runRegression} from '../src/workspace/processing/statistics-model';
import {processingTools} from '../src/workspace/processing/tools';
import type {ToolImplementation, ToolRun, ToolValues} from '../src/workspace/processing/types';
import {createLayer, type MapDataset} from '../src/workspace/session';

const TIMEOUT = 120_000;

async function requireWebGPUDevice() {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('These regression specs require a WebGPU test device.');
  return device;
}

function createInput(
  observations: readonly MapFeature['properties'][],
  values: ToolValues = {},
  geometry: (index: number) => MapFeature['geometry'] = index => ({
    type: 'Point',
    coordinates: [index, 0]
  })
): ToolRun {
  const layer = createLayer(
    {
      name: 'Test observations',
      features: observations.map((properties, index) => ({
        type: 'Feature',
        geometry: geometry(index),
        properties
      }))
    },
    'regression-test'
  );
  return {
    layer,
    rows: observations.map((_, index) => index),
    layers: [layer],
    kind: layer.kind,
    values: {response: 'Outcome', predictor: 'Predictor', ...values},
    signal: new AbortController().signal
  };
}

function checkResultShape(gpu: MapDataset, cpu: MapDataset, name: string) {
  expect(gpu.name).toBe(cpu.name);
  expect(gpu.style).toEqual(cpu.style);
  expect(gpu.source).toContain('WebGPU ran ' + name);
  expect(gpu.features.map(feature => feature.geometry)).toEqual(
    cpu.features.map(feature => feature.geometry)
  );
  expect(gpu.features.map(feature => Object.keys(feature.properties))).toEqual(
    cpu.features.map(feature => Object.keys(feature.properties))
  );
  expect(gpu.summary?.map(item => item.label)).toEqual(cpu.summary?.map(item => item.label));
  expect(gpu.table?.map(row => Object.keys(row))).toEqual(cpu.table?.map(row => Object.keys(row)));
}

function compareField(gpu: MapDataset, cpu: MapDataset, field: string, digits: number) {
  for (const [index, feature] of gpu.features.entries()) {
    const expected = cpu.features[index].properties[field];
    const actual = feature.properties[field];
    if (typeof expected === 'number') expect(actual).toBeCloseTo(expected, digits);
    else expect(actual).toBe(expected);
  }
}

function square(left: number, bottom: number): MapFeature['geometry'] {
  return {
    type: 'Polygon',
    coordinates: [
      [
        [left, bottom],
        [left + 1, bottom],
        [left + 1, bottom + 1],
        [left, bottom + 1],
        [left, bottom]
      ]
    ]
  };
}

const LINEAR_OBSERVATIONS = [
  ...[1, 0, -2, -1, 3, -1].map((residual, index) => ({
    Outcome: 4 + 3 * index + residual,
    Predictor: index
  })),
  {Outcome: null, Predictor: 6},
  {Outcome: 24, Predictor: null}
];

it(
  'fits OLS, preserves selected order and predicts a row with a missing response',
  async () => {
    const device = await requireWebGPUDevice();
    const input = createInput(LINEAR_OBSERVATIONS);
    const progress: number[] = [];
    const run = {
      ...input,
      device,
      rows: [7, 6, 5, 0, 2, 1, 4, 3],
      progress: (fraction: number) => progress.push(fraction)
    };
    const tool = processingTools.find(candidate => candidate.id === 'regression');
    if (!tool) throw new Error('Expected linear regression in the processing registry.');
    const cpu = await tool.run({...run, engine: 'CPU'});
    const gpu = await tool.run(run);
    checkResultShape(gpu, cpu, 'GPUOrdinaryLeastSquares');
    expect(cpu.summary?.[0]).toEqual({label: 'Engine', value: 'CPU'});
    expect(gpu.summary?.[0]).toEqual({label: 'Engine', value: 'WebGPU'});
    // Float32 solves can round differently than the CPU reference.
    expect(gpu.table?.[0]['Estimate']).toBeCloseTo(4, 4);
    expect(gpu.table?.[1]['Estimate']).toBeCloseTo(3, 4);
    expect(gpu.summary).toContainEqual({label: 'Fitted rows', value: '6'});
    expect(gpu.features[1].properties['Fitted · Outcome']).toBeNull();
    expect(gpu.features[1].properties['Prediction · Outcome']).toBeCloseTo(22, 4);
    expect(gpu.features[0].properties['Prediction · Outcome']).toBeNull();
    for (const field of [
      'Residual · Outcome',
      'Fitted · Outcome',
      'Prediction · Outcome',
      'Model R²'
    ])
      compareField(gpu, cpu, field, 4);
    expect(progress.at(-1)).toBe(1);
    expect(device.isLost).toBe(false);
  },
  TIMEOUT
);

it(
  'fits Poisson with log exposure and admits a predictor on the float32 boundary',
  async () => {
    const device = await requireWebGPUDevice();
    const data = [1, 2, 1, 2, 1, 2, null].map((exposure, index) => ({
      Outcome: 2 ** (index + 1) * (exposure ?? 1),
      Predictor: index,
      Exposure: exposure
    }));
    const input = {...createInput(data, {exposure: 'Exposure'}), device};
    const cpu = runOutcomeModel(input, false);
    const gpu = await poissonRegression.run(input);
    checkResultShape(gpu, cpu, 'GPUGlobalPoissonGLM');
    // The unscaled means reach 128. The expected absolute CPU/WebGPU tolerance is 0.005.
    expect(gpu.table?.[0]['Estimate']).toBeCloseTo(Math.log(2), 4);
    expect(gpu.table?.[1]['Estimate']).toBeCloseTo(Math.log(2), 4);
    expect(gpu.summary?.slice(0, 2)).toEqual(cpu.summary?.slice(0, 2));
    expect(gpu.features[5].properties['Fitted count · Outcome']).toBeCloseTo(128, 2);
    expect(gpu.features[6].properties['Poisson residual']).toBeNull();
    compareField(gpu, cpu, 'Fitted count · Outcome', 2);
    compareField(gpu, cpu, 'Poisson residual', 2);

    const boundary = {
      ...createInput([0, 1, 2, 1024 + 0.00001].map(Predictor => ({Outcome: 1, Predictor}))),
      device
    };
    const boundaryResult = await poissonRegression.run(boundary);
    expect(
      boundaryResult.features.map(feature => feature.properties['Fitted count · Outcome'])
    ).toEqual(
      runOutcomeModel(boundary, false).features.map(
        feature => feature.properties['Fitted count · Outcome']
      )
    );
  },
  TIMEOUT
);

it(
  'refuses nearly collinear designs below the GPU linear and Poisson pivot limits',
  async () => {
    const device = await requireWebGPUDevice();
    const input = {
      ...createInput(
        Array.from({length: 8}, (_, index) => ({
          Outcome: 1,
          Linear: 4 + 3 * index + (index % 3 ? 1 : -1),
          Predictor: index,
          Adjacent: index + (index % 2 ? 0.00001 : -0.00001)
        })),
        {second: 'Adjacent'}
      ),
      device
    };
    expect(runOutcomeModel(input, false).features[0].properties['Fitted count · Outcome']).toBe(1);
    await expect(poissonRegression.run(input)).rejects.toThrow(/CPU engine.*status/);
    const linear = {...input, values: {...input.values, response: 'Linear'}};
    const ordinary = await runRegression(linear, false);
    expect(Number.isFinite(ordinary.table?.[1]['Estimate'])).toBe(true);
    await expect(regression.run(linear)).rejects.toThrow(/CPU engine.*status/);
  },
  TIMEOUT
);

it(
  'fits a nonseparated probit model and rejects separated outcomes',
  async () => {
    const device = await requireWebGPUDevice();
    const input = {
      ...createInput([
        ...[0, 0, 0, 1, 0, 1, 1, 1].map((Outcome, index) => ({
          Outcome,
          Predictor: index < 4 ? -1 : 1
        })),
        {Outcome: null, Predictor: 1}
      ]),
      device
    };
    const cpu = runOutcomeModel(input, true);
    const gpu = await probitRegression.run(input);
    checkResultShape(gpu, cpu, 'GPUProbitRegression');
    // The float32 Fisher-scoring fit should agree to 0.0005 in probability and standard error.
    expect(gpu.features[0].properties['Probability · Outcome']).toBeCloseTo(0.25, 3);
    expect(gpu.features[4].properties['Probability · Outcome']).toBeCloseTo(0.75, 3);
    expect(gpu.features[8].properties['Probit residual']).toBeNull();
    expect(gpu.summary?.slice(0, 2)).toEqual(cpu.summary?.slice(0, 2));
    expect(gpu.table?.[1]['Std. error']).toBeCloseTo(Number(cpu.table?.[1]['Std. error']), 3);
    for (const field of ['Probability · Outcome', 'Probit residual'])
      compareField(gpu, cpu, field, 3);
    const separated = {
      ...createInput(
        [-2, -1, 1, 2].map(Predictor => ({Outcome: Number(Predictor > 0), Predictor}))
      ),
      device
    };
    expect(() => runOutcomeModel(separated, true)).toThrow(/stable probit|separate/);
    await expect(probitRegression.run(separated)).rejects.toThrow(/probit|separate/);
  },
  TIMEOUT
);

it(
  'tests residuals across queen-only contacts, excluding missing rows and islands',
  async () => {
    const device = await requireWebGPUDevice();
    const input = {
      ...createInput(
        [...LINEAR_OBSERVATIONS, {Outcome: 28, Predictor: 8}],
        {criterion: 'queen', permutations: '99'},
        index => (index >= 7 ? square(20 + 5 * index, 20) : square(index, index))
      ),
      device
    };
    const cpu = await runRegression(input, true);
    const gpu = await spatialRegression.run(input);
    checkResultShape(gpu, cpu, 'GPUOrdinaryLeastSquares');
    expect(gpu.source).toContain('GPUGlobalPermutationTest');
    expect(gpu.summary).toContainEqual({label: 'Connected residuals', value: '6'});
    expect(gpu.features[0].properties['Residual Moran’s I']).toBeCloseTo(-11 / 32, 4);
    expect(gpu.features[6].properties['Residual · Outcome']).toBeNull();
    expect(gpu.features[6].properties['Prediction · Outcome']).toBeCloseTo(22, 4);
    expect(gpu.features[8].properties['Residual · Outcome']).toBeCloseTo(0, 4);
    compareField(gpu, cpu, 'Residual Moran’s I', 4);
    const cpuProbability = Number(cpu.features[0].properties['Residual Moran permutation p']);
    const gpuProbability = Number(gpu.features[0].properties['Residual Moran permutation p']);
    expect(cpuProbability).toBe(0.75);
    expect(gpuProbability).toBeGreaterThan(0);
    expect(gpuProbability).toBeLessThanOrEqual(1);
    // The folded swap-or-not reference has 45 strictly more extreme draws and one
    // boundary tie. Float32 residual rounding can move that tie across the threshold.
    expect([46, 47]).toContain(Math.round(gpuProbability * 100));

    const observedOnly = await spatialRegression.run({
      ...input,
      values: {...input.values, permutations: '0'}
    });
    expect(observedOnly.features[0].properties['Residual Moran permutation p']).toBeNull();
    expect(observedOnly.features[0].properties['Residual Moran’s I']).toBeCloseTo(-11 / 32, 4);
    const rook = {...input, values: {...input.values, criterion: 'rook', permutations: '0'}};
    await expect(runRegression(rook, true)).rejects.toThrow('No neighbors found');
    await expect(spatialRegression.run(rook)).rejects.toThrow('No neighbors found');
  },
  TIMEOUT
);

it(
  'withholds Moran inference for exact and unresolved fits and retains it for a resolved near fit',
  async () => {
    const device = await requireWebGPUDevice();
    const settings = {criterion: 'rook', permutations: '99'};
    const exact = {
      ...createInput(
        Array.from({length: 6}, (_, index) => ({Predictor: index, Outcome: 1 + 3 * index})),
        settings,
        index => square(index, 0)
      ),
      device
    };
    const cpuExact = await runRegression(exact, true);
    const gpuExact = await spatialRegression.run(exact);
    expect(gpuExact.source).toContain('cannot resolve residual variation');
    expect(gpuExact.summary).toContainEqual({label: 'Connected residuals', value: '6'});
    for (const field of ['Residual Moran’s I', 'Residual Moran permutation p']) {
      expect(cpuExact.features[0].properties[field]).toBeNull();
      expect(gpuExact.features.every(feature => feature.properties[field] === null)).toBe(true);
    }

    function createNearFit(variation: number) {
      return {
        ...createInput(
          [1, 0, -2, -1, 3, -1].map((residual, index) => ({
            Predictor: index,
            Outcome: 1 + 3 * index + residual * variation
          })),
          settings,
          index => square(index, 0)
        ),
        device
      };
    }
    const unresolved = createNearFit(2 ** -20);
    const cpuUnresolved = await runRegression(unresolved, true);
    const gpuUnresolved = await spatialRegression.run(unresolved);
    expect(spatialRegression.difference).toContain('withhold Moran’s I');
    expect(Number.isFinite(cpuUnresolved.features[0].properties['Residual Moran’s I'])).toBe(true);
    expect(gpuUnresolved.summary).toContainEqual({label: 'Connected residuals', value: '6'});
    expect(gpuUnresolved.features[0].properties['Residual Moran’s I']).toBeNull();
    expect(gpuUnresolved.features[0].properties['Residual Moran permutation p']).toBeNull();

    const near = createNearFit(2 ** -13);
    const cpuNear = await runRegression(near, true);
    const gpuNear = await spatialRegression.run(near);
    expect(gpuNear.features[0].properties['Model R²']).toBe(1);
    expect(gpuNear.features[0].properties['Residual Moran’s I']).toBeCloseTo(-11 / 32, 2);
    expect(gpuNear.features[0].properties['Residual Moran permutation p']).toBeGreaterThan(0);
    compareField(gpuNear, cpuNear, 'Residual Moran’s I', 2);
  },
  TIMEOUT
);

it(
  'gives a tied permutation probability of one on complete active queen graphs',
  async () => {
    const device = await requireWebGPUDevice();
    const input = {
      ...createInput(
        [-3, 10, -11, 4, null, 0].map((Outcome, index) => ({Outcome, Predictor: index})),
        {criterion: 'queen', permutations: '99'},
        index =>
          index === 4
            ? square(-1, 0)
            : index === 5
              ? square(20, 20)
              : square(index % 2, Math.floor(index / 2))
      ),
      device
    };
    for (const rows of [
      [0, 1, 2, 3],
      [2, 0, 3, 1],
      [4, 5, 2, 0, 3, 1]
    ]) {
      const run = {...input, rows};
      const cpu = await runRegression(run, true);
      const gpu = await spatialRegression.run(run);
      expect(gpu.summary).toContainEqual({label: 'Connected residuals', value: '4'});
      expect(gpu.features[0].properties['Residual Moran’s I']).toBeCloseTo(-1 / 3, 5);
      expect(cpu.features[0].properties['Residual Moran permutation p']).toBe(1);
      expect(
        gpu.features.every(feature => feature.properties['Residual Moran permutation p'] === 1)
      ).toBe(true);
    }
    const observedOnly = await spatialRegression.run({
      ...input,
      values: {...input.values, permutations: '0'}
    });
    expect(observedOnly.features[0].properties['Residual Moran’s I']).toBeCloseTo(-1 / 3, 5);
    expect(observedOnly.features[0].properties['Residual Moran permutation p']).toBeNull();
  },
  TIMEOUT
);

it(
  'rejects an empty selection in each engine before submitting GPU work',
  async () => {
    const device = await requireWebGPUDevice();
    const input = {
      ...createInput(LINEAR_OBSERVATIONS, {}, index => square(index, 0)),
      rows: [],
      device
    };
    const engines: ToolImplementation[] = [
      regression,
      poissonRegression,
      probitRegression,
      spatialRegression
    ];
    for (const engine of engines)
      await expect(engine.run(input)).rejects.toThrow('Include more complete rows');
    await expect(runRegression(input, false)).rejects.toThrow();
    await expect(runRegression(input, true)).rejects.toThrow();
    expect(() => runOutcomeModel(input, false)).toThrow();
    expect(() => runOutcomeModel(input, true)).toThrow();
  },
  TIMEOUT
);
