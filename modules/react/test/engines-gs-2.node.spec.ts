// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core/api';
import {
  computeOrdinaryLeastSquaresOnCPU,
  GPU_GLOBAL_PERMUTATION_SUMMARY,
  GPU_ORDINARY_LEAST_SQUARES_SUMMARY_LENGTH,
  GPU_ORDINARY_LEAST_SQUARES_SUMMARY_RESIDUAL_SUM_OF_SQUARES,
  GPU_ORDINARY_LEAST_SQUARES_SUMMARY_R_SQUARED,
  GPU_ORDINARY_LEAST_SQUARES_SUMMARY_TOTAL_SUM_OF_SQUARES
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {expect, it, vi} from 'vitest';
import {executeTool} from '../src/workspace/processing/execution';
import {assembleLinearFit} from '../src/workspace/processing/gpu/gs-2-linear';
import {
  assembleOutcome,
  checkModelCapacity,
  getModelFields,
  packModel
} from '../src/workspace/processing/gpu/gs-2-model';
import poissonRegression from '../src/workspace/processing/gpu/poisson-regression';
import probitRegression from '../src/workspace/processing/gpu/probit-regression';
import regression from '../src/workspace/processing/gpu/regression';
import spatialRegression, {
  assembleResidualDiagnosis
} from '../src/workspace/processing/gpu/spatial-regression';
import {statisticsTools} from '../src/workspace/processing/statistics';
import {runOutcomeModel, runRegression} from '../src/workspace/processing/statistics-model';
import {processingTools} from '../src/workspace/processing/tools';
import type {ProcessingTool, ToolRun} from '../src/workspace/processing/types';
import {createLayer} from '../src/workspace/session';

const DEVICE_WITH_STANDARD_LIMITS = {
  type: 'webgpu',
  isLost: false,
  limits: {maxBufferSize: 268_435_456, maxStorageBufferBindingSize: 134_217_728}
} as Device;

function createInput(): ToolRun {
  const layer = createLayer(
    {
      name: 'Counts',
      features: [0, 1, 2, 3, 4, 5].map(index => ({
        type: 'Feature',
        geometry: {type: 'Point', coordinates: [index, 0]},
        properties: {
          Count: [1, 4, 12, 64, 32, null][index],
          Predictor: index,
          Second: index % 2,
          Third: index ** 2,
          Exposure: [1, 2, 3, null, 2, 4][index]
        }
      }))
    },
    'counts'
  );
  return {
    layer,
    layers: [layer],
    kind: layer.kind,
    rows: [4, 1, 0, 5, 3, 2],
    values: {response: 'Count', predictor: 'Predictor', exposure: 'Exposure'},
    signal: new AbortController().signal
  };
}

it('packs optional predictors row-major and retains nontraining rows for result assembly', () => {
  const input = createInput();
  const values = {...input.values, second: 'Second', third: 'Third'};
  const names = getModelFields(values);
  expect(names).toEqual(['Predictor', 'Second', 'Third']);
  const packed = packModel({...input, values}, names, 'linear');
  expect(Array.from(packed.predictors)).toEqual([
    4, 0, 16, 1, 1, 1, 0, 0, 0, 5, 1, 25, 3, 1, 9, 2, 0, 4
  ]);
  expect(Array.from(packed.response)).toEqual([32, 4, 1, NaN, 64, 12]);
  expect(packed.completeCount).toBe(5);
  expect(packed.offset).toBeUndefined();
  const emptyKeyResponse = {
    ...input,
    layer: {
      ...input.layer,
      columns: input.layer.columns.map(column =>
        column.key === 'Count' ? {...column, key: ''} : column
      )
    },
    values: {...values, response: ''}
  };
  expect(
    packModel(emptyKeyResponse, getModelFields(emptyKeyResponse.values), 'linear').response
  ).toEqual(packed.response);
});

it('packs a float32 log offset, counts complete cases and maps missing outcomes to null', () => {
  const input = createInput();
  const names = getModelFields(input.values);
  const packed = packModel(input, names, 'poisson');
  expect(Array.from(packed.offset ?? [])).toEqual(
    [2, 2, 1, 4, NaN, 3].map(value => Math.fround(Math.log(value)))
  );
  expect(packed.completeCount).toBe(4);
  const gpu = assembleOutcome(
    input,
    names,
    packed,
    {
      fitted: Float32Array.of(32, 4, 1, NaN, NaN, 12),
      coefficients: Float32Array.of(0, Math.log(2)),
      count: 4,
      iterations: 1
    },
    false,
    'GPUGlobalPoissonGLM'
  );
  const cpu = runOutcomeModel(input, false);
  expect(gpu.summary?.slice(0, 2)).toEqual(cpu.summary?.slice(0, 2));
  expect(gpu.source).toContain(
    'Log exposure offset from Exposure. WebGPU ran GPUGlobalPoissonGLM.'
  );
  expect(gpu.style).toEqual(cpu.style);
  expect(gpu.features.map(feature => feature.properties['Fitted count · Count'])).toEqual([
    32,
    4,
    1,
    null,
    null,
    12
  ]);
  expect(gpu.features.map(feature => feature.properties['Poisson residual'])).toEqual([
    0,
    0,
    0,
    null,
    null,
    0
  ]);
  expect(gpu.features[0].geometry).toBe(input.layer.features[4].geometry);
  expect(gpu.table?.map(term => term.Term)).toEqual(cpu.table?.map(term => term.Term));
  expect(gpu.table?.[1].Estimate).toBeCloseTo(Number(cpu.table?.[1].Estimate), 5);
});

it('rejects Poisson selections with too few rows after missing exposure is removed', () => {
  const input = {...createInput(), rows: [0, 1, 3]};
  expect(
    packModel({...input, values: {...input.values, exposure: ''}}, ['Predictor'], 'poisson')
      .completeCount
  ).toBe(3);
  expect(() => packModel(input, ['Predictor'], 'poisson')).toThrow('Include more complete rows');
});

it('preserves mixed-cell and stored float32 thresholds through regression publication', async () => {
  const grid = {
    label: 'grid',
    value: JSON.stringify({
      width: 4,
      height: 1,
      spacing: [1, 1],
      firstCenter: [0.5, 0.5],
      float32Cells: {Filled: [1, 3]}
    })
  };
  const layer = createLayer(
    {
      name: 'Mixed precision',
      summary: [grid, {label: 'float32Fields', value: '["Published"]'}],
      features: [4, 1, 3, 2].map((Outcome, id) => ({
        id,
        type: 'Feature',
        geometry: {
          type: 'Polygon',
          coordinates: [
            [
              [id, 0],
              [id + 1, 0],
              [id + 1, 1],
              [id, 1],
              [id, 0]
            ]
          ]
        },
        properties: {
          Outcome,
          Binary: id % 2,
          Predictor: id,
          Published: Math.fround(0.7),
          Filled: Math.fround(0.7)
        }
      }))
    },
    'mixed-precision'
  );
  const input: ToolRun = {
    layer,
    layers: [layer],
    kind: layer.kind,
    rows: [3, 0, 1],
    values: {response: 'Outcome', predictor: 'Predictor'},
    signal: new AbortController().signal
  };
  const names = ['Predictor'];
  const design = packModel(input, names, 'linear');
  const readback = computeOrdinaryLeastSquaresOnCPU(design);
  const linearFields = [
    'Residual · Outcome',
    'Fitted · Outcome',
    'Prediction · Outcome',
    'Model R²'
  ];
  const linear = assembleLinearFit(input, names, readback, ['GPUOrdinaryLeastSquares']);
  const spatial = assembleLinearFit(input, names, readback, ['GPUOrdinaryLeastSquares'], {
    count: 3,
    detail: 'Residual diagnostics.',
    statistic: Math.fround(-1 / 3),
    permutation: Math.fround(0.7)
  });
  const cases = [
    {dataset: linear, fields: linearFields},
    {
      dataset: spatial,
      fields: [...linearFields, 'Residual Moran’s I', 'Residual Moran permutation p']
    },
    ...(['poisson', 'probit'] as const).map(kind => {
      const binary = kind === 'probit';
      const run = {...input, values: {...input.values, response: binary ? 'Binary' : 'Outcome'}};
      const packed = packModel(run, names, kind);
      const result = {
        fitted: new Float32Array(input.rows.length).fill(0.7),
        coefficients: Float32Array.of(1, 0),
        count: packed.completeCount,
        iterations: 1
      };
      return {
        dataset: assembleOutcome(
          run,
          names,
          packed,
          result,
          binary,
          binary ? 'GPUProbitRegression' : 'GPUGlobalPoissonGLM'
        ),
        fields: [binary ? 'Probability · Binary' : 'Fitted count · Outcome']
      };
    })
  ];

  const filter = processingTools.find(tool => tool.id === 'filter');
  if (!filter) throw new Error('Expected Filter in the processing registry.');
  for (const {dataset, fields} of cases) {
    expect(dataset.summary).toContainEqual(grid);
    expect(dataset.summary).toContainEqual({
      label: 'float32Fields',
      value: JSON.stringify(['Published', ...fields])
    });
    const published = createLayer(dataset, 'regression-precision');
    const filterInput = {
      ...input,
      layer: published,
      layers: [published],
      rows: published.features.map((_, index) => index),
      engine: 'CPU' as const
    };
    const mixed = await filter.run({
      ...filterInput,
      values: {field: 'Filled', operator: 'atLeast', value: '0.7'}
    });
    expect(mixed.features.map(feature => feature.id)).toEqual([3, 0, 1]);
    if (fields.length === 1) {
      const fitted = await filter.run({
        ...filterInput,
        values: {field: fields[0], operator: 'atLeast', value: '0.7'}
      });
      expect(fitted.features.map(feature => feature.id)).toEqual(input.rows);
    }
  }
});

it.each([
  ['regression', 'Fitted · Outcome'],
  ['poisson-regression', 'Fitted count · Outcome'],
  ['probit-regression', 'Probability · Outcome'],
  ['spatial-regression', 'Residual Moran’s I']
])('shares output preflight and labels automatic fallback for %s', async (toolId, field) => {
  const tool = processingTools.find(candidate => candidate.id === toolId);
  if (!tool) throw new Error('Expected ' + toolId + ' in the processing registry.');
  expect(tool.engine).toBe('WebGPU');
  expect(tool.engines?.CPU).toBeDefined();
  expect(tool.engines?.WebGPU).toBeDefined();

  const features = [1, 0, 1, 0, 1].map((Outcome, index) => ({
    type: 'Feature' as const,
    geometry: {
      type: 'Polygon' as const,
      coordinates: [
        [
          [index, 0],
          [index + 1, 0],
          [index + 1, 1],
          [index, 1],
          [index, 0]
        ]
      ]
    },
    properties: {Outcome, Predictor: index}
  }));
  const layer = createLayer({name: 'Observations', features}, 'observations');
  const input: ToolRun = {
    layer,
    layers: [layer],
    kind: layer.kind,
    rows: features.map((_, index) => index),
    values: {response: 'Outcome', predictor: 'Predictor', criterion: 'rook', permutations: '99'},
    signal: new AbortController().signal,
    device: {...DEVICE_WITH_STANDARD_LIMITS, isLost: true} as Device
  };
  const result = await tool.run(input);
  expect(result.summary).toContainEqual({label: 'Engine', value: 'CPU'});
  expect(result.summary).toContainEqual({
    label: 'Engine selection',
    value: 'WebGPU unavailable. Ran on CPU.'
  });
  expect(result.features[0].properties).toHaveProperty(field);
  await expect(tool.run({...input, engine: 'WebGPU'})).rejects.toThrow('WebGPU is unavailable');

  const authored = createLayer(
    {
      name: 'Authored fields',
      features: features.map(feature => ({
        ...feature,
        properties: {...feature.properties, [field]: 123}
      }))
    },
    'authored'
  );
  for (const engine of ['CPU', 'WebGPU'] as const) {
    await expect(tool.run({...input, layer: authored, layers: [authored], engine})).rejects.toThrow(
      'already has the “' + field + '” field'
    );
  }
});

it('uses residual energy rather than rounded R² and recognizes a complete active graph', () => {
  const fitSummary = new Float32Array(GPU_ORDINARY_LEAST_SQUARES_SUMMARY_LENGTH);
  fitSummary[GPU_ORDINARY_LEAST_SQUARES_SUMMARY_R_SQUARED] = 1;
  fitSummary[GPU_ORDINARY_LEAST_SQUARES_SUMMARY_TOTAL_SUM_OF_SQUARES] = 128;
  fitSummary[GPU_ORDINARY_LEAST_SQUARES_SUMMARY_RESIDUAL_SUM_OF_SQUARES] = 128 * 2 ** -44;
  const permutationSummary = new Float32Array(GPU_GLOBAL_PERMUTATION_SUMMARY.length);
  permutationSummary[GPU_GLOBAL_PERMUTATION_SUMMARY.observed] = Math.fround(-1 / 3);
  permutationSummary[GPU_GLOBAL_PERMUTATION_SUMMARY.pseudoPValue] = 0.39;
  const readback = {
    criterion: 'queen' as const,
    permutations: 99,
    count: 4,
    activeLinkCount: 12,
    fitSummary,
    permutationSummary
  };
  const unresolved = assembleResidualDiagnosis(readback);
  expect(unresolved).toMatchObject({count: 4, statistic: null, permutation: null});
  expect(unresolved.detail).toContain('cannot resolve residual variation');

  fitSummary[GPU_ORDINARY_LEAST_SQUARES_SUMMARY_RESIDUAL_SUM_OF_SQUARES] = 128 * 2 ** -32;
  expect(assembleResidualDiagnosis(readback)).toMatchObject({
    count: 4,
    statistic: Math.fround(-1 / 3),
    permutation: 1
  });
  expect(assembleResidualDiagnosis({...readback, activeLinkCount: 10}).permutation).toBe(
    Math.fround(0.39)
  );
  expect(assembleResidualDiagnosis({...readback, permutations: 0}).permutation).toBeNull();
});

it('selects CPU automatically above the spatial visit budget and explains explicit errors', async () => {
  const layer = createLayer(
    {
      name: 'Grid',
      features: Array.from({length: 1501}, (_, index) => {
        const left = index % 50;
        const bottom = Math.floor(index / 50);
        return {
          type: 'Feature',
          geometry: {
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
          },
          properties: {Predictor: index, Outcome: index + (index % 5)}
        };
      })
    },
    'budget'
  );
  const input: ToolRun = {
    layer,
    layers: [layer],
    rows: layer.features.map((_, index) => index),
    kind: layer.kind,
    values: {response: 'Outcome', predictor: 'Predictor', criterion: 'rook', permutations: '499'},
    signal: new AbortController().signal,
    device: DEVICE_WITH_STANDARD_LIMITS
  };
  const native = statisticsTools.find(tool => tool.id === 'spatial-regression');
  if (!native) throw new Error('Expected spatial regression in the tool catalog.');
  const tool: ProcessingTool = {
    ...native,
    engine: 'WebGPU',
    engines: {CPU: {run: native.run}, WebGPU: spatialRegression}
  };
  const worker = vi.fn(async (_tool: ProcessingTool, run: ToolRun) => {
    expect(run.engine).toBe('CPU');
    return {name: 'CPU result', features: [layer.features[0]]};
  });
  for (const [permutations, maximumRows] of [
    ['999', 750],
    ['499', 1500]
  ] as const) {
    const values = {...input.values, permutations};
    const maximum = {...input, values, rows: input.rows.slice(0, maximumRows)};
    const overBudget = {...maximum, rows: input.rows.slice(0, maximumRows + 1)};
    expect(spatialRegression.supports?.(maximum)).toBe(true);
    expect(spatialRegression.supports?.(overBudget)).toBe(false);
    expect((await executeTool(tool, overBudget, worker)).summary).toContainEqual({
      label: 'Engine',
      value: 'CPU'
    });
    await expect(executeTool(tool, {...overBudget, engine: 'WebGPU'}, worker)).rejects.toThrow(
      /24 million permutation neighbor-visit budget.*CPU engine/
    );
  }
  expect(worker).toHaveBeenCalledTimes(2);
});

it('uses the same spatial vertex and storage limits for automatic admission and explicit runs', async () => {
  function createFeature(index: number, subdivisions: number) {
    const left = index / 4;
    const right = left + 0.25;
    const top = Array.from({length: subdivisions}, (_, step) => [right - (step + 1) / 1024, 1]);
    return {
      type: 'Feature' as const,
      geometry: {
        type: 'Polygon' as const,
        coordinates: [[[left, 0], [right, 0], [right, 1], ...top, [left, 1], [left, 0]]]
      },
      properties: {Predictor: index, Outcome: index + (index % 5)}
    };
  }
  const features = Array.from({length: 500}, (_, index) => createFeature(index, 245));
  const layer = createLayer({name: 'Detailed adjacent areas', features}, 'spatial-limit');
  const overLimitLayer = createLayer(
    {...layer, features: [createFeature(0, 246), ...features.slice(1)]},
    'spatial-over-limit'
  );
  const input: ToolRun = {
    layer,
    layers: [layer],
    rows: features.map((_, index) => index),
    kind: layer.kind,
    values: {response: 'Outcome', predictor: 'Predictor', criterion: 'rook', permutations: '99'},
    signal: new AbortController().signal
  };
  const tooManyVertices = {...input, layer: overLimitLayer, layers: [overLimitLayer]};
  const constrained = {
    ...input,
    device: {
      ...DEVICE_WITH_STANDARD_LIMITS,
      limits: {...DEVICE_WITH_STANDARD_LIMITS.limits, maxStorageBufferBindingSize: 1_999_999}
    } as Device
  };
  expect(spatialRegression.supports?.(input)).toBe(true);
  expect(spatialRegression.supports?.(tooManyVertices)).toBe(false);
  expect(spatialRegression.supports?.(constrained)).toBe(false);

  const tool = processingTools.find(candidate => candidate.id === 'spatial-regression');
  if (!tool) throw new Error('Expected spatial regression in the processing registry.');
  const oversizedRun = {...tooManyVertices, device: DEVICE_WITH_STANDARD_LIMITS};
  const result = await tool.run(oversizedRun);
  expect(result.summary).toContainEqual({label: 'Engine', value: 'CPU'});
  expect(result.summary).toContainEqual({label: 'Connected residuals', value: '500'});
  await expect(tool.run({...oversizedRun, engine: 'WebGPU'})).rejects.toThrow(
    /125,000 vertex limit.*CPU engine/
  );
  await expect(tool.run({...constrained, engine: 'WebGPU'})).rejects.toThrow(
    /1,999,999-byte WebGPU storage binding limit.*CPU engine/
  );
});

it('checks raw outcome validity and rounded predictor and offset limits', () => {
  const input = createInput();
  const layer = {
    ...input.layer,
    columns: input.layer.columns.map(column =>
      column.key === 'Predictor'
        ? {...column, values: [0, 1, 1024 + 0.00001, 3, 4, 5]}
        : column.key === 'Exposure'
          ? {...column, values: [1, 2, 3, Math.exp(20 + 0.0000001), 2, 4]}
          : column
    )
  };
  const adjusted = {...input, layer};
  const packed = packModel(adjusted, ['Predictor'], 'poisson');
  expect(packed.predictors[5]).toBe(1024);
  expect(packed.offset?.[4]).toBe(20);
  const invalid = {
    ...adjusted,
    layer: {
      ...layer,
      columns: layer.columns.map(column =>
        column.key === 'Count' ? {...column, values: [0, 1 + 1e-9, 1, 0, 1, 0]} : column
      )
    }
  };
  expect(() => packModel(invalid, ['Predictor'], 'probit')).toThrow('response coded 0 or 1');
  expect(() => packModel(invalid, ['Predictor'], 'poisson')).toThrow('whole event counts');
});

it('checks row, storage-binding and byte budgets before allocating model buffers', () => {
  expect(() => checkModelCapacity(DEVICE_WITH_STANDARD_LIMITS, 2 ** 20 + 1, 1, 'poisson')).toThrow(
    /1,048,576 rows limit/
  );
  expect(() => checkModelCapacity(DEVICE_WITH_STANDARD_LIMITS, 800_000, 3, 'linear')).toThrow(
    /128 MiB WebGPU working budget/
  );
  const constrained = {
    ...DEVICE_WITH_STANDARD_LIMITS,
    limits: {
      ...DEVICE_WITH_STANDARD_LIMITS.limits,
      maxStorageBufferBindingSize: 8192
    }
  } as Device;
  expect(() => checkModelCapacity(constrained, 800, 3, 'probit')).toThrow(
    /8,192-byte WebGPU storage binding limit/
  );
});

it('uses the shared device or rejects before creating a graph', async () => {
  const input = createInput();
  for (const engine of [regression, poissonRegression, probitRegression, spatialRegression]) {
    await expect(engine.run(input)).rejects.toThrow(/shared WebGPU device/);
    const controller = new AbortController();
    controller.abort();
    await expect(engine.run({...input, signal: controller.signal})).rejects.toHaveProperty(
      'name',
      'AbortError'
    );
    await expect(
      engine.run({...input, rows: [], device: DEVICE_WITH_STANDARD_LIMITS})
    ).rejects.toThrow('Include more complete rows');
  }
});

it('pins the CPU spatial tail for the headless comparison', async () => {
  const response = [1, 0, -2, -1, 3, -1, null, 0];
  const layer = createLayer(
    {
      name: 'Corner neighbors',
      features: response.map((residual, index) => {
        const corner = index === 7 ? 20 : index;
        return {
          type: 'Feature',
          geometry: {
            type: 'Polygon',
            coordinates: [
              [
                [corner, corner],
                [corner + 1, corner],
                [corner + 1, corner + 1],
                [corner, corner + 1],
                [corner, corner]
              ]
            ]
          },
          properties: {
            Predictor: index,
            Outcome: residual === null ? null : 4 + 3 * index + residual
          }
        };
      })
    },
    'corners'
  );
  const input: ToolRun = {
    layer,
    layers: [layer],
    rows: [0, 1, 2, 3, 4, 5, 6, 7],
    kind: layer.kind,
    values: {response: 'Outcome', predictor: 'Predictor', criterion: 'queen', permutations: '99'},
    signal: new AbortController().signal,
    device: DEVICE_WITH_STANDARD_LIMITS
  };
  const cpu = await runRegression(input, true);
  expect(cpu.features[0].properties['Residual Moran’s I']).toBeCloseTo(-11 / 32, 6);
  expect(cpu.features[0].properties['Residual Moran permutation p']).toBe(0.75);
});
