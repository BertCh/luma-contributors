// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUCommandGraph, createTransientView} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  GPUSpatialDurbinImpacts,
  type GPUSpatialDurbinImpactsProps
} from '../../../src/gpu-spatial-analysis/spatial-regression/durbin-impacts/gpu-spatial-durbin-impacts';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';
import {
  DURBIN_IMPACT_WEIGHTS,
  getDenseDurbinImpacts,
  getDenseDurbinMoments
} from './spatial-durbin-impacts-reference';

function createValidationFixture() {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  let nextView = 0;
  const view = <Format extends 'float32' | 'uint32'>(format: Format, length: number) =>
    createTransientView(graph, `durbin-view-${nextView++}`, format, length);
  const laggedPredictorColumns = [2, 0];
  const props = {
    id: 'durbin-test',
    predictorCount: 3,
    rowCount: 3,
    maximumPower: 2,
    laggedPredictorColumns,
    fit: {
      table: view('float32', 28),
      powerTraces: view('float32', 2),
      powerSums: view('float32', 2),
      infinityNorm: view('float32', 1),
      status: {code: view('uint32', 1), converged: view('uint32', 1)}
    },
    output: {impacts: view('float32', 10), status: {approximation: view('uint32', 1)}}
  } satisfies GPUSpatialDurbinImpactsProps;
  return {device, graph, view, props};
}

it('checks the dense oracle against closed forms and the hand-calculated scaled moments', () => {
  // W² = I here. The exact direct and indirect are (2 - 3/16) / (1 - 1/16)
  // and (5/4) * (-3/4 + 1/2) / (1 - 1/16), respectively.
  const weights = [
    [0, 2],
    [0.5, 0]
  ];
  const expected = [29 / 15, -1 / 3, 8 / 5];
  getDenseDurbinImpacts(weights, 0.25, 2, -0.75).forEach((value, index) => {
    expect(value).toBeCloseTo(expected[index], 13);
  });
  const expectedFirstPower = [2, -0.3125, 1.6875];
  getDenseDurbinImpacts(weights, 0.25, 2, -0.75, 1).forEach((value, index) => {
    expect(value).toBeCloseTo(expectedFirstPower[index], 13);
  });
  expect(getDenseDurbinImpacts(weights, 0.25, 2, -0.5)).toEqual([2, 0, 2]);
  expect(getDenseDurbinImpacts(DURBIN_IMPACT_WEIGHTS, 0, 3, -2)).toEqual([3, -2, 1]);
  expect(getDenseDurbinMoments(DURBIN_IMPACT_WEIGHTS, 2)).toEqual({
    infinityNorm: Float32Array.of(2),
    powerTraces: Float32Array.of(0, 0.5),
    powerSums: Float32Array.of(1.5, 0.75)
  });
  expect(
    getDenseDurbinMoments(
      [
        [0, 0],
        [0, 0]
      ],
      1
    )
  ).toEqual({
    infinityNorm: Float32Array.of(1),
    powerTraces: Float32Array.of(0),
    powerSums: Float32Array.of(0)
  });
});

it('rejects malformed layouts, selections and output ports at construction', () => {
  const {device, view, props} = createValidationFixture();
  try {
    const {fit, output} = props;
    const wrongFloatFormat = view('uint32', 28) as unknown as typeof fit.table;
    const wrongStatusFormat = view('float32', 1) as unknown as typeof fit.status.code;
    const cases: [Partial<GPUSpatialDurbinImpactsProps>, string][] = [
      [{predictorCount: 0}, 'predictorCount must be an integer in [1, 13]'],
      [{rowCount: 0}, 'rowCount must be an integer in [1, 4294967295]'],
      [{maximumPower: 257}, 'maximumPower must be an integer in [1, 256]'],
      [{laggedPredictorColumns: []}, 'laggedPredictorColumns.length must be an integer in [1, 3]'],
      [
        {laggedPredictorColumns: [0, 3]},
        'laggedPredictorColumns entry must be an integer in [0, 2]'
      ],
      [{laggedPredictorColumns: [2, 2]}, 'laggedPredictorColumns must contain unique indices'],
      [
        {laggedPredictorColumns: '02' as unknown as number[]},
        'laggedPredictorColumns must be an array'
      ],
      [
        {predictorCount: 8, laggedPredictorColumns: undefined},
        'laggedPredictorColumns.length must be an integer in [1, 6]'
      ],
      [
        {fit: null as unknown as typeof fit},
        'fit must supply the Durbin table, moments and solver status'
      ],
      [
        {fit: {...fit, status: null as unknown as typeof fit.status}},
        'fit.status must supply a one-word code view'
      ],
      [
        {fit: {...fit, table: view('float32', 27)}},
        'fit.table must hold at least 28 float32 values'
      ],
      [
        {fit: {...fit, table: wrongFloatFormat}},
        'fit.table must be packed, uint32-aligned float32'
      ],
      [
        {fit: {...fit, powerTraces: view('float32', 1)}},
        'fit.powerTraces must hold maximumPower (2)'
      ],
      [{fit: {...fit, powerSums: view('float32', 1)}}, 'fit.powerSums must hold maximumPower (2)'],
      [
        {fit: {...fit, infinityNorm: view('float32', 0)}},
        'fit.infinityNorm.length must be an integer in [1, 4294967295]'
      ],
      [
        {fit: {...fit, status: {code: view('uint32', 2)}}},
        'fit.status.code.length must be an integer in [1, 1]'
      ],
      [
        {fit: {...fit, status: {code: wrongStatusFormat}}},
        'fit.status.code must be packed, uint32-aligned uint32'
      ],
      [
        {
          fit: {
            ...fit,
            status: {...fit.status, complete: fit.status.converged} as typeof fit.status
          }
        },
        'fit.status.complete is unsupported'
      ],
      [
        {fit: {...fit, status: {...fit.status, converged: view('uint32', 2)}}},
        'fit.status.converged.length must be an integer in [1, 1]'
      ],
      [
        {fit: {...fit, status: {...fit.status, converged: wrongStatusFormat}}},
        'fit.status.converged must be packed, uint32-aligned uint32'
      ],
      [{output: null as unknown as typeof output}, 'output must supply an impacts view'],
      [
        {output: {...output, status: null as unknown as typeof output.status}},
        'output.status must be a record'
      ],
      [
        {output: {impacts: view('float32', 8)}},
        'output.impacts must hold predictorCount * 3 float32 values'
      ],
      [
        {output: {impacts: fit.table}},
        'outputs must not share buffers with inputs: output.impacts conflicts with fit.table'
      ],
      [
        {output: {...output, status: {approximation: view('uint32', 2)}}},
        'output.status.approximation.length must be an integer in [1, 1]'
      ],
      [
        {output: {...output, status: {approximation: wrongStatusFormat}}},
        'output.status.approximation must be packed, uint32-aligned uint32'
      ],
      [
        {output: {...output, status: {approximation: fit.status.converged}}},
        'outputs must not share buffers with inputs: output.status.approximation conflicts with fit.status.converged'
      ],
      [
        {
          output: {
            ...output,
            status: {...output.status, complete: view('uint32', 1)} as typeof output.status
          }
        },
        'output.status.complete has no writer'
      ]
    ];
    for (const [overrides, message] of cases) {
      expect(() => new GPUSpatialDurbinImpacts({...props, ...overrides})).toThrow(
        `durbin-test ${message}`
      );
    }
  } finally {
    device.destroy();
  }
});

it('accepts shared output storage with disjoint aligned bindings and refuses overlap', () => {
  const {device, graph, view, props} = createValidationFixture();
  try {
    const storage = view('float32', 65).buffer;
    const impacts = graph.createDataView(storage, {format: 'float32', length: 9});
    const makeOutput = (byteOffset: number) => ({
      impacts,
      status: {
        approximation: graph.createDataView(storage, {format: 'uint32', length: 1, byteOffset})
      }
    });
    expect(() => new GPUSpatialDurbinImpacts({...props, output: makeOutput(256)})).not.toThrow();
    for (const byteOffset of [0, 36]) {
      expect(() => new GPUSpatialDurbinImpacts({...props, output: makeOutput(byteOffset)})).toThrow(
        'durbin-test output.impacts chunk 0 and output.status.approximation chunk 0 aligned binding byte ranges must not overlap'
      );
    }
  } finally {
    device.destroy();
  }
});

it('snapshots fit and output maps, emits the original lag pass and pairs selected theta rows', () => {
  const {device, graph, view, props} = createValidationFixture();
  try {
    recordWGSLKernelNodes(graph);
    const originalCode = props.fit.status.code;
    const originalImpacts = props.output.impacts;
    const originalApproximation = props.output.status.approximation;
    const contributor = new GPUSpatialDurbinImpacts(props);
    props.laggedPredictorColumns.reverse();
    props.maximumPower = 1;
    props.fit.status.code = view('uint32', 1);
    props.fit.status.converged = view('uint32', 1);
    props.output.impacts = view('float32', 10);
    props.output.status.approximation = view('uint32', 1);
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes).toHaveLength(contributor.estimatedCommandNodeCount);
    expect(nodes.map(node => node.id)).toEqual(['durbin-test-lag-impacts', 'durbin-test-impacts']);
    const lag = getWGSLKernelNodeRecord(graph, 'durbin-test-lag-impacts')!;
    const durbin = getWGSLKernelNodeRecord(graph, 'durbin-test-impacts')!;
    expect(lag.bindings.find(binding => binding.name === 'status')?.view).toBe(originalCode);
    expect(durbin.bindings.find(binding => binding.name === 'impacts')?.view).toBe(originalImpacts);
    expect(durbin.bindings.find(binding => binding.name === 'approximation')?.view).toBe(
      originalApproximation
    );
    expect(durbin.bindings.some(binding => binding.name === 'fitConverged')).toBe(false);
    const {source} = durbin;
    expect(source).toMatch(/LAGGED_ROWS = array<u32, 3>\(\s*5u, 0u, 4u\)/);
    expect(source).toContain('var power = 2u; power > 1u; power--');
    expect(source).toContain('tableOffset + 6u * TABLE_STRIDE');
    expect(source).toContain('approximation[approximationOffset] = 1u');
    // Check the recovery order even on adapters where fma is fused and the numeric case
    // cannot exercise the zero branch.
    const recoveredCoefficient = source.indexOf(
      'powerCoefficient = coefficientWords.x + coefficientWords.y;'
    );
    const zeroShortcut = source.indexOf('if (powerCoefficient == 0.0) { return constantImpacts; }');
    expect(recoveredCoefficient).toBeGreaterThanOrEqual(0);
    expect(zeroShortcut).toBeGreaterThan(recoveredCoefficient);
  } finally {
    device.destroy();
  }
});
