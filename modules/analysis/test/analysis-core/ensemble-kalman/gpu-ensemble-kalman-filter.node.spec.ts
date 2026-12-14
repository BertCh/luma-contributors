// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {
  getGPUEnsembleKalmanFilterParameterValues,
  GPUEnsembleKalmanFilter,
  type GPUEnsembleKalmanFilterProps
} from '../../../src/analysis-core/ensemble-kalman/index';
import {createKernelAuditContext} from '../kernel-audit/kernel-audit-context';
import {auditWGSLModule, type WGSLDeclaredBinding} from '../kernel-audit/kernel-audit-wgsl';
import {getGPUCommandNodeKernelSources} from '../../utils/gpu-contributor-test-utils';
import {computeEnsembleKalmanOracle} from './ensemble-kalman-oracle';

function createProps(
  context: ReturnType<typeof createKernelAuditContext>
): GPUEnsembleKalmanFilterProps {
  return {
    method: 'letkf',
    width: 2,
    height: 2,
    memberCount: 3,
    maximumIterations: 4,
    background: context.view('float32', 12),
    observations: {
      cellRows: context.view('uint32', 2),
      values: context.view('float32x2', 2),
      mask: context.view('uint32', 2)
    },
    parameters: context.view('float32', 2),
    output: {
      values: context.view('float32', 12),
      validity: context.view('uint32', 4),
      status: {
        approximation: context.view('uint32', 1),
        complete: context.view('uint32', 1),
        converged: context.view('uint32', 1),
        invalidCount: context.view('uint32', 1),
        iterationCount: context.view('uint32', 1),
        iterationLimitReached: context.view('uint32', 1),
        unresolvedCount: context.view('uint32', 1)
      }
    }
  };
}

it('refuses invalid shape, layout, mode and writable destinations at construction', () => {
  const context = createKernelAuditContext('ensemble-kalman-validation');
  try {
    const base = createProps(context);
    const {observations, output} = base;
    const stochastic = {...base, method: 'stochastic' as const, maximumIterations: undefined};
    const expectRefusal = (overrides: Partial<GPUEnsembleKalmanFilterProps>, message: string) =>
      expect(() => new GPUEnsembleKalmanFilter({...base, ...overrides})).toThrow(
        `ensemble-kalman-filter ${message}`
      );
    expectRefusal({method: 'kalman' as 'letkf'}, 'method must be stochastic or letkf');
    expectRefusal({width: 0}, 'width must be an integer in [1, 1048576]');
    expectRefusal({height: 1.5}, 'height must be an integer in [1, 1048576]');
    expectRefusal({width: 1048576}, 'width * height must be an integer in [1, 1048576]');
    expectRefusal({memberCount: 1}, 'memberCount must be an integer in [2, 64]');
    expectRefusal({memberCount: 65}, 'memberCount must be an integer in [2, 64]');
    expectRefusal({maximumIterations: 33}, 'maximumIterations must be an integer in [0, 32]');
    expectRefusal(
      {method: 'stochastic'},
      'maximumIterations must be omitted for the stochastic method'
    );
    expectRefusal(
      stochastic,
      'perturbations must be supplied for stochastic and omitted for letkf'
    );
    expectRefusal(
      {...stochastic, perturbations: false as unknown as GraphDataView<'float32'>},
      'perturbations must be a graph data view'
    );
    expectRefusal(
      {perturbations: context.view('float32', 6)},
      'perturbations must be supplied for stochastic and omitted for letkf'
    );
    expectRefusal(
      {...stochastic, perturbations: context.view('float32', 5)},
      'perturbations must have 6 rows'
    );
    expectRefusal({observations: undefined!}, 'observations must provide cellRows and values');
    expectRefusal({output: undefined!}, 'output must provide values, validity and status');
    expectRefusal(
      {output: {...output, status: undefined!}},
      'output.status must provide the named uint32 status views'
    );
    expectRefusal({background: context.view('float32', 11)}, 'background must have 12 rows');
    expectRefusal(
      {background: context.view('uint32', 12) as unknown as GraphDataView<'float32'>},
      'background must be packed'
    );
    expectRefusal(
      {observations: {...observations, cellRows: context.view('uint32', 129)}},
      'observations.cellRows.length must be an integer in [0, 128]'
    );
    expectRefusal(
      {observations: {...observations, values: context.view('float32x2', 1)}},
      'observations.values must have 2 rows'
    );
    expectRefusal(
      {observations: {...observations, mask: context.view('uint32', 1)}},
      'observations.mask must have 2 rows'
    );
    expectRefusal({parameters: context.view('float32', 1)}, 'parameters must have 2 rows');
    expectRefusal(
      {output: {...output, values: context.view('float32', 11)}},
      'output.values must have at least 12 rows'
    );
    expectRefusal(
      {output: {...output, validity: context.view('uint32', 3)}},
      'output.validity must have at least 4 rows'
    );
    expectRefusal(
      {output: {...output, status: {...output.status, complete: context.view('uint32', 2)}}},
      'output.status.complete must have 1 rows'
    );
    const unsupported = {...output.status, overflow: context.view('uint32', 1)};
    expectRefusal({output: {...output, status: unsupported}}, 'output.status.overflow');
    expectRefusal(
      {output: {...output, values: base.background}},
      'outputs must not share buffers with inputs: output.values conflicts with background'
    );
    expect(
      () =>
        new GPUEnsembleKalmanFilter({
          ...base,
          output: {...output, status: {...output.status, complete: output.status.converged}}
        })
    ).toThrow(/ensemble-kalman-filter .*output.status/);
  } finally {
    context.device.destroy();
  }
});

it('requires one graph handle for disjoint writable slices and storage usage for bound imports', () => {
  const context = createKernelAuditContext('ensemble-kalman-writable-imports');
  try {
    const {graph, device} = context;
    const props = createProps(context);
    const physical = device.createBuffer({byteLength: 260, usage: Buffer.STORAGE});
    const firstHandle = graph.importBuffer(
      {id: 'status-first', byteLength: physical.byteLength, usage: physical.usage},
      physical
    );
    const secondHandle = graph.importBuffer(
      {id: 'status-second', byteLength: physical.byteLength, usage: physical.usage},
      physical
    );
    const makeOutput = (convergedHandle: typeof firstHandle) => ({
      ...props.output,
      status: {
        ...props.output.status,
        complete: graph.createDataView(firstHandle, {format: 'uint32', length: 1}),
        converged: graph.createDataView(convergedHandle, {
          format: 'uint32',
          byteOffset: 256,
          length: 1
        })
      }
    });
    expect(() => new GPUEnsembleKalmanFilter({...props, output: makeOutput(secondHandle)})).toThrow(
      'ensemble-kalman-filter output.status.converged and output.status.complete must use one graph handle'
    );
    const sharedHandle = new GPUEnsembleKalmanFilter({...props, output: makeOutput(firstHandle)});
    expect(sharedHandle.getCommandNodes(graph)).toHaveLength(4);

    const copyOnly = device.createBuffer({byteLength: 8, usage: Buffer.COPY_DST});
    const handle = graph.importBuffer(
      {id: 'copy-only-parameters', byteLength: copyOnly.byteLength, usage: copyOnly.usage},
      copyOnly
    );
    const parameters = graph.createDataView(handle, {format: 'float32', length: 2});
    expect(() => new GPUEnsembleKalmanFilter({...props, parameters})).toThrow(
      'ensemble-kalman-filter parameters buffer usage must include Buffer.STORAGE'
    );
  } finally {
    context.device.destroy();
  }
});

it('packs float32 parameters and rejects invalid encoded inflation and radius', () => {
  expect(getGPUEnsembleKalmanFilterParameterValues()).toEqual(Float32Array.of(1, 0));
  expect(
    getGPUEnsembleKalmanFilterParameterValues({inflation: 2, localizationRadius: 3.5})
  ).toEqual(Float32Array.of(2, 3.5));
  for (const inflation of [0.5, NaN, 1e100]) {
    expect(() => getGPUEnsembleKalmanFilterParameterValues({inflation})).toThrow(
      'ensemble-kalman-filter inflation must be a finite number in [1, Infinity]'
    );
  }
  for (const localizationRadius of [-1, Infinity]) {
    expect(() => getGPUEnsembleKalmanFilterParameterValues({localizationRadius})).toThrow(
      'ensemble-kalman-filter localizationRadius must be a finite number in [0, Infinity]'
    );
  }
});

it('keeps the constructor snapshot and emits one GPU-local bounded solve, including zero budget', () => {
  const context = createKernelAuditContext('ensemble-kalman-snapshot');
  try {
    const props = createProps(context);
    props.maximumIterations = 0;
    const observations = props.observations.cellRows;
    const complete = props.output.status.complete;
    const contributor = new GPUEnsembleKalmanFilter(props);
    props.width = 1;
    props.memberCount = 7;
    props.maximumIterations = 20;
    props.observations.cellRows = context.view('uint32', 1);
    props.output.status.complete = context.view('uint32', 1);
    const nodes = contributor.getCommandNodes(context.graph);
    const source = getGPUCommandNodeKernelSources(nodes)
      .map(kernel => kernel.source)
      .join('\n');
    expect(contributor.estimatedCommandNodeCount).toBe(4);
    expect(nodes).toHaveLength(contributor.estimatedCommandNodeCount);
    expect(contributor.props.observations.cellRows).toBe(observations);
    expect(contributor.props.output.status.complete).toBe(complete);
    expect(source).toContain('const ENSEMBLE_MEMBER_COUNT: u32 = 3u;');
    expect(source).toContain('const GRID_WIDTH: u32 = 2u;');
    expect(source).toContain('const OBSERVATION_COUNT: u32 = 2u;');
    expect(source).toContain('const MAXIMUM_ITERATIONS: u32 = 0u;');
    expect(source).toContain('diagonalizeLocalEnsemble(');
    expect(source).toContain(
      'atomicStore(&diagnostics[diagnosticsOffset + ITERATION_LIMIT_REACHED], 1u)'
    );
  } finally {
    context.device.destroy();
  }
});

it.each([
  'letkf',
  'stochastic'
] as const)('audits %s at 64 members and 128 observations with storage-backed solves', method => {
  const context = createKernelAuditContext(`ensemble-kalman-max-${method}`);
  try {
    const base = createProps(context);
    const cellCount = 257;
    const memberCount = 64;
    const observationCount = 128;
    const contributor = new GPUEnsembleKalmanFilter({
      ...base,
      method,
      width: cellCount,
      height: 1,
      memberCount,
      maximumIterations: method === 'letkf' ? 32 : undefined,
      background: context.view('float32', cellCount * memberCount),
      observations: {
        cellRows: context.view('uint32', observationCount),
        values: context.view('float32x2', observationCount),
        mask: context.view('uint32', observationCount)
      },
      perturbations:
        method === 'stochastic'
          ? context.view('float32', observationCount * memberCount)
          : undefined,
      output: {
        ...base.output,
        validity: context.view('uint32', cellCount),
        values: context.view('float32', cellCount * memberCount)
      }
    });
    const nodes = contributor.getCommandNodes(context.graph);
    const kernels = getGPUCommandNodeKernelSources(nodes);
    expect(contributor.estimatedCommandNodeCount).toBe(5);
    expect(nodes).toHaveLength(contributor.estimatedCommandNodeCount);
    expect(kernels).toHaveLength(nodes.length);
    for (const kernel of kernels) {
      const layout = kernel.shaderLayout as {bindings: WGSLDeclaredBinding[]};
      expect(auditWGSLModule(kernel.source, kernel.constants, layout.bindings), kernel.id).toEqual(
        []
      );
    }
    const solves = kernels.filter(({source}) =>
      source.includes('var<storage, read_write> workspace:')
    );
    expect(solves).toHaveLength(method === 'letkf' ? 2 : 1);
    if (method === 'letkf') {
      expect(solves.map(kernel => kernel.constants['FIRST_CELL'])).toEqual([0, 256]);
      expect(solves.map(kernel => kernel.constants['INVOCATION_COUNT'])).toEqual([256, 1]);
    }
    for (const {source} of solves) {
      const entryPoint = source.slice(source.indexOf('fn main('));
      expect(entryPoint).toContain(
        method === 'letkf'
          ? 'publishLocalTransform(cell, vectors, observations, rowCount);'
          : 'solveStochasticEnsembleWeights();'
      );
    }
  } finally {
    context.device.destroy();
  }
});

it('declares no observation or solve bindings for zero-length inputs at byte offset zero', () => {
  const context = createKernelAuditContext('ensemble-kalman-empty-shape');
  try {
    const contributor = new GPUEnsembleKalmanFilter({
      ...createProps(context),
      method: 'stochastic',
      maximumIterations: undefined,
      observations: {
        cellRows: context.view('uint32', 0),
        values: context.view('float32x2', 0)
      },
      perturbations: context.view('float32', 0)
    });
    const nodes = contributor.getCommandNodes(context.graph);
    expect(contributor.estimatedCommandNodeCount).toBe(3);
    expect(nodes).toHaveLength(3);
    expect(nodes[1].id).toBe('ensemble-kalman-filter-inflate-background');
    const [kernel] = getGPUCommandNodeKernelSources([nodes[1]]);
    const layout = kernel.shaderLayout as {bindings: WGSLDeclaredBinding[]};
    expect(layout.bindings.map(binding => binding.name)).toEqual([
      'background',
      'parameters',
      'analysisValues',
      'validity',
      'diagnostics'
    ]);
  } finally {
    context.device.destroy();
  }
});

it('matches closed-form analysis mean, variance and individual perturbed members', () => {
  const background = [
    [-1, 1],
    [-2, 2]
  ];
  const observations = [{cell: 0, value: 3, variance: 1, perturbations: [1, -1]}];
  const local = computeEnsembleKalmanOracle({method: 'letkf', width: 2, background, observations});
  // Sample variance = 2, gain = 2/3, posterior variance = 2/3, so members are 2 +/- sqrt(1/3).
  expect(local[0][0]).toBeCloseTo(2 - Math.sqrt(1 / 3), 12);
  expect(local[0][1]).toBeCloseTo(2 + Math.sqrt(1 / 3), 12);
  expect(local[1]).toEqual([-2, 2]);
  const stochastic = computeEnsembleKalmanOracle({
    method: 'stochastic',
    width: 2,
    background,
    observations
  });
  // The member innovations are 5 and 1. The second cell's cross gain is 4/3.
  expect(stochastic[0][0]).toBeCloseTo(7 / 3, 12);
  expect(stochastic[0][1]).toBeCloseTo(5 / 3, 12);
  expect(stochastic[1][0]).toBeCloseTo(14 / 3, 12);
  expect(stochastic[1][1]).toBeCloseTo(10 / 3, 12);
});

it('inflates the prior covariance, leaving the forecast mean unchanged without observations', () => {
  const background = [[1, 3]];
  expect(
    computeEnsembleKalmanOracle({
      method: 'letkf',
      width: 1,
      background,
      observations: [],
      inflation: 4
    })
  ).toEqual([[0, 4]]);
  const analysis = computeEnsembleKalmanOracle({
    method: 'letkf',
    width: 1,
    background,
    inflation: 4,
    observations: [{cell: 0, value: 11, variance: 1}]
  });
  // Inflated variance = 8, gain = 8/9, posterior mean = 10 and spread = 2/3.
  expect(analysis[0][0]).toBeCloseTo(10 - 2 / 3, 12);
  expect(analysis[0][1]).toBeCloseTo(10 + 2 / 3, 12);
});
