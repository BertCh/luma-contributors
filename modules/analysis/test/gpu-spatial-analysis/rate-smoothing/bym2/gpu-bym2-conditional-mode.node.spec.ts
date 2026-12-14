// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {
  GPUBYM2ConditionalMode,
  type GPUBYM2ConditionalModeProps
} from '../../../../src/gpu-spatial-analysis/rate-smoothing/bym2/gpu-bym2-conditional-mode';
import {getGPUBYM2ConditionalModeParameterValues} from '../../../../src/gpu-spatial-analysis/rate-smoothing/bym2/bym2-parameters';
import {
  createNullWebGPUDevice,
  getGPUCommandNodeKernelSources,
  getStorageBindingCount
} from '../../../utils/gpu-contributor-test-utils';
import {computeBYM2Binary64Oracle} from './bym2-binary64-oracle';
import {
  BYM2_ANALYTIC_FIXTURE,
  BYM2_WEIGHTED_PATH,
  getRecordedBYM2INLAFixture,
  hasRecordedBYM2INLAFixture
} from './bym2-fixtures';

function createConstructionFixture(rowCount = 3, slotCount = 6) {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const float32 = (name: string, length: number) =>
    createTransientView(graph, name, 'float32', length);
  const uint32 = (name: string, length: number) =>
    createTransientView(graph, name, 'uint32', length);
  const props = {
    id: 'test-bym2',
    counts: uint32('counts', rowCount),
    expectedCounts: float32('expected-counts', rowCount),
    parameters: float32('parameters', 3),
    weights: {
      offsets: uint32('offsets', rowCount + 1),
      neighbors: uint32('neighbors', slotCount),
      weights: float32('weights', slotCount)
    },
    output: {
      structuredEffects: float32('structured', rowCount),
      unstructuredEffects: float32('unstructured', rowCount),
      logRelativeRisks: float32('log-risk', rowCount),
      fittedCounts: float32('fitted', rowCount),
      validity: uint32('validity', 1),
      status: {
        iterationCount: uint32('iterations', 1),
        converged: uint32('converged', 1),
        iterationLimitReached: uint32('limit', 1),
        inputIncomplete: uint32('incomplete', 1)
      }
    }
  } satisfies GPUBYM2ConditionalModeProps;
  return {graph, props, float32, uint32};
}

it('checks the binary64 mode against the analytic two-area fixture', () => {
  const result = computeBYM2Binary64Oracle(BYM2_ANALYTIC_FIXTURE);
  expect(result.scale).toBeCloseTo(0.25, 12);
  for (const field of [
    'structuredEffects',
    'unstructuredEffects',
    'logRelativeRisks',
    'fittedCounts'
  ] as const) {
    for (const [row, expected] of BYM2_ANALYTIC_FIXTURE[field].entries()) {
      expect(result[field][row]).toBeCloseTo(expected, 9);
    }
  }
});

// Needs R with INLA to record the fixture once (see verify-bym2-inla.R); skipped until recorded.
it.skipIf(!hasRecordedBYM2INLAFixture())(
  'checks the recorded R-INLA mode against the independent constrained binary64 oracle',
  () => {
    const {input, reference} = getRecordedBYM2INLAFixture();
    const result = computeBYM2Binary64Oracle(input);
    for (const field of [
      'structuredEffects',
      'unstructuredEffects',
      'logRelativeRisks',
      'fittedCounts'
    ] as const) {
      for (const [row, expected] of reference[field].entries()) {
        expect(Math.abs(result[field][row] - expected)).toBeLessThanOrEqual(
          3e-5 * (1 + Math.abs(expected))
        );
      }
    }
  }
);

it('uses the geometric mean of unequal path marginal variances and satisfies both mass equations', () => {
  const input = BYM2_WEIGHTED_PATH;
  const result = computeBYM2Binary64Oracle(input);
  // With resistances 1 and 1/3, the centered marginal variances are 13/27, 4/27 and 7/27.
  expect(result.scale).toBeCloseTo(Math.cbrt(13 * 4 * 7) / 27, 12);
  const residuals = input.counts.map((count, row) => count - result.fittedCounts[row]);
  const residualMean = residuals.reduce((sum, value) => sum + value, 0) / residuals.length;
  expect(result.structuredEffects.reduce((sum, value) => sum + value, 0)).toBeCloseTo(0, 11);
  for (const [row, neighbors] of input.adjacency.entries()) {
    const spatialForce = neighbors.reduce(
      (sum, weight, neighbor) =>
        sum + weight * (result.structuredEffects[row] - result.structuredEffects[neighbor]),
      0
    );
    expect(result.scale * spatialForce).toBeCloseTo(
      (input.mixing / input.precision) * (residuals[row] - residualMean),
      9
    );
    expect(result.unstructuredEffects[row]).toBeCloseTo(
      ((1 - input.mixing) / input.precision) * residuals[row],
      9
    );
  }
});

it('checks scalar bounds and float32 packing', () => {
  const pack = getGPUBYM2ConditionalModeParameterValues;
  expect(Array.from(pack({mixing: 0.5, precision: 2}))).toEqual([0.5, 2, Math.fround(2e-6)]);
  expect(pack({mixing: 0, precision: 1})[0]).toBe(0);
  expect(pack({mixing: 1, precision: 1})[0]).toBe(1);
  for (const mixing of [-1, 2, NaN]) {
    expect(() => pack({mixing, precision: 1}, 'test-bym2')).toThrow(
      /^test-bym2 parameters\.mixing must be a finite number in \[0, 1\]/
    );
  }
  expect(pack({mixing: 0, precision: 2 ** -96})[1]).toBe(2 ** -96);
  for (const precision of [0, -1, 2 ** -126, 2 ** -97, Number.MAX_VALUE]) {
    expect(() => pack({mixing: 0.5, precision}, 'test-bym2')).toThrow(
      /^test-bym2 parameters\.precision must be a finite number in/
    );
  }
  for (const tolerance of [0, 0.5, Infinity]) {
    expect(() => pack({mixing: 0.5, precision: 1, tolerance}, 'test-bym2')).toThrow(
      /^test-bym2 parameters\.tolerance must be a finite number in/
    );
  }
});

it('refuses out-of-range shapes, nonpacked formats, aliasing, and unsupported status', () => {
  const {props, float32, uint32} = createConstructionFixture();
  const construct = (changes: Partial<GPUBYM2ConditionalModeProps>) =>
    new GPUBYM2ConditionalMode({...props, ...changes});
  expect(() => construct({counts: uint32('single-area', 1)})).toThrow(
    /^test-bym2 counts\.length must be an integer in \[2, 16\]/
  );
  expect(() => construct({counts: uint32('too-many-areas', 17)})).toThrow(
    /^test-bym2 counts\.length must be an integer in \[2, 16\]/
  );
  expect(() => construct({maximumIterations: 65})).toThrow(
    /^test-bym2 maximumIterations must be an integer in \[0, 64\]/
  );
  expect(() =>
    construct({counts: float32('wrong-count-format', 3) as unknown as GraphDataView<'uint32'>})
  ).toThrow(/^test-bym2 counts must be packed, uint32-aligned uint32 GPU data/);
  expect(() => construct({expectedCounts: float32('short-exposure', 2)})).toThrow(
    /^test-bym2 expectedCounts must have 3 rows/
  );
  expect(() => construct({parameters: float32('short-parameters', 2)})).toThrow(
    /^test-bym2 parameters must have 3 rows/
  );
  const chunkedWeights = {...props.weights, chunks: []};
  expect(() => construct({weights: chunkedWeights})).toThrow(
    /^test-bym2 weights must be one packed square CSR graph/
  );
  expect(() => construct({output: undefined})).toThrow(
    /^test-bym2 output must contain four one-row-per-area views and status/
  );
  expect(() =>
    construct({weights: {...props.weights, offsets: uint32('short-offsets', 3)}})
  ).toThrow(/^test-bym2 weights\.offsets must have 4 rows/);
  expect(() =>
    construct({weights: {...props.weights, weights: float32('short-weights', 5)}})
  ).toThrow(/^test-bym2 weights\.weights length must equal neighbors length/);
  expect(() => new GPUBYM2ConditionalMode(createConstructionFixture(3, 257).props)).toThrow(
    /^test-bym2 weights\.neighbors\.length must be an integer in \[1, 256\]/
  );
  expect(() =>
    construct({
      weights: {...props.weights, status: {requiredCount: uint32('uncovered-count', 1)}}
    })
  ).toThrow(/^test-bym2 weights\.status\.requiredCount needs the producer's final overflow flag/);
  expect(() =>
    construct({
      weights: {...props.weights, status: {converged: uint32('unusable-certificate', 1)}}
    })
  ).toThrow(/^test-bym2 weights\.status\.converged cannot be qualified/);
  expect(() =>
    construct({output: {...props.output, fittedCounts: float32('short-fitted', 2)}})
  ).toThrow(/^test-bym2 output\.fittedCounts must have 3 rows/);
  expect(() =>
    construct({
      output: {
        ...props.output,
        validity: uint32('long-validity', 2)
      }
    })
  ).toThrow(/^test-bym2 output\.validity must have 1 rows/);
  const unsupported = {...props.output.status, complete: uint32('unsupported', 1)};
  expect(() => construct({output: {...props.output, status: unsupported}})).toThrow(
    /^test-bym2 .*output\.status\.complete/
  );
  expect(() => construct({output: {...props.output, fittedCounts: props.expectedCounts}})).toThrow(
    /^test-bym2 outputs must not share buffers with inputs: fittedCounts conflicts with expectedCounts/
  );
  expect(() =>
    construct({output: {...props.output, fittedCounts: props.output.logRelativeRisks}})
  ).toThrow(/^test-bym2 .*logical.*overlap/);
});

it('checks unused CSR columns and status views for aliasing and graph ownership', () => {
  const {props, graph, float32, uint32} = createConstructionFixture(2, 2);
  const distances = float32('distances', 2);
  expect(
    () =>
      new GPUBYM2ConditionalMode({
        ...props,
        weights: {...props.weights, distances},
        output: {...props.output, fittedCounts: distances}
      })
  ).toThrow(
    /^test-bym2 outputs must not share buffers with inputs: fittedCounts conflicts with weights\.distances/
  );

  const count = uint32('count', 1);
  expect(
    () =>
      new GPUBYM2ConditionalMode({
        ...props,
        weights: {...props.weights, status: {count}},
        output: {...props.output, validity: count}
      })
  ).toThrow(/^test-bym2 .*output\.validity conflicts with weights\.status\.count/);

  const foreign = createConstructionFixture(2, 2);
  for (const weights of [
    {...props.weights, distances: foreign.float32('foreign-distances', 2)},
    {...props.weights, status: {count: foreign.uint32('foreign-count', 1)}}
  ]) {
    const contributor = new GPUBYM2ConditionalMode({...props, weights});
    expect(() => contributor.getCommandNodes(graph)).toThrow(
      /^test-bym2 views must belong to the target graph/
    );
  }
});

it('reads chunks once and gives shared helpers a packed weights snapshot', () => {
  const {props, graph} = createConstructionFixture();
  const explicitWeights = {...props.weights, chunks: undefined};
  const explicit = new GPUBYM2ConditionalMode({
    ...props,
    weights: explicitWeights,
    maximumIterations: 0
  });
  expect('chunks' in explicit.props.weights).toBe(false);

  let chunkReads = 0;
  const weights = {
    ...props.weights,
    get chunks() {
      chunkReads++;
      return chunkReads === 1 ? undefined : [];
    }
  };
  const contributor = new GPUBYM2ConditionalMode({...props, weights, maximumIterations: 0});
  expect(contributor.getCommandNodes(graph)).toHaveLength(4);
  expect(chunkReads).toBe(1);
});

it('can share physically aligned storage across disjoint publication dispatches', () => {
  const {props, graph, uint32} = createConstructionFixture(2, 2);
  const shared = uint32('shared-output', 4);
  const structuredEffects = graph.createDataView(shared.buffer, {format: 'float32', length: 2});
  const validity = graph.createDataView(shared.buffer, {
    format: 'uint32',
    length: 1,
    byteOffset: 8
  });
  const output = {...props.output, structuredEffects, validity};
  const contributor = new GPUBYM2ConditionalMode({...props, output, maximumIterations: 0});
  expect(contributor.getCommandNodes(graph)).toHaveLength(4);

  const overlapping = graph.createDataView(shared.buffer, {
    format: 'uint32',
    length: 1,
    byteOffset: 4
  });
  expect(
    () =>
      new GPUBYM2ConditionalMode({
        ...props,
        output: {...output, validity: overlapping}
      })
  ).toThrow(/^test-bym2 .*logical.*overlap/);
  const unstructuredEffects = graph.createDataView(shared.buffer, {
    format: 'float32',
    length: 2,
    byteOffset: 8
  });
  expect(
    () =>
      new GPUBYM2ConditionalMode({
        ...props,
        output: {...props.output, structuredEffects, unstructuredEffects}
      })
  ).toThrow(/^test-bym2 .*aligned binding.*overlap/);
});

it('snapshots nested view identities and declares the capped, gated graph with eight or fewer bindings', () => {
  const {props, graph, uint32, float32} = createConstructionFixture(16, 256);
  const options = {
    ...props,
    weights: {...props.weights, status: {complete: uint32('complete', 1)}},
    maximumIterations: 64
  };
  const certificate = options.weights.status.complete;
  const originalOutput = options.output.fittedCounts;
  const contributor = new GPUBYM2ConditionalMode(options);
  options.maximumIterations = 0;
  options.weights.status.complete = uint32('replacement-certificate', 1);
  options.output.fittedCounts = float32('replacement-output', 16);
  expect(contributor.props.weights.status?.complete).toBe(certificate);
  expect(contributor.props.output.fittedCounts).toBe(originalOutput);
  const nodes = contributor.getCommandNodes(graph);
  expect(nodes).toHaveLength(contributor.estimatedCommandNodeCount);
  expect(nodes).toHaveLength(132);
  const lastStep = nodes.find(node => node.id === 'test-bym2-newton-63');
  expect(lastStep?.condition).toMatchObject({source: 'gpu', mode: 'indirect'});
  const initialize = nodes.find(node => node.id === 'test-bym2-initialize')!;
  const kernels = getGPUCommandNodeKernelSources([initialize, lastStep!]);
  expect(kernels).toHaveLength(2);
  expect(getStorageBindingCount(kernels[0].source)).toBe(8);
  expect(kernels[0].source).toContain('factorDenseCholesky_15');
  expect(kernels[1].source).toContain('factorDenseCholesky_31');
  expect(getStorageBindingCount(kernels[1].source)).toBe(1);
});
