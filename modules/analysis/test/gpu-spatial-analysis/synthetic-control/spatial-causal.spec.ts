// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {GPUSpatialSyntheticControl} from '../../../src/gpu-spatial-analysis/synthetic-control/gpu-spatial-synthetic-control';
import {CPUSpatialSyntheticControlOperation} from '../../../src/gpu-spatial-analysis/synthetic-control/cpu-spatial-synthetic-control-operation';
import {
  GPUSpatialSyntheticControlOperation,
  type SpatialSyntheticControlOperationProps
} from '../../../src/gpu-spatial-analysis/synthetic-control/gpu-spatial-synthetic-control-operation';
import {
  getGPUSpatialDifferenceInDifferencesParameterValues,
  getGPUSpatialSyntheticControlParameterValues
} from '../../../src/gpu-spatial-analysis/synthetic-control/spatial-causal-parameters';
import {readSpatialCausalResult} from '../../../src/gpu-spatial-analysis/synthetic-control/spatial-causal-result';
import {SPATIAL_PLACEBO_RANK_WGSL} from '../../../src/gpu-spatial-analysis/synthetic-control/synthetic-control-kernels';
import {
  runOperationGraph,
  type OperationGraphInput,
  type OperationGraphRows
} from '../../utils/mixed-execution-test-utils';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  differenceRows,
  DIFFERENCE_OPTIONS,
  DIFFERENCE_ORACLE,
  fitThreeUnitOracle,
  SYNTHETIC_OPTIONS,
  syntheticOutcomes,
  SLOW_SYNTHETIC_OPTIONS,
  slowSyntheticOutcomes,
  ADJACENT_PLACEBO_ERRORS,
  GROUP_CONSTANT_OPTIONS,
  groupConstantDifferenceRows,
  differenceRowsWithCommonLargeOutcome,
  HETEROGENEOUS_OPTIONS,
  heterogeneousDifferenceRows,
  EXTREME_SYNTHETIC_OPTIONS,
  extremeSyntheticOutcomes
} from './spatial-causal-oracle';

const SYNTHETIC_OUTPUT = {
  weights: 'weights',
  counterfactual: 'counterfactual',
  effects: 'effects',
  fitErrors: 'fitErrors',
  placeboStatistics: 'placeboStatistics',
  pValue: 'pValue',
  validity: 'validity',
  status: {
    complete: 'complete',
    converged: 'converged',
    iterationCount: 'iterationCount',
    iterationLimitReached: 'iterationLimitReached',
    unresolvedCount: 'unresolvedCount'
  }
};

const DIFFERENCE_OUTPUT = {
  exposure: 'exposure',
  coefficients: 'coefficients',
  standardErrors: 'standardErrors',
  validity: 'validity',
  clusterCount: 'clusterCount',
  status: {complete: 'complete', invalidCount: 'invalidCount', inputIncomplete: 'inputIncomplete'}
};

const DIFFERENCE_OPERATION: SpatialSyntheticControlOperationProps = {
  ...DIFFERENCE_OPTIONS,
  method: 'difference-in-differences',
  outcomes: 'outcomes',
  parameters: 'parameters',
  treatment: 'treatment',
  clusterIds: 'clusterIds',
  spatialWeights: {
    offsets: 'offsets',
    neighbors: 'neighbors',
    weights: 'weights',
    status: {complete: 'weightsComplete'}
  },
  output: DIFFERENCE_OUTPUT
};

function bindRows(
  rows: Record<string, Float32Array | Uint32Array>
): Record<string, OperationGraphInput> {
  return Object.fromEntries(
    Object.entries(rows).map(([name, values]) => [
      name,
      {format: values instanceof Uint32Array ? 'uint32' : 'float32', values}
    ])
  );
}

function expectClose(
  actual: ArrayLike<number>,
  expected: ArrayLike<number>,
  tolerance = 1e-4
): void {
  expect(actual.length).toBe(expected.length);
  for (let index = 0; index < expected.length; index++) {
    if (Number.isNaN(expected[index])) expect(actual[index]).toBeNaN();
    else {
      expect(Number.isFinite(actual[index])).toBe(true);
      expect(Math.abs(actual[index] - expected[index])).toBeLessThanOrEqual(tolerance);
    }
  }
}

function graphOutputNames(props: SpatialSyntheticControlOperationProps): string[] {
  const {status, ...views} = props.output;
  return [...Object.values(views), ...Object.values(status)];
}

async function runBoth(
  props: SpatialSyntheticControlOperationProps,
  inputs: Record<string, OperationGraphInput>
) {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const outputs = graphOutputNames(props);
  const gpu = await runOperationGraph(device, {
    inputs,
    outputs,
    operations: [new GPUSpatialSyntheticControlOperation(props)]
  });
  const cpu = await runOperationGraph(device, {
    inputs,
    outputs,
    operations: [new CPUSpatialSyntheticControlOperation(props)]
  });
  for (const name of outputs) {
    // The same tolerance can give different projected-gradient stopping counts in f32 and f64.
    if (name === 'iterationCount' && gpu[name][0] > 0) {
      expect(cpu[name][0]).toBeGreaterThan(0);
      const budget =
        props.method === 'difference-in-differences' ? 0 : (props.maximumIterations ?? 128);
      expect(gpu[name][0]).toBeLessThanOrEqual(budget);
    } else if (gpu[name] instanceof Uint32Array) {
      expect(Array.from(gpu[name])).toEqual(Array.from(cpu[name]));
    } else {
      expectClose(gpu[name], cpu[name]);
    }
  }
  return gpu;
}

function expectOracle(
  rows: Record<string, OperationGraphRows>,
  expected: Record<string, number[]>
): void {
  for (const [name, values] of Object.entries(expected)) expectClose(rows[name], values);
}

it.each([
  false,
  true
])('fits a two-donor counterfactual and refits each placebo (zero budget %s)', async zeroBudget => {
  const outcomes = syntheticOutcomes();
  const props: SpatialSyntheticControlOperationProps = {
    ...SYNTHETIC_OPTIONS,
    maximumIterations: zeroBudget ? 0 : 256,
    outcomes: 'outcomes',
    parameters: 'parameters',
    output: SYNTHETIC_OUTPUT
  };
  const output = await runBoth(
    props,
    bindRows({
      outcomes,
      parameters: getGPUSpatialSyntheticControlParameterValues(4e-7)
    })
  );
  const expected = fitThreeUnitOracle(outcomes, SYNTHETIC_OPTIONS.treatedUnitRow, zeroBudget);
  expectOracle(output, {...expected, pValue: zeroBudget ? [NaN] : expected.pValue});
  expect(Array.from(output['validity'])).toEqual([1, 1, 1]);
  expect(output['complete'][0]).toBe(Number(!zeroBudget));
  expect(output['converged'][0]).toBe(Number(!zeroBudget));
  expect(output['iterationLimitReached'][0]).toBe(Number(zeroBudget));
  expect(output['unresolvedCount'][0]).toBe(zeroBudget ? 3 : 0);
});

it('ranks zero-pre-error placebos and treats exact ties inclusively', async () => {
  const props: SpatialSyntheticControlOperationProps = {
    ...SYNTHETIC_OPTIONS,
    maximumIterations: 0,
    outcomes: 'outcomes',
    parameters: 'parameters',
    output: SYNTHETIC_OUTPUT
  };
  // Identical pre-periods mean every uniform assignment is already optimal. Equal observed
  // post outcomes in rows 0 and 1 produce exact tied upper-tail ratios with row 2 as well.
  const outcomes = Float32Array.of(1, 2, 0, 0, 1, 2, 0, 0, 1, 2, 6, 6);
  const output = await runBoth(
    props,
    bindRows({
      outcomes,
      parameters: getGPUSpatialSyntheticControlParameterValues()
    })
  );
  expectOracle(output, fitThreeUnitOracle(outcomes, SYNTHETIC_OPTIONS.treatedUnitRow));
  expect(Array.from(output['placeboStatistics'])).toEqual([1, 1, 1]);
  expect(output['pValue'][0]).toBe(1);
  expect(output['iterationCount'][0]).toBe(0);
  expect(output['complete'][0]).toBe(1);
});

it('publishes missing outputs for a nonfinite balanced-panel cell', async () => {
  const outcomes = syntheticOutcomes();
  outcomes[3] = NaN;
  const output = await runBoth(
    {
      ...SYNTHETIC_OPTIONS,
      maximumIterations: 2,
      outcomes: 'outcomes',
      parameters: 'parameters',
      output: SYNTHETIC_OUTPUT
    },
    bindRows({outcomes, parameters: getGPUSpatialSyntheticControlParameterValues()})
  );
  expect(Array.from(output['validity'])).toEqual([0, 0, 0]);
  expect(output['unresolvedCount'][0]).toBe(3);
  expect(output['iterationLimitReached'][0]).toBe(0);
  expect(Array.from(output['effects']).every(Number.isNaN)).toBe(true);
  expect(output['pValue'][0]).toBeNaN();
});

it('rewrites uncertainty, weights and fit status when a compiled graph is replayed', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  let compiled: ReturnType<typeof graph.compile> | undefined;
  const bind = <Format extends 'float32' | 'float32x2' | 'uint32'>(
    format: Format,
    length: number
  ) => {
    const buffer = createOutputBuffer(device, length * (format === 'float32x2' ? 2 : 1));
    buffers.push(buffer);
    return {
      buffer,
      view: importGraphBuffer(graph, `port-${buffers.length}`, buffer, format, length)
    };
  };
  try {
    const outcomes = bind('float32', 12);
    const parameters = bind('float32', 1);
    const weights = bind('float32', 3);
    const pValue = bind('float32', 1);
    const complete = bind('uint32', 1);
    const iterationLimitReached = bind('uint32', 1);
    const validity = bind('uint32', 3);
    graph.add(
      new GPUSpatialSyntheticControl({
        ...SYNTHETIC_OPTIONS,
        maximumIterations: 0,
        outcomes: outcomes.view,
        parameters: parameters.view,
        output: {
          weights: weights.view,
          counterfactual: bind('float32', 4).view,
          effects: bind('float32', 4).view,
          fitErrors: bind('float32x2', 3).view,
          placeboStatistics: bind('float32', 3).view,
          pValue: pValue.view,
          validity: validity.view,
          status: {
            complete: complete.view,
            iterationCount: bind('uint32', 1).view,
            converged: bind('uint32', 1).view,
            iterationLimitReached: iterationLimitReached.view,
            unresolvedCount: bind('uint32', 1).view
          }
        }
      })
    );
    compiled = graph.compile();
    parameters.buffer.write(getGPUSpatialSyntheticControlParameterValues());
    outcomes.buffer.write(new Float32Array(12));
    submitGraph(device, compiled, undefined);
    expect((await readFloat32(pValue.buffer, 1))[0]).toBe(1);
    expect((await readUint32(complete.buffer, 1))[0]).toBe(1);

    parameters.buffer.write(Float32Array.of(0));
    submitGraph(device, compiled, undefined);
    expect((await readFloat32(pValue.buffer, 1))[0]).toBeNaN();
    expect(Array.from(await readFloat32(weights.buffer, 3)).every(Number.isNaN)).toBe(true);
    expect((await readUint32(complete.buffer, 1))[0]).toBe(0);

    parameters.buffer.write(getGPUSpatialSyntheticControlParameterValues());
    outcomes.buffer.write(syntheticOutcomes());
    submitGraph(device, compiled, undefined);
    expect(Array.from(await readFloat32(weights.buffer, 3))).toEqual([0.5, 0, 0.5]);
    expect(Array.from(await readUint32(validity.buffer, 3))).toEqual([1, 1, 1]);
    expect((await readUint32(iterationLimitReached.buffer, 1))[0]).toBe(1);
    expect((await readFloat32(pValue.buffer, 1))[0]).toBeNaN();
  } finally {
    try {
      compiled?.destroy();
    } finally {
      for (const buffer of buffers) buffer.destroy();
    }
  }
});

it.each([
  'identified',
  'rank-deficient',
  'single-cluster',
  'incomplete'
] as const)('estimates weighted exposure, direct effect and clustered uncertainty (%s)', async scenario => {
  const rows = differenceRows();
  if (scenario === 'rank-deficient') rows.weights.fill(0);
  if (scenario === 'single-cluster') rows.clusterIds.fill(0);
  const output = await runBoth(
    DIFFERENCE_OPERATION,
    bindRows({
      ...rows,
      weightsComplete: Uint32Array.of(Number(scenario !== 'incomplete')),
      parameters: getGPUSpatialDifferenceInDifferencesParameterValues()
    })
  );
  if (scenario === 'identified') {
    expectOracle(output, DIFFERENCE_ORACLE);
    expect(output['clusterCount'][0]).toBe(4);
    expect(output['complete'][0]).toBe(1);
  } else if (scenario === 'single-cluster') {
    expectOracle(output, {
      exposure: DIFFERENCE_ORACLE.exposure,
      coefficients: DIFFERENCE_ORACLE.coefficients,
      standardErrors: [NaN, NaN, NaN]
    });
    expect(output['validity'][0]).toBe(1);
    expect(output['clusterCount'][0]).toBe(1);
    expect(output['complete'][0]).toBe(0);
  } else {
    const incomplete = scenario === 'incomplete';
    expectOracle(output, {
      exposure: Array.from({length: 8}, () => (incomplete ? NaN : 0)),
      coefficients: [NaN, NaN, NaN],
      standardErrors: [NaN, NaN, NaN]
    });
    expect(output['inputIncomplete'][0]).toBe(Number(incomplete));
    expect(output['invalidCount'][0]).toBe(0);
    expect(output['validity'][0]).toBe(0);
    expect(output['complete'][0]).toBe(0);
  }
});

it('publishes exactly two updates for a provisional fit with a slow simplex direction', async () => {
  const output = await runBoth(
    {
      ...SLOW_SYNTHETIC_OPTIONS,
      maximumIterations: 2,
      outcomes: 'outcomes',
      parameters: 'parameters',
      output: SYNTHETIC_OUTPUT
    },
    bindRows({
      outcomes: slowSyntheticOutcomes(),
      parameters: getGPUSpatialSyntheticControlParameterValues()
    })
  );
  expect(output['validity'][0]).toBe(1);
  expect(output['iterationCount'][0]).toBe(2);
  expect(output['iterationLimitReached'][0]).toBe(1);
  expect(output['converged'][0]).toBe(0);
  expect(output['pValue'][0]).toBeNaN();
  expectClose(output['counterfactual'], [
    0,
    (1 / 3) * (1 - 1 / 786432) ** 2,
    30 * (1 - 1 / 786432) ** 2
  ]);
});

it('strictly orders adjacent finite placebo ratios in both directions on GPU', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const {placebo, observed} = ADJACENT_PLACEBO_ERRORS;
  const buffers: Buffer[] = [];
  let compiled: ReturnType<typeof graph.compile> | undefined;
  try {
    const pairs = createInputBuffer(
      device,
      Float32Array.of(...placebo, ...observed, ...observed, ...placebo, 0, 1, 0, 2, 0, 0, 0, 0)
    );
    buffers.push(pairs);
    const output = createOutputBuffer(device, 4);
    buffers.push(output);
    graph.add(
      createWGSLKernelNode(graph, {
        id: 'spatial-placebo-ratio-regression',
        operation: 'GPUSpatialSyntheticControl',
        invocationCount: 4,
        bindings: [
          getWGSLKernelBinding('pairs', importGraphBuffer(graph, 'pairs', pairs, 'float32x4', 4)),
          getWGSLKernelBinding(
            'ranks',
            importGraphBuffer(graph, 'ranks', output, 'uint32', 4),
            'read_write'
          )
        ],
        declarations: SPATIAL_PLACEBO_RANK_WGSL,
        body: `
let start = pairsOffset + 4u * index;
let first = vec2f(pairs[start], pairs[start + 1u]);
let second = vec2f(pairs[start + 2u], pairs[start + 3u]);
ranks[ranksOffset + index] = select(0u, 1u, atLeastAsExtreme(first, second));`
      })
    );
    compiled = graph.compile();
    submitGraph(device, compiled, undefined);
    expect(await readUint32(output)).toEqual([0, 1, 1, 1]);
  } finally {
    try {
      compiled?.destroy();
    } finally {
      for (const buffer of buffers) buffer.destroy();
    }
  }
});

it('refuses a GPU synthetic design with nonzero contrasts below the supported scaling range', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const props: SpatialSyntheticControlOperationProps = {
    ...EXTREME_SYNTHETIC_OPTIONS,
    maximumIterations: 2,
    outcomes: 'outcomes',
    parameters: 'parameters',
    output: SYNTHETIC_OUTPUT
  };
  const output = await runOperationGraph(device, {
    inputs: bindRows({
      outcomes: extremeSyntheticOutcomes(),
      parameters: getGPUSpatialSyntheticControlParameterValues()
    }),
    outputs: graphOutputNames(props),
    operations: [new GPUSpatialSyntheticControlOperation(props)]
  });
  expect(Array.from(output['validity'])).toEqual([0, 0, 0]);
  expect(output['converged'][0]).toBe(0);
  expect(output['complete'][0]).toBe(0);
  expect(output['unresolvedCount'][0]).toBe(3);
  expect(output['pValue'][0]).toBeNaN();
});

it('rejects nonzero group-constant exposure at the lowest rank tolerance on GPU', async () => {
  const output = await runBoth(
    {...DIFFERENCE_OPERATION, ...GROUP_CONSTANT_OPTIONS},
    bindRows({
      ...groupConstantDifferenceRows(),
      weightsComplete: Uint32Array.of(1),
      parameters: getGPUSpatialDifferenceInDifferencesParameterValues(1e-7)
    })
  );
  expect(output['validity'][0]).toBe(0);
  expect(output['complete'][0]).toBe(0);
  expect(output['invalidCount'][0]).toBe(0);
  expect(output['exposure'][0]).toBe(0.5 + 2 ** -20);
  expect(output['exposure'][128]).toBe(1);
  expect(Array.from(output['standardErrors']).every(Number.isNaN)).toBe(true);
});

it.each([
  false,
  true
])('preserves small DiD changes beside a large common term (unequal windows %s)', async unequal => {
  const output = await runBoth(
    {...DIFFERENCE_OPERATION, periodCount: unequal ? 5 : 4},
    bindRows({
      ...differenceRowsWithCommonLargeOutcome(unequal),
      weightsComplete: Uint32Array.of(1),
      parameters: getGPUSpatialDifferenceInDifferencesParameterValues()
    })
  );
  expect(output['complete'][0]).toBe(1);
  expectClose(output['coefficients'], [0, unequal ? 1 / 3 : 0.5, 0]);
  expectClose(output['standardErrors'], [0, 0, 0]);
});

it('reads the direct-effect estimand and assumptions with a named DiD graph result', async () => {
  const props = {...DIFFERENCE_OPERATION, ...HETEROGENEOUS_OPTIONS};
  const output = await runBoth(
    props,
    bindRows({
      ...heterogeneousDifferenceRows(),
      weightsComplete: Uint32Array.of(1),
      parameters: getGPUSpatialDifferenceInDifferencesParameterValues()
    })
  );
  const result = readSpatialCausalResult(props, output);
  expect(result.method).toBe('difference-in-differences');
  expect(result.inference.assumptions).toContain(
    'The direct treatment effect is common across units and exposure levels.'
  );
  if (result.method !== 'difference-in-differences') throw new Error('unexpected result method');
  expectClose(result.coefficients, [-0.5, 0, 1]);
});
