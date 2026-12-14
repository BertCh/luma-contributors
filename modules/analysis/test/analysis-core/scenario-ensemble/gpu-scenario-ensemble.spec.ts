// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraphCopyNode} from '@luma.gl/graph/api';
import type {Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph, type GPUCommandGraphComputeExecutable} from '@luma.gl/graph/api';
import {expect, it, vi} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {createWGSLKernelNode} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {GPUScenarioEnsemble} from '../../../src/analysis-core/scenario-ensemble/gpu-scenario-ensemble';
import type {GPUScenarioEnsembleOutput} from '../../../src/analysis-core/scenario-ensemble/scenario-ensemble-parameters';
import {
  computeEnsembleFoldOracle,
  type EnsembleScenario
} from '../../dataframe/ensemble-fold/ensemble-fold-oracle';
import {
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  BIN_COUNT,
  CELL_COUNT,
  HISTOGRAM_RANGE,
  PERCENTILES,
  SCENARIO_COUNT,
  SCENARIO_OFFSET,
  SEED,
  TERRAIN,
  THRESHOLDS,
  UNTOUCHED_VALUE,
  createScenarioFixture,
  getFixtureInitialState,
  getFixtureParameters
} from './scenario-ensemble-fixture';
import {computeScenarioFixtureOnCPU} from './scenario-ensemble-oracle';

const STATUS_SENTINEL = 29;

function prefillStatus(summary: GPUScenarioEnsembleOutput['summary']): void {
  for (const buffer of Object.values(summary.status)) buffer.write(Uint32Array.of(STATUS_SENTINEL));
}

function computeResults(initial: readonly (readonly number[])[], seed: number, deltaShift: number) {
  return initial.map((values, scenario) =>
    computeScenarioFixtureOnCPU(
      SCENARIO_OFFSET + scenario,
      seed,
      TERRAIN,
      values,
      ...getFixtureParameters(scenario, deltaShift)
    )
  );
}

function expectWithin(actual: number, expected: number, tolerance: number): void {
  if (Number.isNaN(expected)) {
    expect(actual).toBeNaN();
  } else {
    expect(Number.isFinite(actual)).toBe(true);
    expect(Math.abs(actual - expected)).toBeLessThanOrEqual(tolerance);
  }
}

async function expectSummary(
  summary: GPUScenarioEnsembleOutput['summary'],
  scenarios: readonly EnsembleScenario[]
) {
  const thresholds = summary.exceedanceProbability ? THRESHOLDS : [];
  const percentiles = summary.percentiles ? PERCENTILES : [];
  const cells = computeEnsembleFoldOracle(
    scenarios,
    CELL_COUNT,
    HISTOGRAM_RANGE,
    BIN_COUNT,
    thresholds,
    percentiles
  );
  expect(await readUint32(summary.validCount)).toEqual(cells.map(cell => cell.validCount));
  expect(await readUint32(summary.validity)).toEqual(
    cells.map(cell => Number(cell.validCount > 0))
  );
  for (const field of ['minimum', 'maximum', 'mean', 'variance', 'standardDeviation'] as const) {
    const values = await readFloat32(summary[field]);
    values.forEach((value, cell) => expectWithin(value, cells[cell][field], 0.0002));
  }
  if (summary.exceedanceProbability) {
    const values = await readFloat32(summary.exceedanceProbability);
    thresholds.forEach((_, threshold) =>
      cells.forEach((cell, cellIndex) => {
        expectWithin(
          values[threshold * CELL_COUNT + cellIndex],
          cell.exceedanceProbability[threshold],
          1e-7
        );
      })
    );
  }
  if (summary.percentiles) {
    const values = await readFloat32(summary.percentiles);
    const binWidth = (HISTOGRAM_RANGE[1] - HISTOGRAM_RANGE[0]) / BIN_COUNT;
    percentiles.forEach((fraction, percentile) =>
      cells.forEach((cell, cellIndex) => {
        expectWithin(
          values[percentile * CELL_COUNT + cellIndex],
          cell.outsideRange ? NaN : cell.percentiles[percentile],
          fraction === 0 || fraction === 1 ? 0 : binWidth
        );
      })
    );
  }
  expect(await readUint32(summary.status.iterationCount)).toEqual([SCENARIO_COUNT]);
  expect(await readUint32(summary.status.iterationLimitReached)).toEqual([0]);
  expect(await readUint32(summary.status.complete)).toEqual([
    Number(cells.every(cell => !cell.outsideRange))
  ]);
  expect(await readUint32(summary.status.approximation)).toEqual([1]);
}

async function expectResults(
  fixture: ReturnType<typeof createScenarioFixture>,
  expected: ReturnType<typeof computeResults>
) {
  const {output, batches, scenariosPerBatch} = fixture.props;
  for (const [batchIndex, valuesBuffer] of output.values.entries()) {
    const firstScenario = batchIndex * scenariosPerBatch;
    const results = expected.slice(firstScenario, firstScenario + scenariosPerBatch);
    const values = results.flatMap(result => Array.from(result.values));
    const tail = Array<number>((scenariosPerBatch - results.length) * CELL_COUNT).fill(
      UNTOUCHED_VALUE
    );
    expect(await readFloat32(valuesBuffer)).toEqual([...values, ...tail, UNTOUCHED_VALUE]);
    expect(await readFloat32(batches[batchIndex].state.height)).toEqual([...values, ...tail]);
    if (output.validity) {
      const flags = results.flatMap(result => Array.from(result.mask, valid => (valid ? 7 : 0)));
      expect(await readUint32(output.validity[batchIndex])).toEqual([
        ...flags,
        ...tail.map(() => 15),
        15
      ]);
    }
  }
}

it('matches independent GPU states and padded batches to a counter-addressed CPU model', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const independent = createScenarioFixture(device, 1);
  const batched = createScenarioFixture(device, 2);
  const adapterCalls = [0, 0];
  const ensembles = [independent, batched].map(
    (fixture, index) =>
      new GPUScenarioEnsemble({
        ...fixture.props,
        addModelNodes: context => {
          adapterCalls[index]++;
          return fixture.props.addModelNodes(context);
        }
      })
  );
  try {
    const initial = Array.from({length: SCENARIO_COUNT}, (_, scenario) =>
      getFixtureInitialState(scenario)
    );
    const first = computeResults(initial, SEED, 0);
    const newSeed = (SEED ^ 0x01010101) >>> 0;
    const second = computeResults(
      first.map(result => Array.from(result.values)),
      newSeed,
      64
    );
    let independentPercentiles: number[] | undefined;
    for (const [index, fixture] of [independent, batched].entries()) {
      const ensemble = ensembles[index];
      const {summary} = fixture.props.output;
      ensemble.compile();
      prefillStatus(summary);
      ensemble.submit();
      await expectResults(fixture, first);
      await expectSummary(summary, first);
      if (summary.percentiles) {
        const actual = await readFloat32(summary.percentiles);
        if (index === 0) independentPercentiles = actual;
        else expect(actual).toEqual(independentPercentiles);
      }

      // Rebind no resources. Replay continues each state independently and resets the fold.
      // The new samples exceed the histogram range but their counts and moments remain useful.
      fixture.writeModelParameters(64, newSeed);
      prefillStatus(summary);
      ensemble.submit();
      await expectResults(fixture, second);
      await expectSummary(summary, second);
      expect(await readFloat32(fixture.props.shared.terrain.buffer)).toEqual(TERRAIN);
      expect(adapterCalls[index]).toBe(1);
    }
  } finally {
    for (const ensemble of ensembles) ensemble.destroy();
    independent.destroy();
    batched.destroy();
  }
});

it.each([
  'prepare',
  'encode'
] as const)('abandons earlier and current batch commands after a second-batch %s failure', async phase => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createScenarioFixture(device, 2, false, false);
  const secondOutput = fixture.props.output.values[1];
  let fail = true;
  let recordedBeforeFailure = false;
  const failure = new Error(`second-batch ${phase} failure`);
  const ensemble = new GPUScenarioEnsemble({
    ...fixture.props,
    addModelNodes: context => {
      const [node] = fixture.props.addModelNodes(context);
      if (node.type !== 'compute') throw new Error('Expected a compute fixture');
      return [
        {
          ...node,
          compile: (options): GPUCommandGraphComputeExecutable<void> => {
            const executable = node.compile(options);
            return {
              ...executable,
              prepare: encodeContext => {
                if (
                  phase === 'prepare' &&
                  fail &&
                  encodeContext.getBuffer(context.output.values) === secondOutput
                ) {
                  throw failure;
                }
                executable.prepare?.(encodeContext);
              },
              encode: encodeContext => {
                executable.encode(encodeContext);
                if (
                  phase === 'encode' &&
                  fail &&
                  encodeContext.getBuffer(context.output.values) === secondOutput
                ) {
                  recordedBeforeFailure = true;
                  throw failure;
                }
              }
            };
          }
        }
      ];
    }
  });
  try {
    const {output, batches, scenariosPerBatch} = fixture.props;
    const initial = Array.from({length: SCENARIO_COUNT}, (_, scenario) =>
      getFixtureInitialState(scenario)
    );
    prefillStatus(output.summary);
    output.summary.mean.write(new Float32Array(CELL_COUNT).fill(UNTOUCHED_VALUE));
    ensemble.compile();
    const createEncoder = device.createCommandEncoder.bind(device);
    let cleanupAttempts = 0;
    const encoderSpy = vi.spyOn(device, 'createCommandEncoder').mockImplementationOnce(options => {
      const encoder = createEncoder(options);
      const destroy = encoder.destroy.bind(encoder);
      encoder.destroy = () => {
        cleanupAttempts++;
        if (cleanupAttempts === 1) throw new Error('encoder cleanup failure');
        destroy();
      };
      return encoder;
    });
    try {
      expect(() => ensemble.submit()).toThrow(failure);
    } finally {
      encoderSpy.mockRestore();
    }
    expect(cleanupAttempts).toBe(1);
    expect(recordedBeforeFailure).toBe(phase === 'encode');
    for (const [batchIndex, buffer] of output.values.entries()) {
      expect(await readFloat32(buffer)).toEqual(Array(7).fill(UNTOUCHED_VALUE));
      const firstScenario = batchIndex * scenariosPerBatch;
      const active = initial.slice(firstScenario, firstScenario + scenariosPerBatch).flat();
      const padding = Array(6 - active.length).fill(UNTOUCHED_VALUE);
      expect(await readFloat32(batches[batchIndex].state.height)).toEqual([...active, ...padding]);
    }
    expect(await readFloat32(output.summary.mean)).toEqual(Array(CELL_COUNT).fill(UNTOUCHED_VALUE));
    for (const buffer of Object.values(output.summary.status)) {
      expect(await readUint32(buffer)).toEqual([STATUS_SENTINEL]);
    }

    fail = false;
    const results = computeResults(initial, SEED, 0);
    prefillStatus(output.summary);
    ensemble.submit();
    await expectResults(fixture, results);
    await expectSummary(
      output.summary,
      results.map(({values}) => ({values}))
    );
    ensemble.destroy();
    expect(cleanupAttempts).toBe(2);
  } finally {
    ensemble.destroy();
    fixture.destroy();
  }
});

function createOneCellCase(device: Device, scenarioCount = 1) {
  const fixture = createScenarioFixture(device, 1, false, false);
  const props = {
    ...fixture.props,
    cellCount: 1,
    scenarioCount,
    parameterCount: 1,
    stateLayout: {height: {format: 'float32' as const, length: 1}},
    batches: fixture.props.batches.slice(0, scenarioCount),
    output: {...fixture.props.output, values: fixture.props.output.values.slice(0, scenarioCount)},
    addModelNodes: (({graph, parameters, output}) => [
      createWGSLKernelNode(graph, {
        id: 'copy-one-cell-parameter',
        operation: 'GPUScenarioEnsembleFixture',
        bindings: [
          {name: 'parameters', view: parameters, type: 'f32', access: 'read'},
          {name: 'values', view: output.values, type: 'f32', access: 'read_write'}
        ],
        invocationCount: 1,
        body: 'values[valuesOffset + index] = parameters[parametersOffset + index];'
      })
    ]) satisfies typeof fixture.props.addModelNodes
  };
  return {props, destroy: fixture.destroy};
}

it('runs a one-cell model before certifying its fold through graph.add', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {props, destroy} = createOneCellCase(device);
  const {output} = props;
  const ensemble = new GPUScenarioEnsemble({
    ...props,
    addModelNodes: context => [
      createWGSLKernelNode(context.graph, {
        id: 'literal-seven',
        operation: 'GPUScenarioEnsembleFixture',
        bindings: [
          {name: 'values', view: context.output.values, type: 'f32', access: 'read_write'}
        ],
        invocationCount: 1,
        body: 'values[valuesOffset + index] = 7.0;'
      })
    ]
  });
  try {
    output.values[0].write(Float32Array.of(0));
    prefillStatus(output.summary);
    const graph = new GPUCommandGraph(device);
    graph.add(ensemble);
    const compiled = graph.compile();
    try {
      submitGraph(device, compiled);
      expect(await readFloat32(output.values[0], 1)).toEqual([7]);
      expect(await readFloat32(output.summary.mean, 1)).toEqual([7]);
      expect(await readUint32(output.summary.status.iterationCount)).toEqual([1]);
      expect(await readUint32(output.summary.status.iterationLimitReached)).toEqual([0]);
      expect(await readUint32(output.summary.status.complete)).toEqual([1]);
    } finally {
      compiled.destroy();
    }
  } finally {
    ensemble.destroy();
    destroy();
  }
});

it('reuses graph handles across an external producer, a summary and its consumer', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {props, destroy} = createOneCellCase(device);
  const {output} = props;
  const consumerBuffer = createOutputBuffer(device, 1);
  const ensemble = new GPUScenarioEnsemble({
    ...props,
    addModelNodes: () => {
      throw new Error('summary-only path invoked the model');
    }
  });
  try {
    prefillStatus(output.summary);
    const graph = new GPUCommandGraph(device);
    const values = importGraphBuffer(graph, 'external-values', output.values[0], 'float32', 1);
    const mean = importGraphBuffer(graph, 'consumed-mean', output.summary.mean, 'float32', 1);
    const result = importGraphBuffer(graph, 'consumer-output', consumerBuffer, 'float32', 1);
    graph.add(
      createWGSLKernelNode(graph, {
        id: 'external-producer',
        operation: 'GPUScenarioEnsembleFixture',
        bindings: [{name: 'values', view: values, type: 'f32', access: 'read_write'}],
        invocationCount: 1,
        body: 'values[valuesOffset + index] = 8.0;'
      })
    );
    graph.add(ensemble.getSummaryCommandNodes(graph));
    graph.add(
      createWGSLKernelNode(graph, {
        id: 'external-consumer',
        operation: 'GPUScenarioEnsembleFixture',
        bindings: [
          {name: 'mean', view: mean, type: 'f32', access: 'read'},
          {name: 'result', view: result, type: 'f32', access: 'read_write'}
        ],
        invocationCount: 1,
        body: 'result[resultOffset + index] = 2.0 * mean[meanOffset + index];'
      })
    );
    const compiled = graph.compile();
    try {
      submitGraph(device, compiled);
      expect(await readFloat32(consumerBuffer)).toEqual([16]);
      expect(await readUint32(output.summary.status.complete)).toEqual([1]);
      expect(await readUint32(output.summary.status.iterationLimitReached)).toEqual([0]);
    } finally {
      compiled.destroy();
    }
  } finally {
    ensemble.destroy();
    consumerBuffer.destroy();
    destroy();
  }
});

it('rejects separate WebGPU wrappers for outputs and mutable state across one-cell batches', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {props, destroy} = createOneCellCase(device, 2);
  props.batches[0].parameters.write(Float32Array.of(1));
  props.batches[1].parameters.write(Float32Array.of(9));
  const firstOutput = props.output.values[0];
  const firstState = props.batches[0].state.height;
  const outputAlias = device.createBuffer({
    handle: firstOutput.handle,
    byteLength: firstOutput.byteLength,
    usage: firstOutput.usage
  });
  const stateAlias = device.createBuffer({
    handle: firstState.handle,
    byteLength: firstState.byteLength,
    usage: firstState.usage
  });
  try {
    expect(outputAlias).not.toBe(firstOutput);
    expect(outputAlias.handle).toBe(firstOutput.handle);
    expect(
      () =>
        new GPUScenarioEnsemble({
          ...props,
          output: {...props.output, values: [firstOutput, outputAlias]}
        })
    ).toThrow('scenario-ensemble output.values[1] must not alias output.values[0]');
    expect(
      () =>
        new GPUScenarioEnsemble({
          ...props,
          batches: [props.batches[0], {...props.batches[1], state: {height: stateAlias}}]
        })
    ).toThrow('scenario-ensemble batches[1].state.height must not alias batches[0].state.height');
    const ensemble = new GPUScenarioEnsemble(props);
    try {
      prefillStatus(props.output.summary);
      ensemble.submit();
      expect(await readFloat32(props.output.values[0], 1)).toEqual([1]);
      expect(await readFloat32(props.output.values[1], 1)).toEqual([9]);
      expect(await readFloat32(props.output.summary.mean, 1)).toEqual([5]);
      expect(await readUint32(props.output.summary.status.iterationLimitReached)).toEqual([0]);
    } finally {
      ensemble.destroy();
    }
  } finally {
    outputAlias.destroy();
    stateAlias.destroy();
    destroy();
  }
});

it('attempts the remaining model releases and keeps a failed release available for retry', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createScenarioFixture(device, 2, false, false);
  const attempts: string[] = [];
  const ensemble = new GPUScenarioEnsemble({
    ...fixture.props,
    maximumModelCommandNodes: 3,
    addModelNodes: context => [
      ...fixture.props.addModelNodes(context),
      {
        type: 'copy',
        id: 'cleanup-first',
        compile: () => ({
          encode: () => {},
          destroy: () => {
            attempts.push('first');
            if (attempts.length === 1) throw new Error('transient cleanup failure');
          }
        })
      } satisfies GPUCommandGraphCopyNode,
      {
        type: 'copy',
        id: 'cleanup-second',
        dependsOn: ['cleanup-first'],
        compile: () => ({
          encode: () => {},
          destroy: () => {
            attempts.push('second');
          }
        })
      } satisfies GPUCommandGraphCopyNode
    ]
  });
  try {
    ensemble.compile();
    expect(() => ensemble.destroy()).toThrow('scenario-ensemble resource cleanup failed');
    expect(attempts).toEqual(['first', 'second']);
    ensemble.destroy();
    expect(attempts).toEqual(['first', 'second', 'first']);
  } finally {
    try {
      ensemble.destroy();
    } finally {
      fixture.destroy();
    }
  }
});
