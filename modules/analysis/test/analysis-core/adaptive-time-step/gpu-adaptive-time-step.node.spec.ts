// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {
  getGPUAdaptiveTimeStepParameterValues,
  GPU_ADAPTIVE_TIME_STEP_MAXIMUM_CELL_COUNT,
  GPU_ADAPTIVE_TIME_STEP_PARAMETER_LENGTH,
  GPUAdaptiveTimeStep,
  type GPUAdaptiveTimeStepProps,
  type GPUAdaptiveTimeStepSettings
} from '../../../src/analysis-core/adaptive-time-step/index';
import {
  getParsedKernelSources,
  getStorageBindingCount
} from '../../utils/gpu-contributor-test-utils';
import {
  createKernelAuditContext,
  getAuditResourceCounts
} from '../kernel-audit/kernel-audit-context';
import {computeAdaptiveTimeSteps, replayAcceptedTimeSteps} from './adaptive-time-step-oracle';

const SETTINGS = {cellCrossingRate: 1, maximumTimeStep: 1, errorTolerance: 0.125};

function createProps(
  context: ReturnType<typeof createKernelAuditContext>,
  cellCount = 4
): GPUAdaptiveTimeStepProps {
  const word = () => context.view('uint32', 1);
  return {
    id: 'timestep-fixture',
    initialValues: context.view('float32', cellCount),
    parameters: context.view('float32', GPU_ADAPTIVE_TIME_STEP_PARAMETER_LENGTH),
    maximumSteps: 2,
    maximumIterations: 5,
    maximumRetries: 1,
    output: {
      values: context.view('float32', cellCount),
      acceptedTimeSteps: context.view('float32', 2),
      status: {
        stepCount: word(),
        rejectionCount: word(),
        iterationCount: word(),
        converged: word(),
        iterationLimitReached: word(),
        retryLimitReached: word(),
        validity: word(),
        approximation: word()
      }
    }
  };
}

it('packs controls in float32 and refuses unrepresentable controls by name', () => {
  expect([...getGPUAdaptiveTimeStepParameterValues(SETTINGS)]).toEqual([1, 1, 1, 0.125]);
  expect([
    ...getGPUAdaptiveTimeStepParameterValues({
      ...SETTINGS,
      cellCrossingRate: -2,
      courantFactor: 0.5
    })
  ]).toEqual([-2, 1, 0.5, 0.125]);
  const cases: readonly [Partial<GPUAdaptiveTimeStepSettings>, RegExp][] = [
    [{cellCrossingRate: 2 ** 128}, /^GPUAdaptiveTimeStep cellCrossingRate must be a finite number/],
    [
      {cellCrossingRate: 2 ** -140},
      /^GPUAdaptiveTimeStep cellCrossingRate must be zero or have normal float32 magnitude/
    ],
    [{maximumTimeStep: 0}, /^GPUAdaptiveTimeStep maximumTimeStep must be a finite number in \[/],
    [
      {courantFactor: 1.25},
      /^GPUAdaptiveTimeStep courantFactor must be a finite number in \[.*, 1\]/
    ],
    [{errorTolerance: -1}, /^GPUAdaptiveTimeStep errorTolerance must be a finite number in \[0,/]
  ];
  for (const [patch, message] of cases) {
    expect(() => getGPUAdaptiveTimeStepParameterValues({...SETTINGS, ...patch})).toThrow(message);
  }
});

it('refuses invalid schedules, view layouts and aliasing during construction', () => {
  const context = createKernelAuditContext('timestep-validation');
  try {
    const props = createProps(context);
    const {output} = props;
    const short = context.view('float32', 1);
    const wrongFormat = context.view('uint32', 4) as unknown as GraphDataView<'float32'>;
    const strided = context.graph.createDataView(context.buffer(32), {
      format: 'float32',
      length: 4,
      byteStride: 8
    });
    const empty = context.graph.createDataView(context.buffer(4), {format: 'float32', length: 0});
    const cases: readonly [Partial<GPUAdaptiveTimeStepProps>, RegExp][] = [
      [{maximumSteps: 0}, /^timestep-fixture maximumSteps must be an integer in \[1, 256\]/],
      [
        {maximumIterations: 257},
        /^timestep-fixture maximumIterations must be an integer in \[0, 256\]/
      ],
      [{maximumRetries: 9}, /^timestep-fixture maximumRetries must be an integer in \[0, 8\]/],
      [
        {initialValues: empty},
        /^timestep-fixture initialValues\.length must be an integer in \[1, 1048576\]/
      ],
      [
        {initialValues: context.view('float32', GPU_ADAPTIVE_TIME_STEP_MAXIMUM_CELL_COUNT + 1)},
        /^timestep-fixture initialValues\.length must be an integer in \[1, 1048576\]/
      ],
      [{initialValues: wrongFormat}, /^timestep-fixture initialValues must be packed.*float32/],
      [{initialValues: strided}, /^timestep-fixture initialValues must be packed.*float32/],
      [{parameters: short}, /^timestep-fixture parameters must have 4 rows/],
      [{parameters: wrongFormat}, /^timestep-fixture parameters must be packed.*float32/],
      [
        {parameters: props.initialValues},
        /^timestep-fixture parameters must use a distinct physical buffer \(conflicts with initialValues\)/
      ],
      [
        {output: undefined as never},
        /^timestep-fixture output must supply values, acceptedTimeSteps and status/
      ],
      [
        {output: {...output, status: undefined as never}},
        /^timestep-fixture output\.status must supply the timestep status views/
      ],
      [{output: {...output, values: short}}, /^timestep-fixture output.values must have 4 rows/],
      [
        {output: {...output, acceptedTimeSteps: short}},
        /^timestep-fixture output\.acceptedTimeSteps must have 2 rows/
      ],
      [
        {output: {...output, values: props.initialValues}},
        /^timestep-fixture output\.values must use a distinct physical buffer \(conflicts with initialValues\)/
      ],
      [
        {output: {...output, status: {...output.status, stepCount: context.view('uint32', 2)}}},
        /^timestep-fixture output\.status\.stepCount must have 1 rows/
      ],
      [
        {
          output: {
            ...output,
            status: {...output.status, stepCount: short as unknown as GraphDataView<'uint32'>}
          }
        },
        /^timestep-fixture output\.status\.stepCount must be packed.*uint32/
      ],
      [
        {output: {...output, status: {...output.status, rejectionCount: output.status.stepCount}}},
        /^timestep-fixture output\.status\.rejectionCount must use a distinct physical buffer \(conflicts with output\.status\.stepCount\)/
      ]
    ];
    for (const [patch, message] of cases) {
      expect(() => new GPUAdaptiveTimeStep({...props, ...patch})).toThrow(message);
    }
    const unsupported = {...output.status, overflow: context.view('uint32', 1)};
    expect(
      () => new GPUAdaptiveTimeStep({...props, output: {...output, status: unsupported}})
    ).toThrow(/^timestep-fixture output\.status\.overflow has no writer; supported fields:/);
  } finally {
    context.device.destroy();
  }
});

it('requires separate timestep allocations even for disjoint slices of two wrappers', () => {
  const context = createKernelAuditContext('timestep-wrappers');
  const {device, graph} = context;
  try {
    const props = createProps(context);
    const descriptor = {byteLength: 32, usage: Buffer.STORAGE};
    const initial = device.createBuffer(descriptor);
    const destination = device.createBuffer(descriptor);
    const nativeHandle = {};
    Object.defineProperty(initial, 'handle', {value: nativeHandle});
    Object.defineProperty(destination, 'handle', {value: nativeHandle});
    const initialValues = graph.createDataView(
      graph.importBuffer({id: 'initial', ...descriptor}, initial),
      {
        format: 'float32',
        length: 4
      }
    );
    const values = graph.createDataView(
      graph.importBuffer({id: 'destination', ...descriptor}, destination),
      {
        format: 'float32',
        length: 4,
        byteOffset: 16
      }
    );
    expect(
      () => new GPUAdaptiveTimeStep({...props, initialValues, output: {...props.output, values}})
    ).toThrow('output.values must use a distinct physical buffer (conflicts with initialValues)');
  } finally {
    device.destroy();
  }
});

it('preflights device workgroup, scratch and caller buffer requirements before declaring nodes', () => {
  const context = createKernelAuditContext('timestep-device-limits');
  try {
    const props = createProps(context);
    const contributor = new GPUAdaptiveTimeStep(props);
    const limits = context.device.limits;
    const cases = [
      [
        {maxStorageBufferBindingSize: 32},
        /^timestep-fixture timestep scratch needs 60 bytes in one binding \(limit 32\)/
      ],
      [{maxBufferSize: 32}, /^timestep-fixture timestep scratch byteLength .*32/],
      [
        {maxComputeWorkgroupSizeX: 128},
        /^timestep-fixture device workgroup limits must support 256 invocations/
      ],
      [
        {maxComputeWorkgroupStorageSize: 1024},
        /^timestep-fixture device maxComputeWorkgroupStorageSize must be at least 3072 bytes/
      ],
      [
        {maxStorageBuffersPerShaderStage: 7},
        /^timestep-fixture device maxStorageBuffersPerShaderStage must be at least 8/
      ]
    ] as const;
    const before = getAuditResourceCounts(context);
    for (const [patch, message] of cases) {
      Object.defineProperty(context.device, 'limits', {
        value: {...limits, ...patch},
        configurable: true
      });
      expect(() => contributor.getCommandNodes(context.graph)).toThrow(message);
      expect(getAuditResourceCounts(context)).toEqual(before);
    }
    Object.defineProperty(context.device, 'limits', {value: limits, configurable: true});
    const parameters = context.graph.createDataView(
      context.graph.importBuffer({id: 'no-storage', byteLength: 16, usage: Buffer.COPY_SRC}),
      {format: 'float32', length: GPU_ADAPTIVE_TIME_STEP_PARAMETER_LENGTH}
    );
    expect(() =>
      new GPUAdaptiveTimeStep({...props, parameters}).getCommandNodes(context.graph)
    ).toThrow(/^timestep-fixture parameters chunk 0 buffer usage must include Buffer\.STORAGE/);
  } finally {
    context.device.destroy();
  }
});

it('declares a bounded and GPU-gated two-level reduction and captures construction fields', () => {
  const context = createKernelAuditContext('timestep-graph');
  try {
    const props = createProps(context, 257);
    const acceptedTimeSteps = props.output.acceptedTimeSteps;
    const contributor = new GPUAdaptiveTimeStep(props);
    props.maximumIterations = 0;
    props.maximumSteps = 3;
    props.output.acceptedTimeSteps = context.view('float32', 3);
    const nodes = contributor.getCommandNodes(context.graph);
    expect(contributor.estimatedCommandNodeCount).toBe(41);
    expect(nodes).toHaveLength(contributor.estimatedCommandNodeCount);
    const sources = getParsedKernelSources(nodes);
    for (const {id, source} of sources.configurations) {
      expect(getStorageBindingCount(source), id).toBeLessThanOrEqual(8);
    }
    expect(sources.constantsById.get('timestep-fixture-attempt-0-decide')).toMatchObject({
      ATTEMPT_INDEX: 0,
      INVOCATION_COUNT: 1,
      MAXIMUM_ITERATIONS: 5,
      MAXIMUM_STEPS: 2,
      MAXIMUM_RETRIES: 1
    });
    const firstAttempt = nodes.filter(node => node.id.startsWith('timestep-fixture-attempt-0-'));
    expect(firstAttempt.map(node => node.id.replace('timestep-fixture-attempt-0-', ''))).toEqual([
      'snapshot',
      'trial',
      'maximum-error-level-0',
      'maximum-error-level-1',
      'maximum-error-finalize',
      'decide',
      'rollback'
    ]);
    for (const node of firstAttempt) {
      expect(node.condition).toMatchObject({source: 'gpu', mode: 'indirect'});
    }
    const finalizer = firstAttempt[4];
    const decision = firstAttempt[5];
    const rollback = firstAttempt[6];
    expect(finalizer.condition).toMatchObject({
      byteOffset: 36,
      buffer: {id: 'timestep-fixture-dispatch'}
    });
    expect(
      decision.resources?.some(
        resource => 'buffer' in resource && resource.buffer === acceptedTimeSteps
      )
    ).toBe(true);
    expect(decision.condition).toMatchObject({
      byteOffset: 0,
      buffer: {id: 'timestep-fixture-decision-dispatch'}
    });
    expect(rollback.condition).toMatchObject({
      byteOffset: 0,
      buffer: {id: 'timestep-fixture-rollback-dispatch'}
    });
    expect(nodes.find(node => node.id.endsWith('attempt-1-decide'))?.condition).toMatchObject({
      byteOffset: 12,
      buffer: {id: 'timestep-fixture-decision-dispatch'}
    });
    expect(nodes.find(node => node.id.endsWith('attempt-1-rollback'))?.condition).toMatchObject({
      byteOffset: 12,
      buffer: {id: 'timestep-fixture-rollback-dispatch'}
    });
    const initialization = sources.get('timestep-fixture-initialize-control');
    // The last record in the shared gate launches exactly one reduction finalizer workgroup.
    expect(initialization).toContain(`dispatch[dispatchOffset + 9u] = 1u;
  dispatch[dispatchOffset + 10u] = 1u;
  dispatch[dispatchOffset + 11u] = 1u;`);
    expect(initialization).toContain(
      'decisionDispatch[decisionDispatchOffset + dispatchWord] = 0u'
    );
    expect(initialization).toContain(
      'rollbackDispatch[rollbackDispatchOffset + dispatchWord] = 0u'
    );
    const trialSource = sources.get('timestep-fixture-attempt-0-trial');
    expect(trialSource).toContain(
      'decisionDispatch[decisionDispatchOffset + ATTEMPT_INDEX * DISPATCH_WORD_COUNT] = 1u'
    );
    const decisionSource = sources.get('timestep-fixture-attempt-0-decide');
    expect(decisionSource).toContain('@workgroup_size(2)');
    expect(decisionSource).not.toContain('var<storage, read_write> decisionDispatch');
    expect(decisionSource).toContain('rollbackDispatch[rollbackWord] = dispatch[cellWord]');
    expect(sources.get('timestep-fixture-attempt-0-trial')).toContain('bitcast<f32>(snapshot[');
    expect(sources.get('timestep-fixture-attempt-0-rollback')).toContain(
      'values[valuesOffset + index] = snapshot[snapshotOffset + index]'
    );
  } finally {
    context.device.destroy();
  }
});

it('recovers from two rejected trials and matches the circular convolution of accepted steps', () => {
  const values = [1, 0, 0, 0];
  const result = computeAdaptiveTimeSteps({
    ...SETTINGS,
    values,
    maximumSteps: 2,
    maximumIterations: 6,
    maximumRetries: 1
  });
  // C=1 has max error 1/2 and then 3/16. The C=1/2 retries pass the 1/8 threshold.
  // The half-step pair has weights [9,6,1]/16. Squaring and wrapping gives [82,108,54,12]/256.
  const expected = [82, 108, 54, 12].map(coefficient => coefficient / 256);
  expect(result.values).toEqual(expected);
  expect(result.acceptedTimeSteps).toEqual([0.5, 0.5]);
  expect(result.status).toEqual({
    stepCount: 2,
    rejectionCount: 2,
    iterationCount: 4,
    converged: 1,
    iterationLimitReached: 0,
    retryLimitReached: 0,
    validity: 1,
    approximation: 1
  });
  expect(replayAcceptedTimeSteps(values, 1, result.acceptedTimeSteps)).toEqual(expected);
});

it('distinguishes a rejected final slot, a retry-limit exit and a zero attempt budget', () => {
  const values = [1, 0, 0, 0];
  const input = {...SETTINGS, values, maximumSteps: 2, maximumIterations: 3, maximumRetries: 1};
  const budgetExit = computeAdaptiveTimeSteps(input);
  expect(budgetExit.values).toEqual([9 / 16, 6 / 16, 1 / 16, 0]);
  expect(budgetExit.acceptedTimeSteps).toEqual([0.5, 0]);
  expect(budgetExit.status).toMatchObject({
    stepCount: 1,
    rejectionCount: 2,
    iterationCount: 3,
    converged: 0,
    iterationLimitReached: 1,
    retryLimitReached: 0,
    validity: 1
  });
  const retryExit = computeAdaptiveTimeSteps({...input, maximumRetries: 0});
  expect(retryExit.values).toEqual(values);
  expect(retryExit.status).toMatchObject({
    stepCount: 0,
    rejectionCount: 1,
    iterationCount: 1,
    converged: 0,
    iterationLimitReached: 0,
    retryLimitReached: 1,
    validity: 1
  });
  const simultaneousExit = computeAdaptiveTimeSteps({
    ...input,
    errorTolerance: 0,
    maximumSteps: 1,
    maximumIterations: 1,
    maximumRetries: 0
  });
  expect(simultaneousExit.values).toEqual(values);
  expect(simultaneousExit.status).toMatchObject({
    stepCount: 0,
    rejectionCount: 1,
    iterationCount: 1,
    converged: 0,
    iterationLimitReached: 1,
    retryLimitReached: 1
  });
  const zeroBudget = computeAdaptiveTimeSteps({...input, maximumIterations: 0});
  expect(zeroBudget.values).toEqual(values);
  expect(zeroBudget.acceptedTimeSteps).toEqual([0, 0]);
  expect(zeroBudget.status).toMatchObject({
    iterationCount: 0,
    iterationLimitReached: 1,
    validity: 1
  });
});
