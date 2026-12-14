// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode
} from '@luma.gl/graph/api';
import {GPUReduction} from '@luma.gl/graph/gpu-primitives';
import {
  validateGPUStorageBindingByteLength,
  validateMaximumCount,
  validateRequirement
} from '../kernels/gpu-contributor-utils';
import {IS_FINITE_VALUE_WGSL} from '../kernels/wgsl-common';
import {
  createWGSLDispatchGate,
  createWGSLKernelNode,
  getWGSLKernelBinding,
  type WGSLKernelProps
} from '../kernels/wgsl-kernel-nodes';
import {
  getTimeStepDecide,
  getTimeStepInitializeControl,
  TIME_STEP_CELL_GATE_SLOT,
  TIME_STEP_CONTROL_WGSL,
  TIME_STEP_CONTROL_WORD_COUNT,
  TIME_STEP_DISPATCH_WORD_COUNT,
  TIME_STEP_INITIALIZE_FIELD_WGSL,
  TIME_STEP_NUMERICS_WGSL,
  TIME_STEP_PUBLISH_WGSL,
  TIME_STEP_RESTORE_WGSL,
  TIME_STEP_SAVE_WGSL,
  TIME_STEP_TRIAL_DECLARATIONS,
  TIME_STEP_TRIAL_WGSL
} from './adaptive-time-step-kernels';
import {
  ADAPTIVE_TIME_STEP_OPERATION,
  ADAPTIVE_TIME_STEP_STATUS_FIELDS
} from './adaptive-time-step-parameters';
import type {GPUAdaptiveTimeStepProps} from './gpu-adaptive-time-step';

// The published GPUReduction hierarchy consumes 256 rows per workgroup and has a scalar finalizer.
const REDUCTION_WORKGROUP_SIZE = 256;
const REDUCTION_GATE_START_SLOT = 1;
// The bounded dispatch planner requires a power of two greater than one.
const DECISION_WORKGROUP_SIZE = 2;

export function getTimeStepReductionShapes(cellCount: number): (readonly [number, number?])[] {
  const shapes: (readonly [number, number?])[] = [];
  do {
    shapes.push([cellCount, REDUCTION_WORKGROUP_SIZE]);
    cellCount = Math.ceil(cellCount / REDUCTION_WORKGROUP_SIZE);
  } while (cellCount > 1);
  // The indirect record describes one workgroup. GPUReduction owns its one-lane finalizer.
  shapes.push([1]);
  return shapes;
}

export function getAdaptiveTimeStepNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: GPUAdaptiveTimeStepProps & {maximumRetries: number},
  reductionShapes: ReturnType<typeof getTimeStepReductionShapes>
): GPUCommandNode<Parameters>[] {
  const {initialValues, parameters, output, maximumSteps, maximumIterations, maximumRetries} =
    props;
  const {status} = output;
  const cellCount = initialValues.length;
  const attemptRecordCount = Math.max(1, maximumIterations);
  const scratchByteLength =
    Math.max(
      cellCount,
      TIME_STEP_CONTROL_WORD_COUNT,
      TIME_STEP_DISPATCH_WORD_COUNT * (REDUCTION_GATE_START_SLOT + reductionShapes.length),
      TIME_STEP_DISPATCH_WORD_COUNT * attemptRecordCount
    ) * Uint32Array.BYTES_PER_ELEMENT;
  const {device} = graph;
  validateGPUStorageBindingByteLength(
    device,
    id,
    'timestep scratch',
    scratchByteLength,
    'reduce initialValues.length or maximumIterations'
  );
  validateMaximumCount(
    id,
    'timestep scratch byteLength',
    scratchByteLength,
    device.limits.maxBufferSize,
    'maxBufferSize'
  );
  validateRequirement(
    id,
    REDUCTION_WORKGROUP_SIZE <= device.limits.maxComputeWorkgroupSizeX &&
      REDUCTION_WORKGROUP_SIZE <= device.limits.maxComputeInvocationsPerWorkgroup,
    `device workgroup limits must support ${REDUCTION_WORKGROUP_SIZE} invocations for GPUReduction`
  );
  const reductionWorkgroupByteLength = 3 * REDUCTION_WORKGROUP_SIZE * Uint32Array.BYTES_PER_ELEMENT;
  validateRequirement(
    id,
    reductionWorkgroupByteLength <= device.limits.maxComputeWorkgroupStorageSize,
    `device maxComputeWorkgroupStorageSize must be at least ${reductionWorkgroupByteLength} bytes for GPUReduction`
  );
  validateRequirement(
    id,
    device.limits.maxStorageBuffersPerShaderStage >= 8,
    'device maxStorageBuffersPerShaderStage must be at least 8 for initialization and output.status'
  );

  const operation = ADAPTIVE_TIME_STEP_OPERATION;
  const dispatchGate = createWGSLDispatchGate(graph, {
    id: `${id}-dispatch`,
    operation,
    shapes: [[cellCount], ...reductionShapes]
  });
  const cellGate = dispatchGate.getGate(TIME_STEP_CELL_GATE_SLOT);
  // Each slot starts disabled. Only a dispatched trial can arm its decision, and only that
  // decision can arm its rollback. Separate buffers keep indirect arguments out of writable
  // storage bindings in the dispatches they control.
  const decisionGate = createWGSLDispatchGate(graph, {
    id: `${id}-decision-dispatch`,
    operation,
    shapes: Array.from({length: attemptRecordCount}, () => [1, DECISION_WORKGROUP_SIZE] as const)
  });
  const rollbackGate = createWGSLDispatchGate(graph, {
    id: `${id}-rollback-dispatch`,
    operation,
    shapes: Array.from({length: attemptRecordCount}, () => [cellCount] as const)
  });
  const control = createTransientView(
    graph,
    `${id}-control`,
    'uint32',
    TIME_STEP_CONTROL_WORD_COUNT
  );
  const codes = createTransientView(graph, `${id}-codes`, 'uint32', cellCount);
  const maximumCode = createTransientView(graph, `${id}-maximum-code`, 'uint32', 1);
  const nodes: GPUCommandNode<Parameters>[] = [];
  const binding = getWGSLKernelBinding;
  const decisionDispatch = binding('decisionDispatch', decisionGate.view, 'read_write');
  const rollbackDispatch = binding('rollbackDispatch', rollbackGate.view, 'read_write');
  // Treat field copies as raw words so rollback restores the exact pre-trial bit patterns.
  const values = {name: 'values', view: output.values, type: 'u32'} as const;
  const append = (name: string, kernel: Omit<WGSLKernelProps<Parameters>, 'id' | 'operation'>) => {
    nodes.push(createWGSLKernelNode(graph, {id: `${id}-${name}`, operation, ...kernel}));
  };
  const reduce = (name: string) =>
    new GPUReduction({
      id: `${id}-${name}`,
      input: codes,
      output: maximumCode,
      operation: 'max'
    }).getCommandNodes(graph);

  append('initialize-field', {
    invocationCount: cellCount,
    bindings: [
      {name: 'initialValues', view: initialValues, type: 'u32', access: 'read'},
      {...values, access: 'read_write'},
      binding('codes', codes, 'read_write')
    ],
    declarations: IS_FINITE_VALUE_WGSL,
    body: TIME_STEP_INITIALIZE_FIELD_WGSL
  });
  nodes.push(...reduce('validate-field'));
  append('initialize-control', {
    invocationCount: Math.max(maximumSteps, maximumIterations),
    bindings: [
      binding('settings', parameters),
      binding('maximumCode', maximumCode),
      binding('control', control, 'read_write'),
      binding('acceptedTimeSteps', output.acceptedTimeSteps, 'read_write'),
      binding('approximation', status.approximation, 'read_write'),
      dispatchGate.binding,
      decisionDispatch,
      rollbackDispatch
    ],
    declarations: `${TIME_STEP_NUMERICS_WGSL}
override MAXIMUM_STEPS: u32;
override MAXIMUM_ITERATIONS: u32;`,
    constants: {MAXIMUM_STEPS: maximumSteps, MAXIMUM_ITERATIONS: maximumIterations},
    body: getTimeStepInitializeControl(dispatchGate.armWGSL, dispatchGate.disarmWGSL)
  });

  if (maximumIterations > 0) {
    const snapshot = createTransientView(graph, `${id}-snapshot`, 'uint32', cellCount);
    for (let attempt = 0; attempt < maximumIterations; attempt++) {
      const prefix = `attempt-${attempt}`;
      append(`${prefix}-snapshot`, {
        invocationCount: cellCount,
        bindings: [{...values, access: 'read'}, binding('snapshot', snapshot, 'read_write')],
        body: TIME_STEP_SAVE_WGSL,
        ...cellGate
      });
      append(`${prefix}-trial`, {
        invocationCount: cellCount,
        bindings: [
          binding('settings', parameters),
          binding('control', control),
          binding('snapshot', snapshot),
          {...values, access: 'read_write'},
          binding('codes', codes, 'read_write'),
          decisionDispatch
        ],
        declarations: TIME_STEP_TRIAL_DECLARATIONS,
        constants: {ATTEMPT_INDEX: attempt},
        body: TIME_STEP_TRIAL_WGSL,
        ...cellGate
      });
      const reduction = reduce(`${prefix}-maximum-error`);
      validateRequirement(
        id,
        reduction.length === reductionShapes.length,
        'GPUReduction must match the documented 256-row hierarchy and finalizer'
      );
      for (const [index, node] of reduction.entries()) {
        validateRequirement(id, node.type === 'compute', 'GPUReduction must declare compute nodes');
        const gate = dispatchGate.getGate(REDUCTION_GATE_START_SLOT + index);
        nodes.push({
          ...node,
          condition: gate.condition,
          resources: [...(node.resources ?? []), ...gate.extraResources]
        });
      }
      append(`${prefix}-decide`, {
        invocationCount: 1,
        workgroupSize: DECISION_WORKGROUP_SIZE,
        bindings: [
          binding('settings', parameters),
          binding('maximumCode', maximumCode),
          binding('control', control, 'read_write'),
          binding('acceptedTimeSteps', output.acceptedTimeSteps, 'read_write'),
          dispatchGate.binding,
          rollbackDispatch
        ],
        declarations: `${TIME_STEP_NUMERICS_WGSL}
override ATTEMPT_INDEX: u32;
override MAXIMUM_STEPS: u32;
override MAXIMUM_ITERATIONS: u32;
override MAXIMUM_RETRIES: u32;`,
        constants: {
          ATTEMPT_INDEX: attempt,
          MAXIMUM_STEPS: maximumSteps,
          MAXIMUM_ITERATIONS: maximumIterations,
          MAXIMUM_RETRIES: maximumRetries
        },
        body: getTimeStepDecide(dispatchGate.disarmWGSL),
        ...decisionGate.getGate(attempt)
      });
      append(`${prefix}-rollback`, {
        invocationCount: cellCount,
        bindings: [binding('snapshot', snapshot), {...values, access: 'read_write'}],
        body: TIME_STEP_RESTORE_WGSL,
        ...rollbackGate.getGate(attempt)
      });
    }
  }

  append('publish-status', {
    invocationCount: 1,
    bindings: [
      binding('control', control),
      ...ADAPTIVE_TIME_STEP_STATUS_FIELDS.filter(field => field !== 'approximation').map(field =>
        binding(field, status[field], 'read_write')
      )
    ],
    declarations: `${TIME_STEP_CONTROL_WGSL}
override MAXIMUM_STEPS: u32;
override MAXIMUM_ITERATIONS: u32;`,
    constants: {MAXIMUM_STEPS: maximumSteps, MAXIMUM_ITERATIONS: maximumIterations},
    body: TIME_STEP_PUBLISH_WGSL
  });
  return nodes;
}
