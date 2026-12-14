// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUReduction} from '@luma.gl/graph/gpu-primitives';
import {
  validateCapacity,
  validateGPUStorageBindingByteLength,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  createWGSLDispatchGate,
  createWGSLKernelNode,
  getWGSLKernelBinding,
  type WGSLKernelProps
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  getRunoffGeometryWGSL,
  getRunoffGridWGSL
} from '../surface-runoff/terrain-surface-runoff-kernels';
import type {GPURasterTracerTransportProps} from './gpu-raster-tracer-transport';
import {
  getPeriodicTracerGridWGSL,
  getTracerFaceBody,
  getTracerInitializeBody,
  getTracerPlanBody,
  getTracerStabilityBody,
  getTracerStepWGSL,
  TRACER_CELL_INFO_WGSL,
  TRACER_CELL_WORD_COUNT,
  TRACER_CONTROL_WGSL,
  TRACER_CONTROL_WORD_COUNT,
  TRACER_DEPTH_INPUT_WGSL,
  TRACER_FACE_INFO_WGSL,
  TRACER_FACE_WORD_COUNT,
  TRACER_METRIC_COUNT,
  TRACER_NUMERICS_WGSL,
  TRACER_PUBLISH_CELLS_BODY,
  TRACER_PUBLISH_CELLS_WGSL,
  TRACER_SCALED_ARITHMETIC_WGSL,
  TRACER_STATE_WORD_COUNT,
  TRACER_WATER_FACES_WGSL
} from './raster-tracer-transport-kernels';
import {
  TRACER_MASS_BALANCE_FIELDS,
  TRACER_TRANSPORT_OPERATION
} from './raster-tracer-transport-parameters';

const WORD_BYTES = Float32Array.BYTES_PER_ELEMENT;

function preflightTracerScratch<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  cellCount: number,
  faceCount: number
): void {
  const {device} = graph;
  for (const [name, wordCount] of [
    ['cell geometry and initial masses', TRACER_CELL_WORD_COUNT * cellCount],
    ['face discharges and conductances', TRACER_FACE_WORD_COUNT * faceCount],
    ['tracer state', TRACER_STATE_WORD_COUNT * cellCount],
    ['mass ledger', TRACER_METRIC_COUNT * cellCount]
  ] as const) {
    validateGPUStorageBindingByteLength(
      device,
      id,
      name,
      WORD_BYTES * wordCount,
      'reduce grid dimensions'
    );
    validateCapacity(
      id,
      `${name} byteLength`,
      WORD_BYTES * wordCount,
      0,
      device.limits.maxBufferSize
    );
  }
  // GPUReduction declares a 256-lane tree. The ledger publication binds eight buffers.
  validateRequirement(
    id,
    device.limits.maxComputeWorkgroupSizeX >= 256 &&
      device.limits.maxComputeInvocationsPerWorkgroup >= 256,
    'grid reductions require at least 256 invocations per compute workgroup in x'
  );
  validateRequirement(
    id,
    device.limits.maxStorageBuffersPerShaderStage >= 8,
    'output.status publication requires at least eight storage bindings per compute stage'
  );
}

export function getTracerTransportNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: GPURasterTracerTransportProps
): GPUCommandNode<Parameters>[] {
  const {depth, grid, output, maximumIterations} = props;
  const {width, height} = grid;
  const {status} = output;
  const cellCount = width * height;
  const faceCount = (width + 1) * height + width * (height + 1);
  preflightTracerScratch(graph, id, cellCount, faceCount);

  const nodes: GPUCommandNode<Parameters>[] = [];
  const scratch = (name: string, length: number) =>
    createTransientView(graph, `${id}-${name}`, 'float32', length);
  const append = (name: string, kernel: Omit<WGSLKernelProps<Parameters>, 'id' | 'operation'>) => {
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-${name}`,
        operation: TRACER_TRANSPORT_OPERATION,
        ...kernel
      })
    );
  };
  const read = getWGSLKernelBinding;
  const write = (name: string, view: GraphDataView) =>
    getWGSLKernelBinding(name, view, 'read_write');
  const reduce = (
    name: string,
    input: GraphDataView<'float32'>,
    destination: GraphDataView<'float32'>,
    operation: 'sum' | 'min' | 'max'
  ) => {
    const reduction = new GPUReduction({
      id: `${id}-${name}`,
      input,
      output: destination,
      operation
    });
    nodes.push(...reduction.getCommandNodes(graph));
  };
  const field = (parent: GraphDataView<'float32'>, index: number, length: number) =>
    graph.createDataView(parent.buffer, {
      format: 'float32',
      byteOffset: parent.byteOffset + WORD_BYTES * index * length,
      length
    });

  const cells = scratch('cells', TRACER_CELL_WORD_COUNT * cellCount);
  const faceInfo = scratch('face-info', TRACER_FACE_WORD_COUNT * faceCount);
  const state = scratch('state', TRACER_STATE_WORD_COUNT * cellCount);
  const control = scratch('control', TRACER_CONTROL_WORD_COUNT);
  const terms = scratch('stable-durations', cellCount);
  const minimumDuration = scratch('minimum-duration', 1);
  const open = props.boundary === 'open';
  const periodic = props.boundary === 'periodic';
  const muscl = props.scheme === 'muscl';
  const continuity = props.carrier === 'continuity';
  const layout = periodic
    ? getPeriodicTracerGridWGSL(width, height)
    : getRunoffGridWGSL(width, height);
  const geometry = layout + getRunoffGeometryWGSL(props.cellSizeMode ?? 'uniform');
  const settings = read('settings', props.parameters);

  append('initialize', {
    invocationCount: cellCount,
    bindings: [
      settings,
      read('depthValues', depth.storage.values),
      ...(depth.validity ? [read('depthValidity', depth.validity)] : []),
      read('initialMass', props.mass),
      write('cells', cells),
      write('state', state)
    ],
    declarations: TRACER_NUMERICS_WGSL + TRACER_DEPTH_INPUT_WGSL + geometry,
    body: getTracerInitializeBody(depth)
  });
  append('prepare-faces', {
    invocationCount: faceCount,
    bindings: [
      settings,
      read('cells', cells),
      read('dischargeX', props.faceDischargeX),
      read('dischargeY', props.faceDischargeY),
      write('faceInfo', faceInfo)
    ],
    declarations:
      TRACER_NUMERICS_WGSL + TRACER_SCALED_ARITHMETIC_WGSL + geometry + TRACER_CELL_INFO_WGSL,
    body: getTracerFaceBody(open, continuity, periodic)
  });
  append('measure-safe-duration', {
    invocationCount: cellCount,
    bindings: [settings, read('cells', cells), read('faceInfo', faceInfo), write('terms', terms)],
    declarations:
      TRACER_NUMERICS_WGSL +
      TRACER_SCALED_ARITHMETIC_WGSL +
      layout +
      TRACER_CELL_INFO_WGSL +
      TRACER_FACE_INFO_WGSL +
      TRACER_WATER_FACES_WGSL,
    body: getTracerStabilityBody(muscl, continuity)
  });
  reduce('reduce-safe-duration', terms, minimumDuration, 'min');

  append('plan-substeps', {
    invocationCount: 1,
    bindings: [settings, read('minimumDuration', minimumDuration), write('control', control)],
    declarations: TRACER_NUMERICS_WGSL + TRACER_CONTROL_WGSL,
    body: getTracerPlanBody(maximumIterations, props.cellSizeMode === 'geographic')
  });

  if (maximumIterations > 0) {
    const trial = scratch('trial', TRACER_STATE_WORD_COUNT * cellCount);
    const template = createWGSLDispatchGate(graph, {
      id: `${id}-dispatch-template`,
      operation: TRACER_TRANSPORT_OPERATION,
      shapes: [[cellCount]]
    });
    const dispatch = createWGSLDispatchGate(graph, {
      id: `${id}-dispatch`,
      operation: TRACER_TRANSPORT_OPERATION,
      shapes: Array.from({length: maximumIterations}, () => [cellCount] as const)
    });
    append('dispatch-template', {
      invocationCount: 1,
      bindings: [template.binding],
      body: template.armWGSL
    });
    append('gate-substeps', {
      invocationCount: maximumIterations,
      bindings: [
        read('control', control),
        read('dispatchTemplate', template.view),
        dispatch.binding
      ],
      declarations: TRACER_CONTROL_WGSL,
      body: `
  let address = dispatchOffset + 3u * index;
  let armed = index < u32(control[controlOffset + ITERATION_COUNT]);
  dispatch[address] = select(0u, dispatchTemplate[dispatchTemplateOffset], armed);
  dispatch[address + 1u] = dispatchTemplate[dispatchTemplateOffset + 1u];
  dispatch[address + 2u] = dispatchTemplate[dispatchTemplateOffset + 2u];`
    });
    const stepBindings = [settings, read('cells', cells), read('control', control)];
    const facesBinding = read('faceInfo', faceInfo);
    const predictor = getTracerStepWGSL(muscl, open, continuity, false);
    const corrector = getTracerStepWGSL(muscl, open, continuity, true);
    for (let iteration = 0; iteration < maximumIterations; iteration++) {
      const gate = dispatch.getGate(iteration);
      append(`predict-${iteration}`, {
        invocationCount: cellCount,
        bindings: [...stepBindings, facesBinding, read('state', state), write('trial', trial)],
        declarations: layout + predictor.declarations,
        body: predictor.body,
        ...gate
      });
      append(`commit-${iteration}`, {
        invocationCount: cellCount,
        bindings: [
          ...stepBindings,
          ...(muscl ? [facesBinding] : []),
          read('trial', trial),
          write('state', state)
        ],
        declarations: layout + corrector.declarations,
        body: corrector.body,
        ...gate
      });
    }
  }

  const metrics = scratch('metrics', TRACER_METRIC_COUNT * cellCount);
  const summary = scratch('summary', TRACER_METRIC_COUNT);
  append('publish-cells', {
    invocationCount: cellCount,
    bindings: [
      settings,
      read('cells', cells),
      read('control', control),
      read('state', state),
      write('outputMass', output.mass),
      write('outputConcentration', output.concentration),
      write('outputValidity', output.validity),
      write('metrics', metrics)
    ],
    declarations: layout + TRACER_PUBLISH_CELLS_WGSL,
    body: TRACER_PUBLISH_CELLS_BODY
  });
  for (const [index, name] of [
    ...TRACER_MASS_BALANCE_FIELDS,
    'bound-violations',
    'invalid-metrics'
  ].entries()) {
    reduce(
      `reduce-${name}`,
      field(metrics, index, cellCount),
      field(summary, index, 1),
      name === 'invalid-metrics' ? 'max' : 'sum'
    );
  }

  append('publish-ledger', {
    invocationCount: 1,
    bindings: [
      read('summary', summary),
      ...TRACER_MASS_BALANCE_FIELDS.map(name => write(name, status.massBalance[name])),
      write('boundViolationCount', status.boundViolationCount)
    ],
    body: `
  ${TRACER_MASS_BALANCE_FIELDS.map(
    (name, index) => `${name}[${name}Offset] = summary[summaryOffset + ${index}u];`
  ).join('\n  ')}
  boundViolationCount[boundViolationCountOffset] = u32(summary[summaryOffset + 6u]);`
  });
  append('publish-status', {
    invocationCount: 1,
    bindings: [
      read('control', control),
      read('summary', summary),
      write('validity', status.validity),
      write('complete', status.complete),
      write('approximation', status.approximation),
      write('iterationCount', status.iterationCount),
      write('converged', status.converged),
      write('iterationLimitReached', status.iterationLimitReached)
    ],
    declarations: TRACER_CONTROL_WGSL + TRACER_NUMERICS_WGSL,
    body: `
  let numericallyUsable = control[controlOffset + VALID_PLAN] != 0.0 &&
    summary[summaryOffset + 7u] == 0.0 &&
    ${TRACER_MASS_BALANCE_FIELDS.map(
      (_, index) => `isFiniteValue(summary[summaryOffset + ${index}u])`
    ).join(' && ')};
  let limited = control[controlOffset + LIMIT_REACHED] != 0.0;
  let finished = numericallyUsable && !limited;
  validity[validityOffset] = select(0u, 1u, numericallyUsable);
  complete[completeOffset] = select(0u, 1u, finished && summary[summaryOffset + 6u] == 0.0);
  approximation[approximationOffset] = 1u;
  iterationCount[iterationCountOffset] = u32(control[controlOffset + ITERATION_COUNT]);
  converged[convergedOffset] = select(0u, 1u, finished);
  iterationLimitReached[iterationLimitReachedOffset] = select(0u, 1u, limited);`
  });
  append('publish-time', {
    invocationCount: 1,
    bindings: [read('control', control), write('simulatedTime', status.simulatedTime)],
    declarations: TRACER_CONTROL_WGSL,
    body: 'simulatedTime[simulatedTimeOffset] = control[controlOffset + SIMULATED_TIME];'
  });
  return nodes;
}
