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
import {validateMaximumCount} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding,
  preflightWGSLKernelNode
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {validateTerrainBindings} from '../terrain-processing/terrain-binding-preflight';
import {
  FORCING_SCHEDULE_BRACKET_WGSL,
  FORCING_SCHEDULE_CLOCK_WGSL,
  FORCING_SCHEDULE_STATUS_BODY,
  getForcingSampleDeclarations,
  getResolveForcingBracketBody,
  getSampleForcingBody,
  getSelectForcingKnotBody
} from './forcing-schedule-kernels';
import type {GPUForcingScheduleProps} from './gpu-forcing-schedule';

const OPERATION = 'GPUForcingSchedule';
const REDUCTION_WORKGROUP_SIZE = 256;
const BRACKET_WORD_COUNT = 4;

/** The published reduction has at least one 256-way level, followed by a finalizer. */
function getReductionNodeCount(length: number): number {
  let count = 1;
  do {
    length = Math.ceil(length / REDUCTION_WORKGROUP_SIZE);
    count++;
  } while (length > 1);
  return count;
}

export function getForcingScheduleNodeCount(knotCount: number, cellCount: number): number {
  return 4 + getReductionNodeCount(knotCount) + getReductionNodeCount(cellCount);
}

export function getForcingScheduleCommandNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: GPUForcingScheduleProps,
  cellCount: number,
  views: Readonly<Record<string, GraphDataView | undefined>>
): GPUCommandNode<Parameters>[] {
  const {layout, interpolation, timestamps, values, validity, parameters, output} = props;
  const knotCount = timestamps.length;
  const linear = interpolation === 'linear';
  const gridded = layout === 'gridded';
  validateMaximumCount(
    id,
    'forcing storage bindings per shader stage',
    validity ? 6 : 5,
    graph.device.limits.maxStorageBuffersPerShaderStage
  );
  validateTerrainBindings(graph, id, views, {
    'knot choices': Uint32Array.BYTES_PER_ELEMENT * knotCount,
    bracket: Uint32Array.BYTES_PER_ELEMENT * BRACKET_WORD_COUNT,
    'invalid cells': Uint32Array.BYTES_PER_ELEMENT * cellCount
  });
  for (const invocationCount of [knotCount, cellCount]) {
    preflightWGSLKernelNode(graph, {id, operation: OPERATION, bindings: [], invocationCount});
    preflightWGSLKernelNode(graph, {
      id,
      operation: OPERATION,
      bindings: [],
      invocationCount,
      workgroupSize: REDUCTION_WORKGROUP_SIZE
    });
  }

  const scratch = (name: string, length: number) =>
    createTransientView(graph, `${id}-internal-${name}`, 'uint32', length);
  const knotChoices = scratch('knot-choices', knotCount);
  const axisChoice = scratch('axis-choice', 1);
  const bracket = scratch('bracket', BRACKET_WORD_COUNT);
  const invalidCells = scratch('invalid-cells', cellCount);
  const invalidTotal = scratch('invalid-total', 1);
  const read = getWGSLKernelBinding;
  const write = (name: string, view: GraphDataView) =>
    getWGSLKernelBinding(name, view, 'read_write');
  const timestampRows = read('timestamps', timestamps);
  const settings = read('settings', parameters);
  const selectKnot = createWGSLKernelNode(graph, {
    id: `${id}-select-knot`,
    operation: OPERATION,
    invocationCount: knotCount,
    bindings: [timestampRows, settings, write('knotChoices', knotChoices)],
    declarations: FORCING_SCHEDULE_CLOCK_WGSL,
    body: getSelectForcingKnotBody(linear)
  });
  const reduceChoices = new GPUReduction({
    id: `${id}-internal-reduce-choices`,
    input: knotChoices,
    output: axisChoice,
    operation: 'max'
  }).getCommandNodes(graph);
  const resolveBracket = createWGSLKernelNode(graph, {
    id: `${id}-resolve-bracket`,
    operation: OPERATION,
    invocationCount: 1,
    bindings: [
      timestampRows,
      settings,
      read('axisChoice', axisChoice),
      write('bracket', bracket),
      write('elapsedTime', output.elapsedTime)
    ],
    declarations: FORCING_SCHEDULE_BRACKET_WGSL,
    constants: {KNOT_COUNT: knotCount},
    body: getResolveForcingBracketBody(linear)
  });
  const sampleCells = createWGSLKernelNode(graph, {
    id: `${id}-sample-cells`,
    operation: OPERATION,
    invocationCount: cellCount,
    bindings: [
      read('bracket', bracket),
      read('sourceValues', values),
      ...(validity ? [read('sourceValidity', validity)] : []),
      write('sampledValues', output.values),
      write('validity', output.validity),
      write('invalidCells', invalidCells)
    ],
    declarations: getForcingSampleDeclarations(Boolean(validity)),
    constants: {KNOT_STRIDE: gridded ? cellCount : 1},
    body: getSampleForcingBody(gridded, linear)
  });
  const reduceInvalid = new GPUReduction({
    id: `${id}-internal-reduce-invalid`,
    input: invalidCells,
    output: invalidTotal,
    operation: 'sum'
  }).getCommandNodes(graph);
  const publishStatus = createWGSLKernelNode(graph, {
    id: `${id}-publish-status`,
    operation: OPERATION,
    invocationCount: 1,
    bindings: [
      read('invalidTotal', invalidTotal),
      write('invalidCount', output.status.invalidCount),
      write('complete', output.status.complete)
    ],
    body: FORCING_SCHEDULE_STATUS_BODY
  });
  return [
    selectKnot,
    ...reduceChoices,
    resolveBracket,
    sampleCells,
    ...reduceInvalid,
    publishStatus
  ];
}
