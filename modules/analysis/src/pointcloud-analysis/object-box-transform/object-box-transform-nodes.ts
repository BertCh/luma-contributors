// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUReduction, GPUScan} from '@luma.gl/graph/gpu-primitives';
import {
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {allocateScratchResource} from '../../analysis-core/kernels/allocate-scratch-resource';
import {createContributorTransientView} from '../../analysis-core/kernels/contributor-transient-view';
import {createSpatialStatisticsParameterNodes} from '../../analysis-core/kernels/spatial-statistics-parameter-nodes';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding,
  type WGSLKernelProps
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {GPU_OBJECT_BOX_RECORD_LAYOUT as BOX} from '../object-boxes-3d/object-box-record';
import type {GPUObjectBoxTransformMergeStatus} from './gpu-object-box-transform';
import {
  getObjectBoxTransformBody,
  OBJECT_BOX_TRANSFORM_DECLARATIONS,
  OBJECT_BOX_TRANSFORM_LEADER_BODY,
  OBJECT_BOX_TRANSFORM_LEADER_DECLARATIONS,
  OBJECT_BOX_TRANSFORM_MERGE_BODY,
  OBJECT_BOX_TRANSFORM_MERGE_DECLARATIONS
} from './object-box-transform-kernels';

type ObjectBoxTransformNodeProps = {
  boxes: GraphDataView<'uint32'>;
  sourceToTarget: GraphDataView<'float32'>;
  poseIndices?: GraphDataView<'uint32'>;
  outputBoxes: GraphDataView<'uint32'>;
  mergeOutput?: {
    capacity: number;
    sourceRows: GraphDataView<'uint32'>;
    status: GPUObjectBoxTransformMergeStatus;
  };
  objectCount: number;
  poseCount: number;
  frameParameters: GraphDataView<'float32'> | Float32Array;
};

/** Declares one transform dispatch and, optionally, stable compact fusion. @internal */
export function getObjectBoxTransformNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: ObjectBoxTransformNodeProps
): GPUCommandNode<Parameters>[] {
  const {boxes, sourceToTarget, poseIndices, objectCount, poseCount, outputBoxes, mergeOutput} =
    props;
  const internalId = `${id}-internal`;
  const nodes: GPUCommandNode<Parameters>[] = [];
  const read = getWGSLKernelBinding;
  const write = (name: string, view: GraphDataView) => read(name, view, 'read_write');
  const allocateWords = (name: string, length: number) =>
    createContributorTransientView(graph, `${internalId}-${name}`, 'uint32', length);
  const addKernel = (
    variant: string,
    kernel: Omit<WGSLKernelProps<Parameters>, 'id' | 'operation'>
  ) => {
    nodes.push(
      createWGSLKernelNode(graph, {...kernel, id: `${id}-${variant}`, operation: id, variant})
    );
  };

  const settings = allocateScratchResource(`${internalId}-parameters`, resourceId =>
    createSpatialStatisticsParameterNodes(graph, resourceId, props.frameParameters)
  );
  nodes.push(...settings.nodes);
  const transformed = mergeOutput
    ? allocateWords('transformed', objectCount * BOX.strideWords)
    : outputBoxes;
  addKernel('transform', {
    invocationCount: objectCount,
    bindings: [
      read('boxes', boxes),
      read('sourceToTarget', sourceToTarget),
      read('parameters', settings.parameters),
      ...(poseIndices ? [read('poseIndices', poseIndices)] : []),
      write('resultBoxes', transformed)
    ],
    declarations: OBJECT_BOX_TRANSFORM_DECLARATIONS,
    constants: {POSE_COUNT: poseCount},
    body: getObjectBoxTransformBody(poseIndices !== undefined)
  });
  if (!mergeOutput) return nodes;

  const {capacity, sourceRows, status} = mergeOutput;
  const leaders = allocateWords('leaders', objectCount);
  const keepRows = allocateWords('keep-rows', objectCount);
  const offsets = allocateWords('offsets', objectCount);
  const approximationRows = allocateWords('approximation-rows', objectCount);
  const approximation = allocateWords('approximation', 1);
  addKernel('select-leaders', {
    invocationCount: objectCount,
    bindings: [read('boxes', transformed), write('leaders', leaders), write('keepRows', keepRows)],
    declarations: OBJECT_BOX_TRANSFORM_LEADER_DECLARATIONS,
    body: OBJECT_BOX_TRANSFORM_LEADER_BODY
  });
  nodes.push(
    ...new GPUScan({
      id: `${offsets.buffer.id}-scan`,
      input: keepRows,
      output: offsets,
      mode: 'exclusive'
    }).getCommandNodes(graph)
  );
  addKernel('merge', {
    invocationCount: objectCount,
    bindings: [
      read('boxes', transformed),
      read('leaders', leaders),
      read('offsets', offsets),
      write('resultBoxes', outputBoxes),
      write('sourceRows', sourceRows),
      write('approximationRows', approximationRows)
    ],
    declarations: OBJECT_BOX_TRANSFORM_MERGE_DECLARATIONS,
    constants: {OBJECT_COUNT: objectCount, OUTPUT_CAPACITY: capacity},
    body: OBJECT_BOX_TRANSFORM_MERGE_BODY
  });
  nodes.push(
    ...new GPUReduction({
      id: `${approximation.buffer.id}-reduce`,
      input: approximationRows,
      output: approximation,
      operation: 'max'
    }).getCommandNodes(graph)
  );
  addKernel('publish-status', {
    invocationCount: 1,
    bindings: [
      read('keepRows', keepRows),
      read('offsets', offsets),
      read('approximation', approximation),
      write('countOut', status.count),
      write('requiredCountOut', status.requiredCount),
      write('overflowOut', status.overflow),
      write('approximationOut', status.approximation)
    ],
    declarations: 'override OBJECT_COUNT: u32;\noverride OUTPUT_CAPACITY: u32;',
    constants: {OBJECT_COUNT: objectCount, OUTPUT_CAPACITY: capacity},
    body: /* wgsl */ `
let finalRow = OBJECT_COUNT - 1u;
let requiredCount = offsets[offsetsOffset + finalRow] + keepRows[keepRowsOffset + finalRow];
countOut[countOutOffset] = min(requiredCount, OUTPUT_CAPACITY);
requiredCountOut[requiredCountOutOffset] = requiredCount;
overflowOut[overflowOutOffset] = u32(requiredCount > OUTPUT_CAPACITY);
approximationOut[approximationOutOffset] = approximation[approximationOffset];
`
  });
  return nodes;
}
