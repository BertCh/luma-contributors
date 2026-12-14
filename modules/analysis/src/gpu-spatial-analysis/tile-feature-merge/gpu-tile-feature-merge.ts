// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core/api';
import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer
} from '@luma.gl/graph/api';
import {allocateScratchResource} from '../../analysis-core/kernels/allocate-scratch-resource';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  importGraphBuffer,
  validateCapacity,
  validateCommandNodeBudget,
  validateGPUStorageBindingByteLength,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  GPUPolygonOverlay,
  planGPUPolygonOverlay,
  type GPUPolygonOverlayCapacity,
  type GPUPolygonOverlayOutput
} from '../polygon-overlay/index';
import {validateOverlayFeatureSourceOutput} from '../polygon-overlay/overlay-feature-sources';
import {getPointerJumpRoundCount} from '../polygon-overlay/overlay-face-labelling-wgsl';
import {validatePolygons} from '../polygon-overlay/overlay-input-validation';
import {
  getOverlayOutputViews,
  snapshotOverlayStatusFields
} from '../polygon-overlay/overlay-storage-validation';
import type {TileFeatureMergePlan} from '../../geospatial-analysis/tile-feature-merge/tile-feature-merge-plan';

// Overlay has at most five piece-key sort passes and two assembly sorts. Even the complete
// uint32 bitonic network costs at most 528 compare stages per sort. Noding and segment BVHs
// use radix sorts. The allowance covers these stages, their scans, fixed dispatches, BVH levels
// and reductions. Count face-labelling and ring-assembly pointer jumps separately.
const OVERLAY_STAGE_NODE_ALLOWANCE = 8192;

export type GPUTileFeatureMergeOutput = GPUPolygonOverlayOutput;

export type GPUTileFeatureMergeProps = {
  id?: string;
  plan: TileFeatureMergePlan;
  groupIndex: number;
  capacity: GPUPolygonOverlayCapacity;
  /** The caller owns all destinations. The raw overlay count counts polygons in this group. */
  output: GPUTileFeatureMergeOutput;
};

function snapshotTileMergeOutput<Parameters>(
  id: string,
  graph: GPUCommandGraph<Parameters>,
  input: GPUTileFeatureMergeOutput
): GPUTileFeatureMergeOutput {
  const {geometry, boundary, status, featureSources} = captureConstructionFields(input, [
    'geometry',
    'boundary',
    'status',
    'featureSources'
  ]);
  validateRequirement(
    id,
    (geometry as {sourceIds?: unknown}).sourceIds === undefined,
    'output.geometry.sourceIds is not written: use featureSources or the plan attribution'
  );
  const outputGeometry = captureConstructionFields(geometry, [
    'kind',
    'positions',
    'featureOffsets',
    'polygonOffsets',
    'ringOffsets'
  ]);
  const outputBoundary = captureConstructionFields(boundary, [
    'endpoints',
    'operandIds',
    'sourceFeatureIds',
    'status'
  ]);
  const provenance =
    featureSources &&
    captureConstructionFields(featureSources, ['sourceRows', 'operandIds', 'mixed']);
  const statusSnapshot = snapshotOverlayStatusFields(id, {
    geometry: outputGeometry,
    boundary: outputBoundary,
    status
  });
  const output = Object.freeze({
    geometry: outputGeometry,
    boundary: Object.freeze({...outputBoundary, status: statusSnapshot.boundaryStatus}),
    status: statusSnapshot.status,
    featureSources: provenance
  });

  validatePolygons(id, 'output.geometry', output.geometry);
  const {ringOffsets, polygonOffsets, featureOffsets} = output.geometry;
  validateRequirement(
    id,
    polygonOffsets.length === ringOffsets.length && featureOffsets.length === ringOffsets.length,
    'output.geometry offsets must share one ring capacity'
  );
  validateSinglePackedView(
    output.boundary.endpoints,
    ['float32x4'],
    `${id} output.boundary.endpoints`,
    id
  );
  for (const [name, view] of [
    ['operandIds', output.boundary.operandIds],
    ['sourceFeatureIds', output.boundary.sourceFeatureIds]
  ] as const) {
    validateSinglePackedView(view, ['uint32'], `${id} output.boundary.${name}`, id);
    validateRequirement(
      id,
      view.length === output.boundary.endpoints.length,
      `output.boundary.${name} length must equal endpoints length`
    );
  }
  for (const [name, view] of Object.entries({
    ...Object.fromEntries(
      Object.entries(output.status)
        .filter(([, view]) => view !== undefined)
        .map(([key, view]) => [`status.${key}`, view])
    ),
    'status.count': output.status.count,
    'status.overflow': output.status.overflow,
    'status.candidateOverflow': output.status.candidateOverflow,
    'boundary.status.count': output.boundary.status.count,
    'boundary.status.requiredCount': output.boundary.status.requiredCount,
    'boundary.status.overflow': output.boundary.status.overflow,
    'boundary.status.candidateOverflow': output.boundary.status.candidateOverflow
  })) {
    validateRequirement(id, view !== undefined, `output.${name} must be one packed uint32 row`);
    validateSinglePackedView(view, ['uint32'], `${id} output.${name}`, id);
    validateRequirement(id, view.length === 1, `output.${name} must contain exactly one row`);
  }
  if (provenance) {
    for (const name of ['sourceRows', 'operandIds', 'mixed'] as const) {
      validateSinglePackedView(
        provenance[name],
        ['uint32'],
        `${id} output.featureSources.${name}`,
        id
      );
    }
    validateOverlayFeatureSourceOutput(id, output);
  }
  const views = Object.fromEntries(
    getOverlayOutputViews(output).map((view, index) => [`output[${index}]`, view])
  );
  validateGraphChunkBindingRanges(graph, id, views);
  validateDisjointWritableViews(id, views, {separateDispatches: true});
  return output;
}

/**
 * Dissolves one prepared identity group. All props, including the decoded input and snap cell,
 * are construction-time. The producer owns the immutable input upload. Its outputs and
 * submission are caller-owned. Destroy the producer after the last use of the compiled graph.
 */
export class GPUTileFeatureMerge<GraphParameters = void>
  implements GPUCommandNodeProducer<GraphParameters>
{
  readonly id: string;
  readonly plan: TileFeatureMergePlan;
  readonly groupIndex: number;
  readonly output: GPUTileFeatureMergeOutput;
  readonly estimatedCommandNodeCount: number;
  private readonly graph: GPUCommandGraph<GraphParameters>;
  private readonly overlay: GPUPolygonOverlay;
  private readonly inputs: Buffer[] = [];

  constructor(graph: GPUCommandGraph<GraphParameters>, props: GPUTileFeatureMergeProps) {
    const {plan, groupIndex} = props;
    const id = props.id ?? `${plan.id}-group-${groupIndex}`;
    this.id = id;
    this.plan = plan;
    this.groupIndex = groupIndex;
    this.graph = graph;
    validateCapacity(id, 'groupIndex', groupIndex, 0, plan.groups.length - 1);
    const capacity = captureConstructionFields(props.capacity, ['intersections', 'nodedSegments']);
    const output = snapshotTileMergeOutput(id, graph, props.output);
    const {geometry} = output;
    const {device} = graph;
    const group = plan.groups[groupIndex].geometry;
    planGPUPolygonOverlay(device, {
      id,
      operation: 'dissolve',
      spatialContext: plan.spatialContext,
      vertexTolerance: plan.vertexTolerance,
      left: {vertexCount: group.positions.length / 2, ringCount: group.ringOffsets.length - 1},
      capacity,
      output: {
        vertexCapacity: geometry.positions.length,
        ringCapacity: geometry.ringOffsets.length - 1,
        boundaryCapacity: output.boundary.endpoints.length
      }
    });
    this.estimatedCommandNodeCount =
      OVERLAY_STAGE_NODE_ALLOWANCE +
      2 * getPointerJumpRoundCount(capacity.nodedSegments) +
      4 * Math.max(1, Math.ceil(Math.log2(output.boundary.endpoints.length)));
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);

    // Allocate the immutable imports only after every input size passes device admission.
    for (const [name, values] of Object.entries(group)) {
      const byteLength = values.length * 4;
      validateGPUStorageBindingByteLength(device, id, name, byteLength, 'use a smaller tile batch');
      validateMaximumCount(id, name + ' byteLength', byteLength, device.limits.maxBufferSize);
    }
    const allocate = (name: string, data: Float32Array | Uint32Array): Buffer => {
      const buffer = device.createBuffer({
        id: `${id}-internal-${name}`,
        usage: Buffer.STORAGE | Buffer.COPY_DST,
        data
      });
      this.inputs.push(buffer);
      return buffer;
    };
    const importInput = <Format extends 'float32x2' | 'uint32'>(
      buffer: Buffer,
      format: Format,
      length: number
    ) =>
      allocateScratchResource(buffer.id, resourceId =>
        importGraphBuffer(graph, resourceId, buffer, format, length)
      );
    try {
      // Complete allocation before registering any default buffer on the graph.
      const positions = allocate('positions', Float32Array.from(group.positions));
      const featureOffsets = allocate('feature-offsets', Uint32Array.from(group.featureOffsets));
      const polygonOffsets = allocate('polygon-offsets', Uint32Array.from(group.polygonOffsets));
      const ringOffsets = allocate('ring-offsets', Uint32Array.from(group.ringOffsets));
      this.overlay = new GPUPolygonOverlay({
        id,
        spatialContext: plan.spatialContext,
        left: {
          kind: 'polygons',
          positions: importInput(positions, 'float32x2', group.positions.length / 2),
          featureOffsets: importInput(featureOffsets, 'uint32', group.featureOffsets.length),
          polygonOffsets: importInput(polygonOffsets, 'uint32', group.polygonOffsets.length),
          ringOffsets: importInput(ringOffsets, 'uint32', group.ringOffsets.length)
        },
        operation: 'dissolve',
        fillRule: 'even-odd',
        capacity,
        vertexTolerance: plan.vertexTolerance,
        output
      });
      this.output = this.overlay.props.output;
    } catch (error) {
      this.destroy();
      throw error;
    }
  }

  getCommandNodes(
    graph: GPUCommandGraph<GraphParameters>
  ): readonly GPUCommandNode<GraphParameters>[] {
    validateRequirement(
      this.id,
      this.graph === graph,
      'graph must be the original input upload graph'
    );
    validateRequirement(
      this.id,
      this.inputs.length !== 0,
      'input buffers must be live until the graph is retired'
    );
    const nodes = this.overlay.getCommandNodes(graph);
    validateMaximumCount(
      this.id,
      'overlay command node count',
      nodes.length,
      this.estimatedCommandNodeCount
    );
    return nodes;
  }

  destroy(): void {
    for (const buffer of this.inputs.splice(0)) buffer.destroy();
  }
}
