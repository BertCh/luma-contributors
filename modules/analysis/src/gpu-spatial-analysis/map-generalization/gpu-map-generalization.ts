// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  GPU_PLANAR_SPATIAL_CONTEXT_SUPPORT,
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import {getKnownGPUSpatialFrameUnit} from '../../analysis-core/contracts/spatial-frame';
import type {GPUGeneratedGeometryStatusPort} from '../../analysis-core/contracts/status';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateRequirement,
  validateSinglePackedView,
  validateStatusFields,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {validateSpatialOutputViews} from '../spatial-clustering/spatial-output-validation';
import {getMapGeneralizationComponentNodeCount} from './map-generalization-components';
import {getMapGeneralizationNodes} from './map-generalization-nodes';
import {
  GPU_MAP_GENERALIZATION_PARAMETER_LENGTH,
  MAXIMUM_MAP_GENERALIZATION_FEATURES,
  MAXIMUM_MAP_GENERALIZATION_RING_VERTICES
} from './map-generalization-parameters';

const OPERATION = 'GPUMapGeneralization';
const OUTPUT_FIELDS = [
  'positions',
  'geometryOffsets',
  'geometryTypes',
  'sourceFeatureRows',
  'representativeRows'
] as const;
const STATUS_FIELDS = [
  'count',
  'requiredCount',
  'overflow',
  'invalidCount',
  'unresolvedCount',
  'approximation',
  'complete'
] as const;
// Covers the shared hull's multi-key sorts, scans, per-group passes and its publication.
const HULL_NODE_ALLOWANCE = 768;
const GENERALIZATION_NODE_ALLOWANCE = 32;

export type GPUMapGeneralizationMode = 'typification' | 'aggregation' | 'collapse';

export type GPUMapGeneralizationStatus = Required<
  Pick<GPUGeneratedGeometryStatusPort, (typeof STATUS_FIELDS)[number]>
>;

export type GPUMapGeneralizationOutput = {
  /** Compact vertex prefix. Polygons use implicit closure and have no holes. */
  positions: GraphDataView<'float32x2'>;
  /** Compact feature offsets, including a terminal offset at status.count. */
  geometryOffsets: GraphDataView<'uint32'>;
  /** Compact geometry kinds: point = 1, line segment = 2, polygon = 3. */
  geometryTypes: GraphDataView<'uint32'>;
  /** Original representative row for each compact result, in ascending source-row order. */
  sourceFeatureRows: GraphDataView<'uint32'>;
  /** For each input row, its compact output row or 0xffffffff if excluded. */
  representativeRows: GraphDataView<'uint32'>;
  /**
   * count and requiredCount count published features. Fixed sufficient capacity makes overflow 0.
   * invalidCount counts rejected source features. unresolvedCount counts blocked aggregation groups,
   * unresolved connectivity (one work item if the solver exhausts its budget), blocked collapse
   * candidates, or places left unfilled by the greedy typification pass. approximation is 1.
   * complete certifies a valid frame with zero unresolved work.
   */
  status: GPUMapGeneralizationStatus;
};

export type GPUMapGeneralizationProps = {
  id?: string;
  spatialContext?: GPUSpatialContext;
  mode: GPUMapGeneralizationMode;
  /**
   * Native-planar packed strictly convex polygons, with optional explicit ring closure.
   * Each input area must be at least 2^-81 in squared native units.
   */
  positions: GraphDataView<'float32x2'>;
  /** One contiguous vertex run per feature, starting at zero and ending at positions.length. */
  ringOffsets: GraphDataView<'uint32'>;
  /** Values from getGPUMapGeneralizationParameterValues, in a caller-owned GPUParameterBuffer. */
  parameters: GraphDataView<'float32'>;
  output: GPUMapGeneralizationOutput;
};

/**
 * Reference-tier generalization of up to 32 strictly convex, single-ring planar polygons.
 *
 * Typification greedily selects original polygons in grid-priority order with separation
 * screening. The selection can leave places unfilled even when a different selection meets the target.
 * Aggregation proposes a convex hull per proximity component and vetoes conflicts with
 * unmerged sources or other proposed hulls. Collapse tests area first, then width, and
 * proposes a centroid or a straight-skeleton segment respectively.
 *
 * Compile-time: mode, spatial context, view identities and sizes. Per-frame: all view contents.
 */
export class GPUMapGeneralization implements GPUCommandNodeProducer {
  readonly id: string;
  readonly spatialContext: GPUSpatialContext;
  readonly estimatedCommandNodeCount: number;
  private readonly props: Readonly<GPUMapGeneralizationProps>;

  constructor(input: GPUMapGeneralizationProps) {
    const {
      id = 'map-generalization',
      spatialContext,
      mode,
      positions,
      ringOffsets,
      parameters,
      output
    } = captureConstructionFields(input, [
      'id',
      'spatialContext',
      'mode',
      'positions',
      'ringOffsets',
      'parameters',
      'output'
    ]);
    this.id = id;
    const identity = {id, contributor: OPERATION};
    validateRequirement(
      id,
      mode === 'typification' || mode === 'aggregation' || mode === 'collapse',
      'mode must be typification, aggregation or collapse'
    );
    this.spatialContext = resolveGPUSpatialContext(`${id} spatialContext`, spatialContext, {
      ...GPU_PLANAR_SPATIAL_CONTEXT_SUPPORT,
      metricsByCoordinateSpace: mode === 'collapse' ? {planar: ['native']} : undefined,
      measure: mode === 'collapse' ? undefined : 'distance'
    });
    if (mode === 'collapse') {
      // The mixed area/length mode accepts either local projection and still needs linear units.
      const frame = this.spatialContext.frame;
      const registryUnit = frame?.crs
        ? getKnownGPUSpatialFrameUnit(frame.crs.trim().toUpperCase())
        : undefined;
      const angularUnit = [frame?.unit, registryUnit].find(
        unit => unit?.degreesPerUnit !== undefined
      );
      validateRequirement(
        id,
        angularUnit === undefined,
        `spatialContext frame units ${angularUnit?.name} are angular; use a planar linear frame`
      );
    }
    validateRequirement(id, output && typeof output === 'object', 'output must be a port map');
    const capturedOutput = captureConstructionFields(output, [
      'positions',
      'geometryOffsets',
      'geometryTypes',
      'sourceFeatureRows',
      'representativeRows',
      'status'
    ]);
    validateRequirement(
      id,
      capturedOutput.status && typeof capturedOutput.status === 'object',
      'output.status must contain the supported one-row uint32 ports'
    );
    validateStatusFields(
      id,
      capturedOutput.status,
      STATUS_FIELDS,
      key => `output.status.${String(key)} is unsupported`
    );
    const status = captureConstructionFields(capturedOutput.status, STATUS_FIELDS);
    this.props = Object.freeze({
      mode,
      positions,
      ringOffsets,
      parameters,
      output: Object.freeze({...capturedOutput, status})
    });

    validateSinglePackedView(positions, ['float32x2'], identity, 'positions');
    validateSinglePackedView(ringOffsets, ['uint32'], identity, 'ringOffsets');
    validateSinglePackedView(parameters, ['float32'], identity, 'parameters');
    const featureCount = ringOffsets.length - 1;
    validateCapacity(
      id,
      'ringOffsets feature count',
      featureCount,
      1,
      MAXIMUM_MAP_GENERALIZATION_FEATURES
    );
    validateCapacity(
      id,
      'positions rows',
      positions.length,
      3,
      featureCount * (MAXIMUM_MAP_GENERALIZATION_RING_VERTICES + 1)
    );
    validateViewLength(id, 'parameters', parameters, GPU_MAP_GENERALIZATION_PARAMETER_LENGTH);
    const validatedOutput = this.props.output;
    for (const field of OUTPUT_FIELDS) {
      const view = validatedOutput[field];
      const length =
        field === 'positions'
          ? positions.length
          : field === 'geometryOffsets'
            ? featureCount + 1
            : featureCount;
      validateSinglePackedView(
        view,
        [field === 'positions' ? 'float32x2' : 'uint32'],
        identity,
        `output.${field}`
      );
      validateViewLength(id, `output.${field}`, view, length);
    }
    for (const field of STATUS_FIELDS) {
      validateSinglePackedView(status[field], ['uint32'], identity, `output.status.${field}`);
      validateViewLength(id, `output.status.${field}`, status[field], 1);
    }
    const outputs = getOutputViews(validatedOutput);
    validateGraphOutputsDisjointFromInputs(id, outputs, {positions, ringOffsets, parameters});
    validateSpatialOutputViews(id, outputs, [
      [
        validatedOutput.geometryOffsets,
        validatedOutput.geometryTypes,
        validatedOutput.sourceFeatureRows,
        validatedOutput.representativeRows
      ],
      [status.count, status.requiredCount, status.overflow],
      [status.invalidCount, status.unresolvedCount, status.approximation, status.complete]
    ]);

    this.estimatedCommandNodeCount =
      GENERALIZATION_NODE_ALLOWANCE +
      (mode === 'aggregation'
        ? HULL_NODE_ALLOWANCE + getMapGeneralizationComponentNodeCount(featureCount)
        : 0);
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {positions, ringOffsets, parameters, output} = this.props;
    const views = {positions, ringOffsets, parameters, ...getOutputViews(output)};
    validateGraphViewsBelongToGraph(this.id, graph, Object.values(views));
    validateGraphChunkBindingRanges(graph, this.id, views);
    return getMapGeneralizationNodes(graph, this.id, this.spatialContext, this.props);
  }
}

function getOutputViews(output: GPUMapGeneralizationOutput): Record<string, GraphDataView> {
  return Object.fromEntries([
    ...OUTPUT_FIELDS.map(field => [`output.${field}`, output[field]]),
    ...STATUS_FIELDS.map(field => [`output.status.${field}`, output.status[field]])
  ]);
}
