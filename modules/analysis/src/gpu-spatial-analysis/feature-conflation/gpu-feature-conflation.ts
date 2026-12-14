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
  resolveGPUSecondarySpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {validateDisjointWritableViews} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {validateSpatialJoinBindings} from '../spatial-join/spatial-join-binding-preflight';
import {validateSpatialJoinGeometry} from '../spatial-join/spatial-join-geometry';
import {getNextPowerOfTwo} from '../spatial-join/spatial-join-passes';
import {COMPONENT_WORKGROUP_SIZE} from './feature-conflation-components';
import {EDGE_WORDS, FEATURE_HEADER_WORDS} from './feature-conflation-kernels';
import {getFeatureConflationNodes} from './feature-conflation-nodes';
import {
  FEATURE_CONFLATION_ID,
  GPU_FEATURE_CONFLATION_PARAMETER_LENGTH
} from './feature-conflation-parameters';
import type {
  GPUFeatureConflationProps,
  GPUFeatureConflationStatus
} from './feature-conflation-types';

// The product of both feature counts must remain within uint32 for an exact candidate requirement.
const MAXIMUM_FEATURES_PER_SIDE = 16384;
// Bound the signed triangle clipping and vertex-to-segment work per candidate.
const MAXIMUM_VERTICES_PER_FEATURE = 64;
// Seven output words of scores/distances are supplemented by a pair table and per-feature scratch.
const MAXIMUM_CANDIDATE_PAIRS = 262144;
// Three solver passes and one gate update are unrolled per overlap labelling round.
const MAXIMUM_ITERATIONS = 256;
// Upper bounds for the luma.gl BVH levels and saturated scan at MAXIMUM_FEATURES_PER_SIDE.
const INDEX_COMMAND_NODE_ALLOWANCE = 96;
const FIXED_COMMAND_NODE_ALLOWANCE = 24;
// At most 32,768 vertices need at most 15 parent squarings, rounded up to an even number.
const COMPONENT_FLATTEN_NODE_ALLOWANCE = 16;

const GEOMETRY_KEYS = [
  'kind',
  'positions',
  'featureOffsets',
  'polygonOffsets',
  'ringOffsets',
  'sourceIds'
] as const;
const FEATURE_OUTPUT_KEYS = ['matchRows', 'componentRows', 'changeClasses', 'validity'] as const;
const OUTPUT_KEYS = [
  'leftRows',
  'rightRows',
  'distances',
  'scores',
  'left',
  'right',
  'status'
] as const;
export const CONFLATION_STATUS_KEYS = [
  'count',
  'requiredCount',
  'overflow',
  'invalidCount',
  'unresolvedCount',
  'complete',
  'approximation',
  'iterationCount',
  'converged',
  'iterationLimitReached'
] as const satisfies readonly (keyof GPUFeatureConflationStatus)[];

function getInputViews(
  props: GPUFeatureConflationProps
): Record<string, GraphDataView | undefined> {
  return {
    parameters: props.parameters,
    ...Object.fromEntries(
      (['left', 'right'] as const).flatMap(side =>
        GEOMETRY_KEYS.filter(key => key !== 'kind').map(key => [`${side}.${key}`, props[side][key]])
      )
    )
  };
}

function getOutputViews(
  output: GPUFeatureConflationProps['output']
): Record<string, GraphDataView> {
  return {
    'output.leftRows': output.leftRows,
    'output.rightRows': output.rightRows,
    'output.distances': output.distances,
    'output.scores': output.scores,
    ...Object.fromEntries(
      CONFLATION_STATUS_KEYS.map(key => [`output.status.${key}`, output.status[key]])
    ),
    ...Object.fromEntries(
      (['left', 'right'] as const).flatMap(side =>
        FEATURE_OUTPUT_KEYS.map(key => [`output.${side}.${key}`, output[side][key]])
      )
    )
  };
}

/**
 * Finds correspondences and changes between two valid planar Polygon/MultiPolygon datasets.
 * The spatial join BVH supplies candidate rows using gaps between unexpanded bounds.
 * Ring-local signed triangle clipping computes IoU; boundary
 * distance is the symmetric discrete GEOS/Shapely Hausdorff metric with no densification.
 * One mutual-best pass selects one-to-one matches (highest score, then lowest opposite row).
 * The published connected-component solver groups the IoU graph, including transitive splits
 * and merges.
 *
 * Compile-time: input and output views, spatial contexts, maximumVerticesPerFeature, maximumIterations.
 * Per-frame: coordinate, offset and parameter buffer contents. The caller owns all output views.
 * Limits: 16,384 features per side, 64 stored vertices per feature and 262,144 candidate slots.
 * Inputs must have valid simple rings, holes inside their shells and disjoint multipolygon interiors.
 * The GPU rejects unsafe offset spans, empty/degenerate features and unsupported coordinate values.
 */
export class GPUFeatureConflation implements GPUCommandNodeProducer {
  readonly id: string;
  readonly props: Readonly<GPUFeatureConflationProps>;
  readonly spatialContext: GPUSpatialContext;
  readonly leftCount: number;
  readonly rightCount: number;
  readonly candidateCapacity: number;
  readonly maximumVerticesPerFeature: number;
  readonly maximumIterations: number;
  readonly estimatedCommandNodeCount: number;

  constructor(props: GPUFeatureConflationProps) {
    const snapshot = captureConstructionFields(props, [
      'id',
      'spatialContext',
      'rightSpatialContext',
      'left',
      'right',
      'parameters',
      'maximumVerticesPerFeature',
      'maximumIterations',
      'output'
    ]);
    const id = snapshot.id ?? FEATURE_CONFLATION_ID;
    this.id = id;
    const output = captureConstructionFields(snapshot.output, OUTPUT_KEYS);
    const status = captureWritableStatusFields(id, output.status, CONFLATION_STATUS_KEYS);
    const support = {...GPU_PLANAR_SPATIAL_CONTEXT_SUPPORT, measure: 'distance' as const};
    this.spatialContext = resolveGPUSpatialContext(id, snapshot.spatialContext, support);
    const rightSpatialContext = resolveGPUSecondarySpatialContext(
      id,
      'right',
      snapshot.rightSpatialContext,
      this.spatialContext
    );
    this.props = Object.freeze({
      ...snapshot,
      spatialContext: this.spatialContext,
      rightSpatialContext,
      left: captureConstructionFields(snapshot.left, GEOMETRY_KEYS),
      right: captureConstructionFields(snapshot.right, GEOMETRY_KEYS),
      output: Object.freeze({
        ...output,
        left: captureConstructionFields(output.left, FEATURE_OUTPUT_KEYS),
        right: captureConstructionFields(output.right, FEATURE_OUTPUT_KEYS),
        status
      })
    });
    for (const side of ['left', 'right'] as const) {
      const geometry = this.props[side];
      validateRequirement(id, geometry.kind === 'polygons', `${side}.kind must be polygons`);
      validateSpatialJoinGeometry(id, side, geometry, {allowEmpty: true});
      validateMaximumCount(
        id,
        `${side}.featureOffsets.length`,
        geometry.featureOffsets.length,
        MAXIMUM_FEATURES_PER_SIDE + 1
      );
    }
    this.leftCount = this.props.left.featureOffsets.length - 1;
    this.rightCount = this.props.right.featureOffsets.length - 1;
    this.maximumVerticesPerFeature =
      snapshot.maximumVerticesPerFeature ?? MAXIMUM_VERTICES_PER_FEATURE;
    validateCapacity(
      id,
      'maximumVerticesPerFeature',
      this.maximumVerticesPerFeature,
      3,
      MAXIMUM_VERTICES_PER_FEATURE
    );
    this.maximumIterations = snapshot.maximumIterations ?? 32;
    validateCapacity(id, 'maximumIterations', this.maximumIterations, 0, MAXIMUM_ITERATIONS);
    this.estimatedCommandNodeCount =
      FIXED_COMMAND_NODE_ALLOWANCE +
      INDEX_COMMAND_NODE_ALLOWANCE +
      COMPONENT_FLATTEN_NODE_ALLOWANCE +
      4 * this.maximumIterations;
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
    validateSinglePackedView(snapshot.parameters, ['float32'], `${id} parameters`);
    validateViewLength(
      id,
      'parameters',
      snapshot.parameters,
      GPU_FEATURE_CONFLATION_PARAMETER_LENGTH
    );

    validateSinglePackedView(output.leftRows, ['uint32'], `${id} output.leftRows`);
    this.candidateCapacity = output.leftRows.length;
    validateCapacity(
      id,
      'output.leftRows.length',
      this.candidateCapacity,
      1,
      MAXIMUM_CANDIDATE_PAIRS
    );
    validateSinglePackedView(output.rightRows, ['uint32'], `${id} output.rightRows`);
    validateSinglePackedView(output.distances, ['float32x4'], `${id} output.distances`);
    validateSinglePackedView(output.scores, ['float32x3'], `${id} output.scores`);
    for (const name of ['rightRows', 'distances', 'scores'] as const) {
      validateViewLength(id, `output.${name}`, output[name], this.candidateCapacity);
    }
    for (const side of ['left', 'right'] as const) {
      const count = side === 'left' ? this.leftCount : this.rightCount;
      for (const name of FEATURE_OUTPUT_KEYS) {
        const view = this.props.output[side][name];
        validateSinglePackedView(view, ['uint32'], `${id} output.${side}.${name}`);
        validateViewLength(id, `output.${side}.${name}`, view, count);
      }
    }
    for (const key of CONFLATION_STATUS_KEYS) {
      validateSinglePackedView(status[key], ['uint32'], `${id} output.status.${key}`);
      validateViewLength(id, `output.status.${key}`, status[key], 1);
    }
    const inputViews = getInputViews(this.props);
    const outputViews = getOutputViews(this.props.output);
    validateGraphOutputsDisjointFromInputs(id, outputViews, inputViews);
    validateDisjointWritableViews(id, outputViews, {strictAlignedBindings: true});
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    return getGPUFeatureConflationCommandNodes(graph, this);
  }
}

/**
 * Declares conflation for a composed graph. An optional one-row uint32 activity view enables
 * overlap component rounds when nonzero. The caller still supplies safe geometry for every row.
 * @internal
 */
export function getGPUFeatureConflationCommandNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  contributor: GPUFeatureConflation,
  componentActivity?: GraphDataView<'uint32'>
): readonly GPUCommandNode<Parameters>[] {
  const {id, props, leftCount, rightCount, maximumVerticesPerFeature, candidateCapacity} =
    contributor;
  const views = {...getInputViews(props), ...getOutputViews(props.output), componentActivity};
  validateGraphViewsBelongToGraph(id, graph, Object.values(views));
  validateMaximumCount(
    id,
    'storage bindings per pass',
    8,
    graph.device.limits.maxStorageBuffersPerShaderStage
  );
  if (leftCount > 0 && rightCount > 0 && contributor.maximumIterations > 0) {
    validateMaximumCount(
      id,
      'component workgroup size',
      COMPONENT_WORKGROUP_SIZE,
      Math.min(
        graph.device.limits.maxComputeWorkgroupSizeX,
        graph.device.limits.maxComputeInvocationsPerWorkgroup
      )
    );
  }
  const leafCapacity = getNextPowerOfTwo(Math.max(rightCount, 1));
  const featureStride = FEATURE_HEADER_WORDS + EDGE_WORDS * maximumVerticesPerFeature;
  validateSpatialJoinBindings(graph, id, views, {
    'left feature scratch': Math.max(leftCount, 1) * featureStride * 4,
    'right feature scratch': Math.max(rightCount, 1) * featureStride * 4,
    'per-feature state': Math.max(leftCount + rightCount, 1) * 8,
    'candidate pairs': candidateCapacity * 8,
    'component offsets': (leftCount + rightCount + 1) * 4,
    'BVH node bounds/children': (2 * leafCapacity - 1) * 8,
    'dispatch gate': 24
  });
  return getFeatureConflationNodes(
    graph,
    contributor,
    leafCapacity,
    featureStride,
    componentActivity
  );
}
