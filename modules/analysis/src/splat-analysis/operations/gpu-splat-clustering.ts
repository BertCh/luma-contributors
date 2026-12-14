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
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import type {
  GPUCandidateStatusPort,
  GPUInvalidStatusPort,
  GPUIterationStatusPort
} from '../../analysis-core/contracts/status';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateFiniteNumber,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {getSplatClusteringNodes, getSplatClusteringNodeBudget} from './splat-clustering-nodes';
import {SPLAT_CLUSTERING_ROW_FLAGS} from './splat-clustering-link-wgsl';
import type {GPUSplatNeighborsPort} from './splat-neighbors-port';
import {snapshotSplatNeighborsPort} from './splat-overlap-neighbor-snapshot';
import {
  snapshotSplatScene,
  validateSplatScene,
  validateSplatWritableStatus,
  type GPUSplatScene
} from './splat-scene';

const CLUSTERING_ID = 'gpu-splat-clustering';
const STATUS_FIELDS = [
  'clusterCount',
  'iterationCount',
  'converged',
  'iterationLimitReached',
  'invalidCount',
  'candidateOverflow'
] as const;
const PARAMETER_FIELDS = [
  'linkDistance',
  'linkSigma',
  'minimumOverlap',
  'maximumColorDistance',
  'maximumNormalAngleDegrees',
  'minimumClusterSize'
] as const;

/** Largest scene whose 64-slot edge scratch fits a 128 MiB storage binding. */
export const GPU_SPLAT_CLUSTERING_MAXIMUM_ROWS = 524288;
/** Maximum number of four-node rounds declared per graph to bound graph and encoding costs. */
export const GPU_SPLAT_CLUSTERING_MAXIMUM_ITERATIONS = 64;
/** Words in the packed clustering settings, including the unit-normal chord cutoff. */
export const GPU_SPLAT_CLUSTERING_PARAMETER_LENGTH = 6;
/** Canonical and compact label for an excluded row or a cluster below the minimum size. */
export const GPU_SPLAT_CLUSTERING_NOISE_LABEL = 0xffffffff;
/** Row status bit for an unmasked row with an invalid Gaussian. */
export const GPU_SPLAT_CLUSTERING_STATUS_INVALID = SPLAT_CLUSTERING_ROW_FLAGS.invalid;
/** Row status bit for a row excluded by scene.mask. */
export const GPU_SPLAT_CLUSTERING_STATUS_MASKED = SPLAT_CLUSTERING_ROW_FLAGS.masked;
/** Row status bit for a neighbor list reported as truncated. */
export const GPU_SPLAT_CLUSTERING_STATUS_TRUNCATED = SPLAT_CLUSTERING_ROW_FLAGS.truncated;
/** Row status bit for a producer-reported invalid query or unsupported search extent. */
export const GPU_SPLAT_CLUSTERING_STATUS_INCOMPLETE_NEIGHBORHOOD =
  SPLAT_CLUSTERING_ROW_FLAGS.incompleteNeighborhood;

/** Runtime link thresholds and minimum retained cluster size. */
export type GPUSplatClusteringSettings = {
  /** Inclusive center distance in scene units for absolute mode. Defaults to 1. */
  linkDistance?: number;
  /** Inclusive distance in units of the sum of the two largest scales for scale-aware mode. Defaults to 1. */
  linkSigma?: number;
  /** Inclusive minimum unweighted Bhattacharyya coefficient in [0, 1]. Defaults to 0.5. */
  minimumOverlap?: number;
  /** Inclusive maximum Euclidean RGB difference, ignoring alpha. Defaults to 0.1. */
  maximumColorDistance?: number;
  /** Inclusive angle between unoriented shortest axes in degrees, in [0, 90]. Defaults to 30. */
  maximumNormalAngleDegrees?: number;
  /** Minimum number of rows in a retained cluster. Defaults to 1. */
  minimumClusterSize?: number;
};

/** Packs distance, sigma, overlap, RGB distance, chord length `2 sin(angle / 2)`, and cluster size. */
export function getGPUSplatClusteringParameterValues(
  settings: GPUSplatClusteringSettings = {}
): Float32Array {
  return packClusteringParameters(
    CLUSTERING_ID,
    captureConstructionFields(settings, PARAMETER_FIELDS)
  );
}

function packClusteringParameters(id: string, settings: GPUSplatClusteringSettings): Float32Array {
  const {
    linkDistance = 1,
    linkSigma = 1,
    minimumOverlap = 0.5,
    maximumColorDistance = 0.1,
    maximumNormalAngleDegrees = 30,
    minimumClusterSize = 1
  } = settings;
  validateFiniteNumber(id, 'linkDistance', linkDistance, 0);
  validateFiniteNumber(id, 'linkSigma', linkSigma, 0);
  validateFiniteNumber(id, 'minimumOverlap', minimumOverlap, 0, 1);
  validateFiniteNumber(id, 'maximumColorDistance', maximumColorDistance, 0);
  validateFiniteNumber(id, 'maximumNormalAngleDegrees', maximumNormalAngleDegrees, 0, 90);
  validateCapacity(
    id,
    'minimumClusterSize',
    minimumClusterSize,
    1,
    GPU_SPLAT_CLUSTERING_MAXIMUM_ROWS,
    'GPU_SPLAT_CLUSTERING_MAXIMUM_ROWS'
  );
  const angle = Math.fround(maximumNormalAngleDegrees);
  return new Float32Array([
    linkDistance,
    linkSigma,
    minimumOverlap,
    maximumColorDistance,
    2 * Math.sin(angle * (Math.PI / 360)),
    minimumClusterSize
  ]);
}

/** Required one-row uint32 diagnostics, rewritten each submission. */
export type GPUSplatClusteringStatus = Required<
  GPUIterationStatusPort &
    Pick<GPUInvalidStatusPort, 'invalidCount'> &
    Pick<GPUCandidateStatusPort, 'candidateOverflow'>
> & {
  /** Number of current label groups meeting minimumClusterSize. */
  clusterCount: GraphDataView<'uint32'>;
};

/** Caller-owned packed cluster columns and scalar status. All outputs use separate buffers. */
export type GPUSplatClusteringOutput = {
  /** Canonical smallest row index per retained component on convergence; otherwise current label. */
  labels: GraphDataView<'uint32'>;
  /** Number of rows sharing this label. Zero for noise. */
  clusterSizes: GraphDataView<'uint32'>;
  /** Optional dense ranks in ascending canonical-label order, one per scene row. Noise is 0xffffffff. */
  denseLabels?: GraphDataView<'uint32'>;
  /** Per-row bits: 1 invalid splat, 2 masked, 4 truncated list, 8 incomplete neighborhood. */
  rowStatus: GraphDataView<'uint32'>;
  /** Retained group count, iteration progress, invalid rows and neighborhood loss. */
  status: GPUSplatClusteringStatus;
};

/** Packed scene and neighbor graph, compile-time rule switches, and per-frame thresholds. */
export type GPUSplatClusteringProps = GPUSplatClusteringSettings & {
  /** Prefix for graph node IDs and validation errors. */
  id?: string;
  /** Single packed columns in a local Cartesian frame. */
  scene: GPUSplatScene;
  /** Fixed-stride neighbor lists, e.g. GPUPointCloudNeighborhoods on scene.positions. */
  neighbors: GPUSplatNeighborsPort;
  /** Native planar spatial context, defaulting to local Cartesian coordinates. */
  spatialContext?: GPUSpatialContext;
  /** Distance threshold interpretation. Defaults to 'absolute'. */
  distanceMode?: 'absolute' | 'scale-aware';
  /** Whether to enforce minimumOverlap. Defaults to whether overlaps is supplied. */
  useOverlap?: boolean;
  /** Optional unweighted coefficients from GPUSplatOverlap on these exact scene rows and lists. NaN marks an unresolved coefficient. */
  overlaps?: GraphDataView<'float32'>;
  /** Whether to enforce maximumColorDistance. Requires scene.colors. Defaults to false. */
  useColor?: boolean;
  /** Whether to require equal scene.semanticIds. Defaults to false. */
  useSemanticIds?: boolean;
  /** Whether to enforce maximumNormalAngleDegrees. Defaults to false. */
  useNormals?: boolean;
  /** Number of propagation rounds available, including the convergence check. Defaults to 32. */
  maximumIterations?: number;
  /** Packed float32 per-frame settings, overriding literal threshold props when present. */
  parameters?: GraphDataView<'float32'>;
  /** Packed row outputs and six required scalar diagnostics. */
  output: GPUSplatClusteringOutput;
};

/**
 * Groups splats into components of the retained neighbor graph. A listed pair is undirected
 * even if only one of the two lists kept it. Both rows must be usable and every enabled rule
 * must hold. Distance is |μᵢ − μⱼ| ≤ linkDistance, or ≤ linkSigma · (max(sᵢ) + max(sⱼ)).
 * Overlap uses exp(−dᵀΣ⁻¹d/8) · sqrt(sqrt(det(Σᵢ) · det(Σⱼ)) / det(Σ)), with d = μᵢ − μⱼ
 * and Σ = (Σᵢ + Σⱼ)/2. RGB uses Euclidean distance, class uses exact ID equality (including the
 * no-class sentinel), and normal agreement uses
 * min(|nᵢ − nⱼ|, |nᵢ + nⱼ|) ≤ 2 sin(maximumNormalAngleDegrees / 2), with the angle converted to radians.
 * Shortest-scale ties choose the first local axis. Both distance modes refine ambiguous cutoffs
 * using the original center words. Scale-aware comparisons retain float32 when their scaled
 * distance or cutoff is too small to square in the normal float32 range. Inline overlap
 * uses the same positive-minor calculation and covariance-equivalence test as GPUSplatOverlap.
 * Overlap requires the float32 center difference to preserve thin-axis separation at the precision
 * of the cutoff. Large displacements mixed with millimetre-scale axes can lose that separation.
 * Nonfinite RGB disallows the edge. A nonfinite overlap on an otherwise eligible edge sets
 * candidateOverflow without invalidating a scene row. An unresolved NaN coefficient still
 * qualifies at a zero overlap cutoff because the coefficient is nonnegative.
 *
 * Per-frame: contents of scene, neighbors, overlaps, and parameters. Compile-time: id,
 * spatialContext, view identities/shapes and optional presence, distanceMode, useOverlap,
 * useColor, useSemanticIds, useNormals and maximumIterations. Literal settings initialize the
 * same GPU storage layout when no parameter view is provided. Parameters contain
 * GPU_SPLAT_CLUSTERING_PARAMETER_LENGTH (6) words. Chunked input is unsupported.
 * Use a local origin (GPUSplatTransform can move it).
 *
 * GPU_SPLAT_CLUSTERING_MAXIMUM_ROWS (524288) keeps the 64-slot edge scratch within 128 MiB and
 * makes all accepted minimumClusterSize values exact in float32. GPU_SPLAT_MAXIMUM_NEIGHBOR_CAPACITY
 * (64) bounds edge work per row. GPU_SPLAT_CLUSTERING_MAXIMUM_ITERATIONS (64) bounds graph size.
 * The node estimate is checked against GPU_MAXIMUM_COMMAND_NODE_COUNT (32768). Actual aligned
 * inputs, outputs and scratch must also fit the device's storage binding limit.
 *
 * On each submission, invalid or masked rows become noise; invalidCount excludes masked rows.
 * List truncation sets rowStatus bit 4. An invalid query or unsupported search extent supplied by
 * the neighborhood producer sets bit 8. Either bit sets candidateOverflow, even on excluded rows.
 * Self and out-of-range list entries are ignored. Each round propagates the minimum label to both
 * ends of every edge and to the higher endpoint label, and shortens paths by jumping to grandparents.
 * iterationCount counts the rounds performed,
 * converged means a round changed no label (or no rows were supplied), and iterationLimitReached
 * reports budget exhaustion without that fixed point. Budget exits publish the current label
 * groups and their sizes, including with a zero budget. clusterCount is the number of current groups
 * meeting minimumClusterSize. Smaller groups become noise with size zero. Every status is
 * rewritten. Missing links from incomplete lists can split a component despite convergence.
 *
 * This works from supplied neighbor lists and does not discover neighbors, merge Gaussians, or render.
 */
export class GPUSplatClustering implements GPUCommandNodeProducer {
  /** Contributor ID used for graph nodes and validation. */
  readonly id: string;
  /** Upper bound including the published reduction and optional scan passes. */
  readonly estimatedCommandNodeCount: number;
  /** Resolved native planar coordinate context. */
  readonly spatialContext: GPUSpatialContext;
  private readonly rowCount: number;
  private readonly props: Readonly<GPUSplatClusteringProps>;
  private readonly literals?: Float32Array;
  private readonly bindingViews: Readonly<Record<string, GraphDataView | undefined>>;
  private readonly inactiveViews: readonly (GraphDataView | undefined)[];

  /** Snapshots and validates views, distance mode, and iteration budget. */
  constructor(props: GPUSplatClusteringProps) {
    const fields = captureConstructionFields(props, [
      'id',
      'scene',
      'neighbors',
      'spatialContext',
      'distanceMode',
      'useOverlap',
      'overlaps',
      'useColor',
      'useSemanticIds',
      'useNormals',
      'maximumIterations',
      'parameters',
      'output',
      ...PARAMETER_FIELDS
    ]);
    const id = fields.id ?? CLUSTERING_ID;
    this.id = id;
    this.spatialContext = resolveGPUSpatialContext(id, fields.spatialContext, {
      coordinateSpaces: ['planar'],
      metrics: ['native']
    });
    const {useColor, useSemanticIds, overlaps, parameters} = fields;
    const useOverlap = fields.useOverlap ?? overlaps !== undefined;
    const distanceMode = fields.distanceMode ?? 'absolute';
    validateRequirement(
      id,
      distanceMode === 'absolute' || distanceMode === 'scale-aware',
      "distanceMode must be 'absolute' or 'scale-aware'"
    );
    for (const name of ['useColor', 'useSemanticIds', 'useNormals', 'useOverlap'] as const) {
      validateRequirement(
        id,
        fields[name] === undefined || typeof fields[name] === 'boolean',
        `${name} must be boolean`
      );
    }
    validateRequirement(id, fields.scene != null, 'scene must be given');
    const scene = snapshotSplatScene(fields.scene);
    const rowCount = validateSplatScene(id, scene, {colors: useColor, semanticIds: useSemanticIds});
    validateCapacity(
      id,
      'scene.positions.length',
      rowCount,
      0,
      GPU_SPLAT_CLUSTERING_MAXIMUM_ROWS,
      'GPU_SPLAT_CLUSTERING_MAXIMUM_ROWS'
    );
    this.rowCount = rowCount;

    const neighbors = snapshotSplatNeighborsPort(id, fields.neighbors, rowCount, {
      scenePositions: scene.positions
    });
    if (overlaps !== undefined) {
      validateRequirement(id, useOverlap, 'overlaps requires useOverlap');
      validateSinglePackedView(overlaps, ['float32'], `${id} overlaps`);
      validateViewLength(id, 'overlaps', overlaps, rowCount * neighbors.capacity);
    }
    if (parameters !== undefined) {
      validateSinglePackedView(parameters, ['float32'], `${id} parameters`);
      validateViewLength(id, 'parameters', parameters, GPU_SPLAT_CLUSTERING_PARAMETER_LENGTH);
    } else {
      this.literals = packClusteringParameters(id, fields);
    }
    const maximumIterations = fields.maximumIterations ?? 32;
    validateCapacity(
      id,
      'maximumIterations',
      maximumIterations,
      0,
      GPU_SPLAT_CLUSTERING_MAXIMUM_ITERATIONS,
      'GPU_SPLAT_CLUSTERING_MAXIMUM_ITERATIONS'
    );

    validateRequirement(id, fields.output != null, 'output must be given');
    const outputFields = captureConstructionFields(fields.output, [
      'labels',
      'clusterSizes',
      'denseLabels',
      'rowStatus',
      'status'
    ]);
    validateSplatWritableStatus(id, outputFields.status, STATUS_FIELDS);
    const status = captureConstructionFields(outputFields.status, STATUS_FIELDS);
    const output = {...outputFields, status};
    const outputs: Record<string, GraphDataView> = {};
    for (const name of ['labels', 'clusterSizes', 'denseLabels', 'rowStatus'] as const) {
      const view = output[name];
      if (name === 'denseLabels' && view === undefined) continue;
      validateRequirement(id, view !== undefined, `output.${name} must be given`);
      validateSinglePackedView(view, ['uint32'], `${id} output.${name}`);
      validateViewLength(id, `output.${name}`, view, rowCount);
      outputs[`output.${name}`] = view;
    }
    for (const name of STATUS_FIELDS) {
      const view = status[name];
      validateSinglePackedView(view, ['uint32'], `${id} output.status.${name}`);
      validateViewLength(id, `output.status.${name}`, view, 1);
      outputs[`output.status.${name}`] = view;
    }
    const inputs = {
      'scene.positions': scene.positions,
      'scene.scales': scene.scales,
      'scene.rotations': scene.rotations,
      'scene.opacities': scene.opacities,
      'scene.mask': scene.mask,
      'scene.colors': scene.colors,
      'scene.semanticIds': scene.semanticIds,
      'neighbors.indices': neighbors.indices,
      'neighbors.counts': neighbors.counts,
      'neighbors.squaredDistances': neighbors.squaredDistances,
      'neighbors.status': neighbors.status,
      parameters,
      overlaps
    };
    validateGraphOutputsDisjointFromInputs(id, outputs, inputs);
    // Passing each previously seen buffer as an input rejects even disjoint output ranges.
    const priorOutputs: Record<string, GraphDataView> = {};
    for (const [name, view] of Object.entries(outputs)) {
      validateGraphOutputsDisjointFromInputs(id, {[name]: view}, priorOutputs);
      priorOutputs[name] = view;
    }

    this.estimatedCommandNodeCount = getSplatClusteringNodeBudget(
      rowCount,
      maximumIterations,
      Boolean(output.denseLabels)
    );
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
    this.props = {...fields, scene, neighbors, output, distanceMode, useOverlap, maximumIterations};
    this.bindingViews = {
      ...inputs,
      'scene.colors': useColor ? scene.colors : undefined,
      'scene.semanticIds': useSemanticIds ? scene.semanticIds : undefined,
      'neighbors.squaredDistances': undefined,
      ...outputs
    };
    this.inactiveViews = [
      useColor ? undefined : scene.colors,
      useSemanticIds ? undefined : scene.semanticIds,
      neighbors.squaredDistances
    ];
  }

  /** Declares edge filtering, gated propagation, and label publication on the supplied graph. */
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    validateGraphViewsBelongToGraph(this.id, graph, this.inactiveViews);
    if (this.rowCount > 0) {
      validateGPUStorageBindingByteLength(
        graph.device,
        this.id,
        'filtered neighbor edges',
        this.rowCount * this.props.neighbors.capacity * Uint32Array.BYTES_PER_ELEMENT,
        'reduce scene row count or neighbors.capacity'
      );
      validateGraphChunkBindingRanges(graph, this.id, this.bindingViews);
    } else {
      validateGraphViewsBelongToGraph(this.id, graph, Object.values(this.bindingViews));
      validateGraphChunkBindingRanges(graph, this.id, this.props.output.status);
    }
    return getSplatClusteringNodes(graph, this.id, this.rowCount, this.props, this.literals);
  }
}
