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
  GPUInvalidStatusPort
} from '../../analysis-core/contracts/status';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../analysis-core/kernels/graph-chunk-dispatch';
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
import {getSplatOverlapNodes, SPLAT_OVERLAP_ROW_STATUS} from './splat-overlap-nodes';
import type {GPUSplatNeighborsPort} from './splat-neighbors-port';
import {snapshotSplatNeighborsPort} from './splat-overlap-neighbor-snapshot';
import {
  snapshotSplatScene,
  validateSplatScene,
  validateSplatWritableStatus,
  type GPUSplatScene
} from './splat-scene';

const OVERLAP_ID = 'gpu-splat-overlap';
const MAXIMUM_REDUCTION_NODES = 4;
const OVERLAP_STATUS_FIELDS = ['candidateOverflow', 'invalidCount'] as const;

/** Largest packed scene, so a 64-slot neighbor or coefficient column fits a 128 MiB binding. */
export const GPU_SPLAT_OVERLAP_MAXIMUM_ROWS = 524288;

/** Float32 words in the parameter view, holding the inclusive minimum overlap. */
export const GPU_SPLAT_OVERLAP_PARAMETER_LENGTH = 1;

/** The unmasked row has an invalid scene value. */
export const GPU_SPLAT_OVERLAP_STATUS_INVALID = SPLAT_OVERLAP_ROW_STATUS.invalid;
/** The scene mask excluded the row. */
export const GPU_SPLAT_OVERLAP_STATUS_MASKED = SPLAT_OVERLAP_ROW_STATUS.masked;
/** The producer flagged truncation or the reported neighbor count exceeds capacity. */
export const GPU_SPLAT_OVERLAP_STATUS_TRUNCATED = SPLAT_OVERLAP_ROW_STATUS.truncated;
/** The neighbor producer excluded the query or could not certify its spatial support. */
export const GPU_SPLAT_OVERLAP_STATUS_INCOMPLETE_NEIGHBORHOOD =
  SPLAT_OVERLAP_ROW_STATUS.incompleteNeighborhood;

/** Per-frame coefficient threshold. */
export type GPUSplatOverlapSettings = {
  /** Count eligible pairs with weights at least this value in [0, 1]. Defaults to 0.5. */
  minimumOverlap?: number;
};

/** Packs the inclusive threshold for a float32 GPUParameterBuffer. */
export function getGPUSplatOverlapParameterValues(
  settings: GPUSplatOverlapSettings = {}
): Float32Array {
  return new Float32Array([resolveMinimumOverlap(OVERLAP_ID, settings)]);
}

function resolveMinimumOverlap(id: string, settings: GPUSplatOverlapSettings): number {
  const minimumOverlap = settings.minimumOverlap ?? 0.5;
  validateFiniteNumber(id, 'minimumOverlap', minimumOverlap, 0, 1);
  return Math.fround(minimumOverlap);
}

/** Required one-row uint32 diagnostics, rewritten on each run. */
export type GPUSplatOverlapStatus = Required<
  Pick<GPUCandidateStatusPort & GPUInvalidStatusPort, (typeof OVERLAP_STATUS_FIELDS)[number]>
>;

/** Caller-owned packed overlap outputs in scene and neighbor-list order. */
export type GPUSplatOverlapOutput = {
  /** Coefficients in [0, 1] in neighbors.indices order. Skipped slots are zero, unresolved pairs are NaN. */
  overlaps: GraphDataView<'float32'>;
  /** Largest eligible coefficient, zero if none, or NaN if any pair in the row is unresolved. */
  maximumOverlaps: GraphDataView<'float32'>;
  /** Row attaining the maximum, with ties picking the smallest row. Missing or unresolved is 0xffffffff. */
  maximumOverlapRows: GraphDataView<'uint32'>;
  /** Sum of resolved eligible coefficients per row. */
  overlapSums: GraphDataView<'float32'>;
  /** Number of resolved eligible coefficients at or above the per-frame minimum, per row. */
  overlapCounts: GraphDataView<'uint32'>;
  /** Per-row bits: 1 invalid, 2 masked, 4 truncated, 8 incomplete neighborhood. */
  rowStatus: GraphDataView<'uint32'>;
  /** candidateOverflow flags truncated or incomplete lists or unresolved pairs. invalidCount counts invalid unmasked rows. */
  status: GPUSplatOverlapStatus;
};

/** Packed scene, neighbor and output ports plus overlap settings. */
export type GPUSplatOverlapProps = GPUSplatOverlapSettings & {
  /** Prefix for graph node IDs and construction errors. */
  id?: string;
  /** Scene in a local Cartesian frame, with single packed columns. */
  scene: GPUSplatScene;
  /** Scene-row neighbor lists, for example from GPUPointCloudNeighborhoods on scene.positions. */
  neighbors: GPUSplatNeighborsPort;
  /** Linear planar scene context with native metric. */
  spatialContext?: GPUSpatialContext;
  /** Optional threshold view, which overrides minimumOverlap. */
  parameters?: GraphDataView<'float32'>;
  /** Whether each coefficient is multiplied by opacity_i * opacity_j. Defaults to 'none'. */
  weightedBy?: 'none' | 'opacity';
  /** Caller-owned result buffers. */
  output: GPUSplatOverlapOutput;
};

const OUTPUT_FIELDS = [
  'overlaps',
  'maximumOverlaps',
  'maximumOverlapRows',
  'overlapSums',
  'overlapCounts',
  'rowStatus'
] as const;

/**
 * Measures redundancy and isolation over supplied Gaussian neighbors. For the mean covariance
 * Σ = (Σ_i + Σ_j)/2 and center difference d = μ_i − μ_j, the coefficient is
 * exp(−dᵀΣ⁻¹d/8) · sqrt(sqrt(det(Σ_i) · det(Σ_j)) / det(Σ)). Opacity weighting multiplies
 * the coefficient by both rows' opacities before computing the row summaries.
 *
 * Per-frame: scene and neighbor contents and the threshold in parameters. Compile-time: id,
 * spatialContext, weightedBy, and scene/neighbor/output view shapes and optional views. The
 * minimumOverlap fallback initializes a graph-owned parameter view. The one-word threshold view uses
 * GPU_SPLAT_OVERLAP_PARAMETER_LENGTH. Squared distances and optional color and class columns
 * do not enter the calculation. Chunked input is unsupported.
 *
 * GPU_SPLAT_OVERLAP_MAXIMUM_ROWS (524288) keeps 64 float32 coefficients per row within 128 MiB.
 * GPU_SPLAT_MAXIMUM_NEIGHBOR_CAPACITY (64) bounds each invocation's list walk.
 * The aligned bindings must also fit the device's storage limit.
 *
 * Invalid and masked rows have zero overlaps and summaries with a missing maximum row. An
 * out-of-range, self, invalid or masked neighbor contributes zero and is excluded from the
 * maximum and threshold count. Unused slots are zero. Invalid and masked bits are exclusive.
 * Counts above capacity or a producer truncation flag independently set the truncated bit.
 * An invalid query or unsupported search extent from the producer sets the incomplete-neighborhood
 * bit. The scalar candidateOverflow is one if any list is truncated or incomplete or any listed
 * eligible pair is unresolved. invalidCount counts invalid unmasked scene rows once. Every
 * supplied output and status is rewritten on each run.
 *
 * Calculations use float32, with determinant scaling for one-sigma lengths from 0.001 to 300
 * scene units, including mixed scales. Thin Gaussians require the float32 subtraction of their
 * centers to preserve separation along their thin axes at the precision needed for the overlap
 * cutoff. Rebase near a local origin where possible.
 * A scaled determinant below the smallest normal float32 makes the pair and row maximum
 * unresolved (NaN). With opacity weighting, a pair with either opacity exactly zero is resolved
 * at zero without evaluating the determinant. The general calculation returns zero for a
 * subnormal largest scale or an overflowing displacement. This contributor evaluates listed
 * pairs without building a neighborhood, merging splats or rendering.
 */
export class GPUSplatOverlap implements GPUCommandNodeProducer {
  /** Contributor ID used for node names and validation. */
  readonly id: string;
  /** Upper bound including all published reduction passes. */
  readonly estimatedCommandNodeCount: number;
  /** Resolved native planar scene context. */
  readonly spatialContext: GPUSpatialContext;
  private readonly rowCount: number;
  private readonly settings: Readonly<GPUSplatOverlapProps>;
  private readonly bindingViews: Record<string, GraphDataView | undefined>;
  private readonly inactiveViews: readonly (GraphDataView | undefined)[];
  private readonly parameterValues: GraphDataView<'float32'> | Float32Array;

  /** Snapshots and validates the layouts and settings. */
  constructor(props: GPUSplatOverlapProps) {
    const fields = captureConstructionFields(props, [
      'id',
      'scene',
      'neighbors',
      'spatialContext',
      'parameters',
      'minimumOverlap',
      'weightedBy',
      'output'
    ]);
    const id = fields.id ?? OVERLAP_ID;
    this.id = id;
    this.spatialContext = resolveGPUSpatialContext(id, fields.spatialContext, {
      coordinateSpaces: ['planar'],
      metrics: ['native']
    });
    validateRequirement(id, fields.scene != null, 'scene must be given');
    const scene = snapshotSplatScene(fields.scene);
    const rowCount = validateSplatScene(id, scene);
    this.rowCount = rowCount;
    validateCapacity(
      id,
      'scene.positions.length',
      rowCount,
      0,
      GPU_SPLAT_OVERLAP_MAXIMUM_ROWS,
      'GPU_SPLAT_OVERLAP_MAXIMUM_ROWS'
    );
    const neighbors = snapshotSplatNeighborsPort(id, fields.neighbors, rowCount, {
      scenePositions: scene.positions
    });

    const {parameters} = fields;
    if (parameters !== undefined) {
      validateSinglePackedView(parameters, ['float32'], `${id} parameters`);
      validateViewLength(id, 'parameters', parameters, GPU_SPLAT_OVERLAP_PARAMETER_LENGTH);
    }
    this.parameterValues = parameters ?? new Float32Array([resolveMinimumOverlap(id, fields)]);
    const weightedBy = fields.weightedBy ?? 'none';
    validateRequirement(
      id,
      weightedBy === 'none' || weightedBy === 'opacity',
      "weightedBy must be 'none' or 'opacity'"
    );

    validateRequirement(id, fields.output != null, 'output must be given');
    const statusFields = fields.output.status;
    validateSplatWritableStatus(id, statusFields, OVERLAP_STATUS_FIELDS);
    const outputFields = captureConstructionFields(fields.output, OUTPUT_FIELDS);
    const status = captureConstructionFields(statusFields, OVERLAP_STATUS_FIELDS);
    const output = Object.freeze({...outputFields, status});
    const layouts = [
      ['output.overlaps', output.overlaps, 'float32', rowCount * neighbors.capacity],
      ['output.maximumOverlaps', output.maximumOverlaps, 'float32', rowCount],
      ['output.maximumOverlapRows', output.maximumOverlapRows, 'uint32', rowCount],
      ['output.overlapSums', output.overlapSums, 'float32', rowCount],
      ['output.overlapCounts', output.overlapCounts, 'uint32', rowCount],
      ['output.rowStatus', output.rowStatus, 'uint32', rowCount],
      ['output.status.candidateOverflow', status.candidateOverflow, 'uint32', 1],
      ['output.status.invalidCount', status.invalidCount, 'uint32', 1]
    ] as const;
    for (const [name, view, format, length] of layouts) {
      validateSinglePackedView(view, [format], `${id} ${name}`);
      validateViewLength(id, name, view, length);
    }
    const outputs = Object.fromEntries(layouts.map(([name, view]) => [name, view]));
    const inputs: Record<string, GraphDataView | undefined> = {
      'scene.positions': scene.positions,
      'scene.scales': scene.scales,
      'scene.rotations': scene.rotations,
      'scene.opacities': scene.opacities,
      'scene.mask': scene.mask,
      'neighbors.indices': neighbors.indices,
      'neighbors.counts': neighbors.counts,
      'neighbors.status': neighbors.status,
      parameters
    };
    validateGraphOutputsDisjointFromInputs(id, outputs, {
      ...inputs,
      'scene.colors': scene.colors,
      'scene.semanticIds': scene.semanticIds,
      'neighbors.squaredDistances': neighbors.squaredDistances
    });
    validateDisjointWritableViews(id, outputs, {separateDispatches: true});
    if (rowCount > 0) {
      validateGraphOutputsDisjointFromInputs(
        id,
        {'output.overlaps': output.overlaps},
        {
          'output.rowStatus': output.rowStatus
        }
      );
      const rowSummaryOutputs = {
        'output.maximumOverlaps': output.maximumOverlaps,
        'output.maximumOverlapRows': output.maximumOverlapRows,
        'output.overlapSums': output.overlapSums
      };
      validateDisjointWritableViews(id, rowSummaryOutputs);
      validateGraphOutputsDisjointFromInputs(
        id,
        {...rowSummaryOutputs, 'output.overlapCounts': output.overlapCounts},
        {'output.rowStatus': output.rowStatus, 'output.overlaps': output.overlaps}
      );
    }
    this.bindingViews = {...inputs, ...outputs};
    this.inactiveViews = [scene.colors, scene.semanticIds, neighbors.squaredDistances];
    this.settings = Object.freeze({
      id,
      scene,
      neighbors,
      weightedBy,
      output
    });
    this.estimatedCommandNodeCount =
      rowCount === 0 ? 2 : 4 + Number(!parameters) + 2 * MAXIMUM_REDUCTION_NODES;
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  /** Declares overlap, row summary and status reduction passes. */
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    validateGraphViewsBelongToGraph(this.id, graph, this.inactiveViews);
    if (this.rowCount === 0) {
      validateGraphViewsBelongToGraph(this.id, graph, Object.values(this.bindingViews));
      validateGraphChunkBindingRanges(graph, this.id, this.settings.output.status);
    } else {
      validateGraphChunkBindingRanges(graph, this.id, this.bindingViews);
      validateGPUStorageBindingByteLength(
        graph.device,
        this.id,
        'status flag scratch',
        this.rowCount * 4,
        'use a smaller packed scene'
      );
    }
    return getSplatOverlapNodes(graph, this.id, this.rowCount, this.settings, this.parameterValues);
  }
}
