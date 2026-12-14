// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {getGraphViewPhysicalBufferIdentity} from '../../analysis-core/graph-support/buffer-identity';
import {
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import {
  captureConstructionFields,
  snapshotConstructionSpatialContext
} from '../../analysis-core/kernels/construction-snapshot';
import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateMaximumCount,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {getSplatRayGridNodes, SPLAT_RAY_GRID_BOX_BYTE_LENGTH} from './splat-ray-grid-nodes';
import {
  validateSplatRayGridPort,
  type GPUSplatRayGridOutput,
  type GPUSplatRayGridPort
} from './splat-ray-grid-port';
import {GPU_SPLAT_MAXIMUM_RAY_SCENE_ROWS} from './splat-ray-walk-nodes';
import {
  snapshotSplatScene,
  validateSplatScene,
  validateSplatWritableStatus,
  type GPUSplatScene
} from './splat-scene';

const RAY_GRID_IDENTIFIER = 'gpu-splat-ray-grid';
const STATUS_FIELDS = [
  'count',
  'requiredCount',
  'overflow',
  'candidateOverflow',
  'invalidCount',
  'unresolvedCount',
  'complete'
] as const;

/** Largest scene with a packed quaternion column that fits in a 128 MiB storage binding. */
export const GPU_SPLAT_RAY_GRID_MAXIMUM_ROW_COUNT = 8388608;
/** Largest pair array and sort column that fit in a 128 MiB storage binding. */
export const GPU_SPLAT_RAY_GRID_MAXIMUM_PAIR_COUNT = 33554432;
/** Largest grid with space for its CSR terminal offset in a 128 MiB storage binding. */
export const GPU_SPLAT_RAY_GRID_MAXIMUM_CELL_COUNT = 33554431;
/** Default per-row limit to prevent a broad support box from consuming the pair capacity. */
export const GPU_SPLAT_RAY_GRID_DEFAULT_MAXIMUM_ROW_CELLS = 4096;
/** Largest per-row limit to bound the pair expansion attributable to any single splat. */
export const GPU_SPLAT_RAY_GRID_MAXIMUM_ROW_CELLS = 65536;

/** Upper bound for the saturated scan, including the published hierarchical scan. */
const SCAN_NODE_ALLOWANCE = 32;
/** Upper bound for one published hierarchical uint32 sum. */
const REDUCTION_NODE_ALLOWANCE = 8;
/** Upper bound for one published stable sort, including radix histogram scans. */
const SORT_NODE_ALLOWANCE = 128;

/**
 * Checks an allocated scene row count against the shared ray query limit before building a grid.
 * The limit applies to all rows in the packed columns, including masked rows. Each query still
 * validates its own shape, traversal limits and device bindings.
 *
 * @param rowCount Number of rows in each packed scene column.
 * @param id Contributor ID for validation errors.
 */
export function validateSplatRayGridQueryCompatibility(
  rowCount: number,
  id: string = RAY_GRID_IDENTIFIER
): void {
  validateCapacity(
    id,
    'scene row count for ray queries',
    rowCount,
    0,
    GPU_SPLAT_MAXIMUM_RAY_SCENE_ROWS,
    'GPU_SPLAT_MAXIMUM_RAY_SCENE_ROWS'
  );
}

/** Inputs, settings and caller-owned output views of {@link GPUSplatRayGrid}. */
export type GPUSplatRayGridProps = {
  /** Packed scene; column contents are per-frame. */
  scene: GPUSplatScene;
  /** Compile-time grid cell counts along x, y and z. */
  dimensions: GPUSplatRayGridPort['dimensions'];
  /** Per-frame origin, cell edge and support sigma packed by `getGPUSplatRayGridParameterValues`. */
  parameters: GraphDataView<'float32'>;
  /** Caller-owned grid lists and status views. */
  output: GPUSplatRayGridOutput;
  /** Compile-time cap on the clipped box's cell count per scene row. Default 4096. */
  maximumRowCells?: number;
  /** Compile-time declaration of local Cartesian scene coordinates. */
  spatialContext?: GPUSpatialContext;
  /** Compile-time command ID prefix. */
  id?: string;
};

/**
 * Builds CSR cell lists for arbitrary ray queries in a local Cartesian scene frame.
 * For each Gaussian with scene covariance `Sigma = R diag(scale²) Rᵀ`, it bins the
 * support box `centre ± supportSigma * sqrt(Sigma_kk)` on each axis `k`, using float32.
 * Cells use x-fastest order. Each cell lists its intersecting support boxes in ascending
 * scene row order. Only `sceneRows[0 .. status.count)` is live.
 *
 * Per-frame: contents of `scene` and `parameters` (origin, cell edge, support sigma).
 * Compile-time: packed scene shape and bindings, `dimensions`, output and status bindings,
 * pair capacity (`output.sceneRows.length`), `maximumRowCells`, `spatialContext` and `id`.
 * The parameter view has `GPU_SPLAT_RAY_GRID_PARAMETER_LENGTH` (8) float32 words.
 * `GPU_SPLAT_RAY_DEFAULT_SUPPORT_SIGMA` (3.33) is the packer's default support multiplier.
 *
 * Limits: `GPU_SPLAT_MAXIMUM_VOXEL_AXIS_CELLS` (8192) keeps cell boundaries within the
 * exactly representable integer range in float32. The port's `GPU_SPLAT_MAXIMUM_VOXEL_CELLS`
 * (33,554,432) fits a uint32 column in 128 MiB. This builder's stricter
 * `GPU_SPLAT_RAY_GRID_MAXIMUM_CELL_COUNT` (33,554,431) also allows for the terminal CSR offset.
 * `GPU_SPLAT_RAY_GRID_MAXIMUM_ROW_COUNT` (8,388,608) and
 * `GPU_SPLAT_RAY_GRID_MAXIMUM_PAIR_COUNT` (33,554,432) bound the packed quaternion and
 * pair columns to 128 MiB each. `GPU_SPLAT_RAY_GRID_MAXIMUM_ROW_CELLS` (65,536) bounds
 * expansion attributable to one splat. The default per-row cap is 4096.
 * `GPU_MAXIMUM_COMMAND_NODE_COUNT` (32,768) bounds graph creation. Aligned bindings and scratch
 * must also fit the device.
 * Raycast, LiDAR, sky-view factor and solar exposure share the lower
 * `GPU_SPLAT_MAXIMUM_RAY_SCENE_ROWS` limit (2,097,152) for packed scene scratch. The limit
 * counts allocated rows regardless of the mask or pair capacity. Call
 * `validateSplatRayGridQueryCompatibility(scene.positions.length)` before building for these queries.
 *
 * Every supplied status word is rewritten. `count` is the number of pairs written;
 * `requiredCount` is the accepted pair count after the per-row cap and before final capacity
 * clipping, saturated at 4,294,967,295. `overflow` indicates clipping. The retained prefix is chosen
 * by ascending scene row, then ascending cell index. `candidateOverflow` indicates unusable
 * settings or loss of entire support boxes at the per-row cap or beyond the float32 range.
 * Optional `unresolvedCount` counts the rows lost to those two box conditions.
 * Optional `complete` certifies that the lists cover all valid unmasked rows within the grid
 * with usable settings and without candidate or pair loss. Optional `invalidCount` counts
 * invalid unmasked rows. Invalid and masked rows contribute no pairs. An unusable parameter
 * frame yields empty lists with `candidateOverflow = 1`.
 *
 * This contributor accepts a single packed view per column. Recenter distant coordinates
 * with `GPUSplatTransform` to preserve float32 precision. The lists contain geometric candidates
 * for a later ray query, which performs intersection and opacity evaluation.
 */
export class GPUSplatRayGrid implements GPUCommandNodeProducer {
  /** Graph node ID prefix. */
  readonly id: string;
  /** Upper bound on the number of graph nodes declared by this contributor. */
  readonly estimatedCommandNodeCount: number;
  /** Resolved local Cartesian spatial context. */
  readonly spatialContext: GPUSpatialContext;
  private readonly scene: Readonly<GPUSplatScene>;
  private readonly rayGrid: GPUSplatRayGridPort & Pick<GPUSplatRayGridProps['output'], 'status'>;
  private readonly cellCount: number;
  private readonly maximumRowCells: number;
  private readonly workingPairCount: number;

  /** Snapshots and validates the view shapes and settings that determine GPU work. */
  constructor(sourceProps: GPUSplatRayGridProps) {
    const props = captureConstructionFields(sourceProps, [
      'id',
      'scene',
      'dimensions',
      'parameters',
      'output',
      'maximumRowCells',
      'spatialContext'
    ]);
    const id = props.id ?? RAY_GRID_IDENTIFIER;
    this.id = id;
    validateRequirement(id, Boolean(props.scene), 'scene must be given');
    this.scene = snapshotSplatScene(props.scene);
    const rowCount = validateSplatScene(id, this.scene);
    validateCapacity(
      id,
      'scene rowCount',
      rowCount,
      0,
      GPU_SPLAT_RAY_GRID_MAXIMUM_ROW_COUNT,
      'GPU_SPLAT_RAY_GRID_MAXIMUM_ROW_COUNT'
    );
    this.spatialContext = snapshotConstructionSpatialContext(
      resolveGPUSpatialContext(id, props.spatialContext, {
        coordinateSpaces: ['planar'],
        metrics: ['native'],
        measure: 'distance'
      })
    );
    this.maximumRowCells = props.maximumRowCells ?? GPU_SPLAT_RAY_GRID_DEFAULT_MAXIMUM_ROW_CELLS;
    validateCapacity(
      id,
      'maximumRowCells',
      this.maximumRowCells,
      0,
      GPU_SPLAT_RAY_GRID_MAXIMUM_ROW_CELLS,
      'GPU_SPLAT_RAY_GRID_MAXIMUM_ROW_CELLS'
    );
    validateRequirement(id, props.dimensions?.length === 3, 'dimensions must have 3 axes');
    const [columns, rows, layers] = props.dimensions;
    const dimensions = Object.freeze([columns, rows, layers] as const);

    validateRequirement(id, Boolean(props.output), 'output must be given');
    const output = captureConstructionFields(props.output, ['cellOffsets', 'sceneRows', 'status']);
    validateSplatWritableStatus(id, output.status, STATUS_FIELDS);
    const status = captureConstructionFields(output.status, STATUS_FIELDS);
    validateRequirement(
      id,
      Boolean(status.candidateOverflow),
      'output.status.candidateOverflow must be given'
    );
    this.rayGrid = Object.freeze({
      ...output,
      status,
      dimensions,
      rowCount,
      parameters: props.parameters
    });
    this.cellCount = validateSplatRayGridPort(id, this.rayGrid);
    validateMaximumCount(
      id,
      'dimensions cell count',
      this.cellCount,
      GPU_SPLAT_RAY_GRID_MAXIMUM_CELL_COUNT,
      'GPU_SPLAT_RAY_GRID_MAXIMUM_CELL_COUNT'
    );
    const pairCapacity = output.sceneRows.length;
    validateCapacity(
      id,
      'output.sceneRows.length',
      pairCapacity,
      0,
      GPU_SPLAT_RAY_GRID_MAXIMUM_PAIR_COUNT,
      'GPU_SPLAT_RAY_GRID_MAXIMUM_PAIR_COUNT'
    );

    const outputs = this.getOutputViews();
    validateGraphOutputsDisjointFromInputs(id, outputs, {
      'scene.positions': this.scene.positions,
      'scene.scales': this.scene.scales,
      'scene.rotations': this.scene.rotations,
      'scene.opacities': this.scene.opacities,
      'scene.colors': this.scene.colors,
      'scene.semanticIds': this.scene.semanticIds,
      'scene.mask': this.scene.mask,
      parameters: props.parameters
    });
    const outputBuffers = new Map<unknown, string>();
    for (const [name, view] of Object.entries(outputs)) {
      if (!view) continue;
      const buffer = getGraphViewPhysicalBufferIdentity(view);
      const previous = outputBuffers.get(buffer);
      validateRequirement(
        id,
        previous === undefined,
        `${name} must use a separate output buffer from ${previous}`
      );
      outputBuffers.set(buffer, name);
    }

    this.workingPairCount = Math.min(
      pairCapacity,
      rowCount * Math.min(this.maximumRowCells, this.cellCount)
    );
    this.estimatedCommandNodeCount =
      rowCount === 0
        ? 2
        : 3 +
          SCAN_NODE_ALLOWANCE +
          REDUCTION_NODE_ALLOWANCE +
          (status.invalidCount ? REDUCTION_NODE_ALLOWANCE : 0) +
          (this.workingPairCount > 0 ? 3 + SORT_NODE_ALLOWANCE : 1);
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  /** The cell lists, status and frozen grid shape to pass to ray queries. */
  get port(): GPUSplatRayGridPort & Pick<GPUSplatRayGridProps['output'], 'status'> {
    return this.rayGrid;
  }

  /** Declares ray grid computation on the graph that owns the supplied views. */
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, rayGrid, scene} = this;
    const hasSceneRows = rayGrid.rowCount > 0;
    const hasPairWork = this.workingPairCount > 0;
    validateGraphViewsBelongToGraph(id, graph, [
      scene.colors,
      scene.semanticIds,
      ...(hasSceneRows
        ? []
        : [scene.positions, scene.scales, scene.rotations, scene.opacities, scene.mask]),
      hasPairWork ? undefined : rayGrid.sceneRows
    ]);
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      'row box scratch',
      rayGrid.rowCount * SPLAT_RAY_GRID_BOX_BYTE_LENGTH,
      'reduce scene rowCount'
    );
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      'pair scratch',
      this.workingPairCount * Uint32Array.BYTES_PER_ELEMENT,
      'reduce output.sceneRows.length'
    );
    validateGraphChunkBindingRanges(graph, id, {
      'scene.positions': hasSceneRows ? scene.positions : undefined,
      'scene.scales': hasSceneRows ? scene.scales : undefined,
      'scene.rotations': hasSceneRows ? scene.rotations : undefined,
      'scene.opacities': hasSceneRows ? scene.opacities : undefined,
      'scene.mask': hasSceneRows ? scene.mask : undefined,
      parameters: rayGrid.parameters,
      ...this.getOutputViews(),
      'output.sceneRows': hasPairWork ? rayGrid.sceneRows : undefined
    });
    return getSplatRayGridNodes(graph, {
      id,
      rayGrid,
      scene,
      cellCount: this.cellCount,
      maximumRowCells: this.maximumRowCells,
      workingPairCount: this.workingPairCount
    });
  }

  private getOutputViews() {
    const {cellOffsets, sceneRows, status} = this.rayGrid;
    return {
      'output.cellOffsets': cellOffsets,
      'output.sceneRows': sceneRows,
      'output.status.count': status.count,
      'output.status.requiredCount': status.requiredCount,
      'output.status.overflow': status.overflow,
      'output.status.candidateOverflow': status.candidateOverflow,
      'output.status.invalidCount': status.invalidCount,
      'output.status.unresolvedCount': status.unresolvedCount,
      'output.status.complete': status.complete
    };
  }
}
