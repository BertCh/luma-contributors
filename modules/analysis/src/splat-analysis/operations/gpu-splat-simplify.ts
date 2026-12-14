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
  GPUBoundedResultStatusPort,
  GPUStatusScalar
} from '../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  snapshotConstructionSpatialContext
} from '../../analysis-core/kernels/construction-snapshot';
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
import {
  GPU_SPLAT_VOXEL_MERGE_DEFAULT_MINIMUM_SCALE,
  GPU_SPLAT_VOXEL_MERGE_FLAGS
} from './gpu-splat-voxel-merge';
import {snapshotSplatInputStatus} from './splat-frame-port';
import {
  snapshotSplatScene,
  validateSplatScene,
  validateSplatWritableStatus,
  type GPUSplatScene
} from './splat-scene';
import {SIMPLIFY_FIT_WORDS} from './splat-simplify-fit';
import {MERGE_WEIGHT_STRIDE} from './splat-voxel-merge-nodes';
import {getSplatSimplifyNodes} from './splat-simplify-nodes';
import {validateSplatVoxelGrid, type GPUSplatVoxelGrid} from './splat-voxel-grid';

const IDENTIFIER = 'gpu-splat-simplify';
const MINIMUM_NORMAL_FLOAT = 2 ** -126;
const MAXIMUM_FINITE_FLOAT = Math.fround(3.4028234663852886e38);

// Two uint32 sorts (at most eight digits each), two hierarchical scans and local kernels.
const SORT_NODE_ALLOWANCE = 128;
const SCAN_NODE_ALLOWANCE = 16;

/** Six float32 words: grid origin xyz, cell size, minimumScale and maximumMergedScale. */
export const GPU_SPLAT_SIMPLIFY_PARAMETER_LENGTH = 6;

/** Bounds sort, scan and row-proportional fit scratch to core WebGPU storage sizes. */
export const GPU_SPLAT_SIMPLIFY_MAXIMUM_SCENE_ROWS = 1048576;

/** Bounds each compact output column to at most 16 MiB. */
export const GPU_SPLAT_SIMPLIFY_MAXIMUM_OUTPUT_CAPACITY = 1048576;

/** Bounds the serial moment and colour passes for one equal-key group. */
export const GPU_SPLAT_SIMPLIFY_MAXIMUM_ROWS_PER_GROUP = 4096;

/** Default largest eligible group, in input rows. */
export const GPU_SPLAT_SIMPLIFY_DEFAULT_ROWS_PER_GROUP = 1024;

/** Bounds equal-width colour quantization to eight bits per RGBA channel. */
export const GPU_SPLAT_SIMPLIFY_MAXIMUM_COLOR_LEVELS = 256;

/** Bounds normal quantization to eight bits per cube-face coordinate. */
export const GPU_SPLAT_SIMPLIFY_MAXIMUM_NORMAL_LEVELS = 256;

/** Two uint32 key words leave 62 payload bits after reserving two row-classification bits. */
export const GPU_SPLAT_SIMPLIFY_MAXIMUM_KEY_BITS = 62;

/** Compact row diagnostic bits, with the same moment diagnostics as GPUSplatVoxelMerge. */
export const GPU_SPLAT_SIMPLIFY_FLAGS = Object.freeze({
  ...GPU_SPLAT_VOXEL_MERGE_FLAGS
});

/** Compile-time selection of one or more built-in key parts. */
export type GPUSplatSimplifyKey = {
  /** X-fastest cell index of the centre in this fixed-dimension, per-frame-affine grid. */
  voxel?: GPUSplatVoxelGrid;
  /** Equal-width bins per RGBA channel in [0, 1], with clamping at the endpoints. */
  colorLevels?: number;
  /** Equal-width bins per coordinate of an unoriented shortest-axis cube face. */
  normalLevels?: number;
  /** Include the full uint32 class, including the no-class value when present. */
  semanticClass?: boolean;
};

/** Per-frame scale settings, in scene units. */
export type GPUSplatSimplifySettings = {
  /** Positive floor applied to fitted scales. Defaults to 1e-6. */
  minimumScale?: number;
  /** A fit with a largest scale above this limit passes through its source rows. Defaults to float32 max. */
  maximumMergedScale?: number;
};

/** One-row uint32 diagnostics, rewritten on each submission. */
export type GPUSplatSimplifyStatus = Required<
  Pick<
    GPUBoundedResultStatusPort,
    'count' | 'requiredCount' | 'overflow' | 'candidateOverflow' | 'invalidCount' | 'approximation'
  >
> &
  Pick<GPUBoundedResultStatusPort, 'complete'> & {
    /** Optional count of rows skipped by scene.mask before geometry validation. */
    maskedCount?: GPUStatusScalar;
  };

/**
 * Upstream label diagnostics, for example the corresponding words of GPUSplatClustering.status.
 * Loss is present when candidateOverflow or iterationLimitReached is nonzero, or converged is
 * anything other than one. A supplied complete certificate reports loss when it is zero.
 */
export type GPUSplatSimplifyGroupStatus = Required<
  Pick<GPUBoundedResultStatusPort, 'candidateOverflow' | 'converged' | 'iterationLimitReached'>
> &
  Pick<GPUBoundedResultStatusPort, 'complete'>;

/** Caller-owned compact columns. Only the prefix of length status.count is live. */
export type GPUSplatSimplifyOutput = {
  /** Fitted or pass-through centres, with NaN in all three components of each inactive row. */
  positions: GPUSplatScene['positions'];
  /** Fitted scales sorted by eigenvalue, or original scales on the pass-through path. */
  scales: GPUSplatScene['scales'];
  /** Fitted unit quaternions with nonnegative w, or original quaternions on the pass-through path. */
  rotations: GPUSplatScene['rotations'];
  /** Fitted mass divided by output volume, clamped to one, or original opacity. */
  opacities: GPUSplatScene['opacities'];
  /** Matched RGBA in the input format, required exactly when scene.colors is present. */
  colors?: GPUSplatScene['colors'];
  /** Class of the heaviest source or copied row, required exactly when scene.semanticIds is present. */
  semanticIds?: GraphDataView<'uint32'>;
  /** Full-capacity scene mask, one on the live prefix and zero in the tail on every run. */
  mask: GraphDataView<'uint32'>;
  /**
   * Number of represented source rows per live output row. One for a pass-through row.
   * Use as weights for an explicitly weighted measure of the representatives. These counts
   * alone cannot recover arbitrary statistics over the original shapes.
   */
  sourceCounts: GraphDataView<'uint32'>;
  /** Per-row GPU_SPLAT_SIMPLIFY_FLAGS bits. Zero for a pass-through row. */
  rowStatus: GraphDataView<'uint32'>;
  /** Optional input-to-output map. Invalid, masked and capacity-dropped rows get 0xffffffff. */
  outputRows?: GraphDataView<'uint32'>;
  /** Compact cardinality and fit diagnostics. */
  status: GPUSplatSimplifyStatus;
};

/** A packed input scene, one grouping rule, and caller-owned compact output views. */
export type GPUSplatSimplifyProps = GPUSplatSimplifySettings & {
  /** Node ID prefix. */
  id?: string;
  /** Single packed local Cartesian scene, with optional mask, colours and semantic class. */
  scene: GPUSplatScene;
  /** Six packed float32 words produced by getGPUSplatSimplifyParameterValues. */
  parameters?: GraphDataView<'float32'>;
  /** Local planar Cartesian spatial context using native length units. */
  spatialContext?: GPUSpatialContext;
  /** Available compact rows, including zero for counts only. */
  outputCapacity: number;
  /** Groups larger than this bound pass through in full. Defaults to 1024. */
  maximumRowsPerGroup?: number;
  /** Caller-owned output views. */
  output: GPUSplatSimplifyOutput;
} & (
    | {
        /** Caller labels, including 0xffffffff for rows to copy individually. */
        groupIds: GraphDataView<'uint32'>;
        /** Optional convergence and candidate-loss evidence belonging to groupIds. */
        groupStatus?: GPUSplatSimplifyGroupStatus;
        key?: never;
      }
    | {
        groupIds?: never;
        groupStatus?: never;
        /** Built-in key parts, all of which must match. */
        key: GPUSplatSimplifyKey;
      }
  );

/** Packs the per-frame scale bounds and optional voxel affine for a GPUParameterBuffer. */
export function getGPUSplatSimplifyParameterValues(
  settings: GPUSplatSimplifySettings = {},
  voxel?: GPUSplatVoxelGrid
): Float32Array {
  if (voxel) validateSplatVoxelGrid(IDENTIFIER, voxel);
  return packParameters(IDENTIFIER, settings, voxel);
}

function packParameters(
  id: string,
  {
    minimumScale = GPU_SPLAT_VOXEL_MERGE_DEFAULT_MINIMUM_SCALE,
    maximumMergedScale = MAXIMUM_FINITE_FLOAT
  }: GPUSplatSimplifySettings,
  voxel?: GPUSplatVoxelGrid
): Float32Array {
  const cellSize = voxel?.cellSize ?? 1;
  validateFiniteNumber(id, 'minimumScale', minimumScale, MINIMUM_NORMAL_FLOAT);
  validateFiniteNumber(id, 'maximumMergedScale', maximumMergedScale, MINIMUM_NORMAL_FLOAT);
  validateRequirement(
    id,
    Math.fround(minimumScale) <= Math.fround(maximumMergedScale),
    'maximumMergedScale must be at least minimumScale in float32'
  );
  return new Float32Array([
    ...(voxel?.origin ?? [0, 0, 0]),
    cellSize,
    minimumScale,
    maximumMergedScale
  ]);
}

const OUTPUT_NAMES = [
  'positions',
  'scales',
  'rotations',
  'opacities',
  'colors',
  'semanticIds',
  'mask',
  'sourceCounts',
  'rowStatus',
  'outputRows'
] as const satisfies readonly (keyof GPUSplatSimplifyOutput)[];
const OUTPUT_FORMATS = {
  positions: ['float32x3'],
  scales: ['float32x3'],
  rotations: ['float32x4'],
  opacities: ['float32'],
  colors: ['float32x4', 'unorm8x4'],
  semanticIds: ['uint32'],
  mask: ['uint32'],
  sourceCounts: ['uint32'],
  rowStatus: ['uint32'],
  outputRows: ['uint32']
} as const satisfies Record<(typeof OUTPUT_NAMES)[number], readonly string[]>;
const STATUS_NAMES = [
  'count',
  'requiredCount',
  'overflow',
  'candidateOverflow',
  'invalidCount',
  'approximation',
  'complete',
  'maskedCount'
] as const;
const GROUP_STATUS_NAMES = [
  'candidateOverflow',
  'converged',
  'iterationLimitReached'
] as const satisfies readonly (keyof GPUSplatSimplifyGroupStatus)[];
const GROUP_STATUS_LOSS_FIELDS = [...GROUP_STATUS_NAMES, 'complete'] as const;

/**
 * Simplifies a scene by merging equal-key Gaussians into moment-matched Gaussians. With
 * w = opacity × scaleX × scaleY × scaleZ, the fitted mean is sum(w × position) / sum(w),
 * and covariance is sum(w × (sourceCovariance + outer(position - mean))) / sum(w).
 * The eigensystem gives scales and orientation; opacity is min(1, sum(w) / fittedVolume).
 * RGBA uses the same weights, and the class comes from the largest exact product of the input
 * words (ties by row). Positive-mass groups use that source as their coordinate origin.
 *
 * Compile-time: id, spatialContext, outputCapacity, maximumRowsPerGroup, view identities, formats
 * and lengths, and the selected key parts, bin counts and voxel dimensions. Supply either groupIds
 * or at least one part of key. Each built-in part must agree: voxel uses ceil(log2(cellCount))
 * bits, colour uses 4 × ceil(log2(colorLevels)), normal uses 2 + 2 × ceil(log2(normalLevels)),
 * and semantic class uses 32 bits. Normal bins canonicalize the dominant absolute axis (ties x,
 * then y, then z) to the positive cube face, project by dividing by that absolute component, then
 * quantize the other two coordinates on [-1, 1].
 *
 * Per-frame: scene, groupIds and groupStatus contents, voxel origin and cellSize, minimumScale and
 * maximumMergedScale. Pack the numeric settings into parameters to update them without rebuilding.
 * The grid cell size must be positive and normal in float32.
 * Construction values are uploaded as parameter data when the view is omitted. Use local Cartesian coordinates
 * in one length unit and localize distant origins with GPUSplatTransform. Fitting is float32.
 * Fitted quaternions are re-encoded in float32, even for identical source shapes. A very thin axis
 * can shift if the new words lose an exact cancellation in the source quaternion.
 *
 * Equal-key groups are emitted in ascending key order (voxel, normal, RGBA, class), interleaving
 * rejected groups as their original rows in input order. Singletons are copied bit-for-bit.
 * Unlabelled (0xffffffff), outside-grid and nonfinite-colour-key rows follow the keyed groups in
 * input order, copied bit-for-bit. A group passes through when the largest fitted scale after
 * flooring exceeds maximumMergedScale, the fit is unrepresentable, or the fitted least variance
 * falls below the source variances' weighted lower bound beyond float32 roundoff. All-zero mass groups use
 * equal weights and emit zero opacity. Masked and invalid geometry rows are excluded, counted in
 * optional status.maskedCount and status.invalidCount respectively.
 *
 * Limits: GPU_SPLAT_SIMPLIFY_MAXIMUM_SCENE_ROWS (1,048,576) bounds sort and scan scratch,
 * GPU_SPLAT_SIMPLIFY_MAXIMUM_OUTPUT_CAPACITY (1,048,576) bounds output bindings, and
 * GPU_SPLAT_SIMPLIFY_MAXIMUM_ROWS_PER_GROUP (4096) bounds serial fits. Larger groups pass through
 * and set candidateOverflow. Incomplete groupStatus also sets candidateOverflow and approximation
 * while preserving the result built from the supplied labels. GPU_SPLAT_SIMPLIFY_MAXIMUM_COLOR_LEVELS and
 * GPU_SPLAT_SIMPLIFY_MAXIMUM_NORMAL_LEVELS (256 each) bound component bin widths.
 * GPU_SPLAT_SIMPLIFY_MAXIMUM_KEY_BITS (62) bounds the combined key after classification bits.
 * The voxel shares GPU_SPLAT_MAXIMUM_VOXEL_AXIS_CELLS (8192), for exact cell coordinates, and
 * GPU_SPLAT_MAXIMUM_VOXEL_CELLS (33,554,432), for the grid cell address range. Storage and allocation limits also depend on the device.
 * The node estimate is checked against the shared GPU_MAXIMUM_COMMAND_NODE_COUNT (32,768).
 *
 * status.requiredCount is the compact cardinality for the supplied keys before truncation,
 * status.count is the written prefix and status.overflow indicates dropped rows.
 * status.approximation reports candidate loss,
 * malformed frame settings, unusable key/fit arithmetic or any moment diagnostic flag (opacity
 * saturation, scale flooring, equal weighting of a zero-mass group, numerical loss, or a colour
 * approximation). Malformed raw frame settings cause otherwise eligible rows to pass through. Optional
 * status.complete certifies no supplied label loss, fitting approximation or output truncation.
 * All status scalars, outputRows and the full-capacity output mask are rewritten on every run.
 * Inactive positions are NaN, so the full positions view can feed GPUPointCloudNeighborhoods.
 * Pass output directly as a scene, including its mask. Each eligible representative counts once
 * in downstream scene statistics. Retain the producer's loss and approximation evidence when
 * reporting a statistic about the original population. Unmapped inputs receive 0xffffffff.
 * There is no rendering, neighbour search, chunked scene support or hierarchical level-of-detail
 * management.
 */
export class GPUSplatSimplify implements GPUCommandNodeProducer {
  /** Node ID prefix. */
  readonly id: string;
  /** Resolved native planar Cartesian context. */
  readonly spatialContext: GPUSpatialContext;
  /** Upper bound on declared nodes, including sort and scan expansion. */
  readonly estimatedCommandNodeCount: number;

  private readonly scene: GPUSplatScene;
  private readonly key: GPUSplatSimplifyKey;
  private readonly groupIds?: GraphDataView<'uint32'>;
  private readonly groupStatus?: GPUSplatSimplifyGroupStatus;
  private readonly parameters?: GraphDataView<'float32'>;
  private readonly initialValues: Float32Array;
  private readonly output: GPUSplatSimplifyOutput;
  private readonly maximumOutputRows: number;
  private readonly maximumRowsPerGroup: number;
  private readonly voxelBits: number;
  private readonly bindingViews: Readonly<Record<string, GraphDataView | undefined>>;
  private readonly graphViews: Readonly<Record<string, GraphDataView | undefined>>;

  /** Snapshots compile-time settings and validates columns, key space, capacities and coordinates. */
  constructor(props: GPUSplatSimplifyProps) {
    const {
      id = IDENTIFIER,
      scene,
      key,
      groupIds,
      groupStatus,
      parameters,
      minimumScale,
      maximumMergedScale,
      output,
      outputCapacity,
      spatialContext,
      maximumRowsPerGroup = GPU_SPLAT_SIMPLIFY_DEFAULT_ROWS_PER_GROUP
    } = captureConstructionFields(props, [
      'id',
      'scene',
      'key',
      'groupIds',
      'groupStatus',
      'parameters',
      'minimumScale',
      'maximumMergedScale',
      'output',
      'outputCapacity',
      'spatialContext',
      'maximumRowsPerGroup'
    ]);
    this.id = id;
    this.spatialContext = snapshotConstructionSpatialContext(
      resolveGPUSpatialContext(id, spatialContext, {
        coordinateSpaces: ['planar'],
        metrics: ['native']
      })
    );
    validateRequirement(
      id,
      (groupIds != null) !== (key != null),
      'supply exactly one of groupIds and key'
    );
    if (groupStatus !== undefined) {
      validateRequirement(id, groupIds != null, 'groupStatus requires groupIds');
      const status = snapshotSplatInputStatus(
        id,
        'groupStatus',
        groupStatus,
        GROUP_STATUS_LOSS_FIELDS
      );
      for (const name of GROUP_STATUS_NAMES) {
        validateRequirement(id, status[name] != null, `groupStatus.${name} must be given`);
      }
      this.groupStatus = status as GPUSplatSimplifyGroupStatus;
    }
    const {voxel, colorLevels, normalLevels, semanticClass} = captureConstructionFields(key ?? {}, [
      'voxel',
      'colorLevels',
      'normalLevels',
      'semanticClass'
    ]);
    validateRequirement(
      id,
      groupIds != null ||
        voxel != null ||
        colorLevels !== undefined ||
        normalLevels !== undefined ||
        semanticClass === true,
      'key must select voxel, colorLevels, normalLevels or semanticClass'
    );
    validateRequirement(
      id,
      semanticClass === undefined || typeof semanticClass === 'boolean',
      'key.semanticClass must be boolean'
    );
    const grid =
      voxel == null
        ? undefined
        : Object.freeze({
            origin: voxel.origin && ([...voxel.origin] as GPUSplatVoxelGrid['origin']),
            cellSize: voxel.cellSize,
            dimensions:
              voxel.dimensions && ([...voxel.dimensions] as GPUSplatVoxelGrid['dimensions'])
          });
    this.voxelBits = grid ? Math.ceil(Math.log2(validateSplatVoxelGrid(id, grid))) : 0;
    if (colorLevels !== undefined) {
      validateCapacity(
        id,
        'key.colorLevels',
        colorLevels,
        1,
        GPU_SPLAT_SIMPLIFY_MAXIMUM_COLOR_LEVELS,
        'GPU_SPLAT_SIMPLIFY_MAXIMUM_COLOR_LEVELS'
      );
    }
    if (normalLevels !== undefined) {
      validateCapacity(
        id,
        'key.normalLevels',
        normalLevels,
        1,
        GPU_SPLAT_SIMPLIFY_MAXIMUM_NORMAL_LEVELS,
        'GPU_SPLAT_SIMPLIFY_MAXIMUM_NORMAL_LEVELS'
      );
    }
    validateCapacity(
      id,
      'key combined bit count',
      this.voxelBits +
        (colorLevels === undefined ? 0 : 4 * Math.ceil(Math.log2(colorLevels))) +
        (normalLevels === undefined ? 0 : 2 + 2 * Math.ceil(Math.log2(normalLevels))) +
        (semanticClass ? 32 : 0),
      0,
      GPU_SPLAT_SIMPLIFY_MAXIMUM_KEY_BITS,
      'GPU_SPLAT_SIMPLIFY_MAXIMUM_KEY_BITS'
    );
    this.key = {voxel: grid, colorLevels, normalLevels, semanticClass};
    this.groupIds = groupIds ?? undefined;
    this.parameters = parameters;
    this.initialValues = packParameters(id, {minimumScale, maximumMergedScale}, grid);

    validateRequirement(id, scene != null, 'scene must be given');
    this.scene = snapshotSplatScene(scene);
    const rowCount = validateSplatScene(id, this.scene, {
      colors: colorLevels !== undefined,
      semanticIds: semanticClass
    });
    validateCapacity(
      id,
      'scene row count',
      rowCount,
      0,
      GPU_SPLAT_SIMPLIFY_MAXIMUM_SCENE_ROWS,
      'GPU_SPLAT_SIMPLIFY_MAXIMUM_SCENE_ROWS'
    );
    validateCapacity(
      id,
      'outputCapacity',
      outputCapacity,
      0,
      GPU_SPLAT_SIMPLIFY_MAXIMUM_OUTPUT_CAPACITY,
      'GPU_SPLAT_SIMPLIFY_MAXIMUM_OUTPUT_CAPACITY'
    );
    validateCapacity(
      id,
      'maximumRowsPerGroup',
      maximumRowsPerGroup,
      1,
      GPU_SPLAT_SIMPLIFY_MAXIMUM_ROWS_PER_GROUP,
      'GPU_SPLAT_SIMPLIFY_MAXIMUM_ROWS_PER_GROUP'
    );
    if (groupIds != null) {
      validateSinglePackedView(groupIds, ['uint32'], `${id} groupIds`);
      validateViewLength(id, 'groupIds', groupIds, rowCount);
    }
    if (parameters !== undefined) {
      validateSinglePackedView(parameters, ['float32'], `${id} parameters`);
      validateViewLength(id, 'parameters', parameters, GPU_SPLAT_SIMPLIFY_PARAMETER_LENGTH);
    }
    this.maximumOutputRows = Math.min(rowCount, outputCapacity);
    this.maximumRowsPerGroup = maximumRowsPerGroup;
    this.estimatedCommandNodeCount =
      rowCount > 0 ? 20 + 2 * SORT_NODE_ALLOWANCE + 2 * SCAN_NODE_ALLOWANCE : 5;
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);

    validateRequirement(id, output != null, 'output must be given');
    const fields = captureConstructionFields(output, [...OUTPUT_NAMES, 'status']);
    validateSplatWritableStatus(id, fields.status, STATUS_NAMES);
    const status = captureConstructionFields(fields.status, STATUS_NAMES);
    const outputs: Record<string, GraphDataView> = {};
    for (const name of OUTPUT_NAMES) {
      const view = fields[name];
      if (name === 'colors' || name === 'semanticIds') {
        validateRequirement(
          id,
          view?.format === this.scene[name]?.format,
          `output.${name} must match the presence and format of scene.${name}`
        );
      }
      if (
        view === undefined &&
        (name === 'colors' || name === 'semanticIds' || name === 'outputRows')
      ) {
        continue;
      }
      const path = `output.${name}`;
      validateRequirement(id, view != null, `${path} must be given`);
      validateSinglePackedView(view, OUTPUT_FORMATS[name], `${id} ${path}`);
      validateViewLength(id, path, view, name === 'outputRows' ? rowCount : outputCapacity);
      outputs[path] = view;
    }
    for (const name of STATUS_NAMES) {
      const view = status[name];
      if ((name === 'complete' || name === 'maskedCount') && view === undefined) continue;
      const path = `output.status.${name}`;
      validateRequirement(id, view != null, `${path} must be given`);
      validateSinglePackedView(view, ['uint32'], `${id} ${path}`);
      validateViewLength(id, path, view, 1);
      outputs[path] = view;
    }
    const sceneViews = Object.fromEntries(
      Object.entries(this.scene).map(([name, view]) => [`scene.${name}`, view])
    );
    const groupStatusViews = Object.fromEntries(
      Object.entries(this.groupStatus ?? {}).map(([name, view]) => [`groupStatus.${name}`, view])
    );
    const inputs = {...sceneViews, ...groupStatusViews, groupIds, parameters};
    validateGraphOutputsDisjointFromInputs(id, outputs, inputs);
    const seen: Record<string, GraphDataView> = {};
    for (const [name, view] of Object.entries(outputs)) {
      validateGraphOutputsDisjointFromInputs(id, {[name]: view}, seen);
      seen[name] = view;
    }
    this.output = {...fields, status};
    this.graphViews = {...inputs, ...outputs};
    const hasInputs = rowCount > 0;
    const canPublish = this.maximumOutputRows > 0;
    this.bindingViews = {
      ...(hasInputs ? sceneViews : {}),
      'scene.semanticIds':
        hasInputs && (semanticClass || canPublish) ? this.scene.semanticIds : undefined,
      groupIds: hasInputs ? groupIds : undefined,
      ...Object.fromEntries(
        GROUP_STATUS_LOSS_FIELDS.map(name => [`groupStatus.${name}`, this.groupStatus?.[name]])
      ),
      parameters,
      ...Object.fromEntries(
        Object.entries(outputs).filter(([name]) => name.startsWith('output.status.'))
      ),
      ...(canPublish
        ? Object.fromEntries(
            OUTPUT_NAMES.filter(name => name !== 'mask' && name !== 'outputRows').map(name => [
              `output.${name}`,
              fields[name]
            ])
          )
        : {}),
      'output.mask': outputCapacity > 0 ? fields.mask : undefined,
      'output.positions': outputCapacity > 0 ? fields.positions : undefined,
      'output.outputRows': hasInputs ? fields.outputRows : undefined
    };
  }

  /** Preflights storage bindings, then declares sorting, fitting and compact publication nodes. */
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, scene} = this;
    validateGraphViewsBelongToGraph(id, graph, Object.values(this.graphViews));
    validateGraphChunkBindingRanges(graph, id, this.bindingViews);
    const rowCount = scene.positions.length;
    for (const [name, words] of [
      ['fit scratch', rowCount * SIMPLIFY_FIT_WORDS],
      ['geometry key scratch', 3 * rowCount],
      ['segment starts scratch', rowCount > 0 ? 2 * rowCount + 2 : 0],
      ['mass scratch', MERGE_WEIGHT_STRIDE * rowCount],
      ['publication scratch', 3 * this.maximumOutputRows],
      ['diagnostic scratch', 2],
      ['parameter scratch', this.parameters ? 0 : GPU_SPLAT_SIMPLIFY_PARAMETER_LENGTH]
    ] as const) {
      const bytes = words * Uint32Array.BYTES_PER_ELEMENT;
      validateCapacity(
        id,
        `${name} allocation byteLength`,
        bytes,
        0,
        graph.device.limits.maxBufferSize
      );
      validateGPUStorageBindingByteLength(
        graph.device,
        id,
        name,
        bytes,
        'reduce scene row count or outputCapacity'
      );
    }
    return getSplatSimplifyNodes(graph, {
      id,
      scene,
      key: this.key,
      groupIds: this.groupIds,
      groupStatus: this.groupStatus,
      voxelBits: this.voxelBits,
      parameters: this.parameters,
      initialValues: this.initialValues,
      output: this.output,
      maximumOutputRows: this.maximumOutputRows,
      maximumRowsPerGroup: this.maximumRowsPerGroup
    });
  }
}
