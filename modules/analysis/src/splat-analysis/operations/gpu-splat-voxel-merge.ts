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
  snapshotSplatScene,
  validateSplatScene,
  validateSplatWritableStatus,
  type GPUSplatScene
} from './splat-scene';
import {validateSplatVoxelGrid, type GPUSplatVoxelGrid} from './splat-voxel-grid';
import {
  getSplatVoxelMergeNodes,
  MERGE_DIAGNOSTIC_WORDS,
  MERGE_FIT_STRIDE,
  MERGE_SEGMENT_STRIDE,
  MERGE_WEIGHT_STRIDE
} from './splat-voxel-merge-nodes';

const IDENTIFIER = 'gpu-splat-voxel-merge';

/** Float32 parameter length, with grid origin xyz, cellSize, minimumScale in that order. */
export const GPU_SPLAT_VOXEL_MERGE_PARAMETER_LENGTH = 5;

/** Largest input row count, bounding sort and scan work and their row-proportional scratch. */
export const GPU_SPLAT_VOXEL_MERGE_MAXIMUM_SCENE_ROWS = 1048576;

/** Largest output capacity, bounding a packed output quaternion binding to 16 MiB. */
export const GPU_SPLAT_VOXEL_MERGE_MAXIMUM_OUTPUT_CAPACITY = 1048576;

/** Largest number of source rows retained per voxel, bounding the serial moment and colour walks. */
export const GPU_SPLAT_VOXEL_MERGE_MAXIMUM_ROWS_PER_VOXEL = 4096;

/** Default number of input rows retained per voxel. */
export const GPU_SPLAT_VOXEL_MERGE_DEFAULT_ROWS_PER_VOXEL = 1024;

/** Default positive floor on output scales in the scene length unit. */
export const GPU_SPLAT_VOXEL_MERGE_DEFAULT_MINIMUM_SCALE = 1e-6;

/** Per-output-row flag bits. A zero word indicates no reported change to the moment-matched fit. */
export const GPU_SPLAT_VOXEL_MERGE_FLAGS = Object.freeze({
  /** The total weight exceeded the merged Gaussian's volume and opacity was clamped to one. */
  OPACITY_SATURATED: 1,
  /** One or more fitted scales were raised to the per-frame minimum. */
  SCALE_FLOORED: 2,
  /** All retained rows have zero opacity. The voxel uses equal weights and emits zero opacity. */
  ZERO_MASS: 4,
  /** A weight underflowed, saturation was ambiguous, or the factor fit could not be resolved. */
  NUMERICAL_APPROXIMATION: 8,
  /** A participating colour was nonfinite or its mean was unrepresentable. */
  COLOR_APPROXIMATION: 16
} as const);

/** Per-frame scale floor for the moment fit. */
export type GPUSplatVoxelMergeSettings = {
  /** Positive normal float32 lower bound for each output scale, default 1e-6 scene units. */
  minimumScale?: number;
};

/** Encodes the mutable grid affine and scale floor for a GPUParameterBuffer. */
export function getGPUSplatVoxelMergeParameterValues(
  settings: GPUSplatVoxelMergeSettings,
  grid: GPUSplatVoxelGrid
): Float32Array {
  validateSplatVoxelGrid(IDENTIFIER, grid);
  return packParameters(IDENTIFIER, settings.minimumScale, grid);
}

function packParameters(
  id: string,
  minimumScale = GPU_SPLAT_VOXEL_MERGE_DEFAULT_MINIMUM_SCALE,
  grid: GPUSplatVoxelGrid
): Float32Array {
  validateFiniteNumber(id, 'grid.cellSize', grid.cellSize, 2 ** -126);
  validateFiniteNumber(id, 'minimumScale', minimumScale, 2 ** -126);
  return new Float32Array([...grid.origin, grid.cellSize, minimumScale]);
}

/** One-row uint32 status views, rewritten on every submission. */
export type GPUSplatVoxelMergeStatus = Required<
  Pick<
    GPUBoundedResultStatusPort,
    'count' | 'requiredCount' | 'overflow' | 'candidateOverflow' | 'invalidCount' | 'approximation'
  >
> &
  Pick<GPUBoundedResultStatusPort, 'complete'> & {
    /** Optional count of rows skipped by the input mask, before invalid-row checks. */
    maskedCount?: GPUStatusScalar;
  };

/** Compact Gaussian columns and diagnostics. Only the prefix of length status.count is live. */
export type GPUSplatVoxelMergeOutput = {
  /** Fitted centres in the scene frame. Every inactive row is rewritten to NaN xyz. */
  positions: GraphDataView<'float32x3'>;
  /** Fitted one-sigma scales ordered by ascending eigenvalue. */
  scales: GraphDataView<'float32x3'>;
  /** Right-handed unit quaternions in [w, x, y, z] order with nonnegative w. */
  rotations: GraphDataView<'float32x4'>;
  /** Matched mass divided by the output volume, clamped to [0, 1]. */
  opacities: GraphDataView<'float32'>;
  /** Weight-blended RGBA in the input format. Required exactly when the input scene has colors. */
  colors?: GPUSplatScene['colors'];
  /** Class of the heaviest retained source, ties to the lowest row. Required when supplied in scene. */
  semanticIds?: GraphDataView<'uint32'>;
  /** Number of retained source rows per voxel, including rows of zero opacity. */
  sourceCounts: GraphDataView<'uint32'>;
  /** Per-output-row bit field with the meanings in GPU_SPLAT_VOXEL_MERGE_FLAGS. */
  rowStatus: GraphDataView<'uint32'>;
  /** Full-capacity scene mask. One on the live prefix and zero in the tail on every submission. */
  mask: GraphDataView<'uint32'>;
  /** Optional input-row map, rewritten in full. Missing, excluded and dropped rows get 0xffffffff. */
  outputRows?: GraphDataView<'uint32'>;
  /** Compact cardinality and loss diagnostics. */
  status: GPUSplatVoxelMergeStatus;
};

/** Scene, grid and caller-owned views for GPUSplatVoxelMerge. */
export type GPUSplatVoxelMergeProps = GPUSplatVoxelMergeSettings & {
  /** Optional node ID prefix. */
  id?: string;
  /** Single packed scene with optional float32x4 or unorm8x4 colour. */
  scene: GPUSplatScene;
  /** Fixed grid dimensions and initial origin and cell size. */
  grid: GPUSplatVoxelGrid;
  /** Optional five-word float32 view for per-frame grid origin, cellSize and minimumScale. */
  parameters?: GraphDataView<'float32'>;
  /** Local planar Cartesian coordinates with native distance units. */
  spatialContext?: GPUSpatialContext;
  /** Number of rows available in each compact output column. Zero requests counts only. */
  outputCapacity: number;
  /** Retains at most this many rows per voxel in input order. Defaults to 1024. */
  maximumRowsPerVoxel?: number;
  /** Caller-owned scene, mapping and status views. */
  output: GPUSplatVoxelMergeOutput;
};

const OUTPUT_NAMES = [
  'positions',
  'scales',
  'rotations',
  'opacities',
  'colors',
  'semanticIds',
  'sourceCounts',
  'rowStatus',
  'mask',
  'outputRows'
] as const satisfies readonly (keyof GPUSplatVoxelMergeOutput)[];
const OUTPUT_FORMATS = {
  positions: 'float32x3',
  scales: 'float32x3',
  rotations: 'float32x4',
  opacities: 'float32',
  colors: ['float32x4', 'unorm8x4'],
  semanticIds: 'uint32',
  sourceCounts: 'uint32',
  rowStatus: 'uint32',
  mask: 'uint32',
  outputRows: 'uint32'
} as const satisfies Record<(typeof OUTPUT_NAMES)[number], string | readonly string[]>;
const STATUS_NAMES = [
  'count',
  'requiredCount',
  'overflow',
  'candidateOverflow',
  'invalidCount',
  'approximation',
  'complete',
  'maskedCount'
] as const satisfies readonly (keyof GPUSplatVoxelMergeStatus)[];

// Radix sort uses at most seven digits, each with a histogram, a hierarchical scan and a scatter.
const SORT_NODE_ALLOWANCE = 128;
// A packed scan of at most 1,048,576 rows needs only a few hierarchical passes.
const SCAN_NODE_ALLOWANCE = 16;

/**
 * Builds one Gaussian per occupied voxel, in ascending x-fastest voxel-key order. For source
 * weights w = opacity times the product of the source scales, it fits mean = sum(w * position) /
 * sum(w) and covariance = sum(w * (sourceCovariance + outer(position - mean))) / sum(w).
 * The eigensystem gives scales and rotation. The output opacity is min(1, sum(w) / outputVolume).
 * Colour uses the same weights and semantic class comes from the heaviest source (ties by row).
 *
 * Per-frame: scene contents, including the optional mask, and grid origin, cellSize and minimumScale
 * through parameters. Omitting parameters uses the construction values for those three settings.
 * The cell size and minimum scale must be positive normal float32 values. Subnormal cell sizes
 * are outside the merge domain because classification divides by the cell size on the GPU.
 * Compile-time: id, spatialContext, grid dimensions, outputCapacity, maximumRowsPerVoxel and the
 * identities, shapes and presence of the scene, parameter and output views.
 *
 * Limits: GPU_SPLAT_MAXIMUM_VOXEL_AXIS_CELLS (8192) keeps grid coordinates exact at voxel resolution.
 * GPU_SPLAT_MAXIMUM_VOXEL_CELLS (33,554,432) bounds the shared grid key range. The sparse merge
 * allocates no cell-count-sized views. GPU_SPLAT_VOXEL_MERGE_MAXIMUM_SCENE_ROWS (1,048,576) bounds
 * sort and scan workspace. GPU_SPLAT_VOXEL_MERGE_MAXIMUM_OUTPUT_CAPACITY (1,048,576) bounds output
 * bindings. GPU_SPLAT_VOXEL_MERGE_MAXIMUM_ROWS_PER_VOXEL (4096) bounds the serial per-voxel walks.
 * Device allocation and storage-binding limits also apply.
 *
 * Masked rows are skipped before validation and may be counted in status.maskedCount. Unmasked
 * invalid rows are excluded and counted in status.invalidCount. The grid includes lower faces
 * and excludes upper faces. Valid centres outside it are ignored. Malformed raw frame parameters
 * produce an empty result and set approximation. Use the parameter packer for frame updates.
 * Each voxel retains the first maximumRowsPerVoxel eligible rows. status.candidateOverflow
 * reports any such truncation. status.requiredCount counts occupied accepted voxels before
 * outputCapacity, status.count is the written prefix, and status.overflow reports loss at that cap.
 * status.approximation also reports any emitted row flag. Optional status.complete certifies there
 * was no candidate or output truncation, localization/parameter loss or approximation flag.
 * Each submission writes the full-capacity mask and sets all three coordinates of inactive
 * positions to NaN. Scene consumers can use the mask, and neighbour searches can skip the NaNs.
 *
 * Uses float32 for the fit. The mean and covariance use offsets from the heaviest retained centre
 * to preserve differences within the voxel. Covariance factors retain thin axes before the
 * eigensystem is recovered. Float32 mantissas are compared exactly for semantic ties, and
 * saturation uses an integer sum with explicit bounds on discarded bits. A voxel with zero total
 * mass uses equal weights, has zero opacity and sets ZERO_MASS.
 * If a positive-mass fit rounds to zero opacity, the output row sets the
 * NUMERICAL_APPROXIMATION bit (8) in rowStatus. The submission always writes
 * status.approximation = 1 in this case. It writes status.complete = 0 when the optional
 * completeness view is supplied.
 * Fitted quaternions are re-encoded in float32 even when the source shapes match. That rounding
 * can change a very thin axis when the original quaternion relies on exact cancellation.
 * Nonfinite participating colour components contribute zero and set COLOR_APPROXIMATION.
 * A fit that cannot be represented uses the first retained centre, minimumScale on all axes,
 * identity rotation and zero opacity, and sets NUMERICAL_APPROXIMATION. Use GPUSplatTransform
 * to localize large scene coordinates. This accepts single packed scenes in local Cartesian
 * coordinates and performs no rendering, reprojection, chunked merge or level-of-detail management.
 */
export class GPUSplatVoxelMerge implements GPUCommandNodeProducer {
  /** Node ID prefix. */
  readonly id: string;
  /** Resolved native planar spatial context. */
  readonly spatialContext: GPUSpatialContext;
  /** Upper bound including the sort and scan, which expand with scene shape. */
  readonly estimatedCommandNodeCount: number;

  private readonly scene: GPUSplatScene;
  private readonly output: GPUSplatVoxelMergeOutput;
  private readonly parameters?: GraphDataView<'float32'>;
  private readonly initialValues: Float32Array;
  private readonly dimensions: GPUSplatVoxelGrid['dimensions'];
  private readonly cellCount: number;
  private readonly maximumRowsPerVoxel: number;
  private readonly maximumOutputRows: number;
  private readonly graphViews: Readonly<Record<string, GraphDataView | undefined>>;
  private readonly bindingViews: Readonly<Record<string, GraphDataView | undefined>>;

  /** Validates packed shapes, snapshots port maps and validates the coordinate context. */
  constructor(props: GPUSplatVoxelMergeProps) {
    const {
      id = IDENTIFIER,
      scene,
      grid,
      output,
      outputCapacity,
      parameters,
      spatialContext,
      maximumRowsPerVoxel = GPU_SPLAT_VOXEL_MERGE_DEFAULT_ROWS_PER_VOXEL,
      minimumScale
    } = captureConstructionFields(props, [
      'id',
      'scene',
      'grid',
      'output',
      'outputCapacity',
      'parameters',
      'spatialContext',
      'maximumRowsPerVoxel',
      'minimumScale'
    ]);
    this.id = id;
    this.spatialContext = snapshotConstructionSpatialContext(
      resolveGPUSpatialContext(id, spatialContext, {
        coordinateSpaces: ['planar'],
        metrics: ['native']
      })
    );
    validateRequirement(id, grid != null, 'grid must be given');
    const gridFields = captureConstructionFields(grid, ['origin', 'dimensions', 'cellSize']);
    const capturedGrid = {
      ...gridFields,
      origin: gridFields.origin && ([...gridFields.origin] as GPUSplatVoxelGrid['origin']),
      dimensions:
        gridFields.dimensions && ([...gridFields.dimensions] as GPUSplatVoxelGrid['dimensions'])
    };
    this.cellCount = validateSplatVoxelGrid(id, capturedGrid);
    this.dimensions = capturedGrid.dimensions;
    this.initialValues = packParameters(id, minimumScale, capturedGrid);
    this.parameters = parameters;
    if (parameters !== undefined) {
      validateSinglePackedView(parameters, ['float32'], `${id} parameters`);
      validateViewLength(id, 'parameters', parameters, GPU_SPLAT_VOXEL_MERGE_PARAMETER_LENGTH);
    }
    validateRequirement(id, scene != null, 'scene must be given');
    this.scene = snapshotSplatScene(scene);
    const rowCount = validateSplatScene(id, this.scene);
    validateCapacity(
      id,
      'scene row count',
      rowCount,
      0,
      GPU_SPLAT_VOXEL_MERGE_MAXIMUM_SCENE_ROWS,
      'GPU_SPLAT_VOXEL_MERGE_MAXIMUM_SCENE_ROWS'
    );
    validateCapacity(
      id,
      'outputCapacity',
      outputCapacity,
      0,
      GPU_SPLAT_VOXEL_MERGE_MAXIMUM_OUTPUT_CAPACITY,
      'GPU_SPLAT_VOXEL_MERGE_MAXIMUM_OUTPUT_CAPACITY'
    );
    validateCapacity(
      id,
      'maximumRowsPerVoxel',
      maximumRowsPerVoxel,
      1,
      GPU_SPLAT_VOXEL_MERGE_MAXIMUM_ROWS_PER_VOXEL,
      'GPU_SPLAT_VOXEL_MERGE_MAXIMUM_ROWS_PER_VOXEL'
    );
    this.maximumRowsPerVoxel = maximumRowsPerVoxel;
    this.maximumOutputRows = Math.min(outputCapacity, rowCount, this.cellCount);
    this.estimatedCommandNodeCount =
      (rowCount > 0 ? 12 + SORT_NODE_ALLOWANCE + SCAN_NODE_ALLOWANCE : 3) +
      Number(outputCapacity > 0) +
      Number(!parameters);
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);

    validateRequirement(id, output != null, 'output must be given');
    const fields = captureConstructionFields(output, [...OUTPUT_NAMES, 'status']);
    const suppliedStatus = fields.status;
    validateSplatWritableStatus(id, suppliedStatus, STATUS_NAMES);
    const status = captureConstructionFields(suppliedStatus, STATUS_NAMES);
    const outputViews: Record<string, GraphDataView> = {};
    for (const name of OUTPUT_NAMES) {
      const view = fields[name];
      if (name === 'colors' || name === 'semanticIds') {
        validateRequirement(
          id,
          Boolean(view) === Boolean(this.scene[name]),
          `output.${name} must be given exactly when scene.${name} is given`
        );
      }
      if (
        view === undefined &&
        (name === 'colors' || name === 'semanticIds' || name === 'outputRows')
      )
        continue;
      validateRequirement(id, view != null, `output.${name} must be given`);
      if (name === 'colors') {
        validateSinglePackedView(view, OUTPUT_FORMATS.colors, `${id} output.colors`);
        validateRequirement(
          id,
          view.format === this.scene.colors?.format,
          'output.colors format must match scene.colors'
        );
      } else {
        validateSinglePackedView(view, [OUTPUT_FORMATS[name]], `${id} output.${name}`);
      }
      validateViewLength(
        id,
        `output.${name}`,
        view,
        name === 'outputRows' ? rowCount : outputCapacity
      );
      outputViews[`output.${name}`] = view;
    }
    for (const name of STATUS_NAMES) {
      const view = status[name];
      if ((name === 'complete' || name === 'maskedCount') && view === undefined) continue;
      validateRequirement(id, view != null, `output.status.${name} must be given`);
      validateSinglePackedView(view, ['uint32'], `${id} output.status.${name}`);
      validateViewLength(id, `output.status.${name}`, view, 1);
      outputViews[`output.status.${name}`] = view;
    }
    const sceneViews = Object.fromEntries(
      Object.entries(this.scene).map(([name, view]) => [`scene.${name}`, view])
    );
    validateGraphOutputsDisjointFromInputs(id, outputViews, {...sceneViews, parameters});
    const outputBuffers = new Map<unknown, string>();
    for (const [name, view] of Object.entries(outputViews)) {
      const buffer = getGraphViewPhysicalBufferIdentity(view);
      const previous = outputBuffers.get(buffer);
      validateRequirement(
        id,
        previous === undefined,
        `${name} must not share a buffer with ${previous}`
      );
      outputBuffers.set(buffer, name);
    }
    this.output = {...fields, status};
    this.graphViews = {...sceneViews, parameters, ...outputViews};
    const hasInputs = rowCount > 0;
    const canFit = this.maximumOutputRows > 0;
    this.bindingViews = {
      ...(hasInputs ? sceneViews : {}),
      'scene.colors': canFit ? this.scene.colors : undefined,
      'scene.semanticIds': canFit ? this.scene.semanticIds : undefined,
      parameters,
      ...Object.fromEntries(
        Object.entries(outputViews).filter(([name]) => name.startsWith('output.status.'))
      ),
      ...(canFit
        ? Object.fromEntries(
            OUTPUT_NAMES.filter(
              name => name !== 'mask' && name !== 'positions' && name !== 'outputRows'
            ).map(name => [`output.${name}`, fields[name]])
          )
        : {}),
      'output.mask': outputCapacity > 0 ? fields.mask : undefined,
      'output.positions': outputCapacity > 0 ? fields.positions : undefined,
      'output.outputRows': hasInputs ? fields.outputRows : undefined
    };
  }

  /** Preflights device binding sizes, then declares the stable sort, fit and publication stages. */
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, scene, maximumOutputRows} = this;
    validateGraphViewsBelongToGraph(id, graph, Object.values(this.graphViews));
    validateGraphChunkBindingRanges(graph, id, this.bindingViews);
    for (const [name, words] of [
      ['sort and scan scratch', scene.positions.length],
      ['weight scratch', maximumOutputRows > 0 ? scene.positions.length * MERGE_WEIGHT_STRIDE : 0],
      ['segment scratch', 1 + maximumOutputRows * MERGE_SEGMENT_STRIDE],
      ['fit scratch', maximumOutputRows * MERGE_FIT_STRIDE],
      ['diagnostic scratch', MERGE_DIAGNOSTIC_WORDS],
      ['parameter scratch', this.parameters ? 0 : GPU_SPLAT_VOXEL_MERGE_PARAMETER_LENGTH]
    ] as const) {
      const bytes = words * Uint32Array.BYTES_PER_ELEMENT;
      validateCapacity(
        id,
        `${name} allocation byteLength`,
        bytes,
        0,
        graph.device.limits.maxBufferSize,
        'device maxBufferSize'
      );
      validateGPUStorageBindingByteLength(
        graph.device,
        id,
        name,
        bytes,
        'reduce scene row count or outputCapacity'
      );
    }
    return getSplatVoxelMergeNodes(graph, {
      id,
      scene,
      output: this.output,
      parameters: this.parameters,
      initialValues: this.initialValues,
      dimensions: this.dimensions,
      cellCount: this.cellCount,
      maximumOutputRows,
      maximumRowsPerVoxel: this.maximumRowsPerVoxel
    });
  }
}
