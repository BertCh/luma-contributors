// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPUCapacityPlan} from '../../analysis-core/contracts/capacity-planning';
import {getGraphViewPhysicalBufferIdentity} from '../../analysis-core/graph-support/buffer-identity';
import {
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateFiniteNumber,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import type {GPUSplatCameraKind} from './splat-camera';
import {
  createSplatPrecisionCullCountView,
  validateSplatFrameOutputViews,
  validateSplatFrameTileLayout,
  type GPUSplatFrameOutput,
  type GPUSplatFramePort,
  type SplatTileLayout
} from './splat-frame-port';
import {
  getSplatFrameNodes,
  GPU_SPLAT_FRAME_MAXIMUM_PAIR_COUNT,
  GPU_SPLAT_FRAME_MAXIMUM_ROW_COUNT,
  GPU_SPLAT_FRAME_MAXIMUM_TILE_COUNT,
  SPLAT_FRAME_RECTANGLE_BYTE_LENGTH
} from './splat-frame-nodes';
import {
  GPU_SPLAT_DEFAULT_LOW_PASS_VARIANCE,
  GPU_SPLAT_DEFAULT_SUPPORT_SIGMA,
  GPU_SPLAT_DEFAULT_TILE_SIZE,
  GPU_SPLAT_FRAME_RECORD_STRIDE
} from './splat-limits';
import {
  snapshotSplatScene,
  validateSplatScene,
  validateSplatWritableStatus,
  type GPUSplatScene
} from './splat-scene';

const FRAME_IDENTIFIER = 'gpu-splat-frame';
const STATUS_FIELDS = [
  'count',
  'requiredCount',
  'overflow',
  'invalidCount',
  'precisionCullCount'
] as const;

/** Starting budget matching the default in the splat showcase. */
const FRAME_STARTING_PAIRS_PER_ROW = 16;

/** Upper bound for the saturated count scan, including its two published uint32 scans. */
const FRAME_SCAN_NODE_ALLOWANCE = 32;
/** Upper bound per published row reduction and publication. */
const FRAME_REDUCTION_NODE_ALLOWANCE = 8;
/** Upper bound per published sort, including radix histogram scans and any key gather. */
const FRAME_SORT_NODE_ALLOWANCE = 128;

/** Float32 words in the packed frame settings, in low-pass variance and support sigma order. */
export const GPU_SPLAT_FRAME_PARAMETER_LENGTH = 2;

/** Per-frame settings for projecting Gaussian support into an image. */
export type GPUSplatFrameSettings = {
  /** Nonnegative variance in square pixels, added for orthographic and perspective frames. Default 0.3. */
  lowPassVariance?: number;
  /** Positive radius multiplier in major-axis standard deviations. Default 3. */
  supportSigma?: number;
};

/** Encodes per-frame settings for a float32 parameter buffer. */
export function getGPUSplatFrameParameterValues(
  settings: GPUSplatFrameSettings = {},
  id: string = FRAME_IDENTIFIER
): Float32Array {
  const lowPassVariance = settings.lowPassVariance ?? GPU_SPLAT_DEFAULT_LOW_PASS_VARIANCE;
  const supportSigma = settings.supportSigma ?? GPU_SPLAT_DEFAULT_SUPPORT_SIGMA;
  validateFiniteNumber(id, 'lowPassVariance', lowPassVariance, 0);
  validateFiniteNumber(id, 'supportSigma', supportSigma);
  validateRequirement(
    id,
    Math.fround(supportSigma) > 0,
    'supportSigma must be positive in float32'
  );
  return new Float32Array([lowPassVariance, supportSigma]);
}

/** Compile-time frame shape and optional budget for sizing caller-owned storage. */
export type GPUSplatFrameCapacityPlanOptions = {
  /** Packed scene rows, including masked rows. */
  rowCount: number;
  /** Image width in pixels. */
  width: number;
  /** Image height in pixels. */
  height: number;
  /** Square tile edge in pixels. Defaults to 16. */
  tileSize?: number;
  /** Pair slots to size explicitly. Omit to use the recommended starting capacity. */
  pairCapacity?: number;
  /** Include the optional invalid-row status word in the output sizes. Defaults to false. */
  invalidCount?: boolean;
  /** Include a caller-owned precisionCullCount destination rather than graph-owned storage. */
  precisionCullCount?: boolean;
  /** Set to true when passing a parameters view to the frame. Defaults to literal settings. */
  callerParameters?: boolean;
};

/** Logical output and transient sizes, including the per-binding sizes checked by the frame. */
export type GPUSplatFrameCapacityPlan = GPUCapacityPlan & {
  /** Tile grid including partial edge tiles. */
  layout: SplatTileLayout;
  /** Slots sufficient for every scene row to touch every tile, or null if above the frame limit. */
  worstCasePairCapacity: number | null;
  /** Pair slots processed after bounding the supplied capacity by the worst-case pair count. */
  workingPairCount: number;
  recordsByteLength: number;
  tileOffsetsByteLength: number;
  sceneRowsByteLength: number;
  /** Bytes for count, requiredCount, overflow and selected optional destinations. */
  statusByteLength: number;
  /** Bytes per uint32 pair scratch column at `workingPairCount`. */
  pairScratchColumnByteLength: number;
  /** Bytes of the three-word rectangle scratch per scene row, summed over all rows. */
  rowRectangleScratchByteLength: number;
};

/**
 * Plans `GPUSplatFrame` allocation without a graph or scene contents. The recommended starting
 * capacity budgets up to 16 tiles per row, capped by the tile count and frame pair limit.
 * `estimatedRequiredCount` is the exact worst-case count, even when no legal capacity covers it.
 * `limited` reports whether the selected capacity falls below that bound. Read the frame status
 * after a run to see the requirement for its actual projections.
 *
 * `estimatedPeakTransientBytes` sums the graph-owned transient buffers declared by the frame.
 * Device alignment, the literal settings upload source, and primitive scratch for scan,
 * reduction and sort are outside this estimate.
 */
export function getGPUSplatFrameCapacityPlan(
  options: GPUSplatFrameCapacityPlanOptions,
  id: string = FRAME_IDENTIFIER
): GPUSplatFrameCapacityPlan {
  const {rowCount, width, height} = options;
  validateCapacity(
    id,
    'scene rowCount',
    rowCount,
    0,
    GPU_SPLAT_FRAME_MAXIMUM_ROW_COUNT,
    'GPU_SPLAT_FRAME_MAXIMUM_ROW_COUNT'
  );
  const layout = validateSplatFrameTileLayout(
    id,
    width,
    height,
    options.tileSize ?? GPU_SPLAT_DEFAULT_TILE_SIZE
  );
  validateMaximumCount(
    id,
    'tile count',
    layout.tileCount,
    GPU_SPLAT_FRAME_MAXIMUM_TILE_COUNT,
    'GPU_SPLAT_FRAME_MAXIMUM_TILE_COUNT'
  );
  const estimatedRequiredCount = rowCount * layout.tileCount;
  const {
    pairCapacity: capacity = Math.min(
      rowCount * Math.min(FRAME_STARTING_PAIRS_PER_ROW, layout.tileCount),
      GPU_SPLAT_FRAME_MAXIMUM_PAIR_COUNT
    )
  } = options;
  validateCapacity(
    id,
    'output.sceneRows.length',
    capacity,
    0,
    GPU_SPLAT_FRAME_MAXIMUM_PAIR_COUNT,
    'GPU_SPLAT_FRAME_MAXIMUM_PAIR_COUNT'
  );

  const workingPairCount = Math.min(capacity, estimatedRequiredCount);
  const wordByteLength = Uint32Array.BYTES_PER_ELEMENT;
  const recordsByteLength =
    rowCount * GPU_SPLAT_FRAME_RECORD_STRIDE * Float32Array.BYTES_PER_ELEMENT;
  const tileOffsetsByteLength = (layout.tileCount + 1) * wordByteLength;
  const sceneRowsByteLength = capacity * wordByteLength;
  const statusByteLength =
    (3 + Number(Boolean(options.invalidCount)) + Number(Boolean(options.precisionCullCount))) *
    wordByteLength;
  const pairScratchColumnByteLength = workingPairCount * wordByteLength;
  const rowRectangleScratchByteLength = rowCount * SPLAT_FRAME_RECTANGLE_BYTE_LENGTH;
  // Row counts, row offsets and projection-loss flags, plus optional invalid-row flags.
  const rowScratchByteLength =
    rowCount * (3 + Number(Boolean(options.invalidCount))) * wordByteLength;
  const settingsByteLength = options.callerParameters
    ? 0
    : GPU_SPLAT_FRAME_PARAMETER_LENGTH * Float32Array.BYTES_PER_ELEMENT;
  // Pair scratch has two key columns, an index column and a source-row column.
  const precisionStatusScratchBytes = options.precisionCullCount ? 0 : wordByteLength;
  const estimatedPeakTransientBytes =
    precisionStatusScratchBytes +
    (rowCount === 0
      ? 0
      : 4 * pairScratchColumnByteLength +
        rowRectangleScratchByteLength +
        rowScratchByteLength +
        settingsByteLength);
  return {
    layout,
    capacity,
    estimatedRequiredCount,
    limited: capacity < estimatedRequiredCount,
    worstCasePairCapacity:
      estimatedRequiredCount <= GPU_SPLAT_FRAME_MAXIMUM_PAIR_COUNT ? estimatedRequiredCount : null,
    workingPairCount,
    recordsByteLength,
    tileOffsetsByteLength,
    sceneRowsByteLength,
    statusByteLength,
    estimatedOutputBytes:
      recordsByteLength + tileOffsetsByteLength + sceneRowsByteLength + statusByteLength,
    estimatedPeakTransientBytes,
    pairScratchColumnByteLength,
    rowRectangleScratchByteLength
  };
}

/** Inputs, settings and caller-owned outputs of {@link GPUSplatFrame}. */
export type GPUSplatFrameProps = GPUSplatFrameSettings & {
  /** Packed Gaussian scene. Column contents may change between frames. */
  scene: GPUSplatScene;
  /** Compile-time projection kind. */
  cameraKind: GPUSplatCameraKind;
  /** Per-frame camera view packed by `getGPUSplatCameraParameterValues`. */
  cameraParameters: GraphDataView<'float32'>;
  /** Compile-time image width in pixels. */
  width: number;
  /** Compile-time image height in pixels. */
  height: number;
  /** Compile-time square tile edge in pixels. Default 16. */
  tileSize?: number;
  /** Per-frame settings packed by {@link getGPUSplatFrameParameterValues}. Takes precedence over literals. */
  parameters?: GraphDataView<'float32'>;
  /** Compile-time declaration of local Cartesian scene coordinates. */
  spatialContext?: GPUSpatialContext;
  /** Caller-owned views, with pair capacity given by `sceneRows.length`. */
  output: GPUSplatFrameOutput;
  /** Compile-time command ID prefix. */
  id?: string;
};

/**
 * Projects packed 3D Gaussians into float32 camera records and depth-ordered tile lists.
 * With scene covariance `Sigma = R diag(scale²) Rᵀ`, camera rotation `W`, and projection
 * Jacobian `J`, the conic is the inverse of `J W Sigma Wᵀ Jᵀ + lowPassVariance I`.
 * An orthographic camera uses a constant Jacobian. A slice restricts the Gaussian to
 * camera `z = 0`: for camera covariance `S`, its conditional mean is
 * `meanXY - Sxy,z meanZ / Szz`, its covariance is `Sxy,xy - Sxy,z Sz,xy / Szz`, and
 * its amplitude is `opacity * exp(-meanZ² / (2 Szz))`. The slice covariance is mapped
 * into pixels without low-pass variance. Radius is `ceil(supportSigma * sqrt(lambdaMax))`,
 * where `lambdaMax` is the largest pixel covariance eigenvalue.
 * For a flattened circular splat, an unblurred square-pixel orthographic view with axis-aligned
 * camera axes can resolve an exact integer support boundary from the larger scale.
 * Elsewhere, rounding the projected factors can change tile membership at an integer boundary.
 *
 * Per-frame: scene column contents, `cameraParameters`, and optional `parameters` contents
 * (`lowPassVariance` and `supportSigma`). Use the packers for each upload.
 * Compile-time: packed scene shape and bindings, `cameraKind`, `width`, `height`, `tileSize`,
 * `spatialContext`, `output` shape and bindings, and `id`. Literal settings are fixed on
 * the producer and uploaded through the same runtime binding as supplied settings.
 *
 * Limits: `GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS` (8192) keeps pixel axes bounded in float32;
 * `GPU_SPLAT_MAXIMUM_TILE_SIZE` (64) bounds the tile edge;
 * `GPU_SPLAT_FRAME_MAXIMUM_TILE_COUNT` (33,554,431) fits CSR offsets in a 128 MiB binding;
 * `GPU_SPLAT_FRAME_MAXIMUM_ROW_COUNT` (4,194,304) fits records in one such binding;
 * `GPU_SPLAT_FRAME_MAXIMUM_PAIR_COUNT` (33,554,432) fits each sort column in one binding.
 * The command estimate is checked against `GPU_MAXIMUM_COMMAND_NODE_COUNT` (32,768) to bound
 * graph creation. Actual aligned bindings and scratch must also fit the target device.
 *
 * All status words are rewritten each run. `count` is the written pair count;
 * `requiredCount` is the unclamped requirement, saturated at 4,294,967,295 when necessary;
 * `overflow` is 1 when pair capacity drops pairs. `precisionCullCount` counts unmasked rows
 * culled for projection precision. The frame port always exposes this count and uses graph-owned
 * storage when the caller omits the destination.
 * The requirement includes representable projections only. When capacity is insufficient, the kept prefix is
 * selected in ascending scene row, then row-major tile order within each row. Kept pairs
 * are sorted by tile, ascending signed depth and ascending scene row for depth ties.
 * Optional `invalidCount` counts unmasked rows with invalid scene values.
 *
 * Perspective and generic orthographic frames clip by camera depth. Nadir frames clip by
 * inclusive scene elevations and store camera depth. Slices have no depth clipping.
 * Masked, invalid, clipped, off-image and numerically unusable projections get zero records.
 * A precision cull marks the radius with negative zero (test with `Object.is(radius, -0)` after
 * readback) when projected support cannot be resolved or a potentially contributing conic
 * cannot be represented accurately. This includes conics outside the finite positive-diagonal
 * float32 range and highly correlated conics whose stored determinant is
 * nonpositive or differs from the factor-derived precision determinant by more than 0.001
 * relative. Tile and pixel consumers treat this as zero radius. The marker describes
 * projection precision independently of the scene-invalid count. Frame consumers propagate the
 * pair capacity and projection precision signals for possible loss. Perspective uses the full
 * off-axis Jacobian. This frame operates in a local Cartesian scene frame. Recenter distant scenes with `GPUSplatTransform`
 * for float32 precision. It accepts single packed views and produces geometric support lists.
 * Pixel compositing, file decoding and scene streaming are outside its scope.
 */
export class GPUSplatFrame implements GPUCommandNodeProducer {
  /** Graph node ID prefix. */
  readonly id: string;
  /** Upper bound on the command nodes this frame declares. */
  readonly estimatedCommandNodeCount: number;
  /** Resolved local Cartesian spatial context. */
  readonly spatialContext: GPUSpatialContext;
  private readonly scene: Readonly<GPUSplatScene>;
  private readonly frame: Readonly<GPUSplatFramePort>;
  private readonly capacityPlan: GPUSplatFrameCapacityPlan;
  private readonly parameters?: GraphDataView<'float32'>;
  private readonly literalSettings?: Float32Array;

  /** Validates the packed scene and all caller-owned views without reading their contents. */
  constructor(sourceProps: GPUSplatFrameProps) {
    const props = captureConstructionFields(sourceProps, [
      'id',
      'scene',
      'cameraKind',
      'cameraParameters',
      'width',
      'height',
      'tileSize',
      'spatialContext',
      'parameters',
      'lowPassVariance',
      'supportSigma',
      'output'
    ]);
    this.id = props.id ?? FRAME_IDENTIFIER;
    const {id} = this;
    validateRequirement(id, Boolean(props.scene), 'scene must be given');
    this.scene = snapshotSplatScene(props.scene);
    const rowCount = validateSplatScene(id, this.scene);
    this.spatialContext = resolveGPUSpatialContext(id, props.spatialContext, {
      coordinateSpaces: ['planar'],
      metrics: ['native'],
      measure: 'distance'
    });

    validateRequirement(id, Boolean(props.output), 'output must be given');
    const output = captureConstructionFields(props.output, [
      'records',
      'tileOffsets',
      'sceneRows',
      'status'
    ]);
    validateSplatWritableStatus(id, output.status, STATUS_FIELDS);
    const status = captureConstructionFields(output.status, STATUS_FIELDS);
    const tileSize = props.tileSize ?? GPU_SPLAT_DEFAULT_TILE_SIZE;
    const frame = {
      ...output,
      status,
      cameraKind: props.cameraKind,
      cameraParameters: props.cameraParameters,
      width: props.width,
      height: props.height,
      tileSize,
      rowCount
    };
    this.capacityPlan = getGPUSplatFrameCapacityPlan(
      {
        rowCount,
        width: frame.width,
        height: frame.height,
        tileSize,
        pairCapacity: output.sceneRows?.length,
        invalidCount: status.invalidCount !== undefined,
        precisionCullCount: status.precisionCullCount !== undefined,
        callerParameters: props.parameters !== undefined
      },
      id
    );
    validateSplatFrameOutputViews(id, frame, this.capacityPlan.layout);
    this.parameters = props.parameters;
    if (this.parameters !== undefined) {
      validateSinglePackedView(this.parameters, ['float32'], `${id} parameters`);
      validateViewLength(id, 'parameters', this.parameters, GPU_SPLAT_FRAME_PARAMETER_LENGTH);
    } else {
      this.literalSettings = getGPUSplatFrameParameterValues(props, id);
    }

    const outputs = this.getOutputViews(frame);
    validateGraphOutputsDisjointFromInputs(id, outputs, {
      'scene.positions': this.scene.positions,
      'scene.scales': this.scene.scales,
      'scene.rotations': this.scene.rotations,
      'scene.opacities': this.scene.opacities,
      'scene.colors': this.scene.colors,
      'scene.semanticIds': this.scene.semanticIds,
      'scene.mask': this.scene.mask,
      cameraParameters: props.cameraParameters,
      parameters: this.parameters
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

    this.estimatedCommandNodeCount =
      rowCount === 0
        ? 2
        : 4 +
          FRAME_SCAN_NODE_ALLOWANCE +
          Number(this.literalSettings !== undefined) +
          FRAME_REDUCTION_NODE_ALLOWANCE * (status.invalidCount ? 2 : 1) +
          (this.capacityPlan.workingPairCount > 0 ? 2 + 2 * FRAME_SORT_NODE_ALLOWANCE : 0);
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
    this.frame = Object.freeze({
      ...frame,
      status: Object.freeze({
        ...status,
        precisionCullCount:
          status.precisionCullCount ?? createSplatPrecisionCullCountView(id, status.overflow)
      })
    });
  }

  /** Output views and their frozen frame shape, passed directly to frame consumers. */
  get port(): GPUSplatFramePort {
    return this.frame;
  }

  /** Declares frame computation on the graph that owns the supplied views. */
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, frame, scene} = this;
    const {layout, workingPairCount, pairScratchColumnByteLength, rowRectangleScratchByteLength} =
      this.capacityPlan;
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      'pair scratch',
      pairScratchColumnByteLength,
      'reduce output.sceneRows.length'
    );
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      'row rectangle scratch',
      rowRectangleScratchByteLength,
      'reduce scene rowCount'
    );
    const inputs = {
      'scene.positions': scene.positions,
      'scene.scales': scene.scales,
      'scene.rotations': scene.rotations,
      'scene.opacities': scene.opacities,
      'scene.mask': scene.mask,
      cameraParameters: frame.cameraParameters,
      parameters: this.parameters
    };
    const {
      'output.records': records,
      'output.sceneRows': sceneRows,
      ...alwaysBound
    } = this.getOutputViews();
    const projectsRows = frame.rowCount > 0;
    validateGraphViewsBelongToGraph(id, graph, [
      scene.colors,
      scene.semanticIds,
      ...(projectsRows ? [] : [...Object.values(inputs), records]),
      workingPairCount > 0 ? undefined : sceneRows
    ]);
    validateGraphChunkBindingRanges(graph, id, {
      ...(projectsRows ? {...inputs, 'output.records': records} : {}),
      'output.sceneRows': workingPairCount > 0 ? sceneRows : undefined,
      ...alwaysBound
    });
    return getSplatFrameNodes(graph, {
      id,
      frame,
      scene,
      layout,
      parameters: this.parameters,
      literalSettings: this.literalSettings,
      workingPairCount
    });
  }

  private getOutputViews(
    {records, sceneRows, tileOffsets, status}: GPUSplatFrameOutput = this.frame
  ) {
    return {
      'output.records': records,
      'output.tileOffsets': tileOffsets,
      'output.sceneRows': sceneRows,
      'output.status.count': status.count,
      'output.status.requiredCount': status.requiredCount,
      'output.status.overflow': status.overflow,
      'output.status.precisionCullCount': status.precisionCullCount,
      'output.status.invalidCount': status.invalidCount
    };
  }
}
