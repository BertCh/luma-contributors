// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUReduction} from '@luma.gl/graph/gpu-primitives';
import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  type GPUGraphDataView as GraphDataView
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
import {ADDITION_ROUNDING_ERROR_WGSL} from '../../analysis-core/kernels/addition-rounding-error-wgsl';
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
import {IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  createFillNode,
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {GPU_SPLAT_ELEVATION_PROFILE_GRID_BOUNDS_LENGTH} from './gpu-splat-elevation-profile';
import {SPLAT_CAMERA_LAYOUT} from './splat-camera-layout';
import {
  getSplatCompositeNodes,
  prepareSplatComposite,
  validateSplatCompositeThreshold
} from './splat-composite-nodes';
import {SPLAT_COVARIANCE_WGSL} from './splat-covariance-wgsl';
import {
  getSplatProfileNominalBoundsNode,
  SPLAT_NADIR_BOUNDS_WGSL
} from './splat-elevation-profile-nodes';
import {
  snapshotSplatFrameStatus,
  snapshotSplatInputStatus,
  validateSplatFramePortSnapshot,
  type GPUSplatFramePort
} from './splat-frame-port';
import {SPLAT_FRAME_CAMERA_WGSL} from './splat-frame-projection-wgsl';
import {
  GPU_SPLAT_DEFAULT_MAXIMUM_TILE_SPLATS,
  GPU_SPLAT_DEFAULT_MINIMUM_ALPHA,
  GPU_SPLAT_MAXIMUM_TILE_SPLATS
} from './splat-limits';
import {validateSplatWritableStatus} from './splat-scene';

const IDENTIFIER = 'gpu-splat-viewshed';
const OPERATION = 'GPUSplatViewshed';
const DEFAULT_VISIBILITY_THRESHOLD = 0.5;
const RESULT_WORD_COUNT = 4;
const NO_OCCLUDER_ROW = 0xffffffff;
const STATUS_FIELDS = ['visibleCount', 'candidateOverflow'] as const;
const TARGET_STATUS_FIELDS = [
  'overflow',
  'candidateOverflow',
  'complete',
  'approximation'
] as const;

const VIEWSHED_DEPTH_WGSL = /* wgsl */ `
${ADDITION_ROUNDING_ERROR_WGSL}
${IS_FINITE_VALUE_WGSL}
fn precedesViewshedTarget(
  recordDepth: f32, targetDepth: f32, depthBias: f32, roundingMask: u32
) -> bool {
  let gap = getSplatRounded(targetDepth - recordDepth, roundingMask);
  if (gap != depthBias) { return gap > depthBias; }
  // On a rounded tie, only a positive subtraction residual can pass the strict test.
  return getAdditionRoundingError(targetDepth, -recordDepth, gap) > 0.0;
}`;

const VIEWSHED_CAMERA_WGSL = /* wgsl */ `
${SPLAT_COVARIANCE_WGSL}
${SPLAT_FRAME_CAMERA_WGSL}
fn readCamera(word: u32) -> f32 { return camera[cameraOffset + word]; }
fn readViewshedCameraColumn(word: u32) -> vec3f {
  return vec3f(readCamera(word), readCamera(word + 1u), readCamera(word + 2u));
}
fn isFiniteViewshedPoint(point: vec3f) -> bool {
  return isSplatFinite(point.x) && isSplatFinite(point.y) && isSplatFinite(point.z);
}
`;

/** Largest target batch whose four scratch words per target fit a core 128 MiB binding. */
export const GPU_SPLAT_VIEWSHED_MAXIMUM_TARGET_COUNT = 8388608;

/** Float32 words in the viewshed settings view. */
export const GPU_SPLAT_VIEWSHED_PARAMETER_LENGTH = 3;

/** Queried transmittance at or above the visibility threshold, subject to frame candidate loss. */
export const GPU_SPLAT_VIEWSHED_STATUS_VISIBLE = 0;
/** Queried transmittance below the visibility threshold, subject to frame candidate loss. */
export const GPU_SPLAT_VIEWSHED_STATUS_OCCLUDED = 1;
/** Query outside the image or supported depth range. */
export const GPU_SPLAT_VIEWSHED_STATUS_OUTSIDE = 2;
/** Target was excluded by its validity view or has a nonfinite position or transform. */
export const GPU_SPLAT_VIEWSHED_STATUS_INVALID = 3;
/** The tile list exceeds the walk cap and may omit contributing rows before the cutoff. */
export const GPU_SPLAT_VIEWSHED_STATUS_TRUNCATED = 4;
/** Target row is outside the supplied live prefix. */
export const GPU_SPLAT_VIEWSHED_STATUS_INACTIVE = 5;

/** Per-frame settings that govern target occlusion and classification. */
export type GPUSplatViewshedSettings = {
  /** Smallest contributing alpha in [0, 1]. Defaults to 1 / 255. */
  minimumAlpha?: number;
  /** Smallest visible transmittance in [0, 1], inclusive. Defaults to 0.5. */
  visibilityThreshold?: number;
  /** Signed scene-unit offset subtracted from target depth. Defaults to zero. */
  depthBias?: number;
};

/** Packs `[minimumAlpha, visibilityThreshold, depthBias]` for a float32 GPUParameterBuffer. */
export function getGPUSplatViewshedParameterValues(
  settings: GPUSplatViewshedSettings = {},
  id: string = IDENTIFIER
): Float32Array {
  const minimumAlpha = settings.minimumAlpha ?? GPU_SPLAT_DEFAULT_MINIMUM_ALPHA;
  const visibilityThreshold = settings.visibilityThreshold ?? DEFAULT_VISIBILITY_THRESHOLD;
  const depthBias = settings.depthBias ?? 0;
  validateSplatCompositeThreshold(id, 'minimumAlpha', minimumAlpha);
  validateSplatCompositeThreshold(id, 'visibilityThreshold', visibilityThreshold);
  validateFiniteNumber(id, 'depthBias', depthBias);
  return new Float32Array([minimumAlpha, visibilityThreshold, depthBias]);
}

/** Loss from the target producer. Nonzero overflow or approximation, or zero complete, indicates loss. */
export type GPUSplatViewshedTargetStatus = Partial<
  Pick<GPUBoundedResultStatusPort, (typeof TARGET_STATUS_FIELDS)[number]>
>;

/** Caller-owned target results. Non-scalar columns contain one packed row per target. */
export type GPUSplatViewshedOutput = {
  /** Remaining transmittance. Zero for outside, invalid and inactive targets. */
  transmittance: GraphDataView<'float32'>;
  /** One of the GPU_SPLAT_VIEWSHED_STATUS_* codes for each target. */
  targetStatus: GraphDataView<'uint32'>;
  /** Scene row of the greatest observed drop in transmittance, or 0xffffffff if none. */
  occluderRows?: GraphDataView<'uint32'>;
  /** Camera-space centre depth of the reported occluder, or zero if none. */
  occluderDepths?: GraphDataView<'float32'>;
  /** Visible tally and candidate loss from the observer frame, tile cap or target producer. */
  status: {visibleCount: GPUStatusScalar; candidateOverflow: GPUStatusScalar};
};

/** Frame, scene-space targets, viewshed settings and caller-owned outputs. */
export type GPUSplatViewshedProps = GPUSplatViewshedSettings & {
  /** Contributor ID and graph node prefix. */
  id?: string;
  /** Perspective or orthographic frame and its packed camera. */
  frame: GPUSplatFramePort;
  /** Packed scene positions, one float32x3 per query. */
  targets: GraphDataView<'float32x3'>;
  /** Optional target-aligned validity. Zero yields the invalid target code. */
  targetValidity?: GraphDataView<'uint32'>;
  /** Optional live prefix length for compact targets. The suffix is inactive on every run. */
  targetCount?: GPUStatusScalar;
  /** Optional loss status from the producer of the target positions. */
  targetStatus?: GPUSplatViewshedTargetStatus;
  /** Optional authored nadir bounds packed by getGPUSplatElevationProfileGridBounds. */
  gridBounds?: GraphDataView<'float32'>;
  /** Local Cartesian coordinate context of both the frame and targets. */
  spatialContext?: GPUSpatialContext;
  /** Packed per-frame settings, taking precedence over literal props. */
  parameters?: GraphDataView<'float32'>;
  /** Maximum listed splats inspected per target. Defaults to 4096. */
  maximumTileSplats?: number;
  /** Output columns and scalar status. Each view must use a separate buffer. */
  output: GPUSplatViewshedOutput;
};

/**
 * Computes float32 transmittance from the camera to each target in a local Cartesian scene.
 * At the exact projected position it evaluates `T = prod(1 - alpha)` for contributing Gaussian
 * splats with centre depth strictly below `targetDepth - depthBias`. The shared ordered walk
 * stops when T drops below 1e-4. Perspective queries start at the camera centre; orthographic
 * queries use parallel rays from infinity, for example along a sun direction. The perspective
 * target must have positive normal camera depth. Both projections exclude targets past far or
 * outside the half-open image. Tagged nadir cameras use their packed scene bottom elevation
 * for the far boundary. The frame's near plane clips splat centres.
 *
 * Per-frame: contents of targets, targetValidity, targetCount, targetStatus, gridBounds,
 * frame views (including its camera), output views and parameters
 * (minimumAlpha, visibilityThreshold and depthBias). Literal settings are fixed at construction
 * when parameters is omitted. Compile-time: spatialContext, frame kind and dimensions, tile size,
 * row counts, view shapes and identities, optional outputs, maximumTileSplats and id.
 *
 * GPU_SPLAT_VIEWSHED_MAXIMUM_TARGET_COUNT (8388608) bounds scratch to a core 128 MiB binding.
 * GPU_SPLAT_MAXIMUM_TILE_SPLATS (65536) bounds the serial tile walk. The frame port bounds each
 * image axis (GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS, 8192), tile edge (GPU_SPLAT_MAXIMUM_TILE_SIZE,
 * 64), and row count (uint32 maximum). Each bound view and scratch allocation must fit the device.
 *
 * For a north-up nadir camera, scene bounds decide horizontal membership before the pixel
 * coordinate is clamped for tile lookup. Supply authored gridBounds when nominal extents
 * recovered from the packed camera reciprocal cannot distinguish the authored edges.
 * The frame already excludes masked, invalid and culled splats. Outside (2), invalid (3)
 * and inactive (5) targets receive zero transmittance and the documented occluder fills.
 * A zero validity word produces code 3. Rows at or above targetCount get code 5.
 * Other targets receive visible
 * (0) or occluded (1) based on the inclusive threshold. Code 4 means the tile cap may omit
 * a contributor before the cutoff. The first uninspected depth can establish that the cutoff
 * is resolved, even if every inspected row fails the alpha threshold.
 * `status.visibleCount` counts visible codes. `status.candidateOverflow` accounts for dropped
 * frame pairs, precision culls, tiles over the cap, target producer loss and a target count above capacity.
 * When observer candidates are
 * missing, reported transmittance bounds the full product over eligible rows before applying
 * the transmittance floor. With frame pair loss, the reported value may be above or below the
 * complete frame's floor-terminated result. An occluder always refers to an observed row.
 * Both scalars are rewritten every run.
 *
 * The optional occluder identifies the largest blending weight `T_before * alpha`, with ties
 * resolved by first visit. A wide flat Gaussian therefore occludes at its centre depth, like a
 * slab. Use a positive bias around the scene's splat scale to avoid self-occlusion; a negative
 * bias extends the walk past the target. Use local coordinates near the origin to retain
 * float32 precision. This query uses one camera frame and performs no mesh or elevation-raster
 * intersection.
 */
export class GPUSplatViewshed implements GPUCommandNodeProducer {
  /** Contributor ID and graph node prefix. */
  readonly id: string;
  /** Number of declared commands for this target shape, including the visibility reduction. */
  readonly estimatedCommandNodeCount: number;
  /** Resolved local Cartesian coordinate model. */
  readonly spatialContext: GPUSpatialContext;

  private readonly frame: GPUSplatFramePort;
  private readonly targets: GraphDataView<'float32x3'>;
  private readonly output: GPUSplatViewshedOutput;
  private readonly views: readonly (GraphDataView | undefined)[];
  private readonly boundViews: Readonly<Record<string, GraphDataView | undefined>>;
  private readonly targetValidity?: GraphDataView<'uint32'>;
  private readonly targetCount?: GPUStatusScalar;
  private readonly targetStatus: GPUSplatViewshedTargetStatus;
  private readonly gridBounds?: GraphDataView<'float32'>;
  private readonly parameters?: GraphDataView<'float32'>;
  private readonly literalSettings?: Float32Array;
  private readonly maximumTileSplats: number;

  /** Snapshots and validates the frame, target shape and output bindings. */
  constructor(sourceProps: GPUSplatViewshedProps) {
    const props = captureConstructionFields(sourceProps, [
      'id',
      'frame',
      'targets',
      'targetValidity',
      'targetCount',
      'targetStatus',
      'gridBounds',
      'spatialContext',
      'parameters',
      'minimumAlpha',
      'visibilityThreshold',
      'depthBias',
      'maximumTileSplats',
      'output'
    ]);
    const id = props.id ?? IDENTIFIER;
    this.id = id;
    validateRequirement(id, props.frame != null, 'frame must be given');
    const frameFields = captureConstructionFields(props.frame, [
      'cameraKind',
      'width',
      'height',
      'tileSize',
      'rowCount',
      'cameraParameters',
      'records',
      'tileOffsets',
      'sceneRows',
      'status'
    ]);
    const frameSnapshot = {
      ...frameFields,
      status: snapshotSplatFrameStatus(id, frameFields.status)
    };
    const {frame} = validateSplatFramePortSnapshot(id, frameSnapshot);
    validateRequirement(
      id,
      frame.cameraKind !== 'slice',
      "frame.cameraKind must be 'perspective' or 'orthographic'"
    );
    this.frame = frame;
    this.spatialContext = resolveGPUSpatialContext(id, props.spatialContext, {
      coordinateSpaces: ['planar'],
      metrics: ['native'],
      measure: 'distance'
    });
    const {targets, parameters} = props;
    validateSinglePackedView(targets, ['float32x3'], `${id} targets`);
    const targetCount = targets.length;
    validateCapacity(
      id,
      'targets.length',
      targetCount,
      0,
      GPU_SPLAT_VIEWSHED_MAXIMUM_TARGET_COUNT,
      'GPU_SPLAT_VIEWSHED_MAXIMUM_TARGET_COUNT'
    );
    this.targets = targets;
    this.targetValidity = props.targetValidity;
    this.targetCount = props.targetCount;
    const targetStatus = snapshotSplatInputStatus(
      id,
      'targetStatus',
      props.targetStatus,
      TARGET_STATUS_FIELDS
    );
    this.targetStatus = targetStatus;
    this.gridBounds = props.gridBounds;
    if (this.targetCount !== undefined) {
      validateSinglePackedView(this.targetCount, ['uint32'], `${id} targetCount`);
      validateViewLength(id, 'targetCount', this.targetCount, 1);
    }
    if (this.targetValidity !== undefined) {
      validateSinglePackedView(this.targetValidity, ['uint32'], `${id} targetValidity`);
      validateViewLength(id, 'targetValidity', this.targetValidity, targetCount);
    }
    if (this.gridBounds !== undefined) {
      validateRequirement(
        id,
        frame.cameraKind === 'orthographic',
        'gridBounds requires an orthographic frame'
      );
      validateSinglePackedView(this.gridBounds, ['float32'], `${id} gridBounds`);
      validateViewLength(
        id,
        'gridBounds',
        this.gridBounds,
        GPU_SPLAT_ELEVATION_PROFILE_GRID_BOUNDS_LENGTH
      );
    }
    this.parameters = parameters;
    if (parameters) {
      validateSinglePackedView(parameters, ['float32'], `${id} parameters`);
      validateViewLength(id, 'parameters', parameters, GPU_SPLAT_VIEWSHED_PARAMETER_LENGTH);
    } else {
      this.literalSettings = getGPUSplatViewshedParameterValues(props, id);
    }
    this.maximumTileSplats = props.maximumTileSplats ?? GPU_SPLAT_DEFAULT_MAXIMUM_TILE_SPLATS;
    validateCapacity(
      id,
      'maximumTileSplats',
      this.maximumTileSplats,
      1,
      GPU_SPLAT_MAXIMUM_TILE_SPLATS,
      'GPU_SPLAT_MAXIMUM_TILE_SPLATS'
    );

    validateRequirement(id, props.output != null, 'output must be given');
    const fields = captureConstructionFields(props.output, [
      'transmittance',
      'targetStatus',
      'occluderRows',
      'occluderDepths',
      'status'
    ]);
    validateSplatWritableStatus(id, fields.status, STATUS_FIELDS);
    const status = captureConstructionFields(fields.status, STATUS_FIELDS);
    this.output = {...fields, status};

    const outputs: Record<string, GraphDataView> = {};
    for (const [name, view, format, length, optional] of [
      ['transmittance', fields.transmittance, 'float32', targetCount, false],
      ['targetStatus', fields.targetStatus, 'uint32', targetCount, false],
      ['occluderRows', fields.occluderRows, 'uint32', targetCount, true],
      ['occluderDepths', fields.occluderDepths, 'float32', targetCount, true],
      ['status.visibleCount', status.visibleCount, 'uint32', 1, false],
      ['status.candidateOverflow', status.candidateOverflow, 'uint32', 1, false]
    ] as const) {
      if (optional && view === undefined) continue;
      validateRequirement(id, view != null, `output.${name} must be given`);
      validateSinglePackedView(view, [format], `${id} output.${name}`);
      validateViewLength(id, `output.${name}`, view, length);
      outputs[`output.${name}`] = view;
    }
    const inputs = {
      targets,
      targetValidity: this.targetValidity,
      targetCount: this.targetCount,
      ...Object.fromEntries(
        Object.entries(targetStatus).map(([name, view]) => [`targetStatus.${name}`, view])
      ),
      gridBounds: this.gridBounds,
      parameters,
      'frame.cameraParameters': frame.cameraParameters,
      'frame.records': frame.records,
      'frame.tileOffsets': frame.tileOffsets,
      'frame.sceneRows': frame.sceneRows,
      ...Object.fromEntries(
        Object.entries(frame.status).map(([name, view]) => [`frame.status.${name}`, view])
      )
    };
    validateGraphOutputsDisjointFromInputs(id, outputs, inputs);
    const outputBuffers = new Map<unknown, string>();
    for (const [name, view] of Object.entries(outputs)) {
      const buffer = getGraphViewPhysicalBufferIdentity(view);
      const previous = outputBuffers.get(buffer);
      validateRequirement(
        id,
        previous === undefined,
        `${name} must use a different buffer from ${previous}`
      );
      outputBuffers.set(buffer, name);
    }
    this.views = [...Object.values(inputs), ...Object.values(outputs)];
    // Reset, project, composite, publish, and the 256-way reduction levels plus publication.
    const reductionLevels = Math.max(1, Math.ceil(Math.log2(targetCount) / 8));
    // The shared builder checks tiles in a separate pass when there are no query invocations.
    const hasCandidates = frame.rowCount > 0 && frame.sceneRows.length > 0;
    const needsEmptyBatchTileCheck =
      hasCandidates && frame.sceneRows.length > this.maximumTileSplats;
    const targetLossViews = TARGET_STATUS_FIELDS.map(
      name => [`targetStatus.${name}`, targetStatus[name]] as const
    );
    this.boundViews = {
      targetCount: this.targetCount,
      ...Object.fromEntries(targetLossViews),
      'frame.status.overflow': frame.status.overflow,
      'frame.status.precisionCullCount': frame.status.precisionCullCount,
      'output.status.visibleCount': status.visibleCount,
      'output.status.candidateOverflow': status.candidateOverflow,
      'frame.tileOffsets':
        hasCandidates && (targetCount > 0 || needsEmptyBatchTileCheck)
          ? frame.tileOffsets
          : undefined,
      ...(targetCount > 0 && {
        targets,
        targetValidity: this.targetValidity,
        gridBounds: this.gridBounds,
        parameters,
        'frame.cameraParameters': frame.cameraParameters,
        'frame.records': hasCandidates ? frame.records : undefined,
        'frame.sceneRows': hasCandidates ? frame.sceneRows : undefined,
        ...outputs
      })
    };
    const targetLossNodeCount = Number(
      Boolean(this.targetCount) || targetLossViews.some(([, view]) => view !== undefined)
    );
    this.estimatedCommandNodeCount = targetCount
      ? 5 +
        reductionLevels +
        Number(!parameters) +
        targetLossNodeCount +
        Number(frame.cameraKind === 'orthographic' && !this.gridBounds)
      : 2 + Number(needsEmptyBatchTileCheck) + targetLossNodeCount;
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  /** Declares target projection, the shared tile walk, per-target publication and count. */
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {
      id,
      frame,
      targets,
      targetValidity,
      targetCount,
      parameters,
      literalSettings,
      maximumTileSplats,
      output
    } = this;
    const targetCapacity = targets.length;
    const scratchBytes = targetCapacity * RESULT_WORD_COUNT * Uint32Array.BYTES_PER_ELEMENT;
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      'viewshed result scratch',
      scratchBytes,
      'reduce the target batch size'
    );
    validateCapacity(
      id,
      'viewshed result scratch byteLength',
      scratchBytes,
      0,
      graph.device.limits.maxBufferSize,
      'device.limits.maxBufferSize'
    );
    validateGraphViewsBelongToGraph(id, graph, this.views);
    validateGraphChunkBindingRanges(graph, id, this.boundViews);
    const positions = createTransientView(
      graph,
      `${id}-query-positions`,
      'float32x2',
      targetCapacity
    );
    const compositeProps = {
      id,
      operation: OPERATION,
      frame,
      dispatch: {kind: 'positions' as const, positions},
      maximumTileSplats,
      parameters,
      initialParameterValues: literalSettings,
      candidateOverflow: output.status.candidateOverflow
    };
    if (targetCapacity === 0) {
      return [
        ...getSplatCompositeNodes(graph, prepareSplatComposite({...compositeProps, finish: ''})),
        createFillNode(graph, {
          id: `${id}-visible-count`,
          operation: OPERATION,
          view: output.status.visibleCount,
          type: 'u32',
          value: '0u'
        }),
        ...this.getTargetLossNodes(graph)
      ];
    }
    const orthographic = frame.cameraKind === 'orthographic';
    const gridBounds = orthographic
      ? (this.gridBounds ??
        createTransientView(
          graph,
          `${id}-grid-bounds`,
          'float32',
          GPU_SPLAT_ELEVATION_PROFILE_GRID_BOUNDS_LENGTH
        ))
      : undefined;
    const boundsNodes =
      gridBounds && !this.gridBounds
        ? [
            getSplatProfileNominalBoundsNode(
              graph,
              id,
              frame.cameraParameters,
              gridBounds,
              frame.width,
              frame.height
            )
          ]
        : [];
    const queryData = createTransientView(graph, `${id}-query-data`, 'float32x2', targetCapacity);
    const samples = createTransientView(
      graph,
      `${id}-samples`,
      'uint32',
      targetCapacity * RESULT_WORD_COUNT
    );
    const visibleFlags = createTransientView(
      graph,
      `${id}-visible-flags`,
      'uint32',
      targetCapacity
    );
    const project = createWGSLKernelNode(graph, {
      id: `${id}-project-targets`,
      operation: OPERATION,
      invocationCount: targetCapacity,
      bindings: [
        getWGSLKernelBinding('camera', frame.cameraParameters),
        getWGSLKernelBinding('targets', targets),
        getWGSLKernelBinding('positions', positions, 'read_write'),
        getWGSLKernelBinding('queryData', queryData, 'read_write'),
        ...(targetValidity ? [getWGSLKernelBinding('targetValidity', targetValidity)] : []),
        ...(targetCount ? [getWGSLKernelBinding('targetCount', targetCount)] : []),
        ...(gridBounds ? [getWGSLKernelBinding('gridBounds', gridBounds)] : [])
      ],
      declarations: orthographic
        ? VIEWSHED_CAMERA_WGSL + SPLAT_NADIR_BOUNDS_WGSL
        : VIEWSHED_CAMERA_WGSL,
      body: /* wgsl */ `
let targetAddress = targetsOffset + 3u * index;
let positionAddress = positionsOffset + 2u * index;
let dataAddress = queryDataOffset + 2u * index;
positions[positionAddress] = -1.0;
positions[positionAddress + 1u] = -1.0;
queryData[dataAddress] = 0.0;
queryData[dataAddress + 1u] = ${GPU_SPLAT_VIEWSHED_STATUS_INVALID}.0;
${
  targetCount
    ? `if (index >= targetCount[targetCountOffset]) {
  queryData[dataAddress + 1u] = ${GPU_SPLAT_VIEWSHED_STATUS_INACTIVE}.0;
  return;
}`
    : ''
}
${targetValidity ? 'if (targetValidity[targetValidityOffset + index] == 0u) { return; }' : ''}
let scenePosition = vec3f(targets[targetAddress], targets[targetAddress + 1u], targets[targetAddress + 2u]);
if (!isFiniteViewshedPoint(scenePosition)) { return; }
let cameraRotation = mat3x3f(
  readViewshedCameraColumn(0u), readViewshedCameraColumn(4u), readViewshedCameraColumn(8u)
);
let translation = readViewshedCameraColumn(12u);
let centre = getSplatCameraSpacePoint(scenePosition, cameraRotation, translation);
if (!isFiniteViewshedPoint(centre)) { return; }
queryData[dataAddress + 1u] = ${GPU_SPLAT_VIEWSHED_STATUS_OUTSIDE}.0;
${
  orthographic
    ? `
if (readCamera(${SPLAT_CAMERA_LAYOUT.hasNadirBottomElevation}u) == 1.0) {
  let bottomElevation = readCamera(${SPLAT_CAMERA_LAYOUT.nadirBottomElevation}u);
  if (!isSplatFinite(bottomElevation) || scenePosition.z < bottomElevation) { return; }
} else if (centre.z > readCamera(${SPLAT_CAMERA_LAYOUT.far}u)) { return; }
`
    : `if (centre.z > readCamera(${SPLAT_CAMERA_LAYOUT.far}u)) { return; }`
}
let scale = vec2f(readCamera(${SPLAT_CAMERA_LAYOUT.scaleX}u), readCamera(${SPLAT_CAMERA_LAYOUT.scaleY}u));
let principal = vec2f(readCamera(${SPLAT_CAMERA_LAYOUT.principalPointX}u), readCamera(${SPLAT_CAMERA_LAYOUT.principalPointY}u));
if (!isSplatFinite(scale.x) || !isSplatFinite(scale.y) || any(scale <= vec2f(0.0))) { return; }
${
  orthographic
    ? `
var pixel = centre.xy * scale + principal;
if (all(cameraRotation[0] == vec3f(1.0, 0.0, 0.0))
    && all(cameraRotation[1] == vec3f(0.0, -1.0, 0.0))
    && all(cameraRotation[2] == vec3f(0.0, 0.0, -1.0))
    && all(scale >= vec2f(0x1p-126f))) {
  let bounds = vec4f(gridBounds[gridBoundsOffset], gridBounds[gridBoundsOffset + 1u],
    gridBounds[gridBoundsOffset + 2u], gridBounds[gridBoundsOffset + 3u]);
  if (!isSplatInsideNadirBounds(scenePosition.xy, bounds)) { return; }
  pixel = vec2f(
    getSplatNadirPixelCoordinate(scenePosition.x, translation.x, scale.x, principal.x, ${frame.width}.0),
    getSplatNadirPixelCoordinate(-scenePosition.y, translation.y, scale.y, principal.y, ${frame.height}.0)
  );
}
`
    : `
if (centre.z < 0x1p-126f) { return; }
let pixel = vec2f(
  getSplatPerspectivePixelCoordinate(centre.x, scale.x, centre.z),
  getSplatPerspectivePixelCoordinate(centre.y, scale.y, centre.z)
) + principal;
`
}
positions[positionAddress] = pixel.x;
positions[positionAddress + 1u] = pixel.y;
queryData[dataAddress] = centre.z;`
    });
    const trackOccluder = Boolean(output.occluderRows || output.occluderDepths);
    const plan = prepareSplatComposite({
      ...compositeProps,
      walk: 'ordered',
      includePreciseCompositing: true,
      includeFirstOmittedDepth: true,
      inputs: {queryData},
      outputs: {samples},
      declarations: VIEWSHED_DEPTH_WGSL,
      initialize: /* wgsl */ `
let targetDepth = readQueryData(index).x;
let depthBias = readParameters(2u);
var greatestDrop = vec2f(0.0);
var occluderRow = ${NO_OCCLUDER_ROW}u;
var occluderDepth = 0.0;`,
      visit: /* wgsl */ `
if (!precedesViewshedTarget(depth, targetDepth, depthBias, roundingMask)) {
  break;
}
${
  trackOccluder
    ? `if (isSplatWeightGreater(visitWeight, greatestDrop)) {
  greatestDrop = visitWeight;
  occluderRow = row;
  occluderDepth = depth;
}`
    : ''
}`,
      finish: /* wgsl */ `
var targetCode = u32(readQueryData(index).y);
var result = 0.0;
if (!outside) {
  result = transmittance;
  let visibilityThreshold = vec2f(readParameters(1u), 0.0);
  targetCode = select(
    ${GPU_SPLAT_VIEWSHED_STATUS_OCCLUDED}u, ${GPU_SPLAT_VIEWSHED_STATUS_VISIBLE}u,
    !isSplatBelowFloor(remainingTransparency, visibilityThreshold)
  );
  if (truncated && walkWouldContinue &&
      (!isFiniteValue(firstOmittedDepth) ||
        precedesViewshedTarget(firstOmittedDepth, targetDepth, depthBias, roundingMask))) {
    targetCode = ${GPU_SPLAT_VIEWSHED_STATUS_TRUNCATED}u;
  }
}
let address = index * ${RESULT_WORD_COUNT}u;
writeSamples(address, bitcast<u32>(result));
writeSamples(address + 1u, targetCode);
writeSamples(address + 2u, occluderRow);
writeSamples(address + 3u, bitcast<u32>(occluderDepth));`
    });
    const {transmittance, targetStatus, occluderRows, occluderDepths, status} = output;
    return [
      ...boundsNodes,
      project,
      ...getSplatCompositeNodes(graph, plan),
      ...this.getTargetLossNodes(graph),
      createWGSLKernelNode(graph, {
        id: `${id}-publish`,
        operation: OPERATION,
        invocationCount: targetCapacity,
        bindings: [
          getWGSLKernelBinding('samples', samples),
          getWGSLKernelBinding('transmittance', transmittance, 'read_write'),
          getWGSLKernelBinding('targetStatus', targetStatus, 'read_write'),
          getWGSLKernelBinding('visibleFlags', visibleFlags, 'read_write'),
          ...(occluderRows
            ? [getWGSLKernelBinding('occluderRows', occluderRows, 'read_write')]
            : []),
          ...(occluderDepths
            ? [getWGSLKernelBinding('occluderDepths', occluderDepths, 'read_write')]
            : [])
        ],
        body: /* wgsl */ `
let address = samplesOffset + index * ${RESULT_WORD_COUNT}u;
let code = samples[address + 1u];
transmittance[transmittanceOffset + index] = bitcast<f32>(samples[address]);
targetStatus[targetStatusOffset + index] = code;
visibleFlags[visibleFlagsOffset + index] = select(0u, 1u, code == ${GPU_SPLAT_VIEWSHED_STATUS_VISIBLE}u);
${occluderRows ? 'occluderRows[occluderRowsOffset + index] = samples[address + 2u];' : ''}
${occluderDepths ? 'occluderDepths[occluderDepthsOffset + index] = bitcast<f32>(samples[address + 3u]);' : ''}`
      }),
      ...new GPUReduction({
        id: `${id}-visible-count`,
        operation: 'sum',
        input: visibleFlags,
        output: status.visibleCount
      }).getCommandNodes(graph)
    ];
  }

  private getTargetLossNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): GPUCommandNode<Parameters>[] {
    const evidence = {
      targetCount: this.targetCount,
      targetOverflow: this.targetStatus.overflow,
      targetCandidateOverflow: this.targetStatus.candidateOverflow,
      targetComplete: this.targetStatus.complete,
      targetApproximation: this.targetStatus.approximation
    };
    const checks = [
      evidence.targetCount && `targetCount[targetCountOffset] > ${this.targets.length}u`,
      evidence.targetOverflow && 'targetOverflow[targetOverflowOffset] != 0u',
      evidence.targetCandidateOverflow &&
        'targetCandidateOverflow[targetCandidateOverflowOffset] != 0u',
      evidence.targetComplete && 'targetComplete[targetCompleteOffset] == 0u',
      evidence.targetApproximation && 'targetApproximation[targetApproximationOffset] != 0u'
    ].filter(Boolean);
    if (checks.length === 0) return [];
    return [
      createWGSLKernelNode(graph, {
        id: `${this.id}-target-loss`,
        operation: OPERATION,
        invocationCount: 1,
        bindings: [
          ...Object.entries(evidence).flatMap(([name, view]) =>
            view ? [getWGSLKernelBinding(name, view)] : []
          ),
          getWGSLKernelBinding(
            'candidateOverflow',
            this.output.status.candidateOverflow,
            'read_write'
          )
        ],
        body: `if (${checks.join(' || ')}) { candidateOverflow[candidateOverflowOffset] = 1u; }`
      })
    ];
  }
}
