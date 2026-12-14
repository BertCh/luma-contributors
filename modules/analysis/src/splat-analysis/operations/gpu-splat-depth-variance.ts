// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPUCandidateStatusPort, GPUStatusScalar} from '../../analysis-core/contracts/status';
import {
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCommandNodeBudget,
  validateFiniteNumber,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  getSplatDepthVarianceNodes,
  type SplatDepthVarianceNodeProps
} from './splat-depth-variance-nodes';
import {prepareSplatComposite, validateSplatCompositeThreshold} from './splat-composite-nodes';
import {snapshotSplatFrameStatus, type GPUSplatFramePort} from './splat-frame-port';
import {GPU_SPLAT_DEFAULT_MINIMUM_ALPHA} from './splat-limits';
import {
  snapshotSplatScene,
  validateSplatScene,
  validateSplatWritableStatus,
  type GPUSplatScene
} from './splat-scene';

const IDENTIFIER = 'gpu-splat-depth-variance';

const FRAME_FIELDS = [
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
] as const;

const STATUS_FIELDS = ['ambiguousCount', 'candidateOverflow'] as const;

const OUTPUT_FIELDS = [
  ['variance', 'float32'],
  ['standardDeviation', 'float32'],
  ['interval', 'float32'],
  ['layerCount', 'uint32'],
  ['ambiguity', 'uint32'],
  ['validity', 'uint32']
] as const;

/** Float32 words in the parameters view. */
export const GPU_SPLAT_DEPTH_VARIANCE_PARAMETER_LENGTH = 8;

/** Ambiguity bits, which may be combined in one pixel word. */
export const GPU_SPLAT_DEPTH_VARIANCE_AMBIGUITY = Object.freeze({
  /** No positive weight contributed or final opacity is below minimumOpacity. */
  LOW_OPACITY: 1,
  /** The first of at least two layers holds less than floaterMaximumWeight of the total weight. */
  FLOATER: 2,
  /** At least two layers each hold more than surfaceMinimumWeight of the total weight. */
  MULTIPLE_SURFACES: 4,
  /** Standard deviation exceeds either the absolute limit or the relative limit times absolute mean depth. */
  HIGH_DISPERSION: 8,
  /** The walk exhausted maximumTileSplats with more rows listed and transmittance still at or above the floor. */
  TRUNCATED: 16,
  /** A sampled depth, moment or requested interval exceeds float32 arithmetic. */
  NUMERICAL_FAILURE: 32
} as const);

/** Per-frame compositing, layer and ambiguity thresholds. */
export type GPUSplatDepthVarianceSettings = {
  /** Smallest contributing alpha in [0, 1]. Default 1 / 255. */
  minimumAlpha?: number;
  /** Smallest valid opacity in [0, 1]. Default 1 / 255. */
  minimumOpacity?: number;
  /** An absolute gap strictly above this value starts a new layer. Default 0.25 scene units. */
  layerGap?: number;
  /** Smallest blending weight eligible for layering, in [0, 1]. Default 1 / 255. */
  layerMinimumWeight?: number;
  /** A first layer below this fraction of total blending weight is a floater, in [0, 1]. Default 0.1. */
  floaterMaximumWeight?: number;
  /** Each of two layers must exceed this fraction of total blending weight, in [0, 1]. Default 0.2. */
  surfaceMinimumWeight?: number;
  /** Absolute standard deviation above which depth is flagged. Default 2 scene units. */
  maximumStandardDeviation?: number;
  /** Standard deviation above this fraction of absolute mean depth is flagged. Default 0.5, nonnegative. */
  maximumRelativeStandardDeviation?: number;
};

/**
 * Packs float32 settings in this order: minimumAlpha, minimumOpacity, layerGap,
 * layerMinimumWeight, floaterMaximumWeight, surfaceMinimumWeight, maximumStandardDeviation,
 * maximumRelativeStandardDeviation.
 */
export function getGPUSplatDepthVarianceParameterValues(
  settings: GPUSplatDepthVarianceSettings = {}
): Float32Array {
  return packSettings(IDENTIFIER, settings);
}

function packSettings(id: string, settings: GPUSplatDepthVarianceSettings): Float32Array {
  const entries = [
    ['minimumAlpha', settings.minimumAlpha ?? GPU_SPLAT_DEFAULT_MINIMUM_ALPHA, true],
    ['minimumOpacity', settings.minimumOpacity ?? GPU_SPLAT_DEFAULT_MINIMUM_ALPHA, true],
    ['layerGap', settings.layerGap ?? 0.25, false],
    ['layerMinimumWeight', settings.layerMinimumWeight ?? 1 / 255, true],
    ['floaterMaximumWeight', settings.floaterMaximumWeight ?? 0.1, true],
    ['surfaceMinimumWeight', settings.surfaceMinimumWeight ?? 0.2, true],
    ['maximumStandardDeviation', settings.maximumStandardDeviation ?? 2, false],
    ['maximumRelativeStandardDeviation', settings.maximumRelativeStandardDeviation ?? 0.5, false]
  ] as const;
  for (const [name, value, unitInterval] of entries) {
    if (unitInterval) {
      validateSplatCompositeThreshold(id, name, value);
    } else {
      validateFiniteNumber(id, name, value, 0);
    }
  }
  return new Float32Array(entries.map(([, value]) => value));
}

/** Caller-owned output rasters in row-major order, with row 0 at the top. */
export type GPUSplatDepthVarianceOutput = {
  /** Blending-weighted population variance of the sampled depths, in squared scene units. */
  variance?: GraphDataView<'float32'>;
  /** Square root of the variance, in scene units. */
  standardDeviation?: GraphDataView<'float32'>;
  /** Discrete 84th minus 16th opacity-quantile depth, in scene units. */
  interval?: GraphDataView<'float32'>;
  /** Layers separated by absolute depth gaps between consecutive eligible visits. */
  layerCount?: GraphDataView<'uint32'>;
  /** Bit set from GPU_SPLAT_DEPTH_VARIANCE_AMBIGUITY. Flags are written even at invalid pixels. */
  ambiguity?: GraphDataView<'uint32'>;
  /** One when weight is positive, opacity meets minimumOpacity, and the statistics are usable. */
  validity: GraphDataView<'uint32'>;
  /** Required uint32 scalars rewritten on every submission. */
  status: Required<Pick<GPUCandidateStatusPort, 'candidateOverflow'>> & {
    /** Number of pixels with an ambiguity bit other than LOW_OPACITY. */
    ambiguousCount: GPUStatusScalar;
  };
};

/** Raster views, sampling definition and shape for pairing dispersion with a depth surface. */
export type GPUSplatDepthVariancePort = Readonly<Omit<GPUSplatDepthVarianceOutput, 'status'>> & {
  /** The written variance raster, required for this descriptor. */
  readonly variance: GraphDataView<'float32'>;
  /** Scalar diagnostics from the variance producer. */
  readonly status: Readonly<GPUSplatDepthVarianceOutput['status']>;
  /** Camera z or signed range along a perspective pixel ray. */
  readonly depthKind: 'z' | 'range';
  /** Depth sample selected from each Gaussian. */
  readonly splatDepth: 'center' | 'ray-maximum';
  /** Frame projection. */
  readonly cameraKind: 'perspective' | 'orthographic';
  /** Original packed camera of the frame. */
  readonly cameraParameters: GraphDataView<'float32'>;
  /** Raster columns. */
  readonly width: number;
  /** Raster rows. */
  readonly height: number;
};

type UnavailableDepthVariancePort = Omit<GPUSplatDepthVariancePort, 'variance'> & {
  readonly variance: null;
};

type DepthVariancePortForOutput<Output extends GPUSplatDepthVarianceOutput> = Output extends {
  variance: GraphDataView<'float32'>;
}
  ? GPUSplatDepthVariancePort
  : 'variance' extends keyof Output
    ? GPUSplatDepthVariancePort | UnavailableDepthVariancePort
    : UnavailableDepthVariancePort;

/** Configuration and caller-owned views for the depth-dispersion product. */
export type GPUSplatDepthVarianceProps = GPUSplatDepthVarianceSettings & {
  /** Optional contributor and graph node ID prefix. */
  id?: string;
  /** Perspective or orthographic frame of a local Cartesian scene. */
  frame: GPUSplatFramePort;
  /** Packed per-frame thresholds. If supplied, takes precedence over literal settings. */
  parameters?: GraphDataView<'float32'>;
  /** Compile-time limit on listed rows inspected by a pixel per pass. Default 4096. */
  maximumTileSplats?: number;
  /** Camera z (default) or signed range along a perspective pixel ray. */
  depthKind?: GPUSplatDepthVariancePort['depthKind'];
  /** Local Cartesian coordinates with a native linear metric. Defaults to planar. */
  spatialContext?: GPUSpatialContext;
  /** Each view must use a different buffer from every other output and all inputs. */
  output: GPUSplatDepthVarianceOutput;
} & (
    | {
        /** Use each splat's centre depth. The default. */
        splatDepth?: 'center';
        scene?: never;
      }
    | {
        /** Use the maximum of each Gaussian on the pixel ray. */
        splatDepth: 'ray-maximum';
        /** The original packed scene in the frame's row order. */
        scene: GPUSplatScene;
      }
  );

/**
 * Measures how concentrated the depths along each pixel ray are. For front-to-back blending
 * weights w and sampled depths d, variance is sum(w * (d - mean)^2) / sum(w), with
 * mean = sum(w * d) / sum(w). Standard deviation is sqrt(variance). The central opacity
 * interval is d84 - d16, where dQ is the first depth at which cumulative opacity reaches
 * Q percent of the final opacity. Layer gaps use the magnitude of the difference between
 * consecutive samples meeting layerMinimumWeight in the two-word weight comparison.
 * The walk orders visits by centre depth, with ties by scene row. With exactly two eligible
 * visits, reversing their order preserves the layer count. With three or more nonmonotonic
 * ray-maximum samples, changing the walk order can change the count. Layer fractions use
 * eligible weights over total blending weight.
 *
 * Arithmetic is float32. Weighted online central moments use depth offsets from the first row
 * with a positive normal weight to avoid cancellation at a large common depth. Layer eligibility uses
 * the inclusive weight threshold, including zero if both alpha and weight thresholds allow it.
 * Precision is limited by float32 record spacing (about
 * 0.000061 scene units at depth 1000) and ordinary float32 rounding. Use GPUSplatTransform to
 * recenter distant scenes. Depth differences and moments need to fit float32 for finite
 * dispersion and interval results. Unrepresentable results clear validity and set
 * NUMERICAL_FAILURE. Relative dispersion uses the magnitude of mean depth.
 * At zero mean, any strictly positive deviation exceeds the relative threshold.
 *
 * The default sampling is centre camera z, matching GPUSplatDepth. To match the default
 * ray-maximum sampling of GPUSplatToDSM or GPUSplatElevationProfile at pixel-centre stations,
 * use the same nadir frame and scene with splatDepth 'ray-maximum' and depthKind 'z'.
 * Pair rasters with the same sampling, units and walk settings.
 * Ray-maximum z is rᵀP(μ − o) / (rᵀPr) for ray origin o and z-normalized direction r,
 * Gaussian centre μ and inverse covariance P. An unresolved positive-weight sample clears
 * validity and sets NUMERICAL_FAILURE. Very thin splats can exceed the float32 ray metric.
 * Adding the camera translation before subtracting the orthographic pixel offset can round
 * away small displacements, including when those offsets cancel. Use a camera-local origin
 * when the displacement is smaller than the precision of that sum.
 * Perspective range scales z by the ray's length.
 * The walk keeps centre-depth order in either mode. The interval is the signed difference of
 * the two selected samples, which can be negative when the corrected depths reverse order.
 *
 * **Per-frame** inputs are the contents of the frame, optional scene and parameter views. See
 * GPUSplatDepthVarianceSettings for the eight packed thresholds.
 * **Compile-time** inputs are id, frame kind and shape, view identities and output selection,
 * maximumTileSplats, splatDepth, depthKind, spatialContext and any literal settings.
 *
 * GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS (8192) bounds float32 pixel coordinates.
 * GPU_SPLAT_MAXIMUM_TILE_SIZE (64) bounds the tile edge.
 * GPU_SPLAT_MAXIMUM_TILE_SPLATS (65536) bounds the serial portion of each pass.
 * The frame port bounds its row count at 4,294,967,295 for uint32 addressing. Packed bindings
 * and raster scratch must fit device storage limits. Ray-maximum scratch uses one word per
 * pixel plus a word for a requested variance or deviation and two words for a requested interval.
 * GPU_MAXIMUM_COMMAND_NODE_COUNT (32768)
 * bounds graph size.
 *
 * The frame excludes invalid, masked and culled rows. A valid pixel requires positive
 * contributed weight and opacity at or above minimumOpacity. Invalid pixels get zeros for the
 * depth statistics and layer count. Ambiguity remains diagnostic at every pixel.
 * status.ambiguousCount counts pixels with any ambiguity bit other than LOW_OPACITY even when
 * the ambiguity raster is omitted. status.candidateOverflow propagates frame pair capacity and projection precision loss and reports
 * over-cap tiles. TRUNCATED marks a pixel whose walk would have continued beyond the cap.
 * Truncated prefixes still produce results. All outputs are rewritten on every submission.
 *
 * The coordinate model is a local Cartesian scene. Orthographic z can be signed. Range is
 * perspective only. This product measures dispersion across splats and rejects slice frames.
 */
export class GPUSplatDepthVariance<
  Output extends GPUSplatDepthVarianceOutput = GPUSplatDepthVarianceOutput
> implements GPUCommandNodeProducer
{
  /** Contributor ID and graph node prefix. */
  readonly id: string;
  /** Upper bound on the nodes declared for this frame and requested outputs. */
  readonly estimatedCommandNodeCount: number;
  /** Validated local Cartesian coordinate model. */
  readonly spatialContext: GPUSpatialContext;
  /** Variance view and depth semantics for surface pairing. A null variance marks an unavailable port. */
  readonly port: DepthVariancePortForOutput<Output>;

  private readonly nodeProps: SplatDepthVarianceNodeProps;

  /** Validates and snapshots frame, parameter and output bindings before declaring GPU work. */
  constructor(props: GPUSplatDepthVarianceProps & {output: Output}) {
    const id = props.id ?? IDENTIFIER;
    this.id = id;
    validateRequirement(id, props.frame != null, 'frame must be given');
    const frameFields = captureConstructionFields(props.frame, FRAME_FIELDS);
    validateRequirement(
      id,
      frameFields.cameraKind !== 'slice',
      'frame.cameraKind must be perspective or orthographic'
    );
    const frame = Object.freeze({
      ...frameFields,
      cameraKind: frameFields.cameraKind,
      status: snapshotSplatFrameStatus(id, frameFields.status)
    });
    const {splatDepth = 'center', depthKind = 'z'} = props;
    validateRequirement(
      id,
      splatDepth === 'center' || splatDepth === 'ray-maximum',
      "splatDepth must be 'center' or 'ray-maximum'"
    );
    validateRequirement(
      id,
      depthKind === 'z' || depthKind === 'range',
      "depthKind must be 'z' or 'range'"
    );
    validateRequirement(
      id,
      depthKind !== 'range' || frame.cameraKind === 'perspective',
      "depthKind 'range' requires a perspective frame"
    );
    const suppliedScene = props.scene;
    validateRequirement(
      id,
      splatDepth === 'ray-maximum' ? suppliedScene != null : suppliedScene === undefined,
      "scene must be supplied exactly when splatDepth is 'ray-maximum'"
    );
    const scene = suppliedScene === undefined ? undefined : snapshotSplatScene(suppliedScene);
    if (scene) {
      validateRequirement(
        id,
        validateSplatScene(id, scene) === frame.rowCount,
        `scene must have ${frame.rowCount} rows to match frame.rowCount`
      );
    }
    this.spatialContext = resolveGPUSpatialContext(id, props.spatialContext, {
      coordinateSpaces: ['planar'],
      metrics: ['native'],
      measure: 'distance'
    });
    validateRequirement(id, props.output != null, 'output must be given');
    const outputFields = captureConstructionFields(props.output, [
      'variance',
      'standardDeviation',
      'interval',
      'layerCount',
      'ambiguity',
      'validity',
      'status'
    ]);
    validateSplatWritableStatus(id, outputFields.status, STATUS_FIELDS);
    const status = captureConstructionFields(outputFields.status, STATUS_FIELDS);
    for (const name of STATUS_FIELDS) {
      validateRequirement(id, status[name] != null, `output.status.${name} must be given`);
      validateSinglePackedView(status[name], ['uint32'], `${id} output.status.${name}`);
      validateViewLength(id, `output.status.${name}`, status[name], 1);
    }
    const output = Object.freeze({...outputFields, status});
    validateRequirement(id, output.validity != null, 'output.validity must be given');
    validateRequirement(
      id,
      Boolean(
        output.variance ||
          output.standardDeviation ||
          output.interval ||
          output.layerCount ||
          output.ambiguity
      ),
      'output must include at least one of variance, standardDeviation, interval, layerCount or ambiguity'
    );

    const {parameters, maximumTileSplats} = props;
    const hasCandidates = frame.rowCount > 0 && frame.sceneRows.length > 0;
    const literalSettings = parameters === undefined ? packSettings(id, props) : undefined;
    const initialValues = hasCandidates ? literalSettings : undefined;
    if (parameters) {
      validateSinglePackedView(parameters, ['float32'], `${id} parameters`);
      validateViewLength(id, 'parameters', parameters, GPU_SPLAT_DEPTH_VARIANCE_PARAMETER_LENGTH);
    }

    const additionalOutputs: Record<string, GraphDataView<'float32' | 'uint32'>> = {
      ambiguousCount: status.ambiguousCount
    };
    for (const [name, format] of OUTPUT_FIELDS) {
      const view = output[name];
      if (view === undefined) continue;
      validateSinglePackedView(view, [format], `${id} output.${name}`);
      additionalOutputs[name] = view;
    }
    // Check all caller-owned buffers before allocating graph-owned scratch.
    const plan = prepareSplatComposite({
      id,
      frame,
      parameters,
      initialParameterValues: initialValues,
      inputs: scene && {
        positions: scene.positions,
        scales: scene.scales,
        rotations: scene.rotations,
        opacities: scene.opacities,
        ...(scene.colors ? {colors: scene.colors} : {}),
        ...(scene.semanticIds ? {semanticIds: scene.semanticIds} : {}),
        ...(scene.mask ? {mask: scene.mask} : {})
      },
      maximumTileSplats,
      additionalOutputs,
      candidateOverflow: status.candidateOverflow,
      finish: ''
    });
    const pixelCount = plan.invocationCount;
    for (const [name] of OUTPUT_FIELDS) {
      const view = output[name];
      if (view) validateViewLength(id, `output.${name}`, view, pixelCount);
    }

    const port: GPUSplatDepthVariancePort | UnavailableDepthVariancePort = Object.freeze({
      ...output,
      variance: output.variance ?? null,
      splatDepth,
      depthKind,
      cameraKind: frame.cameraKind,
      cameraParameters: frame.cameraParameters,
      width: frame.width,
      height: frame.height
    });
    // The descriptor's variance field follows the snapshotted output selection.
    this.port = port as DepthVariancePortForOutput<Output>;
    // Preparing the composite already checked the required status views of this frozen frame.
    type ValidatedFrame = typeof frame & Pick<GPUSplatFramePort, 'status'>;
    this.nodeProps = {
      id,
      frame: frame as ValidatedFrame,
      scene,
      depthKind,
      parameters: hasCandidates ? parameters : undefined,
      initialValues,
      maximumTileSplats,
      output,
      pixelCount,
      suppliedViews: plan.views
    };
    // Published GPUReduction uses at least one level, 256 rows per workgroup, then publishes.
    const reductionNodes = 1 + Math.max(1, Math.ceil(Math.log2(pixelCount) / 8));
    this.estimatedCommandNodeCount =
      plan.estimatedCommandNodeCount +
      (output.interval ? plan.estimatedCommandNodeCount - Number(initialValues !== undefined) : 0) +
      Number(hasCandidates && (scene !== undefined || depthKind === 'range')) +
      1 +
      reductionNodes;
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  /** Declares the bounded compositor passes, raster publication and ambiguity count. */
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    return getSplatDepthVarianceNodes(graph, this.nodeProps, GPU_SPLAT_DEPTH_VARIANCE_AMBIGUITY);
  }
}
