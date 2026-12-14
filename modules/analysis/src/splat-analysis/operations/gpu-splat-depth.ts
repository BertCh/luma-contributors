// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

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
import type {GPUBoundedResultStatusPort} from '../../analysis-core/contracts/status';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {createSpatialStatisticsParameterNodes} from '../../analysis-core/kernels/spatial-statistics-parameter-nodes';
import {
  getSplatCompositeNodes,
  prepareSplatComposite,
  validateSplatCompositeThreshold
} from './splat-composite-nodes';
import {
  getSplatDepthHooks,
  getSplatDepthInvalidCountNode,
  getSplatDepthParameterNode,
  getSplatDepthPublishNodes,
  type SplatDepthDestination
} from './splat-depth-nodes';
import {
  createSplatPrecisionCullCountView,
  snapshotSplatFrameStatus,
  validateSplatFramePortSnapshot,
  type GPUSplatFramePort
} from './splat-frame-port';
import {
  GPU_SPLAT_CAMERA_PARAMETER_LENGTH,
  GPU_SPLAT_DEFAULT_FIRST_SURFACE_OPACITY,
  GPU_SPLAT_DEFAULT_MAXIMUM_TILE_SPLATS,
  GPU_SPLAT_DEFAULT_MINIMUM_ALPHA,
  GPU_SPLAT_MAXIMUM_TILE_SPLATS
} from './splat-limits';
import {
  snapshotSplatScene,
  validateSplatScene,
  validateSplatWritableStatus,
  type GPUSplatScene
} from './splat-scene';

const IDENTIFIER = 'gpu-splat-depth';
const STATUS_FIELDS = ['candidateOverflow', 'invalidCount', 'precisionCullCount'] as const;

/** Float32 words in the depth settings view. */
export const GPU_SPLAT_DEPTH_PARAMETER_LENGTH = 3;

/** Per-frame thresholds used by the depth walk and the selected products. */
export type GPUSplatDepthSettings = {
  /** Smallest contributing alpha, in [0, 1]. Defaults to 1 / 255. */
  minimumAlpha?: number;
  /** Smallest final accumulated opacity for any valid depth, in [0, 1]. Defaults to 1 / 255. */
  minimumOpacity?: number;
  /** Accumulated opacity at the first surface, in [0, 1]. Defaults to 0.5. */
  firstSurfaceOpacity?: number;
};

/** Packs `[minimumAlpha, minimumOpacity, firstSurfaceOpacity]` for a float32 GPUParameterBuffer. */
export function getGPUSplatDepthParameterValues(
  settings: GPUSplatDepthSettings = {},
  id = IDENTIFIER
): Float32Array {
  const minimumAlpha = settings.minimumAlpha ?? GPU_SPLAT_DEFAULT_MINIMUM_ALPHA;
  const minimumOpacity = settings.minimumOpacity ?? GPU_SPLAT_DEFAULT_MINIMUM_ALPHA;
  const firstSurfaceOpacity =
    settings.firstSurfaceOpacity ?? GPU_SPLAT_DEFAULT_FIRST_SURFACE_OPACITY;
  validateSplatCompositeThreshold(id, 'minimumAlpha', minimumAlpha);
  validateSplatCompositeThreshold(id, 'minimumOpacity', minimumOpacity);
  validateSplatCompositeThreshold(id, 'firstSurfaceOpacity', firstSurfaceOpacity);
  return new Float32Array([minimumAlpha, minimumOpacity, firstSurfaceOpacity]);
}

/** One caller-owned, packed depth raster and its independent validity raster. */
export type GPUSplatDepthRaster = {
  /** Depth in scene length units, or zero for an invalid pixel. */
  depth: GraphDataView<'float32'>;
  /** One for a valid depth, zero otherwise. */
  validity: GraphDataView<'uint32'>;
};

type DepthProducts = {
  /** Weight-normalized mean depth, requiring a usable positive weight sum. */
  expected?: GPUSplatDepthRaster;
  /** Depth at the first crossing of cumulative opacity 0.5. */
  median?: GPUSplatDepthRaster;
  /** Depth at the first crossing of firstSurfaceOpacity. */
  firstSurface?: GPUSplatDepthRaster;
  /** Depth of the largest blending weight, ties resolved by frame order. */
  maximumWeight?: GPUSplatDepthRaster;
};

/** Rule used to select or combine depths along a ray. */
export type GPUSplatDepthStatistic = 'expected' | 'median' | 'first-surface' | 'maximum-weight';

const SPLAT_DEPTH_STATISTICS = Object.freeze({
  expected: 'expected',
  median: 'median',
  firstSurface: 'first-surface',
  maximumWeight: 'maximum-weight'
} as const satisfies Record<keyof DepthProducts, GPUSplatDepthStatistic>);

type DepthProduct = keyof typeof SPLAT_DEPTH_STATISTICS;

/** Fixed product order used to assign the private scratch lanes. */
const SPLAT_DEPTH_PRODUCTS = [
  'expected',
  'median',
  'firstSurface',
  'maximumWeight'
] as const satisfies readonly DepthProduct[];

/** Caller-owned, row-major rasters with row 0 at the top. Request at least one product. */
export type GPUSplatDepthOutput = Pick<DepthProducts, DepthProduct> & {
  /** Scalar diagnostics, overwritten on every submission. */
  status: Required<Pick<GPUBoundedResultStatusPort, 'candidateOverflow'>> & {
    /** Optional copy of the frame's invalid-row count. Requires frame.status.invalidCount. */
    invalidCount?: GPUBoundedResultStatusPort['invalidCount'];
    /** Optional destination for the frame's projection precision cull count. */
    precisionCullCount?: GraphDataView<'uint32'>;
  };
} & {
    [Product in DepthProduct]-?: Required<Pick<DepthProducts, Product>>;
  }[DepthProduct];

type SplatDepthStatus = Readonly<GPUSplatDepthOutput['status']> & {
  readonly precisionCullCount: GraphDataView<'uint32'>;
};

/** One depth product with the metadata required to interpret its values and validity. */
export type GPUSplatDepthRasterPort<Product extends DepthProduct = DepthProduct> =
  Readonly<GPUSplatDepthRaster> & {
    /** Statistic used to select or combine depths along the pixel ray. */
    readonly statistic: (typeof SPLAT_DEPTH_STATISTICS)[Product];
    /** Camera z, or signed distance along the perspective pixel ray. */
    readonly depthKind: 'z' | 'range';
    /** How the depth of each contributing Gaussian was sampled. */
    readonly splatDepth: 'center' | 'ray-maximum';
    /** Camera projection that produced the raster. Range is perspective only. */
    readonly cameraKind: 'perspective' | 'orthographic';
    /** The original live camera parameters from the frame. */
    readonly cameraParameters: GraphDataView<'float32'>;
    /** Number of columns. */
    readonly width: number;
    /** Number of rows, starting at the top. */
    readonly height: number;
    /** Depth producer status. Check candidateOverflow and precisionCullCount for loss. */
    readonly status: SplatDepthStatus;
  };

/** Readable descriptors with required keys for products guaranteed by the output selection. */
export type GPUSplatDepthPort<Output extends GPUSplatDepthOutput = GPUSplatDepthOutput> = {
  readonly [Product in DepthProduct]?: GPUSplatDepthRasterPort<Product>;
} & {
  readonly [Product in keyof Output as Product extends DepthProduct
    ? Product
    : never]: Product extends DepthProduct
    ? GPUSplatDepthRasterPort<Product> | Extract<Output[Product], undefined>
    : never;
} & {
  /** Same scalar views shared by all requested products. */
  readonly status: GPUSplatDepthRasterPort['status'];
};

type DepthOutputKeys<Selection> = Selection extends unknown ? keyof Selection : never;

/** Frame, depth semantics, settings, and caller-owned raster destinations. */
export type GPUSplatDepthProps<Output extends GPUSplatDepthOutput = GPUSplatDepthOutput> =
  GPUSplatDepthSettings & {
    /** Graph node ID prefix. */
    id?: string;
    /** Perspective or orthographic frame of the same scene and camera. */
    frame: GPUSplatFramePort;
    /** Packed runtime settings, which override literal thresholds when supplied. */
    parameters?: GraphDataView<'float32'>;
    /** Bounds the listed rows inspected per pixel. Defaults to 4096. */
    maximumTileSplats?: number;
    /** Local Cartesian coordinates with linear units. Defaults to native planar. */
    spatialContext?: GPUSpatialContext;
    /** Camera z (default) or signed distance along a perspective pixel ray. */
    depthKind?: 'z' | 'range';
    /** Caller-owned destinations, each on a separate buffer from all inputs and other outputs. */
    output: Output &
      Record<Exclude<DepthOutputKeys<Output>, keyof GPUSplatDepthOutput>, never> & {
        status: Record<
          Exclude<DepthOutputKeys<Output['status']>, keyof GPUSplatDepthOutput['status']>,
          never
        >;
      };
  } & (
      | {
          /** Use the record's camera z of the splat centre. The default. */
          splatDepth?: 'center';
          scene?: never;
        }
      | {
          /** Compute the depth of the maximum of a Gaussian along the pixel's ray. */
          splatDepth: 'ray-maximum';
          /** Original packed scene columns in the same row order as the frame. */
          scene: GPUSplatScene;
        }
    );

/**
 * Computes four float32 depth products from a perspective or orthographic Gaussian splat frame.
 * At each pixel centre, front-to-back weight is `w = T * alpha`. Expected depth is
 * `sum(w * depth) / sum(w)` with a usable divisor.
 * Median reports the depth of the first row with remaining transparency at most 0.5.
 * First surface reports the depth of the first row reaching firstSurfaceOpacity.
 * Maximum weight reports the depth of the largest two-word weight, with ties by centre depth and
 * then scene row. Every product requires positive weight and final opacity at least minimumOpacity.
 * Invalid or nonfinite depths are zero with validity zero. Minimum opacity defaults to 1/255 and
 * the first-surface threshold to 0.5, as in GPUSplatToDSM and GPUSplatElevationProfile. To match their default
 * ray-maximum sampling on a nadir frame, select splatDepth 'ray-maximum' with the original scene and
 * depthKind 'z'. The Depth default is 'center'.
 *
 * Per-frame: frame records, lists, camera and status contents, optional scene contents, and
 * minimumAlpha, minimumOpacity and firstSurfaceOpacity through parameters. When parameters are
 * omitted, thresholds come from constructor literals or defaults. Compile-time: id, spatialContext,
 * frame and scene shapes and bindings, parameters binding, maximumTileSplats, splatDepth, depthKind,
 * and output selection, shapes and bindings. All views are single packed views.
 *
 * With splatDepth 'center', each row uses the record depth. With 'ray-maximum', the
 * Gaussian peaks at `r^T P (mu - o) / (r^T P r)`, where o is the ray origin, r is its
 * scene-frame direction with camera z equal to one, and P is inverse covariance. The
 * record's centre depth is used when that computation cannot produce a finite result with a
 * usable positive denominator. Very thin splats can overflow the float32 ray metric and use that
 * fallback. In orthographic views, adding the camera translation can round away a small
 * centre-to-ray displacement before the pixel offset is subtracted. Use a camera-local scene
 * origin when the displacement is smaller than the precision of that intermediate sum.
 * Perspective range is `z * length((u - cx) / fx,
 * (v - cy) / fy, 1)` per sample, positive in front of the camera and negative behind it.
 * The port identifies the statistic, units and sampling mode. A signed ray maximum can be valid here.
 * Perspective observation consumers require positive camera z, converting perspective range
 * to z when supported. Orthographic camera z can be signed. A slice is a section and has no depth.
 *
 * Orthographic alpha at zero low pass agrees with GPUSplatRaycast for commonly eligible rows.
 * A frame tests centre-depth bounds and conservatively lists entire tiles. Raycast tests peak
 * distance against the segment and applies a per-response Mahalanobis support cutoff. Ordered
 * products also require the frame's centre-depth order to agree with Raycast's peak-distance order.
 * The ordered image walk uses capped alpha and stops when remaining transparency falls below 1e-4.
 *
 * GPU_SPLAT_MAXIMUM_TILE_SPLATS (65536) bounds per-pixel work, GPU_SPLAT_MAXIMUM_TILE_SIZE
 * (64) bounds the tile edge, and GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS (8192) bounds each axis
 * and preserves pixel-centre precision. Each bound range must fit the device storage binding;
 * the result scratch also requires four bytes per pixel per requested product in one binding
 * and must fit maxBufferSize. GPU_MAXIMUM_COMMAND_NODE_COUNT (32768) bounds graph declaration
 * work. Depth declares at most eight nodes.
 *
 * Masked, invalid and culled rows were excluded by the frame. The optional invalidCount
 * forwards the frame's count of invalid unmasked rows. The required candidateOverflow is one
 * when the frame reports pair capacity loss or any tile exceeds maximumTileSplats, including
 * when the walk could stop early. The port always exposes the frame's precisionCullCount in a
 * caller destination or graph-owned storage. All status words are rewritten every run. Truncated rasters retain
 * the values computed from the available candidates.
 * Use local Cartesian coordinates near the origin for float32 precision. Recenter distant scenes
 * with GPUSplatTransform. Depth consumes existing projected support and does not reproject or
 * reorder the scene, fill gaps, infer terrain, or render colour.
 */
export class GPUSplatDepth<Output extends GPUSplatDepthOutput = GPUSplatDepthOutput>
  implements GPUCommandNodeProducer
{
  /** Contributor ID and graph node prefix. */
  readonly id: string;
  /** Exact command count for this frame and output shape. */
  readonly estimatedCommandNodeCount: number;
  /** Resolved local Cartesian spatial context. */
  readonly spatialContext: GPUSpatialContext;
  /** Requested depth products with camera, units, sampling, validity, and scalar status. */
  readonly port: GPUSplatDepthPort<Output>;

  private readonly frame: GPUSplatFramePort;
  private readonly parameters?: GraphDataView<'float32'>;
  private readonly literalSettings?: Float32Array;
  private readonly packCameraWithSettings: boolean;
  private readonly maximumTileSplats: number;
  private readonly pixelCount: number;
  private readonly products: readonly SplatDepthDestination[];
  private readonly status: SplatDepthStatus;
  private readonly hooks: ReturnType<typeof getSplatDepthHooks>;
  private readonly inputs: Readonly<
    Record<string, GraphDataView<'float32' | 'float32x3' | 'float32x4'>>
  >;
  private readonly boundViews: Readonly<Record<string, GraphDataView | undefined>>;
  private readonly suppliedViews: readonly (GraphDataView | undefined)[];

  /** Captures and validates the frame, scene and writable port maps. */
  constructor(sourceProps: GPUSplatDepthProps<Output>) {
    const props = captureConstructionFields(sourceProps, [
      'id',
      'frame',
      'scene',
      'parameters',
      'maximumTileSplats',
      'spatialContext',
      'depthKind',
      'splatDepth',
      'output',
      'minimumAlpha',
      'minimumOpacity',
      'firstSurfaceOpacity'
    ]);
    const id = props.id ?? IDENTIFIER;
    this.id = id;
    validateRequirement(id, props.frame != null, 'frame must be given');
    const frame = captureConstructionFields(props.frame, [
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
      ...frame,
      status: snapshotSplatFrameStatus(id, frame.status)
    };
    this.frame = validateSplatFramePortSnapshot(id, frameSnapshot).frame;
    validateRequirement(
      id,
      frame.cameraKind !== 'slice',
      'frame.cameraKind cannot be slice: a section has no depth'
    );
    const perspective = frame.cameraKind === 'perspective';
    const depthKind = props.depthKind ?? 'z';
    validateRequirement(
      id,
      depthKind === 'z' || depthKind === 'range',
      "depthKind must be 'z' or 'range'"
    );
    const range = depthKind === 'range';
    validateRequirement(
      id,
      !range || perspective,
      "depthKind 'range' requires a perspective frame"
    );
    const splatDepth = props.splatDepth ?? 'center';
    validateRequirement(
      id,
      splatDepth === 'center' || splatDepth === 'ray-maximum',
      "splatDepth must be 'center' or 'ray-maximum'"
    );
    const rayMaximum = splatDepth === 'ray-maximum';
    validateRequirement(
      id,
      rayMaximum ? props.scene != null : props.scene === undefined,
      "scene must be supplied exactly when splatDepth is 'ray-maximum'"
    );
    const scene = props.scene === undefined ? undefined : snapshotSplatScene(props.scene);
    if (scene) {
      const rows = validateSplatScene(id, scene);
      validateRequirement(
        id,
        rows === frame.rowCount,
        `scene must have ${frame.rowCount} rows to match frame.rowCount`
      );
    }
    this.spatialContext = resolveGPUSpatialContext(id, props.spatialContext, {
      coordinateSpaces: ['planar'],
      metrics: ['native'],
      measure: 'distance'
    });

    this.maximumTileSplats = props.maximumTileSplats ?? GPU_SPLAT_DEFAULT_MAXIMUM_TILE_SPLATS;
    validateCapacity(
      id,
      'maximumTileSplats',
      this.maximumTileSplats,
      1,
      GPU_SPLAT_MAXIMUM_TILE_SPLATS,
      'GPU_SPLAT_MAXIMUM_TILE_SPLATS'
    );
    const hasCandidates = frame.rowCount > 0 && frame.sceneRows.length > 0;
    this.parameters = hasCandidates ? props.parameters : undefined;
    this.packCameraWithSettings = rayMaximum && hasCandidates;
    const literalSettings =
      props.parameters === undefined ? getGPUSplatDepthParameterValues(props, id) : undefined;
    this.literalSettings = hasCandidates ? literalSettings : undefined;
    if (props.parameters !== undefined) {
      validateSinglePackedView(props.parameters, ['float32'], `${id} parameters`);
      validateViewLength(id, 'parameters', props.parameters, GPU_SPLAT_DEPTH_PARAMETER_LENGTH);
    }

    validateRequirement(id, props.output != null, 'output must be given');
    const output = captureConstructionFields(props.output, [...SPLAT_DEPTH_PRODUCTS, 'status']);
    this.pixelCount = frame.width * frame.height;
    this.products = SPLAT_DEPTH_PRODUCTS.flatMap(name => {
      const requested = output[name];
      if (requested === undefined) return [];
      validateRequirement(
        id,
        requested != null,
        `output.${name} must be a depth and validity raster pair`
      );
      const raster = captureConstructionFields(requested, ['depth', 'validity']);
      validateSinglePackedView(raster.depth, ['float32'], `${id} output.${name}.depth`);
      validateSinglePackedView(raster.validity, ['uint32'], `${id} output.${name}.validity`);
      validateViewLength(id, `output.${name}.depth`, raster.depth, this.pixelCount);
      validateViewLength(id, `output.${name}.validity`, raster.validity, this.pixelCount);
      return [{name, raster}];
    });
    validateRequirement(
      id,
      this.products.length > 0,
      'output must request at least one depth raster'
    );
    validateSplatWritableStatus(id, output.status, STATUS_FIELDS);
    const suppliedStatus = captureConstructionFields(output.status, STATUS_FIELDS);
    for (const name of STATUS_FIELDS) {
      const view = suppliedStatus[name];
      if (name !== 'candidateOverflow' && view === undefined) continue;
      validateRequirement(id, view != null, `output.status.${name} must be given`);
      validateSinglePackedView(view, ['uint32'], `${id} output.status.${name}`);
      validateViewLength(id, `output.status.${name}`, view, 1);
    }
    const frameInvalidCount = this.frame.status.invalidCount;
    validateRequirement(
      id,
      suppliedStatus.invalidCount === undefined || frameInvalidCount !== undefined,
      'output.status.invalidCount requires frame.status.invalidCount'
    );

    const inputs: Record<string, GraphDataView<'float32' | 'float32x3' | 'float32x4'>> = {};
    if (hasCandidates && (rayMaximum || range) && !this.packCameraWithSettings) {
      inputs['camera'] = frame.cameraParameters;
    }
    if (hasCandidates && scene) {
      inputs['positions'] = scene.positions;
      inputs['scales'] = scene.scales;
      inputs['rotations'] = scene.rotations;
    }
    this.inputs = inputs;
    const writableViews: Record<string, GraphDataView> = {
      'output.status.candidateOverflow': suppliedStatus.candidateOverflow
    };
    if (suppliedStatus.invalidCount)
      writableViews['output.status.invalidCount'] = suppliedStatus.invalidCount;
    if (suppliedStatus.precisionCullCount)
      writableViews['output.status.precisionCullCount'] = suppliedStatus.precisionCullCount;
    for (const {name, raster} of this.products) {
      writableViews[`output.${name}.depth`] = raster.depth;
      writableViews[`output.${name}.validity`] = raster.validity;
    }
    const readableViews = {
      parameters: props.parameters,
      'frame.records': frame.records,
      'frame.tileOffsets': frame.tileOffsets,
      'frame.sceneRows': frame.sceneRows,
      'frame.cameraParameters': frame.cameraParameters,
      ...Object.fromEntries(
        Object.entries(this.frame.status).map(([name, view]) => [`frame.status.${name}`, view])
      ),
      'scene.positions': scene?.positions,
      'scene.scales': scene?.scales,
      'scene.rotations': scene?.rotations,
      'scene.opacities': scene?.opacities,
      'scene.colors': scene?.colors,
      'scene.semanticIds': scene?.semanticIds,
      'scene.mask': scene?.mask
    };
    validateGraphOutputsDisjointFromInputs(id, writableViews, readableViews);
    this.suppliedViews = [...Object.values(readableViews), ...Object.values(writableViews)];
    const writableBuffers = new Map<unknown, string>();
    for (const [name, view] of Object.entries(writableViews)) {
      const buffer = getGraphViewPhysicalBufferIdentity(view);
      const previous = writableBuffers.get(buffer);
      validateRequirement(
        id,
        previous === undefined,
        `${name} must use a separate output buffer from ${previous}`
      );
      writableBuffers.set(buffer, name);
    }
    this.boundViews = {
      ...writableViews,
      ...inputs,
      parameters: this.parameters,
      'frame.records': hasCandidates ? frame.records : undefined,
      'frame.tileOffsets': hasCandidates ? frame.tileOffsets : undefined,
      'frame.sceneRows': hasCandidates ? frame.sceneRows : undefined,
      'frame.cameraParameters': this.packCameraWithSettings ? frame.cameraParameters : undefined,
      'frame.status.overflow': this.frame.status.overflow,
      'frame.status.precisionCullCount': this.frame.status.precisionCullCount,
      'frame.status.invalidCount': suppliedStatus.invalidCount ? frameInvalidCount : undefined
    };
    this.hooks = getSplatDepthHooks(this.products, {
      rayMaximum: rayMaximum && hasCandidates,
      range: range && hasCandidates,
      perspective,
      hasCandidates,
      cameraParameterOffset: this.packCameraWithSettings
        ? GPU_SPLAT_DEPTH_PARAMETER_LENGTH
        : undefined
    });
    this.estimatedCommandNodeCount =
      2 +
      Number(hasCandidates && frame.sceneRows.length > this.maximumTileSplats) +
      Math.ceil(this.products.length / 3) +
      Number(this.literalSettings !== undefined) +
      Number(this.packCameraWithSettings) +
      Number(suppliedStatus.invalidCount !== undefined);
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
    this.status = Object.freeze({
      ...suppliedStatus,
      precisionCullCount:
        suppliedStatus.precisionCullCount ??
        createSplatPrecisionCullCountView(id, suppliedStatus.candidateOverflow)
    });
    const rasterMetadata = {
      depthKind,
      splatDepth,
      cameraKind: frame.cameraKind,
      cameraParameters: frame.cameraParameters,
      width: frame.width,
      height: frame.height,
      status: this.status
    };
    // Every supplied raster produces one descriptor under the same key.
    this.port = Object.freeze({
      ...Object.fromEntries(
        this.products.map(({name, raster}) => [
          name,
          Object.freeze({...raster, ...rasterMetadata, statistic: SPLAT_DEPTH_STATISTICS[name]})
        ])
      ),
      status: this.status
    }) as GPUSplatDepthPort<Output>;
  }

  /** Declares a single tile walk and publishes every requested depth, validity and status view. */
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, frame, products, pixelCount, status} = this;
    validateGraphViewsBelongToGraph(id, graph, this.suppliedViews);
    const scratchWords = pixelCount * products.length;
    const scratchBytes = scratchWords * Uint32Array.BYTES_PER_ELEMENT;
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      'depth scratch',
      scratchBytes,
      'reduce the image size or select fewer depth products'
    );
    validateCapacity(
      id,
      'depth scratch byteLength',
      scratchBytes,
      0,
      graph.device.limits.maxBufferSize,
      'device.limits.maxBufferSize'
    );
    validateGraphChunkBindingRanges(graph, id, this.boundViews);
    const depthSamples = createTransientView(graph, `${id}-depth-samples`, 'uint32', scratchWords);
    const nodes: GPUCommandNode<Parameters>[] = [];
    let parameters = this.parameters;
    if (this.literalSettings) {
      const uploaded = createSpatialStatisticsParameterNodes(
        graph,
        `${id}-initial-depth-settings`,
        this.literalSettings
      );
      nodes.push(...uploaded.nodes);
      parameters = uploaded.parameters;
    }
    if (this.packCameraWithSettings) {
      validateRequirement(id, parameters !== undefined, 'ray maximum requires packed settings');
      const packed = createTransientView(
        graph,
        `${id}-packed-parameters`,
        'float32',
        GPU_SPLAT_DEPTH_PARAMETER_LENGTH + GPU_SPLAT_CAMERA_PARAMETER_LENGTH
      );
      nodes.push(getSplatDepthParameterNode(graph, id, parameters, frame.cameraParameters, packed));
      parameters = packed;
    }
    const plan = prepareSplatComposite({
      id,
      operation: 'GPUSplatDepth',
      frame,
      parameters,
      includePreciseCompositing: true,
      maximumTileSplats: this.maximumTileSplats,
      inputs: this.inputs,
      outputs: {depthSamples},
      candidateOverflow: status.candidateOverflow,
      precisionStatus: status,
      ...this.hooks
    });
    nodes.push(...getSplatCompositeNodes(graph, plan));
    nodes.push(...getSplatDepthPublishNodes(graph, id, pixelCount, depthSamples, products));
    if (status.invalidCount && frame.status.invalidCount) {
      nodes.push(
        getSplatDepthInvalidCountNode(graph, id, frame.status.invalidCount, status.invalidCount)
      );
    }
    return nodes;
  }
}
