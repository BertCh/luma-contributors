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
import {GPUReduction} from '@luma.gl/graph/gpu-primitives';
import {GPURaster} from '@luma.gl/graph/gpu-raster';
import {getGraphViewPhysicalBufferIdentity} from '../../analysis-core/graph-support/buffer-identity';
import {
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import type {GPUCandidateStatusPort, GPUStatusScalar} from '../../analysis-core/contracts/status';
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
import {
  makeGPURasterBand,
  type GPUElevationRaster
} from '../../analysis-core/contracts/raster-band';
import type {GPUSplatDepthStatistic} from './gpu-splat-depth';
import {getRasterGridAffineFromSplatGrid, type GPUSplatRasterGrid} from './splat-camera';
import {
  getSplatCompositeNodes,
  prepareSplatComposite,
  validateSplatCompositeThreshold
} from './splat-composite-nodes';
import {
  snapshotSplatFrameStatus,
  validateSplatFramePortSnapshot,
  type GPUSplatFramePort
} from './splat-frame-port';
import {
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
import {
  getSplatToDSMHooks,
  getSplatToDSMPublishNode,
  getSplatToDSMRaySlopeNode
} from './splat-to-dsm-nodes';

const IDENTIFIER = 'gpu-splat-to-dsm';
const DEFAULT_LAST_SURFACE_MINIMUM_WEIGHT = 1 / 255;
const REDUCTION_NODE_ALLOWANCE = 8;
const STATUS_FIELDS = ['validCount', 'candidateOverflow'] as const;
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

/** Number of float32 words in the live DSM thresholds view. */
export const GPU_SPLAT_TO_DSM_PARAMETER_LENGTH = 4;

/** Selects the depth along the top-down ray used to produce an elevation. */
export type GPUSplatToDSMSurface = GPUSplatDepthStatistic | 'last-surface';

/** Selects centre depth or the maximum of each Gaussian along the cell's vertical ray. */
export type GPUSplatToDSMSplatDepth = 'center' | 'ray-maximum';

/** Per-frame thresholds for the DSM product, all in [0, 1]. */
export type GPUSplatToDSMSettings = {
  /** Smallest contributing alpha. Defaults to 1 / 255. */
  minimumAlpha?: number;
  /** Smallest accumulated opacity for a valid cell. Defaults to 1 / 255. */
  minimumOpacity?: number;
  /** First-surface crossing threshold. Defaults to 0.5. */
  firstSurfaceOpacity?: number;
  /** Least blending weight eligible for last-surface selection. Defaults to 1 / 255. */
  lastSurfaceMinimumWeight?: number;
};

/** Packs [minimumAlpha, minimumOpacity, firstSurfaceOpacity, lastSurfaceMinimumWeight] as float32. */
export function getGPUSplatToDSMParameterValues(
  settings: GPUSplatToDSMSettings = {}
): Float32Array {
  return packDSMSettings(IDENTIFIER, settings);
}

/** Valid-cell count and candidate-loss flag. Both are one-row uint32 views rewritten each run. */
export type GPUSplatToDSMStatus = Required<Pick<GPUCandidateStatusPort, 'candidateOverflow'>> & {
  /** Number of valid cells anywhere in the raster. */
  validCount: GPUStatusScalar;
};

/** Packed row-major DSM rasters, with row 0 at the north edge. */
export type GPUSplatToDSMOutput = {
  /** Float32 scene elevation in each valid cell. Invalid cells are zero-filled. */
  elevations: GraphDataView<'float32'>;
  /** One for a valid elevation and zero for no data. */
  validity: GraphDataView<'uint32'>;
  /** Optional total accumulated opacity at valid cells; zero at invalid cells. */
  opacity?: GraphDataView<'float32'>;
  /** Optional maximum minus minimum contributing elevation at valid cells; zero otherwise. */
  heightRange?: GraphDataView<'float32'>;
  /** Valid-cell count and an indication that frame or tile candidate loss occurred. */
  status: GPUSplatToDSMStatus;
};

/** Inputs, compile-time selections and caller-owned outputs of {@link GPUSplatToDSM}. */
export type GPUSplatToDSMProps = GPUSplatToDSMSettings & {
  /** Optional contributor and graph node ID prefix. */
  id?: string;
  /** Frame built with the orthographic camera from getSplatNadirCamera. */
  frame: GPUSplatFramePort;
  /** Describe the fixed nadir grid to publish the borrowed elevation raster. */
  elevationRaster?: {
    /** The grid used to build the nadir camera on every replay. */
    grid: GPUSplatRasterGrid;
    /** Optional identifier for the band. Defaults to the contributor ID with an elevation suffix. */
    bandId?: string;
    /** Optional datum of scene elevations. */
    verticalDatum?: string;
  };
  /** Compile-time declaration of planar scene coordinates with a native linear metric. */
  spatialContext?: GPUSpatialContext;
  /** Surface to measure. Defaults to first-surface. */
  surface?: GPUSplatToDSMSurface;
  /** Live thresholds from getGPUSplatToDSMParameterValues. Overrides all literal thresholds. */
  parameters?: GraphDataView<'float32'>;
  /** Maximum listed rows visited per cell, default 4096. */
  maximumTileSplats?: number;
  /** Each raster and status word must be in its own buffer, disjoint from all inputs. */
  output: GPUSplatToDSMOutput;
} & (
    | {
        /** Use the camera depth of the splat centre from the frame record. */
        splatDepth: 'center';
        scene?: never;
      }
    | {
        /** Use the peak of each Gaussian along the cell's vertical ray. The default. */
        splatDepth?: 'ray-maximum';
        /** The same packed scene that built the frame, in the same row order. */
        scene: GPUSplatScene;
      }
  );

/**
 * Measures float32 elevation `topElevation - depth` at each north-up cell centre in a local
 * Cartesian scene (x east, y north, z up). The nadir camera's view translation supplies
 * topElevation. Front-to-back blending assigns weight `w = T * alpha` to each contributing
 * row and updates `T *= 1 - alpha`. The walk stops below transmittance 1e-4.
 *
 * First-surface takes the row where `1 - T` first reaches firstSurfaceOpacity, including canopy and
 * buildings. Expected depth is `sum(w * depth) / sum(w)`. Median takes the first row where
 * `T <= 0.5`. Crossing and validity use the walk's two-word transparency before opacity is rounded.
 * Maximum-weight compares both weight words, with exact ties going to the first visit (centre
 * depth then row). Last-surface takes the lowest elevation among visited rows whose individual
 * weight reaches lastSurfaceMinimumWeight. Last-surface measures only the visible walk and
 * cannot recover ground concealed by opaque cover.
 *
 * Ray-maximum uses `d^T P (mu - o) / (d^T P d)` for inverse covariance P and vertical ray
 * `o + t*d`; center uses the frame's centre depth. Evaluated depths leave the frame's centre-depth
 * ordering intact. A ray correction that cannot be resolved in float32 falls back to centre depth.
 * For ray-maximum correction, scales below 2^-126 scene units require quaternion words that
 * prove the corresponding axis is horizontal. Otherwise the raster uses centre depth.
 * Minimum opacity defaults to 1/255 and first-surface opacity to 0.5, as in GPUSplatDepth and
 * GPUSplatElevationProfile. DSM and Profile default to ray-maximum. For matching GPUSplatDepth
 * samples on a nadir frame, supply the same scene, splatDepth 'ray-maximum' and depthKind 'z'.
 * Pair a surface with dispersion computed on the same frame and with the same splatDepth and
 * walk settings. For centre-depth-only variance, select splatDepth 'center' here.
 *
 * Per-frame: frame, scene and output view contents, including the nadir camera and its elevation
 * range; all thresholds in parameters. Without parameters, the four literal settings are fixed
 * at construction. Compile-time: id, frame kind and shape, scene and output view shapes and
 * identities, optional raster selection, elevationRaster metadata, spatialContext, surface,
 * splatDepth and maximumTileSplats.
 *
 * GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS (8192) bounds addressing and keeps pixel centres
 * representable in float32. GPU_SPLAT_MAXIMUM_TILE_SIZE (64) bounds the tile edge.
 * GPU_SPLAT_MAXIMUM_TILE_SPLATS (65536) bounds serial work per pixel. Packed views must fit
 * the device's storage binding limits. GPU_MAXIMUM_COMMAND_NODE_COUNT (32768) bounds graph
 * declaration. Scene columns and output rasters are unchunked.
 *
 * Masked, invalid and culled rows were excluded by the frame. A cell needs positive-weight
 * support, a selected surface, and opacity at least minimumOpacity. Unsupported cells and
 * cells from a non-nadir orthographic camera are zero-filled with validity zero. Optional
 * diagnostics are also zero-filled at invalid cells. A height span that exceeds float32 range
 * is zero-filled. The validCount status tallies valid cells anywhere in the raster, including
 * those in truncated tiles. candidateOverflow is one if the source frame reports pair or
 * projection loss or a tile exceeds the walk cap. Both status words are rewritten each run.
 *
 * This is a visible-surface raster. Ground classification and interpolation are separate steps.
 * Use a local origin before projection; float32 drops fine elevation differences at large offsets.
 */
export class GPUSplatToDSM implements GPUCommandNodeProducer {
  /** Contributor ID and graph node prefix. */
  readonly id: string;
  /** Validated planar coordinate and metric declaration. */
  readonly spatialContext: GPUSpatialContext;
  /** Upper bound on graph nodes for this construction, including published reduction passes. */
  readonly estimatedCommandNodeCount: number;

  private readonly frame: GPUSplatFramePort;
  private readonly scene?: GPUSplatScene;
  private readonly output: GPUSplatToDSMOutput;
  private readonly elevationRaster?: GPUElevationRaster<GPUSplatToDSMStatus>;
  private readonly parameters?: GraphDataView<'float32'>;
  private readonly literalSettings?: Float32Array;
  private readonly maximumTileSplats: number;
  private readonly validCountReduction: GPUReduction<'uint32'>;
  private readonly hooks: ReturnType<typeof getSplatToDSMHooks>;

  /** Validates and snapshots the frame, scene, settings and output maps. */
  constructor(sourceProps: GPUSplatToDSMProps) {
    const props = captureConstructionFields(sourceProps, [
      'id',
      'frame',
      'elevationRaster',
      'scene',
      'spatialContext',
      'surface',
      'splatDepth',
      'parameters',
      'minimumAlpha',
      'minimumOpacity',
      'firstSurfaceOpacity',
      'lastSurfaceMinimumWeight',
      'maximumTileSplats',
      'output'
    ]);
    const id = props.id ?? IDENTIFIER;
    this.id = id;
    this.spatialContext = resolveGPUSpatialContext(id, props.spatialContext, {
      coordinateSpaces: ['planar'],
      metrics: ['native'],
      measure: 'distance'
    });
    validateRequirement(id, props.frame != null, 'frame must be given');
    const frame = captureConstructionFields(props.frame, FRAME_FIELDS);
    validateRequirement(
      id,
      frame.cameraKind === 'orthographic',
      "frame.cameraKind must be 'orthographic' with a nadir camera"
    );
    const frameSnapshot = {
      ...frame,
      status: snapshotSplatFrameStatus(id, frame.status)
    };
    this.frame = validateSplatFramePortSnapshot(id, frameSnapshot).frame;

    const surface = props.surface ?? 'first-surface';
    validateRequirement(
      id,
      surface === 'first-surface' ||
        surface === 'expected' ||
        surface === 'median' ||
        surface === 'maximum-weight' ||
        surface === 'last-surface',
      "surface must be 'first-surface', 'expected', 'median', 'maximum-weight' or 'last-surface'"
    );
    const splatDepth = props.splatDepth ?? 'ray-maximum';
    validateRequirement(
      id,
      splatDepth === 'center' || splatDepth === 'ray-maximum',
      "splatDepth must be 'center' or 'ray-maximum'"
    );
    validateRequirement(
      id,
      splatDepth === 'ray-maximum' ? props.scene != null : props.scene === undefined,
      "scene must be supplied for splatDepth 'ray-maximum' and omitted for 'center'"
    );
    if (props.scene) {
      this.scene = snapshotSplatScene(props.scene);
      validateRequirement(
        id,
        validateSplatScene(id, this.scene) === frame.rowCount,
        `scene must have frame.rowCount (${frame.rowCount}) rows`
      );
    }

    const maximumTileSplats = props.maximumTileSplats ?? GPU_SPLAT_DEFAULT_MAXIMUM_TILE_SPLATS;
    validateCapacity(
      id,
      'maximumTileSplats',
      maximumTileSplats,
      1,
      GPU_SPLAT_MAXIMUM_TILE_SPLATS,
      'GPU_SPLAT_MAXIMUM_TILE_SPLATS'
    );
    this.maximumTileSplats = maximumTileSplats;
    this.parameters = props.parameters;
    if (this.parameters) {
      validateSinglePackedView(this.parameters, ['float32'], `${id} parameters`);
      validateViewLength(id, 'parameters', this.parameters, GPU_SPLAT_TO_DSM_PARAMETER_LENGTH);
    } else {
      this.literalSettings = packDSMSettings(id, props);
    }

    validateRequirement(id, props.output != null, 'output must be given');
    const output = captureConstructionFields(props.output, [
      'elevations',
      'validity',
      'opacity',
      'heightRange',
      'status'
    ]);
    validateSplatWritableStatus(id, output.status, STATUS_FIELDS);
    this.output = {...output, status: captureConstructionFields(output.status, STATUS_FIELDS)};
    const pixelCount = frame.width * frame.height;
    for (const [name, view, format, length, optional] of [
      ['elevations', output.elevations, 'float32', pixelCount, false],
      ['validity', output.validity, 'uint32', pixelCount, false],
      ['opacity', output.opacity, 'float32', pixelCount, true],
      ['heightRange', output.heightRange, 'float32', pixelCount, true],
      ['status.validCount', this.output.status.validCount, 'uint32', 1, false],
      ['status.candidateOverflow', this.output.status.candidateOverflow, 'uint32', 1, false]
    ] as const) {
      if (optional && view === undefined) continue;
      validateRequirement(id, view != null, `output.${name} must be given`);
      validateSinglePackedView(view, [format], `${id} output.${name}`);
      validateViewLength(id, `output.${name}`, view, length);
    }

    const writableViews = {
      'output.elevations': output.elevations,
      'output.validity': output.validity,
      'output.opacity': output.opacity,
      'output.heightRange': output.heightRange,
      'output.status.validCount': this.output.status.validCount,
      'output.status.candidateOverflow': this.output.status.candidateOverflow
    };
    const scene = this.scene;
    validateGraphOutputsDisjointFromInputs(id, writableViews, {
      parameters: this.parameters,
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
    });
    const buffers = new Map<unknown, string>();
    for (const [name, view] of Object.entries(writableViews)) {
      if (!view) continue;
      const buffer = getGraphViewPhysicalBufferIdentity(view);
      const previous = buffers.get(buffer);
      validateRequirement(
        id,
        previous === undefined,
        `${name} must use a different buffer from ${previous}`
      );
      buffers.set(buffer, name);
    }

    if (props.elevationRaster) {
      const {grid, bandId, verticalDatum} = captureConstructionFields(props.elevationRaster, [
        'grid',
        'bandId',
        'verticalDatum'
      ]);
      validateRequirement(id, grid != null, 'elevationRaster.grid must be given');
      const elevationBandId = bandId ?? `${id}-elevation`;
      validateRequirement(
        id,
        typeof elevationBandId === 'string' && elevationBandId.length > 0,
        'elevationRaster.bandId must be a non-empty string'
      );
      const capturedGrid = captureConstructionFields(grid, [
        'width',
        'height',
        'cellSize',
        'westEdge',
        'northEdge'
      ]);
      validateRequirement(
        id,
        capturedGrid.width === frame.width && capturedGrid.height === frame.height,
        `elevationRaster.grid dimensions must match frame.width and frame.height (${frame.width} x ${frame.height})`
      );
      const rasterGrid = getRasterGridAffineFromSplatGrid(capturedGrid);
      const band = makeGPURasterBand(output.elevations, rasterGrid, {
        id: elevationBandId,
        validity: output.validity,
        verticalDatum
      });
      const raster = new GPURaster({
        id: `${id} elevationRaster`,
        metadata: rasterGrid,
        bands: [band]
      });
      this.elevationRaster = Object.freeze({
        grid: Object.freeze(raster.metadata),
        band: Object.freeze(band),
        ...(verticalDatum !== undefined ? {verticalDatum} : {}),
        status: this.output.status
      });
    }

    const hasCandidates = frame.rowCount > 0 && frame.sceneRows.length > 0;
    this.hooks = getSplatToDSMHooks(surface, Boolean(scene && hasCandidates), this.output);
    this.validCountReduction = new GPUReduction({
      id: `${id}-valid-cell-count`,
      operation: 'sum',
      input: output.validity,
      output: this.output.status.validCount
    });
    this.estimatedCommandNodeCount =
      3 +
      Number(hasCandidates && frame.sceneRows.length > maximumTileSplats) +
      Number(Boolean(scene && hasCandidates)) +
      Number(Boolean(this.literalSettings)) +
      REDUCTION_NODE_ALLOWANCE;
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  /** Borrowed raster when configured. Valid cells can still be affected by candidate overflow. */
  get outputElevation(): GPUElevationRaster<GPUSplatToDSMStatus> | undefined {
    return this.elevationRaster;
  }

  /** Declares ray coefficients, one shared compositing pass, publication and count reduction. */
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, frame, scene, output} = this;
    const {elevations, opacity, heightRange, validity, status} = output;
    const hasCandidates = frame.rowCount > 0 && frame.sceneRows.length > 0;
    if (scene) validateGraphViewsBelongToGraph(id, graph, Object.values(scene));
    validateGraphChunkBindingRanges(graph, id, {
      'frame.cameraParameters': frame.cameraParameters,
      'frame.records': hasCandidates ? frame.records : undefined,
      'frame.tileOffsets': hasCandidates ? frame.tileOffsets : undefined,
      'frame.sceneRows': hasCandidates ? frame.sceneRows : undefined,
      'frame.status.overflow': frame.status.overflow,
      'frame.status.precisionCullCount': frame.status.precisionCullCount,
      'scene.scales': hasCandidates ? scene?.scales : undefined,
      'scene.rotations': hasCandidates ? scene?.rotations : undefined,
      parameters: this.parameters,
      'output.elevations': elevations,
      'output.validity': validity,
      'output.opacity': opacity,
      'output.heightRange': heightRange,
      'output.status.validCount': status.validCount,
      'output.status.candidateOverflow': status.candidateOverflow
    });
    const nodes: GPUCommandNode<Parameters>[] = [];
    let raySlopes: GraphDataView<'float32x2'> | undefined;
    if (scene && hasCandidates) {
      validateGPUStorageBindingByteLength(
        graph.device,
        id,
        'ray slope scratch',
        frame.rowCount * 2 * Float32Array.BYTES_PER_ELEMENT,
        'reduce the scene row count'
      );
      raySlopes = createTransientView(graph, `${id}-ray-slopes`, 'float32x2', frame.rowCount);
      nodes.push(getSplatToDSMRaySlopeNode(graph, id, scene, frame.cameraParameters, raySlopes));
    }
    const plan = prepareSplatComposite({
      id,
      operation: 'GPUSplatToDSM',
      frame,
      parameters: this.parameters,
      initialParameterValues: this.literalSettings,
      includePreciseCompositing: true,
      maximumTileSplats: this.maximumTileSplats,
      inputs: raySlopes && {raySlopes},
      // Keep the temporary finite depth bits in validity to fit the eight core storage slots.
      outputs: {validity, ...(opacity && {opacity}), ...(heightRange && {heightRange})},
      additionalOutputs: {elevations, validCount: status.validCount},
      candidateOverflow: status.candidateOverflow,
      ...this.hooks
    });
    nodes.push(
      ...getSplatCompositeNodes(graph, plan),
      getSplatToDSMPublishNode(graph, id, frame.cameraParameters, output),
      ...this.validCountReduction.getCommandNodes(graph)
    );
    return nodes;
  }
}

function packDSMSettings(id: string, settings: GPUSplatToDSMSettings): Float32Array {
  const {
    minimumAlpha = GPU_SPLAT_DEFAULT_MINIMUM_ALPHA,
    minimumOpacity = GPU_SPLAT_DEFAULT_MINIMUM_ALPHA,
    firstSurfaceOpacity = GPU_SPLAT_DEFAULT_FIRST_SURFACE_OPACITY,
    lastSurfaceMinimumWeight = DEFAULT_LAST_SURFACE_MINIMUM_WEIGHT
  } = settings;
  validateSplatCompositeThreshold(id, 'minimumAlpha', minimumAlpha);
  validateSplatCompositeThreshold(id, 'minimumOpacity', minimumOpacity);
  validateSplatCompositeThreshold(id, 'firstSurfaceOpacity', firstSurfaceOpacity);
  validateSplatCompositeThreshold(id, 'lastSurfaceMinimumWeight', lastSurfaceMinimumWeight);
  return new Float32Array([
    minimumAlpha,
    minimumOpacity,
    firstSurfaceOpacity,
    lastSurfaceMinimumWeight
  ]);
}
