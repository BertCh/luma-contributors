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
import type {
  GPUBoundedResultStatusPort,
  GPUStatusScalar
} from '../../analysis-core/contracts/status';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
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
import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {createFillNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {type GPUSplatRasterGrid, validateSplatRasterGrid} from './splat-camera';
import {
  getSplatCompositeNodes,
  prepareSplatComposite,
  type SplatCompositePlan,
  validateSplatCompositeThreshold
} from './splat-composite-nodes';
import {
  getSplatProfileCompositeHooks,
  getSplatProfileNominalBoundsNode,
  getSplatProfileProjectionNode,
  getSplatProfilePublicationNodes,
  getSplatProfileSlopesNode,
  getSplatProfileStationLossNode
} from './splat-elevation-profile-nodes';
import {GPU_SPLAT_FRAME_MAXIMUM_ROW_COUNT} from './splat-frame-nodes';
import {
  type GPUSplatFramePort,
  snapshotSplatFrameStatus,
  snapshotSplatInputStatus,
  validateSplatFramePortSnapshot
} from './splat-frame-port';
import {
  GPU_SPLAT_DEFAULT_FIRST_SURFACE_OPACITY,
  GPU_SPLAT_DEFAULT_MAXIMUM_TILE_SPLATS,
  GPU_SPLAT_DEFAULT_MINIMUM_ALPHA,
  GPU_SPLAT_MAXIMUM_TILE_SPLATS
} from './splat-limits';
import {
  type GPUSplatScene,
  snapshotSplatScene,
  validateSplatScene,
  validateSplatWritableStatus
} from './splat-scene';

const IDENTIFIER = 'gpu-splat-elevation-profile';
const OPERATION = 'GPUSplatElevationProfile';
const OUTPUT_FIELDS = ['elevations', 'opacity', 'dispersion', 'rowStatus', 'status'] as const;
const STATUS_FIELDS = ['validCount', 'candidateOverflow', 'stationOverflow'] as const;
const STATION_STATUS_FIELDS = ['overflow', 'candidateOverflow', 'complete'] as const;

/** Maximum stations per profile. The largest per-station scratch binding is then 16 MiB. */
export const GPU_SPLAT_ELEVATION_PROFILE_MAXIMUM_STATION_COUNT = 1_048_576;

/** Float32 words in the packed elevation profile settings. */
export const GPU_SPLAT_ELEVATION_PROFILE_PARAMETER_LENGTH = 3;

/** Float32 words in the optional authoritative scene-space extent. */
export const GPU_SPLAT_ELEVATION_PROFILE_GRID_BOUNDS_LENGTH = 4;

function roundProfileBound(value: number, direction: 1 | -1): number {
  const words = Float32Array.of(value);
  const rounded = words[0];
  if (direction * rounded >= direction * value) return rounded;
  const bits = new Uint32Array(words.buffer);
  bits[0] =
    rounded === 0
      ? direction === 1
        ? 1
        : 0x80000001
      : bits[0] + (rounded > 0 ? direction : -direction);
  return words[0];
}

function getFarProfileBound(
  origin: number,
  cellSize: number,
  count: number,
  direction: 1 | -1
): number {
  // Decode the authored binary64 values before multiplying and adding. The exact
  // span can differ from the origin even when their rounded binary64 words agree.
  const encoding = new DataView(new ArrayBuffer(8));
  const [edge, cell] = [direction * origin, cellSize].map(value => {
    encoding.setFloat64(0, value);
    const word = encoding.getBigUint64(0);
    const exponentBits = Number((word >> 52n) & 0x7ffn);
    const magnitude = (word & 0x000fffffffffffffn) | (exponentBits ? 1n << 52n : 0n);
    return {
      significand: word >> 63n ? -magnitude : magnitude,
      exponent: Math.max(1, exponentBits) - 1075
    };
  });
  const exponent = Math.min(edge.exponent, cell.exponent);
  const exact =
    (edge.significand << BigInt(edge.exponent - exponent)) +
    ((cell.significand * BigInt(count)) << BigInt(cell.exponent - exponent));
  if (exact === 0n) return 0;

  // Round up on the oriented axis, using the larger of the normal float32 step
  // and the subnormal step. Shift before converting so no bits can be rounded twice.
  const magnitude = exact < 0n ? -exact : exact;
  const shift = Math.max(0, magnitude.toString(2).length - 24, -149 - exponent);
  const quantum = 1n << BigInt(shift);
  const units = exact > 0n ? (exact + quantum - 1n) / quantum : exact / quantum;
  const rounded = Number(units) * 2 ** (exponent + shift);
  return direction * (units === 0n ? -0 : rounded);
}

/**
 * Packs the west, north, east and south bounds of the grid used to build the frame.
 * East and west round toward positive infinity. North and south round toward negative
 * infinity. The half-open comparisons then agree with the authored bounds for float32 stations,
 * using the exact binary values of the supplied origin and cell size.
 * Supply these bounds to override the nominal extent derived from the packed camera.
 */
export function getGPUSplatElevationProfileGridBounds(grid: GPUSplatRasterGrid): Float32Array {
  validateSplatRasterGrid(IDENTIFIER, grid);
  return Float32Array.of(
    roundProfileBound(grid.westEdge, 1),
    roundProfileBound(grid.northEdge, -1),
    getFarProfileBound(grid.westEdge, grid.cellSize, grid.width, 1),
    getFarProfileBound(grid.northEdge, grid.cellSize, grid.height, -1)
  );
}

/** Per-station code values emitted in `output.rowStatus`. */
export const GPU_SPLAT_ELEVATION_PROFILE_STATUS = {
  /** The selected surface has a finite elevation and dispersion. */
  VALID: 0,
  /** Insufficient opacity or no surface threshold crossing. */
  NO_SURFACE: 1,
  /** The station does not project into the frame's pixel extent. */
  OUTSIDE: 2,
  /** A station coordinate is NaN or infinite. */
  INVALID_STATION: 3,
  /** The walk reached the tile cap and would otherwise have continued. */
  TRUNCATED: 4,
  /** The producer's live prefix does not include this row. */
  INACTIVE: 5,
  /** Ray correction, elevation or dispersion could not be represented in float32. */
  NUMERICAL_FAILURE: 6
} as const;

/** Host-generated station coordinates, along-path distances and original segment indices. */
export type SplatProfileStations = {
  /** Packed scene XY coordinates, in station order. */
  positions: Float32Array;
  /** Horizontal distance from the first vertex, in the same row order. */
  distances: Float32Array;
  /** Zero-based start vertex of each station's segment. */
  segmentIndices: Uint32Array;
};

/** Exactly one rule for placing stations on the path. */
export type SplatProfileStationOptions =
  | {
      /** Interior stations occur at multiples of this positive, finite distance. */
      spacing: number;
      stationCount?: never;
    }
  | {
      /** Exact number of stations, including both endpoints, from 2 through the named cap. */
      stationCount: number;
      spacing?: never;
    };

/**
 * Places stations along a flat array of at least two finite scene XY vertices. Coordinates and
 * total distance must fit in float32. Measures and interpolates in float64 and rounds positions
 * and distances once to float32. Spacing places
 * stations at `0, s, 2s, …` with the final vertex at the measured path length, so the last
 * interval can be shorter. A station count divides the total length into equal intervals.
 * Endpoint and corner ties allow a few float64 rounding units in the measured distances.
 *
 * Skips zero-length segments. An interior vertex belongs to the next nonzero segment and the
 * final vertex belongs to the last nonzero segment. An entirely coincident path yields one
 * station in spacing mode, or the requested number of coincident stations in count mode.
 * All its distances and segment indices are zero. Float32 rounding can make adjacent distances
 * coincide on long paths or at fine spacing.
 */
export function getSplatProfileStations(
  path: ArrayLike<number>,
  options: SplatProfileStationOptions
): SplatProfileStations {
  const id = IDENTIFIER;
  const vertexCount = (path?.length ?? 0) / 2;
  validateRequirement(
    id,
    Number.isInteger(vertexCount) && vertexCount >= 2 && vertexCount - 2 <= 0xffffffff,
    'path must contain at least two XY vertices with uint32 segment indices'
  );
  const {spacing, stationCount} = options ?? {};
  validateRequirement(
    id,
    (spacing === undefined) !== (stationCount === undefined),
    'provide exactly one of spacing and stationCount'
  );
  if (stationCount !== undefined) {
    validateCapacity(
      id,
      'stationCount',
      stationCount,
      2,
      GPU_SPLAT_ELEVATION_PROFILE_MAXIMUM_STATION_COUNT,
      'GPU_SPLAT_ELEVATION_PROFILE_MAXIMUM_STATION_COUNT'
    );
  } else {
    validateRequirement(
      id,
      spacing !== undefined && Number.isFinite(spacing) && spacing > 0,
      'spacing must be finite and positive'
    );
  }

  const segments: {index: number; start: number; end: number; length: number}[] = [];
  let totalLength = 0;
  let lengthCorrection = 0;
  for (let vertex = 0; vertex < vertexCount; vertex++) {
    const coordinate = vertex * 2;
    validateFiniteNumber(id, `path[${coordinate}]`, path[coordinate]);
    validateFiniteNumber(id, `path[${coordinate + 1}]`, path[coordinate + 1]);
    if (vertex === 0) continue;
    const length = Math.hypot(
      path[coordinate] - path[coordinate - 2],
      path[coordinate + 1] - path[coordinate - 1]
    );
    if (length === 0) continue;
    const correctedLength = length - lengthCorrection;
    const end = totalLength + correctedLength;
    lengthCorrection = end - totalLength - correctedLength;
    segments.push({index: vertex - 1, start: totalLength, end, length});
    totalLength = end;
  }
  validateFiniteNumber(id, 'path length', totalLength, 0);

  let count = stationCount ?? 1;
  if (spacing !== undefined && totalLength > 0) {
    let intervals = Math.max(1, Math.ceil(totalLength / spacing));
    if (!isProfileDistanceAtOrAfter(intervals * spacing, totalLength)) intervals++;
    if (intervals > 1 && isProfileDistanceAtOrAfter((intervals - 1) * spacing, totalLength)) {
      intervals--;
    }
    count = intervals + 1;
    validateCapacity(
      id,
      'stationCount from spacing',
      count,
      2,
      GPU_SPLAT_ELEVATION_PROFILE_MAXIMUM_STATION_COUNT,
      'GPU_SPLAT_ELEVATION_PROFILE_MAXIMUM_STATION_COUNT'
    );
  }

  const positions = new Float32Array(2 * count);
  const distances = new Float32Array(count);
  const segmentIndices = new Uint32Array(count);
  let segment = 0;
  for (let station = 0; station < count; station++) {
    const last = station + 1 === count;
    const distance = last
      ? totalLength
      : spacing === undefined
        ? (totalLength * station) / (count - 1)
        : spacing * station;
    distances[station] = distance;
    while (
      segment + 1 < segments.length &&
      isProfileDistanceAtOrAfter(distance, segments[segment].end)
    )
      segment++;
    const edge = segments[segment];
    segmentIndices[station] = edge?.index ?? 0;
    const coordinate = station * 2;
    if (last || station === 0 || !edge) {
      const vertexOffset = last ? 2 * (vertexCount - 1) : 0;
      positions[coordinate] = path[vertexOffset];
      positions[coordinate + 1] = path[vertexOffset + 1];
    } else {
      const start = 2 * edge.index;
      const fraction = Math.min(1, Math.max(0, (distance - edge.start) / edge.length));
      positions[coordinate] = path[start] + fraction * (path[start + 2] - path[start]);
      positions[coordinate + 1] = path[start + 1] + fraction * (path[start + 3] - path[start + 1]);
    }
  }
  return {positions, distances, segmentIndices};
}

// Segment hypot, a compensated prefix sum, and station multiplication/division
// each round in float64. Keep their near-equality decision consistent.
function isProfileDistanceAtOrAfter(distance: number, boundary: number): boolean {
  return boundary - distance <= 4 * Number.EPSILON * boundary;
}

/** Per-frame thresholds for compositing and selecting a surface. */
export type GPUSplatElevationProfileSettings = {
  /** Smallest contributing alpha in [0, 1]. Defaults to 1 / 255. */
  minimumAlpha?: number;
  /** Smallest final opacity in [0, 1] required for a surface. Defaults to 1 / 255. */
  minimumOpacity?: number;
  /** First-surface accumulated opacity threshold in [0, 1]. Defaults to 0.5. */
  firstSurfaceOpacity?: number;
};

/** Packs `[minimumAlpha, minimumOpacity, firstSurfaceOpacity]` for a float32 GPUParameterBuffer. */
export function getGPUSplatElevationProfileParameterValues(
  settings: GPUSplatElevationProfileSettings = {},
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

/** Caller-owned result columns, in input station order. */
export type GPUSplatElevationProfileOutput = {
  /** Scene elevation in length units, or zero for any nonzero station status. */
  elevations: GraphDataView<'float32'>;
  /** Ray opacity, including the available prefix for a truncated tile. Zero outside the frame. */
  opacity: GraphDataView<'float32'>;
  /** Weighted elevation standard deviation, or zero for any nonzero station status. */
  dispersion: GraphDataView<'float32'>;
  /** Per-station code from {@link GPU_SPLAT_ELEVATION_PROFILE_STATUS}. */
  rowStatus: GraphDataView<'uint32'>;
  /** One-row scalar views, rewritten every run. */
  status: Required<Pick<GPUBoundedResultStatusPort, 'candidateOverflow'>> & {
    /** Number of stations with code zero. */
    validCount: GPUStatusScalar;
    /** Optional station-side diagnosis. One on upstream station loss or a count above capacity. */
    stationOverflow?: GPUStatusScalar;
  };
};

/** Independently optional loss indicators from a producer of packed station positions. */
export type GPUSplatProfileStationStatus = Partial<
  Pick<GPUBoundedResultStatusPort, (typeof STATION_STATUS_FIELDS)[number]>
>;

/** Inputs and caller-owned outputs for {@link GPUSplatElevationProfile}. */
export type GPUSplatElevationProfileProps = GPUSplatElevationProfileSettings &
  (
    | {
        /** Use the record's centre depth. */
        splatDepth: 'center';
        scene?: never;
      }
    | {
        /** Use the peak of the Gaussian along the station ray. The default. */
        splatDepth?: 'ray-maximum';
        /** The packed scene that built the frame, in its original row order. */
        scene: GPUSplatScene;
      }
  ) & {
    /** Orthographic frame port built with `getSplatNadirCamera`. */
    frame: GPUSplatFramePort;
    /** Packed scene XY station positions. Their contents may change between runs. */
    stations: GraphDataView<'float32x2'>;
    /** Optional live prefix length, clamped to stations.length. Defaults to the full view. */
    stationCount?: GPUStatusScalar;
    /** Optional producer loss scalars. A supplied complete word of zero means incomplete. */
    stationStatus?: GPUSplatProfileStationStatus;
    /** Depth statistic used to select the elevation. Defaults to first surface. */
    surface?: 'first-surface' | 'expected' | 'median';
    /** Float32 thresholds packed by `getGPUSplatElevationProfileParameterValues`. */
    parameters?: GraphDataView<'float32'>;
    /** Optional per-frame bounds packed by `getGPUSplatElevationProfileGridBounds` for this camera. */
    gridBounds?: GraphDataView<'float32'>;
    /** Largest number of listed rows visited per tile. Defaults to 4096. */
    maximumTileSplats?: number;
    /** Optional local Cartesian coordinate declaration. */
    spatialContext?: GPUSpatialContext;
    /** Caller-owned station columns and scalar status. */
    output: GPUSplatElevationProfileOutput;
    /** Contributor and graph-node ID prefix. */
    id?: string;
  };

/**
 * Samples a Gaussian splat surface directly under each path station in a local Cartesian
 * scene. Each exact XY position maps to a nadir pixel coordinate, then depth-ordered splats
 * contribute weight `w = T * alpha` until the shared transmittance floor. Elevation is
 * `topElevation - depth`, with the top elevation taken from view matrix word 14
 * (`cameraZ = topElevation - sceneZ`). Expected depth is `sum(w * depth) / sum(w)`.
 * First surface and median select the first contributing depth at accumulated opacity
 * `firstSurfaceOpacity` and 0.5 respectively. Dispersion is `sqrt(sum(w * (depth - mean)^2) / sum(w))`.
 * Selection and validity use the walk's retained transparency before rounding the published
 * opacity. Both require a positive-weight visit. The first-surface default is 0.5 and the
 * minimum-opacity default is 1/255, shared with `GPUSplatDepth` and `GPUSplatToDSM`.
 * Ray-maximum depth is `dᵀ P (center - origin) / (dᵀ P d)` for precision matrix P and the
 * vertical ray d. It approaches the local plane elevation for thin splats. Ray maximum is the
 * default here and in `GPUSplatToDSM` and requires the original scene. To match
 * `GPUSplatDepth` and `GPUSplatDepthVariance` at a nadir pixel centre, use camera z, the same
 * `splatDepth` and the same walk settings in all products. Both image-depth products default
 * to centre depth. `GPUSplatDepthVariance.standardDeviation` matches this dispersion's units
 * and sample definition at that centre with the same settings.
 * Ray-maximum correction accepts a subnormal float32 scale only when the original quaternion
 * proves that axis is perpendicular to the ray. A subnormal scale on any other axis or an
 * unrepresentable correction produces `NUMERICAL_FAILURE` when the station otherwise has a surface.
 *
 * Per-frame: station XY, frame data and camera parameters, scene scales and rotations in ray-maximum
 * mode, the three thresholds in `parameters`, the optional `stationCount` and `stationStatus`
 * words, and optional `gridBounds`. Without `gridBounds`,
 * the scene extent uses the nominal cell size recovered from the packed camera reciprocal.
 * Supply the packed authored bounds when that reciprocal loses cell-size or extent precision.
 * Compile-time: view identities and shapes, frame image and tile sizes, `surface`, `splatDepth`,
 * `maximumTileSplats`, `spatialContext`, outputs and `id`. Use one packed view per column.
 * Literal thresholds initialize a settings view without specializing the walk.
 *
 * `GPU_SPLAT_ELEVATION_PROFILE_MAXIMUM_STATION_COUNT` (1,048,576) bounds per-station scratch at 16 MiB.
 * `GPU_SPLAT_FRAME_MAXIMUM_ROW_COUNT` (4,194,304) fits one frame-record binding. The frame's axis
 * and tile edge limits are `GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS` (8192, bounded pixel addressing)
 * and `GPU_SPLAT_MAXIMUM_TILE_SIZE` (64, bounds the tile edge). `GPU_SPLAT_MAXIMUM_TILE_SPLATS`
 * (65,536) bounds the serial walk. The estimate is checked against `GPU_MAXIMUM_COMMAND_NODE_COUNT`
 * (32,768) to bound graph creation. All used bindings must also fit the device.
 *
 * The frame excludes masked, culled and invalid scene rows. Station codes are 0 valid,
 * 1 no usable surface, 2 outside the frame, 3 nonfinite station, 4 tile truncated before the
 * walk finished, 5 inactive suffix, 6 unrepresentable ray correction or output statistic.
 * A live orthographic camera without the packed nadir axes yields code 2 for finite stations.
 * Every run writes all station outputs, with zero-filled inactive rows. `status.validCount`
 * counts code-0 rows even if a producer reported loss. `status.candidateOverflow` combines frame
 * pair capacity and projection precision loss, any over-cap tile and station-producer loss. Request `status.stationOverflow` to identify
 * station-side loss separately. A station count above capacity also sets those flags.
 *
 * Join outputs with the host helper's `distances` by row. Between valid stations with distinct
 * distances, slope is elevation difference divided by distance difference. GPU values use
 * float32, so recenter far-away scenes with `GPUSplatTransform`. This evaluates splats without
 * generating or resampling a raster. Use `GPURasterProfile` to sample an existing DSM band along
 * polylines with its raster interpolation, no-data policy and line summaries. To reuse its
 * scene-relative station positions here, supply its count as `stationCount` and its status
 * map as `stationStatus`.
 */
export class GPUSplatElevationProfile implements GPUCommandNodeProducer {
  /** Contributor ID and node prefix. */
  readonly id: string;
  /** Upper bound on declared graph nodes, including the valid-station reduction. */
  readonly estimatedCommandNodeCount: number;
  /** Resolved local Cartesian spatial context. */
  readonly spatialContext: GPUSpatialContext;
  private readonly frame: GPUSplatFramePort;
  private readonly scene?: GPUSplatScene;
  private readonly stations: GraphDataView<'float32x2'>;
  private readonly parameters?: GraphDataView<'float32'>;
  private readonly gridBounds?: GraphDataView<'float32'>;
  private readonly output: GPUSplatElevationProfileOutput;
  private readonly maximumTileSplats: number;
  private readonly initialParameterValues?: Float32Array;
  private readonly emptyPlan?: SplatCompositePlan;
  private readonly hooks: ReturnType<typeof getSplatProfileCompositeHooks>;
  private readonly stationCount?: GPUStatusScalar;
  private readonly stationStatus: GPUSplatProfileStationStatus;
  private readonly views: readonly (GraphDataView | undefined)[];
  private readonly boundViews: Readonly<Record<string, GraphDataView | undefined>>;

  /** Validates and snapshots shapes and bindings without reading GPU contents. */
  constructor(sourceProps: GPUSplatElevationProfileProps) {
    const props = captureConstructionFields(sourceProps, [
      'id',
      'frame',
      'scene',
      'stations',
      'stationCount',
      'stationStatus',
      'surface',
      'splatDepth',
      'parameters',
      'gridBounds',
      'minimumAlpha',
      'minimumOpacity',
      'firstSurfaceOpacity',
      'maximumTileSplats',
      'spatialContext',
      'output'
    ]);
    const id = props.id ?? IDENTIFIER;
    this.id = id;
    validateRequirement(id, props.frame != null, 'frame must be given');
    const frame = captureConstructionFields(props.frame, [
      'cameraKind',
      'cameraParameters',
      'width',
      'height',
      'tileSize',
      'rowCount',
      'records',
      'tileOffsets',
      'sceneRows',
      'status'
    ]);
    validateRequirement(
      id,
      frame.cameraKind === 'orthographic',
      "frame.cameraKind must be 'orthographic' (nadir)"
    );
    validateCapacity(
      id,
      'frame.rowCount',
      frame.rowCount,
      0,
      GPU_SPLAT_FRAME_MAXIMUM_ROW_COUNT,
      'GPU_SPLAT_FRAME_MAXIMUM_ROW_COUNT'
    );
    const frameSnapshot = {
      ...frame,
      status: snapshotSplatFrameStatus(id, frame.status)
    };
    this.frame = validateSplatFramePortSnapshot(id, frameSnapshot).frame;
    this.spatialContext = resolveGPUSpatialContext(id, props.spatialContext, {
      coordinateSpaces: ['planar'],
      metrics: ['native'],
      measure: 'distance'
    });

    const surface = props.surface ?? 'first-surface';
    validateRequirement(
      id,
      ['first-surface', 'expected', 'median'].includes(surface),
      "surface must be 'first-surface', 'expected' or 'median'"
    );
    const splatDepth = props.splatDepth ?? 'ray-maximum';
    validateRequirement(
      id,
      splatDepth === 'ray-maximum' || splatDepth === 'center',
      "splatDepth must be 'ray-maximum' or 'center'"
    );
    validateRequirement(
      id,
      splatDepth === 'center' ? props.scene === undefined : props.scene != null,
      "scene must be supplied for splatDepth 'ray-maximum' and omitted for 'center'"
    );
    const scene = props.scene && snapshotSplatScene(props.scene);
    if (scene) {
      const rowCount = validateSplatScene(id, scene);
      validateRequirement(
        id,
        rowCount === frame.rowCount,
        `scene must have ${frame.rowCount} rows to match frame.rowCount`
      );
    }

    const stations = props.stations;
    validateSinglePackedView(stations, ['float32x2'], `${id} stations`);
    const stationCount = stations.length;
    validateCapacity(
      id,
      'stations.length',
      stationCount,
      0,
      GPU_SPLAT_ELEVATION_PROFILE_MAXIMUM_STATION_COUNT,
      'GPU_SPLAT_ELEVATION_PROFILE_MAXIMUM_STATION_COUNT'
    );
    this.stations = stations;
    this.stationCount = props.stationCount;
    if (this.stationCount !== undefined) {
      validateSinglePackedView(this.stationCount, ['uint32'], `${id} stationCount`);
      validateViewLength(id, 'stationCount', this.stationCount, 1);
    }
    const stationStatus = snapshotSplatInputStatus(
      id,
      'stationStatus',
      props.stationStatus,
      STATION_STATUS_FIELDS
    );
    this.stationStatus = stationStatus;
    this.scene =
      splatDepth === 'ray-maximum' &&
      stationCount > 0 &&
      frame.rowCount > 0 &&
      frame.sceneRows.length > 0
        ? scene
        : undefined;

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
    if (props.parameters) {
      validateSinglePackedView(props.parameters, ['float32'], `${id} parameters`);
      validateViewLength(
        id,
        'parameters',
        props.parameters,
        GPU_SPLAT_ELEVATION_PROFILE_PARAMETER_LENGTH
      );
    }
    this.initialParameterValues = props.parameters
      ? undefined
      : getGPUSplatElevationProfileParameterValues(props, id);
    this.gridBounds = props.gridBounds;
    if (props.gridBounds) {
      validateSinglePackedView(props.gridBounds, ['float32'], `${id} gridBounds`);
      validateViewLength(
        id,
        'gridBounds',
        props.gridBounds,
        GPU_SPLAT_ELEVATION_PROFILE_GRID_BOUNDS_LENGTH
      );
    }
    this.hooks = getSplatProfileCompositeHooks({
      surface,
      rayMaximum: this.scene !== undefined
    });

    validateRequirement(id, props.output != null, 'output must be given');
    const output = captureConstructionFields(props.output, OUTPUT_FIELDS);
    validateSplatWritableStatus(id, output.status, STATUS_FIELDS);
    const status = captureConstructionFields(output.status, STATUS_FIELDS);
    this.output = {...output, status};
    for (const [name, view, format, length] of [
      ['elevations', output.elevations, 'float32', stationCount],
      ['opacity', output.opacity, 'float32', stationCount],
      ['dispersion', output.dispersion, 'float32', stationCount],
      ['rowStatus', output.rowStatus, 'uint32', stationCount],
      ['status.validCount', status.validCount, 'uint32', 1],
      ['status.candidateOverflow', status.candidateOverflow, 'uint32', 1]
    ] as const) {
      validateSinglePackedView(view, [format], `${id} output.${name}`);
      validateViewLength(id, `output.${name}`, view, length);
    }
    if (status.stationOverflow !== undefined) {
      validateSinglePackedView(
        status.stationOverflow,
        ['uint32'],
        `${id} output.status.stationOverflow`
      );
      validateViewLength(id, 'output.status.stationOverflow', status.stationOverflow, 1);
    }

    const writable = {
      'output.elevations': output.elevations,
      'output.opacity': output.opacity,
      'output.dispersion': output.dispersion,
      'output.rowStatus': output.rowStatus,
      'output.status.validCount': status.validCount,
      'output.status.candidateOverflow': status.candidateOverflow,
      'output.status.stationOverflow': status.stationOverflow
    };
    const frameViews = {
      'frame.cameraParameters': frame.cameraParameters,
      'frame.records': frame.records,
      'frame.tileOffsets': frame.tileOffsets,
      'frame.sceneRows': frame.sceneRows,
      ...Object.fromEntries(
        Object.entries(this.frame.status).map(([name, view]) => [`frame.status.${name}`, view])
      )
    };
    const inputs = {
      stations,
      stationCount: this.stationCount,
      ...Object.fromEntries(
        Object.entries(stationStatus).map(([name, view]) => [`stationStatus.${name}`, view])
      ),
      parameters: props.parameters,
      gridBounds: props.gridBounds,
      ...frameViews,
      'scene.positions': scene?.positions,
      'scene.scales': scene?.scales,
      'scene.rotations': scene?.rotations,
      'scene.opacities': scene?.opacities,
      'scene.colors': scene?.colors,
      'scene.semanticIds': scene?.semanticIds,
      'scene.mask': scene?.mask
    };
    validateGraphOutputsDisjointFromInputs(id, writable, inputs);
    const outputBuffers = new Map<unknown, string>();
    for (const [name, view] of Object.entries(writable)) {
      if (view === undefined) continue;
      const buffer = getGraphViewPhysicalBufferIdentity(view);
      const previous = outputBuffers.get(buffer);
      validateRequirement(
        id,
        previous === undefined,
        `${name} must use a separate output buffer from ${previous}`
      );
      outputBuffers.set(buffer, name);
    }
    this.views = [...Object.values(inputs), ...Object.values(writable)];
    const hasCandidates = frame.rowCount > 0 && frame.sceneRows.length > 0;
    this.boundViews = {
      stationCount: this.stationCount,
      'stationStatus.overflow': stationStatus.overflow,
      'stationStatus.candidateOverflow': stationStatus.candidateOverflow,
      'stationStatus.complete': stationStatus.complete,
      'frame.status.overflow': this.frame.status.overflow,
      'frame.status.precisionCullCount': this.frame.status.precisionCullCount,
      'output.status.validCount': status.validCount,
      'output.status.candidateOverflow': status.candidateOverflow,
      'output.status.stationOverflow': status.stationOverflow,
      'frame.tileOffsets':
        hasCandidates && (stationCount > 0 || frame.sceneRows.length > maximumTileSplats)
          ? frame.tileOffsets
          : undefined,
      ...(stationCount > 0 && {
        ...writable,
        stations,
        parameters: this.parameters,
        gridBounds: this.gridBounds,
        'frame.cameraParameters': frame.cameraParameters,
        'frame.records': hasCandidates ? frame.records : undefined,
        'frame.sceneRows': hasCandidates ? frame.sceneRows : undefined,
        'scene.scales': this.scene?.scales,
        'scene.rotations': this.scene?.rotations
      })
    };
    const stationLossNodeCount = Number(
      Boolean(
        this.stationCount ||
          stationStatus.overflow ||
          stationStatus.candidateOverflow ||
          stationStatus.complete ||
          status.stationOverflow
      )
    );

    if (stationCount === 0) {
      this.emptyPlan = prepareSplatComposite({
        id,
        operation: OPERATION,
        frame: this.frame,
        dispatch: {kind: 'positions', positions: stations},
        maximumTileSplats,
        candidateOverflow: status.candidateOverflow,
        finish: ''
      });
      this.estimatedCommandNodeCount =
        this.emptyPlan.estimatedCommandNodeCount + 1 + stationLossNodeCount;
    } else {
      // A packed uint32 GPUReduction uses 256-row levels and one publication.
      const reductionNodeCount = 1 + Math.max(1, Math.ceil(Math.log2(stationCount) / 8));
      this.estimatedCommandNodeCount =
        4 +
        Number(this.gridBounds === undefined) +
        Number(this.scene !== undefined) +
        Number(this.initialParameterValues !== undefined) +
        reductionNodeCount +
        stationLossNodeCount;
    }
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  /** Declares station projection, one composite walk and publication of the result columns. */
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, frame, scene, stations, parameters, output, emptyPlan} = this;
    const stationCount = stations.length;
    validateGraphViewsBelongToGraph(id, graph, this.views);
    validateGraphChunkBindingRanges(graph, id, this.boundViews);
    for (const [name, byteLength, hint] of [
      ['nominal bounds scratch', !emptyPlan && !this.gridBounds ? 16 : 0, 'supply gridBounds'],
      ['station scratch', stationCount * 16, 'reduce stations.length'],
      ['ray slope scratch', scene ? frame.rowCount * 8 : 0, 'reduce frame.rowCount']
    ] as const) {
      validateGPUStorageBindingByteLength(graph.device, id, name, byteLength, hint);
      validateCapacity(
        id,
        `${name} byteLength`,
        byteLength,
        0,
        graph.device.limits.maxBufferSize,
        'device.limits.maxBufferSize'
      );
    }

    const stationLoss = () =>
      getSplatProfileStationLossNode(
        graph,
        id,
        stationCount,
        this.stationCount,
        this.stationStatus,
        output.status
      );
    if (emptyPlan) {
      return [
        ...getSplatCompositeNodes(graph, emptyPlan),
        createFillNode(graph, {
          id: `${id}-valid-count`,
          operation: OPERATION,
          view: output.status.validCount,
          type: 'u32',
          value: '0u'
        }),
        ...stationLoss()
      ];
    }

    const pixelStations = createTransientView(
      graph,
      `${id}-pixel-stations`,
      'float32x2',
      stationCount
    );
    const samples = createTransientView(graph, `${id}-samples`, 'float32x4', stationCount);
    const gridBounds =
      this.gridBounds ??
      createTransientView(
        graph,
        `${id}-nominal-grid-bounds`,
        'float32',
        GPU_SPLAT_ELEVATION_PROFILE_GRID_BOUNDS_LENGTH
      );
    const raySlopes = scene
      ? createTransientView(graph, `${id}-ray-slopes`, 'float32x2', frame.rowCount)
      : undefined;
    const plan = prepareSplatComposite({
      id,
      operation: OPERATION,
      frame,
      dispatch: {kind: 'positions', positions: pixelStations},
      initialParameterValues: this.initialParameterValues,
      includePreciseCompositing: true,
      maximumTileSplats: this.maximumTileSplats,
      parameters,
      inputs: raySlopes ? {raySlopes} : undefined,
      outputs: {samples},
      candidateOverflow: output.status.candidateOverflow,
      ...this.hooks
    });
    return [
      ...(this.gridBounds
        ? []
        : [
            getSplatProfileNominalBoundsNode(
              graph,
              id,
              frame.cameraParameters,
              gridBounds,
              frame.width,
              frame.height
            )
          ]),
      getSplatProfileProjectionNode(
        graph,
        id,
        stations,
        frame.cameraParameters,
        pixelStations,
        frame.width,
        frame.height,
        gridBounds,
        this.stationCount
      ),
      ...(scene && raySlopes
        ? [getSplatProfileSlopesNode(graph, id, scene, frame.cameraParameters, raySlopes)]
        : []),
      ...getSplatCompositeNodes(graph, plan),
      ...getSplatProfilePublicationNodes(
        graph,
        id,
        stationCount,
        frame.cameraParameters,
        samples,
        output
      ),
      ...stationLoss()
    ];
  }
}
