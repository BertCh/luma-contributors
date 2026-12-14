// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUSort} from '@luma.gl/graph/gpu-primitives';
import type {GPUCommandGraphNodeProducer as GPUCommandNodeProducer} from '@luma.gl/graph/api';
import {
  validateCapacity,
  validateGraphOutputsDisjointFromInputs,
  validateSinglePackedView,
  validatePowerOfTwo,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  createFillNode,
  createWGSLKernelNode,
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {
  GPULineGeometryFields,
  GPUPolygonGeometryFields,
  GPUStatusScalar
} from '../../analysis-core/contracts/index';
import {validateGPUMultipartGeometryPort} from '../../analysis-core/contracts/index';
import {
  getGPUAreaUnit,
  getGPUEdgeModel,
  resolveGPUSpatialContext,
  getGPULengthUnits,
  getGPUAuthalicSphereRadius,
  getGPUEllipsoid,
  type GPUSpatialContextSupport,
  type GPUAreaModel,
  type GPULengthModel,
  type GPUMeasureDescription,
  type GPUSpatialContext,
  getGPUSphereRadius
} from '../../analysis-core/contracts/spatial-context';
import {getKnownGPUSpatialFrameUnit} from '../../analysis-core/contracts/spatial-frame';
import {getSortKeyBits} from '../../analysis-core/kernels/sorted-segment-sums';
import {createSortedSegmentOffsetsNode} from '../../analysis-core/kernels/sorted-segment-offsets';
import {COOPERATIVE_RING_ROWS} from './feature-measures-cooperative';
import {
  captureConstructionFields,
  isRootObjectPrototype
} from '../../analysis-core/kernels/construction-snapshot';
import {
  createFeatureMeasuresNode,
  createGroupReduceNode,
  createGroupSortPrepareNode,
  createMeasuresScatterNode,
  GEOMETRY_STATS_STRIDE,
  type GeometryMeasureColumns,
  type GPUGeometryCoordinateSystem
} from './geometry-measures-kernels';

import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  getGeometrySortScratchByteLengths,
  validateGeometryScratchByteLengths
} from '../../analysis-core/graph-support/geometry-storage-validation';

const OPERATION = 'GPUGeometryMeasures';

/** Validate names before the declared-field snapshot can discard an unsupported port. */
function validateMeasureOutputKeys(id: string, name: string, output: object | undefined): void {
  const supported = new Set([
    'lengths',
    'areas',
    'centroids',
    'bounds',
    'vertexCounts',
    'featureCounts',
    ...(name === 'output' ? ['extremeVertices', 'status'] : [])
  ]);
  for (
    let descriptor = output;
    descriptor && !isRootObjectPrototype(descriptor);
    descriptor = Object.getPrototypeOf(descriptor)
  ) {
    for (const key of Object.getOwnPropertyNames(descriptor)) {
      if (descriptor !== output) {
        const property = Object.getOwnPropertyDescriptor(descriptor, key);
        // Prototype methods describe the destination object, not measure columns.
        // Inspect descriptors so supported/unsupported getters are never invoked here.
        if (key === 'constructor' || (property && typeof property.value === 'function')) continue;
      }
      validateRequirement(id, supported.has(key), `${name}.${key} is not a measure column`);
    }
  }
}

// No measure declaration: this operator outputs both lengths and areas.
const GEOMETRY_MEASURES_SPATIAL_CONTEXT_SUPPORT: GPUSpatialContextSupport = Object.freeze({
  edgeModels: Object.freeze(['linear', 'great-circle'] as const),
  coordinateSpaces: Object.freeze(['planar', 'longitude-latitude'] as const),
  metricsByCoordinateSpace: Object.freeze({
    planar: Object.freeze(['none', 'native'] as const),
    'longitude-latitude': Object.freeze(['great-circle', 'ellipsoidal'] as const)
  })
});

/**
 * Per-feature or per-group measurement columns of {@link GPUGeometryMeasures}. Every column is
 * optional and has one row per feature (or group). Lengths are in the context's length unit;
 * areas are in its square.
 */
export type GPUGeometryMeasuresOutput = {
  /** Line length, or polygon perimeter over every ring including closing edges. */
  lengths?: GraphDataView<'float32'>;
  /**
   * Polygon area, the sum of the shell areas minus the sum of the hole areas. Ring role is
   * positional (the first ring of each polygon is the shell and later rings are holes, whatever
   * their winding), so it is never negative. Point and line features publish zero.
   */
  areas?: GraphDataView<'float32'>;
  /**
   * Area-weighted (polygons) or length-weighted (lines) centroid. Feature longitude stays on the
   * feature's unwrapped branch; geographic group longitude uses the principal [-180, 180] branch.
   */
  centroids?: GraphDataView<'float32x2'>;
  /**
   * `[minX, minY, maxX, maxY]`. Geographic feature longitudes are unwrapped from the first vertex.
   * Geographic groups align interval centers by whole turns to the first nonempty feature's interval.
   * Bounds and viewport queries must use a common longitude branch (or union per-turn masks).
   */
  bounds?: GraphDataView<'float32x4'>;
  /** Number of vertex rows. */
  vertexCounts?: GraphDataView<'uint32'>;
  /**
   * Per-feature extreme vertices, `[argMinX, argMinY, argMaxX, argMaxY]` as global rows of
   * `positions` (the vertex holding the smallest x, smallest y, largest x and largest y; the
   * lowest row wins ties; geographic x is the unwrapped longitude of `bounds`). Empty features
   * report `0xffffffff` in every word. Per-feature only.
   */
  extremeVertices?: GraphDataView<'uint32x4'>;
  /**
   * Optional status. `invalidCount` counts invalid features. Ellipsoidal lines or polygons with
   * nonconverged edges are invalid. Polygon features are also rejected because
   * a ring has ambiguous edges, spans more than 360 degrees, or encloses a pole without a pole cap.
   * Explicit same-pole edges retain their raw longitude step and are accepted.
   * Rejected features report NaN `areas` and `centroids`; nonconverged ellipsoidal edges also
   * produce NaN lengths. Bounds and vertex counts stay valid. Written every encoding.
   */
  status?: {invalidCount?: GPUStatusScalar};
};

/** Per-group outputs of {@link GPUGeometryMeasures}; `groupCount` rows each. */
export type GPUGeometryMeasuresGroupOutput = Omit<
  GPUGeometryMeasuresOutput,
  'extremeVertices' | 'status'
> & {
  /** Number of features with this group ID. */
  featureCounts?: GraphDataView<'uint32'>;
};

/** Props shared by every geometry type of {@link GPUGeometryMeasures}. */
type GPUGeometryMeasuresSharedProps = {
  /** Prefix for generated node and transient IDs. Defaults to `'geometry-measures'`. */
  id?: string;
  /** Coordinate, metric and output-unit contract. Omitted means native planar coordinates. */
  spatialContext?: GPUSpatialContext;
  /**
   * Ellipsoidal polygon-edge interpretation, for `metric: 'ellipsoidal'` contexts only. Defaults to
   * `'geodesic'`: edges of 20 km or more follow geodesics, as `pyproj.Geod.geometry_area_perimeter`.
   * `'coordinate-linear'`: straight edges in the equal-area mapping of the context ellipsoid onto its authalic sphere.
   */
  ellipsoidalEdgeModel?: 'coordinate-linear' | 'geodesic';
  /** Optional bracketed auxiliary-longitude solve for nonconvergent Vincenty rows. */
  ellipsoidalInverse?: 'vincenty' | 'safeguarded';
  /** Optional per-edge successive-refinement area error estimate in squared output units. */
  geodesicAreaTolerance?: number;
  /** Power-of-two adaptive quadrature limit, 2–256; exhaustion marks the feature invalid. */
  geodesicAreaMaximumSegments?: number;
  /**
   * Compile-time. A feature owning a ring of more than this many vertex rows is measured by one
   * 64-lane workgroup instead of one invocation (see {@link GPUGeometryMeasures}); every other
   * feature keeps the serial path. Default 512; 0 disables the cooperative path.
   */
  cooperativeRingRows?: number;
  /** Per-feature outputs. */
  output?: GPUGeometryMeasuresOutput;
  /** Optional per-feature group IDs; IDs at or above `groupCount` are ignored. */
  groupIds?: GraphDataView<'uint32'>;
  /** Number of groups. Required with `groupIds`. */
  groupCount?: number;
  /** Per-group outputs. Requires `groupIds`. */
  groupOutput?: GPUGeometryMeasuresGroupOutput;
};

/**
 * Properties for {@link GPUGeometryMeasures}, discriminated by `geometryType`.
 *
 * - `'polygons'`: the four-level layout of {@link GPUPolygonGeometryFields}, one row per feature.
 *   Ring role is positional: the first ring of every polygon is a shell and later rings are
 *   holes, whatever their winding (a multi-polygon with mixed winding measures correctly).
 * - `'lines'`: {@link GPULineGeometryFields} (one feature per line), or with `featureOffsets`
 *   `featureCount + 1` monotonic line offsets so a feature owns several lines (multi-lines).
 * - `'points'`: `positions` only (one feature per point), or with `featureOffsets`
 *   `featureCount + 1` monotonic point offsets so a feature owns several points (multi-points,
 *   centroid = vertex mean as shapely's `MultiPoint.centroid`; lengths and areas are zero,
 *   including group totals).
 *
 * Per-frame (no recompile): the contents of every input buffer. Compile-time: view lengths, the
 * feature and group counts, `geometryType`, `spatialContext`, `ellipsoidalEdgeModel`, and which
 * outputs are present.
 */
export type GPUGeometryMeasuresProps = GPUGeometryMeasuresSharedProps &
  (
    | ({geometryType: 'polygons'} & GPUPolygonGeometryFields)
    | ({geometryType: 'lines'} & GPULineGeometryFields & {
          /** Optional `featureCount + 1` monotonic line offsets (multi-lines). */
          featureOffsets?: GraphDataView<'uint32'>;
        })
    | {
        geometryType: 'points';
        /** Packed point positions. */
        positions: GraphDataView<'float32x2'>;
        /** Optional `featureCount + 1` monotonic point offsets (multi-points). */
        featureOffsets?: GraphDataView<'uint32'>;
      }
  );

type GeometryMeasuresConstructionFields = GPUGeometryMeasuresProps &
  Partial<
    Pick<
      GPULineGeometryFields & GPUPolygonGeometryFields,
      'lineOffsets' | 'ringOffsets' | 'polygonOffsets'
    >
  >;

const GEOMETRY_MEASURES_CONSTRUCTION_FIELDS = [
  'id',
  'spatialContext',
  'geometryType',
  'positions',
  'featureOffsets',
  'lineOffsets',
  'ringOffsets',
  'polygonOffsets',
  'ellipsoidalEdgeModel',
  'ellipsoidalInverse',
  'geodesicAreaTolerance',
  'geodesicAreaMaximumSegments',
  'cooperativeRingRows',
  'output',
  'groupIds',
  'groupCount',
  'groupOutput'
] as const satisfies readonly (keyof GeometryMeasuresConstructionFields)[];

type GeometryMeasuresFieldSnapshot<Props> = Props extends GPUGeometryMeasuresProps
  ? Readonly<
      Pick<Props, Extract<keyof Props, (typeof GEOMETRY_MEASURES_CONSTRUCTION_FIELDS)[number]>>
    >
  : never;

type GeometryMeasuresFeatureOutputSnapshot = Readonly<
  GPUGeometryMeasuresOutput & {featureCounts?: unknown}
>;

type GeometryMeasuresConstructionSnapshot =
  GeometryMeasuresFieldSnapshot<GPUGeometryMeasuresProps> & {
    readonly output?: GeometryMeasuresFeatureOutputSnapshot;
  };

// All layouts use the same key order. Project the selected fields over each input layout
// so the retained geometryType still identifies the required offsets.
function captureMeasureFields(
  props: GPUGeometryMeasuresProps
): GeometryMeasuresFieldSnapshot<GPUGeometryMeasuresProps>;
function captureMeasureFields(props: GeometryMeasuresConstructionFields) {
  return captureConstructionFields(props, GEOMETRY_MEASURES_CONSTRUCTION_FIELDS);
}

/**
 * Measures many line or polygon features at once: length or perimeter, area, signed area,
 * centroid, bounds and vertex count per feature, and optionally per group (turf `area`, `length`,
 * `centroid`/`centerOfMass`, `bbox`; PostGIS `ST_Area`, `ST_Length`, `ST_Perimeter`, `ST_Centroid`,
 * `ST_Envelope`, `ST_NPoints`), plus per-feature extreme vertices (argmin and argmax of x and y).
 *
 * **Features.** One invocation per feature walks its rings in row order with Neumaier-compensated
 * f32 sums in coordinates relative to the feature's first vertex, so coordinates far from the
 * origin (projected meters, Web Mercator) keep their small-scale precision, and results are
 * deterministic. Latency grows with the largest feature's vertex count.
 *
 * **Large rings.** A feature that owns a ring of more than `cooperativeRingRows` (default 512)
 * vertices is measured by one 64-lane workgroup: each lane runs the same loop over a contiguous
 * chunk of the ring (geographic longitudes unwrapped by an exclusive scan of the chunks' steps)
 * and the lane partials are merged in lane order with Neumaier addition. A million-vertex ring
 * then costs a chain of 16k vertices instead of 1M. Such features can differ from the serial
 * walk by f32 summation order only; all other features are unchanged bit for bit.
 *
 * **Geographic modes.** With linear edges, spherical area uses Chamberlain-Duquette (turf
 * parity), an approximation of degree-straight edges with second-order error in latitude span.
 * With `edgeModel: 'great-circle'` and metric `'great-circle'`, area uses signed spherical excess
 * on the context sphere (`sphere-polygon`), summed per edge as the Lambert chord term from the
 * feature origin less the bulge of the great-circle arc over that chord, so small rings keep
 * the relative precision of large ones. Perimeter uses great-circle chords in both modes.
 * Ellipsoidal modes retain `ellipsoidalEdgeModel`. Polygon centroids use the straight Lambert
 * equal-area edges even when area follows great circles or ellipsoidal geodesics.
 *
 * **Invalid geographic polygons.** Non-pole edges take wrapped longitude steps; edges along
 * the same pole take their raw step, so explicitly capped Antarctica rings are valid. Ambiguous
 * edges, rings wider than 360 degrees, and unprepared pole-winding rings report NaN area and
 * centroid and increment `output.status.invalidCount`. Great-circle edges through a pole or
 * between antipodal endpoints are ambiguous. Prepare global rings with `GPULonLatPolygonPreparation`.
 *
 * **Measure model.** {@link GPUGeometryMeasures.measures} describes the length and area models and
 * units of the outputs: the context's length unit and its square for areas. Requests for lengths
 * or areas reject known angular planar frames, even with metric none and omitted result units;
 * project to a planar linear frame first. Coordinate-only columns remain accepted with metric none.
 *
 * **Groups.** Features are stably sorted by group ID; one workgroup per group reduces its
 * features with a fixed tree (bitwise reproducible). Group centroids are the area- or
 * length-weighted mean of feature centroids. Geographic group centroids are the weighted mean of
 * the feature centroids as 3D unit vectors (a spherical centroid, correct across the
 * antimeridian); an antipodal group with no mean direction reports NaN. Planar groups are
 * unchanged. A group that contains an invalid feature reports NaN area and centroid.
 * Feature centroid longitude stays on the feature's unwrapped branch, while geographic group
 * centroids use the principal [-180, 180] branch. Geographic group bounds translate each feature
 * interval by a whole turn to align its center to the first nonempty feature's interval (stable feature-row
 * order), then take the union. Bounds and viewport comparisons need a common longitude branch.
 *
 * **Geodesic areas.** An `'ellipsoidal'` context with the default `ellipsoidalEdgeModel` replaces every edge of 20 km or more by its
 * geodesic, sampled with Vincenty's direct solution at the ends and midpoint of spans of at most
 * 250 km (at most 16 spans) and summed as a chord plus its exact parabolic-segment bulge, in the
 * same equal-area coordinates (local origin) as `'wgs84'`, so the f32 sum never subtracts two
 * large areas to the equator. Against GeographicLib (`pyproj.Geod.geometry_area_perimeter`) this
 * measured within 1e-6 relative on regional and continental polygons (straight equal-area edges are off by up to 30% on the longest); edges shorter than 20 km keep straight
 * equal-area edges (their bulge is below f32 position noise). Perimeter is the Vincenty length.
 * Nonconverged ellipsoidal edges report NaN length/area/centroid and increment `invalidCount`.
 * Near-antipodal inputs remain unsupported; the former Lambert/chord fallback did not establish
 * a geodesic accuracy guarantee.
 *
 * **Points.** `geometryType: 'points'` reports vertex counts, bounds, extreme vertices and the
 * vertex-mean centroid; group centroids weight features by vertex count, so they equal the mean
 * of all member points.
 *
 * Empty features report zero length/area, zero vertices and NaN centroid and bounds.
 */
export class GPUGeometryMeasures implements GPUCommandNodeProducer {
  /** Prefix for every node and transient ID. */
  readonly id: string;
  /** Validated properties. */
  readonly props: GeometryMeasuresConstructionSnapshot;
  /** Canonical coordinate and metric contract. */
  readonly spatialContext: GPUSpatialContext;
  /** Number of features. */
  readonly featureCount: number;
  /** Machine-readable length and area models and units of the outputs. */
  readonly measures: GPUMeasureDescription;
  /** Internal kernel model resolved from `spatialContext`; not a prop. */
  readonly coordinateSystem: GPUGeometryCoordinateSystem;
  /** Resolved sphere radius for lengths, in the context's length unit. */
  readonly radius: number;
  /** Area radius: context sphere for great-circle edges, authalic sphere for linear edges. */
  readonly areaRadius: number;
  /** Resolved ring size above which a feature is measured cooperatively (0 disables). */
  readonly cooperativeRingRows: number;

  constructor(inputProps: GPUGeometryMeasuresProps) {
    const snapshot = captureMeasureFields(inputProps);
    validateMeasureOutputKeys(snapshot.id ?? 'geometry-measures', 'output', snapshot.output);
    validateMeasureOutputKeys(
      snapshot.id ?? 'geometry-measures',
      'groupOutput',
      snapshot.groupOutput
    );
    const featureOutput: GeometryMeasuresFeatureOutputSnapshot | undefined = snapshot.output;
    const constructionOutput =
      featureOutput &&
      captureConstructionFields(featureOutput, [
        'lengths',
        'areas',
        'centroids',
        'bounds',
        'vertexCounts',
        'extremeVertices',
        'featureCounts',
        'status'
      ]);
    const props = Object.freeze({
      ...snapshot,
      output:
        constructionOutput &&
        Object.freeze({
          ...constructionOutput,
          status:
            constructionOutput.status &&
            captureConstructionFields(constructionOutput.status, ['invalidCount'])
        }),
      groupOutput:
        snapshot.groupOutput &&
        captureConstructionFields(snapshot.groupOutput, [
          'lengths',
          'areas',
          'centroids',
          'bounds',
          'vertexCounts',
          'featureCounts'
        ])
    });
    this.id = props.id ?? 'geometry-measures';
    this.props = props;
    this.spatialContext = resolveGPUSpatialContext(
      this.id,
      props.spatialContext,
      GEOMETRY_MEASURES_SPATIAL_CONTEXT_SUPPORT
    );
    const requestsMeasurement =
      props.output?.lengths !== undefined ||
      props.output?.areas !== undefined ||
      props.groupOutput?.lengths !== undefined ||
      props.groupOutput?.areas !== undefined;
    const frame = this.spatialContext.frame;
    const registryUnit = frame?.crs
      ? getKnownGPUSpatialFrameUnit(frame.crs.trim().toUpperCase())
      : undefined;
    // A partial explicit unit declaration cannot erase recognized CRS dimension metadata.
    const angularUnit = [frame?.unit, registryUnit].find(
      unit => unit?.degreesPerUnit !== undefined
    );
    validateRequirement(
      this.id,
      !requestsMeasurement ||
        this.spatialContext.coordinateSpace !== 'planar' ||
        angularUnit === undefined,
      `frame units ${angularUnit?.name} are angular; project positions to a planar linear frame before measuring length or area`
    );
    this.coordinateSystem = resolveGeometryMeasureCoordinateSystem(
      this.id,
      this.spatialContext,
      props.ellipsoidalEdgeModel
    );
    this.measures = describeGeometryMeasures(this.coordinateSystem, this.spatialContext);
    this.radius = getGPUSphereRadius(this.spatialContext);
    this.areaRadius =
      getGPUEdgeModel(this.spatialContext) === 'great-circle'
        ? this.radius
        : getGPUAuthalicSphereRadius(this.spatialContext);
    this.cooperativeRingRows = props.cooperativeRingRows ?? COOPERATIVE_RING_ROWS;
    const {id} = this;
    const {status, ...output} = props.output ?? {};
    const groupOutput = props.groupOutput ?? {};
    if (!['lines', 'polygons', 'points'].includes(props.geometryType)) {
      throw new Error(`${id} geometryType must be 'lines', 'polygons' or 'points'`);
    }
    validateCapacity(id, 'cooperativeRingRows', this.cooperativeRingRows, 0);
    validateRequirement(
      id,
      props.geodesicAreaTolerance === undefined ||
        (Number.isFinite(props.geodesicAreaTolerance) && props.geodesicAreaTolerance > 0),
      'geodesicAreaTolerance must be a positive finite number'
    );
    // The per-edge subdivision is a power-of-two private array of at most 256 segments.
    const maximumSegments = props.geodesicAreaMaximumSegments ?? 256;
    validatePowerOfTwo(id, 'geodesicAreaMaximumSegments', maximumSegments, 2, 256);
    // The radius comes from a validated spatial context.
    validateRequirement(
      id,
      Number.isFinite(this.radius) && this.radius > 0,
      'spatialContext sphere radius must be a positive finite number'
    );
    validateSinglePackedView(props.positions, ['float32x2'], `${id} positions`);
    const layout = getMeasuredLayout(props);
    if (props.geometryType === 'points' && props.featureOffsets) {
      validateGPUMultipartGeometryPort(id, {
        kind: 'points',
        positions: props.positions,
        featureOffsets: props.featureOffsets
      });
    } else if (props.geometryType === 'lines' && props.featureOffsets) {
      validateGPUMultipartGeometryPort(id, {
        kind: 'lines',
        positions: props.positions,
        lineOffsets: props.lineOffsets,
        featureOffsets: props.featureOffsets
      });
    }
    for (const name of ['ringOffsets', 'featureOffsets', 'polygonOffsets'] as const) {
      const view = layout[name];
      if (view) {
        validateSinglePackedView(view, ['uint32'], `${id} ${name}`);
        if (view.length < (name === 'featureOffsets' ? 2 : 1)) {
          throw new Error(
            `${id} ${name} must contain at least ${name === 'featureOffsets' ? 2 : 1} rows`
          );
        }
      }
    }
    this.featureCount = layout.featureOffsets
      ? layout.featureOffsets.length - 1
      : layout.ringOffsets
        ? layout.ringOffsets.length - 1
        : props.positions.length;
    validateMeasureColumns(id, 'output', output, this.featureCount);
    const hasGroupOutput = Object.values(groupOutput).some(Boolean);
    if (props.groupIds) {
      validateSinglePackedView(props.groupIds, ['uint32'], `${id} groupIds`);
      if (props.groupIds.length !== this.featureCount) {
        throw new Error(`${id} groupIds length must equal the feature count`);
      }
      validateCapacity(id, 'groupCount', props.groupCount ?? 0);
      if (!hasGroupOutput) {
        throw new Error(`${id} groupIds require at least one groupOutput column`);
      }
      validateMeasureColumns(id, 'groupOutput', groupOutput, props.groupCount ?? 0);
    } else if (hasGroupOutput) {
      throw new Error(`${id} groupOutput requires groupIds`);
    }
    const invalidCount = status?.invalidCount;
    if (invalidCount) {
      validateSinglePackedView(invalidCount, ['uint32'], `${id} output.status.invalidCount`);
      if (invalidCount.length < 1) {
        throw new Error(`${id} output.status.invalidCount must contain one uint32 row`);
      }
    }
    if (!Object.values(output).some(Boolean) && !hasGroupOutput) {
      throw new Error(`${id} requires at least one output column`);
    }
    // Binding checks ignore falsy entries. Construction validated every truthy column.
    validateGraphOutputsDisjointFromInputs(
      id,
      [
        ...Object.values(output as GeometryMeasureColumns),
        ...Object.values(groupOutput),
        invalidCount
      ],
      [
        props.positions,
        layout.ringOffsets,
        layout.featureOffsets,
        layout.polygonOffsets,
        props.groupIds
      ]
    );
  }

  /**
   * Returns the feature node and feature scatter node, then with groups the sort, offsets, reduce
   * and group scatter nodes.
   */
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {props, id, featureCount} = this;
    const {status, ...capturedOutput} = props.output ?? {};
    // Graph binding and scatter only use the truthy columns checked at construction.
    const output = capturedOutput as GeometryMeasureColumns;
    const groupOutput = props.groupOutput ?? {};
    const layout = getMeasuredLayout(props);
    validateGraphChunkBindingRanges(
      graph,
      id,
      Object.fromEntries(
        [
          props.positions,
          layout.ringOffsets,
          layout.featureOffsets,
          layout.polygonOffsets,
          props.groupIds,
          status?.invalidCount,
          ...Object.values(output),
          ...Object.values(groupOutput)
        ].map((view, index) => [String(index), view])
      )
    );
    validateGeometryScratchByteLengths(graph, id, {
      featureStatistics: featureCount * GEOMETRY_STATS_STRIDE * 4,
      ...(props.groupIds && props.groupCount
        ? {
            groupStatistics: props.groupCount * GEOMETRY_STATS_STRIDE * 4,
            groupOffsets: (props.groupCount + 1) * 4,
            ...getGeometrySortScratchByteLengths(featureCount)
          }
        : {})
    });
    const isPolygon = props.geometryType === 'polygons';
    const featureStats = createTransientView(
      graph,
      `${id}-feature-stats`,
      'uint32',
      featureCount * GEOMETRY_STATS_STRIDE
    );
    const featureNodeProps = {
      id: `${id}-features`,
      operation: OPERATION,
      positions: props.positions,
      ringOffsets: layout.ringOffsets,
      featureOffsets: layout.featureOffsets,
      polygonOffsets: layout.polygonOffsets,
      featureCount,
      isPolygon,
      isPoint: props.geometryType === 'points',
      coordinateSystem: this.coordinateSystem,
      greatCircleEdges: getGPUEdgeModel(this.spatialContext) === 'great-circle',
      radius: this.radius,
      areaRadius: this.areaRadius,
      ellipsoid: getGPUEllipsoid(this.spatialContext),
      ellipsoidalInverse: props.ellipsoidalInverse,
      geodesicAreaTolerance: props.geodesicAreaTolerance,
      geodesicAreaMaximumSegments: props.geodesicAreaMaximumSegments,
      lengthScale:
        this.spatialContext.metric === 'ellipsoidal' && this.spatialContext.units === 'kilometers'
          ? 0.001
          : 1,
      featureStats
    };
    const invalidCount = status?.invalidCount;
    // Rings of at most the threshold can never make a feature cooperative.
    const hasCooperativeFeatures =
      this.cooperativeRingRows > 0 && props.positions.length > this.cooperativeRingRows;
    const nodes: GPUCommandNode<Parameters>[] = [
      createFeatureMeasuresNode<Parameters>(graph, {
        ...featureNodeProps,
        cooperativeRingRows: hasCooperativeFeatures ? this.cooperativeRingRows : 0
      })
    ];
    if (hasCooperativeFeatures) {
      nodes.push(
        createFeatureMeasuresNode<Parameters>(graph, {
          ...featureNodeProps,
          id: `${id}-features-cooperative`,
          cooperative: true,
          cooperativeRingRows: this.cooperativeRingRows
        })
      );
    }
    if (invalidCount) {
      nodes.push(
        createFillNode<Parameters>(graph, {
          id: `${id}-clear-invalid-count`,
          operation: OPERATION,
          view: invalidCount,
          type: 'u32',
          value: '0u',
          componentCount: 1
        }),
        createInvalidCountNode<Parameters>(graph, id, featureCount, featureStats, invalidCount)
      );
    }
    if (Object.values(output).some(Boolean)) {
      nodes.push(
        createMeasuresScatterNode<Parameters>(graph, {
          id: `${id}-feature-output`,
          operation: OPERATION,
          rowCount: featureCount,
          stats: featureStats,
          columns: output
        })
      );
    }
    if (props.groupIds && props.groupCount) {
      nodes.push(...this._getGroupNodes(graph, props.groupIds, props.groupCount, featureStats));
    }
    return nodes;
  }

  private _getGroupNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>,
    groupIds: GraphDataView<'uint32'>,
    groupCount: number,
    featureStats: GraphDataView<'uint32'>
  ): GPUCommandNode<Parameters>[] {
    const {id, featureCount} = this;
    const sortKeys = createTransientView(graph, `${id}-group-keys`, 'uint32', featureCount);
    const sortValues = createTransientView(graph, `${id}-group-values`, 'uint32', featureCount);
    const sortedKeys = createTransientView(
      graph,
      `${id}-group-sorted-keys`,
      'uint32',
      featureCount
    );
    const sortedIndices = createTransientView(
      graph,
      `${id}-group-sorted-indices`,
      'uint32',
      featureCount
    );
    const groupOffsets = createTransientView(
      graph,
      `${id}-group-offsets`,
      'uint32',
      groupCount + 1
    );
    const groupStats = createTransientView(
      graph,
      `${id}-group-stats`,
      'uint32',
      groupCount * GEOMETRY_STATS_STRIDE
    );
    return [
      createGroupSortPrepareNode<Parameters>(graph, {
        id: `${id}-group-sort-prepare`,
        operation: OPERATION,
        groupIds,
        groupCount,
        sortKeys,
        sortValues
      }),
      ...new GPUSort({
        id: `${id}-group-sort`,
        keys: sortKeys,
        values: sortValues,
        outputKeys: sortedKeys,
        outputValues: sortedIndices,
        keyBits: getSortKeyBits(groupCount)
      }).getCommandNodes(graph),
      createSortedSegmentOffsetsNode<Parameters>(graph, {
        id: `${id}-group-offsets`,
        operation: OPERATION,
        variant: 'group-offsets',
        segmentCount: groupCount,
        sortedKeys,
        segmentOffsets: groupOffsets
      }),
      createGroupReduceNode<Parameters>(graph, {
        id: `${id}-group-reduce`,
        operation: OPERATION,
        isPolygon: this.props.geometryType === 'polygons',
        isPoint: this.props.geometryType === 'points',
        isGeographic: this.coordinateSystem !== 'planar',
        groupCount,
        sortedIndices,
        groupOffsets,
        featureStats,
        groupStats
      }),
      createMeasuresScatterNode<Parameters>(graph, {
        id: `${id}-group-output`,
        operation: OPERATION,
        rowCount: groupCount,
        stats: groupStats,
        columns: this.props.groupOutput as GeometryMeasureColumns
      })
    ];
  }
}

/**
 * Maps the public layout to the kernel's ring layout: polygons keep the four levels; lines use
 * `lineOffsets` as ring offsets and `featureOffsets` as feature-to-ring; a point set is one ring
 * spanning its points, so `featureOffsets` doubles as the ring offsets.
 */
function getMeasuredLayout(props: GeometryMeasuresConstructionSnapshot): {
  ringOffsets?: GraphDataView<'uint32'>;
  featureOffsets?: GraphDataView<'uint32'>;
  polygonOffsets?: GraphDataView<'uint32'>;
} {
  switch (props.geometryType) {
    case 'polygons':
      return {
        ringOffsets: props.ringOffsets,
        featureOffsets: props.featureOffsets,
        polygonOffsets: props.polygonOffsets
      };
    case 'lines':
      return {ringOffsets: props.lineOffsets, featureOffsets: props.featureOffsets};
    default:
      return {ringOffsets: props.featureOffsets};
  }
}

function describeGeometryMeasures(
  coordinateSystem: GPUGeometryCoordinateSystem,
  spatialContext: GPUSpatialContext
): GPUMeasureDescription {
  const areaModels: Record<GPUGeometryCoordinateSystem, GPUAreaModel> = {
    planar: 'planar',
    spherical: 'sphere-equal-area',
    wgs84: 'wgs84-authalic',
    geodesic: 'geodesic'
  };
  const lengthModels: Record<GPUGeometryCoordinateSystem, GPULengthModel> = {
    planar: 'planar',
    spherical: 'great-circle',
    wgs84: 'ellipsoidal-geodesic',
    geodesic: 'ellipsoidal-geodesic'
  };
  const lengthUnits = getGPULengthUnits(spatialContext);
  return {
    lengthModel: lengthModels[coordinateSystem],
    areaModel:
      coordinateSystem === 'spherical' && getGPUEdgeModel(spatialContext) === 'great-circle'
        ? 'sphere-polygon'
        : areaModels[coordinateSystem],
    lengthUnits,
    areaUnits: getGPUAreaUnit(lengthUnits)
  };
}

function createInvalidCountNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  featureCount: number,
  featureStats: GraphDataView<'uint32'>,
  invalidCount: GPUStatusScalar
): GPUCommandNode<Parameters> {
  const bindings: WGSLKernelBinding[] = [
    {name: 'featureStats', view: featureStats, type: 'u32', access: 'read'},
    {name: 'invalidCount', view: invalidCount, type: 'atomic<u32>', access: 'read_write'}
  ];
  return createWGSLKernelNode<Parameters>(graph, {
    id: `${id}-invalid-count`,
    operation: OPERATION,
    variant: 'invalid-count',
    bindings,
    invocationCount: featureCount,
    declarations: `const STATS_STRIDE: u32 = ${GEOMETRY_STATS_STRIDE}u;`,
    body: `if (featureStats[featureStatsOffset + index * STATS_STRIDE + 15u] > 0u) {
    atomicAdd(&invalidCount[invalidCountOffset], 1u);
  }`
  });
}

function resolveGeometryMeasureCoordinateSystem(
  id: string,
  spatialContext: GPUSpatialContext,
  ellipsoidalEdgeModel: 'coordinate-linear' | 'geodesic' | undefined
): GPUGeometryCoordinateSystem {
  if (ellipsoidalEdgeModel && spatialContext.metric !== 'ellipsoidal') {
    throw new Error(`${id} ellipsoidalEdgeModel requires an ellipsoidal spatial context`);
  }
  if (spatialContext.coordinateSpace === 'planar') {
    return 'planar';
  }
  if (spatialContext.metric === 'great-circle') {
    return 'spherical';
  }
  return ellipsoidalEdgeModel === 'coordinate-linear' ? 'wgs84' : 'geodesic';
}

function validateMeasureColumns(id: string, name: string, columns: object, rowCount: number): void {
  const formats = {
    lengths: 'float32',
    areas: 'float32',
    centroids: 'float32x2',
    bounds: 'float32x4',
    vertexCounts: 'uint32',
    extremeVertices: 'uint32x4',
    featureCounts: 'uint32'
  } as const;
  for (const [column, view] of Object.entries(columns) as [
    keyof typeof formats,
    GraphDataView | undefined
  ][]) {
    if (!view) {
      continue;
    }
    if (!(column in formats) || (name === 'groupOutput' && column === 'extremeVertices')) {
      throw new Error(`${id} ${name}.${column} is not a measure column`);
    }
    validateSinglePackedView(view, [formats[column]], `${id} ${name}.${column}`);
    if (view.length !== rowCount) {
      throw new Error(`${id} ${name}.${column} must hold ${rowCount} rows`);
    }
    // Non-polygon feature statistics already carry exact zero area (GEOS semantics).
  }
}
