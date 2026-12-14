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
import {GPUScan, GPUSort} from '@luma.gl/graph/gpu-primitives';
import {
  createWGSLKernelNode,
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  validateCapacity,
  validateRequirement,
  validateMaximumCount,
  validateSinglePackedView,
  validateGraphOutputsDisjointFromInputs
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  getGPUSegmentIntersectionMaximumVertexCount,
  type GPUSegmentGeometry
} from '../segment-intersection/index';
import {createSegmentPairNodes} from '../segment-intersection/segment-pair-nodes';
import {SEGMENT_PREDICATES_WGSL} from '../segment-intersection/segment-intersection-wgsl';
import type {GPUSpatialJoinGeometry} from '../spatial-join/index';
import {validateGPUMultipartGeometryPort} from '../../analysis-core/contracts/ports';
import {
  captureConstructionFields,
  snapshotConstructionSpatialContext
} from '../../analysis-core/kernels/construction-snapshot';
import {validateOutlineOutputPasses} from '../outline-geometry/validate-outline-output-passes';
import {GEOMETRY_EQUALITY_DISTANCE_WGSL} from './geometry-equality-distance-wgsl';
import {createAlignedRelateNodes} from './aligned-relate';
import {snapshotJoinGeometry} from '../spatial-join/spatial-join-construction-snapshot';

/** Point, multipoint, line, multiline and polygon hierarchies accepted by geometry predicates. */
export type GPUGeometryPredicatesGeometry = GPUSpatialJoinGeometry;
import {
  getPredicateFeatureCount,
  getPredicateGeometryBindings,
  getPredicateGeometryViews,
  getPredicateGeometryWGSL
} from './geometry-predicates-access';
import {GPU_GEOMETRY_PREDICATES_PARAMETER_LENGTH} from './geometry-predicates-parameters';
import {
  resolveGPUSpatialContext,
  resolveGPUSecondarySpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';

import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  getGeometrySortScratchByteLengths,
  validateGeometryScratchByteLengths
} from '../../analysis-core/graph-support/geometry-storage-validation';

import {validateSegmentIntersectionScratch} from '../../analysis-core/graph-support/segment-storage-validation';

const OPERATION = 'GPUGeometryPredicates';

/** Value written to the pair layout count when two features differ in structure. */
const STRUCTURE_MISMATCH = 0xffffffff;

/** Caller-owned outputs of {@link GPUGeometryPredicates}; every column is optional. */
export type GPUGeometryPredicatesOutput = {
  /**
   * Shapely `is_simple`: 1 when the feature has no self-intersection. Linestrings use
   * {@link GPUSegmentIntersection} in self mode (a closed linestring may meet itself only at its
   * ends). Polygons are simple when no ring crosses or touches itself; rings that meet each other
   * are not checked (`GPUGeometryValidity` does that). Multipoints are simple iff no point repeats;
   * multiline parts may meet only at endpoints of two open parts. Single points are always simple. Needs `overflow`
   * and `intersectionCapacity`.
   */
  isSimple?: GraphDataView<'uint32'>;
  /** Shapely `is_ring` for single linestrings: closed and simple. Always 0 for multipart features, points and polygons. */
  isRing?: GraphDataView<'uint32'>;
  /** Shapely `is_closed`: a line has two or more vertices with coincident ends; a multiline is nonempty with every part closed. Always 0 for points and polygons. */
  isClosed?: GraphDataView<'uint32'>;
  /**
   * Shapely `is_ccw` for linestrings, evaluated like GEOS 3.13 `Orientation::isCCW` on the vertex
   * list as stored (the last vertex is taken as the ring closure, so an unclosed line is judged
   * without its last vertex). Always 0 for points and polygons, like Shapely.
   */
  isCcw?: GraphDataView<'uint32'>;
  /** Shapely `get_num_points`: vertex count of a single linestring, `0` for multipart features, points and polygons. */
  numPoints?: GraphDataView<'uint32'>;
  /** Shapely `count_coordinates` per feature: stored vertex count, including closing duplicates. */
  numCoordinates?: GraphDataView<'uint32'>;
  /**
   * Shapely `get_num_interior_rings`: holes of a feature with exactly one polygon; `0` for
   * multipolygons (as Shapely), points and linestrings.
   */
  numInteriorRings?: GraphDataView<'uint32'>;
  /**
   * Shapely `get_num_geometries`: polygon count of a polygon feature (0 when it has none), `1` for
   * single points and linestrings. Multipart points/lines report their part count (0 when empty).
   */
  numGeometries?: GraphDataView<'uint32'>;
  /**
   * Shapely `equals_exact(a, b, tolerance)` per feature pair: same structure (polygon, ring and
   * vertex counts) and every vertex pair within the tolerance. NaN coordinates never match. Needs
   * `other` and `parameters`.
   */
  equalsExact?: GraphDataView<'uint32'>;
  /**
   * Shapely `equals_identical` per feature pair: same structure and bit-identical coordinates, where
   * `0` equals `-0` and NaN equals NaN. Needs `other`.
   */
  equalsIdentical?: GraphDataView<'uint32'>;
  /** Optional aligned DE-9IM matrix, in the join's packed format (bit 31 marks uncertainty). Valid empty operands retain their exterior cells; invalid pairs are suppressed to zero. */
  relate?: GraphDataView<'uint32'>;
  /** Opt-in feature-level topological predicates, evaluated from the aligned matrix. */
  topological?: Partial<
    Record<
      | 'equals'
      | 'intersects'
      | 'contains'
      | 'within'
      | 'covers'
      | 'coveredBy'
      | 'touches'
      | 'crosses'
      | 'overlaps'
      | 'containsProperly',
      GraphDataView<'uint32'>
    >
  >;
  /**
   * Shapely `extract_unique_points`: the distinct vertices of every feature in first-occurrence
   * order, compacted. Capacity must be at least the vertex count so nothing can overflow.
   * `-0` and `0` are the same point.
   */
  uniquePositions?: GraphDataView<'float32x2'>;
  /**
   * `featureCount + 1` offsets into `uniquePositions`: feature `i` owns rows
   * `[uniqueOffsets[i], uniqueOffsets[i + 1])`. The last entry is the total unique count.
   * Required with `uniquePositions`.
   */
  uniqueOffsets?: GraphDataView<'uint32'>;
  /** Independently requestable intersection scalars; `overflow` is required with `isSimple` or `isRing`. */
  status?: {
    /** One-row flag set to 1 when the intersection list or BVH overflowed; dependent simplicity and ring outputs are then 0 for every feature. */
    overflow?: GraphDataView<'uint32'>;
    /** Optional one-row unclamped number of same-feature segment intersections, for sizing `intersectionCapacity`. */
    intersectionCount?: GraphDataView<'uint32'>;
  };
};

/**
 * Properties for {@link GPUGeometryPredicates}.
 *
 * Per-frame: the contents of every input buffer and of `parameters` (the `equalsExact`
 * tolerance). Topology: view lengths, geometry kinds, `intersectionCapacity`, `leafCapacity`, and
 * which optional output views exist.
 */
export type GPUGeometryPredicatesProps = {
  /** Prefix for generated node and transient IDs. Defaults to `'geometry-predicates'`. */
  id?: string;
  /**
   * Planar only (default: native planar coordinates). A longitude-latitude context throws at
   * construction: project positions to a planar frame first, for example with
   * `createGPULocalFrame` (`contracts/local-frame`) and `GPULocalFrameProjection`
   * (`geometry-measures`), and pass the frame's context.
   */
  spatialContext?: GPUSpatialContext;
  /**
   * Context of `other` when declared separately from `spatialContext`. Must be compatible in
   * datum, coordinate space, metric, units and planar frame.
   * Omitted means `spatialContext` describes both inputs.
   */
  otherSpatialContext?: GPUSpatialContext;
  /**
   * Point, multipoint, linestring, multilinestring or polygon/multipolygon features in the GeoArrow layout of
   * `GPUSpatialPredicateJoin`. Each output column has one `uint32` row per feature, holding `0` or
   * `1` for the boolean columns. Optional point/line featureOffsets groups parts into features.
   */
  geometry: GPUGeometryPredicatesGeometry;
  /**
   * Capacity of the internal list of same-feature segment intersections. Required for every geometry
   * kind when requesting `isSimple`, `isRing` or either intersection status word. `isSimple` and
   * `isRing` additionally require `output.status.overflow`, including points. Non-point requests
   * limit `geometry.positions` to {@link getGPUSegmentIntersectionMaximumVertexCount} rows
   * (4194304 on a default device). Point-only status writers use no segment tree or tree vertex limit.
   */
  intersectionCapacity?: number;
  /** Power-of-two BVH leaf slots over segments. Defaults to the next power of two of the vertex count. */
  leafCapacity?: number;
  /**
   * Second geometry for element-wise comparison: feature `i` of `geometry` against feature `i` of
   * `other`. Must have the same feature count. Structural `equalsExact` and `equalsIdentical`
   * also require the same kind; aligned `relate` and `topological` outputs permit different kinds.
   */
  other?: GPUGeometryPredicatesGeometry;
  /**
   * Per-frame packed float32 view of at least {@link GPU_GEOMETRY_PREDICATES_PARAMETER_LENGTH}
   * elements written with `getGPUGeometryPredicatesParameterValues`. Required with `output.equalsExact`.
   */
  parameters?: GraphDataView<'float32'>;
  /** Caller-owned output columns and status. */
  output: GPUGeometryPredicatesOutput;
};

function snapshotGeometryPredicatesProps(inputProps: GPUGeometryPredicatesProps) {
  const contextFields = captureConstructionFields(inputProps, [
    'id',
    'spatialContext',
    'otherSpatialContext'
  ]);
  for (const field of ['spatialContext', 'otherSpatialContext'] as const) {
    const context = contextFields[field];
    validateRequirement(
      contextFields.id ?? 'geometry-predicates',
      context === undefined ||
        (context !== null && typeof context === 'object' && !Array.isArray(context)),
      `${field} must be an object descriptor; received ${typeof context === 'string' ? context : typeof context}`
    );
  }
  const resolvedPrimaryContext = resolveGPUSpatialContext(
    contextFields.id ?? 'geometry-predicates',
    contextFields.spatialContext
  );
  const snapshot = Object.freeze({
    ...captureConstructionFields(inputProps, [
      'geometry',
      'other',
      'intersectionCapacity',
      'leafCapacity',
      'parameters',
      'output'
    ]),
    ...contextFields,
    spatialContext: resolvedPrimaryContext,
    otherSpatialContext:
      contextFields.otherSpatialContext !== undefined &&
      contextFields.otherSpatialContext === contextFields.spatialContext
        ? resolvedPrimaryContext
        : contextFields.otherSpatialContext
  });
  const output = captureConstructionFields(snapshot.output, [
    'isSimple',
    'isRing',
    'isClosed',
    'isCcw',
    'numPoints',
    'numCoordinates',
    'numInteriorRings',
    'numGeometries',
    'equalsExact',
    'equalsIdentical',
    'relate',
    'topological',
    'uniquePositions',
    'uniqueOffsets',
    'status'
  ]);
  const spatialContext =
    snapshot.spatialContext && snapshotConstructionSpatialContext(snapshot.spatialContext);
  const otherSpatialContext =
    snapshot.otherSpatialContext === snapshot.spatialContext
      ? spatialContext
      : snapshot.otherSpatialContext &&
        snapshotConstructionSpatialContext(snapshot.otherSpatialContext);
  const geometrySnapshot = snapshotJoinGeometry(snapshot.geometry);
  const props = Object.freeze({
    ...snapshot,
    spatialContext,
    otherSpatialContext,
    geometry: geometrySnapshot,
    other:
      snapshot.other === snapshot.geometry
        ? geometrySnapshot
        : snapshot.other && snapshotJoinGeometry(snapshot.other),
    output: Object.freeze({
      ...output,
      topological:
        output.topological &&
        captureConstructionFields(output.topological, [
          'equals',
          'intersects',
          'contains',
          'within',
          'covers',
          'coveredBy',
          'touches',
          'crosses',
          'overlaps',
          'containsProperly'
        ]),
      status:
        output.status && captureConstructionFields(output.status, ['overflow', 'intersectionCount'])
    })
  });
  return {props, resolvedPrimaryContext};
}

/**
 * Per-feature geometry predicates and counts: the GPU analogs of the Shapely 2 / GeoPandas
 * attribute columns `is_simple`, `is_ring`, `is_closed`, `is_ccw`, `get_num_points`,
 * `count_coordinates`, `get_num_interior_rings`, `get_num_geometries`, the element-wise
 * `equals_exact` / `equals_identical` of two aligned geometry columns, and
 * `extract_unique_points`. Every output is optional and costs only its own kernels.
 *
 * `isSimple` and `isRing` run {@link GPUSegmentIntersection} in same-feature self mode, so they are
 * exact for finite f32 coordinates. The self-mode successor search looks 1024 vertices ahead, so a
 * line with more than 1024 consecutive repeated vertices may be misjudged. `extractUniquePoints`
 * sorts vertices by (feature, x, y) with three stable radix passes, marks the first occurrence of
 * every distinct point in each feature, and compacts in vertex order, so the output order is
 * Shapely's. Nothing is read back. Row-wise columns use one thread per feature; a single feature
 * with millions of vertices therefore runs the `equalsExact`, `equalsIdentical` and `isCcw`
 * loops serially.
 *
 * Empty features follow Shapely where the layout can express them (a linestring with no vertices
 * is not closed, a polygon feature with no polygons has zero geometries).
 */
export class GPUGeometryPredicates implements GPUCommandNodeProducer {
  /** Prefix for every node and transient ID. */
  readonly id: string;
  /** Validated properties. */
  readonly props: ReturnType<typeof snapshotGeometryPredicatesProps>['props'];
  /** Resolved spatial context (planar only). */
  readonly spatialContext: GPUSpatialContext;
  /** Number of features. */
  readonly featureCount: number;
  /** Number of vertices of `geometry`. */
  readonly vertexCount: number;

  constructor(inputProps: GPUGeometryPredicatesProps) {
    const {props: captured, resolvedPrimaryContext} = snapshotGeometryPredicatesProps(inputProps);
    this.id = captured.id ?? 'geometry-predicates';
    this.spatialContext = resolvedPrimaryContext;
    if (captured.otherSpatialContext !== undefined && !captured.other) {
      throw new Error(`${this.id} otherSpatialContext needs other`);
    }
    const resolvedOtherContext = resolveGPUSecondarySpatialContext(
      this.id,
      'other',
      captured.otherSpatialContext,
      this.spatialContext
    );
    const props = Object.freeze({
      ...captured,
      spatialContext: this.spatialContext,
      ...(captured.otherSpatialContext !== undefined
        ? {otherSpatialContext: resolvedOtherContext}
        : {})
    });
    this.props = props;
    const {id} = this;
    const {topological, status, ...columns} = props.output;
    const writable = Object.entries({
      ...columns,
      ...Object.fromEntries(
        Object.entries(topological ?? {}).map(([name, view]) => [
          `output.topological.${name}`,
          view
        ])
      ),
      ...Object.fromEntries(
        Object.entries(status ?? {}).map(([name, view]) => [`output.status.${name}`, view])
      )
    });
    const usesSegmentTree = props.geometry.kind !== 'points' && props.geometry.positions.length > 0;
    validateOutlineOutputPasses(id, Object.fromEntries(writable), [
      ['equalsExact', 'equalsIdentical'],
      ...(usesSegmentTree ? [['output.status.overflow', 'output.status.intersectionCount']] : [])
    ]);
    // Public outputs reused as inputs must also respect each dispatch's read/write separation.
    validateGraphOutputsDisjointFromInputs(
      id,
      {isRing: props.geometry.kind !== 'points' ? props.output.isRing : undefined},
      {isSimple: props.output.isSimple}
    );
    validateGraphOutputsDisjointFromInputs(
      id,
      {isSimple: props.output.isSimple},
      {
        overflow: usesSegmentTree ? status?.overflow : undefined,
        uniqueOffsets:
          props.geometry.kind === 'points' && props.geometry.featureOffsets
            ? props.output.uniqueOffsets
            : undefined
      }
    );
    validateGraphOutputsDisjointFromInputs(id, topological ?? {}, {relate: props.output.relate});
    const {geometry} = props;
    this.featureCount = getPredicateFeatureCount(geometry);
    this.vertexCount = geometry.positions.length;
    this.validateGeometry('geometry', geometry);
    if (this.featureCount < 1) {
      throw new Error(`${id} geometry must contain at least one feature`);
    }
    for (const [name, view] of [
      ['isSimple', props.output.isSimple],
      ['isRing', props.output.isRing],
      ['isClosed', props.output.isClosed],
      ['isCcw', props.output.isCcw],
      ['numPoints', props.output.numPoints],
      ['numCoordinates', props.output.numCoordinates],
      ['numInteriorRings', props.output.numInteriorRings],
      ['numGeometries', props.output.numGeometries],
      ['equalsExact', props.output.equalsExact],
      ['equalsIdentical', props.output.equalsIdentical]
    ] as const) {
      if (view) {
        validateSinglePackedView(view, ['uint32'], `${id} ${name}`);
        if (view.length !== this.featureCount) {
          throw new Error(`${id} ${name} length must equal the feature count`);
        }
      }
    }
    if (props.output.isSimple || props.output.isRing) {
      if (!props.output.status?.overflow) {
        throw new Error(
          `${id} isSimple and isRing require status.overflow and intersectionCapacity`
        );
      }
    }
    if (this.requiresIntersections() && props.geometry.kind !== 'points') {
      validateRequirement(
        id,
        props.leafCapacity === undefined ||
          props.leafCapacity >= this.vertexCount ||
          Boolean(props.output.status?.overflow),
        `leafCapacity ${String(props.leafCapacity)} below the right segment slot count ${this.vertexCount} requires output.status.overflow; use a complete tree for an intersectionCount-only request`
      );
    }
    if (this.requiresIntersections()) {
      validateCapacity(id, 'intersectionCapacity', props.intersectionCapacity as number);
    }
    for (const [name, view] of [
      ['overflow', props.output.status?.overflow],
      ['intersectionCount', props.output.status?.intersectionCount]
    ] as const) {
      if (view) {
        validateSinglePackedView(view, ['uint32'], `${id} ${name}`);
        if (view.length < 1) {
          throw new Error(`${id} ${name} must contain one uint32 row`);
        }
      }
    }
    if (props.output.equalsExact || props.output.equalsIdentical) {
      const {other} = props;
      if (!other) {
        throw new Error(`${id} equalsExact and equalsIdentical require other`);
      }
      this.validateGeometry('other', other);
      if (other.kind !== geometry.kind || getPredicateFeatureCount(other) !== this.featureCount) {
        throw new Error(`${id} other must have the kind and feature count of geometry`);
      }
    }
    if (props.output.relate || Object.values(props.output.topological ?? {}).some(Boolean)) {
      if (!props.other) throw new Error(`${id} output.relate and output.topological require other`);
      this.validateGeometry('other', props.other);
      validateGraphOutputsDisjointFromInputs(
        id,
        [props.output.relate, ...Object.values(props.output.topological ?? {})],
        [...getPredicateGeometryViews(props.geometry), ...getPredicateGeometryViews(props.other)]
      );
      if (getPredicateFeatureCount(props.other) !== this.featureCount)
        throw new Error(`${id} other must have the same feature count for aligned topology`);
      for (const [name, view] of Object.entries({
        relate: props.output.relate,
        ...props.output.topological
      }))
        if (view) {
          validateSinglePackedView(view, ['uint32'], `${id} output.${name}`);
          if (view.length !== this.featureCount)
            throw new Error(`${id} output.${name} length must equal feature count`);
        }
    }
    if (props.output.equalsExact) {
      if (!props.parameters) {
        throw new Error(`${id} equalsExact requires parameters`);
      }
      validateSinglePackedView(props.parameters, ['float32'], `${id} parameters`);
      if (props.parameters.length < GPU_GEOMETRY_PREDICATES_PARAMETER_LENGTH) {
        throw new Error(
          `${id} parameters must hold ${GPU_GEOMETRY_PREDICATES_PARAMETER_LENGTH} elements`
        );
      }
    }
    if (props.output.uniquePositions || props.output.uniqueOffsets) {
      if (!props.output.uniquePositions || !props.output.uniqueOffsets) {
        throw new Error(`${id} uniquePositions and uniqueOffsets must be given together`);
      }
      validateSinglePackedView(
        props.output.uniquePositions,
        ['float32x2'],
        `${id} uniquePositions`
      );
      validateSinglePackedView(props.output.uniqueOffsets, ['uint32'], `${id} uniqueOffsets`);
      if (props.output.uniquePositions.length < this.vertexCount) {
        throw new Error(`${id} uniquePositions must hold at least the vertex count`);
      }
      if (props.output.uniqueOffsets.length !== this.featureCount + 1) {
        throw new Error(`${id} uniqueOffsets must have featureCount + 1 rows`);
      }
    }
  }

  private validateGeometry(name: string, geometry: GPUSpatialJoinGeometry): void {
    const {id} = this;
    validateSinglePackedView(geometry.positions, ['float32x2'], `${id} ${name}.positions`);
    if (geometry.kind !== 'polygons' && geometry.featureOffsets) {
      validateGPUMultipartGeometryPort(id, geometry);
    }
    for (const view of getPredicateGeometryViews(geometry).slice(1)) {
      validateSinglePackedView(view, ['uint32'], `${id} ${name} offsets`);
      if (view.length < 1) {
        throw new Error(`${id} ${name} offsets require a terminal entry`);
      }
    }
  }

  private requiresIntersections(): boolean {
    const {output} = this.props;
    return Boolean(
      output.isSimple ||
        output.isRing ||
        output.status?.intersectionCount ||
        output.status?.overflow
    );
  }

  private getViews(): (GraphDataView | undefined)[] {
    const {props} = this;
    return [
      ...getPredicateGeometryViews(props.geometry),
      ...((props.output.equalsExact ||
        props.output.equalsIdentical ||
        props.output.relate ||
        props.output.topological) &&
      props.other
        ? getPredicateGeometryViews(props.other)
        : []),
      props.output.isSimple,
      props.output.isRing,
      props.output.isClosed,
      props.output.isCcw,
      props.output.numPoints,
      props.output.numCoordinates,
      props.output.numInteriorRings,
      props.output.numGeometries,
      props.output.status?.overflow,
      props.output.status?.intersectionCount,
      props.output.equalsExact ? props.parameters : undefined,
      props.output.equalsExact,
      props.output.equalsIdentical,
      props.output.relate,
      ...Object.values(props.output.topological ?? {}),
      props.output.uniquePositions,
      props.output.uniqueOffsets
    ];
  }

  /** Returns the column, segment intersection, pair comparison and unique point nodes in order. */
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props, featureCount} = this;
    validateGraphChunkBindingRanges(
      graph,
      id,
      Object.fromEntries(this.getViews().map((view, index) => [String(index), view]))
    );
    if (this.requiresIntersections() && props.geometry.kind !== 'points') {
      // The simplicity and ring tests build a segment table over every vertex.
      validateMaximumCount(
        id,
        'geometry.positions rows',
        this.vertexCount,
        getGPUSegmentIntersectionMaximumVertexCount(graph.device)
      );
    }
    if (this.vertexCount > 0 && this.requiresIntersections() && props.geometry.kind !== 'points')
      validateSegmentIntersectionScratch(
        graph,
        id,
        this.vertexCount,
        this.vertexCount,
        props.intersectionCapacity as number,
        props.leafCapacity
      );
    validateGeometryScratchByteLengths(graph, id, {
      featureColumns:
        featureCount * (props.output.equalsExact || props.output.equalsIdentical ? 12 : 4),
      ...(props.output.relate || props.output.topological
        ? {
            alignedMatrices: featureCount * 4,
            ...(props.geometry.kind === 'polygons' || props.other?.kind === 'polygons'
              ? {alignedPolygonRanges: featureCount * 8}
              : {})
          }
        : {}),
      ...(props.output.uniquePositions ||
      (props.geometry.kind === 'points' && props.geometry.featureOffsets && props.output.isSimple)
        ? getGeometrySortScratchByteLengths(this.vertexCount)
        : {})
    });
    const {geometry} = props;
    const nodes: GPUCommandNode<Parameters>[] = [];
    const geometryBindings = getPredicateGeometryBindings('g', geometry);
    const geometryWGSL = `${COMMON_WGSL}\n${getPredicateGeometryWGSL('g', geometry)}`;
    const isLines = geometry.kind === 'lines';
    const isMultiLines = isLines && Boolean(geometry.featureOffsets);

    const addColumn = (
      name: string,
      output: GraphDataView<'uint32'>,
      body: string,
      options: {
        declarations?: string;
        bindings?: WGSLKernelBinding[];
      } = {}
    ) => {
      nodes.push(
        createWGSLKernelNode<Parameters>(graph, {
          id: `${id}-${name}`,
          operation: OPERATION,
          variant: name,
          bindings: [
            ...geometryBindings,
            ...(options.bindings ?? []),
            {
              name: 'output',
              view: output,
              type: 'u32',
              access: 'read_write'
            }
          ],
          invocationCount: featureCount,
          declarations: `${geometryWGSL}\n${options.declarations ?? ''}`,
          body
        })
      );
    };
    const vertexRange = `let start = gVertexStart(index);
  let end = gVertexStart(index + 1u);`;
    const write = (expression: string) => `output[outputOffset + index] = ${expression};`;

    if (props.output.isClosed) {
      addColumn(
        'is-closed',
        props.output.isClosed,
        isMultiLines
          ? `let first = gFeatureOffsets[gFeatureOffsetsOffset + index];
  let last = gFeatureOffsets[gFeatureOffsetsOffset + index + 1u];
  var closed = first < last;
  for (var line = first; line < last; line++) {
    let start = gLineOffsets[gLineOffsetsOffset + line];
    let end = gLineOffsets[gLineOffsetsOffset + line + 1u];
    if (${CLOSED_EXPRESSION} == 0u) { closed = false; }
  }
  ${write('select(0u, 1u, closed)')}`
          : isLines
            ? `${vertexRange}\n  ${write(CLOSED_EXPRESSION)}`
            : write('0u')
      );
    }
    if (props.output.numPoints) {
      addColumn(
        'num-points',
        props.output.numPoints,
        isLines && !isMultiLines ? `${vertexRange}\n  ${write('end - start')}` : write('0u')
      );
    }
    if (props.output.numCoordinates) {
      addColumn(
        'num-coordinates',
        props.output.numCoordinates,
        `${vertexRange}\n  ${write('end - start')}`
      );
    }
    if (props.output.numInteriorRings) {
      addColumn(
        'num-interior-rings',
        props.output.numInteriorRings,
        geometry.kind === 'polygons'
          ? `let firstPolygon = gFeatureOffsets[gFeatureOffsetsOffset + index];
  let polygonCount = gFeatureOffsets[gFeatureOffsetsOffset + index + 1u] - firstPolygon;
  var holes = 0u;
  if (polygonCount == 1u) {
    let ringCount = gPolygonOffsets[gPolygonOffsetsOffset + firstPolygon + 1u] - gPolygonOffsets[gPolygonOffsetsOffset + firstPolygon];
    holes = select(0u, ringCount - 1u, ringCount > 0u);
  }
  ${write('holes')}`
          : write('0u')
      );
    }
    if (props.output.numGeometries) {
      addColumn(
        'num-geometries',
        props.output.numGeometries,
        geometry.featureOffsets
          ? write(
              'gFeatureOffsets[gFeatureOffsetsOffset + index + 1u] - gFeatureOffsets[gFeatureOffsetsOffset + index]'
            )
          : write('1u')
      );
    }
    if (props.output.isCcw) {
      addColumn(
        'is-ccw',
        props.output.isCcw,
        isLines && !isMultiLines
          ? `${vertexRange}\n  ${write('getLineIsCcw(start, end - start)')}`
          : write('0u'),
        {declarations: `${SEGMENT_PREDICATES_WGSL}\n${CCW_WGSL}`}
      );
    }

    // Simplicity: segment intersections within each feature, folded into an AND per feature.
    if (this.requiresIntersections() && geometry.kind !== 'points') {
      const simple =
        props.output.isSimple ?? createTransientView(graph, `${id}-simple`, 'uint32', featureCount);
      nodes.push(...this.getSimplicityNodes(graph, geometry, simple));
      if (props.output.isRing) {
        addColumn(
          'is-ring',
          props.output.isRing,
          isLines && !isMultiLines
            ? `${vertexRange}\n  ${write(`select(0u, simple[simpleOffset + index], ${CLOSED_EXPRESSION} == 1u)`)}`
            : write('0u'),
          {bindings: [{name: 'simple', view: simple, type: 'u32', access: 'read'}]}
        );
      }
    } else {
      if (props.output.isSimple && !geometry.featureOffsets) {
        addColumn('is-simple', props.output.isSimple, write('1u'));
      }
      if (props.output.isRing) {
        addColumn('is-ring', props.output.isRing, write('0u'));
      }
      if (this.requiresIntersections()) {
        for (const [name, view] of Object.entries(props.output.status ?? {})) {
          if (view)
            nodes.push(
              createWGSLKernelNode(graph, {
                id: `${id}-${name}-clear`,
                operation: OPERATION,
                bindings: [{name: 'output', view, type: 'u32', access: 'read_write'}],
                invocationCount: 1,
                body: 'output[outputOffset] = 0u;'
              })
            );
        }
      }
    }

    if (props.output.equalsExact || props.output.equalsIdentical) {
      nodes.push(...this.getPairNodes(graph));
    }
    if (props.output.relate || Object.values(props.output.topological ?? {}).some(Boolean))
      nodes.push(...createAlignedRelateNodes(graph, id, props, featureCount));
    const needsPointSimplicity =
      geometry.kind === 'points' &&
      Boolean(geometry.featureOffsets) &&
      Boolean(props.output.isSimple);
    if (props.output.uniquePositions || needsPointSimplicity) {
      const uniquePositions =
        props.output.uniquePositions ??
        createTransientView(graph, `${id}-unique-positions`, 'float32x2', this.vertexCount);
      const uniqueOffsets =
        props.output.uniqueOffsets ??
        createTransientView(graph, `${id}-unique-offsets`, 'uint32', featureCount + 1);
      nodes.push(
        ...this.getUniquePointNodes(
          graph,
          geometryBindings,
          geometryWGSL,
          uniquePositions,
          uniqueOffsets
        )
      );
      if (needsPointSimplicity && props.output.isSimple)
        addColumn(
          'is-simple',
          props.output.isSimple,
          `${vertexRange}\n  ${write('select(0u, 1u, uniqueOffsets[uniqueOffsetsOffset + index + 1u] - uniqueOffsets[uniqueOffsetsOffset + index] == end - start)')}`,
          {bindings: [{name: 'uniqueOffsets', view: uniqueOffsets, type: 'u32', access: 'read'}]}
        );
    }
    return nodes;
  }

  private getSimplicityNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>,
    geometry: GPUSegmentGeometry,
    simple: GraphDataView<'uint32'>
  ): GPUCommandNode<Parameters>[] {
    const {id, props, featureCount} = this;
    const capacity = props.intersectionCapacity as number;
    const nodes: GPUCommandNode<Parameters>[] = [];
    nodes.push(
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-simple-clear`,
        operation: OPERATION,
        variant: 'simple-clear',
        bindings: [{name: 'output', view: simple, type: 'u32', access: 'read_write'}],
        invocationCount: featureCount,
        body: 'output[outputOffset + index] = 1u;'
      })
    );
    if (this.vertexCount === 0) {
      for (const [name, view] of Object.entries(props.output.status ?? {}))
        if (view)
          nodes.push(
            createWGSLKernelNode(graph, {
              id: `${id}-${name}-empty`,
              operation: OPERATION,
              invocationCount: 1,
              bindings: [{name: 'output', view, type: 'u32', access: 'read_write'}],
              body: 'output[outputOffset]=0u;'
            })
          );
      return nodes;
    }
    const overflow =
      props.output.status?.overflow ?? createTransientView(graph, `${id}-overflow`, 'uint32', 1);
    const pairLeft = createTransientView(graph, `${id}-pair-left`, 'uint32', capacity);
    const pairRight = createTransientView(graph, `${id}-pair-right`, 'uint32', capacity);
    const pairCount = createTransientView(graph, `${id}-pair-count`, 'uint32', 1);
    const leftFeatures = createTransientView(graph, `${id}-left-features`, 'uint32', capacity);
    const leftRings = createTransientView(graph, `${id}-left-rings`, 'uint32', capacity);
    const rightRings = createTransientView(graph, `${id}-right-rings`, 'uint32', capacity);
    nodes.push(
      ...createSegmentPairNodes(graph, {
        id: `${id}-intersection`,
        left: geometry,
        sameFeatureOnly: true,
        leafCapacity: props.leafCapacity,
        output: {
          pairs: {
            leftRows: pairLeft,
            rightRows: pairRight,
            status: {
              count: pairCount,
              overflow,
              requiredCount: props.output.status?.intersectionCount
            }
          },
          leftFeatures,
          leftRings,
          rightRings
        }
      })
    );
    nodes.push(
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-simple-fold`,
        operation: OPERATION,
        variant: 'simple-fold',
        bindings:
          geometry.kind === 'lines' && geometry.featureOffsets
            ? [
                ...getPredicateGeometryBindings('g', geometry),
                {name: 'pairCount', view: pairCount, type: 'u32', access: 'read'},
                {name: 'pairLeft', view: pairLeft, type: 'u32', access: 'read'},
                {name: 'pairRight', view: pairRight, type: 'u32', access: 'read'},
                {name: 'simple', view: simple, type: 'atomic<u32>', access: 'read_write'}
              ]
            : [
                {name: 'pairCount', view: pairCount, type: 'u32', access: 'read'},
                {name: 'leftFeatures', view: leftFeatures, type: 'u32', access: 'read'},
                {name: 'leftRings', view: leftRings, type: 'u32', access: 'read'},
                {name: 'rightRings', view: rightRings, type: 'u32', access: 'read'},
                {name: 'simple', view: simple, type: 'atomic<u32>', access: 'read_write'}
              ],
        invocationCount: capacity,
        declarations:
          geometry.kind === 'lines' && geometry.featureOffsets
            ? `${COMMON_WGSL}\n${SEGMENT_PREDICATES_WGSL}\n${getPredicateGeometryWGSL('g', geometry)}
fn isOpenPartEndpoint(line: u32, point: vec2f) -> bool {
  let start = gLineOffsets[gLineOffsetsOffset + line];
  let end = gLineOffsets[gLineOffsetsOffset + line + 1u];
  if (end - start < 2u) { return false; }
  let first = gVertex(start);
  let last = gVertex(end - 1u);
  return !samePoint(first, last) && (samePoint(point, first) || samePoint(point, last));
}`
            : `const SAME_RING_ONLY: bool = ${geometry.kind === 'polygons'};`,
        // Polygons only count a ring meeting itself; lines count every same-feature pair.
        body:
          geometry.kind === 'lines' && geometry.featureOffsets
            ? `if (index >= pairCount[pairCountOffset]) { return; }
  let left = pairLeft[pairLeftOffset + index];
  let right = pairRight[pairRightOffset + index];
  let leftLine = gLastLine(${geometry.lineOffsets.length - 1}u, left);
  let rightLine = gLastLine(${geometry.lineOffsets.length - 1}u, right);
  if (leftLine != rightLine) {
    let hit = classifySegments(gVertex(left), gVertex(left + 1u), gVertex(right), gVertex(right + 1u), false);
    if ((hit.kind == KIND_TOUCH || hit.kind == KIND_COLLINEAR_TOUCH) &&
        isOpenPartEndpoint(leftLine, hit.point) && isOpenPartEndpoint(rightLine, hit.point)) { return; }
  }
  atomicAnd(&simple[simpleOffset + gFeatureOfVertex(left)], 0u);`
            : `if (index >= pairCount[pairCountOffset]) { return; }
  if (SAME_RING_ONLY && leftRings[leftRingsOffset + index] != rightRings[rightRingsOffset + index]) { return; }
  atomicAnd(&simple[simpleOffset + leftFeatures[leftFeaturesOffset + index]], 0u);`
      })
    );
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-simple-complete`,
        operation: OPERATION,
        variant: 'simple-complete',
        bindings: [
          {name: 'overflow', view: overflow, type: 'u32', access: 'read'},
          {name: 'simple', view: simple, type: 'u32', access: 'read_write'}
        ],
        invocationCount: featureCount,
        body: 'if (overflow[overflowOffset] != 0u) { simple[simpleOffset + index] = 0u; }'
      })
    );
    return nodes;
  }

  private getPairNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): GPUCommandNode<Parameters>[] {
    const {id, props, featureCount} = this;
    const geometry = props.geometry;
    const other = props.other as GPUSpatialJoinGeometry;
    const nodes: GPUCommandNode<Parameters>[] = [];
    const layout = createTransientView(graph, `${id}-pair-layout`, 'uint32', featureCount * 3);
    const accessWGSL = `${getPredicateGeometryWGSL('a', geometry, false)}\n${getPredicateGeometryWGSL('b', other, false)}`;
    let structureBody: string;
    if (geometry.kind === 'polygons') {
      structureBody = `let firstA = aFeatureOffsets[aFeatureOffsetsOffset + index];
  let lastA = aFeatureOffsets[aFeatureOffsetsOffset + index + 1u];
  let firstB = bFeatureOffsets[bFeatureOffsetsOffset + index];
  let lastB = bFeatureOffsets[bFeatureOffsetsOffset + index + 1u];
  var matches = (lastA - firstA) == (lastB - firstB);
  for (var k = 0u; matches && k < lastA - firstA; k++) {
    let ringsStartA = aPolygonOffsets[aPolygonOffsetsOffset + firstA + k];
    let ringsEndA = aPolygonOffsets[aPolygonOffsetsOffset + firstA + k + 1u];
    let ringsStartB = bPolygonOffsets[bPolygonOffsetsOffset + firstB + k];
    let ringsEndB = bPolygonOffsets[bPolygonOffsetsOffset + firstB + k + 1u];
    if (ringsEndA - ringsStartA != ringsEndB - ringsStartB) { matches = false; break; }
    for (var r = 0u; r < ringsEndA - ringsStartA; r++) {
      let countA = aRingOffsets[aRingOffsetsOffset + ringsStartA + r + 1u] - aRingOffsets[aRingOffsetsOffset + ringsStartA + r];
      let countB = bRingOffsets[bRingOffsetsOffset + ringsStartB + r + 1u] - bRingOffsets[bRingOffsetsOffset + ringsStartB + r];
      if (countA != countB) { matches = false; break; }
    }
  }`;
    } else if (
      geometry.kind === 'lines' &&
      other.kind === 'lines' &&
      (geometry.featureOffsets || other.featureOffsets)
    ) {
      const first = (prefix: string, multipart: boolean) =>
        multipart ? `${prefix}FeatureOffsets[${prefix}FeatureOffsetsOffset + index]` : 'index';
      const last = (prefix: string, multipart: boolean) =>
        multipart
          ? `${prefix}FeatureOffsets[${prefix}FeatureOffsetsOffset + index + 1u]`
          : 'index + 1u';
      structureBody = `let firstA = ${first('a', Boolean(geometry.featureOffsets))};
  let firstB = ${first('b', Boolean(other.featureOffsets))};
  let lastA = ${last('a', Boolean(geometry.featureOffsets))};
  let lastB = ${last('b', Boolean(other.featureOffsets))};
  var matches = ${Boolean(geometry.featureOffsets) === Boolean(other.featureOffsets)} && lastA - firstA == lastB - firstB;
  for (var part = 0u; matches && part < lastA - firstA; part++) {
    let countA = aLineOffsets[aLineOffsetsOffset + firstA + part + 1u] - aLineOffsets[aLineOffsetsOffset + firstA + part];
    let countB = bLineOffsets[bLineOffsetsOffset + firstB + part + 1u] - bLineOffsets[bLineOffsetsOffset + firstB + part];
    if (countA != countB) { matches = false; }
  }`;
    } else {
      structureBody = `let matches = ${Boolean(geometry.featureOffsets) === Boolean(other.featureOffsets)} && (aVertexStart(index + 1u) - aVertexStart(index)) == (bVertexStart(index + 1u) - bVertexStart(index));`;
    }
    nodes.push(
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-pair-structure`,
        operation: OPERATION,
        variant: 'pair-structure',
        bindings: [
          ...getPredicateGeometryBindings('a', geometry, false),
          ...getPredicateGeometryBindings('b', other, false),
          {name: 'pairLayout', view: layout, type: 'u32', access: 'read_write'}
        ],
        invocationCount: featureCount,
        declarations: `${accessWGSL}\nconst STRUCTURE_MISMATCH: u32 = ${STRUCTURE_MISMATCH}u;`,
        body: `${structureBody}
  let startA = aVertexStart(index);
  let startB = bVertexStart(index);
  pairLayout[pairLayoutOffset + index * 3u] = startA;
  pairLayout[pairLayoutOffset + index * 3u + 1u] = startB;
  pairLayout[pairLayoutOffset + index * 3u + 2u] = select(STRUCTURE_MISMATCH, aVertexStart(index + 1u) - startA, matches);`
      })
    );
    const {parameters} = props;
    const {equalsExact, equalsIdentical} = props.output;
    const bindings: WGSLKernelBinding[] = [
      ...(geometry.positions.length
        ? [{name: 'aPositions', view: geometry.positions, type: 'f32', access: 'read'} as const]
        : []),
      ...(other.positions.length
        ? [{name: 'bPositions', view: other.positions, type: 'f32', access: 'read'} as const]
        : []),
      {name: 'pairLayout', view: layout, type: 'u32', access: 'read'}
    ];
    if (equalsExact && parameters) {
      bindings.push(
        {name: 'parameters', view: parameters, type: 'f32', access: 'read'},
        {name: 'exactOutput', view: equalsExact, type: 'u32', access: 'read_write'}
      );
    }
    if (equalsIdentical) {
      bindings.push({
        name: 'identicalOutput',
        view: equalsIdentical,
        type: 'u32',
        access: 'read_write'
      });
    }
    nodes.push(
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-pair-compare`,
        operation: OPERATION,
        variant: 'pair-compare',
        bindings,
        invocationCount: featureCount,
        declarations: `${COMMON_WGSL}
const STRUCTURE_MISMATCH: u32 = ${STRUCTURE_MISMATCH}u;
const WRITE_EXACT: bool = ${Boolean(equalsExact)};
const WRITE_IDENTICAL: bool = ${Boolean(equalsIdentical)};
fn readA(vertex: u32) -> vec2f { return ${geometry.positions.length ? 'vec2f(aPositions[aPositionsOffset + vertex * 2u], aPositions[aPositionsOffset + vertex * 2u + 1u])' : 'vec2f(0.0)'}; }
fn readB(vertex: u32) -> vec2f { return ${other.positions.length ? 'vec2f(bPositions[bPositionsOffset + vertex * 2u], bPositions[bPositionsOffset + vertex * 2u + 1u])' : 'vec2f(0.0)'}; }`,
        body: `let count = pairLayout[pairLayoutOffset + index * 3u + 2u];
  var exactMatch = count != STRUCTURE_MISMATCH;
  var identicalMatch = exactMatch;
  if (exactMatch) {
    let startA = pairLayout[pairLayoutOffset + index * 3u];
    let startB = pairLayout[pairLayoutOffset + index * 3u + 1u];
    ${equalsExact ? 'let tolerance = parameters[parametersOffset];' : ''}
    for (var k = 0u; k < count; k++) {
      let a = readA(startA + k);
      let b = readB(startB + k);
      ${equalsExact ? 'if (exactMatch && !withinTolerance(a, b, tolerance)) { exactMatch = false; }' : ''}
      ${equalsIdentical ? 'if (identicalMatch && !identicalPosition(a, b)) { identicalMatch = false; }' : ''}
      if ((!WRITE_EXACT || !exactMatch) && (!WRITE_IDENTICAL || !identicalMatch)) { break; }
    }
  }
  ${equalsExact ? 'exactOutput[exactOutputOffset + index] = select(0u, 1u, exactMatch);' : ''}
  ${equalsIdentical ? 'identicalOutput[identicalOutputOffset + index] = select(0u, 1u, identicalMatch);' : ''}`
      })
    );
    return nodes;
  }

  private getUniquePointNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>,
    geometryBindings: WGSLKernelBinding[],
    geometryWGSL: string,
    uniquePositions: GraphDataView<'float32x2'>,
    uniqueOffsets: GraphDataView<'uint32'>
  ): GPUCommandNode<Parameters>[] {
    const {id, featureCount, vertexCount} = this;
    const nodes: GPUCommandNode<Parameters>[] = [];
    if (vertexCount === 0)
      return [
        createWGSLKernelNode(graph, {
          id: `${id}-unique-empty-offsets`,
          operation: OPERATION,
          invocationCount: featureCount + 1,
          bindings: [{name: 'output', view: uniqueOffsets, type: 'u32', access: 'read_write'}],
          body: 'output[outputOffset+index]=0u;'
        })
      ];
    const rows = (name: string) =>
      createTransientView(graph, `${id}-${name}`, 'uint32', vertexCount);
    const keysY = rows('keys-y');
    const identity = rows('identity');
    const sortedY = rows('sorted-y');
    const orderByY = rows('order-y');
    const keysX = rows('keys-x');
    const sortedX = rows('sorted-x');
    const orderByX = rows('order-x');
    const keysFeature = rows('keys-feature');
    const sortedFeature = rows('sorted-feature');
    const order = rows('order');
    const flags = rows('first-flags');
    const starts = rows('first-starts');
    const addKernel = (
      name: string,
      bindings: WGSLKernelBinding[],
      body: string,
      invocationCount: number = vertexCount
    ) => {
      nodes.push(
        createWGSLKernelNode<Parameters>(graph, {
          id: `${id}-unique-${name}`,
          operation: OPERATION,
          variant: `unique-${name}`,
          bindings: [...geometryBindings, ...bindings],
          invocationCount,
          declarations: `${geometryWGSL}\n${ORDER_KEY_WGSL}`,
          body
        })
      );
    };
    const read = (name: string, view: GraphDataView<'uint32'>) =>
      ({name, view, type: 'u32', access: 'read'}) as const;
    const readWrite = (name: string, view: GraphDataView<'uint32'>) =>
      ({name, view, type: 'u32', access: 'read_write'}) as const;
    const sort = (
      name: string,
      keys: GraphDataView<'uint32'>,
      values: GraphDataView<'uint32'>,
      outputKeys: GraphDataView<'uint32'>,
      outputValues: GraphDataView<'uint32'>,
      keyBits: number = 32
    ) =>
      nodes.push(
        ...new GPUSort({
          id: `${id}-unique-sort-${name}`,
          keys,
          values,
          outputKeys,
          outputValues,
          keyBits
        }).getCommandNodes(graph)
      );

    addKernel(
      'keys-y',
      [readWrite('keysOut', keysY), readWrite('idsOut', identity)],
      `keysOut[keysOutOffset + index] = getOrderKey(gVertex(index).y);
  idsOut[idsOutOffset + index] = index;`
    );
    sort('y', keysY, identity, sortedY, orderByY);
    addKernel(
      'keys-x',
      [read('orderIn', orderByY), readWrite('keysOut', keysX)],
      'keysOut[keysOutOffset + index] = getOrderKey(gVertex(orderIn[orderInOffset + index]).x);'
    );
    sort('x', keysX, orderByY, sortedX, orderByX);
    addKernel(
      'keys-feature',
      [read('orderIn', orderByX), readWrite('keysOut', keysFeature)],
      'keysOut[keysOutOffset + index] = min(gFeatureOfVertex(orderIn[orderInOffset + index]), g_FEATURE_COUNT);'
    );
    // Feature keys are at most featureCount, so the last (most significant) radix sort only needs
    // ceil(log2(featureCount + 1)) bits instead of 32: 2 to 3 passes instead of 8 for typical sizes.
    const featureKeyBits = Math.max(1, Math.ceil(Math.log2(featureCount + 1)));
    sort('feature', keysFeature, orderByX, sortedFeature, order, featureKeyBits);
    addKernel(
      'mark',
      [read('sortedFeature', sortedFeature), read('order', order), readWrite('flags', flags)],
      `let vertex = order[orderOffset + index];
  var first = index == 0u;
  if (!first) {
    let previous = order[orderOffset + index - 1u];
    first = sortedFeature[sortedFeatureOffset + index - 1u] != sortedFeature[sortedFeatureOffset + index]
      || !samePoint(gVertex(vertex), gVertex(previous));
  }
  flags[flagsOffset + vertex] = select(0u, 1u, first);`
    );
    nodes.push(
      ...new GPUScan({
        id: `${id}-unique-scan`,
        input: flags,
        output: starts,
        mode: 'exclusive'
      }).getCommandNodes(graph)
    );
    addKernel(
      'emit',
      [
        read('flags', flags),
        read('starts', starts),
        {name: 'uniquePositions', view: uniquePositions, type: 'f32', access: 'read_write'}
      ],
      `if (flags[flagsOffset + index] == 1u) {
    let point = gVertex(index);
    let slot = starts[startsOffset + index];
    uniquePositions[uniquePositionsOffset + slot * 2u] = point.x;
    uniquePositions[uniquePositionsOffset + slot * 2u + 1u] = point.y;
  }`
    );
    addKernel(
      'offsets',
      [read('flags', flags), read('starts', starts), readWrite('uniqueOffsets', uniqueOffsets)],
      `let vertex = gVertexStart(index);
  var prefix = 0u;
  if (vertex >= g_VERTEX_COUNT) {
    prefix = starts[startsOffset + g_VERTEX_COUNT - 1u] + flags[flagsOffset + g_VERTEX_COUNT - 1u];
  } else {
    prefix = starts[startsOffset + vertex];
  }
  uniqueOffsets[uniqueOffsetsOffset + index] = prefix;`,
      featureCount + 1
    );
    return nodes;
  }
}

/** WGSL helpers shared by the column and comparison kernels. */
const COMMON_WGSL = /* wgsl */ `
fn isNaNBits(value: f32) -> bool { return (bitcast<u32>(value) & 0x7fffffffu) > 0x7f800000u; }
fn canonicalBits(value: f32) -> u32 {
  let bits = bitcast<u32>(value);
  return select(bits, 0u, (bits & 0x7fffffffu) == 0u);
}
fn samePoint(first: vec2f, second: vec2f) -> bool {
  return canonicalBits(first.x) == canonicalBits(second.x) && canonicalBits(first.y) == canonicalBits(second.y);
}
fn identicalValue(first: f32, second: f32) -> bool {
  return canonicalBits(first) == canonicalBits(second) || (isNaNBits(first) && isNaNBits(second));
}
fn identicalPosition(first: vec2f, second: vec2f) -> bool {
  return identicalValue(first.x, second.x) && identicalValue(first.y, second.y);
}
${GEOMETRY_EQUALITY_DISTANCE_WGSL}
fn withinTolerance(first:vec2f,second:vec2f,tolerance:f32)->bool {
 return geometryWithinTolerance(first,second,tolerance);
}
`;

/** Closed linestring: at least two vertices and the last equals the first. Uses `start`, `end`. */
const CLOSED_EXPRESSION =
  'select(0u, 1u, end >= start + 2u && samePoint(gVertex(start), gVertex(end - 1u)))';

/** Orderable uint32 key of an f32, with `-0` and `0` equal. */
const ORDER_KEY_WGSL = /* wgsl */ `
fn getOrderKey(value: f32) -> u32 {
  var bits = bitcast<u32>(value);
  if ((bits & 0x7fffffffu) == 0u) { bits = 0u; }
  return select(bits | 0x80000000u, ~bits, (bits & 0x80000000u) != 0u);
}
`;

/**
 * GEOS 3.13 `Orientation::isCCW` (JTS 1.19 algorithm: first highest point reached by a rising
 * segment, so flat tops are decided by their direction), on a vertex list judged as stored.
 */
const CCW_WGSL = /* wgsl */ `
fn getLineIsCcw(start: u32, size: u32) -> u32 {
  if (size < 4u) { return 0u; }
  let pointCount = size - 1u;
  var upHigh = gVertex(start);
  var upLow = upHigh;
  var previousY = upHigh.y;
  var upHighIndex = 0u;
  for (var i = 1u; i <= pointCount; i++) {
    let point = gVertex(start + i);
    if (point.y > previousY && point.y >= upHigh.y) {
      upHigh = point;
      upHighIndex = i;
      upLow = gVertex(start + i - 1u);
    }
    previousY = point.y;
  }
  if (upHighIndex == 0u) { return 0u; }
  var downLowIndex = upHighIndex;
  for (var step = 0u; step < size; step++) {
    downLowIndex = (downLowIndex + 1u) % pointCount;
    if (!(downLowIndex != upHighIndex && gVertex(start + downLowIndex).y == upHigh.y)) { break; }
  }
  let downLow = gVertex(start + downLowIndex);
  let downHigh = gVertex(start + select(pointCount - 1u, downLowIndex - 1u, downLowIndex > 0u));
  if (samePoint(upHigh, downHigh)) {
    if (samePoint(upLow, upHigh) || samePoint(downLow, upHigh) || samePoint(upLow, downLow)) { return 0u; }
    return select(0u, 1u, orientSign(upLow, upHigh, downLow) == 1);
  }
  return select(0u, 1u, downHigh.x < upHigh.x);
}
`;
