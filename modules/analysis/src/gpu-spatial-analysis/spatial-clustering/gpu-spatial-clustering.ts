// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  GPUCompaction,
  GPUFlagOffsets,
  GPUGroupAggregation,
  type GPUCommandGraph,
  type GPUCommandNode,
  type GraphDataView
} from '@luma.gl/graph/gpu-core';
import type {GPUCompactOutput} from '../../analysis-core/kernels/gpu-contributor-types';
import type {GPUCommandNodeProducer} from '@luma.gl/graph/gpu-core';
import {createFillNode, createPublishNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  getGPUGridIndexMaximumCellCount,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateCompactOutput,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateGPUStorageBindingByteLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {validateSpatialOutputViews} from './spatial-output-validation';
import {snapshotConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {getKeyGroupNodes, getKeyPairSortNodes} from '../spatial-weights/key-pair-grouping';
import {
  createSpatialClusteringBorderNode,
  createSpatialClusteringBoxCountsNode,
  createSpatialClusteringBoxKeysNode,
  createSpatialClusteringCellGatherNode,
  createSpatialClusteringGridPositionsNode,
  createSpatialClusteringCentroidsNode,
  createSpatialClusteringCoreNode,
  createSpatialClusteringLabelsNode,
  createSpatialClusteringParentsInitNode,
  createSpatialClusteringResolveNode,
  createSpatialClusteringRootFlagsNode,
  createSpatialClusteringUnionNode
} from './spatial-clustering-kernels';
import {getSortedSegmentSumNodes} from '../../analysis-core/kernels/sorted-segment-sums';
import {createPointNeighborGridIndexNodes} from '../../analysis-core/kernels/point-neighbor-grid-index';
import {
  getGPUDBSCANParameterValues,
  type GPUDBSCANSettings,
  GPU_DBSCAN_PARAMETER_LENGTH
} from './spatial-clustering-parameters';
import {
  resolveGPUTemporalContext,
  type GPUTemporalContext
} from '../../analysis-core/contracts/temporal-context';
import {
  getGPUSphereRadius,
  GPU_PLANAR_OR_GREAT_CIRCLE_SPATIAL_CONTEXT_SUPPORT,
  resolveGPUSpatialContext,
  type GPUSpatialContext,
  type GPUSpatialContextSupport
} from '../../analysis-core/contracts/spatial-context';

/** Planar (native) or longitude/latitude with the great-circle metric. */
const CLUSTERING_SPATIAL_CONTEXT_SUPPORT: GPUSpatialContextSupport = Object.freeze({
  ...GPU_PLANAR_OR_GREAT_CIRCLE_SPATIAL_CONTEXT_SUPPORT,
  measure: 'distance'
});

const OPERATION = 'GPUDBSCAN';

/** ST-DBSCAN reads relative float32 times, such as the output of `GPUTimeWordsRelative`. */
const CLUSTERING_TEMPORAL_CONTEXT_SUPPORT = Object.freeze({
  encodings: Object.freeze(['float32-relative'] as const)
});

/**
 * Largest cluster capacity (`output.clusters.ids` rows) of {@link GPUDBSCAN} with
 * `output.clusterCentroids` and the default `sumOrder: 'sorted'`: the sorted centroid sums run one
 * 256-thread workgroup per cluster, and `capacity * 256` invocations must fit one uint32 dispatch,
 * so `2^24 - 1`.
 */
export const GPU_DBSCAN_MAXIMUM_SORTED_CLUSTER_COUNT = 2 ** 24 - 1;

/** Caller-owned outputs of {@link GPUDBSCAN}. */
export type GPUDBSCANOutput = {
  /** Labels, one row per point: compact cluster ID `0..k-1`, or `0xffffffff` (noise). */
  labels: GraphDataView<'uint32'>;
  /**
   * Optional root rows, one per point: the smallest core row of the point's cluster
   * (the row of its representative core point), or `0xffffffff` for noise. Border points report
   * the root of the cluster they were assigned to.
   */
  rootRows?: GraphDataView<'uint32'>;
  /** Optional core flags, one per point: `1` for core points, else `0`. */
  coreFlags?: GraphDataView<'uint32'>;
  /** Optional one-row scalar receiving the unclamped number of clusters `k`. */
  clusterCount?: GraphDataView<'uint32'>;
  /**
   * Optional bounded per-cluster output. `ids[labelId]` is the `sourceIds` entry (or row index) of
   * the cluster's root point, `count` is `min(k, ids.length)` and `overflow` is `1` when
   * `k > ids.length`. `ids.length` is the cluster capacity and must be at least one (at most
   * {@link GPU_DBSCAN_MAXIMUM_SORTED_CLUSTER_COUNT} with sorted centroid sums). Labels at or
   * above the capacity are still written to `labels` but excluded from sizes and centroids.
   * For indirect rendering, bind the draw record's `instanceCount` view to `status.count`.
   */
  clusters?: GPUCompactOutput;
  /** Optional per-cluster member count (core and border points); requires `clusters`. Length equals `clusters.ids.length`. */
  clusterSizes?: GraphDataView<'uint32'>;
  /**
   * Optional per-cluster mean member position, `(0, 0)` for rows at or beyond the cluster count;
   * requires `clusters`. Both sum orders are bitwise reproducible across repeated encodings on
   * one device with the same inputs and reduction plan. Labels are canonical, and each order
   * has a fixed accumulation order. The two orders can round differently.
   */
  clusterCentroids?: GraphDataView<'float32x2'>;
};

/**
 * Properties for {@link GPUDBSCAN}.
 *
 * Per-frame (no recompile): the contents of `positions`, `parameters` (bounds, epsilon, minimum
 * points) and `sourceIds`. Compile-time (needs a new graph): `positions.length`, `gridSize`,
 * `output.clusters.ids.length` (the cluster capacity), and which optional views are present.
 *
 * `gridSize` is only a maximum cell lattice. Every encoding derives the active lattice on the GPU
 * from the per-frame bounds and epsilon so each cell is at least epsilon wide. Results never
 * depend on `gridSize`, only the speed does: an epsilon that is small relative to
 * `bounds / gridSize` stays exact but puts more points in each cell, and a large epsilon simply
 * uses fewer cells.
 */
export type GPUDBSCANProps = {
  /** Prefix for generated node and transient IDs. Defaults to `'spatial-clustering'`. */
  id?: string;
  /**
   * Coordinate space and metric of `positions`. Omitted means native planar coordinates and a
   * Euclidean `epsilon` in position units. `{coordinateSpace: 'longitude-latitude', metric:
   * 'great-circle'}` clusters `[longitude, latitude]` degrees with `epsilon` a great-circle distance
   * in meters (kilometers with `units: 'kilometers'`) on a sphere of `sphereRadius` (mean Earth
   * radius by default); `bounds` are then `[minLon, minLat, maxLon, maxLat]` degrees and must lie
   * within `[-180, 180] x [-90, 90]` (otherwise every point is noise). The cell search is exact
   * and wraps at the antimeridian: points on the two sides of +-180 are neighbors when their
   * great-circle distance is within `epsilon`, so a cluster straddling +-180 is one cluster, as in
   * `GPUOPTICS`. `clusterCentroids` stay arithmetic means of the longitudes and latitudes, so the
   * centroid longitude of a straddling cluster is not on the cluster: rotate around a central meridian and wrap into [-180, 180], rotate bounds consistently,
   * then invert that rotation on the centroid. For [179.9, -179.9], rotate by 180 degrees
   * to approximately [-0.1, 0.1]; unwrapping to [179.9, 180.1] violates the bounds contract. `denseBoxShortcut`
   * is planar only. Other contexts and metrics throw.
   *
   * Precision (planar): positions are float32. Near a coordinate of magnitude `M` the spacing between
   * representable values is about `M * 1.2e-7` (UTM northings of about 5e6 have 0.5 m spacing), so
   * an `epsilon` below a few spacings is unreliable. Subtract a local origin from the coordinates
   * before upload (and from `bounds`) to keep the representable spacing far below `epsilon`.
   * See "Precision of longitude/latitude positions" for the 10·Q ≈ 17 m distance warning threshold.
   */
  spatialContext?: GPUSpatialContext;
  /** Packed points, one row per point. Compile-time length; per-frame contents. */
  positions: GraphDataView<'float32x2'>;
  /**
   * Optional relative times, one `float32` per point, which turn the clustering into ST-DBSCAN:
   * two points are neighbors only when they are within `epsilon` in space and within
   * `parameters.timeEpsilon` in time (`|t_a - t_b| <= timeEpsilon`, the same closed test as the
   * spatial one). Core points, clusters, borders and noise follow from that neighbor relation
   * exactly as without times. Typically the output of `GPUTimeWordsRelative`. A point with a
   * non-finite time is excluded and labeled noise. Requires `temporalContext`, `timeEpsilon` in
   * the packed parameters, and is incompatible with `denseBoxShortcut`, because a dense box
   * proves spatial closeness only. When absent, nothing changes. Compile-time presence;
   * per-frame contents.
   */
  times?: GraphDataView<'float32'>;
  /**
   * Describes `times`: required with `times`, rejected without it. Only `'float32-relative'`
   * times are read; any unit, epoch (a bigint origin), time zone and axis. `unit` is the unit of
   * `timeEpsilon`. Nothing is converted.
   */
  temporalContext?: GPUTemporalContext;
  /**
   * Per-frame parameters: packed float32 view of at least
   * {@link GPU_DBSCAN_PARAMETER_LENGTH} elements written with
   * `getGPUDBSCANParameterValues`. Invalid parameters (non-finite or non-positive
   * epsilon, non-finite or inverted bounds) exclude every point.
   */
  parameters: GraphDataView<'float32'>;
  /**
   * Maximum `[columns, rows]` of the neighbor-search cell lattice. Compile-time. Sizes the cell
   * buffers; `columns * rows` is at most {@link getGPUGridIndexMaximumCellCount} (2^25 - 1 on a
   * default device).
   */
  gridSize: readonly [number, number];
  /** Optional stable IDs, one per point, emitted in `clusters.ids`. Row indices otherwise. */
  sourceIds?: GraphDataView<'uint32'>;
  /** Caller-owned outputs. */
  output: GPUDBSCANOutput;
  /**
   * Accumulation order of the centroid sums. Compile-time; defaults to `'sorted'`.
   *
   * - `'sorted'`: stable sort of members by cluster slot, then a fixed-order segmented tree sum;
   *   shares one sort and segment offsets between two gathers and two reductions.
   * - `'atomic'`: legacy name for the published `GPUGroupAggregation` route. Each axis uses a
   *   fixed-order sum that sorts and reduces 256-row tiles into scratch partials, then combines
   *   the partials. Each group partition adds two passes per axis and rereads the member rows.
   *   The device's binding and buffer limits bound each axis's partial buffer.
   *
   * Only affects `clusterCentroids`: `clusterSizes` are exact integer counts either way.
   * The reproducibility guarantee applies to repeated encodings on the same device and driver.
   */
  sumOrder?: 'atomic' | 'sorted';
  /**
   * FDBSCAN's dense-box shortcut. Compile-time; default `false`. Points are binned into a virtual
   * grid of boxes with side `0.7 * epsilon`, so every pair of points in one box is within epsilon.
   * A box holding at least `minimumSamples` points makes all of its points core without scanning
   * their neighbors. The result is identical to the plain algorithm (the shortcut only decides core
   * flags the scan would also reach), and the extra cost is two radix sorts of the points by box.
   * It pays off when epsilon is large relative to the point spacing so most points are core and
   * neighborhoods are crowded; sparse data gains nothing. Points whose box index exceeds 2^16
   * (extent over `0.7 * epsilon * 65536`) simply skip the shortcut.
   */
  denseBoxShortcut?: boolean;
};

/**
 * GPU DBSCAN density clustering of two-dimensional planar points.
 *
 * Canonical labeling, which the GPU result matches exactly:
 * - The neighborhood of a point is every valid point with `dx * dx + dy * dy <= epsilon * epsilon`
 *   (f32), the point itself included. Valid points are finite and inside the inclusive bounds;
 *   all others are noise and are never anyone's neighbor.
 * - A point is core when its neighborhood holds at least `minimumSamples` points, counting
 *   the point itself toward the threshold.
 * - Clusters are the connected components of core points under the neighbor relation, and the
 *   root of a cluster is its smallest core row.
 * - A border point (valid, not core, with a core neighbor) joins the adjacent cluster with the
 *   smallest root. Every other point is noise.
 * - Compact cluster IDs rank the roots in ascending row order, so labels are deterministic and
 *   independent of GPU scheduling.
 *
 * Composition: grid-domain and grid-point kernels feeding `GPUGridIndex` (its domain is a buffer, so
 * bounds and epsilon never recompile; order within a cell is unspecified and nothing depends on
 * it), a gather that copies positions (and, after the core pass, core flags) into grid-cell order
 * so every neighbor scan reads the points of a cell from consecutive words, a core-point kernel, a lock-free CAS union-find kernel that hooks the
 * larger root under the smaller, resolve and border kernels, `GPUFlagOffsets` for compact IDs,
 * and optional `GPUCompaction`, `GPUGroupAggregation` and publish nodes for cluster outputs.
 *
 * Positions are float32, planar by default or longitude/latitude with a great-circle `epsilon` (see
 * `spatialContext` for the quantization limit, local-origin advice and the antimeridian rule).
 *
 * Planar epsilon must encode in the inclusive interval [2^-63, 2^63]; raw parameter buffers
 * outside that interval invalidate the lattice and label every row noise. The geographic route
 * instead requires bounds inside [-180, 180] by [-90, 90] degrees and halfAngle =
 * 0.5 * epsilon / sphereRadius < 1.5707963 radians, with finite lattice steps.
 *
 * ST-DBSCAN: with `times` the neighbor relation gains the temporal test `|t_a - t_b| <= timeEpsilon`
 * (see {@link GPUDBSCANProps.times}); the same grid, core, union, border and label
 * kernels run with that extra predicate, and times are gathered into cell order beside the
 * positions. The spatial grid does not prune by time, so the cost is that of the spatial neighbor
 * scan.
 *
 * Non-goals: OPTICS or HDBSCAN (see `GPUOPTICS` for ST-OPTICS), ellipsoidal distances, 3D points, chunked positions, incremental
 * clustering across frames, and cluster shapes or hulls (compose `GPUGroupGeometry` and
 * `GPUGroupConvexHull` over the cluster labels).
 */
export class GPUDBSCAN implements GPUCommandNodeProducer {
  /** Prefix for every node and transient ID. */
  readonly id: string;
  /** Validated properties. */
  readonly props: GPUDBSCANProps;
  /** Resolved spatial context (native planar when none was given). */
  readonly spatialContext: GPUSpatialContext;
  /** Resolved context of `times` (ST-DBSCAN), else undefined. */
  readonly temporalContext?: GPUTemporalContext;
  /** Sphere radius in the epsilon unit for a great-circle context, else undefined (planar). */
  readonly geographicRadius?: number;

  constructor(props: GPUDBSCANProps) {
    props = snapshotConstructionFields(props, [
      'id',
      'spatialContext',
      'positions',
      'times',
      'temporalContext',
      'parameters',
      'gridSize',
      'sourceIds',
      'output',
      'sumOrder',
      'denseBoxShortcut'
    ]);
    validateRequirement(
      props.id ?? 'spatial-clustering',
      !('drawInstanceCount' in props.output),
      'output.drawInstanceCount was removed; bind the draw instance-count view as output.clusters.status.count'
    );
    const output = snapshotConstructionFields(props.output, [
      'labels',
      'rootRows',
      'coreFlags',
      'clusterCount',
      'clusters',
      'clusterSizes',
      'clusterCentroids'
    ]);
    const clusters =
      output.clusters && snapshotConstructionFields(output.clusters, ['ids', 'status']);
    props = Object.freeze({
      ...props,
      gridSize: Object.freeze([...props.gridSize]) as readonly [number, number],
      output: Object.freeze({
        ...output,
        ...(clusters
          ? {
              clusters: Object.freeze({
                ...clusters,
                status: snapshotConstructionFields(clusters.status, [
                  'count',
                  'requiredCount',
                  'overflow',
                  'candidateOverflow'
                ])
              })
            }
          : {})
      })
    });
    this.id = props.id ?? 'spatial-clustering';
    this.props = props;
    const id = this.id;
    this.spatialContext = resolveGPUSpatialContext(
      id,
      props.spatialContext,
      CLUSTERING_SPATIAL_CONTEXT_SUPPORT
    );
    validateRequirement(
      id,
      !(
        this.spatialContext.coordinateSpace === 'longitude-latitude' &&
        this.spatialContext.metric !== 'great-circle'
      ),
      `longitude-latitude positions need the great-circle metric; received ${this.spatialContext.metric}`
    );
    this.geographicRadius =
      this.spatialContext.coordinateSpace === 'longitude-latitude'
        ? getGPUSphereRadius(this.spatialContext)
        : undefined;
    validateRequirement(
      id,
      !(this.geographicRadius !== undefined && props.denseBoxShortcut),
      `denseBoxShortcut is planar only; received ${props.denseBoxShortcut}`
    );
    const rows = props.positions.length;
    if (props.times) {
      validateRequirement(
        id,
        !!props.temporalContext,
        `times need a temporalContext; received ${props.temporalContext}`
      );
      this.temporalContext = resolveGPUTemporalContext(
        id,
        props.temporalContext,
        CLUSTERING_TEMPORAL_CONTEXT_SUPPORT
      );
      validateSinglePackedView(props.times, ['float32'], `${id} times`);
      validateRequirement(
        id,
        !(props.times.length !== rows),
        `times length must equal positions length (${rows}); received ${props.times.length}`
      );
      validateRequirement(
        id,
        !props.denseBoxShortcut,
        `denseBoxShortcut cannot be combined with times; received ${props.denseBoxShortcut}`
      );
    } else
      validateRequirement(
        id,
        !props.temporalContext,
        `temporalContext needs times; received ${props.temporalContext}`
      );

    validateRequirement(
      id,
      !(props.sumOrder !== undefined && props.sumOrder !== 'atomic' && props.sumOrder !== 'sorted'),
      `sumOrder must be atomic or sorted; received ${props.sumOrder}`
    );
    validateSinglePackedView(props.positions, ['float32x2'], `${id} positions`);
    validateSinglePackedView(props.parameters, ['float32'], `${id} parameters`);
    validateRequirement(
      id,
      !(props.parameters.length < GPU_DBSCAN_PARAMETER_LENGTH),
      `parameters must hold ${GPU_DBSCAN_PARAMETER_LENGTH} float32 values; received ${props.parameters.length}`
    );
    const [columns, gridRows] = props.gridSize;
    validateRequirement(
      id,
      !(!Number.isInteger(columns) || !Number.isInteger(gridRows) || columns < 1 || gridRows < 1),
      `gridSize must be two positive integers; received ${columns}, ${gridRows}`
    );
    for (const [name, view] of [
      ['sourceIds', props.sourceIds],
      ['output.labels', props.output.labels],
      ['output.rootRows', props.output.rootRows],
      ['output.coreFlags', props.output.coreFlags]
    ] as const) {
      if (!view) {
        continue;
      }
      validateSinglePackedView(view, ['uint32'], `${id} ${name}`);
      validateRequirement(
        id,
        !(view.length !== rows),
        `${name} length must equal positions length (${rows}); received ${view.length}`
      );
    }
    if (props.output.clusterCount) {
      validateSinglePackedView(props.output.clusterCount, ['uint32'], `${id} output.clusterCount`);
      validateRequirement(
        id,
        !(props.output.clusterCount.length < 1),
        `output.clusterCount must contain one uint32 row; received ${props.output.clusterCount.length}`
      );
    }
    if (props.output.clusters) {
      validateCompactOutput(id, props.output.clusters);
      validateRequirement(
        id,
        !(props.output.clusters.ids.length < 1),
        `output.clusters.ids must hold at least one row; received ${props.output.clusters.ids.length}`
      );
    }
    validateRequirement(
      id,
      !((props.output.clusterSizes || props.output.clusterCentroids) && !props.output.clusters),
      `output.clusterSizes and clusterCentroids require clusters; received ${props.output.clusterSizes}, ${props.output.clusterCentroids}, ${props.output.clusters}`
    );
    const capacity = props.output.clusters?.ids.length ?? 0;
    if (props.output.clusterSizes) {
      validateSinglePackedView(props.output.clusterSizes, ['uint32'], `${id} output.clusterSizes`);
      validateRequirement(
        id,
        !(props.output.clusterSizes.length !== capacity),
        `output.clusterSizes length must equal clusters.ids length (${capacity}); received ${props.output.clusterSizes.length}`
      );
    }
    if (props.output.clusterCentroids) {
      validateSinglePackedView(
        props.output.clusterCentroids,
        ['float32x2'],
        `${id} output.clusterCentroids`
      );
      validateRequirement(
        id,
        !(props.output.clusterCentroids.length !== capacity),
        `output.clusterCentroids length must equal clusters.ids length (${capacity}); received ${props.output.clusterCentroids.length}`
      );
      if (props.sumOrder !== 'atomic') {
        validateMaximumCount(
          id,
          'clusters.ids rows with sorted centroid sums',
          capacity,
          GPU_DBSCAN_MAXIMUM_SORTED_CLUSTER_COUNT
        );
      }
    }
    validateSpatialOutputViews(
      id,
      {
        labels: props.output.labels,
        rootRows: props.output.rootRows,
        coreFlags: props.output.coreFlags,
        clusterCount: props.output.clusterCount,
        clusterIds: rows > 0 ? props.output.clusters?.ids : undefined,
        count: props.output.clusters?.status.count,
        overflow: props.output.clusters?.status.overflow,
        requiredCount: props.output.clusters?.status.requiredCount,
        candidateOverflow: props.output.clusters?.status.candidateOverflow,
        clusterSizes: props.output.clusterSizes,
        clusterCentroids: props.output.clusterCentroids
      },
      [
        ...(rows > 0
          ? [
              {read: [props.output.coreFlags], write: [props.output.rootRows]},
              {read: [props.output.rootRows], write: [props.output.labels]},
              ...(props.output.clusters
                ? [
                    {read: [props.output.labels], write: [props.output.clusterSizes]},
                    {read: [props.output.clusterSizes], write: [props.output.clusterCentroids]}
                  ]
                : [])
            ]
          : []),
        ...(props.output.clusters
          ? [
              {
                read: [props.output.clusterCount],
                write: [
                  rows > 0 ? props.output.clusters.ids : undefined,
                  props.output.clusters.status.count,
                  props.output.clusters.status.overflow,
                  props.output.clusters.status.requiredCount,
                  props.output.clusters.status.candidateOverflow
                ]
              }
            ]
          : [])
      ]
    );
    validateGraphOutputsDisjointFromInputs(
      id,
      [
        props.output.labels,
        props.output.rootRows,
        props.output.coreFlags,
        props.output.clusterCount,
        props.output.clusters?.ids,
        props.output.clusters?.status.count,
        props.output.clusters?.status.overflow,
        props.output.clusters?.status.requiredCount,
        props.output.clusters?.status.candidateOverflow,
        props.output.clusterSizes,
        props.output.clusterCentroids
      ],
      // The empty route reads none of the caller inputs and never binds the per-point views.
      rows > 0 ? [props.positions, props.parameters, props.sourceIds, props.times] : []
    );
  }

  /** Bins the points into dense boxes and writes each point's box population. */
  private _getBoxCountNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>,
    boxCounts: GraphDataView<'uint32'>
  ): GPUCommandNode<Parameters>[] {
    const {id, props} = this;
    const rows = props.positions.length;
    const boxHigh = createTransientView(graph, `${id}-box-high`, 'uint32', rows);
    const boxLow = createTransientView(graph, `${id}-box-low`, 'uint32', rows);
    const boxSort = getKeyPairSortNodes(graph, `${id}-box`, OPERATION, rows, boxHigh, boxLow);
    const boxGroups = getKeyGroupNodes(
      graph,
      `${id}-box`,
      OPERATION,
      rows,
      boxHigh,
      boxLow,
      boxSort.sortedItems
    );
    return [
      createSpatialClusteringBoxKeysNode<Parameters>(graph, {
        id: `${id}-box-keys`,
        positions: props.positions,
        parameters: props.parameters,
        gridSize: props.gridSize,
        boxHigh,
        boxLow
      }),
      ...boxSort.nodes,
      ...boxGroups.nodes,
      createSpatialClusteringBoxCountsNode<Parameters>(graph, {
        id: `${id}-box-counts`,
        sortedItems: boxSort.sortedItems,
        groupIndex: boxGroups.groupIndex,
        groupStarts: boxGroups.groupStarts,
        boxHigh,
        boxCounts
      })
    ];
  }

  /** Returns the clustering nodes in dependency order; the publish node, when any, is last. */
  /** Packs settings with the temporal and spatial contract of this contributor. */
  getParameterValues(settings: GPUDBSCANSettings, target?: Float32Array): Float32Array {
    validateRequirement(
      this.id,
      !this.props.times ||
        (settings.timeEpsilon !== undefined && Math.fround(settings.timeEpsilon) > 0),
      `timeEpsilon must be positive for times; received ${settings.timeEpsilon}`
    );
    return getGPUDBSCANParameterValues({...settings, spatialContext: this.spatialContext}, target);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {props, id} = this;
    const {positions, parameters, gridSize} = props;
    const {clusters} = props.output;
    const geographicRadius = this.geographicRadius;
    validateGraphViewsBelongToGraph(id, graph, [
      positions,
      parameters,
      props.times,
      props.sourceIds,
      props.output.labels,
      props.output.rootRows,
      props.output.coreFlags,
      props.output.clusterCount,
      clusters?.ids,
      clusters?.status.count,
      clusters?.status.overflow,
      clusters?.status.requiredCount,
      clusters?.status.candidateOverflow,
      props.output.clusterSizes,
      props.output.clusterCentroids
    ]);
    const cellCount = gridSize[0] * gridSize[1];
    validateMaximumCount(
      id,
      'gridSize cells',
      cellCount,
      getGPUGridIndexMaximumCellCount(graph.device)
    );
    const rows = positions.length;
    const capacity = clusters?.ids.length ?? 0;
    validateGraphChunkBindingRanges(graph, id, {
      // The empty route only fills scalar/cluster outputs. Its zero-byte point buffers and
      // parameters are never bound, so they need neither a dummy storage row nor STORAGE usage.
      ...(rows > 0
        ? {
            positions,
            parameters,
            times: props.times,
            sourceIds: clusters ? props.sourceIds : undefined,
            labels: props.output.labels,
            rootRows: props.output.rootRows,
            coreFlags: props.output.coreFlags
          }
        : {}),
      clusterCount: props.output.clusterCount,
      ...(clusters
        ? {
            clusterIds: rows > 0 ? clusters.ids : undefined,
            count: clusters.status.count,
            overflow: clusters.status.overflow,
            requiredCount: clusters.status.requiredCount,
            candidateOverflow: clusters.status.candidateOverflow,
            clusterSizes: props.output.clusterSizes,
            clusterCentroids: props.output.clusterCentroids
          }
        : {})
    });
    for (const [name, byteLength] of [
      // The 8-byte point planes also cover row scans and radix histograms; local sorts use no histogram.
      ['point scratch', rows * 8],
      ['grid offsets', rows > 0 ? (cellCount + 1) * 4 : 0],
      ['centroid sums', rows > 0 && props.output.clusterCentroids ? capacity * 4 : 0]
    ] as const)
      validateGPUStorageBindingByteLength(
        graph.device,
        id,
        name,
        byteLength,
        'reduce positions rows, gridSize or output capacity'
      );
    const wantsCentroids = Boolean(props.output.clusterCentroids);
    const nodes: GPUCommandNode<Parameters>[] = [];

    const clusterCount =
      props.output.clusterCount ?? createTransientView(graph, `${id}-cluster-count`, 'uint32', 1);

    if (rows === 0) {
      // No points: every per-point output is empty, so only the scalar and cluster outputs remain.
      nodes.push(
        createFillNode<Parameters>(graph, {
          id: `${id}-cluster-count`,
          operation: OPERATION,
          view: clusterCount,
          type: 'u32',
          value: '0u',
          componentCount: 1
        })
      );
      if (props.output.clusterSizes) {
        nodes.push(
          createFillNode<Parameters>(graph, {
            id: `${id}-cluster-sizes`,
            operation: OPERATION,
            view: props.output.clusterSizes,
            type: 'u32',
            value: '0u'
          })
        );
      }
      if (props.output.clusterCentroids) {
        nodes.push(
          createFillNode<Parameters>(graph, {
            id: `${id}-cluster-centroids`,
            operation: OPERATION,
            view: props.output.clusterCentroids,
            type: 'f32',
            value: '0.0',
            componentCount: capacity * 2
          })
        );
      }
      if (clusters) {
        nodes.push(
          createPublishNode<Parameters>(graph, {
            id: `${id}-publish`,
            operation: OPERATION,
            requiredCount: clusterCount,
            output: clusters
          })
        );
      }
      return nodes;
    }

    const gridPositions = createTransientView(graph, `${id}-grid-positions`, 'float32x2', rows);
    const rowIds = createTransientView(graph, `${id}-row-ids`, 'uint32', rows);
    const gridIndex = createPointNeighborGridIndexNodes<Parameters>(graph, {
      id,
      positions: gridPositions,
      gridSize: [gridSize[0], gridSize[1]],
      rowCount: rows
    });
    const {cellOffsets, sortedRows, gridCount} = gridIndex;
    const cellPositions = createTransientView(graph, `${id}-cell-positions`, 'float32x2', rows);
    const cellCoreFlags = createTransientView(graph, `${id}-cell-core-flags`, 'uint32', rows);
    const cellTimes = props.times
      ? createTransientView(graph, `${id}-cell-times`, 'float32', rows)
      : undefined;
    const coreFlags =
      props.output.coreFlags ?? createTransientView(graph, `${id}-core-flags`, 'uint32', rows);
    const parents = createTransientView(graph, `${id}-parents`, 'uint32', rows);
    const rootLabels =
      props.output.rootRows ?? createTransientView(graph, `${id}-root-labels`, 'uint32', rows);
    const rootFlags = createTransientView(graph, `${id}-root-flags`, 'uint32', rows);
    const clusterOffsets = createTransientView(graph, `${id}-cluster-offsets`, 'uint32', rows);
    const boxCounts = props.denseBoxShortcut
      ? createTransientView(graph, `${id}-box-counts`, 'uint32', rows)
      : undefined;
    const gridViews = {
      cellPositions,
      parameters,
      sortedRows,
      gridCount,
      cellOffsets,
      cellTimes
    };

    nodes.push(
      createSpatialClusteringGridPositionsNode<Parameters>(graph, {
        id: `${id}-grid-positions`,
        positions,
        parameters,
        gridSize,
        geographicRadius,
        gridPositions,
        rowIds
      }),
      ...gridIndex.nodes,
      // Cell-ordered copy: neighbor scans walk `sortedRows`, so they read consecutive slots.
      createSpatialClusteringCellGatherNode<Parameters>(graph, {
        id: `${id}-cell-positions`,
        variant: 'cell-positions',
        values: positions,
        sortedRows,
        gridCount,
        cellValues: cellPositions
      }),
      ...(props.times && cellTimes
        ? [
            createSpatialClusteringCellGatherNode<Parameters>(graph, {
              id: `${id}-cell-times`,
              variant: 'cell-times',
              values: props.times,
              sortedRows,
              gridCount,
              cellValues: cellTimes
            })
          ]
        : []),
      ...(boxCounts ? this._getBoxCountNodes(graph, boxCounts) : []),
      // The core pass visits valid points only, so excluded rows need their zero flag first.
      createFillNode<Parameters>(graph, {
        id: `${id}-core-flags-clear`,
        operation: 'GPUDBSCAN',
        view: coreFlags,
        type: 'u32',
        value: '0u'
      }),
      createSpatialClusteringCoreNode<Parameters>(graph, {
        id: `${id}-core`,
        ...gridViews,
        gridSize,
        geographicRadius,
        coreFlags,
        boxCounts
      }),
      createSpatialClusteringCellGatherNode<Parameters>(graph, {
        id: `${id}-cell-core-flags`,
        variant: 'cell-core-flags',
        values: coreFlags,
        sortedRows,
        gridCount,
        cellValues: cellCoreFlags
      }),
      createSpatialClusteringParentsInitNode<Parameters>(graph, {
        id: `${id}-parents-init`,
        parents
      }),
      createSpatialClusteringUnionNode<Parameters>(graph, {
        id: `${id}-union`,
        ...gridViews,
        gridSize,
        geographicRadius,
        cellCoreFlags,
        parents
      }),
      createSpatialClusteringResolveNode<Parameters>(graph, {
        id: `${id}-resolve`,
        coreFlags,
        parents,
        rootLabels
      }),
      createSpatialClusteringBorderNode<Parameters>(graph, {
        id: `${id}-border`,
        ...gridViews,
        gridSize,
        geographicRadius,
        cellCoreFlags,
        rootLabels
      }),
      createSpatialClusteringRootFlagsNode<Parameters>(graph, {
        id: `${id}-root-flags`,
        coreFlags,
        rootLabels,
        rootFlags
      }),
      ...new GPUFlagOffsets({
        id: `${id}-cluster-offsets`,
        flags: rootFlags,
        offsets: clusterOffsets,
        count: clusterCount
      }).getCommandNodes(graph)
    );

    const memberXs = wantsCentroids
      ? createTransientView(graph, `${id}-member-xs`, 'float32', rows)
      : undefined;
    const memberYs = wantsCentroids
      ? createTransientView(graph, `${id}-member-ys`, 'float32', rows)
      : undefined;
    nodes.push(
      createSpatialClusteringLabelsNode<Parameters>(graph, {
        id: `${id}-labels`,
        positions,
        rootLabels,
        clusterOffsets,
        labels: props.output.labels,
        memberXs,
        memberYs
      })
    );

    if (!clusters) {
      return nodes;
    }

    const rootIds = createTransientView(graph, `${id}-root-ids`, 'uint32', rows);
    const compactCount = createTransientView(graph, `${id}-compact-count`, 'uint32', 1);
    const rowIdsForCompaction = props.sourceIds ?? rowIds;
    nodes.push(
      ...new GPUCompaction({
        id: `${id}-cluster-roots`,
        input: rowIdsForCompaction,
        flags: rootFlags,
        output: rootIds,
        count: compactCount
      }).getCommandNodes(graph)
    );

    const sizes =
      props.output.clusterSizes ??
      (wantsCentroids
        ? createTransientView(graph, `${id}-cluster-size-values`, 'uint32', capacity)
        : undefined);
    if (sizes) {
      nodes.push(
        ...new GPUGroupAggregation({
          id: `${id}-cluster-sizes`,
          keys: props.output.labels,
          output: sizes
        }).getCommandNodes(graph)
      );
    }
    if (props.output.clusterCentroids && sizes && memberXs && memberYs) {
      const sumsX = createTransientView(graph, `${id}-cluster-sum-values-x`, 'float32', capacity);
      const sumsY = createTransientView(graph, `${id}-cluster-sum-values-y`, 'float32', capacity);
      if (props.sumOrder !== 'atomic') {
        // Preserve the stable member order and segmented tree's float32 rounding.
        // Labels at or above capacity, including noise, sort after the reduced segments.
        nodes.push(
          ...getSortedSegmentSumNodes<Parameters>(graph, {
            id: `${id}-cluster-sums`,
            operation: OPERATION,
            segmentCount: capacity,
            segmentKeys: props.output.labels,
            reductions: [
              {name: 'x', contributions: memberXs, output: sumsX},
              {name: 'y', contributions: memberYs, output: sumsY}
            ]
          })
        );
      } else {
        // An explicit budget lets the public reducer trade partial columns for longer row blocks
        // and partition group capacities above its packed sort-key limit.
        const {maxBufferSize, maxStorageBufferBindingSize} = graph.device.limits;
        const maxReductionScratchBytes = Math.min(maxBufferSize, maxStorageBufferBindingSize);
        nodes.push(
          ...new GPUGroupAggregation({
            id: `${id}-cluster-sums-x`,
            keys: props.output.labels,
            values: memberXs,
            output: sumsX,
            operation: 'sum',
            maxReductionScratchBytes
          }).getCommandNodes(graph),
          ...new GPUGroupAggregation({
            id: `${id}-cluster-sums-y`,
            keys: props.output.labels,
            values: memberYs,
            output: sumsY,
            operation: 'sum',
            maxReductionScratchBytes
          }).getCommandNodes(graph)
        );
      }
      nodes.push(
        createSpatialClusteringCentroidsNode<Parameters>(graph, {
          id: `${id}-cluster-centroids`,
          sizes,
          sumsX,
          sumsY,
          centroids: props.output.clusterCentroids
        })
      );
    }

    nodes.push(
      createPublishNode<Parameters>(graph, {
        id: `${id}-publish`,
        operation: OPERATION,
        requiredCount: clusterCount,
        compactIds: rootIds,
        output: clusters
      })
    );
    return nodes;
  }
}
