// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUGraphDataView as GraphDataView,
  GPUGraphVectorView as GraphVectorView
} from '@luma.gl/graph/api';
import {getViewBindingRange} from '@luma.gl/graph/api';
import type {GPUFloat32Positions} from '@luma.gl/graph/gpu-geospatial';
import type {GPUUint32Rows} from '../kernels/gpu-contributor-types';
import {
  validateGraphOutputsDisjointFromInputs,
  validateGPUStorageBindingByteLength,
  validateRequirement,
  validateSinglePackedView
} from '../kernels/gpu-contributor-utils';
import {getBinarySearchWGSL} from '../kernels/binary-search-wgsl';
import {
  captureConstructionFields,
  captureConstructionFieldSubset
} from '../kernels/construction-snapshot';
import {createWGSLKernelNode} from '../kernels/wgsl-kernel-nodes';
import type {
  GPUBoundedResultStatusPort,
  GPUCandidateStatusPort,
  GPUCardinalityPort,
  GPUGeneratedGeometryStatusPort,
  GPUOverflowStatusPort
} from './status';
import {validateGPUStatusPort} from './status';
import type {GPUTemporalContext} from './temporal-context';

export type {GPUCompactOutput, GPUUint32Rows} from '../kernels/gpu-contributor-types';

/** Point features with optional stable source identity. */
export type GPUPointGeometryPort = {
  kind: 'points';
  /** Single-point rows have no feature-to-part grouping. */
  featureOffsets?: never;
  positions: GPUFloat32Positions;
  sourceIds?: GPUUint32Rows;
};

/** Linestring features in a global offset layout. */
export type GPULineGeometryPort = {
  kind: 'lines';
  /** Single-linestring rows have no feature-to-part grouping. */
  featureOffsets?: never;
  positions: GPUFloat32Positions;
  /** Feature-to-vertex offsets with one terminal entry. */
  lineOffsets: GraphDataView<'uint32'>;
  sourceIds?: GPUUint32Rows;
};

/**
 * Multipoint features: `featureOffsets` maps feature rows to point-part rows in `positions`.
 * Offsets start at zero, are nondecreasing and end at `positions.length`. Equal consecutive
 * offsets describe an empty feature. `sourceIds`, when present, has one row per feature.
 * A consumer must explicitly support multipart inputs; this port is not a single-point port.
 */
export type GPUMultipartPointGeometryPort = Omit<GPUPointGeometryPort, 'featureOffsets'> & {
  /** Feature-to-point-part offsets, with one terminal entry. */
  featureOffsets: GraphDataView<'uint32'>;
};

/**
 * Multilinestring features: `featureOffsets` maps feature rows to linestring-part rows;
 * `lineOffsets` maps those parts to vertices. Both offset arrays start at zero, are nondecreasing
 * and end at the active child count. Generated geometry may have capacity after that active
 * prefix: the terminal feature offset can be smaller than lineOffsets.length - 1, provided
 * remaining line offsets repeat the active terminal vertex offset. Empty parts and empty
 * features are distinct and allowed.
 * `sourceIds`, when present, has one row per feature, independent of the part count.
 * A consumer must explicitly support multipart inputs.
 */
export type GPUMultipartLineGeometryPort = Omit<GPULineGeometryPort, 'featureOffsets'> & {
  /** Feature-to-linestring-part offsets, with one terminal entry. */
  featureOffsets: GraphDataView<'uint32'>;
};

/** Point or line features with an explicit feature-to-part level. */
export type GPUMultipartGeometryPort = GPUMultipartPointGeometryPort | GPUMultipartLineGeometryPort;

type GeometrySnapshot<Geometry extends GPUFeatureGeometryPort> =
  Geometry extends GPUFeatureGeometryPort
    ? Readonly<
        Pick<
          Geometry,
          Extract<keyof Extract<GPUFeatureGeometryPort, {kind: Geometry['kind']}>, keyof Geometry>
        >
      >
    : never;

/** Captures a single-part consumer's port before unpacking can discard grouping. @internal */
export function snapshotSinglePartGeometryPort<Geometry extends GPUFeatureGeometryPort>(
  id: string,
  name: string,
  geometry: Geometry
): GeometrySnapshot<Geometry> {
  const source: GPUFeatureGeometryPort & {featureOffsets?: GraphDataView<'uint32'>} = geometry;
  const identity = captureConstructionFields(source, ['kind', 'featureOffsets']);
  validateRequirement(
    id,
    (identity.kind !== 'points' && identity.kind !== 'lines') ||
      identity.featureOffsets === undefined,
    `${name}.featureOffsets multipart ${identity.kind} are unsupported by this consumer`
  );
  const topologyFields =
    identity.kind === 'lines'
      ? ['lineOffsets']
      : identity.kind === 'polygons'
        ? ['polygonOffsets', 'ringOffsets']
        : identity.kind === 'trajectories'
          ? ['trackOffsets', 'timestamps', 'temporalContext']
          : [];
  const fields = Array.from(
    new Set(['positions', 'sourceIds', ...topologyFields, ...Object.keys(geometry)])
  ).filter(field => field !== 'kind' && field !== 'featureOffsets');
  const enumerableSource: Record<string, unknown> = geometry;
  // The fixed fields for each kind are captured even when they are absent from Object.keys.
  return Object.freeze({
    ...captureConstructionFieldSubset(enumerableSource, fields),
    ...identity
  }) as GeometrySnapshot<Geometry>;
}

/** Missing owner written for a part outside the supplied feature-offset range. */
export const GPU_MULTIPART_NO_FEATURE_ROW = 0xffffffff;

/** Polygon or multipolygon features in a GeoArrow-compatible offset layout. */
export type GPUPolygonGeometryPort = {
  kind: 'polygons';
  positions: GPUFloat32Positions;
  /** Feature-to-polygon offsets with one terminal entry. */
  featureOffsets: GraphDataView<'uint32'>;
  /** Polygon-to-ring offsets with one terminal entry. */
  polygonOffsets: GraphDataView<'uint32'>;
  /** Ring-to-vertex offsets with one terminal entry. */
  ringOffsets: GraphDataView<'uint32'>;
  sourceIds?: GPUUint32Rows;
};

/**
 * Supported physical formats for a trajectory timestamp column: `float32` relative to an
 * application epoch, or `uint32x2` Int64 `(low, high)` words (for example an Arrow `Int64`
 * epoch-millisecond column).
 */
export type GPUTrajectoryTimestampFormat = 'float32' | 'uint32x2';

/** Ordered trajectory coordinates, track offsets and aligned timestamps. */
export type GPUTrajectoryGeometryPort<
  TimestampFormat extends GPUTrajectoryTimestampFormat = GPUTrajectoryTimestampFormat
> = {
  kind: 'trajectories';
  positions: GPUFloat32Positions;
  /** Track-to-position offsets with one terminal entry. */
  trackOffsets: GraphDataView<'uint32'>;
  timestamps: GraphDataView<TimestampFormat> | GraphVectorView<TimestampFormat>;
  sourceIds?: GPUUint32Rows;
  /**
   * Optional declaration of what `timestamps` mean: `float32` rows are `float32-relative`,
   * `uint32x2` rows are `int64-words`, and the axis is `{kind: 'irregular'}`. Durations given with
   * these times, such as `maximumGap`, are in its `unit`.
   */
  temporalContext?: GPUTemporalContext;
};

/** Canonical logical feature geometry accepted by spatial-analysis contributors. */
export type GPUFeatureGeometryPort =
  | GPUPointGeometryPort
  | GPUMultipartPointGeometryPort
  | GPULineGeometryPort
  | GPUMultipartLineGeometryPort
  | GPUPolygonGeometryPort
  | GPUTrajectoryGeometryPort;

/**
 * A geometry port whose positions are one packed view, the form geometry kernels bind.
 *
 * Contributors that take a whole geometry (for example each side of a spatial join) type it with
 * this. Any port whose `positions` is a single `GraphDataView` is assignable, so a generated
 * geometry output feeds the next contributor directly. Most geometry contributors ignore an input
 * `sourceIds`; the exceptions read it for one stated purpose: `GPUPolygonOverlay` accepts and
 * validates an operand `sourceIds` (the boundary provenance is `sourceFeatureIds`), and
 * `GPUNearestFeatureJoin` reports `features.sourceIds[row]` as the feature ID. A generated result's
 * `sourceFeatureRows` holds input feature row indices. The optional `sourceIds` column on the
 * nested `geometry` holds application identities.
 */
export type GPUPackedGeometryPort<Port extends GPUFeatureGeometryPort = GPUFeatureGeometryPort> =
  Port extends GPUTrajectoryGeometryPort<infer TimestampFormat>
    ? Omit<Port, 'positions' | 'sourceIds' | 'timestamps'> & {
        positions: GraphDataView<'float32x2'>;
        timestamps: PackedTimestamps<TimestampFormat>;
        sourceIds?: GraphDataView<'uint32'>;
      }
    : Port extends unknown
      ? Omit<Port, 'positions' | 'sourceIds'> & {
          positions: GraphDataView<'float32x2'>;
          sourceIds?: GraphDataView<'uint32'>;
        }
      : never;

/** One packed timestamp view per format of the union (a `float32` or an Int64-words view). */
type PackedTimestamps<TimestampFormat extends GPUTrajectoryTimestampFormat> =
  TimestampFormat extends unknown ? GraphDataView<TimestampFormat> : never;

/**
 * The four-level polygon layout as flat contributor props: `positions`, `featureOffsets`,
 * `polygonOffsets` and `ringOffsets` of {@link GPUPolygonGeometryPort}, one row per feature.
 *
 * The first ring of every polygon is its shell and later rings are holes, whatever their winding.
 */
export type GPUPolygonGeometryFields = Omit<
  GPUPackedGeometryPort<GPUPolygonGeometryPort>,
  'kind' | 'sourceIds'
>;

/** The line layout as flat contributor props: `positions` and `lineOffsets`, one row per line. */
export type GPULineGeometryFields = Omit<
  GPUPackedGeometryPort<GPULineGeometryPort>,
  'kind' | 'sourceIds' | 'featureOffsets'
>;

/**
 * The trajectory layout as flat contributor props: `positions`, `trackOffsets` and `timestamps`,
 * one row per track.
 */
export type GPUTrajectoryGeometryFields<
  TimestampFormat extends GPUTrajectoryTimestampFormat = GPUTrajectoryTimestampFormat
> = Omit<GPUPackedGeometryPort<GPUTrajectoryGeometryPort<TimestampFormat>>, 'kind' | 'sourceIds'>;

/**
 * Capacity-bounded pairs with explicit final and candidate completeness. Both row arrays are
 * defined only on `[0, status.count)`; tail bytes are unspecified across submissions.
 */
export type GPUCompactPairPort = {
  /** Left input row offsets, never application identities. */
  leftRows: GraphDataView<'uint32'>;
  /** Right input row offsets, never application identities. */
  rightRows: GraphDataView<'uint32'>;
  /** Pair count, final overflow and, when refinement is candidate-bounded, candidate overflow. */
  status: GPUCardinalityPort & GPUOverflowStatusPort & GPUCandidateStatusPort;
};

/** CSR neighborhood graph with an optional aligned distance column. */
export type GPUSpatialWeightsPort = {
  offsets: GraphDataView<'uint32'>;
  neighbors: GraphDataView<'uint32'>;
  weights: GraphDataView<'float32'>;
  distances?: GraphDataView<'float32'>;
  status?: Partial<GPUBoundedResultStatusPort>;
};

/** Sparse capacity-bounded DGGS table. */
export type GPUCellTablePort = {
  /** 64-bit cell identifiers stored as two uint32 words. */
  cells: GraphDataView<'uint32x2'>;
  /** Optional source-row occupancy per cell. */
  rowCount?: GraphDataView<'uint32'>;
  /** Occupied rows, retained-input requirement, final overflow and optional inherited source loss. */
  status: GPUCardinalityPort & Partial<GPUOverflowStatusPort> & GPUCandidateStatusPort;
};

/** Regular sampled field with an explicit row-major shape and nodata convention. */
export type GPUSampledSurfacePort<Format extends 'float32' | 'uint32' = 'float32'> = {
  values: GraphDataView<Format> | GraphVectorView<Format>;
  columns: number;
  rows: number;
  mask?: GPUUint32Rows;
};

/** Source-aligned class labels with an optional valid-row mask. */
export type GPUClassifiedValuesPort = {
  classes: GPUUint32Rows;
  mask?: GPUUint32Rows;
  /** GPU-resident class cardinality so dynamic classification feeds consumers without readback. */
  classCount: GraphDataView<'uint32'>;
};

/**
 * Generated geometry plus source provenance and bounded-result status. Rectangle clip indexes
 * provenance by output feature slot. Line split and line clip index provenance by emitted piece,
 * with optional `geometry.featureOffsets` grouping pieces into logical features. `status.count`
 * and `status.requiredCount` count feature slots for rectangle clip and pieces for the line operators.
 * Unused provenance slots hold `0xffffffff`.
 */
export type GPUGeneratedGeometryPort<
  Geometry extends GPUFeatureGeometryPort = GPUFeatureGeometryPort
> = {
  geometry: Geometry;
  /** Input feature row index per output feature slot or emitted piece. */
  sourceFeatureRows: GPUUint32Rows;
  /** Application identity per output feature slot or emitted piece, when published. */
  sourceFeatureIds?: GPUUint32Rows;
  /** Input part row index per output feature slot or emitted piece, when published. */
  sourcePartRows?: GPUUint32Rows;
  status: GPUGeneratedGeometryStatusPort;
};

function validateFormat(
  id: string,
  name: string,
  view: {format: string; length: number},
  format: string
): void {
  if (view.format !== format) {
    // Port fields use fixed formats so connected contributors agree without casts.
    throw new Error(`${id} ${name} must use ${format}`);
  }
}

function validateSourceIds(id: string, sourceIds: GPUUint32Rows | undefined, length: number): void {
  if (!sourceIds) {
    return;
  }
  validateFormat(id, 'sourceIds', sourceIds, 'uint32');
  if (sourceIds.length !== length) {
    // Source IDs are feature-aligned rather than vertex-aligned.
    throw new Error(`${id} sourceIds length must equal the feature count`);
  }
}

/** Validates the static formats and lengths visible from a feature-geometry port. */
export function validateGPUFeatureGeometryPort(id: string, geometry: GPUFeatureGeometryPort): void {
  validateFormat(id, 'positions', geometry.positions, 'float32x2');
  if (
    (geometry.kind === 'points' || geometry.kind === 'lines') &&
    'featureOffsets' in geometry &&
    geometry.featureOffsets !== undefined
  ) {
    validateGPUMultipartGeometryPort(id, geometry);
    return;
  }
  if (geometry.kind === 'points') {
    validateSourceIds(id, geometry.sourceIds, geometry.positions.length);
    return;
  }
  if (geometry.kind === 'lines') {
    validateFormat(id, 'lineOffsets', geometry.lineOffsets, 'uint32');
    if (geometry.lineOffsets.length < 1) {
      throw new Error(`${id} lineOffsets must contain a terminal entry`);
    }
    validateSourceIds(id, geometry.sourceIds, geometry.lineOffsets.length - 1);
    return;
  }
  if (geometry.kind === 'polygons') {
    validateFormat(id, 'featureOffsets', geometry.featureOffsets, 'uint32');
    validateFormat(id, 'polygonOffsets', geometry.polygonOffsets, 'uint32');
    validateFormat(id, 'ringOffsets', geometry.ringOffsets, 'uint32');
    if (
      geometry.featureOffsets.length < 1 ||
      geometry.polygonOffsets.length < 1 ||
      geometry.ringOffsets.length < 1
    ) {
      throw new Error(`${id} polygon offsets must contain terminal entries`);
    }
    validateSourceIds(id, geometry.sourceIds, geometry.featureOffsets.length - 1);
    return;
  }
  validateFormat(id, 'trackOffsets', geometry.trackOffsets, 'uint32');
  if (geometry.timestamps.format !== 'float32' && geometry.timestamps.format !== 'uint32x2') {
    throw new Error(`${id} timestamps must use float32 or uint32x2`);
  }
  if (geometry.trackOffsets.length < 1) {
    throw new Error(`${id} trackOffsets must contain a terminal entry`);
  }
  if (geometry.timestamps.length !== geometry.positions.length) {
    throw new Error(`${id} timestamps length must equal positions length`);
  }
  validateSourceIds(id, geometry.sourceIds, geometry.trackOffsets.length - 1);
}

/**
 * Validates the static formats and lengths of a multipart point/line port. Offset contents stay
 * GPU-resident: the caller supplies the nondecreasing, zero-based complete hierarchy documented
 * on the port. A single terminal entry represents zero features or zero line parts.
 */
export function validateGPUMultipartGeometryPort(
  id: string,
  geometry: GPUMultipartGeometryPort
): void {
  validateFormat(id, 'positions', geometry.positions, 'float32x2');
  validateFormat(id, 'featureOffsets', geometry.featureOffsets, 'uint32');
  validateRequirement(
    id,
    geometry.featureOffsets.length >= 1,
    'featureOffsets must contain a terminal entry'
  );
  if (geometry.kind === 'lines') {
    validateFormat(id, 'lineOffsets', geometry.lineOffsets, 'uint32');
    validateRequirement(
      id,
      geometry.lineOffsets.length >= 1,
      'lineOffsets must contain a terminal entry'
    );
  }
  validateSourceIds(id, geometry.sourceIds, geometry.featureOffsets.length - 1);
}

/**
 * Creates a feature-row owner adapter, with one invocation and one `featureRows` output row per
 * point part or linestring part. Empty features own no parts; an empty linestring still has an
 * owner. Application `sourceIds` never determine ownership. The adapter reads current offsets
 * each submission and uses binary search rather than a serial expansion over features.
 *
 * Inputs must satisfy {@link GPUMultipartGeometryPort}'s offset-content contract. Uncovered parts
 * receive {@link GPU_MULTIPART_NO_FEATURE_ROW}; this is distinct from an empty feature. For this
 * adapter, `featureOffsets` and `featureRows` must be packed views in disjoint buffers, each fitting
 * the device's storage-binding limit. `featureRows.length` must equal the part count. Positions
 * and line-offset contents are not read by this node.
 */
export function createGPUMultipartRowOwnersNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  geometry: GPUMultipartGeometryPort,
  featureRows: GraphDataView<'uint32'>
): GPUCommandNode<Parameters> {
  validateGPUMultipartGeometryPort(id, geometry);
  const featureOffsets = geometry.featureOffsets;
  const featureCount = featureOffsets.length - 1;
  const partCount =
    geometry.kind === 'points' ? geometry.positions.length : geometry.lineOffsets.length - 1;
  validateSinglePackedView(featureOffsets, ['uint32'], `${id} featureOffsets`);
  validateSinglePackedView(featureRows, ['uint32'], `${id} featureRows`);
  validateRequirement(
    id,
    featureRows.length === partCount,
    'featureRows length must equal the part count'
  );
  validateGraphOutputsDisjointFromInputs(id, {featureRows}, {featureOffsets});
  for (const [name, view] of Object.entries({featureOffsets, featureRows})) {
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      name,
      getViewBindingRange(view).size,
      'reduce the multipart feature or part count'
    );
  }
  return createWGSLKernelNode<Parameters>(graph, {
    id,
    operation: 'MultipartRowOwners',
    variant: 'part-to-feature',
    bindings: [
      {name: 'featureOffsets', view: featureOffsets, type: 'u32', access: 'read'},
      {name: 'featureRows', view: featureRows, type: 'u32', access: 'read_write'}
    ],
    invocationCount: partCount,
    declarations: getBinarySearchWGSL('featureOffsets'),
    body: `var owner = 0xffffffffu;
  let upper = upperBoundFeatureOffsets(0u, ${featureCount + 1}u, index);
  if (upper > 0u && upper <= ${featureCount}u) {
    let start = featureOffsets[featureOffsetsOffset + upper - 1u];
    let end = featureOffsets[featureOffsetsOffset + upper];
    if (start <= index && index < end && end <= ${partCount}u) { owner = upper - 1u; }
  }
  featureRows[featureRowsOffset + index] = owner;`
  });
}

/** Validates the static shape of a compact pair port. */
export function validateGPUCompactPairPort(id: string, pairs: GPUCompactPairPort): void {
  validateRequirement(
    id,
    Boolean(pairs.leftRows && pairs.rightRows),
    'pairs.leftRows and pairs.rightRows are required'
  );
  validateFormat(id, 'leftRows', pairs.leftRows, 'uint32');
  validateFormat(id, 'rightRows', pairs.rightRows, 'uint32');
  if (pairs.leftRows.length !== pairs.rightRows.length) {
    throw new Error(`${id} pair row capacities must match`);
  }
  validateGPUStatusPort(`${id} status`, pairs.status);
}
