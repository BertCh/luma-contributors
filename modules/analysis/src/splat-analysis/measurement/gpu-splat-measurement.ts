// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import type {GPUBoundedResultStatusPort} from '../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  snapshotConstructionSpatialContext
} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  GPU_SPLAT_MAXIMUM_VOXEL_REACH_CELLS,
  GPU_SPLAT_MAXIMUM_VOXEL_SCENE_ROWS
} from '../operations/gpu-splat-to-voxel-grid';
import {validateSplatWritableStatus, type GPUSplatScene} from '../operations/splat-scene';
import type {GPUSplatVoxelGrid} from '../operations/splat-voxel-grid';
import {getSplatMeasurementNodes} from './splat-measurement-nodes';
import {
  captureSplatMeasurementScene,
  getSplatMeasurementStagingByteLength,
  SPLAT_MEASUREMENT_MAXIMUM_PAGES,
  type GPUSplatMeasurementPagedScene,
  type SplatMeasurementScenePlan
} from './splat-measurement-pages';
import {
  GPU_SPLAT_MEASUREMENT_PARAMETER_LENGTH,
  getSplatMeasurementDensityFloor,
  packSplatMeasurementParameters,
  SPLAT_MEASUREMENT_COORDINATE_LIMIT,
  SPLAT_MEASUREMENT_DEFAULT_VISITED_NODES,
  SPLAT_MEASUREMENT_ID,
  SPLAT_MEASUREMENT_MAXIMUM_CELLS,
  SPLAT_MEASUREMENT_MAXIMUM_QUERIES,
  SPLAT_MEASUREMENT_MAXIMUM_TRIANGLES,
  SPLAT_MEASUREMENT_MAXIMUM_VISITED_NODES,
  SPLAT_MEASUREMENT_MINIMUM_CELL_SIZE,
  validateSplatMeasurementGrid,
  type GPUSplatMeasurementSettings
} from './splat-measurement-parameters';

const REQUIRED_STATUS_FIELDS = [
  'invalidCount',
  'candidateOverflow',
  'unresolvedCount',
  'approximation',
  'complete'
] as const;
const STATUS_FIELDS = [...REQUIRED_STATUS_FIELDS, 'invalidParameters'] as const;
const SCATTER_FIELDS = ['positions', 'scales', 'rotations', 'opacities', 'mask'] as const;

type PositionView = GraphDataView<'float32x3'>;

/** One homogeneous batch of points, closed segments, or infinite planes. */
export type GPUSplatMeasurementQueries =
  | {kind: 'point'; positions: PositionView}
  | {kind: 'segment'; starts: PositionView; ends: PositionView}
  | {kind: 'plane'; origins: PositionView; normals: PositionView};

/** Caller-owned packed distance and validity views of the documented row count. */
export type GPUSplatMeasurementDistanceOutput = {
  /** Scene length units. Missing results are NaN and have zero validity. */
  distance: GraphDataView<'float32'>;
  validity: GraphDataView<'uint32'>;
};

/**
 * One-row uint32 views written on every submission. invalidCount counts unusable Gaussian
 * rows selected by the applicable masks and malformed queries. candidateOverflow indicates voxel
 * reach or triangle capacity loss. unresolvedCount sums incomplete Gaussian scatters and searches
 * stopped by the visit budget or floating-point ambiguity.
 * approximation is always 1 for sampled geometry. complete certifies all requested products
 * for the sampled grid and eligible inputs, subject to those capacity and work limits.
 */
export type GPUSplatMeasurementStatus = Required<
  Pick<GPUBoundedResultStatusPort, (typeof REQUIRED_STATUS_FIELDS)[number]>
> & {
  /** Optional scalar set to one when live settings fail the affine, support or density limits. */
  invalidParameters?: GraphDataView<'uint32'>;
};

/** Caller-owned results. Request at least one measurement. */
export type GPUSplatMeasurementOutput = {
  /** One float32 row, in squared scene units. An empty retained surface has area 0. */
  surfaceArea?: GraphDataView<'float32'>;
  /** One unsigned distance row per query. */
  queries?: GPUSplatMeasurementDistanceOutput;
  /** One unsigned distance row between the two extracted surfaces. */
  comparison?: GPUSplatMeasurementDistanceOutput;
  /** Signed distance at each voxel centre in x-fastest order. Negative at or above isovalue. */
  signedDistanceField?: GPUSplatMeasurementDistanceOutput;
  status: GPUSplatMeasurementStatus;
};

/** Packed scenes, grid and caller-owned measurement destinations. */
export type GPUSplatMeasurementProps = GPUSplatMeasurementSettings & {
  id?: string;
  scene: GPUSplatScene;
  /** Both scenes use this grid, affine and isovalue. */
  comparisonScene?: GPUSplatScene;
  queries?: GPUSplatMeasurementQueries;
  grid: GPUSplatVoxelGrid;
  spatialContext?: GPUSpatialContext;
  /** Optional live float32 view from getGPUSplatMeasurementParameterValues. */
  parameters?: GraphDataView<'float32'>;
  /** Per-scene triangle cap. Defaults to the smaller of 65,536 and five triangles per cube. */
  maximumTriangles?: number;
  /** Per-walk BVH visit budget. Defaults to 2,048. */
  maximumVisitedNodes?: number;
  /** Voxel scatter reach in cells along each axis. Defaults to 8. */
  maximumReachCells?: number;
  output: GPUSplatMeasurementOutput;
};

/** Measurement props accepting packed or caller-prepared paged inputs for either surface. */
export type GPUSplatMeasurementPagedProps = Omit<
  GPUSplatMeasurementProps,
  'scene' | 'comparisonScene'
> & {
  scene: GPUSplatScene | GPUSplatMeasurementPagedScene;
  /** Both scenes use the same grid, affine, density cutoff and isovalue. */
  comparisonScene?: GPUSplatScene | GPUSplatMeasurementPagedScene;
};

/**
 * Measures a sampled Gaussian density isosurface in one resident local Cartesian grid.
 * GPUSplatToVoxelGrid sums cutoff Gaussian densities at voxel centres, then GPUSplatToMesh
 * extracts the level set by classic marching cubes. Overlapping splats contribute to the same
 * field before extraction. Area sums the area of each emitted triangle once.
 * Query and comparison distances minimize Euclidean separation over the retained triangles.
 * The signed field uses the same nearest-triangle magnitude, with sign from each centre's
 * sampled density. Empty surfaces have no distance. A visit-budget exit or a mixed-scale
 * ambiguity withholds the affected distance. For a segment, the precision guard compares the
 * triangle's minimum altitude with 2^-17 times the largest endpoint displacement component.
 * A witnessed comparison intersection remains valid when another walk stops early. Upstream
 * capacity loss can leave partial surfaces.
 *
 * Paged inputs select one finest-level row per splat using caller-supplied ownership masks.
 * Selected rows scatter across page boundaries into the same global grid. Each centre has one
 * density slot and each cube emits its triangles once. Page contents are kept on the GPU. With
 * multiple nonempty pages, graph-owned staging gathers the measurement columns before voxelization.
 * The per-scene row limit includes all page rows, even those cleared by an ownership or scene mask.
 * Packed parity requires the same row capacity and eligible rows for each scene. The fixed-point
 * density unit and the minimum isovalue use declared row capacities, including masked rows.
 * Adding or removing masked rows can change isovalue admission and density rounding near a threshold.
 *
 * Per-frame: scene, ownership mask and query contents, and origin, cell size, supportSigma and
 * isovalue via parameters. Without a live view, the graph owns and uploads validated defaults.
 * Compile-time: id, spatialContext, grid dimensions, budgets, optional ports, query kind, page
 * order and count, and view identities and shapes. Both scenes share one native planar frame
 * with one length unit across all three axes. Absolute query coordinates and grid corners must
 * be within ±1,048,576. Rebase the scene near the grid to retain local float32 precision.
 *
 * The measurement is clipped to cubes between voxel centres. It inherits marching cubes'
 * sampling and topology limitations, and surfaces at grid exits remain open. Physical
 * measurements require a known scene scale and a reconstruction that represents a surface.
 */
export class GPUSplatMeasurement implements GPUCommandNodeProducer {
  static readonly limits = {
    maximumCells: SPLAT_MEASUREMENT_MAXIMUM_CELLS,
    maximumQueries: SPLAT_MEASUREMENT_MAXIMUM_QUERIES,
    maximumTriangles: SPLAT_MEASUREMENT_MAXIMUM_TRIANGLES,
    maximumVisitedNodes: SPLAT_MEASUREMENT_MAXIMUM_VISITED_NODES,
    maximumReachCells: GPU_SPLAT_MAXIMUM_VOXEL_REACH_CELLS,
    maximumSceneRows: GPU_SPLAT_MAXIMUM_VOXEL_SCENE_ROWS,
    maximumPages: SPLAT_MEASUREMENT_MAXIMUM_PAGES,
    localCoordinateLimit: SPLAT_MEASUREMENT_COORDINATE_LIMIT,
    minimumCellSize: SPLAT_MEASUREMENT_MINIMUM_CELL_SIZE
  } as const;

  readonly id: string;
  readonly spatialContext: GPUSpatialContext;
  readonly estimatedCommandNodeCount: number;
  /** Smallest level supported by the voxel accumulator for these scene sizes. */
  readonly minimumIsovalue: number;

  private readonly grid: GPUSplatVoxelGrid;
  private readonly cellCount: number;
  private readonly scene: SplatMeasurementScenePlan;
  private readonly comparisonScene?: SplatMeasurementScenePlan;
  private readonly queries?: GPUSplatMeasurementQueries;
  private readonly queryCount: number;
  private readonly output: GPUSplatMeasurementOutput;
  private readonly triangleCapacity: number;
  private readonly leafCapacity: number;
  private readonly maximumReachCells: number;
  private readonly maximumVisitedNodes: number;
  private readonly parameterValues: GraphDataView<'float32'> | Float32Array;
  private readonly bindings: Readonly<Record<string, GraphDataView | undefined>>;
  private readonly ownershipViews: readonly (GraphDataView | undefined)[];

  constructor(props: GPUSplatMeasurementPagedProps) {
    const {
      id = SPLAT_MEASUREMENT_ID,
      scene,
      comparisonScene,
      queries,
      grid,
      spatialContext,
      parameters,
      supportSigma,
      isovalue,
      maximumTriangles = SPLAT_MEASUREMENT_MAXIMUM_TRIANGLES,
      maximumVisitedNodes = SPLAT_MEASUREMENT_DEFAULT_VISITED_NODES,
      maximumReachCells = GPU_SPLAT_MAXIMUM_VOXEL_REACH_CELLS,
      output
    } = captureConstructionFields(props, [
      'id',
      'scene',
      'comparisonScene',
      'queries',
      'grid',
      'spatialContext',
      'parameters',
      'supportSigma',
      'isovalue',
      'maximumTriangles',
      'maximumVisitedNodes',
      'maximumReachCells',
      'output'
    ]);

    this.id = id;
    this.spatialContext = snapshotConstructionSpatialContext(
      resolveGPUSpatialContext(id, spatialContext, {
        coordinateSpaces: ['planar'],
        metrics: ['native']
      })
    );
    validateRequirement(id, grid != null, 'grid must be given');
    const gridFields = captureConstructionFields(grid, ['origin', 'cellSize', 'dimensions']);
    this.grid = {
      ...gridFields,
      origin: gridFields.origin && [...gridFields.origin],
      dimensions: gridFields.dimensions && [...gridFields.dimensions]
    };
    this.cellCount = validateSplatMeasurementGrid(id, this.grid);
    this.scene = captureSplatMeasurementScene(id, 'scene', scene);
    if (comparisonScene !== undefined) {
      this.comparisonScene = captureSplatMeasurementScene(id, 'comparisonScene', comparisonScene);
    }
    this.minimumIsovalue = getSplatMeasurementDensityFloor(
      Math.max(this.scene.rowCount, this.comparisonScene?.rowCount ?? 0)
    );
    const initialValues = packSplatMeasurementParameters(
      id,
      {supportSigma, isovalue},
      this.grid,
      this.minimumIsovalue
    );
    if (parameters !== undefined) {
      validatePackedPort(
        id,
        'parameters',
        parameters,
        'float32',
        GPU_SPLAT_MEASUREMENT_PARAMETER_LENGTH
      );
    }
    this.parameterValues = parameters ?? initialValues;

    validateCapacity(
      id,
      'maximumTriangles',
      maximumTriangles,
      1,
      SPLAT_MEASUREMENT_MAXIMUM_TRIANGLES
    );
    validateCapacity(
      id,
      'maximumVisitedNodes',
      maximumVisitedNodes,
      1,
      SPLAT_MEASUREMENT_MAXIMUM_VISITED_NODES
    );
    validateCapacity(
      id,
      'maximumReachCells',
      maximumReachCells,
      1,
      GPU_SPLAT_MAXIMUM_VOXEL_REACH_CELLS
    );
    const [columns, rows, layers] = this.grid.dimensions;
    this.triangleCapacity = Math.min(
      maximumTriangles,
      5 * (columns - 1) * (rows - 1) * (layers - 1)
    );
    this.leafCapacity = 2 ** Math.ceil(Math.log2(this.triangleCapacity));
    this.maximumVisitedNodes = Math.min(maximumVisitedNodes, 2 * this.leafCapacity - 1);
    this.maximumReachCells = maximumReachCells;

    this.queries = snapshotQueries(id, queries);
    this.queryCount = getQueryLength(this.queries);

    validateRequirement(id, output != null, 'output must be given');
    const destinations = captureConstructionFields(output, [
      'surfaceArea',
      'queries',
      'comparison',
      'signedDistanceField',
      'status'
    ]);
    validateRequirement(
      id,
      (this.queries !== undefined) === (destinations.queries !== undefined),
      'queries and output.queries must be supplied together'
    );
    validateRequirement(
      id,
      (this.comparisonScene !== undefined) === (destinations.comparison !== undefined),
      'comparisonScene and output.comparison must be supplied together'
    );
    validateRequirement(
      id,
      destinations.surfaceArea !== undefined ||
        destinations.queries !== undefined ||
        destinations.comparison !== undefined ||
        destinations.signedDistanceField !== undefined,
      'output must give at least one of surfaceArea, queries, comparison or signedDistanceField'
    );

    const writable: Record<string, GraphDataView> = {};
    const {surfaceArea} = destinations;
    if (surfaceArea !== undefined) {
      validatePackedPort(id, 'output.surfaceArea', surfaceArea, 'float32', 1);
      writable['output.surfaceArea'] = surfaceArea;
    }
    validateSplatWritableStatus(id, destinations.status, STATUS_FIELDS);
    const status = captureConstructionFields(destinations.status, STATUS_FIELDS);
    const statusViews: Record<string, GraphDataView> = {};
    for (const field of STATUS_FIELDS) {
      const view = status[field];
      if (field === 'invalidParameters' && view === undefined) continue;
      validateRequirement(id, view != null, `output.status.${field} must be given`);
      validatePackedPort(id, `output.status.${field}`, view, 'uint32', 1);
      statusViews[`output.status.${field}`] = view;
    }
    Object.assign(writable, statusViews);
    this.output = {
      surfaceArea,
      queries: captureDistanceOutput(
        id,
        'output.queries',
        destinations.queries,
        this.queryCount,
        writable
      ),
      comparison: captureDistanceOutput(
        id,
        'output.comparison',
        destinations.comparison,
        1,
        writable
      ),
      signedDistanceField: captureDistanceOutput(
        id,
        'output.signedDistanceField',
        destinations.signedDistanceField,
        this.cellCount,
        writable
      ),
      status
    };

    const inputs: Record<string, GraphDataView | undefined> = {parameters};
    const sceneOwnership: Record<string, GraphDataView | undefined> = {};
    for (const [name, plan] of [
      ['scene', this.scene],
      ['comparisonScene', this.comparisonScene]
    ] as const) {
      if (!plan) continue;
      if (plan.kind === 'packed') {
        addSceneViews(name, plan.scene, sceneOwnership, inputs);
      } else {
        for (const [pageIndex, page] of plan.pages.entries()) {
          const path = `${name}.pages[${pageIndex}]`;
          addSceneViews(`${path}.scene`, page.scene, sceneOwnership, inputs);
          inputs[`${path}.ownershipMask`] = page.ownershipMask;
        }
      }
    }
    switch (this.queries?.kind) {
      case 'point':
        inputs['queries.positions'] = this.queries.positions;
        break;
      case 'segment':
        inputs['queries.starts'] = this.queries.starts;
        inputs['queries.ends'] = this.queries.ends;
        break;
      case 'plane':
        inputs['queries.origins'] = this.queries.origins;
        inputs['queries.normals'] = this.queries.normals;
        break;
    }
    validateGraphOutputsDisjointFromInputs(id, writable, {...inputs, ...sceneOwnership});
    validateDisjointWritableViews(id, writable, {separateDispatches: true});
    validateDisjointWritableViews(id, statusViews);
    for (const name of ['queries', 'comparison', 'signedDistanceField'] as const) {
      const port = this.output[name];
      if (!port || port.distance.length === 0) continue;
      validateDisjointWritableViews(id, {
        [`output.${name}.distance`]: port.distance,
        [`output.${name}.validity`]: port.validity
      });
    }
    this.ownershipViews = Object.values({...inputs, ...sceneOwnership, ...writable});
    this.bindings = {...inputs, ...writable};

    // Voxelization (4), marching cubes (11), and status accumulation (1) per surface.
    // A BVH needs at most one leaf pass and one pass per internal level, plus bounds generation.
    // Each packed reduction takes at most three 256-way levels and one publication pass.
    // Localizability preflight adds a mask/flag pass and up to four reduction passes.
    const surfaceNodes = 21;
    const hierarchyNodes = 2 + Math.log2(this.leafCapacity);
    const reductionNodes = 4;
    this.estimatedCommandNodeCount =
      4 +
      surfaceNodes +
      (this.output.surfaceArea ? 1 + reductionNodes : 0) +
      (this.queryCount > 0 || this.output.signedDistanceField ? hierarchyNodes : 0) +
      (this.queryCount > 0 ? 3 + 2 * reductionNodes : 0) +
      (this.output.signedDistanceField ? 3 + reductionNodes : 0) +
      (this.comparisonScene ? surfaceNodes + hierarchyNodes + 4 + 2 * reductionNodes : 0) +
      this.scene.stagingCommandNodeCount +
      (this.comparisonScene?.stagingCommandNodeCount ?? 0);
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  /** Declares GPU work and graph-owned intermediates. */
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    validateGraphViewsBelongToGraph(this.id, graph, this.ownershipViews);
    validateGraphChunkBindingRanges(
      graph,
      this.id,
      Object.fromEntries(
        Object.entries(this.bindings).filter(([, view]) => view && view.length > 0)
      )
    );
    for (const [name, plan] of [
      ['scene', this.scene],
      ['comparisonScene', this.comparisonScene]
    ] as const) {
      if (plan?.kind !== 'paged') continue;
      const stagingBytes = getSplatMeasurementStagingByteLength(plan);
      validateCapacity(
        this.id,
        `${name}.pages staging allocation byteLength`,
        stagingBytes,
        0,
        graph.device.limits.maxBufferSize,
        'device maxBufferSize'
      );
      validateGPUStorageBindingByteLength(
        graph.device,
        this.id,
        `${name}.pages staging`,
        stagingBytes,
        'reduce the total page row count'
      );
    }
    const scratchBytes = Math.max(
      this.cellCount * 12,
      this.triangleCapacity * 36,
      (2 * this.leafCapacity - 1) * 12,
      this.queryCount * 4,
      this.scene.rowCount * 4,
      (this.comparisonScene?.rowCount ?? 0) * 4
    );
    validateCapacity(
      this.id,
      'measurement scratch allocation byteLength',
      scratchBytes,
      0,
      graph.device.limits.maxBufferSize,
      'device maxBufferSize'
    );
    validateGPUStorageBindingByteLength(
      graph.device,
      this.id,
      'measurement scratch',
      scratchBytes,
      'reduce grid.dimensions, maximumTriangles, scene rows or query count'
    );
    return getSplatMeasurementNodes(graph, {
      id: this.id,
      scene: this.scene,
      comparisonScene: this.comparisonScene,
      queries: this.queries,
      queryCount: this.queryCount,
      grid: this.grid,
      cellCount: this.cellCount,
      triangleCapacity: this.triangleCapacity,
      leafCapacity: this.leafCapacity,
      maximumReachCells: this.maximumReachCells,
      maximumVisitedNodes: this.maximumVisitedNodes,
      minimumIsovalue: this.minimumIsovalue,
      parameterValues: this.parameterValues,
      output: this.output
    });
  }
}

function validatePackedPort(
  id: string,
  name: string,
  view: GraphDataView | undefined,
  format: 'float32' | 'uint32' | 'float32x3',
  length?: number
): void {
  validateRequirement(id, view != null, `${name} must be given`);
  validateSinglePackedView(view, [format], `${id} ${name}`);
  if (length !== undefined) validateViewLength(id, name, view, length);
}

function addSceneViews(
  name: string,
  scene: GPUSplatScene,
  ownership: Record<string, GraphDataView | undefined>,
  bindings: Record<string, GraphDataView | undefined>
): void {
  for (const [column, view] of Object.entries(scene)) ownership[`${name}.${column}`] = view;
  for (const column of SCATTER_FIELDS) bindings[`${name}.${column}`] = scene[column];
}

function snapshotQueries(
  id: string,
  queries?: GPUSplatMeasurementQueries
): GPUSplatMeasurementQueries | undefined {
  if (queries === undefined) return undefined;
  validateRequirement(id, queries != null, 'queries must specify point, segment or plane geometry');
  const {kind} = captureConstructionFields(queries, ['kind']);
  switch (kind) {
    case 'point': {
      const {positions} = captureConstructionFields(
        queries as Extract<GPUSplatMeasurementQueries, {kind: 'point'}>,
        ['positions']
      );
      validatePackedPort(id, 'queries.positions', positions, 'float32x3');
      validateMaximumCount(
        id,
        'queries row count',
        positions.length,
        SPLAT_MEASUREMENT_MAXIMUM_QUERIES
      );
      return {kind, positions};
    }
    case 'segment': {
      const {starts, ends} = captureConstructionFields(
        queries as Extract<GPUSplatMeasurementQueries, {kind: 'segment'}>,
        ['starts', 'ends']
      );
      validatePackedPort(id, 'queries.starts', starts, 'float32x3');
      validatePackedPort(id, 'queries.ends', ends, 'float32x3', starts.length);
      validateMaximumCount(
        id,
        'queries row count',
        starts.length,
        SPLAT_MEASUREMENT_MAXIMUM_QUERIES
      );
      return {kind, starts, ends};
    }
    case 'plane': {
      const {origins, normals} = captureConstructionFields(
        queries as Extract<GPUSplatMeasurementQueries, {kind: 'plane'}>,
        ['origins', 'normals']
      );
      validatePackedPort(id, 'queries.origins', origins, 'float32x3');
      validatePackedPort(id, 'queries.normals', normals, 'float32x3', origins.length);
      validateMaximumCount(
        id,
        'queries row count',
        origins.length,
        SPLAT_MEASUREMENT_MAXIMUM_QUERIES
      );
      return {kind, origins, normals};
    }
    default:
      validateRequirement(id, false, "queries.kind must be 'point', 'segment' or 'plane'");
      return undefined;
  }
}

function getQueryLength(queries?: GPUSplatMeasurementQueries): number {
  switch (queries?.kind) {
    case 'point':
      return queries.positions.length;
    case 'segment':
      return queries.starts.length;
    case 'plane':
      return queries.origins.length;
    default:
      return 0;
  }
}

function captureDistanceOutput(
  id: string,
  name: string,
  port: GPUSplatMeasurementDistanceOutput | undefined,
  length: number,
  writable: Record<string, GraphDataView>
): GPUSplatMeasurementDistanceOutput | undefined {
  if (port === undefined) return undefined;
  validateRequirement(id, port != null, `${name} must give distance and validity`);
  const {distance, validity} = captureConstructionFields(port, ['distance', 'validity']);
  validatePackedPort(id, `${name}.distance`, distance, 'float32', length);
  validatePackedPort(id, `${name}.validity`, validity, 'uint32', length);
  writable[`${name}.distance`] = distance;
  writable[`${name}.validity`] = validity;
  return {distance, validity};
}
