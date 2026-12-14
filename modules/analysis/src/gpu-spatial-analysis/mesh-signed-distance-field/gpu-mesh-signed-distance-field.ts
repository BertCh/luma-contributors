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
import {createGPUSpatialFrameFromCRS} from '../../analysis-core/contracts/spatial-frame-crs';
import type {
  GPUCompletenessStatusPort,
  GPUIterationStatusPort,
  GPUUncertaintyStatusPort
} from '../../analysis-core/contracts/status';
import {getCoreDefaultBuffer} from '../../analysis-core/graph-support/buffer-identity';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGraphViewsBelongToGraph,
  validateRequirement,
  validateSinglePackedView,
  validateStatusFields,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  GPU_WINDING_NUMBER_MAXIMUM_MESH_POSITION_COUNT,
  GPU_WINDING_NUMBER_MAXIMUM_PRIMITIVE_COUNT,
  GPU_WINDING_NUMBER_MAXIMUM_TILE_BUDGET,
  GPU_WINDING_NUMBER_TILE_SIZE
} from '../winding-number/winding-number-parameters';
import {validateRasterStorageBindings} from '../../raster-analysis/raster-grid/raster-storage-preflight';
import {createMeshSignedDistanceFieldNodes} from './mesh-signed-distance-field-kernels';
import {
  captureMeshFieldGrid,
  getMeshFieldDistanceIterationLimit,
  GPU_MESH_SIGNED_DISTANCE_FIELD_MAXIMUM_PAIR_COUNT,
  GPU_MESH_SIGNED_DISTANCE_FIELD_PARAMETER_LENGTH,
  type GPUMeshSignedDistanceFieldGrid,
  type GPUMeshSignedDistanceFieldSearchOptions
} from './mesh-signed-distance-field-parameters';

const MESH_FIELD_STATUS_FIELDS = [
  'complete',
  'unresolvedCount',
  'iterationCount',
  'converged',
  'iterationLimitReached'
] as const;

// One packed u32 reduction of at most 65,536 flags takes at most two levels plus finalization.
const MESH_FIELD_REDUCTION_NODE_ALLOWANCE = 3;

export type GPUMeshSignedDistanceFieldStatus = Readonly<
  Required<
    GPUCompletenessStatusPort &
      GPUIterationStatusPort &
      Pick<GPUUncertaintyStatusPort, 'unresolvedCount'>
  >
>;

/** Caller-owned packed views, one row per grid sample except the scalar status views. */
export type GPUMeshSignedDistanceFieldOutput = {
  /** Negative inside, positive outside, positive zero for certified surface points, NaN otherwise. */
  distances: GraphDataView<'float32'>;
  /** Best magnitude found, including on a budget exit, or NaN when empty or invalid. */
  unsignedDistances: GraphDataView<'float32'>;
  /** Signed winding for the processed prefix, NaN on a detected surface or on winding failure. */
  windingNumber: GraphDataView<'float32'>;
  /** One when the signed distance is usable, including a zero on the mesh. */
  validity: GraphDataView<'uint32'>;
  /**
   * complete certifies the entire signed field, or a valid grid with empty geometry.
   * unresolvedCount counts missing signed samples, excluding well-formed empty geometry.
   * iterationCount counts winding tiles. converged and iterationLimitReached also account for
   * unfinished indexed distance queries when distanceSearch is supplied.
   */
  status: GPUMeshSignedDistanceFieldStatus;
};

export type GPUMeshSignedDistanceFieldProps = {
  /** Prefix for graph resources and nodes. Defaults to 'mesh-signed-distance-field'. */
  id?: string;
  /** Shared local Cartesian frame with equal linear units. An explicit CRS needs known linear units or linear metadata. */
  spatialContext?: GPUSpatialContext;
  grid: GPUMeshSignedDistanceFieldGrid;
  /** Packed XYZ in grid units. Referenced coordinates must be finite and within ±2^40. */
  positions: GraphDataView<'float32x3'>;
  /** Packed triplets of position row indices. Outward faces contribute positive winding. */
  triangles: GraphDataView<'uint32x3'>;
  /** Tile budget in [0, 256]. Each tile visits up to 64 triangles. Defaults to 256. */
  maximumIterations?: number;
  /** Supply to index unsigned distance over the same triangle prefix used by winding. */
  distanceSearch?: GPUMeshSignedDistanceFieldSearchOptions;
  /** Enable cancellation checks for face and segment distance and the lower winding band edge. */
  robustNumerics?: boolean;
  output: GPUMeshSignedDistanceFieldOutput;
};

/**
 * Reference-tier Euclidean distance to indexed triangles on a dense, axis-aligned metric grid
 * in x-fastest, then y, then z order. A degenerate triangle contributes its segments or point
 * to the distance and zero to winding. Distances describe the input triangles at float32
 * precision. Supply a local origin and avoid subnormal geometric detail.
 *
 * Sign uses GPUWindingNumber on the identical grid samples. With a complete traversal, a
 * certified surface zero is usable independently of winding. Elsewhere, winding in the
 * inclusive tolerance band around 0.5 leaves sign unresolved. Winding outside the band classifies the
 * point by the signed 0.5 threshold; this is a geometric rule for the supplied orientation,
 * with no watertightness or orientation certificate. A short budget preserves prefix
 * magnitudes and winding while withholding all signed rows. With distanceSearch, a cell whose
 * tree walk exhausts its budget also withholds its signed distance and retains its best magnitude
 * if one was found. The tree refits on replay and performs best with spatially grouped triangles.
 * A subnormal raw origin or tolerance makes that frame no-data. A subnormal constructed
 * coordinate or an uncertified zero distance leaves the affected cell unresolved.
 * Both traversal modes use the same selected distance and winding-band predicates. Compatibility
 * numerics are the default and preserve the original exhaustive field words. The indexed result can
 * differ if a pruned triangle's legacy distance fell below the geometric box bound.
 *
 * Compile-time: ID, spatial context, grid dimensions and sample location, maximumIterations,
 * distanceSearch, robustNumerics, and view identities/layouts. Per-frame: origin, spacing, windingTolerance,
 * positions and indices. All outputs and status are rewritten on each submission.
 */
export class GPUMeshSignedDistanceField implements GPUCommandNodeProducer {
  readonly id: string;
  readonly spatialContext: GPUSpatialContext;
  readonly cellCount: number;
  readonly estimatedCommandNodeCount: number;
  private readonly grid: GPUMeshSignedDistanceFieldGrid;
  private readonly inputs: Readonly<
    Pick<GPUMeshSignedDistanceFieldProps, 'positions' | 'triangles'>
  >;
  private readonly output: Readonly<GPUMeshSignedDistanceFieldOutput>;
  private readonly tileCount: number;
  private readonly robustNumerics: boolean;
  private readonly distanceSearch?: Readonly<{
    triangleCount: number;
    leafCapacity: number;
    maximumIterations: number;
  }>;

  constructor(props: GPUMeshSignedDistanceFieldProps) {
    const captured = captureConstructionFields(props, [
      'id',
      'spatialContext',
      'grid',
      'positions',
      'triangles',
      'maximumIterations',
      'distanceSearch',
      'robustNumerics',
      'output'
    ]);
    const id = captured.id ?? 'mesh-signed-distance-field';
    this.id = id;
    this.spatialContext = resolveGPUSpatialContext(
      `${id} spatialContext`,
      captured.spatialContext,
      {
        coordinateSpaces: ['planar'],
        metrics: ['native'],
        units: ['native', 'meters'],
        measure: 'distance'
      }
    );
    // The winding stage also checks a supplied CRS independently of its caller-defined unit.
    const coordinateReferenceSystem = this.spatialContext.frame?.crs;
    if (coordinateReferenceSystem !== undefined) {
      const frame = createGPUSpatialFrameFromCRS(coordinateReferenceSystem);
      validateRequirement(
        id,
        frame.unit?.degreesPerUnit === undefined &&
          !['EPSG:4258', 'EPSG:4267', 'EPSG:4269', 'EPSG:4979'].includes(frame.id),
        'spatialContext.frame.crs must identify Cartesian coordinates'
      );
      const metersPerUnit = (frame.unit ?? this.spatialContext.frame?.unit)?.metersPerUnit;
      validateRequirement(
        id,
        metersPerUnit !== undefined && Number.isFinite(metersPerUnit) && metersPerUnit > 0,
        'spatialContext.frame.crs must resolve to linear units or supply a positive finite frame.unit.metersPerUnit'
      );
    }
    const {dimensions, sampleLocation, cellCount} = captureMeshFieldGrid(id, captured.grid);
    const {parameters} = captureConstructionFields(captured.grid, ['parameters']);
    this.grid = Object.freeze({dimensions, sampleLocation, parameters});
    this.cellCount = cellCount;

    const {positions, triangles} = captured;
    this.inputs = Object.freeze({positions, triangles});
    validateSinglePackedView(parameters, ['float32'], `${id} grid.parameters`, id);
    validateViewLength(
      id,
      'grid.parameters',
      parameters,
      GPU_MESH_SIGNED_DISTANCE_FIELD_PARAMETER_LENGTH
    );
    validateSinglePackedView(positions, ['float32x3'], `${id} positions`, id);
    validateSinglePackedView(triangles, ['uint32x3'], `${id} triangles`, id);
    validateCapacity(
      id,
      'triangles.length',
      triangles.length,
      0,
      GPU_WINDING_NUMBER_MAXIMUM_PRIMITIVE_COUNT
    );
    validateCapacity(
      id,
      'positions.length',
      positions.length,
      triangles.length > 0 ? 1 : 0,
      GPU_WINDING_NUMBER_MAXIMUM_MESH_POSITION_COUNT
    );

    const maximumIterations =
      captured.maximumIterations === undefined
        ? GPU_WINDING_NUMBER_MAXIMUM_TILE_BUDGET
        : captured.maximumIterations;
    validateCapacity(
      id,
      'maximumIterations',
      maximumIterations,
      0,
      GPU_WINDING_NUMBER_MAXIMUM_TILE_BUDGET
    );
    this.tileCount = Math.min(
      maximumIterations,
      Math.ceil(triangles.length / GPU_WINDING_NUMBER_TILE_SIZE)
    );
    const processedTriangleCount = Math.min(
      triangles.length,
      this.tileCount * GPU_WINDING_NUMBER_TILE_SIZE
    );
    validateCapacity(
      id,
      'grid cellCount × processed triangles.length (set a lower maximumIterations or reduce inputs)',
      cellCount * processedTriangleCount,
      0,
      GPU_MESH_SIGNED_DISTANCE_FIELD_MAXIMUM_PAIR_COUNT
    );
    const distanceIterationLimit = getMeshFieldDistanceIterationLimit(id, captured.distanceSearch);
    this.robustNumerics = resolveMeshFieldRobustNumerics(id, captured.robustNumerics);
    if (distanceIterationLimit !== undefined && processedTriangleCount > 0) {
      const leafCapacity = 2 ** Math.ceil(Math.log2(processedTriangleCount));
      this.distanceSearch = Object.freeze({
        triangleCount: processedTriangleCount,
        leafCapacity,
        maximumIterations: Math.min(distanceIterationLimit, 2 * leafCapacity - 1)
      });
    }

    validateRequirement(id, captured.output != null, 'output must supply caller-owned views');
    const output = captureConstructionFields(captured.output, [
      'distances',
      'unsignedDistances',
      'windingNumber',
      'validity',
      'status'
    ]);
    const status = captureMeshFieldStatus(id, output.status);
    this.output = Object.freeze({...output, status});
    const outputViews = this.getOutputViews();
    for (const [name, view] of [
      ['output.distances', output.distances],
      ['output.unsignedDistances', output.unsignedDistances],
      ['output.windingNumber', output.windingNumber]
    ] as const) {
      validateSinglePackedView(view, ['float32'], `${id} ${name}`, id);
      validateViewLength(id, name, view, cellCount);
    }
    validateSinglePackedView(output.validity, ['uint32'], `${id} output.validity`, id);
    validateViewLength(id, 'output.validity', output.validity, cellCount);
    for (const name of MESH_FIELD_STATUS_FIELDS) {
      validateSinglePackedView(status[name], ['uint32'], `${id} output.status.${name}`, id);
      validateViewLength(id, `output.status.${name}`, status[name], 1);
    }
    // The graph checks aliases introduced by encode-time overrides as well.
    const inputBuffers = new Map<object, string>();
    for (const [name, view] of Object.entries(this.getInputViews())) {
      inputBuffers.set(getMeshFieldBufferIdentity(view), name);
    }
    const writableBuffers = new Map<object, string>();
    for (const [name, view] of Object.entries(outputViews)) {
      const identity = getMeshFieldBufferIdentity(view);
      const input = inputBuffers.get(identity);
      validateRequirement(
        id,
        input === undefined,
        `outputs must not share buffers with inputs: ${name} conflicts with ${input}`
      );
      const previous = writableBuffers.get(identity);
      validateRequirement(
        id,
        previous === undefined,
        `${name} must use a buffer distinct from ${previous}`
      );
      writableBuffers.set(identity, name);
    }

    // Indexed distance adds triangle bounds, one published BVH command per level, and a query.
    const distanceNodeCount = this.distanceSearch
      ? 3 + Math.log2(this.distanceSearch.leafCapacity)
      : this.tileCount;
    // Grid queries, winding initialization/publication/status, field publication and completion.
    this.estimatedCommandNodeCount =
      this.tileCount + distanceNodeCount + 6 + MESH_FIELD_REDUCTION_NODE_ALLOWANCE;
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {
      id,
      cellCount,
      grid,
      inputs,
      output,
      spatialContext,
      tileCount,
      distanceSearch,
      robustNumerics
    } = this;
    const views = [...Object.values(this.getInputViews()), ...Object.values(this.getOutputViews())];
    validateGraphViewsBelongToGraph(id, graph, views);
    validateRasterStorageBindings(
      graph,
      id,
      tileCount > 0 ? views : [grid.parameters, ...Object.values(this.getOutputViews())],
      {
        'grid queries': cellCount * 12,
        'minimum distance': cellCount * (distanceSearch ? 8 : 4),
        'winding classification and accumulation (each)': cellCount * 4,
        'unresolved flags': cellCount * 4,
        ...(distanceSearch && {
          'triangle bounds (each)': distanceSearch.triangleCount * 12,
          'distance BVH node bounds (each)': (2 * distanceSearch.leafCapacity - 1) * 12,
          'distance BVH child pairs': (2 * distanceSearch.leafCapacity - 1) * 8,
          'distance BVH leaf IDs': distanceSearch.leafCapacity * 4,
          'distance traversal state': 8
        })
      }
    );
    return createMeshSignedDistanceFieldNodes(graph, {
      id,
      cellCount,
      grid,
      ...inputs,
      output,
      spatialContext,
      tileCount,
      distanceSearch,
      robustNumerics
    });
  }

  private getInputViews() {
    return {...this.inputs, 'grid.parameters': this.grid.parameters};
  }

  private getOutputViews() {
    const {distances, unsignedDistances, windingNumber, validity, status} = this.output;
    return {
      'output.distances': distances,
      'output.unsignedDistances': unsignedDistances,
      'output.windingNumber': windingNumber,
      'output.validity': validity,
      'output.status.complete': status.complete,
      'output.status.unresolvedCount': status.unresolvedCount,
      'output.status.iterationCount': status.iterationCount,
      'output.status.converged': status.converged,
      'output.status.iterationLimitReached': status.iterationLimitReached
    };
  }
}

/** Resolves the compile-time numerical policy shared by the producer and graph operation. @internal */
export function resolveMeshFieldRobustNumerics(id: string, value: boolean | undefined): boolean {
  validateRequirement(
    id,
    value === undefined || typeof value === 'boolean',
    'robustNumerics must be true or false'
  );
  return value === true;
}

function getMeshFieldBufferIdentity(view: GraphDataView): object {
  const defaultBuffer = view.buffer.defaultBuffer;
  if (!defaultBuffer) return view.buffer;
  const buffer = getCoreDefaultBuffer(defaultBuffer);
  const {handle} = buffer;
  return (typeof handle === 'object' && handle !== null) || typeof handle === 'function'
    ? handle
    : buffer;
}

/** Captures status views or operation value names without reading unrecognized getters. @internal */
export function captureMeshFieldStatus<Value>(
  id: string,
  status: Readonly<Record<(typeof MESH_FIELD_STATUS_FIELDS)[number], Value>>
) {
  validateRequirement(
    id,
    status !== null && typeof status === 'object',
    'output.status must supply scalar destinations'
  );
  validateStatusFields(
    id,
    status,
    MESH_FIELD_STATUS_FIELDS,
    name =>
      `output.status.${String(name)} is unsupported; use ${MESH_FIELD_STATUS_FIELDS.join(', ')}`
  );
  return captureConstructionFields(status, MESH_FIELD_STATUS_FIELDS);
}
