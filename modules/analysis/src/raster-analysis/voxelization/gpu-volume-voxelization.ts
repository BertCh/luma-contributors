// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPUVectorFormat} from '@luma.gl/graph/api';
import {
  resolveGPUSpatialContext,
  type GPUCandidateStatusPort,
  type GPUCompletenessStatusPort,
  type GPUInvalidStatusPort,
  type GPUSpatialContext
} from '../../analysis-core/contracts/index';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateMaximumCount,
  validateOption,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength,
  validateWritableBuffersDisjointFromReadOnly
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {validateDisjointWritableViews} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {validateRasterStorageBindings} from '../raster-grid/raster-storage-preflight';
import {validateRasterWritableDispatches} from '../raster-grid/raster-view-validation';
import {
  getOccupiedVolumeRegionNodes,
  prepareOccupiedVolumeRegions,
  type GPUOccupiedVolumeRegionsOutput
} from './occupied-volume-regions';
import {createVolumeExtrusionNodes} from './voxelization-extrusion-nodes';
import {createVolumeDiagnostics, createVolumeStatusNode} from './voxelization-kernels';
import {createVolumeMeshNodes, getVolumeTriangleCount} from './voxelization-mesh-nodes';
import {createVolumePointNodes} from './voxelization-point-nodes';
import {
  GPU_VOLUME_VOXELIZATION_MAXIMUM_AXIS_CELLS,
  GPU_VOLUME_VOXELIZATION_MAXIMUM_CANDIDATES,
  GPU_VOLUME_VOXELIZATION_MAXIMUM_CROSSINGS,
  GPU_VOLUME_VOXELIZATION_MAXIMUM_FEATURES,
  GPU_VOLUME_VOXELIZATION_MAXIMUM_GEOMETRY_ROWS,
  GPU_VOLUME_VOXELIZATION_MAXIMUM_VOLUME_BYTES,
  type GPUVolumeVoxelizationGrid
} from './voxelization-parameters';

const STATUS_FIELDS = ['invalidCount', 'candidateOverflow', 'complete'] as const;

// GPUPolygonRasterization can declare two radix sorts, two scans and their setup kernels.
// Each sort has at most eight digits at 32 bits and the scans are hierarchical under our row caps.
const FOOTPRINT_COMMAND_NODE_ALLOWANCE = 512;
// The mesh calls one uint64 and at most one uint32 scan, both under the row and volume caps.
const MESH_SCAN_COMMAND_NODE_ALLOWANCE = 32;

export type GPUVolumeVoxelizationExtrudedPolygons = {
  kind: 'extruded-polygons';
  /** GeoArrow polygon positions. Rings close implicitly. */
  positions: GraphDataView<'float32x2'>;
  /** Feature-to-polygon, polygon-to-ring, and ring-to-vertex offsets, starting at zero. */
  featureOffsets: GraphDataView<'uint32'>;
  polygonOffsets: GraphDataView<'uint32'>;
  ringOffsets: GraphDataView<'uint32'>;
  /** One [base, top) in scene units per feature (all of its polygons share the interval). */
  heightRanges: GraphDataView<'float32x2'>;
  /** Maximum edge/row crossings for any one feature. */
  crossingCapacity: number;
};

export type GPUVolumeVoxelizationTriangleMesh = {
  kind: 'mesh';
  /** Surface uses closed voxel boxes. Solid samples voxel-center parity along +z. */
  mode: 'surface' | 'solid';
  positions: GraphDataView<'float32x3'>;
  /** Optional uint32 triples. When omitted, each three consecutive positions form a triangle. */
  indices?: GraphDataView<'uint32x3'>;
  /** Maximum clipped AABB candidate voxels (surface) or XY columns (solid), summed over triangles. */
  candidateCapacity: number;
};

export type GPUVolumeVoxelizationPointCloud = {
  kind: 'points';
  positions: GraphDataView<'float32x3'>;
};

export type GPUVolumeVoxelizationStatus = Required<
  GPUInvalidStatusPort & GPUCandidateStatusPort & GPUCompletenessStatusPort
>;

export type GPUVolumeVoxelizationOutput = {
  /** Packed uint32 bits, low bit first, with unused tail bits zero. */
  occupancy: GraphDataView<'uint32'>;
  /** One uint32 per voxel, a point count for points and 0 or 1 for meshes and extrusions. */
  density: GraphDataView<'uint32'>;
  /** One uint32 row per field. See the contributor for route-specific meanings. */
  status: GPUVolumeVoxelizationStatus;
  /** Optional components of nonzero density. Check volume completeness and region status together. */
  regions?: GPUOccupiedVolumeRegionsOutput;
};

export type GPUVolumeVoxelizationProps = {
  id?: string;
  spatialContext?: GPUSpatialContext;
  grid: GPUVolumeVoxelizationGrid;
  input:
    | GPUVolumeVoxelizationExtrudedPolygons
    | GPUVolumeVoxelizationTriangleMesh
    | GPUVolumeVoxelizationPointCloud;
  output: GPUVolumeVoxelizationOutput;
};

/**
 * Voxelizes local Cartesian geometry on a cubic, axis-aligned grid. Both volumes use
 * x + width * (y + height * z). Points use half-open cells. Extruded polygons reuse
 * GPUPolygonRasterization's XY center coverage (including holes) and union features whose
 * [base, top) contains the Z center. Mesh surface includes face, edge and vertex contact.
 * Solid is a center-sampled +z parity classification, including crossings above the grid.
 * It assumes a watertight mesh without duplicated faces. Open meshes produce their literal
 * ray parity, potentially filling exterior cells. Mesh watertightness, ring self-intersections,
 * and invalid ring nesting are not certified.
 *
 * Invalid mesh triangles, points and feature height ranges are skipped. An unsafe polygon
 * offset or XY position suppresses the whole polygon volume. invalidCount counts rejected
 * triangles, points, height intervals, offset rows and XY vertices as applicable. A bad grid
 * placement clears the volumes and complete. candidateOverflow clears both volumes when the
 * crossing or mesh candidate budget is exceeded. complete marks a result without detected
 * invalid rows, placement failures or budget exhaustion under the stated geometry assumptions.
 *
 * Per-frame: all view data, including grid origin and voxel size in grid.parameters.
 * Compile-time: ID, spatial context, grid dimensions, route, budgets, and view identities/shapes.
 * Surface overlap compares the original float32 vertices against grid planes in scene units.
 * Translated footprints refine rasterizer boundary cells against the original vertices.
 * Use tile-local coordinates for solid parity, which classifies normalized float32 vertices.
 */
export class GPUVolumeVoxelization implements GPUCommandNodeProducer {
  readonly id: string;
  readonly spatialContext: GPUSpatialContext;
  readonly cellCount: number;
  readonly estimatedCommandNodeCount: number;
  private readonly grid: GPUVolumeVoxelizationGrid;
  private readonly input: GPUVolumeVoxelizationProps['input'];
  private readonly output: GPUVolumeVoxelizationOutput;
  private readonly regions: ReturnType<typeof prepareOccupiedVolumeRegions>;
  private readonly views: Readonly<Record<string, GraphDataView | undefined>>;

  constructor(props: GPUVolumeVoxelizationProps) {
    const captured = captureConstructionFields(props, [
      'id',
      'spatialContext',
      'grid',
      'input',
      'output'
    ]);
    const id = captured.id ?? 'volume-voxelization';
    this.id = id;
    this.spatialContext = resolveGPUSpatialContext(id, captured.spatialContext, {
      coordinateSpaces: ['planar'],
      metrics: ['none', 'native']
    });
    validateRequirement(id, captured.grid != null, 'grid must be given');
    const grid = captureConstructionFields(captured.grid, ['dimensions', 'parameters']);
    const dimensions = grid.dimensions;
    validateRequirement(id, dimensions?.length === 3, 'grid.dimensions must have exactly 3 axes');
    const snapshot = Object.freeze([dimensions[0], dimensions[1], dimensions[2]] as const);
    for (const [axis, size] of snapshot.entries()) {
      validateCapacity(
        id,
        `grid.dimensions[${axis}]`,
        size,
        1,
        GPU_VOLUME_VOXELIZATION_MAXIMUM_AXIS_CELLS,
        'GPU_VOLUME_VOXELIZATION_MAXIMUM_AXIS_CELLS'
      );
    }
    this.cellCount = snapshot[0] * snapshot[1] * snapshot[2];
    const wordCount = Math.ceil(this.cellCount / 32);
    validateMaximumCount(
      id,
      'grid volume bytes (occupancy and density)',
      4 * (this.cellCount + wordCount),
      GPU_VOLUME_VOXELIZATION_MAXIMUM_VOLUME_BYTES,
      'GPU_VOLUME_VOXELIZATION_MAXIMUM_VOLUME_BYTES'
    );
    validateVolumeView(id, 'grid.parameters', grid.parameters, 'float32', 4);
    this.grid = Object.freeze({dimensions: snapshot, parameters: grid.parameters});

    validateRequirement(id, captured.output != null, 'output must be given');
    const {regions, ...output} = captureConstructionFields(captured.output, [
      'occupancy',
      'density',
      'status',
      'regions'
    ]);
    validateRequirement(id, output.status != null, 'output.status must be given');
    const status = captureWritableStatusFields(id, output.status, STATUS_FIELDS);
    validateVolumeView(id, 'output.occupancy', output.occupancy, 'uint32', wordCount);
    validateVolumeView(id, 'output.density', output.density, 'uint32', this.cellCount);
    for (const name of STATUS_FIELDS) {
      validateVolumeView(id, `output.status.${name}`, status[name], 'uint32', 1);
    }
    this.output = Object.freeze({...output, status});

    this.input = captureVolumeInput(id, captured.input);
    const input = this.input;
    const inputViews = {
      'grid.parameters': grid.parameters,
      'input.positions': input.positions,
      ...(input.kind === 'mesh' ? {'input.indices': input.indices} : {}),
      ...(input.kind === 'extruded-polygons'
        ? {
            'input.featureOffsets': input.featureOffsets,
            'input.polygonOffsets': input.polygonOffsets,
            'input.ringOffsets': input.ringOffsets,
            'input.heightRanges': input.heightRanges
          }
        : {})
    };
    const outputViews = {
      'output.occupancy': output.occupancy,
      'output.density': output.density,
      'output.status.invalidCount': status.invalidCount,
      'output.status.candidateOverflow': status.candidateOverflow,
      'output.status.complete': status.complete
    };
    validateGraphOutputsDisjointFromInputs(id, outputViews, inputViews);
    validateDisjointWritableViews(id, outputViews);
    if (input.kind === 'points') {
      validateWritableBuffersDisjointFromReadOnly(
        id,
        {'output.occupancy': output.occupancy},
        {'output.density': output.density}
      );
    }
    validateRasterWritableDispatches(id, [], Object.values(outputViews), [
      {inputs: [], outputs: Object.values(status)},
      input.kind === 'points'
        ? {inputs: [output.density], outputs: [output.occupancy]}
        : {inputs: [], outputs: [output.occupancy, output.density]}
    ]);
    const sourceViews = {...inputViews, ...outputViews};
    this.regions = prepareOccupiedVolumeRegions(id, this.cellCount, regions, sourceViews);
    this.views = {...sourceViews, ...this.regions?.views};
    const volumeNodeCount =
      input.kind === 'extruded-polygons'
        ? 10 + input.heightRanges.length * (FOOTPRINT_COMMAND_NODE_ALLOWANCE + 13)
        : input.kind === 'mesh'
          ? 12 + MESH_SCAN_COMMAND_NODE_ALLOWANCE
          : 7;
    this.estimatedCommandNodeCount =
      volumeNodeCount + (this.regions?.estimatedCommandNodeCount ?? 0);
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, grid, input, output, cellCount} = this;
    const scratchByteLengths: Record<string, number> =
      input.kind === 'extruded-polygons'
        ? {
            normalizedFootprints: input.positions.length * 8,
            footprintOffsetPlanes:
              Math.max(
                input.featureOffsets.length,
                input.polygonOffsets.length,
                input.ringOffsets.length
              ) * 4,
            footprintZones: grid.dimensions[0] * grid.dimensions[1] * 4,
            footprintBoundary: grid.dimensions[0] * grid.dimensions[1] * 4,
            footprintCrossings: input.crossingCapacity * 4
          }
        : input.kind === 'mesh'
          ? {
              triangleBoxes: getVolumeTriangleCount(input) * 24,
              triangleVertices: getVolumeTriangleCount(input) * 36,
              triangleOffsets: (getVolumeTriangleCount(input) + 1) * 4,
              parityPlane: input.mode === 'solid' ? cellCount * 4 : 0
            }
          : input.positions.length === 0
            ? {}
            : {
                normalizedPoints: input.positions.length * 12,
                representativePositions: cellCount * 12
              };
    validateGraphViewsBelongToGraph(id, graph, Object.values(this.views));
    validateRasterStorageBindings(
      graph,
      id,
      Object.values(this.views).filter(view => view && view.length > 0),
      {...scratchByteLengths, diagnostics: 16}
    );
    const {diagnostics, reset} = createVolumeDiagnostics(graph, id, grid);
    const volumeNodes =
      input.kind === 'extruded-polygons'
        ? createVolumeExtrusionNodes(graph, id, grid, input, output, diagnostics)
        : input.kind === 'mesh'
          ? createVolumeMeshNodes(graph, id, grid, input, output, diagnostics)
          : createVolumePointNodes(graph, id, grid, input, output, diagnostics);
    return [
      reset,
      ...volumeNodes,
      createVolumeStatusNode(graph, id, diagnostics, output.status),
      ...getOccupiedVolumeRegionNodes(graph, id, grid.dimensions, output, this.regions)
    ];
  }
}

function validateVolumeView(
  id: string,
  path: string,
  view: GraphDataView,
  format: GPUVectorFormat,
  length?: number
): void {
  validateSinglePackedView(view, [format], `${id} ${path}`, id);
  if (length !== undefined) validateViewLength(id, path, view, length);
}

function captureVolumeInput(
  id: string,
  input: GPUVolumeVoxelizationProps['input']
): GPUVolumeVoxelizationProps['input'] {
  validateRequirement(id, input != null, 'input must be given');
  const {kind} = captureConstructionFields(input, ['kind']);
  validateOption(id, 'input.kind', kind, ['extruded-polygons', 'mesh', 'points']);
  if (kind === 'extruded-polygons') {
    const fields = captureConstructionFields(input as GPUVolumeVoxelizationExtrudedPolygons, [
      'positions',
      'featureOffsets',
      'polygonOffsets',
      'ringOffsets',
      'heightRanges',
      'crossingCapacity'
    ]);
    validateVolumeView(id, 'input.positions', fields.positions, 'float32x2');
    validateVolumeView(id, 'input.heightRanges', fields.heightRanges, 'float32x2');
    validateCapacity(
      id,
      'input.positions.length',
      fields.positions.length,
      3,
      GPU_VOLUME_VOXELIZATION_MAXIMUM_GEOMETRY_ROWS,
      'GPU_VOLUME_VOXELIZATION_MAXIMUM_GEOMETRY_ROWS'
    );
    validateCapacity(
      id,
      'input.heightRanges.length',
      fields.heightRanges.length,
      1,
      GPU_VOLUME_VOXELIZATION_MAXIMUM_FEATURES,
      'GPU_VOLUME_VOXELIZATION_MAXIMUM_FEATURES'
    );
    validateVolumeView(
      id,
      'input.featureOffsets',
      fields.featureOffsets,
      'uint32',
      fields.heightRanges.length + 1
    );
    for (const name of ['polygonOffsets', 'ringOffsets'] as const) {
      validateVolumeView(id, `input.${name}`, fields[name], 'uint32');
      validateCapacity(
        id,
        `input.${name}.length`,
        fields[name].length,
        2,
        GPU_VOLUME_VOXELIZATION_MAXIMUM_GEOMETRY_ROWS + 1,
        'GPU_VOLUME_VOXELIZATION_MAXIMUM_GEOMETRY_ROWS + 1'
      );
    }
    validateCapacity(
      id,
      'input.crossingCapacity',
      fields.crossingCapacity,
      2,
      GPU_VOLUME_VOXELIZATION_MAXIMUM_CROSSINGS,
      'GPU_VOLUME_VOXELIZATION_MAXIMUM_CROSSINGS'
    );
    return Object.freeze({kind, ...fields});
  }
  const {positions} = captureConstructionFields(
    input as GPUVolumeVoxelizationPointCloud | GPUVolumeVoxelizationTriangleMesh,
    ['positions']
  );
  validateVolumeView(id, 'input.positions', positions, 'float32x3');
  validateMaximumCount(
    id,
    'input.positions.length',
    positions.length,
    GPU_VOLUME_VOXELIZATION_MAXIMUM_GEOMETRY_ROWS,
    'GPU_VOLUME_VOXELIZATION_MAXIMUM_GEOMETRY_ROWS'
  );
  if (kind === 'points') return Object.freeze({kind, positions});

  const fields = captureConstructionFields(input as GPUVolumeVoxelizationTriangleMesh, [
    'mode',
    'indices',
    'candidateCapacity'
  ]);
  validateOption(id, 'input.mode', fields.mode, ['surface', 'solid']);
  if (fields.indices !== undefined) {
    validateVolumeView(id, 'input.indices', fields.indices, 'uint32x3');
    validateMaximumCount(
      id,
      'input.indices.length',
      fields.indices.length,
      GPU_VOLUME_VOXELIZATION_MAXIMUM_GEOMETRY_ROWS,
      'GPU_VOLUME_VOXELIZATION_MAXIMUM_GEOMETRY_ROWS'
    );
    validateRequirement(
      id,
      fields.indices.length === 0 || positions.length > 0,
      'input.positions must contain at least 1 row when input.indices is nonempty'
    );
  } else {
    validateRequirement(
      id,
      positions.length % 3 === 0,
      'input.positions must contain a multiple of 3 rows when input.indices is omitted'
    );
  }
  validateCapacity(
    id,
    'input.candidateCapacity',
    fields.candidateCapacity,
    0,
    GPU_VOLUME_VOXELIZATION_MAXIMUM_CANDIDATES,
    'GPU_VOLUME_VOXELIZATION_MAXIMUM_CANDIDATES'
  );
  return Object.freeze({kind, positions, ...fields});
}
