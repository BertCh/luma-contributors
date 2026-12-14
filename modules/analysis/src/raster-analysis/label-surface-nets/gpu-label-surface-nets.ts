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
import type {GPUGeneratedGeometryStatusPort} from '../../analysis-core/contracts/status';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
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
  getLabelSurfaceNetsNodes,
  getLabelSurfaceNetsReductionShapes
} from './label-surface-nets-nodes';
import {
  getLabelSurfaceNetsShape,
  GPU_LABEL_SURFACE_NETS_MAXIMUM_SMOOTHING_ITERATIONS,
  LABEL_SURFACE_NETS_ID,
  LABEL_SURFACE_NETS_MAXIMUM_MESH_ROWS,
  type GPULabelSurfaceNetsGrid
} from './label-surface-nets-parameters';

const VERTEX_STATUS_FIELDS = ['vertexCount', 'requiredVertexCount'] as const;
const TRIANGLE_STATUS_FIELDS = ['count', 'requiredCount', 'overflow', 'complete'] as const;
const SMOOTHING_STATUS_FIELDS = ['iterationCount', 'converged', 'iterationLimitReached'] as const;
const STATUS_FIELDS = [
  ...VERTEX_STATUS_FIELDS,
  ...TRIANGLE_STATUS_FIELDS,
  ...SMOOTHING_STATUS_FIELDS
] as const;

const UNSUPPORTED_GEOMETRY_STATUS_FIELDS = {
  approximation: true,
  candidateOverflow: true,
  invalidCount: true,
  requiredRingCount: true,
  ringCount: true,
  uncertainCount: true,
  unresolvedCount: true
} satisfies Record<
  Exclude<keyof GPUGeneratedGeometryStatusPort, (typeof STATUS_FIELDS)[number]>,
  true
>;

// A scan of fewer than 2^21 packed rows has at most three 256-way levels and two offset passes.
const MAXIMUM_SCAN_COMMAND_NODES = 5;

/** One-row packed uint32 destinations for the mesh counts and smoothing diagnostics. */
export type GPULabelSurfaceNetsStatus = Required<
  Pick<GPUGeneratedGeometryStatusPort, (typeof STATUS_FIELDS)[number]>
>;

/** Caller-owned packed mesh. Only prefixes published in status are live. */
export type GPULabelSurfaceNetsOutput = {
  /** One local sample-index position per boundary cell. Length sets vertex capacity. */
  positions: GraphDataView<'float32x3'>;
  /** Zero-based indices into positions. Length sets triangle capacity. */
  triangles: GraphDataView<'uint32x3'>;
  /**
   * Ascending pair of region labels per triangle. Triangle indices are ordered by the interface
   * direction from the first label to the second. A zero-area triangle has no geometric normal.
   */
  labelPairs: GraphDataView<'uint32x2'>;
  /** X-fastest row of the cell that owns each triangle, indexed on the (nx-1, ny-1, nz-1) grid. */
  sourceCellRows: GraphDataView<'uint32'>;
  /**
   * `requiredVertexCount` and `requiredCount` are exact before applying either capacity.
   * `vertexCount` is the stored vertex prefix and `count` is the addressable triangle prefix.
   * `overflow` is one if any vertex or triangle was dropped. `complete` certifies extraction
   * coverage when both capacities fit, including any zero-area triangles.
   * When smoothing is enabled, `converged` is one for an empty mesh or a sweep with no float32
   * movement. `iterationCount` counts executed sweeps and `iterationLimitReached` is one for
   * a budget exit with movement. All three smoothing words are zero when smoothing is disabled.
   */
  status: GPULabelSurfaceNetsStatus;
};

/** Construction-time geometry, settings and borrowed GPU views. */
export type GPULabelSurfaceNetsProps = {
  id?: string;
  grid: GPULabelSurfaceNetsGrid;
  /** X-fastest labels at x + nx * (y + ny * z). The value 0xffffffff marks a missing sample. */
  labels: GraphDataView<'uint32'>;
  /** Optional packed uint32 sample validity in label order. Zero also marks a missing sample. */
  validity?: GraphDataView<'uint32'>;
  /** Maximum constrained smoothing sweeps. Defaults to zero. */
  maximumIterations?: number;
  /** Local planar native coordinates. Positions are returned in unit sample-index coordinates. */
  spatialContext?: GPUSpatialContext;
  output: GPULabelSurfaceNetsOutput;
};

/**
 * Extracts a shared indexed triangle mesh from a three-dimensional label lattice.
 *
 * An eligible cell has eight present samples. A cell with differing labels gets one vertex at
 * the mean of its crossing-edge midpoints. A crossing edge surrounded by four eligible cells
 * produces one quad, split deterministically. Triangles are ordered by the highest-row incident
 * cell and then X, Y, Z edge axis. Both labels use the same vertex and triangle indices.
 *
 * Optional Jacobi smoothing moves each vertex halfway toward the mean of its face neighbors
 * connected across crossed faces, then clamps it to its originating cell. A move is kept only
 * when it preserves incident triangle winding regardless of which neighboring moves are accepted.
 * Edges at the domain boundary or next to missing cells can leave the mesh open. Junctions of three or more labels
 * can be non-manifold. Checkerboard faces can produce edges with more than two incident
 * triangles per pair, and disconnected interface patches inside a cell can meet at its one
 * vertex. These cases are left unresolved. Smoothing can collapse triangles to zero area.
 *
 * Per-frame: label and validity contents. Compile-time: ID, dimensions, spatial context,
 * smoothing budget, presence of validity and all view identities and shapes (including capacities).
 */
export class GPULabelSurfaceNets implements GPUCommandNodeProducer {
  readonly id: string;
  readonly spatialContext: GPUSpatialContext;
  /** Upper bound including the two published scans and all gated smoothing nodes. */
  readonly estimatedCommandNodeCount: number;

  private readonly dimensions: readonly [number, number, number];
  private readonly cellCount: number;
  private readonly inputs: Pick<GPULabelSurfaceNetsProps, 'labels' | 'validity'>;
  private readonly maximumIterations: number;
  private readonly output: GPULabelSurfaceNetsOutput;
  private readonly ownershipViews: readonly (GraphDataView | undefined)[];
  private readonly bindingViews: Readonly<Record<string, GraphDataView | undefined>>;

  constructor(props: GPULabelSurfaceNetsProps) {
    const {
      id = LABEL_SURFACE_NETS_ID,
      grid,
      labels,
      validity,
      maximumIterations = 0,
      spatialContext,
      output
    } = captureConstructionFields(props, [
      'id',
      'grid',
      'labels',
      'validity',
      'maximumIterations',
      'spatialContext',
      'output'
    ]);
    this.id = id;
    this.spatialContext = resolveGPUSpatialContext(id, spatialContext, {
      coordinateSpaces: ['planar'],
      metrics: ['native']
    });
    const {dimensions, sampleCount, cellCount} = getLabelSurfaceNetsShape(id, grid);
    this.dimensions = dimensions;
    this.cellCount = cellCount;
    validateCapacity(
      id,
      'maximumIterations',
      maximumIterations,
      0,
      GPU_LABEL_SURFACE_NETS_MAXIMUM_SMOOTHING_ITERATIONS,
      'GPU_LABEL_SURFACE_NETS_MAXIMUM_SMOOTHING_ITERATIONS'
    );
    this.maximumIterations = maximumIterations;
    validateSinglePackedView(labels, ['uint32'], `${id} labels`, id);
    validateViewLength(id, 'labels', labels, sampleCount);
    if (validity !== undefined) {
      validateSinglePackedView(validity, ['uint32'], `${id} validity`, id);
      validateViewLength(id, 'validity', validity, sampleCount);
    }
    this.inputs = {labels, validity};

    validateRequirement(id, output != null, 'output must be given');
    const {positions, triangles, labelPairs, sourceCellRows, status} = captureConstructionFields(
      output,
      ['positions', 'triangles', 'labelPairs', 'sourceCellRows', 'status']
    );
    validateSinglePackedView(positions, ['float32x3'], `${id} output.positions`, id);
    validateSinglePackedView(triangles, ['uint32x3'], `${id} output.triangles`, id);
    validateSinglePackedView(labelPairs, ['uint32x2'], `${id} output.labelPairs`, id);
    validateSinglePackedView(sourceCellRows, ['uint32'], `${id} output.sourceCellRows`, id);
    validateCapacity(
      id,
      'output.positions.length',
      positions.length,
      0,
      LABEL_SURFACE_NETS_MAXIMUM_MESH_ROWS,
      'LABEL_SURFACE_NETS_MAXIMUM_MESH_ROWS'
    );
    validateCapacity(
      id,
      'output.triangles.length',
      triangles.length,
      0,
      LABEL_SURFACE_NETS_MAXIMUM_MESH_ROWS,
      'LABEL_SURFACE_NETS_MAXIMUM_MESH_ROWS'
    );
    validateViewLength(id, 'output.labelPairs', labelPairs, triangles.length);
    validateViewLength(id, 'output.sourceCellRows', sourceCellRows, triangles.length);

    validateRequirement(
      id,
      status !== null && typeof status === 'object',
      'output.status must provide all nine status views in an object'
    );
    // Inspect property names before the snapshot can invoke an accessor.
    const requestedNames = new Set([
      ...Object.getOwnPropertyNames(status),
      ...Object.keys(UNSUPPORTED_GEOMETRY_STATUS_FIELDS).filter(name => name in status)
    ]);
    for (const name of requestedNames) {
      validateRequirement(
        id,
        STATUS_FIELDS.some(field => field === name),
        `output.status.${name} must be one of ${STATUS_FIELDS.join(', ')}`
      );
    }
    const statusSnapshot = captureConstructionFields(status, STATUS_FIELDS);
    for (const name of STATUS_FIELDS) {
      const view = statusSnapshot[name];
      validateSinglePackedView(view, ['uint32'], `${id} output.status.${name}`, id);
      validateViewLength(id, `output.status.${name}`, view, 1);
    }
    this.output = {positions, triangles, labelPairs, sourceCellRows, status: statusSnapshot};

    const vertexViews = {'output.positions': positions};
    const triangleViews = {
      'output.triangles': triangles,
      'output.labelPairs': labelPairs,
      'output.sourceCellRows': sourceCellRows
    };
    const statusViews = (fields: readonly (keyof GPULabelSurfaceNetsStatus)[]) =>
      Object.fromEntries(fields.map(name => [`output.status.${name}`, statusSnapshot[name]]));
    const vertexStatusViews = statusViews(VERTEX_STATUS_FIELDS);
    const triangleStatusViews = statusViews(TRIANGLE_STATUS_FIELDS);
    const smoothingStatusViews = statusViews(SMOOTHING_STATUS_FIELDS);
    const emitsTriangles = positions.length > 0 && triangles.length > 0;
    const outputViews = {
      ...vertexViews,
      ...triangleViews,
      ...vertexStatusViews,
      ...triangleStatusViews,
      ...smoothingStatusViews
    };
    validateGraphOutputsDisjointFromInputs(id, outputViews, this.inputs);
    validateDisjointWritableViews(id, outputViews, {separateDispatches: true});
    for (const views of [vertexStatusViews, triangleStatusViews, smoothingStatusViews]) {
      validateDisjointWritableViews(id, views);
    }
    if (emitsTriangles) {
      validateDisjointWritableViews(id, triangleViews);
    }
    this.ownershipViews = [...Object.values(this.inputs), ...Object.values(outputViews)];
    this.bindingViews = {
      ...this.inputs,
      ...vertexStatusViews,
      ...triangleStatusViews,
      ...smoothingStatusViews,
      ...(positions.length > 0 ? vertexViews : {}),
      ...(emitsTriangles ? triangleViews : {})
    };
    this.estimatedCommandNodeCount =
      8 +
      2 * MAXIMUM_SCAN_COMMAND_NODES +
      (maximumIterations > 0
        ? 1 + maximumIterations * (3 + getLabelSurfaceNetsReductionShapes(cellCount).length)
        : 0);
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  /** Preflights graph ownership and storage before declaring any work. */
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, dimensions, cellCount, inputs, maximumIterations, output} = this;
    validateGraphViewsBelongToGraph(id, graph, this.ownershipViews);
    validateGraphChunkBindingRanges(graph, id, this.bindingViews);
    const positionBytes = cellCount * 3 * Float32Array.BYTES_PER_ELEMENT;
    validateMaximumCount(
      id,
      'grid position scratch byteLength',
      positionBytes,
      graph.device.limits.maxBufferSize,
      'device maxBufferSize'
    );
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      'grid position scratch',
      positionBytes,
      'reduce grid.nx, grid.ny or grid.nz'
    );
    return getLabelSurfaceNetsNodes(graph, {
      id,
      dimensions,
      cellCount,
      ...inputs,
      maximumIterations,
      output
    });
  }
}
