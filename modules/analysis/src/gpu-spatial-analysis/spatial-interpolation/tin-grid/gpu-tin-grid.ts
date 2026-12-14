// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPURasterBufferBand, GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {makeGPURasterBand} from '../../../analysis-core/contracts/raster-band';
import {
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../../analysis-core/contracts/spatial-context';
import type {
  GPUCompletenessStatusPort,
  GPUInvalidStatusPort,
  GPUUncertaintyStatusPort
} from '../../../analysis-core/contracts/status';
import type {GPUDelaunayTessellationOutput} from '../../../analysis-core/delaunay-tessellation/gpu-delaunay-tessellation';
import {getGraphViewBufferIdentity} from '../../../analysis-core/graph-support/buffer-identity';
import {captureConstructionFields} from '../../../analysis-core/kernels/construction-snapshot';
import {validateGraphChunkBindingRanges} from '../../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateRequirement,
  validateSinglePackedView,
  validateStatusFields,
  validateViewLength
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {createTinGridNodes, TIN_GRID_FRAME_WORD_COUNT} from './tin-grid-kernels';
import {
  GPU_TIN_GRID_MAXIMUM_POINT_COUNT,
  GPU_TIN_GRID_MAXIMUM_TRIANGLE_COUNT,
  GPU_TIN_GRID_PARAMETER_LENGTH,
  resolveTinGrid,
  TIN_GRID_ADDITIONAL_STATUS_FIELDS,
  TIN_GRID_INPUT_STATUS_FIELDS,
  TIN_GRID_OPERATION,
  TIN_GRID_OUTPUT_STATUS_FIELDS,
  TIN_GRID_SPATIAL_SORT_NODE_ALLOWANCE
} from './tin-grid-parameters';

/** Scalar status views, all rewritten every submission. */
export type GPUTINGridStatus = Required<
  Pick<GPUCompletenessStatusPort, 'complete'> &
    Pick<GPUInvalidStatusPort, 'invalidCount'> &
    Pick<GPUUncertaintyStatusPort, 'unresolvedCount'>
> & {
  /** One if upstream counts or supplied status report that the source TIN is incomplete. */
  inputIncomplete: GraphDataView<'uint32'>;
};

/** Caller-owned, exact-length destinations in raster row-major order. */
export type GPUTINGridOutput = {
  /** One float32 per cell. Uncovered or unresolved cells receive NaN. */
  values: GraphDataView<'float32'>;
  /** One uint32 per cell, 1 when a usable triangle covers the cell center. */
  validity: GraphDataView<'uint32'>;
  /**
   * `invalidCount` counts rejected live triangle rows. `unresolvedCount` counts cell centers
   * whose classification or interpolation arithmetic could not be resolved. `complete` is 1
   * when the certified TIN was fully sampled and neither count is nonzero. Ordinary exterior
   * cells and a certified empty TIN are complete. An incomplete source suppresses the band.
   */
  status: GPUTINGridStatus;
};

export type GPUTINGridProps = {
  /** Prefix for generated graph nodes and scratch. Defaults to 'tin-grid'. */
  id?: string;
  /** Planar coordinates. Defaults to native planar. Positions and grid must share one frame. */
  spatialContext?: GPUSpatialContext;
  grid: GPURasterMetadata;
  /** Packed affine from getGPUTINGridParameterValues, with one float32 per word. */
  parameters: GraphDataView<'float32'>;
  /** Original tessellation positions in source row order. */
  positions: GraphDataView<'float32x2'>;
  /** One scalar per original point row. Coincident sites use the row selected by Delaunay. */
  values: GraphDataView<'float32'>;
  /** Ungrouped Delaunay result. Supply at least one of invalidCount, converged or complete. */
  triangulation: GPUDelaunayTessellationOutput;
  output: GPUTINGridOutput;
};

/** @internal Validate the descriptor before narrowing either kind of graph port. */
export function captureTinGridTriangulation<Triangles, Status>(
  id: string,
  triangulation: {triangles: Triangles; status: Status; groups?: unknown}
) {
  validateRequirement(
    id,
    typeof triangulation === 'object' && triangulation !== null,
    'triangulation must provide packed triangles and source status'
  );
  const captured = captureConstructionFields(triangulation, ['triangles', 'status', 'groups']);
  validateRequirement(
    id,
    captured.groups === undefined,
    'triangulation.groups must be absent (one ungrouped TIN)'
  );
  return captured;
}

/** @internal Check for upstream certification and capture the loss evidence read by the gridder. */
export function captureTinGridInputStatus<Value>(
  id: string,
  status: {count: Value; requiredCount: Value; overflow: Value} & Partial<
    Record<(typeof TIN_GRID_INPUT_STATUS_FIELDS)[number], Value>
  >
) {
  validateRequirement(
    id,
    typeof status === 'object' && status !== null,
    'triangulation.status must provide count, requiredCount, overflow and source certification'
  );
  const captured = captureConstructionFields(status, TIN_GRID_INPUT_STATUS_FIELDS);
  validateRequirement(
    id,
    Boolean(captured.invalidCount || captured.converged || captured.complete),
    'triangulation.status must provide invalidCount, converged or complete'
  );
  return captured;
}

/** @internal Reject unwritten destinations before reading status getters. */
function captureTinGridOutputStatus<Value>(
  id: string,
  status: Record<(typeof TIN_GRID_OUTPUT_STATUS_FIELDS)[number], Value>
) {
  const requirement =
    'output.status must contain complete, inputIncomplete, invalidCount and unresolvedCount';
  validateRequirement(id, Boolean(status) && typeof status === 'object', requirement);
  validateStatusFields(id, status, TIN_GRID_OUTPUT_STATUS_FIELDS, () => requirement);
  return captureConstructionFields(status, TIN_GRID_OUTPUT_STATUS_FIELDS);
}

/** @internal Capture the caller-owned outputs after validating the enclosing descriptor. */
export function captureTinGridOutput<Values, Validity, StatusValue>(
  id: string,
  output: {
    values: Values;
    validity: Validity;
    status: Record<(typeof TIN_GRID_OUTPUT_STATUS_FIELDS)[number], StatusValue>;
  }
) {
  validateRequirement(
    id,
    typeof output === 'object' && output !== null,
    'output must provide values, validity and scalar status views'
  );
  const captured = captureConstructionFields(output, ['values', 'validity', 'status']);
  return Object.freeze({...captured, status: captureTinGridOutputStatus(id, captured.status)});
}

/**
 * Samples an existing planar Delaunay triangulation at raster cell centers. The GPU indexes live
 * counter-clockwise triangle bounds with a Morton-ordered BVH. On the hull and on shared edges,
 * every usable incident triangle gives the same linear interpolant. The mask includes those edges.
 *
 * Triangle topology is supplied by the caller. Bad indices, clockwise or degenerate triangles,
 * unsupported determinants or coordinate values, and nonfinite vertex scalars exclude that
 * triangle and increment invalidCount. Only normal float32 coordinates and zero are supported.
 * The BVH encloses inexact affine centers with adjacent float32 coordinates. Leaf tests form
 * the signed edge areas from the exact packed affine sum before rounding their magnitudes for
 * the barycentric weights. Exact sites copy the source word.
 * Mixed heights that would normalize below the normal float32 range are unresolved.
 *
 * Compile-time props are the ID, spatial context, grid shape and pixel interpretation, packed
 * view identities and lengths, and status port presence. Position, scalar, triangle, live status
 * and affine parameter contents can change every submission. Use the affine corresponding to
 * the current parameter buffer when passing band to a downstream raster contributor.
 */
export class GPUTINGrid implements GPUCommandNodeProducer {
  readonly id: string;
  readonly spatialContext: GPUSpatialContext;
  readonly cellCount: number;
  readonly estimatedCommandNodeCount: number;
  /** Borrowed view of the caller's values and validity, ready for contour and surface consumers. */
  readonly band: GPURasterBufferBand<'float32'>;
  private readonly grid: Readonly<GPURasterMetadata>;
  readonly output: Readonly<GPUTINGridOutput>;
  private readonly inputs: Readonly<Pick<GPUTINGridProps, 'parameters' | 'positions' | 'values'>>;
  private readonly triangles: GPUDelaunayTessellationOutput['triangles'];
  private readonly sourceStatus: ReturnType<
    typeof captureTinGridInputStatus<GraphDataView<'uint32'>>
  >;
  private readonly leafCapacity: number;

  constructor(inputProps: GPUTINGridProps) {
    const captured = captureConstructionFields(inputProps, [
      'id',
      'spatialContext',
      'grid',
      'parameters',
      'positions',
      'values',
      'triangulation',
      'output'
    ]);
    const id = captured.id ?? TIN_GRID_OPERATION;
    this.id = id;
    this.spatialContext = resolveGPUSpatialContext(`${id} spatialContext`, captured.spatialContext);
    const {grid, cellCount} = resolveTinGrid(id, captured.grid);
    this.grid = grid;
    this.cellCount = cellCount;
    this.inputs = captureConstructionFields(captured, ['parameters', 'positions', 'values']);
    const {parameters, positions, values} = this.inputs;
    const {triangles, status} = captureTinGridTriangulation(id, captured.triangulation);
    this.triangles = triangles;
    this.sourceStatus = captureTinGridInputStatus(id, status);
    const output = captureTinGridOutput(id, captured.output);
    const outputStatus = output.status;
    this.output = output;

    const identity = {id, contributor: 'GPUTINGrid'};
    validateSinglePackedView(parameters, ['float32'], identity, 'parameters');
    validateViewLength(id, 'parameters', parameters, GPU_TIN_GRID_PARAMETER_LENGTH);
    validateSinglePackedView(positions, ['float32x2'], identity, 'positions');
    validateCapacity(id, 'positions.length', positions.length, 0, GPU_TIN_GRID_MAXIMUM_POINT_COUNT);
    validateSinglePackedView(values, ['float32'], identity, 'values');
    validateViewLength(id, 'values', values, positions.length);
    validateSinglePackedView(triangles, ['uint32x3'], identity, 'triangulation.triangles');
    validateCapacity(
      id,
      'triangulation.triangles.length',
      triangles.length,
      0,
      GPU_TIN_GRID_MAXIMUM_TRIANGLE_COUNT
    );
    for (const name of TIN_GRID_INPUT_STATUS_FIELDS) {
      const view = this.sourceStatus[name];
      if (
        view === undefined &&
        name !== 'count' &&
        name !== 'requiredCount' &&
        name !== 'overflow'
      ) {
        continue;
      }
      const path = `triangulation.status.${name}`;
      validateRequirement(id, view !== undefined, `${path} must be one packed view`);
      validateSinglePackedView(view, ['uint32'], identity, path);
      validateViewLength(id, path, view, 1);
    }
    validateSinglePackedView(output.values, ['float32'], identity, 'output.values');
    validateSinglePackedView(output.validity, ['uint32'], identity, 'output.validity');
    validateViewLength(id, 'output.values', output.values, this.cellCount);
    validateViewLength(id, 'output.validity', output.validity, this.cellCount);
    for (const name of TIN_GRID_OUTPUT_STATUS_FIELDS) {
      const path = `output.status.${name}`;
      validateSinglePackedView(outputStatus[name], ['uint32'], identity, path);
      validateViewLength(id, path, outputStatus[name], 1);
    }
    const outputViews = this.getOutputViews();
    validateGraphOutputsDisjointFromInputs(id, outputViews, this.getInputViews());
    validateRequirement(
      id,
      new Set(Object.values(outputViews).map(getGraphViewBufferIdentity)).size ===
        Object.keys(outputViews).length,
      'output.values, output.validity and output.status must use distinct buffers'
    );
    this.band = makeGPURasterBand(output.values, this.grid, {id, validity: output.validity});

    const canIndex = triangles.length > 0 && positions.length >= 3;
    const depth = canIndex ? Math.ceil(Math.log2(triangles.length)) : 0;
    this.leafCapacity = canIndex ? 2 ** depth : 0;
    const extraStatusNode = Number(
      TIN_GRID_ADDITIONAL_STATUS_FIELDS.some(name => this.sourceStatus[name] !== undefined)
    );
    // One leaf-load pass plus at most one BVH refit pass per internal level.
    this.estimatedCommandNodeCount =
      extraStatusNode +
      (canIndex
        ? 6 + depth + (triangles.length > 1 ? TIN_GRID_SPATIAL_SORT_NODE_ALLOWANCE : 0)
        : 3);
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, grid, cellCount, leafCapacity, triangles, sourceStatus, inputs, output} = this;
    const views = {...this.getInputViews(), ...this.getOutputViews()};
    validateGraphViewsBelongToGraph(id, graph, Object.values(views));
    validateGraphChunkBindingRanges(
      graph,
      id,
      Object.fromEntries(Object.entries(views).filter(([, view]) => view && view.length > 0))
    );
    const scratch = {
      'frame state': TIN_GRID_FRAME_WORD_COUNT * 4,
      ...(leafCapacity
        ? {
            'triangle bounds': triangles.length * 8,
            'BVH node planes or children': (2 * leafCapacity - 1) * 8,
            'BVH leaf rows': leafCapacity * 4,
            // Each radix workgroup writes up to sixteen uint32 bins. For small sorts a single
            // histogram table can be wider than the bounds; larger sort buffers fit this bound.
            'Morton sort binding': Math.max(16 * 4, triangles.length * 8),
            'cell candidates': cellCount * 16
          }
        : {})
    };
    for (const [name, byteLength] of Object.entries(scratch)) {
      validateGPUStorageBindingByteLength(
        graph.device,
        id,
        name,
        byteLength,
        'reduce triangle capacity or raster size'
      );
      validateCapacity(
        id,
        `${name} allocation bytes`,
        byteLength,
        1,
        graph.device.limits.maxBufferSize
      );
    }
    return createTinGridNodes(graph, {
      id,
      grid,
      cellCount,
      leafCapacity,
      triangles,
      sourceStatus,
      ...inputs,
      output
    });
  }

  private getInputViews() {
    return {
      ...this.inputs,
      'triangulation.triangles': this.triangles,
      ...Object.fromEntries(
        TIN_GRID_INPUT_STATUS_FIELDS.map(name => [
          `triangulation.status.${name}`,
          this.sourceStatus[name]
        ])
      )
    };
  }

  private getOutputViews() {
    return {
      'output.values': this.output.values,
      'output.validity': this.output.validity,
      ...Object.fromEntries(
        TIN_GRID_OUTPUT_STATUS_FIELDS.map(name => [
          `output.status.${name}`,
          this.output.status[name]
        ])
      )
    };
  }
}
