// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPURasterContextOptions} from '../../analysis-core/contracts/raster-grid';
import {
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import type {GPUCompletenessStatusPort} from '../../analysis-core/contracts/status';
import {getGraphViewBufferIdentity} from '../../analysis-core/graph-support/buffer-identity';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {validateRasterStorageBindings} from '../raster-grid/raster-storage-preflight';
import {
  GPU_SIGNED_DISTANCE_FIELD_MAXIMUM_VERTEX_COUNT,
  GPU_SIGNED_DISTANCE_FIELD_PARAMETER_LENGTH,
  captureSignedDistanceFieldStatus,
  resolveSignedDistanceFieldRasterContext
} from './signed-distance-field-parameters';
import {createSignedDistanceFieldNodes} from './signed-distance-field-kernels';

export type GPUSignedDistanceFieldStatus = Required<Pick<GPUCompletenessStatusPort, 'complete'>>;

/** Caller-owned packed views, rewritten on every encoding. Use disjoint buffers for writable ports. */
export type GPUSignedDistanceFieldOutput = {
  /** Row-major signed distances. Invalid samples contain NaN. */
  distances: GraphDataView<'float32'>;
  /** One uint32 per cell: 1 for a usable distance, 0 for no-data. */
  validity: GraphDataView<'uint32'>;
  /**
   * One uint32: `complete = 1` if the entire field (including a well-formed empty input)
   * was evaluated. Malformed inputs and numerically unresolved cells clear the certificate.
   */
  status: GPUSignedDistanceFieldStatus;
};

export type GPUSignedDistanceFieldProps = GPURasterContextOptions & {
  /** Prefix for generated nodes and transients. Defaults to 'signed-distance-field'. */
  id?: string;
  /** Planar native coordinates in a common linear frame. Defaults to native planar. */
  spatialContext?: GPUSpatialContext;
  /** Per-frame grid placement and band, packed by getGPUSignedDistanceFieldParameterValues. */
  parameters: GraphDataView<'float32'>;
  /** Packed vertices in grid units relative to the parameter packer's localOrigin. */
  positions: GraphDataView<'float32x2'>;
  /**
   * Ring-to-position offsets, starting at zero and ending at positions.length. Each ring
   * has at least three rows and closes implicitly. A repeated closing vertex is permitted.
   * All rings share the even-odd fill rule. Flatten a polygon's holes and a multipolygon's
   * parts into this single ring list. Use [0] with an empty position view for empty geometry.
   */
  ringOffsets: GraphDataView<'uint32'>;
  output: GPUSignedDistanceFieldOutput;
};

/**
 * Samples the signed Euclidean distance to polygon ring segments at raster cell centers.
 *
 * Each sample visits a bounding-volume hierarchy over the true segments, including edges
 * outside the raster. The half-open horizontal ray test uses even-odd parity across the
 * supplied rings, independent of orientation: holes and disjoint polygon parts are supported.
 * A subtree wholly to the right reduces parity to its partial ring endpoints. The separate
 * nearest-first distance walk can still visit the full hierarchy when many edge boxes overlap.
 * Supply valid polygon boundaries. Overlapping shell interiors toggle coverage by parity.
 * The distance is negative in filled regions, positive outside, and zero on a segment.
 * A finite maximumDistance clamps the magnitude. The sign still uses the full polygon geometry.
 * Use zero, a positive normal float32, or Infinity for this setting.
 *
 * Distances are in the uniform planar grid's units and subject to float32 rounding. A common
 * local origin preserves precision when absolute coordinates are large. Empty geometry
 * produces no-data everywhere.
 *
 * Compile-time: ID, grid width/height and pixel interpretation, spatial context, cell size
 * mode, and view layouts. Per-frame: the contents of all views, including vertices, ring
 * offsets, affine placement relative to localOrigin, and the optional distance band.
 */
export class GPUSignedDistanceField implements GPUCommandNodeProducer {
  readonly id: string;
  readonly cellCount: number;
  readonly estimatedCommandNodeCount: number;
  private readonly leafCapacity: number;
  private readonly width: number;
  private readonly height: number;
  private readonly pixelShift: number;
  private readonly inputs: Readonly<
    Pick<GPUSignedDistanceFieldProps, 'parameters' | 'positions' | 'ringOffsets'>
  >;
  private readonly output: Readonly<GPUSignedDistanceFieldOutput>;

  constructor(props: GPUSignedDistanceFieldProps) {
    const captured = captureConstructionFields(props, [
      'id',
      'grid',
      'cellSizeMode',
      'localOrigin',
      'spatialContext',
      'parameters',
      'positions',
      'ringOffsets',
      'output'
    ]);
    const id = captured.id ?? 'signed-distance-field';
    this.id = id;
    resolveGPUSpatialContext(`${id} spatialContext`, captured.spatialContext, {
      coordinateSpaces: ['planar'],
      metrics: ['native'],
      units: ['native', 'meters'],
      measure: 'distance'
    });
    const grid = captureConstructionFields(captured.grid, [
      'width',
      'height',
      'affine',
      'pixelInterpretation'
    ]);
    this.cellCount = resolveSignedDistanceFieldRasterContext(id, grid, captured).cellCount;
    this.width = grid.width;
    this.height = grid.height;
    this.pixelShift = grid.pixelInterpretation === 'area' ? 0.5 : 0;
    const inputs = captureConstructionFields(captured, ['parameters', 'positions', 'ringOffsets']);
    const output = captureConstructionFields(captured.output, ['distances', 'validity', 'status']);
    const status = captureSignedDistanceFieldStatus(id, output.status);
    this.inputs = inputs;
    this.output = Object.freeze({...output, status});

    const {parameters, positions, ringOffsets} = inputs;
    validateSinglePackedView(parameters, ['float32'], id + ' parameters', id);
    validateRequirement(
      id,
      parameters.length >= GPU_SIGNED_DISTANCE_FIELD_PARAMETER_LENGTH,
      `parameters must contain at least ${GPU_SIGNED_DISTANCE_FIELD_PARAMETER_LENGTH} float32 rows`
    );
    validateSinglePackedView(positions, ['float32x2'], id + ' positions', id);
    validateCapacity(
      id,
      'positions.length',
      positions.length,
      0,
      GPU_SIGNED_DISTANCE_FIELD_MAXIMUM_VERTEX_COUNT
    );
    validateRequirement(
      id,
      positions.length !== 1 && positions.length !== 2,
      'positions.length must be zero or at least three'
    );
    validateSinglePackedView(ringOffsets, ['uint32'], id + ' ringOffsets', id);
    const ringCount = ringOffsets.length - 1;
    validateCapacity(
      id,
      'ringOffsets ring count',
      ringCount,
      positions.length === 0 ? 0 : 1,
      Math.floor(positions.length / 3)
    );

    for (const [name, view, format, length] of [
      ['output.distances', output.distances, 'float32', this.cellCount],
      ['output.validity', output.validity, 'uint32', this.cellCount],
      ['output.status.complete', status.complete, 'uint32', 1]
    ] as const) {
      validateSinglePackedView(view, [format], id + ' ' + name, id);
      validateViewLength(id, name, view, length);
    }
    const outputViews = {
      'output.distances': output.distances,
      'output.validity': output.validity,
      'output.status.complete': status.complete
    };
    validateGraphOutputsDisjointFromInputs(id, outputViews, inputs);
    validateRequirement(
      id,
      new Set(Object.values(outputViews).map(getGraphViewBufferIdentity)).size === 3,
      'output.distances, output.validity and output.status.complete must use distinct buffers'
    );

    const hierarchyDepth = Math.ceil(Math.log2(Math.max(1, positions.length)));
    this.leafCapacity = 2 ** hierarchyDepth;
    // The public BVH emits at most one load pass and one refit pass per internal level
    // for each supported shape; fused builds emit a single pass.
    this.estimatedCommandNodeCount = positions.length ? 5 + hierarchyDepth : 3;
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, cellCount, leafCapacity, width, height, pixelShift, inputs, output} = this;
    const views = [
      inputs.parameters,
      inputs.ringOffsets,
      inputs.positions,
      output.distances,
      output.validity,
      output.status.complete
    ];
    validateGraphViewsBelongToGraph(id, graph, views);
    validateRasterStorageBindings(
      graph,
      id,
      views.filter(view => view.length > 0),
      inputs.positions.length > 0
        ? {
            'edge links': inputs.positions.length * 8,
            'edge bounds': inputs.positions.length * 8,
            'BVH leaves': leafCapacity * 4,
            'BVH node planes': (2 * leafCapacity - 1) * 8,
            'frame state': 8
          }
        : {'frame state': 8}
    );
    return createSignedDistanceFieldNodes(graph, {
      id,
      width,
      height,
      pixelShift,
      cellCount,
      leafCapacity,
      ...inputs,
      output
    });
  }
}
