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
  GPU_LINEAR_EDGE_MODELS,
  resolveGPUSpatialContext,
  type GPUSpatialContext,
  type GPUSpatialContextSupport
} from '../../analysis-core/contracts/spatial-context';
import type {GPUCompletenessStatusPort} from '../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  captureWritableStatusFields,
  snapshotConstructionSpatialContext
} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateGraphOutputsDisjointFromInputs,
  validateGraphPorts,
  validateGraphViewsBelongToGraph,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength,
  type GPUGraphPortDescriptor
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {getPointCloudCoordinateViewNodes} from './pointcloud-coordinate-view-kernels';

/** Keep the packed XYZ byte span within uint32, with headroom in the shader's word indices. */
export const GPU_POINT_CLOUD_COORDINATE_VIEWS_MAXIMUM_POINT_COUNT = Math.floor(0xffffffff / 12);

/** Caller-owned packed views with exactly one row per input position, including inactive rows. */
export type GPUPointCloudCoordinateViewsOutput = {
  /** Packed XY in the unchanged input frame. Both components are NaN when XY is invalid. */
  positions: GraphDataView<'float32x2'>;
  /** Local Z in the input's original units, or NaN when Z is invalid. */
  elevations: GraphDataView<'float32'>;
  /** Zero-based row indices in the input XYZ view. Every slot retains its row, even if invalid. */
  sourceRows: GraphDataView<'uint32'>;
  /** One for active, unmasked rows with both XY components finite. */
  validity: GraphDataView<'uint32'>;
  /** One for active, unmasked rows with finite Z, independently of XY. */
  elevationValidity: GraphDataView<'uint32'>;
  /** `complete` certifies the requested source prefix fit in this XYZ view, including empty input. */
  status: Readonly<Required<GPUCompletenessStatusPort>>;
};

export type GPUPointCloudCoordinateViewsProps = {
  /** Defaults to `pointcloud-coordinate-views`. */
  id?: string;
  /** Single packed float32 XYZ view. Coordinates are already relative to `origin`. */
  positions: GraphDataView<'float32x3'>;
  /** Optional live prefix length, one uint32 row. Omission uses the entire XYZ view. */
  pointCount?: GraphDataView<'uint32'>;
  /** Optional source-row mask. Zero invalidates both XY and Z. */
  mask?: GraphDataView<'uint32'>;
  /**
   * Float64 storage origin. Defaults to the frame's relative XY origin, if declared, and zero Z.
   * Nonzero XY requires a frame that can declare a relative storage origin.
   */
  origin?: readonly [number, number, number];
  /** Planar or linear longitude/latitude context of the XY values. Defaults to native planar. */
  spatialContext?: GPUSpatialContext;
  output: GPUPointCloudCoordinateViewsOutput;
};

const PORTS = {
  positions: {required: true, viewType: 'data', formats: ['float32x3']},
  pointCount: {required: false, viewType: 'data', formats: ['uint32']},
  mask: {required: false, viewType: 'data', formats: ['uint32']},
  'output.positions': {required: true, viewType: 'data', formats: ['float32x2']},
  'output.elevations': {required: true, viewType: 'data', formats: ['float32']},
  'output.sourceRows': {required: true, viewType: 'data', formats: ['uint32']},
  'output.validity': {required: true, viewType: 'data', formats: ['uint32']},
  'output.elevationValidity': {required: true, viewType: 'data', formats: ['uint32']},
  'output.status.complete': {required: true, viewType: 'data', formats: ['uint32']}
} as const satisfies Record<string, GPUGraphPortDescriptor>;

const SPATIAL_SUPPORT = {
  coordinateSpaces: ['planar', 'longitude-latitude'],
  metrics: ['none', 'native'],
  edgeModels: GPU_LINEAR_EDGE_MODELS
} as const satisfies GPUSpatialContextSupport;

/**
 * Split resident XYZ into packed XY and Z without reordering rows or changing frames.
 * Pass `output.positions` and `output.sourceRows` as the polygon join's point positions and
 * source IDs. Raster sampling uses `output.positions` and the first two values of `origin`
 * as its parameter `localOrigin`. Put polygon coordinates in the same local frame first.
 *
 * Compile-time: `id`, view shapes and optional-view presence, `origin`, and `spatialContext`.
 * Per-frame: the contents of `positions`, `pointCount` and `mask`. Every output row and status
 * word is rewritten. The split never allocates scratch or reads input data back to the CPU.
 */
export class GPUPointCloudCoordinateViews implements GPUCommandNodeProducer {
  readonly id: string;
  readonly origin: readonly [number, number, number];
  /** The context of the stored XY output, including its effective relative origin. */
  readonly spatialContext: GPUSpatialContext;
  readonly output: Readonly<GPUPointCloudCoordinateViewsOutput>;
  private readonly inputs: Readonly<
    Pick<GPUPointCloudCoordinateViewsProps, 'positions' | 'pointCount' | 'mask'>
  >;

  constructor(inputProps: GPUPointCloudCoordinateViewsProps) {
    const props = captureConstructionFields(inputProps, [
      'id',
      'positions',
      'pointCount',
      'mask',
      'origin',
      'spatialContext',
      'output'
    ]);
    const id = props.id ?? 'pointcloud-coordinate-views';
    this.id = id;
    validateRequirement(id, Boolean(props.output), 'output must contain packed destinations');
    const output = captureConstructionFields(props.output, [
      'positions',
      'elevations',
      'sourceRows',
      'validity',
      'elevationValidity',
      'status'
    ]);
    validateRequirement(
      id,
      output.status !== null && typeof output.status === 'object',
      'output.status must contain a one-row uint32 complete view'
    );
    this.output = Object.freeze({
      ...output,
      status: captureWritableStatusFields(id, output.status, ['complete'])
    });
    this.inputs = captureConstructionFields(props, ['positions', 'pointCount', 'mask']);
    const ports = {...this.inputs, ...getOutputViews(this.output)};
    validateGraphPorts(id, ports, PORTS);
    validateCapacity(
      id,
      'positions.length',
      props.positions.length,
      0,
      GPU_POINT_CLOUD_COORDINATE_VIEWS_MAXIMUM_POINT_COUNT
    );
    for (const [name, descriptor] of Object.entries(PORTS)) {
      const view = ports[name as keyof typeof ports];
      if (!view) continue;
      validateSinglePackedView<GraphDataView['format']>(
        view,
        descriptor.formats,
        `${id} ${name}`,
        id
      );
      if (name !== 'positions') {
        const length =
          name === 'pointCount' || name === 'output.status.complete' ? 1 : props.positions.length;
        validateViewLength(id, name, view, length);
      }
    }
    const outputs = getOutputViews(this.output);
    validateGraphOutputsDisjointFromInputs(id, outputs, this.inputs);
    if (props.positions.length > 0) validateDisjointWritableViews(id, outputs);

    const spatialContext = resolveGPUSpatialContext(id, props.spatialContext, SPATIAL_SUPPORT);
    const frame = spatialContext.frame;
    const relativeFrame =
      frame?.anchor === 'relative-origin' ||
      (frame?.precision === 'float32-origin-relative' && frame.anchor !== 'projection-center');
    const frameOrigin = relativeFrame ? (frame?.origin ?? [0, 0]) : undefined;
    const origin =
      props.origin !== undefined ? props.origin : [frameOrigin?.[0] ?? 0, frameOrigin?.[1] ?? 0, 0];
    validateRequirement(
      id,
      Array.isArray(origin) && origin.length === 3,
      'origin must contain three float64 coordinates'
    );
    const capturedOrigin = [origin[0], origin[1], origin[2]] as const;
    for (const [axis, coordinate] of capturedOrigin.entries()) {
      validateRequirement(
        id,
        Number.isFinite(coordinate),
        `origin[${axis}] must be a finite float64 number`
      );
    }
    validateRequirement(
      id,
      !frameOrigin ||
        (capturedOrigin[0] === frameOrigin[0] && capturedOrigin[1] === frameOrigin[1]),
      'origin XY must equal spatialContext.frame.origin for a relative storage frame'
    );
    this.origin = Object.freeze(capturedOrigin);
    const [originX, originY] = this.origin;
    if ((originX === 0 && originY === 0) || relativeFrame) {
      this.spatialContext = spatialContext;
    } else {
      // A CRS frame can carry the storage translation. A local projection also needs its
      // projection center, which would be lost if its single origin field were repurposed.
      validateRequirement(
        id,
        frame?.kind === 'crs' && frame.anchor !== 'projection-center',
        'origin XY must be [0, 0] unless spatialContext.frame can declare a relative storage origin'
      );
      this.spatialContext = snapshotConstructionSpatialContext({
        ...spatialContext,
        frame: {
          ...frame,
          origin: [originX, originY],
          anchor: 'relative-origin',
          precision: 'float32-origin-relative'
        }
      });
    }
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, inputs, output} = this;
    const views = {...inputs, ...getOutputViews(output)};
    validateGraphViewsBelongToGraph(id, graph, Object.values(views));
    // The empty route binds only the scalar input and output. Empty row views may end at a buffer boundary.
    validateGraphChunkBindingRanges(
      graph,
      id,
      inputs.positions.length === 0
        ? {pointCount: inputs.pointCount, 'output.status.complete': output.status.complete}
        : views
    );
    return getPointCloudCoordinateViewNodes(graph, id, inputs, output);
  }
}

function getOutputViews(output: GPUPointCloudCoordinateViewsOutput) {
  return {
    'output.positions': output.positions,
    'output.elevations': output.elevations,
    'output.sourceRows': output.sourceRows,
    'output.validity': output.validity,
    'output.elevationValidity': output.elevationValidity,
    'output.status.complete': output.status.complete
  };
}
