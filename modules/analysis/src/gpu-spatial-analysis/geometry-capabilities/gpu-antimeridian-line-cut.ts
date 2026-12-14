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
  GPU_LONGITUDE_LATITUDE_SPATIAL_CONTEXT,
  GPU_LONGITUDE_LATITUDE_SPATIAL_CONTEXT_SUPPORT,
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import type {GPUGeneratedGeometryStatusPort} from '../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGraphOutputsDisjointFromInputs,
  validateRequirement,
  validateSinglePackedView
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {createAntimeridianLineCutNodes} from './antimeridian-line-cut-kernels';

const SUPPORT = {
  ...GPU_LONGITUDE_LATITUDE_SPATIAL_CONTEXT_SUPPORT,
  edgeModels: GPU_LINEAR_EDGE_MODELS
};

// A row can contribute at most four vertices. Leave a u32 slot for the terminal offset.
const MAXIMUM_ROW_COUNT = Math.floor((0xffffffff - 1) / 4);
// Published GPUScan uses one block scan per 256 rows and one propagation pass per lower level.
const SCAN_ROWS_PER_BLOCK = 256;
const CUT_COMMAND_NODE_COUNT = 8;

const STATUS_FIELDS = [
  'count',
  'requiredCount',
  'vertexCount',
  'requiredVertexCount',
  'overflow',
  'invalidCount',
  'complete'
] as const;

export type GPUAntimeridianLineCutOutput = {
  geometry: {
    kind: 'lines';
    positions: GraphDataView<'float32x2'>;
    /** One more entry than the piece capacity. Padding repeats the live terminal offset. */
    lineOffsets: GraphDataView<'uint32'>;
  };
  /** Input line row per output piece, with 0xffffffff in unused slots. */
  sourceFeatureRows: GraphDataView<'uint32'>;
  /**
   * Counts refer to whole pieces and their vertices. invalidCount counts malformed offset entries
   * and live rows with out-of-range or nonfinite coordinates or subnormal longitude.
   * Invalid input produces an empty result.
   */
  status: Required<Pick<GPUGeneratedGeometryStatusPort, (typeof STATUS_FIELDS)[number]>>;
};

export type GPUAntimeridianLineCutProps = {
  id?: string;
  /** Longitude/latitude degrees, linear edges and metric 'none'. Defaults to that context. */
  spatialContext?: GPUSpatialContext;
  /** Packed float32 longitude/latitude pairs in [-180,180] by [-90,90]. Longitude is normal or zero. */
  positions: GraphDataView<'float32x2'>;
  /** Nondecreasing, zero-based offsets. The terminal offset defines the live positions. */
  lineOffsets: GraphDataView<'uint32'>;
  output: GPUAntimeridianLineCutOutput;
};

/**
 * Splits open longitude/latitude lines into seam-safe pieces for degree-plane consumers. Edges
 * take the shorter longitude interval; an exact 180-degree step stays in the supplied plane.
 * Interior crossings are linearly interpolated in degrees and emitted at both signs of 180.
 * A seam endpoint uses the sign on the edge's side. An edge entirely on the seam uses +180;
 * a line that travels along the seam may acquire a cut where that representation changes.
 * Empty and singleton lines emit no pieces. Existing repeated coordinates are kept.
 *
 * Output is in input-line and travel order. Count/scan determines the complete prefix that fits
 * both capacities; no truncated piece is published. Only positions below status.vertexCount are
 * live. View contents are per-frame, while context, view lengths and capacities are compile-time.
 */
export class GPUAntimeridianLineCut implements GPUCommandNodeProducer {
  readonly id: string;
  readonly spatialContext: GPUSpatialContext;
  readonly output: GPUAntimeridianLineCutOutput;
  /** Upper bound including both packed scan hierarchies. */
  readonly estimatedCommandNodeCount: number;
  private readonly positions: GraphDataView<'float32x2'>;
  private readonly lineOffsets: GraphDataView<'uint32'>;
  private readonly views;

  constructor(inputProps: GPUAntimeridianLineCutProps) {
    const props = captureConstructionFields(inputProps, [
      'id',
      'spatialContext',
      'positions',
      'lineOffsets',
      'output'
    ]);
    const id = props.id ?? 'antimeridian-line-cut';
    this.id = id;
    this.spatialContext = resolveGPUSpatialContext(
      id,
      props.spatialContext ?? GPU_LONGITUDE_LATITUDE_SPATIAL_CONTEXT,
      SUPPORT
    );
    const output = captureConstructionFields(props.output, [
      'geometry',
      'sourceFeatureRows',
      'status'
    ]);
    validateRequirement(id, Boolean(output.geometry), 'output.geometry is required');
    validateRequirement(id, Boolean(output.status), 'output.status is required');
    this.output = Object.freeze({
      ...output,
      geometry: captureConstructionFields(output.geometry, ['kind', 'positions', 'lineOffsets']),
      status: captureWritableStatusFields(id, output.status, STATUS_FIELDS)
    });
    this.positions = props.positions;
    this.lineOffsets = props.lineOffsets;
    const {geometry, sourceFeatureRows, status} = this.output;
    validateRequirement(id, geometry.kind === 'lines', 'output.geometry.kind must be lines');
    validateSinglePackedView(props.positions, ['float32x2'], `${id} positions`);
    validateSinglePackedView(props.lineOffsets, ['uint32'], `${id} lineOffsets`);
    validateSinglePackedView(geometry.positions, ['float32x2'], `${id} output.geometry.positions`);
    validateSinglePackedView(geometry.lineOffsets, ['uint32'], `${id} output.geometry.lineOffsets`);
    validateSinglePackedView(sourceFeatureRows, ['uint32'], `${id} output.sourceFeatureRows`);
    validateCapacity(id, 'positions.length', props.positions.length, 1, MAXIMUM_ROW_COUNT);
    let scanNodes = 1;
    for (let rows = props.positions.length; rows > SCAN_ROWS_PER_BLOCK; ) {
      rows = Math.ceil(rows / SCAN_ROWS_PER_BLOCK);
      scanNodes += 2;
    }
    this.estimatedCommandNodeCount = CUT_COMMAND_NODE_COUNT + 2 * scanNodes;
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
    validateCapacity(id, 'lineOffsets.length', props.lineOffsets.length, 1, MAXIMUM_ROW_COUNT);
    validateCapacity(
      id,
      'output.geometry.positions.length',
      geometry.positions.length,
      1,
      MAXIMUM_ROW_COUNT
    );
    validateCapacity(
      id,
      'output.geometry.lineOffsets.length',
      geometry.lineOffsets.length,
      2,
      MAXIMUM_ROW_COUNT
    );
    validateCapacity(
      id,
      'output.sourceFeatureRows.length',
      sourceFeatureRows.length,
      geometry.lineOffsets.length - 1,
      geometry.lineOffsets.length - 1
    );
    const inputs = {positions: props.positions, lineOffsets: props.lineOffsets};
    const outputs: Record<string, GraphDataView> = {
      'output.geometry.positions': geometry.positions,
      'output.geometry.lineOffsets': geometry.lineOffsets,
      'output.sourceFeatureRows': sourceFeatureRows
    };
    for (const name of STATUS_FIELDS) {
      const path = `output.status.${name}`;
      validateRequirement(id, Boolean(status[name]), `${path} is required`);
      validateSinglePackedView(status[name], ['uint32'], `${id} ${path}`);
      validateCapacity(id, `${path}.length`, status[name].length, 1, 1);
      outputs[path] = status[name];
    }
    validateGraphOutputsDisjointFromInputs(id, outputs, inputs);
    validateDisjointWritableViews(id, outputs);
    this.views = {...inputs, ...outputs};
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    validateGraphChunkBindingRanges(graph, this.id, this.views);
    return createAntimeridianLineCutNodes(
      graph,
      this.id,
      this.positions,
      this.lineOffsets,
      this.output
    );
  }
}
