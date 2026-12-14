// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPURasterBand, GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import type {GPUVectorFormat} from '@luma.gl/graph/api';
import {
  resolveGPUSpatialContext,
  type GPUBoundedResultStatusPort,
  type GPUSpatialContext,
  type GPUVertexCountStatusPort
} from '../../analysis-core/contracts/index';
import {snapshotRasterGrid} from '../../analysis-core/graph-support/raster-grid-metadata';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength,
  type AnalysisValidationIdentity
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  GPU_LINE_SEGMENTIZE_DEFAULT_MAXIMUM_PIECE_COUNT,
  GPULineSegmentize
} from '../../gpu-spatial-analysis/line-segmentize/gpu-line-segmentize';
import {GPU_LINE_SEGMENTIZE_PARAMETER_LENGTH} from '../../gpu-spatial-analysis/line-segmentize/line-segmentize-parameters';
import {
  getNamedRasterAlgebraInputViews,
  validateRasterAlgebraInputBindings
} from '../../raster-analysis/raster-algebra/raster-algebra-input';
import {validateRasterWritableBuffers} from '../../raster-analysis/raster-algebra/raster-algebra-utils';
import {snapshotRasterBand} from '../../raster-analysis/raster-band-utils';
import {validateRasterStorageBindings} from '../../raster-analysis/raster-grid/raster-storage-preflight';
import {GPURasterSampling} from '../../raster-analysis/raster-sampling/gpu-raster-sampling';
import {GPU_RASTER_SAMPLING_PARAMETER_LENGTH} from '../../raster-analysis/raster-sampling/raster-sampling-parameters';
import {validateReactionDiffusionGridUnits} from '../../raster-analysis/reaction-diffusion/reaction-diffusion-grid';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {createTerrainEdgeCostNodes} from './terrain-edge-cost-kernels';
import {createTerrainProfileNodes} from './terrain-profile-nodes';

const STATUS_FIELDS = [
  'count',
  'requiredCount',
  'vertexCount',
  'requiredVertexCount',
  'overflow',
  'approximation',
  'unresolvedCount',
  'complete'
] as const;

/** Keeps flat position indices, offset searches and padded dispatches inside uint32. */
const MAXIMUM_ROW_COUNT = 0x3fffffff;
/** Segmentize compares the integer piece limit against a float32 quotient. */
const MAXIMUM_EXACT_PIECE_COUNT = 2 ** 24;
/** Includes at most seven packed scan passes and eight global reduction passes at the row cap. */
const COMMAND_NODE_COUNT_UPPER_BOUND = 49;

/** All status fields have one caller-owned uint32 row. */
export type GPUTerrainEdgeCostsStatus = Required<
  Pick<GPUBoundedResultStatusPort & GPUVertexCountStatusPort, (typeof STATUS_FIELDS)[number]>
>;

/** Buffer destinations for the densified profile, one summary per input part, and status. */
export type GPUTerrainEdgeCostsOutput = {
  /** Profile XY, in the input frame. Only rows below `status.vertexCount` are defined. */
  positions: GraphDataView<'float32x2'>;
  /** Densified part-to-vertex offsets, clamped to `positions.length`. */
  lineOffsets: GraphDataView<'uint32'>;
  /** Elevation in metres per emitted vertex. NaN for missing and unfilled rows. */
  elevations: GraphDataView<'float32'>;
  /** One for a finite sample, zero for missing and unfilled rows. */
  validity: GraphDataView<'uint32'>;
  /**
   * Original source vertex row per emitted vertex. It names the start of the source edge,
   * or the original last vertex at an open line's terminal sample. The tail is unspecified.
   */
  sourceEdgeRows: GraphDataView<'uint32'>;
  /** Signed grade of the outgoing sampled leg. NaN where no such leg can be measured. */
  segmentGrades: GraphDataView<'float32'>;
  /** Original part row (line, ring or network edge) per summary. */
  sourcePartRows: GraphDataView<'uint32'>;
  /** Original feature row per summary, from the input feature map or the part row. */
  sourceFeatureRows: GraphDataView<'uint32'>;
  /** Sum of horizontal leg lengths in metres. */
  horizontalLength: GraphDataView<'float32'>;
  /** Sum of 3D chord lengths in metres. */
  length3D: GraphDataView<'float32'>;
  /** Sum of positive elevation changes in metres. */
  ascent: GraphDataView<'float32'>;
  /** Sum of absolute negative elevation changes in metres. */
  descent: GraphDataView<'float32'>;
  /** Endpoint elevation change divided by horizontal length. Zero for resolved rings and zero run. */
  grade: GraphDataView<'float32'>;
  /** One when length, ascent and descent are resolved, zero where they are NaN. */
  lineValidity: GraphDataView<'uint32'>;
  /** Tobler walking seconds in input vertex order, or +Infinity when unavailable. */
  forwardCosts: GraphDataView<'float32'>;
  /** Tobler walking seconds against input vertex order, or +Infinity when unavailable. */
  reverseCosts: GraphDataView<'float32'>;
  /** Optional walking seconds in directed CSR order, matched by `edgeParts`. */
  weights?: GraphDataView<'float32'>;
  /**
   * `count` and `requiredCount` both count input parts. `vertexCount` counts the emitted prefix
   * and `requiredVertexCount` its uncapped storage demand after the piece limit.
   * `overflow` flags insufficient vertex capacity. `approximation` flags a subdivision cap
   * or an emitted leg exceeding positive requested spacing by more than 2^-20 relative.
   * `unresolvedCount` counts parts lacking geometry or either walking cost.
   * `complete` certifies all parts at the requested resolution.
   */
  status: GPUTerrainEdgeCostsStatus;
};

/** Compile-time: shape, grid dimensions, band metadata, context, closure and piece limit. */
export type GPUTerrainEdgeCostsProps = {
  /** Prefix for node IDs. Defaults to `terrain-edge-costs`. */
  id?: string;
  /** Per-frame planar XY in metres, relative to the sampling parameters' local origin. */
  positions: GraphDataView<'float32x2'>;
  /** Per-frame packed uint32 offsets, nondecreasing from zero through `positions.length`. */
  lineOffsets: GraphDataView<'uint32'>;
  /** Per-frame input feature row for each part, for example a polygon row shared by its rings. */
  sourceFeatureRows?: GraphDataView<'uint32'>;
  /** One [part row, direction] per CSR slot. Direction 0 uses forward, 1 uses reverse. */
  edgeParts?: GraphDataView<'uint32x2'>;
  /** Planar native distance in metres. Omission declares this same coordinate convention. */
  spatialContext?: GPUSpatialContext;
  /**
   * Axis-aligned raster grid in the same metre frame as the positions. A declared CRS must
   * establish metre units on both horizontal axes. Either row direction works.
   */
  grid: GPURasterMetadata;
  /** Raster band with calibrated elevations in metres. Values and validity are per-frame. */
  elevation: GPURasterBand;
  /** Implicitly close each part. Use a separate call for open parts and rings. Defaults to false. */
  closedLines?: boolean;
  /** Subdivision cap per original segment. Defaults to the segmentizer's cap (1024). */
  maximumPieceCount?: number;
  /** Per-frame view packed by `getGPULineSegmentizeParameterValues` (spacing in metres). */
  segmentizeParameters: GraphDataView<'float32'>;
  /** Per-frame view packed by `getGPURasterSamplingParameterValues` for the matching grid and origin. */
  samplingParameters: GraphDataView<'float32'>;
  /** Caller-owned views, each in a separate buffer. */
  output: GPUTerrainEdgeCostsOutput;
};

/**
 * Densifies lines, polygon rings or network edge polylines, then samples a height surface.
 * Each part's summary accumulates 3D length, ascent, descent and the Tobler travel time of its
 * individual sampled legs. Reversing a part samples the same positions in reverse and swaps
 * the two costs and ascent/descent, up to the rounding order of the reductions.
 *
 * Missing samples stay visible. Consecutive valid samples can still have leg grades, but a
 * part with a gap has NaN geometry measures and impassable costs. On vertex overflow a part
 * ending at the capacity is conservatively withheld, along with later parts. Nonempty parts
 * ending strictly before capacity remain usable. A valid singleton has zero length and cost.
 * Extreme walking times are guarded independently by direction. In a multi-leg part each
 * directed leg time must fit under `2^127 / nextPowerOfTwo(legCount)` seconds so the sum fits
 * in float32. An unavailable direction leaves the other direction and the geometry usable.
 *
 * A network can use `output.forwardCosts` as CSR weights when the input part order and direction
 * match the directed CSR slots. A transposed search permutes the original forward costs with the
 * original edges. Use reverse costs for physically traversable opposite-direction edges.
 * Preserve `output.status.complete` alongside the routing certificate.
 */
export class GPUTerrainEdgeCosts implements GPUCommandNodeProducer {
  readonly id: string;
  readonly props: Readonly<GPUTerrainEdgeCostsProps>;
  readonly spatialContext: GPUSpatialContext;
  readonly estimatedCommandNodeCount = COMMAND_NODE_COUNT_UPPER_BOUND;
  private readonly segmentize: GPULineSegmentize;
  private readonly sampling: GPURasterSampling;

  constructor(props: GPUTerrainEdgeCostsProps) {
    const fields = captureConstructionFields(props, [
      'id',
      'positions',
      'lineOffsets',
      'sourceFeatureRows',
      'edgeParts',
      'spatialContext',
      'grid',
      'elevation',
      'closedLines',
      'maximumPieceCount',
      'segmentizeParameters',
      'samplingParameters',
      'output'
    ]);
    const id = fields.id ?? 'terrain-edge-costs';
    const identity = {id, contributor: 'GPUTerrainEdgeCosts'};
    this.id = id;
    validateRequirement(id, Boolean(fields.output), 'output must provide caller-owned views');
    const columns = captureConstructionFields(fields.output, [
      'positions',
      'lineOffsets',
      'elevations',
      'validity',
      'sourceEdgeRows',
      'segmentGrades',
      'sourcePartRows',
      'sourceFeatureRows',
      'horizontalLength',
      'length3D',
      'ascent',
      'descent',
      'grade',
      'lineValidity',
      'forwardCosts',
      'reverseCosts',
      'weights',
      'status'
    ]);
    validateRequirement(id, Boolean(columns.status), 'output.status must provide scalar views');
    const status = captureWritableStatusFields(id, columns.status, STATUS_FIELDS);
    const output = Object.freeze({...columns, status});
    validateRequirement(id, Boolean(fields.elevation?.storage), 'elevation must be a raster band');
    const elevation = Object.freeze(snapshotRasterBand(fields.elevation));
    validateRequirement(id, Boolean(fields.grid?.affine), 'grid must provide a raster affine');
    const grid = snapshotRasterGrid(fields.grid);
    const [columnStep, columnShear, , rowShear, rowStep] = grid.affine;
    validateRequirement(
      id,
      columnShear === 0 &&
        rowShear === 0 &&
        Math.fround(columnStep) > 0 &&
        Math.fround(rowStep) !== 0 &&
        [columnStep, rowStep, 1 / Math.fround(columnStep), 1 / Math.fround(rowStep)].every(value =>
          Number.isFinite(Math.fround(value))
        ),
      'grid.affine must be axis-aligned with a positive column step and a nonzero row step and finite float32 steps and reciprocals'
    );
    validateRequirement(
      id,
      fields.spatialContext === undefined || fields.spatialContext?.units === 'meters',
      'spatialContext.units must be meters'
    );
    this.spatialContext = resolveGPUSpatialContext(
      id,
      fields.spatialContext ?? {coordinateSpace: 'planar', metric: 'native', units: 'meters'},
      {coordinateSpaces: ['planar'], metrics: ['native'], units: ['meters'], measure: 'distance'}
    );
    validateReactionDiffusionGridUnits(id, grid.coordinateReferenceSystem, this.spatialContext);
    validateRequirement(
      id,
      fields.closedLines === undefined || typeof fields.closedLines === 'boolean',
      'closedLines must be a boolean'
    );
    this.props = Object.freeze({
      ...fields,
      spatialContext: this.spatialContext,
      grid,
      elevation,
      output
    });

    validateSinglePackedView(fields.positions, ['float32x2'], identity, 'positions');
    validateCapacity(id, 'positions.length', fields.positions.length, 1, MAXIMUM_ROW_COUNT);
    validateSinglePackedView(fields.lineOffsets, ['uint32'], identity, 'lineOffsets');
    validateCapacity(id, 'lineOffsets.length', fields.lineOffsets.length, 2, MAXIMUM_ROW_COUNT + 1);
    const partCount = fields.lineOffsets.length - 1;
    if (fields.sourceFeatureRows !== undefined) {
      validatePackedColumn(
        identity,
        'sourceFeatureRows',
        fields.sourceFeatureRows,
        'uint32',
        partCount
      );
    }
    for (const [name, view, minimum] of [
      ['segmentizeParameters', fields.segmentizeParameters, GPU_LINE_SEGMENTIZE_PARAMETER_LENGTH],
      ['samplingParameters', fields.samplingParameters, GPU_RASTER_SAMPLING_PARAMETER_LENGTH]
    ] as const) {
      validateSinglePackedView(view, ['float32'], identity, name);
      validateRequirement(
        id,
        view.length >= minimum,
        `${name} must hold at least ${minimum} float32 rows`
      );
    }
    const maximumPieceCount =
      fields.maximumPieceCount ?? GPU_LINE_SEGMENTIZE_DEFAULT_MAXIMUM_PIECE_COUNT;
    validateCapacity(
      id,
      'maximumPieceCount',
      maximumPieceCount,
      1,
      Math.min(MAXIMUM_EXACT_PIECE_COUNT, Math.floor(0xffffffff / fields.positions.length))
    );
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);

    validateSinglePackedView(output.positions, ['float32x2'], identity, 'output.positions');
    const vertexCapacity = output.positions.length;
    validateCapacity(id, 'output.positions.length', vertexCapacity, 1, MAXIMUM_ROW_COUNT);
    validatePackedColumn(
      identity,
      'output.lineOffsets',
      output.lineOffsets,
      'uint32',
      partCount + 1
    );
    for (const name of ['elevations', 'segmentGrades'] as const) {
      validatePackedColumn(identity, `output.${name}`, output[name], 'float32', vertexCapacity);
    }
    for (const name of ['validity', 'sourceEdgeRows'] as const) {
      validatePackedColumn(identity, `output.${name}`, output[name], 'uint32', vertexCapacity);
    }
    for (const name of [
      'horizontalLength',
      'length3D',
      'ascent',
      'descent',
      'grade',
      'forwardCosts',
      'reverseCosts'
    ] as const) {
      validatePackedColumn(identity, `output.${name}`, output[name], 'float32', partCount);
    }
    for (const name of ['lineValidity', 'sourceFeatureRows', 'sourcePartRows'] as const) {
      validatePackedColumn(identity, `output.${name}`, output[name], 'uint32', partCount);
    }
    for (const name of STATUS_FIELDS) {
      validatePackedColumn(identity, `output.status.${name}`, status[name], 'uint32', 1);
    }
    validateRequirement(
      id,
      (fields.edgeParts === undefined) === (output.weights === undefined),
      'edgeParts and output.weights must be supplied together'
    );
    if (fields.edgeParts && output.weights) {
      validateSinglePackedView(fields.edgeParts, ['uint32x2'], identity, 'edgeParts');
      validateCapacity(id, 'edgeParts.length', fields.edgeParts.length, 0, MAXIMUM_ROW_COUNT);
      validatePackedColumn(
        identity,
        'output.weights',
        output.weights,
        'float32',
        fields.edgeParts.length
      );
    }
    const outputs = getOutputViews(output);
    validateRasterWritableBuffers(id, outputs);
    validateGraphOutputsDisjointFromInputs(id, outputs, {
      ...getNamedRasterAlgebraInputViews(elevation, 'elevation'),
      positions: fields.positions,
      lineOffsets: fields.lineOffsets,
      sourceFeatureRows: fields.sourceFeatureRows,
      edgeParts: fields.edgeParts,
      samplingParameters: fields.samplingParameters,
      segmentizeParameters: fields.segmentizeParameters
    });

    const {count, requiredCount, vertexCount, requiredVertexCount, overflow, approximation} =
      status;
    this.segmentize = new GPULineSegmentize({
      id: `${id}-internal-segmentize`,
      positions: fields.positions,
      lineOffsets: fields.lineOffsets,
      spatialContext: this.spatialContext,
      closedLines: fields.closedLines,
      maximumPieceCount,
      parameters: fields.segmentizeParameters,
      output: {
        positions: output.positions,
        lineOffsets: output.lineOffsets,
        sourceLineIndices: output.sourcePartRows,
        sourceRows: output.sourceEdgeRows,
        status: {count, requiredCount, vertexCount, requiredVertexCount, overflow, approximation}
      }
    });
    this.sampling = new GPURasterSampling({
      id: `${id}-internal-sampling`,
      grid,
      values: elevation,
      positions: output.positions,
      pointCount: status.vertexCount,
      parameters: fields.samplingParameters,
      output: {values: output.elevations, validity: output.validity}
    });
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props} = this;
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      'largest scratch column',
      Float32Array.BYTES_PER_ELEMENT *
        Math.max(
          props.positions.length,
          props.output.positions.length,
          props.lineOffsets.length - 1,
          props.grid.width * props.grid.height
        ),
      'reduce source vertices, output vertex capacity, part count, or grid dimensions'
    );
    const {edgeParts, output} = props;
    validateGraphChunkBindingRanges(graph, id, {
      ...getOutputViews(output),
      positions: props.positions,
      lineOffsets: props.lineOffsets,
      sourceFeatureRows: props.sourceFeatureRows,
      edgeParts,
      segmentizeParameters: props.segmentizeParameters,
      samplingParameters: props.samplingParameters
    });
    validateRasterAlgebraInputBindings(graph, id, [props.elevation], props.grid);
    validateRasterStorageBindings(graph, id, [
      output.positions,
      output.status.vertexCount,
      props.samplingParameters,
      output.elevations,
      output.validity
    ]);
    return [
      ...this.segmentize.getCommandNodes(graph),
      ...createTerrainProfileNodes(graph, id, props, this.segmentize.maximumPieceCount),
      ...this.sampling.getCommandNodes(graph),
      ...createTerrainEdgeCostNodes(graph, id, props),
      ...(edgeParts && edgeParts.length > 0 && output.weights
        ? [
            createWGSLKernelNode(graph, {
              id: `${id}-csr-weights`,
              operation: 'GPUTerrainEdgeCosts',
              invocationCount: edgeParts.length,
              bindings: [
                getWGSLKernelBinding('edgeParts', edgeParts),
                {name: 'forwardCosts', view: output.forwardCosts, type: 'u32', access: 'read'},
                {name: 'reverseCosts', view: output.reverseCosts, type: 'u32', access: 'read'},
                {name: 'weights', view: output.weights, type: 'u32', access: 'read_write'}
              ],
              declarations: `const PART_COUNT: u32 = ${output.forwardCosts.length}u;`,
              body: `
let part = edgeParts[edgePartsOffset + 2u * index];
let direction = edgeParts[edgePartsOffset + 2u * index + 1u];
// Copy packed float32 bits so the unavailable-cost infinity is never a WGSL float constant.
var cost = 0x7f800000u;
if (part < PART_COUNT && direction <= 1u) {
  cost = select(forwardCosts[forwardCostsOffset + part], reverseCosts[reverseCostsOffset + part], direction == 1u);
}
weights[weightsOffset + index] = cost;`
            })
          ]
        : [])
    ];
  }
}

function validatePackedColumn(
  identity: Exclude<AnalysisValidationIdentity, string>,
  name: string,
  view: GraphDataView,
  format: GPUVectorFormat,
  length: number
): void {
  validateSinglePackedView(view, [format], identity, name);
  validateViewLength(identity.id, name, view, length);
}

function getOutputViews(output: GPUTerrainEdgeCostsOutput) {
  const {status, weights, ...columns} = output;
  return {
    ...(weights && {'output.weights': weights}),
    ...Object.fromEntries(Object.entries(columns).map(([name, view]) => [`output.${name}`, view])),
    ...Object.fromEntries(STATUS_FIELDS.map(name => [`output.status.${name}`, status[name]]))
  };
}
