// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPURasterCellSizeMode} from '../../analysis-core/contracts/raster-grid';
import {
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import type {GPUCompletenessStatusPort} from '../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCommandNodeBudget,
  validateCapacity,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {validatePointCloudScratchBindings} from '../operations/pointcloud-kernel-nodes';
import {getPointCloudRasterizeNodes} from './pointcloud-rasterize-kernels';
import {
  GPU_POINT_CLOUD_RASTERIZE_MAXIMUM_POINT_COUNT,
  GPU_POINT_CLOUD_RASTERIZE_PARAMETER_LENGTH,
  POINT_CLOUD_RASTERIZE_DEVIATION_WORD_COUNT,
  POINT_CLOUD_RASTERIZE_ID,
  POINT_CLOUD_RASTERIZE_POPULATION_WORD_COUNT,
  POINT_CLOUD_RASTERIZE_SUM_WORD_COUNT,
  getPointCloudRasterizeGridValues,
  packPointCloudRasterizeSettings,
  type GPUPointCloudRasterizeSettings
} from './pointcloud-rasterize-parameters';

/**
 * Caller-owned row-major raster bands. Bindings must be disjoint and separate from input buffers.
 * Only the width × height prefix of each band is written. Optional cellRows uses point row order.
 */
export type GPUPointCloudRasterizeOutput = {
  /** Exact number of admitted points. Empty cells contain zero. */
  pointCount: GraphDataView<'uint32'>;
  minimum: GraphDataView<'float32'>;
  maximum: GraphDataView<'float32'>;
  mean: GraphDataView<'float32'>;
  /** Population standard deviation, with divisor pointCount. */
  standardDeviation: GraphDataView<'float32'>;
  /** First input row at the centre if any, otherwise inverse-distance weighting. Bin mode uses the first row. */
  idw: GraphDataView<'float32'>;
  /** One for cells with support, zero for empty cells. Shared by all six bands. */
  validity: GraphDataView<'uint32'>;
  /** Bin mode only. One cell row per input point, or 0xffffffff when the point is excluded. */
  cellRows?: GraphDataView<'uint32'>;
  /** Optional one-row certificate that the packed settings were usable and all admitted rows were processed. */
  status?: Pick<GPUCompletenessStatusPort, 'complete'>;
};

export type GPUPointCloudRasterizeProps = GPUPointCloudRasterizeSettings & {
  /** Prefix for graph node and resource IDs. Defaults to 'gpu-pointcloud-rasterize'. */
  id?: string;
  /** Planar, native distances in the same coordinate units as the affine and radius. */
  spatialContext?: GPUSpatialContext;
  /** Only 'uniform' is supported. */
  cellSizeMode?: GPURasterCellSizeMode;
  positions: GraphDataView<'float32x3'>;
  /** Optional selected statistic dimension. Defaults to the position's Z. */
  values?: GraphDataView<'float32'>;
  /** Zero skips the aligned input row. */
  mask?: GraphDataView<'uint32'>;
  /**
   * Runtime float32 settings from getGPUPointCloudRasterizeParameterValues. Supply this view
   * or the scalar radius, power and emptyCellValue props. The view also supplies the runtime
   * affine origin as high and low float32 words. The affine's linear coefficients, raster
   * dimensions and mode stay fixed.
   */
  parameters?: GraphDataView<'float32'>;
  output: GPUPointCloudRasterizeOutput;
};

const OUTPUT_FIELDS = [
  ['pointCount', 'uint32'],
  ['minimum', 'float32'],
  ['maximum', 'float32'],
  ['mean', 'float32'],
  ['standardDeviation', 'float32'],
  ['idw', 'float32'],
  ['validity', 'uint32']
] as const;

/**
 * Rasterizes the selected dimension (Z by default) from finite planar XY points. Radius mode
 * admits a point to every cell whose centre is strictly closer than radius, including cells
 * reached by points outside the raster footprint. Bin mode floors the continuous pixel corner
 * coordinate, so lower index edges are included and the terminal edges are excluded. The
 * affine sets storage row direction and the area/point centre convention.
 *
 * Count and extrema use integer atomics. The mean sums original float32 significands exactly.
 * IDW retains rounding residuals of exponent-scaled products in a separate accumulator.
 * Population variance uses shared 96-bit fixed-point accumulation of centred residuals.
 * Integer sums are independent of dispatch order. Float32 geometry, weight computation and
 * output rounding limit precision.
 *
 * Per-frame: positions, values, mask and optional parameters contents, including raster origin.
 * Compile-time: affine linear coefficients, dimensions, pixel interpretation, mode,
 * spatialContext, cellSizeMode, view lengths and which optional views are supplied.
 * Inline settings initialize the same GPU parameter layout used by a borrowed runtime view.
 */
export class GPUPointCloudRasterize implements GPUCommandNodeProducer {
  readonly id: string;
  readonly spatialContext: GPUSpatialContext;
  readonly estimatedCommandNodeCount: number;
  private readonly props;
  private readonly gridValues: Float32Array;
  private readonly parameterValues: GraphDataView<'float32'> | Float32Array;

  constructor(inputProps: GPUPointCloudRasterizeProps) {
    const captured = captureConstructionFields(inputProps, [
      'id',
      'spatialContext',
      'cellSizeMode',
      'grid',
      'mode',
      'positions',
      'values',
      'mask',
      'radius',
      'power',
      'emptyCellValue',
      'parameters',
      'output'
    ]);
    this.id = captured.id ?? POINT_CLOUD_RASTERIZE_ID;
    const id = this.id;
    const validationIdentity = {id, contributor: 'GPUPointCloudRasterize'};
    validateRequirement(id, captured.grid != null, 'grid must be provided');
    validateRequirement(id, captured.output != null, 'output must be provided');
    const gridFields = captureConstructionFields(captured.grid, [
      'width',
      'height',
      'affine',
      'pixelInterpretation'
    ]);
    const grid = Object.freeze({
      ...gridFields,
      affine: Array.isArray(gridFields.affine)
        ? (Object.freeze([...gridFields.affine]) as typeof gridFields.affine)
        : gridFields.affine
    });
    const outputFields = captureConstructionFields(captured.output, [
      'pointCount',
      'minimum',
      'maximum',
      'mean',
      'standardDeviation',
      'idw',
      'validity',
      'cellRows',
      'status'
    ]);
    validateRequirement(id, outputFields.status !== null, 'output.status must be a record');
    const output = Object.freeze({
      ...outputFields,
      status:
        outputFields.status && captureWritableStatusFields(id, outputFields.status, ['complete'])
    });
    const props = Object.freeze({...captured, grid, output, mode: captured.mode ?? 'radius'});
    this.props = props;

    this.spatialContext = resolveGPUSpatialContext(id, captured.spatialContext, {
      coordinateSpaces: ['planar'],
      metrics: ['native']
    });
    validateRequirement(
      id,
      captured.cellSizeMode === undefined || captured.cellSizeMode === 'uniform',
      "cellSizeMode must be 'uniform' for radius in planar units"
    );
    this.gridValues = getPointCloudRasterizeGridValues(id, grid);
    validateRequirement(
      id,
      props.mode === 'radius' || props.mode === 'bin',
      "mode must be 'radius' or 'bin'"
    );
    if (props.parameters !== undefined) {
      validateRequirement(
        id,
        props.radius === undefined &&
          props.power === undefined &&
          props.emptyCellValue === undefined,
        'parameters must be supplied without inline radius, power or emptyCellValue'
      );
      validateSinglePackedView(props.parameters, ['float32'], validationIdentity, 'parameters');
      validateViewLength(
        id,
        'parameters',
        props.parameters,
        GPU_POINT_CLOUD_RASTERIZE_PARAMETER_LENGTH
      );
    }
    this.parameterValues =
      props.parameters ?? packPointCloudRasterizeSettings(id, props, this.gridValues);

    validateSinglePackedView(props.positions, ['float32x3'], validationIdentity, 'positions');
    for (const [name, view, format] of [
      ['values', props.values, 'float32'],
      ['mask', props.mask, 'uint32']
    ] as const) {
      if (view === undefined) continue;
      validateSinglePackedView(view, [format], validationIdentity, name);
      validateRequirement(
        id,
        view.length === props.positions.length,
        `${name} must have exactly positions.length rows`
      );
    }
    validateCapacity(
      id,
      'positions.length',
      props.positions.length,
      0,
      GPU_POINT_CLOUD_RASTERIZE_MAXIMUM_POINT_COUNT
    );
    const cellCount = grid.width * grid.height;
    for (const [name, format] of OUTPUT_FIELDS) {
      const view = output[name];
      validateSinglePackedView(view, [format], validationIdentity, `output.${name}`);
      validateRequirement(
        id,
        view.length >= cellCount,
        `output.${name} must have at least ${cellCount} rows`
      );
    }
    if (output.cellRows !== undefined) {
      validateRequirement(id, props.mode === 'bin', "output.cellRows requires mode 'bin'");
      validateSinglePackedView(output.cellRows, ['uint32'], validationIdentity, 'output.cellRows');
      validateViewLength(id, 'output.cellRows', output.cellRows, props.positions.length);
    }
    if (output.status?.complete !== undefined) {
      validateSinglePackedView(
        output.status.complete,
        ['uint32'],
        validationIdentity,
        'output.status.complete'
      );
      validateRequirement(
        id,
        output.status.complete.length === 1,
        'output.status.complete must have exactly one row'
      );
    }
    const outputs = this.getOutputViews();
    validateDisjointWritableViews(id, outputs);
    validateGraphOutputsDisjointFromInputs(id, outputs, this.getInputViews());
    // Two possible parameter copies, plus clear, population, sums, centre, deviations and publish.
    this.estimatedCommandNodeCount = 8;
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {grid, mode, positions, values, mask, output} = this.props;
    const inputs = this.getInputViews();
    const outputs = this.getOutputViews();
    validateGraphViewsBelongToGraph(this.id, graph, [
      ...Object.values(inputs),
      ...Object.values(outputs)
    ]);
    validateGraphChunkBindingRanges(graph, this.id, {
      ...inputs,
      ...outputs,
      'output.cellRows': positions.length ? output.cellRows : undefined
    });
    const cellCount = grid.width * grid.height;
    validatePointCloudScratchBindings(graph, this.id, {
      'cell population': cellCount * 4 * POINT_CLOUD_RASTERIZE_POPULATION_WORD_COUNT,
      'cell sums': cellCount * 4 * (POINT_CLOUD_RASTERIZE_SUM_WORD_COUNT + 1),
      'cell deviations': cellCount * 4 * POINT_CLOUD_RASTERIZE_DEVIATION_WORD_COUNT
    });
    return getPointCloudRasterizeNodes(graph, {
      id: this.id,
      grid,
      mode,
      positions,
      values,
      mask,
      output,
      gridValues: this.gridValues,
      parameterValues: this.parameterValues
    });
  }

  private getInputViews() {
    const {positions, values, mask, parameters} = this.props;
    return {positions, values, mask, parameters};
  }

  private getOutputViews() {
    const {output} = this.props;
    return {
      'output.pointCount': output.pointCount,
      'output.minimum': output.minimum,
      'output.maximum': output.maximum,
      'output.mean': output.mean,
      'output.standardDeviation': output.standardDeviation,
      'output.idw': output.idw,
      'output.validity': output.validity,
      'output.cellRows': output.cellRows,
      'output.status.complete': output.status?.complete
    };
  }
}
