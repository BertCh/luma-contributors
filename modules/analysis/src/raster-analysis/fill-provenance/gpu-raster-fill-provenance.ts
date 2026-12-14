// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPURaster} from '@luma.gl/graph/gpu-raster';
import type {GPURasterCellSizeMode} from '../../analysis-core/contracts/raster-grid';
import {
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {
  getGraphOutputViews,
  validateCommandNodeBudget,
  validateFiniteNumber,
  validateMaximumCount,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {createSpatialStatisticsParameterNodes} from '../../analysis-core/kernels/spatial-statistics-parameter-nodes';
import {
  GPURasterFillNoData,
  type GPURasterFillNoDataOutput,
  type GPURasterFillNoDataProps
} from '../gpu-raster-fill-nodata';
import {getRasterBandViews, snapshotRasterBand, snapshotRasterGrid} from '../raster-band-utils';
import {
  requireRasterLength,
  validateRasterExpansionGraph,
  validateRasterExpansionPorts,
  validateRasterExpansionViews
} from '../raster-expansion-utils';
import {validateRasterStorageBindings} from '../raster-grid/raster-storage-preflight';
import {
  GPU_RASTER_FILL_PROVENANCE_AFFINE_PARAMETER_LENGTH,
  GPU_RASTER_FILL_PROVENANCE_VARIOGRAM_PARAMETER_LENGTH,
  getRasterFillProvenanceAffine
} from './fill-provenance-parameters';
import {
  createRasterFillProvenanceNode,
  createRasterFillSemivarianceNode
} from './fill-provenance-kernels';

import {
  createRasterFillDistanceNodes,
  getRasterFillDistanceLayout
} from './fill-provenance-distance';

/** The published BVH leaf-load pass uses eight storage bindings on core WebGPU. */
const RASTER_FILL_PROVENANCE_STORAGE_BINDING_COUNT = 8;

/** Fill canonicalization, fill, two status commands, affine upload, diagnostics, tile gathering,
 * world-distance query, and optional semivariance. BVH passes are counted separately. */
const RASTER_FILL_PROVENANCE_FIXED_NODE_COUNT = 9;

/** Caller-owned, packed, row-major planes. Extra capacity is untouched. */
export type GPURasterFillProvenanceOutput = GPURasterFillNoDataOutput & {
  /** One of GPU_RASTER_FILL_PROVENANCE_CODES, per cell. */
  provenance: GraphDataView<'uint32'>;
  /** Distance to the closest original observation in the input grid, in CRS units.
   * Zero for observations, NaN for unfilled cells. */
  nearestObservedDistance: GraphDataView<'float32'>;
  /** Number of distinct original donors used by the fill, zero for observed and unfilled cells. */
  sampleCount: GraphDataView<'uint32'>;
  /** Weighted population standard deviation in calibrated value units. Zero for observed cells
   * and nearest fills, NaN for unfilled cells. Four-quadrant weights include repeated winners. */
  standardDeviation: GraphDataView<'float32'>;
  /** Optional model gamma at nearestObservedDistance, zero for observed cells and NaN for
   * unfilled cells or invalid model parameters. */
  semivariance?: GraphDataView<'float32'>;
};

/** The bounded pixel-disk fill settings and optional runtime variogram. */
export type GPURasterFillProvenanceProps = Omit<GPURasterFillNoDataProps, 'output'> & {
  /** Native planar distance context, which is also the default. */
  spatialContext?: GPUSpatialContext;
  /** Uses the affine's planar world units. Only 'uniform' is supported. */
  cellSizeMode?: GPURasterCellSizeMode;
  /** Optional per-frame affine from getGPURasterFillProvenanceAffineParameterValues.
   * Without this view, the contributor uses the captured grid affine. */
  affineParameters?: GraphDataView<'float32'>;
  /** Required exactly when output.semivariance is supplied. Four packed float32 values from
   * getGPURasterFillProvenanceVariogramParameterValues. */
  variogramParameters?: GraphDataView<'float32'>;
  output: GPURasterFillProvenanceOutput;
};

/**
 * Runs GPURasterFillNoData and describes each resulting cell using the original donors.
 * Fill selection and weights use a bounded disk in pixel coordinates. An occupied-tile BVH
 * finds global nearest distances using the full affine in native planar CRS units. Each leaf
 * search examines at most 64 pixels. Affines must bound positive lags at or above the smallest
 * normal float32 distance so those lags survive in the distance and semivariance outputs.
 *
 * Compile-time: grid shape and pixel interpretation, spatial context, cell size mode, method,
 * maximumDistance, band metadata, view layouts and the presence of optional ports. The grid
 * affine is compile-time when affineParameters is omitted. Per-frame: input band contents,
 * variogram parameters, and the affine when supplied through affineParameters.
 */
export class GPURasterFillProvenance implements GPUCommandNodeProducer {
  readonly id: string;
  readonly props: Readonly<GPURasterFillProvenanceProps>;
  private readonly fill: GPURasterFillNoData;
  /** Upper bound on the commands, including optional outputs and a level-wise BVH refit. */
  readonly estimatedCommandNodeCount: number;
  private readonly affine: Float32Array;
  private readonly distanceLayout: ReturnType<typeof getRasterFillDistanceLayout>;

  constructor(props: GPURasterFillProvenanceProps) {
    const fields = captureConstructionFields(props, [
      'id',
      'grid',
      'input',
      'method',
      'maximumDistance',
      'spatialContext',
      'cellSizeMode',
      'affineParameters',
      'variogramParameters',
      'output'
    ]);
    const id = fields.id ?? 'raster-fill-provenance';
    this.id = id;
    const spatialContext = resolveGPUSpatialContext(id, fields.spatialContext, {
      coordinateSpaces: ['planar'],
      metrics: ['native'],
      measure: 'distance'
    });
    const cellSizeMode = fields.cellSizeMode ?? 'uniform';
    validateRequirement(id, cellSizeMode === 'uniform', 'cellSizeMode must be uniform');
    validateRequirement(
      id,
      fields.output !== null && typeof fields.output === 'object',
      'output must be an object of caller-owned graph views'
    );
    const outputFields = captureConstructionFields(fields.output, [
      'values',
      'validity',
      'filled',
      'status',
      'provenance',
      'nearestObservedDistance',
      'sampleCount',
      'standardDeviation',
      'semivariance'
    ]);
    validateRequirement(
      id,
      outputFields.status !== null && typeof outputFields.status === 'object',
      'output.status must be an object with optional invalidCount'
    );
    const output = Object.freeze({
      ...outputFields,
      status: captureWritableStatusFields(id, outputFields.status, ['invalidCount'])
    });
    const grid = snapshotRasterGrid(fields.grid);
    const input = Object.freeze(snapshotRasterBand(fields.input));
    const {maximumDistance, affineParameters, variogramParameters} = fields;
    // The delegated fill enforces the shared pixel radius, method and primary output layout.
    this.fill = new GPURasterFillNoData({
      id,
      grid,
      input,
      maximumDistance,
      method: fields.method,
      output: Object.freeze({
        values: output.values,
        validity: output.validity,
        filled: output.filled,
        status: output.status
      })
    });
    this.distanceLayout = getRasterFillDistanceLayout(id, grid);
    this.estimatedCommandNodeCount =
      RASTER_FILL_PROVENANCE_FIXED_NODE_COUNT + this.distanceLayout.levelCount;
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
    if (input.storage.kind === 'buffer') {
      // The published fill canonicalization uses this exact native band layout.
      new GPURaster({id: `${id} input`, metadata: grid, bands: [input]});
      if (input.scale !== undefined) validateFiniteNumber(id, 'input.scale', input.scale);
      if (input.offset !== undefined) validateFiniteNumber(id, 'input.offset', input.offset);
    }
    validateRequirement(
      id,
      (variogramParameters === undefined) === (output.semivariance === undefined),
      'variogramParameters and output.semivariance must be supplied together'
    );
    validateRasterExpansionPorts(
      id,
      {output, affineParameters, variogramParameters},
      {
        'output.provenance': ['uint32'],
        'output.nearestObservedDistance': ['float32'],
        'output.sampleCount': ['uint32'],
        'output.standardDeviation': ['float32'],
        'output.semivariance': ['float32'],
        affineParameters: ['float32'],
        variogramParameters: ['float32']
      },
      ['affineParameters', 'variogramParameters', 'output.semivariance']
    );
    const count = validateRasterExpansionViews(
      id,
      grid,
      [...getRasterBandViews(input), affineParameters, variogramParameters],
      getGraphOutputViews(output)
    );
    requireRasterLength(output.provenance, count, id, 'output.provenance');
    requireRasterLength(
      output.nearestObservedDistance,
      count,
      id,
      'output.nearestObservedDistance'
    );
    requireRasterLength(output.sampleCount, count, id, 'output.sampleCount');
    requireRasterLength(output.standardDeviation, count, id, 'output.standardDeviation');
    requireRasterLength(output.semivariance, count, id, 'output.semivariance');
    requireRasterLength(
      affineParameters,
      GPU_RASTER_FILL_PROVENANCE_AFFINE_PARAMETER_LENGTH,
      id,
      'affineParameters'
    );
    requireRasterLength(
      variogramParameters,
      GPU_RASTER_FILL_PROVENANCE_VARIOGRAM_PARAMETER_LENGTH,
      id,
      'variogramParameters'
    );
    this.affine = getRasterFillProvenanceAffine(id, grid, maximumDistance);
    this.props = Object.freeze({...fields, grid, input, output, spatialContext, cellSizeMode});
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props} = this;
    const {grid, input, output, affineParameters, variogramParameters} = props;
    const views = [
      ...getRasterBandViews(input),
      affineParameters,
      variogramParameters,
      ...getGraphOutputViews(output)
    ];
    validateRasterExpansionGraph(id, graph, views);
    validateMaximumCount(
      id,
      'diagnostics storage binding count',
      RASTER_FILL_PROVENANCE_STORAGE_BINDING_COUNT,
      graph.device.limits.maxStorageBuffersPerShaderStage,
      'maxStorageBuffersPerShaderStage'
    );
    validateRasterStorageBindings(graph, id, views, {
      'canonical band planes': grid.width * grid.height * Float32Array.BYTES_PER_ELEMENT,
      affine: this.affine.byteLength,
      'largest observation BVH plane': this.distanceLayout.nodeCount * 8
    });
    const fillNodes = this.fill.getCommandNodes(graph);
    const affine = affineParameters
      ? {parameters: affineParameters, nodes: []}
      : createSpatialStatisticsParameterNodes(graph, `${id}-affine`, this.affine);
    return [
      ...fillNodes,
      ...affine.nodes,
      createRasterFillProvenanceNode(graph, id, props),
      ...createRasterFillDistanceNodes(
        graph,
        id,
        grid,
        output,
        this.distanceLayout,
        affine.parameters
      ),
      ...(variogramParameters && output.semivariance
        ? [
            createRasterFillSemivarianceNode(
              graph,
              id,
              grid.width * grid.height,
              variogramParameters,
              output.nearestObservedDistance,
              output.semivariance
            )
          ]
        : [])
    ];
  }
}
