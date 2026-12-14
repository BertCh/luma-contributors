// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Texture} from '@luma.gl/core/api';
import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPURaster, type GPURasterBand, type GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  getGraphOutputViews,
  getStorageBindingElementLimit,
  validateCapacity,
  validateCommandNodeBudget,
  validateGraphViewsBelongToGraph,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  getRasterBandViews,
  snapshotRasterBand,
  snapshotRasterGrid,
  validateRasterBandBelongsToGraph,
  validateRasterGrid
} from '../raster-band-utils';
import {validateRasterWritableDispatches} from '../raster-grid/raster-view-validation';
import {
  getRasterProducerCompletenessCommandCount,
  validateRasterProducerCompleteness
} from '../raster-zonal-statistics/raster-producer-completeness';
import {getRasterZonalDistributionNodes} from './raster-zonal-distribution-kernels';
import {
  GPU_RASTER_ZONAL_DISTRIBUTION_PARAMETER_LENGTH,
  MAXIMUM_RASTER_ZONAL_DISTRIBUTION_BINS,
  MAXIMUM_RASTER_ZONAL_DISTRIBUTION_CELLS,
  MAXIMUM_RASTER_ZONAL_DISTRIBUTION_HISTOGRAM_LENGTH,
  MAXIMUM_RASTER_ZONAL_DISTRIBUTION_ZONES,
  needsRasterZonalDistributionConversion,
  RASTER_ZONAL_DISTRIBUTION_CONVERSION_WORKGROUP_SIDE,
  RASTER_ZONAL_DISTRIBUTION_GROUPED_NODE_ALLOWANCE,
  RASTER_ZONAL_DISTRIBUTION_ID,
  RASTER_ZONAL_DISTRIBUTION_LOCAL_NODE_ALLOWANCE,
  RASTER_ZONAL_DISTRIBUTION_SORT_NODE_ALLOWANCE
} from './raster-zonal-distribution-parameters';

export type GPURasterZonalDistributionStatus = {
  /** 1 certifies the selected results, including valid histogram edges and no supplied loss. */
  complete?: GraphDataView<'uint32'>;
  /** 1 if any zone ID other than the selected background ID is outside the dense zone range. */
  overflow?: GraphDataView<'uint32'>;
  /** 1 if histogramEdges contains nonfinite or non-increasing edges. Required with histogram. */
  invalidInput?: GraphDataView<'uint32'>;
  /** 1 if any supplied producer loss flag is nonzero. Suppresses every statistic. */
  inputIncomplete?: GraphDataView<'uint32'>;
};

export type GPURasterZonalDistributionOutput = {
  /** Dense counts in zone-major order. Invalid edges or upstream loss write 0xffffffff. */
  histogram?: GraphDataView<'uint32'>;
  /**
   * Middle rank for odd counts, mean of the two middle values otherwise. NaN if unavailable.
   * An even-sample midpoint or intermediate that is subnormal may flush to zero in WGSL.
   */
  median?: GraphDataView<'float32'>;
  /** Most frequent value, taking the numerically smallest on a tie. NaN if unavailable. */
  majority?: GraphDataView<'float32'>;
  /** Number of valid values per zone, independent of histogram coverage. 0xffffffff on input loss. */
  validCount?: GraphDataView<'uint32'>;
  /** 1 when the zone has usable samples and there is no upstream loss. */
  validity?: GraphDataView<'uint32'>;
  /** Optional one-row status destinations, rewritten on every encoding. */
  status?: GPURasterZonalDistributionStatus;
};

export type GPURasterZonalDistributionProps = {
  /** Node ID prefix. Defaults to 'raster-zonal-distribution'. */
  id?: string;
  /** Shared raster grid. Both inputs must already be aligned in its row-major cell order. */
  grid: GPURasterMetadata;
  /** Packed uint32 ID per cell. IDs in [0, zoneCapacity) are direct output row indices. */
  zones: GraphDataView<'uint32'>;
  /** Buffer or texture band. Validity and raw no-data are applied before float32 calibration. */
  values: GPURasterBand;
  /** Number of dense zone rows. */
  zoneCapacity: number;
  /** One uint32 ignored zone ID. Omission selects 0xffffffff. Contents are per-frame. */
  parameters?: GraphDataView<'uint32'>;
  /** Packed float32 edges. All bins are [left, right), except the last, which includes right. */
  histogramEdges?: GraphDataView<'float32'>;
  /** Optional one-row zone producer loss flag. Requires output.status.inputIncomplete. */
  producerOverflow?: GraphDataView<'uint32'>;
  /** Additional one-row producer loss flags. Each is nonzero for an incomplete result. */
  incompleteSources?: readonly GraphDataView<'uint32'>[];
  /** Caller destinations. Supply histogram, median or majority, or any combination. */
  output: GPURasterZonalDistributionOutput;
};

type DistributionSnapshot = Readonly<Omit<GPURasterZonalDistributionProps, 'id'>>;

/**
 * Counts whole raster cells by zone and computes a median with integer ranks and the most
 * frequent calibrated float32 value. Each finite cell carries equal weight. Signed zeros form one
 * value, and integer class codes used for majority must remain distinct in float32.
 *
 * Compile-time: grid, zoneCapacity, band metadata and view layouts, edge count,
 * and which outputs and loss flags are present. Per-frame: contents of all GPU views.
 */
export class GPURasterZonalDistribution implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  private readonly props: DistributionSnapshot;
  private readonly cellCount: number;
  private readonly binCount: number;

  constructor(inputProps: GPURasterZonalDistributionProps) {
    const captured = captureConstructionFields(inputProps, [
      'id',
      'grid',
      'zones',
      'values',
      'zoneCapacity',
      'parameters',
      'histogramEdges',
      'producerOverflow',
      'incompleteSources',
      'output'
    ]);
    const id = captured.id ?? RASTER_ZONAL_DISTRIBUTION_ID;
    const outputFields = captureConstructionFields(captured.output, [
      'histogram',
      'median',
      'majority',
      'validCount',
      'validity',
      'status'
    ]);
    const output = Object.freeze({
      ...outputFields,
      status: outputFields.status
        ? captureWritableStatusFields(id, outputFields.status, [
            'complete',
            'overflow',
            'invalidInput',
            'inputIncomplete'
          ])
        : undefined
    });
    const props = Object.freeze({
      ...captured,
      grid: snapshotRasterGrid(captured.grid),
      values: Object.freeze(snapshotRasterBand(captured.values)),
      incompleteSources: captured.incompleteSources
        ? Object.freeze([...captured.incompleteSources])
        : undefined,
      output
    });
    const {grid, values, zones, zoneCapacity, parameters, histogramEdges} = props;
    const cellCount = validateRasterGrid(id, grid);
    validateCapacity(id, 'grid cell count', cellCount, 1, MAXIMUM_RASTER_ZONAL_DISTRIBUTION_CELLS);
    validateCapacity(id, 'zoneCapacity', zoneCapacity, 1, MAXIMUM_RASTER_ZONAL_DISTRIBUTION_ZONES);
    validateSinglePackedView(zones, ['uint32'], `${id} zones`);
    validateViewLength(id, 'zones', zones, cellCount);
    if (parameters) {
      validateSinglePackedView(parameters, ['uint32'], `${id} parameters`);
      validateViewLength(
        id,
        'parameters',
        parameters,
        GPU_RASTER_ZONAL_DISTRIBUTION_PARAMETER_LENGTH
      );
    }
    new GPURaster({id: `${id} values`, metadata: grid, bands: [values]});
    for (const name of ['scale', 'offset'] as const) {
      const value = values[name];
      validateRequirement(
        id,
        value === undefined || Number.isFinite(Math.fround(value)),
        `values.${name} must fit in finite float32`
      );
    }
    validateRequirement(
      id,
      values.storage.kind !== 'texture' ||
        Boolean(values.storage.view.texture.usage & Texture.SAMPLE),
      'values.storage.view.texture.usage must include Texture.SAMPLE'
    );
    validateRequirement(
      id,
      Boolean(output.histogram || output.median || output.majority),
      'output must select at least one of histogram, median or majority'
    );
    validateRequirement(
      id,
      Boolean(output.histogram) === Boolean(histogramEdges),
      'histogramEdges and output.histogram must be supplied together'
    );
    validateRequirement(
      id,
      Boolean(output.status?.invalidInput) === Boolean(histogramEdges),
      'output.status.invalidInput is required with histogramEdges and only supported with histogramEdges'
    );
    const binCount = histogramEdges ? histogramEdges.length - 1 : 0;
    if (histogramEdges) {
      validateSinglePackedView(histogramEdges, ['float32'], `${id} histogramEdges`);
      validateCapacity(
        id,
        'histogramEdges bin count',
        binCount,
        1,
        MAXIMUM_RASTER_ZONAL_DISTRIBUTION_BINS
      );
      const histogramLength = zoneCapacity * binCount;
      validateCapacity(
        id,
        'output.histogram row count',
        histogramLength,
        1,
        MAXIMUM_RASTER_ZONAL_DISTRIBUTION_HISTOGRAM_LENGTH
      );
      validateSinglePackedView(output.histogram!, ['uint32'], `${id} output.histogram`);
      validateViewLength(id, 'output.histogram', output.histogram!, histogramLength);
    }
    for (const name of ['median', 'majority', 'validity', 'validCount'] as const) {
      const view = output[name];
      if (!view) continue;
      validateSinglePackedView(
        view,
        [name === 'median' || name === 'majority' ? 'float32' : 'uint32'],
        `${id} output.${name}`
      );
      validateViewLength(id, `output.${name}`, view, zoneCapacity);
    }
    for (const name of ['complete', 'overflow', 'invalidInput', 'inputIncomplete'] as const) {
      const view = output.status?.[name];
      if (!view) continue;
      validateSinglePackedView(view, ['uint32'], `${id} output.status.${name}`);
      validateViewLength(id, `output.status.${name}`, view, 1);
    }
    const destinations = getGraphOutputViews(output);
    validateRasterProducerCompleteness(
      id,
      props.producerOverflow,
      output.status?.inputIncomplete,
      destinations,
      props.incompleteSources
    );
    validateRasterWritableDispatches(
      id,
      [
        zones,
        ...getRasterBandViews(values),
        ...(parameters ? [parameters] : []),
        ...(histogramEdges ? [histogramEdges] : []),
        ...(props.producerOverflow ? [props.producerOverflow] : []),
        ...(props.incompleteSources ?? [])
      ],
      destinations
    );
    this.id = id;
    this.props = props;
    this.cellCount = cellCount;
    this.binCount = binCount;
    this.estimatedCommandNodeCount =
      RASTER_ZONAL_DISTRIBUTION_LOCAL_NODE_ALLOWANCE +
      (output.median || output.majority ? 2 * RASTER_ZONAL_DISTRIBUTION_SORT_NODE_ALLOWANCE : 0) +
      (output.majority ? RASTER_ZONAL_DISTRIBUTION_GROUPED_NODE_ALLOWANCE : 0) +
      getRasterProducerCompletenessCommandCount(
        props.producerOverflow,
        output.status?.inputIncomplete,
        {},
        props.incompleteSources
      );
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(graph: GPUCommandGraph<Parameters>): GPUCommandNode<Parameters>[] {
    const {id, props, cellCount, binCount} = this;
    const {values, zones, zoneCapacity, histogramEdges, output} = props;
    const views = [
      zones,
      ...getRasterBandViews(values),
      props.parameters,
      histogramEdges,
      props.producerOverflow,
      ...(props.incompleteSources ?? []),
      ...getGraphOutputViews(output)
    ];
    validateGraphViewsBelongToGraph(id, graph, views);
    validateRasterBandBelongsToGraph(id, graph, values, []);
    validateGraphChunkBindingRanges(
      graph,
      id,
      Object.fromEntries(views.map((view, viewIndex) => [`view.${viewIndex}`, view]))
    );
    const maximumBufferWords = Math.floor(graph.device.limits.maxBufferSize / 4);
    validateCapacity(
      id,
      'grid cell count',
      cellCount,
      1,
      Math.min(maximumBufferWords, getStorageBindingElementLimit(graph.device, 4))
    );
    validateCapacity(
      id,
      'zoneCapacity',
      zoneCapacity,
      1,
      Math.min(maximumBufferWords - 1, getStorageBindingElementLimit(graph.device, 4, 1))
    );
    if (needsRasterZonalDistributionConversion(values)) {
      const {limits} = graph.device;
      const side = RASTER_ZONAL_DISTRIBUTION_CONVERSION_WORKGROUP_SIDE;
      const maximumAxis = side * limits.maxComputeWorkgroupsPerDimension;
      validateMaximumCount(
        id,
        'grid.width for raster band conversion',
        props.grid.width,
        maximumAxis
      );
      validateMaximumCount(
        id,
        'grid.height for raster band conversion',
        props.grid.height,
        maximumAxis
      );
      validateMaximumCount(
        id,
        'raster band conversion workgroup width',
        side,
        limits.maxComputeWorkgroupSizeX
      );
      validateMaximumCount(
        id,
        'raster band conversion workgroup height',
        side,
        limits.maxComputeWorkgroupSizeY
      );
      validateMaximumCount(
        id,
        'raster band conversion workgroup invocations',
        side * side,
        limits.maxComputeInvocationsPerWorkgroup
      );
      // The buffer identity stencil caches one float32 value and one uint32 flag per lane.
      if (values.storage.kind === 'buffer') {
        validateMaximumCount(
          id,
          'raster band conversion workgroup storage bytes',
          side * side * 8,
          limits.maxComputeWorkgroupStorageSize
        );
      } else {
        validateMaximumCount(
          id,
          'raster band conversion sampled textures',
          1,
          limits.maxSampledTexturesPerShaderStage
        );
      }
      validateMaximumCount(
        id,
        'raster band conversion storage bindings',
        (values.storage.kind === 'buffer' ? 3 : 2) + Number(Boolean(values.validity)),
        limits.maxStorageBuffersPerShaderStage
      );
    }
    return getRasterZonalDistributionNodes(graph, id, props, cellCount, binCount);
  }
}
