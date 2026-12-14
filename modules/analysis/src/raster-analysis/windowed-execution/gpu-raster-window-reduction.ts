// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {
  GPURasterBufferBand,
  GPURasterPixelBounds,
  GPURasterScalarFormat
} from '@luma.gl/graph/gpu-raster';
import type {GPUCompletenessStatusPort} from '../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {validateWritableImportHandles} from '../../analysis-core/counter-random-stream/validate-writable-import-handles';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGPUStorageBindingByteLength,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  getRasterWindowReductionNodes,
  type RasterWindowReductionNodeProps
} from './raster-window-reduction-nodes';
import {
  getRasterWindowNoDataBits,
  MAXIMUM_WINDOW_HISTOGRAM_EDGE_COUNT,
  MAXIMUM_WINDOW_REDUCTION_CELL_COUNT,
  RASTER_WINDOW_FLOAT_SUM_WORD_COUNT,
  RASTER_WINDOW_FORMATS,
  RASTER_WINDOW_WORKGROUP_SIZE,
  WINDOW_INTEGER_SUM_WORD_COUNT
} from './windowed-reduction-parameters';

const RASTER_WINDOW_REDUCTION_ID = 'raster-window-reduction';
// The core extractor addresses the input plane with uint32 row offsets.
const MAXIMUM_STORAGE_CELL_COUNT = 0xffffffff;
// Published reduction and histogram workgroups dispatch 256 lanes. Reduction uses three u32 arrays.
const REDUCTION_WORKGROUP_BYTES = 3 * RASTER_WINDOW_WORKGROUP_SIZE * Uint32Array.BYTES_PER_ELEMENT;
// The published core extractor dispatches square 8 × 8 workgroups.
const CORE_EXTRACTION_WORKGROUP_SIDE = 8;
// Float preparation binds raw bits, validity, the mask, two key views and digit totals.
const FLOAT_PROJECTION_BINDING_COUNT = 6;
// The integer projection binds core values, input validity, output mask and four byte planes.
const INTEGER_PROJECTION_BINDING_COUNT = 3 + WINDOW_INTEGER_SUM_WORD_COUNT;

export type GPURasterWindowReductionOutput = {
  /** 40 sint32 digit totals for float32, or four uint32 byte totals for integer bands. */
  sum: GraphDataView<'sint32' | 'uint32'>;
  /** Minimum and maximum in the band's format. Read only when validCount > 0. */
  extent: GraphDataView<GPURasterScalarFormat>;
  histogram: GraphDataView<'uint32'>;
  validCount: GraphDataView<'uint32'>;
  /** One certifies a completed reduction of the supplied core. */
  status: Required<Pick<GPUCompletenessStatusPort, 'complete'>>;
};

export type GPURasterWindowReductionProps = {
  id?: string;
  band: GPURasterBufferBand;
  /** Half-open bounds of the actual band storage, in the plan's pixel lattice. */
  availablePixelBounds: GPURasterPixelBounds;
  /** Half-open owned core in the same lattice. */
  corePixelBounds: GPURasterPixelBounds;
  /** Packed native-format edges. Length is fixed, values may change on replay. */
  histogramEdges: GraphDataView<GPURasterScalarFormat>;
  /** When supplied, only an upstream certificate of one permits complete = 1. */
  inputComplete?: GraphDataView<'uint32'>;
  output: GPURasterWindowReductionOutput;
};

/**
 * Summarizes raw scalar values on one owned raster core. Source validity is nonzero for
 * usable cells. Native-format nodata sentinels and nonfinite float32 cells are excluded. Histogram
 * bins are left-closed/right-open, except the final bin includes its upper edge. Counts,
 * extrema and integer sums preserve native integer samples. Calibration is caller-controlled.
 *
 * Compile-time: bounds, formats, nodata encoding, bin count and port identities. Per-frame:
 * band samples, validity, histogram edge values and optional inputComplete. An all-invalid
 * core publishes zero count, sum and histogram. Invalid edges or an incomplete input clear
 * complete. Float32 sums are exact signed digits for a single final binary64 rounding.
 * Import each physical buffer with writable views through a single graph handle.
 */
export class GPURasterWindowReduction implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  private readonly props: RasterWindowReductionNodeProps;

  constructor(input: GPURasterWindowReductionProps) {
    const props = captureConstructionFields(input, [
      'id',
      'band',
      'availablePixelBounds',
      'corePixelBounds',
      'histogramEdges',
      'inputComplete',
      'output'
    ]);
    const {id = RASTER_WINDOW_REDUCTION_ID, inputComplete, histogramEdges} = props;
    const available = captureBounds(id, 'availablePixelBounds', props.availablePixelBounds);
    const core = captureBounds(id, 'corePixelBounds', props.corePixelBounds);
    const [left, top, right, bottom] = available;
    validateRequirement(
      id,
      core[0] >= left && core[1] >= top && core[2] <= right && core[3] <= bottom,
      'corePixelBounds must be contained in availablePixelBounds'
    );
    const cellCount = (core[2] - core[0]) * (core[3] - core[1]);
    validateCapacity(
      id,
      'corePixelBounds cell count',
      cellCount,
      1,
      MAXIMUM_WINDOW_REDUCTION_CELL_COUNT
    );
    const width = right - left;
    const height = bottom - top;
    const availableCellCount = width * height;
    validateCapacity(
      id,
      'availablePixelBounds cell count',
      availableCellCount,
      1,
      MAXIMUM_STORAGE_CELL_COUNT
    );

    validateRequirement(id, props.band != null, 'band must supply buffer-backed raster data');
    const {
      id: bandId,
      format,
      storage,
      validity,
      noDataValue
    } = captureConstructionFields(props.band, [
      'id',
      'format',
      'storage',
      'validity',
      'noDataValue'
    ]);
    validateRequirement(
      id,
      storage?.kind === 'buffer' && RASTER_WINDOW_FORMATS.includes(format),
      'band must be a buffer-backed float32, sint32 or uint32 raster band'
    );
    validateRequirement(
      id,
      typeof bandId === 'string' && bandId.length > 0,
      'band.id must be a nonempty string'
    );
    const {values} = storage;
    validateView(id, 'band.storage.values', values, format, availableCellCount);
    const noDataBits = getRasterWindowNoDataBits(id, format, noDataValue);
    // Packed-view validation establishes the correspondence between the format and value view.
    const band = {
      id: bandId,
      format,
      storage: {kind: 'buffer', values},
      validity
    } as GPURasterBufferBand;
    if (validity !== undefined)
      validateView(id, 'band.validity', validity, 'uint32', availableCellCount);
    if (inputComplete !== undefined) validateView(id, 'inputComplete', inputComplete, 'uint32', 1);

    validateSinglePackedView(histogramEdges, [format], `${id} histogramEdges`, id);
    validateCapacity(
      id,
      'histogramEdges length',
      histogramEdges.length,
      2,
      MAXIMUM_WINDOW_HISTOGRAM_EDGE_COUNT
    );
    const rawOutput = props.output;
    validateRequirement(
      id,
      rawOutput != null && typeof rawOutput === 'object',
      'output must supply caller-owned reduction views'
    );
    const {sum, extent, histogram, validCount, status} = captureConstructionFields(rawOutput, [
      'sum',
      'extent',
      'histogram',
      'validCount',
      'status'
    ]);
    validateRequirement(
      id,
      status != null && typeof status === 'object',
      'output.status must supply the complete view'
    );
    const capturedStatus = captureWritableStatusFields(id, status, ['complete']);
    validateView(id, 'output.status.complete', capturedStatus.complete, 'uint32', 1);
    const isFloat = format === 'float32';
    // One node per 256-way reduction level plus publication. The seven other commands are
    // extraction, preparation, edge staging, three histogram passes and the final certificate.
    // Float32 also clears its digit totals before preparation and decodes the extent keys.
    let nodesPerReduction = 2;
    for (let rows = cellCount; rows > RASTER_WINDOW_WORKGROUP_SIZE; ) {
      rows = Math.ceil(rows / RASTER_WINDOW_WORKGROUP_SIZE);
      nodesPerReduction++;
    }
    const reductionCount = 2 + (isFloat ? 0 : WINDOW_INTEGER_SUM_WORD_COUNT);
    this.estimatedCommandNodeCount = (isFloat ? 9 : 7) + reductionCount * nodesPerReduction;
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
    validateView(
      id,
      'output.sum',
      sum,
      isFloat ? 'sint32' : 'uint32',
      isFloat ? RASTER_WINDOW_FLOAT_SUM_WORD_COUNT : WINDOW_INTEGER_SUM_WORD_COUNT
    );
    validateView(id, 'output.extent', extent, format, 2);
    validateView(id, 'output.histogram', histogram, 'uint32', histogramEdges.length - 1);
    validateView(id, 'output.validCount', validCount, 'uint32', 1);
    const inputs = {
      'band.storage.values': values,
      'band.validity': validity,
      inputComplete,
      histogramEdges
    };
    const destinations = {
      'output.sum': sum,
      'output.extent': extent,
      'output.histogram': histogram,
      'output.validCount': validCount,
      'output.status.complete': capturedStatus.complete
    };
    const views = {...inputs, ...destinations};
    for (const [name, view] of Object.entries(views)) {
      validateRequirement(
        id,
        view === undefined || view.buffer.graph === values.buffer.graph,
        `${name} must belong to the same graph as band.storage.values`
      );
    }
    validateWritableImportHandles(id, destinations, inputs);
    for (const [name, source] of Object.entries(inputs)) {
      if (source)
        validateDisjointWritableViews(
          id,
          {...destinations, [name]: source},
          {separateDispatches: true}
        );
    }

    this.id = id;
    this.props = {
      id,
      band,
      noDataBits,
      inputComplete,
      histogramEdges,
      cellCount,
      views,
      // The upstream extractor expects a nonnegative lattice, even for a virtually padded tile.
      available: [0, 0, width, height],
      core: [core[0] - left, core[1] - top, core[2] - left, core[3] - top],
      output: {sum, extent, histogram, validCount, status: capturedStatus}
    };
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props} = this;
    validateGraphChunkBindingRanges(graph, id, props.views);
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      'corePixelBounds scratch',
      props.cellCount * Uint32Array.BYTES_PER_ELEMENT,
      'use a smaller core'
    );
    const {limits} = graph.device;
    const bindingCount =
      props.band.format === 'float32'
        ? FLOAT_PROJECTION_BINDING_COUNT
        : INTEGER_PROJECTION_BINDING_COUNT;
    validateRequirement(
      id,
      limits.maxStorageBuffersPerShaderStage >= bindingCount,
      `device.limits.maxStorageBuffersPerShaderStage must be at least ${bindingCount}`
    );
    validateRequirement(
      id,
      limits.maxComputeWorkgroupSizeX >= RASTER_WINDOW_WORKGROUP_SIZE &&
        limits.maxComputeInvocationsPerWorkgroup >= RASTER_WINDOW_WORKGROUP_SIZE,
      `device workgroup size X and invocations per workgroup must be at least ${RASTER_WINDOW_WORKGROUP_SIZE}`
    );
    const [left, top, right, bottom] = props.core;
    const maximumCoreAxis =
      CORE_EXTRACTION_WORKGROUP_SIDE * limits.maxComputeWorkgroupsPerDimension;
    validateRequirement(
      id,
      limits.maxComputeWorkgroupSizeY >= CORE_EXTRACTION_WORKGROUP_SIDE,
      `device workgroup size Y must be at least ${CORE_EXTRACTION_WORKGROUP_SIDE}`
    );
    validateCapacity(id, 'corePixelBounds width', right - left, 1, maximumCoreAxis);
    validateCapacity(id, 'corePixelBounds height', bottom - top, 1, maximumCoreAxis);
    validateRequirement(
      id,
      limits.maxComputeWorkgroupStorageSize >= REDUCTION_WORKGROUP_BYTES,
      `device.limits.maxComputeWorkgroupStorageSize must be at least ${REDUCTION_WORKGROUP_BYTES} bytes`
    );
    return getRasterWindowReductionNodes(graph, props);
  }
}

function captureBounds(
  id: string,
  name: string,
  bounds: GPURasterPixelBounds
): GPURasterPixelBounds {
  validateRequirement(
    id,
    Array.isArray(bounds) && bounds.length === 4,
    `${name} must contain four half-open edges`
  );
  const [left, top, right, bottom] = bounds;
  validateRequirement(
    id,
    [left, top, right, bottom].every(Number.isSafeInteger) && left < right && top < bottom,
    `${name} must be a nonempty half-open rectangle with safe integer edges`
  );
  return [left, top, right, bottom];
}

function validateView(
  id: string,
  name: string,
  view: GraphDataView,
  format: GPURasterScalarFormat,
  length: number
): void {
  validateSinglePackedView(view, [format], `${id} ${name}`, id);
  validateViewLength(id, name, view, length);
}
