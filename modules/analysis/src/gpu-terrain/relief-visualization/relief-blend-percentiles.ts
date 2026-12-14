// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  GPURasterGlobalHistogramMerge,
  GPURasterGlobalInitialize,
  GPURasterGlobalPercentile,
  GPURasterGlobalStatisticsMerge,
  type GPURasterBufferBand,
  type GPURasterGlobalAccumulator,
  type GPURasterMetadata
} from '@luma.gl/graph/gpu-raster';
import {
  captureGraphCommandNodes,
  validateMaximumCount,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {validateGraphChunkGroupKernelSupport} from '../../analysis-core/kernels/graph-chunk-groups';
import {createSpatialStatisticsParameterNodes} from '../../analysis-core/kernels/spatial-statistics-parameter-nodes';
import {IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  createWGSLKernelNode,
  getAutomaticWGSLKernelWorkgroupSize,
  getWGSLFloatLiteral
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  getGPUColumnQuantilesParameterValues,
  GPU_COLUMN_QUANTILES_PARAMETER_HEADER_LENGTH
} from '../../dataframe-analysis/column-classification/column-quantiles-parameters';
import {GPUColumnQuantiles} from '../../dataframe-analysis/column-classification/gpu-column-quantiles';
import {validateTerrainBindings} from '../terrain-processing/terrain-binding-preflight';
import type {GPUReliefBlendPercentileStretch} from './gpu-relief-blend';

/** Both percentile routes calculate ranks from float32 populations. @internal */
export const RELIEF_BLEND_MAXIMUM_PERCENTILE_PIXEL_COUNT = 2 ** 24;

/** Largest bin count accepted by the published global raster operators. */
const HISTOGRAM_BIN_COUNT = 256;
/** Fixed axis length of the published global raster compute passes. */
const RASTER_WORKGROUP_AXIS_LENGTH = 8;
/** Packed raster reductions and column quantile collectives use 256 invocations. */
const PERCENTILE_WORKGROUP_SIZE = 256;
/** Requested pair plus endpoints for the exact route's equal-bound fallback. */
const EXACT_QUANTILE_COUNT = 4;
/** Each exact probability reserves two rows of 256 radix bins in workgroup and global storage. */
const EXACT_HISTOGRAM_BYTE_LENGTH = 2 * EXACT_QUANTILE_COUNT * 256 * Uint32Array.BYTES_PER_ELEMENT;
/** The exact selector scans 16 rows per lane up front and caps its dispatch at 256 workgroups. */
const EXACT_HISTOGRAM_ROWS_PER_WORKGROUP = 16 * PERCENTILE_WORKGROUP_SIZE;
const EXACT_HISTOGRAM_MAXIMUM_WORKGROUPS = 256;

/** First two bounds are the requested pair. The exact route also writes the observed extrema. */
type ReliefBlendPercentileStage<Parameters> = {
  nodes: readonly GPUCommandNode<Parameters>[];
  bounds: GraphDataView<'float32'>;
  hasExtrema: boolean;
};

/** Endpoint-only requests can use exact selection without forming a histogram or sum. @internal */
export function usesReliefBlendHistogram(stretch: GPUReliefBlendPercentileStretch): boolean {
  return (
    stretch.method === 'histogram' && (stretch.lowerPercentile > 0 || stretch.upperPercentile < 1)
  );
}

/** Validates the selected percentile routes before any transient is registered. @internal */
export function validateReliefBlendPercentileDevice<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  grid: GPURasterMetadata,
  options: readonly (GPUReliefBlendPercentileStretch | undefined)[],
  settingsByteLength: number
): void {
  const usesHistogram = options.some(stretch => stretch && usesReliefBlendHistogram(stretch));
  const usesExact = options.some(stretch => stretch && !usesReliefBlendHistogram(stretch));
  const {device} = graph;
  const limits = device.limits;
  const maximumAxisWorkgroups = limits.maxComputeWorkgroupsPerDimension;
  const pixelCount = grid.width * grid.height;
  validateRequirement(id, device.type === 'webgpu', 'percentileStretch requires a WebGPU device');
  validateMaximumCount(
    id,
    'percentileStretch workgroupSize',
    PERCENTILE_WORKGROUP_SIZE,
    Math.min(limits.maxComputeInvocationsPerWorkgroup, limits.maxComputeWorkgroupSizeX)
  );
  validateMaximumCount(
    id,
    'percentileStretch blend workgroups',
    Math.ceil(pixelCount / getAutomaticWGSLKernelWorkgroupSize(pixelCount)),
    maximumAxisWorkgroups ** 3
  );
  if (usesHistogram) {
    validateMaximumCount(
      id,
      'percentileStretch histogram grid.width',
      grid.width,
      RASTER_WORKGROUP_AXIS_LENGTH * maximumAxisWorkgroups
    );
    validateMaximumCount(
      id,
      'percentileStretch histogram grid.height',
      grid.height,
      RASTER_WORKGROUP_AXIS_LENGTH * maximumAxisWorkgroups
    );
    validateMaximumCount(
      id,
      'percentileStretch histogram grid pixel count',
      pixelCount,
      PERCENTILE_WORKGROUP_SIZE * maximumAxisWorkgroups
    );
    validateMaximumCount(
      id,
      'percentileStretch histogram workgroup height',
      RASTER_WORKGROUP_AXIS_LENGTH,
      limits.maxComputeWorkgroupSizeY
    );
    validateMaximumCount(
      id,
      'percentileStretch histogram bin dispatch width',
      HISTOGRAM_BIN_COUNT,
      RASTER_WORKGROUP_AXIS_LENGTH * maximumAxisWorkgroups
    );
  }
  if (usesExact) {
    // The exact finish pass has four storage bindings. Histogram and select use three.
    validateGraphChunkGroupKernelSupport(graph, id, 4, PERCENTILE_WORKGROUP_SIZE);
    validateMaximumCount(
      id,
      'percentileStretch exact quantile workgroups',
      Math.max(
        EXACT_HISTOGRAM_BYTE_LENGTH / (4 * PERCENTILE_WORKGROUP_SIZE),
        Math.min(
          Math.ceil(pixelCount / EXACT_HISTOGRAM_ROWS_PER_WORKGROUP),
          EXACT_HISTOGRAM_MAXIMUM_WORKGROUPS
        )
      ),
      maximumAxisWorkgroups ** 3
    );
  }
  validateMaximumCount(
    id,
    'percentileStretch storage binding count',
    usesHistogram ? 7 : 4,
    limits.maxStorageBuffersPerShaderStage
  );
  validateMaximumCount(
    id,
    'percentileStretch workgroup scratch byteLength',
    usesExact ? EXACT_HISTOGRAM_BYTE_LENGTH : 3 * PERCENTILE_WORKGROUP_SIZE * 4,
    limits.maxComputeWorkgroupStorageSize
  );
  validateTerrainBindings(
    graph,
    id,
    {},
    {
      'percentileStretch resolved settings': settingsByteLength,
      'percentileStretch histogram scratch': usesHistogram ? HISTOGRAM_BIN_COUNT * 4 : 0,
      'percentileStretch exact quantile scratch': usesExact ? EXACT_HISTOGRAM_BYTE_LENGTH : 0
    }
  );
}

/** Orders the percentile stage ahead of the consuming settings pass. @internal */
export function getReliefBlendPercentileNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  grid: GPURasterMetadata,
  values: GraphDataView<'float32'>,
  stretch: GPUReliefBlendPercentileStretch
): ReliefBlendPercentileStage<Parameters> {
  if (stretch.method === 'histogram' && usesReliefBlendHistogram(stretch)) {
    return getHistogramPercentileNodes(
      graph,
      id,
      grid,
      values,
      stretch.lowerPercentile,
      stretch.upperPercentile
    );
  }

  const packed = getGPUColumnQuantilesParameterValues({
    quantiles: [stretch.lowerPercentile ?? 0, stretch.upperPercentile ?? 1, 0, 1],
    interpolation: 'linear'
  });
  const parameterId = `${id}-quantile-parameters`;
  const {parameters, nodes} = stretch.probabilities
    ? getRuntimeQuantileParameterNodes(graph, parameterId, packed, stretch.probabilities)
    : createSpatialStatisticsParameterNodes(graph, parameterId, packed);
  const bounds = createTransientView(graph, `${id}-bounds`, 'float32', EXACT_QUANTILE_COUNT);
  const validCount = createTransientView(graph, `${id}-valid-count`, 'uint32', 1);
  const quantiles = new GPUColumnQuantiles({
    id: `${id}-quantiles`,
    values,
    parameters,
    quantileCount: EXACT_QUANTILE_COUNT,
    output: {quantiles: bounds, validCount}
  });
  return {
    nodes: [...nodes, ...quantiles.getCommandNodes(graph)],
    bounds,
    hasExtrema: true
  };
}

function getRuntimeQuantileParameterNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  packed: Float32Array,
  probabilities: GraphDataView<'float32'>
): {parameters: GraphDataView<'float32'>; nodes: GPUCommandNode<Parameters>[]} {
  const parameters = createTransientView(graph, id, 'float32', packed.length);
  const firstProbability = GPU_COLUMN_QUANTILES_PARAMETER_HEADER_LENGTH;
  const node = createWGSLKernelNode(graph, {
    id: `${id}-pack`,
    operation: 'GPUReliefBlend',
    variant: 'pack-runtime-percentiles',
    bindings: [
      {name: 'probabilities', view: probabilities, type: 'f32', access: 'read'},
      {name: 'parameters', view: parameters, type: 'f32', access: 'read_write'}
    ],
    invocationCount: packed.length,
    declarations: `${IS_FINITE_VALUE_WGSL}
const TEMPLATE = array<f32, ${packed.length}>(${Array.from(packed, getWGSLFloatLiteral).join(', ')});`,
    body: `var value = TEMPLATE[index];
  if (index == ${firstProbability}u || index == ${firstProbability + 1}u) {
    let lower = probabilities[probabilitiesOffset];
    let upper = probabilities[probabilitiesOffset + 1u];
    let valid = isFiniteValue(lower) && isFiniteValue(upper) &&
      lower >= 0.0 && upper <= 1.0 && lower < upper;
    let probabilityWord = select(bitcast<u32>(lower), bitcast<u32>(upper), index == ${firstProbability + 1}u);
    // An out-of-range probability makes the shared quantile operator publish missing bounds.
    value = bitcast<f32>(select(bitcast<u32>(-1.0f), probabilityWord, valid));
  }
  parameters[parametersOffset + index] = value;`
  });
  return {parameters, nodes: [node]};
}

function getHistogramPercentileNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  grid: GPURasterMetadata,
  values: GraphDataView<'float32'>,
  lowerPercentile: number,
  upperPercentile: number
): ReliefBlendPercentileStage<Parameters> {
  const accumulator: GPURasterGlobalAccumulator = {
    extent: createTransientView(graph, `${id}-extent`, 'float32', 2),
    count: createTransientView(graph, `${id}-count`, 'uint32', 1),
    sum: createTransientView(graph, `${id}-sum`, 'float32', 1),
    histogram: createTransientView(graph, `${id}-histogram`, 'uint32', HISTOGRAM_BIN_COUNT),
    overflow: createTransientView(graph, `${id}-overflow`, 'uint32', 1)
  };
  const bounds = createTransientView(graph, `${id}-bounds`, 'float32', 2);
  const lower = graph.createDataView(bounds.buffer, {format: 'float32', length: 1});
  const upper = graph.createDataView(bounds.buffer, {
    format: 'float32',
    length: 1,
    byteOffset: Float32Array.BYTES_PER_ELEMENT
  });
  const finiteValues = createTransientView(graph, `${id}-finite-values`, 'float32', values.length);
  const validity = createTransientView(graph, `${id}-finite-validity`, 'uint32', values.length);
  const prepareFinite = createWGSLKernelNode(graph, {
    id: `${id}-prepare-finite`,
    operation: 'GPUReliefBlend',
    variant: 'histogram-finite-population',
    bindings: [
      {name: 'sourceValues', view: values, type: 'f32', access: 'read'},
      {name: 'finiteValues', view: finiteValues, type: 'f32', access: 'read_write'},
      {name: 'validity', view: validity, type: 'u32', access: 'read_write'}
    ],
    invocationCount: values.length,
    declarations: IS_FINITE_VALUE_WGSL,
    body: `let sourceWord = bitcast<u32>(sourceValues[sourceValuesOffset + index]);
  let isValid = isFiniteValue(bitcast<f32>(sourceWord));
  finiteValues[finiteValuesOffset + index] = bitcast<f32>(select(0u, sourceWord, isValid));
  validity[validityOffset + index] = select(0u, 1u, isValid);`
  });
  const input: GPURasterBufferBand<'float32'> = {
    id: `${id}-band`,
    format: 'float32',
    storage: {kind: 'buffer', values: finiteValues},
    validity
  };
  const {width, height} = grid;
  const nodes = captureGraphCommandNodes(graph, () => {
    new GPURasterGlobalInitialize({id: `${id}-initialize`, accumulator}).addToGraph(graph);
    new GPURasterGlobalStatisticsMerge({
      id: `${id}-statistics`,
      width,
      height,
      input,
      accumulator
    }).addToGraph(graph);
    new GPURasterGlobalHistogramMerge({
      id: `${id}-histogram-merge`,
      width,
      height,
      input,
      accumulator
    }).addToGraph(graph);
    new GPURasterGlobalPercentile({
      id: `${id}-lower`,
      accumulator,
      percentile: lowerPercentile,
      output: lower
    }).addToGraph(graph);
    new GPURasterGlobalPercentile({
      id: `${id}-upper`,
      accumulator,
      percentile: upperPercentile,
      output: upper
    }).addToGraph(graph);
  });
  return {nodes: [prepareFinite, ...nodes], bounds, hasExtrema: false};
}
