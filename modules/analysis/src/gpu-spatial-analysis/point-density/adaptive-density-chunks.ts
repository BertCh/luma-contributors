// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView,
  type GPUGraphVectorView as GraphVectorView
} from '@luma.gl/graph/api';
import {GPUReduction} from '@luma.gl/graph/gpu-primitives';
import {ANALYSIS_GRID_COORDINATE_WGSL} from '../../analysis-core/kernels/analysis-grid';
import {
  getGPUGridIndexMaximumCellCount,
  getGraphViewChunks,
  validateMaximumCount,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {createPointNeighborGridIndexNodes} from '../../analysis-core/kernels/point-neighbor-grid-index';
import {
  createWGSLKernelNode,
  getWGSLFloatLiteral,
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {createGridCellRowOrderNodes} from '../shared/grid-cell-row-order';
import {
  ADAPTIVE_CHUNK_PARAMETER_VALIDITY_WGSL,
  ADAPTIVE_PARAMETER_VALIDITY_WGSL,
  ADAPTIVE_POINT_BANDWIDTH_WGSL,
  ADAPTIVE_SENSITIVITY_WGSL,
  getAdaptivePilotContributionWGSL,
  getAdaptivePointWeightsWGSL,
  getAdaptiveRasterFrameWGSL,
  getAdaptiveRasterScanWGSL,
  getAdaptiveRasterResultWGSL
} from './adaptive-density-wgsl';
import {
  DENSITY_VALUE_WGSL,
  getDensityDomainConstantsWGSL,
  getDensityNeighborScanWGSL
} from './density-neighbor-wgsl';
import {
  validateDensityIndexedScratch,
  validateDensityScratchBindings,
  validateDensityViewBindings
} from './density-point-passes';
import {createDensityScalarScratch} from './density-scratch';
import type {GPUAdaptiveBandwidthKernelDensityOutput} from './gpu-adaptive-bandwidth-kernel-density';
import {
  DENSITY_QUERY_ROUNDING_WGSL,
  type GPUKernelDensityNormalization
} from './gpu-kernel-density';
import {
  GPU_KERNEL_DENSITY_GAUSSIAN_TRUNCATION,
  type GPUKernelDensityKernel
} from './kernel-density-math';
import {getKernelValueWGSL} from './kernel-density-wgsl';

const OPERATION = 'GPUAdaptiveBandwidthKernelDensity';
/** Two query views, two source views, parameters, two index views and the pilot output. */
const ADAPTIVE_PILOT_STORAGE_BINDING_COUNT = 8;

type FloatView = GraphDataView<'float32'>;

/** A nonempty input chunk and its original row offset in the logical input. @internal */
export type AdaptiveDensityChunk = Readonly<{
  chunkIndex: number;
  firstRow: number;
  positions: GraphDataView<'float32x2'>;
  weights?: FloatView;
  mask?: GraphDataView<'uint32'>;
}>;

/**
 * Allowance for a published grid build and stable row sort. A uint32 radix key has at most
 * eight digits, each with a histogram, hierarchical scan (at most seven nodes) and scatter.
 * The remainder covers the grid, cell scan and row-order setup. Two builds per source chunk
 * let the graph release the pilot indexes before the raster gather. @internal
 */
const ADAPTIVE_DENSITY_INDEX_NODE_ALLOWANCE = 128;

/**
 * One pilot sweep per ordered (source, query) pair. Each chunk also has a weight pass, log pass,
 * bandwidth pass, two diagnostic copies, a raster gather and two published vector reductions
 * (at most four local levels each over 2^31 rows). The fixed allowance covers the
 * two merges and final outputs. @internal
 */
export function getAdaptiveChunkNodeEstimate(chunkCount: number): number {
  return chunkCount ** 2 + chunkCount * (2 * ADAPTIVE_DENSITY_INDEX_NODE_ALLOWANCE + 14) + 8;
}

function copyDensityChunk<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  source: FloatView,
  destination: FloatView
): GPUCommandNode<Parameters> {
  return createWGSLKernelNode(graph, {
    id,
    operation: OPERATION,
    variant: 'publish-chunk',
    invocationCount: source.length,
    bindings: [
      {name: 'sourceWords', view: source, type: 'u32', access: 'read'},
      {name: 'outputWords', view: destination, type: 'u32', access: 'read_write'}
    ],
    body: 'outputWords[outputWordsOffset + index] = sourceWords[sourceWordsOffset + index];'
  });
}

/** Chunk-local indexes and accumulators for the adaptive estimator. @internal */
export function getChunkedAdaptiveDensityNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  options: {
    id: string;
    chunks: readonly AdaptiveDensityChunk[];
    parameters: FloatView;
    output: GPUAdaptiveBandwidthKernelDensityOutput;
    width: number;
    height: number;
    indexGridSize: readonly [number, number];
    indexBounds: readonly [number, number, number, number];
    kernel: GPUKernelDensityKernel;
    normalization: GPUKernelDensityNormalization;
    bandwidthFactorLimit: number;
  }
): GPUCommandNode<Parameters>[] {
  const {
    id,
    chunks,
    parameters,
    output,
    width,
    height,
    indexGridSize,
    indexBounds,
    kernel,
    normalization,
    bandwidthFactorLimit
  } = options;
  const internalId = `${id}-internal`;
  const cellCount = width * height;
  const indexCellCount = indexGridSize[0] * indexGridSize[1];
  const probability = normalization === 'probability';
  const inputViews = chunks.flatMap(({chunkIndex, positions, weights, mask}) => [
    [`positions[${chunkIndex}]`, positions] as const,
    [`weights[${chunkIndex}]`, weights] as const,
    [`mask[${chunkIndex}]`, mask] as const
  ]);
  validateRequirement(
    id,
    graph.device.limits.maxStorageBuffersPerShaderStage >= ADAPTIVE_PILOT_STORAGE_BINDING_COUNT,
    `chunked pilot requires maxStorageBuffersPerShaderStage >= ${ADAPTIVE_PILOT_STORAGE_BINDING_COUNT}`
  );

  // Diagnostics are exposed as packed views, but each publication binds only its own row range.
  // Create data subviews before preflight; this only constructs metadata over caller buffers.
  const diagnosticViews = chunks.map(({firstRow, positions}) => {
    const slice = (view: FloatView | undefined) =>
      view &&
      graph.createDataView(view.buffer, {
        format: 'float32',
        length: positions.length,
        byteOffset: view.byteOffset + firstRow * Float32Array.BYTES_PER_ELEMENT
      });
    return {pilot: slice(output.pilotDensities), bandwidths: slice(output.pointBandwidths)};
  });
  validateDensityViewBindings(
    graph,
    id,
    [
      ...inputViews,
      ['parameters', parameters],
      ['output.values', output.values],
      ['output.weightSum', output.weightSum],
      ...diagnosticViews.flatMap(({pilot, bandwidths}, chunkIndex) => [
        [`output.pilotDensities[${chunks[chunkIndex].chunkIndex}]`, pilot] as const,
        [`output.pointBandwidths[${chunks[chunkIndex].chunkIndex}]`, bandwidths] as const
      ])
    ],
    {dispatchMetadata: false}
  );
  validateMaximumCount(
    id,
    'indexGridSize cells',
    indexCellCount,
    getGPUGridIndexMaximumCellCount(graph.device)
  );
  const largestChunk = chunks.reduce(
    (largest, chunk) => Math.max(largest, chunk.positions.length),
    0
  );
  validateDensityIndexedScratch(graph, id, largestChunk, indexCellCount);
  validateDensityScratchBindings(graph, id, [
    ['raster accumulator', cellCount * Float32Array.BYTES_PER_ELEMENT],
    ['chunk reduction partials', chunks.length * Float32Array.BYTES_PER_ELEMENT]
  ]);

  const domainConstants = getDensityDomainConstantsWGSL(indexBounds);
  const supportFactor = getWGSLFloatLiteral(
    kernel === 'gaussian' ? GPU_KERNEL_DENSITY_GAUSSIAN_TRUNCATION : 1
  );
  const indexDeclarations = `const INDEX_WIDTH: u32 = ${indexGridSize[0]}u;
const INDEX_HEIGHT: u32 = ${indexGridSize[1]}u;
const SUPPORT_FACTOR: f32 = ${supportFactor};
${domainConstants}
${DENSITY_VALUE_WGSL}${ANALYSIS_GRID_COORDINATE_WGSL}${ADAPTIVE_PARAMETER_VALIDITY_WGSL}
${ADAPTIVE_CHUNK_PARAMETER_VALIDITY_WGSL}
${getKernelValueWGSL(kernel)}`;
  const factorDeclaration = `const FACTOR_LIMIT: f32 = ${getWGSLFloatLiteral(bandwidthFactorLimit)};`;
  const rasterDeclarations = `const WIDTH: u32 = ${width}u;
const HEIGHT: u32 = ${height}u;
${factorDeclaration}`;
  const parameterBinding = {name: 'params', view: parameters, type: 'f32', access: 'read'} as const;
  const nodes: GPUCommandNode<Parameters>[] = [];
  // Empty caller views were checked for graph ownership. Scratch and reductions only need
  // live chunks, whose logical row offsets are unchanged by omitting zero-length spans.
  const positionChunks = chunks.map(({positions}) => positions);
  const pointCount = positionChunks.reduce((total, positions) => total + positions.length, 0);
  const positionVectorId = `${internalId}-live-positions`;
  const {format, rowByteLength, byteStride} = positionChunks[0];
  const livePositionView: GraphVectorView<'float32x2'> = {
    id: positionVectorId,
    name: positionVectorId,
    format,
    length: pointCount,
    valueLength: pointCount * 2,
    stride: 2,
    byteStride,
    rowByteLength,
    data: positionChunks,
    chunks: chunks.map(({positions, firstRow}) => ({
      data: positions,
      offset: firstRow,
      length: positions.length
    }))
  };
  const pointWeightVector = createDensityScalarScratch(
    graph,
    `${internalId}-point-weights`,
    livePositionView,
    'float32'
  );
  const logTermVector = createDensityScalarScratch(
    graph,
    `${internalId}-log-terms`,
    livePositionView,
    'float32'
  );
  const pointWeightChunks = getGraphViewChunks(pointWeightVector);
  const logTermChunks = getGraphViewChunks(logTermVector);

  const prepared = chunks.map((chunk, liveChunkIndex) => {
    const {chunkIndex, positions, weights, mask} = chunk;
    const chunkId = `${internalId}-chunk-${chunkIndex}`;
    const rowCount = positions.length;
    const pointWeights = pointWeightChunks[liveChunkIndex];
    const pilot = createTransientView(graph, `${chunkId}-pilot`, 'float32', rowCount);
    const bandwidths = createTransientView(graph, `${chunkId}-bandwidths`, 'float32', rowCount);
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${chunkId}-point-weights`,
        operation: OPERATION,
        variant: 'chunk-point-weights',
        invocationCount: rowCount,
        bindings: [
          {name: 'positions', view: positions, type: 'f32', access: 'read'},
          ...(weights
            ? [{name: 'inputWeights', view: weights, type: 'f32', access: 'read'} as const]
            : []),
          ...(mask ? [{name: 'rowMask', view: mask, type: 'u32', access: 'read'} as const] : []),
          {name: 'pointWeights', view: pointWeights, type: 'f32', access: 'read_write'}
        ],
        declarations: `${domainConstants}\n${DENSITY_VALUE_WGSL}`,
        body: getAdaptivePointWeightsWGSL(Boolean(weights), Boolean(mask))
      })
    );
    return {
      chunkId,
      positions,
      pointWeights,
      pilot,
      bandwidths,
      rowCount,
      logTerms: logTermChunks[liveChunkIndex]
    };
  });

  // All visits share the fixed density index's cell geometry and exact support test. Rename the
  // shared scan's slot variable in these shaders to distinguish source rows from query rows.
  const pilotScan = getDensityNeighborScanWGSL(
    getAdaptivePilotContributionWGSL('sourceRow')
  ).replace(/\bsample\b/g, 'sourceRow');
  const rasterScan = getAdaptiveRasterScanWGSL();
  let previousIndexUse: string | undefined;
  const createIndexBindings = (
    chunk: (typeof prepared)[number],
    phase: 'pilot' | 'raster'
  ): WGSLKernelBinding[] => {
    const indexId = `${chunk.chunkId}-${phase}-index`;
    const {
      nodes: indexNodes,
      cellOffsets,
      sortedRows,
      gridCount
    } = createPointNeighborGridIndexNodes(graph, {
      id: indexId,
      positions: chunk.positions,
      gridSize: indexGridSize,
      bounds: indexBounds,
      rowCount: chunk.rowCount
    });
    const order = createGridCellRowOrderNodes(graph, {
      id: `${indexId}-row-order`,
      operation: OPERATION,
      cellOffsets,
      objectIds: sortedRows,
      indexCount: gridCount,
      rowCount: chunk.rowCount
    });
    // The graph plans independent nodes in ready waves. Wait for the last consumer of the
    // previous index so physical index/sort scratch can be reused across chunks and phases.
    const dependency = previousIndexUse;
    for (const node of [...indexNodes, ...order.nodes]) {
      nodes.push(dependency ? {...node, dependsOn: [...(node.dependsOn ?? []), dependency]} : node);
    }
    return [
      {name: 'cellOffsets', view: cellOffsets, type: 'u32', access: 'read'},
      {name: 'sortedIds', view: order.sortedRows, type: 'u32', access: 'read'}
    ];
  };

  for (const [sourceIndex, source] of prepared.entries()) {
    const indexBindings = createIndexBindings(source, 'pilot');
    for (const query of prepared) {
      // Merge the source subtotal once so individually small contributions can add up locally.
      const pilotNode = createWGSLKernelNode(graph, {
        id: `${source.chunkId}-pilot-for-${query.chunkId}`,
        operation: OPERATION,
        variant: `chunk-pilot-${kernel}`,
        invocationCount: query.rowCount,
        workgroupSize: 64,
        bindings: [
          {name: 'queryPositions', view: query.positions, type: 'f32', access: 'read'},
          {name: 'queryWeights', view: query.pointWeights, type: 'f32', access: 'read'},
          {name: 'positions', view: source.positions, type: 'f32', access: 'read'},
          {name: 'pointWeights', view: source.pointWeights, type: 'f32', access: 'read'},
          parameterBinding,
          ...indexBindings,
          {name: 'pilot', view: query.pilot, type: 'f32', access: 'read_write'}
        ],
        declarations: `${factorDeclaration}\n${indexDeclarations}`,
        body: `let own = queryWeights[queryWeightsOffset + index];
  let bandwidth = params[paramsOffset + 4u];
  var total = 0.0;
  if (own > 0.0 && validChunkedAdaptiveParameters(bandwidth, ${ADAPTIVE_SENSITIVITY_WGSL})) {
    let center = vec2f(queryPositions[queryPositionsOffset + 2u * index], queryPositions[queryPositionsOffset + 2u * index + 1u]);
    let radius = SUPPORT_FACTOR * bandwidth;
    let supportSquared = radius * radius;
    ${pilotScan}
  }
  pilot[pilotOffset + index] = ${sourceIndex === 0 ? 'total' : 'pilot[pilotOffset + index] + total'};`
      });
      nodes.push(previousIndexUse ? {...pilotNode, dependsOn: [previousIndexUse]} : pilotNode);
      previousIndexUse = pilotNode.id;
    }
  }

  const weightSum = createTransientView(graph, `${internalId}-weight-sum`, 'float32', 1);
  const logSum = createTransientView(graph, `${internalId}-log-sum`, 'float32', 1);
  for (const {chunkId, pointWeights, pilot, rowCount, logTerms} of prepared) {
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${chunkId}-log-terms`,
        operation: OPERATION,
        variant: 'chunk-log-terms',
        invocationCount: rowCount,
        bindings: [
          {name: 'pointWeights', view: pointWeights, type: 'f32', access: 'read'},
          {name: 'pilot', view: pilot, type: 'f32', access: 'read'},
          {name: 'logTerms', view: logTerms, type: 'f32', access: 'read_write'}
        ],
        body: `let pilotValue = pilot[pilotOffset + index];
  var term = 0.0;
  if (pilotValue > 0.0) {
    term = pointWeights[pointWeightsOffset + index] * log(pilotValue);
  }
  logTerms[logTermsOffset + index] = term;`
      })
    );
  }
  nodes.push(
    ...new GPUReduction({
      id: `${internalId}-weight-sum`,
      input: pointWeightVector,
      output: weightSum,
      operation: 'sum'
    }).getCommandNodes(graph),
    ...new GPUReduction({
      id: `${internalId}-log-sum`,
      input: logTermVector,
      output: logSum,
      operation: 'sum'
    }).getCommandNodes(graph)
  );

  const raster = createTransientView(graph, `${internalId}-raster`, 'float32', cellCount);
  for (const [index, chunk] of prepared.entries()) {
    const {chunkId, positions, pointWeights, pilot, bandwidths, rowCount} = chunk;
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${chunkId}-point-bandwidths`,
        operation: OPERATION,
        variant: 'chunk-point-bandwidths',
        invocationCount: rowCount,
        workgroupSize: 64,
        bindings: [
          {name: 'pointWeights', view: pointWeights, type: 'f32', access: 'read'},
          {name: 'pilot', view: pilot, type: 'f32', access: 'read'},
          {name: 'logSum', view: logSum, type: 'f32', access: 'read'},
          {name: 'weightSum', view: weightSum, type: 'f32', access: 'read'},
          parameterBinding,
          {name: 'bandwidths', view: bandwidths, type: 'f32', access: 'read_write'}
        ],
        declarations: factorDeclaration,
        body: ADAPTIVE_POINT_BANDWIDTH_WGSL
      })
    );
    const diagnostics = diagnosticViews[index];
    if (diagnostics.pilot) {
      nodes.push(copyDensityChunk(graph, `${chunkId}-publish-pilot`, pilot, diagnostics.pilot));
    }
    if (diagnostics.bandwidths) {
      nodes.push(
        copyDensityChunk(graph, `${chunkId}-publish-bandwidths`, bandwidths, diagnostics.bandwidths)
      );
    }
    const indexBindings = createIndexBindings(chunk, 'raster');
    const gather = createWGSLKernelNode(graph, {
      id: `${chunkId}-gather`,
      operation: OPERATION,
      variant: `chunk-gather-${kernel}`,
      invocationCount: cellCount,
      workgroupSize: 64,
      bindings: [
        {name: 'positions', view: positions, type: 'f32', access: 'read'},
        {name: 'pointWeights', view: pointWeights, type: 'f32', access: 'read'},
        {name: 'bandwidths', view: bandwidths, type: 'f32', access: 'read'},
        parameterBinding,
        ...indexBindings,
        {name: 'raster', view: raster, type: 'f32', access: 'read_write'}
      ],
      declarations: `${rasterDeclarations}\n${indexDeclarations}\n${DENSITY_QUERY_ROUNDING_WGSL}`,
      body: `${getAdaptiveRasterFrameWGSL(true)}
  var total = 0.0;
  if (valid) {
    ${rasterScan}
  }
  raster[rasterOffset + index] = ${index === 0 ? 'total' : 'raster[rasterOffset + index] + total'};`
    });
    nodes.push(gather);
    previousIndexUse = gather.id;
  }

  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${internalId}-finish-raster`,
      operation: OPERATION,
      variant: `chunk-finish-${normalization}`,
      invocationCount: cellCount,
      bindings: [
        parameterBinding,
        {name: 'raster', view: raster, type: 'f32', access: 'read'},
        ...(probability
          ? [{name: 'weightSum', view: weightSum, type: 'f32', access: 'read'} as const]
          : []),
        {name: 'valuesOut', view: output.values, type: 'f32', access: 'read_write'}
      ],
      declarations: `${rasterDeclarations}
const SUPPORT_FACTOR: f32 = ${supportFactor};
${DENSITY_VALUE_WGSL}${ADAPTIVE_PARAMETER_VALIDITY_WGSL}${ADAPTIVE_CHUNK_PARAMETER_VALIDITY_WGSL}`,
      body: `${getAdaptiveRasterFrameWGSL(true)}
  let total = raster[rasterOffset + index];
  ${getAdaptiveRasterResultWGSL(probability)}`
    })
  );
  if (output.weightSum) {
    nodes.push(
      copyDensityChunk(graph, `${internalId}-publish-weight-sum`, weightSum, output.weightSum)
    );
  }
  return nodes;
}
