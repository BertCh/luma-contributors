// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {allocateScratchResource} from '../../analysis-core/kernels/allocate-scratch-resource';
import {
  validateGPUStorageBindingByteLength,
  validateMaximumCount
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  getSegmentTreeSumWGSL,
  SEGMENT_PARTIAL_SUMS_WGSL,
  SEGMENT_WORKGROUP_SIZE
} from '../../analysis-core/kernels/sorted-segment-sums';
import {
  createWGSLDispatchGate,
  createWGSLKernelNode,
  getWGSLKernelBinding,
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {EMBEDDING_CENTERING_WGSL} from '../../analysis-core/kernels/embedding-centering';
import {
  EMBEDDING_MIXTURE_CONTROL_WORD_COUNT,
  EVALUATE_MIXTURE_WGSL,
  getCheckMixtureWGSL,
  getClassifyEmbeddingRowsWGSL,
  getEmbeddingMixtureDeclarations,
  INITIALIZE_MIXTURE_WGSL,
  MIXTURE_DENSITY_WGSL,
  MIXTURE_EVALUATION_TERM_WGSL,
  MIXTURE_MEAN_OFFSET_TERM_WGSL,
  MIXTURE_MEAN_TREE_DECLARATIONS_WGSL,
  MIXTURE_MEAN_TREE_WGSL,
  MIXTURE_VARIANCE_TERM_WGSL,
  PUBLISH_MIXTURE_MODEL_WGSL,
  PUBLISH_MIXTURE_STATUS_WGSL,
  UPDATE_MIXTURE_MEANS_WGSL,
  UPDATE_MIXTURE_MODEL_WGSL
} from './embedding-mixture-kernels';
import type {GPUEmbeddingMixture} from './gpu-embedding-mixture';

const OPERATION = 'GPUEmbeddingMixture';
const ROW_WORKGROUP_SIZE = 64;
const MEAN_PARTIAL_WORD_COUNT = 2;
const GATE_SLOT = {
  rows: 0,
  coefficients: 1,
  statisticTiles: 2,
  statisticMerge: 3,
  varianceTiles: 4,
  varianceMerge: 5
} as const;

/** Materialize one initial evaluation and the gated, budgeted EM updates. */
export function getEmbeddingMixtureNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  contributor: GPUEmbeddingMixture
): GPUCommandNode<Parameters>[] {
  const {id, props, maximumIterations} = contributor;
  const {rowCount, dimensions, componentCount, vectors, mask, parameters, output} = props;
  const {status} = output;
  const coefficientCount = componentCount * dimensions;
  const statisticCount = 4 + componentCount + coefficientCount;
  const modelLength = (componentCount + 2 * coefficientCount) * (maximumIterations > 0 ? 2 : 1);
  const tileCount = Math.ceil(rowCount / SEGMENT_WORKGROUP_SIZE);
  const hasMerge = tileCount > 1;
  const scratchPrefix = `${id}-internal`;
  const declarations = getEmbeddingMixtureDeclarations(
    rowCount,
    dimensions,
    componentCount,
    maximumIterations
  );

  validateGraphChunkBindingRanges(graph, id, {
    vectors,
    mask,
    parameters,
    initialWeights: props.initialWeights,
    initialMeans: props.initialMeans,
    initialVariance: props.initialVariance,
    'output.labels': output.labels,
    'output.responsibilities': output.responsibilities,
    'output.weights': output.weights,
    'output.means': output.means,
    'output.variance': output.variance,
    'output.logLikelihood': output.logLikelihood,
    'output.validity': output.validity,
    ...Object.fromEntries(
      Object.entries(status).map(([name, view]) => [`output.status.${name}`, view])
    )
  });
  const limits = graph.device.limits;
  validateMaximumCount(
    id,
    'storage bindings per dispatch',
    8,
    limits.maxStorageBuffersPerShaderStage
  );
  validateMaximumCount(
    id,
    'tree workgroup size X',
    SEGMENT_WORKGROUP_SIZE,
    limits.maxComputeWorkgroupSizeX
  );
  validateMaximumCount(
    id,
    'tree invocations per workgroup',
    SEGMENT_WORKGROUP_SIZE,
    limits.maxComputeInvocationsPerWorkgroup
  );
  validateMaximumCount(
    id,
    'tree workgroup storage byteLength',
    SEGMENT_WORKGROUP_SIZE * MEAN_PARTIAL_WORD_COUNT * Float32Array.BYTES_PER_ELEMENT,
    limits.maxComputeWorkgroupStorageSize
  );
  for (const [name, length] of Object.entries({
    'row classes scratch': rowCount,
    'row log densities scratch': 2 * rowCount,
    'statistics scratch': statisticCount,
    'model scratch': modelLength,
    'control scratch': EMBEDDING_MIXTURE_CONTROL_WORD_COUNT,
    'dispatch gate scratch': 3 * Object.keys(GATE_SLOT).length,
    ...(hasMerge
      ? {'tile partials scratch': MEAN_PARTIAL_WORD_COUNT * tileCount * statisticCount}
      : {}),
    ...(maximumIterations > 0
      ? {
          'next means scratch': coefficientCount,
          'mean offset totals scratch': coefficientCount,
          'variance totals scratch': coefficientCount
        }
      : {})
  })) {
    const byteLength = length * Uint32Array.BYTES_PER_ELEMENT;
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      name,
      byteLength,
      'reduce rowCount, dimensions or componentCount'
    );
    validateMaximumCount(id, `${name} byteLength`, byteLength, limits.maxBufferSize);
  }
  // The published graph has no resource-ID lookup or rollback API. Retry occupied
  // transient labels at declaration so a collision cannot strand earlier allocations.
  const gate = createWGSLDispatchGate(graph, {
    id: `${scratchPrefix}-dispatch`,
    operation: OPERATION,
    shapes: [
      [rowCount, ROW_WORKGROUP_SIZE],
      [coefficientCount, ROW_WORKGROUP_SIZE],
      [statisticCount * tileCount * SEGMENT_WORKGROUP_SIZE, SEGMENT_WORKGROUP_SIZE],
      [statisticCount * SEGMENT_WORKGROUP_SIZE, SEGMENT_WORKGROUP_SIZE],
      [coefficientCount * tileCount * SEGMENT_WORKGROUP_SIZE, SEGMENT_WORKGROUP_SIZE],
      [coefficientCount * SEGMENT_WORKGROUP_SIZE, SEGMENT_WORKGROUP_SIZE]
    ]
  });
  function scratch<Format extends 'uint32' | 'float32'>(
    name: string,
    format: Format,
    length: number
  ): GraphDataView<Format> {
    return allocateScratchResource(`${scratchPrefix}-${name}`, resourceId =>
      createTransientView(graph, resourceId, format, length)
    );
  }
  const model = scratch('model', 'float32', modelLength);
  const control = scratch('control', 'uint32', EMBEDDING_MIXTURE_CONTROL_WORD_COUNT);
  const rowClasses = scratch('row-classes', 'uint32', rowCount);
  const rowLogDensities = scratch('row-log-densities', 'float32', 2 * rowCount);
  const statistics = scratch('statistics', 'float32', statisticCount);
  // The variance and expectation reductions use this buffer at different points in a sweep.
  const tilePartials = hasMerge
    ? scratch('tile-partials', 'float32', MEAN_PARTIAL_WORD_COUNT * statisticCount * tileCount)
    : undefined;
  const bind = getWGSLKernelBinding;
  const readVectors = bind('vectors', vectors);
  const readParameters = bind('parameters', parameters);
  const readRows = bind('rowClasses', rowClasses);
  const readModel = bind('model', model);
  const readControl = bind('control', control);
  const writeControl = bind('control', control, 'read_write');
  const readStatistics = bind('statistics', statistics);
  const readResponsibilities = bind('responsibilities', output.responsibilities);

  const nodes: GPUCommandNode<Parameters>[] = [];
  function addReduction(
    nodeId: string,
    termCount: number,
    terms: string,
    bindings: readonly WGSLKernelBinding[],
    totals: GraphDataView<'float32'>,
    {
      gateSlots,
      termDeclarations = '',
      compensated = false
    }: {
      gateSlots?: readonly [tiles: number, merge: number];
      termDeclarations?: string;
      compensated?: boolean;
    } = {}
  ): void {
    const reductionDeclarations = `${declarations}
const TERM_COUNT = ${termCount}u;
const TILE_SIZE = ${SEGMENT_WORKGROUP_SIZE}u;
${compensated ? MIXTURE_MEAN_TREE_DECLARATIONS_WGSL : SEGMENT_PARTIAL_SUMS_WGSL}`;
    const reduce = compensated ? MIXTURE_MEAN_TREE_WGSL : getSegmentTreeSumWGSL();
    const initializePartials = compensated
      ? 'var partialSum = 0.0;\nvar partialCorrection = 0.0;'
      : 'var partialSum = 0.0;';
    const writeTotal = `destination[destinationOffset + workgroupIndex] = ${
      compensated ? 'meanPartials[0].x + meanPartials[0].y' : 'partialSums[0]'
    };`;
    // Rounding the pair to a scalar here could drop the correction before tiles cancel.
    const writeTile =
      compensated && tilePartials
        ? `let position = destinationOffset + ${MEAN_PARTIAL_WORD_COUNT}u * workgroupIndex;
  destination[position] = meanPartials[0].x;
  destination[position + 1u] = meanPartials[0].y;`
        : writeTotal;
    const readTile = compensated
      ? `let position = sourceOffset +
    ${MEAN_PARTIAL_WORD_COUNT}u * (localInvocationIndex * TERM_COUNT + workgroupIndex);
  partialSum = source[position];
  partialCorrection = source[position + 1u];`
      : 'partialSum = source[sourceOffset + localInvocationIndex * TERM_COUNT + workgroupIndex];';
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${nodeId}-tiles`,
        operation: OPERATION,
        variant: 'tree-tiles',
        invocationCount: tileCount * termCount * SEGMENT_WORKGROUP_SIZE,
        workgroupSize: SEGMENT_WORKGROUP_SIZE,
        guardIndex: false,
        declarations: `${reductionDeclarations}\n${termDeclarations}`,
        bindings: [...bindings, bind('destination', tilePartials ?? totals, 'read_write')],
        ...(gateSlots ? gate.getGate(gateSlots[0]) : {}),
        body: `let statistic = workgroupIndex % TERM_COUNT;
let row = (workgroupIndex / TERM_COUNT) * TILE_SIZE + localInvocationIndex;
${initializePartials}
if (index < INVOCATION_COUNT && row < ROW_COUNT) {
  ${terms}
}
${reduce}
if (index < INVOCATION_COUNT && localInvocationIndex == 0u) {
  ${writeTile}
}`
      })
    );
    if (!tilePartials) return;
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${nodeId}-merge`,
        operation: OPERATION,
        variant: 'tree-merge',
        invocationCount: termCount * SEGMENT_WORKGROUP_SIZE,
        workgroupSize: SEGMENT_WORKGROUP_SIZE,
        guardIndex: false,
        declarations: `${reductionDeclarations}\nconst TILE_COUNT = ${tileCount}u;`,
        bindings: [bind('source', tilePartials), bind('destination', totals, 'read_write')],
        ...(gateSlots ? gate.getGate(gateSlots[1]) : {}),
        body: `${initializePartials}
if (index < INVOCATION_COUNT && localInvocationIndex < TILE_COUNT) {
  ${readTile}
}
${reduce}
if (index < INVOCATION_COUNT && localInvocationIndex == 0u) {
  ${writeTotal}
}`
      })
    );
  }

  function addEvaluation(nodeId: string, gated: boolean): void {
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${nodeId}-evaluate`,
        operation: OPERATION,
        variant: 'log-sum-exp',
        invocationCount: rowCount,
        workgroupSize: ROW_WORKGROUP_SIZE,
        declarations: `${declarations}\n${MIXTURE_DENSITY_WGSL}`,
        bindings: [
          readVectors,
          readRows,
          readModel,
          readControl,
          readParameters,
          bind('labels', output.labels, 'read_write'),
          bind('responsibilities', output.responsibilities, 'read_write'),
          bind('rowLogDensities', rowLogDensities, 'read_write')
        ],
        ...(gated ? gate.getGate(GATE_SLOT.rows) : {}),
        body: EVALUATE_MIXTURE_WGSL
      })
    );
    addReduction(
      `${nodeId}-statistics`,
      statisticCount,
      MIXTURE_EVALUATION_TERM_WGSL,
      [readRows, readVectors, readResponsibilities, bind('rowLogDensities', rowLogDensities)],
      statistics,
      {
        compensated: true,
        gateSlots: gated ? [GATE_SLOT.statisticTiles, GATE_SLOT.statisticMerge] : undefined
      }
    );
    // Gate writes cannot themselves be indirect. Once stopped, this one lane exits
    // before reading partials left behind by skipped dispatches.
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${nodeId}-check`,
        operation: OPERATION,
        variant: 'stop-or-continue',
        // contract-allow: single-invocation counts at most 16 fitted component masses.
        invocationCount: 1,
        declarations,
        bindings: [readStatistics, readParameters, writeControl, gate.binding],
        body: getCheckMixtureWGSL(gate.armWGSL, gate.disarmWGSL)
      })
    );
  }

  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-initialize`,
      operation: OPERATION,
      variant: 'initial-model',
      // contract-allow: single-invocation loads at most 16 weights and 2048 mean/variance pairs.
      invocationCount: 1,
      declarations,
      bindings: [
        readParameters,
        bind('initialWeights', props.initialWeights),
        bind('initialMeans', props.initialMeans),
        bind('initialVariance', props.initialVariance),
        bind('model', model, 'read_write'),
        writeControl
      ],
      body: INITIALIZE_MIXTURE_WGSL
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-row-classes`,
      operation: OPERATION,
      variant: 'usable-rows',
      invocationCount: rowCount,
      workgroupSize: ROW_WORKGROUP_SIZE,
      declarations,
      bindings: [
        readVectors,
        bind('rowClasses', rowClasses, 'read_write'),
        ...(mask ? [bind('mask', mask)] : [])
      ],
      body: getClassifyEmbeddingRowsWGSL(Boolean(mask))
    })
  );
  addEvaluation(`${id}-initial`, false);

  if (maximumIterations > 0) {
    const nextMeans = scratch('next-means', 'float32', coefficientCount);
    const meanOffsetTotals = scratch('mean-offset-totals', 'float32', coefficientCount);
    const varianceTotals = scratch('variance-totals', 'float32', coefficientCount);
    const readNextMeans = bind('nextMeans', nextMeans);
    const readMeanOffsetTotals = bind('meanOffsetTotals', meanOffsetTotals);
    const coefficientReductionSlots = [GATE_SLOT.varianceTiles, GATE_SLOT.varianceMerge] as const;
    for (let iteration = 0; iteration < maximumIterations; iteration++) {
      const nodeId = `${id}-update-${iteration + 1}`;
      nodes.push(
        createWGSLKernelNode(graph, {
          id: `${nodeId}-means`,
          operation: OPERATION,
          variant: 'weighted-means',
          invocationCount: coefficientCount,
          workgroupSize: ROW_WORKGROUP_SIZE,
          declarations,
          bindings: [readModel, readStatistics, bind('nextMeans', nextMeans, 'read_write')],
          ...gate.getGate(GATE_SLOT.coefficients),
          body: UPDATE_MIXTURE_MEANS_WGSL
        })
      );
      addReduction(
        `${nodeId}-mean-offset`,
        coefficientCount,
        MIXTURE_MEAN_OFFSET_TERM_WGSL,
        [readVectors, readResponsibilities, readNextMeans],
        meanOffsetTotals,
        {
          compensated: true,
          gateSlots: coefficientReductionSlots,
          termDeclarations: EMBEDDING_CENTERING_WGSL
        }
      );
      addReduction(
        `${nodeId}-variance`,
        coefficientCount,
        MIXTURE_VARIANCE_TERM_WGSL,
        [readVectors, readResponsibilities, readNextMeans, readMeanOffsetTotals, readStatistics],
        varianceTotals,
        {
          gateSlots: coefficientReductionSlots,
          termDeclarations: EMBEDDING_CENTERING_WGSL
        }
      );
      nodes.push(
        createWGSLKernelNode(graph, {
          id: `${nodeId}-model`,
          operation: OPERATION,
          variant: 'update-parameters',
          invocationCount: coefficientCount,
          workgroupSize: ROW_WORKGROUP_SIZE,
          declarations,
          bindings: [
            readStatistics,
            readNextMeans,
            readMeanOffsetTotals,
            bind('varianceTotals', varianceTotals),
            readParameters,
            bind('model', model, 'read_write'),
            writeControl
          ],
          ...gate.getGate(GATE_SLOT.coefficients),
          body: UPDATE_MIXTURE_MODEL_WGSL
        })
      );
      addEvaluation(nodeId, true);
    }
  }
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-publish-model`,
      operation: OPERATION,
      variant: 'publish-model',
      invocationCount: coefficientCount,
      workgroupSize: ROW_WORKGROUP_SIZE,
      declarations,
      bindings: [
        readModel,
        readControl,
        bind('weights', output.weights, 'read_write'),
        bind('means', output.means, 'read_write'),
        bind('varianceOut', output.variance, 'read_write')
      ],
      body: PUBLISH_MIXTURE_MODEL_WGSL
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-publish-status`,
      operation: OPERATION,
      variant: 'publish-status',
      invocationCount: 1,
      declarations,
      bindings: [
        readControl,
        bind('validityOut', output.validity, 'read_write'),
        bind('invalidCountOut', status.invalidCount, 'read_write'),
        bind('emptyComponentCountOut', status.emptyComponentCount, 'read_write'),
        bind('iterationCountOut', status.iterationCount, 'read_write'),
        bind('convergedOut', status.converged, 'read_write'),
        bind('iterationLimitReachedOut', status.iterationLimitReached, 'read_write'),
        bind('logLikelihoodOut', output.logLikelihood, 'read_write')
      ],
      body: PUBLISH_MIXTURE_STATUS_WGSL
    })
  );
  return nodes;
}
