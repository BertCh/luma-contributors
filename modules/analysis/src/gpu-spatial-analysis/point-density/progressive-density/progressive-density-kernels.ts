// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GET_NAN_WGSL, IS_FINITE_VALUE_BITS_WGSL} from '../../../analysis-core/kernels/wgsl-common';
import {createWGSLKernelNode} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import {GPUPointDensity} from '../gpu-point-density';
import type {GPUProgressiveDensityProps} from './gpu-progressive-density';
import {MAXIMUM_PROGRESSIVE_DENSITY_TOTAL} from './progressive-density-parameters';

const OPERATION = 'GPUProgressiveDensity';

export function createProgressiveDensityNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: GPUProgressiveDensityProps
): readonly GPUCommandNode<Parameters>[] {
  const {positions, weights, parameters, populationRowCount, gridSize, state, output} = props;
  const batchRowCount = positions.length;
  const cellCount = output.values.length;
  const decision = createTransientView(graph, `${id}-batch-decision`, 'uint32', 1);
  const nodes: GPUCommandNode<Parameters>[] = [
    createWGSLKernelNode(graph, {
      id: `${id}-prepare-batch`,
      operation: OPERATION,
      variant: 'prepare-batch',
      invocationCount: 1,
      bindings: [
        {name: 'batchParameters', view: parameters, type: 'u32', access: 'read'},
        {name: 'progress', view: state.progress, type: 'u32', access: 'read_write'},
        {name: 'decision', view: decision, type: 'u32', access: 'read_write'}
      ],
      constants: {
        BATCH_ROW_COUNT: batchRowCount,
        POPULATION_ROW_COUNT: populationRowCount,
        MAXIMUM_TOTAL: MAXIMUM_PROGRESSIVE_DENSITY_TOTAL
      },
      declarations: /* wgsl */ `
override BATCH_ROW_COUNT: u32;
override POPULATION_ROW_COUNT: u32;
override MAXIMUM_TOTAL: u32;
`,
      body: /* wgsl */ `
  let rowOffset = batchParameters[batchParametersOffset];
  let remainingRowCount = batchParameters[batchParametersOffset + 1u];
  let maximumContribution = batchParameters[batchParametersOffset + 2u];
  let retainedCap = progress[progressOffset + 2u];
  decision[decisionOffset] = 0u;
  if (rowOffset != progress[progressOffset] ||
      rowOffset > POPULATION_ROW_COUNT - BATCH_ROW_COUNT) {
    return;
  }
  if (remainingRowCount != POPULATION_ROW_COUNT - rowOffset - BATCH_ROW_COUNT ||
      maximumContribution > MAXIMUM_TOTAL / max(POPULATION_ROW_COUNT, 1u)) {
    return;
  }
  ${weights ? '' : 'if (maximumContribution != 1u) { return; }'}
  let encodedCap = maximumContribution + 1u;
  if (retainedCap != 0u && retainedCap != encodedCap) {
    return;
  }
  progress[progressOffset + 2u] = encodedCap;
  decision[decisionOffset] = 1u;
`
    })
  ];

  let batchGrid: GraphDataView<'float32'> | undefined;
  if (batchRowCount > 0) {
    const finitePositions = createTransientView(
      graph,
      `${id}-finite-positions`,
      'float32x2',
      batchRowCount
    );
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-sanitize-positions`,
        operation: OPERATION,
        variant: 'sanitize-positions',
        invocationCount: batchRowCount,
        bindings: [
          {name: 'positionWords', view: positions, type: 'u32', access: 'read'},
          {name: 'finiteWords', view: finitePositions, type: 'u32', access: 'read_write'}
        ],
        declarations: IS_FINITE_VALUE_BITS_WGSL,
        body: /* wgsl */ `
  let sourceIndex = positionWordsOffset + 2u * index;
  let destination = finiteWordsOffset + 2u * index;
  let xWord = positionWords[sourceIndex];
  let yWord = positionWords[sourceIndex + 1u];
  let isFinitePosition = isFiniteValueBits(xWord) && isFiniteValueBits(yWord);
  // The largest finite positive float32 exceeds the supported narrow-grid endpoints.
  let outsideWord = 0x7f7fffffu;
  finiteWords[destination] = select(outsideWord, xWord, isFinitePosition);
  finiteWords[destination + 1u] = select(outsideWord, yWord, isFinitePosition);
`
      })
    );
    let boundedWeights: GraphDataView<'float32'> | undefined;
    if (weights) {
      boundedWeights = createTransientView(
        graph,
        `${id}-bounded-weights`,
        'float32',
        batchRowCount
      );
      nodes.push(
        createWGSLKernelNode(graph, {
          id: `${id}-validate-weights`,
          operation: OPERATION,
          variant: 'validate-weights',
          invocationCount: batchRowCount,
          bindings: [
            {name: 'weightWords', view: weights, type: 'u32', access: 'read'},
            {name: 'decision', view: decision, type: 'u32', access: 'read'},
            {name: 'progress', view: state.progress, type: 'atomic<u32>', access: 'read_write'},
            {name: 'boundedWeights', view: boundedWeights, type: 'u32', access: 'read_write'}
          ],
          body: /* wgsl */ `
  let destination = boundedWeightsOffset + index;
  boundedWeights[destination] = 0u;
  if (decision[decisionOffset] == 0u) { return; }
  let word = weightWords[weightWordsOffset + index];
  // Accept both zero signs. Check the word before float arithmetic to catch subnormals too.
  if ((word & 0x7fffffffu) == 0u) { return; }
  let maximumContribution = atomicLoad(&progress[progressOffset + 2u]) - 1u;
  if (word < 0x3f800000u || word > bitcast<u32>(f32(maximumContribution))) {
    atomicAdd(&progress[progressOffset + 1u], 1u);
    return;
  }
  let weight = bitcast<f32>(word);
  if (weight != floor(weight)) {
    atomicAdd(&progress[progressOffset + 1u], 1u);
    return;
  }
  boundedWeights[destination] = word;
`
        })
      );
    }
    batchGrid = createTransientView(graph, `${id}-batch-grid`, 'float32', cellCount);
    // Ordinary point density chooses the bounds representation and binning for both censuses.
    nodes.push(
      ...new GPUPointDensity({
        id: `${id}-batch-density`,
        positions: finitePositions,
        weights: boundedWeights,
        output: {values: batchGrid},
        statistic: weights ? 'sum' : 'count',
        sumAccumulation: 'atomic',
        gridSize,
        bounds: props.bounds
      }).getCommandNodes(graph)
    );
  }

  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-publish-progress`,
      operation: OPERATION,
      variant: 'publish-progress',
      invocationCount: 1,
      bindings: [
        {name: 'decision', view: decision, type: 'u32', access: 'read'},
        {name: 'progress', view: state.progress, type: 'u32', access: 'read_write'},
        {name: 'countedRows', view: output.rowCount, type: 'u32', access: 'read_write'},
        {name: 'coverage', view: output.coverage, type: 'f32', access: 'read_write'},
        {name: 'complete', view: output.status.complete, type: 'u32', access: 'read_write'},
        {
          name: 'approximation',
          view: output.status.approximation,
          type: 'u32',
          access: 'read_write'
        },
        {name: 'invalidCount', view: output.status.invalidCount, type: 'u32', access: 'read_write'}
      ],
      constants: {BATCH_ROW_COUNT: batchRowCount, POPULATION_ROW_COUNT: populationRowCount},
      declarations: /* wgsl */ `
override BATCH_ROW_COUNT: u32;
override POPULATION_ROW_COUNT: u32;
`,
      body: /* wgsl */ `
  let consumed = progress[progressOffset] + select(0u, BATCH_ROW_COUNT, decision[decisionOffset] != 0u);
  progress[progressOffset] = consumed;
  let rejected = progress[progressOffset + 1u];
  let counted = consumed - rejected;
  let usable = rejected == 0u && progress[progressOffset + 2u] != 0u;
  countedRows[countedRowsOffset] = counted;
  invalidCount[invalidCountOffset] = rejected;
  coverage[coverageOffset] = select(
    f32(counted) / f32(max(POPULATION_ROW_COUNT, 1u)), 1.0, POPULATION_ROW_COUNT == 0u
  );
  complete[completeOffset] = u32(usable && consumed == POPULATION_ROW_COUNT);
  approximation[approximationOffset] = u32(usable && consumed < POPULATION_ROW_COUNT);
`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-publish-interval`,
      operation: OPERATION,
      variant: 'publish-interval',
      invocationCount: cellCount,
      bindings: [
        {name: 'progress', view: state.progress, type: 'u32', access: 'read'},
        {
          name: 'runningSum',
          view: state.sum,
          type: 'u32',
          access: batchGrid ? 'read_write' : 'read'
        },
        {name: 'densityValues', view: output.values, type: 'f32', access: 'read_write'},
        {name: 'densityUpper', view: output.upperBound, type: 'f32', access: 'read_write'},
        ...(batchGrid
          ? ([
              {name: 'decision', view: decision, type: 'u32', access: 'read'},
              {name: 'batchGrid', view: batchGrid, type: 'f32', access: 'read'}
            ] as const)
          : [])
      ],
      constants: {POPULATION_ROW_COUNT: populationRowCount},
      declarations: /* wgsl */ `
override POPULATION_ROW_COUNT: u32;
${GET_NAN_WGSL}
`,
      body: /* wgsl */ `
  let cell = runningSumOffset + index;
  var observed = runningSum[cell];
  ${
    batchGrid
      ? `
  if (decision[decisionOffset] != 0u) {
    observed += u32(batchGrid[batchGridOffset + index]);
    runningSum[cell] = observed;
  }
  `
      : ''
  }
  let encodedCap = progress[progressOffset + 2u];
  if (encodedCap == 0u || progress[progressOffset + 1u] != 0u) {
    densityValues[densityValuesOffset + index] = getNaN();
    densityUpper[densityUpperOffset + index] = getNaN();
    return;
  }
  let remainingRowCount = POPULATION_ROW_COUNT - progress[progressOffset];
  let unseenBudget = remainingRowCount * (encodedCap - 1u);
  densityValues[densityValuesOffset + index] = f32(observed);
  densityUpper[densityUpperOffset + index] = f32(observed + unseenBudget);
`
    })
  );
  return nodes;
}
