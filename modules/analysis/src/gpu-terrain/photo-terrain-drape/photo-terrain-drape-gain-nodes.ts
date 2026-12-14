// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUReduction, GPUSort} from '@luma.gl/graph/gpu-primitives';
import {
  createWGSLDispatchGate,
  getWGSLKernelBinding,
  type WGSLKernelProps
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {PhotoTerrainDrapeBuildProps} from './gpu-photo-terrain-drape';
import {
  DRAPE_ADD_EDGE_BODY,
  DRAPE_ADD_EDGE_WGSL,
  DRAPE_ELIMINATE_BODY,
  DRAPE_GAINS_BODY,
  DRAPE_MATRIX_WGSL,
  DRAPE_MATRIX_WRITE_WGSL,
  DRAPE_MEDIAN_BODY,
  DRAPE_MEDIAN_WGSL,
  DRAPE_OVERLAP_BODY,
  DRAPE_OVERLAP_WGSL
} from './photo-terrain-drape-gain-kernels';
import {DRAPE_GAIN_FINITE_WGSL, DRAPE_SETTINGS_WGSL} from './photo-terrain-drape-kernels';
import {
  GAIN_FIT_ROUNDS,
  PHOTO_TERRAIN_DRAPE_OPERATION,
  PHOTO_TERRAIN_DRAPE_WORKGROUP_SIZE
} from './photo-terrain-drape-parameters';

/** @internal */
export type DrapeKernelDescription<Parameters> = Omit<
  WGSLKernelProps<Parameters>,
  'operation' | 'workgroupSize'
>;

type DeclareDrapeKernel<Parameters> = (
  kernel: DrapeKernelDescription<Parameters>
) => GPUCommandNode<Parameters>;

const CHANNELS = ['red', 'green', 'blue'] as const;

function getOverlapNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: PhotoTerrainDrapeBuildProps,
  samples: readonly GraphDataView<'float32x4'>[],
  edgeCenters: GraphDataView<'float32x4'>,
  edgeWeights: GraphDataView<'float32'>,
  weightSum: GraphDataView<'float32'>,
  declareKernel: DeclareDrapeKernel<Parameters>
): GPUCommandNode<Parameters>[] {
  const {id, pairs, cellCount, parameters, overlapRows, pairKeyBits} = props;
  const channelKeys = CHANNELS.map(channel =>
    createTransientView(graph, `${id}-${channel}-ratio-keys`, 'uint32', overlapRows)
  );
  const pairKeys = createTransientView(graph, `${id}-pair-keys`, 'uint32', overlapRows);
  const ratioSorted = createTransientView(graph, `${id}-ratio-sorted`, 'uint32', overlapRows);
  const ratioSortedPairs = createTransientView(
    graph,
    `${id}-ratio-sorted-pairs`,
    'uint32',
    overlapRows
  );
  const groupedPairs = createTransientView(graph, `${id}-grouped-pairs`, 'uint32', overlapRows);
  const groupedRatios = createTransientView(graph, `${id}-grouped-ratios`, 'uint32', overlapRows);
  const nodes = pairs.map(([first, second], index) =>
    declareKernel({
      id: `${id}-overlap-${first}-${second}-differences`,
      variant: 'overlap-log-differences',
      invocationCount: cellCount,
      bindings: [
        getWGSLKernelBinding('settings', parameters),
        getWGSLKernelBinding('firstSamples', samples[first]),
        getWGSLKernelBinding('secondSamples', samples[second]),
        ...CHANNELS.map((channel, channelIndex) =>
          getWGSLKernelBinding(`${channel}Keys`, channelKeys[channelIndex], 'read_write')
        ),
        getWGSLKernelBinding('pairKeys', pairKeys, 'read_write')
      ],
      declarations: DRAPE_OVERLAP_WGSL,
      constants: {PAIR_INDEX: index},
      body: DRAPE_OVERLAP_BODY
    })
  );
  for (const [channelIndex, channel] of CHANNELS.entries()) {
    nodes.push(
      ...new GPUSort({
        id: `${id}-${channel}-sort-ratios`,
        algorithm: 'radix',
        keys: channelKeys[channelIndex],
        values: pairKeys,
        outputKeys: ratioSorted,
        outputValues: ratioSortedPairs
      }).getCommandNodes(graph),
      // Stable grouping preserves the ordered float key sequence within each pair.
      ...new GPUSort({
        id: `${id}-${channel}-group-pairs`,
        algorithm: 'radix',
        keyBits: pairKeyBits,
        keys: ratioSortedPairs,
        values: ratioSorted,
        outputKeys: groupedPairs,
        outputValues: groupedRatios
      }).getCommandNodes(graph),
      declareKernel({
        id: `${id}-${channel}-medians`,
        variant: 'overlap-medians',
        invocationCount: pairs.length,
        bindings: [
          getWGSLKernelBinding('sortedKeys', groupedRatios),
          getWGSLKernelBinding('edgeCenters', edgeCenters, 'read_write'),
          getWGSLKernelBinding('edgeWeights', edgeWeights, 'read_write')
        ],
        declarations: DRAPE_MEDIAN_WGSL,
        constants: {CELL_COUNT: cellCount, CHANNEL: channelIndex},
        body: DRAPE_MEDIAN_BODY
      })
    );
  }
  nodes.push(
    ...new GPUReduction({
      id: `${id}-overlap-weight-sum`,
      input: edgeWeights,
      output: weightSum,
      operation: 'sum'
    }).getCommandNodes(graph)
  );
  return nodes;
}

/** @internal */
export function getPhotoDrapeGainNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: PhotoTerrainDrapeBuildProps,
  samples: readonly GraphDataView<'float32x4'>[],
  summary: GraphDataView<'uint32'>,
  declareKernel: DeclareDrapeKernel<Parameters>
): GPUCommandNode<Parameters>[] {
  const {id, pairs, photos, fitPhotos, matrixLength, parameters, output} = props;
  const photoCount = photos.length;
  const exposureGain = getWGSLKernelBinding('exposureGain', output.exposureGain, 'read_write');
  const whiteBalanceGain = getWGSLKernelBinding(
    'whiteBalanceGain',
    output.whiteBalanceGain,
    'read_write'
  );
  const nodes = [
    declareKernel({
      id: `${id}-unit-gains`,
      variant: 'unit-gains',
      invocationCount: photoCount,
      bindings: [exposureGain, whiteBalanceGain],
      body: /* wgsl */ `
      exposureGain[exposureGainOffset + index] = 1.0;
      let destination = whiteBalanceGainOffset + 3u * index;
      whiteBalanceGain[destination] = 1.0;
      whiteBalanceGain[destination + 1u] = 1.0;
      whiteBalanceGain[destination + 2u] = 1.0;`
    })
  ];
  if (pairs.length === 0) return nodes;

  const fitRows = new Map(fitPhotos.map((photo, row) => [photo, row]));
  const fitCount = fitPhotos.length;
  const matrixWidth = fitCount + 1;
  const matrixShape = {MATRIX_WIDTH: matrixWidth};
  const edgeCenters = createTransientView(graph, `${id}-edge-centers`, 'float32x4', pairs.length);
  const edgeWeights = createTransientView(graph, `${id}-edge-weights`, 'float32', pairs.length);
  const weightSum = createTransientView(graph, `${id}-edge-weight-sum`, 'float32', 1);
  nodes.push(
    ...getOverlapNodes(graph, props, samples, edgeCenters, edgeWeights, weightSum, declareKernel)
  );

  const firstMatrix = createTransientView(graph, `${id}-first-matrix`, 'float32x4', matrixLength);
  const secondMatrix = createTransientView(graph, `${id}-second-matrix`, 'float32x4', matrixLength);
  const solution = createTransientView(graph, `${id}-log-gain-solution`, 'float32x4', fitCount);
  const weightSumBinding = getWGSLKernelBinding('weightSum', weightSum);
  const summaryRead = getWGSLKernelBinding('summary', summary);
  const summaryAtomic = getWGSLKernelBinding('summary', summary, 'atomic');
  const gate = createWGSLDispatchGate(graph, {
    id: `${id}-gain-dispatch`,
    operation: PHOTO_TERRAIN_DRAPE_OPERATION,
    shapes: [matrixLength, 1, fitCount].map(
      length => [length, PHOTO_TERRAIN_DRAPE_WORKGROUP_SIZE] as const
    )
  });
  const getGate = (slot: number, nodeId: string) => {
    const {condition, extraResources} = gate.getGate(slot);
    return {condition: {...condition, id: `${nodeId}-gate`}, extraResources};
  };

  for (let round = 0; round < GAIN_FIT_ROUNDS; round++) {
    const roundId = `${id}-gain-round-${round}`;
    const initializeId = `${roundId}-initialize`;
    nodes.push(
      declareKernel({
        id: `${roundId}-gate`,
        variant: 'gain-round-gate',
        invocationCount: 1,
        bindings: [summaryRead, weightSumBinding, gate.binding],
        body: /* wgsl */ `
          if ((summary[summaryOffset] & 2u) == 0u && weightSum[weightSumOffset] > 0.0) {
            ${gate.armWGSL}
          } else {
            ${gate.disarmWGSL}
          }`
      }),
      declareKernel({
        id: initializeId,
        variant: 'initialize-overlaps',
        invocationCount: matrixLength,
        ...getGate(0, initializeId),
        bindings: [
          getWGSLKernelBinding('settings', parameters),
          weightSumBinding,
          getWGSLKernelBinding('matrix', firstMatrix, 'read_write')
        ],
        declarations: `${DRAPE_SETTINGS_WGSL}${DRAPE_MATRIX_WGSL}${DRAPE_MATRIX_WRITE_WGSL}
          override TOTAL_PHOTOS: u32;`,
        constants: {...matrixShape, TOTAL_PHOTOS: photoCount},
        body: /* wgsl */ `
          let row = index / MATRIX_WIDTH;
          let column = index % MATRIX_WIDTH;
          let meanDegree = 2.0 * weightSum[weightSumOffset] / f32(TOTAL_PHOTOS);
          let penalty = max(MINIMUM_REGULARIZATION, option(8u) * meanDegree);
          writeMatrix(index, vec3f(select(0.0, penalty, row == column)));`
      })
    );
    for (const [pairIndex, [first, second]] of pairs.entries()) {
      const insertId = `${roundId}-overlap-${first}-${second}`;
      nodes.push(
        declareKernel({
          id: insertId,
          variant: 'insert-overlap',
          invocationCount: 1,
          ...getGate(1, insertId),
          bindings: [
            getWGSLKernelBinding('matrix', firstMatrix, 'read_write'),
            getWGSLKernelBinding('edgeCenters', edgeCenters),
            getWGSLKernelBinding('edgeWeights', edgeWeights),
            getWGSLKernelBinding('solution', solution)
          ],
          declarations: DRAPE_ADD_EDGE_WGSL,
          constants: {
            ...matrixShape,
            PAIR_INDEX: pairIndex,
            FIRST_FIT_ROW: fitRows.get(first)!,
            SECOND_FIT_ROW: fitRows.get(second)!,
            REWEIGHT: Number(round > 0)
          },
          body: DRAPE_ADD_EDGE_BODY
        })
      );
    }
    let source = firstMatrix;
    let destination = secondMatrix;
    for (let pivot = 0; pivot < fitCount; pivot++) {
      const pivotId = `${roundId}-eliminate-${pivot}`;
      nodes.push(
        declareKernel({
          id: pivotId,
          variant: 'eliminate-overlap-pivot',
          invocationCount: matrixLength,
          ...getGate(0, pivotId),
          bindings: [
            getWGSLKernelBinding('matrix', source),
            getWGSLKernelBinding('nextMatrix', destination, 'read_write'),
            summaryAtomic
          ],
          declarations: `${DRAPE_GAIN_FINITE_WGSL}${DRAPE_MATRIX_WGSL}override PIVOT: u32;`,
          constants: {...matrixShape, PIVOT: pivot},
          body: DRAPE_ELIMINATE_BODY
        })
      );
      [source, destination] = [destination, source];
    }
    const solveId = `${roundId}-solution`;
    nodes.push(
      declareKernel({
        id: solveId,
        variant: 'store-overlap-solution',
        invocationCount: fitCount,
        ...getGate(2, solveId),
        bindings: [
          getWGSLKernelBinding('matrix', source),
          getWGSLKernelBinding('solution', solution, 'read_write'),
          summaryAtomic
        ],
        declarations: `${DRAPE_GAIN_FINITE_WGSL}${DRAPE_MATRIX_WGSL}`,
        constants: matrixShape,
        body: /* wgsl */ `
        let value = readMatrix(index * MATRIX_WIDTH + MATRIX_WIDTH - 1u);
        if (!finiteVector(value)) {
          atomicOr(&summary[summaryOffset], 2u);
          return;
        }
        let base = solutionOffset + 4u * index;
        solution[base] = value.r;
        solution[base + 1u] = value.g;
        solution[base + 2u] = value.b;`
      })
    );
  }
  for (const [fitRow, photo] of fitPhotos.entries()) {
    nodes.push(
      declareKernel({
        id: `${id}-scatter-gain-${photo}`,
        variant: 'scatter-gain',
        invocationCount: 1,
        bindings: [
          getWGSLKernelBinding('solution', solution),
          exposureGain,
          whiteBalanceGain,
          summaryRead,
          weightSumBinding
        ],
        declarations: 'override FIT_ROW: u32; override OUTPUT_PHOTO: u32;',
        constants: {FIT_ROW: fitRow, OUTPUT_PHOTO: photo},
        body: DRAPE_GAINS_BODY
      })
    );
  }
  return nodes;
}
