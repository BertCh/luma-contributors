// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../../../analysis-core/kernels/wgsl-kernel-nodes';
import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../../../analysis-core/kernels/wgsl-common';
import {RUNOFF_DEPTH_ARITHMETIC_WGSL} from '../../terrain-surface-runoff-kernels';
import {GPU_TERRAIN_SURFACE_RUNOFF_PARAMETER_LENGTH} from '../../terrain-surface-runoff-parameters';
import type {
  GPUTerrainRunoffEnsembleOutput,
  GPUTerrainRunoffEnsembleProps,
  GPUTerrainRunoffEnsembleWorld
} from './gpu-terrain-runoff-ensemble';
import {RUNOFF_ENSEMBLE_OPERATION} from './runoff-ensemble-parameters';

const THRESHOLD_WGSL = /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
fn isUsableThreshold(threshold: f32) -> bool {
  return isFiniteValue(threshold) && threshold >= 0.0;
}`;

/** Use the declared grid and preserve every caller forcing word bit for bit. */
export function prepareRunoffEnsembleParameters<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  source: GraphDataView<'float32'>,
  geometryWords: Uint32Array
) {
  const length = GPU_TERRAIN_SURFACE_RUNOFF_PARAMETER_LENGTH;
  const words = createTransientView(graph, `${id}-internal-native-parameters`, 'uint32', length);
  const sourceWords = graph.createDataView(source.buffer, {format: 'uint32', length});
  const prepare = createWGSLKernelNode(graph, {
    id: `${id}-prepare-native-parameters`,
    operation: RUNOFF_ENSEMBLE_OPERATION,
    variant: 'prepare-native-parameters',
    invocationCount: length,
    bindings: [
      getWGSLKernelBinding('worldWords', sourceWords),
      getWGSLKernelBinding('nativeWords', words, 'read_write')
    ],
    body: /* wgsl */ `
  var word: u32;
  switch index {
    ${Array.from(geometryWords, (word, index) => `case ${index}u: { word = ${word}u; }`).join('\n    ')}
    default: { word = worldWords[worldWordsOffset + index]; }
  }
  nativeWords[nativeWordsOffset + index] = word;`
  });
  return {prepare, parameters: graph.createDataView(words.buffer, {format: 'float32', length})};
}

export function getRunoffEnsembleFoldNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  cellCount: number,
  depthThreshold: GPUTerrainRunoffEnsembleProps['depthThreshold'],
  worlds: readonly GPUTerrainRunoffEnsembleWorld[],
  output: GPUTerrainRunoffEnsembleOutput
) {
  const counts = createTransientView(
    graph,
    `${id}-internal-exceedance-counts`,
    'uint32x2',
    cellCount
  );
  const read = getWGSLKernelBinding;
  const countBinding = read('counts', counts, 'read_write');
  const invalidCount = read('invalidCount', output.status.invalidCount, 'read_write');
  const threshold = read('depthThreshold', depthThreshold);
  const operation = RUNOFF_ENSEMBLE_OPERATION;

  return [
    createWGSLKernelNode(graph, {
      id: `${id}-reset-fold`,
      operation,
      variant: 'reset-fold',
      invocationCount: cellCount,
      bindings: [countBinding, invalidCount],
      body: /* wgsl */ `
  let cell = countsOffset + 2u * index;
  counts[cell] = 0u;
  counts[cell + 1u] = 0u;
  if (index == 0u) { invalidCount[invalidCountOffset] = 0u; }`
    }),
    ...worlds.map((world, worldIndex) =>
      createWGSLKernelNode(graph, {
        id: `${id}-fold-world-${worldIndex}`,
        operation,
        variant: 'fold-depth-exceedance',
        invocationCount: cellCount,
        bindings: [
          read('complete', world.output.status.complete),
          read('cellValidity', world.output.validity),
          read('depth', world.state.depth),
          read('depthRemainder', world.state.depthRemainder),
          threshold,
          countBinding,
          invalidCount
        ],
        declarations: THRESHOLD_WGSL + RUNOFF_DEPTH_ARITHMETIC_WGSL,
        body: /* wgsl */ `
  if (complete[completeOffset] != 1u) {
    if (index == 0u) { invalidCount[invalidCountOffset] += 1u; }
    return;
  }
  if (cellValidity[cellValidityOffset + index] == 0u) { return; }
  let depthWords = vec2<f32>(depth[depthOffset + index], depthRemainder[depthRemainderOffset + index]);
  let waterDepth = depthWords.x + depthWords.y;
  if (!isFiniteValue(waterDepth) || waterDepth < 0.0) { return; }
  let cell = countsOffset + 2u * index;
  let threshold = depthThreshold[depthThresholdOffset];
  counts[cell] += 1u;
  if (isUsableThreshold(threshold)) {
    let difference = addRunoffChange(depthWords, -threshold);
    if (difference.x > 0.0 || (difference.x == 0.0 && difference.y > 0.0)) {
      counts[cell + 1u] += 1u;
    }
  }`
      })
    ),
    createWGSLKernelNode(graph, {
      id: `${id}-publish-fold`,
      operation,
      variant: 'publish-depth-exceedance',
      invocationCount: cellCount,
      bindings: [
        read('counts', counts),
        threshold,
        read('invalidCount', output.status.invalidCount),
        read('validCount', output.validCount, 'read_write'),
        read('validity', output.validity, 'read_write'),
        read('exceedanceProbability', output.exceedanceProbability, 'read_write'),
        read('complete', output.status.complete, 'read_write')
      ],
      declarations: `${THRESHOLD_WGSL}\n${GET_NAN_WGSL}`,
      body: /* wgsl */ `
  let cell = countsOffset + 2u * index;
  let denominator = counts[cell];
  let thresholdValid = isUsableThreshold(depthThreshold[depthThresholdOffset]);
  let usable = thresholdValid && denominator != 0u;
  validCount[validCountOffset + index] = denominator;
  validity[validityOffset + index] = select(0u, 1u, usable);
  var probability = getNaN();
  if (usable) { probability = f32(counts[cell + 1u]) / f32(denominator); }
  exceedanceProbability[exceedanceProbabilityOffset + index] = probability;
  if (index == 0u) {
    complete[completeOffset] = select(0u, 1u, thresholdValid && invalidCount[invalidCountOffset] == 0u);
  }`
    })
  ];
}
