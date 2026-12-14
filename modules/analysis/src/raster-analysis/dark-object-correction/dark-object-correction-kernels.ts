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
  GPURasterStatistics,
  type GPURasterBufferBand,
  type GPURasterMetadata
} from '@luma.gl/graph/gpu-raster';
import {captureGraphCommandNodes} from '../../analysis-core/kernels/gpu-contributor-utils';
import {IS_FINITE_VALUE_BITS_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {createWGSLKernelNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {rasterBinding} from '../remote-sensing/raster-kernel-utils';
import {DARK_OBJECT_CORRECTION_OPERATION} from './dark-object-correction-parameters';
import type {GPURasterDarkObjectCorrectionOutput} from './gpu-raster-dark-object-correction';

/** @internal */
export function getDarkObjectCorrectionNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  grid: GPURasterMetadata,
  input: GPURasterBufferBand<'float32'>,
  mask: GraphDataView<'uint32'>,
  output: GPURasterDarkObjectCorrectionOutput
): GPUCommandNode<Parameters>[] {
  const {width, height} = grid;
  const cellCount = width * height;
  const internalId = `${id}-internal`;
  const selectedValues = createTransientView(
    graph,
    `${internalId}-selected-values`,
    'float32',
    cellCount
  );
  const selectedValidity = createTransientView(
    graph,
    `${internalId}-selected-validity`,
    'uint32',
    cellCount
  );
  const count = createTransientView(graph, `${internalId}-count`, 'uint32', 1);
  const extent = createTransientView(graph, `${internalId}-extent`, 'float32', 2);
  const sum = createTransientView(graph, `${internalId}-sum`, 'float32', 1);
  const mean = createTransientView(graph, `${internalId}-mean`, 'float32', 1);
  const {approximation} = output.status ?? {};
  const sourceBindings = [
    {name: 'sourceWords', view: input.storage.values, type: 'u32', access: 'read'} as const,
    ...(input.validity ? [rasterBinding('sourceValidity', input.validity)] : [])
  ];
  const sourceIsUsable = input.validity
    ? 'isFiniteValueBits(sourceWord) && sourceValidity[sourceValidityOffset + index] != 0u'
    : 'isFiniteValueBits(sourceWord)';
  const selectDarkPixels = createWGSLKernelNode(graph, {
    id: `${id}-select-dark-pixels`,
    operation: DARK_OBJECT_CORRECTION_OPERATION,
    invocationCount: cellCount,
    bindings: [
      ...sourceBindings,
      rasterBinding('darkMask', mask),
      {name: 'selectedWords', view: selectedValues, type: 'u32', access: 'read_write'},
      rasterBinding('selectedValidity', selectedValidity, true)
    ],
    declarations: IS_FINITE_VALUE_BITS_WGSL,
    body: /* wgsl */ `
  let sourceWord = sourceWords[sourceWordsOffset + index];
  let selected = (${sourceIsUsable}) && darkMask[darkMaskOffset + index] != 0u;
  selectedWords[selectedWordsOffset + index] = select(0u, sourceWord, selected);
  selectedValidity[selectedValidityOffset + index] = u32(selected);`
  });

  // Only the count and minimum are consumed. Zero-valued scratch cells excluded by validity
  // must never enter the minimum. Statistics rewrites the scratch outputs on every encoding.
  const statistics = new GPURasterStatistics({
    id: `${internalId}-statistics`,
    width,
    height,
    input: {
      id: `${internalId}-selected-band`,
      format: 'float32',
      storage: {kind: 'buffer', values: selectedValues},
      validity: selectedValidity
    },
    count,
    extent,
    sum,
    mean
  });
  const statisticsNodes = captureGraphCommandNodes(graph, () => statistics.addToGraph(graph));
  const estimatePath = createWGSLKernelNode(graph, {
    id: `${id}-estimate-path`,
    operation: DARK_OBJECT_CORRECTION_OPERATION,
    invocationCount: 1,
    bindings: [
      rasterBinding('selectedCount', count),
      {name: 'extentWords', view: extent, type: 'u32', access: 'read'},
      {name: 'pathWords', view: output.pathReflectance, type: 'u32', access: 'read_write'},
      ...(approximation ? [rasterBinding('approximation', approximation, true)] : [])
    ],
    declarations: IS_FINITE_VALUE_BITS_WGSL,
    body: /* wgsl */ `
  let minimumWord = extentWords[extentWordsOffset];
  let usable = selectedCount[selectedCountOffset] != 0u && isFiniteValueBits(minimumWord);
  var pathWord = 0x7fc00000u;
  if (usable) {
    pathWord = select(minimumWord, 0u, (minimumWord & 0x80000000u) != 0u);
  }
  pathWords[pathWordsOffset] = pathWord;
  ${approximation ? 'approximation[approximationOffset] = u32(usable);' : ''}`
  });
  const subtractPath = createWGSLKernelNode(graph, {
    id: `${id}-subtract-path`,
    operation: DARK_OBJECT_CORRECTION_OPERATION,
    invocationCount: cellCount,
    bindings: [
      ...sourceBindings,
      {name: 'pathWords', view: output.pathReflectance, type: 'u32', access: 'read'},
      {name: 'correctedWords', view: output.values, type: 'u32', access: 'read_write'},
      rasterBinding('correctedValidity', output.validity, true)
    ],
    declarations: IS_FINITE_VALUE_BITS_WGSL,
    body: /* wgsl */ `
  let sourceWord = sourceWords[sourceWordsOffset + index];
  let pathWord = pathWords[pathWordsOffset];
  var usable = (${sourceIsUsable}) && isFiniteValueBits(pathWord);
  if (usable && (sourceWord & 0x80000000u) != 0u) {
    // A negative source adds magnitudes when subtracting a nonnegative path. If both
    // magnitudes are below 2^127, their sum fits. Otherwise maxFloat - larger is exact.
    let sourceMagnitude = sourceWord & 0x7fffffffu;
    let larger = max(sourceMagnitude, pathWord);
    if (larger >= 0x7f000000u) {
      let headroom = bitcast<u32>(bitcast<f32>(0x7f7fffffu) - bitcast<f32>(larger)) & 0x7fffffffu;
      usable = min(sourceMagnitude, pathWord) <= headroom;
    }
  }
  var correctedWord = 0x7fc00000u;
  if (usable) {
    let differenceWord = bitcast<u32>(bitcast<f32>(sourceWord) - bitcast<f32>(pathWord));
    usable = isFiniteValueBits(differenceWord);
    if (usable) { correctedWord = differenceWord; }
  }
  correctedWords[correctedWordsOffset + index] = correctedWord;
  correctedValidity[correctedValidityOffset + index] = u32(usable);`
  });
  return [selectDarkPixels, ...statisticsNodes, estimatePath, subtractPath];
}
