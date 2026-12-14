// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUReduction} from '@luma.gl/graph/gpu-primitives';
import {type GPUCommandGraph, type GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {createContributorTransientView} from '../../analysis-core/kernels/contributor-transient-view';
import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  createWGSLKernelNode,
  getWGSLFloatLiteral,
  getWGSLKernelBinding as binding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  getGPUDistanceFieldParameterValues,
  GPUDistanceField,
  GPU_DISTANCE_FIELD_PARAMETER_LENGTH
} from '../distance-field/index';
import {makeGPURasterMetadata} from '../raster-grid/index';
import type {TextPointingPlan} from './gpu-text-pointing';
import {TEXT_POINTING_ID} from './text-pointing-parameters';

export function createTextPointingMaskNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  plan: TextPointingPlan,
  scores: GraphDataView<'float32'>,
  centers: GraphDataView<'float32x2'>,
  invalidRows: GraphDataView<'uint32'>
) {
  if (!plan.masks.length) return [];
  const {id, width, height} = plan;
  const paddedWidth = width + 2;
  const paddedHeight = height + 2;
  const cellCount = paddedWidth * paddedHeight;
  const grid = makeGPURasterMetadata({
    width: paddedWidth,
    height: paddedHeight,
    cellSize: [1, 1],
    origin: [0, 0],
    rowDirection: 'north'
  });
  const settings = getGPUDistanceFieldParameterValues(
    {maximumDistance: paddedWidth + paddedHeight},
    grid
  );
  const settingLiterals = Array.from(settings, getWGSLFloatLiteral).join(', ');
  const parameters = createContributorTransientView(
    graph,
    `${id}-internal-distance-parameters`,
    'float32',
    GPU_DISTANCE_FIELD_PARAMETER_LENGTH
  );
  const nodes = [
    createWGSLKernelNode(graph, {
      id: `${id}-distance-parameters`,
      operation: TEXT_POINTING_ID,
      invocationCount: parameters.length,
      bindings: [binding('settings', parameters, 'read_write')],
      declarations: `const PIXEL_GRID_PARAMETERS = array<f32, ${settings.length}>(${settingLiterals});`,
      body: 'settings[settingsOffset + index] = PIXEL_GRID_PARAMETERS[index];'
    })
  ];
  for (const {row, mask, complete} of plan.masks) {
    const instanceId = `${id}-mask-${row}`;
    const scratchId = `${id}-internal-mask-${row}`;
    const seeds = createContributorTransientView(graph, `${scratchId}-seeds`, 'uint32', cellCount);
    const distances = createContributorTransientView(
      graph,
      `${scratchId}-distance`,
      'float32',
      cellCount
    );
    const nearest = createContributorTransientView(
      graph,
      `${scratchId}-nearest`,
      'uint32',
      cellCount
    );
    const pixelKeys = createContributorTransientView(
      graph,
      `${scratchId}-pixel-keys`,
      'uint32',
      cellCount
    );
    const maximum = createContributorTransientView(graph, `${scratchId}-maximum`, 'uint32', 1);
    const bestPixel = createContributorTransientView(graph, `${scratchId}-best-pixel`, 'uint32', 1);
    const logits = mask.format === 'float32';
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${instanceId}-background-seeds`,
        operation: TEXT_POINTING_ID,
        invocationCount: cellCount,
        bindings: [
          binding('scores', scores),
          binding('maskValues', mask),
          ...(complete ? [binding('maskComplete', complete)] : []),
          binding('seeds', seeds, 'read_write'),
          ...(logits ? [binding('invalidRows', invalidRows, 'atomic')] : [])
        ],
        declarations: IS_FINITE_VALUE_WGSL,
        body: /* wgsl */ `
let column = index % ${paddedWidth}u;
let row = index / ${paddedWidth}u;
var seed = 1u;
let candidate = isFiniteValue(scores[scoresOffset + ${row}u])
  ${complete ? '&& maskComplete[maskCompleteOffset] == 1u' : ''};
if (candidate && column > 0u && column <= ${width}u && row > 0u && row <= ${height}u) {
  let value = maskValues[maskValuesOffset + (row - 1u) * ${width}u + column - 1u];
  ${
    logits
      ? `if (!isFiniteValue(value)) { atomicOr(&invalidRows[invalidRowsOffset + ${row}u], 1u); }
  seed = u32(!(value > 0.0));`
      : 'seed = u32(value == 0u);'
  }
}
seeds[seedsOffset + index] = seed;
`
      }),
      ...new GPUDistanceField({
        id: `${scratchId}-transform`,
        grid,
        parameters,
        seedMask: seeds,
        mode: 'exact',
        output: {distances, nearestCells: nearest}
      }).getCommandNodes(graph),
      createWGSLKernelNode(graph, {
        id: `${instanceId}-squared-clearance`,
        operation: TEXT_POINTING_ID,
        invocationCount: cellCount,
        bindings: [binding('nearest', nearest), binding('pixelKeys', pixelKeys, 'read_write')],
        // Background cells are their own nearest seed. A one-cell exterior ensures every pixel
        // has a seed, including in an all-foreground image. The integer key preserves exact ties.
        body: /* wgsl */ `
let seed = nearest[nearestOffset + index];
var squared = 0u;
if (seed != 0xffffffffu) {
  let horizontal = i32(index % ${paddedWidth}u) - i32(seed % ${paddedWidth}u);
  let vertical = i32(index / ${paddedWidth}u) - i32(seed / ${paddedWidth}u);
  squared = u32(horizontal * horizontal + vertical * vertical);
}
pixelKeys[pixelKeysOffset + index] = squared;
`
      }),
      ...new GPUReduction({
        id: `${scratchId}-max-clearance`,
        input: pixelKeys,
        output: maximum,
        operation: 'max'
      }).getCommandNodes(graph),
      createWGSLKernelNode(graph, {
        id: `${instanceId}-tie-keys`,
        operation: TEXT_POINTING_ID,
        invocationCount: cellCount,
        bindings: [binding('maximum', maximum), binding('pixelKeys', pixelKeys, 'read_write')],
        body: /* wgsl */ `
let distanceKey = pixelKeys[pixelKeysOffset + index];
pixelKeys[pixelKeysOffset + index] = select(0xffffffffu, index,
  distanceKey > 0u && distanceKey == maximum[maximumOffset]);
`
      }),
      ...new GPUReduction({
        id: `${scratchId}-first-deepest-pixel`,
        input: pixelKeys,
        output: bestPixel,
        operation: 'min'
      }).getCommandNodes(graph),
      createWGSLKernelNode(graph, {
        id: `${instanceId}-apply-point`,
        operation: TEXT_POINTING_ID,
        invocationCount: 1,
        bindings: [
          binding('bestPixel', bestPixel),
          binding('scores', scores, 'read_write'),
          binding('centers', centers, 'read_write'),
          binding('invalidRows', invalidRows, 'read_write')
        ],
        declarations: GET_NAN_WGSL + IS_FINITE_VALUE_WGSL,
        body: /* wgsl */ `
if (!isFiniteValue(scores[scoresOffset + ${row}u])) { return; }
let pixel = bestPixel[bestPixelOffset];
if (pixel == 0xffffffffu || invalidRows[invalidRowsOffset + ${row}u] != 0u) {
  invalidRows[invalidRowsOffset + ${row}u] = 1u;
  scores[scoresOffset + ${row}u] = getNaN();
  return;
}
centers[centersOffset + 2u * ${row}u] = f32(pixel % ${paddedWidth}u - 1u);
centers[centersOffset + 2u * ${row}u + 1u] = f32(pixel / ${paddedWidth}u - 1u);
`
      })
    );
  }
  return nodes;
}
