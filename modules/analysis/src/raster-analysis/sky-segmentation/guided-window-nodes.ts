// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core/api';
import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  DECODE_GUIDED_MEAN,
  ENCODE_GUIDED_SUM,
  GUIDED_AXIS_DECLARATIONS,
  GUIDED_DIRECT_SUM,
  GUIDED_PREFIX_SUM,
  GUIDED_PREFIX_WINDOW,
  GUIDED_SUM_WORD_COUNT
} from './guided-window-kernels';
import {
  MAXIMUM_SHADER_INDEX,
  SKY_RASTER_WORKGROUP_SIZE,
  validateSkyScratch,
  type SkyRasterGrid
} from './sky-raster-validation';

// Short clipped neighborhoods cost less than materializing every doubling pass.
const MAXIMUM_DIRECT_WINDOW_RADIUS = 8;
// Keep consecutive plane batches small even on devices with large storage bindings.
const MAXIMUM_BOX_PLANES_PER_BATCH = 4;

export function resolveGuidedWindows(
  id: string,
  device: Device,
  grid: SkyRasterGrid,
  radius: number,
  planeCount: number
) {
  const {width, height} = grid;
  const pixelCount = width * height;
  const passes = [width, height].flatMap((length, axis) => {
    const clippedRadius = Math.min(radius, length - 1);
    if (clippedRadius === 0) return [];
    const scanDistances: number[] = [];
    if (clippedRadius > MAXIMUM_DIRECT_WINDOW_RADIUS) {
      for (let distance = 1; distance < length; distance *= 2) scanDistances.push(distance);
    }
    return [{vertical: axis === 1, radius: clippedRadius, scanDistances}];
  });
  const sumWordsPerPlane = pixelCount * GUIDED_SUM_WORD_COUNT;
  const bindingWords = Math.floor(
    Math.min(device.limits.maxStorageBufferBindingSize, device.limits.maxBufferSize) / 4
  );
  const planesPerBatch = Math.max(
    1,
    Math.min(
      MAXIMUM_BOX_PLANES_PER_BATCH,
      planeCount,
      Math.floor(Math.min(bindingWords, MAXIMUM_SHADER_INDEX) / sumWordsPerPlane)
    )
  );
  if (passes.length)
    validateSkyScratch(
      id,
      device,
      'guided filter window accumulator',
      planesPerBatch * sumWordsPerPlane
    );
  const commandNodeCount =
    passes.length === 0
      ? 0
      : Math.ceil(planeCount / planesPerBatch) *
        (2 + passes.reduce((count, pass) => count + 1 + pass.scanDistances.length, 0));
  return {width, height, pixelCount, planesPerBatch, planeCount, passes, commandNodeCount};
}

export function createGuidedWindowMeans<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  plan: ReturnType<typeof resolveGuidedWindows>,
  input: GraphDataView<'float32'>,
  nodes: GPUCommandNode<Parameters>[]
): GraphDataView<'float32'> {
  const {width, height, pixelCount, planesPerBatch, planeCount, passes} = plan;
  if (!passes.length) return input;
  const means = createTransientView(graph, `${id}-means`, 'float32', input.length);
  for (let firstPlane = 0; firstPlane < planeCount; firstPlane += planesPerBatch) {
    const invocationCount = Math.min(planesPerBatch, planeCount - firstPlane) * pixelCount;
    const firstSample = firstPlane * pixelCount;
    const batch = `${id}-planes-${firstPlane}`;
    const prefix = createTransientView(
      graph,
      `${batch}-encoded`,
      'uint32',
      invocationCount * GUIDED_SUM_WORD_COUNT
    );
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${batch}-encode`,
        operation: id,
        invocationCount,
        workgroupSize: SKY_RASTER_WORKGROUP_SIZE,
        constants: {FIRST_SAMPLE: firstSample},
        declarations: ENCODE_GUIDED_SUM,
        bindings: [
          getWGSLKernelBinding('source', input),
          getWGSLKernelBinding('result', prefix, 'read_write')
        ],
        body: 'writeGuidedSum(index, encodeGuidedSample(source[sourceOffset + FIRST_SAMPLE + index]));'
      })
    );
    let current = prefix;
    for (const {vertical, radius, scanDistances} of passes) {
      const axis = `${batch}-${vertical ? 'vertical' : 'horizontal'}`;
      const axisConstants = {WIDTH: width, HEIGHT: height, VERTICAL: Number(vertical)};
      function pass(
        name: string,
        constantName: 'DISTANCE' | 'RADIUS',
        value: number,
        body: string
      ) {
        const destination = createTransientView(
          graph,
          `${axis}-${name}-sums`,
          'uint32',
          current.length
        );
        nodes.push(
          createWGSLKernelNode(graph, {
            id: `${axis}-${name}`,
            operation: id,
            invocationCount,
            workgroupSize: SKY_RASTER_WORKGROUP_SIZE,
            constants: {...axisConstants, [constantName]: value},
            declarations: GUIDED_AXIS_DECLARATIONS + `override ${constantName}: u32;`,
            bindings: [
              getWGSLKernelBinding('source', current),
              getWGSLKernelBinding('result', destination, 'read_write')
            ],
            body
          })
        );
        current = destination;
      }
      for (const distance of scanDistances) {
        pass(`prefix-${distance}`, 'DISTANCE', distance, GUIDED_PREFIX_SUM);
      }
      pass(
        'window',
        'RADIUS',
        radius,
        scanDistances.length ? GUIDED_PREFIX_WINDOW : GUIDED_DIRECT_SUM
      );
    }
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${batch}-divide`,
        operation: id,
        invocationCount,
        workgroupSize: SKY_RASTER_WORKGROUP_SIZE,
        constants: {FIRST_SAMPLE: firstSample},
        declarations: DECODE_GUIDED_MEAN,
        bindings: [
          getWGSLKernelBinding('source', current),
          getWGSLKernelBinding('result', means, 'read_write')
        ],
        body: 'result[resultOffset + FIRST_SAMPLE + index] = guidedMean(readGuidedSum(index));'
      })
    );
  }
  return means;
}
