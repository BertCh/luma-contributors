// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  GPUReactionDiffusion,
  type GPUReactionDiffusionProps
} from '../../../src/raster-analysis/reaction-diffusion/gpu-reaction-diffusion';
import {
  createGPUReactionDiffusionInitialState,
  getGPUReactionDiffusionParameterValues,
  GPU_REACTION_DIFFUSION_PARAMETER_LENGTH,
  type GPUReactionDiffusionSettings
} from '../../../src/raster-analysis/reaction-diffusion/reaction-diffusion-parameters';
import {
  createInputBuffer,
  createOutputBuffer,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';

export const SPOT_SETTINGS = {
  timeStep: 1,
  diffusionU: 0.16,
  diffusionV: 0.08,
  feed: 0.02,
  kill: 0.059
};
export const SPOT_GRID = {width: 72, height: 60};
export const SPOT_STEP_COUNT = 300;

export function createSpotInitialState(): Float32Array {
  return createGPUReactionDiffusionInitialState(SPOT_GRID.width, SPOT_GRID.height, [
    {column: 34, row: 30, radius: 5},
    {column: 39, row: 31, radius: 5}
  ]);
}

type RateBandFixture = {
  values: Float32Array;
  validity?: Uint32Array;
  scale?: number;
  offset?: number;
  noDataValue?: number;
};

export function createReactionDiffusionFixture(
  device: Device,
  options: {
    width: number;
    height: number;
    stepCount: number;
    initial: Float32Array;
    settings: GPUReactionDiffusionSettings;
    affine?: GPURasterMetadata['affine'];
    boundary?: GPUReactionDiffusionProps['boundary'];
    mask?: Uint32Array;
    rates?: {feed: RateBandFixture; kill: RateBandFixture};
  }
) {
  const {width, height, initial, settings, mask, rates} = options;
  const count = width * height;
  const graph = new GPUCommandGraph(device);
  const grid: GPURasterMetadata = {
    width,
    height,
    affine: options.affine ?? [1, 0, 0, 0, 1, 0],
    pixelInterpretation: 'area'
  };
  const parameterBuffer = new GPUParameterBuffer(device, {
    id: 'settings',
    format: 'float32',
    length: GPU_REACTION_DIFFUSION_PARAMETER_LENGTH,
    values: getGPUReactionDiffusionParameterValues(settings, grid)
  });
  const stateWords = new Uint32Array(initial.length + 3).fill(0xdeadbeef);
  const alternateWords = stateWords.slice();
  stateWords.set(new Uint32Array(initial.buffer, initial.byteOffset, initial.length), 1);
  const stateBuffer = createOutputBuffer(device, stateWords.length);
  const alternateBuffer = createOutputBuffer(device, alternateWords.length);
  stateBuffer.write(stateWords);
  alternateBuffer.write(alternateWords);
  const iterationCount = createOutputBuffer(device, 1);
  const invalidCount = createOutputBuffer(device, 1);
  const complete = createOutputBuffer(device, 1);
  const maskBuffer = mask && createInputBuffer(device, mask);
  const buffers = [stateBuffer, alternateBuffer, iterationCount, invalidCount, complete];
  if (maskBuffer) buffers.push(maskBuffer);
  const makeBand = (id: string, rate: RateBandFixture) => {
    const values = createInputBuffer(device, rate.values);
    const validity = rate.validity && createInputBuffer(device, rate.validity);
    buffers.push(values);
    if (validity) buffers.push(validity);
    return {
      band: {
        id,
        format: 'float32' as const,
        storage: {
          kind: 'buffer' as const,
          values: importGraphBuffer(graph, id, values, 'float32', count)
        },
        validity: validity && importGraphBuffer(graph, `${id}-validity`, validity, 'uint32', count),
        scale: rate.scale,
        offset: rate.offset,
        noDataValue: rate.noDataValue
      },
      values,
      validity
    };
  };
  const feed = rates && makeBand('feed', rates.feed);
  const kill = rates && makeBand('kill', rates.kill);
  const state = importGraphBuffer(graph, 'state', stateBuffer, 'uint32', stateWords.length);
  const alternate = importGraphBuffer(
    graph,
    'alternate',
    alternateBuffer,
    'uint32',
    alternateWords.length
  );
  const createStateView = (view: typeof state) =>
    graph.createDataView(view.buffer, {format: 'float32x2', length: count, byteOffset: 4});
  const contributor = new GPUReactionDiffusion({
    grid,
    state: createStateView(state),
    mask: maskBuffer && importGraphBuffer(graph, 'mask', maskBuffer, 'uint32', count),
    rateRaster: feed && kill && {feed: feed.band, kill: kill.band},
    parameters: parameterBuffer.importToGraph(graph),
    maximumTimeStep: settings.timeStep,
    maximumDiffusivity: Math.max(settings.diffusionU, settings.diffusionV),
    boundary: options.boundary,
    stepCount: options.stepCount,
    output: {
      alternate: createStateView(alternate),
      status: {
        iterationCount: importGraphBuffer(graph, 'iterations', iterationCount, 'uint32', 1),
        invalidCount: importGraphBuffer(graph, 'invalid', invalidCount, 'uint32', 1),
        complete: importGraphBuffer(graph, 'complete', complete, 'uint32', 1)
      }
    }
  });
  graph.add(contributor);
  const compiled = graph.compile();
  return {
    submit: () => submitGraph(device, compiled, undefined),
    setParameters: (values: Float32Array) => parameterBuffer.write(values),
    setState: (values: Float32Array | Uint32Array) => stateBuffer.write(values, 4),
    setFeed: (values: Float32Array) => feed?.values.write(values),
    setKillValidity: (values: Uint32Array) => kill?.validity?.write(values),
    read: async () => {
      const [primary, secondary, iterations, invalid, completion] = await Promise.all([
        readUint32(stateBuffer, stateWords.length),
        readUint32(alternateBuffer, alternateWords.length),
        readUint32(iterationCount, 1),
        readUint32(invalidCount, 1),
        readUint32(complete, 1)
      ]);
      const words = Uint32Array.from(primary.slice(1, count * 2 + 1));
      return {
        state: new Float32Array(words.buffer),
        words,
        guardWords: [
          primary[0],
          ...primary.slice(count * 2 + 1),
          secondary[0],
          ...secondary.slice(count * 2 + 1)
        ],
        iterationCount: iterations[0],
        invalidCount: invalid[0],
        complete: completion[0]
      };
    },
    destroy: () => {
      compiled.destroy();
      parameterBuffer.destroy();
      for (const buffer of buffers) buffer.destroy();
    }
  };
}
