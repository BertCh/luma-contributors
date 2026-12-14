// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/// <reference types="vite/client" />

import type {Buffer, Device, QuerySet} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import type {CompiledGPUCommandGraph, GPUCommandGraphNodeTiming} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {
  GPUImageGeometryEstimate,
  type ImageGeometryWeightLayout
} from '../../../src/raster-analysis/image-geometry';
import {resolveImageGeometryProps} from '../../../src/raster-analysis/image-geometry/gpu-image-geometry-estimate';
import {createImageGeometryNodes} from '../../../src/raster-analysis/image-geometry/image-geometry-nodes';
import type {ImageGeometryKernelVariants} from '../../../src/raster-analysis/image-geometry/image-geometry-plan';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {createInputBuffer, submitGraph} from '../../utils/gpu-contributor-test-utils';
import {band, createImage} from './image-geometry-test-data';
import {createHarness, loadCheckpoint, outputViews} from './image-geometry-test-harness';

const weightDirectory = import.meta.env['VITE_MOGE_WEIGHTS'];
const WIDTH = 256;
const HEIGHT = 192;
const TOKEN_BUDGET = 300;
const WARMUP_ROUNDS = 4;
const WALL_ROUNDS = 12;
const PROFILE_ROUNDS = 8;

type KernelCase = {
  label: string;
  executionMode: 'reference' | 'optimized';
  variants?: ImageGeometryKernelVariants;
};

const REFERENCE: KernelCase = {label: 'reference', executionMode: 'reference'};
const OPTIMIZED: KernelCase = {
  label: 'optimized matrix=selective-wide camera=prepared',
  executionMode: 'optimized'
};
const KERNEL_CASES: readonly KernelCase[] = [
  REFERENCE,
  {
    label: 'optimized matrix=blocked camera=serial',
    executionMode: 'optimized',
    variants: {wideMatrix: false, preparedCamera: false}
  },
  {
    label: 'optimized matrix=selective-wide camera=serial',
    executionMode: 'optimized',
    variants: {wideMatrix: true, preparedCamera: false}
  },
  {
    label: 'optimized matrix=blocked camera=prepared',
    executionMode: 'optimized',
    variants: {wideMatrix: false, preparedCamera: true}
  },
  OPTIMIZED
];

function gatherTimings(nodes: readonly GPUCommandGraphNodeTiming[]) {
  const encoder = new Map<string, number>();
  const decoder = new Map<string, number>();
  const stages = new Map<string, number>();
  const passes = new Map<string, number>();
  const winogradOutputs = new Set(
    nodes
      .filter(({id}) => id.endsWith('-winograd-product'))
      .map(({id}) => id.replace(/-winograd-product$/, ''))
  );
  const add = (group: Map<string, number>, name: string, time: number) =>
    group.set(name, (group.get(name) ?? 0) + time);
  for (const {id, gpuTimeMilliseconds: time} of nodes) {
    if (time === undefined) continue;
    const name = id.slice('moge-'.length);
    const stack = /^(neck|points_head|normal_head|mask_head)-/.exec(name)?.[1];
    const stage =
      stack ?? (/^(camera-|affine-points|publish-)/.test(name) ? 'camera/publication' : 'encoder');
    add(stages, stage, time);
    if (stack) {
      // Every decoder pass contributes to exactly one subtotal. A Winograd inverse transform
      // can also add a bias and residual, so its time includes that work.
      const transform = /-winograd-(input|filters|product)$/.exec(name)?.[1];
      const category = transform
        ? `winograd-${transform}`
        : winogradOutputs.has(id)
          ? 'winograd-output'
          : stack !== 'neck' && /-(?:level-(?:4-|3-upsample)|logits$|resized$)/.test(name)
            ? 'final-heads'
            : /-level-\d+-project$/.test(name)
              ? 'input-projections'
              : /-level-\d+-fuse$/.test(name)
                ? 'projection-adds'
                : /-level-\d+-transpose$/.test(name)
                  ? 'transpose'
                  : /-level-\d+-(?:upsample|residual-|output$)/.test(name)
                    ? 'direct-3x3-and-residual-adds'
                    : 'other';
      add(decoder, category, time);
    } else if (stage === 'encoder') {
      add(encoder, name.replace(/^block-\d+-/, 'block-'), time);
    }
    passes.set(name, time);
  }
  return {encoder, decoder, stages, passes};
}

function summarize(samples: readonly number[]) {
  const sorted = [...samples].sort((a, b) => a - b);
  const middle = Math.floor(sorted.length / 2);
  const median = sorted.length % 2 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2;
  return {median, range: `[${sorted[0].toFixed(2)}, ${sorted[sorted.length - 1].toFixed(2)}]`};
}

function formatTimings(samples: readonly Map<string, number>[], limit = Infinity) {
  const names = new Set(samples.flatMap(sample => [...sample.keys()]));
  return [...names]
    .map(name => ({
      name,
      ...summarize(
        samples.flatMap(sample => {
          const value = sample.get(name);
          return value === undefined ? [] : [value];
        })
      )
    }))
    .sort((left, right) => right.median - left.median)
    .slice(0, limit)
    .map(({name, median, range}) => `${name}=${median.toFixed(2)} ${range}`)
    .join(' ');
}

function createBenchmark(
  device: Device,
  kernelCase: KernelCase,
  includeNormals: boolean,
  image: readonly Buffer[],
  weights: readonly Buffer[],
  layout: ImageGeometryWeightLayout
) {
  const harness = createHarness(device);
  let compiled: CompiledGPUCommandGraph<undefined> | undefined;
  let querySet: QuerySet | undefined;
  const destroy = () => {
    querySet?.destroy();
    compiled?.destroy();
    harness.destroy();
  };
  try {
    const [red, green, blue] = image.map(buffer =>
      band(harness.borrowFloatBuffer(buffer, WIDTH * HEIGHT))
    );
    const props = {
      id: 'moge',
      device,
      grid: {width: WIDTH, height: HEIGHT},
      tokenBudget: TOKEN_BUDGET,
      executionMode: kernelCase.executionMode,
      image: [red, green, blue] as const,
      weights: {
        layout,
        buffers: weights.map((buffer, index) =>
          harness.borrowFloatBuffer(buffer, layout.bufferLengths[index])
        )
      },
      output: outputViews(harness, WIDTH * HEIGHT, includeNormals)
    };
    if (kernelCase.variants) {
      const plan = resolveImageGeometryProps(props, kernelCase.variants);
      harness.graph.add({getCommandNodes: graph => createImageGeometryNodes(graph, plan)});
    } else {
      harness.graph.add(new GPUImageGeometryEstimate(props));
    }
    compiled = harness.graph.compile();
    if (device.features.has('timestamp-query')) {
      querySet = device.createQuerySet({
        type: 'timestamp',
        count: compiled.stats.nodeOrder.length * 2
      });
    }
    return {
      compiled,
      querySet,
      destroy,
      label: kernelCase.label,
      wall: [] as number[],
      profiles: [] as ReturnType<typeof gatherTimings>[]
    };
  } catch (error) {
    destroy();
    throw error;
  }
}

/** Rotate the starting position every other round, reversing each pair to balance order. */
function roundOrder<Case>(cases: readonly Case[], round: number): Case[] {
  const start = Math.floor(round / 2) % cases.length;
  const order = [...cases.slice(start), ...cases.slice(0, start)];
  return round % 2 ? order.reverse() : order;
}

it.runIf(Boolean(weightDirectory))(
  'MOGETIME compares interleaved reference and optimized kernels at 256x192 and 300 tokens',
  async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const {layout, loadShard} = await loadCheckpoint(String(weightDirectory));
    const queue = (device.handle as GPUDevice).queue;
    const sharedBuffers: Buffer[] = [];
    const createShared = (values: Float32Array) => {
      const buffer = createInputBuffer(device, values);
      sharedBuffers.push(buffer);
      return buffer;
    };
    console.log(
      `MOGETIME device shader-f16=${device.features.has('shader-f16')} subgroups=${device.features.has('subgroups')} workgroupBytes=${device.limits.maxComputeWorkgroupStorageSize}`
    );
    try {
      const image = createImage(WIDTH, HEIGHT).map(createShared);
      const weights = [];
      for (const [index, length] of layout.bufferLengths.entries()) {
        const shard = await loadShard(index);
        expect(shard.length).toBe(length);
        weights.push(createShared(shard));
      }
      for (const includeNormals of [false, true]) {
        const configurations = includeNormals ? [REFERENCE, OPTIMIZED] : KERNEL_CASES;
        const cases: ReturnType<typeof createBenchmark>[] = [];
        try {
          for (const configuration of configurations) {
            cases.push(
              createBenchmark(device, configuration, includeNormals, image, weights, layout)
            );
          }
          for (let round = 0; round < WARMUP_ROUNDS + WALL_ROUNDS; round++) {
            for (const current of roundOrder(cases, round)) {
              const start = performance.now();
              submitGraph(device, current.compiled, undefined);
              await queue.onSubmittedWorkDone();
              if (round >= WARMUP_ROUNDS) current.wall.push(performance.now() - start);
            }
          }
          // Profile in separate submissions so timestamp pass boundaries never affect wall samples.
          for (let round = 0; round < PROFILE_ROUNDS; round++) {
            for (const current of roundOrder(cases, round)) {
              if (!current.querySet) continue;
              const encoder = device.createCommandEncoder({
                timeProfilingQuerySet: current.querySet
              });
              const encoding = current.compiled.encode(encoder, {parameters: undefined});
              device.submit(encoder.finish());
              await queue.onSubmittedWorkDone();
              if (encoding.canReadGPUTimings) {
                current.profiles.push(gatherTimings((await encoding.readTimings()).nodes));
              }
            }
          }
          for (const current of cases) {
            const label = `${WIDTH}x${HEIGHT} tokenBudget=${TOKEN_BUDGET} normals=${includeNormals} mode=${current.label}`;
            const wall = summarize(current.wall);
            const paired = summarize(
              current.wall.map((time, round) => (100 * time) / cases[0].wall[round])
            );
            console.log(
              `MOGETIME ${label} wall median=${wall.median.toFixed(2)} ms range=${wall.range} (${current.wall.length} runs) paired reference=${paired.median.toFixed(1)}% range=${paired.range}%`
            );
            if (current.profiles.length) {
              console.log(
                `MOGETIME ${label} GPU medians and ranges in ms (${current.profiles.length} runs) ${formatTimings(current.profiles.map(sample => sample.stages))}`
              );
              console.log(
                `MOGETIME ${label} GPU encoder passes ${formatTimings(
                  current.profiles.map(sample => sample.encoder),
                  10
                )}`
              );
              console.log(
                `MOGETIME ${label} GPU decoder passes ${formatTimings(current.profiles.map(sample => sample.decoder))}`
              );
              console.log(
                `MOGETIME ${label} GPU slowest individual passes ${formatTimings(
                  current.profiles.map(sample => sample.passes),
                  5
                )}`
              );
            }
          }
        } finally {
          for (const current of cases) current.destroy();
        }
      }
    } finally {
      for (const buffer of sharedBuffers) buffer.destroy();
    }
  },
  240_000
);
