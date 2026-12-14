// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/api';
import {expect, test} from 'vitest';
import {requireTestDevice} from '../../../analysis/test/utils/require-test-device';
import {createExcitationRecords} from '../../src/gpu-synthesis/excitation-records';
import {GPUMembraneBank} from '../../src/gpu-synthesis/gpu-membrane-bank';
import {GPUStiffStringBank} from '../../src/gpu-synthesis/gpu-stiff-string-bank';
import {
  createMembraneBankParameters,
  getMembraneDisplacementLength
} from '../../src/gpu-synthesis/membrane-bank-parameters';
import {
  createStiffStringBankParameters,
  getStiffStringDisplacementLength
} from '../../src/gpu-synthesis/string-bank-parameters';
import {createStringPhysicalProperties} from '../../src/physical-synthesis/string-physics';

const BLOCK_FRAMES = 512;
const WARMUP_BLOCKS = 4;
const TIMED_BLOCKS = 20;
const WORKLOADS = [
  {bank: 'string', elements: 256, grid: 100},
  {bank: 'string', elements: 1024, grid: 100},
  {bank: 'string', elements: 256, grid: 200},
  {bank: 'string', elements: 1024, grid: 200},
  {bank: 'membrane', elements: 1, grid: 64},
  {bank: 'membrane', elements: 16, grid: 64},
  {bank: 'membrane', elements: 64, grid: 64},
  {bank: 'membrane', elements: 16, grid: 96}
] as const;

function createStringCase(elements: number, grid: number) {
  const physical = createStringPhysicalProperties({
    frequency: 70,
    length: 0.75,
    diameter: 0.00015,
    material: 'steel'
  });
  const layout = createStiffStringBankParameters({
    strings: Array.from({length: elements}, () => ({...physical, intervals: grid - 1})),
    blockFrames: BLOCK_FRAMES
  });
  const displacement = new Float32Array(getStiffStringDisplacementLength(layout));
  for (let element = 0; element < elements; element++) {
    const base = element * 2 * grid;
    for (let point = 1; point < grid - 1; point++) {
      const initial = 0.0001 * Math.sin((Math.PI * point) / (grid - 1));
      displacement[base + point] = initial;
      displacement[base + grid + point] = initial;
    }
  }
  return {layout, displacement};
}

function createMembraneCase(elements: number, gridSize: number) {
  const physical = {
    length: ((gridSize + 1) * 100) / (48000 * 0.7),
    tensionPerLength: 3500,
    arealDensity: 0.35,
    sigmaZero: 1.7
  };
  const layout = createMembraneBankParameters({
    membranes: Array.from({length: elements}, () => physical),
    gridSize,
    blockFrames: BLOCK_FRAMES
  });
  const displacement = new Float32Array(getMembraneDisplacementLength(layout));
  const points = gridSize ** 2;
  for (let element = 0; element < elements; element++) {
    for (let point = 0; point < points; point++) {
      const column = (point % gridSize) + 1;
      const row = Math.floor(point / gridSize) + 1;
      const initial =
        0.0001 *
        Math.sin((Math.PI * column) / (gridSize + 1)) *
        Math.sin((Math.PI * row) / (gridSize + 1));
      displacement[element * 2 * points + point] = initial;
      displacement[(element * 2 + 1) * points + point] = initial;
    }
  }
  return {layout, displacement};
}

async function measureBank(device: Device, workload: (typeof WORKLOADS)[number]) {
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  function createView(id: string, data: Float32Array<ArrayBuffer>) {
    const buffer = device.createBuffer({
      id,
      data,
      usage: Buffer.STORAGE | Buffer.COPY_SRC | Buffer.COPY_DST
    });
    buffers.push(buffer);
    const resource = graph.importBuffer(
      {id, byteLength: buffer.byteLength, usage: buffer.usage},
      buffer
    );
    return graph.createDataView(resource, {format: 'float32', length: data.length});
  }

  try {
    const {bank, elements, grid} = workload;
    const views = {
      excitationCapacity: 1,
      excitations: createView('events', new Float32Array(createExcitationRecords(1))),
      output: createView('output', new Float32Array(elements * BLOCK_FRAMES))
    };
    if (bank === 'string') {
      const {layout, displacement} = createStringCase(elements, grid);
      graph.add(
        new GPUStiffStringBank({
          ...views,
          layout,
          parameters: createView('settings', layout.values),
          displacement: createView('displacement', displacement)
        })
      );
    } else {
      const {layout, displacement} = createMembraneCase(elements, grid);
      graph.add(
        new GPUMembraneBank({
          ...views,
          layout,
          parameters: createView('settings', layout.values),
          displacement: createView('displacement', displacement)
        })
      );
    }
    const compiled = graph.compile();
    const query = device.features.has('timestamp-query')
      ? device.createQuerySet({type: 'timestamp', count: 2})
      : undefined;
    const queue = (device.handle as GPUDevice).queue;
    try {
      const measurements = [];
      for (let sample = -WARMUP_BLOCKS; sample < TIMED_BLOCKS; sample++) {
        const encoder = device.createCommandEncoder(query ? {timeProfilingQuerySet: query} : {});
        const encoding = compiled.encode(encoder, {parameters: undefined});
        const commands = encoder.finish();
        const start = performance.now();
        device.submit(commands);
        await queue.onSubmittedWorkDone();
        const wall = performance.now() - start;
        const elapsed = query ? (await encoding.readTimings()).gpuTimeMilliseconds : wall;
        expect(elapsed).toBeGreaterThan(0);
        if (sample >= 0) measurements.push(elapsed!);
      }
      measurements.sort((first, second) => first - second);
      const median = (measurements[TIMED_BLOCKS / 2 - 1] + measurements[TIMED_BLOCKS / 2]) / 2;
      return {
        ...workload,
        clock: query ? 'GPU timestamps' : 'submit to queue completion',
        medianMs: median,
        p95Ms: measurements[Math.ceil(0.95 * TIMED_BLOCKS) - 1]
      };
    } finally {
      query?.destroy();
      compiled.destroy();
    }
  } finally {
    for (const buffer of buffers) buffer.destroy();
  }
}

test.skipIf(import.meta.env['VITE_GPU_STRING_MEMBRANE_BENCHMARK'] !== 'true')(
  'measures warmed 512-frame blocks for ringing strings and membranes',
  {timeout: 240000},
  async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    console.log(`GPU throughput per 512 frames on ${device.info.renderer}`);
    console.log('bank | elements | grid | median (ms) | p95 (ms) | clock');
    for (const workload of WORKLOADS) {
      const {bank, elements, grid, medianMs, p95Ms, clock} = await measureBank(device, workload);
      console.log(
        `${bank} | ${elements} | ${grid} | ${medianMs.toFixed(3)} | ${p95Ms.toFixed(3)} | ${clock}`
      );
    }
  }
);
