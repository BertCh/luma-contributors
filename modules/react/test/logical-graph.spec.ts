// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {gpuGreatCirclePairs} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {Buffer, type Device} from '@luma.gl/core/api';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {CPUVector, GPUGraph, gpuExpression, gpuUpload, GPUVector} from '@luma.gl/graph/api';
import {expect, it, vi} from 'vitest';
import {composePipeline} from '../src/core/composition';
import {defineGraphPipeline} from '../src/core/logical-graph';

type Routes = {origins: GPUVector<'float32x2'>; targets: GPUVector<'float32x2'>};

const routes = defineGraphPipeline({
  compile(device, length: number) {
    const graph = new GPUGraph({id: 'route-midpoints'});
    const positions = {
      type: 'vector',
      format: 'float32x2',
      length,
      chunkLengths: [length]
    } as const;
    graph.addInput('origins', positions);
    graph.addInput('targets', positions);
    graph
      .add(gpuGreatCirclePairs, {
        origins: 'origins',
        targets: 'targets',
        distances: 'meters',
        midpoints: 'centers',
        approximation: 'ambiguous'
      })
      .add(gpuExpression, {
        output: 'radii',
        expression: 'meters * (1 - float32(ambiguous))'
      });
    return graph.compile(device, {
      outputs: {
        centers: {type: 'vector', format: 'float32x2'},
        radii: {type: 'vector', format: 'float32'}
      }
    });
  },
  inputs: (input: Routes) => input
});

function positions(device: Device, name: string, coordinates: number[]) {
  return new GPUVector({
    type: 'buffer',
    name,
    format: 'float32x2',
    length: coordinates.length / 2,
    ownsBuffer: true,
    buffer: device.createBuffer({
      usage: Buffer.STORAGE | Buffer.COPY_DST | Buffer.COPY_SRC,
      data: new Float32Array(coordinates)
    })
  });
}

it('feeds geodesics into an expression and reuses both Deck attributes without readback', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('WebGPU is required');
  const session = await routes.create(device, 2);
  const origins = positions(device, 'origins', [0, 0, 0, 0]);
  const targets = positions(device, 'targets', [2, 0, 0, 2]);
  const nextTargets = positions(device, 'targets', [0, 1, 0, 4]);
  const releases: Array<() => void> = [];
  try {
    const host = new CPUVector({format: 'float32x2', data: []});
    // @ts-expect-error JavaScript callers must also get a clear error before mixed execution.
    await expect(session.run({origins: host, targets})).rejects.toThrow('GPU-resident inputs');
    const first = await session.run({origins, targets});
    expect(first.revision).toBe(1);
    expect(first.isCurrent()).toBe(true);
    expect(Object.keys(first.outputs).sort()).toEqual(['centers', 'radii']);
    const centers: GPUVector<'float32x2'> = first.outputs.centers;
    const radii: GPUVector<'float32'> = first.outputs.radii;
    expect((await first.readRow('centers', 0))[0]).toBeCloseTo(1, 4);
    const metersPerDegree = (6371008.8 * Math.PI) / 180;
    expect(Math.abs((await first.readRow('radii', 1))[0] - 2 * metersPerDegree)).toBeLessThan(1);
    await expect(first.readRow('centers', 2)).rejects.toThrow(RangeError);
    // @ts-expect-error Inherited object properties are not graph results.
    await expect(first.readRow('constructor', 0)).rejects.toThrow(RangeError);
    await expect(session.run({origins: centers, targets})).rejects.toThrow('output target');
    expect(first.isCurrent()).toBe(true);

    const stale = first.readRow('centers', 0);
    const read = vi.spyOn(radii.data[0].buffer, 'readAsync');
    const second = await session.run({origins, targets: nextTargets});
    expect(second.revision).toBe(2);
    expect(first.isCurrent()).toBe(false);
    await expect(stale).rejects.toThrow('no longer current');
    expect(second.outputs.centers).toBe(centers);
    expect(second.outputs.radii).toBe(radii);
    expect(read).not.toHaveBeenCalled();
    await expect(first.readRow('radii', 0)).rejects.toThrow('no longer current');
    expect(Math.abs((await second.readRow('radii', 1))[0] - 4 * metersPerDegree)).toBeLessThan(1);
    expect(read).toHaveBeenCalledWith(4, 4);
    expect((await second.readRow('centers', 0))[1]).toBeCloseTo(0.5, 4);

    releases.push(second.retain(), second.retain());
    session.destroy();
    session.destroy();
    expect(second.isCurrent()).toBe(false);
    releases[0]();
    releases[0]();
    expect(centers.destroyed).toBe(false);
    await expect(second.readRow('centers', 0)).rejects.toThrow('no longer current');
    releases[1]();
    expect(centers.destroyed).toBe(true);
    expect(radii.destroyed).toBe(true);
    expect(second.retain).toThrow('released');
    expect(origins.destroyed || targets.destroyed || nextTargets.destroyed).toBe(false);
    await expect(session.run({origins, targets})).rejects.toThrow('unavailable');
  } finally {
    vi.restoreAllMocks();
    for (const release of releases) release();
    session.destroy();
    origins.destroy();
    targets.destroy();
    nextTargets.destroy();
  }
}, 60000);

it('composes two graph sessions through a named GPU vector and retains the selected result', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('WebGPU is required');
  const pipeline = composePipeline<number, Routes>()
    .stage('halfway', routes, {setup: length => length, input: input => input})
    .stage('quarter', routes, {
      setup: length => length,
      input: ({origins}, {halfway}) => ({origins, targets: halfway.outputs.centers})
    })
    .select(({quarter}) => quarter);
  const session = await pipeline.create(device, 1);
  const origins = positions(device, 'origins', [0, 0]);
  const targets = positions(device, 'targets', [4, 0]);
  let release: (() => void) | undefined;
  try {
    const first = await session.run({origins, targets});
    expect((await first.readRow('centers', 0))[0]).toBeCloseTo(1, 4);
    const second = await session.run({origins: targets, targets: origins});
    expect(first.isCurrent()).toBe(false);
    expect(second.outputs.centers).toBe(first.outputs.centers);
    expect((await second.readRow('centers', 0))[0]).toBeCloseTo(3, 4);
    release = second.retain();
    session.destroy();
    expect(second.isCurrent()).toBe(false);
    expect(second.outputs.centers.destroyed).toBe(false);
    release();
    expect(second.outputs.centers.destroyed).toBe(true);
    expect(origins.destroyed || targets.destroyed).toBe(false);
  } finally {
    session.destroy();
    release?.();
    origins.destroy();
    targets.destroy();
  }
}, 60000);

it('reuses the row layout across reads and executions, including at an empty chunk boundary', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('WebGPU is required');
  const pipeline = defineGraphPipeline({
    compile(graphDevice) {
      const graph = new GPUGraph({id: 'chunked-row-read'});
      graph.add(gpuUpload, {
        output: 'values',
        format: 'float32',
        data: [Float32Array.of(10), new Float32Array(0), Float32Array.of(20, 30)]
      });
      return graph.compile(graphDevice, {outputs: {values: {type: 'vector', format: 'float32'}}});
    },
    inputs: () => ({})
  });
  const session = await pipeline.create(device, undefined);
  const chunks = vi.spyOn(GPUVector.prototype, 'chunks', 'get');
  try {
    const result = await session.run(undefined);
    const {values} = result.outputs;
    expect(values.data.map(chunk => chunk.length)).toEqual([1, 0, 2]);
    const firstRead = vi.spyOn(values.data[0].buffer, 'readAsync');
    const lastRead = vi.spyOn(values.data[2].buffer, 'readAsync');
    let initialReads = chunks.mock.contexts.filter(vector => vector === values).length;
    expect(await result.readRow('values', 0)).toEqual([10]);
    expect(await result.readRow('values', 1)).toEqual([20]);
    expect(chunks.mock.contexts.filter(vector => vector === values).length - initialReads).toBe(1);
    expect(firstRead).toHaveBeenCalledExactlyOnceWith(0, 4);
    expect(lastRead).toHaveBeenCalledExactlyOnceWith(0, 4);

    const next = await session.run(undefined);
    expect(next.outputs.values).toBe(values);
    initialReads = chunks.mock.contexts.filter(vector => vector === values).length;
    expect(await next.readRow('values', 2)).toEqual([30]);
    expect(lastRead).toHaveBeenLastCalledWith(4, 4);
    expect(chunks.mock.contexts.filter(vector => vector === values)).toHaveLength(initialReads);
  } finally {
    vi.restoreAllMocks();
    session.destroy();
  }
}, 60000);
