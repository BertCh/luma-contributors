// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {NullDevice} from '@luma.gl/core/test-utils';
import {GPUBufferCapture} from '@luma.gl/graph/api/diagnostics';
import {GPUCommandGraph, createTransientView} from '@luma.gl/graph/api';
import {expect, test} from 'vitest';
import {GPUSnapshotArena, GPUSnapshotTap} from '../../src/computation-record/index';
import {createRecordingSnapshotFixture} from './snapshot-recording-fixture';

test('final1 core:F12 preserves getter-backed tap fields and dependency', () => {
  const device = new NullDevice({id: 'tap-getters'});
  Object.defineProperty(device, 'type', {value: 'webgpu'});
  const graph = new GPUCommandGraph(device);
  const view = createTransientView(graph, 'value', 'uint32', 1, Buffer.STORAGE | Buffer.COPY_SRC);
  const arena = new GPUSnapshotArena(device, {
    slots: [{name: 'value', byteLength: 4, elementType: 'u32'}],
    capacity: 1
  });
  let afterNode = 'producer';
  class TapProps {
    get id() {
      return 'getter-tap';
    }
    get arena() {
      return arena;
    }
    get views() {
      return {value: view};
    }
    get afterNode() {
      return afterNode;
    }
  }
  try {
    const tap = new GPUSnapshotTap(new TapProps());
    afterNode = 'changed';
    const node = tap.getCommandNodes(graph)[0];
    expect(node.id).toBe('getter-tap');
    expect(tap.props.views['value']).toBe(view);
    expect(node.dependsOn).toEqual(['producer']);
  } finally {
    arena.destroy();
    device.destroy();
  }
});

test('snapshot taps reject oversized offset views, strided views and mismatched slot names', () => {
  const device = new NullDevice({id: 'tap-bounds'});
  Object.defineProperty(device, 'type', {value: 'webgpu'});
  const graph = new GPUCommandGraph(device);
  const storage = createTransientView(
    graph,
    'storage',
    'uint32',
    4,
    Buffer.STORAGE | Buffer.COPY_SRC
  );
  const arena = new GPUSnapshotArena(device, {
    slots: [{name: 'value', byteLength: 8, elementType: 'u32'}],
    capacity: 1
  });
  const packed = graph.createDataView(storage.buffer, {format: 'uint32', length: 2, byteOffset: 4});
  const short = graph.createDataView(storage.buffer, {format: 'uint32', length: 1, byteOffset: 4});
  const strided = graph.createDataView(storage.buffer, {
    format: 'uint32',
    length: 2,
    byteStride: 8
  });
  try {
    expect(() => new GPUSnapshotTap({id: 'oversized', arena, views: {value: short}})).toThrow(
      'oversized views.value byteLength'
    );
    expect(() => new GPUSnapshotTap({id: 'strided', arena, views: {value: strided}})).toThrow(
      'strided views.value byteStride'
    );
    expect(() => new GPUSnapshotTap({id: 'missing', arena, views: {}})).toThrow('missing views');
    expect(
      () => new GPUSnapshotTap({id: 'extra', arena, views: {value: packed, extra: packed}})
    ).toThrow('extra views');
    expect(() => new GPUSnapshotTap({id: 'packed', arena, views: {value: packed}})).not.toThrow();
    expect(
      () => new GPUSnapshotTap({id: 'whole', arena, views: {value: storage.buffer}})
    ).not.toThrow();
    const props = {id: 'snapshot', arena, views: {value: packed}};
    const tap = new GPUSnapshotTap(props);
    props.id = 'changed';
    props.views.value = short;
    const node = tap.getCommandNodes(graph)[0];
    expect(node.id).toBe('snapshot');
    const resource = node.resources?.[0];
    expect(resource && 'buffer' in resource && resource.buffer).toBe(packed.buffer);
    expect(arena.count).toBe(0);
  } finally {
    arena.destroy();
    device.destroy();
  }
});

test('LIF-13: tap reservations participate in checkpoint and discard', async () => {
  const fixture = createRecordingSnapshotFixture([
    {name: 'value', byteLength: 4, elementType: 'u32'}
  ]);
  const device = new NullDevice({id: 'tap-discard'});
  Object.defineProperty(device, 'type', {value: 'webgpu'});
  const graph = new GPUCommandGraph(device);
  const view = createTransientView(graph, 'source', 'uint32', 1, Buffer.STORAGE | Buffer.COPY_SRC);
  const node = new GPUSnapshotTap({
    id: 'tap',
    arena: fixture.arena,
    views: {value: view}
  }).getCommandNodes(graph)[0];
  const compiled = node.compile({device} as never);
  try {
    const boundary = fixture.arena.checkpoint();
    const abandoned = fixture.createEncoder();
    compiled.encode({
      commandEncoder: abandoned.encoder,
      getBuffer: () => fixture.createSource([7])
    } as never);
    expect(fixture.arena.count).toBe(1);
    fixture.arena.discard(boundary);
    const submitted = fixture.createEncoder();
    compiled.encode({
      commandEncoder: submitted.encoder,
      getBuffer: () => fixture.createSource([9])
    } as never);
    fixture.arena.markSubmitted();
    submitted.submit();
    expect(
      (await fixture.arena.read()).map(capture => [
        capture.iteration,
        capture.meaning,
        Array.from(capture.values)
      ])
    ).toEqual([[0, 'tap', [9]]]);
  } finally {
    fixture.arena.destroy();
    device.destroy();
  }
});

test('a single-frame tap matches a fixed capture once, then rejects an overwrite', async () => {
  const device = new NullDevice({id: 'tap-single-frame'});
  Object.defineProperty(device, 'type', {value: 'webgpu'});
  const firstPrefix = new Uint32Array([0x7fc00001, 0x80000000]);
  const sourceBuffer = device.createBuffer({
    data: new Uint32Array([1, ...firstPrefix, 2]),
    usage: Buffer.COPY_SRC | Buffer.COPY_DST
  });
  const fixedBuffer = device.createBuffer({
    byteLength: 8,
    usage: Buffer.MAP_READ | Buffer.COPY_DST
  });
  const arena = new GPUSnapshotArena(device, {
    id: 'single-frame',
    slots: [{name: 'value', byteLength: 8, elementType: 'u32'}],
    capacity: 1
  });
  const sourceDescriptor = {id: 'source', byteLength: 16, usage: Buffer.COPY_SRC};
  const tapGraph = new GPUCommandGraph(device);
  const view = tapGraph.createDataView(tapGraph.importBuffer(sourceDescriptor, sourceBuffer), {
    format: 'uint32',
    length: 3,
    byteOffset: 4
  });
  tapGraph.add(new GPUSnapshotTap({id: 'tap', arena, views: {value: view}}));
  const fixedGraph = new GPUCommandGraph(device);
  const prefix = fixedGraph.createDataView(
    fixedGraph.importBuffer(sourceDescriptor, sourceBuffer),
    {
      format: 'uint32',
      length: 2,
      byteOffset: 4
    }
  );
  const output = fixedGraph.createDataView(
    fixedGraph.importBuffer({id: 'fixed', byteLength: 8, usage: Buffer.COPY_DST}, fixedBuffer),
    {format: 'uint32', length: 2}
  );
  fixedGraph.add(new GPUBufferCapture({id: 'fixed-capture', source: prefix, output}));
  const tap = tapGraph.compile();
  const fixed = fixedGraph.compile();
  try {
    const firstEncoder = device.createCommandEncoder();
    tap.encode(firstEncoder, {parameters: undefined});
    fixed.encode(firstEncoder, {parameters: undefined});
    arena.markSubmitted();
    device.submit(firstEncoder.finish());
    expect(await fixedBuffer.readAsync()).toEqual(new Uint8Array(firstPrefix.buffer));

    sourceBuffer.write(new Uint32Array([3, 4, 5, 6]));
    const rejectedEncoder = device.createCommandEncoder();
    expect(() => tap.encode(rejectedEncoder, {parameters: undefined})).toThrow(
      'single-frame snapshot arena is full'
    );
    rejectedEncoder.destroy();
    const secondEncoder = device.createCommandEncoder();
    fixed.encode(secondEncoder, {parameters: undefined});
    device.submit(secondEncoder.finish());
    expect(await fixedBuffer.readAsync()).toEqual(new Uint8Array(new Uint32Array([4, 5]).buffer));
    expect(arena.count).toBe(1);
    const [capture] = await arena.read();
    expect(capture.values).toEqual(firstPrefix);
  } finally {
    fixed.destroy();
    tap.destroy();
    arena.destroy();
    fixedBuffer.destroy();
    sourceBuffer.destroy();
    device.destroy();
  }
});
