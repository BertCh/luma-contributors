// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type CommandEncoder} from '@luma.gl/core/api';
import {NullDevice} from '@luma.gl/core/test-utils';
import {
  GPUCommandGraph,
  type CompiledGPUCommandGraph,
  type GPUCommandGraphEncodeOptions
} from '@luma.gl/graph/api';
import {GPUPointInPolygonJoin} from '@luma-contributors/analysis/gpu-spatial-analysis';
import * as arrow from 'apache-arrow';
import {expect, it, vi} from 'vitest';
import {getPolygonParts} from '../src/cartography/geometry';
import {createDataframeSession} from '../src/dataframe';
import {createGeoArrowGeometrySession} from '../src/geospatial';
import {createPointInPolygonSession} from '../src/geometry';
import {acquireColumn} from '../src/statistics/columns';

function createTestDevice(maximumBufferSize = 128 * 1024 * 1024) {
  const device = new NullDevice({});
  // Use the WebGPU declaration path while keeping all backing storage on the host.
  Object.defineProperty(device, 'type', {value: 'webgpu'});
  Object.assign(device.limits, {
    maxBufferSize: maximumBufferSize,
    maxStorageBufferBindingSize: maximumBufferSize,
    maxComputeWorkgroupsPerDimension: 65_535,
    maxComputeInvocationsPerWorkgroup: 256,
    maxComputeWorkgroupSizeX: 256,
    maxComputeWorkgroupStorageSize: 16_384,
    maxStorageBuffersPerShaderStage: 8,
    minStorageBufferOffsetAlignment: 256
  });
  return device;
}

function mockGraphCompilation(
  encode: (encoder: CommandEncoder, options: GPUCommandGraphEncodeOptions<void>) => void
) {
  return vi.spyOn(GPUCommandGraph.prototype, 'compileAsync').mockResolvedValue({
    encode,
    destroy() {}
  } as unknown as CompiledGPUCommandGraph);
}

it('rejects the same malformed feature offsets in map geometry and polygon joins before upload', async () => {
  const device = createTestDevice();
  const allocate = vi.spyOn(device, 'createBuffer');
  const compile = mockGraphCompilation(() => {});
  const data = {
    count: 2,
    columns: {},
    vertices: Float32Array.of(0, 0, 2, 0, 2, 2, 0, 2, 3, 0, 5, 0, 5, 2, 3, 2),
    ringOffsets: Uint32Array.of(0, 4, 8),
    polygonOffsets: Uint32Array.of(0, 1, 2),
    featureOffsets: Uint32Array.of(0, 3, 2)
  };
  try {
    expect(() => getPolygonParts(data)).toThrow('featureOffsets must be nondecreasing');
    await expect(createPointInPolygonSession(device, {data, pointCount: 1})).rejects.toThrow(
      'featureOffsets must be nondecreasing'
    );
    expect(allocate).not.toHaveBeenCalled();
  } finally {
    compile.mockRestore();
    allocate.mockRestore();
    device.destroy();
  }
});

it('rejects missing percentile positions and uploads changed packed controls', async () => {
  const device = createTestDevice();
  const compile = mockGraphCompilation(() => {});
  const createBuffer = device.createBuffer.bind(device);
  const allocate = vi.spyOn(device, 'createBuffer').mockImplementation(props => {
    const buffer = createBuffer(props);
    // The null backend supplies the same sentinel handle for every live buffer.
    Object.defineProperty(buffer, 'handle', {value: Symbol(buffer.id), writable: true});
    return buffer;
  });
  const columns = [device.createBuffer({usage: Buffer.STORAGE, data: Float32Array.of(1, 2)})];
  const groups = device.createBuffer({usage: Buffer.STORAGE, data: Uint32Array.of(0, 0)});
  let session: Awaited<ReturnType<typeof createDataframeSession>> | undefined;
  try {
    session = await createDataframeSession(device, {
      rowCount: 2,
      columnCount: 1,
      groupCount: 1,
      statistics: ['percentiles'],
      percentileCount: 2
    });
    const dataframe = session;
    const control = allocate.mock.results.find(
      result => result.value?.id === 'probabilities'
    )?.value;
    if (!control) throw new Error('Missing percentile control buffer');
    const writeControl = control.write.bind(control);
    const write = vi.spyOn(control, 'write');
    const probabilities = [0.25, 0.5];
    const leadingHole = new Array<number>(2);
    leadingHole[1] = 0.5;
    const trailingHole = new Array<number>(2);
    trailingHole[0] = 0.75;
    const input = {columns, groups, probabilities};
    expect(() => dataframe.run({...input, probabilities: [0.5]})).toThrow('require 2 fractions');
    expect(() => dataframe.run({...input, probabilities: leadingHole})).toThrow(
      'require 2 fractions'
    );
    expect(write).not.toHaveBeenCalled();

    dataframe.run(input);
    dataframe.run(input);
    expect(write).toHaveBeenCalledOnce();
    expect(() => dataframe.run({...input, probabilities: trailingHole})).toThrow(
      'require 2 fractions'
    );
    expect(write).toHaveBeenCalledOnce();
    probabilities[0] = 0.75;
    dataframe.run(input);
    expect(write).toHaveBeenCalledTimes(2);
    const bytes = await control.readAsync();
    expect([...new Float32Array(bytes.buffer, bytes.byteOffset, 2)]).toEqual([0.75, 0.5]);

    write.mockImplementationOnce((values, offset) => {
      writeControl(values, offset);
      throw new Error('Percentile upload failed');
    });
    probabilities[0] = 1;
    expect(() => dataframe.run(input)).toThrow('Percentile upload failed');
    probabilities[0] = 0.75;
    dataframe.run(input);
    expect(write).toHaveBeenCalledTimes(4);
    const restored = await control.readAsync();
    expect([...new Float32Array(restored.buffer, restored.byteOffset, 2)]).toEqual([0.75, 0.5]);
  } finally {
    session?.destroy();
    columns[0].destroy();
    groups.destroy();
    allocate.mockRestore();
    compile.mockRestore();
    device.destroy();
  }
});

it.each([
  false,
  true
])('refreshes both inputs on an identical retry after a failed observation upload (shared: %s)', async shared => {
  const device = createTestDevice();
  const encode =
    vi.fn<(encoder: CommandEncoder, options: GPUCommandGraphEncodeOptions<void>) => void>();
  const compile = mockGraphCompilation(encode);
  const setup = {
    pointCount: 1,
    statistics: true,
    data: {
      count: 1,
      vertices: Float32Array.of(0, 0, 2, 0, 2, 2, 0, 2),
      ringOffsets: Uint32Array.of(0, 4),
      polygonOffsets: Uint32Array.of(0, 1),
      featureOffsets: Uint32Array.of(0, 1)
    }
  };
  const values = Float32Array.of(4);
  const positions = Float32Array.of(0.25, 1);
  const input = {positions, values};
  let session: Awaited<ReturnType<typeof createPointInPolygonSession>> | undefined;
  let holder: typeof session;
  async function readEncodedValue(name: string, call: number) {
    const buffer = encode.mock.calls[call][1].buffers?.[name];
    if (!(buffer instanceof Buffer)) throw new Error(`Missing encoded ${name} buffer`);
    const bytes = await buffer.readAsync(0, 4);
    return new DataView(bytes.buffer, bytes.byteOffset).getFloat32(0, true);
  }
  try {
    session = await createPointInPolygonSession(device, setup);
    const first = await session.run(input);
    expect(await readEncodedValue('observations', 1)).toBe(4);
    if (shared) {
      holder = await createPointInPolygonSession(device, setup);
      await holder.run(input);
    }
    values[0] = 9;
    positions[0] = 3;
    const observation = acquireColumn(device, values, 1);
    const upload = vi.spyOn(observation.buffer, 'write').mockImplementationOnce(() => {
      throw new Error('Observation upload failed');
    });
    observation.release();
    try {
      await expect(session.run(input)).rejects.toThrow('Observation upload failed');
    } finally {
      upload.mockRestore();
    }
    expect(first.isCurrent()).toBe(false);
    encode.mockClear();
    const retried = await session.run(input);
    expect(retried.isCurrent()).toBe(true);
    expect(await readEncodedValue('points', 0)).toBe(3);
    expect(await readEncodedValue('observations', 1)).toBe(9);
  } finally {
    holder?.destroy();
    session?.destroy();
    compile.mockRestore();
    device.destroy();
  }
});

it('retires every GeoArrow buffer when the previous upload throws during replacement', () => {
  const device = createTestDevice();
  const session = createGeoArrowGeometrySession(device);
  const point = new arrow.FixedSizeList(2, new arrow.Field('xy', new arrow.Float64(), false));
  const table = new arrow.Table({shape: arrow.vectorFromArray([[1, 2]], point)});
  table.schema.fields[0].metadata.set('ARROW:extension:name', 'geoarrow.point');
  const allocate = vi.spyOn(device, 'createBuffer');
  try {
    const first = session.run(table);
    const destroyPositions = first.positions.destroy.bind(first.positions);
    const failure = new Error('Old GeoArrow position disposal failed');
    const destroy = vi.spyOn(first.positions, 'destroy').mockImplementationOnce(() => {
      destroyPositions();
      throw failure;
    });
    allocate.mockClear();
    const replace = vi.fn(() => session.run(table));
    function includesDisposalFailure(error: unknown): boolean {
      return (
        error === failure ||
        (error instanceof AggregateError && error.errors.some(includesDisposalFailure))
      );
    }
    expect(replace).toThrow();
    expect(includesDisposalFailure(replace.mock.results[0].value)).toBe(true);
    expect(first.isCurrent()).toBe(false);
    expect(first.positions.destroyed).toBe(true);
    expect(first.validity.destroyed).toBe(true);
    expect(first.sourceFeatureRows.destroyed).toBe(true);
    expect(destroy).toHaveBeenCalledOnce();
    const replacementBuffers = allocate.mock.results.map(result => result.value);
    expect(replacementBuffers.length).toBeGreaterThanOrEqual(3);
    expect(replacementBuffers.some(buffer => !buffer.destroyed)).toBe(true);
    session.destroy();
    expect(replacementBuffers.every(buffer => buffer.destroyed)).toBe(true);
  } finally {
    session.destroy();
    device.destroy();
    allocate.mockRestore();
  }
});

it('qualifies a candidate retry whose edge-slab scratch exceeds the device binding limit', async () => {
  const device = createTestDevice(16_384);
  // Most parts are empty. The offsets fit, but the edge-slab parameter table does not.
  const data = {
    count: 100,
    vertices: new Float32Array(800 * 2),
    ringOffsets: Uint32Array.from({length: 101}, (_, ring) => ring * 8),
    polygonOffsets: Uint32Array.from({length: 1001}, (_, part) => Math.floor(part / 10)),
    featureOffsets: Uint32Array.from({length: 101}, (_, feature) => feature * 10)
  };
  const createBuffer = device.createBuffer.bind(device);
  const allocate = vi.spyOn(device, 'createBuffer').mockImplementation(props => {
    const buffer = createBuffer(props);
    if ('id' in props && props.id === 'polygon-join-overflow') buffer.write(Uint32Array.of(1));
    if ('id' in props && props.id === 'polygon-join-candidate-count')
      buffer.write(Uint32Array.of(10000));
    return buffer;
  });
  const compile = mockGraphCompilation(() => {});
  const declare = vi.spyOn(GPUPointInPolygonJoin.prototype, 'getCommandNodes');
  let session: Awaited<ReturnType<typeof createPointInPolygonSession>> | undefined;
  try {
    session = await createPointInPolygonSession(device, {
      data,
      pointCount: 100,
      candidateCapacity: 1,
      verify: true
    });
    const graph = declare.mock.calls[0][0];
    const contributor = declare.mock.contexts[0] as GPUPointInPolygonJoin;
    const retry = new GPUPointInPolygonJoin({...contributor.props, candidateCapacity: 10000});
    expect(contributor.edgeSlabs).toBe(false);
    expect(retry.edgeSlabs).toBe(true);
    expect(() => retry.getCommandNodes(graph)).toThrow('edge slab parameters');
    await expect(session.run({positions: new Float32Array(200)})).rejects.toThrow(
      /candidateCapacity 10000 if it fits device storage binding and memory limits.*enables edge slabs.*Batch points/
    );
  } finally {
    session?.destroy();
    declare.mockRestore();
    compile.mockRestore();
    allocate.mockRestore();
    device.destroy();
  }
});
