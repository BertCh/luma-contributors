// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {runInNewContext} from 'node:vm';
import type {ComputePipeline, Device} from '@luma.gl/core';
import {
  CompiledGPUCommandGraph,
  GPUCommandGraph,
  createTransientView
} from '@luma.gl/graph/gpu-core';
import {expect, it, vi} from 'vitest';
import {GPUTerrainDepressionFillPage} from '../../../src/gpu-terrain/paged-depression-fill/gpu-terrain-depression-fill-page';
import {createDepressionPageGPU} from '../../../src/gpu-terrain/paged-depression-fill/terrain-depression-page-gpu';
import {
  TerrainPagedDepressionFill,
  type TerrainDepressionTile,
  type TerrainDepressionTileOutput,
  type TerrainPagedDepressionFillProps
} from '../../../src/gpu-terrain/paged-depression-fill/index';
import {
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  fillDepressionFixtureOnCPU,
  fillDepressionFixturePaged,
  makeDepressionFixtures,
  makeDepressionGrid,
  makeSignedZeroDepressionFixture
} from './terrain-paged-depression-fixture';

function makeProps(): TerrainPagedDepressionFillProps {
  return {
    id: 'test-fill',
    grid: makeDepressionGrid(1, 1),
    readTile: () => ({elevation: Float32Array.of(0)}),
    output: {writeTile: () => {}}
  };
}

function stubComputePipeline(device: Device) {
  // Compile the real graph while substituting the backend operation NullDevice lacks.
  Object.defineProperty(device, 'props', {
    value: {...device.props, _cachePipelines: false}
  });
  return vi
    .spyOn(device, 'createComputePipeline')
    .mockImplementation(props => ({id: props.id, destroy: vi.fn()}) as unknown as ComputePipeline);
}

it('refuses invalid geometry, admission bounds and missing callbacks at construction', () => {
  const props = makeProps();
  expect(() => new TerrainPagedDepressionFill({...props, grid: makeDepressionGrid(0, 1)})).toThrow(
    'test-fill grid dimensions must be positive integers'
  );
  expect(
    () => new TerrainPagedDepressionFill({...props, grid: makeDepressionGrid(65536, 65536)})
  ).toThrow('test-fill grid cell count (4294967296) must be at most 4294967295');
  expect(
    () =>
      new TerrainPagedDepressionFill({
        ...props,
        grid: {...props.grid, affine: [Infinity, 0, 0, 0, 1, 0]}
      })
  ).toThrow('test-fill grid affine must be six finite values');
  for (const tileSize of [0, 1.5, 1025, NaN]) {
    expect(() => new TerrainPagedDepressionFill({...props, tileSize})).toThrow(
      'test-fill tileSize must be an integer in [1, 1024]'
    );
  }
  expect(
    () =>
      new TerrainPagedDepressionFill({...props, grid: makeDepressionGrid(1025, 1025), tileSize: 1})
  ).toThrow('test-fill sum of tile perimeter cell counts must be at most 1048576');
  expect(
    () =>
      new TerrainPagedDepressionFill({
        ...props,
        device: {type: 'webgl'} as NonNullable<typeof props.device>
      })
  ).toThrow('test-fill device must be a WebGPU device when supplied');
  expect(
    () =>
      new TerrainPagedDepressionFill({
        ...props,
        readTile: undefined as unknown as typeof props.readTile
      })
  ).toThrow('test-fill readTile must be a function');
  expect(
    () => new TerrainPagedDepressionFill({...props, output: {} as typeof props.output})
  ).toThrow('test-fill output.writeTile must be a function');
});

it('captures a getter-backed grid affine once and snapshots its values', () => {
  const props = makeProps();
  const affine: [number, number, number, number, number, number] = [2, 1, 10, 0, -3, 20];
  let reads = 0;
  const grid = {
    ...props.grid,
    get affine() {
      expect(++reads).toBe(1);
      return affine;
    }
  };
  const pager = new TerrainPagedDepressionFill({...props, grid});
  affine[5] = 500;
  expect(reads).toBe(1);
  expect(pager.grid.affine).toEqual([2, 1, 10, 0, -3, 20]);
  expect(Object.isFrozen(pager.grid.affine)).toBe(true);
});

it('snapshots source and sink methods and calls them with their own stateful receivers', async () => {
  const output = {
    pages: [] as TerrainDepressionTileOutput[],
    writeTile(_tile: TerrainDepressionTile, page: TerrainDepressionTileOutput) {
      this.pages.push(page);
    }
  };
  const props = {
    ...makeProps(),
    sourceReads: 0,
    readTile() {
      this.sourceReads++;
      return {elevation: Float32Array.of(5)};
    },
    output
  };
  const pager = new TerrainPagedDepressionFill(props);
  props.readTile = () => {
    throw new Error('reader replaced');
  };
  output.writeTile = () => {
    throw new Error('sink replaced');
  };
  await expect(pager.run()).resolves.toEqual({complete: 1, invalidCount: 0});
  expect(props.sourceReads).toBe(2);
  expect(output.pages).toEqual([
    {filledElevation: Float32Array.of(5), validity: Uint32Array.of(1)}
  ]);
});

it('accepts cross-realm page arrays and consumes the same views it validated', async () => {
  const [elevation, validity] = runInNewContext('[Float32Array.of(7), Uint32Array.of(4)]') as [
    Float32Array,
    Uint32Array
  ];
  expect(elevation).not.toBeInstanceOf(Float32Array);
  expect(validity).not.toBeInstanceOf(Uint32Array);
  const readTile = () => {
    let elevationReads = 0;
    let validityReads = 0;
    return {
      get elevation() {
        expect(++elevationReads).toBe(1);
        return elevation;
      },
      get validity() {
        expect(++validityReads).toBe(1);
        return validity;
      }
    };
  };
  const writeTile = vi.fn();
  const pager = new TerrainPagedDepressionFill({...makeProps(), readTile, output: {writeTile}});
  await expect(pager.run()).resolves.toEqual({complete: 1, invalidCount: 0});
  expect(writeTile).toHaveBeenCalledExactlyOnceWith(
    {column: 0, row: 0, width: 1, height: 1},
    {filledElevation: Float32Array.of(7), validity: Uint32Array.of(1)}
  );
});

it('refuses malformed page buffers before writing any output', async () => {
  const props = makeProps();
  const writeTile = vi.fn();
  const short = new TerrainPagedDepressionFill({
    ...props,
    readTile: () => ({elevation: new Float32Array(0)}),
    output: {writeTile}
  });
  await expect(short.run()).rejects.toThrow(
    'test-fill readTile elevation must be a Float32Array with 1 cells at (0, 0)'
  );
  const invalidMask = new TerrainPagedDepressionFill({
    ...props,
    readTile: () => ({elevation: Float32Array.of(0), validity: new Uint32Array(2)}),
    output: {writeTile}
  });
  await expect(invalidMask.run()).rejects.toThrow(
    'test-fill readTile validity must be a Uint32Array with 1 cells at (0, 0)'
  );
  expect(writeTile).not.toHaveBeenCalled();
});

it('finds the lower diagonal spill across four tiles and preserves clipped row-major pages', async () => {
  const fixture = makeDepressionFixtures()[0];
  const reference = fillDepressionFixtureOnCPU(fixture);
  expect([reference[16], reference[24], reference[32], reference[12]]).toEqual([4, 4, 4, 9]);
  for (const tileSize of [1, 2, 3, 4, 7]) {
    const {result, resultValidity, status} = await fillDepressionFixturePaged(fixture, tileSize);
    expect(result).toEqual(reference);
    expect(resultValidity).toEqual(new Uint32Array(49).fill(1));
    expect(status).toEqual({complete: 1, invalidCount: 0});
  }
  const {events} = await fillDepressionFixturePaged(fixture, 3);
  const positions = [
    '0,0 3x3',
    '3,0 3x3',
    '6,0 1x3',
    '0,3 3x3',
    '3,3 3x3',
    '6,3 1x3',
    '0,6 3x1',
    '3,6 3x1',
    '6,6 1x1'
  ];
  expect(events).toEqual([
    ...positions.map(position => `read ${position}`),
    ...positions.flatMap(position => [`read ${position}`, `write ${position}`])
  ]);
});

it('treats a masked diagonal on the far side of a seam as a true outlet', async () => {
  const fixture = makeDepressionFixtures()[1];
  const reference = fillDepressionFixtureOnCPU(fixture);
  expect([reference[6], reference[11], reference[12], reference[18]]).toEqual([1, -3, -3, NaN]);
  const {result, resultValidity, status} = await fillDepressionFixturePaged(fixture, 3);
  expect(result).toEqual(reference);
  expect(resultValidity).toEqual(
    Uint32Array.from(reference, value => Number(Number.isFinite(value)))
  );
  expect(status).toEqual({complete: 1, invalidCount: 1});
});

it('finishes an all-invalid domain and preserves exact float words on a one-row strip', async () => {
  const invalid = await fillDepressionFixturePaged(
    {
      name: 'invalid',
      grid: makeDepressionGrid(3, 3),
      elevation: new Float32Array(9).fill(Infinity)
    },
    2
  );
  expect(invalid.result).toEqual(new Float32Array(9).fill(NaN));
  expect(invalid.resultValidity).toEqual(new Uint32Array(9));
  expect(invalid.status).toEqual({complete: 1, invalidCount: 9});
  const words = Uint32Array.of(0x80000000, 0, 1, 0x80000001);
  const strip = await fillDepressionFixturePaged(
    {
      name: 'exact words',
      grid: makeDepressionGrid(4, 1),
      elevation: new Float32Array(words.buffer)
    },
    3
  );
  expect(new Uint32Array(strip.result.buffer)).toEqual(words);
  expect(strip.resultValidity).toEqual(new Uint32Array(4).fill(1));
});

it('agrees with whole-raster flooding across tie-heavy plateaus and several tile cuts', async () => {
  const grid = makeDepressionGrid(19, 13);
  const count = grid.width * grid.height;
  for (let example = 1; example <= 5; example++) {
    const elevation = Float32Array.from({length: count}, (_, cell) => {
      const column = cell % grid.width;
      const row = Math.floor(cell / grid.width);
      return ((column * column + 2 * row * row + example * column * row) % 13) - 6;
    });
    const validity = Uint32Array.from({length: count}, (_, cell) => Number(cell % 41 !== example));
    const fixture = {name: `plateaus ${example}`, grid, elevation, validity};
    const expected = fillDepressionFixtureOnCPU(fixture);
    for (const tileSize of [2, 3, 5, 8, 16]) {
      const paged = await fillDepressionFixturePaged(fixture, tileSize);
      expect(paged.result, `${fixture.name}, tile size ${tileSize}`).toEqual(expected);
      expect(paged.resultValidity).toEqual(validity);
    }
  }
});

it('uses the negative-zero outlet for a pit with two numerically equal spill heights', async () => {
  const fixture = makeSignedZeroDepressionFixture();
  const expected = fillDepressionFixtureOnCPU(fixture);
  expect(new Uint32Array(expected.buffer)[4]).toBe(0x80000000);
  for (const tileSize of [2, 3]) {
    const {result} = await fillDepressionFixturePaged(fixture, tileSize);
    expect(new Uint32Array(result.buffer)).toEqual(new Uint32Array(expected.buffer));
  }
});

it('awaits the sink, rejects overlap, and can retry with a fresh snapshot after sink failure', async () => {
  const props = makeProps();
  let release = () => {};
  const pageGate = new Promise<void>(resolve => {
    release = resolve;
  });
  let fail = true;
  let elevation = 2;
  const writeTile = vi.fn(
    async (_tile: TerrainDepressionTile, page: TerrainDepressionTileOutput) => {
      await pageGate;
      if (fail) throw new Error('sink failed');
      expect(page.filledElevation[0]).toBe(7);
    }
  );
  const pager = new TerrainPagedDepressionFill({
    ...props,
    readTile: () => ({elevation: Float32Array.of(elevation)}),
    output: {writeTile}
  });
  const initial = pager.run();
  await expect(pager.run()).rejects.toThrow(
    'test-fill run must have at most one active invocation'
  );
  release();
  await expect(initial).rejects.toThrow('sink failed');
  fail = false;
  elevation = 7;
  await expect(pager.run()).resolves.toEqual({complete: 1, invalidCount: 0});
  expect(writeTile).toHaveBeenCalledTimes(2);
});

it('guards the spill-table access and writes raw float words and validity with one GPU command', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const keys = createTransientView(graph, 'keys', 'uint32', 4);
    const labels = createTransientView(graph, 'labels', 'uint32', 4);
    const spillLevels = createTransientView(graph, 'levels', 'uint32', 6);
    const completion = createTransientView(graph, 'completion', 'uint32', 1);
    const values = createTransientView(graph, 'filled', 'float32', 4);
    const validity = createTransientView(graph, 'validity', 'uint32', 4);
    const producer = new GPUTerrainDepressionFillPage({
      id: 'test-fill',
      keys,
      labels,
      spillLevels,
      completion,
      output: {id: 'filled', format: 'float32', storage: {kind: 'buffer', values}, validity}
    });
    const nodes = producer.getCommandNodes(graph);
    expect(nodes).toHaveLength(1);
    const sources = getParsedKernelSources(nodes);
    const source = Array.from(sources.values()).join('\n');
    expect(source).toContain('if (label < 5u)');
    expect(source).toContain(
      'max(localKeys[localKeysOffset + index], spillLevels[spillLevelsOffset + 1u + label])'
    );
    expect(source).toContain('select(0x7fc00000u, word, valid)');
    expect(source).toContain('validity[validityOffset + index] = u32(valid)');
    expect(source).toContain('completion[completionOffset] = spillLevels[spillLevelsOffset]');
  } finally {
    device.destroy();
  }
});

it('destroys the page encoder when graph encoding throws', async () => {
  const device = createNullWebGPUDevice();
  const pipeline = stubComputePipeline(device);
  const encodeError = new Error('encode interrupted');
  const encode = vi
    .spyOn(CompiledGPUCommandGraph.prototype, 'encode')
    .mockImplementationOnce(() => {
      throw encodeError;
    });
  const encoders = vi.spyOn(device, 'createCommandEncoder');
  const writeTile = vi.fn();
  try {
    const pager = new TerrainPagedDepressionFill({...makeProps(), device, output: {writeTile}});
    await expect(pager.run()).rejects.toBe(encodeError);
    const pageEncoders = encoders.mock.results.flatMap(result =>
      result.type === 'return' && result.value.id === 'test-fill-page' ? [result.value] : []
    );
    expect(pageEncoders).toHaveLength(1);
    expect(pageEncoders[0].destroyed).toBe(true);
    expect(writeTile).not.toHaveBeenCalled();
  } finally {
    encoders.mockRestore();
    encode.mockRestore();
    pipeline.mockRestore();
    device.destroy();
  }
});

it('attempts every buffer cleanup after graph and buffer destruction throw', () => {
  const device = createNullWebGPUDevice();
  const pipeline = stubComputePipeline(device);
  const buffersCreated = vi.spyOn(device, 'createBuffer');
  const graphsCompiled = vi.spyOn(GPUCommandGraph.prototype, 'compile');
  try {
    const workspace = createDepressionPageGPU(device, 'cleanup-test', 1, 1);
    const graph = graphsCompiled.mock.results.flatMap(result =>
      result.type === 'return' ? [result.value] : []
    )[0];
    const buffers = buffersCreated.mock.results.flatMap(result =>
      result.type === 'return' && result.value.id.startsWith('cleanup-test-') ? [result.value] : []
    );
    expect(buffers.length).toBeGreaterThan(1);
    const destroyGraph = graph.destroy.bind(graph);
    const destroyBuffer = buffers[0].destroy.bind(buffers[0]);
    const graphError = new Error('graph destruction interrupted');
    const bufferError = new Error('buffer destruction interrupted');
    vi.spyOn(graph, 'destroy').mockImplementationOnce(() => {
      destroyGraph();
      throw graphError;
    });
    vi.spyOn(buffers[0], 'destroy').mockImplementationOnce(() => {
      destroyBuffer();
      throw bufferError;
    });
    let cleanupFailure: unknown;
    try {
      workspace.destroy();
    } catch (error) {
      cleanupFailure = error;
    }
    expect(cleanupFailure).toBeInstanceOf(AggregateError);
    expect((cleanupFailure as AggregateError).errors).toEqual([graphError, bufferError]);
    expect(buffers.every(buffer => buffer.destroyed)).toBe(true);
  } finally {
    graphsCompiled.mockRestore();
    buffersCreated.mockRestore();
    pipeline.mockRestore();
    device.destroy();
  }
});
