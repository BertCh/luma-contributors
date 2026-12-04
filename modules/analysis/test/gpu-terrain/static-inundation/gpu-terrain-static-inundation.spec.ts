// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  GPUParameterBuffer,
  importGraphBuffer
} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  addTerrainStaticInundationRecipe,
  getGPUTerrainStaticInundationParameterValues,
  GPU_TERRAIN_STATIC_INUNDATION_PARAMETER_LENGTH,
  type GPUTerrainStaticInundationMode,
  type GPUTerrainStaticInundationOutput
} from '../../../src/gpu-terrain/static-inundation/index';
import {
  makeGPURasterBand,
  makeGPURasterMetadata
} from '../../../src/raster-analysis/raster-grid/index';
import {
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  BASIN_BARRIERS,
  BASIN_ELEVATION,
  BASIN_HEIGHT,
  BASIN_NO_DATA,
  BASIN_OFFSET,
  BASIN_SCALE,
  BASIN_SOURCES,
  BASIN_STAGE,
  BASIN_VALIDITY,
  BASIN_WIDTH,
  floodBasinOnCPU,
  HAND_DIRECTIONS,
  HAND_ELEVATION,
  HAND_PROFILE,
  HAND_STREAMS,
  MAXIMUM_FLOAT32,
  screenHANDProfileOnCPU,
  type InundationOracleResult
} from './static-inundation-oracle';

const GUARD = 137;

function setupScreen(
  device: Device,
  width: number,
  height: number,
  mode: GPUTerrainStaticInundationMode
) {
  const graph = new GPUCommandGraph(device, {id: `test-${mode}`});
  const grid = makeGPURasterMetadata({width, height, cellSize: [2, 3], origin: [10, 20]});
  const resources: {destroy(): void}[] = [];
  const cellCount = width * height;

  function packedView<Format extends 'float32' | 'uint32' | 'sint32'>(
    name: string,
    format: Format,
    length: number
  ) {
    const buffer = createOutputBuffer(device, length + 2);
    resources.push(buffer);
    const {buffer: handle} = importGraphBuffer(graph, name, buffer, format, length + 2);
    const view = graph.createDataView(handle, {format, byteOffset: 4, length});
    function write(values: ArrayLike<number>) {
      const StorageArray = {float32: Float32Array, uint32: Uint32Array, sint32: Int32Array}[format];
      const data = new StorageArray(length + 2);
      data.fill(GUARD);
      data.set(values, 1);
      buffer.write(data);
    }
    write([]);
    async function read() {
      const data = await (format === 'float32' ? readFloat32(buffer) : readUint32(buffer));
      expect(data[0]).toBe(GUARD);
      expect(data[length + 1]).toBe(GUARD);
      const values = data.slice(1, length + 1);
      return format === 'sint32' ? values.map(value => value | 0) : values;
    }
    return {view, write, read};
  }

  const wetExtent = packedView('extent', 'uint32', cellCount);
  const depth = packedView('depth', 'float32', cellCount);
  const validity = packedView('validity', 'uint32', cellCount);
  const complete = packedView('complete', 'uint32', 1);
  const converged = packedView('converged', 'uint32', 1);
  const iterationCount = packedView('iteration-count', 'uint32', 1);
  const iterationLimitReached = packedView('iteration-limit', 'uint32', 1);
  const output: GPUTerrainStaticInundationOutput = {
    wetExtent: wetExtent.view,
    depth: depth.view,
    validity: validity.view,
    status: {
      complete: complete.view,
      converged: converged.view,
      iterationCount: iterationCount.view,
      iterationLimitReached: iterationLimitReached.view
    }
  };
  const parameterBuffer = new GPUParameterBuffer(device, {
    id: 'stage',
    format: 'float32',
    length: GPU_TERRAIN_STATIC_INUNDATION_PARAMETER_LENGTH
  });
  resources.push(parameterBuffer);
  const parameters = parameterBuffer.importToGraph(graph);

  return {
    graph,
    grid,
    output,
    parameters,
    packedView,
    setStage(stage: number) {
      parameterBuffer.write(getGPUTerrainStaticInundationParameterValues({mode, stage}));
    },
    setRawStage(stage: number) {
      // Exercise a bad per-frame value supplied by an upstream GPU stage or direct buffer writer.
      parameterBuffer.buffer.write(new Float32Array([stage]));
    },
    compile() {
      const compiled = graph.compile();
      resources.push(compiled);
      return () => submitGraph(device, compiled);
    },
    async expectResults(expected: InundationOracleResult) {
      expect(await wetExtent.read()).toEqual(expected.wetExtent);
      expect(await validity.read()).toEqual(expected.validity);
      // Synthetic inputs use exactly representable quarter units, so no float tolerance is needed.
      expect(await depth.read()).toEqual(expected.depth);
    },
    async readStatus() {
      return {
        complete: (await complete.read())[0],
        converged: (await converged.read())[0],
        iterationCount: (await iterationCount.read())[0],
        iterationLimitReached: (await iterationLimitReached.read())[0]
      };
    },
    destroy() {
      for (const resource of resources.reverse()) resource.destroy();
    }
  };
}

it.each([
  4, 8
] as const)('matches queue fill on a masked levee basin with %i neighbors and replays thresholds', async connectivity => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = setupScreen(device, BASIN_WIDTH, BASIN_HEIGHT, 'connected-stage');
  try {
    const {graph, grid, output, parameters, packedView} = fixture;
    const elevation = packedView('elevation', 'float32', BASIN_ELEVATION.length);
    const observed = packedView('dem-validity', 'uint32', BASIN_ELEVATION.length);
    const sources = packedView('sources', 'uint32', BASIN_ELEVATION.length);
    const barriers = packedView('barriers', 'uint32', BASIN_ELEVATION.length);
    elevation.write(BASIN_ELEVATION);
    observed.write(BASIN_VALIDITY);
    sources.write(BASIN_SOURCES);
    barriers.write(BASIN_BARRIERS);
    addTerrainStaticInundationRecipe(graph, {
      mode: 'connected-stage',
      grid,
      parameters,
      output,
      connectivity,
      elevation: makeGPURasterBand(elevation.view, grid, {
        validity: observed.view,
        noDataValue: BASIN_NO_DATA,
        scale: BASIN_SCALE,
        offset: BASIN_OFFSET
      }),
      sourceMask: sources.view,
      barrierMask: barriers.view
    });
    const submit = fixture.compile();

    for (const stage of [BASIN_STAGE, 7]) {
      fixture.setStage(stage);
      submit();
      await fixture.expectResults(floodBasinOnCPU(stage, connectivity));
      const status = await fixture.readStatus();
      expect(status).toMatchObject({complete: 1, converged: 1, iterationLimitReached: 0});
      expect(status.iterationCount).toBeGreaterThan(0);
      expect(status.iterationCount).toBeLessThanOrEqual(
        Math.ceil(Math.log2(BASIN_ELEVATION.length)) + 2
      );
    }
    const noSources = new Uint32Array(BASIN_ELEVATION.length);
    sources.write(noSources);
    submit();
    await fixture.expectResults(floodBasinOnCPU(7, connectivity, noSources));
    expect((await fixture.readStatus()).complete).toBe(1);

    fixture.setRawStage(NaN);
    submit();
    await fixture.expectResults(floodBasinOnCPU(NaN, connectivity));
    expect(await fixture.readStatus()).toEqual({
      complete: 0,
      converged: 1,
      iterationCount: 1,
      iterationLimitReached: 0
    });

    sources.write(BASIN_SOURCES);
    fixture.setStage(BASIN_STAGE);
    submit();
    await fixture.expectResults(floodBasinOnCPU(BASIN_STAGE, connectivity));
    expect((await fixture.readStatus()).complete).toBe(1);
  } finally {
    fixture.destroy();
  }
});

it('retains known cells and reports incomplete connectivity with one round', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = setupScreen(device, 4, 1, 'connected-stage');
  try {
    const {graph, grid, output, parameters, packedView} = fixture;
    const elevation = packedView('elevation', 'float32', 4);
    const sources = packedView('sources', 'uint32', 4);
    elevation.write([0, 0, 1, 8]);
    sources.write([0, 0, 1, 0]);
    addTerrainStaticInundationRecipe(graph, {
      mode: 'connected-stage',
      grid,
      parameters,
      output,
      maximumIterations: 1,
      elevation: makeGPURasterBand(elevation.view, grid),
      sourceMask: sources.view
    });
    const submit = fixture.compile();
    fixture.setStage(2);
    submit();
    await fixture.expectResults({
      wetExtent: [0, 0, 1, 0],
      depth: [NaN, NaN, 1, 0],
      validity: [0, 0, 1, 1]
    });
    expect(await fixture.readStatus()).toEqual({
      complete: 0,
      converged: 0,
      iterationCount: 1,
      iterationLimitReached: 1
    });
  } finally {
    fixture.destroy();
  }
});

it.each([
  'connected-stage',
  'hand'
] as const)('retains %s extent when wet depth overflows and resets completeness on replay', async mode => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = setupScreen(device, 3, 1, mode);
  try {
    const {graph, grid, output, parameters, packedView} = fixture;
    const elevation = packedView('elevation', 'float32', 3);
    const sources = packedView('sources', 'uint32', 3);
    elevation.write([1, -MAXIMUM_FLOAT32, 0]);
    sources.write([0, 0, 1]);
    const common = {grid, parameters, output, elevation: makeGPURasterBand(elevation.view, grid)};
    if (mode === 'hand') {
      const directions = packedView('directions', 'uint32', 3);
      directions.write([1, 1, 0]);
      addTerrainStaticInundationRecipe(graph, {
        ...common,
        mode,
        flowDirections: directions.view,
        streams: sources.view
      });
    } else {
      addTerrainStaticInundationRecipe(graph, {...common, mode, sourceMask: sources.view});
    }
    const submit = fixture.compile();
    fixture.setStage(MAXIMUM_FLOAT32);
    submit();
    await fixture.expectResults({
      wetExtent: [1, 1, 1],
      depth: [MAXIMUM_FLOAT32, NaN, MAXIMUM_FLOAT32],
      validity: [1, 0, 1]
    });
    expect(await fixture.readStatus()).toMatchObject({complete: 0, converged: 1});
    elevation.write([1, -1, 0]);
    fixture.setStage(2);
    submit();
    await fixture.expectResults({
      wetExtent: [1, 1, 1],
      depth: [1, 3, 2],
      validity: [1, 1, 1]
    });
    expect(await fixture.readStatus()).toMatchObject({complete: 1, converged: 1});
  } finally {
    fixture.destroy();
  }
});

it.each([
  'connected-stage',
  'hand'
] as const)('rebases native signed elevations before %s', async mode => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = setupScreen(device, 2, 1, mode);
  try {
    const {graph, grid, output, parameters, packedView} = fixture;
    const elevation = packedView('signed-elevation', 'sint32', 2);
    const sources = packedView('sources', 'uint32', 2);
    elevation.write(new Int32Array([16_777_217, 16_777_216]));
    sources.write([0, 1]);
    const common = {
      grid,
      parameters,
      output,
      elevation: makeGPURasterBand(elevation.view, grid, {scale: 1, offset: -16_777_216})
    };
    if (mode === 'hand') {
      const directions = packedView('directions', 'uint32', 2);
      directions.write([1, 0]);
      addTerrainStaticInundationRecipe(graph, {
        ...common,
        mode,
        flowDirections: directions.view,
        streams: sources.view
      });
    } else {
      addTerrainStaticInundationRecipe(graph, {...common, mode, sourceMask: sources.view});
    }
    const submit = fixture.compile();
    fixture.setStage(1.5);
    submit();
    await fixture.expectResults({wetExtent: [1, 1], depth: [0.5, 1.5], validity: [1, 1]});
    expect((await fixture.readStatus()).complete).toBe(1);
    // -1 rebases to -16,777,217, outside the contiguous exact-integer float32 range.
    elevation.write(new Int32Array([-1, 16_777_216]));
    submit();
    await fixture.expectResults({wetExtent: [0, 1], depth: [NaN, 1.5], validity: [0, 1]});
    expect((await fixture.readStatus()).complete).toBe(0);
    elevation.write(new Int32Array([16_777_217, 16_777_216]));
    submit();
    await fixture.expectResults({wetExtent: [1, 1], depth: [0.5, 1.5], validity: [1, 1]});
    expect((await fixture.readStatus()).complete).toBe(1);
  } finally {
    fixture.destroy();
  }
});

it('pins the partial D8 HAND result after one snapshot round', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = setupScreen(device, 4, 1, 'hand');
  try {
    const {graph, grid, output, parameters, packedView} = fixture;
    const elevation = packedView('elevation', 'float32', 4);
    const directions = packedView('directions', 'uint32', 4);
    const streams = packedView('streams', 'uint32', 4);
    elevation.write([3, 2, 1, 0]);
    directions.write([1, 1, 1, 0]);
    streams.write([0, 0, 0, 1]);
    addTerrainStaticInundationRecipe(graph, {
      mode: 'hand',
      grid,
      parameters,
      output,
      maximumIterations: 1,
      elevation: makeGPURasterBand(elevation.view, grid),
      flowDirections: directions.view,
      streams: streams.view
    });
    const submit = fixture.compile();
    fixture.setStage(4);
    submit();
    // Snapshot [1,2,3,3] becomes [2,3,3,3]. Cell 0 still points to a nonterminal.
    await fixture.expectResults({
      wetExtent: [0, 1, 1, 1],
      depth: [NaN, 2, 3, 4],
      validity: [0, 1, 1, 1]
    });
    expect(await fixture.readStatus()).toEqual({
      complete: 0,
      converged: 0,
      iterationCount: 1,
      iterationLimitReached: 1
    });
  } finally {
    fixture.destroy();
  }
});

it.each([
  {scenario: 'invalid routing cell', streamDirection: 0xffffffff, profile: [NaN, NaN]},
  {scenario: 'unresolved outgoing route', streamDirection: 0xfffffffe, profile: [0, 0]}
])('screens a D8 stream with an $scenario', async ({streamDirection, profile}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = setupScreen(device, 2, 1, 'hand');
  try {
    const {graph, grid, output, parameters, packedView} = fixture;
    const elevation = packedView('elevation', 'float32', 2);
    const directions = packedView('directions', 'uint32', 2);
    const streams = packedView('streams', 'uint32', 2);
    elevation.write([10, 10]);
    directions.write([1, streamDirection]);
    streams.write([0, 1]);
    addTerrainStaticInundationRecipe(graph, {
      mode: 'hand',
      grid,
      parameters,
      output,
      maximumIterations: 2,
      elevation: makeGPURasterBand(elevation.view, grid),
      flowDirections: directions.view,
      streams: streams.view
    });
    const submit = fixture.compile();
    fixture.setStage(1);
    submit();
    await fixture.expectResults(screenHANDProfileOnCPU(profile, 1));
    expect(await fixture.readStatus()).toEqual({
      complete: 1,
      converged: 1,
      iterationCount: 1,
      iterationLimitReached: 0
    });
  } finally {
    fixture.destroy();
  }
});

it.each([
  'd8',
  'fractional'
] as const)('blocks %s drainage at DEM nodata and reopens it after replay', async routing => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = setupScreen(device, 3, 1, 'hand');
  try {
    const {graph, grid, output, parameters, packedView} = fixture;
    const elevation = packedView('elevation', 'float32', 3);
    const streams = packedView('streams', 'uint32', 3);
    const noDataValue = -99;
    elevation.write([12, noDataValue, 10]);
    streams.write([0, 0, 1]);
    const common = {
      mode: 'hand' as const,
      grid,
      parameters,
      output,
      maximumIterations: 4,
      elevation: makeGPURasterBand(elevation.view, grid, {noDataValue}),
      streams: streams.view
    };
    if (routing === 'd8') {
      const directions = packedView('directions', 'uint32', 3);
      directions.write([1, 1, 0]);
      addTerrainStaticInundationRecipe(graph, {...common, flowDirections: directions.view});
    } else {
      const fractions = packedView('fractions', 'float32', 24);
      const weights = new Float32Array(24);
      weights[0] = weights[8] = 1;
      fractions.write(weights);
      addTerrainStaticInundationRecipe(graph, {...common, flowFractions: fractions.view});
    }
    const submit = fixture.compile();
    fixture.setStage(3);
    submit();
    await fixture.expectResults(screenHANDProfileOnCPU([NaN, NaN, 0], 3));
    expect(await fixture.readStatus()).toMatchObject({
      complete: 1,
      converged: 1,
      iterationLimitReached: 0
    });
    elevation.write([12, 11, 10]);
    submit();
    await fixture.expectResults(screenHANDProfileOnCPU([2, 1, 0], 3));
    expect(await fixture.readStatus()).toMatchObject({
      complete: 1,
      converged: 1,
      iterationLimitReached: 0
    });
  } finally {
    fixture.destroy();
  }
});

it('uses first downstream drainage, recovers after invalid controls, and preserves resolved cells on unknown routing', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = setupScreen(device, 8, 1, 'hand');
  try {
    const {graph, grid, output, parameters, packedView} = fixture;
    const elevation = packedView('elevation', 'float32', 8);
    const directions = packedView('directions', 'uint32', 8);
    const streams = packedView('streams', 'uint32', 8);
    const barriers = packedView('barriers', 'uint32', 8);
    elevation.write(HAND_ELEVATION);
    directions.write(HAND_DIRECTIONS);
    streams.write(HAND_STREAMS);
    barriers.write(new Uint32Array(8));
    const result = addTerrainStaticInundationRecipe(graph, {
      mode: 'hand',
      grid,
      parameters,
      output,
      elevation: makeGPURasterBand(elevation.view, grid),
      flowDirections: directions.view,
      streams: streams.view,
      barrierMask: barriers.view
    });
    expect(result.intermediates.heightAboveDrainage?.length).toBe(8);
    expect(result.status.stages[0].status.converged).toBe(output.status.converged);
    const submit = fixture.compile();
    fixture.setStage(4);
    submit();
    await fixture.expectResults(screenHANDProfileOnCPU(HAND_PROFILE, 4));
    expect(await fixture.readStatus()).toMatchObject({
      complete: 1,
      converged: 1,
      iterationLimitReached: 0
    });

    fixture.setRawStage(-1);
    submit();
    await fixture.expectResults(screenHANDProfileOnCPU(HAND_PROFILE, -1));
    expect((await fixture.readStatus()).complete).toBe(0);

    const unknownDirections = HAND_DIRECTIONS.slice();
    unknownDirections[1] = 0xfffffffe;
    directions.write(unknownDirections);
    const barrier = Uint32Array.from([0, 0, 0, 0, 1, 0, 0, 0]);
    barriers.write(barrier);
    fixture.setStage(5);
    submit();
    const unresolvedProfile = [NaN, NaN, ...HAND_PROFILE.slice(2)];
    await fixture.expectResults(screenHANDProfileOnCPU(unresolvedProfile, 5, barrier));
    expect(await fixture.readStatus()).toMatchObject({
      complete: 0,
      converged: 0,
      iterationLimitReached: 0
    });

    directions.write(HAND_DIRECTIONS);
    submit();
    await fixture.expectResults(screenHANDProfileOnCPU(HAND_PROFILE, 5, barrier));
    expect(await fixture.readStatus()).toEqual({
      complete: 1,
      converged: 1,
      iterationCount: 2,
      iterationLimitReached: 0
    });
  } finally {
    fixture.destroy();
  }
});

it('applies relative stage to a fractional HAND split between different stream elevations', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = setupScreen(device, 3, 1, 'hand');
  try {
    const {graph, grid, output, parameters, packedView} = fixture;
    const elevation = packedView('elevation', 'float32', 3);
    const fractions = packedView('fractions', 'float32', 24);
    const streams = packedView('streams', 'uint32', 3);
    elevation.write([100, 106, 104]);
    const weights = new Float32Array(24);
    weights[8] = 0.25; // East from the center to the 104 stream.
    weights[12] = 0.75; // West from the center to the 100 stream.
    fractions.write(weights);
    streams.write([1, 0, 1]);
    addTerrainStaticInundationRecipe(graph, {
      mode: 'hand',
      grid,
      parameters,
      output,
      maximumIterations: 4,
      elevation: makeGPURasterBand(elevation.view, grid),
      flowFractions: fractions.view,
      streams: streams.view
    });
    const submit = fixture.compile();
    fixture.setStage(6);
    submit();
    // The center is 0.25 * 2 + 0.75 * 6 = 5 units above the weighted drainage elevation.
    await fixture.expectResults(screenHANDProfileOnCPU([0, 5, 0], 6));
    expect(await fixture.readStatus()).toEqual({
      complete: 1,
      converged: 1,
      iterationCount: 2,
      iterationLimitReached: 0
    });
  } finally {
    fixture.destroy();
  }
});
