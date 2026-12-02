// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Texture, type Buffer, type Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import type {GPURasterBand, GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {expect, it} from 'vitest';
import {
  GPUParameterBuffer,
  type GPURasterCellSizeMode
} from '@luma-contributors/analysis/analysis-core';
import {
  getRasterGroundCellSize,
  getRasterGridGeoreference
} from '../../../src/analysis-core/contracts/raster-grid';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {makeGPURasterMetadata} from '../../../src/raster-analysis/raster-grid/gpu-raster-grid';
import {
  getGPURasterTravelTimeParameterValues,
  GPU_RASTER_TRAVEL_TIME_PARAMETER_LENGTH,
  GPURasterTravelTime,
  GPURasterTravelTimeOperation
} from '../../../src/raster-analysis/travel-time/index';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {runOperationGraph} from '../../utils/mixed-execution-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {getUnitD8Distance, makeRefractionFixture, marchTravelTimes} from './travel-time-oracle';

type FixtureOptions = {
  grid: GPURasterMetadata;
  medium: Float32Array | Texture;
  mediumValidity?: Uint32Array;
  noDataValue?: number;
  scale?: number;
  seeds: Uint32Array;
  cellSizeMode?: GPURasterCellSizeMode;
  mediumKind?: 'speed' | 'slowness';
  maximumIterations: number;
};

function makeFixture(device: Device, options: FixtureOptions) {
  const {grid, maximumIterations, cellSizeMode} = options;
  const cellCount = grid.width * grid.height;
  const graph = new GPUCommandGraph(device);
  const owned: Buffer[] = [];
  const input = (values: Float32Array | Uint32Array) => {
    const buffer = createInputBuffer(device, values);
    owned.push(buffer);
    return buffer;
  };
  const result = (length: number) => {
    const buffer = createOutputBuffer(device, length);
    owned.push(buffer);
    return buffer;
  };

  const seedBuffer = input(options.seeds);
  const parameters = new GPUParameterBuffer(device, {
    id: 'parameters',
    format: 'float32',
    length: GPU_RASTER_TRAVEL_TIME_PARAMETER_LENGTH,
    values: getGPURasterTravelTimeParameterValues({cellSizeMode}, grid)
  });
  owned.push(parameters.buffer);
  const readbacks = {
    travelTimes: result(cellCount),
    validity: result(cellCount),
    converged: result(1),
    iterationLimitReached: result(1),
    iterationCount: result(1)
  };
  const mediumValidity = options.mediumValidity
    ? importGraphBuffer(graph, 'input-validity', input(options.mediumValidity), 'uint32', cellCount)
    : undefined;
  const mediumMetadata = {
    id: 'medium',
    format: 'float32' as const,
    validity: mediumValidity,
    noDataValue: options.noDataValue,
    scale: options.scale
  };
  const medium: GPURasterBand<'float32'> =
    options.medium instanceof Float32Array
      ? {
          ...mediumMetadata,
          storage: {
            kind: 'buffer',
            values: importGraphBuffer(graph, 'medium', input(options.medium), 'float32', cellCount)
          }
        }
      : {
          ...mediumMetadata,
          storage: {
            kind: 'texture',
            view: graph.createTextureView(
              graph.importTexture(
                {
                  id: 'medium',
                  format: 'r32float',
                  width: grid.width,
                  height: grid.height,
                  usage: options.medium.props.usage
                },
                options.medium
              )
            )
          }
        };
  try {
    new GPURasterTravelTime({
      grid,
      medium,
      seedMask: importGraphBuffer(graph, 'seeds', seedBuffer, 'uint32', cellCount),
      parameters: parameters.importToGraph(graph),
      cellSizeMode,
      mediumKind: options.mediumKind,
      maximumIterations,
      output: {
        travelTimes: importGraphBuffer(graph, 'times', readbacks.travelTimes, 'float32', cellCount),
        validity: importGraphBuffer(graph, 'validity', readbacks.validity, 'uint32', cellCount),
        status: {
          converged: importGraphBuffer(graph, 'converged', readbacks.converged, 'uint32', 1),
          iterationLimitReached: importGraphBuffer(
            graph,
            'limited',
            readbacks.iterationLimitReached,
            'uint32',
            1
          ),
          iterationCount: importGraphBuffer(
            graph,
            'iterations',
            readbacks.iterationCount,
            'uint32',
            1
          )
        }
      }
    }).addToGraph(graph);
    const compiled = graph.compile();
    return {
      seedBuffer,
      parameters,
      async run() {
        submitGraph(device, compiled);
        const [travelTimes, validity, [converged], [iterationLimitReached], [iterationCount]] =
          await Promise.all([
            readFloat32(readbacks.travelTimes),
            readUint32(readbacks.validity),
            readUint32(readbacks.converged),
            readUint32(readbacks.iterationLimitReached),
            readUint32(readbacks.iterationCount)
          ]);
        return {travelTimes, validity, converged, iterationLimitReached, iterationCount};
      },
      destroy() {
        compiled.destroy();
        for (const buffer of owned) buffer.destroy();
      }
    };
  } catch (error) {
    for (const buffer of owned) buffer.destroy();
    throw error;
  }
}

function expectTravelTimes(
  actual: ArrayLike<number>,
  validity: ArrayLike<number>,
  expected: ArrayLike<number>
): void {
  expect(actual.length).toBe(expected.length);
  expect(validity.length).toBe(expected.length);
  let maximumRelativeError = 0;
  for (let cell = 0; cell < expected.length; cell++) {
    const time = expected[cell];
    if (Number.isFinite(time)) {
      expect(validity[cell], `validity at cell ${cell}`).toBe(1);
      expect(Number.isFinite(actual[cell]), `finite time at cell ${cell}`).toBe(true);
      maximumRelativeError = Math.max(
        maximumRelativeError,
        Math.abs(actual[cell] - time) / Math.max(1, time)
      );
    } else {
      expect(validity[cell]).toBe(0);
      expect(actual[cell]).toBeNaN();
    }
  }
  // Float32 versus float64 fast marching, absolute under one and relative above one.
  expect(maximumRelativeError).toBeLessThan(3e-5);
}

it('converges to fast marching on a fixed point-source grid and improves on the unit D8 field', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const width = 65;
  const height = 33;
  const seeds = new Uint32Array(width * height);
  seeds[0] = 1;
  const medium = new Float32Array(seeds.length).fill(1);
  const fixture = makeFixture(device, {
    grid: makeGPURasterMetadata({width, height}),
    medium,
    seeds,
    maximumIterations: 65
  });
  try {
    const result = await fixture.run();
    expectTravelTimes(
      result.travelTimes,
      result.validity,
      marchTravelTimes({width, height, seeds, slowness: medium})
    );
    expect(result).toMatchObject({converged: 1, iterationLimitReached: 0});
    expect(result.iterationCount).toBeGreaterThan(1);
    expect(result.iterationCount).toBeLessThan(65);
    const exact = Math.hypot(64, 27);
    expect(Math.abs(result.travelTimes[27 * width + 64] - exact)).toBeLessThan(
      (getUnitD8Distance(64, 27) - exact) / 5
    );
  } finally {
    fixture.destroy();
  }
});

it('preserves exact unit axial travel when speed and spacing are both 2^127', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const speed = 2 ** 127;
  const fixture = makeFixture(device, {
    grid: makeGPURasterMetadata({width: 2, height: 1, cellSize: speed}),
    medium: Float32Array.of(speed, speed),
    mediumKind: 'speed',
    seeds: Uint32Array.of(1, 0),
    maximumIterations: 4
  });
  try {
    const result = await fixture.run();
    expect(result.travelTimes).toEqual([0, 1]);
    expect(result.validity).toEqual([1, 1]);
    expect(result).toMatchObject({converged: 1, iterationLimitReached: 0});
  } finally {
    fixture.destroy();
  }
});

it.each([
  {cellSize: [1, 1], source: 0},
  {cellSize: [2, 1], source: 3}
] as const)('initializes the first diagonal from seed $source at its analytic travel time', async ({
  cellSize,
  source
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const seeds = new Uint32Array(4);
  seeds[source] = 1;
  const fixture = makeFixture(device, {
    grid: makeGPURasterMetadata({width: 2, height: 2, cellSize}),
    medium: new Float32Array(4).fill(1),
    seeds,
    maximumIterations: 4
  });
  try {
    const result = await fixture.run();
    expect(result.travelTimes[3 - source]).toBeCloseTo(Math.hypot(...cellSize), 6);
    expect(result.validity).toEqual([1, 1, 1, 1]);
    expect(result).toMatchObject({converged: 1, iterationLimitReached: 0});
  } finally {
    fixture.destroy();
  }
});

it.each([
  {kind: 'barrier', medium: [1, 1, 1, 1], validity: [1, 0, 1, 1], axialTime: Infinity},
  {kind: 'medium boundary', medium: [1, 2, 1, 1], validity: [1, 1, 1, 1], axialTime: 2}
])('does not initialize a diagonal across a $kind', async ({medium, validity, axialTime}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeFixture(device, {
    grid: makeGPURasterMetadata({width: 2, height: 2}),
    medium: Float32Array.from(medium),
    mediumValidity: Uint32Array.from(validity),
    mediumKind: 'slowness',
    seeds: Uint32Array.of(1, 0, 0, 0),
    maximumIterations: 4
  });
  try {
    const result = await fixture.run();
    expectTravelTimes(result.travelTimes, result.validity, [0, axialTime, 1, 2]);
    expect(result).toMatchObject({converged: 1, iterationLimitReached: 0});
  } finally {
    fixture.destroy();
  }
});

it('the buffer operation reproduces fast marching and the refracted arrival through two speeds', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeRefractionFixture();
  const {width, height, seeds, encodedSlowness, receiver, fermat} = fixture;
  const grid = makeGPURasterMetadata({width, height});
  const operation = new GPURasterTravelTimeOperation({
    grid,
    maximumIterations: 72,
    mediumKind: 'slowness',
    medium: {
      id: 'slowness',
      format: 'uint32',
      storage: {kind: 'buffer', values: 'slowness'},
      scale: 1 / 3
    },
    seedMask: 'seeds',
    parameters: 'parameters',
    output: {
      travelTimes: 'times',
      validity: 'validity',
      status: {converged: 'converged', iterationLimitReached: 'limited'}
    }
  });
  const result = await runOperationGraph(device, {
    inputs: {
      slowness: {format: 'uint32', values: encodedSlowness},
      seeds: {format: 'uint32', values: seeds},
      parameters: {format: 'float32', values: getGPURasterTravelTimeParameterValues({}, grid)}
    },
    operations: [operation],
    outputs: ['times', 'validity', 'converged', 'limited']
  });
  expectTravelTimes(result['times'], result['validity'], marchTravelTimes(fixture));
  expect(Array.from(result['converged'])).toEqual([1]);
  expect(Array.from(result['limited'])).toEqual([0]);
  expect(Math.abs(result['times'][receiver] - fermat.travelTime)).toBeLessThan(0.35);
  expect(result['times'][receiver]).toBeLessThan(fermat.straightTime - 2);
});

it('replay reinitializes a disconnected field, applies calibration and repacks the affine', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const width = 7;
  const height = 1;
  const seeds = Uint32Array.of(1, 0, 9, 8, 0, 1, 0);
  const slowness = [0.5, 1, Infinity, Infinity, 2, 1, 2];
  const fixture = makeFixture(device, {
    grid: makeGPURasterMetadata({width, height}),
    medium: Float32Array.of(4, 2, 5, -9, 1, 2, 1),
    mediumValidity: Uint32Array.of(1, 1, 0, 1, 1, 1, 1),
    noDataValue: -9,
    scale: 0.5,
    seeds,
    maximumIterations: 8
  });
  try {
    const initial = await fixture.run();
    expectTravelTimes(
      initial.travelTimes,
      initial.validity,
      marchTravelTimes({width, height, seeds, slowness})
    );
    expect(initial).toMatchObject({converged: 1, iterationLimitReached: 0, iterationCount: 2});

    fixture.seedBuffer.write(Uint32Array.of(0, 0, 1, 0, 0, 0, 0));
    const empty = await fixture.run();
    expectTravelTimes(empty.travelTimes, empty.validity, new Float64Array(width).fill(Infinity));
    expect(empty).toMatchObject({converged: 1, iterationLimitReached: 0, iterationCount: 1});

    const movedSeeds = Uint32Array.of(0, 0, 0, 0, 0, 0, 1);
    fixture.seedBuffer.write(movedSeeds);
    const stretchedGrid = makeGPURasterMetadata({width, height, cellSize: [3, 2]});
    fixture.parameters.write(getGPURasterTravelTimeParameterValues({}, stretchedGrid));
    const moved = await fixture.run();
    expectTravelTimes(
      moved.travelTimes,
      moved.validity,
      marchTravelTimes({
        width,
        height,
        seeds: movedSeeds,
        slowness,
        spacing: [3, 2]
      })
    );
    expect(moved).toMatchObject({converged: 1, iterationLimitReached: 0, iterationCount: 3});
  } finally {
    fixture.destroy();
  }
});

it('reads convergence tolerance on replay and always counts newly reached cells', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const width = 3;
  const height = 2;
  const grid = makeGPURasterMetadata({width, height});
  const seeds = Uint32Array.of(1, 0, 0, 0, 0, 0);
  const fixture = makeFixture(device, {
    grid,
    medium: Float32Array.of(1, 0.1, 1, 1, 1, 1),
    seeds,
    maximumIterations: 8
  });
  try {
    const strict = await fixture.run();
    expect(strict).toMatchObject({converged: 1, iterationLimitReached: 0, iterationCount: 4});

    fixture.parameters.write(
      getGPURasterTravelTimeParameterValues({convergenceTolerance: 10}, grid)
    );
    const loose = await fixture.run();
    expect(loose).toMatchObject({converged: 1, iterationLimitReached: 0, iterationCount: 3});
    const expected = marchTravelTimes({width, height, seeds, slowness: [1, 10, 1, 1, 1, 1]});
    expectTravelTimes(strict.travelTimes, strict.validity, expected);
    expectTravelTimes(loose.travelTimes, loose.validity, expected);
  } finally {
    fixture.destroy();
  }
});

it.each([
  0, 1
])('publishes the best available field when the budget is %i sweeps', async maximumIterations => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid = makeGPURasterMetadata({width: 6, height: 1});
  const fixture = makeFixture(device, {
    grid,
    medium: new Float32Array(6).fill(1),
    seeds: Uint32Array.of(1, 0, 0, 0, 0, 0),
    maximumIterations
  });
  try {
    const result = await fixture.run();
    const expected = [
      0,
      maximumIterations === 0 ? Infinity : 1,
      Infinity,
      Infinity,
      Infinity,
      Infinity
    ];
    expectTravelTimes(result.travelTimes, result.validity, expected);
    expect(result).toMatchObject({
      converged: 0,
      iterationLimitReached: 1,
      iterationCount: maximumIterations
    });
  } finally {
    fixture.destroy();
  }
});

it.each([
  {shape: 'equal', cellSize: [1, 1], axialSlowness: 2e38},
  {shape: 'unequal', cellSize: [1, 1.25], axialSlowness: 1.52e38}
] as const)('keeps a representable two-axis root with $shape steps when the one-axis update overflows', async ({
  cellSize,
  axialSlowness
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const width = 2;
  const height = 2;
  const seeds = Uint32Array.of(1, 0, 0, 0);
  const slowness = Float32Array.of(1, 2e38, axialSlowness, 1.8e38);
  const fixture = makeFixture(device, {
    grid: makeGPURasterMetadata({width, height, cellSize: [...cellSize]}),
    medium: slowness,
    mediumKind: 'slowness',
    seeds,
    maximumIterations: 8
  });
  try {
    const result = await fixture.run();
    const expected = marchTravelTimes({width, height, seeds, slowness, spacing: cellSize});
    const maximumFloat32 = 3.4028234663852886e38;
    expect(expected[2] + cellSize[0] * slowness[3]).toBeGreaterThan(maximumFloat32);
    expect(expected[3]).toBeLessThan(maximumFloat32);
    expectTravelTimes(result.travelTimes, result.validity, expected);
    expect(result).toMatchObject({converged: 1, iterationLimitReached: 0});
  } finally {
    fixture.destroy();
  }
});

it('leaves arrivals above float32 range unreached in a one-axis corridor', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeFixture(device, {
    grid: makeGPURasterMetadata({width: 4, height: 1}),
    medium: Float32Array.of(1, 2e38, 2e38, 1),
    mediumKind: 'slowness',
    seeds: Uint32Array.of(1, 0, 0, 0),
    maximumIterations: 8
  });
  try {
    const result = await fixture.run();
    expectTravelTimes(result.travelTimes, result.validity, [0, 2e38, Infinity, Infinity]);
    expect(result).toMatchObject({converged: 1, iterationLimitReached: 0});
  } finally {
    fixture.destroy();
  }
});

it('detects a change in the final workgroup of a multi-level convergence reduction', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const width = 513;
  const height = 257;
  const cellCount = width * height;
  const seeds = new Uint32Array(cellCount);
  seeds[cellCount - 2] = 1;
  const medium = new Float32Array(cellCount);
  medium.fill(1, cellCount - 2);
  const fixture = makeFixture(device, {
    grid: makeGPURasterMetadata({width, height}),
    medium,
    seeds,
    maximumIterations: 3
  });
  try {
    const result = await fixture.run();
    expect(result).toMatchObject({converged: 1, iterationLimitReached: 0, iterationCount: 2});
    expect(result.travelTimes.slice(-2)).toEqual([0, 1]);
    expect(result.validity.slice(-2)).toEqual([1, 1]);
    expect(result.validity.reduce((count, value) => count + value, 0)).toBe(2);
  } finally {
    fixture.destroy();
  }
});

it('publishes a valid tentative arrival that drops on convergence', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid = makeGPURasterMetadata({width: 3, height: 2});
  const seeds = Uint32Array.of(1, 0, 0, 0, 0, 0);
  const medium = Float32Array.of(1, 10, 1, 1, 1, 1);
  for (const [maximumIterations, expectedTime, converged] of [
    [2, 11, 0],
    [8, 4, 1]
  ]) {
    const fixture = makeFixture(device, {
      grid,
      medium,
      mediumKind: 'slowness',
      seeds,
      maximumIterations
    });
    try {
      const result = await fixture.run();
      expect(result.travelTimes[2]).toBeCloseTo(expectedTime, 5);
      expect(result.validity[2]).toBe(1);
      expect(result).toMatchObject({converged, iterationLimitReached: 1 - converged});
    } finally {
      fixture.destroy();
    }
  }
});

it.each([
  {mode: 'geographic', cellSize: [0.02, 0.012], origin: [0, 60]},
  {mode: 'web-mercator', cellSize: [650, 450], origin: [0, 8399737]}
] as const)('applies $mode ground spacing per row with a texture-backed medium', async ({
  mode,
  cellSize,
  origin
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const width = 3;
  const height = 3;
  const grid = makeGPURasterMetadata({width, height, cellSize: [...cellSize], origin: [...origin]});
  const medium = device.createTexture({
    format: 'r32float',
    width,
    height,
    usage: Texture.SAMPLE | Texture.COPY_DST
  });
  try {
    // A non-finite sample is impassable even when named as a seed.
    medium.writeData(Float32Array.of(2, 2, 2, 2, Infinity, 2, 2, 2, 2));
    const seeds = Uint32Array.of(1, 0, 0, 0, 1, 0, 0, 0, 0);
    const fixture = makeFixture(device, {
      grid,
      medium,
      seeds,
      cellSizeMode: mode,
      maximumIterations: 12
    });
    try {
      const result = await fixture.run();
      const georeference = getRasterGridGeoreference(grid);
      const slowness = [0.5, 0.5, 0.5, 0.5, Infinity, 0.5, 0.5, 0.5, 0.5];
      const expected = marchTravelTimes({
        width,
        height,
        seeds,
        slowness,
        spacing: row => getRasterGroundCellSize(mode, georeference, row + 0.5, height)
      });
      expectTravelTimes(result.travelTimes, result.validity, expected);
      expect(result).toMatchObject({converged: 1, iterationLimitReached: 0});

      const rotated = {...grid, affine: [0, 1, 0, 1, 0, 60] as const};
      expect(() =>
        fixture.parameters.write(
          getGPURasterTravelTimeParameterValues({cellSizeMode: mode}, rotated)
        )
      ).toThrow(/cell sizes need an axis-aligned grid/);
      const retained = await fixture.run();
      expectTravelTimes(retained.travelTimes, retained.validity, expected);

      // A packer call that omits the geographic mode cannot give a misleading finite time.
      fixture.parameters.write(getGPURasterTravelTimeParameterValues({}, rotated));
      const mismatched = await fixture.run();
      expectTravelTimes(
        mismatched.travelTimes,
        mismatched.validity,
        new Float64Array(width * height).fill(Infinity)
      );

      const movedGrid = makeGPURasterMetadata({
        width,
        height,
        cellSize: [cellSize[0] * 2, cellSize[1]],
        origin: [...origin]
      });
      fixture.parameters.write(
        getGPURasterTravelTimeParameterValues({cellSizeMode: mode}, movedGrid)
      );
      const moved = await fixture.run();
      const movedGeoreference = getRasterGridGeoreference(movedGrid);
      expectTravelTimes(
        moved.travelTimes,
        moved.validity,
        marchTravelTimes({
          width,
          height,
          seeds,
          slowness,
          spacing: row => getRasterGroundCellSize(mode, movedGeoreference, row + 0.5, height)
        })
      );
    } finally {
      fixture.destroy();
    }
  } finally {
    medium.destroy();
  }
});
