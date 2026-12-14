// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/api';
import {GPUElementwise} from '@luma.gl/graph/gpu-primitives';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  GPURoadEndpointStitching,
  getGPURoadEndpointStitchingCapacity
} from '../../../src/raster-analysis/road-extraction/endpoint-stitching/index';
import {addRoadExtractionRecipe} from '../../../src/raster-analysis/road-extraction/road-extraction-recipe';
import {
  addPreparedRoadExtractionRecipe,
  GPURoadTilePreparation,
  type GPURoadTilePreparationOutput
} from '../../../src/raster-analysis/road-extraction/tiled-preparation/index';
import {getGPURasterSkeletonNetworkParameterValues} from '../../../src/raster-analysis/skeleton-network/index';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {readFloat32, readUint32, submitGraph} from '../../utils/gpu-contributor-test-utils';
import {makeRoadStitchingOutput} from './road-endpoint-stitching-test-ports';
import {makeRoadScene, ROAD_TEST_NODATA} from './road-extraction-oracle';
import {makeRoadOutput, type RoadTestFormat} from './road-extraction-test-ports';
import {
  cornerGrid,
  decimalNoDataGrid,
  makeCornerCrossings,
  makeDecimalNoDataCore,
  makeSeparatedHaloCores,
  makeSideCrossings,
  preparationThresholds,
  prepareRoadCoresOnCPU,
  separatedHaloGrid,
  sideGrid,
  type RoadProbabilityCore
} from './road-tile-preparation-oracle';

function makeHarness(device: Device) {
  const graph = new GPUCommandGraph(device);
  const buffers = new Map<string, {buffer: Buffer; words: number}>();
  let compiled: ReturnType<typeof graph.compile> | undefined;
  function upload<Format extends RoadTestFormat>(
    name: string,
    format: Format,
    values: ArrayLike<number>
  ) {
    const components = format.endsWith('x2') ? 2 : 1;
    const buffer = device.createBuffer({
      data: format.startsWith('uint32') ? Uint32Array.from(values) : Float32Array.from(values),
      usage: Buffer.STORAGE | Buffer.COPY_SRC | Buffer.COPY_DST
    });
    buffers.set(name, {buffer, words: values.length});
    return importGraphBuffer(graph, name, buffer, format, values.length / components);
  }
  return {
    graph,
    upload,
    output<Format extends RoadTestFormat>(name: string, format: Format, length: number) {
      const components = format.endsWith('x2') ? 2 : 1;
      return upload(name, format, new Array<number>(length * components).fill(12345));
    },
    writeThresholds(values: Float32Array) {
      buffers.get('thresholds')!.buffer.write(Float32Array.of(12345, ...values));
    },
    writeWord(name: string, value: number) {
      buffers.get(name)!.buffer.write(Uint32Array.of(value));
    },
    read(name: string) {
      const {buffer, words} = buffers.get(name)!;
      return readUint32(buffer, words);
    },
    readFloat(name: string) {
      const {buffer, words} = buffers.get(name)!;
      return readFloat32(buffer, words);
    },
    submit() {
      compiled ??= graph.compile();
      submitGraph(device, compiled, undefined);
    },
    destroy() {
      compiled?.destroy();
      for (const {buffer} of buffers.values()) buffer.destroy();
    }
  };
}

type Harness = ReturnType<typeof makeHarness>;

function declarePreparation(
  harness: Harness,
  grid: GPURasterMetadata,
  cores: readonly RoadProbabilityCore[],
  closingRadius: number,
  maximumIterations = 16
) {
  const tiles = cores.map(
    ({probabilities, validity, pixelBounds, grade, noDataValue, scale, offset}, index) => ({
      pixelBounds,
      grade,
      input: {
        id: `probabilities-${index}`,
        format: 'float32',
        storage: {
          kind: 'buffer',
          values: harness.upload(`samples-${index}`, 'float32', probabilities)
        },
        validity: harness.upload(`source-validity-${index}`, 'uint32', validity),
        noDataValue,
        scale,
        offset
      } as const
    })
  );
  const thresholdStorage = harness.upload(
    'thresholds',
    'float32',
    Float32Array.of(12345, ...preparationThresholds)
  );
  const thresholds = harness.graph.createDataView(thresholdStorage.buffer, {
    format: 'float32',
    length: 2,
    byteOffset: 4
  });
  const word = (name: string) => harness.output(name, 'uint32', 1);
  const output: GPURoadTilePreparationOutput = {
    tiles: cores.map(({probabilities}, index) => ({
      hysteresis: harness.output(`hysteresis-${index}`, 'uint32', probabilities.length),
      values: harness.output(`closed-${index}`, 'uint32', probabilities.length),
      validity: harness.output(`validity-${index}`, 'uint32', probabilities.length)
    })),
    status: {
      complete: word('complete'),
      validity: word('threshold-validity'),
      converged: word('converged'),
      iterationCount: word('iteration-count'),
      iterationLimitReached: word('iteration-limit')
    }
  };
  harness.graph.add(
    new GPURoadTilePreparation({
      grid,
      tiles,
      thresholds,
      closingRadius,
      maximumIterations,
      output
    })
  );
  return {output, tiles, thresholds};
}

async function expectCoreMasks(
  harness: Harness,
  expected: ReturnType<typeof prepareRoadCoresOnCPU>
) {
  for (const [index, masks] of expected.entries()) {
    const [hysteresis, values, validity] = await Promise.all([
      harness.read(`hysteresis-${index}`),
      harness.read(`closed-${index}`),
      harness.read(`validity-${index}`)
    ]);
    expect({hysteresis, values, validity}).toEqual(masks);
  }
}

async function expectComplete(harness: Harness) {
  expect(await harness.read('complete')).toEqual([1]);
  expect(await harness.read('threshold-validity')).toEqual([1]);
  expect(await harness.read('converged')).toEqual([1]);
  expect(await harness.read('iteration-limit')).toEqual([0]);
  const [iterations] = await harness.read('iteration-count');
  expect(iterations).toBeGreaterThan(0);
  expect(iterations).toBeLessThanOrEqual(17);
}

it('matches monolithic side-seam hysteresis and closing, and clears the state on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = makeHarness(device);
  try {
    const cores = makeSideCrossings();
    declarePreparation(harness, sideGrid, cores, 1);
    harness.submit();
    await expectCoreMasks(harness, prepareRoadCoresOnCPU(sideGrid, cores, 1));
    await expectComplete(harness);

    const higher = Float32Array.of(0.5, 1);
    harness.writeThresholds(higher);
    harness.submit();
    await expectCoreMasks(harness, prepareRoadCoresOnCPU(sideGrid, cores, 1, higher));
    await expectComplete(harness);

    const reversed = Float32Array.of(0.75, 0.5);
    harness.writeThresholds(reversed);
    harness.submit();
    await expectCoreMasks(harness, prepareRoadCoresOnCPU(sideGrid, cores, 1, reversed));
    for (const name of ['complete', 'threshold-validity', 'converged', 'iteration-limit']) {
      expect(await harness.read(name)).toEqual([0]);
    }
    expect(await harness.read('iteration-count')).toEqual([1]);
  } finally {
    harness.destroy();
  }
});

it('matches monolithic grade-specific masks across a diagonal corner, with an overlapping grade', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = makeHarness(device);
  try {
    const cores = makeCornerCrossings();
    declarePreparation(harness, cornerGrid, cores, 1);
    harness.submit();
    await expectCoreMasks(harness, prepareRoadCoresOnCPU(cornerGrid, cores, 1));
    await expectComplete(harness);
  } finally {
    harness.destroy();
  }
});

it('marks budget exhaustion and keeps strong seeds, reached weak cells and validity', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = makeHarness(device);
  try {
    const cores = makeCornerCrossings();
    cores[2].probabilities.set([0.75, 0, 0, 0, 0, 0]);
    declarePreparation(harness, cornerGrid, cores, 0, 1);
    harness.submit();
    const expected = prepareRoadCoresOnCPU(cornerGrid, cores, 0, preparationThresholds, 1);
    expect(expected[1].hysteresis[10]).toBe(1);
    expect(expected[1].hysteresis[15]).toBe(1);
    expect(expected[0].hysteresis[0]).toBe(0);
    expect(expected[2].hysteresis[0]).toBe(1);
    await expectCoreMasks(harness, expected);
    expect(await harness.read('complete')).toEqual([0]);
    expect(await harness.read('threshold-validity')).toEqual([1]);
    expect(await harness.read('converged')).toEqual([0]);
    expect(await harness.read('iteration-count')).toEqual([2]);
    expect(await harness.read('iteration-limit')).toEqual([1]);
  } finally {
    harness.destroy();
  }
});

it.each([
  'gap',
  'fully seeded'
] as const)('preserves the single-tile legacy mask, validity and every CSR word for %s', async scene => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = makeHarness(device);
  try {
    const fullySeeded = scene === 'fully seeded';
    const {grid, probabilities, validity} = fullySeeded
      ? {
          grid: {...sideGrid, width: 3, height: 1},
          probabilities: Float32Array.of(1, 1, 1),
          validity: Uint32Array.of(1, 1, 1)
        }
      : makeRoadScene('gap');
    const closingRadius = fullySeeded ? 0 : 1;
    const maximumHysteresisIterations = fullySeeded ? 1 : 16;
    const cores: RoadProbabilityCore[] = [
      {
        pixelBounds: [0, 0, grid.width, grid.height],
        probabilities,
        validity,
        noDataValue: ROAD_TEST_NODATA
      }
    ];
    const {output, tiles, thresholds} = declarePreparation(
      harness,
      grid,
      cores,
      closingRadius,
      maximumHysteresisIterations
    );
    const traceOptions = {
      grid,
      parameters: harness.upload(
        'trace-parameters',
        'float32',
        getGPURasterSkeletonNetworkParameterValues({grid})
      ),
      maximumIterations: 4,
      maximumThinningIterations: 4
    };
    const capacity = fullySeeded
      ? {nodeCapacity: 3, edgeCapacity: 6, vertexCapacity: 24}
      : {nodeCapacity: 8, edgeCapacity: 6, vertexCapacity: 32};
    const legacy = addRoadExtractionRecipe(harness.graph, {
      ...traceOptions,
      id: 'legacy',
      input: tiles[0].input,
      thresholds,
      closingRadius,
      maximumHysteresisIterations,
      output: makeRoadOutput(
        (name, format, length) => harness.output(`legacy-${name}`, format, length),
        capacity
      )
    });
    const prepared = addPreparedRoadExtractionRecipe(harness.graph, {
      ...traceOptions,
      id: 'prepared',
      preparation: {...output.tiles[0], status: output.status},
      output: makeRoadOutput(
        (name, format, length) => harness.output(`prepared-${name}`, format, length),
        capacity
      )
    });
    expect(prepared.outputs.stitchingMask.values).toBe(output.tiles[0].values);
    expect(prepared.outputs.stitchingMask.validity).toBe(output.tiles[0].validity);
    for (const [name, view] of [
      ['hysteresis', legacy.intermediates.hysteresis.storage.values],
      ['closed', legacy.outputs.stitchingMask.values],
      ['validity', legacy.outputs.stitchingMask.validity]
    ] as const) {
      harness.graph.add(
        new GPUElementwise({
          id: `copy-legacy-${name}`,
          operation: 'copy',
          input: view,
          output: harness.output(`legacy-mask-${name}`, 'uint32', view.length)
        })
      );
    }
    harness.submit();
    await expectCoreMasks(
      harness,
      prepareRoadCoresOnCPU(
        grid,
        cores,
        closingRadius,
        preparationThresholds,
        maximumHysteresisIterations
      )
    );
    if (fullySeeded) {
      expect(await harness.read('hysteresis-0')).toEqual([1, 1, 1]);
      expect(await harness.read('prepared-count')).toEqual([2]);
      expect(await harness.read('iteration-limit')).toEqual([0]);
    }
    for (const name of ['hysteresis', 'closed', 'validity']) {
      expect(await harness.read(`${name}-0`)).toEqual(await harness.read(`legacy-mask-${name}`));
    }
    for (const name of ['offsets', 'neighbors', 'weights', 'count', 'complete', 'overflow']) {
      // Read raw words for weights as well, including the bit pattern of padded NaNs.
      expect(await harness.read(`prepared-${name}`)).toEqual(await harness.read(`legacy-${name}`));
    }
    expect(await harness.read('prepared-complete')).toEqual([1]);
  } finally {
    harness.destroy();
  }
});

it('traces and stitches a four-core weak corridor and forwards incomplete preparation', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = makeHarness(device);
  try {
    const grid = sideGrid;
    const cores = makeSideCrossings().map(core => {
      const probabilities = new Float32Array(core.probabilities.length);
      const left = core.pixelBounds[0];
      for (let column = 0; column < 4; column++) {
        const globalColumn = left + column;
        if (globalColumn >= 1 && globalColumn <= 14) probabilities[8 + column] = 0.5;
        if (globalColumn === 1) probabilities[8 + column] = 0.75;
      }
      return {...core, probabilities, scale: 1, offset: 0};
    });
    const closingRadius = 0;
    const {output} = declarePreparation(harness, grid, cores, closingRadius);
    // Replay with a withheld certificate while the actual masks and convergence stay valid.
    const traceStatus = {
      ...output.status,
      complete: harness.upload('trace-preparation-complete', 'uint32', [1])
    };
    const tiles = cores.map(({pixelBounds}, index) => {
      const tileGrid: GPURasterMetadata = {
        ...grid,
        width: 4,
        affine: [1, 0, pixelBounds[0], 0, -1, grid.height]
      };
      const trace = addPreparedRoadExtractionRecipe(harness.graph, {
        id: `trace-${index}`,
        grid: tileGrid,
        parameters: harness.upload(
          `tile-parameters-${index}`,
          'float32',
          getGPURasterSkeletonNetworkParameterValues({grid: tileGrid})
        ),
        maximumIterations: 0,
        maximumThinningIterations: 4,
        preparation: {...output.tiles[index], status: traceStatus},
        output: makeRoadOutput(
          (name, format, length) => harness.output(`trace-${index}-${name}`, format, length),
          {nodeCapacity: 6, edgeCapacity: 6, vertexCapacity: 24}
        )
      });
      return {pixelBounds, network: trace.outputs};
    });
    const capacity = getGPURoadEndpointStitchingCapacity(grid, tiles);
    harness.graph.add(
      new GPURoadEndpointStitching({
        grid,
        tiles,
        parameters: harness.upload(
          'stitch-parameters',
          'float32',
          getGPURasterSkeletonNetworkParameterValues({grid})
        ),
        maximumIterations: 0,
        maximumThinningIterations: 4,
        output: makeRoadStitchingOutput(
          (name, format, length) => harness.output(`stitched-${name}`, format, length),
          capacity
        )
      })
    );
    harness.submit();
    await expectCoreMasks(harness, prepareRoadCoresOnCPU(grid, cores, closingRadius));
    expect(await harness.read('stitched-complete')).toEqual([1]);
    expect(await harness.read('stitched-count')).toEqual([2]);
    expect((await harness.read('stitched-offsets')).slice(0, 3)).toEqual([0, 1, 2]);
    expect((await harness.read('stitched-neighbors')).slice(0, 2)).toEqual([1, 0]);
    expect((await harness.readFloat('stitched-positions')).slice(0, 4)).toEqual([
      1.5, 8.5, 14.5, 8.5
    ]);
    expect((await harness.readFloat('stitched-weights')).slice(0, 2)).toEqual([13, 13]);

    harness.writeWord('trace-preparation-complete', 0);
    harness.submit();
    expect(await harness.read('converged')).toEqual([1]);
    expect((await harness.read('closed-0')).slice(8, 12)).toEqual([1, 1, 1, 1]);
    expect(await harness.read('trace-0-complete')).toEqual([0]);
    expect(await harness.read('stitched-complete')).toEqual([0]);
    expect(await harness.read('stitched-input-incomplete')).toEqual([1]);
  } finally {
    harness.destroy();
  }
});

it.each([
  {
    name: 'closing across a missing column between disjoint cores',
    grid: separatedHaloGrid,
    cores: makeSeparatedHaloCores(),
    closingRadius: 2,
    first: {hysteresis: [0], values: [1], validity: [1]}
  },
  {
    name: 'float32-encoded decimal no-data',
    grid: decimalNoDataGrid,
    cores: [makeDecimalNoDataCore()],
    closingRadius: 0,
    first: {hysteresis: [0], values: [0], validity: [0]}
  }
])('matches the monolithic oracle for $name', async ({grid, cores, closingRadius, first}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = makeHarness(device);
  try {
    declarePreparation(harness, grid, cores, closingRadius);
    harness.submit();
    const expected = prepareRoadCoresOnCPU(grid, cores, closingRadius);
    expect(expected[0]).toEqual(first);
    await expectCoreMasks(harness, expected);
    await expectComplete(harness);
  } finally {
    harness.destroy();
  }
});
