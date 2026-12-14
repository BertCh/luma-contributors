// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph, type GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {
  GPUParameterBuffer,
  importGraphBuffer
} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  getGPURasterSuperpixelsParameterValues,
  GPU_RASTER_SUPERPIXELS_PARAMETER_LENGTH,
  GPURasterSuperpixels,
  type GPURasterSuperpixelsProps
} from '../../../src/raster-analysis/superpixels/index';
import {createOutputBuffer, readUint32, submitGraph} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  clippedTileScene,
  computeSuperpixels,
  expectedStripedLabels,
  ISLAND_LABELS,
  ISLAND_VALIDITY,
  islandsScene,
  MISSING,
  spatialCentroidScene,
  splitFourConnectedLabels,
  stripedScene,
  tieScene,
  type SuperpixelScene
} from './superpixels-reference';
import scikitImageFixture from './scikit-image-0.26.0-slic.json';
import {makeGrid, makeOutput} from './superpixels-test-utils';

type Options = Pick<
  GPURasterSuperpixelsProps,
  'connectivity' | 'maximumIterations' | 'maximumConnectivityIterations'
>;

type Output = {
  labels: number[];
  validity: number[];
  status: Record<keyof GPURasterSuperpixelsProps['output']['status'], number>;
};

type Run = (
  compactness: number | Float32Array,
  noDataValues?: readonly (number | undefined)[]
) => Promise<Output>;

function rawCompactness(value: number): Float32Array {
  const values = new Float32Array(GPU_RASTER_SUPERPIXELS_PARAMETER_LENGTH);
  values[0] = value;
  return values;
}

async function withGraph(
  device: Device,
  scene: SuperpixelScene,
  options: Options,
  check: (run: Run) => Promise<void>
): Promise<void> {
  const graph = new GPUCommandGraph(device);
  const buffers = new Map<GraphDataView, Buffer>();
  const {width, height, seedSpacing} = scene;
  const cellCount = width * height;
  const parameters = new GPUParameterBuffer(device, {
    id: 'superpixel-test-settings',
    format: 'float32',
    length: GPU_RASTER_SUPERPIXELS_PARAMETER_LENGTH
  });
  const packedView = <Format extends 'float32' | 'uint32'>(
    format: Format,
    length: number,
    values?: Float32Array | Uint32Array
  ): GraphDataView<Format> => {
    const buffer = createOutputBuffer(device, length);
    const view = importGraphBuffer(
      graph,
      `superpixel-test-view-${buffers.size}`,
      buffer,
      format,
      length
    );
    buffers.set(view, buffer);
    if (values) buffer.write(values);
    return view;
  };
  try {
    const bands: GPURasterSuperpixelsProps['bands'] = scene.bands.map((band, index) => ({
      id: `feature-${index}`,
      format: 'float32',
      storage: {kind: 'buffer', values: packedView('float32', cellCount, band.values)},
      validity: band.validity && packedView('uint32', cellCount, band.validity)
    }));
    const output = makeOutput(length => packedView('uint32', length), cellCount);
    graph.add(
      new GPURasterSuperpixels({
        grid: makeGrid(width, height),
        seedSpacing,
        bands,
        parameters: parameters.importToGraph(graph),
        output,
        ...options
      })
    );
    const compiled = graph.compile();
    try {
      const read = (view: GraphDataView<'uint32'>) => readUint32(buffers.get(view)!, view.length);
      await check(async (compactness, noDataValues = scene.bands.map(band => band.noDataValue)) => {
        // Invalid raw writes exercise GPU-side rejection independently of the host packer.
        parameters.write(
          typeof compactness === 'number'
            ? getGPURasterSuperpixelsParameterValues({compactness, noDataValues})
            : compactness
        );
        submitGraph(device, compiled);
        const [
          labels,
          validity,
          [iterationCount],
          [converged],
          [iterationLimitReached],
          [complete],
          [approximation]
        ] = await Promise.all([
          read(output.labels),
          read(output.validity),
          read(output.status.iterationCount),
          read(output.status.converged),
          read(output.status.iterationLimitReached),
          read(output.status.complete),
          read(output.status.approximation)
        ]);
        return {
          labels,
          validity,
          status: {
            iterationCount,
            converged,
            iterationLimitReached,
            complete,
            approximation
          }
        };
      });
    } finally {
      compiled.destroy();
    }
  } finally {
    parameters.destroy();
    for (const buffer of buffers.values()) buffer.destroy();
  }
}

function expectRawResult(result: Output, reference: ReturnType<typeof computeSuperpixels>): void {
  expect(result.labels).toEqual(reference.labels);
  expect(result.validity).toEqual(reference.validity);
  expect(result.status).toEqual({
    iterationCount: reference.iterationCount,
    converged: reference.converged,
    iterationLimitReached: 1 - reference.converged,
    complete: reference.converged,
    approximation: 1
  });
}

it('matches the aligned scikit-image fixture at both compactness settings on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {cases} = scikitImageFixture;
  const scene = stripedScene(3);
  await withGraph(device, scene, {connectivity: 'none'}, async run => {
    for (const {compactness, labels} of cases) {
      const result = await run(compactness);
      expectRawResult(result, computeSuperpixels(scene, compactness, 10));
      expect(result.labels).toEqual(labels);
      expect(result.labels).toEqual(expectedStripedLabels(3, compactness === 0.25 ? 1 : 3));
    }
    expectRawResult(await run(0.25), computeSuperpixels(scene, 0.25, 10));
  });
});

it('skips both iteration stages on invalid settings and rearms default connectivity on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene: SuperpixelScene = {
    width: 2,
    height: 1,
    seedSpacing: 2,
    bands: [{values: new Float32Array(2)}]
  };
  await withGraph(device, scene, {}, async run => {
    const invalid = {
      labels: [MISSING, MISSING],
      validity: [0, 0],
      status: {
        iterationCount: 0,
        converged: 0,
        iterationLimitReached: 0,
        complete: 0,
        approximation: 0
      }
    };
    const valid = {
      labels: [0, 0],
      validity: [1, 1],
      status: {
        iterationCount: 4,
        converged: 1,
        iterationLimitReached: 0,
        complete: 1,
        approximation: 1
      }
    };
    expect(await run(rawCompactness(NaN))).toEqual(invalid);
    expect(await run(1)).toEqual(valid);
    expect(await run(rawCompactness(2 ** -80))).toEqual(invalid);
    expect(await run(1)).toEqual(valid);
  });
});

it('keeps a large constant band equivalent to a zero band after centroid updates', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const labels = [0, 0, 0, 1, 1, 1, 2];
  for (const value of [0, 6_000_001]) {
    const scene: SuperpixelScene = {
      width: 7,
      height: 1,
      seedSpacing: 3,
      bands: [{values: new Float32Array(7).fill(value)}]
    };
    await withGraph(device, scene, {connectivity: 'none'}, async run => {
      const result = await run(0.25);
      expectRawResult(result, computeSuperpixels(scene, 0.25, 10));
      expect(result.labels).toEqual(labels);
      expect(result.status.iterationCount).toBe(2);
    });
  }
});

it('uses spatial centroid updates to move a tied pixel on a constant masked raster', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = spatialCentroidScene();
  for (const [budget, expected] of [
    [1, [0, 0, MISSING, MISSING, 0, 1, 1, 1]],
    [2, [0, 0, MISSING, MISSING, 1, 1, 1, 1]]
  ] as const) {
    await withGraph(device, scene, {connectivity: 'none', maximumIterations: budget}, async run => {
      const result = await run(1);
      expectRawResult(result, computeSuperpixels(scene, 1, budget));
      expect(result.labels).toEqual(expected);
    });
  }
});

it('keeps the lower seed on a squared-distance tie, including a fourth-channel-only tie', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  for (const featureCount of [1, 4] as const) {
    const scene = tieScene(featureCount);
    await withGraph(device, scene, {connectivity: 'none', maximumIterations: 1}, async run => {
      const result = await run(2);
      expectRawResult(result, computeSuperpixels(scene, 2, 1));
      expect(result.labels).toEqual([0, 0, 0, 0, 0, 1]);
    });
  }
});

it('changes the raw nodata sentinel without changing the feature or output views', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene: SuperpixelScene = {
    width: 3,
    height: 1,
    seedSpacing: 3,
    bands: [{values: Float32Array.of(-99, -999, 4)}]
  };
  await withGraph(device, scene, {connectivity: 'none'}, async run => {
    for (const [sentinel, labels, validity] of [
      [-99, [MISSING, 0, 0], [0, 1, 1]],
      [-999, [0, MISSING, 0], [1, 0, 1]],
      [undefined, [0, 0, 0], [1, 1, 1]]
    ] as const) {
      const result = await run(1, [sentinel]);
      expect(result.labels).toEqual(labels);
      expect(result.validity).toEqual(validity);
    }
  });
});

it('preserves spatial separation at the smallest supported positive compactness', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene: SuperpixelScene = {
    width: 2,
    height: 1,
    seedSpacing: 1,
    bands: [{values: new Float32Array(2)}]
  };
  await withGraph(device, scene, {connectivity: 'none', maximumIterations: 1}, async run => {
    expect((await run(0)).labels).toEqual([0, 0]);
    expect((await run(2 ** -58)).labels).toEqual([0, 1]);
  });
});

it('gathers multiple lane blocks and handles a partial final assignment group', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = stripedScene(9);
  await withGraph(device, scene, {connectivity: 'none'}, async run => {
    const result = await run(0.25);
    expectRawResult(result, computeSuperpixels(scene, 0.25, 10));
    expect(result.labels).toEqual(expectedStripedLabels(9, 3));
  });
});

it('uses both features, the clamped edge seed and the fixed halo at zero compactness', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = clippedTileScene();
  await withGraph(device, scene, {connectivity: 'none'}, async run => {
    const result = await run(0);
    expectRawResult(result, computeSuperpixels(scene, 0, 10));
    expect(result.labels).toEqual([0, 0, 0, 0, 1, 1, 2]);
  });
});

it('publishes the current assignments when the clustering budget stops before refinement', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = stripedScene(3);
  await withGraph(device, scene, {connectivity: 'none', maximumIterations: 1}, async run => {
    const result = await run(0.25);
    expectRawResult(result, computeSuperpixels(scene, 0.25, 1));
    expect(result.labels).toEqual(expectedStripedLabels(3, 3));
  });
});

it('splits equal labels across nodata and diagonal contacts and keeps seed zero valid', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = islandsScene();
  await withGraph(device, scene, {}, async run => {
    const result = await run(1);
    const oracle = computeSuperpixels(scene, 1, 10, 4);
    expect(result.labels).toEqual(oracle.labels);
    expect(result.labels).toEqual(ISLAND_LABELS);
    expect(result.validity).toEqual(oracle.validity);
    expect(result.validity).toEqual(ISLAND_VALIDITY);
    expect(result.status).toEqual({
      iterationCount: expect.any(Number),
      converged: 1,
      iterationLimitReached: 0,
      complete: 1,
      approximation: 1
    });
    // At least one hook and a confirming no-change round, well short of the default split cap.
    expect(result.status.iterationCount).toBeGreaterThanOrEqual(oracle.iterationCount + 2);
    expect(result.status.iterationCount).toBeLessThan(oracle.iterationCount + 32);
  });
  await withGraph(device, scene, {maximumConnectivityIterations: 1}, async run => {
    const result = await run(1);
    expect(result.labels).toEqual(
      splitFourConnectedLabels(result.labels, scene.width, scene.height)
    );
    expect(result.labels.slice(4, 10)).toEqual([4, 0, MISSING, MISSING, 8, 4]);
    expect(result.labels[19]).toBe(4);
    expect(result.validity).toEqual(ISLAND_VALIDITY);
    expect(result.status).toEqual({
      iterationCount: 3,
      converged: 0,
      iterationLimitReached: 1,
      complete: 0,
      approximation: 1
    });
  });
  await withGraph(device, scene, {maximumConnectivityIterations: 2}, async run => {
    const result = await run(1);
    expect(result.labels).toEqual(ISLAND_LABELS);
    expect(result.labels).toEqual(
      splitFourConnectedLabels(result.labels, scene.width, scene.height)
    );
    expect(result.status.iterationCount).toBe(4);
    expect(result.status.converged).toBe(0);
    expect(result.status.iterationLimitReached).toBe(1);
  });
});

it('publishes the join completed before the one-round connectivity budget expires', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene: SuperpixelScene = {
    width: 2,
    height: 1,
    seedSpacing: 2,
    bands: [{values: new Float32Array(2)}]
  };
  await withGraph(device, scene, {maximumConnectivityIterations: 1}, async run => {
    expect(await run(1)).toEqual({
      labels: [0, 0],
      validity: [1, 1],
      status: {
        iterationCount: 3,
        converged: 0,
        iterationLimitReached: 1,
        complete: 0,
        approximation: 1
      }
    });
  });
});

it('preserves adjacent different seed classes when splitting into components', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = stripedScene(3);
  await withGraph(device, scene, {}, async run => {
    const result = await run(0.25);
    const oracle = computeSuperpixels(scene, 0.25, 10, 4);
    expect(result.labels).toEqual(oracle.labels);
    expect(result.labels).toEqual(expectedStripedLabels(3, 1).map(seed => [0, 1, 18, 19][seed]));
    expect(result.validity).toEqual(oracle.validity);
    expect(result.status.complete).toBe(1);
  });
});

it('recognizes a fully masked raster with valid parameters in one round', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = {
    width: 1,
    height: 1,
    seedSpacing: 1,
    bands: [{values: Float32Array.of(4), validity: Uint32Array.of(0)}]
  };
  await withGraph(device, scene, {connectivity: 'none'}, async run => {
    const result = await run(1);
    expectRawResult(result, computeSuperpixels(scene, 1, 10));
    expect(result.labels).toEqual([MISSING]);
    expect(result.validity).toEqual([0]);
    expect(result.status.iterationCount).toBe(1);
  });
});
