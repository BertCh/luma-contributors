// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPURasterFireSpreadEnsemble} from '@luma-contributors/analysis/raster-analysis';
import type {Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it, vi} from 'vitest';
import {
  createParallelWorldsExample,
  type ParallelWorldsResult
} from '../../../../examples/deck/spatial-analysis-showcase/src/scenes/parallel-worlds/parallel-worlds-compute';
import type {ParallelWorldsOptions} from '../../../../examples/deck/spatial-analysis-showcase/src/scenes/parallel-worlds/parallel-worlds-data';
import type {ParallelWorldsDisplay} from '../../../../examples/deck/spatial-analysis-showcase/src/scenes/parallel-worlds/parallel-worlds-display';
import {OptionsStore} from '../../../../examples/deck/spatial-analysis-showcase/src/scenes/options-state';
import {loadScene} from '../../../../examples/deck/spatial-analysis-showcase/src/scenes/registry';
import type {
  SceneInstance,
  ScenePointerEvent
} from '../../../../examples/deck/spatial-analysis-showcase/src/scenes/scene';
import {getGPURasterFireSpreadParameterValues} from '../../../analysis/src/raster-analysis/fire-spread/fire-spread-parameters';
import {makeGPURasterMetadata} from '../../../analysis/src/raster-analysis/raster-grid/gpu-raster-grid';
import {requireTestDevice} from '../../../analysis/src/testing/require-test-device';
import {
  createFireTestBuffers,
  decodeFireWords,
  runSeparateFireWorld
} from '../../../analysis/test/gpu-raster/fire-spread/fire-frontier-fixture';
import {foldParallelWorldsReference, getParallelWorldsReference} from './parallel-worlds-reference';
import {createSceneContextFixture} from './scene-context-fixture';

const CELL_COUNT = 5;

async function runIndependentWorlds(device: Device) {
  // Build separate single-world graphs from the specified physical inputs, without borrowing
  // any of the example's GPU buffers or its world preparation.
  const grid = makeGPURasterMetadata({width: CELL_COUNT, height: 1, cellSize: [1, 1]});
  const settings = {
    grid,
    stencil: 8,
    dispatchMode: 'active-set',
    maximumIterations: 6,
    frontierCapacity: 1
  } as const;
  const buffers = createFireTestBuffers(device);
  try {
    const shared = {
      headRate: buffers.upload(Float32Array.of(1, 1, 1, 1, 1)),
      headRateValidity: buffers.upload(Uint32Array.of(1, 1, 1, 1, 1)),
      barrierMask: buffers.upload(Uint32Array.of(0, 0, 1, 0, 0))
    };
    async function run(ignitionMask: Uint32Array, lengthToBreadth: number) {
      const result = await runSeparateFireWorld(
        device,
        settings,
        {
          ignitionMask: buffers.upload(ignitionMask),
          parameters: buffers.upload(getGPURasterFireSpreadParameterValues({lengthToBreadth}, grid))
        },
        shared
      );
      return {...result, arrivals: decodeFireWords(result.timeWords)};
    }
    return {
      west: await run(Uint32Array.of(1, 0, 0, 0, 0), 1),
      dual: await run(Uint32Array.of(1, 0, 0, 0, 1), 2),
      east: await run(Uint32Array.of(0, 0, 0, 0, 1), 2)
    };
  } finally {
    buffers.destroy();
  }
}

function expectResults(
  result: ParallelWorldsResult,
  independent: Awaited<ReturnType<typeof runIndependentWorlds>>
) {
  const worlds = result.worlds.map(({id}) => independent[id]);
  const expected = foldParallelWorldsReference(worlds, CELL_COUNT, result.arrivalDeadline);
  expect(Array.from(result.summary.validCount)).toEqual(expected.validCount);
  expect(Array.from(result.summary.probability)).toEqual(expected.probability);
  expect(Array.from(result.summary.validity)).toEqual([1, 1, 1, 1, 1]);
  expect(result.summary.status).toEqual({
    iterationCount: 3,
    iterationLimitReached: 0,
    complete: 1,
    approximation: 1
  });
  for (const world of result.worlds) {
    const {timeWords, directionWords, arrivals, ...status} = independent[world.id];
    expect(Array.from(world.arrivalTimeWords)).toEqual(timeWords);
    expect(Array.from(world.spreadDirectionWords)).toEqual(directionWords);
    expect(world.status).toEqual(status);
    expect(Array.from(world.validity)).toEqual(Array<number>(CELL_COUNT).fill(status.converged));
    expect(Array.from(world.valueWords)).toEqual(
      arrivals.map(arrival =>
        status.converged === 1 && arrival <= result.arrivalDeadline ? 0x3f800000 : 0
      )
    );
  }
}

it('preserves independent fire solver words across world order, overflow, and deadline replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const independent = await runIndependentWorlds(device);
  const reference = getParallelWorldsReference();
  expect(independent.west.arrivals).toEqual(reference.west.arrivals);
  expect(independent.dual.arrivals).toEqual(reference.dual.arrivals);
  expect(independent.east.arrivals.slice(0, 3)).toEqual([Infinity, Infinity, Infinity]);
  expect(independent.east.arrivals[4]).toBe(0);
  // Compare the analytic backing time in float64 within the travel kernel's f32 operation error.
  expect(Math.abs(independent.east.arrivals[3] - reference.east.arrivals[3])).toBeLessThan(0.0001);
  for (const world of ['west', 'dual', 'east'] as const) {
    const {directions, iterationCount, converged, iterationLimitReached, candidateOverflow} =
      reference[world];
    expect(independent[world]).toMatchObject({
      iterationCount,
      converged,
      iterationLimitReached,
      candidateOverflow
    });
    expect(decodeFireWords(independent[world].directionWords)).toEqual(directions);
  }

  for (const order of [
    ['west', 'dual', 'east'],
    ['east', 'dual', 'west']
  ] as const) {
    const example = await createParallelWorldsExample(device, {worldOrder: order});
    try {
      // Prefill every result of every world, including overflow outputs expected to become zero.
      for (const {output} of example.props.worlds) {
        for (const buffer of [
          output.arrivalTime,
          output.spreadDirection,
          output.values,
          output.validity,
          ...Object.values(output.status)
        ]) {
          buffer.write(new Uint32Array(buffer.byteLength / 4).fill(0xdeadbeef));
        }
      }
      const [first] = await Promise.all([
        example.run(),
        expect(example.run()).rejects.toThrow('parallel-worlds example must be live and idle')
      ]);
      expect(first.worlds.map(world => world.id)).toEqual([...order]);
      expectResults(first, independent);
      expect(Array.from(first.summary.probability)).toEqual([0.5, 0.5, 0, 0, 0.5]);
      if (order[0] === 'west') {
        const beforeTie = await example.run(0.75);
        expectResults(beforeTie, independent);
        expect(beforeTie.summary.probability[1]).toBe(0);
        const later = await example.run(15);
        expectResults(later, independent);
        expect(later.summary.probability[3]).toBe(0.5);
        const replay = await example.run(1);
        expectResults(replay, independent);
        expect(replay).toEqual(first);

        const destroyEnsemble = vi.spyOn(GPURasterFireSpreadEnsemble.prototype, 'destroy');
        const destroyDeadline = vi.spyOn(example.props.shared.arrivalDeadline, 'destroy');
        try {
          destroyEnsemble.mockImplementationOnce(() => {
            throw new AggregateError([new Error('injected ensemble release error')]);
          });
          expect(() => example.destroy()).toThrow('parallel-worlds resource cleanup failed');
          expect(destroyDeadline).toHaveBeenCalledTimes(1);
          expect(() => example.destroy()).not.toThrow();
          expect(destroyEnsemble).toHaveBeenCalledTimes(2);
          expect(destroyDeadline).toHaveBeenCalledTimes(1);
        } finally {
          destroyEnsemble.mockRestore();
          destroyDeadline.mockRestore();
        }
      }
    } finally {
      example.destroy();
    }
  }
}, 120_000);

it('updates installed layers and a retained hover without recompiling', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = await loadScene('parallel-worlds');
  if (!scene) throw new Error('Parallel Worlds is missing from the scene selector');
  const controller = new AbortController();
  const options: ParallelWorldsOptions = {arrivalDeadline: 1};
  const store = new OptionsStore(scene.options);
  const readouts = new Map<string, string | number | null>();
  type Instance = SceneInstance<ParallelWorldsOptions>;
  let instance: Instance | undefined;
  let installedCells: ParallelWorldsDisplay['cells'] = [];
  let hover: ScenePointerEvent | undefined;
  let tooltip: ReturnType<NonNullable<Instance['getTooltip']>> | undefined;
  function installLayers() {
    installedCells = (instance?.getLayers()[0].props.data ?? []) as ParallelWorldsDisplay['cells'];
  }
  const context = createSceneContextFixture<ParallelWorldsOptions>({
    device,
    options,
    signal: controller.signal,
    forceSynthetic: true,
    getViewState: () => scene.initialView,
    setReadout: (id, value) => {
      readouts.set(id, value);
    },
    setStatus: vi.fn(),
    requestLayers: vi.fn(installLayers),
    refreshTooltip: vi.fn(() => {
      if (hover) tooltip = instance?.getTooltip?.(hover);
    })
  });
  const unsubscribe = store.subscribe((_option, value) => {
    if (typeof value !== 'number') throw new Error('Expected a numeric deadline');
    options.arrivalDeadline = value;
    instance?.setOption?.('arrivalDeadline', value, options);
  });
  const compileAsync = vi.spyOn(GPUCommandGraph.prototype, 'compileAsync');
  const compile = vi.spyOn(GPUCommandGraph.prototype, 'compile');
  try {
    instance = await scene.create(context);
    // The host installs layers on mount, then only when it receives requestLayers().
    installLayers();
    const asyncCompileCount = compileAsync.mock.calls.length;
    const syncCompileCount = compile.mock.calls.length;
    expect(asyncCompileCount).toBeGreaterThan(0);
    expect(readouts.get('eligibleWorlds')).toBe(2);
    expect(readouts.get('omittedWorlds')).toBe('Two ignitions (frontier overflow)');
    expect(installedCells).toEqual(
      expect.arrayContaining([
        expect.objectContaining({heading: 'Two ignitions · omitted', column: 5, label: '0'}),
        expect.objectContaining({heading: 'East ignition', column: 4, label: '13.93'}),
        expect.objectContaining({heading: 'Arrival by 1 s', column: 4, label: '0%'})
      ])
    );
    const picked = installedCells.find(
      cell => cell.heading === 'Arrival by 1 s' && cell.column === 4
    );
    if (!picked) throw new Error('Missing deadline cell to hover');
    hover = {
      info: {object: picked} as ScenePointerEvent['info'],
      coordinate: picked.position,
      pixel: [0, 0],
      shiftKey: false,
      altKey: false,
      ctrlKey: false,
      metaKey: false
    };
    context.refreshTooltip();
    expect(tooltip).toMatchObject({
      title: 'Arrival by 1 s',
      rows: [{label: 'Cell 4', value: '0% across 2 eligible worlds'}]
    });

    store.set('arrivalDeadline', 0.75);
    expect(installedCells).toEqual([]);
    expect(tooltip).toBeNull();
    store.set('arrivalDeadline', 15);
    await vi.waitFor(
      () => {
        expect(installedCells).toEqual(
          expect.arrayContaining([
            expect.objectContaining({heading: 'Arrival by 15 s', column: 4, label: '50%'}),
            expect.objectContaining({heading: 'East ignition', column: 4, label: '13.93'})
          ])
        );
        expect(tooltip).toMatchObject({
          title: 'Arrival by 15 s',
          rows: [{label: 'Cell 4', value: '50% across 2 eligible worlds'}]
        });
      },
      {timeout: 15_000}
    );

    vi.mocked(context.setStatus).mockClear();
    store.set('arrivalDeadline', NaN);
    expect(context.setStatus).toHaveBeenCalledExactlyOnceWith(
      expect.stringContaining('parallel-worlds arrivalDeadline must be a finite number in [0, 20]')
    );
    expect(installedCells).toContainEqual(
      expect.objectContaining({heading: 'Arrival by 15 s', column: 4, label: '50%'})
    );

    store.deserialize('arrivalDeadline:0.999');
    await vi.waitFor(
      () => {
        expect(installedCells).toContainEqual(
          expect.objectContaining({heading: 'Arrival by 0.999 s', column: 2, label: '0%'})
        );
      },
      {timeout: 15_000}
    );
    expect(compileAsync).toHaveBeenCalledTimes(asyncCompileCount);
    expect(compile).toHaveBeenCalledTimes(syncCompileCount);
  } finally {
    unsubscribe();
    controller.abort();
    compileAsync.mockRestore();
    compile.mockRestore();
    instance?.destroy();
  }
}, 60_000);
