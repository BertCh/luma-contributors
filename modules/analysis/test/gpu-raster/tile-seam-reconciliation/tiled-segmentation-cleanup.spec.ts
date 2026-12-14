// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph, type GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  GPUSegmentationTopologyCleanup,
  type GPUSegmentationTopologyCleanupOutput,
  type GPUSegmentationTopologyCleanupStatus
} from '../../../src/raster-analysis/segmentation-topology-cleanup/gpu-segmentation-topology-cleanup';
import {GPUTiledSegmentationTopologyCleanup} from '../../../src/raster-analysis/tile-seam-reconciliation/gpu-tiled-segmentation-topology-cleanup';
import {createOutputBuffer, readUint32, submitGraph} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  computeTopologyCleanupOracle,
  MISSING,
  type CleanupOracleInput
} from '../segmentation-topology-cleanup/segmentation-topology-cleanup-oracle';
import {getSeamGrid} from './tile-seam-oracle';
import {
  computeTiledSegmentationOracle,
  makeBlockedBridgeScene,
  makeFourTileScene,
  makeMissingObservationScene,
  makeMixedClassScene
} from './tiled-segmentation-cleanup-oracle';

type StatusWords = Record<keyof GPUSegmentationTopologyCleanupStatus, number>;

const STATUS_SENTINELS: StatusWords = {
  iterationCount: 91,
  converged: 92,
  iterationLimitReached: 93,
  complete: 94
};

function createFixture(device: Device) {
  const graph = new GPUCommandGraph(device);
  const buffers = new Map<GraphDataView, Buffer>();
  const view = <Format extends 'float32' | 'uint32'>(
    name: string,
    format: Format,
    length: number,
    values?: readonly number[]
  ) => {
    const buffer = createOutputBuffer(device, length);
    const result = importGraphBuffer(graph, name, buffer, format, length);
    buffers.set(result, buffer);
    if (values)
      buffer.write(format === 'float32' ? Float32Array.from(values) : Uint32Array.from(values));
    return result;
  };
  const words = (name: string, length: number, values?: readonly number[]) =>
    view(name, 'uint32', length, values);
  const output = (name: string, length: number): GPUSegmentationTopologyCleanupOutput => ({
    classes: words(`${name}-classes`, length),
    instanceIds: words(`${name}-instances`, length),
    validity: words(`${name}-validity`, length),
    status: {
      iterationCount: words(`${name}-rounds`, 1),
      converged: words(`${name}-converged`, 1),
      iterationLimitReached: words(`${name}-limit`, 1),
      complete: words(`${name}-complete`, 1)
    }
  });
  const read = (source: GraphDataView<'uint32'>) => readUint32(buffers.get(source)!, source.length);
  const write = (destination: GraphDataView<'uint32'>, values: readonly number[]) =>
    buffers.get(destination)!.write(Uint32Array.from(values));
  const writeStatus = (destination: GPUSegmentationTopologyCleanupStatus, values: StatusWords) => {
    write(destination.iterationCount, [values.iterationCount]);
    write(destination.converged, [values.converged]);
    write(destination.iterationLimitReached, [values.iterationLimitReached]);
    write(destination.complete, [values.complete]);
  };
  const readOutput = async (source: GPUSegmentationTopologyCleanupOutput) => {
    const [classes, instanceIds, validity, rounds, converged, limit, complete] = await Promise.all([
      read(source.classes),
      read(source.instanceIds),
      read(source.validity),
      read(source.status.iterationCount),
      read(source.status.converged),
      read(source.status.iterationLimitReached),
      read(source.status.complete)
    ]);
    return {
      classes,
      instanceIds,
      validity,
      status: {
        iterationCount: rounds[0],
        converged: converged[0],
        iterationLimitReached: limit[0],
        complete: complete[0]
      }
    };
  };
  const addCleanup = (id: string, input: CleanupOracleInput, maximumIterations = 16) => {
    const {width, height, instanceCount} = input;
    const cellCount = width * height;
    const grid = getSeamGrid(width, height);
    const probability = {
      id: `${id}-probability`,
      format: 'float32' as const,
      storage: {
        kind: 'buffer' as const,
        values: view(`${id}-probability`, 'float32', cellCount, input.probabilities)
      }
    };
    const classes = words(`${id}-input-classes`, cellCount, input.classes);
    const instanceIds = words(`${id}-input-instances`, cellCount, input.instances);
    const parameters = view(`${id}-settings`, 'float32', 2, [
      input.probabilityThreshold ?? 0.5,
      input.persistenceThreshold ?? 0
    ]);
    const destination = output(`${id}-output`, cellCount);
    graph.add(
      new GPUSegmentationTopologyCleanup({
        id,
        grid,
        probability,
        classes,
        instanceIds,
        instanceCount,
        parameters,
        forbiddenAdjacencies: input.rules,
        maximumIterations,
        output: destination
      })
    );
    return {grid, probability, parameters, instanceIds, output: destination};
  };
  return {
    graph,
    view,
    words,
    write,
    writeStatus,
    output,
    readOutput,
    addCleanup,
    destroy: () => {
      for (const buffer of buffers.values()) buffer.destroy();
    }
  };
}

it.each([
  'neighbor-mask',
  'watershed-equivalence'
] as const)('reconciles four live cleanup outputs with %s and agrees with the untiled cleanup on replay', async kind => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createFixture(device);
  const {graph, words, write, output, readOutput, addCleanup} = fixture;
  let compiled: ReturnType<typeof graph.compile> | undefined;
  try {
    const initial = makeFourTileScene(kind);
    const monolithic = addCleanup('monolithic', initial.monolithic);
    const tiles = initial.local.map(({pixelBounds, evidence, input}, tileIndex) => ({
      pixelBounds,
      cleanup: addCleanup(`local-${tileIndex}`, input).output,
      seamEvidence: {kind, values: words(`seam-evidence-${tileIndex}`, 9, evidence)}
    }));
    const destination = output('mosaic-result', 36);
    graph.add(
      new GPUTiledSegmentationTopologyCleanup({
        grid: monolithic.grid,
        probability: monolithic.probability,
        parameters: monolithic.parameters,
        tiles,
        output: destination,
        maximumIterations: 16
      })
    );
    compiled = graph.compile();
    for (const open of [false, true, false]) {
      const scene = makeFourTileScene(kind, open);
      write(monolithic.instanceIds, scene.monolithic.instances);
      for (const [tileIndex, tile] of tiles.entries()) {
        write(tile.seamEvidence.values, scene.local[tileIndex].evidence);
      }
      submitGraph(device, compiled, undefined);
      const localResults = await Promise.all(tiles.map(tile => readOutput(tile.cleanup)));
      for (const [tileIndex, local] of localResults.entries()) {
        const expected = computeTopologyCleanupOracle(scene.local[tileIndex].input);
        expect(local.instanceIds).toEqual(expected.instanceIds);
        expect(local.classes).toEqual(expected.classes);
        expect(local.validity).toEqual(expected.validity);
        expect(local.status.complete).toBe(1);
      }
      const oracle = computeTiledSegmentationOracle(
        scene.monolithic,
        scene.local.map(({input, ...tile}) => ({
          ...tile,
          ...computeTopologyCleanupOracle(input)
        })),
        kind
      );
      const [actual, untiled] = await Promise.all([
        readOutput(destination),
        readOutput(monolithic.output)
      ]);
      expect(actual.instanceIds).toEqual(scene.expectedInstances);
      expect(actual.instanceIds.slice(2, 4)).toEqual(open ? [3, 3] : [3, 4]);
      expect(scene.hole.map(cell => actual.instanceIds[cell])).toEqual([8, 8, 8, 8]);
      expect(actual.instanceIds).toEqual(oracle.instanceIds);
      expect(actual.classes).toEqual(oracle.classes);
      expect(actual.validity).toEqual(oracle.validity);
      expect(actual.instanceIds).toEqual(untiled.instanceIds);
      expect(actual.classes).toEqual(untiled.classes);
      expect(actual.validity).toEqual(untiled.validity);
      expect(actual.status).toMatchObject({converged: 1, complete: 1, iterationLimitReached: 0});
      expect(untiled.status.complete).toBe(1);
      expect(actual.status.iterationCount).toBeGreaterThanOrEqual(1);
      expect(actual.status.iterationCount).toBeLessThanOrEqual(16);
    }
  } finally {
    try {
      compiled?.destroy();
    } finally {
      fixture.destroy();
    }
  }
});

it('prunes disconnected pieces of the reconciled ID after enforcing a global adjacency rule', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createFixture(device);
  const {graph, words, output, readOutput, addCleanup} = fixture;
  let compiled: ReturnType<typeof graph.compile> | undefined;
  try {
    const scene = makeBlockedBridgeScene();
    const monolithic = addCleanup('blocked-bridge-monolithic', scene.monolithic);
    const tiles = scene.local.map(({pixelBounds, evidence, input}, tileIndex) => ({
      pixelBounds,
      cleanup: addCleanup(`blocked-bridge-local-${tileIndex}`, input).output,
      seamEvidence: {
        kind: 'neighbor-mask' as const,
        values: words(`blocked-bridge-evidence-${tileIndex}`, evidence.length, evidence)
      }
    }));
    const destination = output('blocked-bridge-result', 10);
    graph.add(
      new GPUTiledSegmentationTopologyCleanup({
        grid: monolithic.grid,
        probability: monolithic.probability,
        parameters: monolithic.parameters,
        tiles,
        forbiddenAdjacencies: scene.monolithic.rules,
        output: destination,
        maximumIterations: 16
      })
    );
    compiled = graph.compile();
    submitGraph(device, compiled, undefined);
    const oracle = computeTopologyCleanupOracle(scene.monolithic);
    const [actual, untiled, rightTile] = await Promise.all([
      readOutput(destination),
      readOutput(monolithic.output),
      readOutput(tiles[2].cleanup)
    ]);
    expect(rightTile.instanceIds).toEqual([1, 1]);
    expect(actual.instanceIds).toEqual(scene.expectedInstances);
    expect(actual.instanceIds).toEqual(oracle.instanceIds);
    expect(actual.instanceIds).toEqual(untiled.instanceIds);
    expect(actual.classes).toEqual(untiled.classes);
    expect(actual.validity).toEqual(untiled.validity);
    expect(actual.status).toMatchObject({converged: 1, complete: 1, iterationLimitReached: 0});
  } finally {
    try {
      compiled?.destroy();
    } finally {
      fixture.destroy();
    }
  }
});

it('copies single-tile labels and all status words on valid, invalid and exhausted frames', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createFixture(device);
  const {graph, view, output, readOutput, writeStatus, addCleanup} = fixture;
  let compiled: ReturnType<typeof graph.compile> | undefined;
  try {
    const input: CleanupOracleInput = {
      width: 3,
      height: 2,
      probabilities: [0.875, 0, NaN, 0, 0, 0.625],
      classes: [7, 0, 0, 0, 0, 8],
      instances: [4, 0, 0, 0, 0, 2],
      instanceCount: 6
    };
    const monolithic = addCleanup('single-valid', input);
    const failed = addCleanup('single-failed', {...input, persistenceThreshold: NaN});
    const exhausted = addCleanup(
      'single-exhausted',
      {
        width: 3,
        height: 1,
        probabilities: [0.875, 0, 0.875],
        classes: [1, 0, 1],
        instances: [1, 0, 1],
        instanceCount: 1
      },
      1
    );
    const copySettings = view('unused-single-settings', 'float32', 2, [NaN, NaN]);
    const destinations = [monolithic, failed, exhausted].map((local, index) => {
      const {width, height} = local.grid;
      const destination = output(`single-copy-${index}`, width * height);
      writeStatus(destination.status, STATUS_SENTINELS);
      graph.add(
        new GPUTiledSegmentationTopologyCleanup({
          id: `single-tiled-${index}`,
          grid: local.grid,
          probability: local.probability,
          parameters: copySettings,
          tiles: [{pixelBounds: [0, 0, width, height], cleanup: local.output}],
          output: destination
        })
      );
      return destination;
    });
    compiled = graph.compile();
    submitGraph(device, compiled, undefined);
    const [original, originalFailed, originalExhausted, single, singleFailed, singleExhausted] =
      await Promise.all(
        [monolithic.output, failed.output, exhausted.output, ...destinations].map(readOutput)
      );
    expect(original.instanceIds).toEqual([4, 0, MISSING, 0, 0, 2]);
    expect(original.status.complete).toBe(1);
    expect(originalFailed.instanceIds).toEqual(Array<number>(6).fill(MISSING));
    expect(originalFailed.status).toEqual({
      iterationCount: 0,
      converged: 0,
      iterationLimitReached: 0,
      complete: 0
    });
    expect(originalExhausted.instanceIds).toEqual([1, 0, 0]);
    expect(originalExhausted.status).toEqual({
      iterationCount: 1,
      converged: 0,
      iterationLimitReached: 1,
      complete: 0
    });
    expect(single).toEqual(original);
    expect(singleFailed).toEqual(originalFailed);
    expect(singleExhausted).toEqual(originalExhausted);
  } finally {
    try {
      compiled?.destroy();
    } finally {
      fixture.destroy();
    }
  }
});

it('preserves zero-cut background and gaps while republishing every aggregated status word', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createFixture(device);
  const {graph, view, words, write, writeStatus, output, readOutput} = fixture;
  let compiled: ReturnType<typeof graph.compile> | undefined;
  const nativeDevice = device.handle as GPUDevice;
  nativeDevice.pushErrorScope('validation');
  try {
    const tiles = [
      {pixelBounds: [0, 0, 2, 1] as const, classes: [4, 0], instances: [1, 0]},
      {pixelBounds: [3, 0, 4, 1] as const, classes: [9], instances: [1]}
    ].map(({pixelBounds, classes, instances}, tileIndex) => {
      const length = classes.length;
      const cleanup = output(`zero-cut-local-${tileIndex}`, length);
      write(cleanup.classes, classes);
      write(cleanup.instanceIds, instances);
      write(cleanup.validity, Array<number>(length).fill(1));
      writeStatus(cleanup.status, {
        iterationCount: 2,
        converged: 1,
        iterationLimitReached: 0,
        complete: 1
      });
      return {
        pixelBounds,
        cleanup,
        seamEvidence: {
          kind: 'neighbor-mask' as const,
          values: words(`zero-cut-evidence-${tileIndex}`, length, [0, 0].slice(0, length))
        }
      };
    });
    const destination = output('zero-cut-result', 4);
    graph.add(
      new GPUTiledSegmentationTopologyCleanup({
        grid: getSeamGrid(4, 1),
        tiles,
        output: destination,
        maximumIterations: 16,
        probability: {
          id: 'zero-cut',
          format: 'float32',
          storage: {
            kind: 'buffer',
            values: view('zero-cut-probabilities', 'float32', 4, [0, 0.875, 0.5, 0.875])
          }
        },
        parameters: view('zero-cut-settings', 'float32', 2, [0, 0])
      })
    );
    compiled = graph.compile();
    // Source tile budgets can exceed the adapter's 16 rounds. These counts dominate every
    // recomputed stage and make the exact aggregate independently predictable.
    for (const status of [
      {iterationCount: 23, converged: 1, iterationLimitReached: 0, complete: 1},
      {iterationCount: 31, converged: 0, iterationLimitReached: 1, complete: 0},
      {iterationCount: 19, converged: 1, iterationLimitReached: 0, complete: 0},
      {iterationCount: 29, converged: 1, iterationLimitReached: 0, complete: 1}
    ]) {
      writeStatus(tiles[0].cleanup.status, status);
      writeStatus(destination.status, STATUS_SENTINELS);
      submitGraph(device, compiled, undefined);
      const actual = await readOutput(destination);
      expect(actual.instanceIds).toEqual([1, 0, MISSING, 4]);
      expect(actual.classes).toEqual([4, 0, MISSING, 9]);
      expect(actual.validity).toEqual([1, 1, 0, 1]);
      expect(actual.status).toEqual(status);
    }
  } finally {
    try {
      const error = await nativeDevice.popErrorScope();
      expect(error?.message, 'two-tile WebGPU validation').toBeUndefined();
    } finally {
      try {
        compiled?.destroy();
      } finally {
        fixture.destroy();
      }
    }
  }
});

it.each([
  2, 3
] as const)('replays global validity before forming border pairs and recalculates width-%i tile components', async leftWidth => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createFixture(device);
  const {graph, view, words, write, output, readOutput, addCleanup} = fixture;
  let compiled: ReturnType<typeof graph.compile> | undefined;
  try {
    const {input, local, expectedInstances} = makeMissingObservationScene(leftWidth);
    const tiles = local.map(({pixelBounds, input: tileInput, evidence}, tileIndex) => ({
      pixelBounds,
      cleanup: addCleanup(`mask-local-${tileIndex}`, tileInput).output,
      seamEvidence: {
        kind: 'neighbor-mask' as const,
        values: words(`mask-evidence-${tileIndex}`, evidence.length, evidence)
      }
    }));
    const validity = words('global-input-validity', input.width);
    const destination = output('global-mask-result', input.width);
    graph.add(
      new GPUTiledSegmentationTopologyCleanup({
        grid: getSeamGrid(input.width, input.height),
        tiles,
        output: destination,
        maximumIterations: 8,
        parameters: view('global-mask-settings', 'float32', 2, [0.5, 0]),
        probability: {
          id: 'global-mask-probability',
          format: 'float32',
          validity,
          storage: {
            kind: 'buffer',
            values: view('global-mask-probability', 'float32', input.width, input.probabilities)
          }
        }
      })
    );
    compiled = graph.compile();
    const allValid = Array<number>(input.width).fill(1);
    for (const mask of [allValid, input.validity!, allValid]) {
      write(validity, mask);
      submitGraph(device, compiled, undefined);
      const actual = await readOutput(destination);
      const expected = mask === allValid ? allValid : expectedInstances;
      expect(actual.instanceIds).toEqual(expected);
      expect(actual.classes).toEqual(
        expected.map(instance => (instance === MISSING ? MISSING : 4))
      );
      expect(actual.validity).toEqual(mask);
      expect(actual.status).toMatchObject({converged: 1, iterationLimitReached: 0, complete: 1});
    }
  } finally {
    try {
      compiled?.destroy();
    } finally {
      fixture.destroy();
    }
  }
});

it('keeps a complete mixed-class cleanup instance intact beside a background core', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createFixture(device);
  const {graph, view, words, output, readOutput, addCleanup} = fixture;
  let compiled: ReturnType<typeof graph.compile> | undefined;
  try {
    const {input, local} = makeMixedClassScene();
    const tiles = local.map(({pixelBounds, input: tileInput, evidence}, tileIndex) => ({
      pixelBounds,
      cleanup: addCleanup(`mixed-local-${tileIndex}`, tileInput).output,
      seamEvidence: {
        kind: 'neighbor-mask' as const,
        values: words(`mixed-evidence-${tileIndex}`, evidence.length, evidence)
      }
    }));
    const destination = output('mixed-class-result', 4);
    graph.add(
      new GPUTiledSegmentationTopologyCleanup({
        grid: getSeamGrid(4, 1),
        tiles,
        output: destination,
        maximumIterations: 8,
        probability: {
          id: 'mixed-class-probability',
          format: 'float32',
          storage: {
            kind: 'buffer',
            values: view('mixed-class-probability', 'float32', 4, input.probabilities)
          }
        },
        parameters: view('mixed-class-settings', 'float32', 2, [0.5, 0])
      })
    );
    compiled = graph.compile();
    submitGraph(device, compiled, undefined);
    const [tile, actual] = await Promise.all([
      readOutput(tiles[0].cleanup),
      readOutput(destination)
    ]);
    expect(tile.status.complete).toBe(1);
    expect(tile.classes).toEqual([4, 9, 4]);
    expect(tile.instanceIds).toEqual([1, 1, 1]);
    expect(actual.instanceIds).toEqual([1, 1, 1, 0]);
    expect(actual.classes).toEqual([4, 9, 4, 0]);
    expect(actual.validity).toEqual([1, 1, 1, 1]);
    expect(actual.status).toMatchObject({converged: 1, iterationLimitReached: 0, complete: 1});
  } finally {
    try {
      compiled?.destroy();
    } finally {
      fixture.destroy();
    }
  }
});
