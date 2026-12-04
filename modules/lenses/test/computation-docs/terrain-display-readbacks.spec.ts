// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUTerrainBreach, GPUTerrainStreamNetwork} from '@luma-contributors/analysis/gpu-terrain';
import {readFloat32, readUint32, requireTestDevice} from '@luma-contributors/analysis/testing';
import {expect, test} from 'vitest';
import {createGpuDevice} from '../../../../website/src/gpu/device';
import {
  defineOperationRun,
  type LinesRunLayer,
  type RunBuilder,
  type RunInstance,
  type RunSceneContext,
  type SegmentsRunLayer
} from '../../../../website/src/gpu/runs/define-run';
import {
  assembleTerrainInputs,
  getTerrainContextLayer
} from '../../../../website/src/gpu/runs/entries/terrain-hydrology-flow/shared/terrain';
import {terrainBreachSpec} from '../../../../website/src/gpu/runs/entries/terrain-hydrology-flow/terrain-breach';
import {terrainStreamNetworkSpec} from '../../../../website/src/gpu/runs/entries/terrain-hydrology-flow/terrain-stream-network';
import type {Point} from '../../../../website/src/gpu/runs/interaction';
import {createPointIndex} from '../../../../website/src/gpu/runs/pick';
import {
  BREACH_INPUTS,
  BREACH_MAXIMUM_STEPS,
  BREACH_REPLAYS,
  referenceBreachChannels,
  referenceStreamDisplay,
  STREAM_CELL_COUNT,
  STREAM_DIRECTIONS,
  STREAM_REPLAYS,
  STREAM_VERTEX_CAPACITY
} from './terrain-display-readbacks-reference';
import {wrapRunBuffer} from './website-run-helpers-reference';

async function createCanvasFixture(width: number, height: number) {
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const device = await createGpuDevice(canvas);
  requireTestDevice(device);
  const context: RunSceneContext = {
    canvas,
    device,
    width,
    height,
    seed: 1,
    theme: 'dark',
    reducedMotion: true,
    parameters: {}
  };
  return {context, destroy: () => device.destroy()};
}

function createPaddedWords(builder: RunBuilder, id: string, length: number, prefixLength: number) {
  const parent = builder.allocate(id, 'uint32', prefixLength + length + 1);
  return wrapRunBuffer(id, {
    buffer: parent.buffer,
    view: builder.graph.createDataView(parent.view.buffer, {
      format: 'uint32',
      length,
      byteOffset: prefixLength * Uint32Array.BYTES_PER_ELEMENT
    })
  });
}

function submitReplay(scene: RunInstance, replay: number, pendingLayers: readonly string[]) {
  const previousRun = scene.debug.getRunCount();
  scene.setParameters?.({replay});
  scene.render(performance.now());
  expect(scene.debug.getRunCount()).toBe(previousRun + 1);
  // The new submission has reached render. Its asynchronous afterRun cannot have committed yet.
  expect(scene.debug.getLayerKinds()).toEqual(pendingLayers);
}

async function settleReplay(scene: RunInstance) {
  await expect(scene.debug.settle(5000)).resolves.toEqual({status: 'settled'});
  scene.render(performance.now());
}

test('breach draw and hover use the current padded GPU paths across replay', async () => {
  const fixture = await createCanvasFixture(360, 40);
  let scene: RunInstance | undefined;
  let drawnChannels: LinesRunLayer | undefined;
  let pickedOutlet: Point | undefined;
  try {
    const run = defineOperationRun({
      ...terrainBreachSpec,
      parameters: [
        {id: 'replay', label: 'Replay', min: 0, max: 3, step: 1, default: 0},
        {
          id: 'maximumSteps',
          label: 'Steps',
          min: 1,
          max: 4,
          step: 1,
          default: BREACH_MAXIMUM_STEPS
        },
        {id: 'maximumCutDepth', label: 'Cut', min: 0, max: 4, step: 1, default: 4}
      ],
      createInputs() {
        const pitPositions = Float32Array.of(2.5, 0.5, 6.5, 0.5);
        return {
          ...BREACH_INPUTS,
          pitPositions,
          pitIndex: createPointIndex(pitPositions),
          focus: {pit: -1}
        };
      },
      build(builder, {grid, cellCount, pitCells, pitPositions}) {
        const source = builder.allocate('input-elevation', 'float32', cellCount);
        const elevation = builder.allocate('breached-elevation', 'float32', cellCount);
        const cutDepth = builder.allocate('cut-depth', 'float32', cellCount);
        const pathCells = createPaddedWords(
          builder,
          'path-cells',
          pitCells.length * (BREACH_MAXIMUM_STEPS + 1),
          2
        );
        const pathLengths = createPaddedWords(builder, 'path-lengths', pitCells.length, 1);
        const pitStatus = builder.allocate('pit-status', 'uint32', pitCells.length);
        builder.graph.add(
          new GPUTerrainBreach({
            grid,
            elevation: source.view,
            pitCells: builder.upload('pit-cells', 'uint32', pitCells).view,
            maximumSteps: BREACH_MAXIMUM_STEPS,
            maximumCutDepth: 4,
            elevationDecrement: 0.25,
            output: {
              elevation: elevation.view,
              cutDepth: cutDepth.view,
              modificationMask: builder.allocate('modification-mask', 'uint32', cellCount).view,
              pathCells: pathCells.view,
              pathLengths: pathLengths.view,
              pitStatus: pitStatus.view,
              unresolvedCount: builder.allocate('unresolved-count', 'uint32', 1).view
            }
          })
        );
        return {
          outputs: {
            elevation,
            cutDepth,
            pits: builder.upload('pits', 'float32x2', pitPositions),
            pathCells,
            pathLengths,
            pitStatus
          },
          update: ({replay}) => source.write(Float32Array.from(BREACH_REPLAYS[replay].elevation))
        };
      },
      draw(state) {
        const layers = terrainBreachSpec.draw(state);
        drawnChannels = layers.find((layer): layer is LinesRunLayer => layer.layer === 'lines');
        return layers;
      },
      interaction: {
        ...terrainBreachSpec.interaction,
        resolve(pointer, state) {
          const result = terrainBreachSpec.interaction.resolve(pointer, state);
          pickedOutlet = result.glyphs?.find(glyph => glyph.shape === 'dot')?.at;
          return result;
        }
      }
    });
    scene = (await run(fixture.context)) as RunInstance;
    expect(scene.debug.getReadout()).toBe('pit 1 · breached · cut 3.250 over 2 cells');
    expect(pickedOutlet).toEqual([0.5, 0.5]);
    scene.setPointer?.([260, 20]);
    expect(scene.debug.getReadout()).toBe('pit 2 · breached · cut 0.000 over 1 cells');
    expect(pickedOutlet).toEqual([7.5, 0.5]);

    for (const [index, replay] of BREACH_REPLAYS.entries()) {
      if (index > 0) {
        submitReplay(scene, index, ['raster', 'raster', 'dots']);
        expect(drawnChannels).toBeUndefined();
        expect(pickedOutlet).toBeUndefined();
        await settleReplay(scene);
      }
      expect(scene.debug.getLayerKinds()).toEqual(['raster', 'raster', 'lines', 'dots']);
      const expected = referenceBreachChannels(replay.paths);
      expect(drawnChannels?.count, replay.name).toBe(expected.channelCount);
      expect(await readFloat32(drawnChannels!.segments.buffer), replay.name).toEqual(
        Array.from(expected.segments)
      );
      if (replay.name === 'redirected') {
        expect(scene.debug.getReadout()).toBe('pit 2 · breached · cut 0.000 over 1 cells');
        expect(pickedOutlet).toEqual([5.5, 0.5]);
      }
    }
  } finally {
    scene?.destroy();
    fixture.destroy();
  }
}, 30000);

test('stream draw waits for matching boundaries and hover identifies each GPU reach', async () => {
  const fixture = await createCanvasFixture(200, 80);
  let scene: RunInstance | undefined;
  let drawnSegments: SegmentsRunLayer | undefined;
  let countPadding: number | undefined;
  let rereadInitialCount: (() => Promise<Uint8Array>) | undefined;
  try {
    const run = defineOperationRun({
      ...terrainStreamNetworkSpec,
      parameters: [{id: 'replay', label: 'Replay', min: 0, max: 2, step: 1, default: 0}],
      createInputs() {
        const terrain = assembleTerrainInputs(5, 2, 0.5, new Float32Array(STREAM_CELL_COUNT));
        return {...terrain, detail: terrain};
      },
      build(builder, terrain) {
        const streams = builder.allocate('stream-mask', 'uint32', STREAM_CELL_COUNT);
        const vertexOffsets = createPaddedWords(
          builder,
          'vertex-offsets',
          STREAM_CELL_COUNT + 1,
          1
        );
        const reachCount = createPaddedWords(builder, 'reach-count', 1, 3);
        const lengths = builder.allocate('lengths', 'float32', STREAM_CELL_COUNT);
        const positions = builder.allocate('positions', 'float32x2', STREAM_VERTEX_CAPACITY);
        const elevation = builder.upload('terrain', 'float32', terrain.elevation);
        builder.graph.add(
          new GPUTerrainStreamNetwork({
            grid: terrain.grid,
            flowDirections: builder.upload('directions', 'uint32', STREAM_DIRECTIONS).view,
            streams: streams.view,
            output: {
              sourceCells: builder.allocate('source-cells', 'uint32', STREAM_CELL_COUNT).view,
              targetCells: builder.allocate('target-cells', 'uint32', STREAM_CELL_COUNT).view,
              vertexOffsets: vertexOffsets.view,
              positions: positions.view,
              lengths: lengths.view,
              reachCount: reachCount.view,
              vertexCount: builder.allocate('vertex-count', 'uint32', 1).view,
              status: {overflow: builder.allocate('overflow', 'uint32', 1).view},
              unresolvedCount: builder.allocate('unresolved-count', 'uint32', 1).view
            }
          })
        );
        return {
          outputs: {
            terrainContext: getTerrainContextLayer(terrain, elevation),
            vertexOffsets,
            reachCount,
            positions,
            lengths
          },
          update({replay}) {
            streams.write(Uint32Array.from(STREAM_REPLAYS[replay].mask));
            positions.write(new Float32Array(STREAM_VERTEX_CAPACITY * 2).fill(NaN));
          }
        };
      },
      afterRun(state) {
        if (state.values.replay === 0) {
          rereadInitialCount = () => state.read(state.outputs.reachCount, 0, 8);
        }
        return terrainStreamNetworkSpec.afterRun(state);
      },
      draw(state) {
        const layers = terrainStreamNetworkSpec.draw(state);
        drawnSegments = layers.find(
          (layer): layer is SegmentsRunLayer => layer.layer === 'segments'
        );
        return layers;
      },
      interaction: {
        ...terrainStreamNetworkSpec.interaction,
        resolve(pointer, state) {
          // Subscribe to padding before the real count. Both ranges of this buffer must coexist.
          countPadding = state.peek(state.outputs.reachCount, {byteOffset: 0, byteLength: 4})?.[0];
          return terrainStreamNetworkSpec.interaction.resolve(pointer, state);
        }
      }
    });
    scene = (await run(fixture.context)) as RunInstance;
    expect(countPadding).toBe(0);
    // Inside 0→2, 2→4 and 7→2 in world space. The first two have the same vertex count.
    const pointers = [
      [60, 20],
      [140, 20],
      [100, 40]
    ] as const;
    for (const [index, pointer] of pointers.entries()) {
      scene.setPointer?.([...pointer]);
      expect(scene.debug.getReadout()).toMatch(new RegExp(`^reach ${index + 1}/3 ·`));
    }

    for (const [index, replay] of STREAM_REPLAYS.entries()) {
      if (replay.name === 'shortened') {
        const staleRead = expect(rereadInitialCount!()).rejects.toThrow('execution was superseded');
        await Promise.resolve();
        // Both vertices of the old edge (1,2) are still live on either side of the new boundary.
        submitReplay(scene, index, ['raster']);
        expect(drawnSegments).toBeUndefined();
        expect(scene.debug.getReadout()).toBeNull();
        await staleRead;
        await settleReplay(scene);
      } else if (replay.name === 'empty') {
        submitReplay(scene, index, ['raster']);
        await settleReplay(scene);
        expect(scene.debug.getReadout()).toBe('0 reaches');
      }
      expect(scene.debug.getLayerKinds()).toEqual(['raster', 'segments']);
      const expected = referenceStreamDisplay(replay.reachVertexCounts);
      expect(await readUint32(drawnSegments!.edges.buffer), replay.name).toEqual(
        Array.from(expected.edges)
      );
      expect(await readUint32(drawnSegments!.values!.buffer), replay.name).toEqual(
        Array.from(expected.reachOfVertex)
      );
    }
  } finally {
    scene?.destroy();
    fixture.destroy();
  }
}, 30000);
