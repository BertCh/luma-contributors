// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) Robert Christie
// SPDX-FileCopyrightText: Copyright (c) Rigi contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph, type CompiledGPUCommandGraph} from '@luma.gl/graph/gpu-core';
import type {
  GPURasterBufferBand,
  GPURasterMetadata,
  GPURasterPixelBounds
} from '@luma.gl/graph/gpu-raster';
import {expect, it} from 'vitest';
import {
  importGraphBuffer,
  readPackedBuffer
} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {GPUIncrementalTerrainCastShadow} from '../../../src/gpu-terrain/incremental-terrain-cast-shadow/index';
import {
  getGPUTerrainCastShadowParameterValues,
  GPUTerrainCastShadow
} from '../../../src/gpu-terrain/terrain-illumination/gpu-terrain-cast-shadow';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {
  createInputBuffer,
  createOutputBuffer,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {
  recomputeShadowReference,
  type ReferenceShadowScene
} from './incremental-terrain-cast-shadow-reference';

const WIDTH = 25;
const HEIGHT = 17;
const CELL_COUNT = WIDTH * HEIGHT;
const TILE_COUNT = 12;
const FULL_BOUNDS = [0, 0, WIDTH, HEIGHT] as const;
const SENTINEL = 0xc0ffee01;

const fixtures = [
  {
    name: 'east ray with exactly six metres of reach',
    azimuthDegrees: 90,
    rowStep: -1,
    columnStep: 1,
    majorAxis: 'column',
    slope: 0,
    maximumRadius: 8,
    maximumDistance: 6,
    edit: [10, 7, 11, 8],
    footprint: [4, 7, 11, 8],
    selectedTiles: [0, 1],
    shadowCell: [4, 7],
    beyondReach: [3, 7],
    towardSun: [11, 7],
    reverseShadowCell: [16, 7],
    reverseFootprint: [10, 7, 17, 8],
    reverseTiles: [1, 2],
    validityCell: [8, 7],
    noDataCell: [7, 7]
  },
  {
    name: 'north-east ray with a fractional slope and north-advancing rows',
    azimuthDegrees: 45,
    rowStep: 1,
    columnStep: 2,
    majorAxis: 'row',
    slope: 0.5,
    maximumRadius: 5,
    maximumDistance: 0,
    edit: [8, 10, 9, 11],
    footprint: [6, 6, 9, 11],
    selectedTiles: [0, 1, 4, 5],
    shadowCell: [6, 6],
    beyondReach: [6, 5],
    towardSun: [9, 11],
    reverseShadowCell: [10, 14],
    reverseFootprint: [8, 10, 11, 15],
    reverseTiles: [5],
    validityCell: [7, 8],
    noDataCell: [7, 7]
  },
  {
    name: 'one x-major step rounds outward across a tile row',
    azimuthDegrees: 90 + (Math.atan(0.5) * 180) / Math.PI,
    rowStep: -1,
    columnStep: 1,
    majorAxis: 'column',
    slope: 0.5,
    maximumRadius: 2,
    maximumDistance: 0,
    edit: [9, 8, 10, 9],
    // Only one major step fits. F(9) - F(8) is one even though 1 * slope is 0.5.
    footprint: [8, 7, 10, 9],
    selectedTiles: [1, 5],
    shadowCell: [8, 7],
    beyondReach: [7, 7],
    towardSun: [10, 8],
    reverseShadowCell: [10, 8],
    reverseFootprint: [9, 8, 11, 10],
    reverseTiles: [5],
    validityCell: [1, 2],
    noDataCell: [2, 2]
  }
] as const;

const cellIndex = ([column, row]: readonly [number, number]) => row * WIDTH + column;

it.each(
  fixtures
)('matches the whole-grid sweep after raising and lowering a wall: $name', async fixture => {
  const candidateDevice = await getWebGPUTestDevice('core');
  requireTestDevice(candidateDevice);
  const device = candidateDevice;
  const grid: GPURasterMetadata = {
    width: WIDTH,
    height: HEIGHT,
    affine: [fixture.columnStep, 0, 0, 0, fixture.rowStep, 0],
    pixelInterpretation: 'area'
  };
  const elevation = new Float32Array(CELL_COUNT);
  const validity = new Uint32Array(CELL_COUNT).fill(1);
  const obstruction = cellIndex([fixture.edit[0], fixture.edit[1]]);
  const validityCell = cellIndex(fixture.validityCell);
  validity[validityCell] = 0;
  elevation[validityCell] = 50;
  elevation[cellIndex(fixture.noDataCell)] = -9999;
  // Give the far edge a different baseline so a cleared clean tile fails the whole-grid check.
  elevation[cellIndex([23, 15])] = 10;

  const scene: ReferenceShadowScene = {
    width: WIDTH,
    height: HEIGHT,
    cellSize: [fixture.columnStep, Math.abs(fixture.rowStep)],
    majorAxis: fixture.majorAxis,
    slope: fixture.slope,
    travelSign: 1,
    maximumRadius: fixture.maximumRadius,
    maximumDistance: fixture.maximumDistance,
    altitudeDegrees: 20,
    elevation,
    validity,
    noDataValue: -9999,
    scale: 2,
    offset: 3,
    zFactor: 2,
    curvatureCoefficient: 0.01
  };
  const settings = {
    azimuthDegrees: fixture.azimuthDegrees,
    altitudeDegrees: scene.altitudeDegrees,
    angularRadiusDegrees: 0,
    maximumDistance: scene.maximumDistance,
    zFactor: scene.zFactor,
    curvatureCoefficient: scene.curvatureCoefficient
  };
  const solarParameters = getGPUTerrainCastShadowParameterValues(settings, grid);
  const dirtyGraph = new GPUCommandGraph(device, {id: 'incremental-shadow'});
  const fullGraph = new GPUCommandGraph(device, {id: 'whole-grid-shadow'});
  const elevationBuffer = createInputBuffer(device, elevation);
  const elevationValidityBuffer = createInputBuffer(device, validity);
  const parametersBuffer = createInputBuffer(device, solarParameters);
  const editBuffer = createInputBuffer(device, Uint32Array.from(FULL_BOUNDS));
  const buffers = [elevationBuffer, elevationValidityBuffer, parametersBuffer, editBuffer];

  function importElevation(graph: GPUCommandGraph): GPURasterBufferBand<'float32'> {
    return {
      id: 'elevation',
      format: 'float32',
      storage: {
        kind: 'buffer',
        values: importGraphBuffer(graph, 'elevation', elevationBuffer, 'float32')
      },
      validity: importGraphBuffer(graph, 'source-validity', elevationValidityBuffer, 'uint32'),
      noDataValue: scene.noDataValue,
      scale: scene.scale,
      offset: scene.offset
    };
  }

  function output<Format extends 'float32' | 'uint32'>(
    graph: GPUCommandGraph,
    name: string,
    format: Format,
    length: number,
    padded = false
  ) {
    const buffer = createOutputBuffer(device, length + (padded ? 2 : 0));
    buffers.push(buffer);
    const backing = importGraphBuffer(graph, name, buffer, format);
    if (padded) {
      buffer.write(Uint32Array.of(SENTINEL), 0);
      buffer.write(Uint32Array.of(SENTINEL), (length + 1) * 4);
    }
    return {
      buffer,
      view: padded ? graph.createDataView(backing.buffer, {format, length, byteOffset: 4}) : backing
    };
  }

  let compiledDirty: CompiledGPUCommandGraph | undefined;
  let compiledFull: CompiledGPUCommandGraph | undefined;
  try {
    const shadowCache = output(dirtyGraph, 'shadow-cache', 'float32', CELL_COUNT, true);
    const validityCache = output(dirtyGraph, 'validity-cache', 'uint32', CELL_COUNT, true);
    const pixelBounds = output(dirtyGraph, 'pixel-bounds', 'uint32', 4);
    const tileMask = output(dirtyGraph, 'tile-mask', 'uint32', TILE_COUNT);
    const count = output(dirtyGraph, 'tile-count', 'uint32', 1);
    const complete = output(dirtyGraph, 'complete', 'uint32', 1);
    const invalidCount = output(dirtyGraph, 'invalid-count', 'uint32', 1);
    const fullShadow = output(fullGraph, 'sun-visibility', 'float32', CELL_COUNT);
    const fullValidity = output(fullGraph, 'validity', 'uint32', CELL_COUNT);

    dirtyGraph.add(
      new GPUIncrementalTerrainCastShadow({
        grid,
        elevation: importElevation(dirtyGraph),
        editBounds: importGraphBuffer(dirtyGraph, 'edit-bounds', editBuffer, 'uint32'),
        parameters: importGraphBuffer(dirtyGraph, 'parameters', parametersBuffer, 'float32'),
        maximumRadius: scene.maximumRadius,
        output: {
          sunVisibility: shadowCache.view,
          validity: validityCache.view,
          pixelBounds: pixelBounds.view,
          tileMask: tileMask.view,
          status: {count: count.view, complete: complete.view, invalidCount: invalidCount.view}
        }
      })
    );
    fullGraph.add(
      new GPUTerrainCastShadow({
        grid,
        elevation: importElevation(fullGraph),
        parameters: importGraphBuffer(fullGraph, 'parameters', parametersBuffer, 'float32'),
        maximumRadius: scene.maximumRadius,
        output: {sunVisibility: fullShadow.view, validity: fullValidity.view}
      })
    );
    const dirty = dirtyGraph.compile();
    compiledDirty = dirty;
    const full = fullGraph.compile();
    compiledFull = full;

    async function compareFrame(edit: GPURasterPixelBounds) {
      editBuffer.write(Uint32Array.from(edit));
      submitGraph(device, dirty);
      submitGraph(device, full);
      const [cacheWords, cacheValidity, fullWords, freshValidity] = await Promise.all([
        readPackedBuffer(shadowCache.buffer, 4, 'uint32', CELL_COUNT),
        readPackedBuffer(validityCache.buffer, 4, 'uint32', CELL_COUNT),
        readUint32(fullShadow.buffer),
        readUint32(fullValidity.buffer)
      ]);
      const oracle = recomputeShadowReference(scene);
      const oracleWords = new Uint32Array(oracle.sunVisibility.buffer);
      const actualWords = Uint32Array.from(cacheWords);
      const actual = new Float32Array(actualWords.buffer);
      const fresh = new Float32Array(Uint32Array.from(fullWords).buffer);
      expect(Array.from(cacheValidity)).toEqual(Array.from(oracle.validity));
      expect(freshValidity).toEqual(Array.from(oracle.validity));
      // All ordinary cells, including cells outside the selected tiles, match raw float words.
      for (const [index, valid] of oracle.validity.entries()) {
        if (valid) {
          expect(actualWords[index], `incremental cell ${index}`).toBe(fullWords[index]);
          expect(actualWords[index], `oracle cell ${index}`).toBe(oracleWords[index]);
        } else {
          expect(actual[index]).toBeNaN();
          expect(fresh[index]).toBeNaN();
        }
      }
      return actual;
    }

    async function expectPlan(
      bounds: readonly number[],
      selectedTiles: readonly number[],
      valid = true
    ) {
      expect(await readUint32(pixelBounds.buffer)).toEqual(bounds);
      expect(await readUint32(tileMask.buffer)).toEqual(
        Array.from({length: TILE_COUNT}, (_, tile) => Number(selectedTiles.includes(tile)))
      );
      expect(await readUint32(count.buffer)).toEqual([selectedTiles.length]);
      expect(await readUint32(complete.buffer)).toEqual([Number(valid)]);
      expect(await readUint32(invalidCount.buffer)).toEqual([Number(!valid)]);
    }

    const initial = await compareFrame(FULL_BOUNDS);
    await expectPlan(
      FULL_BOUNDS,
      Array.from({length: TILE_COUNT}, (_, index) => index)
    );
    const shadowCell = cellIndex(fixture.shadowCell);
    expect(initial[shadowCell]).toBe(1);

    elevation[obstruction] = 12;
    elevationBuffer.write(elevation.subarray(obstruction, obstruction + 1), obstruction * 4);
    const raised = await compareFrame(fixture.edit);
    await expectPlan(fixture.footprint, fixture.selectedTiles);
    expect(raised[shadowCell]).toBe(0);
    expect(raised[cellIndex(fixture.beyondReach)]).toBe(1);
    expect(raised[cellIndex(fixture.towardSun)]).toBe(1);
    expect(raised[obstruction]).toBe(1);

    // Empty and malformed submissions clear their diagnostics while preserving cache words.
    const raisedWords = await readUint32(shadowCache.buffer);
    const raisedValidity = await readUint32(validityCache.buffer);
    for (const [bounds, valid] of [
      [[9, 7, 9, 8], true],
      [[0xffffffff, 0, 0xffffffff, 2], true],
      [[11, 7, 10, 8], false]
    ] as const) {
      editBuffer.write(Uint32Array.from(bounds));
      submitGraph(device, dirty);
      await expectPlan([0, 0, 0, 0], [], valid);
      expect(await readUint32(shadowCache.buffer)).toEqual(raisedWords);
      expect(await readUint32(validityCache.buffer)).toEqual(raisedValidity);
    }
    for (const [word, value] of [
      [9, 0.25],
      [13, 2],
      [0, fixture.columnStep * 2]
    ] as const) {
      // Reject a nonzero solar disk radius, an impossible pixel step, and wrong grid spacing.
      const invalidParameters = solarParameters.slice();
      invalidParameters[word] = value;
      parametersBuffer.write(invalidParameters);
      editBuffer.write(Uint32Array.from(FULL_BOUNDS));
      submitGraph(device, dirty);
      await expectPlan([0, 0, 0, 0], [], false);
      expect(await readUint32(shadowCache.buffer)).toEqual(raisedWords);
      expect(await readUint32(validityCache.buffer)).toEqual(raisedValidity);
    }
    parametersBuffer.write(solarParameters);

    elevation[obstruction] = 0;
    elevationBuffer.write(elevation.subarray(obstruction, obstruction + 1), obstruction * 4);
    const lowered = await compareFrame(fixture.edit);
    await expectPlan(fixture.footprint, fixture.selectedTiles);
    expect(lowered[shadowCell]).toBe(1);

    // Follow an elevation-validity edit with a successful replay on the same allocations.
    validity[obstruction] = 0;
    elevationValidityBuffer.write(validity.subarray(obstruction, obstruction + 1), obstruction * 4);
    const invalidCenter = await compareFrame(fixture.edit);
    expect(invalidCenter[obstruction]).toBeNaN();
    await expectPlan(fixture.footprint, fixture.selectedTiles);

    // Changing the sun reseeds the whole cache. Subsequent edits dilate in the other direction.
    scene.travelSign = -1;
    parametersBuffer.write(
      getGPUTerrainCastShadowParameterValues(
        {
          ...settings,
          azimuthDegrees: fixture.azimuthDegrees + 180
        },
        grid
      )
    );
    const reversed = await compareFrame(FULL_BOUNDS);
    const reverseShadowCell = cellIndex(fixture.reverseShadowCell);
    expect(reversed[reverseShadowCell]).toBe(1);
    elevation[obstruction] = 12;
    validity[obstruction] = 1;
    elevationBuffer.write(elevation.subarray(obstruction, obstruction + 1), obstruction * 4);
    elevationValidityBuffer.write(validity.subarray(obstruction, obstruction + 1), obstruction * 4);
    const reverseRaised = await compareFrame(fixture.edit);
    await expectPlan(fixture.reverseFootprint, fixture.reverseTiles);
    expect(reverseRaised[reverseShadowCell]).toBe(0);
    expect(reverseRaised[shadowCell]).toBe(1);

    // A separate local replay detects clean-tile writes even when the shader would normally
    // reproduce the existing word. The following full seed restores the caller-owned caches.
    const cleanCellByteOffset = (1 + cellIndex([21, 12])) * Uint32Array.BYTES_PER_ELEMENT;
    shadowCache.buffer.write(Uint32Array.of(SENTINEL), cleanCellByteOffset);
    validityCache.buffer.write(Uint32Array.of(SENTINEL), cleanCellByteOffset);
    editBuffer.write(Uint32Array.from(fixture.edit));
    submitGraph(device, dirty);
    await expectPlan(fixture.reverseFootprint, fixture.reverseTiles);
    for (const buffer of [shadowCache.buffer, validityCache.buffer]) {
      expect(Array.from(await readPackedBuffer(buffer, cleanCellByteOffset, 'uint32', 1))).toEqual([
        SENTINEL
      ]);
    }

    scene.altitudeDegrees = 0;
    parametersBuffer.write(
      getGPUTerrainCastShadowParameterValues(
        {
          ...settings,
          altitudeDegrees: 0,
          azimuthDegrees: fixture.azimuthDegrees + 180
        },
        grid
      )
    );
    await compareFrame(FULL_BOUNDS);
    elevation[obstruction] = 0;
    elevationBuffer.write(elevation.subarray(obstruction, obstruction + 1), obstruction * 4);
    await compareFrame(fixture.edit);
    const editedTile = Math.floor(fixture.edit[1] / 8) * 4 + Math.floor(fixture.edit[0] / 8);
    await expectPlan(fixture.edit, [editedTile]);

    for (const buffer of [shadowCache.buffer, validityCache.buffer]) {
      const words = await readUint32(buffer);
      expect(words[0]).toBe(SENTINEL);
      expect(words[CELL_COUNT + 1]).toBe(SENTINEL);
    }
  } finally {
    compiledFull?.destroy();
    compiledDirty?.destroy();
    for (const buffer of buffers) buffer.destroy();
  }
}, 30_000);

const FLOAT32_EPSILON = 2 ** -23;
const ROUNDING_FIXTURES = [
  {
    name: 'ranks before applying the rounded metric angle',
    spacing: 1 + 3 * FLOAT32_EPSILON,
    maximumRadius: 3,
    altitudeDegrees: 0.000012,
    curvatureCoefficient: 1,
    elevation: [0, 1 + 7 * FLOAT32_EPSILON, -9999, 9 + 56 * FLOAT32_EPSILON],
    noDataValue: -9999,
    scale: 1,
    offset: 0,
    // At cell 0 the near sample wins the sweep ranking. If the far angle is compared directly,
    // rounding that sample's ground distance before applying curvature can produce shadow.
    expectedVisibility: [1, 0, NaN, 1],
    expectedValidity: [1, 1, 0, 1]
  },
  {
    name: 'compares nodata in the stored representation',
    spacing: 1,
    maximumRadius: 1,
    altitudeDegrees: 0.03,
    curvatureCoefficient: 0,
    elevation: [0.1],
    noDataValue: 0.1,
    scale: 1,
    offset: 0,
    expectedVisibility: [NaN],
    expectedValidity: [0]
  },
  {
    name: 'rounds calibrated elevation before the difference',
    spacing: 1,
    maximumRadius: 1,
    altitudeDegrees: 0.03,
    curvatureCoefficient: 0,
    elevation: [0, 1],
    noDataValue: -9999,
    scale: 0.001,
    offset: 100000,
    expectedVisibility: [1, 1],
    expectedValidity: [1, 1]
  }
] as const;

it.each(
  ROUNDING_FIXTURES
)('matches the full sweep and hand-checked result: $name', async fixture => {
  const candidateDevice = await getWebGPUTestDevice('core');
  requireTestDevice(candidateDevice);
  const device = candidateDevice;
  const elevation = Float32Array.from(fixture.elevation);
  const width = elevation.length;
  const grid: GPURasterMetadata = {
    width,
    height: 1,
    affine: [fixture.spacing, 0, 0, 0, -fixture.spacing, 0],
    pixelInterpretation: 'area'
  };
  const graph = new GPUCommandGraph(device);
  const elevationBuffer = createInputBuffer(device, elevation);
  const parametersBuffer = createInputBuffer(
    device,
    getGPUTerrainCastShadowParameterValues(
      {
        azimuthDegrees: 90,
        altitudeDegrees: fixture.altitudeDegrees,
        angularRadiusDegrees: 0,
        zFactor: 1,
        curvatureCoefficient: fixture.curvatureCoefficient
      },
      grid
    )
  );
  const editBuffer = createInputBuffer(device, Uint32Array.of(0, 0, width, 1));
  const buffers = [elevationBuffer, parametersBuffer, editBuffer];
  function output<Format extends 'float32' | 'uint32'>(
    name: string,
    format: Format,
    length: number
  ) {
    const buffer = createOutputBuffer(device, length);
    buffers.push(buffer);
    return {buffer, view: importGraphBuffer(graph, name, buffer, format)};
  }

  let compiled: CompiledGPUCommandGraph | undefined;
  try {
    const common = {
      grid,
      maximumRadius: fixture.maximumRadius,
      parameters: importGraphBuffer(graph, 'parameters', parametersBuffer, 'float32'),
      elevation: {
        id: 'elevation',
        format: 'float32',
        storage: {
          kind: 'buffer',
          values: importGraphBuffer(graph, 'elevation', elevationBuffer, 'float32')
        },
        noDataValue: fixture.noDataValue,
        scale: fixture.scale,
        offset: fixture.offset
      } satisfies GPURasterBufferBand<'float32'>
    };
    const cacheVisibility = output('cache-visibility', 'float32', width);
    const cacheValidity = output('cache-validity', 'uint32', width);
    const fullVisibility = output('full-visibility', 'float32', width);
    const fullValidity = output('full-validity', 'uint32', width);
    const complete = output('complete', 'uint32', 1);
    graph.add(
      new GPUIncrementalTerrainCastShadow({
        ...common,
        editBounds: importGraphBuffer(graph, 'edit-bounds', editBuffer, 'uint32'),
        output: {
          sunVisibility: cacheVisibility.view,
          validity: cacheValidity.view,
          pixelBounds: output('bounds', 'uint32', 4).view,
          tileMask: output('tile-mask', 'uint32', 1).view,
          status: {
            count: output('count', 'uint32', 1).view,
            complete: complete.view,
            invalidCount: output('invalid-count', 'uint32', 1).view
          }
        }
      })
    );
    graph.add(
      new GPUTerrainCastShadow({
        ...common,
        output: {sunVisibility: fullVisibility.view, validity: fullValidity.view}
      })
    );
    compiled = graph.compile();
    submitGraph(device, compiled);
    expect(await readUint32(complete.buffer)).toEqual([1]);
    expect(await readUint32(cacheValidity.buffer)).toEqual(fixture.expectedValidity);
    expect(await readUint32(fullValidity.buffer)).toEqual(fixture.expectedValidity);
    const expectedWords = new Uint32Array(Float32Array.from(fixture.expectedVisibility).buffer);
    const resultWords = Uint32Array.from(await readUint32(cacheVisibility.buffer));
    const sweepWords = Uint32Array.from(await readUint32(fullVisibility.buffer));
    const resultValues = new Float32Array(resultWords.buffer);
    const sweepValues = new Float32Array(sweepWords.buffer);
    for (const [index, valid] of fixture.expectedValidity.entries()) {
      if (valid) {
        expect(resultWords[index], `cached cell ${index}`).toBe(expectedWords[index]);
        expect(sweepWords[index], `full-sweep cell ${index}`).toBe(expectedWords[index]);
      } else {
        expect(resultValues[index]).toBeNaN();
        expect(sweepValues[index]).toBeNaN();
      }
    }
  } finally {
    compiled?.destroy();
    for (const buffer of buffers) buffer.destroy();
  }
}, 30_000);
