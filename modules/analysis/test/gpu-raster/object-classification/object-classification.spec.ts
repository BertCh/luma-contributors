// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import type {CompiledGPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {readScikitLearnForestModel} from '../../../src/dataframe-analysis/forest-inference/index';
import {getGPURasterMaskPolygonsParameterValues} from '../../../src/raster-analysis/mask-polygons/index';
import {
  addRasterObjectClassificationRecipe,
  type GPURasterObjectClassificationRecipeProps
} from '../../../src/raster-analysis/object-classification/index';
import {
  InterpolationBenchmarkScope,
  type InterpolationBenchmarkOutput
} from '../../gpu-spatial-analysis/spatial-interpolation/interpolation-performance-harness';
import {submitGraph} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  EQUAL_SEEDS_SCENE,
  type WatershedScene
} from '../raster-watershed/scikit-image-watershed-reference';
import {
  CELL_COUNT,
  FEATURE_COUNT,
  FIRST_BAND,
  FIRST_BAND_VALIDITY,
  GRID,
  INNER_RIGHT_CELLS,
  MARKERS,
  MISSING,
  SECOND_BAND,
  SECOND_BAND_ABOVE_THRESHOLD,
  SECOND_BAND_VALIDITY,
  SECOND_BAND_WITH_MISSING_SEGMENT,
  SEGMENT_LABELS,
  SKLEARN_FOREST,
  SKLEARN_FOREST_WITHOUT_MISSING_ROUTING,
  SURFACE,
  SURFACE_VALIDITY,
  computeObjectsOnCPU,
  makeObjectClassificationOutput
} from './object-classification-reference';

function createHarness(
  device: Device,
  segmentCapacity: number,
  polygonCapacity: number,
  {
    routeMissing = true,
    scene,
    method,
    borrowPlacement = false
  }: {
    routeMissing?: boolean;
    scene?: WatershedScene;
    method?: NonNullable<GPURasterObjectClassificationRecipeProps['watershed']>['method'];
    borrowPlacement?: boolean;
  } = {}
) {
  const scope = new InterpolationBenchmarkScope(device, 'object-classification-test');
  const grid = scene ? {...GRID, width: scene.width, height: scene.height} : GRID;
  const cellCount = grid.width * grid.height;
  const markers = Uint32Array.from(scene?.markers ?? MARKERS);
  const surfaceValidity = Uint32Array.from(
    scene ? (scene.validity ?? new Uint32Array(cellCount).fill(1)) : SURFACE_VALIDITY
  );
  const firstValues = Float32Array.from(FIRST_BAND.slice(0, cellCount));
  const firstValidity = Uint32Array.from(FIRST_BAND_VALIDITY.slice(0, cellCount));
  const secondValues = Float32Array.from(SECOND_BAND.slice(0, cellCount));
  const secondValidity = Uint32Array.from(SECOND_BAND_VALIDITY.slice(0, cellCount));
  // Deliberately pack class zero into the unused nodata word to exercise recipe sanitization.
  const placementValues = borrowPlacement
    ? getGPURasterMaskPolygonsParameterValues({noDataValue: 0}, grid)
    : undefined;
  let compiled: CompiledGPUCommandGraph | undefined;
  try {
    const model = readScikitLearnForestModel(
      routeMissing ? SKLEARN_FOREST : SKLEARN_FOREST_WITHOUT_MISSING_ROUTING
    );
    const result = addRasterObjectClassificationRecipe(scope.graph, {
      grid,
      input: {
        id: 'surface',
        format: 'float32',
        storage: {
          kind: 'buffer',
          values: scope.input('surface', Float32Array.from(scene?.values ?? SURFACE), 'float32')
        },
        validity: scope.input('surface-mask', surfaceValidity, 'uint32')
      },
      markers: scope.input('markers', markers, 'uint32'),
      // Enough for the 14 valid cells here, too few for the 24-cell replay domain.
      watershed: {maximumSteps: 14, method},
      bands: [
        {
          id: 'first',
          format: 'float32',
          storage: {
            kind: 'buffer',
            values: scope.input('first', firstValues, 'float32')
          },
          validity: scope.input('first-mask', firstValidity, 'uint32'),
          scale: 2,
          offset: 1,
          noDataValue: -99
        },
        {
          id: 'second',
          format: 'float32',
          storage: {
            kind: 'buffer',
            values: scope.input('second', secondValues, 'float32')
          },
          validity: scope.input('second-mask', secondValidity, 'uint32')
        }
      ],
      forest: {
        model,
        nodes: scope.input('nodes', model.nodes, 'uint32'),
        trees: scope.input('trees', model.trees, 'uint32'),
        leafValues: scope.input('leaves', model.leafValues, 'float32'),
        parameters: scope.input('forest-parameters', model.parameters, 'float32')
      },
      polygonParameters: placementValues
        ? scope.input('polygon-parameters', placementValues, 'float32')
        : undefined,
      output: makeObjectClassificationOutput(
        (name, length, format) => scope.output(name, length, format),
        segmentCapacity,
        polygonCapacity,
        cellCount
      )
    });
    const executable = scope.graph.compile();
    compiled = executable;
    expect(executable.preflight.nodes.length).toBeLessThanOrEqual(result.estimatedCommandNodeCount);
    return {
      async run() {
        for (const {buffer, values} of scope.initialWrites) buffer.write(values);
        submitGraph(device, executable);
        return await scope.read();
      },
      removeBandSupport() {
        secondValidity.set(SECOND_BAND_WITH_MISSING_SEGMENT);
      },
      crossThreshold() {
        secondValues.set(SECOND_BAND_ABOVE_THRESHOLD);
      },
      overflowFirstBandMean() {
        for (const cell of INNER_RIGHT_CELLS) firstValues[cell] = 1e38;
        firstValidity[INNER_RIGHT_CELLS[2]] = 0;
      },
      restoreFirstBand() {
        firstValues.set(FIRST_BAND);
        firstValidity.set(FIRST_BAND_VALIDITY);
      },
      updatePlacement(localOrigin: readonly [number, number]) {
        if (!placementValues) throw new Error('This harness has no borrowed polygon placement');
        getGPURasterMaskPolygonsParameterValues({localOrigin}, grid, placementValues);
      },
      exhaustWatershed() {
        surfaceValidity.fill(1);
        markers.fill(0);
        markers[0] = MARKERS[0];
      },
      clearMarkers() {
        markers.fill(0);
      },
      destroy() {
        executable.destroy();
        scope.destroy();
      }
    };
  } catch (error) {
    compiled?.destroy();
    scope.destroy();
    throw error;
  }
}

type Reference = ReturnType<typeof computeObjectsOnCPU>;

function expectRaster(
  actual: InterpolationBenchmarkOutput,
  reference: Reference,
  segmentCapacity: number
): void {
  const count = reference.ids.length;
  const padding = segmentCapacity - count;
  expect(actual['segmentIds']).toEqual([
    ...reference.ids,
    ...new Array<number>(padding).fill(MISSING)
  ]);
  for (let column = 0; column < FEATURE_COUNT; column++) {
    const expected = [
      ...reference.features.map(row => row[column]),
      ...new Array<number>(padding).fill(NaN)
    ];
    for (const [row, value] of expected.entries()) {
      const measured = actual['features'][column * segmentCapacity + row];
      if (Number.isNaN(value)) {
        expect(measured).toBeNaN();
      } else {
        // All ordinary fixture values are integers, but permit 1e-5 float32 error.
        expect(Number.isFinite(measured)).toBe(true);
        expect(Math.abs(measured - value)).toBeLessThanOrEqual(1e-5);
      }
    }
  }
  expect(actual['segmentPredictions']).toEqual([
    ...reference.predictions,
    ...new Array<number>(padding).fill(NaN)
  ]);
  expect(actual['segmentValidity']).toEqual([
    ...reference.predictions.map(value => Number(Number.isFinite(value))),
    ...new Array<number>(padding).fill(0)
  ]);
  expect(actual['classIds']).toEqual(reference.classIds);
  expect(actual['validity']).toEqual(reference.classIds.map(value => Number(value !== MISSING)));
  expect(actual['segmentCount']).toEqual([count]);
  expect(actual['requiredSegmentCount']).toEqual([reference.requiredCount]);
  expect(actual['segmentOverflow']).toEqual([Number(reference.requiredCount > segmentCapacity)]);
  expect(actual['invalidCount']).toEqual([reference.predictions.filter(Number.isNaN).length]);
}

function expectRegions(
  actual: InterpolationBenchmarkOutput,
  reference: Reference,
  polygonCapacity: number
): void {
  const count = Math.min(reference.regions.length, polygonCapacity);
  expect(actual['polygonCount']).toEqual([count]);
  expect(actual['requiredPolygonCount']).toEqual([reference.regions.length]);
  expect(actual['polygonOverflow']).toEqual([Number(count !== reference.regions.length)]);
  expect(actual['polygonComplete']).toEqual([Number(count === reference.regions.length)]);
  expect(actual['polygonOffsets'][0]).toBe(0);
  expect(actual['ringOffsets'][0]).toBe(0);
  expect(actual['polygonOffsets'][count]).toBe(actual['ringCount'][0]);
  expect(actual['ringOffsets'][actual['ringCount'][0]]).toBe(actual['vertexCount'][0]);
  for (let polygon = 0; polygon < count; polygon++) {
    const region = reference.regions[polygon];
    expect(actual['polygonClassValue'][polygon]).toBe(region.classId);
    expect(actual['sourceFeatureRows'][polygon]).toBe(region.sourceRow);
    expect(actual['polygonArea'][polygon]).toBe(region.cells.length * 6);
    const firstRing = actual['polygonOffsets'][polygon];
    const endRing = actual['polygonOffsets'][polygon + 1];
    const occupied = new Set<number>();
    const signedAreas: number[] = [];
    for (let ring = firstRing; ring < endRing; ring++) {
      const first = actual['ringOffsets'][ring];
      const end = actual['ringOffsets'][ring + 1];
      expect(end - first).toBeGreaterThanOrEqual(4);
      expect(actual['positions'].slice(first * 2, first * 2 + 2)).toEqual(
        actual['positions'].slice((end - 1) * 2, end * 2)
      );
      let twiceArea = 0;
      for (let vertex = first; vertex + 1 < end; vertex++) {
        const [firstX, firstY, nextX, nextY] = actual['positions'].slice(
          2 * vertex,
          2 * vertex + 4
        );
        expect([firstX, firstY, nextX, nextY].every(Number.isFinite)).toBe(true);
        twiceArea += firstX * nextY - nextX * firstY;
      }
      signedAreas.push(twiceArea / 2);
    }
    // Ray crossings across the closed rings independently recover the input cell support.
    for (let cell = 0; cell < CELL_COUNT; cell++) {
      const x = 11 + 2 * (cell % GRID.width);
      const y = 28.5 - 3 * Math.floor(cell / GRID.width);
      let inside = false;
      for (let ring = firstRing; ring < endRing; ring++) {
        const end = actual['ringOffsets'][ring + 1];
        for (let vertex = actual['ringOffsets'][ring]; vertex + 1 < end; vertex++) {
          const [firstX, firstY, nextX, nextY] = actual['positions'].slice(
            2 * vertex,
            2 * vertex + 4
          );
          if (
            firstY > y !== nextY > y &&
            x < firstX + ((nextX - firstX) * (y - firstY)) / (nextY - firstY)
          ) {
            inside = !inside;
          }
        }
      }
      if (inside) occupied.add(cell);
    }
    expect([...occupied]).toEqual(region.cells);
    expect(signedAreas).toEqual(region.sourceRow === 0 ? [54, -6] : [region.cells.length * 6]);
  }
}

function expectGeometryCounts(
  actual: InterpolationBenchmarkOutput,
  retainedRings: number,
  requiredRings: number,
  retainedVertices: number,
  requiredVertices: number
): void {
  expect(actual['ringCount']).toEqual([retainedRings]);
  expect(actual['requiredRingCount']).toEqual([requiredRings]);
  expect(actual['vertexCount']).toEqual([retainedVertices]);
  expect(actual['requiredVertexCount']).toEqual([requiredVertices]);
}

it('matches the CPU reference and rewrites all result prefixes and status across replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createHarness(device, 4, 4);
  try {
    const ordinary = await harness.run();
    const reference = computeObjectsOnCPU(SEGMENT_LABELS, 4);
    expect(ordinary['segmentLabels']).toEqual(SEGMENT_LABELS);
    expect(ordinary['converged']).toEqual([1]);
    expect(ordinary['iterationLimitReached']).toEqual([0]);
    expectRaster(ordinary, reference, 4);
    expectRegions(ordinary, reference, 4);
    expectGeometryCounts(ordinary, 3, 3, 15, 15);
    expect(ordinary['featureInvalidCount']).toEqual([0]);
    expect(ordinary['complete']).toEqual([1]);

    harness.crossThreshold();
    const aboveThreshold = await harness.run();
    const aboveReference = computeObjectsOnCPU(SEGMENT_LABELS, 4, {
      secondBand: SECOND_BAND_ABOVE_THRESHOLD
    });
    expect(ordinary['features'][4]).toBe(10);
    expect(aboveThreshold['features'][4]).toBe(11);
    expect(ordinary['segmentPredictions'][0]).toBe(0);
    expect(aboveThreshold['segmentPredictions'][0]).toBe(1);
    expectRaster(aboveThreshold, aboveReference, 4);
    expectRegions(aboveThreshold, aboveReference, 4);

    harness.removeBandSupport();
    const routed = await harness.run();
    const routedReference = computeObjectsOnCPU(SEGMENT_LABELS, 4, {
      secondBandValidity: SECOND_BAND_WITH_MISSING_SEGMENT
    });
    expectRaster(routed, routedReference, 4);
    expectRegions(routed, routedReference, 4);
    expect(routed['featureInvalidCount']).toEqual([0]);
    expect(routed['complete']).toEqual([1]);

    harness.exhaustWatershed();
    const unresolved = await harness.run();
    const emptyReference = computeObjectsOnCPU(new Array<number>(CELL_COUNT).fill(0), 4);
    expect(unresolved['segmentLabels']).toEqual([
      MARKERS[0],
      ...new Array<number>(23).fill(0xfffffffe)
    ]);
    expect(unresolved['converged']).toEqual([0]);
    expect(unresolved['iterationLimitReached']).toEqual([1]);
    expectRaster(unresolved, emptyReference, 4);
    expectRegions(unresolved, emptyReference, 4);
    expectGeometryCounts(unresolved, 0, 0, 0, 0);
    expect(unresolved['complete']).toEqual([0]);

    harness.clearMarkers();
    const empty = await harness.run();
    expect(empty['segmentLabels']).toEqual(new Array<number>(CELL_COUNT).fill(0));
    expect(empty['converged']).toEqual([1]);
    expect(empty['iterationLimitReached']).toEqual([0]);
    expectRaster(empty, emptyReference, 4);
    expectRegions(empty, emptyReference, 4);
    expectGeometryCounts(empty, 0, 0, 0, 0);
    expect(empty['complete']).toEqual([1]);
  } finally {
    harness.destroy();
  }
});

it('marks missing support invalid only for a forest without a missing route', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createHarness(device, 4, 4, {routeMissing: false});
  try {
    harness.removeBandSupport();
    const invalid = await harness.run();
    const reference = computeObjectsOnCPU(SEGMENT_LABELS, 4, {
      secondBandValidity: SECOND_BAND_WITH_MISSING_SEGMENT,
      routeMissing: false
    });
    expectRaster(invalid, reference, 4);
    expectRegions(invalid, reference, 4);
    expect(invalid['featureInvalidCount']).toEqual([0]);
    expect(invalid['invalidCount']).toEqual([1]);
    expect(invalid['complete']).toEqual([0]);
  } finally {
    harness.destroy();
  }
});

it.each([
  {method: undefined, labels: [90, 3, 70, 70]},
  {method: 'fifo' as const, labels: [90, 3, 3, 70]}
])('uses the expected tie ordering for watershed method $method', async ({method, labels}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createHarness(device, 4, 4, {scene: EQUAL_SEEDS_SCENE, method});
  try {
    const actual = await harness.run();
    expect(actual['segmentLabels']).toEqual(labels);
    expect(actual['complete']).toEqual([1]);
  } finally {
    harness.destroy();
  }
});

it('replays borrowed polygon placement while preserving areas, classes, and class zero', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createHarness(device, 4, 4, {borrowPlacement: true});
  try {
    const original = await harness.run();
    expectRegions(original, computeObjectsOnCPU(SEGMENT_LABELS, 4), 4);
    harness.updatePlacement([10, 20]);
    const shifted = await harness.run();
    expect(shifted['complete']).toEqual([1]);
    expect(shifted['classIds']).toEqual(original['classIds']);
    expectGeometryCounts(shifted, 3, 3, 15, 15);
    expect(shifted['polygonClassValue'].slice(0, 2)).toEqual([1, 0]);
    expect(shifted['polygonArea'].slice(0, 2)).toEqual([48, 36]);
    expect(shifted['positions'].slice(0, 30)).toEqual(
      original['positions'].slice(0, 30).map((value, word) => value - (word % 2 === 0 ? 10 : 20))
    );
  } finally {
    harness.destroy();
  }
});

it('reports a nonfinite supported mean even if the forest never reads that band', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createHarness(device, 4, 4);
  try {
    harness.overflowFirstBandMean();
    const overflowed = await harness.run();
    // Two valid calibrated samples near 2e38 overflow their float32 sum.
    expect(Number.isFinite(overflowed['features'][0])).toBe(false);
    expect(overflowed['featureInvalidCount']).toEqual([1]);
    expect(overflowed['invalidCount']).toEqual([0]);
    expect(overflowed['segmentValidity']).toEqual([0, 1, 1, 0]);
    expect(overflowed['complete']).toEqual([0]);
    for (const cell of INNER_RIGHT_CELLS) expect(overflowed['classIds'][cell]).toBe(MISSING);
    harness.restoreFirstBand();
    const restored = await harness.run();
    expect(restored['featureInvalidCount']).toEqual([0]);
    expect(restored['complete']).toEqual([1]);
  } finally {
    harness.destroy();
  }
});

it.each([
  {segmentCapacity: 2, polygonCapacity: 4},
  {segmentCapacity: 4, polygonCapacity: 1}
])('preserves partial results at capacities %j', async ({segmentCapacity, polygonCapacity}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createHarness(device, segmentCapacity, polygonCapacity);
  try {
    const actual = await harness.run();
    const reference = computeObjectsOnCPU(SEGMENT_LABELS, segmentCapacity);
    expectRaster(actual, reference, segmentCapacity);
    expectRegions(actual, reference, polygonCapacity);
    if (polygonCapacity === 1) {
      expectGeometryCounts(actual, 2, 3, 10, 15);
    } else {
      expectGeometryCounts(actual, 1, 1, 5, 5);
    }
    expect(actual['complete']).toEqual([0]);
  } finally {
    harness.destroy();
  }
});
