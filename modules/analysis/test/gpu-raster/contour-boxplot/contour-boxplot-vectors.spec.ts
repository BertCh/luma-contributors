// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph, type GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  CONTOUR_BOXPLOT_MISSING_MEMBER,
  getGPUContourBoxplotParameterValues
} from '../../../src/raster-analysis/contour-boxplot/contour-boxplot-parameters';
import {addContourBoxplotVectorRecipe} from '../../../src/raster-analysis/contour-boxplot/contour-boxplot-vector-recipe';
import {
  GPUContourBoxplot,
  type GPUContourBoxplotOutput
} from '../../../src/raster-analysis/contour-boxplot/gpu-contour-boxplot';
import type {GPURasterMaskPolygonsOutput} from '../../../src/raster-analysis/mask-polygons/index';
import {
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  computeContourBoxplot,
  contourGrid,
  contourOutput,
  type ContourScene
} from './contour-boxplot-oracle';
import {
  computeVectorMasks,
  createPolygonDestination,
  getMaskComponents,
  nonNestedVectorScene,
  rasterizePolygonCenters,
  SOURCE_BANDS,
  VECTOR_BANDS,
  vectorScene
} from './contour-boxplot-vector-oracle';

function createGraphFixture(device: Device) {
  const graph = new GPUCommandGraph(device);
  const buffers = new Map<GraphDataView, Buffer>();
  const view = <Format extends 'uint32' | 'float32' | 'float32x2'>(
    format: Format,
    length: number
  ) => {
    const wordsPerRow = format === 'float32x2' ? 2 : 1;
    const buffer = createOutputBuffer(device, Math.max(1, length) * wordsPerRow);
    const result = importGraphBuffer(
      graph,
      `contour-vector-test-${buffers.size}`,
      buffer,
      format,
      length
    );
    buffers.set(result, buffer);
    return result;
  };
  return {
    graph,
    view,
    write: (view: GraphDataView, words: Float32Array | Uint32Array) =>
      buffers.get(view)!.write(words),
    readWords: (view: GraphDataView) => readUint32(buffers.get(view)!),
    readFloats: (view: GraphDataView) => readFloat32(buffers.get(view)!),
    destroy: () => {
      for (const buffer of buffers.values()) buffer.destroy();
    }
  };
}

type GraphFixture = ReturnType<typeof createGraphFixture>;

function addRasterBoxplot(fixture: GraphFixture, grid: GPURasterMetadata, scene: ContourScene) {
  const cellCount = grid.width * grid.height;
  const members = scene.members.map((member, index) => {
    const values = fixture.view('float32', cellCount);
    fixture.write(values, member.values);
    const validity = member.validity && fixture.view('uint32', cellCount);
    if (member.validity && validity) fixture.write(validity, member.validity);
    return {
      id: `member-${index}`,
      format: 'float32' as const,
      storage: {kind: 'buffer' as const, values},
      validity
    };
  });
  const parameters = fixture.view('float32', 2);
  fixture.write(parameters, getGPUContourBoxplotParameterValues({isovalue: 0}));
  const output = contourOutput(fixture.view, members.length, cellCount);
  const boxplot = new GPUContourBoxplot({grid, members, parameters, output});
  fixture.graph.add(boxplot);
  return {boxplot, members, parameters, output};
}

function getRasterViews(output: GPUContourBoxplotOutput) {
  const {topology, status, ...views} = output;
  return [
    ...Object.entries(views),
    ...Object.entries(topology).map(([name, view]) => [`topology.${name}`, view] as const),
    ...Object.entries(status).map(([name, view]) => [`status.${name}`, view] as const)
  ];
}

async function readPolygon(fixture: GraphFixture, polygon: GPURasterMaskPolygonsOutput) {
  const {status} = polygon;
  const [
    [count],
    [ringCount],
    [vertexCount],
    [requiredCount],
    [requiredRingCount],
    [requiredVertexCount],
    [overflow],
    [complete],
    positions,
    ringOffsets,
    polygonOffsets,
    sourceFeatureRows,
    classes,
    areas
  ] = await Promise.all([
    fixture.readWords(status.count),
    fixture.readWords(status.ringCount),
    fixture.readWords(status.vertexCount),
    fixture.readWords(status.requiredCount),
    fixture.readWords(status.requiredRingCount),
    fixture.readWords(status.requiredVertexCount),
    fixture.readWords(status.overflow),
    fixture.readWords(status.complete),
    fixture.readFloats(polygon.positions),
    fixture.readWords(polygon.ringOffsets),
    fixture.readWords(polygon.polygonOffsets),
    fixture.readWords(polygon.sourceFeatureRows),
    fixture.readWords(polygon.polygonClassValue),
    fixture.readFloats(polygon.polygonArea)
  ]);
  return {
    positions: positions.slice(0, 2 * vertexCount),
    ringOffsets: ringOffsets.slice(0, ringCount + 1),
    polygonOffsets: polygonOffsets.slice(0, count + 1),
    sourceFeatureRows: sourceFeatureRows.slice(0, count),
    classes: classes.slice(0, count),
    areas: areas.slice(0, count),
    count,
    ringCount,
    vertexCount,
    requiredCount,
    requiredRingCount,
    requiredVertexCount,
    overflow,
    complete
  };
}

function expectExactMembership(
  grid: GPURasterMetadata,
  origin: readonly [number, number],
  expected: readonly number[],
  polygon: Awaited<ReturnType<typeof readPolygon>>
) {
  const components = new Map(
    getMaskComponents(grid, expected).map(cells => [cells[0], new Set(cells)] as const)
  );
  const starts = [...components.keys()];
  expect(polygon.complete).toBe(1);
  expect(polygon.overflow).toBe(0);
  expect(polygon.count).toBe(starts.length);
  expect(polygon.requiredCount).toBe(polygon.count);
  expect(polygon.requiredRingCount).toBe(polygon.ringCount);
  expect(polygon.requiredVertexCount).toBe(polygon.vertexCount);
  expect(polygon.sourceFeatureRows).toEqual(starts);
  expect(polygon.classes).toEqual(starts.map(() => 1));
  expect(polygon.positions.every(Number.isFinite)).toBe(true);
  expect(polygon.ringOffsets.at(-1)).toBe(polygon.vertexCount);
  expect(polygon.polygonOffsets.at(-1)).toBe(polygon.ringCount);
  expect(rasterizePolygonCenters(grid, origin, polygon)).toEqual(expected);
  const [columnX, rowX, , columnY, rowY] = grid.affine;
  const cellArea = Math.abs(columnX * rowY - rowX * columnY);
  for (let feature = 0; feature < polygon.count; feature++) {
    const cells = components.get(polygon.sourceFeatureRows[feature])!;
    expect(
      rasterizePolygonCenters(grid, origin, {
        ...polygon,
        polygonOffsets: polygon.polygonOffsets.slice(feature, feature + 2)
      })
    ).toEqual(expected.map((_, cell) => Number(cells.has(cell))));
    expect(polygon.areas[feature]).toBe(cellArea * cells.size);
    const firstRing = polygon.polygonOffsets[feature];
    for (let ring = firstRing; ring < polygon.polygonOffsets[feature + 1]; ring++) {
      const start = polygon.ringOffsets[ring];
      const end = polygon.ringOffsets[ring + 1] - 1;
      expect(polygon.positions.slice(2 * start, 2 * start + 2)).toEqual(
        polygon.positions.slice(2 * end, 2 * end + 2)
      );
      let signedDoubleArea = 0;
      for (let vertex = start; vertex < end; vertex++) {
        signedDoubleArea +=
          polygon.positions[2 * vertex] * polygon.positions[2 * vertex + 3] -
          polygon.positions[2 * vertex + 1] * polygon.positions[2 * vertex + 2];
      }
      expect(signedDoubleArea * (ring === firstRing ? 1 : -1)).toBeGreaterThan(0);
    }
  }
}

it('round-trips all boxplot bands and preserves every raster word on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const baseline = createGraphFixture(device);
  const vectors = createGraphFixture(device);
  try {
    const scene = vectorScene();
    const grid = contourGrid(scene.width, scene.height);
    const baselineRaster = addRasterBoxplot(baseline, grid, scene);
    const vectorRaster = addRasterBoxplot(vectors, grid, scene);
    const polygon = () => createPolygonDestination(vectors.view, 54, 54, 270);
    const recipe = addContourBoxplotVectorRecipe(vectors.graph, {
      input: vectorRaster.boxplot,
      output: {
        median: polygon(),
        centralLower: polygon(),
        centralUpper: polygon(),
        nonOutlierLower: polygon(),
        nonOutlierUpper: polygon(),
        centralRegion: polygon(),
        nonOutlierEnvelope: polygon()
      }
    });
    const baselineGraph = baseline.graph.compile();
    try {
      const vectorGraph = vectors.graph.compile();
      try {
        const validity = scene.members[5].validity!;
        for (const frame of ['donut', 'unobserved-center', 'open', 'empty-masks', 'no-support']) {
          if (frame === 'unobserved-center') validity[20] = 0;
          if (frame === 'open') validity[19] = 0;
          if (frame === 'no-support') validity.fill(0);
          // With observed cells but no foreground, the median's tie still resolves to member zero.
          const settings = {isovalue: frame === 'empty-masks' ? 1 : 0};
          baseline.write(baselineRaster.members[5].validity!, validity);
          vectors.write(vectorRaster.members[5].validity!, validity);
          baseline.write(baselineRaster.parameters, getGPUContourBoxplotParameterValues(settings));
          vectors.write(vectorRaster.parameters, getGPUContourBoxplotParameterValues(settings));
          submitGraph(device, baselineGraph);
          submitGraph(device, vectorGraph);
          const expected = computeVectorMasks(computeContourBoxplot(scene, settings));
          const expectedViews = getRasterViews(baselineRaster.output);
          const actualViews = getRasterViews(vectorRaster.output);
          await Promise.all(
            actualViews.map(async ([name, view], index) => {
              expect(await vectors.readWords(view), name).toEqual(
                await baseline.readWords(expectedViews[index][1])
              );
            })
          );
          expect(await vectors.readWords(recipe.outputs.validity)).toEqual(expected.validity);
          expect(await vectors.readWords(recipe.outputs.validCount)).toEqual([expected.validCount]);
          expect(await vectors.readWords(recipe.outputs.medianMember)).toEqual([
            expected.medianMember
          ]);
          for (const name of VECTOR_BANDS) {
            const result = await readPolygon(vectors, recipe.outputs.polygons[name]!);
            expectExactMembership(grid, recipe.localOrigin, expected[name], result);
            if (name === 'median') {
              expect(result.ringCount).toBe(
                frame === 'donut' || frame === 'unobserved-center' ? 2 : frame === 'open' ? 1 : 0
              );
            }
          }
        }
      } finally {
        vectorGraph.destroy();
      }
    } finally {
      baselineGraph.destroy();
    }
  } finally {
    vectors.destroy();
    baseline.destroy();
  }
}, 120_000);

it('keeps whole polygons at capacity and distinguishes missing cells from point-pixel background', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createGraphFixture(device);
  try {
    const scene = vectorScene();
    const grid: GPURasterMetadata = {
      ...contourGrid(scene.width, scene.height),
      affine: [3, 1, 1e12, 0.5, -2, -1e12],
      pixelInterpretation: 'point'
    };
    const expected = computeVectorMasks(computeContourBoxplot(scene, {isovalue: 0}));
    const input = contourOutput(fixture.view, 6, 54);
    for (const name of SOURCE_BANDS) {
      const words = Uint32Array.from(expected[name]);
      // The output geometry must consult validity even if a mask stores a stale positive word.
      words[0] = 1;
      fixture.write(input[name], words);
    }
    fixture.write(input.validity, Uint32Array.from(expected.validity));
    fixture.write(input.medianMember, Uint32Array.of(2));
    fixture.write(input.status.validCount, Uint32Array.of(53));
    // An exhausted member-topology solve does not invalidate the produced boxplot masks.
    fixture.write(input.status.complete, Uint32Array.of(0));
    fixture.write(input.status.converged, Uint32Array.of(0));
    fixture.write(input.status.iterationCount, Uint32Array.of(1));
    fixture.write(input.status.iterationLimitReached, Uint32Array.of(1));
    const polygon = () => createPolygonDestination(fixture.view, 54, 54, 270);
    const recipe = addContourBoxplotVectorRecipe(fixture.graph, {
      grid,
      input,
      output: {
        median: polygon(),
        centralLower: polygon(),
        centralUpper: polygon(),
        nonOutlierLower: polygon(),
        nonOutlierUpper: createPolygonDestination(fixture.view, 3, 1, 5)
      }
    });
    const {polygons} = recipe.outputs;
    const compiled = fixture.graph.compile();
    try {
      submitGraph(device, compiled);
      const clipped = await readPolygon(fixture, polygons.nonOutlierUpper);
      expect(clipped).toMatchObject({
        count: 1,
        ringCount: 1,
        vertexCount: 5,
        requiredCount: 3,
        requiredRingCount: 4,
        requiredVertexCount: 24,
        overflow: 1,
        complete: 0,
        areas: [6.5],
        sourceFeatureRows: [8]
      });
      const cornerWords = Array.from({length: 4}, (_, vertex) =>
        clipped.positions.slice(2 * vertex, 2 * vertex + 2)
      );
      expect(cornerWords.sort((first, second) => first[0] - second[0])).toEqual([
        [22, 4.75],
        [23, 2.75],
        [25, 5.25],
        [26, 3.25]
      ]);
      expect(rasterizePolygonCenters(grid, recipe.localOrigin, clipped)).toEqual(
        expected.validity.map((_, cell) => Number(cell === 8))
      );
      const median = await readPolygon(fixture, polygons.median);
      expectExactMembership(grid, recipe.localOrigin, expected.median, median);
      expect(recipe.status.stages.map(stage => stage.stage)).toEqual(['boxplot', ...SOURCE_BANDS]);
      const status = recipe.status.stages[0].status;
      expect(median.complete).toBe(1);
      expect(await fixture.readWords(status.complete!)).toEqual([0]);
      expect(await fixture.readWords(status.converged!)).toEqual([0]);
      expect(await fixture.readWords(status.iterationCount!)).toEqual([1]);
      expect(await fixture.readWords(status.iterationLimitReached!)).toEqual([1]);
      fixture.write(input.validity, new Uint32Array(54));
      fixture.write(input.medianMember, Uint32Array.of(CONTOUR_BOXPLOT_MISSING_MEMBER));
      fixture.write(input.status.validCount, Uint32Array.of(0));
      submitGraph(device, compiled);
      expectExactMembership(
        grid,
        recipe.localOrigin,
        new Array<number>(54).fill(0),
        await readPolygon(fixture, polygons.nonOutlierUpper)
      );
    } finally {
      compiled.destroy();
    }
  } finally {
    fixture.destroy();
  }
}, 120_000);

it('guards producer parameters and replays distinct median and central-lower geometry', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createGraphFixture(device);
  try {
    const scene = nonNestedVectorScene();
    const grid = {...contourGrid(scene.width, scene.height), affine: [1, 0, 0, 0, 1, 0] as const};
    const raster = addRasterBoxplot(fixture, grid, scene);
    const polygon = () => createPolygonDestination(fixture.view, 1, 1, 5);
    const output = {
      median: polygon(),
      centralLower: polygon(),
      centralUpper: polygon(),
      nonOutlierLower: polygon(),
      nonOutlierUpper: polygon()
    };
    expect(() =>
      addContourBoxplotVectorRecipe(fixture.graph, {
        grid,
        input: raster.boxplot,
        output: {...output, median: {...output.median, polygonArea: raster.parameters}}
      })
    ).toThrow(/output\.median\.polygonArea conflicts with source\.parameters/);
    const recipe = addContourBoxplotVectorRecipe(fixture.graph, {
      grid,
      input: raster.boxplot,
      output
    });
    const compiled = fixture.graph.compile();
    try {
      // The parameter buffer was initialized once. Both submissions use exactly those words.
      for (let submission = 0; submission < 2; submission++) {
        submitGraph(device, compiled);
        expect(await fixture.readWords(raster.parameters)).toEqual([0, 0]);
        expect(await fixture.readWords(raster.output.median)).toEqual([1, 1, 0]);
        expect(await fixture.readWords(raster.output.centralLower)).toEqual([0, 1, 0]);
        expect(await fixture.readWords(raster.output.centralUpper)).toEqual([1, 1, 1]);
        expect(await fixture.readWords(raster.output.nonOutlierLower)).toEqual([0, 1, 0]);
        expect(await fixture.readWords(raster.output.nonOutlierUpper)).toEqual([1, 1, 1]);
        const median = await readPolygon(fixture, recipe.outputs.polygons.median);
        const centralLower = await readPolygon(fixture, recipe.outputs.polygons.centralLower);
        expectExactMembership(grid, recipe.localOrigin, [1, 1, 0], median);
        expectExactMembership(grid, recipe.localOrigin, [0, 1, 0], centralLower);
      }
    } finally {
      compiled.destroy();
    }
  } finally {
    fixture.destroy();
  }
}, 120_000);
