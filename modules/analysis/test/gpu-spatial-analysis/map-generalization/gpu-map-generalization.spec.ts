// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  GPUParameterBuffer,
  importGraphBuffer
} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  GPUMapGeneralization,
  type GPUMapGeneralizationMode
} from '../../../src/gpu-spatial-analysis/map-generalization/gpu-map-generalization';
import {
  getGPUMapGeneralizationParameterValues,
  GPU_MAP_GENERALIZATION_PARAMETER_LENGTH,
  type GPUMapGeneralizationParameters
} from '../../../src/gpu-spatial-analysis/map-generalization/map-generalization-parameters';
import {
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  BUILDING_GROUPS,
  CANCELLATION_TRIANGLE,
  CENTROID_TRAPEZOID,
  CHAIN,
  COLLAPSE_FEATURES,
  GREEDY_SHORTFALL,
  INTERIOR_NEIGHBOUR,
  SHARED_EDGE,
  generalizeOnCPU,
  rectangle,
  type Point,
  type Ring
} from './map-generalization-oracle';

type Frame = {
  settings: GPUMapGeneralizationParameters | Float32Array;
  positions?: Float32Array;
  offsets?: Uint32Array;
};
type Result = ReturnType<typeof generalizeOnCPU>;

async function runFrames(
  rings: readonly Ring[],
  mode: GPUMapGeneralizationMode,
  frames: readonly Frame[]
): Promise<Result[]> {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  const featureCount = rings.length;
  const positions = new Float32Array(rings.flatMap(ring => ring.flat()));
  const offsets = new Uint32Array(featureCount + 1);
  for (const [row, ring] of rings.entries()) offsets[row + 1] = offsets[row] + ring.length;
  const vertexCount = positions.length / 2;
  const makeView = <Format extends 'float32x2' | 'uint32'>(
    id: string,
    format: Format,
    length: number
  ) => {
    const buffer = createOutputBuffer(device, length * (format === 'float32x2' ? 2 : 1));
    buffers.push(buffer);
    return {buffer, view: importGraphBuffer(graph, id, buffer, format, length)};
  };
  const parameters = new GPUParameterBuffer(device, {
    id: 'map-generalization-parameters',
    format: 'float32',
    length: GPU_MAP_GENERALIZATION_PARAMETER_LENGTH
  });
  try {
    const inputPositions = makeView('input-positions', 'float32x2', vertexCount);
    const inputOffsets = makeView('input-offsets', 'uint32', featureCount + 1);
    const outputPositions = makeView('output-positions', 'float32x2', vertexCount);
    const geometryOffsets = makeView('geometry-offsets', 'uint32', featureCount + 1);
    const geometryTypes = makeView('geometry-types', 'uint32', featureCount);
    const sourceFeatureRows = makeView('source-feature-rows', 'uint32', featureCount);
    const representativeRows = makeView('representative-rows', 'uint32', featureCount);
    const count = makeView('count', 'uint32', 1);
    const requiredCount = makeView('required-count', 'uint32', 1);
    const overflow = makeView('overflow', 'uint32', 1);
    const invalidCount = makeView('invalid-count', 'uint32', 1);
    const unresolvedCount = makeView('unresolved-count', 'uint32', 1);
    const approximation = makeView('approximation', 'uint32', 1);
    const complete = makeView('complete', 'uint32', 1);
    graph.add(
      new GPUMapGeneralization({
        mode,
        parameters: parameters.importToGraph(graph),
        positions: inputPositions.view,
        ringOffsets: inputOffsets.view,
        output: {
          positions: outputPositions.view,
          geometryOffsets: geometryOffsets.view,
          geometryTypes: geometryTypes.view,
          sourceFeatureRows: sourceFeatureRows.view,
          representativeRows: representativeRows.view,
          status: {
            count: count.view,
            requiredCount: requiredCount.view,
            overflow: overflow.view,
            invalidCount: invalidCount.view,
            unresolvedCount: unresolvedCount.view,
            approximation: approximation.view,
            complete: complete.view
          }
        }
      })
    );
    const compiled = graph.compile();
    try {
      const results: Result[] = [];
      const readScalar = async ({buffer}: {buffer: Buffer}) => (await readUint32(buffer, 1))[0];
      const statusBuffers = [
        count,
        requiredCount,
        overflow,
        invalidCount,
        unresolvedCount,
        approximation,
        complete
      ];
      const statusSentinel = new Uint32Array([0xffffffff]);
      for (const frame of frames) {
        inputPositions.buffer.write(frame.positions ?? positions);
        inputOffsets.buffer.write(frame.offsets ?? offsets);
        parameters.write(
          frame.settings instanceof Float32Array
            ? frame.settings
            : getGPUMapGeneralizationParameterValues(frame.settings)
        );
        outputPositions.buffer.write(new Float32Array(vertexCount * 2).fill(-12345));
        geometryOffsets.buffer.write(new Uint32Array(featureCount + 1).fill(0xffffffff));
        for (const {buffer} of statusBuffers) buffer.write(statusSentinel);
        submitGraph(device, compiled, undefined);
        const published = await readScalar(count);
        expect(published).toBeLessThanOrEqual(featureCount);
        const allOffsets = await readUint32(geometryOffsets.buffer, featureCount + 1);
        const totalVertices = allOffsets[published];
        expect(totalVertices).toBeLessThanOrEqual(vertexCount);
        expect(allOffsets.slice(published + 1)).toEqual(
          Array.from({length: featureCount - published}, () => 0xffffffff)
        );
        const allPositions = await readFloat32(outputPositions.buffer, vertexCount * 2);
        expect(allPositions.slice(totalVertices * 2)).toEqual(
          Array.from({length: (vertexCount - totalVertices) * 2}, () => -12345)
        );
        results.push({
          positions: allPositions.slice(0, totalVertices * 2),
          geometryOffsets: allOffsets.slice(0, published + 1),
          geometryTypes: published ? await readUint32(geometryTypes.buffer, published) : [],
          sourceFeatureRows: published ? await readUint32(sourceFeatureRows.buffer, published) : [],
          representativeRows: await readUint32(representativeRows.buffer, featureCount),
          status: {
            count: published,
            requiredCount: await readScalar(requiredCount),
            overflow: await readScalar(overflow),
            invalidCount: await readScalar(invalidCount),
            unresolvedCount: await readScalar(unresolvedCount),
            approximation: await readScalar(approximation),
            complete: await readScalar(complete)
          }
        });
      }
      return results;
    } finally {
      compiled.destroy();
    }
  } finally {
    parameters.destroy();
    for (const buffer of buffers) buffer.destroy();
  }
}

function expectResult(actual: Result, expected: Result): void {
  const {positions, ...other} = actual;
  const {positions: reference, ...expectedOther} = expected;
  expect(other).toEqual(expectedOther);
  expect(positions).toHaveLength(reference.length);
  for (const [index, value] of positions.entries()) {
    expect(Number.isFinite(value)).toBe(true);
    expect(Math.abs(value - reference[index])).toBeLessThan(0.0001);
  }
}

it('typifies across grid cells and reports an exact-threshold separation shortfall on replay', async () => {
  const balanced = {targetScale: 1, targetFeatureCount: 2};
  const constrained = {targetScale: 2, targetFeatureCount: 4, minimumSeparation: 0.5};
  const [first, second, replay] = await runFrames(BUILDING_GROUPS, 'typification', [
    {settings: balanced},
    {settings: constrained},
    {settings: balanced}
  ]);
  expectResult(first, generalizeOnCPU(BUILDING_GROUPS, 'typification', balanced));
  expectResult(second, generalizeOnCPU(BUILDING_GROUPS, 'typification', constrained));
  expectResult(replay, first);
});

it('reports a greedy shortfall although the outer buildings satisfy separation', async () => {
  const settings = {targetScale: 1, targetFeatureCount: 2, minimumSeparation: 4};
  const [result] = await runFrames(GREEDY_SHORTFALL, 'typification', [{settings}]);
  expectResult(result, generalizeOnCPU(GREEDY_SHORTFALL, 'typification', settings));
  expect(result.sourceFeatureRows).toEqual([1]);
  expect(result.status).toMatchObject({
    count: 1,
    requiredCount: 1,
    unresolvedCount: 1,
    complete: 0
  });
});

it('vetoes a gap equal to the once-rounded product of scale and separation', async () => {
  const gap = 1 + 2 ** -23;
  const rings = [rectangle(-2, 0, 0, 2), rectangle(gap, 0, 3, 2)];
  const halfway = 1 + 2 ** -24;
  const equality = {targetScale: halfway, targetFeatureCount: 2, minimumSeparation: halfway};
  const below = {...equality, targetScale: 1};
  const [blocked, allowed] = await runFrames(rings, 'typification', [
    {settings: equality},
    {settings: below}
  ]);
  expect(blocked.status).toMatchObject({
    count: 1,
    requiredCount: 1,
    unresolvedCount: 1,
    complete: 0
  });
  expect(allowed.status).toMatchObject({
    count: 2,
    requiredCount: 2,
    unresolvedCount: 0,
    complete: 1
  });
});

it('aggregates across transitive neighbours and vetoes a hull that would enclose another polygon', async () => {
  const settings = {targetScale: 2, aggregationDistance: 0.5};
  for (const rings of [CHAIN, INTERIOR_NEIGHBOUR]) {
    const [result] = await runFrames(rings, 'aggregation', [{settings}]);
    expectResult(result, generalizeOnCPU(rings, 'aggregation', settings));
  }
});

it('connects a chain through row 31 and refreshes component labels after a threshold change', async () => {
  const rings = Array.from({length: 32}, (_, row) => rectangle(row * 3, 0, row * 3 + 2, 2));
  const settings = {targetScale: 1, aggregationDistance: 1};
  const separatedSettings = {...settings, aggregationDistance: 0};
  const [result, separated, restored] = await runFrames(rings, 'aggregation', [
    {settings},
    {settings: separatedSettings},
    {settings}
  ]);
  expectResult(result, generalizeOnCPU(rings, 'aggregation', settings));
  expect(result.status.count).toBe(1);
  expect(result.positions).toEqual([0, 0, 95, 0, 95, 2, 0, 2]);
  expectResult(separated, generalizeOnCPU(rings, 'aggregation', separatedSettings));
  expectResult(restored, result);
});

it('collapses small and narrow features and restores the original polygon when a neighbour vetoes a line', async () => {
  const free = {targetScale: 2, minimumArea: 1, minimumWidth: 1.5};
  const constrained = {...free, minimumSeparation: 1};
  const [first, second] = await runFrames(COLLAPSE_FEATURES, 'collapse', [
    {settings: free},
    {settings: constrained}
  ]);
  expectResult(first, generalizeOnCPU(COLLAPSE_FEATURES, 'collapse', free));
  expectResult(second, generalizeOnCPU(COLLAPSE_FEATURES, 'collapse', constrained));
});

it.each([
  ['cancellation triangle', CANCELLATION_TRIANGLE, [16389, 16387]],
  ['trapezoid', CENTROID_TRAPEZOID, [14 / 9, 8 / 9]]
] as const)('publishes the hand-derived area centroid for the %s', async (_name, ring, point) => {
  const settings = {targetScale: 1, minimumArea: 10};
  const [result] = await runFrames([ring], 'collapse', [{settings}]);
  expectResult(result, {
    positions: [...point],
    geometryOffsets: [0, 1],
    geometryTypes: [1],
    sourceFeatureRows: [0],
    representativeRows: [0],
    status: {
      count: 1,
      requiredCount: 1,
      overflow: 0,
      invalidCount: 0,
      unresolvedCount: 0,
      approximation: 1,
      complete: 1
    }
  });
});

it('retains both polygons when a proposed centroid would erase a shared edge', async () => {
  const settings = {targetScale: 1, minimumArea: 2};
  const [result] = await runFrames(SHARED_EDGE, 'collapse', [{settings}]);
  expectResult(result, {
    positions: [0, 0, 1, 0, 1, 1, 0, 1, 1, 0, 3, 0, 3, 2, 1, 2],
    geometryOffsets: [0, 4, 8],
    geometryTypes: [3, 3],
    sourceFeatureRows: [0, 1],
    representativeRows: [0, 1],
    status: {
      count: 2,
      requiredCount: 2,
      overflow: 0,
      invalidCount: 0,
      unresolvedCount: 1,
      approximation: 1,
      complete: 0
    }
  });
});

it('chooses one canonical square arc across all cyclic shifts and both windings', async () => {
  const square = rectangle(0, 0, 2, 2);
  const settings = {targetScale: 1, minimumWidth: 3};
  const frames = square.flatMap((_, start) => {
    const shifted = [...square.slice(start), ...square.slice(0, start)];
    return [shifted, [...shifted].reverse()].map(ring => ({
      settings,
      positions: new Float32Array(ring.flat())
    }));
  });
  const results = await runFrames([square], 'collapse', frames);
  const expected = generalizeOnCPU([square], 'collapse', settings);
  expect(expected.positions).toEqual([0, 0, 1, 1]);
  for (const result of results) expectResult(result, expected);
});

it('reports a triangle below the measurable area limit as invalid', async () => {
  const side = 2 ** -51;
  const [result] = await runFrames(
    [
      [
        [0, 0],
        [side, 0],
        [0, side]
      ]
    ],
    'collapse',
    [{settings: {targetScale: 1, minimumArea: 1}}]
  );
  expectResult(result, {
    positions: [],
    geometryOffsets: [0],
    geometryTypes: [],
    sourceFeatureRows: [],
    representativeRows: [0xffffffff],
    status: {
      count: 0,
      requiredCount: 0,
      overflow: 0,
      invalidCount: 1,
      unresolvedCount: 0,
      approximation: 1,
      complete: 0
    }
  });
});

it('uses supporting-line width for a rotated rectangle with a large axis-aligned extent', async () => {
  const rotate = ([horizontal, vertical]: Point): Point => [
    (horizontal * 3 - vertical * 4) / 5,
    (horizontal * 4 + vertical * 3) / 5
  ];
  const aligned = rectangle(0, 0, 50, 10);
  const rotated = aligned.map(rotate).reverse();
  const settings = {targetScale: 1, minimumWidth: 15};
  const expected = generalizeOnCPU([aligned], 'collapse', settings);
  expected.positions = [...rotate([5, 5]), ...rotate([45, 5])];
  const [result] = await runFrames([rotated], 'collapse', [{settings}]);
  expectResult(result, expected);
});

it('clears completion on bad parameters, invalid polygons, and inconsistent offsets', async () => {
  const settings = {targetScale: 1, targetFeatureCount: 2};
  const badPositions = new Float32Array(BUILDING_GROUPS.flatMap(ring => ring.flat()));
  badPositions[0] = NaN;
  const [valid, invalidSettings, invalidRing, invalidOffsets, restored] = await runFrames(
    BUILDING_GROUPS,
    'typification',
    [
      {settings},
      {settings: new Float32Array([NaN, 0, 0, 0, 2])},
      {settings, positions: badPositions},
      {settings, offsets: new Uint32Array([0, 8, 4, 12, 16])},
      {settings}
    ]
  );
  expectResult(valid, generalizeOnCPU(BUILDING_GROUPS, 'typification', settings));
  const unchanged = generalizeOnCPU(BUILDING_GROUPS, 'collapse', {targetScale: 1});
  expectResult(invalidSettings, {...unchanged, status: {...unchanged.status, complete: 0}});
  expect(invalidRing.sourceFeatureRows).toEqual([1, 2, 3]);
  expect(invalidRing.representativeRows).toEqual([0xffffffff, 0, 1, 2]);
  expect(invalidRing.status).toMatchObject({
    count: 3,
    requiredCount: 3,
    overflow: 0,
    invalidCount: 1,
    complete: 0
  });
  expect(invalidOffsets.geometryOffsets).toEqual([0]);
  expect(invalidOffsets.representativeRows).toEqual(Array.from({length: 4}, () => 0xffffffff));
  expect(invalidOffsets.status).toMatchObject({
    count: 0,
    requiredCount: 0,
    overflow: 0,
    invalidCount: 4,
    complete: 0
  });
  expectResult(restored, valid);
});
