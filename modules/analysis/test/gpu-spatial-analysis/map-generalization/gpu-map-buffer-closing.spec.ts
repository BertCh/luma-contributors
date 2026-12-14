// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph, type GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {GPUParameterBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {GPUClosingBufferSurface} from '../../../src/gpu-spatial-analysis/map-generalization/gpu-closing-buffer-surface';
import {
  GPUMapBufferClosing,
  type GPUMapBufferClosingOutput
} from '../../../src/gpu-spatial-analysis/map-generalization/gpu-map-buffer-closing';
import {
  getGPUMapBufferClosingParameterValues,
  GPU_MAP_BUFFER_CLOSING_PARAMETER_LENGTH
} from '../../../src/gpu-spatial-analysis/map-generalization/map-buffer-closing-parameters';
import {GPU_OFFSET_CURVE_PARAMETER_LENGTH} from '../../../src/gpu-spatial-analysis/outline-geometry/index';
import {GPUBufferSurface} from '../../../src/gpu-spatial-analysis/polygon-buffer/index';
import {readFloat32, readUint32, submitGraph} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  createBufferGraph,
  createBufferResult,
  getPolygonsArea,
  isInsidePolygons,
  readResultPolygons
} from '../polygon-buffer/polygon-buffer-test-utils';
import {
  DETACHED_CLOSING_FEATURES,
  MAP_BUFFER_CLOSING_FIXTURES,
  ROTATED_SQUARE_HOLE_RINGS,
  ROTATED_SQUARE_RING,
  TRIANGULAR_HOLE_RINGS,
  referencePlanarClosing,
  type ClosingFixture
} from './map-buffer-closing-reference';

async function runSignedBuffer(
  BufferSurface: typeof GPUBufferSurface,
  rings: number[][],
  distances: number[]
) {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const buffers = createBufferGraph(device, graph);
  const parameters = new GPUParameterBuffer(device, {
    id: 'signed-buffer-parameters',
    format: 'float32',
    length: GPU_OFFSET_CURVE_PARAMETER_LENGTH
  });
  try {
    const result = createBufferResult(buffers, 'signed-buffer', 128, 8, 1024);
    const candidateOverflow = buffers.output('candidate-overflow', 'uint32', 1);
    const positions = Float32Array.from(rings.flat());
    const ringOffsets = [0];
    for (const ring of rings) ringOffsets.push(ringOffsets.at(-1)! + ring.length / 2);
    const offset = (name: string, values: number[]) =>
      buffers.input(name, Uint32Array.from(values), 'uint32', values.length);
    graph.add(
      new BufferSurface({
        geometry: {
          kind: 'polygons',
          positions: buffers.input('positions', positions, 'float32x2', positions.length / 2),
          featureOffsets: offset('features', [0, 1]),
          polygonOffsets: offset('polygons', [0, rings.length]),
          ringOffsets: offset('rings', ringOffsets)
        },
        parameters: parameters.importToGraph(graph),
        vertexTolerance: 2 ** -16,
        capacity: {intersections: 1024, nodedSegments: 1024},
        output: {
          ...result.output,
          status: {...result.output.status, candidateOverflow: candidateOverflow.view}
        }
      })
    );
    const compiled = graph.compile();
    try {
      const frames = [];
      for (const distance of distances) {
        parameters.write(Float32Array.of(distance, 5, 0, 0));
        submitGraph(device, compiled, undefined);
        expect(await readUint32(result.overflow, 1)).toEqual([0]);
        expect(await readUint32(candidateOverflow.buffer, 1)).toEqual([0]);
        frames.push(await readResultPolygons(result));
      }
      return frames;
    } finally {
      compiled.destroy();
    }
  } finally {
    parameters.destroy();
    for (const buffer of buffers.buffers) buffer.destroy();
  }
}

async function runClosing(
  fixture: Pick<ClosingFixture, 'features'>,
  {
    radii = [1],
    expandedRings = 8,
    outputRings = 8,
    contractionNodedSegments = 1024,
    pairCapacity = outputRings * fixture.features.length
  }: {
    radii?: number[];
    expandedRings?: number;
    outputRings?: number;
    contractionNodedSegments?: number;
    pairCapacity?: number;
  } = {}
) {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const buffers = createBufferGraph(device, graph);
  const parameters = new GPUParameterBuffer(device, {
    id: 'closing-radius',
    format: 'float32',
    length: GPU_MAP_BUFFER_CLOSING_PARAMETER_LENGTH
  });
  const makeStatus = <Field extends string>(prefix: string, fields: readonly Field[]) =>
    Object.fromEntries(
      fields.map(field => [field, buffers.output(`${prefix}-${field}`, 'uint32', 1)])
    ) as Record<Field, {buffer: Buffer; view: GraphDataView<'uint32'>}>;

  try {
    const positions: number[] = [];
    const ringOffsets = [0];
    const polygonOffsets = [0];
    const featureOffsets = [0];
    for (const feature of fixture.features) {
      for (const polygon of feature) {
        for (const ring of polygon) {
          positions.push(...ring);
          ringOffsets.push(positions.length / 2);
        }
        polygonOffsets.push(ringOffsets.length - 1);
      }
      featureOffsets.push(polygonOffsets.length - 1);
    }
    const offset = (name: string, values: number[]) =>
      buffers.input(name, Uint32Array.from(values), 'uint32', values.length);
    const outputVertices = buffers.output('closed-positions', 'float32x2', 128);
    const outputFeatureOffsets = buffers.output('closed-features', 'uint32', outputRings + 1);
    const outputPolygonOffsets = buffers.output('closed-polygons', 'uint32', outputRings + 1);
    const outputRingOffsets = buffers.output('closed-rings', 'uint32', outputRings + 1);
    const leftRows = buffers.output('closed-membership-left', 'uint32', pairCapacity);
    const rightRows = buffers.output('closed-membership-right', 'uint32', pairCapacity);
    const geometryStatus = makeStatus('geometry', [
      'count',
      'ringCount',
      'requiredRingCount',
      'overflow',
      'candidateOverflow',
      'unresolvedCount',
      'approximation',
      'complete'
    ] as const);
    const membershipStatus = makeStatus('membership', [
      'count',
      'requiredCount',
      'overflow',
      'candidateOverflow',
      'unresolvedCount',
      'complete'
    ] as const);
    const status = <Field extends string>(record: Record<Field, {view: GraphDataView<'uint32'>}>) =>
      Object.fromEntries(
        (Object.keys(record) as Field[]).map(field => [field, record[field].view])
      ) as Record<Field, GraphDataView<'uint32'>>;
    const output: GPUMapBufferClosingOutput = {
      geometry: {
        kind: 'polygons',
        positions: outputVertices.view,
        featureOffsets: outputFeatureOffsets.view,
        polygonOffsets: outputPolygonOffsets.view,
        ringOffsets: outputRingOffsets.view
      },
      membership: {
        leftRows: leftRows.view,
        rightRows: rightRows.view,
        status: status(membershipStatus)
      },
      status: status(geometryStatus)
    };
    graph.add(
      new GPUMapBufferClosing({
        geometry: {
          kind: 'polygons',
          positions: buffers.input(
            'input-positions',
            Float32Array.from(positions),
            'float32x2',
            positions.length / 2
          ),
          featureOffsets: offset('input-features', featureOffsets),
          polygonOffsets: offset('input-polygons', polygonOffsets),
          ringOffsets: offset('input-rings', ringOffsets)
        },
        parameters: parameters.importToGraph(graph),
        vertexTolerance: 2 ** -16,
        capacity: {
          expansion: {
            vertices: 128,
            rings: expandedRings,
            intersections: 1024,
            nodedSegments: 1024
          },
          contraction: {intersections: 1024, nodedSegments: contractionNodedSegments}
        },
        output
      })
    );
    const compiled = graph.compile();
    try {
      const readStatus = async <Field extends string>(record: Record<Field, {buffer: Buffer}>) => {
        const values = await Promise.all(
          (Object.keys(record) as Field[]).map(
            async field => [field, (await readUint32(record[field].buffer, 1))[0]] as const
          )
        );
        return Object.fromEntries(values) as Record<Field, number>;
      };
      const frames = [];
      for (const radius of radii) {
        parameters.write(
          Number.isNaN(radius)
            ? Float32Array.of(radius)
            : getGPUMapBufferClosingParameterValues({radius})
        );
        submitGraph(device, compiled, undefined);
        const geometry = await readStatus(geometryStatus);
        const membership = await readStatus(membershipStatus);
        const polygons: number[][][] = [];
        if (geometry.complete && geometry.count) {
          const features = await readUint32(outputFeatureOffsets.buffer, geometry.count + 1);
          expect(features).toEqual(Array.from({length: geometry.count + 1}, (_, index) => index));
          const polygonRings = await readUint32(outputPolygonOffsets.buffer, geometry.count + 1);
          expect(polygonRings[geometry.count]).toBe(geometry.ringCount);
          const rings = await readUint32(outputRingOffsets.buffer, geometry.ringCount + 1);
          const vertices = await readFloat32(outputVertices.buffer, rings[geometry.ringCount] * 2);
          expect(vertices.every(Number.isFinite)).toBe(true);
          for (let polygon = 0; polygon < geometry.count; polygon++) {
            const outputPolygon: number[][] = [];
            for (let ring = polygonRings[polygon]; ring < polygonRings[polygon + 1]; ring++) {
              outputPolygon.push(vertices.slice(rings[ring] * 2, rings[ring + 1] * 2));
            }
            polygons.push(outputPolygon);
          }
        }
        const closedRows = membership.count
          ? await readUint32(leftRows.buffer, membership.count)
          : [];
        const sourceRows = membership.count
          ? await readUint32(rightRows.buffer, membership.count)
          : [];
        frames.push({
          geometry,
          membership,
          polygons,
          pairs: closedRows.map((row, index) => [row, sourceRows[index]])
        });
      }
      return frames;
    } finally {
      compiled.destroy();
    }
  } finally {
    parameters.destroy();
    for (const buffer of buffers.buffers) buffer.destroy();
  }
}

it.each(
  MAP_BUFFER_CLOSING_FIXTURES
)('matches planar closing and lineage on $name', async fixture => {
  const [result] = await runClosing(fixture);
  const reference = referencePlanarClosing(fixture.features, 1);
  const expectedPairCount = fixture.components.reduce(
    (sum, component) => sum + component.sources.length,
    0
  );
  expect(result.geometry).toMatchObject({
    count: fixture.components.length,
    overflow: 0,
    candidateOverflow: 0,
    unresolvedCount: 0,
    approximation: 1,
    complete: 1
  });
  expect(result.geometry.requiredRingCount).toBe(result.geometry.ringCount);
  expect(result.membership).toEqual({
    count: expectedPairCount,
    requiredCount: expectedPairCount,
    overflow: 0,
    candidateOverflow: 0,
    unresolvedCount: 0,
    complete: 1
  });
  // Allows 1/32-unit oracle sampling error and eight chords per quarter-circle on the GPU.
  expect(Math.abs(getPolygonsArea(result.polygons) - reference.area)).toBeLessThan(0.3);
  const identifiedRows = new Set<number>();
  const expectedPairs: number[][] = [];
  for (const {point, sources} of fixture.components) {
    expect(reference.contains(...point)).toBe(true);
    const matchingRows = result.polygons.flatMap((polygon, row) =>
      isInsidePolygons(...point, [polygon]) ? [row] : []
    );
    expect(matchingRows).toHaveLength(1);
    const [row] = matchingRows;
    identifiedRows.add(row);
    for (const source of sources) expectedPairs.push([row, source]);
  }
  expect(identifiedRows.size).toBe(fixture.components.length);
  expectedPairs.sort((first, second) => first[0] - second[0] || first[1] - second[1]);
  expect(result.pairs).toEqual(expectedPairs);
  for (const point of fixture.outside) {
    expect(isInsidePolygons(...point, result.polygons)).toBe(reference.contains(...point));
  }
  if (fixture.ringCounts) {
    expect(result.polygons.map(polygon => polygon.length).sort()).toEqual(fixture.ringCounts);
  }
});

it('withholds the lineage certificate when closing creates a detached polygon', async () => {
  const [result] = await runClosing({features: DETACHED_CLOSING_FEATURES});
  expect(referencePlanarClosing(DETACHED_CLOSING_FEATURES, 1).contains(0, 0)).toBe(true);
  expect(result.geometry).toMatchObject({complete: 1, candidateOverflow: 0, overflow: 0});
  const centralRow = result.polygons.findIndex(polygon => isInsidePolygons(0, 0, [polygon]));
  expect(centralRow).toBeGreaterThanOrEqual(0);
  const matched = new Set(result.pairs.map(([row]) => row));
  expect(matched.has(centralRow)).toBe(false);
  expect(matched.size).toBeGreaterThan(0);
  expect(result.membership).toMatchObject({
    complete: 0,
    candidateOverflow: 0,
    overflow: 0,
    unresolvedCount: result.geometry.count - matched.size
  });
});

it('erodes a rotated square shell on either side of its inradius', async () => {
  const [retained, collapsed] = await runSignedBuffer(
    GPUClosingBufferSurface,
    [ROTATED_SQUARE_RING],
    [-1.25, -1.75]
  );
  expect(retained).toHaveLength(1);
  expect(retained[0]).toHaveLength(1);
  expect(isInsidePolygons(0, 0, retained)).toBe(true);
  // Erosion shifts each of |x + y| = 2 and |x - y| = 2 by distance * sqrt(2).
  const expectedArea = 4 * (Math.SQRT2 - 1.25) ** 2;
  expect(getPolygonsArea(retained)).toBeCloseTo(expectedArea, 4);
  expect(collapsed).toEqual([]);
});

it('detects an empty convex inset when no two support lines are parallel', async () => {
  const pentagon = Array.from({length: 5}, (_, index) => {
    const angle = (index * 2 * Math.PI) / 5;
    return [2 * Math.cos(angle), 2 * Math.sin(angle)];
  }).flat();
  const [retained, collapsed] = await runSignedBuffer(
    GPUClosingBufferSurface,
    [pentagon],
    [-1.5, -1.75]
  );
  const inradius = 2 * Math.cos(Math.PI / 5);
  const expectedArea = 10 * Math.sin((2 * Math.PI) / 5) * (1 - 1.5 / inradius) ** 2;
  expect(retained).toHaveLength(1);
  expect(getPolygonsArea(retained)).toBeCloseTo(expectedArea, 4);
  expect(collapsed).toEqual([]);
});

it('closes a rotated square hole only past its inradius', async () => {
  const fixture = {features: [[ROTATED_SQUARE_HOLE_RINGS]]};
  const [retained, collapsed] = await runClosing(fixture, {radii: [1.25, 1.75]});
  expect(retained.geometry).toMatchObject({count: 1, ringCount: 2, complete: 1});
  expect(retained.polygons[0]).toHaveLength(2);
  expect(isInsidePolygons(0, 0, retained.polygons)).toBe(false);
  expect(referencePlanarClosing(fixture.features, 1.25).contains(0, 0)).toBe(false);
  expect(collapsed.geometry).toMatchObject({count: 1, ringCount: 1, complete: 1});
  expect(collapsed.polygons[0]).toHaveLength(1);
  expect(isInsidePolygons(0, 0, collapsed.polygons)).toBe(true);
  expect(referencePlanarClosing(fixture.features, 1.75).contains(0, 0)).toBe(true);
});

it('preserves the scalar buffer’s base-commit result for the triangular hole', async () => {
  const [polygons] = await runSignedBuffer(GPUBufferSurface, TRIANGULAR_HOLE_RINGS, [1]);
  expect(polygons).toHaveLength(1);
  expect(polygons[0]).toHaveLength(2);
  // The base envelope-only check leaves the reflected triangle. The shifted supporting
  // lines x = 1, y = 1, and x + y = 3 - sqrt(2) give its area independently of the GPU.
  const reflectedHoleArea = (Math.SQRT2 - 1) ** 2 / 2;
  expect(getPolygonsArea([[polygons[0][1]]])).toBeCloseTo(reflectedHoleArea, 4);
  expect(isInsidePolygons(0.8, 0.8, polygons)).toBe(false);
});

it('rewrites status and uses a new radius when the same graph replays', async () => {
  const fixture = MAP_BUFFER_CLOSING_FIXTURES.find(
    candidate => candidate.name === 'bridge across a narrow gap'
  )!;
  const [merged, invalid, separated, replay] = await runClosing(fixture, {
    radii: [1, NaN, 0.25, 1]
  });
  expect(merged.geometry).toMatchObject({count: 1, unresolvedCount: 0, complete: 1});
  expect(merged.membership).toMatchObject({count: 2, complete: 1});
  expect(invalid.geometry).toMatchObject({count: 0, unresolvedCount: 1, complete: 0});
  expect(invalid.membership).toMatchObject({count: 0, candidateOverflow: 1, complete: 0});
  expect(separated.geometry).toMatchObject({count: 2, unresolvedCount: 0, complete: 1});
  expect(separated.membership).toMatchObject({count: 2, candidateOverflow: 0, complete: 1});
  expect(isInsidePolygons(4.5, 3, separated.polygons)).toBe(
    referencePlanarClosing(fixture.features, 0.25).contains(4.5, 3)
  );
  expect(replay).toEqual(merged);
});

it('replays a fixed expansion ring capacity from overflow to a complete result', async () => {
  const fixture = MAP_BUFFER_CLOSING_FIXTURES.find(
    candidate => candidate.name === 'bridge across a narrow gap'
  )!;
  const [overflow, fit, overflowAgain, fitAgain] = await runClosing(fixture, {
    expandedRings: 1,
    radii: [0.25, 1, 0.25, 1]
  });
  expect(overflow.geometry).toMatchObject({
    count: 0,
    ringCount: 0,
    candidateOverflow: 1,
    overflow: 0,
    complete: 0
  });
  expect(overflow.membership).toMatchObject({
    count: 0,
    requiredCount: 0,
    candidateOverflow: 1,
    complete: 0
  });
  expect(overflow.pairs).toEqual([]);
  expect(fit.geometry).toMatchObject({
    count: 1,
    ringCount: 1,
    requiredRingCount: 1,
    candidateOverflow: 0,
    overflow: 0,
    complete: 1
  });
  expect(fit.membership).toEqual({
    count: 2,
    requiredCount: 2,
    candidateOverflow: 0,
    overflow: 0,
    unresolvedCount: 0,
    complete: 1
  });
  expect(fit.pairs).toEqual([
    [0, 0],
    [0, 1]
  ]);
  expect(overflowAgain).toEqual(overflow);
  expect(fitAgain).toEqual(fit);
});

it('reports contraction noding loss separately from final storage overflow', async () => {
  const fixture = {features: MAP_BUFFER_CLOSING_FIXTURES[0].features.slice(0, 1)};
  const [complete] = await runClosing(fixture);
  const [limited] = await runClosing(fixture, {contractionNodedSegments: 1});
  expect(complete.geometry).toMatchObject({
    count: 1,
    overflow: 0,
    candidateOverflow: 0,
    complete: 1
  });
  expect(limited.geometry).toMatchObject({overflow: 0, candidateOverflow: 1, complete: 0});
  expect(limited.membership).toMatchObject({count: 0, candidateOverflow: 1, complete: 0});
});

it('propagates expansion loss, final ring loss, and membership truncation to the right certificates', async () => {
  const separated = MAP_BUFFER_CLOSING_FIXTURES[0];
  const [expansionLoss] = await runClosing(separated, {expandedRings: 1});
  expect(expansionLoss.geometry).toMatchObject({
    count: 0,
    candidateOverflow: 1,
    overflow: 0,
    complete: 0
  });
  expect(expansionLoss.membership).toMatchObject({count: 0, candidateOverflow: 1, complete: 0});

  const [ringLoss] = await runClosing(separated, {outputRings: 1});
  expect(ringLoss.geometry).toMatchObject({requiredRingCount: 2, overflow: 1, complete: 0});
  expect(ringLoss.membership).toMatchObject({count: 0, candidateOverflow: 1, complete: 0});

  const [pairLoss] = await runClosing(MAP_BUFFER_CLOSING_FIXTURES[1], {pairCapacity: 1});
  expect(pairLoss.geometry).toMatchObject({
    count: 1,
    candidateOverflow: 0,
    overflow: 0,
    complete: 1
  });
  expect(pairLoss.membership).toMatchObject({
    count: 1,
    requiredCount: 2,
    overflow: 1,
    candidateOverflow: 0,
    complete: 0
  });
  expect(pairLoss.pairs).toEqual([[0, 0]]);
});
