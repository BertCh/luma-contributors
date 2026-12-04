// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {
  GPUSplatMeasurement,
  type GPUSplatMeasurementPagedProps
} from '../../../src/splat-analysis/measurement/index';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {makeSpatialFixture, readFloats, readIntegers} from '../../spatial-test-utils';
import {
  makePagedReferenceRows,
  PAGED_GRID,
  PAGED_ISOVALUE,
  PAGED_QUERIES,
  PAGED_SCALE,
  referencePagedArea,
  referencePagedComparison,
  referencePagedPointDistance,
  referencePagedSignedField,
  referencePagedStrip
} from './paged-splat-measurement-reference';
import type {Point3} from './splat-measurement-reference';

type Fixture = ReturnType<typeof makeSpatialFixture>;
type Gaussian = {
  centre: Point3;
  opacity: number;
  semanticId: number;
  scales?: Point3;
  rotation?: readonly [number, number, number, number];
};

const TOLERANCE = 3e-5;
const GUARD = 251;
const MASK_OFFSET = 12;
const WORD_OFFSET = 8;

function uploadScene(fixture: Fixture, rows: readonly Gaussian[], mask?: readonly number[]) {
  const positions = fixture.view('float32x3', new Float32Array(rows.flatMap(row => row.centre)), 8);
  const scales = fixture.view(
    'float32x3',
    new Float32Array(rows.flatMap(row => row.scales ?? PAGED_SCALE)),
    4
  );
  const rotations = fixture.view(
    'float32',
    new Float32Array(rows.flatMap(row => row.rotation ?? [1, 0, 0, 0])),
    16
  );
  const semanticIds = fixture.view('uint32', new Uint32Array(rows.map(row => row.semanticId)), 4);
  const sceneMask = mask && fixture.view('uint32', new Uint32Array(mask), 8);
  const scene = {
    positions: positions.view,
    scales: scales.view,
    rotations: fixture.graph.createDataView(rotations.view.buffer, {
      format: 'float32x4',
      length: rows.length,
      byteOffset: 16
    }),
    opacities: fixture.view('float32', new Float32Array(rows.map(row => row.opacity)), 4).view,
    semanticIds: semanticIds.view,
    mask: sceneMask?.view
  };
  return {
    scene,
    semanticIds,
    writeGeometry(
      row: number,
      geometry: Required<Pick<Gaussian, 'centre' | 'scales' | 'rotation'>>
    ) {
      positions.buffer.write(new Float32Array(geometry.centre), 8 + 12 * row);
      scales.buffer.write(new Float32Array(geometry.scales), 4 + 12 * row);
      rotations.buffer.write(new Float32Array(geometry.rotation), 16 + 16 * row);
    },
    writeSceneMask(values: readonly number[]) {
      if (!sceneMask) throw new Error('The test scene needs a live scene mask');
      sceneMask.buffer.write(new Uint32Array(values), 8);
    }
  };
}

function uploadPage(
  fixture: Fixture,
  rows: readonly Gaussian[],
  ownership: readonly number[],
  mask?: readonly number[]
) {
  const uploaded = uploadScene(fixture, rows, mask);
  const owner = fixture.view('uint32', new Uint32Array(ownership), MASK_OFFSET);
  return {...uploaded, page: {scene: uploaded.scene, ownershipMask: owner.view}, owner};
}

function makeProducts(fixture: Fixture) {
  const scalar = () => fixture.view('float32', new Float32Array([GUARD]));
  const word = () => fixture.view('uint32', new Uint32Array([GUARD]));
  const area = scalar();
  const distancePort = (length: number) => {
    const data = fixture.view('float32', new Float32Array(length + 1).fill(GUARD), WORD_OFFSET);
    const flags = fixture.view('uint32', new Uint32Array(length + 1).fill(GUARD), WORD_OFFSET);
    return {
      data,
      flags,
      output: {
        distance: fixture.graph.createDataView(data.view.buffer, {
          format: 'float32',
          length,
          byteOffset: WORD_OFFSET
        }),
        validity: fixture.graph.createDataView(flags.view.buffer, {
          format: 'uint32',
          length,
          byteOffset: WORD_OFFSET
        })
      }
    };
  };
  const queries = distancePort(PAGED_QUERIES.length);
  const field = distancePort(16);
  const comparison = distancePort(1);
  const status = {
    invalidCount: word(),
    candidateOverflow: word(),
    unresolvedCount: word(),
    approximation: word(),
    complete: word(),
    invalidParameters: word()
  };
  const statuses = Object.values(status);
  return {
    area,
    queries,
    field,
    comparison,
    output: {
      surfaceArea: area.view,
      queries: queries.output,
      signedDistanceField: field.output,
      comparison: comparison.output,
      status: {
        invalidCount: status.invalidCount.view,
        candidateOverflow: status.candidateOverflow.view,
        unresolvedCount: status.unresolvedCount.view,
        approximation: status.approximation.view,
        complete: status.complete.view,
        invalidParameters: status.invalidParameters.view
      }
    },
    async words() {
      return Promise.all([
        readIntegers(area.buffer),
        ...[queries, field, comparison].flatMap(({data, flags}) => [
          readIntegers(data.buffer, WORD_OFFSET),
          readIntegers(flags.buffer, WORD_OFFSET)
        ]),
        ...statuses.map(({buffer}) => readIntegers(buffer))
      ]);
    },
    async statusWords() {
      return (await Promise.all(statuses.map(({buffer}) => readIntegers(buffer)))).flat();
    }
  };
}

async function expectDistances(
  port: ReturnType<typeof makeProducts>['queries'],
  expected: readonly number[]
) {
  const actual = await readFloats(port.data.buffer, WORD_OFFSET);
  expect(actual.at(-1)).toBe(GUARD);
  expect(await readIntegers(port.flags.buffer, WORD_OFFSET)).toEqual([
    ...expected.map(value => Number(Number.isFinite(value))),
    GUARD
  ]);
  expected.forEach((value, index) => {
    if (Number.isNaN(value)) expect(actual[index]).toBeNaN();
    else expect(Math.abs(actual[index] - value), `distance row ${index}`).toBeLessThan(TOLERANCE);
  });
}

it('measures cross-page halos and one finest-level surface, matching packed output words', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    // Both finest-level Gaussians share a semantic class. That class cannot identify duplicates.
    const primaryRows = makePagedReferenceRows(0.45);
    const secondaryRows = makePagedReferenceRows(0.42);
    const first = {...primaryRows[0], semanticId: 17};
    // A half-turn about (1, 1, 0) swaps the two horizontal axes and flips z.
    const second = {
      ...primaryRows[1],
      scales: [1, 1.0625, 0.5],
      rotation: [0, 1, 1, 0],
      semanticId: 17
    } as const;
    const parent = {centre: [2, 1, 0.5], opacity: 0.96, semanticId: 17} as const;
    const filtered = {centre: [0.5, 1, 0.5], opacity: 1, semanticId: 99} as const;
    const invalid = {...first, opacity: NaN, semanticId: 0xffffffff};
    const left = uploadPage(fixture, [first, second, parent], [2, 0, 0]);
    const right = uploadPage(
      fixture,
      [first, second, filtered, invalid],
      [0, 4, 2, 1],
      [8, 8, 0, 1]
    );
    const empty = uploadPage(fixture, [], []);
    const packed = uploadPage(
      fixture,
      [first, second, invalid, filtered, second, parent, first],
      [2, 2, 2, 2, 0, 0, 0],
      [8, 8, 8, 0, 0, 0, 0]
    );
    const lowerFirst = {...first, opacity: 0.42};
    const lowerSecond = {...second, opacity: 0.42};
    const lower = uploadPage(fixture, [lowerFirst, lowerSecond, lowerSecond], [1, 1, 0], [1, 1, 0]);
    const lowerLeft = uploadPage(fixture, [lowerFirst, lowerSecond], [1, 0]);
    const lowerRight = uploadPage(fixture, [lowerSecond], [1]);
    const referenceProducts = makeProducts(fixture);
    const pageProducts = makeProducts(fixture);
    const singleProducts = makeProducts(fixture);
    const settings = {
      grid: PAGED_GRID,
      isovalue: PAGED_ISOVALUE,
      queries: {
        kind: 'point',
        positions: fixture.view('float32x3', new Float32Array(PAGED_QUERIES.flat())).view
      }
    } as const;
    const addMeasurement = (
      id: string,
      scene: GPUSplatMeasurementPagedProps['scene'],
      comparisonScene: GPUSplatMeasurementPagedProps['comparisonScene'],
      {output}: ReturnType<typeof makeProducts>
    ) =>
      fixture.graph.add(new GPUSplatMeasurement({...settings, id, scene, comparisonScene, output}));

    addMeasurement('packed', packed.scene, lower.scene, referenceProducts);
    addMeasurement(
      'paged',
      {pages: [left.page, empty.page, right.page]},
      {pages: [lowerLeft.page, lowerRight.page]},
      pageProducts
    );
    addMeasurement('single', {pages: [packed.page]}, {pages: [lower.page]}, singleProducts);
    await fixture.run();

    const strip = referencePagedStrip(primaryRows);
    const [area] = await readFloats(pageProducts.area.buffer);
    expect(Math.abs(area - referencePagedArea(strip))).toBeLessThan(TOLERANCE);
    await expectDistances(
      pageProducts.queries,
      PAGED_QUERIES.map(point => referencePagedPointDistance(point, strip))
    );
    await expectDistances(pageProducts.field, referencePagedSignedField(strip));
    const lowerStrip = referencePagedStrip(secondaryRows);
    await expectDistances(pageProducts.comparison, [referencePagedComparison(strip, lowerStrip)]);
    expect(await pageProducts.statusWords()).toEqual([1, 0, 0, 1, 1, 0]);

    const packedWords = await referenceProducts.words();
    expect(await pageProducts.words()).toEqual(packedWords);
    expect(await singleProducts.words()).toEqual(packedWords);

    // Transfer each finest-level row to its halo copy and exclude the invalid row. Both
    // surviving rows now have ownership and scene masks with disjoint bit patterns where present.
    left.owner.buffer.write(new Uint32Array([0, 4, 0]), MASK_OFFSET);
    right.owner.buffer.write(new Uint32Array([2, 0, 2, 0]), MASK_OFFSET);
    packed.writeSceneMask([8, 8, 0, 0, 0, 0, 0]);
    await fixture.run();
    const replayWords = await referenceProducts.words();
    expect(await pageProducts.words()).toEqual(replayWords);
    expect(await singleProducts.words()).toEqual(replayWords);
    expect(await pageProducts.statusWords()).toEqual([0, 0, 0, 1, 1, 0]);

    // The second Gaussian now belongs to the left page at row 1. Change all its geometry
    // columns while retaining the same masks, and update the corresponding packed row.
    const moved = {
      centre: [2.5, 1, 0.625],
      scales: [1.25, 1, 0.5],
      rotation: [1, 0, 0, 0]
    } as const;
    left.writeGeometry(1, moved);
    packed.writeGeometry(1, moved);
    await fixture.run();
    const movedRow = {centre: moved.centre, worldScales: moved.scales, opacity: second.opacity};
    const movedStrip = referencePagedStrip([primaryRows[0], movedRow]);
    const movedQueries = PAGED_QUERIES.map(point => referencePagedPointDistance(point, movedStrip));
    await expectDistances(pageProducts.queries, movedQueries);
    const geometryWords = await referenceProducts.words();
    expect(await pageProducts.words()).toEqual(geometryWords);
    expect(await singleProducts.words()).toEqual(geometryWords);
    const currentGeometryQuery = (
      await readFloats(pageProducts.queries.data.buffer, WORD_OFFSET)
    )[1];
    expect(
      Math.abs(currentGeometryQuery - referencePagedPointDistance(PAGED_QUERIES[1], strip))
    ).toBeGreaterThan(1e-3);

    // The ownership and geometry stay live while scene.mask enables the third Gaussian.
    right.writeSceneMask([8, 8, 8, 1]);
    packed.writeSceneMask([8, 8, 0, 8, 0, 0, 0]);
    await fixture.run();
    const expandedStrip = referencePagedStrip([
      primaryRows[0],
      movedRow,
      {centre: filtered.centre, worldScales: PAGED_SCALE, opacity: filtered.opacity}
    ]);
    await expectDistances(
      pageProducts.queries,
      PAGED_QUERIES.map(point => referencePagedPointDistance(point, expandedStrip))
    );
    const maskWords = await referenceProducts.words();
    expect(await pageProducts.words()).toEqual(maskWords);
    expect(await singleProducts.words()).toEqual(maskWords);
    const currentMaskQuery = (await readFloats(pageProducts.queries.data.buffer, WORD_OFFSET))[0];
    expect(Math.abs(currentMaskQuery - movedQueries[0])).toBeGreaterThan(1e-3);

    left.owner.buffer.write(new Uint32Array([0, 0, 0]), MASK_OFFSET);
    right.owner.buffer.write(new Uint32Array([0, 0, 0, 0]), MASK_OFFSET);
    await fixture.run();
    expect(await readFloats(pageProducts.area.buffer)).toEqual([0]);
    await expectDistances(pageProducts.queries, [NaN, NaN, NaN]);
    await expectDistances(pageProducts.field, Array<number>(16).fill(NaN));
    await expectDistances(pageProducts.comparison, [NaN]);
    expect(await pageProducts.statusWords()).toEqual([0, 0, 0, 1, 1, 0]);
    expect(await readIntegers(left.semanticIds.buffer, 4)).toEqual([17, 17, 17]);
    expect(await readIntegers(right.semanticIds.buffer, 4)).toEqual([17, 17, 99, 0xffffffff]);
  } finally {
    fixture.destroy();
  }
});

it('matches a capacity-equivalent packed scene at the rounding threshold of one sampled corner', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const centre = [0.5, 0.5, 0.5] as const;
    const scales = [0.25, 0.25, 0.25] as const;
    // Only the first sample is within support. At three rows the fixed-point unit is 2^-92,
    // so the exact integer sum lies above the float32 midpoint 1 + 2^-24. At four rows the
    // last term is half a unit and rounds to zero. The density then rounds down to 1.
    const rows = [1, 2 ** -24, 2 ** -92].map(opacity => ({centre, scales, opacity, semanticId: 7}));
    const compact = uploadScene(fixture, rows);
    const padded = uploadScene(fixture, [...rows, rows[0]], [1, 1, 1, 0]);
    const first = uploadPage(fixture, rows.slice(0, 2), [1, 1]);
    const last = uploadPage(fixture, [rows[2], rows[0]], [1, 0]);
    const addField = (id: string, scene: GPUSplatMeasurementPagedProps['scene']) => {
      const products = makeProducts(fixture);
      fixture.graph.add(
        new GPUSplatMeasurement({
          id,
          scene,
          grid: PAGED_GRID,
          isovalue: 1 + 2 ** -23,
          output: {signedDistanceField: products.field.output, status: products.output.status}
        })
      );
      return products;
    };
    const compactResult = addField('compact-threshold', compact.scene);
    const paddedResult = addField('padded-threshold', padded.scene);
    const pagedResult = addField('paged-threshold', {pages: [first.page, last.page]});
    await fixture.run();

    // Equality to the level makes the corner inside. Its triangle collapses to the corner,
    // so every compact-field result is the distance to that point.
    const cornerDistances = Array.from({length: 16}, (_, index) =>
      Math.hypot(index % 4, Math.floor(index / 4) % 2, Math.floor(index / 8))
    );
    await expectDistances(compactResult.field, cornerDistances);
    await expectDistances(pagedResult.field, Array<number>(16).fill(NaN));
    expect(await pagedResult.words()).toEqual(await paddedResult.words());
    expect(await pagedResult.statusWords()).toEqual([0, 0, 0, 1, 1, 0]);
  } finally {
    fixture.destroy();
  }
});
