// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {
  getGPUPointCloudGeoidParameterValues,
  GPU_POINT_CLOUD_GROUND_HEIGHT_STATUS as STATUS,
  GPUPointCloudGroundHeight,
  type GPUPointCloudGeoidCalibration
} from '../../../src/pointcloud-analysis/ground-interpolation/index';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {makeSpatialFixture, readFloats, readIntegers} from '../../spatial-test-utils';
import {
  DELAUNAY_GROUND,
  DELAUNAY_MASK,
  DELAUNAY_QUERIES,
  DELAUNAY_TRIANGLES,
  geoidReference,
  GEOID_GRID,
  GEOID_QUERIES,
  MIDPOINT_GROUND,
  MIDPOINT_QUERY,
  NEAR_TIE_GROUND,
  NEAR_TIE_QUERY,
  nearestGroundReference,
  NEAREST_GROUND,
  NEAREST_MASK,
  NEAREST_QUERIES,
  type Point,
  triangulatedGroundReference
} from './ground-height-reference';

function packPoints(points: readonly Point[]): Float32Array {
  return Float32Array.from(points.flat());
}

function makeOutputs(fixture: ReturnType<typeof makeSpatialFixture>, length: number) {
  const heights = fixture.view('float32', new Float32Array(length).fill(NaN));
  const validity = fixture.view('uint32', new Uint32Array(length).fill(37));
  const pointStatus = fixture.view('uint32', new Uint32Array(length).fill(37));
  return {
    output: {heights: heights.view, validity: validity.view, pointStatus: pointStatus.view},
    async expectResults(expectedHeights: readonly number[], expectedStatus: readonly number[]) {
      const actualHeights = await readFloats(heights.buffer);
      expect(actualHeights).toHaveLength(expectedHeights.length);
      expect(await readIntegers(validity.buffer)).toEqual(
        expectedStatus.map(code => Number(code === STATUS.valid))
      );
      expect(await readIntegers(pointStatus.buffer)).toEqual(expectedStatus);
      expectedHeights.forEach((height, row) => {
        if (expectedStatus[row] === STATUS.valid) {
          expect(Number.isFinite(actualHeights[row]), `finite height at row ${row}`).toBe(true);
          expect(actualHeights[row], `height at row ${row}`).toBeCloseTo(height, 5);
        } else {
          expect(actualHeights[row], `invalid height at row ${row}`).toBe(0);
        }
      });
    }
  };
}

it('finds the exact nearest eligible ground row and rewrites misses and visit exhaustion', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const positions = fixture.view('float32x3', packPoints(NEAREST_QUERIES), 12);
    const ground = fixture.view('float32x3', packPoints(NEAREST_GROUND));
    const mask = fixture.view('uint32', Uint32Array.from(NEAREST_MASK));
    const result = makeOutputs(fixture, NEAREST_QUERIES.length);
    const limited = makeOutputs(fixture, NEAREST_QUERIES.length);
    const common = {
      positions: positions.view,
      groundPositions: ground.view,
      mask: mask.view,
      method: 'nearest'
    } as const;
    fixture.graph.add(new GPUPointCloudGroundHeight({...common, output: result.output}));
    fixture.graph.add(
      new GPUPointCloudGroundHeight({
        ...common,
        id: 'limited-ground-height',
        output: limited.output,
        maximumNodeVisits: 1
      })
    );
    await fixture.run();
    const expected = NEAREST_QUERIES.map(query => {
      const elevation = nearestGroundReference(query, NEAREST_GROUND, NEAREST_MASK);
      return elevation === undefined ? 0 : query[2] - elevation;
    });
    await result.expectResults(expected, [0, 0, 0, 0, STATUS.invalidPoint]);
    await limited.expectResults(
      [0, 0, 0, 0, 0],
      [
        STATUS.searchLimitReached,
        STATUS.searchLimitReached,
        STATUS.searchLimitReached,
        STATUS.searchLimitReached,
        STATUS.invalidPoint
      ]
    );
    mask.buffer.write(new Uint32Array(NEAREST_MASK.length));
    await fixture.run();
    const missing = NEAREST_QUERIES.map(query =>
      query.every(Number.isFinite) ? STATUS.unsupportedTerrain : STATUS.invalidPoint
    );
    await result.expectResults([0, 0, 0, 0, 0], missing);
    await limited.expectResults([0, 0, 0, 0, 0], missing);
  } finally {
    fixture.destroy();
  }
});

it('compares finite XY distances whose float32 squares overflow', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const points: readonly Point[] = [
      [2 ** 100, 0, 9],
      [-(2 ** 99), 0, 20]
    ];
    const query: Point = [0, 0, 23];
    const ground = fixture.view('float32x3', packPoints(points));
    const positions = fixture.view('float32x3', packPoints([query]));
    const result = makeOutputs(fixture, 1);
    fixture.graph.add(
      new GPUPointCloudGroundHeight({
        positions: positions.view,
        groundPositions: ground.view,
        method: 'nearest',
        output: result.output
      })
    );
    await fixture.run();
    expect(nearestGroundReference(query, points)).toBe(20);
    await result.expectResults([3], [STATUS.valid]);
  } finally {
    fixture.destroy();
  }
});

it('reaches an exact hit at the far end of a level-built BVH within the default budget', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const points = Array.from({length: 4096}, (_, index): Point => [index, 0, index]);
    const query: Point = [4095, 0, 4100];
    const positions = fixture.view('float32x3', packPoints([query]));
    const ground = fixture.view('float32x3', packPoints(points));
    const result = makeOutputs(fixture, 1);
    fixture.graph.add(
      new GPUPointCloudGroundHeight({
        positions: positions.view,
        groundPositions: ground.view,
        method: 'nearest',
        output: result.output
      })
    );
    await fixture.run();
    expect(query[2] - nearestGroundReference(query, points)!).toBe(5);
    await result.expectResults([5], [STATUS.valid]);
  } finally {
    fixture.destroy();
  }
});

it('distinguishes exact squared distances of 1 and 1 + 2^-56', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const positions = fixture.view('float32x3', packPoints([NEAR_TIE_QUERY]));
    const ground = fixture.view('float32x3', packPoints(NEAR_TIE_GROUND));
    const result = makeOutputs(fixture, 1);
    fixture.graph.add(
      new GPUPointCloudGroundHeight({
        positions: positions.view,
        groundPositions: ground.view,
        method: 'nearest',
        output: result.output
      })
    );
    await fixture.run();
    expect(NEAR_TIE_QUERY[2] - nearestGroundReference(NEAR_TIE_QUERY, NEAR_TIE_GROUND)!).toBe(9);
    await result.expectResults([9], [STATUS.valid]);
  } finally {
    fixture.destroy();
  }
});

it('interpolates the existing Delaunay topology and suppresses uncertified or empty surfaces on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const positions = fixture.view('float32x3', packPoints(DELAUNAY_QUERIES));
    const ground = fixture.view('float32x3', packPoints(DELAUNAY_GROUND));
    const mask = fixture.view('uint32', Uint32Array.from(DELAUNAY_MASK));
    const result = makeOutputs(fixture, DELAUNAY_QUERIES.length);
    fixture.graph.add(
      new GPUPointCloudGroundHeight({
        positions: positions.view,
        groundPositions: ground.view,
        mask: mask.view,
        method: 'delaunay',
        output: result.output
      })
    );
    await fixture.run();
    const expected = DELAUNAY_QUERIES.map(query => {
      if (!query.every(Number.isFinite)) return 0;
      const elevation = triangulatedGroundReference(query, DELAUNAY_GROUND, DELAUNAY_TRIANGLES);
      return elevation === undefined ? 0 : query[2] - elevation;
    });
    await result.expectResults(expected, [
      0,
      0,
      0,
      0,
      STATUS.unsupportedTerrain,
      STATUS.invalidPoint
    ]);

    const zeros = new Array<number>(DELAUNAY_QUERIES.length).fill(0);
    const replayStatus = (code: number) =>
      DELAUNAY_QUERIES.map(query => (query.every(Number.isFinite) ? code : STATUS.invalidPoint));
    ground.buffer.write(packPoints(DELAUNAY_GROUND.map(([x, , z]) => [x, 0, z])));
    await fixture.run();
    await result.expectResults(zeros, replayStatus(STATUS.unsupportedTerrain));

    // Two live coordinate exponents 60 bits apart exceed the tessellator's certification span.
    ground.buffer.write(
      packPoints(DELAUNAY_GROUND.map((point, row) => (row === 1 ? [2 ** 60, 1, point[2]] : point)))
    );
    await fixture.run();
    await result.expectResults(zeros, replayStatus(STATUS.inputIncomplete));
  } finally {
    fixture.destroy();
  }
});

it('preserves a negative midpoint height below one ULP of the absolute elevation', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const positions = fixture.view('float32x3', packPoints([MIDPOINT_QUERY]));
    const ground = fixture.view('float32x3', packPoints(MIDPOINT_GROUND));
    const result = makeOutputs(fixture, 1);
    fixture.graph.add(
      new GPUPointCloudGroundHeight({
        positions: positions.view,
        groundPositions: ground.view,
        method: 'delaunay',
        output: result.output
      })
    );
    await fixture.run();
    const elevation = triangulatedGroundReference(MIDPOINT_QUERY, MIDPOINT_GROUND, [[0, 1, 2]]);
    const height = MIDPOINT_QUERY[2] - elevation!;
    expect(height).toBe(-(2 ** -12));
    await result.expectResults([height], [STATUS.valid]);
  } finally {
    fixture.destroy();
  }
});

it('applies both vertical datum directions with a sheared north-up geoid and strictly valid taps', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const count = GEOID_QUERIES.length;
    const positions = fixture.view('float32x3', packPoints(GEOID_QUERIES.map(() => [0, 0, 20])));
    const ground = fixture.view(
      'float32x3',
      packPoints([
        [-2, -2, 8],
        [2, -2, 8],
        [0, 2, 8]
      ])
    );
    const geoidCoordinates = fixture.view('float32', Float32Array.from(GEOID_QUERIES.flat()));
    const geoidPositions = fixture.graph.createDataView(geoidCoordinates.view.buffer, {
      format: 'float32x2',
      length: count
    });
    const values = fixture.view('float32', Float32Array.of(2, 6, 10, -9999));
    const validity = fixture.view('uint32', Uint32Array.of(1, 1, 1, 1));
    const initialCalibration = {scale: 2, offset: -1, noDataValue: -9999};
    const parameters = fixture.view(
      'float32',
      getGPUPointCloudGeoidParameterValues(GEOID_GRID, undefined, initialCalibration)
    );
    const forward = makeOutputs(fixture, count);
    const reverse = makeOutputs(fixture, count);
    const common = {
      positions: positions.view,
      groundPositions: ground.view,
      spatialContext: {
        coordinateSpace: 'planar',
        metric: 'native',
        frame: {kind: 'crs', id: 'test-web-mercator', crs: 'EPSG:3857'}
      },
      method: 'nearest'
    } as const;
    const geoid = {
      grid: {...GEOID_GRID, coordinateReferenceSystem: {authority: 'EPSG:4326'}},
      parameters: parameters.view,
      positions: geoidPositions,
      band: {
        id: 'undulation',
        format: 'float32',
        storage: {kind: 'buffer', values: values.view},
        validity: validity.view,
        ...initialCalibration
      }
    } as const;
    fixture.graph.add(
      new GPUPointCloudGroundHeight({
        ...common,
        geoid: {...geoid, direction: 'ellipsoidal-to-orthometric'},
        output: forward.output
      })
    );
    fixture.graph.add(
      new GPUPointCloudGroundHeight({
        ...common,
        id: 'reverse-ground-height',
        method: 'delaunay',
        geoid: {...geoid, direction: 'orthometric-to-ellipsoidal'},
        output: reverse.output
      })
    );
    async function compareGeoid(
      grid: typeof GEOID_GRID,
      samples: readonly number[],
      valid: readonly number[],
      calibration: Required<GPUPointCloudGeoidCalibration> = initialCalibration
    ) {
      const expectedSamples = GEOID_QUERIES.map(point =>
        geoidReference(point, grid, samples, valid, calibration.noDataValue)
      );
      const calibrated = (value: number) => calibration.scale * value + calibration.offset;
      const expectedStatus = expectedSamples.map(sampleValue =>
        sampleValue === undefined ? STATUS.unsupportedGeoid : STATUS.valid
      );
      await forward.expectResults(
        expectedSamples.map(sampleValue =>
          sampleValue === undefined ? 0 : 12 - calibrated(sampleValue)
        ),
        expectedStatus
      );
      await reverse.expectResults(
        expectedSamples.map(sampleValue =>
          sampleValue === undefined ? 0 : 12 + calibrated(sampleValue)
        ),
        expectedStatus
      );
    }
    await fixture.run();
    await compareGeoid(GEOID_GRID, [2, 6, 10, -9999], [1, 1, 1, 1]);
    values.buffer.write(Float32Array.of(2, 6, 10, 18));
    validity.buffer.write(Uint32Array.of(1, 1, 1, 0));
    await fixture.run();
    await compareGeoid(GEOID_GRID, [2, 6, 10, 18], [1, 1, 1, 0]);
    validity.buffer.write(Uint32Array.of(1, 1, 1, 1));
    await fixture.run();
    await compareGeoid(GEOID_GRID, [2, 6, 10, 18], [1, 1, 1, 1]);

    // The grid, band contents and graph stay fixed. Only the three numeric parameters change.
    const calibration = {scale: 3, offset: 2, noDataValue: 18};
    parameters.buffer.write(
      getGPUPointCloudGeoidParameterValues(GEOID_GRID, undefined, calibration)
    );
    await fixture.run();
    await compareGeoid(GEOID_GRID, [2, 6, 10, 18], [1, 1, 1, 1], calibration);

    const movedGrid = {...GEOID_GRID, affine: [2, 1, 11, 0, -2, 20] as const};
    parameters.buffer.write(
      getGPUPointCloudGeoidParameterValues(movedGrid, undefined, initialCalibration)
    );
    await fixture.run();
    await compareGeoid(movedGrid, [2, 6, 10, 18], [1, 1, 1, 1]);
  } finally {
    fixture.destroy();
  }
});

it.each([
  8, 9
])('distinguishes an exact geoid center from one ULP outside or into nodata at width %i', async width => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const grid = {
      width,
      height: 1,
      affine: [7, 0, 0, 0, 1, 0] as const,
      pixelInterpretation: 'point' as const
    };
    // At 49, consecutive float32 X coordinates differ by 2^(5 - 23).
    const points: readonly Point[] = [
      [49, 0, 20],
      [49 + 2 ** -18, 0, 20],
      [49 - 2 ** -18, 0, 20]
    ];
    const positions = fixture.view('float32x3', packPoints(points));
    const ground = fixture.view('float32x3', packPoints([[49, 0, 8]]));
    const undulations = new Float32Array(width).fill(4);
    const flags = new Uint32Array(width).fill(1);
    if (width === 9) flags[8] = 0;
    const values = fixture.view('float32', undulations);
    const validity = fixture.view('uint32', flags);
    const parameters = fixture.view('float32', getGPUPointCloudGeoidParameterValues(grid));
    const result = makeOutputs(fixture, points.length);
    fixture.graph.add(
      new GPUPointCloudGroundHeight({
        positions: positions.view,
        groundPositions: ground.view,
        method: 'nearest',
        geoid: {
          grid,
          parameters: parameters.view,
          band: {
            id: 'geoid',
            format: 'float32',
            storage: {kind: 'buffer', values: values.view},
            validity: validity.view
          },
          direction: 'ellipsoidal-to-orthometric'
        },
        output: result.output
      })
    );
    await fixture.run();
    const expected = points.map(([x, y]) =>
      geoidReference([x, y], grid, Array.from(undulations), Array.from(flags))
    );
    expect(expected).toEqual([4, undefined, 4]);
    await result.expectResults([8, 0, 8], [STATUS.valid, STATUS.unsupportedGeoid, STATUS.valid]);
  } finally {
    fixture.destroy();
  }
});

it('samples area-pixel centers from the query XY when no geoid coordinates are supplied', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const grid = {
      ...GEOID_GRID,
      affine: [1, 0, 10, 0, -1, 20] as const,
      pixelInterpretation: 'area' as const
    };
    const points: readonly Point[] = [
      [10.5, 19.5, 20],
      [11, 19, 20],
      [10, 20, 20]
    ];
    const positions = fixture.view('float32x3', packPoints(points));
    const ground = fixture.view('float32x3', packPoints([[10, 20, 8]]));
    const samples = [2, 6, 10, 18];
    const values = fixture.view('float32', Float32Array.from(samples));
    const parameters = fixture.view('float32', getGPUPointCloudGeoidParameterValues(grid));
    const result = makeOutputs(fixture, points.length);
    fixture.graph.add(
      new GPUPointCloudGroundHeight({
        positions: positions.view,
        groundPositions: ground.view,
        method: 'nearest',
        geoid: {
          grid,
          parameters: parameters.view,
          band: {id: 'geoid', format: 'float32', storage: {kind: 'buffer', values: values.view}},
          direction: 'ellipsoidal-to-orthometric'
        },
        output: result.output
      })
    );
    await fixture.run();
    const expected = points.map(([x, y]) => geoidReference([x, y], grid, samples));
    await result.expectResults(
      expected.map(value => (value === undefined ? 0 : 12 - value)),
      [STATUS.valid, STATUS.valid, STATUS.unsupportedGeoid]
    );
  } finally {
    fixture.destroy();
  }
});

it('keeps signed heights and reports when a ground difference exceeds finite float32', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const positions = fixture.view(
      'float32x3',
      packPoints([
        [0, 0, 3e38],
        [0, 0, -3e38]
      ])
    );
    const ground = fixture.view('float32x3', packPoints([[0, 0, 3e38]]));
    const result = makeOutputs(fixture, 2);
    fixture.graph.add(
      new GPUPointCloudGroundHeight({
        positions: positions.view,
        groundPositions: ground.view,
        method: 'nearest',
        output: result.output
      })
    );
    await fixture.run();
    await result.expectResults([0, 0], [STATUS.valid, STATUS.arithmeticLimitReached]);
  } finally {
    fixture.destroy();
  }
});

it('reports an out-of-range intermediate before a geoid correction could cancel it', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const elevation = Math.fround(3e38);
    const positions = fixture.view(
      'float32x3',
      packPoints([
        [0, 0, elevation],
        [0, 0, -elevation],
        [0, 0, 0]
      ])
    );
    const ground = fixture.view('float32x3', packPoints([[0, 0, -elevation]]));
    const grid = {
      width: 1,
      height: 1,
      affine: [1, 0, 0, 0, 1, 0] as const,
      pixelInterpretation: 'point' as const
    };
    const parameters = fixture.view('float32', getGPUPointCloudGeoidParameterValues(grid));
    const values = fixture.view('float32', Float32Array.of(elevation));
    const result = makeOutputs(fixture, 3);
    const reverse = makeOutputs(fixture, 3);
    const geoid = {
      grid,
      parameters: parameters.view,
      band: {id: 'geoid', format: 'float32', storage: {kind: 'buffer', values: values.view}}
    } as const;
    fixture.graph.add(
      new GPUPointCloudGroundHeight({
        positions: positions.view,
        groundPositions: ground.view,
        method: 'nearest',
        geoid: {...geoid, direction: 'ellipsoidal-to-orthometric'},
        output: result.output
      })
    );
    fixture.graph.add(
      new GPUPointCloudGroundHeight({
        id: 'reverse-extreme-height',
        positions: positions.view,
        groundPositions: ground.view,
        method: 'nearest',
        geoid: {...geoid, direction: 'orthometric-to-ellipsoidal'},
        output: reverse.output
      })
    );
    await fixture.run();
    await result.expectResults(
      [0, -elevation, 0],
      [STATUS.arithmeticLimitReached, STATUS.valid, STATUS.valid]
    );
    await reverse.expectResults(
      [0, elevation, 0],
      [STATUS.arithmeticLimitReached, STATUS.valid, STATUS.arithmeticLimitReached]
    );
  } finally {
    fixture.destroy();
  }
});
