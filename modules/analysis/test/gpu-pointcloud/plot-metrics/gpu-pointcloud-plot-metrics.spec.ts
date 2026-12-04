// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {GPUPointInPolygonJoin} from '../../../src/gpu-spatial-analysis/spatial-join/gpu-point-in-polygon-join';
import {GPUPointCloudCoordinateViews} from '../../../src/pointcloud-analysis/coordinate-views/index';
import {
  GPUPointCloudPlotMetrics,
  getGPUPointCloudPlotMetricsParameterValues
} from '../../../src/pointcloud-analysis/plot-metrics/index';
import {GPUPointCloudRasterize} from '../../../src/pointcloud-analysis/rasterize/index';
import {makeSpatialFixture, readFloats, readIntegers} from '../../spatial-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  CELL_AREAS,
  CELL_GRID,
  CELL_MASK,
  CELL_POINTS,
  CELL_RETURN_NUMBERS,
  HEIGHT_THRESHOLD,
  PLOT_AREAS,
  PLOT_MASK,
  PLOT_POINTS,
  PLOT_RECTANGLES,
  PLOT_RETURN_NUMBERS,
  PROBABILITIES,
  computePlotMetricsReference,
  makeCellReferenceInput,
  makePolygonReferenceInput
} from './plot-metrics-oracle';

const SETTINGS = getGPUPointCloudPlotMetricsParameterValues({
  heightThreshold: HEIGHT_THRESHOLD,
  percentileProbabilities: PROBABILITIES
});

function makeOutputs(
  fixture: ReturnType<typeof makeSpatialFixture>,
  groupCount: number,
  probabilityCount: number
) {
  const pointCount = fixture.view('uint32', new Uint32Array(groupCount).fill(0xffffffff), 4);
  const validity = fixture.view('uint32', new Uint32Array(groupCount).fill(0xffffffff), 8);
  const cover = fixture.view('float32', new Float32Array(groupCount).fill(-987), 12);
  const density = fixture.view('float32', new Float32Array(groupCount).fill(-987), 16);
  const percentile = fixture.view(
    'float32',
    new Float32Array(groupCount * probabilityCount).fill(-987),
    20
  );
  const ratios = fixture.view('float32', new Float32Array(groupCount * 15).fill(-987), 24);
  const complete = fixture.view('uint32', Uint32Array.of(9), 28);
  return {
    output: {
      pointCount: pointCount.view,
      validity: validity.view,
      canopyCover: cover.view,
      pointDensity: density.view,
      heightPercentile: percentile.view,
      returnRatio: ratios.view,
      status: {complete: complete.view}
    },
    readComplete: () => readIntegers(complete.buffer, 28),
    async read() {
      return {
        pointCount: await readIntegers(pointCount.buffer, 4),
        validity: await readIntegers(validity.buffer, 8),
        canopyCover: await readFloats(cover.buffer, 12),
        pointDensity: await readFloats(density.buffer, 16),
        heightPercentile: await readFloats(percentile.buffer, 20),
        returnRatio: await readFloats(ratios.buffer, 24)
      };
    }
  };
}

function expectMetrics(
  actual: ReturnType<typeof computePlotMetricsReference>,
  expected: ReturnType<typeof computePlotMetricsReference>
) {
  expect(actual.pointCount).toEqual(expected.pointCount);
  expect(actual.validity).toEqual(expected.validity);
  for (const field of ['canopyCover', 'pointDensity', 'heightPercentile', 'returnRatio'] as const) {
    expect(actual[field]).toHaveLength(expected[field].length);
    for (const [index, value] of expected[field].entries()) {
      const gpuValue = actual[field][index];
      const label = `${field}[${index}]`;
      if (Number.isNaN(value)) {
        expect(gpuValue, label).toBeNaN();
      } else {
        expect(Number.isFinite(gpuValue), label).toBe(true);
        expect(Math.abs(gpuValue - value), label).toBeLessThanOrEqual(
          2e-6 * Math.max(1, Math.abs(value))
        );
      }
    }
  }
}

it('uses half-open rasterizer cell rows and follows reordered source attributes on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  const {graph, view} = fixture;
  const reference = makeCellReferenceInput();
  const groupCount = CELL_AREAS.length;
  const outputs = makeOutputs(fixture, groupCount, PROBABILITIES.length);
  const rasterCount = view('uint32', new Uint32Array(groupCount), 32);
  const parameters = view('float32', SETTINGS, 36);
  const candidateOverflow = view('uint32', Uint32Array.of(0), 40);
  const aggregateOverflow = view('uint32', Uint32Array.of(0), 4);
  const returnNumber = view('uint32', Uint32Array.from(CELL_RETURN_NUMBERS), 44);
  const areas = view('float32', Float32Array.from(CELL_AREAS), 64);
  try {
    const permutation = [8, 1, 10, 0, 11, 9, 2, 6, 3, 4, 7, 5];
    const mask = view('uint32', Uint32Array.from(CELL_MASK), 48).view;
    const floatBand = () => view('float32', new Float32Array(groupCount)).view;
    const cellRows = view('uint32', new Uint32Array(CELL_POINTS.length).fill(0xfefefefe), 52);
    graph.add(
      new GPUPointCloudRasterize({
        mode: 'bin',
        grid: CELL_GRID,
        positions: view(
          'float32x3',
          Float32Array.from(permutation.map(row => CELL_POINTS[row]).flat())
        ).view,
        mask: view(
          'uint32',
          Uint32Array.from(permutation, row => CELL_MASK[row])
        ).view,
        output: {
          pointCount: rasterCount.view,
          minimum: floatBand(),
          maximum: floatBand(),
          mean: floatBand(),
          standardDeviation: floatBand(),
          idw: floatBand(),
          validity: view('uint32', new Uint32Array(groupCount)).view,
          cellRows: cellRows.view
        }
      })
    );
    const sourceRows = view('uint32', Uint32Array.from(permutation), 60);
    graph.add(
      new GPUPointCloudPlotMetrics({
        membership: {
          kind: 'cells',
          grid: CELL_GRID,
          cellRows: cellRows.view,
          status: {overflow: aggregateOverflow.view, candidateOverflow: candidateOverflow.view}
        },
        elevations: view('float32', Float32Array.from(reference.elevations), 56).view,
        sourceRows: sourceRows.view,
        mask,
        returnNumber: returnNumber.view,
        areas: areas.view,
        parameters: parameters.view,
        output: outputs.output
      })
    );
    await fixture.run();
    expectMetrics(await outputs.read(), computePlotMetricsReference(reference));
    expect(await readIntegers(rasterCount.buffer, 32)).toEqual([4, 2, 0, 1, 1, 0]);
    expect(await readIntegers(cellRows.buffer, 52)).toEqual([
      0xffffffff, 0, 0xffffffff, 0, 4, 0xffffffff, 0, 3, 0, 1, 0xffffffff, 1
    ]);
    expect(await outputs.readComplete()).toEqual([1]);

    const updatedReturns = new Uint32Array(CELL_POINTS.length).fill(2);
    returnNumber.buffer.write(updatedReturns, 44);
    parameters.buffer.write(Float32Array.of(4, 1, 0.5, NaN, 0.25, 1.5), 36);
    aggregateOverflow.buffer.write(Uint32Array.of(1), 4);
    await fixture.run();
    expectMetrics(
      await outputs.read(),
      computePlotMetricsReference({
        ...reference,
        heightThreshold: 4,
        probabilities: [1, 0.5, NaN, 0.25, 1.5],
        returnNumbers: Array.from(updatedReturns)
      })
    );
    expect(await outputs.readComplete()).toEqual([0]);

    aggregateOverflow.buffer.write(Uint32Array.of(0), 4);
    parameters.buffer.write(Float32Array.of(NaN, ...PROBABILITIES), 36);
    sourceRows.buffer.write(Uint32Array.of(0xffffffff), 64);
    const tinyArea = 2 ** -127;
    areas.buffer.write(Float32Array.of(tinyArea), 64 + 3 * 4);
    await fixture.run();
    expectMetrics(
      await outputs.read(),
      computePlotMetricsReference({
        ...reference,
        heightThreshold: NaN,
        returnNumbers: Array.from(updatedReturns),
        areas: CELL_AREAS.map((area, row) => (row === 3 ? tinyArea : area)),
        members: reference.members.map(rows => rows.filter(row => row !== 1))
      })
    );
    expect(await outputs.readComplete()).toEqual([1]);
  } finally {
    fixture.destroy();
  }
});

it('groups all polygon matches after the XYZ split, including overlaps and closed edges', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  const {graph, view} = fixture;
  const pointCount = PLOT_POINTS.length;
  const groupCount = PLOT_RECTANGLES.length;
  const outputs = makeOutputs(fixture, groupCount, PROBABILITIES.length);
  const unsignedRows = (length: number) => view('uint32', new Uint32Array(length), 4).view;
  try {
    const xy = view('float32', new Float32Array(pointCount * 2), 8).view;
    const sourceCount = view('uint32', Uint32Array.of(pointCount), 12);
    const split = new GPUPointCloudCoordinateViews({
      positions: view('float32x3', Float32Array.from(PLOT_POINTS.flat())).view,
      mask: view('uint32', Uint32Array.from(PLOT_MASK), 16).view,
      pointCount: sourceCount.view,
      output: {
        positions: graph.createDataView(xy.buffer, {
          format: 'float32x2',
          length: pointCount,
          byteOffset: 8
        }),
        elevations: view('float32', new Float32Array(pointCount), 20).view,
        sourceRows: unsignedRows(pointCount),
        validity: unsignedRows(pointCount),
        elevationValidity: unsignedRows(pointCount),
        status: {complete: unsignedRows(1)}
      }
    });
    graph.add(split);
    const polygonCoordinates = view(
      'float32',
      Float32Array.from(
        PLOT_RECTANGLES.flatMap(([west, south, east, north]) => [
          west,
          south,
          east,
          south,
          east,
          north,
          west,
          north
        ])
      ),
      24
    ).view;
    const featurePolygonMembership = unsignedRows(pointCount * groupCount);
    const uncertainCount = unsignedRows(1);
    const compactCount = view('uint32', Uint32Array.of(0), 4);
    const joinOverflow = view('uint32', Uint32Array.of(0), 8);
    const candidateLoss = view('uint32', Uint32Array.of(0), 12);
    graph.add(
      new GPUPointInPolygonJoin({
        points: {
          kind: 'points',
          positions: split.output.positions,
          sourceIds: split.output.sourceRows
        },
        polygons: {
          kind: 'polygons',
          positions: graph.createDataView(polygonCoordinates.buffer, {
            format: 'float32x2',
            length: groupCount * 4,
            byteOffset: 24
          }),
          featureOffsets: view('uint32', Uint32Array.of(0, 1, 2, 3), 4).view,
          polygonOffsets: view('uint32', Uint32Array.of(0, 1, 2, 3), 8).view,
          ringOffsets: view('uint32', Uint32Array.of(0, 4, 8, 12), 12).view
        },
        spatialContext: split.spatialContext,
        polygonsSpatialContext: split.spatialContext,
        boundaryRule: 'closed',
        candidateCapacity: pointCount * groupCount,
        spatialSort: false,
        querySort: false,
        edgeSlabs: false,
        output: {
          pointFeatureRows: unsignedRows(pointCount),
          featurePolygonMembership,
          matches: {
            ids: unsignedRows(1),
            status: {count: compactCount.view, overflow: unsignedRows(1)}
          },
          status: {
            overflow: joinOverflow.view,
            candidateOverflow: candidateLoss.view,
            uncertainCount
          }
        }
      })
    );
    graph.add(
      new GPUPointCloudPlotMetrics({
        membership: {
          kind: 'polygons',
          featurePolygonMembership,
          status: {
            overflow: joinOverflow.view,
            candidateOverflow: candidateLoss.view,
            uncertainCount
          }
        },
        elevations: split.output.elevations,
        sourceRows: split.output.sourceRows,
        sourceStatus: split.output.status,
        returnNumber: view('uint32', Uint32Array.from(PLOT_RETURN_NUMBERS), 28).view,
        areas: view('float32', Float32Array.from(PLOT_AREAS), 32).view,
        parameters: view('float32', SETTINGS, 36).view,
        output: outputs.output
      })
    );
    await fixture.run();
    const reference = computePlotMetricsReference(makePolygonReferenceInput());
    expectMetrics(await outputs.read(), reference);
    expect(await readIntegers(compactCount.buffer, 4)).toEqual([1]);
    expect(await readIntegers(joinOverflow.buffer, 8)).toEqual([1]);
    expect(await readIntegers(candidateLoss.buffer, 12)).toEqual([0]);
    expect(await outputs.readComplete()).toEqual([1]);

    sourceCount.buffer.write(Uint32Array.of(pointCount + 1), 12);
    await fixture.run();
    expectMetrics(await outputs.read(), reference);
    expect(await outputs.readComplete()).toEqual([0]);
  } finally {
    fixture.destroy();
  }
});

it('handles radix groups, extreme signed heights, both zero signs and an absent return column', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  const {graph, view} = fixture;
  // 258 is fixed and exceeds the published sort's current 256-row bitonic crossover.
  const pointCount = 258;
  const largestFiniteFloat = Math.fround(3.4028234663852886e38);
  const elevations = Float32Array.from({length: pointCount}, (_, row) => {
    if (row === 1) return -largestFiniteFloat;
    if (row === 0) return largestFiniteFloat;
    if (row >= 2 && row <= 9) return 2 ** 24;
    if (row === 13) return -1024;
    return row % 2 ? -0 : 0;
  });
  const probabilities = [1, 0, 0.5, Math.fround(0.2), Math.fround(0.01)];
  const outputs = makeOutputs(fixture, 5, probabilities.length);
  try {
    graph.add(
      new GPUPointCloudPlotMetrics({
        membership: {
          kind: 'cells',
          grid: {...CELL_GRID, width: 5, height: 1},
          cellRows: view(
            'uint32',
            Uint32Array.from({length: pointCount}, (_, row) =>
              row < 2 ? 1 : row < 13 ? 2 : row < 114 ? 3 : 0
            )
          ).view
        },
        elevations: view('float32', elevations).view,
        areas: view('float32', Float32Array.of(2, 2, 2, 2, 2)).view,
        parameters: view('float32', Float32Array.of(-0, ...probabilities)).view,
        output: outputs.output
      })
    );
    await fixture.run();
    const actual = await outputs.read();
    expectMetrics(
      actual,
      computePlotMetricsReference({
        elevations: Array.from(elevations),
        areas: [2, 2, 2, 2, 2],
        heightThreshold: -0,
        probabilities,
        members: [
          Array.from({length: pointCount - 114}, (_, row) => row + 114),
          [0, 1],
          Array.from({length: 11}, (_, row) => row + 2),
          Array.from({length: 101}, (_, row) => row + 13),
          []
        ]
      })
    );
    // Float32(0.2) times 10 is 2 + 2^-25, just above the last zero in this group.
    expect(actual.heightPercentile[2 * probabilities.length + 3]).toBe(0.5);
    // Float32(0.01) times 100 is 1 - 3 / 2^27. Rounding its weight to 1 loses this tail.
    expect(actual.heightPercentile[3 * probabilities.length + 4]).toBe(-3 / 131072);
    expect(await outputs.readComplete()).toEqual([1]);
  } finally {
    fixture.destroy();
  }
});

it('publishes empty plots from end-of-buffer input views', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  const {graph, view} = fixture;
  const outputs = makeOutputs(fixture, 2, PROBABILITIES.length);
  try {
    const backing = view('uint32', new Uint32Array(64));
    const empty = <Format extends 'float32' | 'uint32'>(format: Format) =>
      graph.createDataView(backing.view.buffer, {format, length: 0, byteOffset: 256});
    graph.add(
      new GPUPointCloudPlotMetrics({
        membership: {
          kind: 'polygons',
          featurePolygonMembership: empty('uint32'),
          status: {overflow: view('uint32', Uint32Array.of(1)).view}
        },
        elevations: empty('float32'),
        areas: view('float32', Float32Array.of(3, NaN)).view,
        parameters: view('float32', SETTINGS).view,
        output: outputs.output
      })
    );
    await fixture.run();
    expectMetrics(
      await outputs.read(),
      computePlotMetricsReference({
        elevations: [],
        areas: [3, NaN],
        heightThreshold: HEIGHT_THRESHOLD,
        probabilities: PROBABILITIES,
        members: [[], []]
      })
    );
    expect(await outputs.readComplete()).toEqual([0]);
  } finally {
    fixture.destroy();
  }
});

it('publishes only completeness for zero plots and end-of-buffer result views', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  const {graph, view} = fixture;
  try {
    const backing = view('uint32', new Uint32Array(64).fill(0x12345678));
    const empty = <Format extends 'float32' | 'uint32'>(format: Format) =>
      graph.createDataView(backing.view.buffer, {format, length: 0, byteOffset: 256});
    const complete = view('uint32', Uint32Array.of(9));
    graph.add(
      new GPUPointCloudPlotMetrics({
        membership: {kind: 'polygons', featurePolygonMembership: empty('uint32')},
        elevations: view('float32', Float32Array.of(2, 3)).view,
        areas: empty('float32'),
        parameters: view('float32', SETTINGS).view,
        output: {
          pointCount: empty('uint32'),
          validity: empty('uint32'),
          canopyCover: empty('float32'),
          pointDensity: empty('float32'),
          heightPercentile: empty('float32'),
          returnRatio: empty('float32'),
          status: {complete: complete.view}
        }
      })
    );
    await fixture.run();
    expect(await readIntegers(complete.buffer)).toEqual([1]);
    expect(await readIntegers(backing.buffer)).toEqual(Array<number>(64).fill(0x12345678));
  } finally {
    fixture.destroy();
  }
});

it('publishes adjacent shared-buffer outputs and treats each geographic warning as membership loss', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  const {graph, view} = fixture;
  const outputs = makeOutputs(fixture, 1, PROBABILITIES.length);
  try {
    const scalar = (value: number) => view('uint32', Uint32Array.of(value));
    const shared = view('uint32', new Uint32Array(128).fill(0x12345678));
    const aliasPointCount = graph.createDataView(shared.view.buffer, {
      format: 'uint32',
      length: 1,
      byteOffset: 0
    });
    const aliasReturnRatio = graph.createDataView(shared.view.buffer, {
      format: 'float32',
      length: 15,
      byteOffset: 4
    });
    const antimeridian = scalar(0);
    const pole = scalar(0);
    const candidateOverflow = scalar(0);
    graph.add(
      new GPUPointCloudPlotMetrics({
        membership: {
          kind: 'polygons',
          featurePolygonMembership: view('uint32', Uint32Array.of(1, 1)).view,
          status: {
            complete: scalar(1).view,
            overflow: scalar(0).view,
            candidateOverflow: candidateOverflow.view,
            unresolvedCount: scalar(0).view,
            uncertainCount: scalar(0).view,
            antimeridianUncertainCount: antimeridian.view,
            poleUncertainCount: pole.view
          }
        },
        sourceStatus: {complete: scalar(1).view},
        elevations: view('float32', Float32Array.of(2, 3)).view,
        returnNumber: view('uint32', Uint32Array.of(1, 2)).view,
        areas: view('float32', Float32Array.of(5)).view,
        parameters: view('float32', SETTINGS).view,
        output: {...outputs.output, pointCount: aliasPointCount, returnRatio: aliasReturnRatio}
      })
    );
    await fixture.run();
    const words = await readIntegers(shared.buffer);
    expect(words[0]).toBe(2);
    expect(words.slice(16)).toEqual(Array<number>(112).fill(0x12345678));
    expect((await readFloats(shared.buffer, 4)).slice(0, 15)).toEqual([
      0.5,
      0.5,
      ...Array<number>(13).fill(0)
    ]);
    expect(await outputs.readComplete()).toEqual([1]);

    for (const flag of [antimeridian, pole, candidateOverflow]) {
      flag.buffer.write(Uint32Array.of(1));
      await fixture.run();
      expect(await outputs.readComplete()).toEqual([0]);
      flag.buffer.write(Uint32Array.of(0));
    }
    await fixture.run();
    expect(await outputs.readComplete()).toEqual([1]);
  } finally {
    fixture.destroy();
  }
});

it('enforces the density and subnormal interpolation-weight limits on the GPU', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  const {graph, view} = fixture;
  const outputs = makeOutputs(fixture, 3, 2);
  try {
    graph.add(
      new GPUPointCloudPlotMetrics({
        membership: {
          kind: 'cells',
          grid: {...CELL_GRID, height: 1},
          cellRows: view('uint32', Uint32Array.of(0, 0, 0, 0, 1, 1, 1, 1, 2, 2)).view
        },
        elevations: view('float32', Float32Array.of(0, 0, 0, 0, 0, 0, 0, 0, 0, 2 ** 127)).view,
        areas: view('float32', Float32Array.of(2 ** -126, 2 ** -125, 2)).view,
        parameters: view('float32', Float32Array.of(0, 2 ** -130, 2 ** -126)).view,
        output: outputs.output
      })
    );
    await fixture.run();
    const actual = await outputs.read();
    expect(actual.pointCount).toEqual([4, 4, 2]);
    expect(actual.pointDensity).toEqual([NaN, 2 ** 127, 1]);
    expect(actual.heightPercentile).toEqual([0, 0, 0, 0, NaN, 2]);
    expect(await outputs.readComplete()).toEqual([1]);
  } finally {
    fixture.destroy();
  }
});
