// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUGather} from '@luma.gl/graph/gpu-primitives';
import {expect, it} from 'vitest';
import type {GPUSpatialContext} from '../../../src/analysis-core/contracts/spatial-context';
import {GPUPointInPolygonJoin} from '../../../src/gpu-spatial-analysis/spatial-join/gpu-point-in-polygon-join';
import {GPU_SPATIAL_JOIN_NO_FEATURE} from '../../../src/gpu-spatial-analysis/spatial-join/spatial-join-types';
import {GPUPointCloudCoordinateViews} from '../../../src/pointcloud-analysis/coordinate-views/index';
import {makeGPURasterMetadata} from '../../../src/raster-analysis/raster-grid/gpu-raster-grid';
import {GPURasterSampling} from '../../../src/raster-analysis/raster-sampling/gpu-raster-sampling';
import {getGPURasterSamplingParameterValues} from '../../../src/raster-analysis/raster-sampling/raster-sampling-parameters';
import {makeSpatialFixture, readFloats, readIntegers} from '../../spatial-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  ABSOLUTE_CROP_CONTEXT,
  CLOUD_ORIGIN,
  GEOGRAPHIC_CROP_CONTEXT,
  evaluateCloudFixture,
  makeCloudFixture,
  makeCloudSpatialContext
} from './pointcloud-coordinate-views-reference';

const BYTE_OFFSET = 4;
const SOURCE_POSITIONS_OFFSET = 12;
const HORIZONTAL_POSITIONS_OFFSET = 20;
const ELEVATIONS_OFFSET = 28;
const FLOAT_CANARY = -8192;
const OUTPUT_CANARY = 4294967294;

function makePolygonPort(
  {graph, view}: ReturnType<typeof makeSpatialFixture>,
  coordinates: Float32Array
) {
  const storage = view('float32', coordinates, BYTE_OFFSET);
  const length = coordinates.length / 2;
  return {
    kind: 'polygons' as const,
    positions: graph.createDataView(storage.view.buffer, {
      format: 'float32x2',
      length,
      byteOffset: BYTE_OFFSET
    }),
    featureOffsets: view('uint32', Uint32Array.of(0, 1), BYTE_OFFSET).view,
    polygonOffsets: view('uint32', Uint32Array.of(0, 1), BYTE_OFFSET).view,
    ringOffsets: view('uint32', Uint32Array.of(0, length), BYTE_OFFSET).view
  };
}

it('feeds a closed polygon crop, raster elevation lookup and source-row attribute gather in one graph', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graphFixture = makeSpatialFixture(device);
  const {graph, view} = graphFixture;
  const fixture = makeCloudFixture();
  const pointCapacity = fixture.points.length;
  const floatRows = (length: number) =>
    view('float32', new Float32Array(length).fill(FLOAT_CANARY), BYTE_OFFSET);
  const unsignedRows = (length: number) =>
    view('uint32', new Uint32Array(length).fill(OUTPUT_CANARY), BYTE_OFFSET);
  const floatPrefix = (byteOffset: number) =>
    new Array<number>(byteOffset / Float32Array.BYTES_PER_ELEMENT).fill(FLOAT_CANARY);
  const coordinateStorage = (byteOffset: number, coordinates: number[]) =>
    view('float32', Float32Array.of(...floatPrefix(byteOffset), ...coordinates, FLOAT_CANARY));

  try {
    const sourcePositions = coordinateStorage(SOURCE_POSITIONS_OFFSET, fixture.points.flat());
    const mask = view('uint32', fixture.mask, BYTE_OFFSET);
    const pointCount = view('uint32', Uint32Array.of(pointCapacity), BYTE_OFFSET);
    const horizontalPositions = coordinateStorage(
      HORIZONTAL_POSITIONS_OFFSET,
      new Array<number>(pointCapacity * 2).fill(FLOAT_CANARY)
    );
    const elevations = coordinateStorage(
      ELEVATIONS_OFFSET,
      new Array<number>(pointCapacity).fill(FLOAT_CANARY)
    );
    const sourceRows = unsignedRows(pointCapacity);
    const validity = unsignedRows(pointCapacity);
    const elevationValidity = unsignedRows(pointCapacity);
    const complete = unsignedRows(1);
    const split = new GPUPointCloudCoordinateViews({
      positions: graph.createDataView(sourcePositions.view.buffer, {
        format: 'float32x3',
        length: pointCapacity,
        byteOffset: SOURCE_POSITIONS_OFFSET
      }),
      pointCount: pointCount.view,
      mask: mask.view,
      spatialContext: makeCloudSpatialContext(),
      origin: CLOUD_ORIGIN,
      output: {
        positions: graph.createDataView(horizontalPositions.view.buffer, {
          format: 'float32x2',
          length: pointCapacity,
          byteOffset: HORIZONTAL_POSITIONS_OFFSET
        }),
        elevations: graph.createDataView(elevations.view.buffer, {
          format: 'float32',
          length: pointCapacity,
          byteOffset: ELEVATIONS_OFFSET
        }),
        sourceRows: sourceRows.view,
        validity: validity.view,
        elevationValidity: elevationValidity.view,
        status: {complete: complete.view}
      }
    });
    graph.add(split);
    const composedRows = unsignedRows(pointCapacity);
    graph.add(
      new GPUGather({
        id: 'compose-parent-rows',
        source: view('uint32', fixture.parentRows, BYTE_OFFSET).view,
        indices: split.output.sourceRows,
        output: composedRows.view
      })
    );

    const featureRows = unsignedRows(pointCapacity);
    const croppedParentRows = unsignedRows(pointCapacity);
    const cropCount = unsignedRows(1);
    const cropRequiredCount = unsignedRows(1);
    const cropOverflow = unsignedRows(1);
    const joinOverflow = unsignedRows(1);
    const joinUncertainCount = unsignedRows(1);
    graph.add(
      new GPUPointInPolygonJoin({
        points: {kind: 'points', positions: split.output.positions, sourceIds: composedRows.view},
        polygons: makePolygonPort(graphFixture, fixture.polygon),
        spatialContext: split.spatialContext,
        polygonsSpatialContext: makeCloudSpatialContext(),
        boundaryRule: 'closed',
        candidateCapacity: pointCapacity,
        spatialSort: false,
        querySort: false,
        edgeSlabs: false,
        output: {
          pointFeatureRows: featureRows.view,
          matches: {
            ids: croppedParentRows.view,
            status: {
              count: cropCount.view,
              requiredCount: cropRequiredCount.view,
              overflow: cropOverflow.view
            }
          },
          status: {overflow: joinOverflow.view, uncertainCount: joinUncertainCount.view}
        }
      })
    );
    const croppedIntensities = unsignedRows(pointCapacity);
    graph.add(
      new GPUGather({
        id: 'gather-parent-intensities',
        source: view('uint32', fixture.parentIntensities, BYTE_OFFSET).view,
        indices: croppedParentRows.view,
        output: croppedIntensities.view
      })
    );

    const grid = makeGPURasterMetadata({
      width: 3,
      height: 3,
      origin: [CLOUD_ORIGIN[0], CLOUD_ORIGIN[1] + 3]
    });
    const parameters = getGPURasterSamplingParameterValues(
      {
        method: 'nearest',
        localOrigin: [split.origin[0], split.origin[1]]
      },
      grid
    );
    const sampled = floatRows(pointCapacity);
    const sampleValidity = unsignedRows(pointCapacity);
    graph.add(
      new GPURasterSampling({
        grid,
        values: view('float32', fixture.raster, BYTE_OFFSET).view,
        mask: view('uint32', fixture.rasterMask, BYTE_OFFSET).view,
        positions: split.output.positions,
        parameters: view('float32', parameters, BYTE_OFFSET).view,
        output: {values: sampled.view, validity: sampleValidity.view}
      })
    );

    // One graph is encoded repeatedly while the caller changes active rows, masks and XYZ bytes.
    for (const activeCount of [pointCapacity, 5, pointCapacity + 1, 0]) {
      if (activeCount === 5) {
        fixture.points[0] = [1.25, 1.25, 48];
        fixture.mask[4] = 2;
        sourcePositions.buffer.write(Float32Array.from(fixture.points[0]), SOURCE_POSITIONS_OFFSET);
        mask.buffer.write(fixture.mask, BYTE_OFFSET);
      }
      pointCount.buffer.write(Uint32Array.of(activeCount), BYTE_OFFSET);
      await graphFixture.run();
      const expected = evaluateCloudFixture(fixture, activeCount);
      const expectedMatches = expected.cropRows.length;
      const [
        sourceWithCanaries,
        positionsOut,
        elevationsOut,
        samplesOut,
        rowsOut,
        horizontalValidity,
        verticalValidity,
        rasterValidity
      ] = await Promise.all([
        readFloats(sourcePositions.buffer),
        readFloats(horizontalPositions.buffer),
        readFloats(elevations.buffer),
        readFloats(sampled.buffer, BYTE_OFFSET),
        readIntegers(sourceRows.buffer, BYTE_OFFSET),
        readIntegers(validity.buffer, BYTE_OFFSET),
        readIntegers(elevationValidity.buffer, BYTE_OFFSET),
        readIntegers(sampleValidity.buffer, BYTE_OFFSET)
      ]);
      // All finite values and coordinate arithmetic in this fixture are exact in float32.
      expect(sourceWithCanaries).toEqual([
        ...floatPrefix(SOURCE_POSITIONS_OFFSET),
        ...fixture.points.flat(),
        FLOAT_CANARY
      ]);
      expect(positionsOut).toEqual([
        ...floatPrefix(HORIZONTAL_POSITIONS_OFFSET),
        ...expected.rows.flatMap(row => row.position),
        FLOAT_CANARY
      ]);
      expect(elevationsOut).toEqual([
        ...floatPrefix(ELEVATIONS_OFFSET),
        ...expected.rows.map(row => row.elevation),
        FLOAT_CANARY
      ]);
      expect(samplesOut).toEqual(expected.rows.map(row => row.sample));
      expect(rowsOut).toEqual(expected.rows.map(row => row.row));
      expect(horizontalValidity).toEqual(expected.rows.map(row => row.validity));
      expect(verticalValidity).toEqual(expected.rows.map(row => row.elevationValidity));
      expect(rasterValidity).toEqual(expected.rows.map(row => row.sampleValidity));
      if (activeCount === pointCapacity) {
        // Host demonstration with absolute DEM values. 128.25 + 40 - 150 = 18.25.
        const firstElevation = elevationsOut[ELEVATIONS_OFFSET / Float32Array.BYTES_PER_ELEMENT];
        expect(split.origin[2] + firstElevation - samplesOut[0]).toBe(18.25);
      }
      expect(await readIntegers(complete.buffer, BYTE_OFFSET)).toEqual([expected.complete]);
      expect(await readIntegers(cropCount.buffer, BYTE_OFFSET)).toEqual([expectedMatches]);
      expect(await readIntegers(cropRequiredCount.buffer, BYTE_OFFSET)).toEqual([expectedMatches]);
      expect(await readIntegers(cropOverflow.buffer, BYTE_OFFSET)).toEqual([0]);
      expect(await readIntegers(joinOverflow.buffer, BYTE_OFFSET)).toEqual([0]);
      expect(await readIntegers(joinUncertainCount.buffer, BYTE_OFFSET)).toEqual([0]);
      expect(await readIntegers(featureRows.buffer, BYTE_OFFSET)).toEqual(
        expected.rows.map(row =>
          expected.cropRows.includes(row.row) ? 0 : GPU_SPATIAL_JOIN_NO_FEATURE
        )
      );
      expect(
        (await readIntegers(croppedParentRows.buffer, BYTE_OFFSET)).slice(0, expectedMatches)
      ).toEqual(expected.croppedParentRows);
      expect(
        (await readIntegers(croppedIntensities.buffer, BYTE_OFFSET)).slice(0, expectedMatches)
      ).toEqual(expected.croppedIntensities);
    }
  } finally {
    graphFixture.destroy();
  }
});

it.each([
  {
    name: 'relative projected CRS',
    inputContext: ABSOLUTE_CROP_CONTEXT,
    origin: [100, 0, 0] as const,
    positions: Float32Array.of(1, 1, 12, 101, 1, 13),
    polygon: Float32Array.of(0, 0, 2, 0, 2, 2, 0, 2),
    absolutePolygon: Float32Array.of(100, 0, 102, 0, 102, 2, 100, 2)
  },
  {
    name: 'linear longitude/latitude',
    inputContext: GEOGRAPHIC_CROP_CONTEXT,
    origin: [0, 0, 0] as const,
    positions: Float32Array.of(-73, 40, 12, -71, 40, 13),
    polygon: Float32Array.of(-74, 39, -72, 39, -72, 41, -74, 41)
  }
])('crops the cloud in its declared $name coordinates', async scene => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graphFixture = makeSpatialFixture(device);
  const {graph, view} = graphFixture;
  try {
    const horizontal = view('float32', new Float32Array(4));
    const split = new GPUPointCloudCoordinateViews({
      positions: view('float32x3', scene.positions).view,
      origin: scene.origin,
      spatialContext: scene.inputContext,
      output: {
        positions: graph.createDataView(horizontal.view.buffer, {format: 'float32x2', length: 2}),
        elevations: view('float32', new Float32Array(2)).view,
        sourceRows: view('uint32', new Uint32Array(2)).view,
        validity: view('uint32', new Uint32Array(2)).view,
        elevationValidity: view('uint32', new Uint32Array(2)).view,
        status: {complete: view('uint32', Uint32Array.of(OUTPUT_CANARY)).view}
      }
    });
    graph.add(split);
    const featureRows = view('uint32', new Uint32Array(2).fill(OUTPUT_CANARY));
    const overflow = view('uint32', Uint32Array.of(OUTPUT_CANARY));
    const {absolutePolygon} = scene;
    const polygonsSpatialContext: GPUSpatialContext = absolutePolygon
      ? {
          ...ABSOLUTE_CROP_CONTEXT,
          frame: {...ABSOLUTE_CROP_CONTEXT.frame, anchor: 'relative-origin', origin: [100, 0]}
        }
      : GEOGRAPHIC_CROP_CONTEXT;
    const joinProps = {
      points: {kind: 'points' as const, positions: split.output.positions},
      polygons: makePolygonPort(graphFixture, scene.polygon),
      spatialContext: split.spatialContext,
      polygonsSpatialContext,
      boundaryRule: 'closed' as const,
      candidateCapacity: 2,
      spatialSort: false,
      querySort: false,
      edgeSlabs: false,
      output: {pointFeatureRows: featureRows.view, status: {overflow: overflow.view}}
    };
    if (absolutePolygon) {
      // Interpreted as stored coordinates, the absolute ring would select row 1 instead of row 0.
      expect(
        () =>
          new GPUPointInPolygonJoin({
            ...joinProps,
            polygons: makePolygonPort(graphFixture, absolutePolygon),
            polygonsSpatialContext: ABSOLUTE_CROP_CONTEXT
          })
      ).toThrow(
        'polygonsSpatialContext incompatible spatial contexts: relative storage origins differ'
      );
    }
    graph.add(new GPUPointInPolygonJoin(joinProps));
    await graphFixture.run();
    expect(await readIntegers(featureRows.buffer)).toEqual([0, GPU_SPATIAL_JOIN_NO_FEATURE]);
    expect(await readIntegers(overflow.buffer)).toEqual([0]);
  } finally {
    graphFixture.destroy();
  }
});

it('copies finite storage words exactly without optional mask and count views', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graphFixture = makeSpatialFixture(device);
  const {graph, view} = graphFixture;
  try {
    const negativeZero = 0x80000000;
    const smallestSubnormal = 0x00000001;
    const negativeSubnormal = 0x80000001;
    const largestFinite = 0x7f7fffff;
    const infinity = 0x7f800000;
    const missing = 0x7fc00000;
    const sourcePositions = view(
      'float32x3',
      Uint32Array.of(negativeZero, smallestSubnormal, negativeSubnormal, largestFinite, 0, infinity)
    );
    const horizontalPositions = view('float32', new Float32Array(4));
    const elevations = view('float32', new Float32Array(2));
    const sourceRows = view('uint32', new Uint32Array(2).fill(OUTPUT_CANARY));
    const validity = view('uint32', new Uint32Array(2));
    const elevationValidity = view('uint32', new Uint32Array(2));
    const complete = view('uint32', Uint32Array.of(OUTPUT_CANARY));
    graph.add(
      new GPUPointCloudCoordinateViews({
        positions: sourcePositions.view,
        output: {
          positions: graph.createDataView(horizontalPositions.view.buffer, {
            format: 'float32x2',
            length: 2
          }),
          elevations: elevations.view,
          sourceRows: sourceRows.view,
          validity: validity.view,
          elevationValidity: elevationValidity.view,
          status: {complete: complete.view}
        }
      })
    );
    await graphFixture.run();
    expect(await readIntegers(horizontalPositions.buffer)).toEqual([
      negativeZero,
      smallestSubnormal,
      largestFinite,
      0
    ]);
    expect(await readIntegers(elevations.buffer)).toEqual([negativeSubnormal, missing]);
    expect(await readIntegers(sourceRows.buffer)).toEqual([0, 1]);
    expect(await readIntegers(validity.buffer)).toEqual([1, 1]);
    expect(await readIntegers(elevationValidity.buffer)).toEqual([1, 0]);
    expect(await readIntegers(complete.buffer)).toEqual([1]);
  } finally {
    graphFixture.destroy();
  }
});

it('publishes completeness for an empty source without binding row storage', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graphFixture = makeSpatialFixture(device);
  const {graph, view} = graphFixture;
  try {
    const positions = view('float32x3', new Float32Array());
    const pointCount = view('uint32', Uint32Array.of(1), BYTE_OFFSET);
    const complete = view('uint32', Uint32Array.of(OUTPUT_CANARY), BYTE_OFFSET);
    const horizontalStorage = view('float32', Float32Array.of(100));
    const emptyUint32 = () => view('uint32', new Uint32Array()).view;
    graph.add(
      new GPUPointCloudCoordinateViews({
        positions: positions.view,
        pointCount: pointCount.view,
        output: {
          positions: graph.createDataView(horizontalStorage.view.buffer, {
            format: 'float32x2',
            length: 0,
            byteOffset: BYTE_OFFSET
          }),
          elevations: view('float32', new Float32Array()).view,
          sourceRows: emptyUint32(),
          validity: emptyUint32(),
          elevationValidity: emptyUint32(),
          status: {complete: complete.view}
        }
      })
    );
    await graphFixture.run();
    expect(await readIntegers(complete.buffer, BYTE_OFFSET)).toEqual([0]);
    pointCount.buffer.write(Uint32Array.of(0), BYTE_OFFSET);
    await graphFixture.run();
    expect(await readIntegers(complete.buffer, BYTE_OFFSET)).toEqual([1]);
    expect(await readFloats(horizontalStorage.buffer)).toEqual([100]);
  } finally {
    graphFixture.destroy();
  }
});
