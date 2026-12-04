// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {LASColumnLoader} from '@loaders.gl/pointclouds/las/bundled';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {GPUPointCloudCoordinateViews} from '../../../src/pointcloud-analysis/coordinate-views/index';
import {LASPointCloud} from '../../../src/pointcloud-analysis/las-columns/index';
import {GPUPointCloudFeatures} from '../../../src/pointcloud-analysis/operations/gpu-pointcloud-features';
import {GPUPointCloudSurfaces} from '../../../src/pointcloud-analysis/operations/gpu-pointcloud-surfaces';
import {makeGPURasterMetadata} from '../../../src/raster-analysis/raster-grid/gpu-raster-grid';
import {GPURasterSampling} from '../../../src/raster-analysis/raster-sampling/gpu-raster-sampling';
import {getGPURasterSamplingParameterValues} from '../../../src/raster-analysis/raster-sampling/raster-sampling-parameters';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {makeSpatialFixture, readFloats, readIntegers} from '../../spatial-test-utils';
import {
  LAS_CLASSIFICATIONS,
  LAS_CLOUD_OPTIONS,
  LAS_GPS_TIME,
  LAS_INTENSITY,
  LAS_LOCAL_CONTEXT,
  LAS_LOCAL_POSITIONS,
  LAS_NUMBER_OF_RETURNS,
  LAS_ORIGIN,
  LAS_POSITIONS,
  LAS_RETURN_NUMBER,
  getLASFeatureReference,
  getLASSurfaceReference,
  loadLASFixture,
  makeLASFixture,
  readLASGPSWords
} from './las-point-cloud-reference';

it('feeds local LAS views to surfaces and features, preserving the source rows and dimensions', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  const buffersToDestroy: Buffer[] = [];
  const makeBuffer = (byteLength: number): Buffer => {
    const buffer = device.createBuffer({
      data: new Uint32Array(byteLength / 4).fill(0x7f800000),
      usage: Buffer.STORAGE | Buffer.COPY_DST | Buffer.COPY_SRC
    });
    buffersToDestroy.push(buffer);
    return buffer;
  };
  try {
    const cloud = new LASPointCloud(loadLASFixture(), {...LAS_CLOUD_OPTIONS, sourceRowOffset: 100});
    const buffers = {
      positions: makeBuffer(76),
      sourceRows: makeBuffer(24),
      classifications: makeBuffer(24),
      intensity: makeBuffer(24),
      returnNumber: makeBuffer(24),
      numberOfReturns: makeBuffer(24),
      gpsTime: makeBuffer(48)
    };
    const {graph} = fixture;
    const views = cloud.addToGraph(graph, {
      positions: importGraphBuffer(graph, 'las-xyz', buffers.positions, 'float32x3', 6),
      sourceRows: importGraphBuffer(graph, 'las-rows', buffers.sourceRows, 'uint32', 6),
      classifications: importGraphBuffer(graph, 'las-class', buffers.classifications, 'uint32', 6),
      intensity: importGraphBuffer(graph, 'las-intensity', buffers.intensity, 'uint32', 6),
      returnNumber: importGraphBuffer(graph, 'las-return', buffers.returnNumber, 'uint32', 6),
      numberOfReturns: importGraphBuffer(
        graph,
        'las-returns',
        buffers.numberOfReturns,
        'uint32',
        6
      ),
      gpsTime: importGraphBuffer(graph, 'las-time', buffers.gpsTime, 'uint32x2', 6)
    });
    expect(views.positions.format).toBe('float32x3');
    expect(views.positions.length).toBe(6);
    expect(views.positions.byteStride).toBe(12);
    expect(views.gpsTime?.format).toBe('uint32x2');
    expect(views.gpsTime?.length).toBe(6);
    expect(views.gpsTime?.byteStride).toBe(8);
    const classifications = views.classifications;
    if (!classifications) throw new Error('LAS fixture must have classifications');
    const terrain = fixture.view('float32', new Float32Array(4).fill(NaN));
    const surface = fixture.view('float32', new Float32Array(4).fill(NaN));
    const canopy = fixture.view('float32', new Float32Array(4).fill(NaN));
    const coverage = fixture.view('uint32', new Uint32Array(4).fill(0xffffffff));
    fixture.graph.add(
      new GPUPointCloudSurfaces({
        positions: views.positions,
        classifications,
        grid: {
          origin: [-2 / 1024, -6 / 1024],
          cellSize: 4 / 1024,
          width: 1,
          height: 4,
          rowDirection: 'north'
        },
        output: {
          terrain: terrain.view,
          surface: surface.view,
          canopy: canopy.view,
          coverage: coverage.view
        }
      })
    );
    const indices = fixture.view('uint32', new Uint32Array([0, 1, 2, 3, 4, 5]));
    const counts = fixture.view('uint32', new Uint32Array([6]));
    const normals = fixture.view('float32x3', new Float32Array(3).fill(NaN));
    const eigenvalues = fixture.view('float32x3', new Float32Array(3).fill(NaN));
    const covariance = fixture.view('float32', new Float32Array(6).fill(NaN));
    const shapes = fixture.view('float32x3', new Float32Array(3).fill(NaN));
    const status = fixture.view('uint32', new Uint32Array([0xffffffff]));
    fixture.graph.add(
      new GPUPointCloudFeatures({
        positions: views.positions,
        indices: indices.view,
        counts: counts.view,
        capacity: 6,
        output: {
          normals: normals.view,
          eigenvalues: eigenvalues.view,
          covariance: covariance.view,
          shapes: shapes.view,
          status: status.view
        }
      })
    );
    await fixture.run();

    // Positions, surface extrema and their differences are binary rationals in this fixture.
    expect(await readFloats(buffers.positions)).toEqual([...LAS_LOCAL_POSITIONS, Infinity]);
    expect(await readIntegers(buffers.sourceRows)).toEqual([100, 101, 102, 103, 104, 105]);
    expect(await readIntegers(buffers.classifications)).toEqual(LAS_CLASSIFICATIONS);
    expect(await readIntegers(buffers.intensity)).toEqual(LAS_INTENSITY);
    expect(await readIntegers(buffers.returnNumber)).toEqual(LAS_RETURN_NUMBER);
    expect(await readIntegers(buffers.numberOfReturns)).toEqual(LAS_NUMBER_OF_RETURNS);
    expect(readLASGPSWords(await readIntegers(buffers.gpsTime))).toEqual(LAS_GPS_TIME);
    const surfaces = getLASSurfaceReference();
    expect(await readFloats(terrain.buffer)).toEqual(surfaces.terrain);
    expect(await readFloats(surface.buffer)).toEqual(surfaces.surface);
    expect(await readFloats(canopy.buffer)).toEqual(surfaces.canopy);
    expect(await readIntegers(coverage.buffer)).toEqual(surfaces.coverage);
    const features = getLASFeatureReference();
    expectWithin(await readFloats(covariance.buffer), features.covariance, 1e-11);
    expectWithin(await readFloats(eigenvalues.buffer), features.eigenvalues, 1e-11);
    expectWithin(await readFloats(normals.buffer), features.normal, 1e-6);
    expectWithin(await readFloats(shapes.buffer), features.shapes, 1e-6);
    expect(await readIntegers(status.buffer)).toEqual(features.status);
  } finally {
    fixture.destroy();
    buffersToDestroy.forEach(buffer => buffer.destroy());
  }
});

it.each([
  false,
  true
])('preserves source raster locations after LAS XY split (relative frame %s)', async declared => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  const {graph, view} = fixture;
  try {
    const source = LASColumnLoader.parseSync(makeLASFixture(), {
      las: {shape: 'arrow', fp64: true, columns: []}
    });
    const cloud = new LASPointCloud(
      source,
      declared
        ? {
            spatialContext: {
              ...LAS_LOCAL_CONTEXT,
              frame: {
                id: 'survey',
                kind: 'crs',
                anchor: 'relative-origin',
                origin: [LAS_ORIGIN[0] - 10, LAS_ORIGIN[1] - 20]
              }
            }
          }
        : LAS_CLOUD_OPTIONS
    );
    const views = cloud.addToGraph(graph, {
      positions: view('float32x3', new Float32Array(18)).view,
      sourceRows: view('uint32', new Uint32Array(6)).view
    });
    const horizontal = view('float32', new Float32Array(12).fill(NaN));
    const elevations = view('float32', new Float32Array(6).fill(NaN));
    const split = new GPUPointCloudCoordinateViews({
      ...cloud.frame,
      positions: views.positions,
      output: {
        positions: graph.createDataView(horizontal.view.buffer, {format: 'float32x2', length: 6}),
        elevations: elevations.view,
        sourceRows: view('uint32', new Uint32Array(6)).view,
        validity: view('uint32', new Uint32Array(6)).view,
        elevationValidity: view('uint32', new Uint32Array(6)).view,
        status: {complete: view('uint32', Uint32Array.of(0xffffffff)).view}
      }
    });
    graph.add(split);
    expect(cloud.frame.origin).toEqual(
      declared ? [LAS_ORIGIN[0] - 10, LAS_ORIGIN[1] - 20, LAS_ORIGIN[2]] : LAS_ORIGIN
    );
    expect(split.spatialContext.frame).toEqual(cloud.frame.spatialContext.frame);
    const grid = makeGPURasterMetadata({
      width: 3,
      height: 3,
      origin: [LAS_ORIGIN[0] - 1.5, LAS_ORIGIN[1] + 1.5]
    });
    const parameters = getGPURasterSamplingParameterValues(
      {method: 'nearest', localOrigin: [split.origin[0], split.origin[1]]},
      grid
    );
    const sampled = view('float32', new Float32Array(6).fill(NaN));
    const sampleValidity = view('uint32', new Uint32Array(6));
    graph.add(
      new GPURasterSampling({
        grid,
        values: view('float32', Float32Array.of(1, 2, 3, 4, 16, 6, 7, 8, 9)).view,
        positions: split.output.positions,
        parameters: view('float32', parameters).view,
        output: {values: sampled.view, validity: sampleValidity.view}
      })
    );
    await fixture.run();
    const storedXY = await readFloats(horizontal.buffer);
    expect(storedXY.map((value, index) => value + split.origin[index % 2])).toEqual(
      LAS_POSITIONS.filter((_, index) => index % 3 !== 2)
    );
    expect(await readFloats(sampled.buffer)).toEqual([16, 16, 16, 16, 16, 16]);
    expect(await readIntegers(sampleValidity.buffer)).toEqual([1, 1, 1, 1, 1, 1]);
    expect((await readFloats(elevations.buffer)).map(value => value + split.origin[2])).toEqual(
      LAS_POSITIONS.filter((_, index) => index % 3 === 2)
    );
  } finally {
    fixture.destroy();
  }
});

function expectWithin(actual: number[], reference: number[], tolerance: number): void {
  expect(actual).toHaveLength(reference.length);
  actual.forEach((value, index) => {
    expect(Number.isFinite(value)).toBe(true);
    expect(Math.abs(value - reference[index])).toBeLessThanOrEqual(tolerance);
  });
}
