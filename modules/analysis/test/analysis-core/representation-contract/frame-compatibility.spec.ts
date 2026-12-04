// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUPairwisePointDistance} from '@luma.gl/graph/geospatial';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {GPUMeshNormals} from '@luma.gl/graph/gpu-geometry';
import * as arrow from 'apache-arrow';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {GPURepresentationHandoff} from '../../../src/analysis-core/representation-contract/gpu-representation-handoff';
import {
  prepareGeoArrowGeometryPort,
  uploadGeoArrowGeometryPort,
  type UploadedGeoArrowGeometryPort
} from '../../../src/geospatial-analysis/geoarrow-ports/index';
import {GPUPointInPolygonJoin} from '../../../src/gpu-spatial-analysis/spatial-join/gpu-point-in-polygon-join';
import {GPU_SPATIAL_JOIN_NO_FEATURE} from '../../../src/gpu-spatial-analysis/spatial-join/spatial-join-types';
import {GPUPointCloudCoordinateViews} from '../../../src/pointcloud-analysis/coordinate-views/index';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {makeSpatialFixture, readFloats, readIntegers} from '../../spatial-test-utils';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {
  getSurveyDistancesOnCPU,
  POINT_CLOUD_POSITIONS,
  SURVEY_MESH_DESCRIPTOR,
  SURVEY_POINT_XY_DESCRIPTOR,
  VECTOR_FRAME,
  VECTOR_POSITIONS
} from './frame-compatibility-reference';

it('checks a point cloud XY to vector handoff before GPU distance work', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device, {id: 'survey-distances'});
  const buffers: Buffer[] = [];
  try {
    const cloudBuffer = createInputBuffer(
      device,
      Float32Array.from(POINT_CLOUD_POSITIONS.flatMap(([easting, northing]) => [easting, northing]))
    );
    buffers.push(cloudBuffer);
    const vectorBuffer = createInputBuffer(device, Float32Array.from(VECTOR_POSITIONS.flat()));
    buffers.push(vectorBuffer);
    const distanceBuffer = createOutputBuffer(device, 2);
    buffers.push(distanceBuffer);
    const left = importGraphBuffer(graph, 'cloud-xy', cloudBuffer, 'float32x2', 2);
    const right = importGraphBuffer(graph, 'vector-xy', vectorBuffer, 'float32x2', 2);
    const output = importGraphBuffer(graph, 'distances', distanceBuffer, 'float32', 2);
    const views = {positions: left};
    const shiftedOrigin = [500_009, 4_100_001] as const;
    expect(getSurveyDistancesOnCPU(shiftedOrigin)[0]).toBe(13);
    expect(
      () =>
        new GPURepresentationHandoff(
          'survey-distances',
          SURVEY_POINT_XY_DESCRIPTOR,
          views,
          {...VECTOR_FRAME, origin: shiftedOrigin},
          'horizontal'
        )
    ).toThrow('survey-distances frame.origin must match expectedFrame.origin');
    const handoff = new GPURepresentationHandoff(
      'survey-distances',
      SURVEY_POINT_XY_DESCRIPTOR,
      views,
      VECTOR_FRAME,
      'horizontal'
    );
    new GPUPairwisePointDistance({
      id: 'survey-distances',
      left: handoff.views.positions,
      right,
      output
    }).addToGraph(graph);
    const compiled = graph.compile();
    try {
      submitGraph(device, compiled);
      const distances = await readFloat32(distanceBuffer);
      expect(distances).toHaveLength(2);
      for (const [row, expected] of getSurveyDistancesOnCPU().entries()) {
        expect(Number.isFinite(distances[row])).toBe(true);
        expect(Math.abs(distances[row] - expected)).toBeLessThanOrEqual(1e-6);
      }
    } finally {
      compiled.destroy();
    }
  } finally {
    for (const buffer of buffers.reverse()) buffer.destroy();
  }
});

it('checks mesh winding in an accepted XYZ frame', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const positions = fixture.view('float32x3', Float32Array.of(1, 2, 3, 4, 2, 3, 1, 4, 3));
    const indices = fixture.view('uint32', Uint32Array.of(0, 1, 2));
    const normals = fixture.view('float32x3', new Float32Array(3));
    const views = {positions: positions.view, indices: indices.view};
    const expectedFrame = {
      ...SURVEY_MESH_DESCRIPTOR.frame,
      coordinateReferenceSystem: {authority: 'urn:ogc:def:crs:EPSG::32633'}
    };
    expect(
      () =>
        new GPURepresentationHandoff('survey-mesh', SURVEY_MESH_DESCRIPTOR, views, {
          ...expectedFrame,
          axes: ['north', 'east', 'up']
        })
    ).toThrow('survey-mesh frame.axes must match expectedFrame.axes in storage order');
    const handoff = new GPURepresentationHandoff(
      'survey-mesh',
      SURVEY_MESH_DESCRIPTOR,
      views,
      expectedFrame
    );
    fixture.graph.add(
      new GPUMeshNormals({
        id: 'survey-mesh',
        ...handoff.views,
        normals: normals.view,
        areaWeighted: true
      })
    );
    await fixture.run();
    // The legs advance three meters east and two meters north. Twice the area is six square
    // meters and the winding points up. Swapping the stored horizontal axes flips its sign.
    const normal = await readFloats(normals.buffer);
    expect(normal.map((value, axis) => (axis < 2 ? Math.abs(value) : value))).toEqual([0, 0, 6]);
  } finally {
    fixture.destroy();
  }
});

it('refuses a cloud crop against rebased GeoArrow polygons before declaring the join', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  const {graph, view} = fixture;
  const uploads: UploadedGeoArrowGeometryPort[] = [];
  try {
    const pointCount = 2;
    const cloud = view('float32x3', Float32Array.of(0, 0, 3, 100, 0, 5));
    const horizontal = view('float32', new Float32Array(2 * pointCount));
    const unsignedRows = (length: number) => view('uint32', new Uint32Array(length));
    const split = new GPUPointCloudCoordinateViews({
      positions: cloud.view,
      origin: [0, 0, 0],
      output: {
        positions: graph.createDataView(horizontal.view.buffer, {
          format: 'float32x2',
          length: pointCount
        }),
        elevations: view('float32', new Float32Array(pointCount)).view,
        sourceRows: unsignedRows(pointCount).view,
        validity: unsignedRows(pointCount).view,
        elevationValidity: unsignedRows(pointCount).view,
        status: {complete: unsignedRows(1).view}
      }
    });
    const declaredFrame = {id: 'survey', axes: ['x', 'y'], units: ['native', 'native']} as const;
    const pointsFrame = {
      ...declaredFrame,
      spatialContext: split.spatialContext,
      origin: [split.origin[0], split.origin[1]] as const,
      epoch: 2020.25
    };
    const pointFeatureRows = unsignedRows(pointCount);
    const overflow = unsignedRows(1);
    const buildJoin = (id: string, localOrigin: readonly [number, number], epoch: number) => {
      const prepared = prepareGeoArrowGeometryPort(makeOffsetPolygonTable(epoch), {localOrigin});
      const uploaded = uploadGeoArrowGeometryPort(graph, prepared, id);
      uploads.push(uploaded);
      const polygons = uploaded.geometry;
      if (polygons.kind !== 'polygons') throw new Error('Expected the uploaded polygon port');
      const uploadedEpoch = uploaded.frame.metadata?.['epoch'];
      if (typeof uploadedEpoch !== 'number')
        throw new Error('Expected the uploaded coordinate epoch');
      return new GPUPointInPolygonJoin({
        id: 'cloud-polygon-crop',
        points: {
          kind: 'points',
          positions: split.output.positions,
          sourceIds: split.output.sourceRows
        },
        polygons,
        spatialContext: split.spatialContext,
        representationFrames: {
          points: pointsFrame,
          polygons: {...declaredFrame, origin: uploaded.frame.localOrigin, epoch: uploadedEpoch}
        },
        candidateCapacity: pointCount,
        spatialSort: false,
        querySort: false,
        edgeSlabs: false,
        boundaryRule: 'closed',
        output: {pointFeatureRows: pointFeatureRows.view, status: {overflow: overflow.view}}
      });
    };
    // The world rectangle [99, 101] × [-1, 1] would enclose the stored point (0, 0)
    // after subtracting 100 from the polygon only.
    expect(() => buildJoin('shifted-polygon', [100, 0], 2020.25)).toThrow(
      'cloud-polygon-crop frame.origin must match expectedFrame.origin'
    );
    expect(() => buildJoin('different-epoch-polygon', [0, 0], 2019.25)).toThrow(
      'cloud-polygon-crop frame.epoch must match expectedFrame.epoch'
    );
    graph.add(split);
    graph.add(buildJoin('aligned-polygon', [0, 0], 2020.25));
    await fixture.run();
    expect(await readIntegers(pointFeatureRows.buffer)).toEqual([GPU_SPATIAL_JOIN_NO_FEATURE, 0]);
    expect(await readIntegers(overflow.buffer)).toEqual([0]);
  } finally {
    fixture.destroy();
    for (const upload of uploads) upload.destroy();
  }
});

function makeOffsetPolygonTable(epoch: number): arrow.Table {
  const point = new arrow.FixedSizeList(2, new arrow.Field('xy', new arrow.Float64(), false));
  const ring = new arrow.List(new arrow.Field('vertices', point, false));
  const polygon = new arrow.List(new arrow.Field('rings', ring, false));
  const vector = arrow.vectorFromArray(
    [
      [
        [
          [99, -1],
          [101, -1],
          [101, 1],
          [99, 1],
          [99, -1]
        ]
      ]
    ],
    polygon
  );
  const schema = new arrow.Schema([
    new arrow.Field(
      'shape',
      polygon,
      true,
      new Map([
        ['ARROW:extension:name', 'geoarrow.polygon'],
        ['ARROW:extension:metadata', JSON.stringify({epoch})]
      ])
    )
  ]);
  const data = arrow.makeData({
    type: new arrow.Struct(schema.fields),
    length: 1,
    children: [vector.data[0]]
  });
  return new arrow.Table(schema, [new arrow.RecordBatch(schema, data)]);
}
