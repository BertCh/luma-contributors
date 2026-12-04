// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {makeArrowVectorFromArray} from '@luma.gl/graph/arrow';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {LASColumnLoader, type LASMetadata} from '@loaders.gl/pointclouds/las/bundled';
import * as arrow from 'apache-arrow';
import {expect, it, vi} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  LASPointCloud,
  type LASPointCloudSpatialContext
} from '../../../src/pointcloud-analysis/las-columns/index';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';
import {
  LAS_CLASSIFICATIONS,
  LAS_CLOUD_OPTIONS,
  LAS_GPS_TIME,
  LAS_INTENSITY,
  LAS_LOAD_OPTIONS,
  LAS_LOCAL_CONTEXT,
  LAS_LOCAL_POSITIONS,
  LAS_NUMBER_OF_RETURNS,
  LAS_ORIGIN,
  LAS_POSITIONS,
  LAS_RETURN_NUMBER,
  LAS_SCALE,
  loadLASFixture,
  makeLASFixture,
  makeLASMeshFixture,
  readLASGPSWords
} from './las-point-cloud-reference';

function makeRawPositions() {
  return new arrow.Table({
    POSITION: makeArrowVectorFromArray(
      new Int32Array([-1, 0, 0, 1, 0, 0, 0, -2, 0, 0, 2, 0, 0, 0, -3, 0, 0, 3]),
      new arrow.Int32(),
      3
    )
  });
}

function makeScaledPositions(positions: Float64Array) {
  return new arrow.Table({POSITION: makeArrowVectorFromArray(positions, new arrow.Float64(), 3)});
}

it.each([
  ['LASColumnLoader Arrow result', loadLASFixture],
  ['packed mesh', makeLASMeshFixture]
] as const)('maps scaled coordinates from a %s without scaling them again', (_label, load) => {
  const cloud = new LASPointCloud(load(), {...LAS_CLOUD_OPTIONS, sourceRowOffset: 30});
  expect(cloud.pointCount).toBe(6);
  expect(cloud.frame.origin).toEqual(LAS_ORIGIN);
  expect(cloud.gpsTimeEncoding?.globalEncoding).toBe(0);
  expect(Array.from(cloud.data.positions)).toEqual(LAS_LOCAL_POSITIONS);
  expect(Array.from(cloud.data.sourceRows)).toEqual([30, 31, 32, 33, 34, 35]);
  expect(Array.from(cloud.data.classifications!)).toEqual(LAS_CLASSIFICATIONS);
  expect(Array.from(cloud.data.intensity!)).toEqual(LAS_INTENSITY);
  expect(Array.from(cloud.data.returnNumber!)).toEqual(LAS_RETURN_NUMBER);
  expect(Array.from(cloud.data.numberOfReturns!)).toEqual(LAS_NUMBER_OF_RETURNS);
  expect(readLASGPSWords(cloud.data.gpsTime!)).toEqual(LAS_GPS_TIME);
  expect(Array.from(cloud.data.positions, (value, index) => value + LAS_ORIGIN[index % 3])).toEqual(
    LAS_POSITIONS
  );
});

it('accepts the direct loader result and the same result after worker transport', () => {
  expect(
    () => new LASPointCloud(LASColumnLoader.parseSync(makeLASFixture(), LAS_LOAD_OPTIONS))
  ).toThrow(
    'las-point-cloud spatialContext must declare Cartesian XYZ with one common linear unit'
  );
  const direct = new LASPointCloud(
    LASColumnLoader.parseSync(makeLASFixture(), LAS_LOAD_OPTIONS),
    LAS_CLOUD_OPTIONS
  );
  const workerResult = LASColumnLoader.serializeWorkerResult(loadLASFixture());
  const transported = LASColumnLoader.deserializeWorkerResult(
    structuredClone(workerResult),
    LAS_LOAD_OPTIONS
  );
  const cloud = new LASPointCloud(transported, LAS_CLOUD_OPTIONS);
  expect(cloud.frame.origin).toEqual(direct.frame.origin);
  expect(cloud.data).toEqual(direct.data);
  expect(cloud.gpsTimeEncoding).toEqual(direct.gpsTimeEncoding);
});

it('maps the actual loader mesh converter when the transported batches carry metadata', () => {
  const loaded = loadLASFixture();
  if (!('data' in loaded)) throw new Error('expected an Arrow LAS result');
  // Simulate the batch metadata contract of Arrow 21 on this Arrow 17 fixture. The loader's
  // worker transport preserves the map and invokes the real mesh converter on the caller.
  for (const batch of loaded.data.batches) {
    if (!Reflect.has(batch, 'metadata')) {
      Object.defineProperty(batch, 'metadata', {value: new Map<string, string>()});
    }
  }
  const mesh = LASColumnLoader.deserializeWorkerResult(
    structuredClone(LASColumnLoader.serializeWorkerResult(loaded)),
    {las: {...LAS_LOAD_OPTIONS.las, shape: 'mesh'}}
  );
  if (!('attributes' in mesh)) throw new Error('expected a transported LAS mesh');
  const cloud = new LASPointCloud(mesh, LAS_CLOUD_OPTIONS);
  expect(Array.from(cloud.data.positions)).toEqual(LAS_LOCAL_POSITIONS);
  expect(Array.from(cloud.data.classifications!)).toEqual(LAS_CLASSIFICATIONS);
  expect(readLASGPSWords(cloud.data.gpsTime!)).toEqual(LAS_GPS_TIME);
});

// The installed converter expects native RecordBatch metadata on the ordinary LAS decode path.
it.skipIf(!('metadata' in arrow.RecordBatch.prototype))(
  'maps the actual LAS mesh output when the Arrow runtime supports batch metadata',
  () => {
    const mesh = LASColumnLoader.parseSync(makeLASFixture(), {
      las: {...LAS_LOAD_OPTIONS.las, shape: 'mesh'}
    });
    const cloud = new LASPointCloud(mesh, LAS_CLOUD_OPTIONS);
    expect(Array.from(cloud.data.positions)).toEqual(LAS_LOCAL_POSITIONS);
    expect(readLASGPSWords(cloud.data.gpsTime!)).toEqual(LAS_GPS_TIME);
    const narrowed = LASColumnLoader.parseSync(makeLASFixture(), {
      las: {...LAS_LOAD_OPTIONS.las, shape: 'mesh', fp64: false}
    });
    expect(() => new LASPointCloud(narrowed, LAS_CLOUD_OPTIONS)).toThrow(
      'load with las.fp64: true'
    );
  }
);

it('applies the per-axis LAS transform to raw signed integers; uses a shared supplied origin', () => {
  // IPC reconstructs the logical Int32 child as the generic signed 32-bit Int type.
  const data = arrow.tableFromIPC(arrow.tableToIPC(makeRawPositions()));
  const suppliedOrigin: [number, number, number] = [LAS_ORIGIN[0] - 1 / 1024, LAS_ORIGIN[1], 119];
  const cloud = new LASPointCloud(
    {data, loaderData: {scale: LAS_SCALE, offset: LAS_ORIGIN}},
    {...LAS_CLOUD_OPTIONS, origin: suppliedOrigin}
  );
  suppliedOrigin[0] = 0;
  expect(cloud.frame.origin).toEqual([799999.9990234375, 4500000, 119]);
  expect(Array.from(cloud.data.positions)).toEqual([
    0,
    0,
    1,
    2 / 1024,
    0,
    1,
    1 / 1024,
    -1 / 256,
    1,
    1 / 1024,
    1 / 256,
    1,
    1 / 1024,
    0,
    253 / 256,
    1 / 1024,
    0,
    259 / 256
  ]);
  expect(cloud.data.classifications).toBeUndefined();
  expect(cloud.data.gpsTime).toBeUndefined();
});

it('preserves sliced Arrow chunks, optional columns and the global row offset', () => {
  const loaded = loadLASFixture();
  if (!('data' in loaded)) throw new Error('expected an Arrow LAS result');
  const {data, loaderData} = loaded;
  const sliced = data.slice(1, 3).concat(data.slice(4, 6));
  const cloud = new LASPointCloud(
    {data: sliced, loaderData},
    {...LAS_CLOUD_OPTIONS, origin: LAS_ORIGIN, sourceRowOffset: 8}
  );
  // sourceRows identifies the supplied contiguous batch, while physical Arrow slices may have
  // different buffer offsets. The adapter preserves their logical row order and column alignment.
  expect(Array.from(cloud.data.positions)).toEqual([
    ...LAS_LOCAL_POSITIONS.slice(3, 9),
    ...LAS_LOCAL_POSITIONS.slice(12, 18)
  ]);
  expect(Array.from(cloud.data.sourceRows)).toEqual([8, 9, 10, 11]);
  expect(Array.from(cloud.data.intensity!)).toEqual([65535, 267, 4096, 0]);
  expect(readLASGPSWords(cloud.data.gpsTime!)).toEqual([
    LAS_GPS_TIME[1],
    LAS_GPS_TIME[2],
    LAS_GPS_TIME[4],
    LAS_GPS_TIME[5]
  ]);
  const empty = new LASPointCloud({data: data.slice(0, 0), loaderData}, LAS_CLOUD_OPTIONS);
  expect(empty.frame.origin).toEqual([0, 0, 0]);
  expect(empty.pointCount).toBe(0);
  expect(empty.data.positions).toHaveLength(0);
  expect(empty.data.gpsTime).toHaveLength(0);
});

it('refuses missing, wrongly shaped, narrowed and nullable positions', () => {
  expect(() => new LASPointCloud({data: new arrow.Table()}, LAS_CLOUD_OPTIONS)).toThrow(
    'las-point-cloud POSITION must be present'
  );
  const twoAxes = makeArrowVectorFromArray(new Float64Array([1, 2]), new arrow.Float64(), 2);
  expect(
    () => new LASPointCloud({data: new arrow.Table({POSITION: twoAxes})}, LAS_CLOUD_OPTIONS)
  ).toThrow('las-point-cloud POSITION must contain packed Int32 raw or Float64 scaled XYZ triples');
  for (const result of [loadLASFixture(false), makeLASMeshFixture(false)]) {
    expect(() => new LASPointCloud(result, LAS_CLOUD_OPTIONS)).toThrow('load with las.fp64: true');
  }
  const nullable = arrow.vectorFromArray(
    [[1, null, 3]],
    new arrow.FixedSizeList(3, new arrow.Field('value', new arrow.Float64(), true))
  );
  expect(
    () => new LASPointCloud({data: new arrow.Table({POSITION: nullable})}, LAS_CLOUD_OPTIONS)
  ).toThrow('las-point-cloud POSITION must contain no null rows or coordinates');
  const mesh = makeLASMeshFixture();
  mesh.attributes['POSITION'] = {...mesh.attributes['POSITION'], size: 2};
  expect(() => new LASPointCloud(mesh, LAS_CLOUD_OPTIONS)).toThrow(
    'las-point-cloud POSITION must contain complete packed XYZ triples'
  );
});

it('refuses missing raw transform, nonfinite positions or origin, and float32 overflow', () => {
  const data = makeRawPositions();
  expect(() => new LASPointCloud({data}, LAS_CLOUD_OPTIONS)).toThrow(
    'las-point-cloud loaderData.scale must contain'
  );
  expect(
    () =>
      new LASPointCloud(
        {data, loaderData: {scale: [1, 0, 1], offset: LAS_ORIGIN}},
        LAS_CLOUD_OPTIONS
      )
  ).toThrow('las-point-cloud loaderData.scale must contain');
  expect(
    () => new LASPointCloud({data, loaderData: {scale: LAS_SCALE}}, LAS_CLOUD_OPTIONS)
  ).toThrow('las-point-cloud loaderData.offset must contain');
  expect(
    () =>
      new LASPointCloud(
        {data: makeScaledPositions(new Float64Array([0, NaN, 0]))},
        LAS_CLOUD_OPTIONS
      )
  ).toThrow('las-point-cloud POSITION must decode to finite XYZ');
  expect(
    () => new LASPointCloud(loadLASFixture(), {...LAS_CLOUD_OPTIONS, origin: [0, 0, Infinity]})
  ).toThrow('las-point-cloud origin must contain exactly three finite binary64 coordinates');
  expect(
    () => new LASPointCloud(loadLASFixture(), {...LAS_CLOUD_OPTIONS, origin: [0, 0, 1e40]})
  ).toThrow('las-point-cloud POSITION relative to origin must be finite in float32');
});

it('requires Cartesian axes with compatible linear units and checks the source WKT', () => {
  const data = makeScaledPositions(new Float64Array([0.5, 0.5, 100]));
  const geographicWKT = 'GEOGCS["WGS 84",UNIT["degree",0.0174532925199433]]';
  const projectedWKT = 'PROJCS["Projected test source",UNIT["metre",1]]';
  const compoundWKT = `COMPD_CS["Mixed units",${projectedWKT},VERT_CS["Heights",UNIT["foot",0.3048]]]`;
  expect(
    () =>
      new LASPointCloud(
        {data},
        {
          spatialContext: {
            ...LAS_LOCAL_CONTEXT,
            coordinateSpace: 'longitude-latitude',
            metric: 'great-circle'
          }
        }
      )
  ).toThrow('las-point-cloud spatialContext.coordinateSpace must be planar Cartesian XYZ');
  expect(
    () =>
      new LASPointCloud(
        {data},
        {
          spatialContext: {...LAS_LOCAL_CONTEXT, axisMetersPerUnit: [1, 1, 0.3048]}
        }
      )
  ).toThrow('las-point-cloud spatialContext.axisMetersPerUnit must contain three equal');
  expect(
    () =>
      new LASPointCloud(
        {data},
        {
          spatialContext: {...LAS_LOCAL_CONTEXT, axisMetersPerUnit: [0.3048, 0.3048, 0.3048]}
        }
      )
  ).toThrow('las-point-cloud spatialContext.axisMetersPerUnit must agree');
  expect(
    () => new LASPointCloud({data, loaderData: {metadata: {wkt: geographicWKT}}}, LAS_CLOUD_OPTIONS)
  ).toThrow(
    'las-point-cloud loaderData.metadata.wkt must describe projected or local Cartesian XYZ'
  );
  expect(
    () => new LASPointCloud({data, loaderData: {metadata: {wkt: compoundWKT}}}, LAS_CLOUD_OPTIONS)
  ).toThrow('las-point-cloud loaderData.metadata.wkt axis units must agree');
  const cloud = new LASPointCloud(
    {data, loaderData: {metadata: {wkt: projectedWKT}}},
    LAS_CLOUD_OPTIONS
  );
  expect(cloud.frame.sourceWKT).toBe(projectedWKT);
  expect(cloud.frame.metersPerUnit).toBe(1);
  expect(cloud.frame.spatialContext.coordinateSpace).toBe('planar');
});

it('honors a declared storage origin for XY and selects Z independently', () => {
  const data = makeScaledPositions(new Float64Array([500010, 4100020, 118, 500012, 4100022, 122]));
  const spatialContext: LASPointCloudSpatialContext = {
    ...LAS_LOCAL_CONTEXT,
    frame: {
      id: 'utm32-site',
      kind: 'crs',
      crs: 'EPSG:32632',
      precision: 'float32-origin-relative',
      origin: [500000, 4100000]
    }
  };
  const cloud = new LASPointCloud({data}, {spatialContext});
  expect(cloud.frame.origin).toEqual([500000, 4100000, 120]);
  expect(cloud.frame.spatialContext.frame).toMatchObject({
    id: 'utm32-site',
    anchor: 'relative-origin',
    origin: [500000, 4100000]
  });
  expect(Array.from(cloud.data.positions)).toEqual([10, 20, -2, 12, 22, 2]);
  const matched = new LASPointCloud({data}, {spatialContext, origin: [500000, 4100000, 116]});
  expect(Array.from(matched.data.positions)).toEqual([10, 20, 2, 12, 22, 6]);
  expect(() => new LASPointCloud({data}, {spatialContext, origin: [500011, 4100021, 120]})).toThrow(
    'las-point-cloud origin XY must match the storage origin required by spatialContext.frame'
  );
});

it('accepts an equal-area projection with an explicit zero storage origin', () => {
  const data = makeScaledPositions(new Float64Array([10, 20, 118, 14, 24, 122]));
  const spatialContext: LASPointCloudSpatialContext = {
    ...LAS_LOCAL_CONTEXT,
    frame: {
      id: 'equal-area-site',
      kind: 'local-lambert-equal-area',
      anchor: 'projection-center',
      origin: [-122, 47],
      precision: 'float32-origin-relative'
    }
  };
  const cloud = new LASPointCloud({data}, {spatialContext, origin: [0, 0, 0]});
  expect(cloud.frame.origin).toEqual([0, 0, 0]);
  expect(cloud.frame.spatialContext.frame).toEqual(spatialContext.frame);
  expect(Array.from(cloud.data.positions)).toEqual([10, 20, 118, 14, 24, 122]);
  expect(() => new LASPointCloud({data}, {spatialContext, origin: [12, 22, 120]})).toThrow(
    'las-point-cloud origin XY must match the storage origin required by spatialContext.frame'
  );
});

it('checks the horizontal WKT authority independently from base, vertical and compound IDs', () => {
  const data = makeScaledPositions(new Float64Array([500010, 4100020, 120]));
  const zone32WKT =
    'PROJCRS["UTM zone 32",BASEGEOGCRS["WGS 84",ID["EPSG",4326]],LENGTHUNIT["metre",1],ID["EPSG",32632]]';
  const compoundWKT = `COMPOUNDCRS["Site with heights",${zone32WKT},VERTCRS["Height",LENGTHUNIT["metre",1],ID["EPSG",5703]],ID["EPSG",7415]]`;
  const contextFor = (crs: string): LASPointCloudSpatialContext => ({
    ...LAS_LOCAL_CONTEXT,
    frame: {id: 'site', kind: 'crs', crs}
  });
  for (const wkt of [zone32WKT, compoundWKT]) {
    const source = {data, loaderData: {metadata: {wkt}}};
    expect(() => new LASPointCloud(source, {spatialContext: contextFor('EPSG:32633')})).toThrow(
      'las-point-cloud loaderData.metadata horizontal CRS identifiers must agree with spatialContext.frame.crs'
    );
    for (const crs of ['epsg:32632', 'urn:ogc:def:crs:EPSG::32632']) {
      const cloud = new LASPointCloud(source, {spatialContext: contextFor(crs)});
      expect(cloud.frame.spatialContext.frame?.id).toBe('site');
    }
    const implicit = new LASPointCloud(source, LAS_CLOUD_OPTIONS);
    expect(implicit.frame.spatialContext.frame).toMatchObject({
      id: 'EPSG:32632',
      crs: 'EPSG:32632'
    });
  }
});

it('checks model type, projected identity and linear units from resolved legacy GeoKeys', () => {
  const data = makeScaledPositions(new Float64Array([500010, 4100020, 120]));
  const sourceWithKeys = (keys: [number, number][]) => {
    const geotiff: NonNullable<LASMetadata['geotiff']> = {
      keyDirectory: {
        version: 1,
        keyRevision: 1,
        minorRevision: 0,
        entries: keys.map(([keyId, value]) => ({
          keyId,
          value,
          count: 1,
          tiffTagLocation: 0,
          valueOffset: value
        }))
      }
    };
    return {data, loaderData: {metadata: {geotiff}}};
  };
  expect(
    () =>
      new LASPointCloud(
        sourceWithKeys([
          [1024, 2],
          [2048, 4326]
        ]),
        LAS_CLOUD_OPTIONS
      )
  ).toThrow(
    'las-point-cloud loaderData.metadata.geotiff model type must describe projected Cartesian coordinates'
  );
  const projected = sourceWithKeys([
    [1024, 1],
    [3072, 32632],
    [3076, 9001],
    [4099, 9001]
  ]);
  const cloud = new LASPointCloud(projected, LAS_CLOUD_OPTIONS);
  expect(cloud.frame.spatialContext.frame?.crs).toBe('EPSG:32632');
  expect(
    () =>
      new LASPointCloud(projected, {
        spatialContext: {
          ...LAS_LOCAL_CONTEXT,
          frame: {id: 'other-zone', kind: 'crs', crs: 'EPSG:32633'}
        }
      })
  ).toThrow(
    'las-point-cloud loaderData.metadata horizontal CRS identifiers must agree with spatialContext.frame.crs'
  );
  const inconsistent = {
    ...projected,
    loaderData: {
      metadata: {
        ...projected.loaderData.metadata,
        wkt: 'PROJCS["Other zone",UNIT["metre",1],AUTHORITY["EPSG","32633"]]'
      }
    }
  };
  expect(() => new LASPointCloud(inconsistent, LAS_CLOUD_OPTIONS)).toThrow(
    'las-point-cloud loaderData.metadata horizontal CRS identifiers must agree'
  );
  expect(
    () =>
      new LASPointCloud(
        sourceWithKeys([
          [1024, 1],
          [3076, 9001],
          [4099, 9003]
        ]),
        LAS_CLOUD_OPTIONS
      )
  ).toThrow('las-point-cloud loaderData.metadata.geotiff linear units must be supported and agree');
});

it('refuses Float16 intensity with the bit pattern for 1.0 in both representations', () => {
  const position = makeScaledPositions(new Float64Array([1, 2, 3])).getChild('POSITION')!;
  const intensity = arrow.makeVector(
    arrow.makeData({type: new arrow.Float16(), data: new Uint16Array([0x3c00]), length: 1})
  );
  const data = new arrow.Table({POSITION: position, intensity});
  expect(() => new LASPointCloud({data}, LAS_CLOUD_OPTIONS)).toThrow(
    'las-point-cloud intensity must contain non-null Uint16Array scalars'
  );
  const mesh = makeLASMeshFixture();
  mesh.attributes['intensity'] = {
    value: new Uint16Array(6).fill(0x3c00),
    size: 1,
    componentType: 'float16'
  };
  expect(() => new LASPointCloud(mesh, LAS_CLOUD_OPTIONS)).toThrow(
    'las-point-cloud intensity must contain exactly one packed Uint16Array scalar per point'
  );
});

it('refuses malformed scalar columns, nonfinite time and row offsets crossing the sentinel', () => {
  const data = makeScaledPositions(new Float64Array([1, 2, 3]));
  const positionColumn = data.getChild('POSITION')!;
  expect(
    () =>
      new LASPointCloud(
        {
          data: new arrow.Table({
            POSITION: positionColumn,
            intensity: arrow.makeVector(new Uint8Array([7]))
          })
        },
        LAS_CLOUD_OPTIONS
      )
  ).toThrow('las-point-cloud intensity must contain non-null Uint16Array scalars');
  expect(
    () =>
      new LASPointCloud(
        {
          data: new arrow.Table({
            POSITION: positionColumn,
            GPS_TIME: arrow.makeVector(new Float64Array([NaN]))
          })
        },
        LAS_CLOUD_OPTIONS
      )
  ).toThrow('las-point-cloud GPS_TIME must contain finite binary64 values');
  expect(() => new LASPointCloud({data}, {...LAS_CLOUD_OPTIONS, sourceRowOffset: -1})).toThrow(
    'las-point-cloud sourceRowOffset must be an integer in [0, 4294967294]'
  );
  expect(() => new LASPointCloud({data}, {...LAS_CLOUD_OPTIONS, id: ''})).toThrow(
    'las-point-cloud id must be a nonempty string'
  );
  expect(
    () => new LASPointCloud(loadLASFixture(), {...LAS_CLOUD_OPTIONS, sourceRowOffset: 0xfffffffe})
  ).toThrow('las-point-cloud pointCount must be at most 1');
  expect(
    new LASPointCloud({data}, {...LAS_CLOUD_OPTIONS, sourceRowOffset: 0xfffffffe}).data
      .sourceRows[0]
  ).toBe(0xfffffffe);
});

it('checks caller views before writing and leaves graph resources reusable', () => {
  const device = createNullWebGPUDevice();
  const foreignDevice = createNullWebGPUDevice();
  const buffers: Buffer[] = [];
  const usage = Buffer.STORAGE | Buffer.COPY_DST;
  const allocate = (byteLength: number, deviceForBuffer = device, bufferUsage = usage) => {
    const buffer = deviceForBuffer.createBuffer({byteLength, usage: bufferUsage});
    buffers.push(buffer);
    return buffer;
  };
  try {
    const graph = new GPUCommandGraph(device);
    const foreignGraph = new GPUCommandGraph(foreignDevice);
    const otherGraph = new GPUCommandGraph(device);
    const data = makeScaledPositions(new Float64Array([1, 2, 3]));
    const cloud = new LASPointCloud({data}, LAS_CLOUD_OPTIONS);
    const positionBuffer = allocate(12);
    const rowBuffer = allocate(4);
    const positions = importGraphBuffer(graph, 'caller-positions', positionBuffer, 'float32x3', 1);
    const sourceRows = importGraphBuffer(graph, 'caller-rows', rowBuffer, 'uint32', 1);
    const occupiedRows = importGraphBuffer(
      graph,
      'las-point-cloud-sourceRows',
      allocate(4),
      'uint32',
      1
    );
    const unboundHandle = graph.importBuffer({id: 'unbound-rows', byteLength: 4, usage});
    const unboundRows = graph.createDataView(unboundHandle, {format: 'uint32', length: 1});
    const wrongUsage = importGraphBuffer(
      graph,
      'wrong-usage',
      allocate(4, device, Buffer.COPY_DST),
      'uint32',
      1
    );
    const foreignRows = importGraphBuffer(
      foreignGraph,
      'foreign-rows',
      allocate(4, foreignDevice),
      'uint32',
      1
    );
    const otherRows = importGraphBuffer(otherGraph, 'other-rows', rowBuffer, 'uint32', 1);
    const aliasedRows = graph.createDataView(positions.buffer, {format: 'uint32', length: 1});
    const gpsTime = importGraphBuffer(graph, 'caller-gps', allocate(8), 'uint32x2', 1);
    const wrongLength = graph.createDataView(positions.buffer, {format: 'float32x3', length: 0});
    const write = vi.spyOn(positionBuffer, 'write');
    expect(() => cloud.addToGraph(graph, {positions, sourceRows: aliasedRows})).toThrow(
      'las-point-cloud views.sourceRows must be distinct'
    );
    expect(() => cloud.addToGraph(graph, {positions, sourceRows: unboundRows})).toThrow(
      'las-point-cloud views.sourceRows must have a caller-owned default buffer'
    );
    expect(() => cloud.addToGraph(graph, {positions, sourceRows: wrongUsage})).toThrow(
      'las-point-cloud views.sourceRows must have STORAGE and COPY_DST usage'
    );
    expect(() => cloud.addToGraph(graph, {positions, sourceRows: foreignRows})).toThrow(
      'las-point-cloud views.sourceRows must be live and belong to the graph device'
    );
    expect(() => cloud.addToGraph(graph, {positions, sourceRows: otherRows})).toThrow(
      'las-point-cloud views must belong to the target graph'
    );
    expect(() => cloud.addToGraph(graph, {positions, sourceRows, gpsTime})).toThrow(
      'las-point-cloud views.gpsTime must be absent for an omitted column'
    );
    expect(() => cloud.addToGraph(graph, {positions: wrongLength, sourceRows})).toThrow(
      'las-point-cloud views.positions row count must equal 1'
    );
    const decodedCloud = new LASPointCloud(loadLASFixture(), LAS_CLOUD_OPTIONS);
    const decodedPositions = importGraphBuffer(
      graph,
      'decoded-positions',
      allocate(72),
      'float32x3',
      6
    );
    const decodedRows = importGraphBuffer(graph, 'decoded-rows', allocate(24), 'uint32', 6);
    expect(() =>
      decodedCloud.addToGraph(graph, {positions: decodedPositions, sourceRows: decodedRows})
    ).toThrow('las-point-cloud views.classifications must be supplied for a decoded column');
    expect(write).not.toHaveBeenCalled();
    // A caller-owned ID that would have collided with the old upload API stays usable.
    expect(() => cloud.addToGraph(graph, {positions, sourceRows: occupiedRows})).not.toThrow();
    expect(
      importGraphBuffer(graph, 'las-point-cloud-positions', allocate(12), 'float32x3', 1).length
    ).toBe(1);
    const views = cloud.addToGraph(graph, {positions, sourceRows});
    expect(views.positions.length).toBe(1);
    expect(views.positions.byteStride).toBe(12);
    expect(views.gpsTime).toBeUndefined();
    expect(write).toHaveBeenCalledTimes(2);
  } finally {
    buffers.forEach(buffer => buffer.destroy());
    device.destroy();
    foreignDevice.destroy();
  }
});
