// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {spawnSync} from 'node:child_process';
import {fileURLToPath} from 'node:url';
import {ParquetWriter} from '@loaders.gl/tables/parquet/bundled';
import * as arrow from 'apache-arrow';
import {readParquet} from 'parquet-wasm/node';
import {expect, it} from 'vitest';
import {prepareGeoArrowGeometryPort} from '../../../src/geospatial-analysis/geoarrow-ports/index';
import {readGeoParquetGeometryMetadata} from '../../../src/geospatial-analysis/geoparquet-table/geoparquet-metadata';
import {
  exportGeoArrowResult,
  VECTOR_EXPORT_PROVENANCE_METADATA_KEY,
  type GeoArrowResultExportOptions
} from '../../../src/geospatial-analysis/vector-export/index';
import {
  FEATURE_IDS,
  GEOMETRY_METADATA,
  GEOMETRY_STATUS,
  LABELS,
  makeNativeParquetAttributes,
  makeVectorResultTable,
  NAD83,
  POLYGON_ROWS,
  PROVENANCE,
  readNativePolygons,
  readWKBPolygons,
  SOURCE_IDS,
  withInheritedCRS,
  WGS84
} from './vector-export-reference';

function decodeParquet(bytes: ArrayBuffer): arrow.Table {
  return arrow.tableFromIPC(readParquet(new Uint8Array(bytes)).intoIPCStream());
}

function expectLineage(table: arrow.Table): void {
  expect(Array.from(table.getChild('sourceIds')!)).toEqual(SOURCE_IDS);
  expect(Array.from(table.getChild('featureId')!)).toEqual(FEATURE_IDS);
  expect(Array.from(table.getChild('label')!)).toEqual(LABELS);
  expect(JSON.parse(table.schema.metadata.get(VECTOR_EXPORT_PROVENANCE_METADATA_KEY)!)).toEqual(
    PROVENANCE
  );
  expect(table.schema.metadata.get('application:result')).toBe('synthetic');
  expect(table.schema.metadata.get('luma-contributors:geometry-status')).toBe(GEOMETRY_STATUS);
}

it('preserves native Arrow fields, sliced batch order and nullable rows in an IPC file', async () => {
  const table = makeVectorResultTable();
  const bytes = await exportGeoArrowResult(table, {...PROVENANCE, format: 'arrow'});
  expect(new TextDecoder().decode(bytes.slice(0, 6))).toBe('ARROW1');
  const decoded = arrow.tableFromIPC(new Uint8Array(bytes));
  expect(decoded.batches.map(batch => batch.numRows)).toEqual([2, 2]);
  expect(readNativePolygons(decoded)).toEqual(POLYGON_ROWS);
  expectLineage(decoded);
  expect(decoded.schema.fields[0].metadata).toEqual(table.schema.fields[0].metadata);
  expect(decoded.schema.fields[0].metadata.get('ARROW:extension:metadata')).toBe(GEOMETRY_METADATA);
  expect(table.schema.metadata.has(VECTOR_EXPORT_PROVENANCE_METADATA_KEY)).toBe(false);
});

it('writes GeoParquet 1.1 with equivalent WKB, field metadata and exact integer lineage', async () => {
  const input = makeVectorResultTable();
  const decoded = decodeParquet(
    await exportGeoArrowResult(input, {...PROVENANCE, format: 'geoparquet'})
  );
  const geo = decoded.schema.metadata.get('geo')!;
  expect(JSON.parse(geo).columns.outline.encoding).toBe('WKB');
  expect(readGeoParquetGeometryMetadata(geo)).toMatchObject({
    version: '1.1.0',
    columnName: 'outline',
    encoding: 'WKB',
    geometryTypes: ['Polygon'],
    crs: NAD83
  });
  expect(readWKBPolygons(decoded)).toEqual(POLYGON_ROWS);
  expectLineage(decoded);
  const fieldMetadata = decoded.schema.fields[0].metadata;
  expect(fieldMetadata.get('ARROW:extension:name')).toBe('geoarrow.wkb');
  expect(fieldMetadata.get('application:geometry-role')).toBe('result outline');
  expect(JSON.parse(fieldMetadata.get('ARROW:extension:metadata')!)).toMatchObject({
    crs: NAD83,
    producer: 'test'
  });
  expect(input.schema.metadata.has('geo')).toBe(false);
  expect(input.schema.fields[0].metadata.get('ARROW:extension:name')).toBe('geoarrow.polygon');
});

it.each([
  {metadata: {}, resolved: null},
  {metadata: {crs: null}, resolved: null},
  {metadata: {crs: 'OGC:CRS84'}, resolved: 'OGC:CRS84'},
  {metadata: {crs: 'EPSG:4269', crs_type: 'authority_code'}, resolved: NAD83, geoParquetCRS: NAD83}
])('writes the intended GeoParquet CRS semantics for $metadata', async ({
  metadata,
  resolved,
  geoParquetCRS
}) => {
  const table = makeVectorResultTable(JSON.stringify(metadata));
  const decoded = decodeParquet(
    await exportGeoArrowResult(table, {
      ...PROVENANCE,
      format: 'geoparquet',
      geoParquetCRS
    })
  );
  expect(readGeoParquetGeometryMetadata(decoded.schema.metadata.get('geo')!).crs).toEqual(resolved);
});

it.each([
  'planar',
  'spherical'
] as const)('retains inherited CRS and expresses %s edges using each format’s metadata', async edges => {
  const table = withInheritedCRS(makeVectorResultTable('{}'), edges);
  const ipc = await exportGeoArrowResult(table, {...PROVENANCE, format: 'arrow'});
  const arrowTable = arrow.tableFromIPC(new Uint8Array(ipc));
  const parquetTable = decodeParquet(
    await exportGeoArrowResult(table, {...PROVENANCE, format: 'geoparquet'})
  );
  const geo = parquetTable.schema.metadata.get('geo')!;
  expect(readGeoParquetGeometryMetadata(geo)).toMatchObject({encoding: 'WKB', crs: NAD83, edges});
  expect(JSON.parse(geo).columns.outline.edges).toBe(edges);
  for (const decoded of [arrowTable, parquetTable]) {
    const metadata = JSON.parse(decoded.schema.fields[0].metadata.get('ARROW:extension:metadata')!);
    expect(metadata).toMatchObject({crs: NAD83, crs_type: 'projjson'});
    if (edges === 'planar') expect(metadata).not.toHaveProperty('edges');
    else expect(metadata.edges).toBe('spherical');
  }
  expect(readNativePolygons(arrowTable)).toEqual(POLYGON_ROWS);
  expect(readWKBPolygons(parquetTable)).toEqual(POLYGON_ROWS);
  expect(table.schema.fields[0].metadata.get('ARROW:extension:metadata')).toBe('{}');
});

it.each([
  'arrow',
  'geoparquet'
] as const)('preserves provenance for a schema-only %s result', async format => {
  const input = new arrow.Table(makeVectorResultTable().schema);
  const bytes = await exportGeoArrowResult(input, {
    format,
    sourceDatasetIds: PROVENANCE.sourceDatasetIds,
    computationRecord: {id: 'legacy', runId: 'legacy-run'}
  });
  const decoded =
    format === 'arrow' ? arrow.tableFromIPC(new Uint8Array(bytes)) : decodeParquet(bytes);
  expect(decoded.numRows).toBe(0);
  expect(decoded.schema.names).toEqual(input.schema.names);
  expect(JSON.parse(decoded.schema.metadata.get(VECTOR_EXPORT_PROVENANCE_METADATA_KEY)!)).toEqual({
    sourceDatasetIds: PROVENANCE.sourceDatasetIds,
    computationRecord: {id: 'legacy', runId: 'legacy-run'}
  });
});

it.each([
  'arrow',
  'geoparquet'
] as const)('reconciles a contradictory footer CRS and reingests %s through vecports', async format => {
  const input = withInheritedCRS(makeVectorResultTable(), 'planar', WGS84);
  const originalFooter = input.schema.metadata.get('geo');
  expect(() => prepareGeoArrowGeometryPort(input, {encoding: 'geoarrow.polygon'})).toThrow(
    /CRS declarations in the field and file metadata must agree/
  );

  const bytes = await exportGeoArrowResult(input, {...PROVENANCE, format});
  const decoded =
    format === 'arrow' ? arrow.tableFromIPC(new Uint8Array(bytes)) : decodeParquet(bytes);
  expect(readGeoParquetGeometryMetadata(decoded.schema.metadata.get('geo')!).crs).toEqual(NAD83);
  const prepared = prepareGeoArrowGeometryPort(decoded, {encoding: 'geoarrow.polygon'});
  expect(prepared.frame.metadata?.['crs']).toEqual(NAD83);
  expect(Array.from(prepared.validity)).toEqual([1, 0, 1, 1]);
  expect(Array.from(prepared.geometry.positions.slice(0, 4))).toEqual([-75, 40, -69, 40]);
  expect(input.schema.metadata.get('geo')).toBe(originalFooter);
});

it('validates the format, provenance and declared Arrow geometry before writing', async () => {
  const table = makeVectorResultTable();
  const options = {...PROVENANCE, format: 'arrow'} as const;
  const cases: [GeoArrowResultExportOptions, RegExp][] = [
    [
      {...options, format: 'geojson' as 'arrow'},
      /^exportGeoArrowResult format must be arrow or geoparquet/
    ],
    [{...options, sourceDatasetIds: []}, /^exportGeoArrowResult sourceDatasetIds must contain/],
    [
      {...options, computationRecord: {...PROVENANCE.computationRecord, id: ''}},
      /^exportGeoArrowResult computationRecord\.id must be/
    ],
    [
      {...options, computationRecord: {...PROVENANCE.computationRecord, runId: ' '}},
      /^exportGeoArrowResult computationRecord\.runId must be/
    ],
    [
      {...options, computationRecord: {...PROVENANCE.computationRecord, executionId: ''}},
      /^exportGeoArrowResult computationRecord\.executionId must be/
    ]
  ];
  for (const [invalidOptions, pattern] of cases) {
    await expect(exportGeoArrowResult(table, invalidOptions)).rejects.toThrow(pattern);
  }
  const field = table.schema.fields[0];
  for (const fields of [[], [field, field.clone({name: 'secondGeometry'})]]) {
    await expect(
      exportGeoArrowResult(new arrow.Table(new arrow.Schema(fields)), options)
    ).rejects.toThrow(/^exportGeoArrowResult table must have exactly one GeoArrow geometry field/);
  }
  const unsupported = field.clone({metadata: new Map([['ARROW:extension:name', 'geoarrow.wkt']])});
  await expect(
    exportGeoArrowResult(new arrow.Table(new arrow.Schema([unsupported])), options)
  ).rejects.toThrow(/^exportGeoArrowResult table geometry field must use a native/);
  await expect(
    exportGeoArrowResult(new arrow.Table(new arrow.Schema([field, field])), options)
  ).rejects.toThrow(/^exportGeoArrowResult table fields must have unique nonempty names/);
});

it('refuses invalid GeoParquet metadata and a string CRS without a matching inline definition', async () => {
  const options = {...PROVENANCE, format: 'geoparquet'} as const;
  const stringCRSTable = makeVectorResultTable(JSON.stringify({crs: 'EPSG:3857'}));
  await expect(exportGeoArrowResult(stringCRSTable, options)).rejects.toThrow(
    /^exportGeoArrowResult geoParquetCRS must provide equivalent inline PROJJSON/
  );
  await expect(
    exportGeoArrowResult(stringCRSTable, {...options, geoParquetCRS: NAD83})
  ).rejects.toThrow(/^exportGeoArrowResult geoParquetCRS authority code must match/);
  for (const [metadata, pattern] of [
    [
      '[]',
      /^exportGeoArrowResult table geometry field "outline" must have a native GeoArrow XY layout and JSON object extension metadata/
    ],
    ['{"crs":12}', /^exportGeoArrowResult table geometry crs must be/],
    ['{"edges":"andoyer"}', /^exportGeoArrowResult table geometry edges must be/],
    ['{"epoch":"2020"}', /^exportGeoArrowResult table geometry epoch must be/]
  ] as const) {
    await expect(exportGeoArrowResult(makeVectorResultTable(metadata), options)).rejects.toThrow(
      pattern
    );
  }
  const invalidFooter = makeVectorResultTable();
  invalidFooter.schema.metadata.set('geo', '{"primary_column":"other"}');
  await expect(exportGeoArrowResult(invalidFooter, options)).rejects.toThrow(
    /^exportGeoArrowResult table geo metadata must describe exactly one primary geometry field "outline"/
  );
  const invalidFooterCRS = makeVectorResultTable('{}');
  invalidFooterCRS.schema.metadata.set(
    'geo',
    '{"primary_column":"outline","columns":{"outline":{"crs":"EPSG:4269"}}}'
  );
  await expect(exportGeoArrowResult(invalidFooterCRS, options)).rejects.toThrow(
    /^exportGeoArrowResult table geo crs must be a valid PROJJSON CRS object/
  );
  const badName = invalidFooter.schema.fields[0].clone({name: '__proto__'});
  await expect(
    exportGeoArrowResult(new arrow.Table(new arrow.Schema([badName])), options)
  ).rejects.toThrow(/^exportGeoArrowResult table fields must exclude __proto__ for geoparquet/);
});

it.each([
  'arrow',
  'geoparquet'
] as const)('validates geometry and CRS before writing %s', async format => {
  const options = {...PROVENANCE, format};
  const input = makeVectorResultTable();
  const raw = new arrow.Table({outline: arrow.vectorFromArray([17], new arrow.Int32())});
  const integerField = raw.schema.fields[0].clone({metadata: input.schema.fields[0].metadata});
  const schema = new arrow.Schema([integerField]);
  const populated = new arrow.Table(schema, [new arrow.RecordBatch(schema, raw.batches[0].data)]);
  for (const table of [populated, new arrow.Table(schema)]) {
    await expect(exportGeoArrowResult(table, options)).rejects.toThrow(
      /^exportGeoArrowResult table geometry field "outline" must have a native GeoArrow XY layout/
    );
  }

  // An ellipsoid is a valid PROJJSON document but cannot describe a CRS by itself.
  for (const invalidCRS of [
    {},
    {type: 'GeographicCRS', name: 'NAD83'},
    {...NAD83, type: undefined},
    NAD83.datum.ellipsoid,
    {...NAD83, datum: 'NAD83'},
    {...NAD83, datum_ensemble: {}},
    {type: 'ProjectedCRS', name: 'Example', base_crs: NAD83, conversion: {}},
    {type: 'CompoundCRS', name: 'Example', components: ['EPSG:4269']}
  ]) {
    await expect(
      exportGeoArrowResult(makeVectorResultTable(JSON.stringify({crs: invalidCRS})), options)
    ).rejects.toThrow(
      /^exportGeoArrowResult table geometry crs must be a valid PROJJSON CRS object/
    );
  }
  const invalidInherited = makeVectorResultTable('{}');
  invalidInherited.schema.metadata.set(
    'geo',
    JSON.stringify({
      primary_column: 'outline',
      columns: {
        outline: {encoding: 'polygon', geometry_types: ['Polygon'], crs: {type: 'garbage'}}
      }
    })
  );
  await expect(exportGeoArrowResult(invalidInherited, options)).rejects.toThrow(
    /^exportGeoArrowResult table geo crs must be a valid PROJJSON CRS object/
  );
  await expect(
    exportGeoArrowResult(makeVectorResultTable('{"crs":"EPSG:4269"}'), {
      ...options,
      geoParquetCRS: {type: 'garbage'}
    })
  ).rejects.toThrow(/^exportGeoArrowResult geoParquetCRS must be a valid PROJJSON CRS object/);

  const multiple = new arrow.Table(
    new arrow.Schema(
      [...input.schema.fields, new arrow.Field('centroid', new arrow.Binary())],
      new Map([
        [
          'geo',
          JSON.stringify({
            primary_column: 'outline',
            columns: {
              outline: {encoding: 'polygon', geometry_types: ['Polygon'], crs: NAD83},
              centroid: {encoding: 'WKB', geometry_types: ['Point'], crs: NAD83}
            }
          })
        ]
      ])
    )
  );
  await expect(exportGeoArrowResult(multiple, options)).rejects.toThrow(
    /^exportGeoArrowResult table geo metadata must describe exactly one primary geometry field "outline"/
  );
});

it('refuses native Arrow attribute types that loaders.gl 5.0.3 silently changes', async () => {
  const input = makeVectorResultTable().slice(0, 3);
  const attributes = makeNativeParquetAttributes();
  const options = {...PROVENANCE, format: 'geoparquet'} as const;
  for (const [name, type] of [
    ['lineage', 'list'],
    ['observed', 'timestamp-microsecond'],
    ['day', 'date-day'],
    ['amount', 'decimal'],
    ['flags', 'map']
  ] as const) {
    const augmented = input.assign(attributes.select([name]));
    await expect(exportGeoArrowResult(augmented, options)).rejects.toThrow(
      `exportGeoArrowResult table field "${name}" uses ${type}`
    );
  }
  const nested = new arrow.Field(
    'details',
    new arrow.Struct([new arrow.Field('date', new arrow.DateDay())])
  );
  const schema = new arrow.Schema([...input.schema.fields, nested], input.schema.metadata);
  await expect(exportGeoArrowResult(new arrow.Table(schema), options)).rejects.toThrow(
    'exportGeoArrowResult table field "details.date" uses date-day'
  );
  const nestedDecimal = new arrow.Field(
    'details',
    new arrow.Struct([new arrow.Field('amount', new arrow.Decimal(2, 9))])
  );
  const nestedSchema = new arrow.Schema(
    [...input.schema.fields, nestedDecimal],
    input.schema.metadata
  );
  await expect(exportGeoArrowResult(new arrow.Table(nestedSchema), options)).rejects.toThrow(
    'exportGeoArrowResult table field "details.amount" uses decimal'
  );
});

function requireIndependentReader(mode: string, bytes: ArrayBuffer): void {
  const oraclePython = process.env['LUMA_VECTOR_EXPORT_ORACLE_PYTHON'] || 'python3';
  const oracle = fileURLToPath(new URL('./vector_export_oracle.py', import.meta.url));
  const report = spawnSync(oraclePython, [oracle, mode], {
    encoding: 'utf8',
    input: new Uint8Array(bytes),
    timeout: 20_000
  });
  expect(
    report.error,
    `Could not run the required ${mode} qualification with ${oraclePython}`
  ).toBeUndefined();
  expect(report.status, report.stderr).toBe(0);
}

// Independent-reader qualification. Opt in with LUMA_VECTOR_EXPORT_ORACLE_PYTHON naming a Python
// that has PyArrow, GeoPandas and DuckDB spatial; the ordinary gate does not assume that stack.
it.skipIf(!process.env['LUMA_VECTOR_EXPORT_ORACLE_PYTHON'])(
  'requires PyArrow, GeoPandas and DuckDB spatial qualification',
  async () => {
    const input = withInheritedCRS(makeVectorResultTable('{}'), 'planar');
    for (const format of ['arrow', 'geoparquet'] as const) {
      requireIndependentReader(format, await exportGeoArrowResult(input, {...PROVENANCE, format}));
    }
    requireIndependentReader(
      'geoparquet-empty',
      await exportGeoArrowResult(new arrow.Table(input.schema), {
        ...PROVENANCE,
        format: 'geoparquet'
      })
    );
    const attributes = makeVectorResultTable().slice(0, 3).assign(makeNativeParquetAttributes());
    requireIndependentReader(
      'arrow-attributes',
      await exportGeoArrowResult(attributes, {
        ...PROVENANCE,
        format: 'arrow'
      })
    );
  },
  90_000
);

// Run against a candidate upstream fix before removing the pinned-writer guards.
it.skipIf(process.env['LUMA_QUALIFY_PARQUET_NATIVE_ATTRIBUTES'] !== '1')(
  'round-trips list, temporal, decimal and map values through the candidate Arrow Parquet writer',
  async () => {
    requireIndependentReader(
      'parquet-attributes',
      await ParquetWriter.encode(makeNativeParquetAttributes())
    );
  },
  25_000
);
