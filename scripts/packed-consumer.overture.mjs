// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** Runs inside the isolated consumer through the package's normal ESM entry. */
export async function checkPackedOvertureTransportation(
  packageName = '@luma-contributors/analysis'
) {
  const {default: assert} = await import('node:assert/strict');
  const {createRequire} = await import('node:module');
  const importedArrow = await import('apache-arrow');
  const requiredArrow = createRequire(import.meta.url)('apache-arrow');
  const {prepareOvertureTransportationExtract, OVERTURE_TRANSPORTATION_SCHEMA_VERSION} =
    await import(packageName + '/gpu-network');
  assert.notStrictEqual(importedArrow.Vector, requiredArrow.Vector);

  const string = new requiredArrow.Utf8();
  const integer = new requiredArrow.Int32();
  const real = new requiredArrow.Float64();
  const absent = new requiredArrow.Null();
  const point = new requiredArrow.FixedSizeList(2, new requiredArrow.Field('xy', real, false));
  const line = new requiredArrow.List(new requiredArrow.Field('vertices', point, false));
  const reference = new requiredArrow.Struct([
    new requiredArrow.Field('connector_id', string, false),
    new requiredArrow.Field('at', real, true)
  ]);
  const list = new requiredArrow.List(new requiredArrow.Field('item', reference, false));

  function makeTable(columns, encoding) {
    const fields = columns.map(
      ([name, type]) =>
        new requiredArrow.Field(
          name,
          type,
          true,
          name === 'geometry'
            ? new Map([
                ['ARROW:extension:name', encoding],
                ['ARROW:extension:metadata', '{"crs":"OGC:CRS84"}']
              ])
            : undefined
        )
    );
    const schema = new requiredArrow.Schema(fields);
    const children = columns.map(
      ([, type, rows]) => requiredArrow.vectorFromArray(rows, type).data[0]
    );
    return new requiredArrow.Table(schema, [
      new requiredArrow.RecordBatch(
        schema,
        requiredArrow.makeData({
          type: new requiredArrow.Struct(fields),
          length: columns[0][2].length,
          children
        })
      )
    ]);
  }

  const connectors = makeTable(
    [
      ['id', string, ['start', 'end']],
      ['version', integer, [1, 1]],
      [
        'geometry',
        point,
        [
          [0, 0],
          [0.001, 0]
        ]
      ]
    ],
    'geoarrow.point'
  );
  const segments = makeTable(
    [
      ['id', string, ['road']],
      ['version', integer, [1]],
      [
        'geometry',
        line,
        [
          [
            [0, 0],
            [0.001, 0]
          ]
        ]
      ],
      ['subtype', string, ['road']],
      [
        'connectors',
        list,
        [
          [
            {connector_id: 'start', at: 0},
            {connector_id: 'end', at: 1}
          ]
        ]
      ],
      ['access_restrictions', absent, [null]],
      ['speed_limits', absent, [null]],
      ['prohibited_transitions', absent, [null]]
    ],
    'geoarrow.linestring'
  );
  const references = segments.getChild('connectors').get(0);
  assert.ok(references instanceof requiredArrow.Vector);
  // Arrow 21 defines Symbol.hasInstance, so instanceof also matches the other module copy; the
  // distinct ESM and CommonJS module instances asserted above still exercise the foreign-copy path.
  const extract = prepareOvertureTransportationExtract({
    schemaVersion: OVERTURE_TRANSPORTATION_SCHEMA_VERSION,
    segments,
    connectors,
    travelModes: ['vehicle', 'motor_vehicle'],
    defaultAccess: 'allowed',
    defaultSpeedMetersPerSecond: 10
  });
  assert.deepEqual(extract.nodeIds, ['end', 'start']);
  assert.deepEqual(
    extract.edges.map(({heading}) => heading),
    ['backward', 'forward']
  );
  assert.deepEqual(Array.from(extract.topology.neighbors), [1, 0]);
  assert.ok(Math.abs(extract.topology.weights[0] - 11.131949) < 0.000001);
  assert.equal(extract.status.complete, 1);
}
