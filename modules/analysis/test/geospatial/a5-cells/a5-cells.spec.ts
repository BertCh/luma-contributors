// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {
  CPUA5PointToCellOperation,
  GPUA5CellAggregation,
  GPUA5CellAggregationOperation,
  createA5DGGSJSON
} from '../../../src/geospatial-analysis/a5-cells/index';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {createOracleFixture} from '../../gpu-spatial-analysis/global-coordinates/output-oracle-fixture';
import {submitGraph} from '../../utils/gpu-contributor-test-utils';
import {runOperationGraph} from '../../utils/mixed-execution-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  AGGREGATION_KEYS,
  AGGREGATION_MASK,
  AGGREGATION_VALUES,
  NORTH_FACE,
  packA5Keys,
  PHANTOM_RESOLUTION_ONE_KEY,
  referenceA5Aggregation,
  RESOLUTION_ONE_KEY,
  SOUTH_FACE
} from './a5-reference';

it.each([
  {name: 'complete padded table', capacity: 5, masks: [AGGREGATION_MASK]},
  {
    name: 'overflow, empty, then one retained cell',
    capacity: 2,
    masks: [
      AGGREGATION_MASK,
      AGGREGATION_MASK.map(() => 0),
      AGGREGATION_MASK.map((_, row) => Number(row === 0))
    ]
  }
])('aggregates A5 keys and rewrites outputs for each mask: $name', async ({capacity, masks}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createOracleFixture(device);
  const outputs = {
    cells: fixture.output('uint32x2', capacity),
    rowCount: fixture.output('uint32', capacity),
    sum: fixture.output('float32', capacity),
    minimum: fixture.output('float32', capacity),
    maximum: fixture.output('float32', capacity)
  };
  const status = {
    count: fixture.output('uint32', 1),
    requiredCount: fixture.output('uint32', 1),
    overflow: fixture.output('uint32', 1),
    invalidCount: fixture.output('uint32', 1),
    complete: fixture.output('uint32', 1)
  };
  const maskBuffer = device.createBuffer({
    data: Uint32Array.from(masks[0]),
    usage: Buffer.STORAGE | Buffer.COPY_DST
  });
  try {
    const maskView = importGraphBuffer(
      fixture.graph,
      'a5-mutable-mask',
      maskBuffer,
      'uint32',
      masks[0].length
    );
    fixture.graph.add(
      new GPUA5CellAggregation({
        resolution: 29,
        cells: fixture.input('uint32x2', [...packA5Keys(AGGREGATION_KEYS)]),
        mask: maskView,
        values: fixture.input('float32', AGGREGATION_VALUES),
        cellCapacity: capacity,
        output: {
          cells: outputs.cells.view,
          rowCount: outputs.rowCount.view,
          sum: outputs.sum.view,
          minimum: outputs.minimum.view,
          maximum: outputs.maximum.view,
          status: {
            count: status.count.view,
            requiredCount: status.requiredCount.view,
            overflow: status.overflow.view,
            invalidCount: status.invalidCount.view,
            complete: status.complete.view
          }
        }
      })
    );
    const compiled = fixture.graph.compile();
    try {
      for (const mask of masks) {
        const expected = referenceA5Aggregation(mask, capacity);
        maskBuffer.write(Uint32Array.from(mask));
        for (const output of [...Object.values(outputs), ...Object.values(status)]) output.poison();
        submitGraph(device, compiled, undefined);
        // All values are small integers, so the fixed f32 tree and binary64 CPU sums agree exactly.
        for (const name of ['cells', 'rowCount', 'sum', 'minimum', 'maximum'] as const) {
          expect(await outputs[name].read()).toEqual(expected[name]);
        }
        for (const name of [
          'count',
          'requiredCount',
          'overflow',
          'invalidCount',
          'complete'
        ] as const) {
          expect(await status[name].read()).toEqual([expected.status[name]]);
        }
      }
    } finally {
      compiled.destroy();
    }
  } finally {
    maskBuffer.destroy();
    fixture.destroy();
  }
});

it.each([
  {
    name: 'reserved resolution-one bit',
    resolution: 1,
    capacity: 2,
    keys: [PHANTOM_RESOLUTION_ONE_KEY, RESOLUTION_ONE_KEY],
    cells: [RESOLUTION_ONE_KEY, 0n],
    rowCounts: [1, 0],
    expectedStatus: [1, 1, 0, 1, 1]
  },
  ...[2, 257].map(rowCount => ({
    // 2 rows select bitonic; 257 rows select the full-width radix path.
    name: `unsigned high word wins when the low word is larger (${rowCount} rows)`,
    resolution: 29,
    capacity: 1,
    keys: [...Array<bigint>(rowCount - 1).fill(0xa000000000000002n), 0x1000000080000002n],
    cells: [0x1000000080000002n],
    rowCounts: [1],
    expectedStatus: [1, 2, 1, 0, 0]
  }))
])('selects the exact A5 key at capacity: $name', async ({
  resolution,
  capacity,
  keys,
  cells,
  rowCounts,
  expectedStatus
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const status = {
    count: 'count',
    requiredCount: 'required',
    overflow: 'overflow',
    invalidCount: 'invalid',
    complete: 'complete'
  };
  const actual = await runOperationGraph(device, {
    inputs: {keys: {format: 'uint32x2', values: packA5Keys(keys)}},
    operations: [
      new GPUA5CellAggregationOperation({
        resolution,
        cells: 'keys',
        cellCapacity: capacity,
        output: {cells: 'cells', rowCount: 'rows', status}
      })
    ],
    outputs: ['cells', 'rows', ...Object.values(status)]
  });
  expect(actual['cells']).toEqual(packA5Keys(cells));
  expect([...actual['rows']]).toEqual(rowCounts);
  expect(Object.values(status).map(name => [...actual[name]])).toEqual(
    expectedStatus.map(value => [value])
  );
});

it('aggregates reference-indexed points in a mixed graph and exports one complete A5 zone', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const outputs = [
    'keys',
    'validity',
    'cells',
    'rows',
    'sum',
    'count',
    'required',
    'overflow',
    'invalid',
    'complete'
  ];
  const actual = await runOperationGraph(device, {
    inputs: {
      positions: {
        format: 'float32x2',
        values: new Float32Array(
          [
            [2, -90],
            [11, 90],
            [20, 90]
          ].flat()
        )
      },
      values: {format: 'float32', values: new Float32Array([7, -2, 11])}
    },
    operations: [
      new CPUA5PointToCellOperation({
        positions: 'positions',
        rowCount: 3,
        resolution: 0,
        output: {cells: 'keys', validity: 'validity'}
      }),
      new GPUA5CellAggregationOperation({
        cells: 'keys',
        mask: 'validity',
        values: 'values',
        resolution: 0,
        cellCapacity: 2,
        output: {
          cells: 'cells',
          rowCount: 'rows',
          sum: 'sum',
          status: {
            count: 'count',
            requiredCount: 'required',
            overflow: 'overflow',
            invalidCount: 'invalid',
            complete: 'complete'
          }
        }
      })
    ],
    outputs
  });
  expect(actual['keys']).toEqual(packA5Keys([SOUTH_FACE, NORTH_FACE, NORTH_FACE]));
  expect([...actual['validity']]).toEqual([1, 1, 1]);
  expect(actual['cells']).toEqual(packA5Keys([NORTH_FACE, SOUTH_FACE]));
  expect([...actual['rows']]).toEqual([2, 1]);
  expect([...actual['sum']]).toEqual([9, 7]);
  expect([
    ...actual['count'],
    ...actual['required'],
    ...actual['overflow'],
    ...actual['invalid'],
    ...actual['complete']
  ]).toEqual([2, 2, 0, 0, 1]);

  // These are depth-zero packets, one packet per present base zone.
  const document = createA5DGGSJSON({
    dggrs: 'https://example.com/dggrs/a5-0.8',
    ancestor: NORTH_FACE,
    ancestorResolution: 0,
    resolution: 0,
    cells: [NORTH_FACE],
    properties: {sum: {values: actual['sum'].subarray(0, 1)}}
  });
  expect(document.values['sum'][0]).toEqual({depth: 0, shape: {count: 1, subZones: 1}, data: [9]});
});
