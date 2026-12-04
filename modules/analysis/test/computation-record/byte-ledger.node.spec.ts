// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, test} from 'vitest';
import {
  GPUComputationByteLedger,
  type GPUComputationByteLedgerProps,
  type GPUComputationTransferRange
} from '../../src/computation-record/byte-ledger/index';
import {
  deserializeGPUComputationCaptures,
  serializeGPUComputationCaptures
} from '../../src/computation-record/computation-capture-codec';
import {createGPUComputationMetrics} from '../../src/computation-record/computation-metrics';
import {toChromeTraceEvents} from '../../src/computation-record/export-chrome-trace';
import {validateGPUComputationSidecars} from '../../src/computation-record/validate-computation-record';
import {
  computationCapturesFixture,
  computationMetricsFixture,
  computationRecordFixture
} from './computation-record-fixture';
import {countMaskByDestination} from './byte-ledger.test-utils';

function bufferResource(id: string, byteOffset: number, byteLength: number) {
  return {id, kind: 'buffer', usage: 'storage-read', byteOffset, byteLength} as const;
}

function ledgerFixture() {
  return {
    allocations: [
      {
        id: 'shared',
        byteLength: 32,
        kind: 'resident',
        buffers: [
          {id: 'left', byteLength: 24},
          {id: 'right', byteOffset: 8, byteLength: 20}
        ]
      },
      {
        id: 'scratch',
        byteLength: 24,
        kind: 'transient',
        buffers: [
          {id: 'scratch-first', byteLength: 16},
          {id: 'scratch-second', byteOffset: 4, byteLength: 12}
        ]
      },
      {id: 'transfer-only', byteLength: 8, kind: 'resident'}
    ],
    nodes: [
      {
        id: 'init',
        resources: [
          bufferResource('right', 12, 4),
          bufferResource('right', 20, 0),
          bufferResource('left', 6, 2),
          bufferResource('right', 0, 8),
          bufferResource('left', 4, 8),
          bufferResource('scratch-first', 0, 8),
          bufferResource('scratch-second', 0, 8)
        ]
      },
      {id: 'step:0'},
      {
        id: 'step:1',
        resources: [
          {id: 'image', kind: 'texture', usage: 'sampled'},
          {id: 'frame', kind: 'external-texture', usage: 'sampled'}
        ]
      },
      {id: 'copy', resources: [bufferResource('scratch-second', 0, 12)]}
    ],
    declaredTransfers: [
      {direction: 'upload', buffer: 'left', byteOffset: 4, byteLength: 8},
      {direction: 'readback', buffer: 'scratch-second', byteOffset: 0, byteLength: 12}
    ]
  } satisfies GPUComputationByteLedgerProps;
}

const expectedStorage = {
  declaredStorage: {residentBytes: 40, transientBytes: 24},
  nodes: {
    // Shared backing covers [4, 16) and [20, 24). Scratch covers [0, 12).
    init: {residentBytes: 32, transientBytes: 24, viewBytes: 12 + 4 + 12},
    'step:1': {residentBytes: 0, transientBytes: 0, viewBytes: 0},
    copy: {residentBytes: 0, transientBytes: 24, viewBytes: 12}
  }
};

function buildMetrics(
  byteAccounting?: Parameters<typeof createGPUComputationMetrics>[0]['byteAccounting']
) {
  return createGPUComputationMetrics({
    runId: computationRecordFixture.runId,
    graph: computationMetricsFixture.graph,
    encoding: computationMetricsFixture.encoding,
    timing: {
      nodes: [
        {
          id: 'init',
          cpuEncodeTimeMilliseconds: 1,
          gpuBeginNanoseconds: 100,
          gpuEndNanoseconds: 600
        },
        {id: 'copy', cpuEncodeTimeMilliseconds: 2}
      ]
    },
    byteAccounting
  });
}

test('the mask oracle distinguishes repeated destinations, masked rows and invalid targets', () => {
  expect(countMaskByDestination([1, 0, 2, 1, 1], [2, 1, 0, 2, 9], 3)).toEqual([1, 0, 2]);
});

test('backing capacities deduplicate aliases and transfers count each operation', () => {
  const props = ledgerFixture();
  const [upload, readback] = props.declaredTransfers;
  const ledger = new GPUComputationByteLedger(props);
  const observedTransfers = [
    upload,
    upload,
    {direction: 'upload', buffer: 'transfer-only', byteOffset: 4, byteLength: 4},
    readback,
    readback
  ] satisfies readonly GPUComputationTransferRange[];
  const metrics = buildMetrics({ledger, observedTransfers});
  expect(metrics.byteAccounting).toEqual({
    ...expectedStorage,
    declaredTransfers: {uploadBytes: 8, readbackBytes: 12},
    observedTransfers: {uploadBytes: 20, readbackBytes: 24}
  });
  expect(buildMetrics({ledger, observedTransfers: []}).byteAccounting?.observedTransfers).toEqual({
    uploadBytes: 0,
    readbackBytes: 0
  });
  expect(buildMetrics({ledger}).byteAccounting).not.toHaveProperty('observedTransfers');

  const restored: ReturnType<typeof buildMetrics> = JSON.parse(JSON.stringify(metrics));
  expect(restored).toEqual(metrics);
  const report = validateGPUComputationSidecars(computationRecordFixture, {metrics: [restored]});
  expect(report.valid).toBe(true);
  const trace = toChromeTraceEvents(computationRecordFixture, [metrics]);
  expect(trace.traceEvents.filter(event => event.ph === 'X')).toEqual([
    expect.objectContaining({
      name: 'Initialize',
      ts: 0,
      dur: 0.5,
      args: expect.objectContaining({byteAccounting: expectedStorage.nodes.init})
    })
  ]);
  expect(trace.metadata['byteAccounting']).toEqual({
    ...metrics.byteAccounting,
    graph: metrics.graph
  });
  const multiTrace = toChromeTraceEvents(computationRecordFixture, [
    computationMetricsFixture,
    metrics
  ]);
  expect(multiTrace.metadata['byteAccounting']).toEqual([null, trace.metadata['byteAccounting']]);
});

test('trace metadata and timed events use the sidecar graph identity', () => {
  const ledger = new GPUComputationByteLedger(ledgerFixture());
  const metrics = buildMetrics({ledger});
  const restored: ReturnType<typeof buildMetrics> = JSON.parse(
    JSON.stringify({...metrics, byteAccounting: {...ledger.getAccounting(), graph: 'intent'}})
  );
  const report = validateGPUComputationSidecars(computationRecordFixture, {metrics: [restored]});
  expect(report.valid).toBe(true);
  const trace = toChromeTraceEvents(computationRecordFixture, [restored]);
  const event = trace.traceEvents.find(candidate => candidate.ph === 'X');
  expect(event?.args?.['graph']).toBe('compiled');
  expect(trace.metadata['byteAccounting']).toEqual(
    expect.objectContaining({graph: event?.args?.['graph']})
  );
});

test('the ledger snapshots declarations and omits unavailable transfer totals', () => {
  const props = ledgerFixture();
  const ledger = new GPUComputationByteLedger({allocations: props.allocations, nodes: props.nodes});
  props.allocations[0].byteLength = 1024;
  props.nodes.length = 0;
  expect(ledger.getAccounting()).toEqual(expectedStorage);
});

test('legacy metrics retain their fields, trace shape and capture codec', () => {
  const metrics = buildMetrics();
  expect(metrics.nodes).toEqual({
    init: {cpuEncodeMs: 1, gpuBegin: 0, gpuEnd: 500},
    copy: {cpuEncodeMs: 2}
  });
  expect(metrics).not.toHaveProperty('byteAccounting');
  const trace = toChromeTraceEvents(computationRecordFixture, [metrics]);
  expect(trace.metadata).not.toHaveProperty('byteAccounting');
  expect(trace.traceEvents.find(event => event.ph === 'X')?.args).not.toHaveProperty(
    'byteAccounting'
  );
  for (const text of [
    JSON.stringify(computationCapturesFixture),
    serializeGPUComputationCaptures(computationCapturesFixture)
  ]) {
    const captures = deserializeGPUComputationCaptures(text);
    expect(Array.from(captures.snapshots[0].values)).toEqual([1, 2, 3, 4]);
    expect(
      validateGPUComputationSidecars(computationRecordFixture, {metrics: [metrics], captures}).valid
    ).toBe(true);
  }
});

test.each<[Partial<GPUComputationByteLedgerProps>, string]>([
  [
    {
      allocations: [
        {id: 'backing', kind: 'resident', byteLength: 4},
        {id: 'backing', kind: 'resident', byteLength: 4}
      ]
    },
    'allocations[1].id must be a unique nonempty string'
  ],
  [
    {allocations: [{id: 'backing', kind: 'resident', byteLength: 1.5}]},
    'allocations[0].byteLength must be an integer in'
  ],
  [
    {allocations: [{id: 'backing', kind: 'invalid' as 'resident', byteLength: 4}]},
    'allocations[0].kind must be resident or transient'
  ],
  [
    {
      allocations: [
        {id: 'first', kind: 'resident', byteLength: Number.MAX_SAFE_INTEGER},
        {id: 'second', kind: 'transient', byteLength: 1}
      ]
    },
    `allocations total byteLength must be at most ${Number.MAX_SAFE_INTEGER}`
  ],
  [
    {
      allocations: [
        {
          id: 'first',
          kind: 'resident',
          byteLength: 8,
          buffers: [
            {id: 'logical', byteLength: 4},
            {id: 'logical', byteLength: 4}
          ]
        }
      ]
    },
    'allocations[0].buffers[1].id must be a unique nonempty string'
  ],
  [
    {
      allocations: [
        {
          id: 'first',
          kind: 'resident',
          byteLength: 8,
          buffers: [{id: 'logical', byteOffset: 5, byteLength: 4}]
        }
      ]
    },
    'allocations[0].buffers[0].byteLength must be an integer in [0, 3]'
  ],
  [{nodes: [{id: 'node'}, {id: 'node'}]}, 'nodes[1].id must be a unique nonempty string'],
  [
    {
      nodes: [
        {
          id: 'node',
          resources: [{...bufferResource('buffer', 0, 4), kind: 'Buffer' as 'buffer'}]
        }
      ]
    },
    'nodes[0].resources[0].kind must be buffer or texture or external-texture'
  ],
  [
    {nodes: [{id: 'node', resources: [bufferResource('missing', 0, 4)]}]},
    'nodes[0].resources[0].id must name a declared buffer'
  ],
  [
    {nodes: [{id: 'node', resources: [{id: 'buffer', kind: 'buffer', usage: 'storage-read'}]}]},
    'nodes[0].resources[0].byteLength must be supplied'
  ],
  [
    {nodes: [{id: 'node', resources: [bufferResource('buffer', -1, 4)]}]},
    'nodes[0].resources[0].byteOffset must be an integer in [0, 8]'
  ],
  [
    {nodes: [{id: 'node', resources: [bufferResource('buffer', 4, 5)]}]},
    'nodes[0].resources[0].byteLength must be an integer in [0, 4]'
  ],
  [
    {
      declaredTransfers: [
        {direction: 'copy' as 'upload', buffer: 'buffer', byteOffset: 0, byteLength: 4}
      ]
    },
    'declaredTransfers[0].direction must be upload or readback'
  ],
  [
    {
      declaredTransfers: [{direction: 'upload', buffer: 'missing', byteOffset: 0, byteLength: 4}]
    },
    'declaredTransfers[0].buffer must name a declared buffer'
  ]
])('ledger refuses malformed declarations (%s)', (props, diagnostic) => {
  expect(
    () =>
      new GPUComputationByteLedger({
        allocations: [{id: 'buffer', kind: 'resident', byteLength: 8}],
        nodes: [],
        ...props
      })
  ).toThrow(`computation-byte-ledger ${diagnostic}`);
});

test('invalid observed transfers fail independently of the retained plan', () => {
  const ledger = new GPUComputationByteLedger({
    allocations: [{id: 'buffer', kind: 'resident', byteLength: Number.MAX_SAFE_INTEGER}],
    nodes: [],
    declaredTransfers: []
  });
  const transfer = {
    direction: 'readback',
    buffer: 'buffer',
    byteOffset: 0,
    byteLength: Number.MAX_SAFE_INTEGER
  } as const;
  expect(() => ledger.getAccounting([transfer, transfer])).toThrow(
    `computation-byte-ledger observedTransfers.readbackBytes must be at most ${Number.MAX_SAFE_INTEGER}`
  );
  expect(() => ledger.getAccounting([{...transfer, byteOffset: 1}])).toThrow(
    `computation-byte-ledger observedTransfers[0].byteLength must be an integer in [0, ${Number.MAX_SAFE_INTEGER - 1}]`
  );
  expect(ledger.getAccounting([transfer]).observedTransfers).toEqual({
    uploadBytes: 0,
    readbackBytes: Number.MAX_SAFE_INTEGER
  });
  expect(ledger.getAccounting().declaredTransfers).toEqual({uploadBytes: 0, readbackBytes: 0});
});

test('sidecars accept zero transfers and repeated transfers above backing capacity', () => {
  const zeroLedger = new GPUComputationByteLedger({
    allocations: [],
    nodes: [],
    declaredTransfers: []
  });
  const upload = {direction: 'upload', buffer: 'buffer', byteOffset: 0, byteLength: 4} as const;
  const ledger = new GPUComputationByteLedger({
    allocations: [{id: 'buffer', kind: 'resident', byteLength: 4}],
    nodes: [],
    declaredTransfers: [upload, upload]
  });
  const emptyMetrics = buildMetrics({ledger: zeroLedger, observedTransfers: []});
  const repeatMetrics = buildMetrics({ledger, observedTransfers: [upload, upload, upload]});
  expect(repeatMetrics.byteAccounting).toMatchObject({
    declaredTransfers: {uploadBytes: 8},
    observedTransfers: {uploadBytes: 12}
  });
  const report = validateGPUComputationSidecars(computationRecordFixture, {
    metrics: [emptyMetrics, repeatMetrics]
  });
  expect(report.valid).toBe(true);
});

test.each<[unknown, string]>([
  [null, ''],
  [
    {...expectedStorage, declaredStorage: {residentBytes: NaN, transientBytes: 0}},
    '.declaredStorage.residentBytes'
  ],
  [
    {
      ...expectedStorage,
      declaredStorage: {residentBytes: Number.MAX_SAFE_INTEGER, transientBytes: 1}
    },
    '.declaredStorage'
  ],
  [{...expectedStorage, nodes: {missing: expectedStorage.nodes.init}}, '.nodes["missing"]'],
  [
    {...expectedStorage, nodes: {init: {...expectedStorage.nodes.init, transientBytes: 25}}},
    '.nodes["init"].transientBytes'
  ],
  [
    {...expectedStorage, nodes: {init: {...expectedStorage.nodes.init, viewBytes: 57}}},
    '.nodes["init"].viewBytes'
  ],
  [
    {...expectedStorage, observedTransfers: {uploadBytes: 0, readbackBytes: -1}},
    '.observedTransfers.readbackBytes'
  ],
  [
    {...expectedStorage, declaredTransfers: {uploadBytes: 1.5, readbackBytes: 0}},
    '.declaredTransfers.uploadBytes'
  ],
  [
    {
      declaredStorage: {residentBytes: 0, transientBytes: 0},
      nodes: {},
      observedTransfers: {uploadBytes: 4, readbackBytes: 0}
    },
    '.observedTransfers.uploadBytes'
  ],
  [
    {
      declaredStorage: {residentBytes: 0, transientBytes: 0},
      nodes: {},
      declaredTransfers: {uploadBytes: 0, readbackBytes: 4}
    },
    '.declaredTransfers.readbackBytes'
  ]
])('sidecar reports invalid byte accounting (%s)', (byteAccounting, path) => {
  const metrics = buildMetrics();
  Object.assign(metrics, {byteAccounting});
  const report = validateGPUComputationSidecars(computationRecordFixture, {metrics: [metrics]});
  expect(report.valid).toBe(false);
  expect(report.issues).toContainEqual(
    expect.objectContaining({path: `metrics[0].byteAccounting${path}`})
  );
});
