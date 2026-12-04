// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, test} from 'vitest';
import {
  compactLensRecordEnvelope,
  expandLensRecordEnvelope
} from '../../src/computation-lenses/record-encoding';
import {fromRecordedLensFile, toRecordedLensFile} from '../../src/computation-lenses/registry';
import {makeY2Record} from '../computation-views/fixtures/y2-card-records';

function base64Words(words: number[]): string {
  const bytes = new Uint8Array(words.length * 4);
  const view = new DataView(bytes.buffer);
  words.forEach((word, index) => view.setUint32(index * 4, word >>> 0, true));
  return `b64:${Buffer.from(bytes).toString('base64')}`;
}

/** The parts of a compacted or expanded envelope these specs read. */
type EnvelopeView = {
  encoding: {sourceLines: string[]; strings: string[]};
  record: {
    graphs: unknown[];
    refs: {sources: {textLines?: unknown}[]};
    captures: {snapshots: {values: string}[]; stamps: {values: string}[]};
  };
};

const sentinelTail = [7, 8, 9, ...new Array(40).fill(0xffffffff)];
const envelope = {
  schema: 'luma.lens-record/1',
  scenarioId: 'gpu-core.scan',
  record: {
    graphs: [
      {
        id: 'graph',
        nodes: [
          {id: 'scan-level-0', label: 'scan-level-0', reads: ['~tilde', '~~double'], attrs: {}},
          {id: 'scan-level-1', label: 'scan-level-1', reads: ['~tilde', 'values'], attrs: {}}
        ],
        edges: [{from: 'scan-level-0', to: 'scan-level-1', resource: 'values'}],
        list: [['~:not-a-shape', 1], []]
      }
    ],
    refs: {
      formulas: [],
      sources: [
        {id: 'wgsl:a', text: 'const a = 0u;\nfn main() {\n  body();\n}'},
        {id: 'wgsl:b', text: 'const a = 4u;\nfn main() {\n  body();\n}'},
        {id: 'wgsl:c'}
      ]
    },
    captures: {
      snapshots: [
        {id: 'first', elementType: 'u32', values: base64Words(sentinelTail)},
        {id: 'copy', elementType: 'u32', values: base64Words(sentinelTail)},
        {id: 'short', elementType: 'f32', values: base64Words([1, 2, 3])},
        {id: 'numbers', values: [1, 'NaN']}
      ],
      stamps: [{id: 'stamp', elementType: 'u32', values: base64Words(sentinelTail)}],
      replays: []
    }
  }
};

test('lens record compaction round-trips exactly', () => {
  const compacted = JSON.parse(JSON.stringify(compactLensRecordEnvelope(envelope)));
  expect(expandLensRecordEnvelope(compacted)).toEqual(envelope);
});

test('lens record compaction encodes runs, repeats, lines and graph strings', () => {
  const compacted = compactLensRecordEnvelope(envelope) as unknown as EnvelopeView;
  const [first, copy, short] = compacted.record.captures.snapshots;
  expect(first.values).toMatch(/^rle:[^,]+,\*40:ffffffff$/);
  expect(copy.values).toBe('same:snapshots.0');
  expect(short.values).toBe(envelope.record.captures.snapshots[2].values);
  expect(compacted.record.captures.stamps[0].values).toBe('same:snapshots.0');
  expect(compacted.encoding.sourceLines).toEqual([
    'const a = 0u;',
    'fn main() {',
    '  body();',
    '}',
    'const a = 4u;'
  ]);
  expect(compacted.record.refs.sources[1].textLines).toEqual([4, [1, 3]]);
  expect(compacted.record.refs.sources[2]).toEqual({id: 'wgsl:c'});
  expect(compacted.encoding.strings).toContain('~tilde');
  expect(JSON.stringify(compacted.record.graphs)).not.toContain('scan-level-0');
});

test('undefined graph members stay absent, as in plain JSON', () => {
  const withUndefined = {
    ...envelope,
    record: {...envelope.record, graphs: [{id: 'graph', allocation: undefined, nodes: []}]}
  };
  const json = JSON.stringify(compactLensRecordEnvelope(withUndefined));
  expect(json).not.toContain('null');
  expect(
    (expandLensRecordEnvelope(JSON.parse(json)) as unknown as EnvelopeView).record.graphs
  ).toEqual([{id: 'graph', nodes: []}]);
});

test('lens records without an encoding table are read unchanged', () => {
  const {record, ...rest} = envelope;
  expect(expandLensRecordEnvelope({...rest, record})).toEqual(envelope);
});

test('interned strings inside plain graph objects are restored', () => {
  const expanded = expandLensRecordEnvelope({
    schema: 'luma.lens-record/1',
    encoding: {strings: ['scan-level-0']},
    record: {graphs: [{id: '~0', nodes: [{id: '~0', label: '~~literal'}]}]}
  }) as unknown as EnvelopeView;
  expect(expanded.record.graphs[0]).toEqual({
    id: 'scan-level-0',
    nodes: [{id: 'scan-level-0', label: '~literal'}]
  });
});

test('metric rows share exact field layouts and preserve node order and optional fields', () => {
  const nodes = {
    'z-node': {cpuEncodeMs: 0, gpuTimeMs: 0, gpuBegin: 1e-7, gpuEnd: 1e-7, passIndex: 0},
    'a-node': {cpuEncodeMs: 0.125, counters: {count: 7}},
    '~:node': {cpuEncodeMs: 0.25, gpuTimeMs: 0.125, gpuBegin: 1, gpuEnd: 1.125, passIndex: 1},
    'b-node': {cpuEncodeMs: 0.5, counters: {count: 2}}
  };
  const tiny = {nodes: {single: {cpuEncodeMs: 0}}};
  const metrics = [
    {graph: 'graph-z', nodes, series: [{name: 'rows', values: [7, 2, 7]}]},
    {...tiny, graph: 'graph-a'}
  ];
  const original = {record: {metrics}};
  const expectedJson = JSON.stringify(original);
  const compacted = compactLensRecordEnvelope(original) as {
    record: {metrics: {nodes: unknown}[]};
  };
  expect(compacted.record.metrics.map(metric => metric.nodes)).toEqual([
    [
      'rows:1',
      [
        ['cpuEncodeMs', 'gpuTimeMs', 'gpuBegin', 'gpuEnd', 'passIndex'],
        ['cpuEncodeMs', 'counters']
      ],
      [
        ['z-node', 0, 0, 0, 1e-7, 1e-7, 0],
        ['a-node', 1, 0.125, {count: 7}],
        ['~:node', 0, 0.25, 0.125, 1, 1.125, 1],
        ['b-node', 1, 0.5, {count: 2}]
      ]
    ],
    tiny.nodes
  ]);
  const expanded = expandLensRecordEnvelope(JSON.parse(JSON.stringify(compacted)));
  expect(JSON.stringify(expanded)).toBe(expectedJson);
  expect(JSON.stringify(original)).toBe(expectedJson);
  expect(expandLensRecordEnvelope({...original, encoding: {}})).toEqual(JSON.parse(expectedJson));
});

test.each([
  {nodes: ['rows:2', [], []], message: 'expected rows:1, shapes and rows'},
  {
    nodes: ['rows:1', [['gpuBegin', 'gpuBegin']], []],
    message: 'shapes must contain unique field names'
  },
  {nodes: ['rows:1', [[]], [[0, 0]]], message: 'row must start with a node id'},
  {nodes: ['rows:1', [[]], [['first', 1]]], message: 'row must match a declared shape'},
  {
    nodes: ['rows:1', [['cpuEncodeMs']], [['first', 0]]],
    message: 'row must match a declared shape'
  },
  {
    nodes: [
      'rows:1',
      [[]],
      [
        ['first', 0],
        ['first', 0]
      ]
    ],
    message: 'duplicate node id first'
  }
])('rejects malformed metric rows with $message', ({nodes, message}) => {
  const compacted = {encoding: {}, record: {metrics: [{nodes}]}};
  expect(() => expandLensRecordEnvelope(compacted)).toThrow(
    `Invalid lens record metric nodes: ${message}`
  );
});

function makeMetricEnvelope(nodeIds: string[], nodes: unknown) {
  const record = makeY2Record([]);
  const graph = record.graphs[0];
  return {
    schema: 'luma.lens-record/1',
    scenarioId: 'gpu-core.cards',
    recordedAt: '2026-12-03T00:00:00Z',
    adapterLabel: 'test',
    encoding: {},
    record: {
      ...record,
      graphs: [
        {
          ...graph,
          nodes: nodeIds.map(id => ({
            id,
            label: id,
            namespace: '',
            kind: 'pass',
            attrs: {},
            reads: [],
            writes: []
          }))
        }
      ],
      metrics: [
        {
          schema: 'luma.computation-metrics/1',
          runId: record.runId,
          graph: graph.id,
          timebase: 'ms',
          encoding: {coalesced: false, timestamped: true, taps: 0, lensTwin: false},
          nodes
        }
      ]
    }
  };
}

test('the public codec preserves __proto__ as an own metric node id', () => {
  const nodeIds = ['last', '__proto__', 'first'];
  const shape = ['cpuEncodeMs', 'gpuTimeMs', 'gpuBegin', 'gpuEnd', 'passIndex'];
  const rows = [
    ['last', 0, 0, 1, 1, 2, 0],
    ['__proto__', 0, 0.5, 2, 2, 4, 1],
    ['first', 0, 1, 0, 4, 4, 2]
  ];
  const expected = {cpuEncodeMs: 0.5, gpuTimeMs: 2, gpuBegin: 2, gpuEnd: 4, passIndex: 1};
  const {record, ...metadata} = fromRecordedLensFile(
    makeMetricEnvelope(nodeIds, ['rows:1', [shape], rows])
  );
  const initialNodes = record.metrics![0].nodes;
  expect(Object.hasOwn(initialNodes, '__proto__')).toBe(true);
  expect(initialNodes['__proto__']).toEqual(expected);

  const rewritten = JSON.parse(JSON.stringify(toRecordedLensFile(record, metadata)));
  expect(rewritten.record.metrics[0].nodes).toEqual(['rows:1', [shape], rows]);
  const restoredNodes = fromRecordedLensFile(rewritten).record.metrics![0].nodes;
  expect(Object.keys(restoredNodes)).toEqual(nodeIds);
  expect(Object.hasOwn(restoredNodes, '__proto__')).toBe(true);
  expect(restoredNodes['__proto__']).toEqual(expected);
});

test.each([
  {format: 'a tagged row with text', nodes: ['rows:1', [['cpuEncodeMs']], [['n', 0, '7']]]},
  {format: 'a legacy map with text', nodes: {n: {cpuEncodeMs: '7'}}},
  {format: 'a tagged row missing the duration', nodes: ['rows:1', [[]], [['n', 0]]]},
  {format: 'a legacy map with a negative duration', nodes: {n: {cpuEncodeMs: -1}}}
])('the public reader refuses invalid CPU timing in $format', ({nodes}) => {
  expect(() => fromRecordedLensFile(makeMetricEnvelope(['n'], nodes))).toThrow(
    /cpuEncodeMs.*Expected a finite nonnegative CPU encode duration in milliseconds/
  );
});

test('UDF-04 delegates capture codec for every category and reads an existing archive', async () => {
  const codec = await import('@luma-contributors/analysis/computation-record');
  const {toRecordedLensFile, fromRecordedLensFile} = await import(
    '../../src/computation-lenses/registry'
  );
  const {makeY2Record, makeY2Capture} = await import(
    '../computation-views/fixtures/y2-card-records'
  );
  const {readFileSync} = await import('node:fs');
  const {vi} = await import('vitest');
  const serialize = vi.spyOn(codec, 'serializeGPUComputationCaptures');
  const deserialize = vi.spyOn(codec, 'deserializeGPUComputationCaptures');
  try {
    const record = makeY2Record([]);
    // Literal IEEE-754 words: 2, quiet NaN, +infinity, -infinity, negative zero.
    const words = new Uint32Array([0x40000000, 0x7fc12345, 0x7f800000, 0xff800000, 0x80000000]);
    for (const category of ['snapshots', 'stamps', 'replays'] as const) {
      record.captures![category] = [
        makeY2Capture(category, [], {
          values: new Float32Array(words.buffer),
          ...(category === 'replays' ? {provenance: 'gpu-replay'} : {})
        })
      ];
    }
    const file = toRecordedLensFile(record, {
      scenarioId: 'gpu-core.scan',
      recordedAt: '2026-11-20T00:00:00Z',
      adapterLabel: 'test'
    });
    const restored = fromRecordedLensFile(JSON.parse(JSON.stringify(file))).record;
    expect(serialize).toHaveBeenCalled();
    expect(deserialize).toHaveBeenCalled();
    for (const category of ['snapshots', 'stamps', 'replays'] as const) {
      const capture = restored.captures![category][0];
      const values = capture.values as Float32Array;
      expect(Array.from(new Uint32Array(values.buffer, values.byteOffset, values.length))).toEqual(
        Array.from(words)
      );
      expect(capture).not.toHaveProperty('role');
    }
    const archive = JSON.parse(
      readFileSync(
        new URL(
          '../../../../docs/lens-records/gpu-spatial-analysis.pair-gather.json',
          import.meta.url
        ),
        'utf8'
      )
    );
    expect(fromRecordedLensFile(archive).record.captures!.snapshots.length).toBeGreaterThan(0);
  } finally {
    serialize.mockRestore();
    deserialize.mockRestore();
  }
});

test('UDF-04 legacy arrays retain signed zero and tokens while malformed lanes reject', async () => {
  const {toRecordedLensFile, fromRecordedLensFile} = await import(
    '../../src/computation-lenses/registry'
  );
  const {makeY2Record, makeY2Capture} = await import(
    '../computation-views/fixtures/y2-card-records'
  );
  const record = makeY2Record([makeY2Capture('legacy', [1, 2, 3, 4, 5])]);
  const file = expandLensRecordEnvelope(
    toRecordedLensFile(record, {
      scenarioId: 'gpu-core.scan',
      recordedAt: '2026-11-20T00:00:00Z',
      adapterLabel: 'test'
    })
  ) as {
    record: {captures: {snapshots: {values: unknown; valueCount?: number}[]}};
  };
  const capture = file.record.captures.snapshots[0];
  delete capture.valueCount;
  capture.values = [2, 'NaN', 'Infinity', '-Infinity', -0];
  const values = fromRecordedLensFile(file).record.captures!.snapshots[0].values;
  expect(values[0]).toBe(2);
  expect(Number.isNaN(values[1])).toBe(true);
  expect(values[2]).toBe(Infinity);
  expect(values[3]).toBe(-Infinity);
  expect(Object.is(values[4], -0)).toBe(true);
  capture.values = [2, null];
  expect(() => fromRecordedLensFile(file)).toThrow();
  capture.values = [2, 3];
  capture.valueCount = 3;
  expect(() => fromRecordedLensFile(file)).toThrow('payload length does not match');
});

test('B10 unrelated schema-valued graph metadata is not a capture sidecar', async () => {
  const {toRecordedLensFile, fromRecordedLensFile} = await import(
    '../../src/computation-lenses/registry'
  );
  const {makeRecord} = await import('../computation-views/fixtures/v4-record');
  const record = makeRecord();
  record.graphs[0].attrs = {schema: 'luma.computation-captures/1', source: 'historical import'};
  const restored = fromRecordedLensFile(
    toRecordedLensFile(record, {
      scenarioId: 'gpu-core.scan',
      recordedAt: '2026-11-20T00:00:00Z',
      adapterLabel: 'test'
    })
  ).record;
  expect(restored.graphs[0].attrs).toEqual(record.graphs[0].attrs);
});

test('S2 shared capture save boundary rejects invalid lanes, component lengths and metadata', async () => {
  const {toRecordedLensFile} = await import('../../src/computation-lenses/registry');
  const {makeY2Record, makeY2Capture} = await import(
    '../computation-views/fixtures/y2-card-records'
  );
  const save = (metadata: Parameters<typeof makeY2Capture>[2]) =>
    toRecordedLensFile(makeY2Record([makeY2Capture('invalid', [1], metadata)]), {
      scenarioId: 'gpu-core.scan',
      recordedAt: '2026-11-20T00:00:00Z',
      adapterLabel: 'test'
    });
  for (const values of [[1.5], [-1], [4294967296]])
    expect(() => save({elementType: 'u32', values})).toThrow('invalid u32 lane');
  for (const values of [[1.5], [-2147483649], [2147483648]])
    expect(() => save({elementType: 'i32', values})).toThrow('invalid i32 lane');
  expect(() => save({components: 2, values: [1, 2, 3]})).toThrow('whole components');
  expect(() => save({name: ''})).toThrow('nonempty string');
  expect(() => save({id: ''})).toThrow('nonempty string');
  expect(() => save({components: 0})).toThrow('positive safe integer');
});

test('W5-22 file loading validates capture IDs across every sidecar category', async () => {
  const {toRecordedLensFile, fromRecordedLensFile} = await import(
    '../../src/computation-lenses/registry'
  );
  const {makeY2Record, makeY2Capture} = await import(
    '../computation-views/fixtures/y2-card-records'
  );
  for (const category of ['snapshots', 'stamps', 'replays'] as const) {
    const record = makeY2Record([makeY2Capture('first', [1], {id: 'duplicate'})]);
    record.captures![category] = [
      ...record.captures![category],
      makeY2Capture('second', [2], {
        id: 'duplicate',
        provenance: category === 'replays' ? 'gpu-replay' : 'gpu-readback'
      })
    ];
    const file = toRecordedLensFile(record, {
      scenarioId: 'gpu-core.scan',
      recordedAt: record.createdAt,
      adapterLabel: 'fixture'
    });
    expect(() => fromRecordedLensFile(JSON.parse(JSON.stringify(file)))).toThrow(
      'Duplicate capture id'
    );
  }
});
