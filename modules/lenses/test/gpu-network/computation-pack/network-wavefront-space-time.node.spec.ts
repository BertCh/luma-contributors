// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, test} from 'vitest';
import type {GPUComputationCapture} from '@luma-contributors/analysis/computation-record';
import {toRecordedLensFile} from '../../../src/computation-lenses/registry-implementation';
import {
  createViewContext,
  ViewRegistry
} from '../../../src/computation-views/registry/view-registry';
import {buildLensTwin} from '../../../src/computation-views/twin/static-twin';
import {findViewNodes, viewNodeToHtml} from '../../../src/computation-views/view-node';
import {
  buildNetworkWavefrontSpaceTimeModel,
  NETWORK_WAVEFRONT_SPACE_TIME_VIEW
} from '../../../src/gpu-network/computation-pack/views/index';
import {
  buildNetworkWavefrontModel,
  NETWORK_WAVEFRONT_VIEW
} from '../../../src/gpu-network/computation-pack/views/network-wavefront-view';
import {sampleEvenly} from '../../../src/gpu-network/computation-pack/views/network-wavefront-space-time';
import {
  loadEndOnlyReachabilityArchive,
  makeArchivedWavefrontRecord,
  makeSparseWavefrontRecord,
  makeWavefrontRegistry
} from './network-wavefront-space-time-fixtures';

test('wavefront sampling keeps the final observation when only one sample fits', () => {
  expect(sampleEvenly([4, 9, 11], 1)).toEqual([11]);
});

test('sparse readbacks preserve CSR node keys, true round distances, gaps and independent replay evidence', () => {
  const record = makeSparseWavefrontRecord();
  const context = createViewContext(record);
  const model = buildNetworkWavefrontSpaceTimeModel(context);
  expect(model.wavefront.edges).toEqual([
    [0, 1],
    [1, 2]
  ]);
  // Node 1 is finite only in round 9. No full observed readback of node 3 is finite.
  expect(model.wavefront.arrivals).toEqual([4, 9, 11, Infinity]);
  expect(model.reachedNodeCount).toBe(3);
  expect(model.observedRounds).toEqual([4, 9, 11]);
  expect(model.missingRounds).toEqual([
    {firstRound: 5, lastRound: 8},
    {firstRound: 10, lastRound: 10}
  ]);
  expect(model.missingRoundCount).toBe(5);
  expect(Array.from(model.wavefront.replays[0].values)).toEqual([0, Infinity, 3, 4]);

  const tree = NETWORK_WAVEFRONT_SPACE_TIME_VIEW.render(model, context);
  const marks = findViewNodes(tree, node => node.attributes['data-wavefront-node'] !== undefined);
  const marksByNode = new Map(marks.map(mark => [mark.attributes['data-key'], mark.attributes]));
  const expected = [
    {node: 0, round: 4, horizontal: 290.24, vertical: 377.04},
    {node: 1, round: 9, horizontal: 483.68, vertical: 219.89714285714285},
    {node: 2, round: 11, horizontal: 433.76, vertical: 50.96},
    {node: 3, round: undefined, horizontal: 240.32, vertical: 296.96}
  ];
  expect(marks).toHaveLength(4);
  for (const {node, round, horizontal, vertical} of expected) {
    const mark = marksByNode.get(node)!;
    expect(mark['data-iteration']).toBe(round);
    expect(mark['cx']).toBeCloseTo(horizontal, 8);
    expect(mark['cy']).toBeCloseTo(vertical, 8);
  }
  expect(marksByNode.get(3)?.['fill']).toBe('none');
  const gaps = findViewNodes(
    tree,
    node => node.attributes['data-first-missing-round'] !== undefined
  );
  expect(gaps.map(gap => gap.attributes['data-first-missing-round'])).toEqual([5, 10]);
  expect(gaps.map(gap => gap.attributes['data-last-missing-round'])).toEqual([8, 10]);
  const replay = findViewNodes(tree, node => node.attributes['data-replay-round'] === 6)[0];
  expect(
    findViewNodes(replay, node => node.attributes['data-key'] === 3)[0].attributes
  ).toMatchObject({
    'data-provenance': 'replay',
    'data-key-space': 'node',
    fill: 'url(#lens-space-time-replay-0-hatched)'
  });
  const nonfiniteReplayNode = findViewNodes(
    replay,
    node => node.tag === 'circle' && node.attributes['cx'] === 476 && node.attributes['cy'] === 336
  )[0];
  expect(nonfiniteReplayNode.attributes['fill']).toBe('#f1f1ef');
  expect(nonfiniteReplayNode.attributes['data-action']).toBeUndefined();
});

test('archived nodes use the same keys and first finite readbacks as the complete wavefront model', () => {
  const record = makeArchivedWavefrontRecord();
  const context = createViewContext(record, {bindings: {entity: 1}, ground: 'dark'});
  const previous = buildNetworkWavefrontModel(context);
  const model = buildNetworkWavefrontSpaceTimeModel(context);
  expect(model.wavefront.points).toEqual(previous.points);
  expect(model.wavefront.edges).toEqual(previous.edges);
  expect(model.wavefront.edges).toHaveLength(2810);
  expect(model.wavefront.arrivals).toEqual(previous.arrivals);
  expect(model.observedRounds).toEqual([0, 1, 2, 4, 8, 16, 32, 37]);
  expect(previous.frames.map(frame => frame.iteration)).not.toContain(8);
  expect(model.missingRoundCount).toBe(30);
  expect(model.reachedNodeCount).toBe(1199);
  const archivedFirstFinite = [
    [0, 32],
    [1, 32],
    [2, 16],
    [7, 8],
    [75, 4],
    [77, 2],
    [78, 1],
    [737, 37],
    [1088, 0]
  ];
  for (const [node, round] of archivedFirstFinite)
    expect(model.wavefront.arrivals[node]).toBe(round);
  expect(model.wavefront.points[1088]).toEqual([-87.63471221923828, 41.88323974609375]);
  const replay = model.wavefront.replays[0];
  expect(replay.iteration).toBe(18);
  expect(Array.from(replay.values).filter(Number.isFinite)).toHaveLength(759);
  expect(Number.isFinite(replay.values[1])).toBe(true);
  expect(model.wavefront.arrivals[1]).toBe(32);

  const unpinnedTree = NETWORK_WAVEFRONT_SPACE_TIME_VIEW.render(model, createViewContext(record));
  const isNodeOne = (mark: {attributes: Record<string, unknown>}) =>
    mark.attributes['data-wavefront-node'] === 'first-finite' && mark.attributes['data-key'] === 1;
  expect(findViewNodes(unpinnedTree, isNodeOne)).toHaveLength(0);
  const tree = NETWORK_WAVEFRONT_SPACE_TIME_VIEW.render(model, context);
  const pinned = findViewNodes(tree, isNodeOne);
  expect(pinned).toHaveLength(1);
  expect(pinned[0].attributes['data-iteration']).toBe(32);
  expect(
    findViewNodes(tree, node => node.attributes['data-wavefront-node'] !== undefined).length
  ).toBeLessThanOrEqual(257);
  expect(Buffer.byteLength(viewNodeToHtml(tree))).toBeLessThan(256 * 1024);
});

test('a different resource with the same capture name cannot insert rounds or mark arrivals', () => {
  const record = makeSparseWavefrontRecord();
  record.graphs[0].resources = [
    {id: 'other-costs', kind: 'buffer', bytes: 16, ownership: 'imported'}
  ];
  const archiveCapture = record.captures.snapshots.find(entry => entry.id === 'costs-round-4')!;
  const capture = {...archiveCapture, resource: 'other-costs', iteration: 6, values: [0, 2, 4, 8]};
  record.captures.snapshots = [...record.captures.snapshots, {...capture, id: 'costs-round-6'}];
  record.captures.replays = [
    ...record.captures.replays,
    {...capture, id: 'other-costs-replay', provenance: 'gpu-replay'}
  ];
  const model = buildNetworkWavefrontSpaceTimeModel(createViewContext(record));
  expect(model.observedRounds).toEqual([4, 9, 11]);
  expect(model.wavefront.arrivals).toEqual([4, 9, 11, Infinity]);
  expect(model.wavefront.replays.map(replay => replay.id)).toEqual(['costs-replay-6']);
});

type SparseRecord = ReturnType<typeof makeSparseWavefrontRecord>;

function getRoadGeometry(record: SparseRecord) {
  const geometry = record.captures.snapshots.find(capture => capture.id === 'roads')?.geometry;
  if (geometry?.kind !== 'graph') throw new Error('expected a context graph in the fixture');
  return geometry;
}

function keepTwoCostRounds(record: SparseRecord) {
  record.captures.snapshots = record.captures.snapshots.filter(
    capture => capture.name !== 'costs' || ['costs-round-4', 'costs-round-11'].includes(capture.id)
  );
  record.captures.stamps = [];
}

function diagnosticRounds(iterations: number[]): GPUComputationCapture[] {
  return iterations.map((iteration, index) => ({
    id:
      index === iterations.indexOf(iteration)
        ? `diagnostic-round-${iteration}`
        : `diagnostic-copy-${index}`,
    name: 'diagnostic',
    iteration,
    keySpace: 'node',
    elementType: 'f32',
    provenance: 'gpu-readback',
    values: [0, 0, 0, 0]
  }));
}

test('a declared values capture wins over a diagnostic with more observed rounds', () => {
  const record = makeSparseWavefrontRecord();
  keepTwoCostRounds(record);
  record.captures.snapshots = [...record.captures.snapshots, ...diagnosticRounds([0, 1, 2])];
  const model = buildNetworkWavefrontSpaceTimeModel(createViewContext(record));
  expect(model.observedRounds).toEqual([4, 11]);
  expect(model.wavefront.arrivals).toEqual([4, Infinity, 11, Infinity]);

  const competing = makeSparseWavefrontRecord();
  keepTwoCostRounds(competing);
  delete getRoadGeometry(competing).valuesCapture;
  competing.captures.snapshots = [...competing.captures.snapshots, ...diagnosticRounds([0, 1, 2])];
  const competingContext = createViewContext(competing);
  expect(NETWORK_WAVEFRONT_SPACE_TIME_VIEW.satisfies(competingContext)).toEqual({
    ok: false,
    reason: 'valuesCapture must identify one unambiguous round series'
  });
  expect(() => buildNetworkWavefrontSpaceTimeModel(competingContext)).toThrow(
    'network-wavefront-space-time-view valuesCapture must identify one unambiguous round series'
  );
});

test('geometry companions use the observation frame and round series stay on the observation graph', () => {
  const record = makeSparseWavefrontRecord();
  record.graphs = [...record.graphs, {...record.graphs[0], id: 'other-network'}];
  const geometry = getRoadGeometry(record);
  geometry.layoutCapture = 'node-layout';
  delete geometry.valuesCapture;
  const inScope = record.captures.snapshots.map(capture => ({...capture, graph: 'network'}));
  const layout = inScope.find(capture => capture.id === 'layout')!;
  layout.name = 'node-layout';
  layout.iteration = 11;
  inScope.find(capture => capture.id === 'roads')!.iteration = 11;
  record.captures.snapshots = [
    {...layout, id: 'earlier-layout', iteration: 4, values: [0, 0, 9, 0, 9, 9, 0, 9]},
    ...inScope,
    ...diagnosticRounds([0, 1, 2, 3]).map(capture => ({...capture, graph: 'other-network'}))
  ];
  const model = buildNetworkWavefrontSpaceTimeModel(createViewContext(record));
  expect(model.wavefront.points).toEqual([
    [0, 0],
    [2, 0],
    [2, 2],
    [0, 2]
  ]);
  expect(model.observedRounds).toEqual([4, 9, 11]);
  expect(model.wavefront.arrivals).toEqual([4, 9, 11, Infinity]);
});

test('shifted snapshots and replays are excluded even when their buffers match the layout width', () => {
  const record = makeSparseWavefrontRecord();
  const shifted = record.captures.snapshots.find(capture => capture.id === 'costs-round-4')!;
  shifted.meaning = 'first:8';
  shifted.values = [0, 2, 4, 8];
  record.captures.replays[0].meaning = 'first:8';
  const model = buildNetworkWavefrontSpaceTimeModel(createViewContext(record));
  expect(model.observedRounds).toEqual([9, 11]);
  expect(model.wavefront.arrivals).toEqual([9, 9, 11, Infinity]);
  expect(model.wavefront.replays).toEqual([]);
});

test('the archive finalization step cannot extend the rounds when the axis has no size', () => {
  const record = makeArchivedWavefrontRecord();
  record.axes.axes = record.axes.axes.map(axis =>
    axis.id === 'iteration' ? {...axis, size: undefined} : axis
  );
  const model = buildNetworkWavefrontSpaceTimeModel(createViewContext(record));
  expect(model.observedRounds).toEqual([0, 1, 2, 4, 8, 16, 32, 37]);
  expect(model.missingRoundCount).toBe(30);
});

test('space–time is opt-in and a requested thumbnail still uses the original final frame', () => {
  const record = makeSparseWavefrontRecord();
  const file = toRecordedLensFile(record, {
    scenarioId: 'gpu-network.fixture',
    recordedAt: record.createdAt,
    adapterLabel: 'Fixture GPU'
  });
  const directive = {scenario: file.scenarioId, rung: 'iterations'};
  const originalRegistry = new ViewRegistry();
  originalRegistry.register(NETWORK_WAVEFRONT_VIEW);
  const registry = makeWavefrontRegistry();
  const original = buildLensTwin(file, directive, {registry});
  expect(original).toEqual(buildLensTwin(file, directive, {registry: originalRegistry}));
  const frames = original.figure.html.match(/<g class="cv-frame"[^>]*>/g)!;
  expect(frames.map(frame => frame.match(/data-iteration="(\d+)"/)?.[1])).toEqual([
    '4',
    '5',
    '8',
    '9',
    '9',
    '10',
    '11',
    '30'
  ]);
  expect(frames.filter(frame => !frame.includes(' hidden'))).toEqual([frames[7]]);
  expect(original.figure.html).toContain('data-cv-play');
  const projectedDirective = {...directive, view: NETWORK_WAVEFRONT_SPACE_TIME_VIEW.id};
  const projected = buildLensTwin(file, projectedDirective, {registry});
  expect(projected.viewId).toBe(NETWORK_WAVEFRONT_SPACE_TIME_VIEW.id);
  expect(projected.figure.html).toContain('data-wavefront-projection="space-time"');
  const thumbnail = buildLensTwin(file, projectedDirective, {registry, size: 'thumbnail'}).figure
    .html;
  expect(thumbnail).toBe(
    buildLensTwin(file, directive, {registry: originalRegistry, size: 'thumbnail'}).figure.html
  );
  expect(thumbnail.match(/<g class="cv-frame"[^>]*>/g)).toEqual([
    '<g class="cv-frame" data-cv-frame="0" data-iteration="30">'
  ]);
  expect(thumbnail.match(/data-key="\d+"/g)).toEqual([
    'data-key="0"',
    'data-key="1"',
    'data-key="2"',
    'data-key="3"'
  ]);
  expect(thumbnail).toContain('cx="476" cy="24"');
  expect(thumbnail).toContain('Final recorded frame only.');
  expect(thumbnail).not.toContain('data-cv-play');
});

test('the default replay thumbnail retains its original reached and unreached vector marks', () => {
  const context = createViewContext(makeSparseWavefrontRecord());
  const model = NETWORK_WAVEFRONT_VIEW.build(context);
  const tree = NETWORK_WAVEFRONT_VIEW.render(model, context);
  const replay = findViewNodes(
    tree,
    node => node.attributes['aria-label'] === 'replay · round 6'
  )[0];
  const reached = findViewNodes(replay, node => node.attributes['data-key'] === 0)[0];
  expect(reached.attributes).toEqual({
    class: 'cv-replay-hatch',
    'data-role': 'output',
    'stroke-width': '1',
    fill: 'url(#lens-thumbnail-5-hatched)',
    stroke: '#dadaeb',
    r: '3',
    'data-provenance': 'replay',
    cx: 164,
    cy: 336,
    'data-action': 'pick',
    'data-axis': 'entity',
    'data-key': 0
  });
  const unreached = findViewNodes(
    replay,
    node => node.tag === 'circle' && node.attributes['cx'] === 476 && node.attributes['cy'] === 336
  )[0];
  expect(unreached.attributes).toEqual({
    class: 'cv-mark cv-mark--context cv-point',
    'data-role': 'context',
    'stroke-width': '1',
    fill: 'url(#lens-thumbnail-5-hatched)',
    stroke: '#f1f1ef',
    r: '1.5',
    'aria-hidden': 'true',
    'data-provenance': 'replay',
    cx: 476,
    cy: 336
  });
});

test('an available projection leaves the realized fallback first unless explicitly requested', () => {
  const record = makeSparseWavefrontRecord();
  keepTwoCostRounds(record);
  record.captures.snapshots = [...record.captures.snapshots, ...diagnosticRounds([0, 0, 0])];
  const registry = makeWavefrontRegistry();
  const context = createViewContext(record);
  expect(NETWORK_WAVEFRONT_VIEW.satisfies(context).ok).toBe(false);
  expect(NETWORK_WAVEFRONT_SPACE_TIME_VIEW.satisfies(context).ok).toBe(true);
  expect(registry.resolveRung(context, 'iterations')).toMatchObject({
    status: 'enabled',
    view: {id: 'realized-view'}
  });
  expect(
    registry.resolveRung(context, 'iterations', NETWORK_WAVEFRONT_SPACE_TIME_VIEW.id)
  ).toMatchObject({
    status: 'enabled',
    view: {id: NETWORK_WAVEFRONT_SPACE_TIME_VIEW.id}
  });
});

test('the current end-only archive keeps its existing iterations fallback', () => {
  const archive = loadEndOnlyReachabilityArchive();
  const registry = makeWavefrontRegistry();
  const twin = buildLensTwin(
    archive,
    {
      scenario: archive.scenarioId,
      rung: 'iterations',
      view: NETWORK_WAVEFRONT_SPACE_TIME_VIEW.id
    },
    {registry}
  );
  expect(twin).toEqual(
    buildLensTwin(archive, {scenario: archive.scenarioId, rung: 'iterations'}, {registry})
  );
  expect(twin.viewId).toBe('skeleton-view');
  expect(twin.figure.html).not.toContain('data-wavefront-projection');
});

function setCaptureValues(record: SparseRecord, id: string, values: number[]) {
  record.captures.snapshots.find(capture => capture.id === id)!.values = values;
}

test.each<[string, (record: SparseRecord) => void]>([
  [
    'geometry must identify one context graph readback',
    record => {
      record.captures.snapshots = record.captures.snapshots.filter(
        capture => capture.id !== 'roads'
      );
    }
  ],
  [
    'geometry must identify one solver graph with round structure for encoded graphs',
    record => {
      record.captures.snapshots.find(capture => capture.id === 'roads')!.graph = 'unrelated-graph';
    }
  ],
  [
    'layout must contain both coordinates for every node',
    record => setCaptureValues(record, 'layout', [0])
  ],
  [
    'layout and context graph must use the full zero-based node window',
    record => {
      record.captures.snapshots.find(capture => capture.id === 'layout')!.meaning = 'first:8';
    }
  ],
  [
    'layout must match the declared node count',
    record => {
      record.axes.keySpaces.find(space => space.id === 'node')!.size = 8;
    }
  ],
  [
    'layout coordinates must all be finite',
    record => setCaptureValues(record, 'layout', [0, Infinity, 2, 0, 2, 2, 0, 2])
  ],
  [
    'layout coordinates must have magnitude at most 2^52 native units',
    record => {
      setCaptureValues(record, 'layout', Array(8).fill(2 ** 55));
    }
  ],
  [
    'offsets must be zero-based, start at zero and contain node count plus one entries',
    record => setCaptureValues(record, 'offsets', [0, 1])
  ],
  [
    'targets must be a zero-based captured CSR targets vector',
    record => {
      record.captures.snapshots.find(capture => capture.id === 'targets')!.meaning = 'first:8';
    }
  ],
  [
    'offsets must be nondecreasing integers within the targets length',
    record => setCaptureValues(record, 'offsets', [0, 2, 1, 2, 2])
  ],
  [
    'offsets must end at the targets length',
    record => setCaptureValues(record, 'offsets', [0, 1, 1, 1, 1])
  ],
  [
    'targets must contain integer node keys within the layout',
    record => setCaptureValues(record, 'targets', [1, 4])
  ],
  [
    'valuesCapture must identify a readback series in the context graph',
    record => {
      getRoadGeometry(record).valuesCapture = 'costs-replay-6';
    }
  ],
  [
    'snapshots must contain full zero-based float32 node readbacks at two distinct observed rounds of one capture',
    record => {
      record.captures.snapshots = record.captures.snapshots.filter(
        capture => capture.iteration !== 4 && capture.iteration !== 11
      );
    }
  ]
])('the space–time model requires that %s', (message, mutate) => {
  const record = makeSparseWavefrontRecord();
  mutate(record);
  const context = createViewContext(record);
  expect(NETWORK_WAVEFRONT_SPACE_TIME_VIEW.satisfies(context)).toEqual({
    ok: false,
    reason: message
  });
  expect(() => buildNetworkWavefrontSpaceTimeModel(context)).toThrow(
    `network-wavefront-space-time-view ${message}`
  );
});

test('loaded record evidence is checked once and replacement records are validated independently', () => {
  const record = makeSparseWavefrontRecord();
  const layout = record.captures.snapshots.find(capture => capture.id === 'layout')!;
  const layoutValues = Array.from(layout.values);
  let coordinateReads = 0;
  Object.defineProperty(layoutValues, '0', {
    get: () => {
      coordinateReads++;
      return 0;
    }
  });
  layout.values = layoutValues;
  expect(NETWORK_WAVEFRONT_SPACE_TIME_VIEW.satisfies(createViewContext(record)).ok).toBe(true);
  expect(NETWORK_WAVEFRONT_SPACE_TIME_VIEW.satisfies(createViewContext(record)).ok).toBe(true);
  expect(coordinateReads).toBe(1);
  buildNetworkWavefrontSpaceTimeModel(createViewContext(record));
  expect(coordinateReads).toBe(2); // Building reads the first coordinate once to produce XY rows.

  const replacement = makeSparseWavefrontRecord();
  setCaptureValues(replacement, 'layout', [0]);
  expect(NETWORK_WAVEFRONT_SPACE_TIME_VIEW.satisfies(createViewContext(replacement)).ok).toBe(
    false
  );
});
