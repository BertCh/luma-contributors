// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {GPULinearNetworkConflation} from '../../../src/gpu-spatial-analysis/network-conflation/gpu-linear-network-conflation';
import {getGPULinearNetworkConflationParameterValues} from '../../../src/gpu-spatial-analysis/network-conflation/network-conflation-parameters';
import {NETWORK_CONFLATION_PATH_STATE} from '../../../src/gpu-spatial-analysis/network-conflation/network-conflation-topology-parameters';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {NO_MATCH, packNetwork} from './network-conflation-oracle';
import {
  CLOSED_TARGET,
  COVERAGE_SCALE,
  DISCONNECTED,
  FORK,
  LOOP_WITH_CYCLE,
  LOOP_WITHOUT_CYCLE,
  matchRoadsExhaustively,
  MIXED_ORIENTATIONS,
  OVERLAPPING,
  PARALLEL,
  REVERSED_PIECES,
  REVERSED_PROJECTIONS,
  SPLIT,
  type TopologyScene
} from './network-topology-conflation-oracle';
import {
  createTopologyTestProps,
  type TopologyTestFormat
} from './network-topology-conflation-test-utils';

const PATH_STATE = NETWORK_CONFLATION_PATH_STATE;
const FEATURE_COLUMNS = [
  'matched',
  'length',
  'fraction',
  'interval',
  'deviation',
  'validity',
  'attribute'
];

function createFixture(
  device: Device,
  scene: TopologyScene,
  {topology = true, maximumPathEdgeCount = 2, maximumIterations = 64, candidateCapacity = 32} = {}
) {
  const graph = new GPUCommandGraph(device, {id: 'road-topology-test'});
  const buffers = new Map<string, Buffer>();
  const source = packNetwork(scene.source);
  const target = packNetwork(scene.target);
  const inputWords: Record<string, Float32Array | Uint32Array> = {
    'source-positions': source.positions,
    'source-offsets': source.lineOffsets,
    'source-edges': new Uint32Array(scene.sourceEdges.flat()),
    'target-positions': target.positions,
    'target-offsets': target.lineOffsets,
    'target-edges': new Uint32Array(scene.targetEdges.flat()),
    'source-values': Uint32Array.from(scene.source, (_, row) => 100 + row),
    parameters: getGPULinearNetworkConflationParameterValues(scene.parameters)
  };
  const getBuffer = (name: string) => buffers.get(name)!;
  const view = <Format extends TopologyTestFormat>(
    name: string,
    format: Format,
    length: number
  ) => {
    const wordsPerRow = format === 'uint32x3' ? 3 : format === 'float32x2' ? 2 : 1;
    const data = inputWords[name];
    const buffer = data
      ? createInputBuffer(device, data.length ? data : new Uint32Array(wordsPerRow))
      : createOutputBuffer(device, wordsPerRow * Math.max(1, length));
    buffers.set(name, buffer);
    return importGraphBuffer(graph, name, buffer, format, length);
  };

  try {
    const props = createTopologyTestProps({
      view,
      sourceCount: scene.source.length,
      targetCount: scene.target.length,
      sourceVertexCount: source.positions.length / 2,
      targetVertexCount: target.positions.length / 2,
      maximumPathEdgeCount,
      maximumIterations,
      candidateCapacity
    });
    graph.add(
      new GPULinearNetworkConflation(
        topology
          ? props
          : {...props, topology: undefined, output: {...props.output, paths: undefined}}
      )
    );
    const compiled = graph.compile();
    const read = (name: string, count?: number) =>
      count === 0 ? Promise.resolve([]) : readUint32(getBuffer(name), count);
    return {
      async run() {
        submitGraph(device, compiled);
        const targetCount = scene.target.length;
        const pathSlots = targetCount * maximumPathEdgeCount;
        const [matched, values, validity, [complete], [candidateOverflow]] = await Promise.all([
          read('matched', targetCount),
          read('attribute', targetCount),
          read('validity', targetCount),
          read('complete'),
          read('overflow')
        ]);
        const legacy = {matched, values, validity, complete, candidateOverflow};
        if (!topology) return {legacy, paths: undefined};
        const [
          counts,
          states,
          rows,
          directions,
          [pathsComplete],
          [unresolved],
          [invalid],
          [pathOverflow],
          [iterationCount],
          [iterationLimitReached],
          [converged]
        ] = await Promise.all([
          read('path-edge-count', targetCount),
          read('path-state', targetCount),
          read('path-rows', pathSlots),
          read('path-directions', pathSlots),
          read('path-complete'),
          read('path-unresolved'),
          read('path-invalid'),
          read('path-overflow'),
          read('path-iterations'),
          read('path-limit'),
          read('path-converged')
        ]);
        const rowSlices = (words: number[]) =>
          counts.map((_, index) =>
            words.slice(index * maximumPathEdgeCount, (index + 1) * maximumPathEdgeCount)
          );
        return {
          legacy,
          paths: {
            counts,
            states,
            rows: rowSlices(rows),
            directions: rowSlices(directions),
            complete: pathsComplete,
            unresolved,
            invalid,
            candidateOverflow: pathOverflow,
            iterationCount,
            iterationLimitReached,
            converged
          }
        };
      },
      async readFeatureBits(row: number) {
        const columns = await Promise.all(FEATURE_COLUMNS.map(name => read(name)));
        return columns.map((words, index) =>
          FEATURE_COLUMNS[index] === 'interval' ? words.slice(row * 2, (row + 1) * 2) : words[row]
        );
      },
      readLengths: () => readFloat32(getBuffer('length'), scene.target.length),
      writeSourceEdges(edges: TopologyScene['sourceEdges']) {
        getBuffer('source-edges').write(new Uint32Array(edges.flat()));
      },
      destroy() {
        compiled.destroy();
        for (const buffer of buffers.values()) buffer.destroy();
      }
    };
  } catch (error) {
    for (const buffer of buffers.values()) buffer.destroy();
    throw error;
  }
}

it.each([
  {name: 'fork', scene: FORK, expected: [[1], [2], [3]], legacyRows: [1, 2, 3]},
  {name: 'parallel one-way roads', scene: PARALLEL, expected: [[0], [1]], legacyRows: [0, 1]},
  {name: 'a two-edge road', scene: SPLIT, expected: [[1, 0]], legacyRows: [NO_MATCH]},
  {name: 'overlapping envelopes', scene: OVERLAPPING, expected: [[0]], legacyRows: [0]},
  {
    name: 'an independent closed road',
    scene: CLOSED_TARGET,
    expected: [[], [1]],
    legacyRows: [0, 1]
  },
  {
    name: 'coverage beside a long anchor',
    scene: COVERAGE_SCALE,
    expected: [[1], [2]],
    legacyRows: [1, 2]
  }
])('matches the exhaustive assignment for $name', async ({scene, expected, legacyRows}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createFixture(device, scene);
  try {
    const oracle = matchRoadsExhaustively(scene, 2)!;
    expect(oracle.map(path => path.rows)).toEqual(expected);
    const {legacy, paths} = await fixture.run();
    const pad = (words: number[]) => [...words, ...Array(2 - words.length).fill(NO_MATCH)];
    expect(paths).toMatchObject({
      counts: oracle.map(path => path.rows.length),
      states: expected.map(rows => (rows.length > 0 ? PATH_STATE.resolved : PATH_STATE.unmatched)),
      rows: oracle.map(path => pad(path.rows)),
      directions: oracle.map(path => pad(path.directions)),
      complete: 1,
      unresolved: 0,
      invalid: 0,
      candidateOverflow: 0,
      iterationLimitReached: 0,
      converged: 1
    });
    expect(paths?.iterationCount).toBeGreaterThan(0);
    expect(legacy).toMatchObject({
      matched: legacyRows,
      values: legacyRows.map(row => (row === NO_MATCH ? NO_MATCH : 100 + row)),
      validity: legacyRows.map(row => Number(row !== NO_MATCH)),
      complete: 1,
      candidateOverflow: 0
    });
    const lengths = await fixture.readLengths();
    for (const [row, path] of oracle.entries()) {
      // Corridor coverage is in planar units and the independent oracle sums in float64.
      expect(Number.isFinite(lengths[row])).toBe(true);
      // The closed target has a preserved, unique legacy owner despite having no legal path.
      const publishedLength =
        scene === CLOSED_TARGET && row === 0 ? 10 : path.rows.length === 1 ? path.coverage : 0;
      expect(Math.abs(lengths[row] - publishedLength)).toBeLessThan(2e-5);
    }
  } finally {
    fixture.destroy();
  }
});

it.each([
  {
    name: 'opposite arms within one buffer',
    scene: MIXED_ORIENTATIONS,
    row: 0,
    attribute: 100,
    length: 21
  },
  {
    name: 'same-sign pieces in reverse order',
    scene: REVERSED_PIECES,
    row: 1,
    attribute: 101,
    length: 7
  },
  {
    name: 'backtracking within one source segment',
    scene: REVERSED_PROJECTIONS,
    row: 1,
    attribute: 101,
    length: 7
  }
])('matches the traversable corridor for $name', async ({scene, row, attribute, length}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createFixture(device, scene);
  try {
    const reference = matchRoadsExhaustively(scene, 2);
    expect(reference[0]).toMatchObject({rows: [row], directions: [0], coverage: length});
    const result = await fixture.run();
    expect(result.paths).toMatchObject({
      counts: [1],
      states: [PATH_STATE.resolved],
      rows: [[row, NO_MATCH]],
      directions: [[0, NO_MATCH]],
      complete: 1,
      unresolved: 0
    });
    expect(result.legacy).toMatchObject({matched: [row], values: [attribute], complete: 1});
    const [coverage] = await fixture.readLengths();
    expect(Number.isFinite(coverage)).toBe(true);
    expect(Math.abs(coverage - length)).toBeLessThan(2e-5);
  } finally {
    fixture.destroy();
  }
});

it.each([
  {
    name: 'opposite traversals of a single centre road',
    scene: LOOP_WITHOUT_CYCLE,
    rows: [],
    directions: []
  },
  {
    name: 'a genuine cycle with a reverse-digitized edge',
    scene: LOOP_WITH_CYCLE,
    rows: [0, 1, 2, 3],
    directions: [0, 1, 0, 0]
  }
])('requires distinct source edges for a target loop with $name', async ({
  scene,
  rows,
  directions
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createFixture(device, scene, {maximumPathEdgeCount: 4});
  try {
    expect(matchRoadsExhaustively(scene, 4)[0]).toMatchObject({rows, directions});
    const pad = (words: number[]) => [...words, ...Array(4 - words.length).fill(NO_MATCH)];
    const result = await fixture.run();
    expect(result.paths).toMatchObject({
      counts: [rows.length],
      states: [rows.length ? PATH_STATE.resolved : PATH_STATE.unmatched],
      rows: [pad(rows)],
      directions: [pad(directions)],
      complete: 1,
      unresolved: 0,
      candidateOverflow: 0,
      iterationLimitReached: 0
    });
  } finally {
    fixture.destroy();
  }
});

it('replays changed one-way permissions and clears every retained slot when topology is invalid', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createFixture(device, PARALLEL);
  try {
    expect((await fixture.run()).paths?.rows).toEqual([
      [0, NO_MATCH],
      [1, NO_MATCH]
    ]);
    const changed = {
      ...PARALLEL,
      sourceEdges: [
        [10, 11, 2],
        [21, 20, 2]
      ] as const
    };
    fixture.writeSourceEdges(changed.sourceEdges);
    const reference = matchRoadsExhaustively(changed, 2)!;
    expect(reference.map(path => path.rows)).toEqual([[1], [0]]);
    const replay = await fixture.run();
    expect(replay.paths?.rows).toEqual([
      [1, NO_MATCH],
      [0, NO_MATCH]
    ]);
    expect(replay.paths?.directions).toEqual([
      [1, NO_MATCH],
      [0, NO_MATCH]
    ]);
    expect(replay.legacy.values).toEqual([101, 100]);

    fixture.writeSourceEdges([
      [10, 11, 2],
      [NO_MATCH, 20, 4]
    ]);
    const invalid = await fixture.run();
    expect(invalid.paths).toMatchObject({
      counts: [0, 0],
      rows: [
        [NO_MATCH, NO_MATCH],
        [NO_MATCH, NO_MATCH]
      ],
      directions: [
        [NO_MATCH, NO_MATCH],
        [NO_MATCH, NO_MATCH]
      ],
      states: [PATH_STATE.unresolved, PATH_STATE.unresolved],
      complete: 0,
      invalid: 1,
      unresolved: 2,
      iterationCount: 0,
      iterationLimitReached: 0,
      converged: 0
    });
    expect(invalid.legacy.complete).toBe(0);
    expect(invalid.legacy.matched).toEqual([NO_MATCH, NO_MATCH]);
  } finally {
    fixture.destroy();
  }
});

it('clears previously written second-edge row and direction words on invalid replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createFixture(device, SPLIT);
  try {
    expect((await fixture.run()).paths).toMatchObject({
      counts: [2],
      rows: [[1, 0]],
      directions: [[0, 1]],
      states: [PATH_STATE.resolved]
    });
    fixture.writeSourceEdges([
      [NO_MATCH, 2, 1],
      [1, 2, 2],
      [4, 5, 2]
    ]);
    expect((await fixture.run()).paths).toMatchObject({
      counts: [0],
      rows: [[NO_MATCH, NO_MATCH]],
      directions: [[NO_MATCH, NO_MATCH]],
      states: [PATH_STATE.unresolved],
      invalid: 1,
      complete: 0
    });
  } finally {
    fixture.destroy();
  }
});

it('preserves a fully observed legacy road when the candidate prefix drops a later road', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const legacy = createFixture(device, DISCONNECTED, {topology: false, candidateCapacity: 1});
  try {
    const refined = createFixture(device, DISCONNECTED, {candidateCapacity: 1});
    try {
      expect((await legacy.run()).legacy).toMatchObject({
        matched: [0, NO_MATCH],
        values: [100, NO_MATCH],
        candidateOverflow: 1,
        complete: 0
      });
      const result = await refined.run();
      expect(result.legacy).toMatchObject({
        matched: [0, NO_MATCH],
        values: [100, NO_MATCH],
        candidateOverflow: 1,
        complete: 0
      });
      expect(result.paths).toMatchObject({
        counts: [0, 0],
        states: [PATH_STATE.unresolved, PATH_STATE.unresolved],
        complete: 0
      });
      expect(await refined.readFeatureBits(0)).toEqual(await legacy.readFeatureBits(0));
    } finally {
      refined.destroy();
    }
  } finally {
    legacy.destroy();
  }
});

it('publishes a provisional incumbent on budget exhaustion and preserves unique legacy rows bitwise', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const legacy = createFixture(device, FORK, {topology: false});
  const resolved = createFixture(device, FORK);
  const exhausted = createFixture(device, FORK, {maximumIterations: 10});
  const zero = createFixture(device, FORK, {maximumIterations: 0});
  try {
    expect((await legacy.run()).legacy.matched).toEqual([0, 2, 3]);
    await resolved.run();
    const provisional = await exhausted.run();
    const noBudget = await zero.run();
    expect(provisional.paths).toMatchObject({
      counts: [1, 1, 1],
      rows: [
        [1, NO_MATCH],
        [2, NO_MATCH],
        [3, NO_MATCH]
      ],
      states: [PATH_STATE.unresolved, PATH_STATE.unresolved, PATH_STATE.unresolved],
      complete: 0,
      unresolved: 3,
      iterationCount: 10,
      iterationLimitReached: 1,
      converged: 0
    });
    expect(noBudget.paths).toMatchObject({
      counts: [0, 0, 0],
      states: [PATH_STATE.unresolved, PATH_STATE.unresolved, PATH_STATE.unresolved],
      complete: 0,
      unresolved: 3,
      iterationCount: 0,
      iterationLimitReached: 1,
      converged: 0
    });
    for (const result of [provisional, noBudget]) {
      expect(result.legacy).toMatchObject({
        matched: [NO_MATCH, 2, 3],
        values: [NO_MATCH, 102, 103],
        complete: 0
      });
    }
    for (const row of [1, 2]) {
      const baselineBits = await legacy.readFeatureBits(row);
      expect(await resolved.readFeatureBits(row)).toEqual(baselineBits);
      expect(await exhausted.readFeatureBits(row)).toEqual(baselineBits);
      expect(await zero.readFeatureBits(row)).toEqual(baselineBits);
    }
  } finally {
    zero.destroy();
    exhausted.destroy();
    resolved.destroy();
    legacy.destroy();
  }
});

it('distinguishes path capacity, geometric candidate loss and an exhaustive partial assignment', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const limitedPath = createFixture(device, SPLIT, {maximumPathEdgeCount: 1});
  const limitedCandidates = createFixture(device, FORK, {candidateCapacity: 1});
  const brokenFork = {...FORK, sourceEdges: [...FORK.sourceEdges.slice(0, 3), [7, 4, 3] as const]};
  const partial = createFixture(device, brokenFork);
  try {
    const overflow = await limitedPath.run();
    expect(overflow.paths).toMatchObject({
      counts: [1],
      rows: [[2]],
      directions: [[0]],
      states: [PATH_STATE.unresolved],
      candidateOverflow: 1,
      iterationLimitReached: 0,
      converged: 0,
      complete: 0
    });
    expect(overflow.legacy.candidateOverflow).toBe(0);
    const candidateLoss = await limitedCandidates.run();
    expect(candidateLoss.legacy).toMatchObject({candidateOverflow: 1, complete: 0});
    expect(candidateLoss.paths).toMatchObject({
      counts: [0, 0, 0],
      unresolved: 3,
      complete: 0,
      candidateOverflow: 0,
      iterationLimitReached: 0
    });
    expect(matchRoadsExhaustively(brokenFork, 2).map(path => path.rows)).toEqual([[1], [2], []]);
    const partialResult = await partial.run();
    expect(partialResult.paths).toMatchObject({
      counts: [1, 1, 0],
      states: [PATH_STATE.resolved, PATH_STATE.resolved, PATH_STATE.unmatched],
      rows: [
        [1, NO_MATCH],
        [2, NO_MATCH],
        [NO_MATCH, NO_MATCH]
      ],
      unresolved: 0,
      complete: 1,
      converged: 1,
      iterationLimitReached: 0
    });
    expect(partialResult.legacy.matched).toEqual([1, 2, 3]);
  } finally {
    partial.destroy();
    limitedCandidates.destroy();
    limitedPath.destroy();
  }
});

it('distinguishes path enumeration work exhaustion from storage loss', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  // Eight parallel choices at each of four successive stations. No path closes at its start.
  // Four levels can be explored without overflowing the stride or emitting any option.
  const layered: TopologyScene = {
    source: Array.from({length: 32}, (_, index) => {
      const station = Math.floor(index / 8);
      return [
        [station, 0],
        [station + 1, 0]
      ] as const;
    }),
    target: [
      [
        [0, 0],
        [4, 0]
      ]
    ],
    sourceEdges: Array.from({length: 32}, (_, index) => {
      const station = Math.floor(index / 8);
      return [station, station + 1, 1] as const;
    }),
    targetEdges: [[31, 31, 1]],
    parameters: {bufferDistance: 0},
    corridors: [[]]
  };
  const fixture = createFixture(device, layered, {maximumPathEdgeCount: 4});
  try {
    expect((await fixture.run()).paths).toMatchObject({
      states: [PATH_STATE.unresolved],
      counts: [0],
      candidateOverflow: 0,
      iterationLimitReached: 1,
      iterationCount: 0,
      converged: 0,
      complete: 0
    });
  } finally {
    fixture.destroy();
  }
});

it('retains a provisional route when a different orientation summary exceeds its evidence budget', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const denseEvidence: TopologyScene = {
    source: [
      Array.from({length: 258}, (_, index) => [index, 0] as const),
      [
        [0, 0],
        [1, 0]
      ]
    ],
    target: [
      [
        [0, 0],
        [257, 0]
      ]
    ],
    sourceEdges: [
      [1, 2, 1],
      [3, 4, 1]
    ],
    targetEdges: [[31, 32, 1]],
    parameters: {bufferDistance: 0},
    corridors: [[]]
  };
  const fixture = createFixture(device, denseEvidence, {candidateCapacity: 512});
  try {
    expect((await fixture.run()).paths).toMatchObject({
      states: [PATH_STATE.unresolved],
      counts: [1],
      rows: [[1, NO_MATCH]],
      directions: [[0, NO_MATCH]],
      candidateOverflow: 0,
      iterationLimitReached: 1,
      converged: 0,
      complete: 0
    });
  } finally {
    fixture.destroy();
  }
});

it('writes complete unmatched and empty results without a candidate pipeline', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const noSource: TopologyScene = {
    ...SPLIT,
    source: [],
    sourceEdges: [],
    corridors: [[]]
  };
  const noTarget: TopologyScene = {
    ...SPLIT,
    target: [],
    targetEdges: [],
    corridors: []
  };
  const unmatched = createFixture(device, noSource, {maximumIterations: 0});
  try {
    expect((await unmatched.run()).paths).toMatchObject({
      counts: [0],
      states: [PATH_STATE.unmatched],
      rows: [[NO_MATCH, NO_MATCH]],
      complete: 1,
      converged: 1,
      unresolved: 0,
      iterationCount: 0,
      iterationLimitReached: 0
    });
    const empty = createFixture(device, noTarget, {maximumIterations: 0});
    try {
      expect((await empty.run()).paths).toMatchObject({
        counts: [],
        states: [],
        rows: [],
        complete: 1,
        converged: 1,
        unresolved: 0,
        iterationCount: 0,
        iterationLimitReached: 0
      });
    } finally {
      empty.destroy();
    }
  } finally {
    unmatched.destroy();
  }
});
