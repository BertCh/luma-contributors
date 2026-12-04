// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {getGPUVectorFormatInfo} from '@luma.gl/graph/gpu-data';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {GPUStreetStatistics} from '../../../src/gpu-network/network-capabilities/gpu-street-statistics';
import {GPUStreetSimplification} from '../../../src/gpu-network/network-capabilities/street-simplification/gpu-street-simplification';
import {GPUStreetTurnAngles} from '../../../src/gpu-network/network-capabilities/street-simplification/gpu-street-turn-angles';
import {createOutputBuffer, readUint32, submitGraph} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  getFloat32StreetScene,
  getStreetPathCosts,
  STREET_SCENE,
  summarizeStreetTurns,
  TURN_OFFSETS,
  TURN_PAIRS,
  walkStreetChains,
  type StreetEdge,
  type StreetScene
} from './street-simplification-oracle';

type TurnFrame = {
  scene: StreetScene;
  pairs: readonly (readonly [number, number])[];
  offsets: readonly number[];
  expected?: {
    chainOffsets?: readonly number[];
    sourceRows?: readonly number[];
    signedAngles?: readonly number[];
    invalidEdges?: number;
    competingRoutes?: {
      endpoints: readonly [number, number];
      orderedCosts: readonly number[];
      shortcutCosts: readonly number[];
      orderedWinner: readonly number[];
      shortcutWinner: readonly number[];
    };
  };
};

type ColumnFormat = 'uint32' | 'uint32x2' | 'float32' | 'float32x2' | 'float32x4';

function createGraphFixture(device: Device) {
  const graph = new GPUCommandGraph(device, {id: 'street-simplification-fixture'});
  const buffers: Buffer[] = [];
  const guardWord = 0xa3a4a5a6;
  function column<Format extends ColumnFormat>(name: string, format: Format, length: number) {
    const componentCount = (length * getGPUVectorFormatInfo(format).byteLength) / 4;
    const buffer = createOutputBuffer(device, componentCount + 2);
    buffer.write(new Uint32Array(componentCount + 2).fill(guardWord));
    buffers.push(buffer);
    const backing = importGraphBuffer(graph, name, buffer, format, 0);
    // One leading word exercises scalar component offsets even for packed vector rows.
    const view = graph.createDataView(backing.buffer, {format, length, byteOffset: 4});
    const readWords = async () => {
      const words = await readUint32(buffer, componentCount + 2);
      expect(words[0], `${name} leading guard`).toBe(guardWord);
      expect(words[words.length - 1], `${name} trailing guard`).toBe(guardWord);
      return words.slice(1, -1);
    };
    return {
      view,
      write(values: readonly number[]) {
        expect(values).toHaveLength(componentCount);
        if (values.length > 0) {
          buffer.write(
            format.startsWith('uint32') ? Uint32Array.from(values) : Float32Array.from(values),
            4
          );
        }
      },
      readWords,
      async read() {
        const words = await readWords();
        return format.startsWith('uint32')
          ? words
          : Array.from(new Float32Array(Uint32Array.from(words).buffer));
      }
    };
  }
  return {graph, column, destroy: () => buffers.forEach(buffer => buffer.destroy())};
}

function expectStreetNumbers(actual: readonly number[], expected: readonly number[]) {
  expect(actual).toHaveLength(expected.length);
  for (const [row, value] of expected.entries()) {
    if (Number.isNaN(value)) {
      expect(actual[row], `row ${row}`).toBeNaN();
    } else if (value === Infinity) {
      expect(actual[row], `row ${row}`).toBe(Infinity);
    } else {
      expect(Number.isFinite(actual[row]), `row ${row}`).toBe(true);
      expect(Math.abs(actual[row] - value), `row ${row}`).toBeLessThanOrEqual(
        3e-6 * Math.max(1, Math.abs(value))
      );
    }
  }
}

function addExistingStreetStatistics(fixture: ReturnType<typeof createGraphFixture>) {
  const {graph, column} = fixture;
  const offsets = column('existing-offsets', 'uint32', 3);
  const lengths = column('existing-lengths', 'float32', 3);
  const distances = column('existing-distances', 'float32', 3);
  offsets.write([0, 2, 3]);
  lengths.write([2, 6, 3]);
  distances.write([1, 3, 3]);
  const segmentCount = column('existing-segment-count', 'uint32', 2);
  const validCount = column('existing-valid-count', 'uint32', 2);
  const sum = column('existing-sum', 'float32', 2);
  const mean = column('existing-mean', 'float32', 2);
  const circuity = column('existing-circuity', 'float32', 2);
  const validity = column('existing-validity', 'uint32', 2);
  const complete = column('existing-complete', 'uint32', 1);
  graph.add(
    new GPUStreetStatistics({
      streetOffsets: offsets.view,
      segmentLengths: lengths.view,
      segmentEndpointDistances: distances.view,
      output: {
        segmentCount: segmentCount.view,
        validCount: validCount.view,
        sum: sum.view,
        mean: mean.view,
        circuity: circuity.view,
        validity: validity.view,
        status: {complete: complete.view}
      }
    })
  );
  return async () => {
    expect(await segmentCount.read()).toEqual([2, 1]);
    expect(await validCount.read()).toEqual([2, 1]);
    expect(await sum.readWords()).toEqual([0x41000000, 0x40400000]); // 8, 3
    expect(await mean.readWords()).toEqual([0x40800000, 0x40400000]); // 4, 3
    expect(await circuity.readWords()).toEqual([0x40000000, 0x3f800000]); // 2, 1
    expect(await validity.read()).toEqual([1, 1]);
    expect(await complete.read()).toEqual([1]);
  };
}

async function checkStreetFrames(
  device: Device,
  frames: readonly TurnFrame[],
  capacity: number,
  withExistingStatistics = false
) {
  const fixture = createGraphFixture(device);
  const {graph, column, destroy} = fixture;
  try {
    const initial = frames[0];
    const edgeCount = initial.scene.edges.length;
    const nodeCount = initial.scene.positions.length;
    const turnCount = initial.pairs.length;
    const groupCount = initial.offsets.length - 1;
    const nodePositions = column('node-positions', 'float32x2', nodeCount);
    const edgeNodes = column('edge-nodes', 'uint32x2', edgeCount);
    const edgeIds = column('edge-ids', 'uint32', edgeCount);
    const weights = column('edge-costs', 'float32x2', edgeCount);
    const preservedNodes = initial.scene.preservedNodes
      ? column('preserved-nodes', 'uint32', nodeCount)
      : undefined;
    const turnOffsets = column('turn-offsets', 'uint32', groupCount + 1);
    const turnPairs = column('turn-pairs', 'uint32x2', turnCount);
    const ids = column('chain-ids', 'uint32', capacity);
    const chainNodes = column('chain-nodes', 'uint32x2', capacity);
    const chainCosts = column('chain-costs', 'float32x2', capacity);
    const endpointBearings = column('endpoint-bearings', 'float32x4', capacity);
    const chainOffsets = column('chain-offsets', 'uint32', capacity + 1);
    const sourceEdgeIds = column('chain-source-edge-ids', 'uint32', edgeCount);
    const sourceEdgeRows = column('chain-source-edge-rows', 'uint32', edgeCount);
    const sourceEdgeDirections = column('chain-source-edge-directions', 'uint32', edgeCount);
    const count = column('chain-count', 'uint32', 1);
    const requiredCount = column('chain-required-count', 'uint32', 1);
    const chainOverflow = column('chain-overflow', 'uint32', 1);
    const invalidEdges = column('invalid-edges', 'uint32', 1);
    const chainsComplete = column('chains-complete', 'uint32', 1);
    const chainOutput = {
      ids: ids.view,
      chainNodes: chainNodes.view,
      chainCosts: chainCosts.view,
      endpointBearings: endpointBearings.view,
      chainOffsets: chainOffsets.view,
      sourceEdgeIds: sourceEdgeIds.view,
      sourceEdgeRows: sourceEdgeRows.view,
      sourceEdgeDirections: sourceEdgeDirections.view,
      status: {
        count: count.view,
        requiredCount: requiredCount.view,
        overflow: chainOverflow.view,
        invalidCount: invalidEdges.view,
        complete: chainsComplete.view
      }
    };
    const signedAngles = column('signed-angles', 'float32', turnCount);
    const validCount = column('valid-angle-count', 'uint32', groupCount);
    const sum = column('angle-sum', 'float32', groupCount);
    const mean = column('angle-mean', 'float32', groupCount);
    const validity = column('angle-validity', 'uint32', groupCount);
    const anglesComplete = column('angles-complete', 'uint32', 1);
    const invalidTurns = column('invalid-turns', 'uint32', 1);
    const inputIncomplete = column('input-incomplete', 'uint32', 1);
    const simplification = new GPUStreetSimplification({
      nodePositions: nodePositions.view,
      edgeNodes: edgeNodes.view,
      edgeIds: edgeIds.view,
      weights: weights.view,
      preservedNodes: preservedNodes?.view,
      output: chainOutput
    });
    graph.add(simplification);
    graph.add(
      new GPUStreetTurnAngles({
        streets: chainOutput,
        turnOffsets: turnOffsets.view,
        turnPairs: turnPairs.view,
        output: {
          signedAngles: signedAngles.view,
          validCount: validCount.view,
          sum: sum.view,
          mean: mean.view,
          validity: validity.view,
          status: {
            complete: anglesComplete.view,
            invalidCount: invalidTurns.view,
            inputIncomplete: inputIncomplete.view
          }
        }
      })
    );
    const checkExisting = withExistingStatistics ? addExistingStreetStatistics(fixture) : undefined;

    const compiled = graph.compile();
    try {
      for (const frame of frames) {
        const {pairs, offsets} = frame;
        const scene = getFloat32StreetScene(frame.scene);
        nodePositions.write(scene.positions.flat());
        edgeNodes.write(scene.edges.flatMap(([start, end]) => [start, end]));
        edgeIds.write(scene.edges.map(([, , edgeId]) => edgeId));
        weights.write(scene.edges.flatMap(([, , , forward, reverse]) => [forward, reverse]));
        preservedNodes?.write(
          scene.positions.map((_, row) => Number(scene.preservedNodes?.includes(row)))
        );
        turnOffsets.write(offsets);
        turnPairs.write(pairs.flat());
        submitGraph(device, compiled, undefined);

        const expected = walkStreetChains(scene, capacity);
        const expectedTurns = summarizeStreetTurns(expected, pairs, offsets);
        const chainCount = expected.status.count;
        expect(await count.read()).toEqual([chainCount]);
        expect(await requiredCount.read()).toEqual([expected.status.requiredCount]);
        expect(await chainOverflow.read()).toEqual([expected.status.overflow]);
        const actualInvalidEdges = await invalidEdges.read();
        expect(actualInvalidEdges).toEqual([expected.status.invalidCount]);
        if (frame.expected?.invalidEdges !== undefined) {
          expect(actualInvalidEdges).toEqual([frame.expected.invalidEdges]);
        }
        expect(await chainsComplete.read()).toEqual([expected.status.complete]);
        expect((await ids.read()).slice(0, chainCount)).toEqual(
          expected.chains.map(chain => chain.id)
        );
        const actualNodes = (await chainNodes.read()).slice(0, chainCount * 2);
        const actualCosts = (await chainCosts.read()).slice(0, chainCount * 2);
        expect(actualNodes).toEqual(expected.chains.flatMap(chain => chain.nodes));
        expectStreetNumbers(
          actualCosts,
          expected.chains.flatMap(chain => chain.costs)
        );
        expectStreetNumbers(
          (await endpointBearings.read()).slice(0, chainCount * 4),
          expected.chains.flatMap(chain => chain.bearings.flat())
        );
        const actualOffsets = (await chainOffsets.read()).slice(0, chainCount + 1);
        expect(actualOffsets).toEqual(expected.offsets);
        if (frame.expected?.chainOffsets)
          expect(actualOffsets).toEqual(frame.expected.chainOffsets);
        const sourceCount = expected.offsets[chainCount];
        const expectedSources = expected.chains.flatMap(chain => chain.sources);
        const actualSourceIds = (await sourceEdgeIds.read()).slice(0, sourceCount);
        expect(actualSourceIds).toEqual(expectedSources.map(([edgeId]) => edgeId));
        const actualSourceRows = (await sourceEdgeRows.read()).slice(0, sourceCount);
        expect(actualSourceRows).toEqual(
          expectedSources.map(([, orientedRow]) => Math.floor(orientedRow / 2))
        );
        if (frame.expected?.sourceRows) expect(actualSourceRows).toEqual(frame.expected.sourceRows);
        const actualSourceDirections = (await sourceEdgeDirections.read()).slice(0, sourceCount);
        expect(actualSourceDirections).toEqual(
          expectedSources.map(([, orientedRow]) => orientedRow % 2)
        );
        const competingRoutes = frame.expected?.competingRoutes;
        if (competingRoutes) {
          expect(simplification.routingSource.weights).toBe(weights.view);
          const originalCosts = await weights.read();
          const candidates = actualOffsets.slice(1).map((end, row) => {
            expect(actualNodes.slice(2 * row, 2 * row + 2)).toEqual(competingRoutes.endpoints);
            const start = actualOffsets[row];
            // Compare the scalar shortcut with the same route using one rounding per source edge.
            const orderedCost = actualSourceRows
              .slice(start, end)
              .reduce(
                (distance, sourceRow, position) =>
                  Math.fround(
                    distance +
                      originalCosts[2 * sourceRow + actualSourceDirections[start + position]]
                  ),
                0
              );
            return {
              orderedCost,
              shortcutCost: actualCosts[2 * row],
              sourceIds: actualSourceIds.slice(start, end)
            };
          });
          const orderedCosts = candidates.map(candidate => candidate.orderedCost);
          const shortcutCosts = candidates.map(candidate => candidate.shortcutCost);
          expect(orderedCosts).toEqual(competingRoutes.orderedCosts);
          expect(shortcutCosts).toEqual(competingRoutes.shortcutCosts);
          expect(candidates[orderedCosts.indexOf(Math.min(...orderedCosts))].sourceIds).toEqual(
            competingRoutes.orderedWinner
          );
          expect(candidates[shortcutCosts.indexOf(Math.min(...shortcutCosts))].sourceIds).toEqual(
            competingRoutes.shortcutWinner
          );
        }
        if (expected.status.complete && nodeCount <= 25) {
          const contracted: StreetEdge[] = expected.chains.map((chain, row) => [
            actualNodes[row * 2],
            actualNodes[row * 2 + 1],
            chain.id,
            actualCosts[row * 2],
            actualCosts[row * 2 + 1]
          ]);
          const inputDistances = getStreetPathCosts(nodeCount, scene.edges);
          const outputDistances = getStreetPathCosts(nodeCount, contracted);
          for (const start of expected.anchors) {
            expectStreetNumbers(
              expected.anchors.map(end => outputDistances[start][end]),
              expected.anchors.map(end => inputDistances[start][end])
            );
          }
        }

        const actualAngles = await signedAngles.read();
        expectStreetNumbers(actualAngles, expectedTurns.signedAngles);
        if (frame.expected?.signedAngles) {
          expectStreetNumbers(actualAngles, frame.expected.signedAngles);
        }
        expectStreetNumbers(
          await sum.read(),
          expectedTurns.groups.map(group => group.sum)
        );
        expectStreetNumbers(
          await mean.read(),
          expectedTurns.groups.map(group => group.mean)
        );
        expect(await validCount.read()).toEqual(
          expectedTurns.groups.map(group => group.validCount)
        );
        expect(await validity.read()).toEqual(expectedTurns.groups.map(group => group.validity));
        expect(await anglesComplete.read()).toEqual([expectedTurns.status.complete]);
        expect(await invalidTurns.read()).toEqual([expectedTurns.status.invalidCount]);
        expect(await inputIncomplete.read()).toEqual([expectedTurns.status.inputIncomplete]);
        await checkExisting?.();
      }
    } finally {
      compiled.destroy();
    }
  } finally {
    destroy();
  }
}

it('contracts directed chains and cycles with endpoint turns beside the existing street statistics', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const initial = {scene: STREET_SCENE, pairs: TURN_PAIRS, offsets: TURN_OFFSETS};
  const changed: StreetScene = {
    positions: STREET_SCENE.positions.map((position, row) =>
      row === 1 ? ([1, -1] as const) : position
    ),
    edges: STREET_SCENE.edges.map((edge, row): StreetEdge => {
      if (row === 5) return [3, 99, 95, 7, 17];
      if (row === 14) return [18, 17, 104, NaN, Infinity];
      return edge;
    }),
    preservedNodes: []
  };
  await checkStreetFrames(
    device,
    [
      initial,
      {...initial, scene: changed},
      {...initial, offsets: [0, 4, 3, 8, 11]},
      {
        ...initial,
        scene: {
          ...STREET_SCENE,
          positions: STREET_SCENE.positions.map(([east, north]) => [
            east + 5_000_000,
            north - 5_000_000
          ])
        },
        pairs: TURN_PAIRS.map((pair, row) => (row < 5 ? pair : ([0, 2] as const)))
      }
    ],
    STREET_SCENE.edges.length,
    true
  );
});

it('publishes a whole-chain prefix, zero-capacity status and empty results', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const partial = {scene: STREET_SCENE, pairs: [[0, 2]], offsets: [0, 1]} as const;
  await checkStreetFrames(device, [partial], 2);
  await checkStreetFrames(device, [partial], 0);
  await checkStreetFrames(
    device,
    [{scene: {edges: [], positions: []}, pairs: [], offsets: [0, 0]}],
    0
  );
});

it('retains the original costs and winning provenance when scalar shortcuts change the f32 route', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const chainEdgeCount = 16;
  const directCost = 1.6000001430511475;
  const directId = 200;
  const chainIds = Array.from({length: chainEdgeCount}, (_, row) => 100 + row);
  const chainEdges = chainIds.map(
    (id, row): StreetEdge =>
      row % 2 === 0 ? [row, row + 1, id, 0.1, Infinity] : [row + 1, row, id, Infinity, 0.1]
  );
  await checkStreetFrames(
    device,
    [
      {
        scene: {
          positions: Array.from({length: chainEdgeCount + 1}, (_, row) => [row, 0] as const),
          edges: [...chainEdges, [0, chainEdgeCount, directId, directCost, Infinity]],
          preservedNodes: [0, chainEdgeCount]
        },
        pairs: [],
        offsets: [0, 0],
        expected: {
          chainOffsets: [0, chainEdgeCount, chainEdgeCount + 1],
          competingRoutes: {
            endpoints: [0, chainEdgeCount],
            orderedCosts: [1.600000262260437, directCost],
            shortcutCosts: [1.600000023841858, directCost],
            orderedWinner: [directId],
            shortcutWinner: chainIds
          }
        }
      }
    ],
    2
  );
});

it('carries the provenance prefix into a second scan block on a fixed 257-edge street', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene: StreetScene = {
    positions: Array.from({length: 258}, (_, row) => [row, 0] as const),
    edges: Array.from({length: 257}, (_, row) => [row, row + 1, 500 - row, 1, 2] as const),
    preservedNodes: [128]
  };
  await checkStreetFrames(
    device,
    [
      {
        scene,
        pairs: [],
        offsets: [0, 0],
        expected: {
          chainOffsets: [0, 128, 257],
          sourceRows: Array.from({length: 257}, (_, row) => row)
        }
      }
    ],
    2
  );
});

it('preserves the signed branch of near-reversals from the uploaded terminal displacements', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const edges: StreetEdge[] = [
    [0, 1, 1, 1, 1],
    [1, 2, 2, 1, 1]
  ];
  const nearReversal = (positions: StreetScene['positions'], angle: number): TurnFrame => ({
    scene: {positions, edges, preservedNodes: [1]},
    pairs: [[0, 2]],
    offsets: [0, 1],
    expected: {signedAngles: [angle]}
  });
  await checkStreetFrames(
    device,
    [
      nearReversal(
        [
          [-8192, -8191],
          [0, 0],
          [-8193, -8192]
        ],
        -Math.PI
      ),
      nearReversal(
        [
          [-1, 0],
          [0, 0],
          [-1, -(2 ** -40)]
        ],
        -Math.PI
      ),
      nearReversal(
        [
          [-1, 0],
          [0, 0],
          [-1, 2 ** -40]
        ],
        Math.PI
      ),
      nearReversal(
        [
          [-1, 0],
          [0, 0],
          [-1, 0]
        ],
        Math.PI
      ),
      nearReversal(
        [
          [1, 0],
          [1 + 2 ** -25, 0],
          [2, 0]
        ],
        NaN
      )
    ],
    2
  );
});

it('reports a link below the coordinate floor before producing a flush-dependent bearing', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const minimumNormal = 2 ** -126;
  const frame: TurnFrame = {
    scene: {
      positions: [
        [2 * minimumNormal, minimumNormal],
        [3 * minimumNormal, 1.5 * minimumNormal]
      ],
      edges: [[0, 1, 1, 1, 1]]
    },
    pairs: [[0, 1]],
    offsets: [0, 1],
    expected: {invalidEdges: 1, chainOffsets: [0], signedAngles: [NaN]}
  };
  await checkStreetFrames(
    device,
    [
      frame,
      {
        ...frame,
        scene: {
          ...frame.scene,
          positions: [
            [0, 0],
            [1, 2 ** -149]
          ]
        }
      }
    ],
    1
  );
});

it('keeps a turn usable when only the upstream completeness certificate changes on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {graph, column, destroy} = createGraphFixture(device);
  try {
    const input = <Format extends ColumnFormat>(
      name: string,
      format: Format,
      rows: number,
      values: readonly number[]
    ) => {
      const result = column(name, format, rows);
      result.write(values);
      return result;
    };
    const upstreamComplete = input('upstream-complete', 'uint32', 1, [1]);
    const signedAngles = column('signed-angles', 'float32', 1);
    const sum = column('sum', 'float32', 1);
    const mean = column('mean', 'float32', 1);
    const validity = column('validity', 'uint32', 1);
    const validCount = column('valid-count', 'uint32', 1);
    const complete = column('complete', 'uint32', 1);
    const inputIncomplete = column('input-incomplete', 'uint32', 1);
    const invalidCount = column('invalid-count', 'uint32', 1);
    graph.add(
      new GPUStreetTurnAngles({
        streets: {
          chainNodes: input('chain-nodes', 'uint32x2', 1, [0, 0]).view,
          chainCosts: input('chain-costs', 'float32x2', 1, [1, 1]).view,
          endpointBearings: input('endpoint-bearings', 'float32x4', 1, [1, 0, 0, -1]).view,
          status: {
            count: input('chain-count', 'uint32', 1, [1]).view,
            requiredCount: input('required-count', 'uint32', 1, [1]).view,
            overflow: input('chain-overflow', 'uint32', 1, [0]).view,
            invalidCount: input('invalid-edges', 'uint32', 1, [0]).view,
            complete: upstreamComplete.view
          }
        },
        turnPairs: input('turn-pairs', 'uint32x2', 1, [0, 0]).view,
        turnOffsets: input('turn-offsets', 'uint32', 2, [0, 1]).view,
        output: {
          signedAngles: signedAngles.view,
          sum: sum.view,
          mean: mean.view,
          validity: validity.view,
          validCount: validCount.view,
          status: {
            complete: complete.view,
            inputIncomplete: inputIncomplete.view,
            invalidCount: invalidCount.view
          }
        }
      })
    );
    const compiled = graph.compile();
    try {
      for (const certificate of [1, 0]) {
        upstreamComplete.write([certificate]);
        submitGraph(device, compiled, undefined);
        expectStreetNumbers(await signedAngles.read(), [-Math.PI / 2]);
        expectStreetNumbers(await mean.read(), [Math.PI / 2]);
        expect(await validity.read()).toEqual([1]);
        expect(await validCount.read()).toEqual([1]);
        expect(await invalidCount.read()).toEqual([0]);
        expect(await complete.read()).toEqual([certificate]);
        expect(await inputIncomplete.read()).toEqual([1 - certificate]);
      }
    } finally {
      compiled.destroy();
    }
  } finally {
    destroy();
  }
});
