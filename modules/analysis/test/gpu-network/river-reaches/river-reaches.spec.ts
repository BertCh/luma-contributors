// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {GPURiverReaches} from '../../../src/gpu-network/river-reaches/index';
import {GPUNetworkReachability} from '../../../src/gpu-network/network-reachability/gpu-network-reachability';
import {GPUTerrainStreamNetwork} from '../../../src/gpu-terrain/hydrology/gpu-terrain-stream-network';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {createTerrainReviewFixture} from '../../gpu-terrain/terrain-processing/terrain-review-fixture';
import {readUint32} from '../../utils/gpu-contributor-test-utils';
import {
  CATCHMENT_CELL_COUNT,
  CATCHMENT_GRID,
  NETWORKX_CATCHMENT,
  computeReferenceCSR,
  createCatchment,
  extractCatchmentReaches,
  getDownstreamDistances,
  type RiverReach
} from './river-reaches-reference';

function createCSROutput(
  fixture: ReturnType<typeof createTerrainReviewFixture>,
  nodeCapacity: number,
  edgeCapacity: number
) {
  // Exercise graph views that start inside an aligned storage binding.
  const {output} = fixture;
  const offsets = output('uint32', nodeCapacity + 1, 3);
  const cellIds = output('uint32', nodeCapacity, 1);
  const neighbors = output('uint32', edgeCapacity, 2);
  const weights = output('float32', edgeCapacity, 5);
  const reachIds = output('uint32', edgeCapacity, 4);
  const count = output('uint32', 1, 1);
  const requiredCount = output('uint32', 1, 2);
  const overflow = output('uint32', 1, 3);
  const candidateOverflow = output('uint32', 1, 2);
  const unresolvedCount = output('uint32', 1, 3);
  const invalidCount = output('uint32', 1, 4);
  const complete = output('uint32', 1, 5);
  const nodeCount = output('uint32', 1, 3);
  const requiredNodeCount = output('uint32', 1, 2);
  const nodeOverflow = output('uint32', 1, 1);
  const publications = [
    offsets,
    count,
    requiredCount,
    overflow,
    candidateOverflow,
    unresolvedCount,
    invalidCount,
    complete,
    nodeCount,
    requiredNodeCount,
    nodeOverflow
  ];
  return {
    ports: {
      topology: {offsets: offsets.view, neighbors: neighbors.view, weights: weights.view},
      nodes: {
        cellIds: cellIds.view,
        status: {
          count: nodeCount.view,
          requiredCount: requiredNodeCount.view,
          overflow: nodeOverflow.view
        }
      },
      reachIds: reachIds.view,
      status: {
        count: count.view,
        requiredCount: requiredCount.view,
        overflow: overflow.view,
        candidateOverflow: candidateOverflow.view,
        unresolvedCount: unresolvedCount.view,
        invalidCount: invalidCount.view,
        complete: complete.view
      }
    },
    poisonPublications() {
      for (const {buffer, view} of publications) {
        buffer.write(new Uint32Array(view.length).fill(0xdeadbeef), view.byteOffset);
      }
    },
    async checkPublicationPrefixes() {
      for (const {buffer, view} of publications) {
        const prefixLength = view.byteOffset / Uint32Array.BYTES_PER_ELEMENT;
        expect(await readUint32(buffer, prefixLength)).toEqual(Array(prefixLength).fill(12345));
      }
    },
    async check(
      expected: ReturnType<typeof computeReferenceCSR>,
      inherited: {candidateOverflow: number; unresolvedCount: number; complete?: number},
      terrainLengthTolerance?: number
    ) {
      const liveEdgeCount = expected.reachIds.length;
      const liveNodeCount = expected.cellIds.length;
      const dropped = Number(liveEdgeCount < expected.requiredCount);
      const droppedNodes = Number(liveNodeCount < expected.requiredNodeCount);
      const candidateLoss = Number(droppedNodes !== 0 || inherited.candidateOverflow !== 0);
      expect(await offsets.read()).toEqual(expected.offsets);
      expect((await cellIds.read()).slice(0, liveNodeCount)).toEqual(expected.cellIds);
      expect((await neighbors.read()).slice(0, liveEdgeCount)).toEqual(expected.neighbors);
      const actualWeights = (await weights.read()).slice(0, liveEdgeCount);
      if (terrainLengthTolerance === undefined) {
        expect(actualWeights).toEqual(expected.weights);
      } else {
        expect(actualWeights).toHaveLength(expected.weights.length);
        for (const [slot, weight] of actualWeights.entries()) {
          expect(Math.abs(weight - expected.weights[slot])).toBeLessThan(terrainLengthTolerance);
        }
      }
      expect((await reachIds.read()).slice(0, liveEdgeCount)).toEqual(expected.reachIds);
      expect(await count.read()).toEqual([liveEdgeCount]);
      expect(await requiredCount.read()).toEqual([expected.requiredCount]);
      expect(await nodeCount.read()).toEqual([liveNodeCount]);
      expect(await requiredNodeCount.read()).toEqual([expected.requiredNodeCount]);
      expect(await overflow.read()).toEqual([dropped]);
      expect(await nodeOverflow.read()).toEqual([droppedNodes]);
      expect(await candidateOverflow.read()).toEqual([candidateLoss]);
      expect(await unresolvedCount.read()).toEqual([inherited.unresolvedCount]);
      expect(await invalidCount.read()).toEqual([expected.invalidCount]);
      expect(await complete.read()).toEqual([
        Number(
          dropped === 0 &&
            candidateLoss === 0 &&
            (inherited.complete ?? 1) === 1 &&
            inherited.unresolvedCount === 0 &&
            expected.invalidCount === 0
        )
      ]);
    }
  };
}

it.each([
  7, 2
])('feeds live terrain reaches and their completeness into reachability with %i edge slots', async edgeCapacity => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createTerrainReviewFixture(device);
  const {graph, input, output} = fixture;
  const {directions, streams} = createCatchment();
  const cellCount = CATCHMENT_CELL_COUNT;
  const reachCapacity = 3;
  const companionCapacity = 5;
  const nodeCapacity = 6;
  const streamMask = input('uint32', streams);
  const positionStorage = output('float32', 40);
  const targetCells = output('uint32', companionCapacity, 1);
  const lengths = output('float32', companionCapacity, 2);
  const poisonedTargets = new Uint32Array([0xffffffff, 0xfffffffe]);
  targetCells.buffer.write(poisonedTargets, targetCells.view.byteOffset + 4 * reachCapacity);
  lengths.buffer.write(new Float32Array([NaN, -999]), lengths.view.byteOffset + 4 * reachCapacity);
  const reaches = {
    sourceCells: output('uint32', reachCapacity, 3).view,
    targetCells: targetCells.view,
    vertexOffsets: output('uint32', reachCapacity + 1).view,
    positions: graph.createDataView(positionStorage.view.buffer, {format: 'float32x2', length: 20}),
    lengths: lengths.view,
    reachCount: output('uint32', 1).view,
    vertexCount: output('uint32', 1).view,
    status: {overflow: output('uint32', 1).view},
    unresolvedCount: output('uint32', 1).view
  };
  const network = createCSROutput(fixture, nodeCapacity, edgeCapacity);
  const slope = output('float32', edgeCapacity, 2);
  const streamOrder = output('uint32', edgeCapacity, 3);
  const contributingArea = output('float32', edgeCapacity, 4);
  const orderByCell = new Uint32Array(cellCount);
  orderByCell[9] = 1;
  orderByCell[18] = 1;
  orderByCell[24] = 2;
  const areaByCell = new Float32Array(cellCount);
  areaByCell[24] = 36;
  areaByCell[39] = 72;
  const slopeByReach = input('float32', [0.125, 0.25, 0.375]);
  const costs = output('float32', nodeCapacity);
  const inputIncomplete = output('uint32', 1);
  const converged = output('uint32', 1);
  graph.add(
    new GPUTerrainStreamNetwork({
      grid: CATCHMENT_GRID,
      flowDirections: input('uint32', directions).view,
      streams: streamMask.view,
      output: reaches
    })
  );
  graph.add(
    new GPURiverReaches({
      cellCount,
      reaches,
      attributes: {
        streamOrder: {values: input('uint32', orderByCell, 3).view, indexBy: 'source-cell'},
        slope: {values: slopeByReach.view, indexBy: 'reach'},
        contributingArea: {values: input('float32', areaByCell, 1).view, indexBy: 'target-cell'}
      },
      output: {
        ...network.ports,
        attributes: {
          streamOrder: streamOrder.view,
          slope: slope.view,
          contributingArea: contributingArea.view
        }
      }
    })
  );
  graph.add(
    new GPUNetworkReachability({
      topology: {...network.ports.topology, status: {complete: network.ports.status.complete}},
      startNodes: input('uint32', [0]).view,
      maximumIterations: 8,
      output: {
        costs: costs.view,
        status: {inputIncomplete: inputIncomplete.view, converged: converged.view}
      }
    })
  );

  const checkCatchment = async (
    profiles: readonly RiverReach[],
    distances: ReadonlyMap<number, number>,
    expectedOrder: number[],
    expectedSlope: number[],
    expectedArea: number[]
  ) => {
    const expected = computeReferenceCSR(profiles, {
      cellCount,
      reachCount: profiles.length,
      nodeCapacity,
      edgeCapacity
    });
    // Allow float32 error from the terrain shader's distance calculation and tree sum.
    const terrainLengthTolerance = 1e-5;
    await network.check(
      expected,
      {candidateOverflow: 0, unresolvedCount: 0},
      terrainLengthTolerance
    );
    const liveEdgeCount = expected.reachIds.length;
    expect(await inputIncomplete.read()).toEqual([Number(liveEdgeCount < expected.requiredCount)]);
    expect(await converged.read()).toEqual([1]);
    const expectedCosts = Array.from(
      {length: nodeCapacity},
      (_, node) => distances.get(expected.cellIds[node]) ?? Infinity
    );
    const actualCosts = await costs.read();
    for (const [node, cost] of expectedCosts.entries()) {
      if (cost === Infinity) expect(actualCosts[node]).toBe(Infinity);
      else expect(Math.abs(actualCosts[node] - cost)).toBeLessThan(terrainLengthTolerance);
    }
    expect((await streamOrder.read()).slice(0, liveEdgeCount)).toEqual(
      expected.reachIds.map(reach => expectedOrder[reach])
    );
    expect((await slope.read()).slice(0, liveEdgeCount)).toEqual(
      expected.reachIds.map(reach => expectedSlope[reach])
    );
    expect((await contributingArea.read()).slice(0, liveEdgeCount)).toEqual(
      expected.reachIds.map(reach => expectedArea[reach])
    );
    expect((await targetCells.read()).slice(reachCapacity)).toEqual(Array.from(poisonedTargets));
    expect((await lengths.read()).slice(reachCapacity)).toEqual([NaN, -999]);
  };

  const branchedDistances = new Map<number, number>(NETWORKX_CATCHMENT.distances[0][1]);
  // Two slots keep the tributaries and clip the 24 → 39 reach to the outlet.
  if (edgeCapacity === 2) branchedDistances.delete(39);
  const checkBranchedCatchment = () =>
    checkCatchment(
      NETWORKX_CATCHMENT.weightedReaches,
      branchedDistances,
      [1, 1, 2],
      [0.125, 0.25, 0.375],
      [36, 36, 72]
    );

  let compiled: ReturnType<typeof graph.compile> | undefined;
  try {
    compiled = fixture.run();
    await checkBranchedCatchment();

    streams[18] = 0;
    streamMask.buffer.write(streams);
    slopeByReach.buffer.write(new Float32Array([0.5, 0.25, 0.375]));
    fixture.submit(compiled);
    const profiles = extractCatchmentReaches(directions, streams);
    await checkCatchment(profiles, getDownstreamDistances(profiles, 9), [1], [0.5], [72]);

    if (edgeCapacity === 2) {
      streams[18] = 1;
      streamMask.buffer.write(streams);
      slopeByReach.buffer.write(new Float32Array([0.125, 0.25, 0.375]));
      fixture.submit(compiled);
      await checkBranchedCatchment();
    }
  } finally {
    compiled?.destroy();
    fixture.destroy();
  }
});

it('keeps stable reach IDs through radix sorting, capacity loss and changing live counts', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createTerrainReviewFixture(device);
  const {graph, input} = fixture;
  const farCell = 0x40000000;
  const cellCount = farCell + 16;
  const reachCapacity = 270;
  const nodeCapacity = 3;
  const edgeCapacity = 3;
  const rows: RiverReach[] = [
    [30, 40, 2],
    [10, 30, 9],
    [10, 20, 4],
    [10, 30, 5],
    [20, 10, -1],
    [1, 0xffffffff, 1],
    [farCell, 10, 3],
    [10, 20, NaN],
    [20, 10, 6],
    ...Array.from({length: reachCapacity - 9}, (): RiverReach => [0, 1, 42])
  ];
  const live = input('uint32', [9]);
  const upstreamOverflow = input('uint32', [1]);
  const upstreamUnresolved = input('uint32', [7]);
  const network = createCSROutput(fixture, nodeCapacity, edgeCapacity);
  const slope = fixture.output('float32', edgeCapacity);
  const reachSlopes = Float32Array.from({length: reachCapacity}, (_, reach) => reach / 1024);
  graph.add(
    new GPURiverReaches({
      cellCount,
      reaches: {
        sourceCells: input(
          'uint32',
          rows.map(row => row[0]),
          2
        ).view,
        targetCells: input(
          'uint32',
          rows.map(row => row[1]),
          5
        ).view,
        lengths: input(
          'float32',
          rows.map(row => row[2]),
          4
        ).view,
        reachCount: live.view,
        unresolvedCount: upstreamUnresolved.view,
        status: {overflow: upstreamOverflow.view}
      },
      attributes: {slope: {indexBy: 'reach', values: input('float32', reachSlopes).view}},
      output: {...network.ports, attributes: {slope: slope.view}}
    })
  );

  const reference = (reachCount: number) =>
    computeReferenceCSR(rows, {
      cellCount,
      reachCount,
      nodeCapacity,
      edgeCapacity
    });
  let compiled: ReturnType<typeof graph.compile> | undefined;
  try {
    compiled = fixture.run();
    const expected = reference(9);
    await network.check(expected, {candidateOverflow: 1, unresolvedCount: 7});
    expect(await slope.read()).toEqual(expected.reachIds.map(reach => reachSlopes[reach]));

    live.buffer.write(new Uint32Array([0]));
    upstreamOverflow.buffer.write(new Uint32Array([0]));
    upstreamUnresolved.buffer.write(new Uint32Array([0]));
    fixture.submit(compiled);
    await network.check(reference(0), {candidateOverflow: 0, unresolvedCount: 0});

    // The impossible declared count must not index outside the input views.
    live.buffer.write(new Uint32Array([reachCapacity + 1]));
    fixture.submit(compiled);
    await network.check(reference(reachCapacity), {candidateOverflow: 1, unresolvedCount: 0});
  } finally {
    compiled?.destroy();
    fixture.destroy();
  }
});

it.each([
  [0, 4, 4],
  [1, 0, 2],
  [1, 1, 8],
  [1, 2, 0],
  [1, 2, 1]
])('publishes independent completeness evidence for input/node/edge capacities %s/%s/%s', async (reachCapacity, nodeCapacity, edgeCapacity) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createTerrainReviewFixture(device);
  const {graph, input} = fixture;
  const cells = reachCapacity ? [0] : [];
  const targets = reachCapacity ? [1] : [];
  const lengths = reachCapacity ? [2] : [];
  const reachLengths = input('float32', lengths, 1);
  const upstreamOverflow = input('uint32', [0]);
  const upstreamUnresolved = input('uint32', [0]);
  const upstreamComplete = input('uint32', [1], 2);
  const network = createCSROutput(fixture, nodeCapacity, edgeCapacity);
  graph.add(
    new GPURiverReaches({
      cellCount: 2,
      reaches: {
        sourceCells: input('uint32', cells, 1).view,
        targetCells: input('uint32', targets, 1).view,
        lengths: reachLengths.view,
        reachCount: input('uint32', [reachCapacity]).view,
        unresolvedCount: upstreamUnresolved.view,
        status: {overflow: upstreamOverflow.view, complete: upstreamComplete.view}
      },
      output: network.ports
    })
  );
  let compiled: ReturnType<typeof graph.compile> | undefined;
  try {
    network.poisonPublications();
    compiled = fixture.run();
    const reference = (rows: RiverReach[]) =>
      computeReferenceCSR(rows, {
        cellCount: 2,
        reachCount: reachCapacity,
        nodeCapacity,
        edgeCapacity
      });
    const expected = reference(reachCapacity ? [[0, 1, 2]] : []);
    await network.check(expected, {candidateOverflow: 0, unresolvedCount: 0});
    await network.checkPublicationPrefixes();
    if (reachCapacity === 0) {
      upstreamUnresolved.buffer.write(new Uint32Array([1]));
      network.poisonPublications();
      fixture.submit(compiled);
      await network.check(expected, {candidateOverflow: 0, unresolvedCount: 1});
      await network.checkPublicationPrefixes();

      upstreamUnresolved.buffer.write(new Uint32Array([0]));
      upstreamOverflow.buffer.write(new Uint32Array([1]));
      network.poisonPublications();
      fixture.submit(compiled);
      await network.check(expected, {candidateOverflow: 1, unresolvedCount: 0});
      await network.checkPublicationPrefixes();
    } else if (edgeCapacity === 1) {
      upstreamComplete.buffer.write(new Uint32Array([0]), upstreamComplete.view.byteOffset);
      fixture.submit(compiled);
      await network.check(expected, {candidateOverflow: 0, unresolvedCount: 0, complete: 0});
      upstreamComplete.buffer.write(new Uint32Array([1]), upstreamComplete.view.byteOffset);
      fixture.submit(compiled);
      await network.check(expected, {candidateOverflow: 0, unresolvedCount: 0, complete: 1});

      reachLengths.buffer.write(new Uint32Array([0x80000001]), reachLengths.view.byteOffset);
      fixture.submit(compiled);
      await network.check(reference([[0, 1, -(2 ** -149)]]), {
        candidateOverflow: 0,
        unresolvedCount: 0
      });

      reachLengths.buffer.write(new Uint32Array([0x80000000]), reachLengths.view.byteOffset);
      fixture.submit(compiled);
      // Zero signs are equivalent as routing costs, and the reach must survive.
      await network.check(
        reference([[0, 1, -0]]),
        {candidateOverflow: 0, unresolvedCount: 0},
        1e-8
      );
    }
  } finally {
    compiled?.destroy();
    fixture.destroy();
  }
});
