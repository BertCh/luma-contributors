// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import type {GPULinkClosureCriticalityOutput} from '../../../src/gpu-network/link-criticality/index';
import {readFloat32, readUint32, submitGraph} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import fixture from './link-closure-fixture.json';
import {compareLinkClosureCosts, computeLinkClosureCosts} from './link-closure-reference';
import {
  ADDITIONAL_LINK_CLOSURE_CASES,
  createLinkClosureFixture,
  ROUNDING_NETWORK,
  withLinkClosureContributor
} from './link-closure-test-utils';

async function expectMetrics(
  output: GPULinkClosureCriticalityOutput,
  expected: ReturnType<typeof compareLinkClosureCosts>
) {
  // The fixture's expected aggregates are exactly representable in float32.
  expect(await readFloat32(output.reachableDemandDelta)).toEqual([
    expected.reachableDemandDelta,
    -99
  ]);
  expect(await readFloat32(output.finiteCostDelta)).toEqual([expected.finiteCostDelta, -99]);
  expect(await readUint32(output.newlyDisconnectedPairs)).toEqual([
    expected.newlyDisconnectedPairs,
    99
  ]);
  expect(await readUint32(output.status.complete)).toEqual([1]);
  expect(await readUint32(output.status.inputIncomplete)).toEqual([0]);
  expect(await readUint32(output.status.converged)).toEqual([1]);
  expect(await readUint32(output.status.iterationLimitReached)).toEqual([0]);
  expect(await readUint32(output.status.invalidCount)).toEqual([0]);
}

async function expectSuppressed(output: GPULinkClosureCriticalityOutput) {
  expect(await readFloat32(output.reachableDemandDelta)).toEqual([NaN, -99]);
  expect(await readFloat32(output.finiteCostDelta)).toEqual([NaN, -99]);
  expect(await readUint32(output.newlyDisconnectedPairs)).toEqual([0, 99]);
  expect(await readUint32(output.status.complete)).toEqual([0]);
}

it('rotates bridge, parallel and irrelevant closures through the same compiled output slots', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const closureFixture = createLinkClosureFixture(device);
  await withLinkClosureContributor(closureFixture, async contributor => {
    const {props, submitBaseline, originalWeights} = closureFixture;
    const baselineCosts = await submitBaseline();
    expect(baselineCosts).toEqual(fixture.baselineCosts.map(cost => cost ?? Infinity));
    const baselineWords = await readUint32(props.baseline.costs);
    const weightWords = Array.from(new Uint32Array(originalWeights.buffer));
    const edgeRows = fixture.closures.map(({edgeRow}) => edgeRow);
    const [bridgeEdge, parallelEdge, irrelevantEdge] = edgeRows;
    for (const order of [edgeRows, [parallelEdge, irrelevantEdge, bridgeEdge]]) {
      for (const [index, edgeRow] of order.entries()) {
        props.candidates[index].edgeRow.write(Uint32Array.of(edgeRow));
      }
      contributor.submit();
      for (const [index, edgeRow] of order.entries()) {
        const scenario = computeLinkClosureCosts(fixture, edgeRow);
        expect(await readFloat32(props.candidates[index].output.costs)).toEqual(scenario);
        await expectMetrics(
          props.candidates[index].output,
          compareLinkClosureCosts(baselineCosts, scenario, fixture.demand)
        );
      }
      expect(await readUint32(props.baseline.costs)).toEqual(baselineWords);
      expect(await readUint32(props.baseline.complete)).toEqual([1]);
      expect(await readUint32(props.topology.weights)).toEqual(weightWords);
      expect(await readUint32(props.summary.validCount)).toEqual([3]);
      expect(await readFloat32(props.summary.minimum)).toEqual([0]);
      expect(await readFloat32(props.summary.maximum)).toEqual([9]);
      expect(await readFloat32(props.summary.mean)).toEqual([3]);
    }
  });
});

it('counts and sums the short final block of a multi-block OD reduction', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const network = {
    ...fixture,
    destinations: [...Array<number>(128).fill(0), 3],
    demand: Array<number>(258).fill(1)
  };
  const closureFixture = createLinkClosureFixture(device, network);
  await withLinkClosureContributor(closureFixture, async contributor => {
    const {props, submitBaseline} = closureFixture;
    const baselineCosts = await submitBaseline();
    expect(baselineCosts).toEqual(computeLinkClosureCosts(network));
    contributor.submit();
    for (const [index, closure] of fixture.closures.entries()) {
      const scenario = computeLinkClosureCosts(network, closure.edgeRow);
      await expectMetrics(
        props.candidates[index].output,
        compareLinkClosureCosts(baselineCosts, scenario, network.demand)
      );
    }
    // The second OD row's only disconnected pair lies at flat index 257.
    expect(await readUint32(props.candidates[0].output.newlyDisconnectedPairs, 1)).toEqual([2]);
  });
});

it('clears uncertified results, excludes them from the fold, and rewrites status on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const closureFixture = createLinkClosureFixture(device);
  await withLinkClosureContributor(closureFixture, async contributor => {
    const {props, submitBaseline} = closureFixture;
    const [bridge, parallel, irrelevant] = props.candidates;
    await submitBaseline();
    contributor.submit();
    await expectMetrics(bridge.output, fixture.closures[0]);

    props.baseline.complete.write(Uint32Array.of(0));
    contributor.submit();
    for (const {output} of props.candidates) {
      await expectSuppressed(output);
      expect(await readUint32(output.status.inputIncomplete)).toEqual([1]);
      expect(await readUint32(output.status.invalidCount)).toEqual([0]);
    }
    expect(await readUint32(props.summary.validCount)).toEqual([0]);

    props.baseline.complete.write(Uint32Array.of(1));
    parallel.edgeRow.write(Uint32Array.of(fixture.edges.length));
    contributor.submit();
    await expectMetrics(bridge.output, fixture.closures[0]);
    await expectSuppressed(parallel.output);
    expect(await readUint32(parallel.output.status.invalidCount)).toEqual([1]);
    expect(await readUint32(parallel.output.status.inputIncomplete)).toEqual([0]);
    await expectMetrics(irrelevant.output, fixture.closures[2]);
    expect(await readUint32(props.summary.validCount)).toEqual([2]);
    expect(await readFloat32(props.summary.maximum)).toEqual([0]);

    parallel.edgeRow.write(Uint32Array.of(fixture.closures[1].edgeRow));
    // Malformed demand at an already-unreachable pair is still reported.
    const malformedDemand = Float32Array.from(fixture.demand);
    malformedDemand[7] = NaN;
    props.demand.write(malformedDemand);
    contributor.submit();
    for (const {output} of props.candidates) {
      await expectSuppressed(output);
      expect(await readUint32(output.status.invalidCount)).toEqual([1]);
      expect(await readUint32(output.status.inputIncomplete)).toEqual([0]);
    }

    props.demand.write(Float32Array.from(fixture.demand));
    const oversizedWeights = Float32Array.from(fixture.edges, edge => edge[2]);
    oversizedWeights[0] = 2 ** 81;
    props.topology.weights.write(oversizedWeights);
    contributor.submit();
    for (const {output} of props.candidates) {
      await expectSuppressed(output);
      expect(await readUint32(output.status.invalidCount)).toEqual([1]);
    }

    props.topology.weights.write(Float32Array.from(fixture.edges, edge => edge[2]));
    contributor.submit();
    await expectMetrics(parallel.output, fixture.closures[1]);
    expect(await readUint32(props.summary.validCount)).toEqual([3]);
  });
});

it('publishes route labels at exhaustion and excludes uncertified closure metrics', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const closureFixture = createLinkClosureFixture(device);
  await withLinkClosureContributor(
    closureFixture,
    async contributor => {
      const {props, submitBaseline} = closureFixture;
      expect(await submitBaseline()).toEqual(fixture.baselineCosts.map(cost => cost ?? Infinity));
      expect(await readUint32(props.baseline.complete)).toEqual([1]);
      contributor.submit();
      const {output} = props.candidates[2];
      expect(await readFloat32(output.costs)).toEqual([
        2,
        Infinity,
        Infinity,
        0,
        0,
        3,
        Infinity,
        Infinity
      ]);
      await expectSuppressed(output);
      expect(await readUint32(output.status.converged)).toEqual([0]);
      expect(await readUint32(output.status.iterationLimitReached)).toEqual([1]);
      expect(await readUint32(output.status.inputIncomplete)).toEqual([0]);
      expect(await readUint32(output.status.invalidCount)).toEqual([0]);
      expect(await readUint32(props.summary.validCount)).toEqual([0]);
    },
    {maximumIterations: 1}
  );
});

it('reports an exact zero delta for an irrelevant closure after per-edge float32 rounding', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const closureFixture = createLinkClosureFixture(device, ROUNDING_NETWORK, [3]);
  await withLinkClosureContributor(closureFixture, async contributor => {
    const {props, submitBaseline} = closureFixture;
    const baseline = await submitBaseline();
    expect(Number.isFinite(baseline[0])).toBe(true);
    contributor.submit();
    const {output} = props.candidates[0];
    expect(await readFloat32(output.costs)).toEqual(baseline);
    await expectMetrics(output, {
      reachableDemandDelta: 0,
      finiteCostDelta: 0,
      newlyDisconnectedPairs: 0
    });
  });
});

it.each(
  ADDITIONAL_LINK_CLOSURE_CASES
)('matches the hand-checked GPU closure for $name', async network => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const edges = network.closures.map(({edgeRow}) => edgeRow);
  const closureFixture = createLinkClosureFixture(device, network, edges);
  await withLinkClosureContributor(closureFixture, async contributor => {
    const {props, submitBaseline} = closureFixture;
    expect(await submitBaseline()).toEqual(network.baselineCosts.map(cost => cost ?? Infinity));
    contributor.submit();
    for (const [index, closure] of network.closures.entries()) {
      const {output} = props.candidates[index];
      expect(await readFloat32(output.costs)).toEqual(closure.costs.map(cost => cost ?? Infinity));
      await expectMetrics(output, closure);
    }
  });
});

it('honors the completeness mask for finite data on the summary-only path', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const closureFixture = createLinkClosureFixture(device);
  await withLinkClosureContributor(closureFixture, async contributor => {
    const {props} = closureFixture;
    const [certified, uncertifiedHigh, uncertifiedLow] = props.candidates.map(({output}) => output);
    certified.finiteCostDelta.write(Float32Array.of(3));
    certified.status.complete.write(Uint32Array.of(1));
    uncertifiedHigh.finiteCostDelta.write(Float32Array.of(12));
    uncertifiedHigh.status.complete.write(Uint32Array.of(0));
    uncertifiedLow.finiteCostDelta.write(Float32Array.of(-5));
    uncertifiedLow.status.complete.write(Uint32Array.of(0));
    const graph = new GPUCommandGraph(device);
    graph.add(contributor.getSummaryCommandNodes(graph));
    const compiled = graph.compile();
    try {
      submitGraph(device, compiled);
      expect(await readUint32(props.summary.validCount)).toEqual([1]);
      expect(await readFloat32(props.summary.minimum)).toEqual([3]);
      expect(await readFloat32(props.summary.maximum)).toEqual([3]);
    } finally {
      compiled.destroy();
    }
  });
});
