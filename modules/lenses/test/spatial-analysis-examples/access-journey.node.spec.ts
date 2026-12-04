// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {GPURiverReaches, GPUTerrainEdgeCosts} from '@luma-contributors/analysis/gpu-network';
import {createPackedGraphBuffers} from '../../../../examples/deck/spatial-analysis-showcase/src/engine/graph-buffers';
import {SpatialAnalysisResources} from '../../../../examples/deck/spatial-analysis-showcase/src/engine/resources';
import accessJourney from '../../../../examples/deck/spatial-analysis-showcase/src/scenes/access-journey/access-journey.scene';
import {
  ACCESS_CELL_COUNT,
  ACCESS_COVERAGE_SECONDS,
  createAccessJourneyInputs,
  screenAccessCandidates
} from '../../../../examples/deck/spatial-analysis-showcase/src/scenes/access-journey/access-journey-data';
import {createNullWebGPUDevice} from '../../../analysis/src/testing/gpu-contributor-test-utils';
import {
  enumerateAccessPairs,
  NORTH_SPUR_SECONDS,
  referenceAccessRaster,
  referenceEdgeSeconds,
  referenceEligibleNodes,
  referenceRoadTimes,
  serializeAccessOracleReadback
} from './access-journey-reference';

it('exposes both the terrain draper and river reaches through the public network barrel', () => {
  expect(typeof GPUTerrainEdgeCosts).toBe('function');
  expect(typeof GPURiverReaches).toBe('function');
});

it('borrows packed graph buffers and reads scalar or vector row ranges', async () => {
  const device = createNullWebGPUDevice();
  const resources = new SpatialAnalysisResources(device, 'access-packed');
  try {
    const graph = new GPUCommandGraph<undefined>(device, {id: 'access-packed'});
    const buffers = createPackedGraphBuffers(graph, (name, data) =>
      resources.createBuffer(name, data)
    );
    const input = buffers.input('input-pairs', Float32Array.of(1, 2, 3, 4), 'float32x2');
    expect(input).toMatchObject({format: 'float32x2', length: 2});

    const positions = buffers.output('positions', 'float32x3', 3);
    positions.buffer.write(Float32Array.of(1, 2, 3, 11, 12, 13, 21, 22, 23));
    expect(positions.buffer.byteLength).toBe(36);
    const prefix = buffers.borrow(positions.buffer, 'float32x3', 1);
    expect(prefix.buffer).toBe(positions.view.buffer);
    expect(prefix.length).toBe(1);
    expect(positions.view.length).toBe(3);
    expect(await positions.read(1, 1)).toEqual(Float32Array.of(11, 12, 13));
    expect(await positions.read(0, 3)).toEqual(new Float32Array(0));
    await expect(positions.read(0.5)).rejects.toThrow('read rows must fit the 3-row view');
    await expect(positions.read(2, 2)).rejects.toThrow('read rows must fit the 3-row view');

    const keys = buffers.output('keys', 'uint32', 2);
    keys.buffer.write(Uint32Array.of(0x80000001, 0xffffffff));
    expect(await keys.read()).toEqual(Uint32Array.of(0x80000001, 0xffffffff));
    expect(await keys.read(1, 1)).toEqual(Uint32Array.of(0xffffffff));
    const empty = buffers.output('empty', 'uint32', 0);
    expect(await empty.read()).toEqual(new Uint32Array(0));
    await expect(empty.read(1)).rejects.toThrow('read rows must fit the 0-row view');
  } finally {
    resources.destroy();
    device.destroy();
  }
});

it('keeps road parts in directed CSR order and uses raster cell centres in metres', () => {
  const inputs = createAccessJourneyInputs();
  expect(inputs.nodes[0]).toEqual([50, 200]);
  expect(inputs.nodes[6]).toEqual([450, 360]);
  expect(inputs.stagingPosition).toEqual([450, 120]);
  expect(inputs.stagingCell).toBe(37);
  expect([4, 15, 26, 37, 48].map(cell => inputs.elevation[cell])).toEqual([
    140, 148, 140, 136, 140
  ]);
  expect(Array.from(inputs.offsets)).toEqual([0, 1, 3, 6, 8, 10, 11, 11, 12, 13]);
  expect(Array.from(inputs.neighbors)).toEqual([1, 0, 2, 1, 3, 6, 2, 4, 3, 5, 4, 8, 7]);
  expect(Array.from(inputs.edgePositions.slice(4 * 5, 4 * 6))).toEqual([450, 200, 450, 360]);
  expect(Array.from(inputs.lineOffsets)).toEqual([
    0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26
  ]);
});

it('requires a complete raster domain in each screening column', () => {
  const scores = new Float32Array(ACCESS_CELL_COUNT);
  const validity = new Uint32Array(ACCESS_CELL_COUNT);
  const approach = new Float32Array(ACCESS_CELL_COUNT);
  expect(() => screenAccessCandidates(scores.subarray(1), validity, approach)).toThrow(
    /^access-journey scores must contain exactly 55 raster cells/
  );
  expect(() => screenAccessCandidates(scores, validity.subarray(1), approach)).toThrow(
    /^access-journey validity must contain exactly 55 raster cells/
  );
  expect(() => screenAccessCandidates(scores, validity, approach.subarray(1))).toThrow(
    /^access-journey approachSeconds must contain exactly 55 raster cells/
  );
});

it('admits the exact score and time thresholds and excludes masked or unresolved candidates', () => {
  const scores = new Float32Array(ACCESS_CELL_COUNT).fill(0.55);
  const validity = new Uint32Array(ACCESS_CELL_COUNT).fill(1);
  const approach = new Float32Array(ACCESS_CELL_COUNT).fill(550);
  const {sites} = createAccessJourneyInputs();
  approach[sites[1].cell] = Infinity;
  approach[sites[2].cell] = -1;
  scores[sites[3].cell] = NaN;
  validity[sites[4].cell] = 0;
  expect(screenAccessCandidates(scores, validity, approach).map(site => site.eligible)).toEqual([
    true,
    false,
    false,
    false,
    false
  ]);
});

it('uses ground length and mean endpoint friction for cardinal and diagonal raster moves', () => {
  const raster = referenceAccessRaster();
  expect(raster.costs[37]).toBe(0);
  expect(raster.costs[26]).toBeCloseTo((80 * (1.1 + 1.09)) / 2, 10);
  expect(raster.costs[25]).toBeCloseTo((Math.hypot(100, 80) * (1.075 + 1.09)) / 2, 10);
  expect(raster.costs[40]).toBe(Infinity);
  expect(referenceEligibleNodes(raster)).toEqual([0, 2, 4]);

  const sites = screenAccessCandidates(
    Float32Array.from(raster.scores),
    Uint32Array.from(raster.scores, score => Number(Number.isFinite(score))),
    Float32Array.from(raster.costs)
  );
  expect(sites.map(({eligible}) => eligible)).toEqual([true, true, false, true, false]);
  expect(sites[2].score).toBeCloseTo(0.475, 6);
  expect(sites[2].approachSeconds).toBeLessThan(550);
  expect(sites[4].score).toBeCloseTo(0.75, 6);
  expect(sites[4].approachSeconds).toBeGreaterThan(600);
});

it('sums the uphill and downhill legs and distinguishes the mirrored row profile', () => {
  const endpointOnly = 96 * Math.exp(0.175);
  // The mirrored profile has a 4 m hollow and half its legs have Tobler's preferred grade.
  const mirrored = 48 * (Math.exp(0.35) + 1);
  expect(referenceEdgeSeconds(2, 6)).toBeCloseTo(NORTH_SPUR_SECONDS, 10);
  expect(referenceEdgeSeconds(6, 2)).toBeCloseTo(NORTH_SPUR_SECONDS, 10);
  expect(Math.abs(NORTH_SPUR_SECONDS - endpointOnly)).toBeGreaterThan(20);
  expect(Math.abs(NORTH_SPUR_SECONDS - mirrored)).toBeGreaterThan(20);
});

it('preserves travel direction and changes the unique best pair when the cutoff changes', () => {
  const distances = referenceRoadTimes();
  const eastSeconds = 120 * Math.exp(0.525);
  const westSeconds = 120 * Math.exp(0.175);
  expect(distances[2][3]).toBeCloseTo(eastSeconds, 10);
  expect(distances[3][2]).toBeCloseTo(westSeconds, 10);
  expect(distances[2][5]).toBeCloseTo(3 * eastSeconds, 10);
  expect(distances[2][6]).toBeCloseTo(NORTH_SPUR_SECONDS, 10);
  expect(distances[6][2]).toBe(Infinity);
  expect(distances[2][7]).toBe(Infinity);

  const eligible = referenceEligibleNodes(referenceAccessRaster());
  const short = enumerateAccessPairs(eligible, distances, ACCESS_COVERAGE_SECONDS.short);
  const long = enumerateAccessPairs(eligible, distances, ACCESS_COVERAGE_SECONDS.long);
  expect(short.map(pair => pair.weight)).toEqual([28, 25, 13]);
  expect(long.map(pair => pair.weight)).toEqual([33, 30, 24]);
  expect(short[0]).toMatchObject({
    nodes: [2, 4],
    covered: [false, true, true, true, false, true, false]
  });
  expect(long[0]).toMatchObject({
    nodes: [0, 2],
    covered: [true, true, true, true, false, true, false]
  });
});

it('exposes both surface views and the service cutoff in an accessible story', () => {
  expect(accessJourney.id).toBe('access-journey');
  expect(accessJourney.story.map(step => step.options?.surface)).toEqual([
    'suitability',
    'approach',
    'suitability'
  ]);
  expect(accessJourney.story.at(-1)?.controls).toContain('serviceCutoff');
  expect(accessJourney.story.at(-1)?.body).toContain('{{selectedSites}}');
  expect(accessJourney.story.at(-1)?.body).toContain('{{reachableDemand}}');
  expect(accessJourney.story.every(step => (step.textAlternative?.length ?? 0) >= 24)).toBe(true);
});

it('encodes unreachable, invalid and negative-infinite costs as distinct capture values', () => {
  const costs = Float32Array.of(Infinity, NaN, -Infinity, 12.5);
  const short = {
    coverageSeconds: 180,
    selectedNodes: [2, 4],
    demandTimes: costs,
    reachableDemand: NaN
  };
  const captured = JSON.parse(
    serializeAccessOracleReadback({
      eligibleNodes: [0, 2, 4],
      raster: {approachSeconds: costs},
      matrix: {costs, oneWayProbeSeconds: Infinity},
      terrain: {forwardCosts: costs, reverseCosts: costs},
      plans: {short, long: {...short, coverageSeconds: 240}}
    })
  );
  const tagged = ['+Infinity', 'NaN', '-Infinity', 12.5];
  expect(captured).toMatchObject({
    approachSeconds: tagged,
    matrix: tagged,
    oneWayProbeSeconds: '+Infinity',
    forwardCosts: tagged,
    reverseCosts: tagged,
    plans: [
      {coverageSeconds: 180, demandTimes: tagged, reachableDemand: 'NaN'},
      {coverageSeconds: 240, demandTimes: tagged, reachableDemand: 'NaN'}
    ]
  });
});
