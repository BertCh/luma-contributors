// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUCommandGraph, createTransientView} from '@luma.gl/graph/gpu-core';
import {expect, it, vi} from 'vitest';
import {
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  TerrainPagedBranchingFlow,
  type TerrainPagedBranchingFlowProps
} from '../../../src/gpu-terrain/terrain-processing/branching-flow-paging/index';
import type {TerrainDepressionTile} from '../../../src/gpu-terrain/index';
import {
  createTerrainBranchingFlowNodes,
  TERRAIN_BRANCHING_PAGE_STATE
} from '../../../src/gpu-terrain/terrain-processing/gpu-terrain-branching-flow';
import {TerrainBranchingBoundary} from '../../../src/gpu-terrain/terrain-processing/branching-flow-paging/terrain-branching-boundary';
import {validateTerrainBranchingPageInput} from '../../../src/gpu-terrain/terrain-processing/branching-flow-paging/terrain-paged-branching-flow-parameters';
import {
  computeMonolithicBranchingTransport,
  cropBranchingPage,
  makeBranchingPageGrid,
  makeSplitAndRejoinBasin,
  SPLIT_AND_REJOIN_VALUES
} from './terrain-paged-branching-flow-fixture';

function makeProps(): TerrainPagedBranchingFlowProps {
  return {
    id: 'test-branch-page',
    grid: makeBranchingPageGrid(1, 1),
    device: createNullWebGPUDevice(),
    readTile: () => ({fractions: new Float32Array(8), values: Float32Array.of(0)}),
    output: {writeTile: () => {}}
  };
}

it('refuses invalid construction geometry, bounds, device and callbacks', () => {
  const props = makeProps();
  const refusals: [Partial<TerrainPagedBranchingFlowProps>, string][] = [
    [{grid: undefined as unknown as typeof props.grid}, 'grid affine must be six finite values'],
    [{grid: makeBranchingPageGrid(0, 1)}, 'grid dimensions must be positive integers'],
    [
      {grid: makeBranchingPageGrid(65536, 65536)},
      'grid cell count (4294967296) must be at most 4294967295'
    ],
    [
      {grid: {...props.grid, affine: [1, 0, 0, 0, Infinity, 0]}},
      'grid affine must be six finite values'
    ],
    [{tileSize: 0}, 'tileSize must be an integer in [1, 32]'],
    [{tileSize: 33}, 'tileSize must be an integer in [1, 32]'],
    [{maximumIterations: 1.5}, 'maximumIterations must be an integer in [1, 1024]'],
    [{maximumIterations: 1025}, 'maximumIterations must be an integer in [1, 1024]'],
    [
      {grid: makeBranchingPageGrid(1025, 1025), tileSize: 1},
      'sum of tile perimeter cell counts must be at most 1048576'
    ],
    [{device: undefined as unknown as typeof props.device}, 'device must be a WebGPU device'],
    [{readTile: undefined as unknown as typeof props.readTile}, 'readTile must be a function'],
    [{output: {} as typeof props.output}, 'output.writeTile must be a function']
  ];
  for (const [override, message] of refusals) {
    expect(() => new TerrainPagedBranchingFlow({...props, ...override})).toThrow(
      `test-branch-page ${message}`
    );
  }
});

it('refuses a padded fraction binding above the device limit before reading any tile', async () => {
  const props = makeProps();
  const device = {
    type: 'webgpu',
    limits: {...props.device.limits, maxStorageBufferBindingSize: 32_768}
  } as typeof props.device;
  const readTile = vi.fn(({width, height}: TerrainDepressionTile) => ({
    fractions: new Float32Array(width * height * 8),
    values: new Float32Array(width * height)
  }));
  const writeTile = vi.fn();
  const pager = new TerrainPagedBranchingFlow({
    ...props,
    device,
    grid: makeBranchingPageGrid(65, 65),
    tileSize: 32,
    readTile,
    output: {writeTile}
  });
  await expect(pager.run()).rejects.toThrow(
    'test-branch-page tileSize fractions needs 36992 bytes in one binding (limit 32768); reduce tileSize'
  );
  expect(readTile).not.toHaveBeenCalled();
  expect(writeTile).not.toHaveBeenCalled();
});

it('refuses malformed source page arrays', async () => {
  const props = makeProps();
  const tile = {column: 0, row: 0, width: 1, height: 1};
  const input = await props.readTile(tile);
  for (const [override, message] of [
    [
      {fractions: new Uint32Array(8) as unknown as Float32Array},
      'fractions must be a Float32Array with 8 values'
    ],
    [{values: new Float32Array(0)}, 'values must be a Float32Array with 1 cells'],
    [{validity: new Uint32Array(2)}, 'validity must be a Uint32Array with 1 cells']
  ] as const) {
    expect(() =>
      validateTerrainBranchingPageInput('test-branch-page', tile, {...input, ...override})
    ).toThrow(`test-branch-page readTile ${message} at (0, 0)`);
  }
});

it('matches a monolithic CPU transport reference to the hand-computed split and rejoin', () => {
  const fixture = makeSplitAndRejoinBasin();
  const result = computeMonolithicBranchingTransport(fixture.grid, fixture);
  expect(Array.from(result.values)).toEqual(SPLIT_AND_REJOIN_VALUES);
  expect(result.status).toEqual(new Uint32Array(15).fill(1));
  expect(result.unresolvedCount).toEqual(Uint32Array.of(0));
});

it('replicates the corner donor at the facing halo slot of a clipped tile', () => {
  const fixture = makeSplitAndRejoinBasin();
  const boundary = new TerrainBranchingBoundary(fixture.grid, 2, 15);
  const source = {column: 0, row: 0, width: 2, height: 2};
  const receiver = {column: 2, row: 2, width: 2, height: 1};
  boundary.recordRouting(source, cropBranchingPage(fixture.grid, fixture, source).fractions);
  expect(boundary.recordValues(source, Float32Array.of(0, 0, 0, 16))).toBe(true);
  boundary.advance();
  const paddedWidth = 4;
  const fractions = new Float32Array(16 * 8);
  const state = new Uint32Array(16).fill(TERRAIN_BRANCHING_PAGE_STATE.outside);
  const stateValues = new Float32Array(state.buffer);
  boundary.packHalo(receiver, paddedWidth, fractions, state, stateValues);
  // The receiver at (2,2) is padded index 5. Its northwest donor occupies padded index 0.
  expect(stateValues[0]).toBe(16);
  expect(fractions.slice(0, 8)).toEqual(Float32Array.of(0.5, 0.25, 0.25, 0, 0, 0, 0, 0));
  expect(state[2 * paddedWidth + 1]).toBe(TERRAIN_BRANCHING_PAGE_STATE.outside);
});

it('adds halo seeds and submission evidence only to paged initialization and publication', () => {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const props = {
    id: 'kernel-branch-page',
    grid: makeBranchingPageGrid(3, 3),
    mode: 'transport' as const,
    maximumIterations: 1,
    fractions: createTransientView(graph, 'fractions', 'float32', 72),
    values: createTransientView(graph, 'source', 'float32', 9),
    output: {
      values: createTransientView(graph, 'result', 'float32', 9),
      status: createTransientView(graph, 'result-status', 'uint32', 9),
      unresolvedCount: createTransientView(graph, 'result-count', 'uint32', 1)
    }
  };
  const resident = getParsedKernelSources(createTerrainBranchingFlowNodes(graph, props).nodes);
  const paged = getParsedKernelSources(
    createTerrainBranchingFlowNodes(
      graph,
      {...props, id: 'kernel-branch-paged'},
      {
        state: createTransientView(graph, 'fixed-state', 'uint32', 9),
        token: createTransientView(graph, 'token', 'uint32', 1),
        completion: createTransientView(graph, 'completion', 'uint32', 1)
      }
    ).nodes
  );
  expect(resident.get('kernel-branch-page-initialize')).not.toContain('fixedPageState');
  expect(resident.get('kernel-branch-page-initialize')).toContain('total == 0.0');
  expect(resident.get('kernel-branch-page-publish')).not.toContain('pageToken');
  const pagedInitialize = paged.get('kernel-branch-paged-initialize');
  expect(pagedInitialize).toContain('fixedPageStateOffset + receiver');
  expect(pagedInitialize).toContain('fractions: array<u32>');
  expect(pagedInitialize).toContain('magnitude = fractionWord & 0x7fffffffu');
  expect(pagedInitialize).toContain('routingMagnitude == 0u || abs(total - 1.0) <= 0.00001');
  expect(pagedInitialize).not.toContain('total == 0.0');
  expect(paged.get('kernel-branch-paged-publish')).toContain(
    'completion[completionOffset] = pageToken[pageTokenOffset]'
  );
  expect(resident.get('kernel-branch-page-solve-0')).toContain('fn tryFinalize');
  expect(paged.get('kernel-branch-paged-solve-0')).toBe(resident.get('kernel-branch-page-solve-0'));
});
