// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUComputationGraph,
  GPUComputationNode,
  GPUComputationResource
} from '@luma-contributors/analysis/computation-record';
import {expect, test} from 'vitest';
import {
  getRunHighlightSource,
  validateRunSegmentValues,
  type RunBuffer,
  type RunBuilder
} from '../../../../website/src/gpu/runs/define-run';
import {
  createGridPanel,
  getGridPanelCells
} from '../../../../website/src/gpu/runs/entries/categories-cells-tests/_lib/grid-panel';
import {addSpectralIsraDisplayColors} from '../../../../website/src/gpu/runs/entries/raster-bands-indices/raster-spectral-isra';
import {
  createRecordLifetimeSlots,
  layoutGraph,
  layoutRecordLifetimes
} from '../../../../website/src/gpu/runs/record-demo';
import {
  getRunPanelViewport,
  getRunPanelWorldBounds,
  validateRunPanel
} from '../../../../website/src/gpu/runs/run-panel';
import {getLegacyAbundanceColors, getLegacySelectedCells} from './website-run-layer-reference';

test('shared run layers reject invalid panel bounds, short value columns and invalid selectors', () => {
  expect(() => validateRunPanel([0.5, 0, 0.5, 1])).toThrow(
    'run-panel panel must have increasing bounds in [0, 1]'
  );
  expect(() => validateRunPanel([0, 0, 1.1, 1])).toThrow('run-panel panel must');
  expect(() => validateRunPanel([0, NaN, 1, 1])).toThrow('run-panel panel must');
  const scalar = {format: 'float32', length: 2} as RunBuffer<'float32'>;
  expect(() => validateRunSegmentValues('run-lines', scalar, 3)).toThrow(
    'run-lines segmentValues must be float32 or uint32 with at least 3 rows'
  );
  expect(() => validateRunSegmentValues('run-edges', scalar, 2, scalar)).toThrow(
    'run-edges segmentValues may only be supplied when values is absent'
  );
  expect(() =>
    validateRunSegmentValues(
      'run-lines',
      {format: 'sint32', length: 2} as unknown as RunBuffer<'float32'>,
      2
    )
  ).toThrow('run-lines segmentValues must be float32 or uint32');
  const color = [1, 1, 1, 0.55] as const;
  const shortMask = {format: 'uint32', length: 1} as RunBuffer<'uint32'>;
  expect(() => getRunHighlightSource({mask: shortMask, color}, 2)).toThrow(
    'run-highlight mask must be uint32 with at least 2 rows'
  );
  expect(() =>
    getRunHighlightSource({id: 9, ids: scalar as unknown as RunBuffer<'uint32'>, color}, 2)
  ).toThrow('run-highlight ids must be uint32 with at least 2 rows');
  expect(getRunHighlightSource({id: 0, color}, 1)).toEqual({kind: 'row'});
});

test('ISRA display refuses a mismatched output shape or storage format before adding a node', () => {
  const builder = {} as RunBuilder;
  const abundances = {format: 'float32', length: 4} as RunBuffer<'float32'>;
  const shortOutput = {format: 'float32x4', length: 1} as RunBuffer<'float32x4'>;
  const integerOutput = {format: 'uint32x4', length: 2} as unknown as RunBuffer<'float32x4'>;
  const alias = {
    format: 'float32x4',
    length: 2,
    buffer: abundances.buffer
  } as RunBuffer<'float32x4'>;
  expect(() => addSpectralIsraDisplayColors(builder, abundances, shortOutput)).toThrow(
    'spectral-isra-display abundances must contain two float32 words per color row'
  );
  expect(() => addSpectralIsraDisplayColors(builder, abundances, integerOutput)).toThrow(
    'spectral-isra-display colors must be float32x4'
  );
  expect(() => addSpectralIsraDisplayColors(builder, abundances, alias)).toThrow(
    'spectral-isra-display colors must use a different buffer from abundances'
  );
});

test('the raster table panel has the old mesh bounds, vertices and top-first rows', () => {
  const world = {width: 2, height: 1};
  const rectangle = [0.25, 0.125, 0.75, 0.625] as const;
  const raster = getGridPanelCells(2, rectangle, world);
  const mesh = createGridPanel(2, rectangle, world);
  expect(raster.panel).toEqual([0.375, 0.125, 0.625, 0.625]);
  const view = {worldWidth: 2, worldHeight: 1, width: 64, height: 64};
  expect(getRunPanelWorldBounds(raster.panel, view)).toEqual([0.75, 0.125, 1.25, 0.625]);
  expect(getRunPanelViewport(raster.panel, view, 128, 128)).toEqual([48, 56, 32, 32]);
  expect(raster.findCell(0.8, 0.6)).toEqual({row: 0, column: 0});
  expect(raster.findCell(1.2, 0.2)).toEqual({row: 1, column: 1});
  expect(mesh.positions).toEqual(
    Float32Array.of(
      0.75,
      0.375,
      1,
      0.375,
      1,
      0.625,
      0.75,
      0.625,
      1,
      0.375,
      1.25,
      0.375,
      1.25,
      0.625,
      1,
      0.625,
      0.75,
      0.125,
      1,
      0.125,
      1,
      0.375,
      0.75,
      0.375,
      1,
      0.125,
      1.25,
      0.125,
      1.25,
      0.375,
      1,
      0.375
    )
  );
});

test('display oracles distinguish exact high IDs, a no-data cell, channel order and clipping', () => {
  const ids = Uint32Array.of(0x01000000, 0x01000001, 0xffffffff, 0x01000001);
  expect(getLegacySelectedCells(ids, 0x01000001)).toEqual([1, 3]);
  expect(getLegacySelectedCells(ids, 0xffffffff)).toEqual([]);
  const colors = getLegacyAbundanceColors(Float32Array.of(0.5, 1.5, 2, 0.25, NaN, 1));
  expect(colors).toEqual(Float32Array.of(0.5, 1, 1, 1, 1, 0.82, 0.25, 1, 0, 0, 0, 0));
});

test('relaxation layout reserves panels for later iterations and keeps recorded edges', () => {
  const makeNode = (id: string): GPUComputationNode => ({
    id,
    label: id,
    namespace: '',
    kind: 'compute',
    reads: [],
    writes: [],
    attrs: {}
  });
  const first = makeNode('lag-1');
  const second = makeNode('residual-1');
  const third = makeNode('lag-2');
  const firstResource: GPUComputationResource = {
    id: 'state-1',
    kind: 'buffer',
    bytes: 4,
    ownership: 'transient',
    firstNode: first.id,
    lastNode: second.id
  };
  const graph: GPUComputationGraph = {
    id: 'demo',
    form: 'compiled',
    domain: 'gpu-core',
    nodes: [first, second],
    edges: [{from: first.id, to: second.id, kind: 'raw'}],
    resources: [firstResource]
  };
  const area = {x0: 0, y0: 0, x1: 2, y1: 1};
  const placement = {
    iterationByNode: new Map([
      [first.id, 1],
      [second.id, 1],
      [third.id, 2]
    ]),
    maximumIterations: 2
  };
  const more: GPUComputationGraph = {
    ...graph,
    nodes: [...graph.nodes, third],
    edges: [...graph.edges, {from: second.id, to: third.id, kind: 'explicit'}],
    resources: [
      {...firstResource, lastNode: third.id},
      {...firstResource, id: 'state-2', firstNode: third.id, lastNode: third.id}
    ]
  };
  const before = layoutGraph(graph, area, placement);
  const after = layoutGraph(more, area, placement);
  expect(after.boxes.slice(0, 2)).toEqual(before.boxes);
  expect((after.boxes[0].x0 + after.boxes[0].x1) / 2).toBeCloseTo(0.25);
  expect((after.boxes[1].x0 + after.boxes[1].x1) / 2).toBeCloseTo(0.75);
  expect((after.boxes[2].x0 + after.boxes[2].x1) / 2).toBeCloseTo(1.5);
  expect(after.edges.map(edge => [edge.from.node.id, edge.to.node.id, edge.kind])).toEqual([
    [first.id, second.id, 'raw'],
    [second.id, third.id, 'explicit']
  ]);
  expect(more.edges).toEqual([
    {from: first.id, to: second.id, kind: 'raw'},
    {from: second.id, to: third.id, kind: 'explicit'}
  ]);
});

test('interleaved relaxation waves keep resource rows and node markers in fixed ID slots', () => {
  const makeNode = (id: string): GPUComputationNode => ({
    id,
    label: id,
    namespace: '',
    kind: 'compute',
    reads: [],
    writes: [],
    attrs: {}
  });
  const initial = makeNode('lag-1');
  const normal = makeNode('normalize-1');
  const residual = makeNode('residual-1');
  const independent = makeNode('weights-2');
  const secondNormal = makeNode('normalize-2');
  const makeResource = (
    id: string,
    firstNode: string,
    lastNode = firstNode
  ): GPUComputationResource => ({
    id,
    kind: 'buffer',
    bytes: 4,
    ownership: 'transient',
    firstNode,
    lastNode
  });
  const weights = makeResource('sum-1', initial.id, normal.id);
  const residualResource = makeResource('residual', residual.id);
  const nextWeights = makeResource('sum-2', independent.id, secondNormal.id);
  const referenceSlots = createRecordLifetimeSlots([
    {id: initial.id, resourceIds: [weights.id]},
    {id: normal.id, resourceIds: [weights.id]},
    {id: residual.id, resourceIds: [residualResource.id]},
    {id: independent.id, resourceIds: [nextWeights.id]},
    {id: secondNormal.id, resourceIds: [nextWeights.id]}
  ]);
  const before: GPUComputationGraph = {
    id: 'demo',
    form: 'compiled',
    domain: 'gpu-core',
    nodes: [initial, normal, residual],
    edges: [],
    resources: [weights, residualResource]
  };
  const after: GPUComputationGraph = {
    ...before,
    nodes: [initial, independent, normal, residual, secondNormal],
    resources: [weights, nextWeights, residualResource]
  };
  const area = {x0: 0, y0: 0, x1: 10, y1: 3};
  const oldLayout = layoutRecordLifetimes(before, area, referenceSlots);
  const newLayout = layoutRecordLifetimes(after, area, referenceSlots);
  expect(newLayout.markerByNode.get(residual.id)).toBe(5);
  expect(newLayout.markerByNode.get(residual.id)).toBe(oldLayout.markerByNode.get(residual.id));
  expect(newLayout.rows[1].resource.id).toBe(residualResource.id);
  expect(newLayout.rows[1].boxes).toEqual(oldLayout.rows[1].boxes);
  expect(oldLayout.rows[0]).toMatchObject({first: 0, last: 1});
  expect(newLayout.rows[0]).toMatchObject({first: 0, last: 2});
  expect(newLayout.rows[0].boxes.map(box => [box.x0, box.x1])).toEqual([
    [0, 4],
    [6, 8]
  ]);
  const actualPosition = newLayout.order.get(independent.id) ?? -1;
  expect(
    newLayout.rows
      .filter(row => row.first <= actualPosition && actualPosition <= row.last)
      .map(row => row.resource.id)
  ).toEqual([weights.id, nextWeights.id]);
});
