// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  addPointCloudTreeCrownsRecipe,
  getGPUPointCloudTreeCrownsParameterValues,
  type GPUPointCloudTreeCrownsRecipeProps
} from '../../../src/gpu-terrain/tree-crowns/index';
import {
  createCrownCellNodes,
  createCrownWatershedInputNode
} from '../../../src/gpu-terrain/tree-crowns/tree-crown-kernels';
import {
  createNullWebGPUDevice,
  getGPUCommandNodeKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  computeCrownPlot,
  crownIntersectionOverUnion,
  CROWN_GRID,
  CROWN_ROW,
  CROWN_SETTINGS,
  makeCrownPlot,
  makeHeightCutoffPlot,
  makeIndentedPlateauPlot,
  makeVerticalCrownPlot,
  MISSING_CROWN
} from './tree-crown-reference';

it('finds two unequal crowns and the first cell of the flat summit on a hand-counted plot', () => {
  const result = computeCrownPlot(makeCrownPlot(false));
  expect(result.trees).toEqual([
    {id: 18, position: [23.5, 33.5, Math.fround(32 / 3)], cellCount: 6, pointCount: 7, maximum: 14},
    {id: 25, position: [30.5, 33.5, 6], cellCount: 5, pointCount: 5, maximum: 10}
  ]);
  const rowStart = CROWN_GRID.width * CROWN_ROW;
  expect(result.crowns.slice(rowStart, rowStart + CROWN_GRID.width)).toEqual([
    MISSING_CROWN,
    18,
    18,
    18,
    18,
    18,
    18,
    MISSING_CROWN,
    25,
    25,
    25,
    25,
    25,
    MISSING_CROWN
  ]);
  expect(result.points.slice(-9)).toEqual([
    MISSING_CROWN,
    18,
    MISSING_CROWN,
    MISSING_CROWN,
    MISSING_CROWN,
    MISSING_CROWN,
    MISSING_CROWN,
    MISSING_CROWN,
    MISSING_CROWN
  ]);
  expect(result.converged).toBe(true);
});

it('uses priority and discovery age at a shared saddle rather than distance to the summit', () => {
  const result = computeCrownPlot(makeCrownPlot(true));
  expect(result.crowns[CROWN_GRID.width * CROWN_ROW + 7]).toBe(18);
  expect(result.trees.map(tree => [tree.id, tree.cellCount, tree.pointCount])).toEqual([
    [18, 7, 8],
    [25, 5, 5]
  ]);
  const exhausted = computeCrownPlot(makeCrownPlot(true), 'south', CROWN_SETTINGS, 1);
  expect(exhausted.converged).toBe(false);
  expect(exhausted.trees.map(tree => [tree.id, tree.cellCount, tree.pointCount])).toEqual([
    [18, 1, 2],
    [25, 1, 1]
  ]);
});

it('assigns two disc-local IDs on an indented but connected flat top', () => {
  const result = computeCrownPlot(makeIndentedPlateauPlot());
  expect(result.markers).toEqual([1, 0, 3, 0, 0, 0]);
  expect(result.crowns).toEqual([1, MISSING_CROWN, 3, 1, 1, 3]);
  expect(result.trees.map(tree => [tree.id, tree.cellCount])).toEqual([
    [1, 3],
    [3, 2]
  ]);
});

it('rounds a packed 0.3 to 2.3 height difference to the inclusive cutoff and excludes overflow', () => {
  const plot = makeHeightCutoffPlot();
  expect(plot.positions[5] - plot.positions[2]).toBe(1.9999999403953552);
  const result = computeCrownPlot(plot);
  expect(result.canopy[0]).toBe(2);
  expect(result.canopy[1]).toBeNaN();
  expect(result.crowns).toEqual([1, MISSING_CROWN]);
  expect(result.points).toEqual([MISSING_CROWN, 1, MISSING_CROWN, MISSING_CROWN]);
  expect(result.trees[0]).toEqual({
    id: 1,
    position: [20.5, 30.5, 2],
    cellCount: 1,
    pointCount: 1,
    maximum: 2
  });
});

it('smooths and floods vertically, locates a two-metre cell, and changes both ground consumers', () => {
  const plot = makeVerticalCrownPlot();
  const settings = {...CROWN_SETTINGS, radius: 2.5};
  const original = computeCrownPlot(plot, 'south', settings);
  expect(original.trees).toEqual([
    {id: 2, position: [13, 25, 11], cellCount: 4, pointCount: 7, maximum: 14}
  ]);
  expect(original.points[5]).toBe(2);
  expect(original.points[10]).toBe(2);
  const replacement = computeCrownPlot(plot, 'south', settings, undefined, 8);
  expect(replacement.trees).toEqual([
    {id: 2, position: [13, 25, 8], cellCount: 2, pointCount: 2, maximum: 10}
  ]);
  expect(replacement.points[5]).toBe(MISSING_CROWN);
  expect(replacement.points[10]).toBe(MISSING_CROWN);
});

it('removes the flat top at a quarter-metre minimum ring drop and keeps the short summit', () => {
  const result = computeCrownPlot(makeCrownPlot(false), 'south', {
    ...CROWN_SETTINGS,
    minimumDrop: 0.25
  });
  expect(result.trees.map(tree => tree.id)).toEqual([25]);
  expect(result.crowns[17]).toBe(MISSING_CROWN);
  expect(result.crowns[24]).toBe(25);
});

it('leaves a markerless diagonal spur unassigned across a four-connected moat', () => {
  const result = computeCrownPlot(makeCrownPlot(true, true), 'south', {
    ...CROWN_SETTINGS,
    radius: 1.5
  });
  expect(result.smoothed[0]).toBe(2);
  expect(result.markers[0]).toBe(0);
  expect(result.crowns[0]).toBe(MISSING_CROWN);
  expect(result.points.at(-1)).toBe(MISSING_CROWN);
  expect(result.trees.map(tree => tree.cellCount)).toEqual([7, 5]);
});

it('compares watershed coverage with the analytically expected lidR Dalponte footprints', () => {
  const result = computeCrownPlot(makeCrownPlot(false));
  const rowStart = CROWN_GRID.width * CROWN_ROW;
  // compare-lidr.R checks these masks with lidR using the same smoothed CHM and paired peaks.
  // At th_seed = 0.60 the seed threshold removes the two height-3 skirts from each crown.
  const dalponteLabels = result.crowns.map((_, cell) =>
    cell >= rowStart + 2 && cell <= rowStart + 5
      ? 18
      : cell >= rowStart + 9 && cell <= rowStart + 11
        ? 25
        : MISSING_CROWN
  );
  expect(crownIntersectionOverUnion(result.crowns, 18, dalponteLabels, 18)).toBe(4 / 6);
  expect(crownIntersectionOverUnion(result.crowns, 25, dalponteLabels, 25)).toBe(3 / 5);
});

it('packs parameters in submission order and names each scalar limit', () => {
  expect([...getGPUPointCloudTreeCrownsParameterValues({radius: 1.25})]).toEqual([2, 1.25, 0]);
  expect(() => getGPUPointCloudTreeCrownsParameterValues({radius: 0})).toThrow(
    /^pointcloud-tree-crowns radius must be positive in float32/
  );
  expect(() => getGPUPointCloudTreeCrownsParameterValues({radius: Infinity})).toThrow(
    /^pointcloud-tree-crowns radius must be a finite number/
  );
  expect(() => getGPUPointCloudTreeCrownsParameterValues({radius: 1, minimumHeight: 0})).toThrow(
    /^pointcloud-tree-crowns minimumHeight must be positive in float32/
  );
  expect(() => getGPUPointCloudTreeCrownsParameterValues({radius: 1, minimumDrop: -1})).toThrow(
    /^pointcloud-tree-crowns minimumDrop must be a finite number in \[0, Infinity\]/
  );
});

it('lowers sign inversion, marker offset, and integer per-marker reductions to WGSL', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  const values = createTransientView(graph, 'values', 'float32', 4);
  const inverted = createTransientView(graph, 'inverted', 'float32', 4);
  const validity = createTransientView(graph, 'validity', 'uint32', 4);
  const summitMask = createTransientView(graph, 'summit-mask', 'uint32', 4);
  const markers = createTransientView(graph, 'markers', 'uint32', 4);
  const watershedLabels = createTransientView(graph, 'watershed-labels', 'uint32', 4);
  const crowns = {
    labels: createTransientView(graph, 'crown-labels', 'uint32', 4),
    validity: createTransientView(graph, 'crown-validity', 'uint32', 4)
  };
  const aggregates = createTransientView(graph, 'aggregates', 'uint32', 12);
  try {
    const [prepare, , publish] = getGPUCommandNodeKernelSources([
      createCrownWatershedInputNode(
        graph,
        'test-crowns',
        values,
        validity,
        summitMask,
        inverted,
        markers
      ),
      ...createCrownCellNodes(graph, 'test-crowns', watershedLabels, values, crowns, aggregates)
    ]);
    expect(prepare.source).toContain('-smoothed[smoothedOffset + index]');
    expect(prepare.source).toContain('index + 1u');
    expect(publish.source).toContain('label > 0u && label <= 4u');
    expect(publish.source).toContain('3u * (label - 1u)');
    expect(publish.source).toContain('atomicAdd(&aggregates[aggregate]');
    expect(publish.source).toContain('atomicMax(&aggregates[aggregate + 2u]');
  } finally {
    device.destroy();
  }
});

it('rejects invalid ports, topology, capacities and aliases at recipe construction', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  let serial = 0;
  const view = <Format extends 'float32' | 'float32x3' | 'uint32'>(format: Format, length = 1) =>
    createTransientView(graph, `crown-fixture-${serial++}`, format, length);
  const scalar = () => view('uint32');
  const props = {
    id: 'test-crowns',
    positions: view('float32x3', 5),
    classifications: view('uint32', 5),
    groundClass: scalar(),
    parameters: view('float32', 3),
    grid: CROWN_GRID,
    output: {
      crowns: {labels: view('uint32', 70), validity: view('uint32', 70)},
      points: {labels: view('uint32', 5), validity: view('uint32', 5)},
      trees: {
        ids: view('uint32', 2),
        positions: view('float32x3', 2),
        cellCount: view('uint32', 2),
        pointCount: view('uint32', 2),
        maximum: view('float32', 2),
        status: {count: scalar(), requiredCount: scalar(), overflow: scalar()}
      },
      status: {
        code: scalar(),
        radiusClamped: scalar(),
        converged: scalar(),
        iterationLimitReached: scalar(),
        complete: scalar()
      }
    }
  } satisfies GPUPointCloudTreeCrownsRecipeProps;
  const {output, grid} = props;
  const refusals: [object, RegExp][] = [
    [{grid: undefined}, /grid must specify a fixed point-cloud raster/],
    [{grid: {...grid, origin: [20]}}, /grid.origin must hold exactly two/],
    [{grid: {...grid, height: 2000}}, /grid cell count.*16384/],
    [{grid: {...grid, cellSize: 2 ** 55}}, /grid.cellSize must be a finite number in/],
    [
      {
        spatialContext: {
          coordinateSpace: 'longitude-latitude',
          metric: 'great-circle',
          units: 'meters'
        }
      },
      /does not support longitude-latitude coordinates/
    ],
    [
      {
        spatialContext: {
          coordinateSpace: 'planar',
          metric: 'native',
          units: 'native',
          frame: {id: 'feet', kind: 'crs', unit: {name: 'foot', metersPerUnit: 0.3048}}
        }
      },
      /spatialContext.frame.unit.metersPerUnit must be 1/
    ],
    [{maximumRadiusPixels: 65}, /maximumRadiusPixels.*\[1, 64\]/],
    [{maximumSteps: 71}, /maximumSteps.*\[1, 70\]/],
    [{groundClass: view('float32')}, /groundClass must be packed.*uint32/],
    [{groundClass: view('uint32', 2)}, /groundClass must have 1 rows/],
    [{positions: view('float32', 5)}, /positions must be packed.*float32x3/],
    [{classifications: view('uint32', 4)}, /classifications must have 5 rows/],
    [{parameters: view('float32', 2)}, /parameters must have 3 rows/],
    [{output: undefined}, /output must supply caller-owned views/],
    [{output: {...output, crowns: undefined}}, /output.crowns must supply labels and validity/],
    [{output: {...output, points: undefined}}, /output.points must supply labels and validity/],
    [
      {output: {...output, trees: undefined}},
      /output.trees must supply compact columns and status/
    ],
    [{output: {...output, status: undefined}}, /output.status must supply scalar views/],
    [
      {output: {...output, trees: {...output.trees, status: undefined}}},
      /output.trees.status must supply count, requiredCount and overflow/
    ],
    [
      {output: {...output, trees: {...output.trees, ids: view('uint32', 71)}}},
      /output.trees.ids.length.*\[0, 70\]/
    ],
    [
      {output: {...output, trees: {...output.trees, positions: view('float32x3', 1)}}},
      /output.trees.positions must have 2 rows/
    ],
    [
      {output: {...output, crowns: {...output.crowns, validity: view('uint32', 1)}}},
      /output.crowns.validity must have 70 rows/
    ],
    [
      {output: {...output, points: {...output.points, labels: props.classifications}}},
      /output.points.labels conflicts with classifications/
    ],
    [
      {output: {...output, status: {...output.status, complete: view('uint32', 2)}}},
      /output.status.complete must have 1 rows/
    ],
    [
      {output: {...output, status: {...output.status, unresolvedCount: scalar()}}},
      /output.status.unresolvedCount/
    ]
  ];
  try {
    for (const [override, message] of refusals) {
      expect(() => addPointCloudTreeCrownsRecipe(graph, {...props, ...override})).toThrow(
        new RegExp(`^test-crowns .*${message.source}`)
      );
    }
    const result = addPointCloudTreeCrownsRecipe(graph, {
      ...props,
      spatialContext: {
        coordinateSpace: 'planar',
        metric: 'native',
        units: 'native',
        frame: {id: 'metres', kind: 'crs', unit: {name: 'metre', metersPerUnit: 1}}
      }
    });
    expect(result.outputs.trees.ids).toBe(output.trees.ids);
    expect(result.status.stages.map(stage => stage.stage)).toEqual([
      'canopy-domain',
      'summits',
      'watershed',
      'tree-table'
    ]);
  } finally {
    device.destroy();
  }
});
