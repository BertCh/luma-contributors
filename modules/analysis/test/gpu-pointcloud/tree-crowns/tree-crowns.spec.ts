// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it, vi} from 'vitest';
import {
  addPointCloudTreeCrownsRecipe,
  getGPUPointCloudTreeCrownsParameterValues
} from '../../../src/gpu-terrain/tree-crowns/index';
import {makeSpatialFixture, readFloats, readIntegers} from '../../spatial-test-utils';
import {submitGraph} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  computeCrownPlot,
  CROWN_GRID,
  CROWN_SETTINGS,
  makeCrownPlot,
  makeHeightCutoffPlot,
  makeIndentedPlateauPlot,
  makeVerticalCrownPlot,
  MISSING_CROWN,
  type CrownPlot
} from './tree-crown-reference';

const POISON = 777;
const OFFSET = 4;

function makeCrownFixture(
  device: Device,
  plot: CrownPlot,
  capacity: number,
  rowDirection: 'north' | 'south' = 'south',
  maximumSteps?: number,
  fixture = makeSpatialFixture(device)
) {
  try {
    return compileCrownFixture(device, fixture, plot, capacity, rowDirection, maximumSteps);
  } catch (error) {
    fixture.destroy();
    throw error;
  }
}

function compileCrownFixture(
  device: Device,
  fixture: ReturnType<typeof makeSpatialFixture>,
  plot: CrownPlot,
  capacity: number,
  rowDirection: 'north' | 'south',
  maximumSteps?: number
) {
  const unsigned = (length: number) =>
    fixture.view('uint32', new Uint32Array(length).fill(POISON), OFFSET);
  const treeColumn = <Format extends 'float32' | 'float32x3' | 'uint32'>(format: Format) => {
    const wordsPerRow = format === 'float32x3' ? 3 : 1;
    const wordCount = Math.max(capacity, 1) * wordsPerRow;
    const data = format === 'uint32' ? new Uint32Array(wordCount) : new Float32Array(wordCount);
    data.fill(POISON);
    const backing = fixture.view(format, data, capacity > 0 ? wordsPerRow * OFFSET : 0);
    if (capacity > 0) return backing;
    return {
      buffer: backing.buffer,
      view: fixture.graph.createDataView(backing.view.buffer, {
        format,
        byteOffset: backing.buffer.byteLength,
        length: 0
      })
    };
  };
  const pointsLength = plot.classifications.length;
  const rasterLength = plot.grid.width * plot.grid.height;
  const crownLabels = unsigned(rasterLength);
  const crownValidity = unsigned(rasterLength);
  const pointLabels = unsigned(pointsLength);
  const pointValidity = unsigned(pointsLength);
  const ids = treeColumn('uint32');
  const positions = treeColumn('float32x3');
  const cellCount = treeColumn('uint32');
  const pointCount = treeColumn('uint32');
  const maximum = treeColumn('float32');
  const count = unsigned(1);
  const requiredCount = unsigned(1);
  const overflow = unsigned(1);
  const code = unsigned(1);
  const radiusClamped = unsigned(1);
  const converged = unsigned(1);
  const iterationLimitReached = unsigned(1);
  const complete = unsigned(1);
  const parameters = fixture.view(
    'float32',
    getGPUPointCloudTreeCrownsParameterValues(CROWN_SETTINGS),
    OFFSET
  );
  const groundClass = fixture.view('uint32', Uint32Array.of(2), OFFSET);
  const recipe = addPointCloudTreeCrownsRecipe(fixture.graph, {
    positions: fixture.view('float32x3', plot.positions, 12).view,
    classifications: fixture.view('uint32', plot.classifications, OFFSET).view,
    grid: {...plot.grid, rowDirection},
    parameters: parameters.view,
    groundClass: groundClass.view,
    maximumSteps,
    output: {
      crowns: {labels: crownLabels.view, validity: crownValidity.view},
      points: {labels: pointLabels.view, validity: pointValidity.view},
      trees: {
        ids: ids.view,
        positions: positions.view,
        cellCount: cellCount.view,
        pointCount: pointCount.view,
        maximum: maximum.view,
        status: {count: count.view, requiredCount: requiredCount.view, overflow: overflow.view}
      },
      status: {
        code: code.view,
        radiusClamped: radiusClamped.view,
        converged: converged.view,
        iterationLimitReached: iterationLimitReached.view,
        complete: complete.view
      }
    }
  });
  const compiled = fixture.graph.compile();
  return {
    run: () => submitGraph(device, compiled, undefined),
    writeParameters: (values: Float32Array) => parameters.buffer.write(values, OFFSET),
    writeGroundClass: (value: number) => groundClass.buffer.write(Uint32Array.of(value), OFFSET),
    checkBudget() {
      expect(compiled.preflight.nodes.length).toBeLessThanOrEqual(recipe.estimatedCommandNodeCount);
    },
    async check(
      expected: ReturnType<typeof computeCrownPlot>,
      settingsCode = 0,
      radiusWasClamped = 0
    ) {
      const read = (port: typeof crownLabels) => readIntegers(port.buffer, OFFSET);
      const validity = (labels: readonly number[]) =>
        labels.map(label => Number(label !== MISSING_CROWN));
      const labels = await read(crownLabels);
      expect(labels).toEqual(expected.crowns);
      expect(await read(crownValidity)).toEqual(validity(expected.crowns));
      expect(await read(pointLabels)).toEqual(expected.points);
      expect(await read(pointValidity)).toEqual(validity(expected.points));
      const activeTrees = expected.trees.slice(0, capacity);
      const wasTruncated = expected.trees.length > capacity;
      const treeCount = await read(count);
      expect(treeCount).toEqual([activeTrees.length]);
      expect(await read(requiredCount)).toEqual([expected.trees.length]);
      expect(await read(overflow)).toEqual([Number(wasTruncated)]);
      expect(await read(code)).toEqual([settingsCode]);
      expect(await read(radiusClamped)).toEqual([radiusWasClamped]);
      expect(await read(converged)).toEqual([Number(expected.converged)]);
      expect(await read(iterationLimitReached)).toEqual([Number(!expected.converged)]);
      expect(await read(complete)).toEqual([
        Number(settingsCode === 0 && radiusWasClamped === 0 && !wasTruncated && expected.converged)
      ]);
      const treeIds = (await read(ids)).slice(0, treeCount[0]);
      expect(treeIds).toEqual(activeTrees.map(tree => tree.id));
      expect((await read(cellCount)).slice(0, activeTrees.length)).toEqual(
        activeTrees.map(tree => tree.cellCount)
      );
      expect((await read(pointCount)).slice(0, activeTrees.length)).toEqual(
        activeTrees.map(tree => tree.pointCount)
      );
      expect((await readFloats(maximum.buffer, OFFSET)).slice(0, activeTrees.length)).toEqual(
        activeTrees.map(tree => tree.maximum)
      );
      const actualPositions = await readFloats(positions.buffer, 12);
      activeTrees
        .flatMap(tree => tree.position)
        .forEach((expectedValue, index) => {
          expect(Number.isFinite(actualPositions[index])).toBe(true);
          expect(Math.abs(actualPositions[index] - expectedValue)).toBeLessThanOrEqual(0.000002);
        });
      return {labels, treeIds, positions: actualPositions.slice(0, treeCount[0] * 3)};
    },
    async checkUnusedTail() {
      expect((await readIntegers(ids.buffer, OFFSET)).at(-1)).toBe(POISON);
      expect((await readIntegers(pointCount.buffer, OFFSET)).at(-1)).toBe(POISON);
      expect((await readFloats(positions.buffer, 12)).slice(-3)).toEqual([POISON, POISON, POISON]);
    },
    destroy() {
      compiled.destroy();
      fixture.destroy();
    }
  };
}

it('labels raster and original point rows and recomputes the tree table on parameter replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const plot = makeCrownPlot(false);
  const fixture = makeCrownFixture(device, plot, 3);
  try {
    fixture.checkBudget();
    const expected = computeCrownPlot(plot);
    fixture.run();
    const comparison = await fixture.check(expected);
    if (import.meta.env['VITE_COMPARE_TREE_CROWNS_LIDR'] === '1') {
      console.log(
        ['CROWNCHAIN_LIDR_V1', comparison.labels, comparison.treeIds, comparison.positions].join(
          '|'
        )
      );
    }
    await fixture.checkUnusedTail();

    const highCutoff = {...CROWN_SETTINGS, minimumHeight: 20};
    const empty = computeCrownPlot(plot, 'south', highCutoff);
    fixture.writeParameters(Float32Array.of(2, 1.25, NaN));
    fixture.run();
    await fixture.check(empty, 1);

    const minimumDrop = {...CROWN_SETTINGS, minimumDrop: 0.25};
    fixture.writeParameters(getGPUPointCloudTreeCrownsParameterValues(minimumDrop));
    fixture.run();
    const shortCrown = computeCrownPlot(plot, 'south', minimumDrop);
    expect(shortCrown.trees.map(tree => tree.id)).toEqual([25]);
    await fixture.check(shortCrown);

    fixture.writeParameters(getGPUPointCloudTreeCrownsParameterValues(highCutoff));
    fixture.run();
    await fixture.check(empty);

    const wideRadius = {...CROWN_SETTINGS, radius: 30};
    fixture.writeParameters(getGPUPointCloudTreeCrownsParameterValues(wideRadius));
    fixture.run();
    await fixture.check(computeCrownPlot(plot, 'south', {...wideRadius, radius: 16}), 0, 1);

    fixture.writeParameters(getGPUPointCloudTreeCrownsParameterValues(CROWN_SETTINGS));
    fixture.run();
    await fixture.check(expected);
    await fixture.checkUnusedTail();
  } finally {
    fixture.destroy();
  }
});

it('retains both disc-local seeds on one connected indented plateau', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const plot = makeIndentedPlateauPlot();
  const fixture = makeCrownFixture(device, plot, 2);
  try {
    fixture.run();
    await fixture.check(computeCrownPlot(plot));
  } finally {
    fixture.destroy();
  }
});

it('admits the rounded inclusive height cutoff and masks a float32 overflow cell', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const plot = makeHeightCutoffPlot();
  const fixture = makeCrownFixture(device, plot, 1);
  try {
    fixture.run();
    await fixture.check(computeCrownPlot(plot));
  } finally {
    fixture.destroy();
  }
});

it('smooths and floods north–south on a two-metre grid and replays the shared ground class', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const plot = makeVerticalCrownPlot();
  const settings = {...CROWN_SETTINGS, radius: 2.5};
  const fixture = makeCrownFixture(device, plot, 1);
  try {
    fixture.writeParameters(getGPUPointCloudTreeCrownsParameterValues(settings));
    for (const groundClass of [2, 8, 2]) {
      fixture.writeGroundClass(groundClass);
      fixture.run();
      await fixture.check(computeCrownPlot(plot, 'south', settings, undefined, groundClass));
    }
  } finally {
    fixture.destroy();
  }
});

it.each([
  'construction',
  'compilation'
])('releases imported buffers after a %s failure', async failure => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const spatialFixture = makeSpatialFixture(device);
  const viewSpy = vi.spyOn(spatialFixture, 'view');
  const compileSpy =
    failure === 'compilation'
      ? vi.spyOn(spatialFixture.graph, 'compile').mockImplementation(() => {
          throw new Error('crown fixture compilation failed');
        })
      : undefined;
  const capacity = failure === 'construction' ? CROWN_GRID.width * CROWN_GRID.height + 1 : 2;
  let ownedFixture: ReturnType<typeof makeCrownFixture> | undefined;
  try {
    expect(() => {
      ownedFixture = makeCrownFixture(
        device,
        makeCrownPlot(false),
        capacity,
        'south',
        undefined,
        spatialFixture
      );
    }).toThrow(
      failure === 'construction' ? /output.trees.ids.length/ : /crown fixture compilation failed/
    );
    expect(viewSpy.mock.results.length).toBeGreaterThan(0);
    for (const result of viewSpy.mock.results) {
      expect(result.type === 'return' && result.value.buffer.destroyed).toBe(true);
    }
  } finally {
    ownedFixture?.destroy();
    viewSpy.mockRestore();
    compileSpy?.mockRestore();
  }
});

it('keeps both marker labels through table overflow on a competitive saddle with northward rows', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const plot = makeCrownPlot(true, true);
  const fixture = makeCrownFixture(device, plot, 1, 'north');
  try {
    const settings = {...CROWN_SETTINGS, radius: 1.5};
    fixture.writeParameters(getGPUPointCloudTreeCrownsParameterValues(settings));
    fixture.run();
    await fixture.check(computeCrownPlot(plot, 'north', settings));
  } finally {
    fixture.destroy();
  }
});

it('publishes labels and count diagnostics with zero-capacity tree columns at their buffer ends', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const plot = makeCrownPlot(false);
  const expected = computeCrownPlot(plot);
  expect(expected.trees.map(tree => tree.id)).toEqual([18, 25]);
  const fixture = makeCrownFixture(device, plot, 0);
  try {
    fixture.run();
    // The common check reads both label domains and expects count 0, requiredCount 2 and overflow 1.
    await fixture.check(expected);
  } finally {
    fixture.destroy();
  }
});

it('publishes only markers and their assigned points when the flood budget is exhausted', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const plot = makeCrownPlot(true);
  const fixture = makeCrownFixture(device, plot, 2, 'south', 1);
  try {
    fixture.run();
    await fixture.check(computeCrownPlot(plot, 'south', CROWN_SETTINGS, 1));
  } finally {
    fixture.destroy();
  }
});
