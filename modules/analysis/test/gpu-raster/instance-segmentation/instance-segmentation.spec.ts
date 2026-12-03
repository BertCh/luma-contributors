// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {createTransientView} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {RecipeBuilder} from '../../../src/gpu-spatial-analysis/recipes/recipe-utils';
import {
  addInstanceSegmentationRecipe,
  getGPUInstanceSegmentationParameterValues
} from '../../../src/raster-analysis/instance-segmentation/index';
import {
  addInstanceComponentScores,
  addInstanceLineage,
  addInstanceMosaicTile,
  addInstancePromptMask,
  addInstancePromptOverlap,
  fillInstanceSegmentationView
} from '../../../src/raster-analysis/instance-segmentation/instance-segmentation-kernels';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {submitGraph} from '../../utils/gpu-contributor-test-utils';
import {createRasterTimeSeriesHarness} from '../raster-time-series/raster-time-series-test-utils';
import {
  createInstanceRecipeFixture,
  getReferenceFixtureTiles
} from './instance-segmentation-fixture';
import {instanceSegmentationReference} from './instance-segmentation-reference';

type Fixture = ReturnType<typeof createInstanceRecipeFixture>;

async function expectOracle(
  fixture: Fixture,
  expected: ReturnType<typeof instanceSegmentationReference>,
  polygonCapacity: number
) {
  const {read} = fixture;
  expect(await read('labels')).toEqual(expected.labels);
  expect(await read('lineage.instanceIds')).toEqual(expected.instanceIds);
  expect(await read('lineage.validity')).toEqual(expected.validity);
  expect(await read('lineage.ownership')).toEqual(expected.ownership);
  expect(await read('lineage.scores')).toEqual(expected.scores);
  const retained = expected.polygons.slice(0, polygonCapacity);
  const overflow = Number(retained.length < expected.polygons.length);
  expect(await read('polygons.status.count')).toEqual([retained.length]);
  expect(await read('polygons.status.requiredCount')).toEqual([expected.polygons.length]);
  expect(await read('polygons.status.overflow')).toEqual([overflow]);
  expect(await read('polygons.status.complete')).toEqual([1 - overflow]);
  expect((await read('polygons.polygonClassValue')).slice(0, retained.length)).toEqual(
    retained.map(polygon => polygon.classValue)
  );
  expect((await read('polygons.sourceFeatureRows')).slice(0, retained.length)).toEqual(
    retained.map(polygon => polygon.sourceRow)
  );
  expect((await read('polygons.scores')).slice(0, retained.length)).toEqual(
    retained.map(polygon => polygon.score)
  );
  const actualAreas = await read('polygons.polygonArea');
  for (const [index, polygon] of retained.entries()) {
    expect(Number.isFinite(actualAreas[index])).toBe(true);
    expect(actualAreas[index]).toBeCloseTo(polygon.area, 5);
  }
  const ringOffsets = [0];
  const polygonOffsets = [0];
  const positions: number[] = [];
  for (const polygon of retained) {
    for (const ring of polygon.rings) {
      for (const position of ring.positions) positions.push(...position);
      ringOffsets.push(positions.length / 2);
    }
    polygonOffsets.push(ringOffsets.length - 1);
  }
  expect(await read('polygons.status.vertexCount')).toEqual([positions.length / 2]);
  expect(await read('polygons.status.ringCount')).toEqual([ringOffsets.length - 1]);
  expect((await read('polygons.ringOffsets')).slice(0, ringOffsets.length)).toEqual(ringOffsets);
  expect((await read('polygons.polygonOffsets')).slice(0, polygonOffsets.length)).toEqual(
    polygonOffsets
  );
  const actualPositions = (await read('polygons.positions')).slice(0, positions.length);
  expect(actualPositions).toHaveLength(positions.length);
  for (const [index, coordinate] of positions.entries()) {
    expect(Number.isFinite(actualPositions[index])).toBe(true);
    expect(actualPositions[index]).toBeCloseTo(coordinate, 5);
  }
}

it('polygonizes a seam-spanning point and detector mask and replays threshold and detector changes', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const polygonCapacity = 1;
  const fixture = createInstanceRecipeFixture(device, polygonCapacity);
  const {graph, props, read} = fixture;
  let compiled: ReturnType<typeof graph.compile> | undefined;
  const reference = (threshold: number, detectorCount = 1, foreground = true) =>
    instanceSegmentationReference(
      props.grid,
      getReferenceFixtureTiles(detectorCount, foreground),
      threshold,
      props.localOrigin
    );
  try {
    const result = addInstanceSegmentationRecipe(graph, props);
    compiled = graph.compile();
    expect(compiled.preflight.nodes.length).toBeLessThanOrEqual(result.estimatedCommandNodeCount);

    submitGraph(device, compiled);
    const joined = reference(0.5);
    // Six cells per tile, one shared cell, determinant -6.5 on the common grid.
    expect(
      joined.polygons.map(({classValue, cellCount, area}) => [classValue, cellCount, area])
    ).toEqual([[0, 11, 71.5]]);
    await expectOracle(fixture, joined, polygonCapacity);
    expect(await read('labeling.invalidCount')).toEqual([0]);
    expect(await read('deduplication.complete')).toEqual([1]);
    expect(await read('complete')).toEqual([1]);

    fixture.setThresholds(1);
    submitGraph(device, compiled);
    // Exact overlap IoU 1 must fail a strict > 1 comparison. Capacity then drops polygon row 1.
    const separated = reference(1);
    expect(separated.polygons.map(polygon => polygon.classValue)).toEqual([0, 2]);
    await expectOracle(fixture, separated, polygonCapacity);
    expect(await read('deduplication.complete')).toEqual([1]);
    expect(await read('complete')).toEqual([0]);

    fixture.setThresholds(0.5);
    fixture.setDetectorCount(0, 1);
    submitGraph(device, compiled);
    await expectOracle(fixture, reference(0.5, 0), polygonCapacity);
    expect(await read('labeling.invalidCount')).toEqual([0]);
    expect(await read('labeling.complete')).toEqual([0]);
    expect(await read('complete')).toEqual([0]);

    fixture.setDetectorCount(2);
    submitGraph(device, compiled);
    // The formerly ignored tail is now active, and its negative left edge invalidates that prompt.
    await expectOracle(fixture, joined, polygonCapacity);
    expect(await read('labeling.invalidCount')).toEqual([1]);
    expect(await read('complete')).toEqual([0]);

    fixture.setDetectorCount(1);
    fixture.setDetectorComplete(false);
    submitGraph(device, compiled);
    await expectOracle(fixture, joined, polygonCapacity);
    expect(await read('labeling.invalidCount')).toEqual([0]);
    expect(await read('complete')).toEqual([0]);

    fixture.setDetectorComplete(true);
    fixture.setRawMaskThreshold(0x80000001);
    submitGraph(device, compiled);
    // The raw negative subnormal bypasses the host packer. It must clear the certificate.
    await expectOracle(fixture, reference(0.5, 1, false), polygonCapacity);
    expect(await read('labeling.complete')).toEqual([0]);
    expect(await read('complete')).toEqual([0]);

    fixture.setThresholds(0.5, 1);
    submitGraph(device, compiled);
    // GELU(1) < 1. A legitimate empty result must overwrite the earlier masks and status.
    await expectOracle(fixture, reference(0.5, 1, false), polygonCapacity);
    expect(await read('labeling.invalidCount')).toEqual([0]);
    expect(await read('complete')).toEqual([1]);
  } finally {
    compiled?.destroy();
    fixture.destroy();
  }
});

it('publishes a partial mosaic when the cross-tile pair capacity is exhausted', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createInstanceRecipeFixture(device);
  const {graph, props, read} = fixture;
  let compiled: ReturnType<typeof graph.compile> | undefined;
  try {
    addInstanceSegmentationRecipe(graph, {...props, pairCapacity: 0});
    compiled = graph.compile();
    submitGraph(device, compiled);
    const retained = instanceSegmentationReference(
      props.grid,
      getReferenceFixtureTiles(),
      1,
      props.localOrigin
    );
    await expectOracle(fixture, retained, 2);
    expect(await read('labeling.complete')).toEqual([1]);
    expect(await read('deduplication.candidateOverflow')).toEqual([1]);
    expect(await read('deduplication.complete')).toEqual([0]);
    expect(await read('polygons.status.complete')).toEqual([1]);
    expect(await read('complete')).toEqual([0]);
  } finally {
    compiled?.destroy();
    fixture.destroy();
  }
});

it('publishes the first deduplication round and clears exhaustion on a no-edge replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createInstanceRecipeFixture(device);
  const {graph, props, read} = fixture;
  let compiled: ReturnType<typeof graph.compile> | undefined;
  const reference = (threshold: number) =>
    instanceSegmentationReference(
      props.grid,
      getReferenceFixtureTiles(),
      threshold,
      props.localOrigin
    );
  try {
    addInstanceSegmentationRecipe(graph, {...props, maximumIterations: 1});
    compiled = graph.compile();
    submitGraph(device, compiled);
    await expectOracle(fixture, reference(0.5), 2);
    expect(await read('deduplication.iterationCount')).toEqual([1]);
    expect(await read('deduplication.iterationLimitReached')).toEqual([1]);
    expect(await read('deduplication.converged')).toEqual([0]);
    expect(await read('complete')).toEqual([0]);

    fixture.setThresholds(1);
    submitGraph(device, compiled);
    await expectOracle(fixture, reference(1), 2);
    expect(await read('deduplication.iterationCount')).toEqual([0]);
    expect(await read('deduplication.iterationLimitReached')).toEqual([0]);
    expect(await read('deduplication.converged')).toEqual([1]);
    expect(await read('complete')).toEqual([1]);
  } finally {
    compiled?.destroy();
    fixture.destroy();
  }
});

it('reduces the signed float scores of all live members to the component maximum', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createRasterTimeSeriesHarness(device);
  try {
    const builder = new RecipeBuilder(harness.graph);
    const roots = harness.integers([0, 0, 2, 3, 3, 5]);
    const area = harness.integers([2, 2, 0, 3, 3, 0]);
    const scores = harness.floats([-0.875, -0.25, 1, -0.375, 0.5, NaN]);
    const componentKeys = createTransientView(harness.graph, 'component-keys', 'uint32', 6);
    const componentScores = harness.output('componentScores', 'float32', 6);
    addInstanceComponentScores(
      builder,
      'signed-score-test',
      roots,
      area,
      scores,
      componentKeys,
      componentScores
    );
    const actual = await harness.run([]);
    expect(actual['componentScores']).toEqual([
      Math.max(-0.875, -0.25),
      NaN,
      NaN,
      Math.max(-0.375, 0.5),
      NaN,
      NaN
    ]);
  } finally {
    harness.destroy();
  }
});

it('chooses later higher scores and associates suppressed prompts by overlap and ID', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createRasterTimeSeriesHarness(device);
  const {graph} = harness;
  const grid = {
    width: 6,
    height: 1,
    affine: [1, 0, 0, 0, -1, 0],
    pixelInterpretation: 'area'
  } as const;
  const tiles = [
    {
      width: 5,
      height: 1,
      columnOffset: 0,
      rowOffset: 0,
      firstPrompt: 0,
      promptCount: 5,
      prompts: [
        {logits: [1, 1, 0, 0, 0], score: 0.25},
        {logits: [0, 1, 1, 0, 0], score: 0.75},
        {logits: [0, 0, 1, 1, 1], score: 0.75},
        {logits: [0, 1, 1, 1, 1], score: 0.125},
        {logits: [0, 1, 1, 0, 0], score: 0.125}
      ]
    },
    {
      width: 4,
      height: 1,
      columnOffset: 2,
      rowOffset: 0,
      firstPrompt: 5,
      promptCount: 2,
      prompts: [
        {logits: [1, 0, 1, 0], score: 0.875},
        {logits: [0, 1, 0, 0], score: 0.75}
      ]
    }
  ];
  const promptCount = 7;
  const background = 0xffffffff;
  try {
    const builder = new RecipeBuilder(graph);
    const parameters = harness.floats(
      Array.from(
        getGPUInstanceSegmentationParameterValues({
          intersectionOverUnionThreshold: 1
        })
      )
    );
    const decoded = harness.integers([1]);
    const promptScores = createTransientView(
      graph,
      'adapter-prompt-scores',
      'float32',
      promptCount
    );
    const invalidCount = createTransientView(graph, 'adapter-invalid-count', 'uint32', 1);
    fillInstanceSegmentationView(builder, 'adapter-clear-invalid-count', invalidCount, '0u');
    const painted = tiles.map((tile, tileIndex) => {
      const tileId = `adapter-tile-${tileIndex}`;
      const labels = harness.output(tileId, 'uint32', tile.width);
      const coverage = createTransientView(graph, `${tileId}-coverage`, 'uint32', tile.width);
      fillInstanceSegmentationView(builder, `${tileId}-clear-labels`, labels, '0xffffffffu');
      fillInstanceSegmentationView(builder, `${tileId}-clear-coverage`, coverage, '0u');
      for (const [localPrompt, {logits, score}] of tile.prompts.entries()) {
        addInstancePromptMask(builder, `${tileId}-prompt-${localPrompt}`, {
          firstPrompt: tile.firstPrompt,
          localPrompt,
          decoded,
          logits: harness.floats(logits),
          score: harness.floats([score]),
          promptScores,
          labels,
          coverage,
          parameters,
          invalidCount
        });
      }
      return {labels, coverage};
    });
    // IoU 1 excludes all pairs. These counts are from the tile labels asserted below.
    const roots = harness.integers([0, 1, 2, 3, 4, 5, 6]);
    const area = harness.integers([1, 2, 2, 0, 0, 2, 1]);
    const componentKeys = createTransientView(
      graph,
      'adapter-component-keys',
      'uint32',
      promptCount
    );
    const componentScores = createTransientView(
      graph,
      'adapter-component-scores',
      'float32',
      promptCount
    );
    addInstanceComponentScores(
      builder,
      'adapter-components',
      roots,
      area,
      promptScores,
      componentKeys,
      componentScores
    );

    const labels = harness.output('mosaic', 'uint32', grid.width);
    fillInstanceSegmentationView(builder, 'adapter-clear-mosaic', labels, '0xffffffffu');
    for (const [tileIndex, tile] of tiles.entries()) {
      addInstanceMosaicTile(
        builder,
        `adapter-mosaic-${tileIndex}`,
        tile,
        grid.width,
        painted[tileIndex].labels,
        roots,
        componentScores,
        labels
      );
    }
    const overlaps = createTransientView(graph, 'adapter-overlaps', 'uint32', promptCount ** 2);
    fillInstanceSegmentationView(builder, 'adapter-clear-overlaps', overlaps, '0u');
    for (const [tileIndex, tile] of tiles.entries()) {
      addInstancePromptOverlap(
        builder,
        `adapter-overlap-${tileIndex}`,
        tile,
        grid.width,
        painted[tileIndex].coverage,
        area,
        labels,
        overlaps
      );
    }
    addInstanceLineage(builder, 'adapter-lineage', roots, area, promptScores, overlaps, {
      instanceIds: harness.output('instanceIds', 'uint32', promptCount),
      scores: harness.output('scores', 'float32', promptCount),
      validity: harness.output('validity', 'uint32', promptCount),
      ownership: harness.output('ownership', 'uint32', promptCount)
    });

    const actual = await harness.run([]);
    const expected = instanceSegmentationReference(
      grid,
      tiles.map(tile => ({
        ...tile,
        prompts: tile.prompts.map(({logits, score}) => ({
          bits: logits.map(logit => logit > 0),
          score
        }))
      })),
      1
    );
    expect(actual['adapter-tile-0']).toEqual([0, 1, 1, 2, 2]);
    expect(actual['adapter-tile-1']).toEqual([0, 1, 0, background]);
    expect(expected.labels).toEqual([0, 1, 5, 2, 5, background]);
    expect(expected.instanceIds).toEqual([0, 1, 2, 5, 1, 5, 6]);
    expect(expected.ownership).toEqual([1, 1, 1, 0, 0, 1, 1]);
    expect(actual['mosaic']).toEqual(expected.labels);
    expect(actual['instanceIds']).toEqual(expected.instanceIds);
    expect(actual['scores']).toEqual(expected.scores);
    expect(actual['validity']).toEqual(expected.validity);
    expect(actual['ownership']).toEqual(expected.ownership);
  } finally {
    harness.destroy();
  }
});
