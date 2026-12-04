// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {getNullTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {
  getLivingAtlasFrame,
  isSameLivingAtlasFrame
} from '../../../../examples/deck/spatial-analysis-showcase/src/scenes/living-atlas/living-atlas-data';
import {createLivingAtlasStages} from '../../../../examples/deck/spatial-analysis-showcase/src/scenes/living-atlas/living-atlas-graph';
import scene from '../../../../examples/deck/spatial-analysis-showcase/src/scenes/living-atlas/living-atlas.scene';
import {SpatialAnalysisResources} from '../../../../examples/deck/spatial-analysis-shared/resources';
import {
  EDGE_VIEWPORT,
  getLivingAtlasBundleOracle,
  getLivingAtlasOracle,
  REPLAY_VIEWPORTS
} from './living-atlas-oracle';

it('declares the display-only toggle and an accessible description and controls for each step', () => {
  expect(scene.options.find(option => option.id === 'showStraightRoutes')).toMatchObject({
    kind: 'toggle',
    apply: 'param',
    default: false
  });
  expect(scene.story.map(step => step.controls)).toEqual([
    ['replayCamera'],
    [],
    [],
    ['showStraightRoutes', 'replayCamera']
  ]);
  for (const step of scene.story) {
    expect((step.textAlternative ?? '').trim().length).toBeGreaterThanOrEqual(24);
  }
});

it('validates the caller-owned four-word history layout at construction', async () => {
  const device = await getNullTestDevice();
  const resources = new SpatialAnalysisResources(device, 'living-atlas-construction-test');
  try {
    const tooShort = resources.createBuffer('too-short', 48);
    const copyOnly = resources.track(device.createBuffer({byteLength: 64, usage: Buffer.COPY_DST}));
    const history = resources.createBuffer('history', new Uint32Array(16));
    expect(() => createLivingAtlasStages(resources, tooShort)).toThrow(
      'living-atlas history byteLength must be 64 bytes (four uint32 words per label)'
    );
    expect(() => createLivingAtlasStages(resources, copyOnly)).toThrow(
      'living-atlas history usage must include Buffer.STORAGE'
    );
    expect(() => createLivingAtlasStages(resources, history)).not.toThrow();
  } finally {
    resources.destroy();
  }
});

it('projects a fixed slot order and detects identical inputs on a stationary map', () => {
  const frames = REPLAY_VIEWPORTS.map(getLivingAtlasFrame);
  const reference = getLivingAtlasOracle([0, 1, 2, 3]);
  expect(frames.map(frame => frame.targetFeatureCount)).toEqual([3, 6, 3, 3]);
  for (const [index, frame] of frames.entries()) {
    expect(Array.from(frame.mask)).toEqual(reference[index].inputs.map(input => input.mask));
    const expectedAnchors = reference[index].inputs.flatMap(input => input.anchor);
    expect(frame.anchors).toHaveLength(expectedAnchors.length);
    frame.anchors.forEach((anchor, word) => {
      expect(Number.isFinite(anchor)).toBe(true);
      expect(Math.abs(anchor - expectedAnchors[word])).toBeLessThan(0.001);
    });
  }
  expect(isSameLivingAtlasFrame(undefined, frames[0])).toBe(false);
  expect(isSameLivingAtlasFrame(frames[0], frames[3])).toBe(true);
  expect(isSameLivingAtlasFrame(frames[0], frames[1])).toBe(false);
  expect(isSameLivingAtlasFrame(frames[0], frames[2])).toBe(false);
  expect(isSameLivingAtlasFrame(frames[1], getLivingAtlasFrame(REPLAY_VIEWPORTS[1]))).toBe(true);
  expect(isSameLivingAtlasFrame(frames[0], {...frames[0], targetFeatureCount: 6})).toBe(false);
  const changedObstacles = frames[0].obstacleBoxes.slice();
  changedObstacles[0] -= 1;
  expect(isSameLivingAtlasFrame(frames[0], {...frames[0], obstacleBoxes: changedObstacles})).toBe(
    false
  );
});

it('keeps inward edge candidates and blocks just the outward footprints', () => {
  const frame = getLivingAtlasFrame(EDGE_VIEWPORT);
  expect(Array.from(frame.anchors)).toEqual([760, 240, 40, 240, 726, 90, 0, 0]);
  expect(Array.from(frame.mask)).toEqual([1, 1, 1, 0]);
  const obstacles = Array.from(frame.obstacleBoxes);
  // Market's right box spans x = 766 to 834. Quay's left box spans x = −34 to 34.
  expect(obstacles.slice(0, 4)).toEqual([833.9375, 239, 834, 241]);
  expect(obstacles.slice(4, 8)).toEqual([-34, 239, -33.9375, 241]);
  expect(obstacles.slice(8, 12)).toEqual([0, -2, 1, -1]);
});

it('distinguishes a retained Quay label from fresh placement and checks compact building IDs', () => {
  const [overview, detail, pan, returned] = getLivingAtlasOracle([0, 1, 2, 3]);
  const [freshDetail] = getLivingAtlasOracle([1]);
  // Right boxes overlap at overview scale. Quay's left box clears Market, which is east of Quay.
  // At detail scale the right boxes clear each other; only the warm solve keeps Quay on the left.
  expect(overview.choices).toEqual([4, 5, 4, 4]);
  expect(detail.choices).toEqual([4, 5, 0xffffffff, 0xffffffff]);
  expect(freshDetail.choices).toEqual([4, 4, 0xffffffff, 0xffffffff]);
  expect(detail.historyWords.slice(4, 8)).toEqual([6, 1, 2 ** 24, 1]);
  expect(detail.historyWords.slice(8)).toEqual(new Array(8).fill(0));
  expect(pan.stableLabelIds).toEqual([407, 103, 251]);
  expect(returned.stableLabelIds).toEqual([407, 103, 811, 251]);
  expect(overview.stableBuildingIds).toEqual([34, 61, 47]);
  expect(detail.stableBuildingIds).toEqual([82, 34, 61, 47, 25, 96]);
  expect(returned.stableBuildingIds).toEqual(overview.stableBuildingIds);
});

it('pins both terminals while the CPU bundle moves interior controls', () => {
  const bundled = getLivingAtlasBundleOracle().paths;
  const straight = getLivingAtlasBundleOracle(0).paths;
  expect(Array.from(bundled.slice(0, 2))).toEqual([-26, -4]);
  expect(Array.from(bundled.slice(14, 16))).toEqual([24, 4]);
  expect(Array.from(bundled.slice(-2))).toEqual([26, 9]);
  expect(Array.from(bundled).every(Number.isFinite)).toBe(true);
  expect(
    Math.max(...bundled.map((value, word) => Math.abs(value - straight[word])))
  ).toBeGreaterThan(0.1);
});
