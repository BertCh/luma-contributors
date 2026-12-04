// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  computeFootprintReference,
  rotationScene,
  uniformSlice,
  type FootprintScene
} from './particle-footprint-reference';

export const MISSING_ORIGIN_REGION = 0xffffffff;

export type OriginRegionLabels = {
  regionCount: number;
  values: Uint32Array;
  validity?: Uint32Array;
  noDataValue?: number;
};

/** Classify endpoints from the binary64 oracle. Use hand-derived expectations at float32 faces. */
export function computeFootprintOriginReference(scene: FootprintScene, labels: OriginRegionLabels) {
  const {regionCount, values, validity, noDataValue} = labels;
  const {release} = scene;
  const particleCount =
    release.kind === 'cells' ? release.receptorCells.length : release.particleCount;
  const transitionCounts = new Array<number>(regionCount ** 2).fill(0);
  const originRegionId = new Array<number>(particleCount).fill(MISSING_ORIGIN_REGION);
  let unknownCount = 0;
  let outOfDomainCount = 0;
  const labelAt = (cell: number) => {
    const value = values[cell];
    return value < regionCount && value !== noDataValue && validity?.[cell] !== 0
      ? value
      : MISSING_ORIGIN_REGION;
  };
  const {status} = computeFootprintReference(scene, (particle, seed, endpoint) => {
    if (endpoint === 'outside') {
      outOfDomainCount++;
      return;
    }
    const origin = endpoint === 'unknown' ? MISSING_ORIGIN_REGION : labelAt(endpoint);
    originRegionId[particle] = origin;
    const releaseLabel = labelAt(seed);
    if (releaseLabel === MISSING_ORIGIN_REGION || origin === MISSING_ORIGIN_REGION) {
      unknownCount++;
    } else {
      transitionCounts[releaseLabel * regionCount + origin]++;
    }
  });
  return {
    transitionCounts,
    originRegionId,
    status: {
      unknownCount,
      outOfDomainCount,
      complete: Number(status.complete === 1 && unknownCount === 0)
    }
  };
}

/** A one-step displacement of exactly two cells to the left, with mixed label and exit cases. */
export function constantFlowOriginScene(): {scene: FootprintScene; labels: OriginRegionLabels} {
  const width = 12;
  const scene: FootprintScene = {
    width,
    height: 1,
    velocitySlices: [uniformSlice(width, 1, 2)],
    maximumSteps: 1,
    timeStep: 1,
    release: {kind: 'cells', receptorCells: Uint32Array.of(4, 4, 5, 6, 0, 1, 3, 8, 9, 10, 11, 12)}
  };
  const validity = new Uint32Array(width).fill(1);
  validity[7] = 0;
  const labels = {
    regionCount: 4,
    values: Uint32Array.of(0, 77, 0, 2, 1, 0, MISSING_ORIGIN_REGION, 1, 3, 2, 2, 0),
    validity,
    noDataValue: 3
  };
  return {scene, labels};
}

/** The analytic ten-tick circle ends at (16.266..., 8.503...), in cell (16, 8). */
export function rotatingOriginScene(): {scene: FootprintScene; labels: OriginRegionLabels} {
  const scene = rotationScene();
  const values = new Uint32Array(scene.width * scene.height).fill(2);
  values[16 * scene.width + 24] = 1;
  values[8 * scene.width + 16] = 0;
  return {scene, labels: {regionCount: 3, values}};
}
