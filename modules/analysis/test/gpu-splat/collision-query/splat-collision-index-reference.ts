// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  ellipsoid,
  getPairScore,
  MINIMUM_NORMAL_FLOAT32,
  referenceBatch,
  roundEllipsoid,
  type Ellipsoid,
  type SplatEllipsoid,
  type Vector3
} from './splat-collision-reference';

export const MISSING_SCENE_ID = 0xffffffff;
const UNIT_RADII: Vector3 = [1, 1, 1];

/** Exhaustive Float64 covariance solves. No tree, pruning bound, or GPU score ordering. */
export function referenceIndexedCollision(
  queries: readonly Ellipsoid[],
  splats: readonly SplatEllipsoid[],
  sigmaLevel: number,
  maximumCollisionCount: number,
  tolerance: number,
  sourceIds?: readonly number[]
) {
  const batch = referenceBatch(queries, splats, sigmaLevel, maximumCollisionCount, tolerance);
  const sigma = Math.fround(sigmaLevel);
  const nearestSourceIds = batch.rows.map(({validity, nearestMargin}, queryRow) => {
    if (!validity || nearestMargin === Infinity) return MISSING_SCENE_ID;
    const query = roundEllipsoid(queries[queryRow]);
    let best = Infinity;
    let bestRow = MISSING_SCENE_ID;
    for (const [sceneRow, splat] of splats.entries()) {
      if (splat.mask === 0) continue;
      const opacity = Math.fround(splat.opacity ?? 1);
      const scene = roundEllipsoid(splat);
      if (
        !(opacity >= 0 && opacity <= 1) ||
        !scene.position.every(Number.isFinite) ||
        !scene.radii.every(radius => Number.isFinite(radius) && radius > 0) ||
        !scene.rotation.every(Number.isFinite) ||
        scene.rotation.every(component => component === 0)
      ) {
        continue;
      }
      const [first, second, third] = scene.radii;
      const score = getPairScore(query, {
        ...scene,
        radii: [first * sigma, second * sigma, third * sigma]
      });
      // Match the documented underflow tie policy while comparing the unshifted scores.
      const rankedScore = score < MINIMUM_NORMAL_FLOAT32 ? 0 : score;
      if (rankedScore < best) {
        best = rankedScore;
        bestRow = sceneRow;
      }
    }
    return sourceIds?.[bestRow] ?? bestRow;
  });
  return {...batch, nearestSourceIds};
}

/** Exact sphere scores for the normal-score and subnormal-score ID cases. */
export function getCollisionScoreIdCases() {
  const pose = ellipsoid([0, 0, 0], UNIT_RADII);
  const sourceIds = [67, 23];
  return [
    {id: 'normal-score', displacement: 2 ** -28, score: 2 ** -58, expectedId: 23},
    {id: 'subnormal-score', displacement: 2 ** -63, score: 2 ** -128, expectedId: 67}
  ].map(({id, displacement, score, expectedId}) => ({
    id,
    pose,
    splats: [ellipsoid([displacement, 0, 0], UNIT_RADII), pose],
    sourceIds,
    score,
    expectedId
  }));
}

export const SPHERE_CERTIFICATION_SEPARATION = 2 + 440 * 2 ** -22;

/** Three nonempty 32-leaf subtrees plus a padded one, with an exact score tie across subtrees. */
export function getIndexedCollisionFixture() {
  const splats: SplatEllipsoid[] = Array.from({length: 70}, (_, row) =>
    ellipsoid([400 + 3 * row, 0, 0], [1, 1.5, 1])
  );
  splats[0] = ellipsoid([1, 0, 0], UNIT_RADII);
  splats[1] = {...ellipsoid([0, 0, 0], [0, 1, 1]), mask: 0};
  splats[2] = {...ellipsoid([0, 0, 0], UNIT_RADII), opacity: NaN};
  splats[3] = {...ellipsoid([0, 0, 0], UNIT_RADII), mask: 0};
  splats[32] = {...splats[0], mask: 7};
  splats[33] = ellipsoid([20, 0, 0], [2, 1, 1], [1, 0, 0, 1]);
  splats[34] = ellipsoid([40, 0, 0], UNIT_RADII);
  splats[64] = ellipsoid([170, 0, 0], [3.5, 3.5, 3.5]);
  splats[69] = ellipsoid([850, 0, 0], UNIT_RADII);
  const queries = [
    ellipsoid([0, 0, 0], UNIT_RADII),
    ellipsoid([42.00005, 0, 0], UNIT_RADII),
    ellipsoid([42.001, 0, 0], UNIT_RADII),
    ellipsoid([20, 1.25, 0], UNIT_RADII),
    ellipsoid([20, 0, 2.4], UNIT_RADII),
    ellipsoid([850, 0, 0], UNIT_RADII),
    ellipsoid([100, 0, 0], UNIT_RADII),
    ellipsoid([0, 0, 0], UNIT_RADII, [0, 0, 0, 0])
  ];
  const sourceIds = splats.map((_, row) => 900 + row);
  sourceIds[32] = 5;
  return {queries, splats, sourceIds};
}
