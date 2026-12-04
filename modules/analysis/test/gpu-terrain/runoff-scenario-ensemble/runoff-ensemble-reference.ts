// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export type RunoffReferenceCheckpoint = {
  complete: number;
  depth: readonly number[];
  depthRemainder: readonly number[];
  validity: readonly number[];
};

/** A closed, level basin at rest with the same incoming and infiltrating rates in each live cell. */
export function getClosedBasinDepth(
  depth: number,
  interval: number,
  rainfall: number,
  infiltration: number
): number {
  return Math.max(0, depth + interval * (rainfall - infiltration));
}

/** Count the usable checkpoints by cell before measuring the fraction that exceed the threshold. */
export function foldRunoffCheckpoints(
  worlds: readonly RunoffReferenceCheckpoint[],
  cellCount: number,
  threshold: number
) {
  const accepted = worlds.filter(world => world.complete === 1);
  const usableThreshold = Number.isFinite(threshold) && threshold >= 0;
  const depthsByCell = Array.from({length: cellCount}, (_, cell) =>
    accepted
      .filter(world => world.validity[cell] !== 0)
      // Binary64 preserves the float32 corrections in these fixtures.
      .map(world => world.depth[cell] + world.depthRemainder[cell])
      .filter(depth => Number.isFinite(depth) && depth >= 0)
  );
  return {
    validCount: depthsByCell.map(depths => depths.length),
    validity: depthsByCell.map(depths => Number(usableThreshold && depths.length > 0)),
    exceedanceProbability: depthsByCell.map(depths =>
      usableThreshold && depths.length > 0
        ? Math.fround(depths.filter(depth => depth > threshold).length / depths.length)
        : NaN
    ),
    complete: Number(usableThreshold && accepted.length === worlds.length),
    invalidCount: worlds.length - accepted.length
  };
}
