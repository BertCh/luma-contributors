// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {polygonizeMaskOnCPU} from '../mask-polygons/mask-polygons-oracle';

const BACKGROUND = 0xffffffff;

export type ReferencePrompt = {bits: readonly boolean[]; score: number} | null;
export type ReferenceTile = {
  width: number;
  height: number;
  columnOffset: number;
  rowOffset: number;
  prompts: readonly ReferencePrompt[];
};

/** Sparse observed-cell sets, explicit IoU edges and a queue for connected components. */
export function instanceSegmentationReference(
  grid: GPURasterMetadata,
  tiles: readonly ReferenceTile[],
  threshold: number,
  localOrigin?: readonly [number, number]
) {
  const packedThreshold = Math.fround(threshold);
  const prompts = tiles.flatMap(tile => [...tile.prompts]);
  const members = prompts.map(() => new Set<number>());
  const covered = prompts.map(() => new Set<number>());
  const placed = tiles.map((tile, tileIndex) => {
    const firstPrompt = tiles
      .slice(0, tileIndex)
      .reduce((count, other) => count + other.prompts.length, 0);
    const observed = new Map<number, number>();
    for (let row = 0; row < tile.height; row++) {
      for (let column = 0; column < tile.width; column++) {
        const localCell = row * tile.width + column;
        const commonCell = (row + tile.rowOffset) * grid.width + tile.columnOffset + column;
        const claimants = tile.prompts
          .map((prompt, slot) => ({prompt, slot}))
          .filter(entry => entry.prompt?.bits[localCell])
          .sort(
            (left, right) => right.prompt!.score - left.prompt!.score || left.slot - right.slot
          );
        for (const {slot} of claimants) covered[firstPrompt + slot].add(commonCell);
        const [winner] = claimants;
        const promptRow = winner === undefined ? BACKGROUND : firstPrompt + winner.slot;
        observed.set(commonCell, promptRow);
        if (promptRow !== BACKGROUND) members[promptRow].add(commonCell);
      }
    }
    return {firstPrompt, observed, promptCount: tile.prompts.length};
  });

  const edges: number[][] = prompts.map(() => []);
  for (const [leftIndex, left] of placed.entries()) {
    for (const right of placed.slice(leftIndex + 1)) {
      const overlap = [...left.observed.keys()].filter(cell => right.observed.has(cell));
      for (
        let leftSlot = left.firstPrompt;
        leftSlot < left.firstPrompt + left.promptCount;
        leftSlot++
      ) {
        for (
          let rightSlot = right.firstPrompt;
          rightSlot < right.firstPrompt + right.promptCount;
          rightSlot++
        ) {
          const intersection = overlap.filter(
            cell => members[leftSlot].has(cell) && members[rightSlot].has(cell)
          );
          const union = overlap.filter(
            cell => members[leftSlot].has(cell) || members[rightSlot].has(cell)
          );
          if (intersection.length > 0 && intersection.length / union.length > packedThreshold) {
            edges[leftSlot].push(rightSlot);
            edges[rightSlot].push(leftSlot);
          }
        }
      }
    }
  }

  const instanceIds = prompts.map(() => BACKGROUND);
  const componentScores = new Map<number, number>();
  for (const [root, cells] of members.entries()) {
    if (cells.size === 0 || instanceIds[root] !== BACKGROUND) continue;
    const pending = [root];
    instanceIds[root] = root;
    for (const member of pending) {
      for (const neighbor of edges[member]) {
        if (instanceIds[neighbor] !== BACKGROUND) continue;
        instanceIds[neighbor] = root;
        pending.push(neighbor);
      }
    }
    componentScores.set(root, Math.max(...pending.map(member => prompts[member]!.score)));
  }
  const candidates = Array.from({length: grid.width * grid.height}, () => new Set<number>());
  for (const [prompt, cells] of members.entries()) {
    for (const cell of cells) candidates[cell].add(instanceIds[prompt]);
  }
  const labels = candidates.map(
    roots =>
      [...roots].sort(
        (left, right) => componentScores.get(right)! - componentScores.get(left)! || left - right
      )[0] ?? BACKGROUND
  );
  for (const [prompt, cells] of covered.entries()) {
    if (instanceIds[prompt] !== BACKGROUND) continue;
    const overlaps = new Map<number, number>();
    for (const cell of cells) {
      const root = labels[cell];
      if (root !== BACKGROUND) overlaps.set(root, (overlaps.get(root) ?? 0) + 1);
    }
    const ranked = [...overlaps].sort(
      ([leftRoot, leftCount], [rightRoot, rightCount]) =>
        rightCount - leftCount || leftRoot - rightRoot
    );
    instanceIds[prompt] = ranked[0]?.[0] ?? BACKGROUND;
  }
  return {
    labels,
    instanceIds,
    scores: prompts.map(prompt => prompt?.score ?? NaN),
    validity: instanceIds.map(root => Number(root !== BACKGROUND)),
    ownership: members.map(cells => Number(cells.size > 0)),
    polygons: polygonizeMaskOnCPU({grid, values: labels, localOrigin}).map(polygon => ({
      ...polygon,
      score: componentScores.get(polygon.classValue)!
    }))
  };
}
