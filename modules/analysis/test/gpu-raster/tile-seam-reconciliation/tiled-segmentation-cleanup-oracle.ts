// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterPixelBounds} from '@luma.gl/graph/gpu-raster';
import {
  computeTopologyCleanupOracle,
  MISSING,
  type CleanupOracleInput
} from '../segmentation-topology-cleanup/segmentation-topology-cleanup-oracle';

export type EvidenceKind = 'neighbor-mask' | 'watershed-equivalence';

export type CleanedOracleTile = {
  pixelBounds: GPURasterPixelBounds;
  classes: readonly number[];
  instanceIds: readonly number[];
  validity: readonly number[];
  evidence: readonly number[];
};

/** Floods the actual global cell graph, independently of the seam-side index and GPU unions. */
export function computeTiledSegmentationOracle(
  input: CleanupOracleInput,
  tiles: readonly CleanedOracleTile[],
  evidenceKind: EvidenceKind
) {
  const {width, height} = input;
  const cellCount = width * height;
  const classes = Array<number>(cellCount).fill(MISSING);
  const instances = Array<number>(cellCount).fill(MISSING);
  const owners = Array<number>(cellCount).fill(-1);
  const localInstances = Array<number>(cellCount).fill(MISSING);
  const evidence = Array<number>(cellCount).fill(0);
  const minimumNormal = 2 ** -126;
  const originalCut = Math.fround(input.probabilityThreshold ?? 0.5);
  const persistence = Math.fround(input.persistenceThreshold ?? 0);
  const noData = Math.fround(input.noDataValue ?? NaN);
  const isProbability = (value: number) => value === 0 || (value >= minimumNormal && value <= 1);
  const settingsValid = isProbability(originalCut) && isProbability(persistence);
  const samples = input.probabilities.map(Math.fround);
  for (const [tileIndex, tile] of tiles.entries()) {
    const [left, top, right, bottom] = tile.pixelBounds;
    let local = 0;
    for (let row = top; row < bottom; row++) {
      for (let column = left; column < right; column++, local++) {
        const cell = row * width + column;
        if (
          !settingsValid ||
          !tile.validity[local] ||
          input.validity?.[cell] === 0 ||
          !isProbability(samples[cell]) ||
          samples[cell] === noData
        )
          continue;
        classes[cell] = tile.classes[local];
        localInstances[cell] = tile.instanceIds[local];
        owners[cell] = tileIndex;
        evidence[cell] = tile.evidence[local];
        if (classes[cell] === 0) instances[cell] = 0;
      }
    }
  }
  const edges = Array.from({length: cellCount}, () => [] as number[]);
  const isForeground = (cell: number) =>
    classes[cell] !== 0 &&
    classes[cell] !== MISSING &&
    localInstances[cell] !== 0 &&
    localInstances[cell] !== MISSING;
  for (let cell = 0; cell < cellCount; cell++) {
    if (!isForeground(cell)) continue;
    const neighbors = [
      [(cell % width) + 1 < width ? cell + 1 : cellCount, 1],
      [cell + width, 2]
    ];
    for (const [neighbor, directionBit] of neighbors) {
      if (neighbor >= cellCount || !isForeground(neighbor)) continue;
      const linked =
        owners[cell] === owners[neighbor]
          ? localInstances[cell] === localInstances[neighbor]
          : classes[cell] === classes[neighbor] &&
            (evidenceKind === 'neighbor-mask'
              ? (evidence[cell] & directionBit) !== 0
              : evidence[cell] !== MISSING && evidence[cell] === evidence[neighbor]);
      if (linked) {
        edges[cell].push(neighbor);
        edges[neighbor].push(cell);
      }
    }
  }
  for (let seed = 0; seed < cellCount; seed++) {
    if (!isForeground(seed) || instances[seed] !== MISSING) continue;
    const queue = [seed];
    instances[seed] = seed + 1;
    for (const cell of queue) {
      for (const neighbor of edges[cell]) {
        if (instances[neighbor] !== MISSING) continue;
        instances[neighbor] = seed + 1;
        queue.push(neighbor);
      }
    }
  }

  const cut = originalCut === 0 ? minimumNormal : originalCut;
  const cutWord = Float32Array.of(cut);
  const cutBits = new Uint32Array(cutWord.buffer);
  cutBits[0]--;
  const belowCut = cut === minimumNormal ? 0 : cutWord[0];
  const probabilities = samples.map((value, cell) => {
    if (instances[cell] === MISSING) return NaN;
    return classes[cell] === 0 ? Math.min(value, belowCut) : Math.max(value, cut);
  });
  return {
    reconciled: instances,
    ...computeTopologyCleanupOracle({
      ...input,
      probabilities,
      classes,
      instances,
      instanceCount: cellCount,
      probabilityThreshold: cut,
      noDataValue: undefined
    })
  };
}

export function makeFourTileScene(evidenceKind: EvidenceKind, openBlockedEdge = false) {
  const width = 6;
  const height = 6;
  const bounds: GPURasterPixelBounds[] = [
    [3, 3, 6, 6],
    [0, 0, 3, 3],
    [0, 3, 3, 6],
    [3, 0, 6, 3]
  ];
  const ring = [7, 8, 9, 10, 13, 16, 19, 22, 25, 26, 27, 28];
  const hole = [14, 15, 20, 21];
  const classes = Array<number>(36).fill(0);
  const instances = Array<number>(36).fill(0);
  const probabilities = Array<number>(36).fill(0);
  const expectedInstances = Array<number>(36).fill(0);
  for (const cell of ring) {
    classes[cell] = 7;
    instances[cell] = 8;
    expectedInstances[cell] = 8;
    probabilities[cell] = 0.625;
  }
  for (const cell of hole) {
    expectedInstances[cell] = 8;
    probabilities[cell] = 0.375;
  }
  for (const cell of [2, 3]) {
    classes[cell] = 7;
    instances[cell] = openBlockedEdge ? 3 : cell + 1;
    expectedInstances[cell] = instances[cell];
    probabilities[cell] = 0.875;
  }
  const evidence = Array<number>(36).fill(evidenceKind === 'neighbor-mask' ? 0 : MISSING);
  if (evidenceKind === 'neighbor-mask') {
    // The four links around the central hole, and an independently controlled top border edge.
    evidence[8] = 1;
    evidence[13] = 2;
    evidence[16] = 2;
    evidence[26] = 1;
    if (openBlockedEdge) evidence[2] = 1;
  } else {
    for (const cell of ring) evidence[cell] = 0;
    evidence[2] = 90;
    evidence[3] = openBlockedEdge ? 90 : 91;
  }
  const monolithic: CleanupOracleInput = {
    width,
    height,
    classes,
    instances,
    probabilities,
    instanceCount: 8,
    persistenceThreshold: 0.375
  };
  const local = bounds.map((pixelBounds, tileIndex) => {
    const [left, top, right, bottom] = pixelBounds;
    const cells = Array.from(
      {length: 9},
      (_, index) => (top + Math.floor(index / 3)) * width + left + (index % 3)
    );
    const input: CleanupOracleInput = {
      ...monolithic,
      width: right - left,
      height: bottom - top,
      instanceCount: 9,
      classes: cells.map(cell => classes[cell]),
      probabilities: cells.map(cell => probabilities[cell]),
      instances: cells.map(cell =>
        ring.includes(cell) ? [9, 2, 7, 5][tileIndex] : Number(cell === 2 || cell === 3)
      )
    };
    return {pixelBounds, input, evidence: cells.map(cell => evidence[cell])};
  });
  return {monolithic, local, hole, ring, expectedInstances};
}

/** A global adjacency rule removes the bridge after its two tile pieces have reconciled. */
export function makeBlockedBridgeScene() {
  const monolithic: CleanupOracleInput = {
    width: 5,
    height: 2,
    probabilities: [0, 0, 0.875, 0, 0, 0.75, 0.75, 0.625, 0.75, 0.75],
    classes: [0, 0, 9, 0, 0, 4, 4, 4, 4, 4],
    instances: [0, 0, 3, 0, 0, 6, 6, 6, 6, 6],
    instanceCount: 6,
    rules: [{name: 'class boundary', firstClass: 4, secondClass: 9}]
  };
  const bounds: GPURasterPixelBounds[] = [
    [0, 0, 5, 1],
    [0, 1, 3, 2],
    [3, 1, 5, 2]
  ];
  const local = bounds.map((pixelBounds, tileIndex) => {
    const [left, top, right] = pixelBounds;
    const start = top * monolithic.width + left;
    const end = top * monolithic.width + right;
    const classes = monolithic.classes.slice(start, end);
    const input: CleanupOracleInput = {
      ...monolithic,
      width: right - left,
      height: 1,
      classes,
      instances: classes.map(value => Number(value !== 0)),
      instanceCount: 1,
      probabilities: monolithic.probabilities.slice(start, end)
    };
    const evidence = Array<number>(end - start).fill(0);
    if (tileIndex === 1) evidence[2] = 1;
    return {pixelBounds, input, evidence};
  });
  return {monolithic, local, expectedInstances: [0, 0, 3, 0, 0, 6, 6, 0, 0, 0]};
}

export function makeMissingObservationScene(leftWidth: 2 | 3) {
  const width = leftWidth + 2;
  const input: CleanupOracleInput = {
    width,
    height: 1,
    classes: Array<number>(width).fill(4),
    instances: Array<number>(width).fill(1),
    probabilities: Array<number>(width).fill(0.75),
    validity: leftWidth === 2 ? [1, 0, 1, 1] : [1, 0, 1, 1, 1],
    instanceCount: 1
  };
  const bounds: GPURasterPixelBounds[] = [
    [0, 0, leftWidth, 1],
    [leftWidth, 0, width, 1]
  ];
  const local = bounds.map(pixelBounds => {
    const [start, , end] = pixelBounds;
    const tileInput: CleanupOracleInput = {
      ...input,
      width: end - start,
      classes: input.classes.slice(start, end),
      instances: input.instances.slice(start, end),
      probabilities: input.probabilities.slice(start, end),
      validity: undefined
    };
    const evidence = Array<number>(end - start).fill(0);
    if (start === 0) evidence[evidence.length - 1] = 1;
    return {pixelBounds, input: tileInput, evidence};
  });
  const expectedInstances = leftWidth === 2 ? [1, MISSING, 3, 3] : [1, MISSING, 3, 3, 3];
  return {input, local, expectedInstances};
}

export function makeMixedClassScene() {
  const input: CleanupOracleInput = {
    width: 4,
    height: 1,
    classes: [4, 9, 4, 0],
    instances: [1, 1, 1, 0],
    probabilities: [0.75, 0.75, 0.75, 0],
    instanceCount: 1
  };
  const bounds: GPURasterPixelBounds[] = [
    [0, 0, 3, 1],
    [3, 0, 4, 1]
  ];
  const local = bounds.map(pixelBounds => {
    const [start, , end] = pixelBounds;
    const tileInput: CleanupOracleInput = {
      ...input,
      width: end - start,
      classes: input.classes.slice(start, end),
      instances: input.instances.slice(start, end),
      probabilities: input.probabilities.slice(start, end)
    };
    return {pixelBounds, input: tileInput, evidence: Array<number>(end - start).fill(0)};
  });
  return {input, local, expectedInstances: [1, 1, 1, 0]};
}
