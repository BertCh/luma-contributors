// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {warpRasterMaskReference} from '../mask-warp/raster-mask-warp-reference';

export const MISSING_INSTANCE = 0xffffffff;
export const LARGE_INSTANCE = 0xfe123457;

export type MaskAssociationFrame = Parameters<typeof warpRasterMaskReference>[0] & {
  source: Uint32Array;
  current: Uint32Array;
  currentValidity?: Uint32Array;
  currentComplete?: number;
  previousInstanceIds: Uint32Array;
  currentInstanceIds: Uint32Array;
};

/** Enumerates literal pixel sets for every ID and scores them by set intersection and union. */
export function associateMaskReference(frame: MaskAssociationFrame) {
  const warp = warpRasterMaskReference(frame);
  const bothObserved = warp.values.flatMap((_, pixel) =>
    warp.validity[pixel] !== 0 &&
    frame.currentValidity?.[pixel] !== 0 &&
    frame.current[pixel] !== MISSING_INSTANCE
      ? [pixel]
      : []
  );
  function countInvalidDictionaryRows(ids: Uint32Array): number {
    const paddingStart = ids.indexOf(MISSING_INSTANCE);
    return ids.filter(
      (id, row) =>
        id !== MISSING_INSTANCE &&
        (id === 0 || (paddingStart !== -1 && row > paddingStart) || (row > 0 && id <= ids[row - 1]))
    ).length;
  }
  const dictionaries = [frame.previousInstanceIds, frame.currentInstanceIds] as const;
  const pixels = [warp.values, frame.current] as const;
  const badDictionaryRows = dictionaries.reduce(
    (count, ids) => count + countInvalidDictionaryRows(ids),
    0
  );
  const certificatesComplete = [
    frame.inputComplete,
    frame.flowComplete,
    frame.currentComplete
  ].every(value => (value ?? 1) === 1);
  const badPixels =
    badDictionaryRows === 0 && certificatesComplete
      ? bothObserved.filter(pixel =>
          dictionaries.some((ids, side) => {
            const id = pixels[side][pixel];
            return id !== 0 && !ids.includes(id);
          })
        ).length
      : 0;
  const invalidCount = badDictionaryRows + badPixels;
  const complete = Number(certificatesComplete && invalidCount === 0);

  const sets = dictionaries.map((ids, side) =>
    Array.from(
      ids,
      id =>
        new Set(
          id === MISSING_INSTANCE ? [] : bothObserved.filter(pixel => pixels[side][pixel] === id)
        )
    )
  );
  const rankings = sets.map((sideSets, side) =>
    sideSets.map(own => {
      const edges = sets[1 - side].map((opposite, row) => {
        const intersection = [...own].filter(pixel => opposite.has(pixel)).length;
        const union = new Set([...own, ...opposite]).size;
        return {row, score: union === 0 ? 0 : intersection / union};
      });
      const bestScore = Math.max(...edges.map(edge => edge.score));
      return edges.filter(edge => edge.score > 0 && edge.score === bestScore);
    })
  );
  const results = dictionaries.map((ids, side) => {
    const rows = Array.from(ids, (id, row) => {
      const choices = rankings[side][row];
      const reciprocal = choices.length === 1 ? rankings[1 - side][choices[0].row] : [];
      if (!complete) return {id: MISSING_INSTANCE, score: NaN, status: 3};
      if (id === MISSING_INSTANCE) return {id: MISSING_INSTANCE, score: NaN, status: 4};
      if (choices.length === 0) return {id: MISSING_INSTANCE, score: NaN, status: 0};
      if (reciprocal.length !== 1 || reciprocal[0].row !== row) {
        return {id: MISSING_INSTANCE, score: NaN, status: 2};
      }
      return {id: dictionaries[1 - side][choices[0].row], score: choices[0].score, status: 1};
    });
    return {
      matchedInstanceIds: rows.map(row => row.id),
      intersectionOverUnion: rows.map(row => row.score),
      associationStatus: rows.map(row => row.status)
    };
  });
  return {warp, previous: results[0], current: results[1], complete, invalidCount};
}

export function crossedMaskFrame(): MaskAssociationFrame {
  const horizontal = new Float32Array(14);
  horizontal[1] = 1;
  horizontal[2] = -1;
  horizontal[12] = 2;
  return {
    grid: {width: 7, height: 2},
    source: Uint32Array.of(
      LARGE_INSTANCE,
      7,
      LARGE_INSTANCE,
      7,
      0,
      LARGE_INSTANCE,
      7,
      0,
      7,
      LARGE_INSTANCE,
      LARGE_INSTANCE,
      0,
      7,
      17
    ),
    horizontal,
    vertical: new Float32Array(14),
    visibility: Uint32Array.of(1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1),
    sampling: 'nearest',
    current: Uint32Array.of(2, 2, 1, 1, 2, 0, 2, 0, 1, MISSING_INSTANCE, 2, 5, 1, 0),
    currentValidity: Uint32Array.of(1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1),
    previousInstanceIds: Uint32Array.of(7, 17, LARGE_INSTANCE, MISSING_INSTANCE),
    currentInstanceIds: Uint32Array.of(1, 2, 5)
  };
}

export function splitMaskFrame(): MaskAssociationFrame {
  const frame = crossedMaskFrame();
  return {
    ...frame,
    source: Uint32Array.of(
      LARGE_INSTANCE,
      LARGE_INSTANCE,
      LARGE_INSTANCE,
      LARGE_INSTANCE,
      LARGE_INSTANCE,
      LARGE_INSTANCE,
      0,
      0,
      0,
      7,
      17,
      17,
      0,
      0
    ),
    horizontal: new Float32Array(14),
    visibility: new Uint32Array(14).fill(1),
    current: Uint32Array.of(1, 1, 2, 2, 2, 0, 2, 2, 2, 5, 5, 5, 0, 0),
    currentValidity: new Uint32Array(14).fill(1)
  };
}

/** Converts two synthetic recipe label rasters and their dictionaries at the caller boundary. */
export function segmentationLabelHandoffFrame(): MaskAssociationFrame {
  const segmentationBackground = 0xffffffff;
  const previousLabels = Uint32Array.of(0, 0, segmentationBackground, 2, 0, segmentationBackground);
  const currentLabels = Uint32Array.of(4, segmentationBackground, 4, 0, 4, 4);
  const previousRoots = Uint32Array.of(0, 2, MISSING_INSTANCE);
  const currentRoots = Uint32Array.of(0, 4, MISSING_INSTANCE);
  const encodeRoot = (root: number) => root + 1;
  const encodeLabels = (labels: Uint32Array) =>
    labels.map(root => (root === segmentationBackground ? 0 : encodeRoot(root)));
  const encodeDictionary = (roots: Uint32Array) =>
    roots.map(root => (root === MISSING_INSTANCE ? MISSING_INSTANCE : encodeRoot(root)));
  return {
    grid: {width: previousLabels.length, height: 1},
    source: encodeLabels(previousLabels),
    sourceValidity: Uint32Array.of(1, 1, 1, 1, 0, 1),
    current: encodeLabels(currentLabels),
    currentValidity: Uint32Array.of(1, 1, 1, 1, 1, 0),
    horizontal: new Float32Array(previousLabels.length),
    vertical: new Float32Array(previousLabels.length),
    visibility: new Uint32Array(previousLabels.length).fill(1),
    sampling: 'nearest',
    previousInstanceIds: encodeDictionary(previousRoots),
    currentInstanceIds: encodeDictionary(currentRoots)
  };
}

/** Two unequal ratios separated by one integer cross-product unit, beyond uint32 products. */
export function closeAssociationScoresFrame(): MaskAssociationFrame {
  const intersection = 65536;
  const pixelCount = 4 * intersection + 4;
  const source = new Uint32Array(pixelCount).fill(101, 0, 2 * intersection + 1);
  const current = new Uint32Array(pixelCount);
  current.fill(11, 0, intersection);
  current.fill(31, intersection, 2 * intersection + 1);
  current.fill(11, 2 * intersection + 1, 3 * intersection + 1);
  current.fill(31, 3 * intersection + 1);
  return {
    grid: {width: 4, height: intersection + 1},
    source,
    horizontal: new Float32Array(pixelCount),
    vertical: new Float32Array(pixelCount),
    visibility: new Uint32Array(pixelCount).fill(1),
    sampling: 'nearest',
    current,
    previousInstanceIds: Uint32Array.of(101),
    currentInstanceIds: Uint32Array.of(11, 31)
  };
}

/** One previous instance split into 1 and 65,536 pixels, with the same union for either candidate. */
export function wideAssociationProductsFrame(): MaskAssociationFrame {
  const pixelCount = 65537;
  const current = new Uint32Array(pixelCount).fill(31);
  current[0] = 11;
  return {
    grid: {width: pixelCount, height: 1},
    source: new Uint32Array(pixelCount).fill(101),
    horizontal: new Float32Array(pixelCount),
    vertical: new Float32Array(pixelCount),
    visibility: new Uint32Array(pixelCount).fill(1),
    sampling: 'nearest',
    current,
    previousInstanceIds: Uint32Array.of(101),
    currentInstanceIds: Uint32Array.of(11, 31)
  };
}
