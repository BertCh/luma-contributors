// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPU_SPLAT_FRAME_RECORD_RADIUS} from '../../../src/splat-analysis/operations/splat-frame-port';
import {GPU_SPLAT_FRAME_RECORD_STRIDE} from '../../../src/splat-analysis/operations/splat-limits';
import {compositeSplatPositionOnCPU, type SplatReferenceFrame} from '../reference/splat-reference';

/** Restricts each tile's CPU frame to the listed prefix before evaluating any pixel alpha. */
export function compositeCappedImageOnCPU(
  frame: SplatReferenceFrame,
  maximumTileSplats: number,
  minimumAlpha: number
) {
  const tileColumns = Math.ceil(frame.width / frame.tileSize);
  const tileFrames = new Map<number, SplatReferenceFrame>();
  return Array.from({length: frame.width * frame.height}, (_, pixel) => {
    const column = pixel % frame.width;
    const row = Math.floor(pixel / frame.width);
    const tile =
      Math.floor(row / frame.tileSize) * tileColumns + Math.floor(column / frame.tileSize);
    let tileFrame = tileFrames.get(tile);
    if (!tileFrame) {
      const first = frame.tileOffsets[tile];
      const end = Math.min(first + maximumTileSplats, frame.tileOffsets[tile + 1]);
      const retained = new Set(frame.sceneRows.subarray(first, end));
      const recordsFloat64 = frame.recordsFloat64.slice();
      for (let sceneRow = 0; sceneRow < frame.rowCount; sceneRow++) {
        if (!retained.has(sceneRow)) {
          recordsFloat64[sceneRow * GPU_SPLAT_FRAME_RECORD_STRIDE + GPU_SPLAT_FRAME_RECORD_RADIUS] =
            0;
        }
      }
      tileFrame = {...frame, recordsFloat64};
      tileFrames.set(tile, tileFrame);
    }
    return compositeSplatPositionOnCPU(tileFrame, [column + 0.5, row + 0.5], {
      minimumAlpha: Math.fround(minimumAlpha)
    });
  });
}

type WeightedVisit = {row: number; weight: number};

type ReferenceView = {
  pixels: readonly {contributions: readonly WeightedVisit[]}[];
  values: Float32Array | Uint32Array;
  validity?: Uint32Array;
  complete?: number;
};

type ReferenceSelection =
  | {mode: 'feature'; query: Float32Array; minimumSimilarity: number}
  | {mode: 'mask'; logitThreshold: number; minimumMaskVote: number};

/** Float64 gather-and-reduce oracle. Inputs are camera-ordered weights from a CPU compositor. */
export function computeSplatFeatureLiftingReference(
  rowCount: number,
  views: readonly ReferenceView[],
  selection: ReferenceSelection
) {
  const width = selection.mode === 'feature' ? selection.query.length : 1;
  const observations = Array.from(
    {length: rowCount},
    (): {weight: number; vector: number[]}[] => []
  );
  for (const view of views) {
    if (view.complete !== undefined && view.complete !== 1) continue;
    for (const [pixel, {contributions}] of view.pixels.entries()) {
      if (view.validity?.[pixel] === 0) continue;
      const vector = Array.from(view.values.subarray(pixel * width, (pixel + 1) * width));
      if (vector.some(value => !Number.isFinite(value))) continue;
      if (selection.mode === 'feature' && vector.some(value => Math.abs(value) > 65536)) continue;
      if (selection.mode === 'mask') {
        vector[0] = Number(
          view.values instanceof Uint32Array
            ? vector[0] !== 0
            : vector[0] > Math.fround(selection.logitThreshold)
        );
      }
      for (const visit of contributions) {
        observations[visit.row].push({weight: visit.weight, vector});
      }
    }
  }
  const weightSum = observations.map(row => row.reduce((sum, visit) => sum + visit.weight, 0));
  const means = observations.map((row, rowIndex) =>
    Array.from(
      {length: width},
      (_, component) =>
        row.reduce((sum, visit) => sum + visit.weight * visit.vector[component], 0) /
        weightSum[rowIndex]
    )
  );
  const scores = means.map(vector => {
    if (selection.mode === 'mask') return vector[0];
    const query = Array.from(selection.query);
    if (query.some(value => !Number.isFinite(value) || Math.abs(value) > 65536)) return NaN;
    const dotProduct = vector.reduce((sum, value, component) => sum + value * query[component], 0);
    return dotProduct / (Math.hypot(...vector) * Math.hypot(...query));
  });
  const threshold = Math.fround(
    selection.mode === 'feature' ? selection.minimumSimilarity : selection.minimumMaskVote
  );
  return {
    weightSum,
    mean: selection.mode === 'feature' ? means.flat() : [],
    scores,
    labels: scores.map(score =>
      Number.isFinite(score) ? Number(Math.fround(score) >= threshold) : 0xffffffff
    ),
    validity: scores.map(score => Number(Number.isFinite(score)))
  };
}
