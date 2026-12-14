// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer} from '@luma.gl/core';
import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {RunBuffer, RunFormat} from '../../../../website/src/gpu/runs/define-run';

export const CHART_RECTANGLE = [0.125, 0.25, 0.625, 0.5] as const;
export const WORLD = {width: 8, height: 2};

// Padded bounds [-0.5, 10.5]: four bins have interior edges 2.25, 5 and 7.75.
// The two 5s go in the third bin. The tallest bins have two samples each.
export const EDGE_SAMPLES = [0, 5, 5, 10, 10, NaN, Infinity];
export const EDGE_BINS = Float32Array.of(0.5, 0, 1, 1);
export const EDGE_SUMMARY = {mean: 6, greaterCount: 4, sampleCount: 5};
export const EDGE_GLYPHS = [
  {shape: 'line', from: [1, 0.5], to: [5, 0.5]},
  {shape: 'line', from: [37 / 11, 0.5], to: [37 / 11, 1], dashed: true},
  {shape: 'line', from: [3, 0.5], to: [3, 1.06]}
] as const;

// Slots 1–31 for four rows and Philox key [1, 0], purpose 0x4b4e4f58, using 18 swap-or-not rounds.
// Frozen from independent 64-bit integer Philox products and (roundKey - row) mod 4 pairings,
// then counting the sole close time pair across the spatial edges (0, 1) and (0, 2).
export const KNOX_SEEDED_COUNTS = [
  0, 0, 0, 1, 0, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 0, 1, 0, 1, 1, 0, 0, 0, 0, 1, 0, 0, 1, 0, 1, 0
] as const;

export function wrapRunBuffer<Format extends RunFormat>(
  id: string,
  {view, buffer}: {view: GraphDataView<Format>; buffer: Buffer}
): RunBuffer<Format> {
  return {
    id,
    view,
    buffer,
    length: view.length,
    format: view.format,
    write: data => buffer.write(data)
  };
}
