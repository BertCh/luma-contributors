// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it, vi} from 'vitest';
import {GPUAreaOfApplicability} from '../../../src/gpu-spatial-analysis/spatial-validation/gpu-area-of-applicability';
import {GPUConformalPredictionIntervals} from '../../../src/gpu-spatial-analysis/spatial-validation/gpu-conformal-prediction-intervals';
import {GPUTrackSimilaritySearch} from '../../../src/gpu-spatial-analysis/track-similarity/gpu-track-similarity-search';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';

it.each([1, 256, 257])('skips the first gather of identity-key producers (%i rows)', rows => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  let serial = 0;
  const view = <Format extends 'float32' | 'float32x2' | 'uint32' | 'uint32x2'>(
    format: Format,
    length: number
  ) => createTransientView(graph, `view-${serial++}`, format, length);
  try {
    const trainingRows = Math.max(2, rows);
    const applicability = new GPUAreaOfApplicability({
      id: 'area',
      training: view('float32', trainingRows),
      query: view('float32', 1),
      predictorCount: 1,
      mask: view('uint32', trainingRows),
      output: {
        trainDissimilarity: view('float32', trainingRows),
        queryDissimilarity: view('float32', 1),
        applicable: view('uint32', 1),
        summary: view('float32', 6),
        status: view('uint32', 1)
      }
    });
    const conformal = new GPUConformalPredictionIntervals({
      id: 'conformal',
      calibration: {
        observations: view('float32', rows),
        predictions: view('float32', rows),
        mask: view('uint32', rows)
      },
      query: {predictions: view('float32', 1)},
      parameters: view('float32', 4),
      output: {
        intervals: view('float32', 2),
        status: view('uint32', 1),
        calibrationCount: view('uint32', 1)
      }
    });
    const track = (pairs: number, id: string) =>
      new GPUTrackSimilaritySearch({
        id,
        metric: 'hausdorff',
        linesA: {
          kind: 'lines',
          positions: view('float32x2', 2),
          lineOffsets: view('uint32', 2)
        },
        pairA: view('uint32', pairs),
        pairB: view('uint32', pairs),
        threshold: view('float32', 1),
        topK: 1,
        output: {
          matched: view('uint32', pairs),
          distance: view('float32', pairs),
          lowerBound: view('float32', pairs),
          status: view('uint32', pairs),
          topKIndices: view('uint32', 1),
          topKSummary: view('uint32x2', 1)
        }
      });
    for (const [contributor, prefix, secondGather] of [
      [applicability, 'area-sort', false],
      [conformal, 'conformal-sort', true],
      [track(rows, 'track'), 'track-top-k-sort', true]
    ] as const) {
      const ids = contributor.getCommandNodes(graph).map(node => node.id);
      expect(ids.some(id => id.startsWith(`${prefix}-pass-0-sort`))).toBe(true);
      expect(ids.some(id => id.startsWith(`${prefix}-pass-0-gather`))).toBe(false);
      expect(ids.some(id => id.startsWith(`${prefix}-pass-1-gather`))).toBe(secondGather);
    }
    if (rows === 1) {
      const allocation = vi.spyOn(graph, 'createTransientBuffer');
      const nodes = track(0, 'empty-track').getCommandNodes(graph);
      expect(nodes.some(node => node.id.startsWith('empty-track-top-k-sort'))).toBe(false);
      expect(
        allocation.mock.calls.some(
          ([descriptor]) => descriptor.id === 'empty-track-top-k-sort-pass-0-gathered-keys'
        )
      ).toBe(false);
      allocation.mockRestore();
    }
  } finally {
    device.destroy();
  }
});
