// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// Opt-in timing comparison: yarn test-benchmarks. The equality checks also run in
// gpu-cell-cover-scanline.spec.ts.
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  createScanlineComparisonScenes,
  expectSameRun,
  runCover,
  type Run
} from './gpu-cell-cover-scanline-fixtures';

it('GPUCellCover scanline A/B: diagonal strip and scattered multipolygon', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rows: string[] = [];
  for (const {label, features, options} of createScanlineComparisonScenes()) {
    const results: Record<string, Run> = {};
    for (const enumeration of ['bounds', 'scanline', 'auto'] as const) {
      let best: Run | undefined;
      // Three runs, the best kept: the first compiles pipelines and warms the buffers.
      for (let attempt = 0; attempt < 3; attempt++) {
        const run = await runCover(device, features, {
          ...options,
          candidateEnumeration: enumeration
        });
        if (!best || run.milliseconds < best.milliseconds) {
          best = run;
        }
      }
      results[enumeration] = best!;
    }
    const {bounds, scanline, auto} = results;
    if (bounds.candidateOverflow === 0) {
      expectSameRun(scanline, bounds, `${label} scanline`);
      expectSameRun(auto, bounds, `${label} auto`);
    }
    rows.push(
      `${label}: bounds ${bounds.candidateCount} candidates ${bounds.milliseconds.toFixed(1)} ms` +
        `${bounds.candidateOverflow ? ' (overflow)' : ''}; scanline ${scanline.candidateCount} ` +
        `candidates ${scanline.milliseconds.toFixed(1)} ms; auto ${auto.candidateCount} ` +
        `candidates ${auto.milliseconds.toFixed(1)} ms; cells ${scanline.total}`
    );
  }
  // eslint-disable-next-line no-console
  console.log(`GPUCellCover scanline A/B (wall clock, best of 3):\n${rows.join('\n')}`);
  expect(rows.length).toBe(5);
});
