// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it, vi} from 'vitest';
import type {
  RunInteractionResult,
  RunPointer
} from '../../../../../website/src/gpu/runs/interaction';

it('reads the raster column under the curtain after the canvas aspect changes', async () => {
  vi.doMock('../../../../../website/src/gpu/runs/define-run', () => ({
    defineOperationRun: (spec: unknown) => spec
  }));
  vi.doMock('@luma-contributors/analysis/raster-analysis', () => ({
    GPUImageSkySegmentation: vi.fn(),
    getGPURasterGuidedFilterParameterValues: vi.fn()
  }));
  try {
    const {default: run} = await import(
      '../../../../../website/src/gpu/runs/entries/raster-embeddings-flow/image-sky-segmentation'
    );
    const {interaction} = run as unknown as {
      interaction: {
        resolve(
          pointer: RunPointer,
          context: {
            world: {width: number; height: number};
            outputs: {skyline: Float32Array};
            peek: (output: Float32Array) => Float32Array;
          }
        ): RunInteractionResult;
      };
    };
    const skyline = Float32Array.from({length: 80}, (_, column) => column);
    const context = {
      world: {width: 1.6, height: 1},
      outputs: {skyline},
      peek: (output: Float32Array) => output
    };
    // On the resized 2:1 canvas the 16:10 raster spans canvas fractions [0.1, 0.9].
    const pointer = {unitX: 0.255, unitY: 0.5, x: 0.31, y: 0.5};
    expect(interaction.resolve(pointer, context)).toMatchObject({
      curtain: 0.31,
      readout: 'Skyline row 15.0 px'
    });
    expect(interaction.resolve({...pointer, unitX: 0.05, x: -0.1}, context).readout).toBe(
      'Input / sky probability'
    );
  } finally {
    vi.doUnmock('../../../../../website/src/gpu/runs/define-run');
    vi.doUnmock('@luma-contributors/analysis/raster-analysis');
  }
});
