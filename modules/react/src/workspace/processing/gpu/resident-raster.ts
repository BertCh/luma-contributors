// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, CommandEncoder, Device} from '@luma.gl/core/api';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';

export type ResidentRasterStep =
  | {kind: 'fill'; passes: number; minimum: number}
  | {
      kind: 'focal';
      radius: number;
      statistic: 'Mean' | 'Median' | 'Minimum' | 'Maximum' | 'Range' | 'Standard deviation';
    };

export type ResidentRasterSetup = {
  grid: GPURasterMetadata;
  /** Fixed steps in data-flow order. Each consumes the preceding result. */
  steps: readonly ResidentRasterStep[];
};

export type ResidentRasterInput = {
  /** Borrowed row-major float32 STORAGE buffer. Nonfinite samples represent gaps. */
  values: Buffer;
};

export type ResidentRasterResult = {
  grid: GPURasterMetadata;
  /** The final float32 surface, ready for another analysis or a Deck layer. */
  values: Buffer;
  revision: number;
  isCurrent(): boolean;
  /** Keeps storage alive. Running the session again replaces its contents. */
  retain(): () => void;
};

export type ResidentRasterSession = {
  run(input: ResidentRasterInput): ResidentRasterResult;
  /** Submit the encoder before reusing or retiring the session. */
  encode(encoder: CommandEncoder, input: ResidentRasterInput): ResidentRasterResult;
  destroy(): void;
};

/**
 * Compile a reusable chain of square, clipped focal windows and simultaneous gap fills.
 * Each fill pass estimates missing centers with at least minimum finite adjacent samples.
 * Original cells stay unchanged. Focal windows omit gaps and preserve missing centers.
 * No host reads are scheduled. The caller owns the input and must keep it alive through submission.
 */
export async function createResidentRasterSession(
  device: Device,
  setup: ResidentRasterSetup
): Promise<ResidentRasterSession> {
  const {compileNeighborhood} = await import('./raster-neighborhood');
  return compileNeighborhood(device, setup);
}
