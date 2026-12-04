// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPURasterWindow,
  type GPURasterWindowOutput
} from '@luma-contributors/analysis/raster-analysis';
import type {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import type {GPURasterBufferBand} from '@luma.gl/graph/gpu-raster';
import type {NumericRasterData} from '@loaders.gl/core/loader-utils';

/** Publish decoded COG samples and validity into destinations allocated by the graph caller. */
export function addCogWindowToGraph<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  raster: NumericRasterData,
  output: GPURasterWindowOutput
): GPURasterWindow {
  const window = new GPURasterWindow({id, raster, output, window: {alphaBand: null}});
  graph.add(window);
  return window;
}

export function getCogBufferBand(window: GPURasterWindow, index: number): GPURasterBufferBand {
  const band = window.raster.bands[index];
  if (!band || band.storage.kind !== 'buffer')
    throw new Error(`${window.id}: expected a resident buffer for band ${index}`);
  // GPURasterWindow checks each scalar format against the caller's values view.
  return band as GPURasterBufferBand;
}
