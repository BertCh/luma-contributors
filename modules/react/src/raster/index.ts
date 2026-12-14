// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

'use client';

import {type PipelineOptions, usePipeline} from '../core/analysis';
import {rasterAnalysisPipeline} from './pipeline';
import {getRasterSetup, type RasterRecipe, type RasterInput} from './recipe';

export {createRasterAnalysisSession, rasterAnalysisPipeline} from './pipeline';
export {
  getRasterSetup,
  type RasterRecipe,
  type RasterInput,
  type RasterResult,
  type RasterSetup,
  type RasterStatistic,
  type RasterStep
} from './recipe';

export type RasterAnalysisOptions = RasterRecipe & RasterInput & PipelineOptions;

/** Run the complete raster chain as one graph and publish only the final band. */
export function useRasterAnalysis(options: RasterAnalysisOptions) {
  return usePipeline(
    rasterAnalysisPipeline,
    getRasterSetup(options),
    {
      values: options.values,
      steps: options.steps,
      revision: options.revision
    },
    options
  );
}
