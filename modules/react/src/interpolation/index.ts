// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

'use client';

import {type PipelineOptions, usePipeline} from '../core/analysis';
import {definePipeline} from '../core/pipeline';
import {
  createIDWSession,
  createKrigingSession,
  type IDWInput,
  type IDWResult,
  type InterpolationSetup,
  type KrigingInput,
  type KrigingResult
} from './session';

export {
  type InterpolationSetup,
  type IDWInput,
  type KrigingInput,
  type IDWResult,
  type KrigingResult,
  createIDWSession,
  createKrigingSession
} from './session';

function setupKey(setup: InterpolationSetup) {
  return [
    setup.sampleCount,
    setup.width,
    setup.height,
    ...setup.bounds,
    ...(setup.indexBounds ?? setup.bounds),
    setup.indexGridSize?.[0],
    setup.indexGridSize?.[1],
    setup.maximumNeighborCount,
    Boolean(setup.masked),
    Boolean(setup.geographic)
  ];
}

function sampleKey({positions, values, mask, revision, settings}: IDWInput | KrigingInput) {
  return [positions, values, mask, revision ?? 0, settings.searchRadius];
}

export const idwPipeline = definePipeline<InterpolationSetup, IDWInput, IDWResult>({
  setupKey,
  inputKey(input) {
    const {neighborCount, minimumNeighborCount, power, taper} = input.settings;
    return [
      ...sampleKey(input),
      neighborCount ?? 0,
      minimumNeighborCount ?? 1,
      power ?? 2,
      taper ?? 'none'
    ];
  },
  create: createIDWSession
});

export const krigingPipeline = definePipeline<InterpolationSetup, KrigingInput, KrigingResult>({
  setupKey: setup => [
    ...setupKey(setup),
    Boolean(setup.crossValidation),
    Boolean(setup.diagnostics)
  ],
  inputKey(input) {
    const {neighborCount, minimumNeighborCount, variogram} = input.settings;
    const {model, sill, range, nugget} = variogram;
    return [
      ...sampleKey(input),
      neighborCount,
      minimumNeighborCount ?? 3,
      model,
      sill,
      range,
      nugget
    ];
  },
  create: createKrigingSession
});

/** Inline settings are allowed. Only changes to the individual controls enqueue work. */
export function useIDW(setup: InterpolationSetup, input: IDWInput, options?: PipelineOptions) {
  return usePipeline(idwPipeline, setup, input, options);
}

/** Local ordinary kriging with a user-supplied variogram and a separate variance raster. */
export function useKriging(
  setup: InterpolationSetup,
  input: KrigingInput,
  options?: PipelineOptions
) {
  return usePipeline(krigingPipeline, setup, input, options);
}
