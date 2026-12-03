// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export {addInstanceSegmentationRecipe} from './instance-segmentation-recipe';
export type {
  GPUInstanceSegmentationDetections,
  GPUInstanceSegmentationOutput,
  GPUInstanceSegmentationPrompt,
  GPUInstanceSegmentationRecipeProps,
  GPUInstanceSegmentationRecipeResult,
  GPUInstanceSegmentationTile
} from './instance-segmentation-recipe';
export {
  getGPUInstanceSegmentationParameterValues,
  INSTANCE_SEGMENTATION_PARAMETER_LENGTH,
  MAXIMUM_INSTANCE_SEGMENTATION_PROMPT_COUNT,
  MAXIMUM_INSTANCE_SEGMENTATION_TILE_COUNT
} from './instance-segmentation-parameters';
export type {GPUInstanceSegmentationSettings} from './instance-segmentation-parameters';
