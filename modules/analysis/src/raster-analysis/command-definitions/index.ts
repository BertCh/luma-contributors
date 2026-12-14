// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {defineAnalysisCommand} from '../../analysis-core/graph-support/recipe-builder';
import {addContourBoxplotVectorRecipe} from '../contour-boxplot/index';
import {addInstanceSegmentationRecipe} from '../instance-segmentation/index';
import {addRasterObjectClassificationRecipe} from '../object-classification/index';
import {
  addPromptExtractionImageRecipe,
  addPromptExtractionRecipe,
  addTinyCLIPPromptExtractionRecipe
} from '../prompt-extraction/index';
import {addRasterRegionGraphTiles} from '../remote-sensing/index';
import {addPreparedRoadExtractionRecipe, addRoadExtractionRecipe} from '../road-extraction/index';
import {addPhysarumTrailNetworkRecipe} from '../skeleton-network/index';
import {addRasterStackAlignmentRecipe} from '../stack-alignment/index';
import {addStationStackRecipe} from '../station-stack/index';

export const gpuContourBoxplotVectorRecipe = defineAnalysisCommand(addContourBoxplotVectorRecipe);
export const gpuInstanceSegmentationRecipe = defineAnalysisCommand(addInstanceSegmentationRecipe);
export const gpuPhysarumTrailNetworkRecipe = defineAnalysisCommand(addPhysarumTrailNetworkRecipe);
export const gpuPreparedRoadExtractionRecipe = defineAnalysisCommand(
  addPreparedRoadExtractionRecipe
);
export const gpuPromptExtractionImageRecipe = defineAnalysisCommand(addPromptExtractionImageRecipe);
export const gpuPromptExtractionRecipe = defineAnalysisCommand(addPromptExtractionRecipe);
export const gpuRasterObjectClassificationRecipe = defineAnalysisCommand(
  addRasterObjectClassificationRecipe
);
export const gpuRasterRegionGraphTiles = defineAnalysisCommand(addRasterRegionGraphTiles);
export const gpuRasterStackAlignmentRecipe = defineAnalysisCommand(
  addRasterStackAlignmentRecipe,
  result => result.destroy()
);
export const gpuRoadExtractionRecipe = defineAnalysisCommand(addRoadExtractionRecipe);
export const gpuStationStackRecipe = defineAnalysisCommand(addStationStackRecipe);
export const gpuTinyCLIPPromptExtractionRecipe = defineAnalysisCommand(
  addTinyCLIPPromptExtractionRecipe
);
