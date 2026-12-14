// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {defineAnalysisCommand} from '../../analysis-core/graph-support/recipe-builder';
import type {GPURoadExtractionRoutingPort} from '../../raster-analysis/road-extraction/index';
import {addNetworkCatchmentAdapter} from '../network-accessibility/index';
import {
  addDriveTimeCatchmentRecipe,
  addFacilityScenarioRecipe,
  addNetworkDisruptionRecipe,
  addTrackQualityRecipe
} from '../recipes/index';
import {
  addRoadExtractionCostMatrix,
  type GPURoadExtractionCostMatrixProps
} from '../road-extraction/index';
import {addNetworkStopTourLegPathRecipe} from '../stop-tour/index';
import {addVisibilityGraphRecipe} from '../visibility-graph/index';

export const gpuDriveTimeCatchmentRecipe = defineAnalysisCommand(addDriveTimeCatchmentRecipe);
export const gpuFacilityScenarioRecipe = defineAnalysisCommand(addFacilityScenarioRecipe);
export const gpuNetworkCatchmentAdapter = defineAnalysisCommand(addNetworkCatchmentAdapter);
export const gpuNetworkDisruptionRecipe = defineAnalysisCommand(addNetworkDisruptionRecipe);
export const gpuNetworkStopTourLegPathRecipe = defineAnalysisCommand(
  addNetworkStopTourLegPathRecipe
);
export const gpuRoadExtractionCostMatrix = defineAnalysisCommand(
  (graph, props: GPURoadExtractionCostMatrixProps & {routing: GPURoadExtractionRoutingPort}) => {
    addRoadExtractionCostMatrix(graph, props.routing, props);
    return props.output;
  }
);
export const gpuTrackQualityRecipe = defineAnalysisCommand<
  Parameters<typeof addTrackQualityRecipe>[1],
  ReturnType<typeof addTrackQualityRecipe<never>>
>(addTrackQualityRecipe);
export const gpuVisibilityGraphRecipe = defineAnalysisCommand(addVisibilityGraphRecipe);
