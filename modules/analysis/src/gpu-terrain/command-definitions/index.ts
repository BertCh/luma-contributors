// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {defineAnalysisCommand} from '../../analysis-core/graph-support/recipe-builder';
import {addMeanRadiantTemperatureRecipe} from '../mean-radiant-temperature/index';
import {addRoofStatisticsRecipe} from '../roof-statistics/index';
import {addViewshedCoverageMasksRecipe} from '../sensor-placement/index';
import {addTerrainStaticInundationRecipe} from '../static-inundation/index';
import {addPointCloudTreeCrownsRecipe} from '../tree-crowns/index';
import {addUrbanSunJourneyRecipe} from '../urban-sun-exposure/index';
import {addUrbanSurfaceRecipe} from '../urban-surface/index';

export const gpuMeanRadiantTemperatureRecipe = defineAnalysisCommand(
  addMeanRadiantTemperatureRecipe
);
export const gpuPointCloudTreeCrownsRecipe = defineAnalysisCommand(addPointCloudTreeCrownsRecipe);
export const gpuRoofStatisticsRecipe = defineAnalysisCommand(addRoofStatisticsRecipe);
export const gpuTerrainStaticInundationRecipe = defineAnalysisCommand(
  addTerrainStaticInundationRecipe
);
export const gpuUrbanSunJourneyRecipe = defineAnalysisCommand(addUrbanSunJourneyRecipe);
export const gpuUrbanSurfaceRecipe = defineAnalysisCommand(addUrbanSurfaceRecipe);
export const gpuViewshedCoverageMasksRecipe = defineAnalysisCommand(addViewshedCoverageMasksRecipe);
