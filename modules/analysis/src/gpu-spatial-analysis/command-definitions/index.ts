// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {gpuCommandGraphContribution, type GPUCommandGraph} from '@luma.gl/graph/api';
import {defineAnalysisCommand} from '../../analysis-core/graph-support/recipe-builder';
import {addLocalFrameRecipe, type GPULocalFrameRecipeProps} from '../geometry-measures/index';
import {
  addLandscapeMetricsRecipe,
  addPatchProximityRecipe,
  addPopulationSupportAlignmentRecipe,
  addRasterResistanceConnectivityRecipe,
  addResistanceConnectivityRecipe,
  addSegregationCounterfactualRecipe,
  addSegregationDecompositionRecipe,
  addSparseResistanceConnectivityRecipe
} from '../landscape-ecology/index';
import {addNetworkLocationAllocationAdapter} from '../location-allocation/index';
import {addGPUPredictionReconciliationPolygonInput} from '../prediction-reconciliation/index';
import {
  addCellFlowTopologyRecipe,
  addChangeOfSupportRecipe,
  addClusterAndOutlineRecipe,
  addContiguityOrderCorrelogramRecipe,
  addDasymetricRedistributionRecipe,
  addDrainageNetworkRecipe,
  addExcessRiskRecipe,
  addExposureByZoneRecipe,
  addFleetDwellRecipe,
  addFleetDwellZoneEventsRecipe,
  addHotSpotAnalysisRecipe,
  addInterpolationDiagnosticsRecipe,
  addLocalVariabilityRecipe,
  addPeriodComparisonRecipe,
  addPointsInPolygonsChoroplethRecipe,
  addRasterZonalDistributionRecipe,
  addRateClusterMapRecipe,
  addRegionalRasterChangeRecipe,
  addSpaceTimeHotSpotsRecipe,
  addSpatialRateRecipe,
  addSpatialRegressionRecipe,
  addStopValueCubeRecipe,
  addStraightLineCatchmentsRecipe,
  addSurfacePreparationRecipe,
  addZonalDistributionRecipe
} from '../recipes/index';
import {addShorelineChangeRecipe} from '../shoreline-change/index';
import {addRegressionKrigingRecipe} from '../spatial-interpolation/index';
import {
  addTrajectorySortCheck,
  type AddTrajectorySortCheckProps
} from '../trajectory-analysis/index';
import {addClockEncounters} from '../trajectory-encounters/index';
import {
  addBuildingAdjacencyRecipe,
  addBuildingTessellationRecipe,
  addBuildingTessellationReferenceRecipe,
  addIsovistsRecipe,
  addLocalBuildingTessellationRecipe,
  addStreetProfilesRecipe,
  addVisibilityGraphRecipe
} from '../urban-morphology/index';

export const gpuBuildingAdjacencyRecipe = defineAnalysisCommand(addBuildingAdjacencyRecipe);
export const gpuBuildingTessellationRecipe = defineAnalysisCommand(addBuildingTessellationRecipe);
export const gpuBuildingTessellationReferenceRecipe = defineAnalysisCommand(
  addBuildingTessellationReferenceRecipe
);
export const gpuCellFlowTopologyRecipe = defineAnalysisCommand<
  Parameters<typeof addCellFlowTopologyRecipe>[1],
  ReturnType<typeof addCellFlowTopologyRecipe<never>>
>(addCellFlowTopologyRecipe);
export const gpuChangeOfSupportRecipe = defineAnalysisCommand(addChangeOfSupportRecipe);
export const gpuClockEncounters = defineAnalysisCommand(addClockEncounters);
export const gpuClusterAndOutlineRecipe = defineAnalysisCommand(addClusterAndOutlineRecipe);
export const gpuContiguityOrderCorrelogramRecipe = defineAnalysisCommand(
  addContiguityOrderCorrelogramRecipe
);
export const gpuDasymetricRedistributionRecipe = defineAnalysisCommand<
  Parameters<typeof addDasymetricRedistributionRecipe>[1],
  ReturnType<typeof addDasymetricRedistributionRecipe<never>>
>(addDasymetricRedistributionRecipe);
export const gpuDrainageNetworkRecipe = defineAnalysisCommand<
  Parameters<typeof addDrainageNetworkRecipe>[1],
  ReturnType<typeof addDrainageNetworkRecipe<never>>
>(addDrainageNetworkRecipe);
export const gpuExcessRiskRecipe = defineAnalysisCommand(addExcessRiskRecipe);
export const gpuExposureByZoneRecipe = defineAnalysisCommand<
  Parameters<typeof addExposureByZoneRecipe>[1],
  ReturnType<typeof addExposureByZoneRecipe<never>>
>(addExposureByZoneRecipe);
export const gpuFleetDwellRecipe = defineAnalysisCommand(addFleetDwellRecipe);
export const gpuFleetDwellZoneEventsRecipe = defineAnalysisCommand(addFleetDwellZoneEventsRecipe);
export const gpuPredictionReconciliationPolygonInput = defineAnalysisCommand(
  (
    graph,
    props: {
      id: string;
      polygonCount: Parameters<typeof addGPUPredictionReconciliationPolygonInput>[2];
      polygons: Parameters<typeof addGPUPredictionReconciliationPolygonInput>[3];
    }
  ) =>
    addGPUPredictionReconciliationPolygonInput(graph, props.id, props.polygonCount, props.polygons)
);
export const gpuHotSpotAnalysisRecipe = defineAnalysisCommand(addHotSpotAnalysisRecipe);
export const gpuInterpolationDiagnosticsRecipe = defineAnalysisCommand(
  addInterpolationDiagnosticsRecipe
);
export const gpuIsovistsRecipe = defineAnalysisCommand(addIsovistsRecipe);
export const gpuLandscapeMetricsRecipe = defineAnalysisCommand(addLandscapeMetricsRecipe);
export const gpuLocalBuildingTessellationRecipe = defineAnalysisCommand(
  addLocalBuildingTessellationRecipe
);
export const gpuLocalFrameRecipe = {
  [gpuCommandGraphContribution]<Parameters>(
    graph: GPUCommandGraph<Parameters>,
    props: GPULocalFrameRecipeProps<Parameters> & {id: string}
  ) {
    const result = addLocalFrameRecipe(graph, props);
    return {result, destroy: () => result.destroy()};
  }
};
export const gpuLocalVariabilityRecipe = defineAnalysisCommand(addLocalVariabilityRecipe);
export const gpuNetworkLocationAllocationAdapter = defineAnalysisCommand(
  addNetworkLocationAllocationAdapter
);
export const gpuPatchProximityRecipe = defineAnalysisCommand(addPatchProximityRecipe);
export const gpuPeriodComparisonRecipe = defineAnalysisCommand(addPeriodComparisonRecipe);
export const gpuPointsInPolygonsChoroplethRecipe = defineAnalysisCommand(
  addPointsInPolygonsChoroplethRecipe
);
export const gpuPopulationSupportAlignmentRecipe = defineAnalysisCommand<
  Parameters<typeof addPopulationSupportAlignmentRecipe>[1],
  ReturnType<typeof addPopulationSupportAlignmentRecipe<never>>
>(addPopulationSupportAlignmentRecipe);
export const gpuRasterResistanceConnectivityRecipe = defineAnalysisCommand(
  addRasterResistanceConnectivityRecipe
);
export const gpuRasterZonalDistributionRecipe = defineAnalysisCommand(
  addRasterZonalDistributionRecipe
);
export const gpuRateClusterMapRecipe = defineAnalysisCommand(addRateClusterMapRecipe);
export const gpuRegionalRasterChangeRecipe = defineAnalysisCommand<
  Parameters<typeof addRegionalRasterChangeRecipe>[1],
  ReturnType<typeof addRegionalRasterChangeRecipe<never>>
>(addRegionalRasterChangeRecipe);
export const gpuRegressionKrigingRecipe = defineAnalysisCommand(addRegressionKrigingRecipe);
export const gpuResistanceConnectivityRecipe = defineAnalysisCommand(
  addResistanceConnectivityRecipe
);
export const gpuSegregationCounterfactualRecipe = defineAnalysisCommand<
  Parameters<typeof addSegregationCounterfactualRecipe>[1],
  ReturnType<typeof addSegregationCounterfactualRecipe<never>>
>(addSegregationCounterfactualRecipe);
export const gpuSegregationDecompositionRecipe = defineAnalysisCommand(
  addSegregationDecompositionRecipe
);
export const gpuShorelineChangeRecipe = defineAnalysisCommand(addShorelineChangeRecipe);
export const gpuSpaceTimeHotSpotsRecipe = defineAnalysisCommand(addSpaceTimeHotSpotsRecipe);
export const gpuSparseResistanceConnectivityRecipe = defineAnalysisCommand(
  addSparseResistanceConnectivityRecipe
);
export const gpuSpatialRateRecipe = defineAnalysisCommand(addSpatialRateRecipe);
export const gpuSpatialRegressionRecipe = defineAnalysisCommand(addSpatialRegressionRecipe);
export const gpuStopValueCubeRecipe = defineAnalysisCommand(addStopValueCubeRecipe);
export const gpuStraightLineCatchmentsRecipe = defineAnalysisCommand(
  addStraightLineCatchmentsRecipe
);
export const gpuStreetProfilesRecipe = defineAnalysisCommand(addStreetProfilesRecipe);
export const gpuSurfacePreparationRecipe = defineAnalysisCommand(addSurfacePreparationRecipe);
export const gpuTrajectorySortCheck = defineAnalysisCommand(
  (graph, props: AddTrajectorySortCheckProps) => {
    addTrajectorySortCheck(graph, props);
    return props.output;
  }
);
export const gpuVisibilityGraphRecipe = defineAnalysisCommand(addVisibilityGraphRecipe);
export const gpuZonalDistributionRecipe = defineAnalysisCommand(addZonalDistributionRecipe);
