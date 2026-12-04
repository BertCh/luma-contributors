// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {CURATED_DRIVE_TIME_BANDS_BINDING} from './curated-drive-time-bands-binding';
import {CURATED_CELL_FLOW_TOPOLOGY_BINDING} from './curated-cell-flow-topology-binding';
import {CURATED_NETWORK_DISRUPTION_BINDING} from './curated-network-disruption-binding';
import {CURATED_REGIONAL_RASTER_CHANGE_BINDING} from './curated-regional-raster-change-binding';
import {CURATED_ZONAL_EXPOSURE_BINDING} from './curated-zonal-exposure-binding';
import {CURATED_SURFACE_PREPARATION_BINDING} from './curated-surface-preparation-binding';
import {
  CURATED_DRAINAGE_NETWORK_BINDING,
  CURATED_DRAINAGE_TOPOLOGY_BINDING
} from './curated-drainage-network-binding';
import {CURATED_DRAINAGE_REACHABILITY_BINDING} from './drainage-reachability/index';
import {CURATED_LANDSCAPE_METRICS_BINDING} from './curated-landscape-metrics-binding';
import {CURATED_EMERGING_HOT_SPOTS_BINDING} from './curated-emerging-hot-spots-binding';
import {CURATED_FLEET_DWELL_BINDING} from './curated-fleet-dwell-binding';
import {CURATED_TRACK_QUALITY_BINDING} from './curated-track-quality-binding';
import {CURATED_DASYMETRIC_REDISTRIBUTION_BINDING} from './curated-dasymetric-redistribution-binding';

import type {CatalogOperationBinding} from '../../analysis/catalog-binding-types';
import {CURATED_CLUSTERS_AND_FOOTPRINTS_BINDING} from './curated-clusters-and-footprints-binding';
import {CURATED_CONTIGUITY_CORRELOGRAM_BINDING} from './curated-contiguity-correlogram-binding';
import {CURATED_EXCESS_RISK_BINDING} from './curated-excess-risk-binding';
import {CURATED_KRIGING_WITH_DIAGNOSTICS_BINDING} from './curated-kriging-with-diagnostics-binding';
import {CURATED_RATE_CLUSTER_MAP_BINDING} from './curated-rate-cluster-map-binding';
import {CURATED_REGRESSION_WITH_DIAGNOSTICS_BINDING} from './curated-regression-with-diagnostics-binding';

/**
 * The curated bindings that compose analysis recipes and existing operations.
 * The catalog registry spreads this list into `KEPLER_CATALOG_BINDINGS`; none of
 * these files imports the registry.
 */
export const KEPLER_CURATED_BINDINGS: readonly CatalogOperationBinding[] = [
  CURATED_RATE_CLUSTER_MAP_BINDING,
  CURATED_EXCESS_RISK_BINDING,
  CURATED_CLUSTERS_AND_FOOTPRINTS_BINDING,
  CURATED_REGRESSION_WITH_DIAGNOSTICS_BINDING,
  CURATED_KRIGING_WITH_DIAGNOSTICS_BINDING,
  CURATED_CONTIGUITY_CORRELOGRAM_BINDING,
  CURATED_EMERGING_HOT_SPOTS_BINDING,
  CURATED_DASYMETRIC_REDISTRIBUTION_BINDING,
  CURATED_TRACK_QUALITY_BINDING,
  CURATED_LANDSCAPE_METRICS_BINDING,
  CURATED_DRAINAGE_NETWORK_BINDING,
  CURATED_DRAINAGE_TOPOLOGY_BINDING,
  CURATED_DRAINAGE_REACHABILITY_BINDING,
  CURATED_SURFACE_PREPARATION_BINDING,
  CURATED_ZONAL_EXPOSURE_BINDING,
  CURATED_REGIONAL_RASTER_CHANGE_BINDING,
  CURATED_NETWORK_DISRUPTION_BINDING,
  CURATED_CELL_FLOW_TOPOLOGY_BINDING,
  CURATED_DRIVE_TIME_BANDS_BINDING,
  CURATED_FLEET_DWELL_BINDING
];

export {
  CURATED_EMERGING_HOT_SPOTS_BINDING,
  EMERGING_HOT_SPOTS_LIMITS,
  prepareEmergingHotSpots
} from './curated-emerging-hot-spots-binding';
export {
  CURATED_DASYMETRIC_REDISTRIBUTION_ANALYSIS,
  CURATED_DASYMETRIC_REDISTRIBUTION_BINDING,
  MAXIMUM_DASYMETRIC_CELLS,
  MAXIMUM_DASYMETRIC_PRODUCT,
  MAXIMUM_DASYMETRIC_VERTICES,
  MAXIMUM_DASYMETRIC_ZONES,
  isCanonicalDasymetricStageMetric,
  prepareCuratedDasymetricInputs
} from './curated-dasymetric-redistribution-binding';
export {
  CURATED_TRACK_QUALITY_BINDING,
  prepareTrackQuality,
  publishTrackQuality
} from './curated-track-quality-binding';
export type {
  TrackQualityReadback,
  TrackQualitySettings
} from './curated-track-quality-binding';
export {
  CURATED_LANDSCAPE_METRICS_BINDING,
  LANDSCAPE_METRICS_LIMITS,
  LANDSCAPE_METRICS_SHADER_LIMITS,
  compactLandscapePatches,
  makeLandscapeCellsTable,
  prepareLandscapeMetrics
} from './curated-landscape-metrics-binding';
export {
  CURATED_FLEET_DWELL_BINDING,
  FLEET_DWELL_LIMITS,
  getFleetDwellContributorNames,
  makeFleetDwellOutput,
  prepareFleetDwell
} from './curated-fleet-dwell-binding';
export type {FleetDwellReadback} from './curated-fleet-dwell-binding';

export {
  CURATED_DRAINAGE_NETWORK_BINDING,
  CURATED_DRAINAGE_TOPOLOGY_BINDING,
  MAXIMUM_DRAINAGE_CELLS,
  prepareCuratedDrainageNetwork,
  publishCuratedDrainageNetwork
} from './curated-drainage-network-binding';
export {CURATED_DRAINAGE_REACHABILITY_BINDING} from './drainage-reachability/index';
export type {CuratedDrainageReadback} from './curated-drainage-network-binding';

export {
  CURATED_SURFACE_PREPARATION_BINDING,
  MAXIMUM_SURFACE_PREPARATION_CELLS,
  prepareSurfacePreparation,
  publishSurfacePreparation
} from './curated-surface-preparation-binding';
export type {
  SurfacePreparationReadback,
  SurfacePreparationSettings
} from './curated-surface-preparation-binding';

export {
  CURATED_ZONAL_EXPOSURE_BINDING,
  MAXIMUM_ZONAL_EXPOSURE_CELLS,
  MAXIMUM_ZONAL_EXPOSURE_ZONES,
  prepareZonalExposure,
  publishZonalExposure
} from './curated-zonal-exposure-binding';
export type {
  PreparedZonalExposure,
  ZonalExposureReadback
} from './curated-zonal-exposure-binding';

export {
  CURATED_REGIONAL_RASTER_CHANGE_BINDING,
  REGIONAL_RASTER_CHANGE_LIMITS,
  prepareRegionalRasterChange,
  validateRegionalRasterChangeStatus
} from './curated-regional-raster-change-binding';

export {
  CURATED_NETWORK_DISRUPTION_BINDING,
  MAXIMUM_NETWORK_DISRUPTION_ARC_COST,
  NETWORK_DISRUPTION_LIMITS,
  prepareCuratedNetworkDisruption,
  publishCuratedNetworkDisruption
} from './curated-network-disruption-binding';
export type {
  CuratedNetworkDisruptionReadback,
  PreparedCuratedNetworkDisruption
} from './curated-network-disruption-binding';

export {
  CELL_FLOW_TOPOLOGY_LIMITS,
  CURATED_CELL_FLOW_TOPOLOGY_ANALYSIS,
  CURATED_CELL_FLOW_TOPOLOGY_BINDING,
  prepareCellFlowTopology,
  publishCellFlowTopology
} from './curated-cell-flow-topology-binding';
export type {
  CellFlowTopologyReadback,
  PreparedCellFlowTopology
} from './curated-cell-flow-topology-binding';

export {
  CURATED_DRIVE_TIME_BANDS_BINDING,
  DRIVE_TIME_BANDS_LIMITS,
  prepareCuratedDriveTimeBands,
  publishCuratedDriveTimeBands
} from './curated-drive-time-bands-binding';
export type {
  CuratedDriveTimeBandsReadback,
  PreparedCuratedDriveTimeBands
} from './curated-drive-time-bands-binding';
