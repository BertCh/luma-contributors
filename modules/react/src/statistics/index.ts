// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

'use client';

export {
  type BoxPlotSummary,
  type DistributionSummary,
  getQuantiles,
  rankValues,
  standardizeValues,
  summarizeBoxPlot,
  summarizeDistribution
} from './descriptive';
export {type RelationshipSummary, summarizeRelationship} from './relationship';
export {type HostSpatialWeights, getSpatialLag} from './spatial-lag';
export {
  validatePolygonDataset,
  type PolygonDataset,
  type Criterion,
  type MoranInput,
  type MoranRow,
  type MoranResult,
  type MoranSession,
  type MoranViewProps
} from './types';
export {
  type ContiguitySetup,
  type MoranSetup,
  contiguityPipeline,
  useContiguityWeights,
  localMoranPipeline,
  type LocalMoranOptions,
  useLocalMoran,
  type LocalMoranProps,
  LocalMoran,
  useMoranRow,
  useAnalysisRow,
  useResidentColumn,
  type GlobalSpatialStatisticsOptions,
  useGlobalSpatialStatistics,
  type GlobalSpatialStatisticsProps,
  GlobalSpatialStatistics,
  useGlobalSpatialSummary
} from './local-moran';
export {
  CLUSTER_COLORS,
  CLUSTER_LABELS,
  classifySignificance,
  isSignificant,
  classifyHotSpot
} from './colors';
export {createMoranSession} from './gpu';
export {columnPipeline, markColumnDirty, type ResidentColumn} from './columns';
export {
  createHotSpotSession,
  type HotSpotResult,
  type HotSpotRow,
  type HotSpotSession,
  type HotSpotSetup,
  hotSpotPipeline,
  type HotSpotOptions,
  useHotSpots,
  type HotSpotsProps,
  HotSpots,
  useHotSpotRow
} from './hot-spots';
export {
  type GlobalSpatialMeasure,
  type GlobalSpatialSummary,
  type GlobalSpatialResult,
  type GlobalSpatialStatisticsSession,
  createGlobalSpatialStatisticsSession,
  globalSpatialStatisticsPipeline
} from './global';
export type {ContiguityWeights} from './weights';
