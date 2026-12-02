// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export type {
  KeplerDatasetNetworkProfile,
  KeplerDatasetProfile,
  KeplerDatasetProfileDeclarations
} from './dataset-profile-types';
export {
  KEPLER_PROFILE_MAXIMUM_CATEGORY_DISTINCT_COUNT,
  applyKeplerDatasetProfileDeclarations,
  describeKeplerDatasetProfile,
  profileKeplerColumnTable,
  profileKeplerFeatureCollection,
  toKeplerRecommendationSubject,
  withKeplerDatasetNetworkProfile
} from './dataset-profile';
export type {
  KeplerColumnTableProfileOptions,
  KeplerDatasetProfileColumn,
  KeplerDatasetProfileOptions,
  KeplerGeometryFeatureCounts,
  KeplerProfileColumnInput,
  KeplerProfileColumnTable,
  KeplerProfiledDataset,
  KeplerProfileStorageType,
  KeplerRecommendationSubject
} from './dataset-profile';
export {
  KEPLER_DATASET_PROFILE_CACHE_MAXIMUM_ENTRIES_LIMIT,
  KEPLER_DATASET_PROFILE_DECLARATIONS_VERSION,
  createKeplerDatasetProfileCache,
  parseKeplerDatasetProfileDeclarations,
  serializeKeplerDatasetProfileDeclarations
} from './dataset-profile-cache';
export type {KeplerDatasetProfileCache} from './dataset-profile-cache';

export {
  KEPLER_PROFILE_MAXIMUM_EXACT_DISTINCT_COUNT,
  KEPLER_PROFILE_MAXIMUM_REFINED_DISTINCT_COUNT,
  KeplerDistinctCounter,
  getKeplerDistinctCountExactLimit
} from './distinct-count-statistics';
export type {KeplerDistinctCountStatistics} from './distinct-count-statistics';

export {
  getKeplerDatasetNetworkProfile,
  getKeplerDatasetNetworkTopologyKey,
  profileKeplerDatasetNetwork
} from './dataset-network-profile';

export {profileKeplerNativeDataset} from './native-dataset-profile';
export type {KeplerNativeDatasetShape} from './native-dataset-profile';

export {createKeplerDatasetProfileStages} from './dataset-profile-stages';
export type {
  KeplerDatasetProfileJob,
  KeplerDatasetProfileStageContext,
  KeplerDatasetProfileStageRunner
} from './dataset-profile-stages';
export {createKeplerDatasetProfileGpuRunner} from './dataset-profile-gpu';
export type {
  KeplerDatasetProfileGpuOptions,
  KeplerDatasetProfileResidentSlice
} from './dataset-profile-gpu';
export type {
  KeplerDatasetProfileProgress,
  KeplerDatasetProfileSpacing
} from './dataset-profile-types';
export {withKeplerDatasetProfileStatistics} from './dataset-profile';
