// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// Importing registers the default pack; the factory also supports caller-owned registries.
export {createNetworkComputationPack as createViewPack} from './pack';
export {
  NETWORK_WAVEFRONT_SPACE_TIME_VIEW,
  buildNetworkWavefrontSpaceTimeModel
} from './views/index';
export type {NetworkWavefrontSpaceTimeModel} from './views/index';
