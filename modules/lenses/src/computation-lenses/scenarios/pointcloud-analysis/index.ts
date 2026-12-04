// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {registerDefaultViewPack} from '../../../computation-views/registry/default-registry';
import {registerLensScenario} from '../../registry';
import {getPointCloudViewPack} from './pack';
import {POINT_CLOUD_SURFACES_SCENARIO} from './scenario';

registerDefaultViewPack(getPointCloudViewPack());
registerLensScenario(POINT_CLOUD_SURFACES_SCENARIO);

export {
  getPointCloudViewPack,
  POINT_CLOUD_COMPUTATION_PACK_ID,
  POINT_CLOUD_SURFACES_SCENARIO_ID
} from './pack';
