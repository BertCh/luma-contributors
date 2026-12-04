// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {registerDefaultViewPack} from '../../../computation-views/registry/default-registry';
import {registerLensScenario} from '../../registry';
import {getGeospatialViewPack} from './pack';
import {DATUM_GRID_TRANSFORM_SCENARIO} from './scenario';

registerDefaultViewPack(getGeospatialViewPack());
registerLensScenario(DATUM_GRID_TRANSFORM_SCENARIO);

export {
  DATUM_GRID_TRANSFORM_SCENARIO_ID,
  GEOSPATIAL_COMPUTATION_PACK_ID,
  getGeospatialViewPack
} from './pack';
