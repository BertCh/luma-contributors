// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {registerLensScenario} from '../../../registry';
import {
  CROSSING_ENCOUNTER_SCENARIO,
  CROSSING_RECURSION_SCENARIO
} from './trajectory-intervals-scenarios';

registerLensScenario(CROSSING_ENCOUNTER_SCENARIO);
registerLensScenario(CROSSING_RECURSION_SCENARIO);
