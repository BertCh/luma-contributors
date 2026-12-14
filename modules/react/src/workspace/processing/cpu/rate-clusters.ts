// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {ToolImplementation} from '../types';
import {LOCAL_SPATIAL_DIFFERENCE} from './cp-3-differences';

const rateClusters: ToolImplementation = {
  run: async input => (await import('./cp-3-local')).runLocalSpatialTest(input, 'rate'),
  difference:
    LOCAL_SPATIAL_DIFFERENCE + ' CPU also smooths rates in float64 before packing observations.'
};

export default rateClusters;
