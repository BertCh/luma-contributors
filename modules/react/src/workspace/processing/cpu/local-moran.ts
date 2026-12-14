// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {ToolImplementation} from '../types';
import {LOCAL_SPATIAL_DIFFERENCE} from './cp-3-differences';

const localMoran: ToolImplementation = {
  run: async input => (await import('./cp-3-local')).runLocalSpatialTest(input, 'local'),
  difference: LOCAL_SPATIAL_DIFFERENCE
};

export default localMoran;
