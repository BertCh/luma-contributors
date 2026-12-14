// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {ToolImplementation} from '../types';
import {supportsZoneWork, ZONAL_CONTRIBUTORS} from './gr-2-zonal-pass';

export default {
  contributors: ZONAL_CONTRIBUTORS,
  supports: supportsZoneWork,
  difference:
    'Float32 bands and thresholds can change cell flags, and float32 coordinates can change assignments near zone edges. Each zone uses its own fixed-point scale for sums and means, so very small changes beside much larger ones can round away.',
  async run(input) {
    const {runChange} = await import('./raster-difference');
    return runChange(input);
  }
} satisfies ToolImplementation;
