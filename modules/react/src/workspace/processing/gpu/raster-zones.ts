// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getBand, getGrid} from '../raster-grid';
import type {ToolImplementation} from '../types';
import {checkRasterCount, packThreshold, requireRasterDevice} from './gr-2-raster-pass';
import {checkZoneWork, runZonalGrid, supportsZoneWork, ZONAL_CONTRIBUTORS} from './gr-2-zonal-pass';

export default {
  contributors: ZONAL_CONTRIBUTORS,
  supports: supportsZoneWork,
  difference:
    'Float32 coordinates and values can change decisions near zone edges and thresholds. Each zone uses its own fixed-point scale for sums and means, so very small values beside much larger ones can round away.',
  async run(input) {
    requireRasterDevice(input);
    checkZoneWork(input);
    checkRasterCount(input.rows.length, 'Raster selection row count');
    const {layer, values} = input;
    const grid = getGrid(input);
    checkRasterCount(grid.rows.length, 'Raster cell count');
    return runZonalGrid(
      input,
      grid,
      packThreshold(values['threshold']),
      getBand(layer, grid, values['field']),
      undefined,
      values['population'] ? getBand(layer, grid, values['population']) : undefined
    );
  }
} satisfies ToolImplementation;
