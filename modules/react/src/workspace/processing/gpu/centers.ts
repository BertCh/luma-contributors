// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {ToolImplementation} from '../types';
import {supportsGeometrySelection} from './gv-1-admission';

const centers: ToolImplementation = {
  contributors: ['GPUGeometryMeasures'],
  difference:
    'WebGPU uses float32 offsets for the bounding box and midpoint, so coordinates can round differently from CPU results.',
  supports: input => supportsGeometrySelection(input, 'centers'),
  async run(input) {
    input.signal.throwIfAborted();
    const {runGeometryPoints} = await import('./gv-1-points');
    return runGeometryPoints(input, 'centers');
  }
};

export default centers;
