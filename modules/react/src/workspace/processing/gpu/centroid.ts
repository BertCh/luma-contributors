// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {ToolImplementation} from '../types';
import {supportsGeometrySelection} from './gv-1-admission';

const centroid: ToolImplementation = {
  contributors: ['GPUGeometryMeasures', 'GPUGeometryValidity'],
  difference:
    'WebGPU uses float32 planar coordinates. Use CPU for full topology checks on nested rings, disconnected interiors, or rings that leave a shell through boundary vertices.',
  supports: input => supportsGeometrySelection(input, 'centroid'),
  async run(input) {
    input.signal.throwIfAborted();
    const {runGeometryPoints} = await import('./gv-1-points');
    return runGeometryPoints(input, 'centroid');
  }
};

export default centroid;
