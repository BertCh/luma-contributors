// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {ToolImplementation} from '../types';
import {supportsAreaTool} from './gs-1-admission';

export default {
  contributors: [
    'GPUContiguityWeights',
    'GPUSpatialWeightsAlgebra',
    'GPUSpatialLag',
    'GPUElementwise'
  ],
  difference:
    'WebGPU rounds values, means and differences to float32. It matches polygon boundaries in local coordinates, which can distinguish small gaps at large longitudes.',
  supports: input => supportsAreaTool(input, 'Contiguity lag'),
  run: async input => (await import('./gs-1-lag')).run(input)
} satisfies ToolImplementation;
