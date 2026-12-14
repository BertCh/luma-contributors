// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {ToolImplementation} from '../types';
import {supportsAreaTool} from './gs-1-admission';

export default {
  contributors: [
    'GPUContiguityWeights',
    'addContiguityOrderCorrelogramRecipe',
    'GPUSpatialWeightsAlgebra',
    'GPUSpatialLag',
    'GPUGlobalPermutationTest'
  ],
  difference:
    'WebGPU uses float32 values and matches polygon boundaries in local coordinates. It omits normal p-values for three connected areas and uses a different shuffle with twice the smaller tail for permutation p-values.',
  supports: input => supportsAreaTool(input, 'Correlogram'),
  run: async input => (await import('./gs-1-correlogram')).run(input)
} satisfies ToolImplementation;
