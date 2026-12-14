// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {columnLink} from './column-link';
import {publishColumn} from './column-graph';
import type {ToolImplementation} from '../types';

export default {
  contributors: ['GPUVariableStandardization'],
  difference: 'Population z-scores use float32 after rescaling the selected values.',
  resident: async input =>
    (await import('./resident-columns')).residentColumn(input, 'standardize'),
  async run(input) {
    const link = input[columnLink];
    if (link?.standardized && link.field === input.values['field']) {
      if (link.standardized.length !== input.rows.length)
        throw new Error('The rank input changed.');
      const dataset = publishColumn(input, 'standardize', link.standardized);
      return {
        ...dataset,
        summary: [{label: 'Input', value: 'GPU rank buffer'}, ...(dataset.summary ?? [])]
      };
    }
    return (await import('./column-standardize')).runStandardize(input);
  }
} satisfies ToolImplementation;
