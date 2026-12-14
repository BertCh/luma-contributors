// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {ToolImplementation} from '../types';
import {requireOutputFields} from '../vector-common';
import {checkOutputBudget, type PreflightInput} from './gv-8-graph';
import {checkPolygonGeometry, polygonTool} from './polygon-tools';

const distribution = polygonTool('distribution');
const OUTPUT_FIELDS = ['count', 'validCount', 'lowerQuantile', 'median', 'upperQuantile'];

// Use expanded point–polygon pairs so each covering zone receives the observation.
const distributionByZone: ToolImplementation = {
  ...distribution,
  supports(input: PreflightInput) {
    if (input.kind !== 'polygon' || !distribution.supports?.(input)) return false;
    try {
      checkPolygonGeometry(input.rows.map(row => input.layer.features[row]));
      return true;
    } catch (error) {
      if (input.engine === 'WebGPU') throw error;
      return false;
    }
  },
  difference:
    'WebGPU rounds coordinates, values and percentile calculations to float32. Points near a zone edge can change membership, and interpolation can shift quantiles across large gaps between observations.',
  async run(input) {
    requireOutputFields(input.layer, OUTPUT_FIELDS);
    checkOutputBudget(input, input.rows.length, OUTPUT_FIELDS.length, input);
    return distribution.run(input);
  }
};

export default distributionByZone;
