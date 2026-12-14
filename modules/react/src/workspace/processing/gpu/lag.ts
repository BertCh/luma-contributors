// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {ToolImplementation, ToolRun} from '../types';
import {getDistanceLagIssue, runDistanceLag} from './column-lag';

export default {
  contributors: ['GPUNeighborSearch', 'GPUSpatialLag'],
  // Below ten longitude quanta the contributor recommends a local frame.
  supports(input: Pick<ToolRun, 'device' | 'engine' | 'rows' | 'values'>) {
    // Explicit engine requests carry their choice into admission. Surface the
    // reason here, before the dispatcher acquires a device.
    const issue = getDistanceLagIssue(input);
    if (issue && input.engine === 'WebGPU') throw new Error(issue);
    return !issue;
  },
  difference:
    'Distances and means use float32, so neighbors near the radius can enter or leave the average. Use CPU below 17 m.',
  run: runDistanceLag
} satisfies ToolImplementation;
