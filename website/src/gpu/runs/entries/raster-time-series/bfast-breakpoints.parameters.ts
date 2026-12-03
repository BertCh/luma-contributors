// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'maximumBreakCount', label: 'maximumBreakCount', min: 1, max: 3, step: 1, default: 3},
  {id: 'minimumSegmentLength', label: 'minimumSegmentLength', min: 4, max: 8, step: 1, default: 4}
];
