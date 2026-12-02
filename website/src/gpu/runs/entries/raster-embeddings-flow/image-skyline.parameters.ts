// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'jumpCost', label: 'jumpCost', min: 0, max: 24, step: 1, default: 2},
  {id: 'minimumConfidence', label: 'minimumConfidence', min: 0, max: 1, step: 0.05, default: 0.1}
];
