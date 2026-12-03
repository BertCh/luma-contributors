// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'threshold', label: 'threshold', min: 0.1, max: 1.3, step: 0.05, default: 0.55, unit: 'm'},
  {id: 'percentile', label: 'percentile', min: 10, max: 90, step: 5, default: 75, unit: '%'}
];
