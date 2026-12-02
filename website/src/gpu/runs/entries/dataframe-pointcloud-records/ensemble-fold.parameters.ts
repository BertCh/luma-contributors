// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

// The threshold is packed into reset settings and the percentile into finalize queries.
export const parameters: GpuSceneParameter[] = [
  {id: 'threshold', label: 'threshold', min: 15, max: 75, step: 1, default: 45, unit: 'mm'},
  {id: 'percentile', label: 'percentile', min: 5, max: 95, step: 5, default: 75, unit: '%'}
];
