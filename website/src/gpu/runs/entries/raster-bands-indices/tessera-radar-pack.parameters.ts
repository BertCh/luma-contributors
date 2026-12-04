// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'acquisitions', label: 'acquisitions', min: 2, max: 8, step: 1, default: 6},
  {id: 'dayOfYear', label: 'dayOfYear', min: 0, max: 365, step: 1, default: 120}
];
