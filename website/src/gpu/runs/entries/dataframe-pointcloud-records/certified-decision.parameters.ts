// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'threshold', label: 'threshold', min: 0.15, max: 0.85, step: 0.01, default: 0.5},
  {id: 'estimateError', label: 'estimateError', min: 0, max: 0.24, step: 0.01, default: 0.09}
];
