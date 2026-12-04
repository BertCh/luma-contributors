// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

// The threshold and the variance band's live calibration scale.
export const parameters: GpuSceneParameter[] = [
  {id: 'threshold', label: 'threshold', min: -1.5, max: 1.5, step: 0.05, default: 0},
  {id: 'scale', label: 'scale', min: 0.25, max: 3, step: 0.05, default: 1}
];
