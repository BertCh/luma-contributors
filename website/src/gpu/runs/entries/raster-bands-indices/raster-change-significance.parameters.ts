// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

// The live covariance band and the after mean band's calibration offset.
export const parameters: GpuSceneParameter[] = [
  {id: 'covariance', label: 'covariance', min: -0.75, max: 1, step: 0.05, default: 0.45},
  {id: 'offset', label: 'offset', min: -1, max: 1, step: 0.05, default: 0}
];
