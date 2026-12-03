// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'endmemberCount', label: 'endmemberCount', min: 2, max: 3, step: 1, default: 3},
  {id: 'maximumIterations', label: 'maximumIterations', min: 0, max: 4, step: 1, default: 1}
];
