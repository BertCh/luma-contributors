// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'scale', label: 'scale', min: 0.00005, max: 0.0002, step: 0.00001, default: 0.0001},
  {id: 'offset', label: 'offset', min: -0.2, max: 0.05, step: 0.01, default: -0.1}
];
