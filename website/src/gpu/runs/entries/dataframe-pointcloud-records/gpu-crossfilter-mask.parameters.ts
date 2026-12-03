// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'range[0]', label: 'x range[0]', min: 0.08, max: 0.92, step: 0.01, default: 0.38},
  {id: 'range[1]', label: 'y range[1]', min: 0.08, max: 0.92, step: 0.01, default: 0.62}
];
