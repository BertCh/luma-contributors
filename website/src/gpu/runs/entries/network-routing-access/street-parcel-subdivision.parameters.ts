// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'parameters.firstX', label: 'parameters.firstX', min: 0, max: 10, step: 0.25, default: 2},
  {id: 'parameters.secondX', label: 'parameters.secondX', min: 0, max: 10, step: 0.25, default: 6}
];
