// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = ['leftMask', 'rightMask'].map(name => ({
  id: name,
  label: name,
  min: 0,
  max: 2,
  step: 1,
  default: 1,
  options: ['Even rows', 'All rows', 'Odd rows']
}));
