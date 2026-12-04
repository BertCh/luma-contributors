// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'mixing', label: 'mixing', min: 0, max: 1, step: 0.05, default: 0.65},
  {id: 'precision', label: 'precision', min: 0.25, max: 4, step: 0.25, default: 1.25}
];
