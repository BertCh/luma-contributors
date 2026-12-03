// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) Robert Christie
// SPDX-FileCopyrightText: Copyright (c) Rigi contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'radius', label: 'radius', min: 1, max: 5, step: 1, default: 1, unit: 'px'},
  {id: 'threshold', label: 'threshold', min: 0.03, max: 0.6, step: 0.01, default: 0.35}
];
