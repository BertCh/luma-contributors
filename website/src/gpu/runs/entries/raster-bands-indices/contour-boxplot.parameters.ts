// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'isovalue', label: 'isovalue', min: -0.12, max: 0.12, step: 0.01, default: 0},
  {id: 'epsilon', label: 'epsilon', min: 0, max: 0.5, step: 0.01, default: 0.2}
];
