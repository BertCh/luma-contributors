// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'isovalue', label: 'isovalue', min: -0.28, max: 0.44, step: 0.04, default: 0},
  {id: 'grid.spacing', label: 'grid.spacing', min: 0.25, max: 0.75, step: 0.05, default: 0.5}
];
