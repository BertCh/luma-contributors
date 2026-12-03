// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'maximumAppearances', label: 'maximumAppearances', min: 0, max: 4, step: 1, default: 3},
  {id: 'opacityIncrease', label: 'opacityIncrease', min: 0.25, max: 1, step: 0.125, default: 0.5}
];
