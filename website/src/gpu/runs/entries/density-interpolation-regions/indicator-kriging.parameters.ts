// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'range', label: 'variograms[1].range', min: 0.2, max: 3, step: 0.1, default: 2},
  {id: 'neighborCount', label: 'neighborCount', min: 1, max: 3, step: 1, default: 3}
];
