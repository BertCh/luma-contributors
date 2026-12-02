// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'feed', label: 'feed', min: 0.015, max: 0.035, step: 0.001, default: 0.02},
  {id: 'kill', label: 'kill', min: 0.05, max: 0.065, step: 0.001, default: 0.059}
];
