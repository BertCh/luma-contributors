// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'maximumIterations', label: 'maximumIterations', min: 0, max: 32, step: 1, default: 32},
  {id: 'outputCapacity', label: 'output.ids.length', min: 2, max: 24, step: 1, default: 24}
];
