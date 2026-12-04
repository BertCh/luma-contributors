// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'nodeCapacity', label: 'nodeCapacity', min: 3, max: 4, step: 1, default: 4},
  {id: 'edgeCapacity', label: 'edgeCapacity', min: 1, max: 3, step: 1, default: 3}
];
