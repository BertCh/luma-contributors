// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'resolution', label: 'resolution', min: 7, max: 9, step: 1, default: 8},
  {id: 'cellCapacity', label: 'cellCapacity', min: 8, max: 64, step: 8, default: 32}
];
