// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'mappedAreas[0]', label: 'mappedAreas[0]', min: 15, max: 100, step: 1, default: 75},
  {id: 'mappedAreas[1]', label: 'mappedAreas[1]', min: 10, max: 65, step: 1, default: 25}
];
