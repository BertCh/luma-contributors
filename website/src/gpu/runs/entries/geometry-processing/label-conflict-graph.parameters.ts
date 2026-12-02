// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'maximumPairs', label: 'maximumPairs', min: 1, max: 16, step: 1, default: 16},
  {id: 'boxWidth', label: 'Data: moving box width', min: 2, max: 12, step: 1, default: 6}
];
