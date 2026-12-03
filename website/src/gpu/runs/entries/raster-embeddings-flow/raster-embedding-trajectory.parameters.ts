// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'baseYearIndex', label: 'baseYearIndex', min: 0, max: 3, step: 1, default: 0},
  {id: 'yearCount', label: 'yearCount', min: 4, max: 7, step: 1, default: 6}
];
