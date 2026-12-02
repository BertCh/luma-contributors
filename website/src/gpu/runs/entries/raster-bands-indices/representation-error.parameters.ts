// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'tolerance', label: 'tolerance', min: 0, max: 5, step: 0.25, default: 2},
  {id: 'dataRange', label: 'dataRange', min: 5, max: 50, step: 1, default: 20}
];
