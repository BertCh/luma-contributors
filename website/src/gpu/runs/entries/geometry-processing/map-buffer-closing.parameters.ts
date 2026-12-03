// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'radius', label: 'radius', min: 0.2, max: 2.2, step: 0.1, default: 1, unit: 'units'},
  {id: 'quadSegments', label: 'quadSegments', min: 1, max: 8, step: 1, default: 8}
];
