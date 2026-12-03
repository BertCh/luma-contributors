// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'radius', label: 'radius', min: 0.75, max: 5, step: 0.25, default: 2.75, unit: 'm'},
  {id: 'power', label: 'power', min: 0.5, max: 6, step: 0.25, default: 2}
];
