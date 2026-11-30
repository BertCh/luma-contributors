// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

// Both settings are per-frame. A maximumWeight below two lets later views have more influence.
export const parameters: GpuSceneParameter[] = [
  {id: 'truncation', label: 'truncation', min: 16, max: 120, step: 8, default: 48, unit: 'm'},
  {
    id: 'maximumWeight',
    label: 'maximumWeight',
    min: 0.25,
    max: 2,
    step: 0.25,
    default: 2
  }
];
