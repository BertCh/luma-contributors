// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'remainingRowCount',
    label: 'remainingRowCount',
    min: 0,
    max: 40,
    step: 8,
    default: 24,
    unit: 'rows'
  },
  {id: 'maximumContribution', label: 'maximumContribution', min: 3, max: 6, step: 1, default: 4}
];
