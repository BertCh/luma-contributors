// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const MOSAIC_RULES = ['first-valid', 'highest-quality', 'closest-date', 'median'] as const;

export const parameters: GpuSceneParameter[] = [
  {
    id: 'rule',
    label: 'rule',
    min: 0,
    max: MOSAIC_RULES.length - 1,
    step: 1,
    default: 0,
    options: MOSAIC_RULES
  },
  {id: 'featherWidth', label: 'featherWidth', min: 0, max: 20, step: 1, default: 5, unit: 'px'},
  {id: 'balance', label: 'balance', min: 0, max: 1, step: 1, default: 0, options: ['false', 'true']}
];
