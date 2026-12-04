// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const DESTINATION_COLUMNS = 16;
export const DESTINATION_ROWS = 12;

export const parameters: GpuSceneParameter[] = [
  {
    id: 'pixelBounds[2]',
    label: 'pixelBounds[2]',
    min: 5,
    max: DESTINATION_COLUMNS,
    step: 1,
    default: 14
  },
  {
    id: 'pixelBounds[3]',
    label: 'pixelBounds[3]',
    min: 4,
    max: DESTINATION_ROWS,
    step: 1,
    default: 10
  }
];
