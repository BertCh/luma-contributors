// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'minimumLevelOfDetection',
    label: 'minimumLevelOfDetection',
    min: 0,
    max: 30,
    step: 0.5,
    default: 0,
    unit: 'm'
  },
  {
    id: 'registrationError',
    label: 'registrationError',
    min: 0,
    max: 15,
    step: 0.25,
    default: 0,
    unit: 'm'
  }
];
