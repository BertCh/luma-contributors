// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'footprints.heightReference',
    label: 'footprints.heightReference',
    min: 0,
    max: 1,
    step: 1,
    default: 0,
    options: ['ground', 'absolute']
  },
  {
    id: 'canopyHeight.scale',
    label: 'canopyHeight.scale',
    min: 0,
    max: 0.02,
    step: 0.001,
    default: 0.01,
    unit: 'm/cm'
  }
];
