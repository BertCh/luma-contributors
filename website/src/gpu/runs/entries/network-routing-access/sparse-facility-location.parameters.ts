// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'maximumFacilityCount', label: 'maximumFacilityCount', min: 1, max: 6, step: 1, default: 3},
  {id: 'cutoffDistance', label: 'cutoffDistance', min: 2, max: 9, step: 0.5, default: 5}
];
