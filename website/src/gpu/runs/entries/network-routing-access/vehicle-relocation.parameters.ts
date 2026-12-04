// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'vehicleCapacities', label: 'vehicleCapacities', min: 2, max: 3, step: 1, default: 3},
  {id: 'customerDemands', label: 'customerDemands', min: 1, max: 2, step: 1, default: 1}
];
