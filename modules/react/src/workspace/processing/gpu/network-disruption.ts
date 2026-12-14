// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createCheckedNetworkEngine} from './gn-2-network-engine';

export default createCheckedNetworkEngine(
  'disruption',
  ['GPUNetworkServiceAreas', 'GPUNetworkCostMatrix', 'GPUNetworkAccessibility'],
  'WebGPU rounds each travel-time addition to float32, which can change near-tied facility assignments or trips at the budget boundary. Access totals use float32, so a small loss can disappear when larger opportunities remain.'
);
