// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createCheckedNetworkEngine} from './gn-2-network-engine';

export default createCheckedNetworkEngine(
  'catchment',
  ['GPUNetworkCostMatrix', 'GPUNetworkAccessibility'],
  'WebGPU rounds each travel-time addition to float32, so a point near the budget boundary can enter or leave a catchment. Reachable demand totals use float32 weights and sums.'
);
