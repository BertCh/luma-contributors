// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createCheckedNetworkEngine} from './gn-2-network-engine';

export default createCheckedNetworkEngine(
  'bands',
  ['GPUNetworkServiceAreas'],
  'WebGPU rounds each travel-time addition to float32, which can move a demand point across a band boundary or change which facility wins a tie. Band demand totals use float32 weights and sums.'
);
