// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createCheckedNetworkEngine} from './gn-1-network-engine';

export default createCheckedNetworkEngine(
  'route',
  ['GPUNetworkReachability', 'GPUNetworkPathExtraction'],
  'WebGPU rounds after each road segment, which can change the reported time or the chosen route when alternatives are nearly tied.'
);
