// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createCheckedNetworkEngine} from './gn-1-network-engine';

export default createCheckedNetworkEngine(
  'nearest',
  ['GPUNetworkServiceAreas', 'GPUGather'],
  'WebGPU rounds after each road segment. Nearly equal trips can tie at that precision, in which case the earliest facility row wins.'
);
