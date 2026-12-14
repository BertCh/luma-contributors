// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {ToolImplementation} from '../types';
import {CLOUD_PRECISION_DIFFERENCE, runCloudOnCPU} from './cp-2-cloud';

const cloudSurfaces: ToolImplementation = {
  run: input => runCloudOnCPU(input, 'surfaces'),
  difference: CLOUD_PRECISION_DIFFERENCE
};

export default cloudSurfaces;
