// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {ToolImplementation} from '../types';
import {requireColumnDevice, runColumnGraph} from './column-graph';
import {addLinearFit, assembleLinearFit, LINEAR_CONTRIBUTOR, readLinearFit} from './gs-2-linear';
import {checkModelCapacity, getModelFields, packModel} from './gs-2-model';

const CONTRIBUTORS = [LINEAR_CONTRIBUTOR] as const;

const regression: ToolImplementation = {
  contributors: CONTRIBUTORS,
  difference:
    'WebGPU fits in float32, so estimates and diagnostics can round differently. The CPU can fit some nearly collinear datasets that WebGPU rejects.',
  async run(input) {
    const device = requireColumnDevice(input);
    const names = getModelFields(input.values);
    checkModelCapacity(device, input.rows.length, names.length, 'linear');
    const packed = packModel(input, names, 'linear');
    return runColumnGraph(input, 'regression', async context => {
      const output = addLinearFit(context, packed, names.length);
      await context.submit();
      const fit = await readLinearFit(input, output, packed.completeCount);
      return assembleLinearFit(input, names, fit, CONTRIBUTORS);
    });
  }
};

export default regression;
