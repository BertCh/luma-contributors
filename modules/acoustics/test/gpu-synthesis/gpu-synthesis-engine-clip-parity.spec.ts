// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {test} from 'vitest';
import {requireTestDevice} from '../../../analysis/test/utils/require-test-device';
import {GPUSynthesisEngine} from '../../src/gpu-synthesis/gpu-synthesis-engine';
import {expectEngineClipParity} from './clip-parity-helpers';

test('the GPU synthesis engine matches percussion clips and measures harp differences', {
  timeout: 120_000
}, async () => {
  const device = await getWebGPUTestDevice('core-max');
  requireTestDevice(device);
  await expectEngineClipParity(
    'GPU engine',
    props => new GPUSynthesisEngine({...props, device}),
    1e-4
  );
});
