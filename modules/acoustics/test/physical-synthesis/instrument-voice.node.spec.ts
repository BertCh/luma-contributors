// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {InstrumentVoice} from '@luma-contributors/acoustics/physical-synthesis';
import {expect, test} from 'vitest';

test('a silent instrument voice leaves the mix buffer intact', () => {
  const voice = {
    sampleRate: 48000,
    modeCount: 0,
    excite() {},
    renderBlock(_output: Float32Array, _frameOffset: number, _frameCount: number) {},
    getModalAmplitudes() {},
    reset() {}
  } satisfies InstrumentVoice;
  const output = new Float32Array([1, 0, 0, -1]);
  voice.renderBlock(output, 1, 2);
  expect(output).toEqual(new Float32Array([1, 0, 0, -1]));
});
