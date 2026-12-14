// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {MATERIALS} from '@luma-contributors/acoustics';
import {MATERIALS as MODAL_MATERIALS} from '@luma-contributors/acoustics/modal-analysis';
import {expect, test} from 'vitest';

test('re-exports modal material presets from the package root', () => {
  expect(MATERIALS).toBe(MODAL_MATERIALS);
});
