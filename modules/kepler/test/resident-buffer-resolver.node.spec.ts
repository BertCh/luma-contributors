// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createRequire} from 'node:module';
import {Buffer} from '@luma.gl/core';
import {DynamicBuffer, resolveBufferBindingSource} from '@luma.gl/core/dynamic';
import {NullDevice} from '@luma.gl/core/test-utils';
import {expect, test} from 'vitest';

test('published backing resolver matches the DynamicBuffer-first branch across module formats', () => {
  const require = createRequire(import.meta.url);
  const commonjs: typeof import('@luma.gl/core/dynamic') = require('@luma.gl/core/dynamic');
  const device = new NullDevice({});
  const fixed = device.createBuffer({byteLength: 4, usage: Buffer.COPY_DST});
  const local = new DynamicBuffer(device, {
    byteLength: 4,
    usage: Buffer.COPY_DST
  });
  const foreign = new commonjs.DynamicBuffer(device, {
    byteLength: 4,
    usage: Buffer.COPY_DST
  });
  try {
    expect(commonjs.DynamicBuffer).not.toBe(DynamicBuffer);
    expect(resolveBufferBindingSource(fixed)).toBe(fixed);
    for (const buffer of [local, foreign]) {
      const backing = buffer.buffer;
      expect(resolveBufferBindingSource(buffer)).toBe(
        buffer instanceof DynamicBuffer ? backing : buffer
      );
      expect(buffer.resize({byteLength: 64})).toBe(true);
      expect(buffer.buffer).not.toBe(backing);
      expect(resolveBufferBindingSource(buffer)).toBe(
        buffer instanceof DynamicBuffer ? buffer.buffer : buffer
      );
    }
    expect(commonjs.resolveBufferBindingSource(foreign)).toBe(foreign.buffer);
    expect(commonjs.resolveBufferBindingSource(local)).toBe(local);
  } finally {
    foreign.destroy();
    local.destroy();
    fixed.destroy();
    device.destroy();
  }
});
