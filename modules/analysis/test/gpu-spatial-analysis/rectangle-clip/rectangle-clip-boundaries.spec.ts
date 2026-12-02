// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {GPURectangleClip} from '../../../src/gpu-spatial-analysis/rectangle-clip/gpu-rectangle-clip';
import {requireTestDevice} from '../../utils/require-test-device';
import {RecipeTestFixture} from '../recipes/recipe-harness';
import {LINE_BOUNDARY_FIXTURES} from './rectangle-clip-boundary-fixtures';

it.each(LINE_BOUNDARY_FIXTURES)('clips a line at the $name in both directions', async clip => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = new RecipeTestFixture(device, 'rectangle-clip-boundaries');
  try {
    const positions = fixture.output('out-positions', 'float32x2', 4);
    const offsets = fixture.output('out-offsets', 'uint32', 3);
    const count = fixture.output('count', 'uint32', 1);
    const overflow = fixture.output('overflow', 'uint32', 1);
    fixture.graph.add(
      new GPURectangleClip({
        geometryType: 'lines',
        positions: fixture.input('positions', Float32Array.from(clip.coordinates), 'float32x2', 4),
        lineOffsets: fixture.input('offsets', Uint32Array.of(0, 2, 4), 'uint32', 3),
        parameters: fixture.parameters('bounds', 'float32', Float32Array.from(clip.bounds)),
        output: {
          positions: positions.view,
          lineOffsets: offsets.view,
          status: {
            count: count.view,
            overflow: overflow.view
          }
        }
      })
    );
    fixture.run();
    expect(await fixture.readUint32(count, 1)).toEqual([2]);
    expect(await fixture.readUint32(overflow, 1)).toEqual([0]);
    expect(await fixture.readUint32(offsets, 3)).toEqual([0, 2, 4]);
    expect(await fixture.readFloat32(positions, 8)).toEqual(clip.expected);
  } finally {
    fixture.destroy();
  }
});
