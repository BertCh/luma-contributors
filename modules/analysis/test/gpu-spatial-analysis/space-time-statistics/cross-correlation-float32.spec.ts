// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {GPUSpaceTimeCrossCorrelation} from '../../../src/gpu-spatial-analysis/space-time-statistics/gpu-space-time-cross-correlation';
import {readFloat32, readUint32} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {WeightsRig} from '../spatial-weights/spatial-weights-harness';

it('correlates finite large observations without overflowing variance products or means', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  for (const scale of [1e-37, 1e10, 1e20, 8e37]) {
    const rig = new WeightsRig(device);
    try {
      const first = new Float32Array([1, 2, 3, 4].map(value => value * scale));
      const second = Float32Array.from(first, value => -value);
      const correlations = rig.output('float32', 1);
      const pValues = rig.output('float32', 1);
      rig.run(
        new GPUSpaceTimeCrossCorrelation({
          first: rig.input(first, 'float32', 4),
          second: rig.input(second, 'float32', 4),
          layout: 'cell-major',
          cellCount: 1,
          periodCount: 4,
          lags: [0],
          output: {correlations: correlations.view, pValues: pValues.view}
        })
      );
      expect((await readFloat32(correlations.buffer, 1))[0]).toBeCloseTo(-1, 6);
      expect((await readFloat32(pValues.buffer, 1))[0]).toBeLessThan(1e-10);
    } finally {
      rig.destroy();
    }
  }
});

it('preserves perfect correlations with positive or negative offsets in either series', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rig = new WeightsRig(device);
  try {
    const ordinary = [0, 1, 2, 3];
    const positive = ordinary.map(value => value + 12000000);
    const negative = ordinary.map(value => value - 12000000);
    const first = Float32Array.from([...positive, ...negative, ...ordinary, ...ordinary]);
    const second = Float32Array.from([...ordinary, ...ordinary, ...positive, ...negative]);
    const correlations = rig.output('float32', 4);
    const pValues = rig.output('float32', 4);
    rig.run(
      new GPUSpaceTimeCrossCorrelation({
        first: rig.input(first, 'float32', 16),
        second: rig.input(second, 'float32', 16),
        layout: 'cell-major',
        cellCount: 4,
        periodCount: 4,
        lags: [0],
        output: {correlations: correlations.view, pValues: pValues.view}
      })
    );
    expect(await readFloat32(correlations.buffer, 4)).toEqual([1, 1, 1, 1]);
    expect(await readFloat32(pValues.buffer, 4)).toEqual([0, 0, 0, 0]);
  } finally {
    rig.destroy();
  }
});

it('keeps an exact correlation when a translated series has an odd range', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rig = new WeightsRig(device);
  try {
    const ordinary = [1, 2, 3, 4];
    const translated = ordinary.map(value => value + 12000000);
    const first = Float32Array.from([...translated, ...ordinary, ...ordinary]);
    const second = Float32Array.from([...ordinary, ...translated, ...ordinary]);
    const correlations = rig.output('float32', 3);
    const pValues = rig.output('float32', 3);
    rig.run(
      new GPUSpaceTimeCrossCorrelation({
        first: rig.input(first, 'float32', 12),
        second: rig.input(second, 'float32', 12),
        layout: 'cell-major',
        cellCount: 3,
        periodCount: 4,
        lags: [0],
        output: {correlations: correlations.view, pValues: pValues.view}
      })
    );
    expect(await readFloat32(correlations.buffer, 3)).toEqual([1, 1, 1]);
    expect(await readFloat32(pValues.buffer, 3)).toEqual([0, 0, 0]);
  } finally {
    rig.destroy();
  }
});

it('counts a narrow tiny series in either input', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rig = new WeightsRig(device);
  try {
    const ordinary = [0, 1, 2, 3];
    const tiny = ordinary.map(value => 2 ** -120 + value * 2 ** -143);
    const first = Float32Array.from([...tiny, ...ordinary]);
    const second = Float32Array.from([...ordinary, ...tiny]);
    const correlations = rig.output('float32', 2);
    const pValues = rig.output('float32', 2);
    const adjustedPValues = rig.output('float32', 2);
    const testedCount = rig.output('uint32', 1);
    rig.run(
      new GPUSpaceTimeCrossCorrelation({
        first: rig.input(first, 'float32', 8),
        second: rig.input(second, 'float32', 8),
        layout: 'cell-major',
        cellCount: 2,
        periodCount: 4,
        lags: [0],
        output: {
          correlations: correlations.view,
          pValues: pValues.view,
          adjustedPValues: adjustedPValues.view,
          testedCount: testedCount.view
        }
      })
    );
    expect(await readFloat32(correlations.buffer, 2)).toEqual([1, 1]);
    expect(await readFloat32(pValues.buffer, 2)).toEqual([0, 0]);
    expect(await readFloat32(adjustedPValues.buffer, 2)).toEqual([0, 0]);
    expect(await readUint32(testedCount.buffer, 1)).toEqual([2]);
  } finally {
    rig.destroy();
  }
});
