// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it, vi} from 'vitest';
import {GPURasterReprojection} from '../../src/raster-analysis/gpu-raster-reprojection';
import {createNullWebGPUDevice} from '../../src/testing/gpu-contributor-test-utils';
import {getGPUResourceCounts} from '../../src/testing/gpu-resource-counts';
import {
  createReprojectionFixture,
  getReprojectionOracle,
  injectProjectionUploadFailure
} from './gpu-resource-counts-reprojection.test-utils';

it('maps the two destination centers to source columns 1 and 2 of row 1', () => {
  // 37.5 and -6.25 are exactly representable float32 values. The final word is unused capacity.
  expect(getReprojectionOracle()).toEqual({
    valueWords: [0x42160000, 0xc0c80000, 0xdeadbeef],
    validityWords: [1, 1, 0xdeadbeef]
  });
});

it('refuses undersized reprojection output before allocating owned parameters', () => {
  const device = createNullWebGPUDevice();
  try {
    const fixture = createReprojectionFixture(device);
    try {
      const baseline = getGPUResourceCounts();
      const {graph, props} = fixture.createAttempt();
      const allocations = vi.spyOn(device, 'createBuffer');
      try {
        const shortValues = graph.createDataView(props.output.values.buffer, {
          format: 'float32',
          length: 1
        });
        expect(
          () =>
            new GPURasterReprojection({...props, output: {...props.output, values: shortValues}})
        ).toThrow(/^resource-count-reprojection output\.values must hold at least 2 entries$/);
        expect(allocations).not.toHaveBeenCalled();
        expect(getGPUResourceCounts()).toEqual(baseline);
      } finally {
        allocations.mockRestore();
      }
    } finally {
      fixture.destroy();
    }
  } finally {
    device.destroy();
  }
});

it('releases both owned parameters after a failed upload and retries on the same graph', () => {
  const device = createNullWebGPUDevice();
  try {
    const fixture = createReprojectionFixture(device);
    try {
      const baseline = getGPUResourceCounts();
      const {graph, props} = fixture.createAttempt();
      const contributor = new GPURasterReprojection(props);
      const fault = injectProjectionUploadFailure(device);
      const register = vi.fn(() => graph.add(contributor));
      try {
        try {
          expect(register).toThrow(fault.error);
          expect(register.mock.results[0].value).toBe(fault.error);
          expect(fault.allocatedBuffers).toHaveLength(2);
          expect(fault.getCountsAtFailure()).toEqual({...baseline, buffers: baseline.buffers + 2});
          expect(fault.allocatedBuffers.every(buffer => buffer.destroyed)).toBe(true);
          expect(getGPUResourceCounts(), 'after failed registration').toEqual(baseline);
        } finally {
          fault.restore();
        }

        register();
        expect(getGPUResourceCounts(), 'after successful registration').toEqual({
          ...baseline,
          buffers: baseline.buffers + 2
        });
        contributor.destroy();
        expect(getGPUResourceCounts(), 'after destroying the contributor').toEqual(baseline);
        expect(fixture.callerBuffers.every(buffer => !buffer.destroyed)).toBe(true);
      } finally {
        try {
          contributor.destroy();
        } finally {
          for (const buffer of fault.allocatedBuffers) {
            if (!buffer.destroyed) buffer.destroy();
          }
        }
      }
      expect(getGPUResourceCounts(), 'after repeated destroy').toEqual(baseline);
    } finally {
      fixture.destroy();
    }
  } finally {
    device.destroy();
  }
});
