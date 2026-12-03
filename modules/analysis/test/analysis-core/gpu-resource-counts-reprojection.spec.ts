// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it, vi} from 'vitest';
import {GPURasterReprojection} from '../../src/raster-analysis/gpu-raster-reprojection';
import {readUint32, submitGraph} from '../../src/testing/gpu-contributor-test-utils';
import {getGPUResourceCounts} from '../../src/testing/gpu-resource-counts';
import {requireTestDevice} from '../../src/testing/require-test-device';
import {
  createReprojectionFixture,
  getReprojectionOracle,
  injectProjectionUploadFailure
} from './gpu-resource-counts-reprojection.test-utils';

it('rolls back real reprojection parameters and preserves every output word on retry', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const initial = getGPUResourceCounts();
  const fixture = createReprojectionFixture(device);
  try {
    const baseline = getGPUResourceCounts();
    const withParameters = {...baseline, buffers: baseline.buffers + 2};
    const run = async (failFirstUpload: boolean) => {
      fixture.resetOutputs();
      const {graph, props} = fixture.createAttempt();
      const contributor = new GPURasterReprojection(props);
      const fault = failFirstUpload ? injectProjectionUploadFailure(device) : undefined;
      let output: ReturnType<typeof getReprojectionOracle>;
      try {
        if (fault) {
          const register = vi.fn(() => graph.add(contributor));
          try {
            expect(register).toThrow(fault.error);
            expect(register.mock.results[0].value).toBe(fault.error);
            expect(fault.allocatedBuffers).toHaveLength(2);
            expect(fault.getCountsAtFailure()).toEqual(withParameters);
            expect(fault.allocatedBuffers.every(buffer => buffer.destroyed)).toBe(true);
            expect(getGPUResourceCounts(), 'after failed registration').toEqual(baseline);
          } finally {
            fault.restore();
          }
          const seededWords = [0xdeadbeef, 0xdeadbeef, 0xdeadbeef];
          expect(
            {
              valueWords: await readUint32(fixture.values),
              validityWords: await readUint32(fixture.validity)
            },
            'caller output words after rollback'
          ).toEqual({valueWords: seededWords, validityWords: seededWords});
        }

        // The upload fails before graph import or scheduling, so the same instance can retry.
        graph.add(contributor);
        expect(getGPUResourceCounts(), 'after successful registration').toEqual(withParameters);
        const compiled = graph.compile();
        try {
          expect(getGPUResourceCounts().buffers, 'graph scratch is live').toBeGreaterThan(
            withParameters.buffers
          );
          submitGraph(device, compiled);
          output = {
            valueWords: await readUint32(fixture.values),
            validityWords: await readUint32(fixture.validity)
          };
        } finally {
          compiled.destroy();
        }
        expect(getGPUResourceCounts(), 'after destroying only the graph').toEqual(withParameters);
      } finally {
        try {
          contributor.destroy();
        } finally {
          for (const buffer of fault?.allocatedBuffers ?? []) {
            if (!buffer.destroyed) buffer.destroy();
          }
        }
      }
      expect(getGPUResourceCounts(), 'after destroying the contributor').toEqual(baseline);
      expect(fixture.callerBuffers.every(buffer => !buffer.destroyed)).toBe(true);
      return output;
    };

    const ordinary = await run(false);
    expect(ordinary).toEqual(getReprojectionOracle());
    expect(await run(true)).toEqual(ordinary);
  } finally {
    try {
      await device.handle.queue.onSubmittedWorkDone();
    } finally {
      fixture.destroy();
    }
  }
  expect(getGPUResourceCounts(), 'after freeing caller buffers').toEqual(initial);
});
