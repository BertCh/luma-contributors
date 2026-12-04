// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../../src/analysis-core/kernels/gpu-contributor-utils';
import {addClockEncounters} from '../../../../src/gpu-spatial-analysis/trajectory-encounters/clock-encounters';
import {
  GPUTrajectoryConvoys,
  getGPUTrajectoryConvoyParameterValues
} from '../../../../src/gpu-spatial-analysis/trajectory-encounters/convoys/index';
import {getGPUTrajectoryClockParameterValues} from '../../../../src/gpu-spatial-analysis/trajectory-interpolation/trajectory-clock-parameters';
import {
  createInputBuffer,
  createOutputBuffer,
  readUint32,
  submitGraph
} from '../../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../../utils/require-test-device';

function createFixture(device: Device, hitCapacity: number, outputCapacity: number) {
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  const destinations = new Map<string, Buffer>();
  const input = (values: Float32Array | Uint32Array) => {
    const buffer = createInputBuffer(device, values);
    buffers.push(buffer);
    return buffer;
  };
  const output = (name: string, length = 1) => {
    const buffer = createOutputBuffer(device, length);
    buffers.push(buffer);
    buffer.write(new Uint32Array(Math.max(1, length)).fill(0xffffffff));
    destinations.set(name, buffer);
    return importGraphBuffer(graph, name, buffer, 'uint32', length);
  };
  const read = (name: string, length = 1) => readUint32(destinations.get(name)!, length);

  try {
    const positions = input(new Float32Array(12));
    const clock = getGPUTrajectoryClockParameterValues({start: 0, step: 1});
    const hits = {
      leftRows: output('hit-left', outputCapacity),
      rightRows: output('hit-right', outputCapacity),
      buckets: output('hit-buckets', outputCapacity),
      status: {
        count: output('hit-count'),
        requiredCount: output('hit-required-count'),
        overflow: output('hit-overflow'),
        candidateOverflow: output('hit-candidate-overflow'),
        complete: output('hit-complete')
      }
    };
    addClockEncounters(graph, {
      id: 'handoff-encounters',
      positions: importGraphBuffer(graph, 'positions', positions, 'float32x2', 6),
      timestamps: importGraphBuffer(
        graph,
        'timestamps',
        input(Float32Array.of(0, 1, 2, 0, 1, 2)),
        'float32',
        6
      ),
      trackOffsets: importGraphBuffer(
        graph,
        'track-offsets',
        input(Uint32Array.of(0, 3, 6)),
        'uint32',
        3
      ),
      clock: importGraphBuffer(graph, 'clock', input(clock), 'float32', clock.length),
      bucketCount: 3,
      distance: importGraphBuffer(graph, 'distance', input(Float32Array.of(1)), 'float32', 1),
      cellSize: 1,
      bounds: [-1, -1, 5, 1],
      hitCapacity,
      output: {
        pairs: {
          ids: output('pair-left'),
          partners: output('pair-right'),
          firstBuckets: output('pair-first-bucket'),
          bucketCounts: output('pair-bucket-count'),
          status: {count: output('pair-count'), overflow: output('pair-overflow')}
        },
        hits,
        status: {candidateOverflow: output('encounter-candidate-overflow')}
      }
    });
    graph.add(
      new GPUTrajectoryConvoys({
        id: 'handoff-convoys',
        edges: hits,
        trackCount: 2,
        bucketCount: 3,
        maximumIterations: 2,
        parameters: importGraphBuffer(
          graph,
          'convoy-parameters',
          input(
            getGPUTrajectoryConvoyParameterValues({minimumGroupSize: 2, minimumBucketCount: 2})
          ),
          'uint32',
          2
        ),
        output: {
          ids: output('convoy-id'),
          firstBuckets: output('convoy-first-bucket'),
          lastBuckets: output('convoy-last-bucket'),
          memberMasks: output('convoy-members'),
          status: {
            count: output('convoy-count'),
            requiredCount: output('convoy-required-count'),
            overflow: output('convoy-overflow'),
            candidateOverflow: output('convoy-candidate-overflow'),
            inputIncomplete: output('convoy-input-incomplete'),
            invalidCount: output('convoy-invalid-count'),
            complete: output('convoy-complete'),
            converged: output('convoy-converged'),
            iterationCount: output('convoy-iteration-count'),
            iterationLimitReached: output('convoy-iteration-limit-reached')
          }
        }
      })
    );
    const compiled = graph.compile();
    return {
      async run(secondHitBucket: 1 | 2) {
        positions.write(
          Float32Array.of(
            0,
            0,
            0,
            0,
            0,
            0,
            0.5,
            0,
            secondHitBucket === 1 ? 0.5 : 3,
            0,
            secondHitBucket === 2 ? 0.5 : 3,
            0
          )
        );
        submitGraph(device, compiled);
        const [hitCount] = await read('hit-count');
        expect(hitCount).toBeLessThanOrEqual(outputCapacity);
        return {
          pair: {
            count: (await read('pair-count'))[0],
            overflow: (await read('pair-overflow'))[0],
            left: (await read('pair-left'))[0],
            right: (await read('pair-right'))[0],
            firstBucket: (await read('pair-first-bucket'))[0],
            bucketCount: (await read('pair-bucket-count'))[0]
          },
          hits: {
            count: hitCount,
            requiredCount: (await read('hit-required-count'))[0],
            overflow: (await read('hit-overflow'))[0],
            candidateOverflow: (await read('hit-candidate-overflow'))[0],
            complete: (await read('hit-complete'))[0],
            leftRows: hitCount ? await read('hit-left', hitCount) : [],
            rightRows: hitCount ? await read('hit-right', hitCount) : [],
            buckets: hitCount ? await read('hit-buckets', hitCount) : []
          },
          convoy: {
            count: (await read('convoy-count'))[0],
            firstBucket: (await read('convoy-first-bucket'))[0],
            lastBucket: (await read('convoy-last-bucket'))[0],
            memberMask: (await read('convoy-members'))[0],
            candidateOverflow: (await read('convoy-candidate-overflow'))[0],
            inputIncomplete: (await read('convoy-input-incomplete'))[0],
            complete: (await read('convoy-complete'))[0]
          }
        };
      },
      destroy() {
        compiled.destroy();
        for (const buffer of buffers) buffer.destroy();
      }
    };
  } catch (error) {
    for (const buffer of buffers) buffer.destroy();
    throw error;
  }
}

it('feeds consecutive and gapped encounter histories into convoys with identical all-time pairs', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createFixture(device, 4, 3);
  try {
    const consecutive = await fixture.run(1);
    const gapped = await fixture.run(2);

    expect(consecutive.pair).toEqual({
      count: 1,
      overflow: 0,
      left: 0,
      right: 1,
      firstBucket: 0,
      bucketCount: 2
    });
    expect(gapped.pair).toEqual(consecutive.pair);
    expect(consecutive.hits).toEqual({
      count: 2,
      requiredCount: 2,
      overflow: 0,
      candidateOverflow: 0,
      complete: 1,
      leftRows: [0, 0],
      rightRows: [1, 1],
      buckets: [0, 1]
    });
    expect(gapped.hits).toEqual({...consecutive.hits, buckets: [0, 2]});
    expect(consecutive.convoy).toEqual({
      count: 1,
      firstBucket: 0,
      lastBucket: 1,
      memberMask: 3,
      candidateOverflow: 0,
      inputIncomplete: 0,
      complete: 1
    });
    expect(gapped.convoy).toMatchObject({
      count: 0,
      candidateOverflow: 0,
      inputIncomplete: 0,
      complete: 1
    });
  } finally {
    fixture.destroy();
  }
});

it.each([
  {
    name: 'hit output truncation',
    hitCapacity: 4,
    outputCapacity: 1,
    requiredCount: 2,
    overflow: 1,
    candidateOverflow: 0
  },
  {
    name: 'hit scratch overflow',
    hitCapacity: 1,
    outputCapacity: 3,
    requiredCount: 1,
    overflow: 0,
    candidateOverflow: 1
  }
])('reports $name to the convoy consumer', async ({
  hitCapacity,
  outputCapacity,
  requiredCount,
  overflow,
  candidateOverflow
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createFixture(device, hitCapacity, outputCapacity);
  try {
    const result = await fixture.run(1);
    expect(result.hits).toMatchObject({
      count: 1,
      requiredCount,
      overflow,
      candidateOverflow,
      complete: 0
    });
    expect(result.hits.leftRows).toEqual([0]);
    expect(result.hits.rightRows).toEqual([1]);
    expect(result.convoy).toMatchObject({
      count: 0,
      candidateOverflow: 1,
      inputIncomplete: 1,
      complete: 0
    });
  } finally {
    fixture.destroy();
  }
});
