// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {CPULineSimplificationOperation} from '../../../src/gpu-spatial-analysis/line-simplification/cpu-line-simplification-operation';
import {
  GPULineSimplificationOperation,
  type LineSimplificationOperationProps
} from '../../../src/gpu-spatial-analysis/line-simplification/gpu-line-simplification-operation';
import {getGPULineSimplificationParameterValues} from '../../../src/gpu-spatial-analysis/line-simplification/line-simplification-parameters';
import {GPUTrajectoryTrackRelativeTimes} from '../../../src/gpu-spatial-analysis/trajectory-cleaning/gpu-trajectory-track-relative-times';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {runOperationGraph} from '../../utils/mixed-execution-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {WORD_TIME_LINES} from './movement-oracle';

const OPERATIONS = [GPULineSimplificationOperation, CPULineSimplificationOperation];

it('matches the hand-computed importance and selection for word and relative float times', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {positions, lineOffsets, timestamps, relativeTimes, importance} = WORD_TIME_LINES;
  const props: LineSimplificationOperationProps = {
    positions: 'positions',
    lineOffsets: 'offsets',
    timestamps: 'times',
    parameters: 'parameters',
    importance: 'importance',
    rowCount: 9,
    lineCount: 4,
    capacity: 9,
    metric: 'time-ratio',
    maximumIterations: 4,
    output: {
      ids: 'ids',
      lineCounts: 'lineCounts',
      outputMask: 'mask',
      status: {
        count: 'count',
        overflow: 'overflow',
        requiredCount: 'required',
        converged: 'converged'
      }
    }
  };
  const timeColumns = [
    {format: 'uint32x2', values: timestamps},
    {format: 'float32', values: relativeTimes}
  ] as const;
  for (const Operation of OPERATIONS) {
    for (const times of timeColumns) {
      const result = await runOperationGraph(device, {
        inputs: {
          positions: {format: 'float32x2', values: positions},
          offsets: {format: 'uint32', values: lineOffsets},
          times,
          parameters: {
            format: 'float32',
            values: getGPULineSimplificationParameterValues({tolerance: 3})
          }
        },
        operations: [
          new Operation({
            ...props,
            temporalContext: {
              unit: 'nanosecond',
              epoch: times.format === 'uint32x2' ? 'unix' : 0n,
              axis: {kind: 'irregular'},
              encoding: times.format === 'uint32x2' ? 'int64-words' : 'float32-relative'
            }
          })
        ],
        outputs: [
          'importance',
          'ids',
          'lineCounts',
          'mask',
          'count',
          'overflow',
          'required',
          'converged'
        ]
      });
      expect(Array.from(result['importance'])).toEqual(importance);
      expect(Array.from(result['mask'])).toEqual([1, 0, 1, 1, 1, 1, 1, 0, 1]);
      expect(Array.from(result['ids'].subarray(0, 7))).toEqual([0, 2, 3, 4, 5, 6, 8]);
      expect(Array.from(result['lineCounts'])).toEqual([2, 0, 3, 2]);
      expect(Array.from(result['count'])).toEqual([7]);
      expect(Array.from(result['required'])).toEqual([7]);
      expect(Array.from(result['overflow'])).toEqual([0]);
      expect(Array.from(result['converged'])).toEqual([1]);
    }
  }
});

it('converts one row per invocation and preserves unwritten rows around packed tracks', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const timeBuffer = createInputBuffer(device, WORD_TIME_LINES.timestamps);
  const scenarios = [
    {offsets: [1, 1, 3, 3, 6], expected: [-7, 0, 3, 0, 1, 4, -7, -7, -7]},
    {offsets: [6, 6, 99, 100, 100], expected: [-7, -7, -7, -7, -7, -7, 0, 2 ** 32, 2 ** 33]},
    {offsets: [9], expected: Array<number>(9).fill(-7)}
  ];
  try {
    for (const {offsets, expected} of scenarios) {
      const offsetBuffer = createInputBuffer(device, Uint32Array.from(offsets));
      const outputBuffer = createOutputBuffer(device, 9);
      try {
        outputBuffer.write(new Float32Array(9).fill(-7));
        const graph = new GPUCommandGraph(device);
        graph.add(
          new GPUTrajectoryTrackRelativeTimes({
            timestamps: importGraphBuffer(graph, 'times', timeBuffer, 'uint32x2', 9),
            trackOffsets: importGraphBuffer(
              graph,
              'offsets',
              offsetBuffer,
              'uint32',
              offsets.length
            ),
            output: importGraphBuffer(graph, 'relative-times', outputBuffer, 'float32', 9)
          })
        );
        const compiled = graph.compile();
        try {
          submitGraph(device, compiled);
          expect(await readFloat32(outputBuffer, 9)).toEqual(expected);
        } finally {
          compiled.destroy();
        }
      } finally {
        outputBuffer.destroy();
        offsetBuffer.destroy();
      }
    }
  } finally {
    timeBuffer.destroy();
  }
});

it('accepts empty word time vectors in the operation path', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  for (const Operation of OPERATIONS) {
    const result = await runOperationGraph(device, {
      inputs: {
        positions: {format: 'float32x2', values: new Float32Array()},
        offsets: {format: 'uint32', values: Uint32Array.of(0, 0)},
        times: {format: 'uint32x2', values: new Uint32Array()}
      },
      operations: [
        new Operation({
          positions: 'positions',
          lineOffsets: 'offsets',
          timestamps: 'times',
          importance: 'importance',
          rowCount: 0,
          lineCount: 1,
          metric: 'time-ratio',
          output: {status: {converged: 'converged', iterationCount: 'iterationCount'}}
        })
      ],
      outputs: ['importance', 'converged', 'iterationCount']
    });
    expect(result['importance']).toHaveLength(0);
    expect(Array.from(result['converged'])).toEqual([1]);
    expect(Array.from(result['iterationCount'])).toEqual([1]);
  }
});
