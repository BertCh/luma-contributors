// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {runInNewContext} from 'node:vm';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  computeLineSimplificationOnCPU,
  CPULineSimplificationOperation
} from '../../../src/gpu-spatial-analysis/line-simplification/cpu-line-simplification-operation';
import {
  GPULineSimplification,
  type GPULineSimplificationProps
} from '../../../src/gpu-spatial-analysis/line-simplification/gpu-line-simplification';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';
import {WORD_TIME_LINES} from './movement-oracle';

function createProps(graph: GPUCommandGraph): GPULineSimplificationProps {
  return {
    positions: createTransientView(graph, 'positions', 'float32x2', 6),
    timestamps: createTransientView(graph, 'timestamps', 'uint32x2', 6),
    importance: createTransientView(graph, 'importance', 'float32', 6),
    lineOffsets: createTransientView(graph, 'offsets', 'uint32', 4),
    metric: 'time-ratio',
    maximumIterations: 3,
    temporalContext: {
      unit: 'nanosecond',
      epoch: 'unix',
      axis: {kind: 'irregular'},
      encoding: 'int64-words'
    }
  };
}

it('declares one word conversion before TD-TR and includes it in the node estimate', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const props = createProps(graph);
    const contributor = new GPULineSimplification(props);
    props.timestamps = undefined;
    const nodes = contributor.getCommandNodes(graph);
    const conversion = nodes[0];
    expect(conversion?.id).toBe('line-simplification-relative-times-convert');
    expect(conversion?.workload?.maximumInvocationCount).toBe(6);
    expect(conversion?.type === 'compute' && conversion.kernel?.source).toContain(
      'let track = findTrack(index);'
    );
    expect(nodes).toHaveLength(contributor.estimatedCommandNodeCount);

    const relativeGraph = new GPUCommandGraph(device);
    const relative = new GPULineSimplification({
      ...createProps(relativeGraph),
      timestamps: createTransientView(relativeGraph, 'relative', 'float32', 6),
      temporalContext: undefined
    });
    expect(relative.getCommandNodes(relativeGraph)[0]?.id).toBe('line-simplification-rounds-reset');
    expect(relative.estimatedCommandNodeCount).toBe(contributor.estimatedCommandNodeCount - 1);
  } finally {
    device.destroy();
  }
});

it('refuses missing, wrong-format, short, or wrongly declared time columns at construction', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const props = createProps(graph);
    const temporalContext = props.temporalContext!;
    expect(() => new GPULineSimplification({...props, timestamps: undefined})).toThrow(
      /^line-simplification metric 'time-ratio' requires timestamps/
    );
    expect(
      () =>
        new GPULineSimplification({
          ...props,
          timestamps: createTransientView(graph, 'scalar', 'uint32', 6) as never
        })
    ).toThrow(/^line-simplification timestamps must be packed, uint32-aligned float32 or uint32x2/);
    expect(
      () =>
        new GPULineSimplification({
          ...props,
          timestamps: createTransientView(graph, 'short', 'uint32x2', 5)
        })
    ).toThrow(/^line-simplification timestamps length must equal positions length \(6\)/);
    expect(
      () =>
        new GPULineSimplification({
          ...props,
          temporalContext: {...temporalContext, encoding: 'float32-relative', epoch: 0n}
        })
    ).toThrow(
      /^line-simplification temporalContext does not support float32-relative times; it reads int64-words/
    );
    expect(
      () =>
        new GPULineSimplification({
          ...props,
          temporalContext: {...temporalContext, axis: {kind: 'regular', step: 1}}
        })
    ).toThrow(/^line-simplification temporalContext does not support a regular temporal axis/);
  } finally {
    device.destroy();
  }
});

it('rebases each line independently across signed epochs, low-word carries and high-word differences', () => {
  const {positions, lineOffsets, timestamps, relativeTimes, importance} = WORD_TIME_LINES;
  for (const times of [timestamps, relativeTimes]) {
    const result = computeLineSimplificationOnCPU(
      {positions, lineOffsets, timestamps: times},
      {metric: 'time-ratio'}
    );
    expect(Array.from(result.importance)).toEqual(importance);
    expect(Array.from(result.converged)).toEqual([1]);
  }
  const resident = computeLineSimplificationOnCPU(
    {
      positions,
      timestamps,
      lineOffsets: Uint32Array.of(0, 3, 3, 6, 10, 10),
      storage: 'resident-capacity'
    },
    {metric: 'time-ratio'}
  );
  expect(Array.from(resident.importance)).toEqual(importance);
  expect(() =>
    computeLineSimplificationOnCPU(
      {positions, lineOffsets, timestamps: timestamps.subarray(0, 17)},
      {metric: 'time-ratio'}
    )
  ).toThrow(/^computeLineSimplificationOnCPU timestamps length must be 18 words, two per position/);
});

it('reads cross-realm timestamp arrays by intrinsic element type and rejects other types', () => {
  const {positions, lineOffsets, timestamps, relativeTimes, importance} = WORD_TIME_LINES;
  const crossRealmWords = runInNewContext('Uint32Array.from(values)', {values: timestamps});
  const crossRealmFloats = runInNewContext('Float32Array.from(values)', {values: relativeTimes});
  expect(crossRealmWords).not.toBeInstanceOf(Uint32Array);
  expect(crossRealmFloats).not.toBeInstanceOf(Float32Array);
  for (const times of [crossRealmWords, crossRealmFloats]) {
    const result = computeLineSimplificationOnCPU(
      {positions, lineOffsets, timestamps: times},
      {metric: 'time-ratio'}
    );
    expect(Array.from(result.importance)).toEqual(importance);
  }
  expect(() =>
    computeLineSimplificationOnCPU(
      {positions, lineOffsets, timestamps: new Int32Array(9) as never},
      {metric: 'time-ratio'}
    )
  ).toThrow(/^computeLineSimplificationOnCPU timestamps must be a Float32Array or Uint32Array/);
});

it('validates the CPU operation temporal axis and epoch at construction with its own ID', () => {
  const props = {
    id: 'custom-tdtr',
    positions: 'positions',
    lineOffsets: 'offsets',
    timestamps: 'times',
    importance: 'importance',
    rowCount: 9,
    lineCount: 4,
    metric: 'time-ratio'
  } as const;
  expect(
    () =>
      new CPULineSimplificationOperation({
        ...props,
        temporalContext: {
          unit: 'nanosecond',
          encoding: 'int64-words',
          epoch: 'unix',
          axis: {kind: 'regular', step: 1}
        }
      })
  ).toThrow(/^custom-tdtr temporalContext does not support a regular temporal axis/);
  expect(
    () =>
      new CPULineSimplificationOperation({
        ...props,
        temporalContext: {
          unit: 'nanosecond',
          encoding: 'float32-relative',
          epoch: 'unix',
          axis: {kind: 'irregular'}
        }
      })
  ).toThrow(/^custom-tdtr temporalContext float32-relative times need a bigint origin epoch/);

  const operation = new CPULineSimplificationOperation({
    ...props,
    temporalContext: {
      unit: 'nanosecond',
      encoding: 'float32-relative',
      epoch: 0n,
      axis: {kind: 'irregular'}
    }
  });
  const {positions, lineOffsets, timestamps} = WORD_TIME_LINES;
  expect(() =>
    operation.execute({
      inputs: {
        positions: {
          format: 'float32x2',
          length: 9,
          chunks: [{values: positions, length: 9}],
          pack: () => positions
        },
        lineOffsets: {
          format: 'uint32',
          length: 5,
          chunks: [{values: lineOffsets, length: 5}],
          pack: () => lineOffsets
        },
        timestamps: {
          format: 'uint32x2',
          length: 9,
          chunks: [{values: timestamps, length: 9}],
          pack: () => timestamps
        }
      }
    })
  ).toThrow(/^custom-tdtr temporalContext.encoding must be int64-words; received float32-relative/);
});
