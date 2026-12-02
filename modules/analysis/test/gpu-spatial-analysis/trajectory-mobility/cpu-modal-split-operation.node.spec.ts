// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  computeModalSplitOnCPU,
  CPUModalSplitOperation
} from '../../../src/gpu-spatial-analysis/trajectory-mobility/cpu-modal-split-operation';
import {GPUModalSplitOperation} from '../../../src/gpu-spatial-analysis/trajectory-mobility/gpu-modal-split-operation';
import {GPUModalSplit} from '../../../src/gpu-spatial-analysis/trajectory-mobility/gpu-modal-split';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';
import {getModalFixture, getModalProps} from './modal-split-operation-fixture';
import {computeTrajectorySegmentsOnCPU} from '../../../src/gpu-spatial-analysis/trajectory-staypoints/cpu-trajectory-segments-operation';
import {getSegmentsFixture} from '../trajectory-staypoints/trajectory-segments-operation-fixture';

it('suppresses modal counts from bounded or upstream-incomplete triplegs', () => {
  const fixture = getSegmentsFixture();
  for (const capacity of [3, 6]) {
    const segments = computeTrajectorySegmentsOnCPU(fixture, {triplegCapacity: capacity});
    const input = {
      ...fixture,
      triplegs: {
        tracks: segments.triplegIds,
        startRows: segments.triplegStartRows,
        endRows: segments.triplegEndRows,
        count: segments.triplegCount,
        overflow: segments.triplegOverflow,
        candidateOverflow: segments.triplegCandidateOverflow
      },
      modes: new Uint32Array(capacity)
    };
    const complete = computeModalSplitOnCPU(input, {modeCount: 1, metric: 'count'});
    expect(Array.from(complete.modalSplit)).toEqual(capacity === 3 ? [NaN, NaN, NaN] : [3, 2, 0]);
    input.triplegs.candidateOverflow[0] = 1;
    expect(
      Array.from(computeModalSplitOnCPU(input, {modeCount: 1, metric: 'count'}).modalSplit)
    ).toEqual([NaN, NaN, NaN]);
  }
});

it('counts supplied-mode empty triplegs and gives them zero distance without reading times', () => {
  for (const start of [0, 1, 2]) {
    const input = {
      positions: new Float32Array([0, 0, 1, 0]),
      timestamps: new Float32Array([0, 1]),
      trackOffsets: new Uint32Array([0, 2]),
      triplegs: {
        tracks: Uint32Array.of(0),
        startRows: Uint32Array.of(start),
        endRows: Uint32Array.of(start),
        count: Uint32Array.of(1)
      },
      modes: Uint32Array.of(0)
    };
    // One table row contributes one count; its empty path contains no distance terms.
    expect(
      Array.from(computeModalSplitOnCPU(input, {modeCount: 1, metric: 'count'}).modalSplit)
    ).toEqual([1]);
    expect(
      computeModalSplitOnCPU(input, {modeCount: 1, metric: 'distance'}).modalSplit[0] === 0
    ).toBe(true);
    expect(() => computeModalSplitOnCPU(input, {modeCount: 1, metric: 'duration'})).toThrow(
      /triplegs.startRows/
    );
    expect(() =>
      computeModalSplitOnCPU(input, {
        modeCount: 1,
        metric: 'count',
        modeSpeedUpperBoundsFloat32: [1]
      })
    ).toThrow(/triplegs.startRows/);
  }
});

it('matches hand-counted modes, lengths and durations, excluding a missing speed', () => {
  for (const [metric, predictedExpected, suppliedExpected] of [
    ['count', [1, 1, 0, 0, 1, 1], [1, 0, 1, 0, 2, 0]],
    ['distance', [3, 12, 0, 0, 6, 40], [20, 0, 3, 0, 46, 0]],
    ['duration', [3, 2, 0, 0, 2, 2], [0, 0, 3, 0, 4, 0]]
  ] as const) {
    const input = getModalFixture();
    const predicted = computeModalSplitOnCPU(input, {
      metric,
      modeCount: 3,
      modeSpeedUpperBoundsFloat32: [2, 10, Infinity]
    });
    expect(Array.from(predicted.modalSplit)).toEqual(predictedExpected);
    expect(Array.from(predicted.predictedModes)).toEqual([0, 1, 0xffffffff, 1, 2, 0]);
    const supplied = computeModalSplitOnCPU(input, {metric, modeCount: 3});
    expect(Array.from(supplied.modalSplit)).toEqual(suppliedExpected);
    expect(Array.from(supplied.predictedModes)).toEqual(new Array(6).fill(0xffffffff));
    expect(Array.from(input.modes)).toEqual([9, 0xffffffff, 0, 1, 1, 99]);
  }
});

it('uses exclusive speed breaks and leaves the final speed class unbounded', () => {
  const input = getModalFixture();
  const result = computeModalSplitOnCPU(input, {
    metric: 'count',
    modeCount: 3,
    modeSpeedUpperBoundsFloat32: [1, 6, 7]
  });
  expect(Array.from(result.predictedModes)).toEqual([1, 2, 0xffffffff, 1, 2, 0]);
  const empty = computeModalSplitOnCPU(
    {...input, triplegs: {...input.triplegs, count: Uint32Array.of(0)}},
    {metric: 'distance', modeCount: 3, modeSpeedUpperBoundsFloat32: [2, 10, Infinity]}
  );
  expect(empty.modalSplit.every(value => value === 0)).toBe(true);
  expect(empty.predictedModes.every(value => value === 0)).toBe(true);
});

it('uses equatorial arc length rather than longitude degrees for a spherical tripleg', () => {
  const result = computeModalSplitOnCPU(
    {
      positions: new Float32Array([179, 0, -179, 0, -177, 0]),
      timestamps: new Float32Array([0, 1, 2]),
      trackOffsets: new Uint32Array([0, 3]),
      triplegs: {
        tracks: Uint32Array.of(0),
        startRows: Uint32Array.of(0),
        endRows: Uint32Array.of(3),
        count: Uint32Array.of(1)
      },
      modes: Uint32Array.of(0)
    },
    {
      modeCount: 1,
      metric: 'distance',
      spatialContext: {
        coordinateSpace: 'longitude-latitude',
        metric: 'great-circle',
        units: 'meters',
        sphereRadius: 1
      }
    }
  );
  expect(result.modalSplit[0]).toBe(Math.fround((4 * Math.PI) / 180));
});

it('checks malformed arrays and both operation constructors', () => {
  const input = getModalFixture();
  expect(() =>
    computeModalSplitOnCPU({...input, modes: new Uint32Array(1)}, {modeCount: 3, metric: 'count'})
  ).toThrow(/modes/);
  expect(() =>
    computeModalSplitOnCPU(
      {...input, timestamps: new Float32Array(1)},
      {modeCount: 3, metric: 'count'}
    )
  ).toThrow(/timestamps/);
  expect(() =>
    computeModalSplitOnCPU(
      {...input, triplegs: {...input.triplegs, endRows: Uint32Array.of(1)}},
      {modeCount: 3, metric: 'count'}
    )
  ).toThrow(/triplegs.endRows/);
  expect(() =>
    computeModalSplitOnCPU(
      {...input, triplegs: {...input.triplegs, startRows: new Uint32Array([4, 3, 6, 9, 12, 99])}},
      {modeCount: 3, metric: 'count'}
    )
  ).toThrow(/triplegs.startRows/);
  const props = getModalProps('count', true);
  for (const Operation of [GPUModalSplitOperation, CPUModalSplitOperation]) {
    expect(() => new Operation({...props, modeCount: 0})).toThrow(/^modal-test /);
    expect(
      () => new Operation({...props, output: {...props.output, modalSplit: 'positions'}})
    ).toThrow(/^modal-test /);
  }
  expect(
    () =>
      new CPUModalSplitOperation({
        ...props,
        modes: undefined,
        modeSpeedUpperBoundsFloat32: [2, 1, Infinity]
      })
  ).toThrow(/^modal-test modeSpeed/);
  expect(() => new CPUModalSplitOperation({...props, trackCount: 0})).not.toThrow();
});

it('validates the timestamp encoding in the direct and both operation forms', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const props = getModalProps('duration', false);
    const temporalContext = {
      encoding: 'int64-words',
      epoch: 'unix',
      unit: 'second',
      axis: {kind: 'irregular'}
    } as const;
    const floatContext = {...temporalContext, encoding: 'float32-relative', epoch: 0n} as const;
    const direct = {
      id: props.id,
      metric: props.metric,
      modeCount: props.modeCount,
      positions: createTransientView(graph, 'positions', 'float32x2', props.rowCount),
      trackOffsets: createTransientView(graph, 'tracks', 'uint32', props.trackCount + 1),
      triplegs: {
        tracks: createTransientView(graph, 'tripleg-tracks', 'uint32', props.triplegCapacity),
        startRows: createTransientView(graph, 'starts', 'uint32', props.triplegCapacity),
        endRows: createTransientView(graph, 'ends', 'uint32', props.triplegCapacity),
        status: {count: createTransientView(graph, 'count', 'uint32', 1)}
      },
      modes: createTransientView(graph, 'modes', 'uint32', props.triplegCapacity),
      output: {
        modalSplit: createTransientView(
          graph,
          'modal',
          'float32',
          props.trackCount * props.modeCount
        )
      }
    };
    const floats = createTransientView(graph, 'floats', 'float32', props.rowCount);
    const words = createTransientView(graph, 'words', 'uint32x2', props.rowCount);
    const mismatch = /^modal-test does not support int64-words times; it reads float32-relative/;
    for (const Operation of [CPUModalSplitOperation, GPUModalSplitOperation]) {
      expect.soft(() => new Operation({...props, temporalContext})).toThrow(mismatch);
      expect(() => new Operation({...props, temporalContext: floatContext})).not.toThrow();
      expect(
        () => new Operation({...props, temporalContext, timestampFormat: 'uint32x2'})
      ).not.toThrow();
    }
    expect
      .soft(() => new GPUModalSplit({...direct, timestamps: floats, temporalContext}))
      .toThrow(mismatch);
    expect(
      () => new GPUModalSplit({...direct, timestamps: floats, temporalContext: floatContext})
    ).not.toThrow();
    expect(() => new GPUModalSplit({...direct, timestamps: words, temporalContext})).not.toThrow();
  } finally {
    device.destroy();
  }
});
