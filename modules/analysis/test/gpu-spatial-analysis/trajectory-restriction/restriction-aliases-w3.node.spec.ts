// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';
import {
  GPUTrajectoryRestriction,
  type GPUTrajectoryRestrictionProps
} from '../../../src/gpu-spatial-analysis/trajectory-restriction/gpu-trajectory-restriction';
import {
  computeTrajectoryRestrictionOnCPU,
  type CPUTrajectoryRestrictionInput
} from '../../../src/gpu-spatial-analysis/trajectory-restriction/cpu-trajectory-restriction-operation';
import {createRectangleScene} from './trajectory-restriction-operation-cases';
import {
  GPUTrajectoryRestrictionOperation,
  type TrajectoryRestrictionOperationProps
} from '../../../src/gpu-spatial-analysis/trajectory-restriction/gpu-trajectory-restriction-operation';
import {CPUTrajectoryRestrictionOperation} from '../../../src/gpu-spatial-analysis/trajectory-restriction/cpu-trajectory-restriction-operation';

it('requires timestamps and trackOffsets in restriction operations', () => {
  const props: TrajectoryRestrictionOperationProps = {
    positions: 'positions',
    timestamps: 'timestamps',
    trackOffsets: 'trackOffsets',
    parameters: 'parameters',
    rowCount: 2,
    trackCount: 1,
    output: {
      intervals: 'intervals',
      positions: 'clipped',
      status: 'status',
      relationships: 'relationships'
    }
  };
  for (const Operation of [GPUTrajectoryRestrictionOperation, CPUTrajectoryRestrictionOperation]) {
    expect(new Operation(props).inputs).toEqual({
      sourcePositions: props.positions,
      timestamps: props.timestamps,
      trackOffsets: props.trackOffsets,
      parameters: props.parameters
    });
    const {timestamps, trackOffsets, ...other} = props;
    for (const timeColumns of [
      {times: timestamps, offsets: trackOffsets},
      {timestamps, offsets: trackOffsets},
      {times: timestamps, trackOffsets}
    ]) {
      expect(() => {
        // @ts-expect-error Both canonical input names are required.
        return new Operation({...other, ...timeColumns});
      }).toThrow(/timestamps and trackOffsets are required/);
    }
  }
});

it('clips the canonical CPU input to the hand-computed box interval', () => {
  const {input, options} = createRectangleScene();
  const result = computeTrajectoryRestrictionOnCPU(input, options);
  // x=-2..2 in four seconds intersects [-1,1] at t=[1,3].
  expect(Array.from(result.intervals.slice(0, 2))).toEqual([1, 3]);
});

it('requires timestamps and trackOffsets in the CPU restriction input', () => {
  const {input, options} = createRectangleScene();
  for (const name of ['timestamps', 'trackOffsets'] as const) {
    expect(() =>
      computeTrajectoryRestrictionOnCPU(
        {...input, [name]: undefined} as CPUTrajectoryRestrictionInput,
        options
      )
    ).toThrow(/timestamps and trackOffsets are required/);
  }
});

it('requires the canonical timestamp and track offset views in direct restriction', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const props = {
      positions: createTransientView(graph, 'observations', 'float32x2', 2),
      parameters: createTransientView(graph, 'parameters', 'float32', 7),
      output: {
        intervals: createTransientView(graph, 'intervals', 'float32x2', 2),
        positions: createTransientView(graph, 'clipped', 'float32x4', 2),
        status: createTransientView(graph, 'status', 'uint32', 2),
        relationships: createTransientView(graph, 'relationships', 'uint32x4', 1)
      }
    };
    const timestamps = createTransientView(graph, 'timestamps', 'float32', 2);
    const trackOffsets = createTransientView(graph, 'track-offsets', 'uint32', 2);
    const contributor = new GPUTrajectoryRestriction({...props, timestamps, trackOffsets});
    expect(contributor.props.timestamps).toBe(timestamps);
    expect(contributor.props.trackOffsets).toBe(trackOffsets);
    expect(() => {
      const legacy: GPUTrajectoryRestrictionProps = {
        ...props,
        // @ts-expect-error Only the canonical time fields are part of the direct props.
        times: timestamps,
        offsets: trackOffsets
      };
      return new GPUTrajectoryRestriction(legacy);
    }).toThrow(/timestamps and trackOffsets are required/);
  } finally {
    device.destroy();
  }
});
