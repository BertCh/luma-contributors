// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {
  GPUParameterBuffer,
  importGraphBuffer
} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  getGPUTrajectoryMetricsParameterValues,
  GPUTrajectoryMetrics,
  GPU_TRAJECTORY_METRICS_PARAMETER_LENGTH
} from '../../../src/gpu-spatial-analysis/trajectory-analysis/index';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {generateTrajectoryTracks} from './trajectory-metrics-oracle';
import {requireTestDevice} from '../../utils/require-test-device';
import {GraphHarness, importTrajectory} from '../trajectory-staypoints/movement-spec-utils';

const CAPACITY = 64;

it('GPUTrajectoryMetrics preserves extreme planar step lengths and speeds on WebGPU', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = new GraphHarness(device, 'extreme-planar-metrics');
  const extreme = 2 ** 70;
  const large = 1.5 * 2 ** 63;
  const tiny = 2 ** -80;
  const trajectory = importTrajectory(harness, {
    positions: Float32Array.of(0, 0, extreme, 0, 0, 0, large, -large, 0, 0, tiny, 0),
    times: Float32Array.of(0, 1, 0, 1, 0, 1),
    trackOffsets: [0, 2, 4, 6]
  });
  const speeds = harness.output('speeds', 'float32', 6);
  const lengths = harness.output('lengths', 'float32', 3);
  harness.graph.add(
    new GPUTrajectoryMetrics({
      ...trajectory,
      spatialContext: {coordinateSpace: 'planar', metric: 'native', units: 'native'},
      output: {stepSpeeds: speeds.view, trackLengths: lengths.view}
    })
  );
  const [stepSpeeds, trackLengths] = await harness.run(() =>
    Promise.all([readFloat32(speeds.buffer, 6), readFloat32(lengths.buffer, 3)])
  );
  for (const [track, expected] of [extreme, Math.hypot(large, large), tiny].entries()) {
    expect(stepSpeeds[2 * track]).toBe(0);
    expect(stepSpeeds[2 * track + 1] / expected).toBeCloseTo(1, 6);
    expect(trackLengths[track] / expected).toBeCloseTo(1, 6);
  }
});

it('GPUTrajectoryMetrics writes per-step speed, heading, acceleration and the draw count', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  // Leading rows are outside every track and must stay zero.
  const tracks = generateTrajectoryTracks(21, 30, 3, 40, 1);
  const rowCount = tracks.timestamps.length;
  const trackCount = tracks.trackOffsets.length - 1;
  const positionsBuffer = createInputBuffer(device, tracks.positions);
  const timestampsBuffer = createInputBuffer(device, tracks.timestamps);
  const offsetsBuffer = createInputBuffer(device, Uint32Array.from(tracks.trackOffsets));
  const parameters = new GPUParameterBuffer(device, {
    id: 'trajectory-steps-parameters',
    format: 'float32',
    length: GPU_TRAJECTORY_METRICS_PARAMETER_LENGTH,
    values: getGPUTrajectoryMetricsParameterValues({stopSpeedThreshold: 1, stopMinimumDuration: 2})
  });
  const outputs = {
    speeds: createOutputBuffer(device, rowCount),
    headings: createOutputBuffer(device, rowCount),
    accelerations: createOutputBuffer(device, rowCount),
    ids: createOutputBuffer(device, CAPACITY),
    count: createOutputBuffer(device, 1),
    overflow: createOutputBuffer(device, 1),
    draw: createOutputBuffer(device, 1),
    stopCounts: createOutputBuffer(device, trackCount)
  };
  for (const buffer of Object.values(outputs)) {
    buffer.write(new Uint32Array(Math.max(1, buffer.byteLength / 4)).fill(0x7f7f7f7f));
  }
  const graph = new GPUCommandGraph<void>(device, {id: 'trajectory-steps'});
  graph.add(
    new GPUTrajectoryMetrics({
      spatialContext: {coordinateSpace: 'planar', metric: 'native', units: 'native'},
      positions: importGraphBuffer(graph, 'positions', positionsBuffer, 'float32x2', rowCount),
      timestamps: importGraphBuffer(graph, 'timestamps', timestampsBuffer, 'float32', rowCount),
      trackOffsets: importGraphBuffer(graph, 'offsets', offsetsBuffer, 'uint32', trackCount + 1),
      parameters: parameters.importToGraph(graph),
      output: {
        stepSpeeds: importGraphBuffer(graph, 'speeds', outputs.speeds, 'float32', rowCount),
        stepHeadings: importGraphBuffer(graph, 'headings', outputs.headings, 'float32', rowCount),
        stepAccelerations: importGraphBuffer(
          graph,
          'accelerations',
          outputs.accelerations,
          'float32',
          rowCount
        ),
        trackStopCounts: importGraphBuffer(
          graph,
          'stop-counts',
          outputs.stopCounts,
          'uint32',
          trackCount
        ),
        stops: {
          ids: importGraphBuffer(graph, 'ids', outputs.ids, 'uint32', CAPACITY),
          status: {
            count: importGraphBuffer(graph, 'count', outputs.count, 'uint32', 1),
            overflow: importGraphBuffer(graph, 'overflow', outputs.overflow, 'uint32', 1)
          },
          drawInstanceCount: importGraphBuffer(graph, 'draw', outputs.draw, 'uint32', 1)
        }
      }
    })
  );
  const compiled = graph.compile();
  submitGraph(device, compiled, undefined);

  const speeds = await readFloat32(outputs.speeds, rowCount);
  const headings = await readFloat32(outputs.headings, rowCount);
  const accelerations = await readFloat32(outputs.accelerations, rowCount);
  const {positions, timestamps} = tracks;
  const stepSpeed = (row: number) => {
    const deltaTime = timestamps[row] - timestamps[row - 1];
    return deltaTime > 0
      ? Math.hypot(
          positions[2 * row] - positions[2 * row - 2],
          positions[2 * row + 1] - positions[2 * row - 1]
        ) / deltaTime
      : 0;
  };
  let checkedAccelerations = 0;
  for (let track = 0; track < trackCount; track++) {
    const start = tracks.trackOffsets[track];
    const end = tracks.trackOffsets[track + 1];
    for (let row = start; row < end; row++) {
      let speed = 0;
      let heading = 0;
      let acceleration = 0;
      if (row > start) {
        speed = stepSpeed(row);
        const deltaX = positions[2 * row] - positions[2 * row - 2];
        const deltaY = positions[2 * row + 1] - positions[2 * row - 1];
        heading = deltaX !== 0 || deltaY !== 0 ? Math.atan2(deltaY, deltaX) : 0;
        const deltaTime = timestamps[row] - timestamps[row - 1];
        if (row - 1 > start && deltaTime > 0) {
          acceleration = (speed - stepSpeed(row - 1)) / deltaTime;
          checkedAccelerations++;
        }
      }
      expect(Math.abs(speeds[row] - speed)).toBeLessThan(1e-3 * Math.max(1, speed));
      const angleDifference = Math.atan2(
        Math.sin(headings[row] - heading),
        Math.cos(headings[row] - heading)
      );
      expect(Math.abs(angleDifference)).toBeLessThan(1e-3);
      expect(Math.abs(accelerations[row] - acceleration)).toBeLessThan(
        2e-3 * Math.max(1, Math.abs(acceleration))
      );
    }
  }
  expect(checkedAccelerations).toBeGreaterThan(100);

  const [count] = await readUint32(outputs.count, 1);
  const [draw] = await readUint32(outputs.draw, 1);
  expect(count).toBeGreaterThan(0);
  expect(draw).toBe(count);

  compiled.destroy();
  parameters.destroy();
  for (const buffer of [
    positionsBuffer,
    timestampsBuffer,
    offsetsBuffer,
    ...Object.values(outputs)
  ]) {
    buffer.destroy();
  }
});
