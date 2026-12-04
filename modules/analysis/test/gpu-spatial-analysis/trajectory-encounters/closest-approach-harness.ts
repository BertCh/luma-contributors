// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type Device} from '@luma.gl/core';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {getInt64TimeWords} from '../../../src/dataframe-analysis/time-window-filter/time-words';
import {
  GPUTrajectoryClosestApproach,
  type GPUTrajectoryClosestApproachProps
} from '../../../src/gpu-spatial-analysis/trajectory-encounters/index';
import {
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import type {ClosestApproachTrack} from './closest-approach-oracle';

/** GPU readback of one `GPUTrajectoryClosestApproach` run. */
export type ClosestApproachGPUResult = {
  count: number;
  overflow: number;
  candidateOverflow: number;
  requiredCount: number;
  ids: number[];
  partners: number[];
  minimumDistances: number[];
  closestTimes: number[];
  firstTimes: number[];
  durations: number[];
  entryOverflow: number;
  hitOverflow: number;
  medianEncodingMilliseconds?: number;
};

type ClosestApproachHarnessOptions = {
  distance: number;
  cellSize: number;
  timeCellSize: number;
  entryCapacity: number;
  hitCapacity: number;
  pairCapacity: number;
  wordBase?: bigint;
  temporalContext?: GPUTrajectoryClosestApproachProps['temporalContext'];
  /** Largest bridged segment in time units. Omit the view to run without a cutoff. */
  maximumGap?: number;
  timedEncodings?: number;
};

/** Compiles a graph for repeated submissions. With `wordBase`, timestamps are `wordBase + time`. */
export function createClosestApproachHarness(
  device: Device,
  tracks: readonly ClosestApproachTrack[],
  options: ClosestApproachHarnessOptions
) {
  const graph = new GPUCommandGraph(device, {id: 'closest-approach-test'});
  const buffers: Buffer[] = [];
  const destroyBuffers = () => {
    for (const buffer of buffers) {
      buffer.destroy();
    }
  };
  const input = (values: Float32Array | Uint32Array) => {
    const buffer = device.createBuffer({
      byteLength: Math.max(values.byteLength, Uint32Array.BYTES_PER_ELEMENT),
      usage: Buffer.STORAGE | Buffer.COPY_DST
    });
    buffers.push(buffer);
    if (values.length > 0) {
      buffer.write(values);
    }
    return buffer;
  };
  const output = (length: number) => {
    const buffer = createOutputBuffer(device, length);
    buffers.push(buffer);
    buffer.write(new Uint32Array(Math.max(length, 1)).fill(0x7f7f7f7f));
    return buffer;
  };
  try {
    const positions = Float32Array.from(tracks.flatMap(track => track.positions.flat()));
    const times = tracks.flatMap(track => track.times);
    const trackOffsets = [0];
    for (const track of tracks) {
      trackOffsets.push(trackOffsets[trackOffsets.length - 1] + track.positions.length);
    }
    const rowCount = times.length;
    const {pairCapacity} = options;
    const out = {
      ids: output(pairCapacity),
      count: output(1),
      overflow: output(1),
      candidateOverflow: output(1),
      total: output(1),
      partners: output(pairCapacity),
      minimumDistances: output(pairCapacity),
      closestTimes: output(pairCapacity),
      firstTimes: output(pairCapacity),
      durations: output(pairCapacity),
      entryOverflow: output(1),
      hitOverflow: output(1)
    };
    const view = <Format extends 'uint32' | 'float32'>(
      name: keyof typeof out,
      format: Format,
      length: number
    ) => importGraphBuffer(graph, `o-${name}`, out[name], format, length);
    const timestampBuffer = input(
      options.wordBase === undefined
        ? Float32Array.from(times)
        : getInt64TimeWords(
            BigInt64Array.from(times, time => (options.wordBase as bigint) + BigInt(time))
          )
    );
    const maximumGapBuffer =
      options.maximumGap === undefined ? undefined : input(Float32Array.of(options.maximumGap));
    graph.add(
      new GPUTrajectoryClosestApproach({
        temporalContext: options.temporalContext,
        positions: importGraphBuffer(graph, 'positions', input(positions), 'float32x2', rowCount),
        timestamps:
          options.wordBase === undefined
            ? importGraphBuffer(graph, 'timestamps', timestampBuffer, 'float32', rowCount)
            : importGraphBuffer(graph, 'timestamps', timestampBuffer, 'uint32x2', rowCount),
        trackOffsets: importGraphBuffer(
          graph,
          'track-offsets',
          input(Uint32Array.from(trackOffsets)),
          'uint32'
        ),
        distance: importGraphBuffer(
          graph,
          'distance',
          input(Float32Array.of(options.distance)),
          'float32',
          1
        ),
        maximumGap:
          maximumGapBuffer &&
          importGraphBuffer(graph, 'maximum-gap', maximumGapBuffer, 'float32', 1),
        cellSize: options.cellSize,
        timeCellSize: options.timeCellSize,
        entryCapacity: options.entryCapacity,
        hitCapacity: options.hitCapacity,
        output: {
          pairs: {
            ids: view('ids', 'uint32', pairCapacity),
            status: {
              count: view('count', 'uint32', 1),
              overflow: view('overflow', 'uint32', 1),
              candidateOverflow: view('candidateOverflow', 'uint32', 1),
              requiredCount: view('total', 'uint32', 1)
            },
            partners: view('partners', 'uint32', pairCapacity),
            minimumDistances: view('minimumDistances', 'float32', pairCapacity),
            closestTimes: view('closestTimes', 'float32', pairCapacity),
            firstTimes: view('firstTimes', 'float32', pairCapacity),
            durations: view('durations', 'float32', pairCapacity)
          },
          status: {
            entryOverflow: view('entryOverflow', 'uint32', 1),
            hitOverflow: view('hitOverflow', 'uint32', 1)
          }
        }
      })
    );
    const compiled = graph.compile();
    return {
      async run(maximumGap?: number): Promise<ClosestApproachGPUResult> {
        if (maximumGap !== undefined) {
          if (!maximumGapBuffer) {
            throw new Error('Updating maximumGap requires a maximumGap view at graph construction');
          }
          maximumGapBuffer.write(Float32Array.of(maximumGap));
        }
        submitGraph(device, compiled, undefined);
        let medianEncodingMilliseconds: number | undefined;
        if (options.timedEncodings) {
          await readUint32(out.count, 1);
          const samples: number[] = [];
          for (let encoding = 0; encoding < options.timedEncodings; encoding++) {
            const start = performance.now();
            submitGraph(device, compiled, undefined);
            await readUint32(out.count, 1);
            samples.push(performance.now() - start);
          }
          samples.sort((left, right) => left - right);
          medianEncodingMilliseconds = samples[Math.floor(samples.length / 2)];
        }
        const [count] = await readUint32(out.count, 1);
        return {
          count,
          overflow: (await readUint32(out.overflow, 1))[0],
          candidateOverflow: (await readUint32(out.candidateOverflow, 1))[0],
          requiredCount: (await readUint32(out.total, 1))[0],
          ids: await readUint32(out.ids, pairCapacity),
          partners: await readUint32(out.partners, pairCapacity),
          minimumDistances: await readFloat32(out.minimumDistances, pairCapacity),
          closestTimes: await readFloat32(out.closestTimes, pairCapacity),
          firstTimes: await readFloat32(out.firstTimes, pairCapacity),
          durations: await readFloat32(out.durations, pairCapacity),
          entryOverflow: (await readUint32(out.entryOverflow, 1))[0],
          hitOverflow: (await readUint32(out.hitOverflow, 1))[0],
          medianEncodingMilliseconds
        };
      },
      destroy() {
        try {
          compiled.destroy();
        } finally {
          destroyBuffers();
        }
      }
    };
  } catch (error) {
    destroyBuffers();
    throw error;
  }
}

/** Runs one closest-approach graph and returns its readback. */
export async function runClosestApproach(
  device: Device,
  tracks: readonly ClosestApproachTrack[],
  options: ClosestApproachHarnessOptions
): Promise<ClosestApproachGPUResult> {
  const harness = createClosestApproachHarness(device, tracks, options);
  try {
    return await harness.run();
  } finally {
    harness.destroy();
  }
}
