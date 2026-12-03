// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  getGPUEnsembleFoldParameterValues,
  getGPUEnsembleFoldStateLengths
} from '../../../src/analysis-core/ensemble-fold/ensemble-fold-parameters';
import {
  getGPURasterFireSpreadParameterValues,
  type GPURasterFireSpreadSettings
} from '../../../src/raster-analysis/fire-spread/fire-spread-parameters';
import {
  GPURasterFireSpreadEnsemble,
  type GPURasterFireSpreadEnsembleProps
} from '../../../src/raster-analysis/fire-spread/scenario-ensemble/index';
import {readFloat32, readUint32} from '../../utils/gpu-contributor-test-utils';
import {allocateFireOutput, createFireTestBuffers} from './fire-frontier-fixture';

type ParallelWorld = {
  ignitionMask: Uint32Array;
  settings: GPURasterFireSpreadSettings;
};

/** Minimal Parallel Worlds example. Only the summary is read back by run(). */
export function createParallelWorldsExample(
  device: Device,
  options: {
    grid: GPURasterMetadata;
    headRate: Float32Array;
    barrierMask: Uint32Array;
    arrivalDeadline: number;
    worlds: readonly ParallelWorld[];
    frontierCapacity?: number;
  }
) {
  const {grid} = options;
  const cellCount = grid.width * grid.height;
  const buffers = createFireTestBuffers(device);
  let ensemble: GPURasterFireSpreadEnsemble | undefined;
  try {
    const {allocate, upload} = buffers;
    const configuration = {
      cellCount,
      maximumIterations: options.worlds.length,
      binCount: 2,
      thresholdCount: 1
    };
    const lengths = getGPUEnsembleFoldStateLengths(configuration);
    const props = {
      id: 'parallel-worlds',
      device,
      grid,
      stencil: 8,
      maximumIterations: 6,
      frontierCapacity: options.frontierCapacity,
      seed: upload(Uint32Array.of(0)),
      shared: {
        headRate: upload(options.headRate),
        headRateValidity: upload(new Uint32Array(cellCount).fill(1)),
        barrierMask: upload(options.barrierMask),
        arrivalDeadline: upload(Float32Array.of(options.arrivalDeadline))
      },
      worlds: options.worlds.map(world => ({
        ignitionMask: upload(world.ignitionMask),
        parameters: upload(getGPURasterFireSpreadParameterValues(world.settings, grid)),
        output: {
          ...allocateFireOutput(allocate, cellCount),
          values: allocate(cellCount),
          validity: allocate(cellCount)
        }
      })),
      fold: {
        binCount: configuration.binCount,
        thresholdCount: configuration.thresholdCount,
        parameters: upload(getGPUEnsembleFoldParameterValues(configuration, {
          histogramRange: [0, 1],
          momentUnitExponent: 0,
          thresholds: [{name: 'fire-arrival-by-deadline', value: 0.5}]
        })),
        state: {
          moments: allocate(lengths.moments),
          histogram: allocate(lengths.histogram),
          exceedanceCounts: allocate(lengths.exceedanceCounts),
          control: allocate(lengths.control),
          parameters: allocate(lengths.parameters)
        }
      },
      summary: {
        validCount: allocate(cellCount),
        validity: allocate(cellCount),
        minimum: allocate(cellCount),
        maximum: allocate(cellCount),
        mean: allocate(cellCount),
        variance: allocate(cellCount),
        standardDeviation: allocate(cellCount),
        exceedanceProbability: allocate(cellCount),
        status: {
          iterationCount: allocate(1),
          iterationLimitReached: allocate(1),
          complete: allocate(1),
          approximation: allocate(1)
        }
      }
    } satisfies GPURasterFireSpreadEnsembleProps;
    async function readSummary() {
      const [probability, validCount] = await Promise.all([
        readFloat32(props.summary.exceedanceProbability),
        readUint32(props.summary.validCount)
      ]);
      return {probability, validCount};
    }
    return {
      props,
      readSummary,
      async run() {
        ensemble ??= new GPURasterFireSpreadEnsemble(props);
        ensemble.submit();
        return await readSummary();
      },
      destroy() {
        try {
          ensemble?.destroy();
        } finally {
          buffers.destroy();
        }
      }
    };
  } catch (error) {
    buffers.destroy();
    throw error;
  }
}
