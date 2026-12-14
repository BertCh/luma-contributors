// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUEnsembleFoldParameterValues,
  getGPUEnsembleFoldStateLengths
} from '@luma-contributors/analysis/dataframe-analysis';
import {
  getGPURasterFireSpreadParameterValues,
  type GPURasterFireSpreadEnsembleProps,
  type GPURasterFireSpreadSettings
} from '@luma-contributors/analysis/raster-analysis';
import type {Device} from '@luma.gl/core/api';
import {SpatialAnalysisResources} from '../../engine/resources';
import {PARALLEL_WORLDS_ID} from './parallel-worlds-data';

type Destroyable = {destroy: () => void};

/** Retain failed releases so an ensemble cleanup error does not strand the other buffers. */
export class ParallelWorldsResources extends SpatialAnalysisResources {
  private readonly pending = new Set<Destroyable>();
  private closed = false;

  constructor(device: Device) {
    super(device, PARALLEL_WORLDS_ID);
  }

  override track<Resource extends Destroyable>(resource: Resource): Resource {
    this.pending.add(resource);
    if (this.closed) this.release(resource);
    return resource;
  }

  override release(resource: Destroyable): void {
    if (!this.pending.has(resource)) return;
    resource.destroy();
    this.pending.delete(resource);
  }

  override destroy(): void {
    this.closed = true;
    const errors: unknown[] = [];
    for (const resource of [...this.pending].reverse()) {
      try {
        this.release(resource);
      } catch (error) {
        errors.push(error);
      }
    }
    if (errors.length > 0) {
      throw new AggregateError(errors, `${PARALLEL_WORLDS_ID} resource cleanup failed`);
    }
  }
}

export type ParallelWorldsEnsembleInputs = {
  grid: GPURasterFireSpreadEnsembleProps['grid'];
  headRate: Float32Array;
  barrierMask: Uint32Array;
  arrivalDeadline: number;
  frontierCapacity?: number;
  worlds: readonly {
    ignitionMask: Uint32Array;
    settings: GPURasterFireSpreadSettings;
  }[];
};

/** Shared allocation for the showcase and the standalone parameter and ignition replay. */
export function createParallelWorldsEnsembleProps(
  resources: ParallelWorldsResources,
  {
    grid,
    headRate,
    barrierMask,
    arrivalDeadline,
    frontierCapacity,
    worlds
  }: ParallelWorldsEnsembleInputs
) {
  const cellCount = grid.width * grid.height;
  const configuration = {
    cellCount,
    maximumIterations: worlds.length,
    binCount: 2,
    thresholdCount: 1
  };
  const lengths = getGPUEnsembleFoldStateLengths(configuration);
  const allocate = (name: string, length = cellCount) =>
    resources.createBuffer(name, length * Uint32Array.BYTES_PER_ELEMENT);
  return {
    id: PARALLEL_WORLDS_ID,
    device: resources.device,
    grid,
    stencil: 8,
    dispatchMode: 'active-set',
    maximumIterations: 6,
    frontierCapacity,
    seed: resources.createBuffer('seed', Uint32Array.of(0)),
    shared: {
      headRate: resources.createBuffer('head-rate', headRate),
      headRateValidity: resources.createBuffer(
        'head-rate-validity',
        new Uint32Array(cellCount).fill(1)
      ),
      barrierMask: resources.createBuffer('barriers', barrierMask),
      arrivalDeadline: resources.createBuffer('arrival-deadline', Float32Array.of(arrivalDeadline))
    },
    worlds: worlds.map(({ignitionMask, settings}, worldIndex) => {
      const world = `world-${worldIndex}`;
      return {
        ignitionMask: resources.createBuffer(`${world}-ignition`, ignitionMask),
        parameters: resources.createBuffer(
          `${world}-parameters`,
          getGPURasterFireSpreadParameterValues(settings, grid)
        ),
        output: {
          arrivalTime: allocate(`${world}-arrival`),
          spreadDirection: allocate(`${world}-direction`, 2 * cellCount),
          values: allocate(`${world}-deadline-values`),
          validity: allocate(`${world}-deadline-validity`),
          status: {
            iterationCount: allocate(`${world}-iteration-count`, 1),
            converged: allocate(`${world}-converged`, 1),
            iterationLimitReached: allocate(`${world}-iteration-limit-reached`, 1),
            candidateOverflow: allocate(`${world}-candidate-overflow`, 1)
          }
        }
      };
    }),
    fold: {
      binCount: configuration.binCount,
      thresholdCount: configuration.thresholdCount,
      parameters: resources.createBuffer(
        'fold-settings',
        getGPUEnsembleFoldParameterValues(configuration, {
          histogramRange: [0, 1],
          momentOrigin: 0,
          momentUnitExponent: 0,
          thresholds: [{name: 'fire-arrival-by-deadline', value: 0.5}]
        })
      ),
      state: {
        moments: allocate('fold-moments', lengths.moments),
        histogram: allocate('fold-histogram', lengths.histogram),
        exceedanceCounts: allocate('fold-exceedance-counts', lengths.exceedanceCounts),
        control: allocate('fold-control', lengths.control),
        parameters: allocate('fold-parameters', lengths.parameters)
      }
    },
    summary: {
      validCount: allocate('summary-valid-count'),
      validity: allocate('summary-validity'),
      minimum: allocate('summary-minimum'),
      maximum: allocate('summary-maximum'),
      mean: allocate('summary-mean'),
      variance: allocate('summary-variance'),
      standardDeviation: allocate('summary-standard-deviation'),
      exceedanceProbability: allocate('summary-exceedance-probability'),
      status: {
        iterationCount: allocate('summary-iteration-count', 1),
        iterationLimitReached: allocate('summary-iteration-limit-reached', 1),
        complete: allocate('summary-complete', 1),
        approximation: allocate('summary-approximation', 1)
      }
    }
  } satisfies GPURasterFireSpreadEnsembleProps;
}
