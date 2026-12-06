// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  validateCapacity,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {CPUWaveModel, resolveNearshoreComponents} from './cpu-wave-model';
import {
  getGPUNearshoreWavesParameterValues,
  getPackedNearshoreWavesTimeStep,
  GPU_NEARSHORE_WAVES_MAXIMUM_GAUGE_COUNT,
  GPU_NEARSHORE_WAVES_MAXIMUM_GAUGE_SAMPLES,
  MAXIMUM_EXACT_SAMPLE_COUNT,
  NEARSHORE_WAVE_COMPONENT_STRIDE,
  NEARSHORE_WAVES_ID,
  resolveNearshoreWavesOptions,
  type GPUNearshoreWavesSettings,
  type NearshoreWavesOptions
} from './nearshore-waves-parameters';

/** One batch of equal-duration CPU steps using a single component and parameter snapshot. */
export type CPUNearshoreWavesFrame = GPUNearshoreWavesSettings & {
  /** Number of repetitions of the step. Defaults to one for a positive timeStep, otherwise zero. */
  steps?: number;
  /** Packed incident components. The active prefix is given by componentCount. */
  components?: Float32Array;
};

/** Host input for the small-grid reference solver. */
export type CPUNearshoreWavesProps = NearshoreWavesOptions & {
  grid: GPURasterMetadata;
  elevation: Float32Array;
  validity?: Uint32Array;
  /** Packed initial [eta, east face velocity, south face velocity, unused] per cell. */
  initialState?: Float32Array;
  frames: readonly CPUNearshoreWavesFrame[];
  /** Allocate and return statistics. A frame opts in to accumulation. */
  statistics?: boolean;
  /** Gauge addresses and ring capacity. */
  gauges?: {cells: Uint32Array; sampleCapacity: number};
};

/** Row-major statistics. Mean current has two consecutive words per cell. */
export type CPUNearshoreWavesStatistics = {
  significantHeight: Float32Array;
  maximumCrest: Float32Array;
  breakingShare: Float32Array;
  meanCurrent: Float32Array;
};

/** Sample-major ring with end-of-step timestamps. */
export type CPUNearshoreWavesGauges = {
  surfaceElevation: Float32Array;
  time: Float32Array;
  cursor: Uint32Array;
};

/** Reference result with caller-visible row-major fields and the last completed step time. */
export type CPUNearshoreWavesResult = {
  surfaceElevation: Float32Array;
  wet: Uint32Array;
  velocity: Float32Array;
  breaking: Float32Array;
  time: number;
  unstable: boolean;
  statistics?: CPUNearshoreWavesStatistics;
  gauges?: CPUNearshoreWavesGauges;
};

/** Runs the same staggered-grid updates as the GPU contributor, using JS arithmetic and float32 state. */
export function computeNearshoreWavesOnCPU(props: CPUNearshoreWavesProps): CPUNearshoreWavesResult {
  const id = NEARSHORE_WAVES_ID;
  const configuration = resolveNearshoreWavesOptions(id, props.grid, props);
  const cellCount = configuration.width * configuration.height;
  validateRequirement(
    id,
    props.elevation.length === cellCount,
    'elevation must have one value per cell'
  );
  validateRequirement(
    id,
    !props.validity || props.validity.length === cellCount,
    'validity must have one value per cell'
  );
  validateRequirement(
    id,
    !props.initialState || props.initialState.length === 4 * cellCount,
    'initialState must have four values per cell'
  );
  const elevation = props.validity
    ? props.elevation.map((value, index) => (props.validity?.[index] ? value : NaN))
    : props.elevation;
  const model = new CPUWaveModel(configuration, elevation);
  const statistics = props.statistics ? createWaveStatistics(cellCount) : undefined;
  const gauges = props.gauges ? createGaugeRing(props.gauges) : undefined;
  model.reset(Math.fround(props.frames[0]?.waterLevel ?? 0), props.initialState);
  const maximumTimeStep = getPackedNearshoreWavesTimeStep(
    configuration.cellSize,
    configuration.maximumDepth
  );
  for (const frame of props.frames) {
    const parameters = getGPUNearshoreWavesParameterValues(frame, props.grid);
    const steps = frame.steps ?? Number(parameters[1] > 0);
    validateRequirement(
      id,
      Number.isSafeInteger(steps) && steps >= 0 && (steps === 0 || parameters[1] > 0),
      'frames.steps must be a nonnegative safe integer and requires a positive timeStep to advance'
    );
    const packed = frame.components ?? new Float32Array(0);
    const count = parameters[3];
    if (
      count > configuration.maximumComponentCount ||
      (count > 0 && configuration.maker < 0) ||
      parameters[1] > maximumTimeStep
    ) {
      model.unstable = true;
      continue;
    }
    if (frame.reset) {
      model.reset(parameters[0], props.initialState);
      gauges?.cursor.fill(0);
    }
    if (frame.resetStatistics) statistics?.reset();
    if (steps === 0 || model.unstable) continue;
    if (packed.length < count * NEARSHORE_WAVE_COMPONENT_STRIDE) {
      model.unstable = true;
      continue;
    }
    const components = resolveNearshoreComponents(packed, count, parameters[2], props.grid);
    if (!components) {
      model.unstable = true;
      continue;
    }
    for (let step = 0; step < steps; step++) {
      if (!model.step(parameters, components)) break;
      if (frame.accumulateStatistics) statistics?.accumulate(model, parameters[1]);
      if (gauges && props.gauges) appendGaugeSample(gauges, props.gauges, model);
    }
  }
  const surfaceElevation = new Float32Array(cellCount);
  const wet = new Uint32Array(cellCount);
  const velocity = new Float32Array(2 * cellCount);
  for (let index = 0; index < cellCount; index++) {
    surfaceElevation[index] = model.getSurfaceElevation(index);
    if (model.isWet(index)) {
      wet[index] = 1;
      const [column, row] = model.getCellVelocity(index);
      velocity[2 * index] = column;
      velocity[2 * index + 1] = row;
    } else {
      model.breaking[index] = 0;
    }
  }
  return {
    surfaceElevation,
    wet,
    velocity,
    breaking: model.breaking,
    time: model.time,
    unstable: model.unstable,
    statistics: statistics?.result(),
    gauges
  };
}

function createWaveStatistics(cellCount: number) {
  const mean = new Float64Array(cellCount);
  const variance = new Float64Array(cellCount);
  const maximumCrest = new Float32Array(cellCount).fill(NaN);
  const breaks = new Uint32Array(cellCount);
  let steps = 0;
  const counts = new Uint32Array(cellCount);
  const durations = new Float64Array(cellCount);
  const references = new Float64Array(cellCount);
  const integrals = new Float64Array(2 * cellCount);
  return {
    reset() {
      steps = 0;
      counts.fill(0);
      durations.fill(0);
      integrals.fill(0);
      mean.fill(0);
      variance.fill(0);
      maximumCrest.fill(NaN);
      breaks.fill(0);
    },
    accumulate(model: CPUWaveModel, timeStep: number) {
      if (steps >= MAXIMUM_EXACT_SAMPLE_COUNT) return;
      steps++;
      for (let index = 0; index < cellCount; index++) {
        const elevation = model.getSurfaceElevation(index);
        if (!Number.isFinite(elevation)) continue;
        const samples = ++counts[index];
        if (samples === 1) references[index] = elevation;
        const centered = elevation - references[index];
        const delta = centered - mean[index];
        mean[index] += delta / samples;
        variance[index] += (delta * (centered - mean[index]) - variance[index]) / samples;
        maximumCrest[index] = samples === 1 ? elevation : Math.max(maximumCrest[index], elevation);
        if (model.isWet(index) && model.breaking[index] > 0) breaks[index]++;
        const [column, row] = model.getCellVelocity(index);
        durations[index] += timeStep;
        integrals[2 * index] += timeStep * column;
        integrals[2 * index + 1] += timeStep * row;
      }
    },
    result(): CPUNearshoreWavesStatistics {
      return {
        significantHeight: Float32Array.from(variance, value => 4 * Math.sqrt(Math.max(0, value))),
        maximumCrest,
        breakingShare: Float32Array.from(
          breaks,
          (hits, index) => hits / Math.max(1, counts[index])
        ),
        meanCurrent: Float32Array.from(
          integrals,
          (integral, index) => integral / (durations[Math.floor(index / 2)] || 1)
        )
      };
    }
  };
}

function createGaugeRing(
  gauges: NonNullable<CPUNearshoreWavesProps['gauges']>
): CPUNearshoreWavesGauges {
  const {sampleCapacity, cells} = gauges;
  validateCapacity(
    NEARSHORE_WAVES_ID,
    'gauges.cells.length',
    cells.length,
    1,
    GPU_NEARSHORE_WAVES_MAXIMUM_GAUGE_COUNT
  );
  validateCapacity(
    NEARSHORE_WAVES_ID,
    'gauges.sampleCapacity',
    sampleCapacity,
    1,
    GPU_NEARSHORE_WAVES_MAXIMUM_GAUGE_SAMPLES
  );
  return {
    surfaceElevation: new Float32Array(cells.length * sampleCapacity),
    time: new Float32Array(sampleCapacity),
    cursor: new Uint32Array(2)
  };
}

function appendGaugeSample(
  ring: CPUNearshoreWavesGauges,
  gauges: NonNullable<CPUNearshoreWavesProps['gauges']>,
  model: CPUWaveModel
): void {
  const slot = ring.cursor[0];
  const {cells, sampleCapacity} = gauges;
  for (let gauge = 0; gauge < cells.length; gauge++) {
    const cell = cells[gauge];
    ring.surfaceElevation[slot * cells.length + gauge] =
      cell < model.surface.length ? model.getSurfaceElevation(cell) : NaN;
  }
  ring.time[slot] = model.time;
  ring.cursor[0] = (slot + 1) % sampleCapacity;
  ring.cursor[1] = Math.min(sampleCapacity, ring.cursor[1] + 1);
}
