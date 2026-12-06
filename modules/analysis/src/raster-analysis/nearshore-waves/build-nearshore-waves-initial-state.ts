// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  validateCapacity,
  validateFiniteNumber,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {resolveNearshoreComponents} from './cpu-wave-model';
import {
  GPU_NEARSHORE_WAVES_MAXIMUM_COMPONENT_COUNT,
  MINIMUM_MAKER_DEPTH,
  MINIMUM_WET_DEPTH,
  NEARSHORE_WAVE_COMPONENT_STRIDE,
  NEARSHORE_WAVES_ID,
  validateNearshoreGrid
} from './nearshore-waves-parameters';

/** Host inputs for a time-zero, maker-depth Airy field. */
export type NearshoreWavesInitialStateOptions = {
  grid: GPURasterMetadata;
  /** Bed elevation in metres, positive up, one value per cell. */
  elevation: Float32Array;
  validity?: Uint32Array;
  /** Packed [amplitude, period, direction from, phase] components. */
  components: Float32Array;
  /** Active rows. Defaults to all packed components. */
  componentCount?: number;
  waveMakerDepth: number;
  waterLevel?: number;
};

/** Returns packed [eta, east face velocity, south face velocity, 0] at solver time zero. */
export function buildNearshoreWavesInitialState(
  options: NearshoreWavesInitialStateOptions
): Float32Array {
  const {grid, elevation, validity, components} = options;
  const id = NEARSHORE_WAVES_ID;
  const cellSize = validateNearshoreGrid(id, grid);
  const {width, height} = grid;
  const cellCount = width * height;
  validateRequirement(id, elevation.length === cellCount, 'elevation must have one value per cell');
  validateRequirement(
    id,
    !validity || validity.length === cellCount,
    'validity must have one value per cell'
  );
  validateRequirement(
    id,
    components.length % NEARSHORE_WAVE_COMPONENT_STRIDE === 0,
    'components must contain complete four-word rows'
  );
  const count = options.componentCount ?? components.length / NEARSHORE_WAVE_COMPONENT_STRIDE;
  validateCapacity(
    id,
    'componentCount',
    count,
    0,
    Math.min(
      GPU_NEARSHORE_WAVES_MAXIMUM_COMPONENT_COUNT,
      components.length / NEARSHORE_WAVE_COMPONENT_STRIDE
    )
  );
  const makerDepth = Math.fround(options.waveMakerDepth);
  const level = Math.fround(options.waterLevel ?? 0);
  validateFiniteNumber(id, 'waveMakerDepth', makerDepth, Math.fround(MINIMUM_MAKER_DEPTH));
  validateFiniteNumber(id, 'waterLevel', level);
  const incident = resolveNearshoreComponents(components, count, makerDepth, grid);
  validateRequirement(
    id,
    incident !== undefined,
    'components must describe finite Airy waves with nonnegative amplitudes and positive periods'
  );

  const result = new Float32Array(4 * cellCount);
  const bed = elevation.map((value, index) => {
    const relativeBed = Math.fround(value - level);
    return (!validity || validity[index]) && Number.isFinite(relativeBed) ? relativeBed : NaN;
  });
  const sampleOffset = grid.pixelInterpretation === 'point' ? 0 : 0.5;
  for (let cell = 0; cell < cellCount; cell++) {
    if (!(Number.isFinite(bed[cell]) && bed[cell] < -MINIMUM_WET_DEPTH)) continue;
    const column = cell % width;
    const row = Math.floor(cell / width);
    const columnMetres = (column + sampleOffset) * cellSize;
    const rowMetres = (row + sampleOffset) * cellSize;
    const eastSill = column + 1 < width ? Math.max(bed[cell], bed[cell + 1]) : NaN;
    const southSill = row + 1 < height ? Math.max(bed[cell], bed[cell + width]) : NaN;
    let surface = 0;
    let eastSurface = 0;
    let southSurface = 0;
    let eastVelocity = 0;
    let southVelocity = 0;
    for (const component of incident) {
      const phase =
        component.phase - component.waveColumn * columnMetres - component.waveRow * rowMetres;
      surface += component.amplitude * Math.cos(phase);
      if (eastSill < -MINIMUM_WET_DEPTH) {
        const eastWave =
          component.amplitude * Math.cos(phase - (component.waveColumn * cellSize) / 2);
        eastSurface += eastWave;
        eastVelocity += eastWave * component.velocityColumn;
      }
      if (southSill < -MINIMUM_WET_DEPTH) {
        const southWave =
          component.amplitude * Math.cos(phase - (component.waveRow * cellSize) / 2);
        southSurface += southWave;
        southVelocity += southWave * component.velocityRow;
      }
    }
    result[4 * cell] = surface;
    if (eastSurface - eastSill > MINIMUM_WET_DEPTH) result[4 * cell + 1] = eastVelocity;
    if (southSurface - southSill > MINIMUM_WET_DEPTH) result[4 * cell + 2] = southVelocity;
  }
  const wet = (cell: number) => result[4 * cell] - bed[cell] > MINIMUM_WET_DEPTH;
  for (let cell = 0; cell < cellCount; cell++) {
    if (!wet(cell) || cell % width === width - 1 || !wet(cell + 1)) result[4 * cell + 1] = 0;
    if (!wet(cell) || cell + width >= cellCount || !wet(cell + width)) result[4 * cell + 2] = 0;
  }
  return result;
}
