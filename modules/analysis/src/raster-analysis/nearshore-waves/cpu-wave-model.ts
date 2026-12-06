// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {getWaveTravelVector} from '../wave-refraction/wave-refraction-parameters';
import {getWaveNumber} from '../wave-refraction/wave-dispersion';
import {
  MINIMUM_WET_DEPTH,
  NEARSHORE_WAVE_COMPONENT_STRIDE,
  type NearshoreWavesConfiguration
} from './nearshore-waves-parameters';

import {MadsenSorensenStep, WAVE_STATE_STRIDE} from './ms-wave-step';

export type NearshoreComponent = {
  amplitude: number;
  frequency: number;
  waveColumn: number;
  waveRow: number;
  phase: number;
  velocityColumn: number;
  velocityRow: number;
};

export function resolveNearshoreComponents(
  packed: Float32Array,
  count: number,
  depth: number,
  grid: GPURasterMetadata
): NearshoreComponent[] | undefined {
  const components: NearshoreComponent[] = [];
  for (let component = 0; component < count; component++) {
    const offset = component * NEARSHORE_WAVE_COMPONENT_STRIDE;
    const amplitude = packed[offset];
    const period = packed[offset + 1];
    const direction = packed[offset + 2];
    const phase = packed[offset + 3];
    if (
      !(
        Number.isFinite(amplitude) &&
        amplitude >= 0 &&
        Number.isFinite(period) &&
        period > 0 &&
        Number.isFinite(direction) &&
        Number.isFinite(phase)
      )
    )
      return undefined;
    const [column, row] = getWaveTravelVector((direction % 360) + 180, grid);
    const frequency = (2 * Math.PI) / period;
    const waveNumber = getWaveNumber(frequency, depth);
    const speed = frequency / (waveNumber * depth);
    if (!Number.isFinite(Math.fround(waveNumber)) || !Number.isFinite(speed)) return undefined;
    components.push({
      amplitude,
      frequency,
      phase,
      waveColumn: waveNumber * column,
      waveRow: waveNumber * row,
      velocityColumn: speed * column,
      velocityRow: speed * row
    });
  }
  return components;
}

/** Packed resident CPU state with the same conservative layout used by the shader. */
export class CPUWaveModel {
  readonly surface: Float32Array;
  readonly faceColumn: Float32Array;
  readonly faceRow: Float32Array;
  readonly breaking: Float32Array;
  readonly bed: Float32Array;
  private readonly state: Float32Array;
  private readonly equations: MadsenSorensenStep;
  time = 0;
  unstable = false;

  constructor(
    readonly configuration: NearshoreWavesConfiguration,
    readonly elevation: Float32Array
  ) {
    const count = configuration.width * configuration.height;
    this.surface = new Float32Array(count);
    this.faceColumn = new Float32Array(count);
    this.faceRow = new Float32Array(count);
    this.breaking = new Float32Array(count);
    this.bed = new Float32Array(count);
    this.state = new Float32Array(count * WAVE_STATE_STRIDE);
    this.equations = new MadsenSorensenStep(configuration);
  }

  private getBed(cell: number, waterLevel: number): number {
    return Math.fround(this.elevation[cell] - waterLevel);
  }

  reset(waterLevel: number, initialState?: Float32Array): void {
    this.time = 0;
    this.unstable = false;
    const {width, height, maximumDepth} = this.configuration;
    const face = (neighbor: number, word: number) =>
      initialState && Number.isFinite(this.getBed(neighbor, waterLevel))
        ? (initialState[word] ?? 0)
        : 0;
    for (let cell = 0; cell < this.surface.length; cell++) {
      const bed = this.getBed(cell, waterLevel);
      const offset = WAVE_STATE_STRIDE * cell;
      this.bed[cell] = Number.isFinite(bed) ? bed : NaN;
      this.state[offset] = NaN;
      this.state[offset + 1] =
        this.state[offset + 2] =
        this.state[offset + 3] =
        this.state[offset + 4] =
          0;
      if (!Number.isFinite(bed)) {
        if (Number.isFinite(this.elevation[cell])) this.unstable = true;
        continue;
      }
      let surface = initialState?.[4 * cell] ?? 0;
      let east = (cell % width) + 1 < width ? face(cell + 1, 4 * cell + 1) : 0;
      let west = cell % width > 0 ? face(cell - 1, 4 * (cell - 1) + 1) : 0;
      let south = cell + width < width * height ? face(cell + width, 4 * cell + 2) : 0;
      let north = cell >= width ? face(cell - width, 4 * (cell - width) + 2) : 0;
      if (
        !(
          Number.isFinite(surface) &&
          Number.isFinite(east) &&
          Number.isFinite(west) &&
          Number.isFinite(south) &&
          Number.isFinite(north)
        )
      ) {
        this.unstable = true;
        surface = east = west = south = north = 0;
      }
      this.state[offset] = Math.max(surface, bed);
      const depth = this.state[offset] - bed;
      if (depth > maximumDepth) this.unstable = true;
      if (depth > MINIMUM_WET_DEPTH) {
        const columnDischarge = Math.fround(0.5 * (east + west) * depth);
        const rowDischarge = Math.fround(0.5 * (south + north) * depth);
        if (
          Number.isFinite(columnDischarge) &&
          Number.isFinite(rowDischarge) &&
          Number.isFinite(Math.fround(this.equations.speed(depth, columnDischarge))) &&
          Number.isFinite(Math.fround(this.equations.speed(depth, rowDischarge)))
        ) {
          this.state[offset + 1] = columnDischarge;
          this.state[offset + 2] = rowDischarge;
        } else {
          this.unstable = true;
        }
      }
    }
    this.publish();
  }

  step(settings: Float32Array, components: NearshoreComponent[]): boolean {
    if (this.unstable) return false;
    const equations = this.equations;
    for (let cell = 0; cell < this.surface.length; cell++) {
      const offset = WAVE_STATE_STRIDE * cell;
      const relativeBed = this.getBed(cell, settings[0]);
      const bed = Number.isFinite(relativeBed) ? relativeBed : NaN;
      if (!Number.isFinite(relativeBed) && Number.isFinite(this.elevation[cell])) {
        this.unstable = true;
        return false;
      }
      const oldBed = this.bed[cell];
      const oldSurface = this.state[offset];
      const wasWet = oldSurface > oldBed;
      const tideFloods = oldBed >= 0 && bed < 0;
      const surface = Math.fround(Math.max(bed, wasWet ? oldSurface : tideFloods ? 0 : bed));
      equations.bed[cell] = bed;
      equations.base[offset] = surface;
      const depth = surface - bed;
      const fraction = wasWet && depth > MINIMUM_WET_DEPTH ? depth / (oldSurface - oldBed) : 0;
      equations.base[offset + 1] = this.state[offset + 1] * fraction;
      equations.base[offset + 2] = this.state[offset + 2] * fraction;
      equations.base[offset + 3] = this.state[offset + 3];
      equations.base[offset + 4] = this.state[offset + 4];
    }
    if (!equations.advance(this.time, settings, components)) {
      this.unstable = true;
      return false;
    }
    this.bed.set(equations.bed);
    this.state.set(equations.next);
    this.time += settings[1];
    this.publish();
    return true;
  }

  isWet(index: number): boolean {
    return this.surface[index] - this.bed[index] > MINIMUM_WET_DEPTH;
  }

  getSurfaceElevation(index: number): number {
    return this.isWet(index) ? this.surface[index] : this.bed[index];
  }

  getCellVelocity(index: number): [number, number] {
    const offset = WAVE_STATE_STRIDE * index;
    const depth = this.surface[index] - this.bed[index];
    return [
      this.equations.speed(depth, this.state[offset + 1]),
      this.equations.speed(depth, this.state[offset + 2])
    ];
  }

  private publish(): void {
    const {width} = this.configuration;
    for (let cell = 0; cell < this.surface.length; cell++) {
      const offset = WAVE_STATE_STRIDE * cell;
      this.surface[cell] = this.state[offset];
      this.breaking[cell] = this.state[offset + 4];
    }
    for (let cell = 0; cell < this.surface.length; cell++) {
      this.faceColumn[cell] = (cell % width) + 1 < width ? this.faceVelocity(cell, cell + 1, 0) : 0;
      this.faceRow[cell] =
        cell + width < this.surface.length ? this.faceVelocity(cell, cell + width, 1) : 0;
    }
  }

  private faceVelocity(first: number, second: number, axis: 0 | 1): number {
    const sill = Math.max(this.bed[first], this.bed[second]);
    if (!(Math.max(this.surface[first], this.surface[second]) - sill > MINIMUM_WET_DEPTH)) return 0;
    return 0.5 * (this.getCellVelocity(first)[axis] + this.getCellVelocity(second)[axis]);
  }
}
