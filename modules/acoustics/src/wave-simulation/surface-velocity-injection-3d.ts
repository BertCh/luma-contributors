// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  WAVE_CELL_SOLID,
  type SurfaceVelocitySource,
  type WaveField3DSourceTarget,
  type WaveGrid3DDescriptor
} from './wave-equation-3d-types';

const UNMAPPED_CELL = 0xffffffff;

/** Pairs world-space samples (positions in m, areas in m²) with velocities in m/s at time in s. */
export function createSurfaceVelocitySource(
  samples: Omit<SurfaceVelocitySource, 'computeNormalVelocities'>,
  computeNormalVelocities: (time: number, target: Float32Array) => void
): SurfaceVelocitySource {
  return {...samples, computeNormalVelocities};
}

/** Fixed grid and surface patches used to drive the acoustic pressure field. */
export interface SurfaceVelocityInjector3DOptions {
  /** Pressure grid, with spacing in metres and time step in seconds. */
  grid: WaveGrid3DDescriptor;
  /** World-space patches and their outward normal velocities. */
  source: SurfaceVelocitySource;
  /** Material ID per cell. Omit for an all-air grid. */
  cellMaterials?: Uint32Array;
  /** Medium density in kg/m³. Defaults to 1.2. */
  density?: number;
  /** Fallback search radius in metres from the offset sample. Defaults to 1.5 cell widths. */
  maximumSnapDistance?: number;
}

/**
 * Drives the pressure grid with compact vibrating patches (small relative to the wavelength).
 * A patch supplies finite-volume outward flux Q = area × velocity (m³/s), equivalent to a
 * Neumann velocity condition. Areas come from the source geometry, so staircasing leaves
 * the mapped flux unchanged.
 *
 * Integrating p_tt − c²∇²p = ρc² ∂q/∂t over the cell with q = Q δ³(x), and differencing
 * Q at the two half-steps, gives the leapfrog right-hand side
 * Sⁿ = ρc² Δt (Qⁿ⁺½ − Qⁿ⁻½) / h³ in pascals. The pressure target handles local loss.
 */
export class SurfaceVelocityInjector3D {
  /** Unique mapped air-cell indices in ascending order. */
  readonly cellIndices: Uint32Array;
  /** Cell slot per sample, or 0xffffffff if the sample could not be mapped. */
  readonly sampleCellSlots: Uint32Array;
  /** Number of samples dropped because no eligible air cell could be reached. */
  readonly unmappedSampleCount: number;
  /** Total area of dropped samples in m². */
  readonly unmappedArea: number;
  /** Total area of mapped samples in m². */
  readonly mappedArea: number;

  private readonly source: SurfaceVelocitySource;
  private readonly areas: Float32Array;
  private readonly timeStep: number;
  private readonly pressureScale: number;
  private readonly normalVelocities: Float32Array;
  private readonly stepSources: Float64Array;
  private previousVolumeVelocities: Float64Array;
  private nextVolumeVelocities: Float64Array;
  private cachedStepIndex = -1;

  /** Maps the fixed patches and preallocates scratch for fluxes in m³/s and sources in Pa. */
  constructor(options: SurfaceVelocityInjector3DOptions) {
    const {
      grid,
      source,
      cellMaterials,
      density = 1.2,
      maximumSnapDistance = 1.5 * grid.cellSize
    } = options;
    const {cellCountX, cellCountY, cellCountZ, cellSize, origin, timeStep, waveSpeed} = grid;
    const cellCount = cellCountX * cellCountY * cellCountZ;
    if (
      !Number.isInteger(cellCountX) ||
      cellCountX < 1 ||
      !Number.isInteger(cellCountY) ||
      cellCountY < 1 ||
      !Number.isInteger(cellCountZ) ||
      cellCountZ < 1 ||
      cellCount > UNMAPPED_CELL
    ) {
      throw new RangeError(
        'SurfaceVelocityInjector3D grid dimensions must be positive integers with at most 0xffffffff cells'
      );
    }
    if (
      !origin.every(Number.isFinite) ||
      ![cellSize, timeStep, waveSpeed, density].every(
        value => Number.isFinite(value) && value > 0
      ) ||
      !Number.isFinite(maximumSnapDistance) ||
      maximumSnapDistance < 0
    ) {
      throw new RangeError(
        'SurfaceVelocityInjector3D requires finite origin, positive cellSize, timeStep, waveSpeed and density, and nonnegative maximumSnapDistance'
      );
    }
    if (cellMaterials && cellMaterials.length !== cellCount) {
      throw new RangeError(
        'SurfaceVelocityInjector3D cellMaterials length must equal the grid cell count'
      );
    }

    const {positions, normals, areas, sampleCount} = source;
    if (
      !Number.isSafeInteger(sampleCount) ||
      sampleCount < 0 ||
      positions.length !== 3 * sampleCount ||
      normals.length !== 3 * sampleCount ||
      areas.length !== sampleCount
    ) {
      throw new RangeError('SurfaceVelocityInjector3D source arrays must match sampleCount');
    }
    this.source = source;
    this.areas = areas.slice();
    this.timeStep = timeStep;
    this.pressureScale = (density * waveSpeed ** 2 * timeStep) / cellSize ** 3;
    this.sampleCellSlots = new Uint32Array(sampleCount);

    const cells = new Set<number>();
    let unmappedSampleCount = 0;
    let unmappedArea = 0;
    let mappedArea = 0;
    const snapRadius = maximumSnapDistance / cellSize;
    for (let sampleIndex = 0; sampleIndex < sampleCount; sampleIndex++) {
      const offset = 3 * sampleIndex;
      // Candidate in units of h, with integer grid coordinates at cell centres.
      const x = (positions[offset] - origin[0]) / cellSize + 0.5 * normals[offset];
      const y = (positions[offset + 1] - origin[1]) / cellSize + 0.5 * normals[offset + 1];
      const z = (positions[offset + 2] - origin[2]) / cellSize + 0.5 * normals[offset + 2];
      const area = this.areas[sampleIndex];
      if (
        !Number.isFinite(x) ||
        !Number.isFinite(y) ||
        !Number.isFinite(z) ||
        !Number.isFinite(area) ||
        area < 0
      ) {
        throw new RangeError(
          'SurfaceVelocityInjector3D source positions, normals and nonnegative areas must be finite'
        );
      }
      const cell = findAirCell(grid, cellMaterials, x, y, z, snapRadius);
      this.sampleCellSlots[sampleIndex] = cell;
      if (cell === UNMAPPED_CELL) {
        unmappedSampleCount++;
        unmappedArea += area;
      } else {
        cells.add(cell);
        mappedArea += area;
      }
    }
    this.cellIndices = Uint32Array.from(cells).sort();
    const slots = new Map<number, number>();
    for (let slot = 0; slot < this.cellIndices.length; slot++) {
      slots.set(this.cellIndices[slot], slot);
    }
    for (let sampleIndex = 0; sampleIndex < sampleCount; sampleIndex++) {
      this.sampleCellSlots[sampleIndex] =
        slots.get(this.sampleCellSlots[sampleIndex]) ?? UNMAPPED_CELL;
    }
    this.unmappedSampleCount = unmappedSampleCount;
    this.unmappedArea = unmappedArea;
    this.mappedArea = mappedArea;
    this.normalVelocities = new Float32Array(sampleCount);
    this.previousVolumeVelocities = new Float64Array(this.cellIndices.length);
    this.nextVolumeVelocities = new Float64Array(this.cellIndices.length);
    this.stepSources = new Float64Array(this.cellIndices.length);
  }

  /** Writes signed volume velocity in m³/s for each cell slot at time in seconds. */
  computeVolumeVelocities(time: number, target: Float64Array): void {
    const slotCount = this.cellIndices.length;
    if (target.length < slotCount) {
      throw new RangeError(
        'SurfaceVelocityInjector3D volume velocity target must fit all cell slots'
      );
    }
    if (slotCount === 0) return;
    const {source, normalVelocities, sampleCellSlots, areas} = this;
    target.fill(0, 0, slotCount);
    source.computeNormalVelocities(time, normalVelocities);
    for (let sampleIndex = 0; sampleIndex < sampleCellSlots.length; sampleIndex++) {
      const slot = sampleCellSlots[sampleIndex];
      if (slot !== UNMAPPED_CELL)
        target[slot] += normalVelocities[sampleIndex] * areas[sampleIndex];
    }
  }

  /**
   * Writes the right-hand-side sources in Pa for the update from step n to n+1. Grid step
   * zero uses both −Δt/2 and +Δt/2, with Δt in seconds.
   */
  computeStepSources(stepIndex: number, target: Float64Array): void {
    if (
      !Number.isSafeInteger(stepIndex) ||
      stepIndex < 0 ||
      target.length < this.cellIndices.length
    ) {
      throw new RangeError(
        'SurfaceVelocityInjector3D requires a nonnegative integer stepIndex and a target that fits all cell slots'
      );
    }
    this.writeStepSources(stepIndex, target, 0);
  }

  /** Adds the right-hand-side sources in Pa immediately after the field advances from n to n+1. */
  injectStep(target: WaveField3DSourceTarget, stepIndex: number): void {
    this.computeStepSources(stepIndex, this.stepSources);
    target.addCellSources(this.cellIndices, this.stepSources);
  }

  /** Writes right-hand-side sources in Pa to a GPU buffer, packed as [step][cell slot]. */
  fillSourceValues(firstStepIndex: number, stepCount: number, target: Float32Array): void {
    const slotCount = this.cellIndices.length;
    if (
      !Number.isSafeInteger(firstStepIndex) ||
      firstStepIndex < 0 ||
      !Number.isSafeInteger(stepCount) ||
      stepCount < 0 ||
      !Number.isSafeInteger(firstStepIndex + stepCount) ||
      target.length < stepCount * slotCount
    ) {
      throw new RangeError(
        'SurfaceVelocityInjector3D requires a valid step range and a target that fits all steps and cell slots'
      );
    }
    if (slotCount === 0) return;
    for (let offset = 0; offset < stepCount; offset++) {
      this.writeStepSources(firstStepIndex + offset, target, offset * slotCount);
    }
  }

  /** Discards the cached half-step fluxes before restarting or changing the source signal. */
  reset(): void {
    this.cachedStepIndex = -1;
  }

  private writeStepSources(
    stepIndex: number,
    target: Float64Array | Float32Array,
    offset: number
  ): void {
    if (stepIndex !== this.cachedStepIndex) {
      const previousStepIndex = this.cachedStepIndex;
      // Invalidate before calling the producer so a failed callback can be retried.
      this.cachedStepIndex = -1;
      if (previousStepIndex >= 0 && stepIndex === previousStepIndex + 1) {
        const scratch = this.previousVolumeVelocities;
        this.previousVolumeVelocities = this.nextVolumeVelocities;
        this.nextVolumeVelocities = scratch;
      } else {
        this.computeVolumeVelocities(
          (stepIndex - 0.5) * this.timeStep,
          this.previousVolumeVelocities
        );
      }
      this.computeVolumeVelocities((stepIndex + 0.5) * this.timeStep, this.nextVolumeVelocities);
      this.cachedStepIndex = stepIndex;
    }
    const {previousVolumeVelocities, nextVolumeVelocities, pressureScale} = this;
    for (let slot = 0; slot < nextVolumeVelocities.length; slot++) {
      target[offset + slot] =
        pressureScale * (nextVolumeVelocities[slot] - previousVolumeVelocities[slot]);
    }
  }
}

function findAirCell(
  grid: WaveGrid3DDescriptor,
  materials: Uint32Array | undefined,
  x: number,
  y: number,
  z: number,
  radius: number
): number {
  const {cellCountX, cellCountY, cellCountZ} = grid;
  const cellX = Math.floor(x + 0.5);
  const cellY = Math.floor(y + 0.5);
  const cellZ = Math.floor(z + 0.5);
  if (
    cellX >= 0 &&
    cellX < cellCountX &&
    cellY >= 0 &&
    cellY < cellCountY &&
    cellZ >= 0 &&
    cellZ < cellCountZ
  ) {
    const cell = cellX + cellCountX * (cellY + cellCountY * cellZ);
    if (materials?.[cell] !== WAVE_CELL_SOLID) return cell;
  }

  const minimumX = Math.max(0, Math.ceil(x - radius));
  const minimumY = Math.max(0, Math.ceil(y - radius));
  const minimumZ = Math.max(0, Math.ceil(z - radius));
  const maximumX = Math.min(cellCountX - 1, Math.floor(x + radius));
  const maximumY = Math.min(cellCountY - 1, Math.floor(y + radius));
  const maximumZ = Math.min(cellCountZ - 1, Math.floor(z + radius));
  const radiusSquared = radius ** 2;
  let bestDistanceSquared = Infinity;
  let bestCell = UNMAPPED_CELL;
  // Visit in cell index order so equally close air cells resolve to the lowest index.
  for (let sampleZ = minimumZ; sampleZ <= maximumZ; sampleZ++) {
    const squaredZ = (sampleZ - z) ** 2;
    for (let sampleY = minimumY; sampleY <= maximumY; sampleY++) {
      const squaredYZ = squaredZ + (sampleY - y) ** 2;
      const row = cellCountX * (sampleY + cellCountY * sampleZ);
      for (let sampleX = minimumX; sampleX <= maximumX; sampleX++) {
        const cell = row + sampleX;
        const distanceSquared = squaredYZ + (sampleX - x) ** 2;
        if (
          distanceSquared <= radiusSquared &&
          distanceSquared < bestDistanceSquared &&
          materials?.[cell] !== WAVE_CELL_SOLID
        ) {
          bestDistanceSquared = distanceSquared;
          bestCell = cell;
        }
      }
    }
  }
  return bestCell;
}
