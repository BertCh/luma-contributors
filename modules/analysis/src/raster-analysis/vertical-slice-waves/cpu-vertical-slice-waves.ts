// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateRequirement} from '../../analysis-core/kernels/analysis-validation-error';
import {WAVE_GRAVITY} from '../wave-refraction/wave-dispersion';
import {
  buildVerticalSliceInitialState,
  getAiryVelocityScale,
  PARTICLE as particleLayout,
  sampleLine,
  seedSliceColumn,
  SLICE_ID,
  type SliceParticles,
  type VerticalSliceProps,
  WATER_DENSITY
} from './vertical-slice-initial-state';

const PARTICLE = particleLayout;

// With quadratic splines, the particle moment matrix is (cellSize² / 4) I.
function setWeights(weights: Float64Array, fraction: number): void {
  weights[0] = 0.5 * (1.5 - fraction) ** 2;
  weights[1] = 0.75 - (fraction - 1) ** 2;
  weights[2] = 0.5 * (fraction - 0.5) ** 2;
}

/** Experimental float64, unit-width MLS-MPM flume. Grid scratch is reused between steps.
 * Positions and velocities have two independent components throughout the simulation.
 * A dry separation surface supports zero tensile stress. */
export class CPUVerticalSliceModel {
  readonly particles: SliceParticles;
  readonly timeStep: number;
  readonly budget = {
    boundaryImpulseX: 0,
    boundaryImpulseZ: 0,
    gravityImpulseZ: 0,
    addedMass: 0,
    removedMass: 0,
    fluxMomentumX: 0,
    fluxMomentumZ: 0
  };
  time = 0;
  private readonly props: VerticalSliceProps;
  private readonly stride: number;
  private readonly bed: Float64Array;
  private readonly slope: Float64Array;
  private readonly flatBedRow: Int32Array;
  private readonly gridMass: Float64Array;
  private readonly gridX: Float64Array;
  private readonly gridZ: Float64Array;
  private readonly weightsX = new Float64Array(3);
  private readonly weightsZ = new Float64Array(3);
  private readonly transferGrid?: {x: Float64Array; z: Float64Array};
  private inletVelocity = 0;
  private inletSurface = 0;
  private inletTravel = 0;
  private pendingInletArea = 0;
  private failed = false;

  constructor(props: VerticalSliceProps) {
    this.particles = buildVerticalSliceInitialState(props);
    this.props = {
      ...props,
      bedContact: props.bedContact ?? 'interpolated',
      inlet: props.inlet && {
        ...props.inlet,
        surfaceElevation: props.inlet.surfaceElevation.slice(),
        meanVelocity: props.inlet.meanVelocity.slice()
      }
    };
    const acousticStep = (0.4 * props.cellSize) / (props.soundSpeed + props.speedBudget);
    this.timeStep = props.timeStep ?? acousticStep;
    validateRequirement(
      SLICE_ID,
      this.timeStep <= acousticStep,
      'timeStep must fit the acoustic CFL'
    );
    validateRequirement(
      SLICE_ID,
      Number.isFinite(this.timeStep) && this.timeStep > 0 && Number.isFinite(props.soundSpeed ** 2),
      'soundSpeed and cellSize must yield finite stiffness and a positive finite time step'
    );
    this.stride = props.columns + 3;
    const nodes = this.stride * (props.rows + 3);
    this.gridMass = new Float64Array(nodes);
    this.gridX = new Float64Array(nodes);
    this.gridZ = new Float64Array(nodes);
    if (props.flipFraction !== undefined)
      this.transferGrid = {x: new Float64Array(nodes), z: new Float64Array(nodes)};
    this.bed = Float64Array.from({length: this.stride}, (_, column) =>
      sampleLine(
        props.bedElevation,
        ((column - 1) / props.columns) * (props.bedElevation.length - 1)
      )
    );
    this.slope = Float64Array.from(
      this.bed,
      (_, column) =>
        (this.bed[Math.min(this.stride - 1, column + 1)] - this.bed[Math.max(0, column - 1)]) /
        (2 * props.cellSize)
    );
    const packedBed = props.bedElevation instanceof Float32Array;
    this.flatBedRow = Int32Array.from(this.bed, (elevation, column) => {
      if (this.slope[column] !== 0) return -1;
      const row = (elevation - props.floorElevation) / props.cellSize;
      const nearest = Math.round(row);
      // Include roundoff in the supplied elevations and the conversion to cell units.
      const roundoff =
        Number.EPSILON *
        ((Math.abs(elevation) + Math.abs(props.floorElevation)) / props.cellSize + Math.abs(row));
      // A binary32 bed sample can differ from its exact datum by half a ULP.
      const sampleRoundoff = packedBed
        ? 2 ** (Math.max(-126, Math.floor(Math.log2(Math.abs(elevation)))) - 24) / props.cellSize
        : 0;
      return Math.abs(row - nearest) <= roundoff + sampleRoundoff ? nearest + 1 : -1;
    });
  }

  advance(steps: number): void {
    validateRequirement(
      SLICE_ID,
      Number.isSafeInteger(steps) && steps >= 0,
      'steps must be a nonnegative safe integer'
    );
    validateRequirement(
      SLICE_ID,
      !this.failed,
      'advance requires a fresh model after a failed step'
    );
    this.failed = true;
    for (let step = 0; step < steps; step++) {
      this.gridMass.fill(0);
      this.gridX.fill(0);
      this.gridZ.fill(0);
      this.transferGrid?.x.fill(0);
      this.transferGrid?.z.fill(0);
      this.scatter();
      this.updateGrid();
      this.gather();
      this.time += this.timeStep;
    }
    this.failed = false;
  }

  private scatter(): void {
    const {data, count} = this.particles;
    const {cellSize, floorElevation, soundSpeed} = this.props;
    const affineScale = this.transferGrid ? 0 : cellSize;
    const pressureScale = (4 * this.timeStep * soundSpeed ** 2) / cellSize;
    for (let particle = 0; particle < count; particle++) {
      const start = particle * PARTICLE.stride;
      const gridX = data[start + PARTICLE.x] / cellSize;
      const gridZ = (data[start + PARTICLE.z] - floorElevation) / cellSize;
      const baseX = Math.floor(gridX - 0.5);
      const baseZ = Math.floor(gridZ - 0.5);
      const fractionX = gridX - baseX;
      const fractionZ = gridZ - baseZ;
      setWeights(this.weightsX, fractionX);
      setWeights(this.weightsZ, fractionZ);
      const mass = data[start + PARTICLE.mass];
      // p = rho0 c² max(1/J - 1, 0). The material volume is m J/rho0.
      const stress = pressureScale * Math.max(0, 1 - data[start + PARTICLE.volumeRatio]);
      const affineXX = affineScale * data[start + PARTICLE.gradientXX] + stress;
      const affineXZ = affineScale * data[start + PARTICLE.gradientXZ];
      const affineZX = affineScale * data[start + PARTICLE.gradientZX];
      const affineZZ = affineScale * data[start + PARTICLE.gradientZZ] + stress;
      for (let row = 0; row < 3; row++) {
        const first = (baseZ + row + 1) * this.stride + baseX + 1;
        const rowMass = mass * this.weightsZ[row];
        const rowX = data[start + PARTICLE.velocityX] + affineXZ * (row - fractionZ);
        const rowZ = data[start + PARTICLE.velocityZ] + affineZZ * (row - fractionZ);
        for (let column = 0; column < 3; column++) {
          const node = first + column;
          const weight = rowMass * this.weightsX[column];
          if (this.transferGrid) {
            this.transferGrid.x[node] += weight * data[start + PARTICLE.velocityX];
            this.transferGrid.z[node] += weight * data[start + PARTICLE.velocityZ];
          }
          this.gridMass[node] += weight;
          this.gridX[node] += weight * (rowX + affineXX * (column - fractionX));
          this.gridZ[node] += weight * (rowZ + affineZX * (column - fractionX));
        }
      }
    }
  }

  private updateGrid(): void {
    const {cellSize, floorElevation, columns, inlet, openOutlet, waterLevel} = this.props;
    const sample = inlet ? (this.time + this.timeStep / 2) / inlet.sampleSeconds : 0;
    if (inlet) {
      this.inletVelocity = sampleLine(inlet.meanVelocity, sample);
      this.inletSurface = waterLevel + sampleLine(inlet.surfaceElevation, sample);
      if (inlet.mode === 'characteristic') this.setInletCharacteristic();
    }
    const inletVelocity = this.inletVelocity;
    const surface = inlet ? this.inletSurface : this.bed[1];
    const depth = surface - this.bed[1];
    let totalMass = 0;
    for (let node = 0; node < this.gridMass.length; node++) {
      const mass = this.gridMass[node];
      if (mass === 0) continue;
      totalMass += mass;
      if (this.transferGrid) {
        this.transferGrid.x[node] /= mass;
        this.transferGrid.z[node] /= mass;
      }
      const column = node % this.stride;
      const row = Math.floor(node / this.stride);
      const elevation = floorElevation + (row - 1) * cellSize;
      const beforeX = this.gridX[node] / mass;
      const beforeZ = this.gridZ[node] / mass - WAVE_GRAVITY * this.timeStep;
      let horizontal = beforeX;
      let vertical = beforeZ;
      if (column === 1 || (inlet && column === 0)) {
        horizontal =
          depth > 0
            ? inletVelocity *
              getAiryVelocityScale(
                this.props.waveNumber,
                depth,
                Math.min(depth, Math.max(0, elevation - this.bed[1]))
              ).horizontal
            : 0;
      } else if (!openOutlet && column === columns + 1) {
        horizontal = 0;
      }
      const slope = this.slope[column];
      const inward = vertical - slope * horizontal;
      if (
        (this.flatBedRow[column] < 0
          ? elevation <= this.bed[column]
          : row === this.flatBedRow[column]) &&
        !(
          this.props.bedContact === 'interpolated' &&
          this.flatBedRow[column] < 0 &&
          this.bed[column] - elevation < cellSize
        ) &&
        inward < 0
      ) {
        const correction = inward / (1 + slope ** 2);
        horizontal += slope * correction;
        vertical -= correction;
      }
      this.budget.boundaryImpulseX += mass * (horizontal - beforeX);
      this.budget.boundaryImpulseZ += mass * (vertical - beforeZ);
      this.gridX[node] = horizontal;
      this.gridZ[node] = vertical;
    }
    this.budget.gravityImpulseZ -= totalMass * WAVE_GRAVITY * this.timeStep;
    // A quadratic stencil reaches one node past a wall. Fold its mass and signed
    // momentum back before interpolation, or a constant pressure accelerates
    // the first interior node because its stencil lacks mirror support.
    for (let row = 0; row < this.props.rows + 3; row++) {
      const first = row * this.stride;
      if (!inlet) this.reflectPair(first, first + 2, true);
      if (!openOutlet) this.reflectPair(first + columns + 2, first + columns, true);
    }
    for (let column = 0; column < this.stride; column++) {
      const row = this.flatBedRow[column];
      if (row < 0 && this.props.bedContact === 'interpolated') this.projectBed(column);
      if (row >= 1)
        this.reflectPair((row - 1) * this.stride + column, (row + 1) * this.stride + column, false);
    }
  }

  /** Minimum kinetic-energy impulse imposing nonnegative interpolated normal
   * velocity at the bed. Both bracketing nodes retain their tangential velocity. */
  private projectBed(column: number): void {
    const coordinate = (this.bed[column] - this.props.floorElevation) / this.props.cellSize + 1;
    const lower = Math.floor(coordinate) * this.stride + column;
    const upper = lower + this.stride;
    const above = coordinate - Math.floor(coordinate);
    const below = 1 - above;
    const lowerMass = this.gridMass[lower];
    const upperMass = this.gridMass[upper];
    const slope = this.slope[column];
    const normal =
      below * (this.gridZ[lower] - slope * this.gridX[lower]) +
      above * (this.gridZ[upper] - slope * this.gridX[upper]);
    if (normal >= 0) return;
    const lowerWeight = lowerMass > 0 ? below / lowerMass : 0;
    const upperWeight = upperMass > 0 ? above / upperMass : 0;
    const inverseMass = below * lowerWeight + above * upperWeight;
    if (inverseMass === 0) return;
    const impulse = -normal / ((1 + slope ** 2) * inverseMass);
    this.gridX[lower] -= slope * impulse * lowerWeight;
    this.gridZ[lower] += impulse * lowerWeight;
    this.gridX[upper] -= slope * impulse * upperWeight;
    this.gridZ[upper] += impulse * upperWeight;
    const verticalImpulse = impulse * (lowerMass * lowerWeight + upperMass * upperWeight);
    this.budget.boundaryImpulseX -= slope * verticalImpulse;
    this.budget.boundaryImpulseZ += verticalImpulse;
  }

  private reflectPair(ghost: number, interior: number, sideWall: boolean): void {
    const ghostMass = this.gridMass[ghost];
    if (ghostMass === 0) return;
    const interiorMass = this.gridMass[interior];
    const total = ghostMass + interiorMass;
    const signX = sideWall ? -1 : 1;
    const signZ = -signX;
    const horizontal =
      (interiorMass * this.gridX[interior] + signX * ghostMass * this.gridX[ghost]) / total;
    const vertical =
      (interiorMass * this.gridZ[interior] + signZ * ghostMass * this.gridZ[ghost]) / total;
    this.budget.boundaryImpulseX +=
      interiorMass * (horizontal - this.gridX[interior]) +
      ghostMass * (signX * horizontal - this.gridX[ghost]);
    this.budget.boundaryImpulseZ +=
      interiorMass * (vertical - this.gridZ[interior]) +
      ghostMass * (signZ * vertical - this.gridZ[ghost]);
    this.gridX[interior] = horizontal;
    this.gridX[ghost] = signX * horizontal;
    this.gridZ[interior] = vertical;
    this.gridZ[ghost] = signZ * vertical;
  }

  private gather(): void {
    const {data} = this.particles;
    const {cellSize, floorElevation, columns, rows, inlet, openOutlet} = this.props;
    const width = columns * cellSize;
    for (let particle = this.particles.count - 1; particle >= 0; particle--) {
      const start = particle * PARTICLE.stride;
      const gridX = data[start + PARTICLE.x] / cellSize;
      const gridZ = (data[start + PARTICLE.z] - floorElevation) / cellSize;
      const baseX = Math.floor(gridX - 0.5);
      const baseZ = Math.floor(gridZ - 0.5);
      const fractionX = gridX - baseX;
      const fractionZ = gridZ - baseZ;
      setWeights(this.weightsX, fractionX);
      setWeights(this.weightsZ, fractionZ);
      let horizontal = 0;
      let vertical = 0;
      let oldGridX = 0;
      let oldGridZ = 0;
      let gradientXX = 0;
      let gradientXZ = 0;
      let gradientZX = 0;
      let gradientZZ = 0;
      for (let row = 0; row < 3; row++) {
        const first = (baseZ + row + 1) * this.stride + baseX + 1;
        for (let column = 0; column < 3; column++) {
          const weight = this.weightsZ[row] * this.weightsX[column];
          const weightedX = weight * this.gridX[first + column];
          const weightedZ = weight * this.gridZ[first + column];
          if (this.transferGrid) {
            oldGridX += weight * this.transferGrid.x[first + column];
            oldGridZ += weight * this.transferGrid.z[first + column];
          }
          horizontal += weightedX;
          vertical += weightedZ;
          gradientXX += weightedX * (column - fractionX);
          gradientXZ += weightedX * (row - fractionZ);
          gradientZX += weightedZ * (column - fractionX);
          gradientZZ += weightedZ * (row - fractionZ);
        }
      }
      const factor = 4 / cellSize;
      data[start + PARTICLE.gradientXX] = gradientXX * factor;
      data[start + PARTICLE.gradientXZ] = gradientXZ * factor;
      data[start + PARTICLE.gradientZX] = gradientZX * factor;
      data[start + PARTICLE.gradientZZ] = gradientZZ * factor;
      // First-order continuity: DJ/Dt = J div(v). Release tension in separated water.
      const ratio =
        data[start + PARTICLE.volumeRatio] *
        (1 + this.timeStep * factor * (gradientXX + gradientZZ));
      const x = data[start + PARTICLE.x] + this.timeStep * horizontal;
      const z = data[start + PARTICLE.z] + this.timeStep * vertical;
      // Advect with grid velocity on both transfers. FLIP adds the grid impulse
      // to the material velocity, using momentum from before pressure and contact.
      if (this.transferGrid) {
        horizontal +=
          (this.props.flipFraction ?? 0) * (data[start + PARTICLE.velocityX] - oldGridX);
        vertical += (this.props.flipFraction ?? 0) * (data[start + PARTICLE.velocityZ] - oldGridZ);
      }
      if (
        !(
          ratio > 0 &&
          Number.isFinite(ratio) &&
          horizontal ** 2 + vertical ** 2 <= this.props.speedBudget ** 2 &&
          Number.isFinite(x) &&
          z <= floorElevation + rows * cellSize &&
          Number.isFinite(z)
        )
      ) {
        throw new Error(
          `${SLICE_ID}: invalid state at ${this.time} s (J=${ratio}, speed=${Math.hypot(horizontal, vertical)}/${this.props.speedBudget}, x=${x}, z=${z}/${floorElevation + rows * cellSize})`
        );
      }
      data[start + PARTICLE.volumeRatio] =
        this.props.volumeHistory === 'reset' ? Math.min(1, ratio) : ratio;
      const mass = data[start + PARTICLE.mass];
      if ((inlet && x < 0) || (openOutlet && x >= width)) {
        this.budget.removedMass += mass;
        this.budget.fluxMomentumX -= horizontal * mass;
        this.budget.fluxMomentumZ -= vertical * mass;
        const last = --this.particles.count * PARTICLE.stride;
        data.copyWithin(start, last, last + PARTICLE.stride);
        continue;
      }
      const boundedX = Math.min(width, Math.max(0, x));
      const bedCoordinate = boundedX / cellSize + 1;
      const bedColumn = Math.floor(bedCoordinate);
      const slope = (this.bed[bedColumn + 1] - this.bed[bedColumn]) / cellSize;
      const bed = this.bed[bedColumn] + (bedCoordinate - bedColumn) * slope * cellSize;
      const beforeX = horizontal;
      const beforeZ = vertical;
      if (boundedX !== x) horizontal = 0;
      if (z < bed && vertical < slope * horizontal) {
        const correction = (vertical - slope * horizontal) / (1 + slope ** 2);
        horizontal += slope * correction;
        vertical -= correction;
      }
      this.budget.boundaryImpulseX += mass * (horizontal - beforeX);
      this.budget.boundaryImpulseZ += mass * (vertical - beforeZ);
      data[start + PARTICLE.x] = boundedX;
      data[start + PARTICLE.z] = Math.max(z, bed);
      data[start + PARTICLE.velocityX] = horizontal;
      data[start + PARTICLE.velocityZ] = vertical;
    }
    if (inlet) this.addInletColumn();
  }

  // Incoming u+c*eta/h from the external line, outgoing u-c*eta/h from
  // a complete interior spline centered two cells in. Reconstruct both traces
  // once and use them for grid momentum and slab discharge alike.
  private setInletCharacteristic(): void {
    const {data, count} = this.particles;
    const {cellSize, waterLevel} = this.props;
    const depth = waterLevel - this.bed[1];
    let area = 0;
    let discharge = 0;
    for (let particle = 0; particle < count; particle++) {
      const start = particle * PARTICLE.stride;
      const distance = Math.abs(data[start + PARTICLE.x] / cellSize - 2);
      if (distance >= 1.5) continue;
      const weight = distance < 0.5 ? 0.75 - distance ** 2 : 0.5 * (1.5 - distance) ** 2;
      const volume =
        (weight * data[start + PARTICLE.mass] * Math.min(1, data[start + PARTICLE.volumeRatio])) /
        WATER_DENSITY;
      area += volume;
      discharge += volume * data[start + PARTICLE.velocityX];
    }
    const impedance = Math.sqrt(WAVE_GRAVITY / depth);
    const outgoing =
      area > 0 ? discharge / area - impedance * (area / cellSize + this.bed[3] - waterLevel) : 0;
    const incoming = this.inletVelocity + impedance * (this.inletSurface - waterLevel);
    this.inletVelocity = (incoming + outgoing) / 2;
    this.inletSurface = waterLevel + (incoming - outgoing) / (2 * impedance);
    if (
      !(
        this.inletSurface <= this.props.floorElevation + this.props.rows * cellSize &&
        Math.abs(this.inletVelocity) <= this.props.speedBudget
      )
    ) {
      throw new Error(
        `${SLICE_ID}: characteristic inlet exceeded the window or speed bound at ${this.time} s`
      );
    }
  }

  private addInletColumn(): void {
    const {inlet, cellSize} = this.props;
    if (!inlet) return;
    const meanVelocity = this.inletVelocity;
    const surface = this.inletSurface;
    if (meanVelocity <= 0 || surface <= this.bed[1]) return;
    const depth = surface - this.bed[1];
    let travel = this.timeStep * meanVelocity;
    const slabWidth = cellSize / (this.props.particlesPerAxis ?? 2);
    const first = this.particles.count * PARTICLE.stride;
    // Emit every full particle-width slab. Credit variable depth at the time
    // of crossing and advect the emitted points through the remaining travel.
    while (travel >= slabWidth - this.inletTravel) {
      const remaining = slabWidth - this.inletTravel;
      const slabDepth = (this.pendingInletArea + remaining * depth) / slabWidth;
      travel -= remaining;
      seedSliceColumn(
        this.particles,
        this.props,
        travel,
        this.bed[1],
        this.bed[1] + slabDepth,
        meanVelocity,
        0,
        this.slope[1],
        -1,
        0,
        true
      );
      this.inletTravel = 0;
      this.pendingInletArea = 0;
    }
    this.inletTravel += travel;
    this.pendingInletArea += travel * depth;
    const {data, count} = this.particles;
    for (let start = first; start < count * PARTICLE.stride; start += PARTICLE.stride) {
      const mass = data[start + PARTICLE.mass];
      this.budget.addedMass += mass;
      this.budget.fluxMomentumX += mass * data[start + PARTICLE.velocityX];
      this.budget.fluxMomentumZ += mass * data[start + PARTICLE.velocityZ];
    }
  }
}

/** Standalone experimental CPU reference. Inputs are borrowed read-only. Returns a fresh
 * packed float64 state (see PARTICLE), elapsed seconds and external momentum/mass budgets.
 * What differs from the GPU contributor: the spike has only a CPU implementation. */
export function computeVerticalSliceWavesOnCPU(props: VerticalSliceProps, steps: number) {
  const model = new CPUVerticalSliceModel(props);
  model.advance(steps);
  return {
    particles: model.particles.data.slice(0, model.particles.count * PARTICLE.stride),
    budget: model.budget,
    time: model.time,
    timeStep: model.timeStep
  };
}

export function getSlicePressure(volumeRatio: number, soundSpeed: number): number {
  return WATER_DENSITY * soundSpeed ** 2 * Math.max(0, 1 / volumeRatio - 1);
}
