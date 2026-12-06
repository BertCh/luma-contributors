// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2023 plynett

import {WAVE_GRAVITY as GRAVITY} from '../wave-refraction/wave-dispersion';
import {
  DEFAULT_MANNING,
  GPU_NEARSHORE_WAVES_MAXIMUM_COURANT,
  MINIMUM_WET_DEPTH,
  type NearshoreWavesConfiguration
} from './nearshore-waves-parameters';

export const MADSEN_SORENSEN_DISPERSION = 1 / 15;
export const MADSEN_SORENSEN_INERTIA = 1 / 3 + MADSEN_SORENSEN_DISPERSION;
const PHASE_MATCH_DEPTH = 3;
// At kh = 3, target 0.58% above Airy to fit both the MS speed and long-baseline
// Airy phase budgets. The fourth-order correction keeps the leading MS coefficients.
const PHASE_MATCH_AIRY_SPEED_RATIO = 1.0058;
const PHASE_QUALIFICATION_POINTS_PER_WAVE = 24;
const RESOLVED_COUPLING_RESIDUAL = 0.01;
const phaseSquared = PHASE_MATCH_DEPTH ** 2;
const extraInertia =
  (((1 + MADSEN_SORENSEN_DISPERSION * phaseSquared) * PHASE_MATCH_DEPTH) /
    (Math.tanh(PHASE_MATCH_DEPTH) * PHASE_MATCH_AIRY_SPEED_RATIO ** 2) -
    1 -
    MADSEN_SORENSEN_INERTIA * phaseSquared) /
  phaseSquared ** 2;
export const MAIN_INERTIA =
  0.5 * (MADSEN_SORENSEN_INERTIA + Math.sqrt(MADSEN_SORENSEN_INERTIA ** 2 - 4 * extraInertia));
export const PHASE_INERTIA = MADSEN_SORENSEN_INERTIA - MAIN_INERTIA;
/** Block-Jacobi budget from the largest flat-bed coupling in the resolved band. */
export function getInertiaSweepCount(
  configuration: NearshoreWavesConfiguration,
  phaseFilter: boolean
): number {
  const relativeDepth = Math.min(
    PHASE_MATCH_DEPTH,
    (2 * Math.PI * configuration.maximumDepth) /
      (PHASE_QUALIFICATION_POINTS_PER_WAVE * configuration.cellSize)
  );
  const inertia = phaseFilter ? PHASE_INERTIA : MAIN_INERTIA;
  const diagonalMode = 0.5 * inertia * relativeDepth ** 2;
  // At fixed wavenumber the coupling spectral radius is largest at 45°. Its
  // normalized magnitude is n/(1+n), with n = inertia * (kh)^2 / 2.
  const coupling = diagonalMode / (1 + diagonalMode);
  return Math.max(
    phaseFilter ? 2 : 3,
    Math.ceil(Math.log(RESOLVED_COUPLING_RESIDUAL) / Math.log(coupling))
  );
}
export const WAVE_BREAKING_RELAXATION = 5;
export const WAVE_BREAKING_MINIMUM_TRANSPORT_FROUDE = 0.01;
export const WAVE_STATE_STRIDE = 5;
export const MAXIMUM_DISPERSIVE_BED_SLOPE = 0.3;
export const VELOCITY_DEPTH_IN_CELLS = 0.1;
export const MAXIMUM_FILM_FROUDE = 3;
export const SMOOTH_FACE_BLEND = 0.97;
export const SMOOTH_FACE_STEEPNESS = 0.18;
const PINNED_BED = NaN;
const FLUX_WORDS = 6;
const WALL = -1;

type State = Float64Array;
type Axis = 0 | 1;
type Component = {
  amplitude: number;
  frequency: number;
  waveColumn: number;
  waveRow: number;
  phase: number;
  velocityColumn: number;
  velocityRow: number;
};

/** Discretizes Tavakkol and Lynett (2017), equations (4)–(13), in depth and discharge. */
export class MadsenSorensenStep {
  readonly base: State;
  next: State;
  readonly bed: Float32Array;
  private stage: State;
  private readonly stencils: [Int32Array, Int32Array, Int32Array, Int32Array];
  private readonly faceFlux: [Float64Array, Float64Array];
  private readonly drain: Float64Array;
  private readonly breakingViscosity: Float64Array;
  private readonly massRate: Float64Array;
  private readonly source: Float64Array;
  private readonly derivative: [Float64Array, Float64Array];
  private readonly iterate: Float64Array;
  private readonly diagonal: Float64Array;
  private readonly dispersion: Float64Array;
  private readonly depthSlope: Float64Array;
  private readonly etaLaplacian: Float64Array;
  private readonly sponge: Float64Array;
  private activeTimeStep = 0;
  private stageTime = 0;
  private settings: Float32Array = new Float32Array(0);
  private components: readonly Component[] = [];
  private readonly count: number;
  private readonly inverseCellSize: number;
  private readonly velocityDepth: number;
  private readonly mainSweeps: number;
  private readonly phaseSweeps: number;

  constructor(readonly configuration: NearshoreWavesConfiguration) {
    const {width, height, cellSize, spongeWidth, solid} = configuration;
    this.count = width * height;
    this.mainSweeps = getInertiaSweepCount(configuration, false);
    this.phaseSweeps = getInertiaSweepCount(configuration, true);
    this.inverseCellSize = 1 / cellSize;
    // Regularize velocity from thin films while keeping their conserved water depth.
    this.velocityDepth = Math.max(MINIMUM_WET_DEPTH, VELOCITY_DEPTH_IN_CELLS * cellSize);
    this.base = new Float64Array(this.count * WAVE_STATE_STRIDE);
    this.stage = new Float64Array(this.base.length);
    this.next = new Float64Array(this.base.length);
    this.bed = new Float32Array(this.count);
    this.stencils = [
      new Int32Array(this.count),
      new Int32Array(this.count),
      new Int32Array(this.count),
      new Int32Array(this.count)
    ];
    this.faceFlux = [
      new Float64Array((this.count + 1) * FLUX_WORDS),
      new Float64Array((this.count + 1) * FLUX_WORDS)
    ];
    this.drain = new Float64Array(this.count + 1).fill(1);
    this.breakingViscosity = new Float64Array(this.count);
    this.massRate = new Float64Array(this.count);
    this.source = new Float64Array(2 * this.count);
    this.derivative = [new Float64Array(2 * this.count), new Float64Array(2 * this.count)];
    this.iterate = new Float64Array(this.count);
    this.diagonal = new Float64Array(this.count);
    this.dispersion = new Float64Array(this.count);
    this.depthSlope = new Float64Array(2 * this.count);
    this.etaLaplacian = new Float64Array(this.count);
    this.sponge = new Float64Array(3 * this.count);
    for (let cell = 0; cell < this.count; cell++) {
      const column = cell % width;
      const row = Math.floor(cell / width);
      this.stencils[0][cell] = column > 0 ? cell - 1 : WALL;
      this.stencils[1][cell] = column + 1 < width ? cell + 1 : WALL;
      this.stencils[2][cell] = row > 0 ? cell - width : WALL;
      this.stencils[3][cell] = row + 1 < height ? cell + width : WALL;
      const distances = [column + 0.5, width - column - 0.5, row + 0.5, height - row - 0.5];
      for (let side = 0; spongeWidth > 0 && side < solid.length; side++) {
        if (solid[side]) continue;
        const weight = Math.max(0, 1 - distances[side] / spongeWidth) ** 2;
        this.sponge[3 * cell] += weight;
        if (side === configuration.maker) this.sponge[3 * cell + 1] = weight;
        if (side === configuration.lateralMaker) this.sponge[3 * cell + 2] = weight;
      }
    }
  }

  advance(time: number, settings: Float32Array, components: readonly Component[]): boolean {
    this.settings = settings;
    this.activeTimeStep = settings[1];
    this.components = components;
    if (!this.isAdmissible(this.base)) return false;
    this.prepareDispersion();
    const manning = settings[11] ?? DEFAULT_MANNING;
    this.stage.set(this.base);
    for (let stage = 0; stage < 3; stage++) {
      this.stageTime = time + this.activeTimeStep * [0, 1, 0.5][stage];
      this.measureFaces(this.stage);
      this.measureDrain(this.stage);
      this.measureSource(this.stage);
      const oneDimensional = this.isSymmetricChannel();
      const main = this.solveMomentum(MAIN_INERTIA, true, oneDimensional ? 1 : this.mainSweeps);
      this.source.set(main);
      const derivative = this.solveMomentum(
        PHASE_INERTIA,
        false,
        oneDimensional ? 1 : this.phaseSweeps
      );
      const mix = [0, 0.75, 1 / 3][stage];
      for (let cell = 0; cell < this.count; cell++) {
        const offset = cell * WAVE_STATE_STRIDE;
        if (!Number.isFinite(this.bed[cell])) {
          this.next[offset] = PINNED_BED;
          this.next[offset + 1] = this.next[offset + 2] = 0;
          continue;
        }
        const surface = this.stage[offset] + this.activeTimeStep * this.massRate[cell];
        const elevation = Math.max(this.bed[cell], surface + mix * (this.base[offset] - surface));
        if (!Number.isFinite(elevation)) return false;
        this.next[offset] = elevation;
        for (const axis of [0, 1] as const) {
          const field = offset + 1 + axis;
          const discharge = this.stage[field] + this.activeTimeStep * derivative[2 * cell + axis];
          if (!Number.isFinite(discharge)) return false;
          this.next[field] = discharge + mix * (this.base[field] - discharge);
        }
        const depth = elevation - this.bed[cell];
        const factor = this.shallowMomentumScale(
          depth,
          this.next[offset + 1],
          this.next[offset + 2],
          manning,
          (1 - mix) * this.activeTimeStep
        );
        this.next[offset + 1] *= factor;
        this.next[offset + 2] *= factor;
      }
      [this.stage, this.next] = [this.next, this.stage];
    }
    this.stageTime = time + this.activeTimeStep;
    this.measureFaces(this.stage);
    this.measureDrain(this.stage);
    for (let cell = 0; cell < this.count; cell++) {
      const offset = cell * WAVE_STATE_STRIDE;
      if (Number.isFinite(this.bed[cell])) {
        const depth = this.stage[offset] - this.bed[cell];
        const front = -this.divergence(cell, 0, false);
        const age = this.getBreakerAge(cell);
        const threshold = this.breakerThreshold(depth, age);
        const intensity =
          depth > MINIMUM_WET_DEPTH && front > threshold ? Math.min(1, front / threshold - 1) : 0;
        this.stage[offset + 3] =
          intensity > 0
            ? Math.min(
                age + this.activeTimeStep,
                WAVE_BREAKING_RELAXATION * Math.sqrt(depth / GRAVITY)
              )
            : 0;
        this.stage[offset + 4] = intensity;
      } else {
        this.stage[offset + 3] = this.stage[offset + 4] = 0;
      }
    }
    this.next.set(this.stage);
    return this.isAdmissible(this.next, true);
  }

  speed(depth: number, discharge: number): number {
    if (depth <= MINIMUM_WET_DEPTH || !Number.isFinite(depth)) return 0;
    if (depth >= this.velocityDepth) return discharge / depth;
    return (Math.SQRT2 * depth * discharge) / Math.sqrt(depth ** 4 + this.velocityDepth ** 4);
  }

  private shallowMomentumScale(
    depth: number,
    column: number,
    row: number,
    manning: number,
    dt: number
  ): number {
    if (depth <= MINIMUM_WET_DEPTH) return 0;
    if (column === 0 && row === 0) return 1;
    const magnitude = Math.sqrt(column * column + row * row);
    const {maximumFroude, manningAtAllDepths} = this.configuration;
    // A bound at every depth, as Celeris places on its face velocities.
    const bound =
      maximumFroude > 0
        ? Math.min(1, (maximumFroude * depth * Math.sqrt(GRAVITY * depth)) / magnitude)
        : 1;
    if (depth >= 2 * this.velocityDepth && !manningAtAllDepths) return bound;
    const drag = (dt * GRAVITY * manning ** 2 * this.speed(depth, magnitude)) / depth ** (4 / 3);
    // Bed friction of the whole water column, which holds wave-driven currents.
    if (depth >= 2 * this.velocityDepth) return Math.min(bound, 1 / (1 + drag));
    const taper = Math.min(1, (2 * this.velocityDepth - depth) / this.velocityDepth);
    const damped = 1 / (1 + (manningAtAllDepths ? 1 : taper) * drag);
    const limit = MAXIMUM_FILM_FROUDE * depth * Math.sqrt(GRAVITY * depth);
    // Cap conserved momentum in the unresolved film, tapering the cap toward deeper water.
    return Math.min(bound, damped, limit / (taper * magnitude));
  }

  isAdmissible(state: State, includeFaces = false): boolean {
    const ratio = this.activeTimeStep * this.inverseCellSize;
    for (let cell = 0; cell < this.count; cell++) {
      const bed = this.bed[cell];
      if (!Number.isFinite(bed)) continue;
      const offset = cell * WAVE_STATE_STRIDE;
      const depth = state[offset] - bed;
      const column = this.speed(depth, state[offset + 1]);
      const row = this.speed(depth, state[offset + 2]);
      let signal = Math.sqrt(GRAVITY * depth) + Math.max(Math.abs(column), Math.abs(row));
      if (includeFaces) {
        for (const axis of [0, 1] as const) {
          const flux = this.faceFlux[axis];
          signal = Math.max(
            signal,
            flux[FLUX_WORDS * cell + 5] - 1,
            flux[FLUX_WORDS * this.faceOwner(cell, axis) + 5] - 1
          );
        }
      }
      if (
        !(
          depth <= this.configuration.maximumDepth &&
          ratio * signal <= GPU_NEARSHORE_WAVES_MAXIMUM_COURANT + 1e-7
        )
      )
        return false;
    }
    return true;
  }

  private prepareDispersion(): void {
    for (let cell = 0; cell < this.count; cell++) {
      const bed = this.bed[cell];
      const depth = Math.min(this.configuration.maximumDepth, Math.max(0, -bed));
      const wet = this.base[cell * WAVE_STATE_STRIDE] - bed;
      this.dispersion[cell] =
        Number.isFinite(bed) && wet > this.velocityDepth && depth > this.velocityDepth ? depth : 0;
    }
    for (let cell = 0; cell < this.count; cell++) {
      for (const axis of [0, 1] as const) {
        const back = this.neighbour(cell, axis, false);
        const ahead = this.neighbour(cell, axis, true);
        const scaledSlope =
          0.5 * (this.dispersion[ahead] - this.dispersion[back]) * this.inverseCellSize;
        // The underlying equations assume a mild slope. Near vertical steps and dry
        // interfaces, blend to hydrostatic transport instead of differentiating the jump.
        this.depthSlope[2 * cell + axis] = Math.max(
          -MAXIMUM_DISPERSIVE_BED_SLOPE,
          Math.min(MAXIMUM_DISPERSIVE_BED_SLOPE, scaledSlope)
        );
      }
    }
  }

  private neighbour(cell: number, axis: Axis, ahead: boolean): number {
    const other = this.stencils[2 * axis + Number(ahead)][cell];
    return other >= 0 && Number.isFinite(this.bed[other]) ? other : cell;
  }

  private stateAt(state: State, cell: number, axis: Axis, ahead: boolean, field: number): number {
    const other = this.neighbour(cell, axis, ahead);
    const value = state[other * WAVE_STATE_STRIDE + field];
    if (field === 0 && value - this.bed[other] <= MINIMUM_WET_DEPTH) {
      return state[cell * WAVE_STATE_STRIDE];
    }
    return other === cell && field === axis + 1 ? -value : value;
  }

  private reconstruct(
    state: State,
    cell: number,
    axis: Axis,
    ahead: boolean,
    field: number
  ): number {
    const middle = state[cell * WAVE_STATE_STRIDE + field];
    const depth = state[cell * WAVE_STATE_STRIDE] - this.bed[cell];
    if (depth <= this.velocityDepth) return middle;
    const left = middle - this.stateAt(state, cell, axis, false, field);
    const right = this.stateAt(state, cell, axis, true, field) - middle;
    const average = 0.5 * (left + right);
    // TVB reconstruction permits smooth extrema and reduces to MC near strong curvature.
    const scale = field === 0 ? depth : depth * Math.sqrt(GRAVITY * depth);
    const slope =
      Math.abs(right - left) < 0.025 * scale
        ? average
        : left * right > 0
          ? Math.sign(average) *
            Math.min(Math.abs(average), 2 * Math.abs(left), 2 * Math.abs(right))
          : 0;
    return middle + (ahead ? 0.5 : -0.5) * slope;
  }

  private pressureDeparture(
    bed: number,
    centre: number,
    reconstructed: number,
    faceDepth: number
  ): number {
    const limitedCentre = Math.max(centre, bed);
    const limitedFace = Math.max(reconstructed, bed);
    // Difference of squares without forming two rounded hydrostatic pressures.
    return 0.5 * GRAVITY * (faceDepth + (limitedCentre - bed)) * (limitedFace - limitedCentre);
  }

  private smoothFace(
    state: State,
    left: number,
    right: number,
    leftBack: number,
    rightAhead: number,
    leftValue: number,
    rightValue: number,
    field: number,
    blend: number
  ): [number, number] {
    const innerLeft = state[left * WAVE_STATE_STRIDE + field];
    const innerRight = state[right * WAVE_STATE_STRIDE + field];
    // Cell-average cubic reconstruction at the face. Both traces approach the
    // common smooth value, retaining a small Rusanov jump for grid-scale damping.
    const common =
      innerLeft +
      0.5 * (innerRight - innerLeft) +
      (innerLeft -
        state[leftBack * WAVE_STATE_STRIDE + field] +
        (innerRight - state[rightAhead * WAVE_STATE_STRIDE + field])) /
        12;
    return [leftValue + blend * (common - leftValue), rightValue + blend * (common - rightValue)];
  }

  private measureFaces(state: State): void {
    for (const axis of [0, 1] as const) {
      const flux = this.faceFlux[axis];
      for (let cell = 0; cell < this.count; cell++) {
        const right = this.neighbour(cell, axis, true);
        const offset = FLUX_WORDS * cell;
        if (right === cell || !Number.isFinite(this.bed[cell])) {
          flux[offset] =
            flux[offset + 1] =
            flux[offset + 2] =
            flux[offset + 3] =
            flux[offset + 4] =
            flux[offset + 5] =
              0;
          continue;
        }
        const sill = Math.max(this.bed[cell], this.bed[right]);
        const leftBack = this.neighbour(cell, axis, false);
        const rightAhead = this.neighbour(right, axis, true);
        const localDepth = Math.min(
          state[cell * WAVE_STATE_STRIDE] - this.bed[cell],
          state[right * WAVE_STATE_STRIDE] - this.bed[right],
          state[leftBack * WAVE_STATE_STRIDE] - this.bed[leftBack],
          state[rightAhead * WAVE_STATE_STRIDE] - this.bed[rightAhead]
        );
        const jump = Math.abs(state[right * WAVE_STATE_STRIDE] - state[cell * WAVE_STATE_STRIDE]);
        const blend =
          leftBack !== cell &&
          rightAhead !== right &&
          localDepth > this.velocityDepth &&
          jump < SMOOTH_FACE_STEEPNESS * localDepth
            ? SMOOTH_FACE_BLEND
            : 0;
        const reconstructFace = (field: number) =>
          this.smoothFace(
            state,
            cell,
            right,
            leftBack,
            rightAhead,
            this.reconstruct(state, cell, axis, true, field),
            this.reconstruct(state, right, axis, false, field),
            field,
            blend
          );
        const [leftEta, rightEta] = reconstructFace(0);
        const [leftNormal, rightNormal] = reconstructFace(axis + 1);
        const [leftTangent, rightTangent] = reconstructFace(2 - axis);
        const ownLeft = Math.max(0, leftEta - this.bed[cell]);
        const ownRight = Math.max(0, rightEta - this.bed[right]);
        const depthLeft = Math.max(0, leftEta - sill);
        const depthRight = Math.max(0, rightEta - sill);
        const normalLeft = this.speed(ownLeft, leftNormal);
        const normalRight = this.speed(ownRight, rightNormal);
        const tangentLeft = this.speed(ownLeft, leftTangent);
        const tangentRight = this.speed(ownRight, rightTangent);
        const speed = Math.max(
          Math.abs(normalLeft) + Math.sqrt(GRAVITY * depthLeft),
          Math.abs(normalRight) + Math.sqrt(GRAVITY * depthRight)
        );
        const dischargeLeft = depthLeft * normalLeft;
        const dischargeRight = depthRight * normalRight;
        const normal =
          0.5 *
          (dischargeLeft * normalLeft +
            dischargeRight * normalRight -
            speed * (dischargeRight - dischargeLeft));
        const tangent =
          0.5 *
          (dischargeLeft * tangentLeft +
            dischargeRight * tangentRight -
            speed * (depthRight * tangentRight - depthLeft * tangentLeft));
        flux[offset] = 0.5 * (dischargeLeft + dischargeRight - speed * (depthRight - depthLeft));
        flux[offset + 1] = axis === 0 ? normal : tangent;
        flux[offset + 2] = axis === 0 ? tangent : normal;
        const jumpPressure = 0.25 * GRAVITY * (depthRight - depthLeft) * (depthRight + depthLeft);
        // Hydrostatic correction relative to the cell pressure at either end of the face.
        flux[offset + 3] =
          this.pressureDeparture(
            this.bed[cell],
            state[cell * WAVE_STATE_STRIDE],
            leftEta,
            ownLeft
          ) + jumpPressure;
        flux[offset + 4] =
          this.pressureDeparture(
            this.bed[right],
            state[right * WAVE_STATE_STRIDE],
            rightEta,
            ownRight
          ) - jumpPressure;
        // One distinguishes an internal face, including a fully dry face, from a wall.
        flux[offset + 5] = 1 + speed;
      }
    }
  }

  private measureDrain(state: State): void {
    const stepRatio = this.activeTimeStep * this.inverseCellSize;
    for (let cell = 0; cell < this.count; cell++) {
      const outgoing =
        Math.max(0, this.faceFlux[0][FLUX_WORDS * cell]) +
        Math.max(0, this.faceFlux[1][FLUX_WORDS * cell]) -
        Math.min(0, this.faceFlux[0][FLUX_WORDS * this.faceOwner(cell, 0)]) -
        Math.min(0, this.faceFlux[1][FLUX_WORDS * this.faceOwner(cell, 1)]);
      const depth = state[cell * WAVE_STATE_STRIDE] - this.bed[cell];
      this.drain[cell] =
        outgoing > 0 && depth >= 0 ? Math.min(1, depth / (stepRatio * outgoing)) : 1;
    }
  }

  private faceOwner(cell: number, axis: Axis): number {
    const owner = this.neighbour(cell, axis, false);
    // A missing face reads the zero sentinel slots of the flux arrays.
    return owner === cell ? this.count : owner;
  }

  private divergence(cell: number, field: number, addPressure: boolean): number {
    let total = 0;
    for (const axis of [0, 1] as const) {
      const flux = this.faceFlux[axis];
      const incomingCell = this.faceOwner(cell, axis);
      const outgoingCell = this.neighbour(cell, axis, true);
      const ahead = FLUX_WORDS * cell;
      const behind = FLUX_WORDS * incomingCell;
      const outgoingFactor = this.drain[flux[ahead] >= 0 ? cell : outgoingCell];
      const incomingFactor = this.drain[flux[behind] >= 0 ? incomingCell : cell];
      total += outgoingFactor * flux[ahead + field] - incomingFactor * flux[behind + field];
      if (addPressure && field === axis + 1) {
        total += flux[ahead + 3] - flux[behind + 4];
      }
    }
    return total * this.inverseCellSize;
  }

  private getBreakerAge(cell: number): number {
    const offset = cell * WAVE_STATE_STRIDE;
    const age = this.base[offset + 3];
    const depth = this.stage[offset] - this.bed[cell];
    const columnFlow = this.stage[offset + 1];
    const rowFlow = this.stage[offset + 2];
    const transport = WAVE_BREAKING_MINIMUM_TRANSPORT_FROUDE * depth;
    if (
      depth <= MINIMUM_WET_DEPTH ||
      columnFlow ** 2 + rowFlow ** 2 <= GRAVITY * depth * transport ** 2
    )
      return age;

    const upstreamColumn = this.neighbour(cell, 0, columnFlow < 0);
    const upstreamRow = this.neighbour(cell, 1, rowFlow < 0);
    const columnWeight = Math.abs(columnFlow);
    const rowWeight = Math.abs(rowFlow);
    // A transverse flow approaching zero contributes vanishing donor weight.
    return Math.max(
      age,
      (columnWeight * this.base[upstreamColumn * WAVE_STATE_STRIDE + 3] +
        rowWeight * this.base[upstreamRow * WAVE_STATE_STRIDE + 3]) /
        (columnWeight + rowWeight)
    );
  }

  private breakerThreshold(depth: number, age: number): number {
    const lifetime = WAVE_BREAKING_RELAXATION * Math.sqrt(depth / GRAVITY);
    const maturity = Math.min(1, age / Math.max(lifetime, MINIMUM_WET_DEPTH));
    return (
      this.settings[5] *
      Math.sqrt(GRAVITY * Math.max(depth, MINIMUM_WET_DEPTH)) *
      (1 - (1 - this.configuration.breakingCessationRatio) * maturity)
    );
  }

  private measureSource(state: State): void {
    const inverseSquared = this.inverseCellSize ** 2;
    const diffusionLimit =
      this.configuration.breakingDiffusionLimit / (this.activeTimeStep * inverseSquared);
    for (let cell = 0; cell < this.count; cell++) {
      if (!Number.isFinite(this.bed[cell])) {
        this.massRate[cell] = this.etaLaplacian[cell] = this.breakingViscosity[cell] = 0;
        continue;
      }
      const surface = state[cell * WAVE_STATE_STRIDE];
      const sum = this.hasDispersiveWater(state, cell)
        ? this.dispersiveEta(state, cell, this.neighbour(cell, 0, true)) -
          surface +
          (this.dispersiveEta(state, cell, this.neighbour(cell, 0, false)) - surface) +
          (this.dispersiveEta(state, cell, this.neighbour(cell, 1, true)) - surface) +
          (this.dispersiveEta(state, cell, this.neighbour(cell, 1, false)) - surface)
        : 0;
      this.etaLaplacian[cell] = sum * inverseSquared;
      const rate = -this.divergence(cell, 0, false);
      this.massRate[cell] = rate;
      const depth = surface - this.bed[cell];
      const threshold = this.breakerThreshold(depth, this.getBreakerAge(cell));
      this.breakingViscosity[cell] =
        depth > this.velocityDepth && rate > threshold
          ? Math.min(
              diffusionLimit,
              this.configuration.breakingViscosity *
                depth *
                rate *
                Math.min(1, rate / threshold - 1)
            )
          : 0;
    }
    const scale =
      this.configuration.spongeWidth > 0
        ? (12 * Math.sqrt(GRAVITY * this.settings[2]) * this.inverseCellSize) /
          this.configuration.spongeWidth
        : 0;
    const ramp = this.settings[4] > 0 ? Math.min(1, this.stageTime / this.settings[4]) : 1;
    for (let cell = 0; cell < this.count; cell++) {
      const offset = cell * WAVE_STATE_STRIDE;
      const bed = this.bed[cell];
      if (!Number.isFinite(bed)) {
        this.source[2 * cell] = this.source[2 * cell + 1] = 0;
        continue;
      }
      const total = this.sponge[3 * cell] * scale;
      // The lateral strip runs to the shore: it forces only where the water is near the maker depth.
      const gate = Math.min(1, Math.max(0, (Math.max(0, -bed) / this.settings[2] - 0.6) / 0.3));
      const drive = (this.sponge[3 * cell + 1] + this.sponge[3 * cell + 2] * gate) * scale * ramp;
      const {width, sampleOffset} = this.configuration;
      const column = ((cell % width) + sampleOffset) / this.inverseCellSize;
      const row = (Math.floor(cell / width) + sampleOffset) / this.inverseCellSize;
      let incident = 0;
      let columnVelocity = 0;
      let rowVelocity = 0;
      if (drive > 0) {
        for (const component of this.components) {
          const wave =
            component.amplitude *
            Math.cos(
              component.frequency * this.stageTime -
                component.waveColumn * column -
                component.waveRow * row +
                component.phase
            );
          incident += wave;
          columnVelocity += wave * component.velocityColumn;
          rowVelocity += wave * component.velocityRow;
        }
      }
      const elevation = state[offset];
      const depth = elevation - bed;
      const stillDepth = depth > this.velocityDepth ? this.dispersion[cell] : 0;
      // Relax depth to a nonnegative target. The cap keeps the explicit RK sponge stable
      // at the narrowest permitted strips without changing the physical timestep.
      const damp = Math.min(total, 0.8 / this.activeTimeStep);
      const force = total > 0 ? (drive * damp) / total : 0;
      const restDepth = Math.max(0, -bed);
      const targetDepth = Math.max(0, incident - bed);
      this.massRate[cell] += damp * (restDepth - depth) + force * (targetDepth - restDepth);
      const crossEta =
        stillDepth > MINIMUM_WET_DEPTH &&
        (this.depthSlope[2 * cell] !== 0 || this.depthSlope[2 * cell + 1] !== 0)
          ? (this.etaCorner(state, cell, true, true) -
              this.etaCorner(state, cell, false, true) -
              (this.etaCorner(state, cell, true, false) -
                this.etaCorner(state, cell, false, false))) *
            0.25 *
            inverseSquared
          : 0;
      for (const axis of [0, 1] as const) {
        const opposite = (1 - axis) as Axis;
        const left = this.neighbour(cell, axis, false);
        const right = this.neighbour(cell, axis, true);
        const second =
          (this.dispersiveEta(state, cell, left) -
            elevation +
            (this.dispersiveEta(state, cell, right) - elevation)) *
          inverseSquared;
        const slope = this.depthSlope[2 * cell + axis];
        const crossSlope = this.depthSlope[2 * cell + opposite];
        const lapDerivative =
          0.5 * (this.etaLaplacian[right] - this.etaLaplacian[left]) * this.inverseCellSize;
        const dispersion =
          MADSEN_SORENSEN_DISPERSION *
          GRAVITY *
          stillDepth ** 2 *
          (stillDepth * lapDerivative +
            slope * (second + this.etaLaplacian[cell]) +
            crossSlope * crossEta);
        const field = axis + 1;
        const discharge = state[offset + field];
        let diffusion = 0;
        if (depth > this.velocityDepth) {
          for (const neighbour of this.stencils) {
            const other = neighbour[cell];
            if (
              other === WALL ||
              !(state[other * WAVE_STATE_STRIDE] - this.bed[other] > this.velocityDepth)
            )
              continue;
            const otherDischarge = state[other * WAVE_STATE_STRIDE + field];
            diffusion +=
              0.5 *
              (this.breakingViscosity[cell] + this.breakingViscosity[other]) *
              (otherDischarge - discharge);
          }
        }
        const target = targetDepth * (axis === 0 ? columnVelocity : rowVelocity);
        this.source[2 * cell + axis] =
          -this.divergence(cell, field, true) +
          dispersion +
          diffusion * inverseSquared +
          force * target -
          damp * discharge;
      }
    }
  }

  private hasDispersiveWater(state: State, cell: number): boolean {
    return (
      this.dispersion[cell] > MINIMUM_WET_DEPTH &&
      state[cell * WAVE_STATE_STRIDE] - this.bed[cell] > this.velocityDepth
    );
  }

  private dispersiveEta(state: State, centre: number, other: number): number {
    return this.hasDispersiveWater(state, other)
      ? state[other * WAVE_STATE_STRIDE]
      : state[centre * WAVE_STATE_STRIDE];
  }

  private etaCorner(state: State, cell: number, east: boolean, south: boolean): number {
    const side = this.stencils[Number(east)][cell];
    const across = this.stencils[2 + Number(south)][cell];
    // Reflect surface values even at exterior walls. Inside the domain both
    // cardinal paths must have water before the diagonal contributes.
    if (
      (side !== WALL && !this.hasDispersiveWater(state, side)) ||
      (across !== WALL && !this.hasDispersiveWater(state, across))
    ) {
      return state[cell * WAVE_STATE_STRIDE];
    }
    const reflectedSide = side === WALL ? cell : side;
    const diagonal = this.stencils[2 + Number(south)][reflectedSide];
    return this.dispersiveEta(state, cell, diagonal === WALL ? reflectedSide : diagonal);
  }

  private isSymmetricChannel(): boolean {
    const {width, height, solid} = this.configuration;
    if (height !== 2 || !solid[2] || !solid[3]) return false;
    for (let column = 0; column < width; column++) {
      const firstSource = 2 * column;
      const secondSource = 2 * (column + width);
      if (
        this.bed[column] !== this.bed[column + width] ||
        this.source[firstSource] !== this.source[secondSource] ||
        this.source[firstSource + 1] !== 0 ||
        this.source[secondSource + 1] !== 0
      )
        return false;
      const first = column * WAVE_STATE_STRIDE;
      const second = (column + width) * WAVE_STATE_STRIDE;
      if (
        this.stage[first] !== this.stage[second] ||
        this.stage[first + 1] !== this.stage[second + 1] ||
        this.stage[first + 2] !== 0 ||
        this.stage[second + 2] !== 0
      )
        return false;
    }
    return true;
  }

  private solveMomentum(inertia: number, hasSlope: boolean, sweeps: number): Float64Array {
    const {width, height} = this.configuration;
    const inverseSquared = this.inverseCellSize ** 2;
    this.derivative[0].fill(0);
    for (let sweep = 0; sweep < sweeps; sweep++) {
      const previous = this.derivative[sweep % 2];
      const next = this.derivative[(sweep + 1) % 2];
      for (const axis of [0, 1] as const) {
        const cross = (1 - axis) as Axis;
        const lineCount = axis === 0 ? height : width;
        const lineLength = axis === 0 ? width : height;
        const stride = axis === 0 ? 1 : width;
        for (let line = 0; line < lineCount; line++) {
          let cell = axis === 0 ? line * width : line;
          let previousUpper = 0;
          let previousValue = 0;
          for (let position = 0; position < lineLength; position++, cell += stride) {
            let lower = 0;
            let upper = 0;
            let diagonal = 1;
            let source = this.source[2 * cell + axis];
            const depth = this.dispersion[cell];
            if (depth > MINIMUM_WET_DEPTH) {
              const slope = hasSlope ? this.depthSlope[2 * cell + axis] : 0;
              const crossSlope = hasSlope ? this.depthSlope[2 * cell + cross] : 0;
              const centerCoefficient = inertia * depth ** 2 * inverseSquared;
              const skew = (depth * slope * this.inverseCellSize) / 6;
              lower = -centerCoefficient + skew;
              upper = -centerCoefficient - skew;
              diagonal = 1 - lower - upper;
              // Odd reflection of normal momentum at the outer or masked interface.
              if (this.neighbour(cell, axis, false) === cell) {
                diagonal -= lower;
                lower = 0;
              }
              if (this.neighbour(cell, axis, true) === cell) {
                diagonal -= upper;
                upper = 0;
              }
              if (sweep !== 0) {
                const back = this.inertiaNeighbour(cell, axis, false);
                const ahead = this.inertiaNeighbour(cell, axis, true);
                const crossBack = this.inertiaNeighbour(cell, cross, false);
                const crossAhead = this.inertiaNeighbour(cell, cross, true);
                const mixed =
                  this.crossDerivative(
                    previous,
                    ahead,
                    cross,
                    crossBack === cell,
                    crossAhead === cell
                  ) -
                  this.crossDerivative(
                    previous,
                    back,
                    cross,
                    crossBack === cell,
                    crossAhead === cell
                  );
                const alongSlope = previous[2 * ahead + cross] - previous[2 * back + cross];
                const acrossSlope =
                  previous[2 * crossAhead + cross] - previous[2 * crossBack + cross];
                source +=
                  0.25 * centerCoefficient * mixed +
                  ((depth * this.inverseCellSize) / 12) *
                    (crossSlope * alongSlope + slope * acrossSlope);
              }
            }
            const pivot = diagonal - lower * previousUpper;
            previousUpper = upper / pivot;
            previousValue = (source - lower * previousValue) / pivot;
            this.iterate[cell] = previousValue;
            this.diagonal[cell] = previousUpper;
          }
          let succeeding = 0;
          for (let position = lineLength - 1; position >= 0; position--) {
            cell -= stride;
            succeeding = this.iterate[cell] - this.diagonal[cell] * succeeding;
            next[2 * cell + axis] = succeeding;
          }
        }
      }
    }
    return this.derivative[sweeps % 2];
  }

  private inertiaNeighbour(cell: number, axis: Axis, ahead: boolean): number {
    const other = this.stencils[2 * axis + Number(ahead)][cell];
    return other !== WALL && this.dispersion[other] > MINIMUM_WET_DEPTH ? other : cell;
  }

  private crossDerivative(
    values: Float64Array,
    cell: number,
    normal: Axis,
    reflectBack: boolean,
    reflectAhead: boolean
  ): number {
    // When a cardinal path from the centre is blocked, reflect normal
    // acceleration on this side of the corner even if the diagonal is wet.
    const ahead = reflectAhead ? cell : this.inertiaNeighbour(cell, normal, true);
    const back = reflectBack ? cell : this.inertiaNeighbour(cell, normal, false);
    const next = values[2 * ahead + normal] * (ahead === cell ? -1 : 1);
    const previous = values[2 * back + normal] * (back === cell ? -1 : 1);
    return next - previous;
  }
}
