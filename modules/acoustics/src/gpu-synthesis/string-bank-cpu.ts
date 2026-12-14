// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {RELEASED_PLUCK_DURATION} from './excitation-records';
import {
  EXCITATION_KIND_CODE,
  EXCITATION_RECORD,
  EXCITATION_RECORD_FLOATS,
  type SynthesisBankTwin
} from './gpu-synthesis-types';
import {
  createStiffStringBankParameters,
  getStiffStringDisplacementLength,
  STRING_HAMMER_STATE_FLOATS,
  type StiffStringBankOptions
} from './string-bank-parameters';

type SynthesisState = Float32Array | Float64Array;
type SynthesisArithmetic = ReturnType<typeof getSynthesisArithmetic>;

/** Selects float32 rounding or double precision for the same finite-difference scheme. @internal */
export function getSynthesisArithmetic(ArrayType: new (length: number) => SynthesisState) {
  const round = ArrayType === Float64Array ? Number : Math.fround;
  return {
    round,
    multiplyAdd: (left: number, right: number, addend: number) => round(left * right + addend),
    secondDifference: (left: number, center: number, right: number) =>
      round(round(right - center) - round(center - left))
  };
}

// Same range reduction and coefficients as the shader, independent of device sin/cos intrinsics.
function sinHalfWave(fraction: number, {round, multiplyAdd}: SynthesisArithmetic): number {
  const angle = round(round(Math.PI) * Math.min(fraction, round(1 - fraction)));
  const squared = round(angle * angle);
  let polynomial = round(-1 / 39916800);
  polynomial = multiplyAdd(polynomial, squared, round(1 / 362880));
  polynomial = multiplyAdd(polynomial, squared, round(-1 / 5040));
  polynomial = multiplyAdd(polynomial, squared, round(1 / 120));
  polynomial = multiplyAdd(polynomial, squared, round(-1 / 6));
  return round(angle * multiplyAdd(polynomial, squared, 1));
}

/** Evaluates a prescribed peak force (N) at this frame, including negative start offsets. @internal */
export function getSynthesisPulseForce(
  records: Float32Array,
  record: number,
  frameIndex: number,
  timeStep: number,
  allowPluck: boolean,
  arithmetic: SynthesisArithmetic
): number {
  const {round} = arithmetic;
  const elapsedFrames = frameIndex - records[record + EXCITATION_RECORD.FRAME_OFFSET];
  const duration = records[record + EXCITATION_RECORD.DURATION];
  const kind = records[record + EXCITATION_RECORD.KIND];
  if (elapsedFrames < 0 || !(duration > 0)) return 0;
  if (allowPluck && kind === EXCITATION_KIND_CODE.pluck) {
    const rampFrames = -records[record + EXCITATION_RECORD.POSITION_Y];
    if (rampFrames > 0) {
      if (elapsedFrames >= rampFrames) return 0;
      const fraction = rampFrames === 1 ? 1 : round(elapsedFrames / (rampFrames - 1));
      return round(records[record + EXCITATION_RECORD.AMPLITUDE] * fraction);
    }
  }
  // Make the discrete release decision on the shader's float32 clock before dividing.
  // In particular, the float64 reference must release a pluck on the same frame.
  const elapsed = Math.fround(elapsedFrames);
  if (Math.fround(elapsed * Math.fround(timeStep)) >= duration) return 0;
  const fraction = Math.min(1, round(round(elapsed * timeStep) / duration));
  const amplitude = records[record + EXCITATION_RECORD.AMPLITUDE];
  if (allowPluck && kind === EXCITATION_KIND_CODE.pluck) return round(amplitude * fraction);
  if (
    kind === EXCITATION_KIND_CODE.strike ||
    (allowPluck && kind === EXCITATION_KIND_CODE.hammer)
  ) {
    return round(amplitude * sinHalfWave(fraction, arithmetic));
  }
  return 0;
}

function getWeight(
  horizontal: number,
  vertical: number,
  width: number,
  arithmetic: SynthesisArithmetic
): number {
  const {round, multiplyAdd} = arithmetic;
  const distance =
    vertical === 0
      ? Math.abs(horizontal)
      : round(Math.sqrt(multiplyAdd(horizontal, horizontal, round(vertical * vertical))));
  if (distance >= width) return 0;
  const cosine = sinHalfWave(round(0.5 * round(1 - round(distance / width))), arithmetic);
  return round(cosine * cosine);
}

/** Adds a normalized raised-cosine nodal force (N), using caller-supplied scratch. @internal */
export function addSynthesisPulse(
  force: SynthesisState,
  profile: SynthesisState,
  records: Float32Array,
  record: number,
  newtons: number,
  intervals: number,
  arithmetic: SynthesisArithmetic,
  active?: Uint8Array
): void {
  const {round, multiplyAdd} = arithmetic;
  const horizontal = round(
    Math.min(1, Math.max(0, records[record + EXCITATION_RECORD.POSITION_X])) * intervals
  );
  const vertical = active
    ? round(Math.min(1, Math.max(0, records[record + EXCITATION_RECORD.POSITION_Y])) * intervals)
    : 0;
  const width =
    records[record + EXCITATION_RECORD.WIDTH] > 0
      ? round(records[record + EXCITATION_RECORD.WIDTH] * intervals)
      : 2;
  const lowColumn = Math.max(1, Math.ceil(round(horizontal - width)));
  const highColumn = Math.min(intervals - 1, Math.floor(round(horizontal + width)));
  const lowRow = active ? Math.max(1, Math.ceil(round(vertical - width))) : 0;
  const highRow = active ? Math.min(intervals - 1, Math.floor(round(vertical + width))) : 0;
  let sum = 0;
  for (let row = lowRow; row <= highRow; row++) {
    const rowOffset = active ? (row - 1) * (intervals - 1) - 1 : 0;
    for (let column = lowColumn; column <= highColumn; column++) {
      const point = rowOffset + column;
      const weight =
        active && !active[point]
          ? 0
          : getWeight(round(column - horizontal), round(row - vertical), width, arithmetic);
      profile[point] = weight;
      sum = round(sum + weight);
    }
  }
  if (sum === 0) {
    const column = Math.max(1, Math.min(intervals - 1, Math.floor(round(horizontal + 0.5))));
    const row = Math.max(1, Math.min(intervals - 1, Math.floor(round(vertical + 0.5))));
    const point = active ? (row - 1) * (intervals - 1) + column - 1 : column;
    if (!active || active[point]) force[point] = round(force[point] + newtons);
    return;
  }
  const scale = round(newtons * round(1 / sum));
  for (let row = lowRow; row <= highRow; row++) {
    const rowOffset = active ? (row - 1) * (intervals - 1) - 1 : 0;
    for (let column = lowColumn; column <= highColumn; column++) {
      const point = rowOffset + column;
      force[point] = multiplyAdd(scale, profile[point], force[point]);
    }
  }
}

class StiffStringBankStepper<State extends SynthesisState> {
  /** Number of strings. */
  readonly elementCount: number;
  /** Frames per block. */
  readonly blockFrames: number;
  /** Sample rate in Hz. */
  readonly sampleRate: number;
  /** Per-string current and previous displacement (metres), then any contact slots. */
  readonly displacement: State;
  private readonly parameters: ReturnType<typeof createStiffStringBankParameters>;
  private readonly next: State;
  private readonly force: State;
  private readonly profile: State;
  private readonly timeStep: number;
  private readonly arithmetic: SynthesisArithmetic;

  /** Creates resting strings and allocates state and rendering scratch. */
  constructor(options: StiffStringBankOptions, ArrayType: new (length: number) => State) {
    this.arithmetic = getSynthesisArithmetic(ArrayType);
    const {round} = this.arithmetic;
    this.parameters = createStiffStringBankParameters(options, round);
    const {elementCount, blockFrames, sampleRate, stateStride} = this.parameters;
    this.elementCount = elementCount;
    this.blockFrames = blockFrames;
    this.sampleRate = sampleRate;
    this.timeStep = round(1 / sampleRate);
    this.displacement = new ArrayType(getStiffStringDisplacementLength(this.parameters));
    this.next = new ArrayType(stateStride);
    this.force = new ArrayType(stateStride);
    this.profile = new ArrayType(stateStride);
  }

  /** Zeros all displacement and contact slots. */
  reset(): void {
    this.displacement.fill(0);
  }

  /**
   * Advances a block from packed records and writes element-major bridge force in N.
   * Optional static release shapes are in metres, padded to stateStride per excitation record.
   */
  renderBlock(excitations: Float32Array, output: State, releasedPluckShapes?: Float32Array): void {
    const {stateStride, hammerCapacityPerString, models} = this.parameters;
    const {displacement, next, force, profile, blockFrames, timeStep, arithmetic} = this;
    const {round, multiplyAdd, secondDifference} = arithmetic;
    const elementStride = 2 * stateStride + hammerCapacityPerString * STRING_HAMMER_STATE_FLOATS;
    for (let element = 0; element < this.elementCount; element++) {
      const model = models[element];
      const {
        intervals,
        wave,
        bend,
        loss,
        damping,
        inverseDenominator,
        forceScale,
        tensionScale,
        bendingScale
      } = model;
      const base = element * elementStride;
      const contacts = base + 2 * stateStride;
      displacement[base] = 0;
      displacement[base + intervals] = 0;
      displacement[base + stateStride] = 0;
      displacement[base + stateStride + intervals] = 0;
      for (let frameIndex = 0; frameIndex < blockFrames; frameIndex++) {
        force.fill(0);
        if (releasedPluckShapes) {
          for (let record = 0; record < excitations.length; record += EXCITATION_RECORD_FLOATS) {
            if (
              excitations[record + EXCITATION_RECORD.ELEMENT] !== element ||
              excitations[record + EXCITATION_RECORD.FRAME_OFFSET] !== frameIndex ||
              excitations[record + EXCITATION_RECORD.KIND] !== EXCITATION_KIND_CODE.pluck ||
              excitations[record + EXCITATION_RECORD.DURATION] !== RELEASED_PLUCK_DURATION
            )
              continue;
            const shapeBase = (record / EXCITATION_RECORD_FLOATS) * stateStride;
            for (let point = 1; point < intervals; point++) {
              const shape = releasedPluckShapes[shapeBase + point];
              const current = base + point;
              const previous = current + stateStride;
              displacement[current] = round(displacement[current] + shape);
              displacement[previous] = round(displacement[previous] + shape);
            }
          }
        }
        if (model.hammerStiffness > 0) {
          this.startContacts(excitations, element, frameIndex, base, contacts, intervals);
          this.advanceContacts(base, contacts, model);
        }
        for (let record = 0; record < excitations.length; record += EXCITATION_RECORD_FLOATS) {
          if (excitations[record + EXCITATION_RECORD.ELEMENT] !== element) continue;
          const newtons = getSynthesisPulseForce(
            excitations,
            record,
            frameIndex,
            timeStep,
            true,
            arithmetic
          );
          if (newtons !== 0)
            addSynthesisPulse(force, profile, excitations, record, newtons, intervals, arithmetic);
        }
        for (let point = 1; point < intervals; point++) {
          const currentIndex = base + point;
          const previousIndex = currentIndex + stateStride;
          const center = displacement[currentIndex];
          const previous = displacement[previousIndex];
          const left = displacement[currentIndex - 1];
          const right = displacement[currentIndex + 1];
          const laplacian = secondDifference(left, center, right);
          // Simply supported ends have zero curvature. Apply the second difference twice.
          const leftLaplacian =
            point > 1 ? secondDifference(displacement[currentIndex - 2], left, center) : 0;
          const rightLaplacian =
            point + 1 < intervals
              ? secondDifference(center, right, displacement[currentIndex + 2])
              : 0;
          const bilaplacian = secondDifference(leftLaplacian, laplacian, rightLaplacian);
          const displacementStep = round(center - previous);
          const velocityLaplacian = secondDifference(
            round(left - displacement[previousIndex - 1]),
            displacementStep,
            round(right - displacement[previousIndex + 1])
          );
          let drive = multiplyAdd(-bend, bilaplacian, round(wave * laplacian));
          drive = multiplyAdd(loss, velocityLaplacian, drive);
          drive = multiplyAdd(-damping, displacementStep, drive);
          drive = multiplyAdd(forceScale, force[point], drive);
          next[point] = round(center + multiplyAdd(inverseDenominator, drive, displacementStep));
        }
        const bridgeCurvature = secondDifference(0, next[1], next[2]);
        output[element * blockFrames + frameIndex] = multiplyAdd(
          -bendingScale,
          bridgeCurvature,
          round(tensionScale * next[1])
        );
        for (let point = 1; point < intervals; point++) {
          displacement[base + stateStride + point] = displacement[base + point];
          displacement[base + point] = next[point];
        }
      }
    }
  }

  private startContacts(
    excitations: Float32Array,
    element: number,
    frameIndex: number,
    base: number,
    contacts: number,
    intervals: number
  ): void {
    const {displacement, parameters} = this;
    const {round} = this.arithmetic;
    const end = contacts + parameters.hammerCapacityPerString * STRING_HAMMER_STATE_FLOATS;
    let slot = contacts;
    for (let record = 0; record < excitations.length; record += EXCITATION_RECORD_FLOATS) {
      if (
        excitations[record + EXCITATION_RECORD.ELEMENT] !== element ||
        excitations[record + EXCITATION_RECORD.KIND] !== EXCITATION_KIND_CODE.hammer ||
        excitations[record + EXCITATION_RECORD.DURATION] !== 0 ||
        excitations[record + EXCITATION_RECORD.FRAME_OFFSET] !== frameIndex ||
        !(excitations[record + EXCITATION_RECORD.AMPLITUDE] > 0)
      )
        continue;
      while (slot < end && displacement[slot] !== 0) slot += STRING_HAMMER_STATE_FLOATS;
      if (slot === end) break;
      const position = Math.min(
        intervals - 1,
        Math.max(1, round(excitations[record + EXCITATION_RECORD.POSITION_X] * intervals))
      );
      displacement[slot] = position;
      displacement[slot + 1] = this.readContactDisplacement(base, position);
      displacement[slot + 2] = excitations[record + EXCITATION_RECORD.AMPLITUDE];
      displacement[slot + 3] = 0;
    }
  }

  private advanceContacts(
    base: number,
    contacts: number,
    model: ReturnType<typeof createStiffStringBankParameters>['models'][number]
  ): void {
    const {displacement, force, timeStep, parameters} = this;
    const {round, multiplyAdd} = this.arithmetic;
    const end = contacts + parameters.hammerCapacityPerString * STRING_HAMMER_STATE_FLOATS;
    for (let slot = contacts; slot < end; slot += STRING_HAMMER_STATE_FLOATS) {
      const position = displacement[slot];
      if (position === 0) continue;
      const compression = round(
        displacement[slot + 1] - this.readContactDisplacement(base, position)
      );
      const velocity = displacement[slot + 2];
      if (compression <= 0 && (displacement[slot + 3] > 0 || velocity <= 0)) {
        displacement[slot] = 0;
        displacement[slot + 3] = 0;
        continue;
      }
      const newtons = round(
        model.hammerStiffness * round(Math.max(compression, 0) ** model.hammerExponent)
      );
      const nextVelocity = multiplyAdd(-model.hammerVelocityScale, newtons, velocity);
      displacement[slot + 1] = multiplyAdd(timeStep, nextVelocity, displacement[slot + 1]);
      displacement[slot + 2] = nextVelocity;
      displacement[slot + 3] = newtons;
      const left = Math.floor(position);
      const rightWeight = round(position - left);
      force[left] = multiplyAdd(newtons, round(1 - rightWeight), force[left]);
      force[left + 1] = multiplyAdd(newtons, rightWeight, force[left + 1]);
    }
  }

  private readContactDisplacement(base: number, position: number): number {
    const {round, multiplyAdd} = this.arithmetic;
    const left = Math.floor(position);
    const rightWeight = round(position - left);
    const point = base + left;
    return multiplyAdd(
      rightWeight,
      round(this.displacement[point + 1] - this.displacement[point]),
      this.displacement[point]
    );
  }
}

/**
 * Float32 twin of the pinned stiff-string bank. Output is the string's force on the left
 * bridge (N), positive in the displacement direction. Prescribed forces use half-sine
 * strikes or linear pluck ramps followed by instantaneous release. Static release shapes
 * are superposed on both time levels before the first free step.
 */
export class StiffStringBankTwin
  extends StiffStringBankStepper<Float32Array>
  implements SynthesisBankTwin
{
  /** Creates resting strings and allocates float32 state and rendering scratch. */
  constructor(options: StiffStringBankOptions) {
    super(options, Float32Array);
  }
}

/** Creates the same pinned-string scheme with float64 coefficients, state and output. @internal */
export function createStiffStringBankReference(options: StiffStringBankOptions) {
  return new StiffStringBankStepper(options, Float64Array);
}
