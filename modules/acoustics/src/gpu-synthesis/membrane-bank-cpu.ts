// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  EXCITATION_RECORD,
  EXCITATION_RECORD_FLOATS,
  type SynthesisBankTwin
} from './gpu-synthesis-types';
import {
  createMembraneBankParameters,
  getMembraneDisplacementLength,
  getMembranePressureLaneCount,
  isMembranePointActive,
  MEMBRANE_PRESSURE_GROUPS,
  MEMBRANE_REDUCTION_LANES,
  type MembraneBankOptions
} from './membrane-bank-parameters';
import {addSynthesisPulse, getSynthesisArithmetic, getSynthesisPulseForce} from './string-bank-cpu';

export {MEMBRANE_REDUCTION_LANES} from './membrane-bank-parameters';

type MembraneState = Float32Array | Float64Array;

class MembraneBankStepper<State extends MembraneState> {
  /** Number of membranes. */
  readonly elementCount: number;
  /** Frames per block. */
  readonly blockFrames: number;
  /** Sample rate in Hz. */
  readonly sampleRate: number;
  /** Per-element current then previous displacement in metres, each a row-major N² plane. */
  readonly displacement: State;
  private readonly levels: State;
  private readonly force: State;
  private readonly profile: State;
  private readonly masks: Uint8Array[];
  private readonly fixedFaces: Uint8Array[];
  private readonly neighbors: Int32Array;
  private readonly partials: State;
  private readonly parameters: ReturnType<typeof createMembraneBankParameters>;
  private readonly timeStep: number;
  private readonly arithmetic: ReturnType<typeof getSynthesisArithmetic>;

  /** Creates resting membranes and preallocates rendering scratch. */
  constructor(options: MembraneBankOptions, ArrayType: new (length: number) => State) {
    this.arithmetic = getSynthesisArithmetic(ArrayType);
    const {round} = this.arithmetic;
    this.parameters = createMembraneBankParameters(options, round);
    const {elementCount, gridSize, blockFrames, sampleRate, models} = this.parameters;
    this.elementCount = elementCount;
    this.blockFrames = blockFrames;
    this.sampleRate = sampleRate;
    this.timeStep = round(1 / sampleRate);
    const pointCount = gridSize ** 2;
    this.displacement = new ArrayType(getMembraneDisplacementLength(this.parameters));
    this.levels = new ArrayType(3 * (pointCount + 1));
    this.force = new ArrayType(pointCount);
    this.profile = new ArrayType(pointCount);
    this.partials = new ArrayType(getMembranePressureLaneCount(gridSize));
    this.masks = models.map(model =>
      Uint8Array.from({length: pointCount}, (_, point) =>
        Number(isMembranePointActive(gridSize, point, model.circular))
      )
    );
    this.neighbors = new Int32Array(4 * pointCount);
    for (let point = 0; point < pointCount; point++) {
      const column = point % gridSize;
      this.neighbors.set(
        [
          column > 0 ? point - 1 : pointCount,
          column < gridSize - 1 ? point + 1 : pointCount,
          point >= gridSize ? point - gridSize : pointCount,
          point < pointCount - gridSize ? point + gridSize : pointCount
        ],
        point * 4
      );
    }
    this.fixedFaces = this.masks.map(mask =>
      Uint8Array.from({length: pointCount}, (_, point) => {
        const neighbor = point * 4;
        return (
          Number(!mask[this.neighbors[neighbor]]) +
          Number(!mask[this.neighbors[neighbor + 1]]) +
          Number(!mask[this.neighbors[neighbor + 2]]) +
          Number(!mask[this.neighbors[neighbor + 3]])
        );
      })
    );
  }

  /** Zeros the two persistent displacement planes. */
  reset(): void {
    this.displacement.fill(0);
  }

  /** Advances packed strikes and writes element-major pressure (Pa at 1 m). */
  renderBlock(excitations: Float32Array, output: State): void {
    const {gridSize, blockFrames, models} = this.parameters;
    const {
      displacement,
      levels,
      force,
      profile,
      masks,
      fixedFaces,
      neighbors,
      partials,
      timeStep,
      arithmetic
    } = this;
    const {round, multiplyAdd, secondDifference} = arithmetic;
    const pointCount = gridSize ** 2;
    const stride = pointCount + 1;
    for (let element = 0; element < this.elementCount; element++) {
      const {wave, loss, damping, inverseDenominator, forceScale, pressureScale} = models[element];
      const mask = masks[element];
      const faces = fixedFaces[element];
      const pressureGain = round(inverseDenominator * pressureScale);
      const base = element * 2 * pointCount;
      let current = 0;
      let previous = stride;
      let next = 2 * stride;
      for (let point = 0; point < pointCount; point++) {
        levels[current + point] = mask[point] ? displacement[base + point] : 0;
        levels[previous + point] = mask[point] ? displacement[base + pointCount + point] : 0;
      }
      for (let frameIndex = 0; frameIndex < blockFrames; frameIndex++) {
        force.fill(0);
        partials.fill(0);
        for (let record = 0; record < excitations.length; record += EXCITATION_RECORD_FLOATS) {
          if (excitations[record + EXCITATION_RECORD.ELEMENT] !== element) continue;
          const newtons = getSynthesisPulseForce(
            excitations,
            record,
            frameIndex,
            timeStep,
            false,
            arithmetic
          );
          if (newtons !== 0)
            addSynthesisPulse(
              force,
              profile,
              excitations,
              record,
              newtons,
              gridSize + 1,
              arithmetic,
              mask
            );
        }
        for (let point = 0; point < pointCount; point++) {
          if (!mask[point]) {
            levels[next + point] = 0;
            continue;
          }
          const neighbor = point * 4;
          const left = neighbors[neighbor];
          const right = neighbors[neighbor + 1];
          const above = neighbors[neighbor + 2];
          const below = neighbors[neighbor + 3];
          const center = levels[current + point];
          const old = levels[previous + point];
          const displacementStep = round(center - old);
          const horizontal = secondDifference(
            levels[current + left],
            center,
            levels[current + right]
          );
          const vertical = secondDifference(
            levels[current + above],
            center,
            levels[current + below]
          );
          const laplacian = round(horizontal + vertical);
          const load = multiplyAdd(forceScale, force[point], round(-damping * displacementStep));
          let drive = multiplyAdd(wave, laplacian, load);
          // Each active-active edge cancels in the spatial sum. Only fixed faces contribute.
          const faceCount = faces[point];
          let pressureDrive = multiplyAdd(wave, round(-faceCount * center), load);
          if (loss !== 0) {
            const previousHorizontal = secondDifference(
              levels[previous + left],
              old,
              levels[previous + right]
            );
            const previousVertical = secondDifference(
              levels[previous + above],
              old,
              levels[previous + below]
            );
            const previousLaplacian = round(previousHorizontal + previousVertical);
            drive = multiplyAdd(loss, round(laplacian - previousLaplacian), drive);
            pressureDrive = multiplyAdd(loss, round(-faceCount * displacementStep), pressureDrive);
          }
          levels[next + point] = round(
            center + multiplyAdd(inverseDenominator, drive, displacementStep)
          );
          const lane = point % partials.length;
          partials[lane] = round(partials[lane] + pressureDrive);
        }
        // The shader reduces after time stepping. The twin can do this sample by sample
        // because the output never feeds back. Mirror the shader's ordered summations.
        let sum = 0;
        if (partials.length <= MEMBRANE_REDUCTION_LANES) {
          let lane = 0;
          for (; lane + 3 < partials.length; lane += 4) {
            const lower = round(partials[lane] + partials[lane + 1]);
            const upper = round(partials[lane + 2] + partials[lane + 3]);
            sum = round(sum + round(lower + upper));
          }
          for (; lane < partials.length; lane++) sum = round(sum + partials[lane]);
        } else {
          for (let group = 0; group < MEMBRANE_PRESSURE_GROUPS; group++) {
            let subtotal = 0;
            for (let lane = group; lane < partials.length; lane += MEMBRANE_PRESSURE_GROUPS) {
              subtotal = round(subtotal + partials[lane]);
            }
            sum = round(sum + subtotal);
          }
        }
        output[element * blockFrames + frameIndex] = round(sum * pressureGain);
        const recycled = previous;
        previous = current;
        current = next;
        next = recycled;
      }
      for (let point = 0; point < pointCount; point++) {
        displacement[base + point] = levels[current + point];
        displacement[base + pointCount + point] = levels[previous + point];
      }
    }
  }
}

/**
 * Float32 twin of the fixed-edge membrane bank. Displacements are in metres and output is
 * compact baffled-source pressure in Pa at 1 m. See GPUMembraneBank for the acoustic model.
 */
export class MembraneBankTwin
  extends MembraneBankStepper<Float32Array>
  implements SynthesisBankTwin
{
  /** Creates resting membranes and allocates float32 state and rendering scratch. */
  constructor(options: MembraneBankOptions) {
    super(options, Float32Array);
  }
}

/** Creates the same membrane scheme with float64 coefficients, state and output. @internal */
export function createMembraneBankReference(options: MembraneBankOptions) {
  return new MembraneBankStepper(options, Float64Array);
}
