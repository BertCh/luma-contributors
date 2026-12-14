// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  MODAL_SILENCE_FLOOR,
  MODAL_STATE_CHECK_FRAMES
} from '../physical-synthesis/modal-resonator-bank';
import {
  EXCITATION_KIND_CODE as KIND,
  EXCITATION_RECORD as RECORD,
  EXCITATION_RECORD_FLOATS,
  type SynthesisBankTwin
} from './gpu-synthesis-types';
import {
  MODAL_CONTACT_SLOTS,
  MODAL_CONTACT_STATE as CONTACT,
  MODAL_COUPLED_TUBE_PARAMETER as COUPLED,
  MODAL_ELEMENT_PARAMETER as ELEMENT,
  MODAL_MAXIMUM_SUBSTEPS,
  MODAL_MIDPOINT_PARAMETER as MIDPOINT,
  MODAL_MODE_PARAMETER as MODE,
  MODAL_TUBE_STATE as TUBE,
  type ModalBankElement,
  type ModalBankElementLayout,
  type ModalBankLayout,
  type ModalBankOptions,
  packModalBankParameters
} from './modal-bank-parameters';

const round = Math.fround;
const PI = round(Math.PI);

function multiplyAdd(left: number, right: number, addend: number): number {
  return round(left * right + addend);
}

function advanceCoupledRow(
  parameters: Float32Array,
  offset: number,
  value: number,
  displacement: number,
  velocity: number,
  pressure: number,
  flow: number,
  force: number
): number {
  return round(
    value +
      multiplyAdd(
        parameters[offset],
        displacement,
        multiplyAdd(
          parameters[offset + 1],
          velocity,
          multiplyAdd(
            parameters[offset + 2],
            pressure,
            multiplyAdd(parameters[offset + 3], flow, round(parameters[offset + 4] * force))
          )
        )
      )
  );
}

function solveHertzForce(
  stiffness: number,
  compression: number,
  damping: number,
  compliance: number,
  dampingResponse: number
): number {
  if (!(compression > 0 && damping > 0)) return 0;
  let lower = 0;
  let upper = Math.min(
    round(round(round(stiffness * compression) * round(Math.sqrt(compression))) * damping),
    round(compression / compliance)
  );
  if (dampingResponse > 0) upper = Math.min(upper, round(damping / dampingResponse));
  let force = upper;
  for (let iteration = 0; iteration < 32; iteration++) {
    const gap = Math.max(0, multiplyAdd(-compliance, force, compression));
    const factor = Math.max(0, multiplyAdd(-dampingResponse, force, damping));
    const hertzSlope = round(stiffness * round(Math.sqrt(gap)));
    const residual = multiplyAdd(-round(hertzSlope * gap), factor, force);
    if (Math.abs(residual) <= round(1e-7 * force)) break;
    if (residual > 0) upper = force;
    else lower = force;
    const response = multiplyAdd(round(1.5 * compliance), factor, round(gap * dampingResponse));
    const slope = multiplyAdd(hertzSlope, response, 1);
    const candidate = round(force - round(residual / slope));
    const next =
      candidate > lower && candidate < upper ? candidate : round(round(lower + upper) * 0.5);
    if (next === force) break;
    force = next;
  }
  return force;
}

function getPulseForce(peak: number, duration: number, elapsed: number): number {
  if (!(elapsed >= 0 && elapsed < duration)) return 0;
  const next = Math.min(elapsed + 1, duration);
  const meanPhase = round(round(PI * round(round(next + elapsed) / duration)) * 0.5);
  const phaseWidth = round(round(PI * round(round(next - elapsed) / duration)) * 0.5);
  return round(
    round(round(round(2 / PI) * duration) * round(Math.sin(meanPhase))) *
      round(peak * round(Math.sin(phaseWidth)))
  );
}

/**
 * Float32 CPU twin of the GPU modal bank. Sample k is pressure immediately after
 * integrating interval [k, k+1), as in the offline dynamic voice.
 */
export class ModalBankTwin implements SynthesisBankTwin {
  /** Allocation sizes and visual state offsets. */
  readonly layout: ModalBankLayout;
  /** Number of radiating elements. */
  readonly elementCount: number;
  /** Frames rendered per block. */
  readonly blockFrames: number;
  /** Sample rate in hertz. */
  readonly sampleRate: number;
  /** Per element, interleaved (q, q̇) in model units, mallet slots, silence-check phase and any tube history. */
  readonly state: Float32Array<ArrayBuffer>;
  private readonly parameters: Float32Array;
  private readonly parameterWords: Uint32Array;
  private readonly shapes: Float32Array;
  private readonly eventOffsets: Int32Array;
  private readonly pulseForces: Float32Array;
  private readonly halfCoefficients: Float32Array;
  private readonly freeMidpoint: Float32Array;
  private readonly drive: Float32Array;
  private readonly endForces: Float32Array;
  private readonly pressureLanes: Float32Array;
  private readonly velocityLanes: Float32Array;
  private readonly forces = new Float32Array(MODAL_CONTACT_SLOTS);
  private readonly freeCompression = new Float32Array(MODAL_CONTACT_SLOTS);
  private readonly freeVelocity = new Float32Array(MODAL_CONTACT_SLOTS);
  private readonly displacementResponse = new Float32Array(MODAL_CONTACT_SLOTS ** 2);
  private readonly velocityResponse = new Float32Array(MODAL_CONTACT_SLOTS ** 2);

  /** Packs the element models and allocates reusable state and work arrays. */
  constructor(elements: readonly ModalBankElement[], options?: ModalBankOptions) {
    const {layout, parameters, shapes} = packModalBankParameters(elements, options);
    this.layout = layout;
    this.elementCount = layout.elementCount;
    this.blockFrames = layout.blockFrames;
    this.sampleRate = layout.sampleRate;
    this.parameters = parameters;
    this.parameterWords = new Uint32Array(parameters.buffer);
    this.shapes = shapes;
    this.state = new Float32Array(layout.stateLength);
    this.eventOffsets = new Int32Array(layout.excitationCapacity);
    this.pulseForces = new Float32Array(layout.excitationCapacity);
    this.halfCoefficients = new Float32Array(layout.maximumModeCount * MODE.length);
    this.freeMidpoint = new Float32Array(2 * layout.maximumModeCount);
    this.drive = new Float32Array(layout.maximumModeCount);
    this.endForces = new Float32Array(layout.maximumModeCount);
    this.pressureLanes = new Float32Array(layout.workgroupSize);
    this.velocityLanes = new Float32Array(layout.workgroupSize);
  }

  /** Clears modal motion and all mallet slots. */
  reset(): void {
    this.state.fill(0);
  }

  /**
   * Overwrites an element-major pressure block in Pa at 1 m (or model-relative pressure).
   * Optional element-major driving forces are in N. The body does not load the source.
   * A packed position of -1 selects the fallback mesh vertex.
   * Resubmit a continuing prescribed pulse with its block-relative negative onset.
   */
  renderBlock(excitations: Float32Array, output: Float32Array, drivingForces?: Float32Array): void {
    const {parameters, parameterWords, state, shapes, blockFrames, eventOffsets, pulseForces} =
      this;
    for (let elementIndex = 0; elementIndex < this.elementCount; elementIndex++) {
      const element = this.layout.elements[elementIndex];
      const {
        modeCount,
        contactOffset,
        modeOffset,
        stateOffset,
        shapeOffset,
        phaseOffset,
        tubeOffset
      } = element;
      const header = elementIndex * ELEMENT.length;
      const vertexCount = parameterWords[header + ELEMENT.vertexCount];
      const driveVertex = parameterWords[header + ELEMENT.driveVertex];
      const excitationVertex = parameterWords[header + ELEMENT.excitationVertex];
      const acceleration = parameterWords[header + ELEMENT.accelerationRadiation] !== 0;
      const tubeInput = parameters[header + ELEMENT.tubeInput];
      const coupledOffset = parameterWords[header + ELEMENT.coupledOffset];
      const tubeRadiationDifference = parameters[header + ELEMENT.tubeRadiationDifference];
      const tubeRadiationCoordinate = parameters[header + ELEMENT.tubeRadiationCoordinate];
      const gain = parameters[header + ELEMENT.gain];
      const canDrive = drivingForces !== undefined && driveVertex < vertexCount;
      const outputOffset = elementIndex * blockFrames;
      let eventCount = 0;
      const excitationLength = Math.min(excitations.length, this.layout.excitationLength);
      for (
        let offset = 0;
        offset + EXCITATION_RECORD_FLOATS <= excitationLength;
        offset += EXCITATION_RECORD_FLOATS
      ) {
        const kind = excitations[offset + RECORD.KIND];
        const vertex = excitations[offset + RECORD.POSITION_X];
        const duration = excitations[offset + RECORD.DURATION];
        const onset = excitations[offset + RECORD.FRAME_OFFSET];
        if (
          excitations[offset + RECORD.ELEMENT] === elementIndex &&
          (kind === KIND.strike || kind === KIND.hammer) &&
          (vertex === -1 || (vertex >= 0 && vertex < vertexCount && Number.isInteger(vertex))) &&
          excitations[offset + RECORD.AMPLITUDE] > 0 &&
          Number.isFinite(excitations[offset + RECORD.AMPLITUDE]) &&
          onset < blockFrames &&
          ((duration === 0 && onset >= 0) ||
            (duration > 0 && onset + round(duration * this.sampleRate) > 0))
        ) {
          eventOffsets[eventCount++] = offset;
        }
      }

      let substeps = this.getSubsteps(contactOffset);
      let phase = state[phaseOffset];
      for (let frameIndex = 0; frameIndex < blockFrames; frameIndex++) {
        let forced = canDrive;
        for (let eventIndex = 0; eventIndex < eventCount; eventIndex++) {
          const offset = eventOffsets[eventIndex];
          const age = frameIndex - excitations[offset + RECORD.FRAME_OFFSET];
          const duration = excitations[offset + RECORD.DURATION];
          const amplitude = excitations[offset + RECORD.AMPLITUDE];
          if (duration === 0 && age === 0) {
            // The offline renderer ends its current render span before applying a new strike.
            this.flushQuietState(element);
            const vertex = excitations[offset + RECORD.POSITION_X];
            this.startContact(
              element,
              header,
              vertex === -1 ? excitationVertex : vertex,
              amplitude
            );
            substeps = this.getSubsteps(contactOffset);
          }
          const pulse = getPulseForce(amplitude, round(duration * this.sampleRate), age);
          pulseForces[eventIndex] = pulse;
          forced ||= pulse !== 0;
        }
        if (forced) {
          for (let modeIndex = 0; modeIndex < modeCount; modeIndex++) {
            let force = canDrive
              ? round(
                  drivingForces[outputOffset + frameIndex] *
                    shapes[shapeOffset + driveVertex * modeCount + modeIndex]
                )
              : 0;
            for (let eventIndex = 0; eventIndex < eventCount; eventIndex++) {
              const pulse = pulseForces[eventIndex];
              if (pulse !== 0) {
                const position = excitations[eventOffsets[eventIndex] + RECORD.POSITION_X];
                const vertex = position === -1 ? excitationVertex : position;
                force = multiplyAdd(
                  shapes[shapeOffset + vertex * modeCount + modeIndex],
                  pulse,
                  force
                );
              }
            }
            this.drive[modeIndex] = force;
          }
        }

        const contact = substeps > 0;
        if (contact) {
          this.advanceContact(element, header, substeps, forced, acceleration);
          substeps = this.getSubsteps(contactOffset);
        } else {
          this.advanceModes(
            element,
            parameters,
            modeOffset,
            forced,
            false,
            coupledOffset ? coupledOffset + COUPLED.sample : 0
          );
        }

        this.pressureLanes.fill(0);
        for (let modeIndex = 0; modeIndex < modeCount; modeIndex++) {
          const lane = modeIndex % this.layout.workgroupSize;
          const mode = modeOffset + modeIndex * MODE.length;
          const coordinate = stateOffset + 2 * modeIndex;
          const velocity = state[coordinate + 1];
          let radiationSpeed = velocity;
          if (acceleration) {
            const force = contact ? this.endForces[modeIndex] : forced ? this.drive[modeIndex] : 0;
            radiationSpeed = multiplyAdd(
              -parameters[mode + MODE.angularFrequency],
              state[coordinate],
              multiplyAdd(
                -parameters[mode + MODE.accelerationDamping],
                velocity,
                round(force * parameters[mode + MODE.accelerationInverseMass])
              )
            );
            if (modeIndex === 0 && coupledOffset && tubeOffset !== undefined) {
              radiationSpeed = multiplyAdd(
                -parameters[coupledOffset + COUPLED.barPressure],
                state[tubeOffset + TUBE.coupledPressure],
                radiationSpeed
              );
            }
          }
          this.pressureLanes[lane] = multiplyAdd(
            parameters[mode + MODE.radiation],
            radiationSpeed,
            this.pressureLanes[lane]
          );
        }
        let pressure = this.reduce(this.pressureLanes);
        if (tubeOffset !== undefined && coupledOffset) {
          const flow = state[tubeOffset + TUBE.coupledFlow];
          const tubeRadiation = acceleration
            ? multiplyAdd(
                parameters[coupledOffset + COUPLED.accelerationPressure],
                state[tubeOffset + TUBE.coupledPressure],
                round(parameters[coupledOffset + COUPLED.accelerationFlow] * flow)
              )
            : round(parameters[coupledOffset + COUPLED.velocityRadiation] * flow);
          pressure = round(pressure + tubeRadiation);
        } else if (tubeOffset !== undefined && tubeInput !== 0) {
          const difference = multiplyAdd(
            tubeInput,
            state[tubeOffset + TUBE.drive],
            multiplyAdd(
              parameters[header + ELEMENT.tubeStiffness],
              state[tubeOffset + TUBE.pressure],
              round(parameters[header + ELEMENT.tubeHistory] * state[tubeOffset + TUBE.difference])
            )
          );
          state[tubeOffset + TUBE.difference] = difference;
          state[tubeOffset + TUBE.pressure] += difference;
          state[tubeOffset + TUBE.drive] =
            parameters[modeOffset + MODE.radiation] * state[stateOffset + 1];
          const tubePressure = state[tubeOffset + TUBE.pressure];
          const tubeRadiation = acceleration
            ? multiplyAdd(
                tubeRadiationDifference,
                difference,
                round(tubeRadiationCoordinate * tubePressure)
              )
            : tubePressure;
          pressure = round(pressure + tubeRadiation);
        }
        const sample = round(gain * pressure);
        output[outputOffset + frameIndex] = Math.abs(sample) >= 1e-30 ? sample : 0;

        phase = (phase + 1) % MODAL_STATE_CHECK_FRAMES;
        if (phase === 0) this.flushQuietState(element);
      }
      state[phaseOffset] = phase;
    }
  }

  private flushQuietState({
    modeCount,
    stateOffset,
    tubeOffset,
    coupledTube
  }: ModalBankElementLayout): void {
    const {state} = this;
    if (
      coupledTube &&
      tubeOffset !== undefined &&
      Math.max(
        Math.abs(state[stateOffset]),
        Math.abs(state[stateOffset + 1]),
        Math.abs(state[tubeOffset + TUBE.coupledPressure]),
        Math.abs(state[tubeOffset + TUBE.coupledFlow])
      ) < MODAL_SILENCE_FLOOR
    ) {
      state.fill(0, stateOffset, stateOffset + 2);
      state.fill(0, tubeOffset, tubeOffset + TUBE.length);
    }
    for (
      let offset = stateOffset + (coupledTube ? 2 : 0);
      offset < stateOffset + 2 * modeCount;
      offset += 2
    ) {
      if (Math.max(Math.abs(state[offset]), Math.abs(state[offset + 1])) < MODAL_SILENCE_FLOOR) {
        state[offset] = 0;
        state[offset + 1] = 0;
      }
    }
    if (tubeOffset !== undefined && !coupledTube) {
      const pressure = state[tubeOffset + TUBE.pressure];
      const previousPressure = round(pressure - state[tubeOffset + TUBE.difference]);
      if (
        Math.max(
          Math.abs(pressure),
          Math.abs(previousPressure),
          Math.abs(state[tubeOffset + TUBE.drive])
        ) < MODAL_SILENCE_FLOOR
      ) {
        state.fill(0, tubeOffset, tubeOffset + TUBE.length);
      }
    }
  }

  private reduce(values: Float32Array): number {
    for (let stride = this.layout.workgroupSize / 2; stride > 0; stride >>= 1) {
      for (let lane = 0; lane < stride; lane++) values[lane] += values[lane + stride];
    }
    return values[0];
  }

  private getSubsteps(contactOffset: number): number {
    let substeps = 0;
    for (let slot = 0; slot < MODAL_CONTACT_SLOTS; slot++) {
      const offset = contactOffset + slot * CONTACT.length;
      if (this.state[offset + CONTACT.active] !== 0)
        substeps = Math.max(substeps, this.state[offset + CONTACT.substeps]);
    }
    return substeps;
  }

  private project(element: ModalBankElementLayout, vertex: number, midpoint: boolean): number {
    const {modeCount, shapeOffset, stateOffset} = element;
    const coordinates = midpoint ? this.freeMidpoint : this.state;
    const offset = midpoint ? 0 : stateOffset;
    this.pressureLanes.fill(0);
    this.velocityLanes.fill(0);
    for (let modeIndex = 0; modeIndex < modeCount; modeIndex++) {
      const lane = modeIndex % this.layout.workgroupSize;
      const shape = this.shapes[shapeOffset + vertex * modeCount + modeIndex];
      this.pressureLanes[lane] = multiplyAdd(
        shape,
        coordinates[offset + 2 * modeIndex],
        this.pressureLanes[lane]
      );
      this.velocityLanes[lane] = multiplyAdd(
        shape,
        coordinates[offset + 2 * modeIndex + 1],
        this.velocityLanes[lane]
      );
    }
    return this.reduce(this.pressureLanes);
  }

  private startContact(
    element: ModalBankElementLayout,
    header: number,
    vertex: number,
    velocity: number
  ): void {
    const {state, parameters} = this;
    const {contactOffset} = element;
    let selected = contactOffset;
    for (let slot = 0; slot < MODAL_CONTACT_SLOTS; slot++) {
      const offset = contactOffset + slot * CONTACT.length;
      if (state[offset + CONTACT.active] === 0) {
        selected = offset;
        break;
      }
      if (state[offset + CONTACT.order] < state[selected + CONTACT.order]) selected = offset;
    }
    const oldOrder = state[selected + CONTACT.active] === 0 ? 0 : state[selected + CONTACT.order];
    let newestOrder = 0;
    for (let slot = 0; slot < MODAL_CONTACT_SLOTS; slot++) {
      const offset = contactOffset + slot * CONTACT.length;
      if (offset !== selected && state[offset + CONTACT.active] !== 0) {
        state[offset + CONTACT.order] -= Number(
          oldOrder > 0 && state[offset + CONTACT.order] > oldOrder
        );
        newestOrder = Math.max(newestOrder, state[offset + CONTACT.order]);
      }
    }
    const velocityFactor = round(Math.pow(velocity, round(0.2)));
    const substeps = Math.max(
      1,
      Math.min(
        MODAL_MAXIMUM_SUBSTEPS,
        Math.ceil(round(round(32 * velocityFactor) / parameters[header + ELEMENT.durationFrames]))
      )
    );
    state[selected + CONTACT.active] = 1;
    state[selected + CONTACT.vertex] = vertex;
    state[selected + CONTACT.penetration] = this.project(element, vertex, false);
    state[selected + CONTACT.velocity] = velocity;
    state[selected + CONTACT.substeps] = substeps;
    state[selected + CONTACT.order] = newestOrder + 1;
    state[selected + CONTACT.peakForce] = 0;
  }

  private advanceContact(
    element: ModalBankElementLayout,
    header: number,
    substeps: number,
    forced: boolean,
    acceleration: boolean
  ): void {
    const {parameters, parameterWords, halfCoefficients, state, layout} = this;
    const {contactOffset, modeCount, modeOffset, shapeOffset} = element;
    const step = round(round(1 / this.sampleRate) / substeps);
    const halfStep = round(step * 0.5);
    const inverseMass = parameters[header + ELEMENT.inverseMass];
    const hysteresis = parameters[header + ELEMENT.hysteresis];
    const stiffness = parameters[header + ELEMENT.stiffness];
    const midpointBase =
      layout.midpointOffset + (substeps - 1) * layout.spectrumCount * MIDPOINT.length;
    const coupledOffset = parameterWords[header + ELEMENT.coupledOffset];
    const coupledStep = coupledOffset
      ? coupledOffset + COUPLED.midpoint + (substeps - 1) * COUPLED.stepLength
      : 0;
    for (let modeIndex = 0; modeIndex < modeCount; modeIndex++) {
      if (modeIndex === 0 && coupledStep) {
        halfCoefficients[MODE.displacementFromForce] = parameters[coupledStep + 4];
        halfCoefficients[MODE.velocityFromForce] = parameters[coupledStep + 9];
        continue;
      }
      const mode = modeOffset + modeIndex * MODE.length;
      const midpoint = midpointBase + parameterWords[mode + MODE.spectrumIndex] * MIDPOINT.length;
      const offset = modeIndex * MODE.length;
      const frequencySquared = parameters[mode + MODE.angularSquared];
      const sine = parameters[midpoint + MIDPOINT.displacementFromVelocity];
      const integral = parameters[midpoint + MIDPOINT.displacementPerAcceleration];
      halfCoefficients[offset + MODE.displacement] = -frequencySquared * integral;
      halfCoefficients[offset + MODE.displacementFromVelocity] = sine;
      halfCoefficients[offset + MODE.velocityFromDisplacement] = -frequencySquared * sine;
      halfCoefficients[offset + MODE.velocity] = parameters[midpoint + MIDPOINT.velocity];
      halfCoefficients[offset + MODE.displacementFromForce] =
        integral * parameters[mode + MODE.inverseMass];
      halfCoefficients[offset + MODE.velocityFromForce] =
        sine * parameters[mode + MODE.inverseMass];
    }

    for (let receiver = 0; receiver < MODAL_CONTACT_SLOTS; receiver++) {
      const receiverOffset = contactOffset + receiver * CONTACT.length;
      if (state[receiverOffset + CONTACT.active] === 0) continue;
      const receiverShape = shapeOffset + state[receiverOffset + CONTACT.vertex] * modeCount;
      for (let source = 0; source <= receiver; source++) {
        const sourceOffset = contactOffset + source * CONTACT.length;
        if (state[sourceOffset + CONTACT.active] === 0) continue;
        const sourceShape = shapeOffset + state[sourceOffset + CONTACT.vertex] * modeCount;
        this.pressureLanes.fill(0);
        this.velocityLanes.fill(0);
        for (let modeIndex = 0; modeIndex < modeCount; modeIndex++) {
          const lane = modeIndex % layout.workgroupSize;
          const product = round(
            this.shapes[receiverShape + modeIndex] * this.shapes[sourceShape + modeIndex]
          );
          this.pressureLanes[lane] = multiplyAdd(
            product,
            halfCoefficients[modeIndex * MODE.length + MODE.displacementFromForce],
            this.pressureLanes[lane]
          );
          this.velocityLanes[lane] = multiplyAdd(
            product,
            halfCoefficients[modeIndex * MODE.length + MODE.velocityFromForce],
            this.velocityLanes[lane]
          );
        }
        const malletVelocityResponse = receiver === source ? round(halfStep * inverseMass) : 0;
        const displacement = round(
          this.reduce(this.pressureLanes) + round(round(halfStep * 0.5) * malletVelocityResponse)
        );
        const velocity = round(this.reduce(this.velocityLanes) + malletVelocityResponse);
        this.displacementResponse[receiver * MODAL_CONTACT_SLOTS + source] = displacement;
        this.displacementResponse[source * MODAL_CONTACT_SLOTS + receiver] = displacement;
        this.velocityResponse[receiver * MODAL_CONTACT_SLOTS + source] = velocity;
        this.velocityResponse[source * MODAL_CONTACT_SLOTS + receiver] = velocity;
      }
    }

    for (let substep = 0; substep < substeps; substep++) {
      this.forces.fill(0);
      this.advanceModes(element, halfCoefficients, 0, forced, true, coupledStep, true);
      let activeCount = 0;
      for (let slot = 0; slot < MODAL_CONTACT_SLOTS; slot++) {
        const offset = contactOffset + slot * CONTACT.length;
        if (state[offset + CONTACT.active] === 0) continue;
        activeCount++;
        const surface = this.project(element, state[offset + CONTACT.vertex], true);
        const velocity = state[offset + CONTACT.velocity];
        this.freeCompression[slot] = round(
          multiplyAdd(halfStep, velocity, state[offset + CONTACT.penetration]) - surface
        );
        this.freeVelocity[slot] = round(velocity - this.reduce(this.velocityLanes));
      }
      this.solveContacts(contactOffset, activeCount, stiffness, hysteresis);
      this.advanceModes(element, halfCoefficients, 0, forced, true, coupledStep);
      this.advanceModes(
        element,
        halfCoefficients,
        0,
        forced,
        true,
        coupledStep,
        false,
        acceleration && substep === substeps - 1
      );
      for (let slot = 0; slot < MODAL_CONTACT_SLOTS; slot++) {
        const offset = contactOffset + slot * CONTACT.length;
        if (state[offset + CONTACT.active] === 0) continue;
        const surface = this.project(element, state[offset + CONTACT.vertex], false);
        const previousVelocity = state[offset + CONTACT.velocity];
        const velocity = multiplyAdd(
          -round(this.forces[slot] * inverseMass),
          step,
          previousVelocity
        );
        const penetration = multiplyAdd(
          round(round(previousVelocity + velocity) * 0.5),
          step,
          state[offset + CONTACT.penetration]
        );
        state[offset + CONTACT.velocity] = velocity;
        state[offset + CONTACT.penetration] = penetration;
        state[offset + CONTACT.peakForce] = Math.max(
          state[offset + CONTACT.peakForce],
          this.forces[slot]
        );
        if (penetration <= surface) {
          state[offset + CONTACT.active] = 0;
          state[offset + CONTACT.penetration] = multiplyAdd(
            velocity,
            round(step * (substeps - substep - 1)),
            penetration
          );
        }
      }
    }
  }

  private solveContacts(
    contactOffset: number,
    activeCount: number,
    stiffness: number,
    hysteresis: number
  ): void {
    const {state, forces, displacementResponse, velocityResponse} = this;
    for (let iteration = 0; iteration < 24 && activeCount > 0; iteration++) {
      let largestForce = 0;
      let largestChange = 0;
      for (let slot = 0; slot < MODAL_CONTACT_SLOTS; slot++) {
        if (state[contactOffset + slot * CONTACT.length + CONTACT.active] === 0) continue;
        const responseOffset = slot * MODAL_CONTACT_SLOTS;
        let compression = this.freeCompression[slot];
        let relativeVelocity = this.freeVelocity[slot];
        for (let source = 0; source < MODAL_CONTACT_SLOTS; source++) {
          if (source === slot || forces[source] === 0) continue;
          compression = multiplyAdd(
            -displacementResponse[responseOffset + source],
            forces[source],
            compression
          );
          relativeVelocity = multiplyAdd(
            -velocityResponse[responseOffset + source],
            forces[source],
            relativeVelocity
          );
        }
        const force = solveHertzForce(
          stiffness,
          compression,
          multiplyAdd(hysteresis, relativeVelocity, 1),
          displacementResponse[responseOffset + slot],
          round(hysteresis * velocityResponse[responseOffset + slot])
        );
        largestForce = Math.max(largestForce, force);
        largestChange = Math.max(largestChange, Math.abs(round(force - forces[slot])));
        forces[slot] = force;
      }
      if (activeCount === 1 || largestChange <= round(1e-10 * largestForce)) break;
    }
  }

  private advanceModes(
    element: ModalBankElementLayout,
    coefficients: Float32Array,
    coefficientOffset: number,
    forced: boolean,
    contact: boolean,
    coupledStep: number,
    midpoint = false,
    captureEndForce = false
  ): void {
    const {state, shapes, forces} = this;
    const {stateOffset, contactOffset, shapeOffset, modeCount, tubeOffset} = element;
    const target = midpoint ? this.freeMidpoint : state;
    const targetOffset = midpoint ? 0 : stateOffset;
    for (let modeIndex = 0; modeIndex < modeCount; modeIndex++) {
      const coefficient = coefficientOffset + modeIndex * MODE.length;
      const displacement = state[stateOffset + modeIndex * 2];
      const velocity = state[stateOffset + modeIndex * 2 + 1];
      let force = forced ? this.drive[modeIndex] : 0;
      if (contact && !midpoint) {
        for (let slot = 0; slot < MODAL_CONTACT_SLOTS; slot++) {
          if (forces[slot] !== 0) {
            const vertex = state[contactOffset + slot * CONTACT.length + CONTACT.vertex];
            force = multiplyAdd(
              shapes[shapeOffset + vertex * modeCount + modeIndex],
              forces[slot],
              force
            );
          }
        }
      }
      if (captureEndForce) this.endForces[modeIndex] = force;
      if (modeIndex === 0 && coupledStep && tubeOffset !== undefined) {
        const {parameters} = this;
        const pressure = state[tubeOffset + TUBE.coupledPressure];
        const flow = state[tubeOffset + TUBE.coupledFlow];
        target[targetOffset] = advanceCoupledRow(
          parameters,
          coupledStep,
          displacement,
          displacement,
          velocity,
          pressure,
          flow,
          force
        );
        target[targetOffset + 1] = advanceCoupledRow(
          parameters,
          coupledStep + 5,
          velocity,
          displacement,
          velocity,
          pressure,
          flow,
          force
        );
        if (!midpoint) {
          state[tubeOffset + TUBE.coupledPressure] = advanceCoupledRow(
            parameters,
            coupledStep + 10,
            pressure,
            displacement,
            velocity,
            pressure,
            flow,
            force
          );
          state[tubeOffset + TUBE.coupledFlow] = advanceCoupledRow(
            parameters,
            coupledStep + 15,
            flow,
            displacement,
            velocity,
            pressure,
            flow,
            force
          );
        }
        continue;
      }
      let deltaDisplacement = multiplyAdd(
        coefficients[coefficient + MODE.displacement],
        displacement,
        round(coefficients[coefficient + MODE.displacementFromVelocity] * velocity)
      );
      let deltaVelocity = multiplyAdd(
        coefficients[coefficient + MODE.velocity],
        velocity,
        round(coefficients[coefficient + MODE.velocityFromDisplacement] * displacement)
      );
      if (force !== 0) {
        deltaDisplacement = multiplyAdd(
          coefficients[coefficient + MODE.displacementFromForce],
          force,
          deltaDisplacement
        );
        deltaVelocity = multiplyAdd(
          coefficients[coefficient + MODE.velocityFromForce],
          force,
          deltaVelocity
        );
      }
      target[targetOffset + modeIndex * 2] = displacement + deltaDisplacement;
      target[targetOffset + modeIndex * 2 + 1] = velocity + deltaVelocity;
    }
  }
}
