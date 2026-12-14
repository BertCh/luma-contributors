// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {ModalModel} from '../modal-analysis/modal-model';
import {
  createInteractionStateLayout,
  createProfilePositions,
  INTERACTION_EXCITER_KINDS,
  INTERACTION_FIELD as FIELD,
  type InteractionExciterKind,
  type InteractionStateLayout
} from '../physical-synthesis/interaction-state';
import type {ExcitationBank} from './excitation-scheduler';
import {
  EXCITATION_KIND_CODE,
  EXCITATION_RECORD as RECORD,
  EXCITATION_RECORD_FLOATS
} from './gpu-synthesis-types';
import {
  MODAL_CONTACT_SLOTS,
  MODAL_CONTACT_STATE as CONTACT,
  MODAL_TUBE_STATE,
  type ModalBankElementLayout
} from './modal-bank-parameters';
import {getSynthesisArithmetic, getSynthesisPulseForce} from './string-bank-cpu';
import {STRING_HAMMER_STATE_FLOATS} from './string-bank-parameters';
import type {
  SynthesisElementInteraction,
  SynthesisInteractionEvent,
  SynthesisInteractionTimeline,
  SynthesisVisualState
} from './synthesis-engine-types';

type PackedRecords = Readonly<Record<ExcitationBank, Float32Array>>;
type Mutable<Type> = {-readonly [Key in keyof Type]: Type[Key]};
type ContactEvent = Mutable<SynthesisInteractionEvent>;
type Track = {
  entry: SynthesisElementInteraction;
  events: ContactEvent[];
  dynamicStarts: (ContactEvent | undefined)[];
  stream: Mutable<SynthesisElementInteraction['state']>;
};

type ModalTrack = Track & {
  layout: ModalBankElementLayout;
  model: ModalModel;
  axis: number;
  axisMinimum: number;
  axisLength: number;
  stiffness: number;
  hysteresis: number;
  previous: Float32Array;
};

type StringTrack = Track & {
  offset: number;
  stride: number;
  intervals: number;
  previous: Float32Array;
};

type MembraneTrack = Track & {offset: number; gridSize: number; length: number};

type CopyRegion = {
  bank: keyof SynthesisVisualState;
  sourceOffset: number;
  destinationOffset: number;
  length: number;
};

const BANKS = ['modal', 'string', 'membrane'] as const;

/** Reuses per-slot captures and publishes contact observations in block completion order. @internal */
export class SynthesisInteractionCapture {
  private readonly modal: readonly ModalTrack[];
  private readonly string: readonly StringTrack[];
  private readonly membrane: readonly MembraneTrack[];
  private readonly captures: readonly {
    records: PackedRecords;
    regions: CopyRegion[];
    state: Float32Array<ArrayBuffer>;
    copyMapped: (mapped: ArrayBuffer) => void;
  }[];
  private readonly result: Mutable<SynthesisInteractionTimeline>;
  private readonly eventPool: ContactEvent[];
  private readonly membraneForces: Float64Array;
  private readonly arithmetic = getSynthesisArithmetic(Float32Array);
  private eventCount = 0;
  private startFrame = 0;
  private endFrame = 0;
  private readonly timeStep: number;

  constructor(options: {
    visualState: SynthesisVisualState;
    modals: readonly {
      model: ModalModel;
      axis: number;
      axisMinimum: number;
      axisLength: number;
      stiffness: number;
      hysteresis: number;
    }[];
    strings: readonly {intervals: number; length: number; hasHammer: boolean; bodyId: string}[];
    membranes: readonly {length: number}[];
    sampleRate: number;
    blockFrames: number;
    excitationCapacity: number;
    slotCount: number;
  }) {
    const {
      visualState,
      modals,
      strings,
      membranes,
      sampleRate,
      blockFrames,
      excitationCapacity,
      slotCount
    } = options;
    this.timeStep = Math.fround(1 / sampleRate);

    const regions: CopyRegion[] = [];
    let snapshotLength = 0;
    const {modalStates, stringDisplacements, membraneDisplacements} = visualState;
    this.modal =
      modalStates?.layout.elements.map((layout, index): ModalTrack => {
        const entry = createTrack(
          modalStates.elementIds[index],
          createInteractionStateLayout({
            exciterKind: 'mallet',
            displacementKind: 'modal',
            displacementCount: layout.modeCount
          }),
          sampleRate,
          blockFrames
        );
        return {
          ...entry,
          ...modals[index],
          layout,
          previous: new Float32Array(MODAL_CONTACT_SLOTS * CONTACT.length)
        };
      }) ?? [];
    if (modalStates) {
      const length = modalStates.layout.stateLength;
      regions.push({bank: 'modalStates', sourceOffset: 0, destinationOffset: 0, length});
      snapshotLength += length;
    }
    const modalById = new Map(this.modal.map(track => [track.entry.elementId, track]));
    const stringSnapshotOffset = snapshotLength;
    this.string = strings.map(({intervals, length, hasHammer, bodyId}, index): StringTrack => {
      const {stateStride: stride, hammerCapacityPerString} = stringDisplacements!.layout;
      const contactLength = hammerCapacityPerString * STRING_HAMMER_STATE_FLOATS;
      const body = modalById.get(bodyId);
      const track = createTrack(
        stringDisplacements!.elementIds[index],
        createInteractionStateLayout({
          exciterKind: hasHammer ? 'hammer' : 'pluck',
          displacementKind: 'string-profile',
          displacementCount: intervals + 1,
          profilePositions: createProfilePositions(intervals + 1),
          elementLength: length,
          bodyModeCount: body?.layout.modeCount
        }),
        sampleRate,
        blockFrames
      );
      const stringLength = 2 * stride + contactLength;
      const offset = snapshotLength;
      snapshotLength += stringLength;
      return {...track, offset, stride, intervals, previous: new Float32Array(contactLength)};
    });
    if (snapshotLength > stringSnapshotOffset) {
      regions.push({
        bank: 'stringDisplacements',
        sourceOffset: 0,
        destinationOffset: stringSnapshotOffset,
        length: snapshotLength - stringSnapshotOffset
      });
    }
    this.membrane = membranes.map(({length}, index): MembraneTrack => {
      const {gridSize} = membraneDisplacements!.layout;
      const track = createTrack(
        membraneDisplacements!.elementIds[index],
        createInteractionStateLayout({
          exciterKind: 'mallet',
          displacementKind: 'none',
          displacementCount: 0
        }),
        sampleRate,
        blockFrames
      );
      return {...track, offset: snapshotLength + 2 * index, gridSize, length};
    });
    for (const track of this.membrane) {
      regions.push(
        {
          bank: 'membraneDisplacements',
          sourceOffset: 0,
          destinationOffset: track.offset,
          length: 1
        },
        {
          bank: 'membraneDisplacements',
          sourceOffset: 0,
          destinationOffset: track.offset + 1,
          length: 1
        }
      );
    }
    snapshotLength += 2 * this.membrane.length;
    this.membraneForces = new Float64Array(this.membrane.length);
    this.captures = Array.from({length: slotCount}, () => {
      const state = new Float32Array(snapshotLength);
      return {
        records: {
          modal: new Float32Array(excitationCapacity * EXCITATION_RECORD_FLOATS),
          string: new Float32Array(excitationCapacity * EXCITATION_RECORD_FLOATS),
          membrane: new Float32Array(excitationCapacity * EXCITATION_RECORD_FLOATS)
        },
        regions: regions.map(region => ({...region})),
        state,
        copyMapped: mapped => state.set(new Float32Array(mapped, 0, state.length))
      };
    });
    this.result = {
      startFrame: undefined,
      endFrame: undefined,
      elements: [...this.modal, ...this.string, ...this.membrane].map(track => track.entry)
    };
    const contactSlots =
      this.modal.length * MODAL_CONTACT_SLOTS +
      this.string.reduce(
        (count, track) => count + track.previous.length / STRING_HAMMER_STATE_FLOATS,
        0
      );
    this.eventPool = Array.from({length: 3 * excitationCapacity + 3 * contactSlots}, () => ({
      elementId: '',
      frame: 0,
      phase: 'start',
      exciterKind: 'none',
      contactPosition: 0,
      contactPositionY: undefined,
      normalForce: 0,
      penetration: 0,
      exciterVelocity: 0,
      active: false
    }));
    this.stringBodies = strings.map(({bodyId}) => modalById.get(bodyId));
  }

  private readonly stringBodies: readonly (ModalTrack | undefined)[];

  /** Total staging bytes for one block-end snapshot. */
  get byteLength(): number {
    return this.captures[0].state.byteLength;
  }

  /** Returns the bytes and copy regions for a slot in this submission. */
  prepare(index: number, records: PackedRecords) {
    const capture = this.captures[index];
    for (const bank of BANKS) capture.records[bank].set(records[bank]);

    // Sample the point represented in the membrane's frame, or its centre if there is no pulse.
    const regionStart = capture.regions.length - 2 * this.membrane.length;
    this.membraneForces.fill(-1);
    for (let elementIndex = 0; elementIndex < this.membrane.length; elementIndex++) {
      const {gridSize} = this.membrane[elementIndex];
      const center = Math.floor(gridSize / 2);
      this.setMembranePoint(capture.regions, regionStart, elementIndex, gridSize, center, center);
    }
    const membraneRecords = records.membrane;
    for (let offset = 0; offset < membraneRecords.length; offset += EXCITATION_RECORD_FLOATS) {
      const elementIndex = membraneRecords[offset + RECORD.ELEMENT];
      if (elementIndex < 0) break;
      const end = this.membrane[elementIndex].stream.framePeriodFrames;
      const age = end - membraneRecords[offset + RECORD.FRAME_OFFSET];
      const active = Math.fround(age * this.timeStep) < membraneRecords[offset + RECORD.DURATION];
      const force = active
        ? Math.abs(
            getSynthesisPulseForce(
              membraneRecords,
              offset,
              end,
              this.timeStep,
              false,
              this.arithmetic
            )
          )
        : -1;
      if (force < this.membraneForces[elementIndex]) continue;
      this.membraneForces[elementIndex] = force;
      const {gridSize} = this.membrane[elementIndex];
      const column = getInteriorPoint(membraneRecords[offset + RECORD.POSITION_X], gridSize);
      const row = getInteriorPoint(membraneRecords[offset + RECORD.POSITION_Y], gridSize);
      this.setMembranePoint(capture.regions, regionStart, elementIndex, gridSize, column, row);
    }
    return capture;
  }

  private setMembranePoint(
    regions: CopyRegion[],
    start: number,
    elementIndex: number,
    gridSize: number,
    column: number,
    row: number
  ): void {
    const plane = gridSize ** 2;
    const offset = 2 * elementIndex * plane + row * gridSize + column;
    regions[start + 2 * elementIndex].sourceOffset = offset;
    regions[start + 2 * elementIndex + 1].sourceOffset = offset + plane;
  }

  /** Publishes the captured block as a borrowed timeline. */
  publish(index: number, startFrame: number, blockFrames: number): void {
    const {state, records} = this.captures[index];
    this.startFrame = startFrame;
    this.endFrame = (startFrame + blockFrames) | 0;
    this.eventCount = 0;
    for (const bank of BANKS) {
      for (const track of this[bank]) {
        track.events.length = track.dynamicStarts.length = 0;
        track.stream.frames.fill(0);
        track.stream.frameCount = 1;
        track.stream.startTime = this.endFrame / track.stream.sampleRate;
      }
      this.observeRecords(bank, records[bank], blockFrames);
    }
    for (const track of this.modal) this.observeModal(track, state);
    for (let index = 0; index < this.string.length; index++) {
      this.observeString(this.string[index], state, this.stringBodies[index]);
    }
    for (const track of this.membrane) {
      const {frames, sampleRate} = track.stream;
      frames[FIELD.ELEMENT_DISPLACEMENT] = state[track.offset];
      frames[FIELD.ELEMENT_VELOCITY] = (state[track.offset] - state[track.offset + 1]) * sampleRate;
      frames[FIELD.CONTACT_POINT_X] = frames[FIELD.CONTACT_POSITION] * track.length;
      // The pulse's y position, when present, is set by observeRecords.
      frames[FIELD.CONTACT_POINT_Y] *= track.length;
    }
    for (const bank of BANKS) {
      for (const {events} of this[bank]) events.sort(compareEventFrames);
    }
    this.result.startFrame = this.startFrame;
    this.result.endFrame = this.endFrame;
  }

  /** Returns undefined before the first captured block or after a reset. */
  get completed(): SynthesisInteractionTimeline | undefined {
    return this.result.startFrame === undefined ? undefined : this.result;
  }

  /** Clears the timeline and seeds contact comparisons when importing a portable state. */
  reset(state?: SynthesisVisualState<Float32Array>): void {
    this.result.startFrame = this.result.endFrame = undefined;
    const modal = state?.modalStates?.buffer;
    for (const {
      layout: {contactOffset},
      previous
    } of this.modal) {
      previous.fill(0);
      if (modal) previous.set(modal.subarray(contactOffset, contactOffset + previous.length));
    }
    const string = state?.stringDisplacements?.buffer;
    for (const [index, {stride, previous}] of this.string.entries()) {
      previous.fill(0);
      if (string) {
        const offset = index * (2 * stride + previous.length) + 2 * stride;
        previous.set(string.subarray(offset, offset + previous.length));
      }
    }
  }

  private observeRecords(bank: ExcitationBank, records: Float32Array, blockFrames: number): void {
    for (let offset = 0; offset < records.length; offset += EXCITATION_RECORD_FLOATS) {
      const elementIndex = records[offset + RECORD.ELEMENT];
      if (elementIndex < 0) break;
      const track = this[bank][elementIndex];
      const onset = records[offset + RECORD.FRAME_OFFSET];
      const duration = records[offset + RECORD.DURATION];
      const kind = records[offset + RECORD.KIND];
      const exciterKind =
        bank === 'modal' || kind === EXCITATION_KIND_CODE.strike
          ? 'mallet'
          : kind === EXCITATION_KIND_CODE.hammer
            ? 'hammer'
            : 'pluck';
      let position = records[offset + RECORD.POSITION_X];
      if (bank === 'string' && duration === 0) {
        const {intervals} = this.string[elementIndex];
        const point = Math.min(intervals - 1, Math.max(1, Math.fround(position * intervals)));
        position = point / intervals;
      }
      const positionY = bank === 'membrane' ? records[offset + RECORD.POSITION_Y] : undefined;
      if (onset >= 0) {
        const velocity = duration === 0 ? -records[offset + RECORD.AMPLITUDE] : 0;
        const start = this.addEvent(
          track,
          'start',
          (this.startFrame + onset) | 0,
          exciterKind,
          position,
          0,
          0,
          velocity,
          positionY
        );
        if (bank === 'string' && duration === 0) track.dynamicStarts.push(start);
      }
      if (duration > 0) {
        this.observePulse(track, records, offset, blockFrames, exciterKind, position, positionY);
      }
    }
  }

  private observePulse(
    track: Track,
    records: Float32Array,
    offset: number,
    blockFrames: number,
    kind: InteractionExciterKind,
    position: number,
    positionY: number | undefined
  ): void {
    const onset = records[offset + RECORD.FRAME_OFFSET];
    const duration = records[offset + RECORD.DURATION];
    const pulseFrames = duration / this.timeStep;
    let release = Math.ceil(pulseFrames);
    while (Math.fround((release - 1) * this.timeStep) >= duration) release--;
    while (Math.fround(release * this.timeStep) < duration) release++;
    release += onset;
    const last = Math.min(blockFrames - 1, release - 1);
    const first = Math.max(0, onset);
    const allowPluck = positionY === undefined;
    if (first <= last) {
      const ideal = kind === 'pluck' ? last : onset + pulseFrames / 2;
      let peak = Math.max(first, Math.min(last, Math.floor(ideal)));
      let force = getSynthesisPulseForce(
        records,
        offset,
        peak,
        this.timeStep,
        allowPluck,
        this.arithmetic
      );
      if (peak < last) {
        const next = getSynthesisPulseForce(
          records,
          offset,
          peak + 1,
          this.timeStep,
          allowPluck,
          this.arithmetic
        );
        if (Math.abs(next) > Math.abs(force)) {
          peak++;
          force = next;
        }
      }
      this.addEvent(
        track,
        'peak',
        (this.startFrame + peak) | 0,
        kind,
        position,
        force,
        0,
        0,
        positionY
      );
    }
    if (release >= 0 && release <= blockFrames)
      this.addEvent(
        track,
        'release',
        (this.startFrame + release) | 0,
        kind,
        position,
        0,
        0,
        0,
        positionY
      );
    const active = release > blockFrames;
    const force = active
      ? getSynthesisPulseForce(
          records,
          offset,
          blockFrames,
          this.timeStep,
          allowPluck,
          this.arithmetic
        )
      : 0;
    if (active)
      this.addEvent(track, 'snapshot', this.endFrame, kind, position, force, 0, 0, positionY);
    if (selectFrameContact(track, kind, active, force)) {
      const {frames, layout} = track.stream;
      frames[FIELD.CONTACT_FRACTION] = Math.max(0, last - first + 1) / blockFrames;
      frames[FIELD.CONTACT_POSITION] = position;
      frames[FIELD.CONTACT_POINT_X] = position * layout.elementLength;
      frames[FIELD.CONTACT_POINT_Y] = positionY ?? 0;
    }
  }

  private observeModal(track: ModalTrack, state: Float32Array): void {
    const {layout, previous, model} = track;
    const {frames, layout: frameLayout} = track.stream;
    const {stateOffset, modeCount, modeIndices, contactOffset, tubeOffset} = layout;
    for (let modeIndex = 0; modeIndex < modeCount; modeIndex++) {
      frames[frameLayout.displacementOffset + modeIndex] = state[stateOffset + 2 * modeIndex];
      frames[frameLayout.velocityOffset + modeIndex] = state[stateOffset + 2 * modeIndex + 1];
    }
    if (tubeOffset !== undefined) {
      frames[FIELD.RESONATOR_PRESSURE] = layout.coupledTube
        ? state[tubeOffset + MODAL_TUBE_STATE.coupledPressure] * (layout.tubePressureScale ?? 0)
        : state[tubeOffset + MODAL_TUBE_STATE.pressure];
    }

    for (let slot = 0; slot < previous.length; slot += CONTACT.length) {
      const offset = contactOffset + slot;
      const active = state[offset + CONTACT.active] !== 0;
      const wasActive = previous[slot + CONTACT.active] !== 0;
      const vertex = state[offset + CONTACT.vertex];
      const oldVertex = previous[slot + CONTACT.vertex];
      const peak = state[offset + CONTACT.peakForce];
      const oldPeak = previous[slot + CONTACT.peakForce];
      const velocity = -state[offset + CONTACT.velocity];
      const displacement = state[offset + CONTACT.penetration];
      const overwritten = wasActive && (vertex !== oldVertex || peak < oldPeak);
      if (overwritten)
        this.addEvent(
          track,
          'release',
          this.endFrame,
          'mallet',
          oldVertex,
          0,
          0,
          -previous[slot + CONTACT.velocity]
        );
      const observed =
        active ||
        wasActive ||
        (state[offset + CONTACT.substeps] !== 0 &&
          (peak !== oldPeak ||
            vertex !== oldVertex ||
            displacement !== previous[slot + CONTACT.penetration] ||
            velocity !== -previous[slot + CONTACT.velocity]));
      for (let field = 0; field < CONTACT.length; field++)
        previous[slot + field] = state[offset + field];
      if (!observed) continue;

      let surface = 0;
      let surfaceVelocity = 0;
      for (let modeIndex = 0; modeIndex < modeCount; modeIndex++) {
        const shape = model.modeShapes[vertex * model.modeCount + modeIndices[modeIndex]];
        surface += shape * state[stateOffset + 2 * modeIndex];
        surfaceVelocity += shape * state[stateOffset + 2 * modeIndex + 1];
      }
      const compression = active ? Math.max(0, displacement - surface) : 0;
      const relativeVelocity = -velocity - surfaceVelocity;
      const force = Math.min(
        peak,
        track.stiffness * compression ** 1.5 * Math.max(0, 1 + track.hysteresis * relativeVelocity)
      );
      if (peak > 0 && (!wasActive || overwritten || peak > oldPeak)) {
        this.addEvent(track, 'peak', this.endFrame, 'mallet', vertex, peak, compression, velocity);
      }
      if (!active)
        this.addEvent(track, 'release', this.endFrame, 'mallet', vertex, 0, compression, velocity);
      else
        this.addEvent(
          track,
          'snapshot',
          this.endFrame,
          'mallet',
          vertex,
          force,
          compression,
          velocity
        );
      if (selectFrameContact(track, 'mallet', active, force)) {
        const vertexOffset = 3 * vertex;
        const point = model.vertexPositions;
        frames[FIELD.CONTACT_POSITION] = track.axisLength
          ? (point[vertexOffset + track.axis] - track.axisMinimum) / track.axisLength
          : 0;
        frames[FIELD.CONTACT_POINT_X] = point[vertexOffset];
        frames[FIELD.CONTACT_POINT_Y] = point[vertexOffset + 1];
        frames[FIELD.CONTACT_POINT_Z] = point[vertexOffset + 2];
        frames[FIELD.EXCITER_POSITION] = -displacement;
        frames[FIELD.EXCITER_VELOCITY] = velocity;
        frames[FIELD.COMPRESSION] = compression;
        frames[FIELD.RELATIVE_VELOCITY] = relativeVelocity;
        frames[FIELD.ELEMENT_DISPLACEMENT] = surface;
        frames[FIELD.ELEMENT_VELOCITY] = surfaceVelocity;
      }
    }
  }

  private observeString(
    track: StringTrack,
    state: Float32Array,
    body: ModalTrack | undefined
  ): void {
    const {
      offset,
      stride,
      intervals,
      previous,
      stream: {frames, layout, sampleRate}
    } = track;
    for (let point = 0; point <= intervals; point++) {
      frames[layout.displacementOffset + point] = state[offset + point];
      frames[layout.velocityOffset + point] =
        (state[offset + point] - state[offset + stride + point]) * sampleRate;
    }
    if (body) {
      const {stateOffset, modeCount} = body.layout;
      for (let modeIndex = 0; modeIndex < modeCount; modeIndex++) {
        frames[layout.bodyDisplacementOffset + modeIndex] = state[stateOffset + 2 * modeIndex];
        frames[layout.bodyVelocityOffset + modeIndex] = state[stateOffset + 2 * modeIndex + 1];
      }
    }
    const contactOffset = offset + 2 * stride;
    for (let slot = 0; slot < previous.length; slot += STRING_HAMMER_STATE_FLOATS) {
      const point = state[contactOffset + slot];
      if (point && point !== previous[slot]) takeStringStart(track, point / intervals);
    }
    for (let slot = 0; slot < previous.length; slot += STRING_HAMMER_STATE_FLOATS) {
      const contact = contactOffset + slot;
      const point = state[contact];
      const oldPoint = previous[slot];
      const displacement = state[contact + 1];
      const velocity = -state[contact + 2];
      const force = state[contact + 3];
      const changed = displacement !== previous[slot + 1] || velocity !== -previous[slot + 2];
      const oldForce = previous[slot + 3];
      const oldVelocity = -previous[slot + 2];
      for (let field = 0; field < STRING_HAMMER_STATE_FLOATS; field++)
        previous[slot + field] = state[contact + field];
      if (point && oldPoint && oldPoint !== point) {
        this.addEvent(
          track,
          'release',
          this.endFrame,
          'hammer',
          oldPoint / intervals,
          0,
          0,
          oldVelocity
        );
      }
      if (!point) {
        const position = oldPoint
          ? oldPoint / intervals
          : changed
            ? takeStringStart(track)?.contactPosition
            : undefined;
        if (position !== undefined) {
          this.addEvent(track, 'release', this.endFrame, 'hammer', position, 0, 0, velocity);
          if (selectFrameContact(track, 'hammer', false, 0)) {
            frames[FIELD.CONTACT_POSITION] = position;
            frames[FIELD.CONTACT_POINT_X] = position * layout.elementLength;
            frames[FIELD.EXCITER_POSITION] = -displacement;
            frames[FIELD.EXCITER_VELOCITY] = velocity;
          }
        }
        continue;
      }
      const position = point / intervals;
      const surface = sampleString(state, offset, point);
      const compression = Math.max(0, displacement - surface);
      if (force > 0 && (point !== oldPoint || force > oldForce)) {
        this.addEvent(
          track,
          'peak',
          this.endFrame,
          'hammer',
          position,
          force,
          compression,
          velocity
        );
      }
      this.addEvent(
        track,
        'snapshot',
        this.endFrame,
        'hammer',
        position,
        force,
        compression,
        velocity
      );
      if (selectFrameContact(track, 'hammer', true, force)) {
        frames[FIELD.CONTACT_POSITION] = position;
        frames[FIELD.CONTACT_POINT_X] = position * layout.elementLength;
        frames[FIELD.EXCITER_POSITION] = -displacement;
        frames[FIELD.EXCITER_VELOCITY] = velocity;
        frames[FIELD.COMPRESSION] = compression;
      }
    }
    if (frames[FIELD.EXCITER_KIND] !== 0) {
      const point = frames[FIELD.CONTACT_POSITION] * intervals;
      const surface = sampleString(state, offset, point);
      const velocity = (surface - sampleString(state, offset + stride, point)) * sampleRate;
      frames[FIELD.ELEMENT_DISPLACEMENT] = surface;
      frames[FIELD.ELEMENT_VELOCITY] = velocity;
      if (frames[FIELD.EXCITER_KIND] === INTERACTION_EXCITER_KINDS.indexOf('hammer')) {
        frames[FIELD.RELATIVE_VELOCITY] = -frames[FIELD.EXCITER_VELOCITY] - velocity;
      }
    }
  }

  private addEvent(
    track: Track,
    phase: ContactEvent['phase'],
    frame: number,
    kind: InteractionExciterKind,
    position: number,
    force: number,
    compression: number,
    velocity: number,
    positionY?: number
  ): ContactEvent {
    const event = this.eventPool[this.eventCount++];
    event.elementId = track.entry.elementId;
    event.phase = phase;
    event.frame = frame;
    event.exciterKind = kind;
    event.contactPosition = position;
    event.contactPositionY = positionY;
    event.normalForce = Math.abs(force);
    event.penetration = compression;
    event.exciterVelocity = velocity;
    event.active = phase !== 'release';
    track.events.push(event);
    if (phase === 'peak' || phase === 'snapshot') {
      const {frames} = track.stream;
      frames[FIELD.PEAK_NORMAL_FORCE] = Math.max(frames[FIELD.PEAK_NORMAL_FORCE], Math.abs(force));
    }
    return event;
  }
}

function createTrack(
  elementId: string,
  layout: InteractionStateLayout,
  sampleRate: number,
  blockFrames: number
): Track {
  const events: ContactEvent[] = [];
  const stream = {
    layout,
    sampleRate,
    framePeriodFrames: blockFrames,
    startTime: 0,
    frameCount: 0,
    frames: new Float32Array(layout.frameLength)
  };
  return {entry: {elementId, events, state: stream}, events, stream, dynamicStarts: []};
}

function compareEventFrames(first: ContactEvent, second: ContactEvent): number {
  return (first.frame - second.frame) | 0;
}

function getInteriorPoint(position: number, gridSize: number): number {
  return Math.max(0, Math.min(gridSize - 1, Math.round(position * (gridSize + 1)) - 1));
}

function sampleString(state: Float32Array, offset: number, point: number): number {
  const left = Math.floor(point);
  const weight = point - left;
  const start = state[offset + left];
  return weight ? start + weight * (state[offset + left + 1] - start) : start;
}

function takeStringStart(track: Track, position?: number): ContactEvent | undefined {
  const {dynamicStarts} = track;
  for (let index = dynamicStarts.length - 1; index >= 0; index--) {
    const start = dynamicStarts[index];
    if (start && (position === undefined || Math.abs(start.contactPosition - position) < 1e-6)) {
      dynamicStarts[index] = undefined;
      return start;
    }
  }
  return undefined;
}

function selectFrameContact(
  track: Track,
  kind: InteractionExciterKind,
  active: boolean,
  force: number
): boolean {
  const {frames} = track.stream;
  if (
    Number(active) < frames[FIELD.CONTACT] ||
    (Number(active) === frames[FIELD.CONTACT] &&
      Math.abs(force) < Math.abs(frames[FIELD.NORMAL_FORCE]))
  )
    return false;
  frames[FIELD.EXCITER_KIND] = INTERACTION_EXCITER_KINDS.indexOf(kind);
  frames[FIELD.CONTACT] = Number(active);
  frames[FIELD.NORMAL_FORCE] = Math.abs(force);
  frames[FIELD.CONTACT_FRACTION] = 0;
  return true;
}
