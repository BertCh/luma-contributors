// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {CoupledModalSystem} from '../modal-analysis/structural-acoustic/coupled-modal-system';
import type {StructuralModalPart} from '../modal-analysis/structural-acoustic/structural-acoustic-types';
import type {CoupledModalExcitationEvent, CoupledModalVoice} from './coupled-modal-voice';
import {sortExcitationEvents} from './offline-renderer';

const ANGULAR_SCALE = 2 * Math.PI;
const DEFAULT_FRAME_PERIOD = 128;
const RENDER_BLOCK_SIZE = 128;

/** Transferable, frame-major outward velocities of structural and acoustic opening faces. */
export interface CoupledSurfaceVelocitySource {
  /** Number of surface quadrature samples per frame. */
  sampleCount: number;
  /** Packed sample xyz in instrument-local metres. */
  positions: Float32Array;
  /** Packed outward unit normals, dimensionless. */
  normals: Float32Array;
  /** Quadrature areas in m². */
  areas: Float32Array;
  /** Sampling rate in frames per second. */
  frameRate: number;
  /** Time of frame zero in seconds, relative to the capture start. */
  startTime: number;
  /** Number of samples in time. */
  frameCount: number;
  /** Frame-major normal velocities in m/s. */
  normalVelocities: Float32Array;
}

/**
 * Exposes a capture as a structural match for a wave-simulation surface velocity source.
 * The arrays are shared. Positions must already be in the injector's coordinate frame.
 * Interpolates between stored frames and writes silence outside their time span.
 */
export function adaptCoupledSurfaceVelocitySource(
  capture: CoupledSurfaceVelocitySource
): CoupledSurfaceVelocitySource & {
  computeNormalVelocities(time: number, target: Float32Array): void;
} {
  const {startTime, frameRate, frameCount, sampleCount, normalVelocities} = capture;
  const lastFrame = frameCount - 1;
  const endTime = startTime + lastFrame / frameRate;
  if (
    !Number.isFinite(startTime) ||
    !Number.isFinite(endTime) ||
    !Number.isFinite(frameRate) ||
    frameRate <= 0 ||
    !Number.isSafeInteger(frameCount) ||
    frameCount < 0 ||
    !Number.isSafeInteger(sampleCount) ||
    sampleCount < 0 ||
    normalVelocities.length !== frameCount * sampleCount
  ) {
    throw new RangeError(
      'Coupled surface adapter requires a finite time range and a matching velocity buffer'
    );
  }

  return {
    ...capture,
    computeNormalVelocities(time, target) {
      if (!(time >= startTime && time <= endTime) || frameCount === 0) {
        target.fill(0);
        return;
      }
      const frame = Math.min(lastFrame, (time - startTime) * frameRate);
      const nearestFrame = Math.round(frame);
      // Preserve stored values (including signed zero) even if converting the
      // timestamp back to a frame introduces floating-point roundoff.
      if (time === startTime + nearestFrame / frameRate) {
        const offset = nearestFrame * sampleCount;
        for (let index = 0; index < sampleCount; index++)
          target[index] = normalVelocities[offset + index];
        return;
      }
      const lowerFrame = Math.floor(frame);
      const fraction = frame - lowerFrame;
      const offset = lowerFrame * sampleCount;
      const nextOffset = Math.min(lastFrame, lowerFrame + 1) * sampleCount;
      for (let index = 0; index < sampleCount; index++) {
        const first = normalVelocities[offset + index];
        target[index] = first + fraction * (normalVelocities[nextOffset + index] - first);
      }
    }
  };
}

/** Selects structural and opening quadrature samples in the instrument frame. */
export interface CoupledSurfaceVelocitySamplerOptions {
  /** Restricts structural capture to these part indices, in system part and sample order. */
  partIndices?: readonly number[];
  /** Restricts capture to the explicit structural radiation selection. Defaults to false. */
  radiatingOnly?: boolean;
  /** The same structural sample selection used to assemble the system's radiation functionals.
   * Required for radiatingOnly because the aggregate radiation coefficients omit sample membership. */
  radiatingSurfaces?: readonly {partIndex: number; surfaceSampleIndices: Uint32Array}[];
  /** Appends the system's radiating acoustic opening faces, independently of partIndices.
   * Defaults to true. These openings are also included in radiatingOnly captures. */
  includeOpenings?: boolean;
}

/** Live writer with static quadrature geometry in metres and square metres. */
export interface CoupledSurfaceVelocitySampler
  extends Pick<CoupledSurfaceVelocitySource, 'sampleCount' | 'positions' | 'normals' | 'areas'> {
  /** Writes one row of outward normal velocities in m/s at the given target element offset. */
  writeNormalVelocities(voice: CoupledModalVoice, target: Float32Array, offset: number): void;
  /** Writes outward structural displacements in metres and zero for acoustic openings. */
  writeSurfaceDisplacements(voice: CoupledModalVoice, target: Float32Array, offset: number): void;
}

/** Sets the duration in seconds, output frame rate and quadrature selection. */
export interface CoupledSurfaceVelocityCaptureOptions extends CoupledSurfaceVelocitySamplerOptions {
  /** Capture duration in seconds. */
  duration: number;
  /** Output frames per second, at most the audio sample rate. Defaults to sampleRate / 128. */
  frameRate?: number;
}

/** Precomputes projections from the coupled amplitudes to quadrature velocity (m/s) and displacement (m). */
export function createCoupledSurfaceVelocitySampler(
  system: CoupledModalSystem,
  parts: readonly StructuralModalPart[],
  options: CoupledSurfaceVelocitySamplerOptions = {}
): CoupledSurfaceVelocitySampler {
  const {partIndices, radiatingOnly = false, radiatingSurfaces, includeOpenings = true} = options;
  if (
    parts.length + 1 !== system.partModeOffsets.length ||
    parts.some(
      ({surface}, index) =>
        surface.modeCount !== system.partModeOffsets[index + 1] - system.partModeOffsets[index]
    )
  ) {
    throw new RangeError('Coupled surface sampler parts must match the system part layout');
  }
  if (radiatingOnly && !radiatingSurfaces) {
    throw new RangeError('Coupled surface sampler radiatingOnly requires radiatingSurfaces');
  }
  const partMask = new Uint8Array(parts.length).fill(Number(partIndices === undefined));
  for (const partIndex of partIndices ?? []) {
    validatePartIndex(partIndex, parts.length);
    partMask[partIndex] = 1;
  }
  const sampleMasks = parts.map(({surface}, index) =>
    new Uint8Array(surface.sampleCount).fill(radiatingOnly ? 0 : partMask[index])
  );
  if (radiatingOnly && radiatingSurfaces) {
    for (const {partIndex, surfaceSampleIndices} of radiatingSurfaces) {
      validatePartIndex(partIndex, parts.length);
      const mask = sampleMasks[partIndex];
      for (const sample of surfaceSampleIndices) {
        if (sample >= mask.length) {
          throw new RangeError('Coupled surface sampler radiation sample index is out of range');
        }
        mask[sample] = partMask[partIndex];
      }
    }
  }

  const structuralSampleCount = sampleMasks.reduce(
    (count, mask) => count + mask.reduce((sum, selected) => sum + selected, 0),
    0
  );
  const openingSamples = includeOpenings ? system.radiation.openingSamples : undefined;
  const sampleCount = structuralSampleCount + (openingSamples?.areas.length ?? 0);
  const positions = new Float32Array(3 * sampleCount);
  const normals = new Float32Array(3 * sampleCount);
  const areas = new Float32Array(sampleCount);
  const phaseCount = 2 * system.modeCount;
  const velocityCoefficients = new Float64Array(sampleCount * phaseCount);
  const displacementCoefficients = new Float64Array(structuralSampleCount * phaseCount);
  const states = new Float64Array(phaseCount);
  const firstPosition = system.structuralModeCount + system.fluidModeCount;
  const inverseFrequencies = system.structuralFrequencies.map(frequency =>
    frequency > 0 ? 1 / (ANGULAR_SCALE * frequency) : 0
  );
  let targetSample = 0;
  for (let partIndex = 0; partIndex < parts.length; partIndex++) {
    const {surface} = parts[partIndex];
    const firstMode = system.partModeOffsets[partIndex];
    const mask = sampleMasks[partIndex];
    for (let sample = 0; sample < surface.sampleCount; sample++) {
      if (!mask[sample]) {
        continue;
      }
      positions.set(surface.positions.subarray(3 * sample, 3 * sample + 3), 3 * targetSample);
      normals.set(surface.normals.subarray(3 * sample, 3 * sample + 3), 3 * targetSample);
      areas[targetSample] = surface.areas[sample];
      for (let phase = 0; phase < phaseCount; phase++) {
        const first = phase * system.stateSize + firstMode;
        let velocity = 0;
        let displacement = 0;
        for (let mode = 0; mode < surface.modeCount; mode++) {
          const shape = surface.normalDisplacements[sample * surface.modeCount + mode];
          velocity += shape * system.modeStateVectors[first + mode];
          displacement +=
            shape *
            system.modeStateVectors[first + firstPosition + mode] *
            inverseFrequencies[firstMode + mode];
        }
        velocityCoefficients[targetSample * phaseCount + phase] = velocity;
        displacementCoefficients[targetSample * phaseCount + phase] = displacement;
      }
      targetSample++;
    }
  }
  if (openingSamples) {
    positions.set(openingSamples.positions, 3 * structuralSampleCount);
    normals.set(openingSamples.normals, 3 * structuralSampleCount);
    areas.set(openingSamples.areas, structuralSampleCount);
    velocityCoefficients.set(
      openingSamples.normalVelocityCoefficients,
      structuralSampleCount * phaseCount
    );
  }

  function writeProjection(
    voice: CoupledModalVoice,
    target: Float32Array,
    offset: number,
    coefficients: Float64Array,
    projectionSampleCount: number
  ): void {
    if (voice.system !== system) {
      throw new RangeError('Coupled surface sampler and voice must share a coupled system');
    }
    voice.getCoupledModeStates(states);
    for (let sample = 0; sample < projectionSampleCount; sample++) {
      let value = 0;
      const first = sample * phaseCount;
      for (let phase = 0; phase < phaseCount; phase++) {
        value += coefficients[first + phase] * states[phase];
      }
      target[offset + sample] = value;
    }
  }

  return {
    sampleCount,
    positions,
    normals,
    areas,
    writeNormalVelocities(voice, target, offset) {
      writeProjection(voice, target, offset, velocityCoefficients, sampleCount);
    },
    writeSurfaceDisplacements(voice, target, offset) {
      writeProjection(voice, target, offset, displacementCoefficients, structuralSampleCount);
      target.fill(0, offset + structuralSampleCount, offset + sampleCount);
    }
  };
}

/**
 * Renders the supplied voice in place and captures normal velocities starting at time zero.
 * Strike times use the nearest audio sample. Capture frames use linear interpolation between
 * audio boundaries when needed, at exactly the requested cadence. The voice advances by
 * ceil(duration × sampleRate) audio samples from its current state.
 */
export function captureCoupledSurfaceVelocities(
  voice: CoupledModalVoice,
  events: readonly CoupledModalExcitationEvent[],
  options: CoupledSurfaceVelocityCaptureOptions
): CoupledSurfaceVelocitySource {
  const {sampleRate} = voice;
  const {duration, frameRate = sampleRate / DEFAULT_FRAME_PERIOD} = options;
  const audioFrameCount = Math.ceil(duration * sampleRate);
  if (!(duration >= 0 && Number.isSafeInteger(audioFrameCount))) {
    throw new RangeError('Coupled surface capture duration must be finite and nonnegative');
  }
  if (!(frameRate > 0 && frameRate <= sampleRate)) {
    throw new RangeError(
      'Coupled surface capture frameRate must be positive and at most sampleRate'
    );
  }
  if (events.some(event => !Number.isFinite(event.time))) {
    throw new RangeError('Coupled surface capture event times must be finite');
  }
  const {sampleCount, positions, normals, areas, writeNormalVelocities} =
    createCoupledSurfaceVelocitySampler(voice.system, voice.parts, options);
  const frameCount = Math.ceil(duration * frameRate);
  const normalVelocities = new Float32Array(frameCount * sampleCount);
  const nextRow = new Float32Array(sampleCount);
  const audio = new Float32Array(RENDER_BLOCK_SIZE);
  const sortedEvents = sortExcitationEvents(events);
  let eventIndex = 0;
  let audioFrame = 0;

  function renderTo(endFrame: number): void {
    while (audioFrame < endFrame) {
      let event = sortedEvents[eventIndex];
      while (event && Math.round(event.time * sampleRate) <= audioFrame) {
        voice.excite(event);
        event = sortedEvents[++eventIndex];
      }
      const nextEvent = event ? Math.round(event.time * sampleRate) : Infinity;
      const blockEnd = Math.min(endFrame, nextEvent, audioFrame + audio.length);
      audio.fill(0, 0, blockEnd - audioFrame);
      voice.renderBlock(audio, 0, blockEnd - audioFrame);
      audioFrame = blockEnd;
    }
  }

  const period = sampleRate / frameRate;
  for (let frame = 0; frame < frameCount; frame++) {
    const instant = frame === 0 ? 0 : Math.min(frame * period, audioFrameCount);
    const lower = Math.floor(instant);
    const fraction = instant - lower;
    const offset = frame * sampleCount;
    renderTo(lower);
    writeNormalVelocities(voice, normalVelocities, offset);
    if (fraction > 0) {
      renderTo(lower + 1);
      writeNormalVelocities(voice, nextRow, 0);
      for (let sample = 0; sample < sampleCount; sample++) {
        const index = offset + sample;
        normalVelocities[index] += fraction * (nextRow[sample] - normalVelocities[index]);
      }
    }
  }
  renderTo(audioFrameCount);

  return {
    sampleCount,
    positions,
    normals,
    areas,
    frameRate,
    startTime: 0,
    frameCount,
    normalVelocities
  };
}

function validatePartIndex(partIndex: number, partCount: number): void {
  if (!Number.isInteger(partIndex) || partIndex < 0 || partIndex >= partCount) {
    throw new RangeError('Coupled surface sampler part index is out of range');
  }
}
