// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Vector3Tuple} from '../modal-analysis/modal-model';
import {
  filterOctaveBand,
  OCTAVE_BAND_CENTER_FREQUENCIES
} from '../signal-processing/octave-band-filter';
import {createDiffuseTail, getLateWeight} from './diffuse-tail';
import {computeImageSources} from './image-source-method';
import {getAirAttenuationCoefficients} from './materials';
import {estimateReverberationTime, getMixingTime, getRoomVolume} from './reverberation-time';
import {
  type ImpulseResponseOptions,
  type OctaveBandValues,
  type RoomGeometry,
  type ShoeboxSurfaces,
  SPEED_OF_SOUND
} from './room-types';

/** One specular path through a shoebox, including the order-zero direct path. */
export interface EarlyReflection {
  /** Number of reflecting surfaces on the path. */
  order: number;
  /** Travel time in seconds. */
  delay: number;
  /** Total path length in metres. */
  distance: number;
  /**
   * Dimensionless pressure gain relative to direct sound at one metre. Includes inverse-distance
   * spreading, √((1 − absorption) × (1 − scattering)) per wall hit and optional exp(−mr/2)
   * atmospheric attenuation for energy-loss coefficient m in m⁻¹. Source directivity is separate.
   */
  bandGains: OctaveBandValues;
  /** Unit vector from the listener toward the image source. */
  arrivalDirection: Vector3Tuple;
  /** Unit vector leaving the real source, suitable for evaluating its directivity. */
  emissionDirection: Vector3Tuple;
  /** Unfolded image position in metres. */
  imageSourcePosition: Vector3Tuple;
  /** Source, wall hits and listener, in travel order, in metres. */
  pathPoints: Vector3Tuple[];
  /** Wall names in source-to-listener travel order. */
  surfaces: (keyof ShoeboxSurfaces)[];
}

/** Delay-sorted paths with the room parameters used to render them. */
export interface EarlyReflections extends Array<EarlyReflection> {
  /** Room mixing time in seconds, before any direct-arrival adjustment. */
  readonly mixingTime: number;
  /** Shoebox extents in metres along x, y, z. */
  readonly roomDimensions: Vector3Tuple;
  /** Sound speed in metres per second. */
  readonly speedOfSound: number;
  /** Whether the path gains include atmospheric attenuation. */
  readonly airAbsorption: boolean;
}

/** Source–listener geometry, propagation parameters and specular path cutoffs. */
export interface EarlyReflectionOptions
  extends Pick<
    ImpulseResponseOptions,
    'room' | 'sourcePosition' | 'listenerPosition' | 'speedOfSound' | 'airAbsorption'
  > {
  /** Maximum number of wall hits. Defaults to 3. */
  maximumReflectionOrder?: number;
  /** Maximum path delay in seconds. Defaults to mixing time, extended if needed for the direct path. */
  maximumDelay?: number;
  /** Whether to include the order-zero path. Defaults to true. */
  includeDirect?: boolean;
}

/** Output settings for a mono or stereo specular response. */
export interface EarlyImpulseResponseOptions
  extends Pick<
    ImpulseResponseOptions,
    'sampleRate' | 'duration' | 'channelCount' | 'earSpacing' | 'listenerAzimuth' | 'crossfadeTime'
  > {
  /** Override the mixing time in seconds. Defaults to the path list's value, or its latest arrival. */
  mixingTime?: number;
  /** For stereo gain correction, whether the input path gains already include air loss. */
  airAbsorption?: boolean;
}

/** A statistical late response shared by all sources in a room. */
export type SharedLateTailOptions = Pick<
  ImpulseResponseOptions,
  | 'room'
  | 'listenerPosition'
  | 'sampleRate'
  | 'duration'
  | 'channelCount'
  | 'speedOfSound'
  | 'airAbsorption'
  | 'crossfadeTime'
  | 'seed'
>;

/** Options to render one specular response per source or source cluster in the room. */
export type SourceEarlyResponseOptions<SourceId> = Omit<EarlyReflectionOptions, 'sourcePosition'> &
  EarlyImpulseResponseOptions & {
    /** Source identities and positions in metres, in desired output order. */
    sources: readonly {sourceId: SourceId; position: Vector3Tuple}[];
  };

const DEFAULT_CROSSFADE_SECONDS = 0.02;
const DEFAULT_EAR_SPACING_METRES = 0.175;
const ROOM_AXES = [0, 1, 2] as const;
const AXIS_SURFACES = [
  ['left', 'right'],
  ['front', 'back'],
  ['floor', 'ceiling']
] as const;

function getDistance(start: Vector3Tuple, end: Vector3Tuple): number {
  return Math.hypot(start[0] - end[0], start[1] - end[1], start[2] - end[2]);
}

function getRoomDimensions(room: RoomGeometry): Vector3Tuple {
  return [room.width, room.depth, room.height];
}

function validateReceiver(receiver: Vector3Tuple, dimensions: Vector3Tuple): void {
  if (!ROOM_AXES.every(axis => receiver[axis] > 0 && receiver[axis] < dimensions[axis])) {
    throw new RangeError('listenerPosition must be strictly inside the room at each receiver');
  }
}

function validateRenderSettings(
  sampleRate: number,
  channelCount: number,
  duration: number,
  crossfadeTime: number
): void {
  if (!(sampleRate > 0 && Number.isFinite(sampleRate))) {
    throw new RangeError('sampleRate must be finite and positive in samples per second');
  }
  if (channelCount !== 1 && channelCount !== 2) {
    throw new RangeError('channelCount must be 1 or 2');
  }
  if (!(duration >= 0 && Number.isFinite(duration))) {
    throw new RangeError('duration must be finite and non-negative in seconds');
  }
  if (!(crossfadeTime >= 0 && Number.isFinite(crossfadeTime))) {
    throw new RangeError('crossfadeTime must be finite and non-negative in seconds');
  }
}

function getEarOffset(earSpacing: number, listenerAzimuth: number): Vector3Tuple {
  if (!(earSpacing >= 0 && Number.isFinite(earSpacing))) {
    throw new RangeError('earSpacing must be finite and non-negative in metres');
  }
  if (!Number.isFinite(listenerAzimuth)) {
    throw new RangeError('listenerAzimuth must be finite in radians');
  }
  return [
    (earSpacing / 2) * Math.cos(listenerAzimuth),
    (earSpacing / 2) * Math.sin(listenerAzimuth),
    0
  ];
}

function foldCoordinate(coordinate: number, extent: number): number {
  const cell = Math.floor(coordinate / extent);
  const local = coordinate - cell * extent;
  return cell % 2 === 0 ? local : extent - local;
}

function unfoldPath(
  source: Vector3Tuple,
  listener: Vector3Tuple,
  image: Vector3Tuple,
  dimensions: Vector3Tuple,
  distance: number
): Pick<EarlyReflection, 'arrivalDirection' | 'emissionDirection' | 'pathPoints' | 'surfaces'> {
  const displacement: Vector3Tuple = [
    image[0] - listener[0],
    image[1] - listener[1],
    image[2] - listener[2]
  ];
  const arrivalDirection: Vector3Tuple = [
    displacement[0] / distance,
    displacement[1] / distance,
    displacement[2] / distance
  ];
  const emissionDirection: [number, number, number] = [0, 0, 0];
  const crossings: {fraction: number; axis: 0 | 1 | 2; side: 0 | 1}[] = [];
  for (const axis of ROOM_AXES) {
    const extent = dimensions[axis];
    const imageCell = Math.floor(image[axis] / extent);
    // Folding reverses the direction component in odd cells. Reverse the ray for emission.
    emissionDirection[axis] =
      imageCell % 2 === 0 ? -arrivalDirection[axis] : arrivalDirection[axis];
    for (let crossing = 1; crossing <= Math.abs(imageCell); crossing++) {
      const plane = imageCell > 0 ? crossing : 1 - crossing;
      const fraction = (plane * extent - listener[axis]) / displacement[axis];
      crossings.push({fraction, axis, side: plane % 2 === 0 ? 0 : 1});
    }
  }

  // Reverse listener-to-image traversal. A corner or edge hit records all coincident faces.
  crossings.sort((left, right) => right.fraction - left.fraction);
  const pathPoints = [source];
  const surfaces: EarlyReflection['surfaces'] = [];
  for (const {fraction, axis, side} of crossings) {
    const point: [number, number, number] = [0, 0, 0];
    for (const coordinate of ROOM_AXES) {
      point[coordinate] =
        coordinate === axis
          ? side * dimensions[axis]
          : foldCoordinate(
              listener[coordinate] + fraction * displacement[coordinate],
              dimensions[coordinate]
            );
    }
    pathPoints.push(point);
    surfaces.push(AXIS_SURFACES[axis][side]);
  }
  pathPoints.push(listener);
  return {arrivalDirection, emissionDirection, pathPoints, surfaces};
}

/**
 * Enumerates shoebox image-source paths by order and travel time, sorted by seconds from emission.
 * Unfolded straight rays are folded back at the tiled wall planes. Assumes planar faces and
 * specular reflections, without diffraction, wall phase shifts or obstacles.
 */
export function computeEarlyReflections(options: EarlyReflectionOptions): EarlyReflections {
  const {
    room,
    sourcePosition,
    listenerPosition,
    maximumReflectionOrder = 3,
    speedOfSound = SPEED_OF_SOUND,
    airAbsorption = false,
    includeDirect = true
  } = options;
  const mixingTime = getMixingTime(room);
  const directDistance = getDistance(sourcePosition, listenerPosition);
  const directDelay = directDistance / speedOfSound;
  // Spare a few ulps for the distance ↔ delay conversion at the direct-arrival boundary.
  const duration =
    options.maximumDelay ??
    (includeDirect ? Math.max(mixingTime, directDelay * (1 + 4 * Number.EPSILON)) : mixingTime);
  const images = computeImageSources({
    room,
    sourcePosition,
    listenerPosition,
    maximumReflectionOrder,
    speedOfSound,
    airAbsorption,
    sampleRate: 1,
    duration
  });
  if (directDistance === 0) {
    throw new RangeError('sourcePosition must differ from listenerPosition');
  }

  const roomDimensions = getRoomDimensions(room);
  const source: Vector3Tuple = [...sourcePosition];
  const listener: Vector3Tuple = [...listenerPosition];
  const attenuation = airAbsorption ? getAirAttenuationCoefficients() : undefined;
  const paths: EarlyReflection[] = [];
  for (const image of images) {
    if (image.order === 0 && !includeDirect) continue;
    const {position, distance, delay, order} = image;
    const bandGains: [number, number, number, number, number, number] = [0, 0, 0, 0, 0, 0];
    for (let band = 0; band < bandGains.length; band++) {
      bandGains[band] =
        (image.bandGains[band] * Math.exp((-(attenuation?.[band] ?? 0) * distance) / 2)) / distance;
    }
    paths.push({
      delay,
      distance,
      order,
      bandGains,
      imageSourcePosition: position,
      ...unfoldPath(source, listener, position, roomDimensions, distance)
    });
  }
  paths.sort((left, right) => left.delay - right.delay);
  return Object.assign(paths, {mixingTime, roomDimensions, speedOfSound, airAbsorption});
}

function renderEarlyChannel(
  reflections: readonly EarlyReflection[],
  receiver: Vector3Tuple | undefined,
  sampleRate: number,
  length: number,
  speedOfSound: number,
  attenuation: OctaveBandValues | undefined,
  mixingTime: number,
  crossfadeTime: number
): Float32Array {
  const arrivals = reflections.map(path => {
    const distance = receiver ? getDistance(path.imageSourcePosition, receiver) : path.distance;
    const position = (receiver ? distance / speedOfSound : path.delay) * sampleRate;
    const sample = Math.floor(position);
    return {
      path,
      sample,
      fraction: position - sample,
      distanceRatio: path.distance / distance,
      distanceChange: distance - path.distance
    };
  });
  const output = new Float64Array(length);
  const uniformGains =
    !attenuation &&
    reflections.every(path => path.bandGains.every(gain => gain === path.bandGains[0]));
  for (let band = 0; band < (uniformGains ? 1 : OCTAVE_BAND_CENTER_FREQUENCIES.length); band++) {
    const train = new Float64Array(length);
    for (const {path, sample, fraction, distanceRatio, distanceChange} of arrivals) {
      if (sample >= length) continue;
      const gain =
        path.bandGains[band] *
        distanceRatio *
        Math.exp((-(attenuation?.[band] ?? 0) * distanceChange) / 2);
      train[sample] += gain * (1 - fraction);
      if (sample + 1 < length) train[sample + 1] += gain * fraction;
    }
    const filtered = uniformGains ? train : filterOctaveBand(train, sampleRate, band);
    for (let sample = 0; sample < length; sample++) {
      output[sample] += filtered[sample];
    }
  }
  for (let sample = Math.ceil(mixingTime * sampleRate); sample < length; sample++) {
    output[sample] *= Math.sqrt(1 - getLateWeight(sample / sampleRate, mixingTime, crossfadeTime));
  }
  return Float32Array.from(output);
}

/**
 * Renders planar pressure gains with two-tap fractional delays and the legacy zero-phase octave
 * filters. The equal-power fade starts at the mixing time (or after a later direct arrival)
 * and lasts crossfadeTime seconds. Duration can shorten the result. Supply paths from one
 * source–listener pair. In stereo the image distances are evaluated at each ear. The centre
 * receiver's enumeration cutoff determines which images are available for both ears. If the
 * array was copied or filtered, supply its mixingTime and airAbsorption as render options.
 */
export function renderEarlyImpulseResponse(
  reflections: readonly EarlyReflection[] &
    Partial<
      Pick<EarlyReflections, 'mixingTime' | 'roomDimensions' | 'speedOfSound' | 'airAbsorption'>
    >,
  options: EarlyImpulseResponseOptions
): Float32Array[] {
  const {
    sampleRate,
    channelCount = 1,
    earSpacing = DEFAULT_EAR_SPACING_METRES,
    listenerAzimuth = 0,
    crossfadeTime = DEFAULT_CROSSFADE_SECONDS
  } = options;
  validateRenderSettings(sampleRate, channelCount, options.duration ?? 0, crossfadeTime);
  const mixingTime =
    options.mixingTime ??
    reflections.mixingTime ??
    reflections.reduce((latest, path) => Math.max(latest, path.delay), 0);
  if (!(mixingTime >= 0 && Number.isFinite(mixingTime))) {
    throw new RangeError('mixingTime must be finite and non-negative in seconds');
  }
  const {roomDimensions} = reflections;
  const path = reflections[0];
  const speedOfSound =
    reflections.speedOfSound ?? (path ? path.distance / path.delay : SPEED_OF_SOUND);
  const airAbsorption = options.airAbsorption ?? reflections.airAbsorption;
  const listener = path?.pathPoints.at(-1);
  const source = path?.pathPoints[0];
  const earOffset = getEarOffset(earSpacing, listenerAzimuth);
  const receivers: (Vector3Tuple | undefined)[] =
    channelCount === 2 && listener
      ? [
          [listener[0] - earOffset[0], listener[1] - earOffset[1], listener[2]],
          [listener[0] + earOffset[0], listener[1] + earOffset[1], listener[2]]
        ]
      : channelCount === 2
        ? [listener, listener]
        : [listener];
  const directDelays = receivers.map(receiver =>
    source && receiver ? getDistance(source, receiver) / speedOfSound : 0
  );
  const fadeStarts = receivers.map((receiver, channel) => {
    if (receiver && roomDimensions) validateReceiver(receiver, roomDimensions);
    if (source && receiver && directDelays[channel] === 0) {
      throw new RangeError('sourcePosition must differ from listenerPosition at each receiver');
    }
    return source ? Math.max(mixingTime, directDelays[channel] + 2 / sampleRate) : mixingTime;
  });
  const fadeEnd = Math.max(...fadeStarts) + crossfadeTime;
  const length = Math.ceil(Math.min(options.duration ?? fadeEnd, fadeEnd) * sampleRate);
  const attenuation = airAbsorption ? getAirAttenuationCoefficients() : undefined;
  return receivers.map((receiver, channel) =>
    renderEarlyChannel(
      reflections,
      channelCount === 2 ? receiver : undefined,
      sampleRate,
      length,
      speedOfSound,
      attenuation,
      fadeStarts[channel],
      crossfadeTime
    )
  );
}

/**
 * Renders a room-only, seeded Eyring tail, silent before mixing time. Each channel uses
 * independent diffuse noise with the same octave-band decay. A spatially uniform diffuse
 * field has no dependence on source or listener position. Listener position is checked in
 * metres for consistency with the room geometry. The tail amplitude uses the mean image
 * density; a sparse specular train can give a different seam level for an individual source.
 */
export function renderSharedLateTail(options: SharedLateTailOptions): Float32Array[] {
  const {
    room,
    listenerPosition,
    sampleRate,
    channelCount = 1,
    speedOfSound = SPEED_OF_SOUND,
    airAbsorption,
    seed = 1,
    crossfadeTime = DEFAULT_CROSSFADE_SECONDS
  } = options;
  const reverberationTimes = estimateReverberationTime(room, {
    formula: 'eyring',
    speedOfSound,
    airAbsorption
  });
  const mixingTime = getMixingTime(room);
  const longestDecay = Math.max(...reverberationTimes);
  const duration =
    options.duration ??
    (longestDecay > 0 ? Math.min(1.2 * longestDecay, 12) : mixingTime + crossfadeTime);
  validateRenderSettings(sampleRate, channelCount, duration, crossfadeTime);
  validateReceiver(listenerPosition, getRoomDimensions(room));
  if (!Number.isSafeInteger(seed)) {
    throw new RangeError('seed must be a safe integer');
  }

  const referencePower = (4 * Math.PI * speedOfSound) / (getRoomVolume(room) * sampleRate);
  const length = Math.ceil(duration * sampleRate);
  const mixingSample = Math.ceil(mixingTime * sampleRate);
  const fadeEndSample = Math.ceil((mixingTime + crossfadeTime) * sampleRate);
  const channels: Float32Array[] = [];
  for (let channel = 0; channel < channelCount; channel++) {
    const output = new Float32Array(length);
    if (mixingSample < length && reverberationTimes.some(time => time > 0)) {
      const {signal} = createDiffuseTail(
        length,
        sampleRate,
        referencePower,
        reverberationTimes,
        fadeEndSample,
        seed + Math.imul(channel, 0x9e3779b9)
      );
      for (let sample = mixingSample; sample < length; sample++) {
        output[sample] =
          signal[sample] * Math.sqrt(getLateWeight(sample / sampleRate, mixingTime, crossfadeTime));
      }
    }
    channels.push(output);
  }
  return channels;
}

/**
 * Computes per-source paths and planar early pressure responses in source order. The default
 * path time bound includes the crossfade window. Convolve each dry stem (or cluster) with its
 * early response and sum those results. Separately sum the dry stems and convolve that sum
 * with the shared late tail, or apply the same tail to each cluster before summing.
 */
export function computeSourceEarlyResponses<SourceId>(
  options: SourceEarlyResponseOptions<SourceId>
): {sourceId: SourceId; reflections: EarlyReflections; impulseResponse: Float32Array[]}[] {
  const {
    room,
    sources,
    listenerPosition,
    sampleRate,
    speedOfSound = SPEED_OF_SOUND,
    channelCount = 1,
    earSpacing = DEFAULT_EAR_SPACING_METRES,
    crossfadeTime = DEFAULT_CROSSFADE_SECONDS,
    mixingTime = getMixingTime(room)
  } = options;
  return sources.map(({sourceId, position}) => {
    const earDelayMargin = channelCount === 2 ? earSpacing / (2 * speedOfSound) : 0;
    const directDelay = getDistance(position, listenerPosition) / speedOfSound;
    const maximumDelay =
      options.maximumDelay ??
      Math.max(mixingTime, directDelay + earDelayMargin + 2 / sampleRate) +
        crossfadeTime +
        earDelayMargin;
    const reflections = computeEarlyReflections({
      ...options,
      sourcePosition: position,
      maximumDelay
    });
    return {
      sourceId,
      reflections,
      impulseResponse: renderEarlyImpulseResponse(reflections, options)
    };
  });
}
