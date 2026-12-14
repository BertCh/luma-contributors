// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Vector3Tuple} from '../modal-analysis/modal-model';
import {
  filterOctaveBand,
  OCTAVE_BAND_CENTER_FREQUENCIES
} from '../signal-processing/octave-band-filter';
import {createDiffuseTail, getLateWeight} from './diffuse-tail';
import {getAirAttenuationCoefficients} from './materials';
import {
  estimateReverberationTime,
  getMeanScattering,
  getMixingTime,
  getRoomSurfaceArea,
  getRoomVolume
} from './reverberation-time';
import {
  type ImpulseResponseOptions,
  type OctaveBandValues,
  type RoomGeometry,
  SPEED_OF_SOUND,
  type SurfaceMaterial
} from './room-types';

/** Upper bound on the automatically selected reflection count per path. Explicit orders can exceed it. */
export const MAXIMUM_DEFAULT_REFLECTION_ORDER = 40;

const DEFAULT_CROSSFADE_SECONDS = 0.02;
const MIXING_CALIBRATION_SECONDS = 0.02;
const DEFAULT_EAR_SPACING_METRES = 0.175;
const MAXIMUM_DEFAULT_DURATION_SECONDS = 12;
const BAND_COUNT = OCTAVE_BAND_CENTER_FREQUENCIES.length;

/** Number of specular hits on each face along a single image-source path. */
export interface ImageSourceReflectionCounts {
  /** Hits on the left face at x = 0. */
  left: number;
  /** Hits on the right face at x = width. */
  right: number;
  /** Hits on the front face at y = 0. */
  front: number;
  /** Hits on the back face at y = depth. */
  back: number;
  /** Hits on the floor at z = 0. */
  floor: number;
  /** Hits on the ceiling at z = height. */
  ceiling: number;
}

/** One propagation path in the shoebox image-source lattice. */
export interface ImageSource {
  /** Mirrored source coordinates in metres. */
  position: Vector3Tuple;
  /** Total number of reflections from the six room surfaces. */
  order: number;
  /** Propagation distance in metres. */
  distance: number;
  /** Arrival time in seconds from source emission. */
  delay: number;
  /** Dimensionless specular pressure gains after absorption and scattering, before distance and air losses. */
  bandGains: OctaveBandValues;
  /** Wall hit counts for the propagation path. */
  reflectionCounts: ImageSourceReflectionCounts;
}

/** A rendered shoebox impulse response and the parameters governing its decay. */
export interface RoomImpulseResponse {
  /** Sample rate in samples per second. */
  sampleRate: number;
  /** Planar pressure samples, with left then right when stereo. */
  channels: Float32Array[];
  /** Total number of enumerated propagation paths across the rendered channels. */
  imageSourceCount: number;
  /** Mixing time in seconds. The diffuse fade allows a reflected-energy window after the direct path. */
  mixingTime: number;
  /** Direct propagation delay to the listener position, in seconds, measured at the centre for stereo. */
  directDelay: number;
  /** Eyring T60 targets in seconds per octave band. */
  reverberationTime: OctaveBandValues;
}

type RoomRenderSettings = {
  speedOfSound: number;
  duration: number;
  maximumReflectionOrder: number;
  mixingTime: number;
  crossfadeTime: number;
  scatteringRate: number;
  reverberationTime: OctaveBandValues;
};

type RoomTailSettings = Pick<
  RoomRenderSettings,
  'mixingTime' | 'crossfadeTime' | 'scatteringRate'
> & {
  directDelay: number;
  referencePower: number;
};

type ImageSourcePath = Omit<ImageSource, 'bandGains'> & {
  absorptionGains: OctaveBandValues;
  specularGain: number;
};

type AxisImage = {
  position: number;
  squaredDistance: number;
  lowerHits: number;
  upperHits: number;
  gains: Float64Array;
  specularGain: number;
};

function validatePosition(position: Vector3Tuple, room: RoomGeometry, field: string): void {
  if (
    !(position[0] > 0 && position[0] < room.width) ||
    !(position[1] > 0 && position[1] < room.depth) ||
    !(position[2] > 0 && position[2] < room.height)
  ) {
    throw new RangeError(`${field} must be strictly inside the room`);
  }
}

function getDirectDistance(source: Vector3Tuple, listener: Vector3Tuple): number {
  return Math.hypot(source[0] - listener[0], source[1] - listener[1], source[2] - listener[2]);
}

function resolveRoomSettings(
  options: ImpulseResponseOptions,
  receivers: readonly Vector3Tuple[]
): RoomRenderSettings {
  const {
    room,
    sampleRate,
    sourcePosition,
    listenerPosition,
    speedOfSound = SPEED_OF_SOUND
  } = options;
  const reverberationTime = estimateReverberationTime(room, {
    formula: 'eyring',
    airAbsorption: options.airAbsorption,
    speedOfSound
  });
  validatePosition(sourcePosition, room, 'sourcePosition');
  validatePosition(listenerPosition, room, 'listenerPosition');
  if (!(sampleRate > 0 && Number.isFinite(sampleRate))) {
    throw new RangeError('sampleRate must be finite and positive in samples per second');
  }
  const nominalMixingTime = getMixingTime(room);
  const mixingTime =
    options.lateReverberation !== false && reverberationTime.some(time => time > 0)
      ? Math.max(
          nominalMixingTime,
          ...receivers.map(
            receiver =>
              getDirectDistance(sourcePosition, receiver) / speedOfSound +
              2 / sampleRate +
              MIXING_CALIBRATION_SECONDS
          )
        )
      : nominalMixingTime;
  // With mean free path 4V/S, convert (1 - scattering) per reflection to exp(-rate × seconds).
  const meanScattering = getMeanScattering(room);
  const reflectionsPerSecond =
    (speedOfSound * getRoomSurfaceArea(room)) / (4 * getRoomVolume(room));
  const scatteringRate = -Math.log1p(-meanScattering) * reflectionsPerSecond;
  const crossfadeTime = options.crossfadeTime ?? DEFAULT_CROSSFADE_SECONDS;
  if (!(crossfadeTime >= 0 && Number.isFinite(crossfadeTime))) {
    throw new RangeError('crossfadeTime must be finite and non-negative in seconds');
  }
  const maximumReflectionOrder =
    options.maximumReflectionOrder ??
    Math.min(
      MAXIMUM_DEFAULT_REFLECTION_ORDER,
      Math.ceil(
        (speedOfSound * (mixingTime + crossfadeTime)) /
          Math.min(room.width, room.depth, room.height)
      ) + 1
    );
  if (!(Number.isSafeInteger(maximumReflectionOrder) && maximumReflectionOrder >= 0)) {
    throw new RangeError('maximumReflectionOrder must be a non-negative safe integer');
  }
  const maximumDecayTime = Math.max(...reverberationTime);
  // Perfect absorption eliminates the diffuse tail. Keep a response long enough for the direct path.
  const defaultDuration =
    maximumDecayTime === 0
      ? Math.max(...receivers.map(receiver => getDirectDistance(sourcePosition, receiver))) /
          speedOfSound +
        2 / sampleRate
      : Math.min(1.2 * maximumDecayTime, MAXIMUM_DEFAULT_DURATION_SECONDS);
  const duration = options.duration ?? defaultDuration;
  if (!(duration >= 0 && Number.isFinite(duration))) {
    throw new RangeError('duration must be finite and non-negative in seconds');
  }
  return {
    speedOfSound,
    duration,
    maximumReflectionOrder,
    mixingTime,
    crossfadeTime,
    scatteringRate,
    reverberationTime
  };
}

function enumerateAxisImages(
  source: number,
  listener: number,
  dimension: number,
  lowerMaterial: SurfaceMaterial,
  upperMaterial: SurfaceMaterial,
  axisLimit: number
): AxisImage[] {
  const images: AxisImage[] = [];
  for (let signedOrder = -axisLimit; signedOrder <= axisLimit; signedOrder++) {
    // Allen and Berkley (1979), x' = 2 n L + (-1)^u x. Signed order encodes n and u.
    const cell = Math.ceil(signedOrder / 2);
    const reflected = Math.abs(signedOrder % 2);
    const position = 2 * cell * dimension + (reflected ? -source : source);
    const lowerHits = Math.abs(cell - reflected);
    const upperHits = Math.abs(cell);
    const gains = new Float64Array(BAND_COUNT);
    for (let band = 0; band < BAND_COUNT; band++) {
      gains[band] =
        (1 - lowerMaterial.absorption[band]) ** (lowerHits / 2) *
        (1 - upperMaterial.absorption[band]) ** (upperHits / 2);
    }
    images.push({
      position,
      squaredDistance: (position - listener) ** 2,
      lowerHits,
      upperHits,
      gains,
      specularGain:
        (1 - (lowerMaterial.scattering ?? 0)) ** (lowerHits / 2) *
        (1 - (upperMaterial.scattering ?? 0)) ** (upperHits / 2)
    });
  }
  return images;
}

function enumerateImageSources(
  room: RoomGeometry,
  source: Vector3Tuple,
  listener: Vector3Tuple,
  {maximumReflectionOrder, speedOfSound, duration}: RoomRenderSettings
): ImageSourcePath[] {
  const {width, depth, height, surfaces} = room;
  const distanceLimit = duration * speedOfSound;
  // An order-r path on one axis must cross at least r - 1 full room lengths on that axis.
  const widthLimit = Math.min(maximumReflectionOrder, Math.floor(distanceLimit / width) + 1);
  const depthLimit = Math.min(maximumReflectionOrder, Math.floor(distanceLimit / depth) + 1);
  const heightLimit = Math.min(maximumReflectionOrder, Math.floor(distanceLimit / height) + 1);
  const widthImages = enumerateAxisImages(
    source[0],
    listener[0],
    width,
    surfaces.left,
    surfaces.right,
    widthLimit
  );
  const depthImages = enumerateAxisImages(
    source[1],
    listener[1],
    depth,
    surfaces.front,
    surfaces.back,
    depthLimit
  );
  const heightImages = enumerateAxisImages(
    source[2],
    listener[2],
    height,
    surfaces.floor,
    surfaces.ceiling,
    heightLimit
  );
  const squaredDistanceLimit = distanceLimit ** 2;
  const images: ImageSourcePath[] = [];
  for (let widthOrder = -widthLimit; widthOrder <= widthLimit; widthOrder++) {
    const widthImage = widthImages[widthOrder + widthLimit];
    if (widthImage.squaredDistance > squaredDistanceLimit) {
      continue;
    }
    const depthBound = Math.min(depthLimit, maximumReflectionOrder - Math.abs(widthOrder));
    for (let depthOrder = -depthBound; depthOrder <= depthBound; depthOrder++) {
      const depthImage = depthImages[depthOrder + depthLimit];
      const planarSquaredDistance = widthImage.squaredDistance + depthImage.squaredDistance;
      if (planarSquaredDistance > squaredDistanceLimit) {
        continue;
      }
      const planarOrder = Math.abs(widthOrder) + Math.abs(depthOrder);
      const heightBound = Math.min(heightLimit, maximumReflectionOrder - planarOrder);
      for (let heightOrder = -heightBound; heightOrder <= heightBound; heightOrder++) {
        const heightImage = heightImages[heightOrder + heightLimit];
        const squaredDistance = planarSquaredDistance + heightImage.squaredDistance;
        if (squaredDistance > squaredDistanceLimit) {
          continue;
        }
        const distance = Math.sqrt(squaredDistance);
        const absorptionGains: [number, number, number, number, number, number] = [
          0, 0, 0, 0, 0, 0
        ];
        for (let band = 0; band < BAND_COUNT; band++) {
          absorptionGains[band] =
            widthImage.gains[band] * depthImage.gains[band] * heightImage.gains[band];
        }
        images.push({
          position: [widthImage.position, depthImage.position, heightImage.position],
          order: planarOrder + Math.abs(heightOrder),
          distance,
          delay: distance / speedOfSound,
          absorptionGains,
          specularGain:
            widthImage.specularGain * depthImage.specularGain * heightImage.specularGain,
          reflectionCounts: {
            left: widthImage.lowerHits,
            right: widthImage.upperHits,
            front: depthImage.lowerHits,
            back: depthImage.upperHits,
            floor: heightImage.lowerHits,
            ceiling: heightImage.upperHits
          }
        });
      }
    }
  }
  return images;
}

/**
 * Enumerates image sources within the reflection order and duration limits, including the order-zero
 * direct path. Uses the provided listener position as a single receiver. Room axes are width (x),
 * depth (y), and height (z), with the left/front/floor faces at zero.
 */
export function computeImageSources(options: ImpulseResponseOptions): ImageSource[] {
  const settings = resolveRoomSettings({...options, lateReverberation: false}, [
    options.listenerPosition
  ]);
  return enumerateImageSources(
    options.room,
    options.sourcePosition,
    options.listenerPosition,
    settings
  ).map(({absorptionGains, specularGain, ...image}) => {
    const [lowest, low, lowMid, mid, highMid, highest] = absorptionGains;
    return {
      ...image,
      bandGains: [
        lowest * specularGain,
        low * specularGain,
        lowMid * specularGain,
        mid * specularGain,
        highMid * specularGain,
        highest * specularGain
      ]
    };
  });
}

function depositImageSources(
  images: ImageSourcePath[],
  sampleRate: number,
  length: number,
  band: number,
  airAttenuation: number
): Float64Array {
  const signal = new Float64Array(length);
  for (let index = 0; index < images.length; index++) {
    const image = images[index];
    const position = image.delay * sampleRate;
    const sample = Math.floor(position);
    if (sample >= length) {
      continue;
    }
    const fraction = position - sample;
    const gain = image.absorptionGains[band] * image.specularGain;
    const pressure = (gain * Math.exp((-airAttenuation * image.distance) / 2)) / image.distance;
    signal[sample] += pressure * (1 - fraction);
    if (sample + 1 < length) {
      signal[sample + 1] += pressure * fraction;
    }
  }
  return signal;
}

function getMeanSquare(signal: Float64Array, startSample: number, endSample: number): number {
  let energy = 0;
  for (let sample = startSample; sample < endSample; sample++) {
    energy += signal[sample] ** 2;
  }
  return endSample > startSample ? energy / (endSample - startSample) : 0;
}

function getDiffusePressureWeight(
  sample: number,
  directSample: number,
  scatteringPerSample: number
): number {
  return sample > directSample
    ? Math.sqrt(-Math.expm1(-scatteringPerSample * (sample - directSample)))
    : 0;
}

function addLateReverberation(
  early: Float64Array,
  sampleRate: number,
  reverberationTimes: OctaveBandValues,
  {directDelay, mixingTime, crossfadeTime, scatteringRate, referencePower}: RoomTailSettings,
  seed: number
): void {
  const directSample = directDelay * sampleRate;
  const mixingSample = Math.ceil(mixingTime * sampleRate);
  const fadeEndSample = Math.ceil((mixingTime + crossfadeTime) * sampleRate);
  const firstDiffuseSample = scatteringRate > 0 ? Math.ceil(directSample) : mixingSample;
  if (firstDiffuseSample >= early.length) return;

  const {signal: diffuse, getMeanPower} = createDiffuseTail(
    early.length,
    sampleRate,
    referencePower,
    reverberationTimes,
    fadeEndSample,
    seed
  );
  const scatteringPerSample = scatteringRate / sampleRate;
  for (let sample = firstDiffuseSample; sample < Math.min(mixingSample, early.length); sample++) {
    early[sample] +=
      diffuse[sample] * getDiffusePressureWeight(sample, directSample, scatteringPerSample);
  }

  const calibrationLength = Math.ceil(MIXING_CALIBRATION_SECONDS * sampleRate);
  const earlyStart = Math.max(Math.ceil(directSample) + 2, mixingSample - calibrationLength);
  const lateEnd = Math.min(early.length, fadeEndSample + calibrationLength);
  let seamGain = 1;
  if (earlyStart < mixingSample && fadeEndSample < lateEnd) {
    const earlyPower = getMeanSquare(early, earlyStart, mixingSample);
    const latePower = getMeanSquare(diffuse, fadeEndSample, lateEnd);
    const predictedEarly = getMeanPower(earlyStart / sampleRate, mixingSample / sampleRate);
    const predictedLate = getMeanPower(fadeEndSample / sampleRate, lateEnd / sampleRate);
    if (earlyPower > 0 && latePower > 0 && predictedEarly > 0) {
      seamGain = Math.sqrt((earlyPower / latePower) * (predictedLate / predictedEarly));
    }
  }
  for (let sample = mixingSample; sample < early.length; sample++) {
    const lateWeight = getLateWeight(sample / sampleRate, mixingTime, crossfadeTime);
    const earlyDiffuse = getDiffusePressureWeight(sample, directSample, scatteringPerSample);
    // Calibrate only the transition, then return smoothly to the absolute diffuse-field
    // level. Mix incoherent specular and diffuse contributions by power.
    const settled = getLateWeight((sample - lateEnd) / sampleRate, 0, MIXING_CALIBRATION_SECONDS);
    const gain = seamGain + (1 - seamGain) * settled;
    const diffuseWeight = Math.sqrt((1 - lateWeight) * earlyDiffuse ** 2 + lateWeight * gain ** 2);
    early[sample] = early[sample] * Math.sqrt(1 - lateWeight) + diffuse[sample] * diffuseWeight;
  }
}

function hasUniformBandGains({absorptionGains, specularGain}: ImageSourcePath): boolean {
  for (let band = 1; band < absorptionGains.length; band++) {
    if (absorptionGains[band] * specularGain !== absorptionGains[0] * specularGain) {
      return false;
    }
  }
  return true;
}

function renderRoomChannel(
  images: ImageSourcePath[],
  sampleRate: number,
  length: number,
  airAttenuation: OctaveBandValues | undefined,
  reverberationTime: OctaveBandValues,
  tailSettings: RoomTailSettings,
  seed: number,
  lateReverberation: boolean
): Float32Array {
  let output: Float64Array;
  if (!airAttenuation && images.every(hasUniformBandGains)) {
    // Identical input trains reconstruct the broadband train, including exact zeros between arrivals.
    output = depositImageSources(images, sampleRate, length, 0, 0);
  } else {
    output = new Float64Array(length);
    for (let band = 0; band < BAND_COUNT; band++) {
      const train = depositImageSources(
        images,
        sampleRate,
        length,
        band,
        airAttenuation?.[band] ?? 0
      );
      const filtered = filterOctaveBand(train, sampleRate, band);
      for (let sample = 0; sample < output.length; sample++) {
        output[sample] += filtered[sample];
      }
    }
  }
  if (lateReverberation && reverberationTime.some(time => time > 0)) {
    addLateReverberation(output, sampleRate, reverberationTime, tailSettings, seed);
  }
  return Float32Array.from(output);
}

/**
 * Renders an offline shoebox impulse response with linearly interpolated image arrivals and
 * an optional diffuse tail. Pressure uses a reference amplitude of one at one metre before losses.
 * The default duration is 1.2 times the longest Eyring T60, capped at 12 seconds. A perfectly
 * absorbing room defaults to the direct arrival plus two samples. Arrivals are truncated at the
 * output boundary. Source and receiver positions must be distinct.
 *
 * When materials change in an interactive showcase, regenerate the impulse response in a
 * Worker and crossfade the old and new convolvers over roughly 50–100 ms.
 */
export function computeImpulseResponse(options: ImpulseResponseOptions): RoomImpulseResponse {
  const {
    room,
    sourcePosition,
    listenerPosition,
    sampleRate,
    channelCount = 1,
    earSpacing = DEFAULT_EAR_SPACING_METRES,
    listenerAzimuth = 0,
    seed = 1,
    lateReverberation = true
  } = options;
  if (channelCount !== 1 && channelCount !== 2) {
    throw new RangeError('channelCount must be 1 or 2');
  }
  if (!(earSpacing >= 0 && Number.isFinite(earSpacing))) {
    throw new RangeError('earSpacing must be finite and non-negative in metres');
  }
  if (!Number.isFinite(listenerAzimuth)) {
    throw new RangeError('listenerAzimuth must be finite in radians');
  }
  if (!Number.isSafeInteger(seed)) {
    throw new RangeError('seed must be a safe integer');
  }

  const earOffsetWidth = (earSpacing / 2) * Math.cos(listenerAzimuth);
  const earOffsetDepth = (earSpacing / 2) * Math.sin(listenerAzimuth);
  const receivers: Vector3Tuple[] =
    channelCount === 1
      ? [listenerPosition]
      : [
          [
            listenerPosition[0] - earOffsetWidth,
            listenerPosition[1] - earOffsetDepth,
            listenerPosition[2]
          ],
          [
            listenerPosition[0] + earOffsetWidth,
            listenerPosition[1] + earOffsetDepth,
            listenerPosition[2]
          ]
        ];
  const settings = resolveRoomSettings(options, receivers);
  const {reverberationTime, mixingTime, speedOfSound, duration, crossfadeTime, scatteringRate} =
    settings;
  const attenuation = options.airAbsorption ? getAirAttenuationCoefficients() : undefined;
  const directDelay = getDirectDistance(sourcePosition, listenerPosition) / speedOfSound;
  const length = Math.ceil(duration * sampleRate);
  const channels: Float32Array[] = [];
  const referencePower = (4 * Math.PI * speedOfSound) / (getRoomVolume(room) * sampleRate);
  let imageSourceCount = 0;
  for (let channel = 0; channel < receivers.length; channel++) {
    const receiver = receivers[channel];
    validatePosition(receiver, room, 'listenerPosition (ear position)');
    const earDistance = getDirectDistance(sourcePosition, receiver);
    if (earDistance === 0) {
      throw new RangeError('sourcePosition must differ from the listenerPosition at each receiver');
    }
    const images = enumerateImageSources(room, sourcePosition, receiver, settings);
    imageSourceCount += images.length;
    channels.push(
      renderRoomChannel(
        images,
        sampleRate,
        length,
        attenuation,
        reverberationTime,
        {
          directDelay: earDistance / speedOfSound,
          mixingTime,
          crossfadeTime,
          scatteringRate,
          referencePower
        },
        seed + Math.imul(channel, 0x9e3779b9),
        lateReverberation
      )
    );
  }
  return {sampleRate, channels, imageSourceCount, mixingTime, directDelay, reverberationTime};
}
