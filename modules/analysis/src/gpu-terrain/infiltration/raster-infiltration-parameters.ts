// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateFiniteNumber} from '../../analysis-core/kernels/gpu-contributor-utils';

export const INFILTRATION_ID = 'raster-infiltration';

/** Caps each four-word per-cell binding at 16 MiB. */
export const GPU_RASTER_INFILTRATION_MAXIMUM_CELL_COUNT = 1_048_576;

/** Bounds the number of local bisection evaluations per cell. */
export const GPU_RASTER_INFILTRATION_MAXIMUM_ITERATIONS = 64;
export const GPU_RASTER_INFILTRATION_DEFAULT_MAXIMUM_ITERATIONS = 32;

/** The standard NRCS TR-55 ratio of initial abstraction to potential retention. */
export const GPU_RASTER_INFILTRATION_DEFAULT_INITIAL_ABSTRACTION_RATIO = 0.2;

// Keep products, divisions and the ponded solve well within the finite float32 range.
export const INFILTRATION_MINIMUM_TIME_STEP = Math.fround(1e-6);
export const INFILTRATION_MAXIMUM_TIME_STEP = 1e8;
export const INFILTRATION_MAXIMUM_RATE = 100;
export const INFILTRATION_MAXIMUM_SUCTION_HEAD = 1e6;
export const INFILTRATION_MAXIMUM_EVENT_DEPTH = 1e12;

export const INFILTRATION_PARAMETER_WORDS = {
  timeStep: 0,
  hydraulicConductivity: 1,
  wettingFrontSuctionHead: 2,
  moistureDeficit: 3,
  curveNumber: 4,
  initialAbstractionRatio: 5
} as const;

export const GPU_RASTER_INFILTRATION_PARAMETER_LENGTH = 6;

export type GPURasterInfiltrationSettings = {
  /** Duration of this rainfall interval in seconds. */
  timeStep: number;
  /** Green-Ampt saturated hydraulic conductivity, in m/s. Required unless bound as a band. */
  hydraulicConductivity?: number;
  /** Green-Ampt wetting-front suction head, in meters. Required unless bound as a band. */
  wettingFrontSuctionHead?: number;
  /** Green-Ampt volumetric moisture deficit in [0, 1]. Required unless bound as a band. */
  moistureDeficit?: number;
  /** SCS curve number in [1, 100]. Required unless bound as a band. */
  curveNumber?: number;
  /** SCS initial abstraction as a fraction of potential retention in [0, 1]. Defaults to 0.2. */
  initialAbstractionRatio?: number;
};

/** Packs writable per-step controls. Omitted soil scalars are encoded as unavailable. */
export function getGPURasterInfiltrationParameterValues(
  settings: GPURasterInfiltrationSettings
): Float32Array<ArrayBuffer> {
  const {
    timeStep,
    hydraulicConductivity,
    wettingFrontSuctionHead,
    moistureDeficit,
    curveNumber,
    initialAbstractionRatio = GPU_RASTER_INFILTRATION_DEFAULT_INITIAL_ABSTRACTION_RATIO
  } = settings;
  validateFiniteNumber(
    INFILTRATION_ID,
    'timeStep',
    timeStep,
    INFILTRATION_MINIMUM_TIME_STEP,
    INFILTRATION_MAXIMUM_TIME_STEP
  );
  const validateSoilScalar = (
    name: string,
    value: number | undefined,
    minimum: number,
    maximum: number
  ) => {
    if (value !== undefined) validateFiniteNumber(INFILTRATION_ID, name, value, minimum, maximum);
  };
  validateSoilScalar('hydraulicConductivity', hydraulicConductivity, 0, INFILTRATION_MAXIMUM_RATE);
  validateSoilScalar(
    'wettingFrontSuctionHead',
    wettingFrontSuctionHead,
    0,
    INFILTRATION_MAXIMUM_SUCTION_HEAD
  );
  validateSoilScalar('moistureDeficit', moistureDeficit, 0, 1);
  validateSoilScalar('curveNumber', curveNumber, 1, 100);
  validateFiniteNumber(INFILTRATION_ID, 'initialAbstractionRatio', initialAbstractionRatio, 0, 1);

  const values = new Float32Array(GPU_RASTER_INFILTRATION_PARAMETER_LENGTH);
  const words = INFILTRATION_PARAMETER_WORDS;
  values[words.timeStep] = timeStep;
  values[words.hydraulicConductivity] = hydraulicConductivity ?? NaN;
  values[words.wettingFrontSuctionHead] = wettingFrontSuctionHead ?? NaN;
  values[words.moistureDeficit] = moistureDeficit ?? NaN;
  values[words.curveNumber] = curveNumber ?? NaN;
  values[words.initialAbstractionRatio] = initialAbstractionRatio;
  return values;
}
