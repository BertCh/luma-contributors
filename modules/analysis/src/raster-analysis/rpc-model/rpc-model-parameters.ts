// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  validateFiniteNumber,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';

/** Ground coordinates are longitude and latitude in degrees, then ellipsoidal height in meters. */
export type RPC00BGround = readonly [longitude: number, latitude: number, height: number];

/** Image coordinates are line (row) followed by sample (column). */
export type RPC00BLineSample = readonly [line: number, sample: number];

/** Ground coordinates with the RPC ground offsets removed and each axis divided by its scale. */
export type RPC00BNormalizedGround = readonly [longitude: number, latitude: number, height: number];

/** Caller-decoded RPC00B metadata. All offsets and scales refer to the same camera. */
export type RPC00BModel = {
  groundOffset: RPC00BGround;
  groundScale: RPC00BGround;
  /** Pixel-center offsets as stored in LINE_OFF and SAMP_OFF. */
  imageOffset: RPC00BLineSample;
  imageScale: RPC00BLineSample;
  lineNumerator: ArrayLike<number>;
  lineDenominator: ArrayLike<number>;
  sampleNumerator: ArrayLike<number>;
  sampleDenominator: ArrayLike<number>;
};

export type RPC00BForwardOptions = {
  /** Full-image integer indices of the first tile pixel, in line/sample order. Defaults to [0, 0]. */
  imageOrigin?: RPC00BLineSample;
  /** 'point' gives pixel-center indices. 'area' gives GDAL's pixel-corner coordinates. */
  pixelInterpretation?: 'point' | 'area';
  /**
   * An axis fails when |denominator| <= tolerance * sum(abs(denominator terms)).
   * Defaults to 1e-6. The GPU also rejects denominators within its float32 roundoff bound,
   * even when the requested tolerance is zero.
   */
  denominatorTolerance?: number;
};

export const RPC00B_FORWARD_ID = 'rpc00b-forward';

/** Each row gives the powers of normalized longitude, latitude and height in RPC00B order. */
export const RPC00B_TERM_EXPONENTS = [
  [0, 0, 0],
  [1, 0, 0],
  [0, 1, 0],
  [0, 0, 1],
  [1, 1, 0],
  [1, 0, 1],
  [0, 1, 1],
  [2, 0, 0],
  [0, 2, 0],
  [0, 0, 2],
  [1, 1, 1],
  [3, 0, 0],
  [1, 2, 0],
  [1, 0, 2],
  [2, 1, 0],
  [0, 3, 0],
  [0, 1, 2],
  [2, 0, 1],
  [0, 2, 1],
  [0, 0, 3]
] as const;

export const RPC00B_COEFFICIENT_COUNT = RPC00B_TERM_EXPONENTS.length;
export const RPC00B_TOLERANCE_INDEX = 4 * RPC00B_COEFFICIENT_COUNT;
export const RPC00B_NUMERATOR_RESIDUAL_INDEX = RPC00B_TOLERANCE_INDEX + 1;
/** Four coefficient blocks, the relative tolerance, then two numerator residual blocks. */
export const GPU_RPC00B_PARAMETER_LENGTH =
  RPC00B_NUMERATOR_RESIDUAL_INDEX + 2 * RPC00B_COEFFICIENT_COUNT;

const GROUND_COMPONENT_COUNT = 3;
const IMAGE_COMPONENT_COUNT = 2;
const DEFAULT_DENOMINATOR_TOLERANCE = 1e-6;

function snapshotRPC00BValues(
  name: string,
  values: ArrayLike<number>,
  length: number,
  requirement: 'finite' | 'positive' | 'integer'
): number[] {
  validateRequirement(
    RPC00B_FORWARD_ID,
    values?.length === length,
    `${name} must contain exactly ${length} values`
  );
  const snapshot = Array.from({length}, (_, index) => values[index]);
  const acceptedValue =
    requirement === 'positive'
      ? 'finite and greater than zero'
      : requirement === 'integer'
        ? 'a safe integer'
        : 'finite';
  snapshot.forEach((value, index) => {
    validateRequirement(
      RPC00B_FORWARD_ID,
      requirement === 'integer'
        ? Number.isSafeInteger(value)
        : Number.isFinite(value) && (requirement !== 'positive' || value > 0),
      `${name}[${index}] must be ${acceptedValue}`
    );
  });
  return snapshot;
}

export function snapshotRPC00BModel(model: RPC00BModel) {
  validateRequirement(
    RPC00B_FORWARD_ID,
    model !== null && typeof model === 'object',
    'model must be an RPC00B model'
  );
  const [longitudeOffset, latitudeOffset, heightOffset] = snapshotRPC00BValues(
    'groundOffset',
    model.groundOffset,
    GROUND_COMPONENT_COUNT,
    'finite'
  );
  const [longitudeScale, latitudeScale, heightScale] = snapshotRPC00BValues(
    'groundScale',
    model.groundScale,
    GROUND_COMPONENT_COUNT,
    'positive'
  );
  const snapshot = {
    groundOffset: [longitudeOffset, latitudeOffset, heightOffset] as const,
    groundScale: [longitudeScale, latitudeScale, heightScale] as const,
    imageOffset: snapshotRPC00BValues(
      'imageOffset',
      model.imageOffset,
      IMAGE_COMPONENT_COUNT,
      'finite'
    ),
    imageScale: snapshotRPC00BValues(
      'imageScale',
      model.imageScale,
      IMAGE_COMPONENT_COUNT,
      'positive'
    ),
    lineNumerator: snapshotRPC00BValues(
      'lineNumerator',
      model.lineNumerator,
      RPC00B_COEFFICIENT_COUNT,
      'finite'
    ),
    lineDenominator: snapshotRPC00BValues(
      'lineDenominator',
      model.lineDenominator,
      RPC00B_COEFFICIENT_COUNT,
      'finite'
    ),
    sampleNumerator: snapshotRPC00BValues(
      'sampleNumerator',
      model.sampleNumerator,
      RPC00B_COEFFICIENT_COUNT,
      'finite'
    ),
    sampleDenominator: snapshotRPC00BValues(
      'sampleDenominator',
      model.sampleDenominator,
      RPC00B_COEFFICIENT_COUNT,
      'finite'
    )
  };
  for (const name of ['lineDenominator', 'sampleDenominator'] as const) {
    validateRequirement(
      RPC00B_FORWARD_ID,
      snapshot[name].some(value => value !== 0),
      `${name} must contain at least one nonzero coefficient`
    );
  }
  return snapshot;
}

export function snapshotRPC00BOptions(options: RPC00BForwardOptions) {
  const imageOrigin = snapshotRPC00BValues(
    'imageOrigin',
    options.imageOrigin ?? [0, 0],
    IMAGE_COMPONENT_COUNT,
    'integer'
  );
  const pixelInterpretation = options.pixelInterpretation ?? 'point';
  validateRequirement(
    RPC00B_FORWARD_ID,
    pixelInterpretation === 'point' || pixelInterpretation === 'area',
    'pixelInterpretation must be point (pixel centers) or area (pixel corners)'
  );
  const denominatorTolerance = options.denominatorTolerance ?? DEFAULT_DENOMINATOR_TOLERANCE;
  validateRequirement(
    RPC00B_FORWARD_ID,
    Number.isFinite(denominatorTolerance) && denominatorTolerance >= 0 && denominatorTolerance < 1,
    'denominatorTolerance must be finite in [0, 1)'
  );
  return {imageOrigin, pixelShift: pixelInterpretation === 'area' ? 0.5 : 0, denominatorTolerance};
}

/** @internal Compute the tile-relative offset from validated line/sample offsets and origins. */
export function getRPC00BLocalImageOffset(
  imageOffset: readonly number[],
  imageOrigin: readonly number[],
  pixelShift = 0
): RPC00BLineSample {
  return [
    imageOffset[0] - imageOrigin[0] + pixelShift,
    imageOffset[1] - imageOrigin[1] + pixelShift
  ];
}

/**
 * Normalize an ellipsoidal ground point in binary64 before uploading float32 normalized values.
 * Supply the normalization from a validated model. Like GDAL, correct longitude differences
 * outside [-270, 270] by a single turn for conventional antimeridian representations.
 */
export function normalizeRPC00BGround(
  model: Pick<RPC00BModel, 'groundOffset' | 'groundScale'>,
  ground: RPC00BGround
): RPC00BNormalizedGround {
  let longitudeDifference = ground[0] - model.groundOffset[0];
  if (longitudeDifference < -270) longitudeDifference += 360;
  else if (longitudeDifference > 270) longitudeDifference -= 360;
  return [
    longitudeDifference / model.groundScale[0],
    (ground[1] - model.groundOffset[1]) / model.groundScale[1],
    (ground[2] - model.groundOffset[2]) / model.groundScale[2]
  ];
}

/**
 * Pack local float32 RPC parameters for one image tile. For each axis, the packed numerator is
 * scale * numerator + (offset - origin + pixelShift) * denominator, formed in binary64.
 * Both polynomials use the same power-of-two divisor. The local numerator also stores each
 * coefficient's float32 rounding residual, evaluated separately from the rounded coefficients.
 */
export function getGPURPC00BParameterValues(
  model: RPC00BModel,
  options: RPC00BForwardOptions = {}
): Float32Array {
  return packRPC00BLocalParameterValues(snapshotRPC00BModel(model), snapshotRPC00BOptions(options));
}

/** Packs validated RPC metadata, optionally rebasing the output to sample centers. @internal */
export function packRPC00BLocalParameterValues(
  camera: ReturnType<typeof snapshotRPC00BModel>,
  {imageOrigin, pixelShift, denominatorTolerance}: ReturnType<typeof snapshotRPC00BOptions>,
  outputOrigin = 0
): Float32Array {
  const localImageOffset = getRPC00BLocalImageOffset(
    camera.imageOffset,
    imageOrigin,
    pixelShift - outputOrigin
  );
  const packedTolerance = Math.fround(denominatorTolerance);
  validateRequirement(
    RPC00B_FORWARD_ID,
    packedTolerance < 1 && (denominatorTolerance === 0 || packedTolerance > 0),
    'denominatorTolerance must round to zero only for zero input, or to a float32 in (0, 1)'
  );
  const values = new Float32Array(GPU_RPC00B_PARAMETER_LENGTH);
  const axes = [
    ['line', camera.lineNumerator, camera.lineDenominator],
    ['sample', camera.sampleNumerator, camera.sampleDenominator]
  ] as const;
  axes.forEach(([name, numerator, denominator], axis) => {
    const denominatorMagnitude = Math.max(...denominator.map(Math.abs));
    // Keep the largest denominator coefficient near one. Cap the exponent because log2
    // can round the largest finite binary64 magnitudes up to 1024.
    const denominatorScale = 2 ** Math.min(1023, Math.floor(Math.log2(denominatorMagnitude)));
    const offset = localImageOffset[axis];
    const numeratorStart = axis * 2 * RPC00B_COEFFICIENT_COUNT;
    const residualStart = RPC00B_NUMERATOR_RESIDUAL_INDEX + axis * RPC00B_COEFFICIENT_COUNT;
    for (let termIndex = 0; termIndex < RPC00B_COEFFICIENT_COUNT; termIndex++) {
      const denominatorCoefficient = denominator[termIndex] / denominatorScale;
      const numeratorCoefficient =
        (numerator[termIndex] / denominatorScale) * camera.imageScale[axis] +
        offset * denominatorCoefficient;
      validateFiniteNumber(
        RPC00B_FORWARD_ID,
        `${name} local numerator coefficient[${termIndex}]`,
        numeratorCoefficient
      );
      const roundedNumerator = Math.fround(numeratorCoefficient);
      values[numeratorStart + termIndex] = roundedNumerator;
      values[numeratorStart + RPC00B_COEFFICIENT_COUNT + termIndex] = denominatorCoefficient;
      values[residualStart + termIndex] = numeratorCoefficient - roundedNumerator;
    }
  });
  values[RPC00B_TOLERANCE_INDEX] = packedTolerance;
  return values;
}
