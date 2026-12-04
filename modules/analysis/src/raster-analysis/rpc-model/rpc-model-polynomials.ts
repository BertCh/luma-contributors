// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {RPC00B_TERM_EXPONENTS} from './rpc-model-parameters';

/** One monomial and its derivatives in normalized longitude and latitude. */
type RPC00BBasisTerm = readonly [value: number, longitudeSlope: number, latitudeSlope: number];

export function evaluateRPC00BBasis(
  longitude: number,
  latitude: number,
  height: number
): RPC00BBasisTerm[] {
  const longitudePowers = [1, longitude, longitude * longitude, longitude ** 3];
  const latitudePowers = [1, latitude, latitude * latitude, latitude ** 3];
  const heightPowers = [1, height, height * height, height ** 3];
  return RPC00B_TERM_EXPONENTS.map<RPC00BBasisTerm>(
    ([longitudePower, latitudePower, heightPower]) => {
      const heightTerm = heightPowers[heightPower];
      const value = longitudePowers[longitudePower] * latitudePowers[latitudePower] * heightTerm;
      const longitudeSlope =
        longitudePower === 0
          ? 0
          : longitudePower *
            longitudePowers[longitudePower - 1] *
            latitudePowers[latitudePower] *
            heightTerm;
      const latitudeSlope =
        latitudePower === 0
          ? 0
          : latitudePower *
            longitudePowers[longitudePower] *
            latitudePowers[latitudePower - 1] *
            heightTerm;
      return [value, longitudeSlope, latitudeSlope];
    }
  );
}

/** Evaluates an image coordinate and its Jacobian row, in pixels per normalized ground unit. */
export function evaluateRPCAxis(
  basis: readonly RPC00BBasisTerm[],
  numeratorCoefficients: readonly number[],
  denominatorCoefficients: readonly number[],
  denominatorTolerance: number,
  imageScale: number,
  localImageOffset: number
): {value: number; longitudeSlope: number; latitudeSlope: number} | undefined {
  let numerator = 0;
  let denominator = 0;
  let denominatorMagnitude = 0;
  let numeratorLongitudeSlope = 0;
  let numeratorLatitudeSlope = 0;
  let denominatorLongitudeSlope = 0;
  let denominatorLatitudeSlope = 0;
  for (let termIndex = 0; termIndex < basis.length; termIndex++) {
    const [value, longitudeSlope, latitudeSlope] = basis[termIndex];
    const numeratorCoefficient = numeratorCoefficients[termIndex];
    const denominatorCoefficient = denominatorCoefficients[termIndex];
    if (numeratorCoefficient !== 0) {
      numerator += numeratorCoefficient * value;
      numeratorLongitudeSlope += numeratorCoefficient * longitudeSlope;
      numeratorLatitudeSlope += numeratorCoefficient * latitudeSlope;
    }
    if (denominatorCoefficient !== 0) {
      const denominatorTerm = denominatorCoefficient * value;
      denominator += denominatorTerm;
      denominatorMagnitude += Math.abs(denominatorTerm);
      denominatorLongitudeSlope += denominatorCoefficient * longitudeSlope;
      denominatorLatitudeSlope += denominatorCoefficient * latitudeSlope;
    }
  }
  if (
    !Number.isFinite(numerator) ||
    !Number.isFinite(denominatorMagnitude) ||
    !(Math.abs(denominator) > denominatorTolerance * denominatorMagnitude)
  ) {
    return undefined;
  }
  const ratio = numerator / denominator;
  const value = ratio * imageScale + localImageOffset;
  if (!Number.isFinite(value)) return undefined;
  // (N / D)' = (N' - (N / D) * D') / D. The local image offset is constant.
  return {
    value,
    longitudeSlope:
      ((numeratorLongitudeSlope - ratio * denominatorLongitudeSlope) / denominator) * imageScale,
    latitudeSlope:
      ((numeratorLatitudeSlope - ratio * denominatorLatitudeSlope) / denominator) * imageScale
  };
}
