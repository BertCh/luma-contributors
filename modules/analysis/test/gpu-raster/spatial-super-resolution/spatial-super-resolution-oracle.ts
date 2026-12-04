// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export const CONSTANT_FIELD = Array<number>(9).fill(7.25);
export const LINEAR_RAMP = [4, 7, 10, -2, 1, 4, -8, -5, -2];
export const CENTER_IMPULSE = [0, 0, 0, 0, 12, 0, 0, 0, 0];
export const PHASE_COEFFICIENTS = [0, -0.5, 0, 0, 1, 0, 0, -1];
export const DISTINCT_PHASE_COEFFICIENTS = [-1, -0.75, -0.5, -0.25, 0.25, 0.5, 0.75, 1];

/**
 * Evaluates a separable tensor-product tent in source-center coordinates, then calculates
 * the residual from the centered second differences in float64. The result rounds to float32.
 */
export function computeSpatialSuperResolutionOracle({
  width,
  height,
  values,
  coefficients,
  maximumAbsoluteResidual,
  validity,
  noDataValue,
  pixelInterpretation = 'area'
}: {
  width: number;
  height: number;
  values: ArrayLike<number>;
  coefficients: ArrayLike<number>;
  maximumAbsoluteResidual: number;
  validity?: ArrayLike<number>;
  noDataValue?: number;
  pixelInterpretation?: 'area' | 'point';
}) {
  const point = pixelInterpretation === 'point';
  const outputWidth = point ? 3 * (width - 1) + 1 : 3 * width;
  const outputHeight = point ? 3 * (height - 1) + 1 : 3 * height;
  const sourceValues = values instanceof Float32Array ? values : Float32Array.from(values);
  const sourceWords = new Uint32Array(
    sourceValues.buffer,
    sourceValues.byteOffset,
    sourceValues.length
  );
  const outputValues = new Float32Array(outputWidth * outputHeight).fill(NaN);
  const outputWords = new Uint32Array(outputValues.buffer);
  const outputValidity = new Uint32Array(outputValues.length);
  const synthesized = new Uint32Array(outputValues.length);
  const gains = Float32Array.from(coefficients);
  const residualLimit = Math.fround(maximumAbsoluteResidual);
  const smallestNormal = 2 ** -126;
  const settingsUsable =
    gains.length === 8 &&
    gains.every(
      value => value === 0 || (Math.abs(value) >= smallestNormal && Math.abs(value) <= 1)
    ) &&
    Number.isFinite(residualLimit) &&
    (residualLimit === 0 || residualLimit >= smallestNormal);
  const read = (column: number, row: number) => {
    if (column < 0 || row < 0 || column >= width || row >= height) return NaN;
    const sourceIndex = row * width + column;
    const value = sourceValues[sourceIndex];
    return Number.isFinite(value) &&
      (validity?.[sourceIndex] ?? 1) !== 0 &&
      (noDataValue === undefined || value !== Math.fround(noDataValue))
      ? value
      : NaN;
  };
  for (let row = 0; row < outputHeight; row++) {
    for (let column = 0; column < outputWidth; column++) {
      const rawColumn = (column - Number(!point)) / 3;
      const rawRow = (row - Number(!point)) / 3;
      const nearestColumn = Math.round(rawColumn);
      const nearestRow = Math.round(rawRow);
      const center = read(nearestColumn, nearestRow);
      const outputIndex = row * outputWidth + column;
      if (Number.isInteger(rawColumn) && Number.isInteger(rawRow)) {
        outputWords[outputIndex] = sourceWords[nearestRow * width + nearestColumn];
        outputValidity[outputIndex] = Number(Number.isFinite(center));
        continue;
      }
      if (!settingsUsable) continue;
      const sourceColumn = Math.max(0, Math.min(width - 1, rawColumn));
      const sourceRow = Math.max(0, Math.min(height - 1, rawRow));
      let base = 0;
      for (let tapRow = Math.floor(sourceRow); tapRow <= Math.ceil(sourceRow); tapRow++) {
        for (
          let tapColumn = Math.floor(sourceColumn);
          tapColumn <= Math.ceil(sourceColumn);
          tapColumn++
        ) {
          const weight =
            (1 - Math.abs(tapColumn - sourceColumn)) * (1 - Math.abs(tapRow - sourceRow));
          base += weight * read(tapColumn, tapRow);
        }
      }
      if (Number.isNaN(base)) continue;
      const phaseColumn = 1 + Math.round(3 * (rawColumn - nearestColumn));
      const phaseRow = 1 + Math.round(3 * (rawRow - nearestRow));
      const phase = phaseRow * 3 + phaseColumn;
      const gain = gains[phase > 4 ? phase - 1 : phase];
      const secondDifference = (before: number, after: number) =>
        Number.isFinite(before) && Number.isFinite(after) ? before + after - 2 * center : 0;
      const curvature =
        (secondDifference(
          read(nearestColumn - 1, nearestRow),
          read(nearestColumn + 1, nearestRow)
        ) +
          secondDifference(
            read(nearestColumn, nearestRow - 1),
            read(nearestColumn, nearestRow + 1)
          )) /
        8;
      const residual = Math.max(-residualLimit, Math.min(residualLimit, gain * curvature));
      const maximumFloat32 = 3.4028234663852886e38;
      outputValues[outputIndex] = Math.max(
        -maximumFloat32,
        Math.min(maximumFloat32, base + residual)
      );
      outputValidity[outputIndex] = synthesized[outputIndex] = 1;
    }
  }
  return {
    values: outputValues,
    validity: outputValidity,
    synthesized,
    complete: Number(settingsUsable),
    approximation: Number(settingsUsable && outputValues.length > width * height)
  };
}
