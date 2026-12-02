// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** Small float64 oracle. Where the shader rationalizes path excess, this subtracts direct lengths. */
export type TerrainNoiseOracleInput = {
  width: number;
  height: number;
  cellSize: readonly [number, number];
  /** Ground metres per pixel at the ray's midpoint row, when latitude-dependent. */
  cellSizeAtMidpoint?: (row: number) => readonly [number, number];
  elevation: Float32Array;
  elevationValidity?: Uint32Array;
  sourcePositions: Float32Array;
  sourceSoundPowerLevels: Float32Array;
  atmosphericAbsorption: ArrayLike<number>;
  receiverHeight: number;
  groundFactor: number;
  groundRaster?: Float32Array;
  groundValidity?: Uint32Array;
  maximumProfileSamples: number;
};

const FREQUENCIES = [63, 125, 250, 500, 1000, 2000, 4000, 8000];
const WEIGHTING = [-26.2, -16.1, -8.6, -3.2, 0, 1.2, 1, -1.1];

function readValue(values: Float32Array, mask: Uint32Array | undefined, index: number): number {
  return mask?.[index] === 0 ? NaN : values[index];
}

function interpolateElevation(input: TerrainNoiseOracleInput, column: number, row: number): number {
  const lowerColumn = Math.floor(column);
  const lowerRow = Math.floor(row);
  const fractionX = column - lowerColumn;
  const fractionY = row - lowerRow;
  let elevation = 0;
  for (const [rowOffset, rowWeight] of [1 - fractionY, fractionY].entries()) {
    for (const [columnOffset, columnWeight] of [1 - fractionX, fractionX].entries()) {
      const weight = rowWeight * columnWeight;
      if (weight === 0) continue;
      const index = (lowerRow + rowOffset) * input.width + lowerColumn + columnOffset;
      elevation += weight * readValue(input.elevation, input.elevationValidity, index);
    }
  }
  return elevation;
}

function readGroundFactor(input: TerrainNoiseOracleInput, column: number, row: number): number {
  if (!input.groundRaster) return input.groundFactor;
  const index = Math.round(row) * input.width + Math.round(column);
  const value = readValue(input.groundRaster, input.groundValidity, index);
  return value >= 0 && value <= 1 ? value : NaN;
}

function computeGroundAttenuation(
  band: number,
  factor: number,
  sourceHeight: number,
  receiverHeight: number,
  distance: number
): number {
  const endpoint = (height: number) => {
    const spreading = 1 - Math.exp(-distance / 50);
    const heightSquared = height ** 2;
    const softTerms = [
      0,
      1.5 +
        3 * Math.exp(-0.12 * (height - 5) ** 2) * spreading +
        5.7 * Math.exp(-0.09 * heightSquared) * (1 - Math.exp(-0.0000028 * distance ** 2)),
      1.5 + 8.6 * Math.exp(-0.09 * heightSquared) * spreading,
      1.5 + 14 * Math.exp(-0.46 * heightSquared) * spreading,
      1.5 + 5 * Math.exp(-0.9 * heightSquared) * spreading,
      1.5,
      1.5,
      1.5
    ];
    return factor * softTerms[band] - 1.5;
  };
  const middle =
    distance > 0 ? Math.max(0, 1 - (30 * (sourceHeight + receiverHeight)) / distance) : 0;
  return (
    endpoint(sourceHeight) + endpoint(receiverHeight) - 3 * middle * (band === 0 ? 1 : 1 - factor)
  );
}

/** Returns a valid silent result as -Infinity and an unresolved result as NaN. */
export function computeTerrainNoise(input: TerrainNoiseOracleInput): Float32Array {
  const {width, height, sourcePositions, sourceSoundPowerLevels, receiverHeight} = input;
  return Float32Array.from({length: width * height}, (_, receiverIndex) => {
    const column = receiverIndex % width;
    const row = Math.floor(receiverIndex / width);
    const receiverElevation = readValue(input.elevation, input.elevationValidity, receiverIndex);
    if (
      !Number.isFinite(receiverElevation) ||
      !Number.isFinite(receiverHeight) ||
      receiverHeight < 0
    ) {
      return NaN;
    }
    const contributions: number[] = [];
    for (let sourceOffset = 0; sourceOffset < sourcePositions.length; sourceOffset += 3) {
      const sourceColumn = sourcePositions[sourceOffset];
      const sourceRow = sourcePositions[sourceOffset + 1];
      const sourceHeight = sourcePositions[sourceOffset + 2];
      if (
        ![sourceColumn, sourceRow, sourceHeight].every(Number.isFinite) ||
        sourceColumn < 0 ||
        sourceColumn > width - 1 ||
        sourceRow < 0 ||
        sourceRow > height - 1 ||
        sourceHeight < 0
      ) {
        return NaN;
      }
      const sourceElevation = interpolateElevation(input, sourceColumn, sourceRow);
      if (!Number.isFinite(sourceElevation)) return NaN;
      const sourceAltitude = sourceElevation + sourceHeight;
      const receiverAltitude = receiverElevation + receiverHeight;
      const deltaColumn = column - sourceColumn;
      const deltaRow = row - sourceRow;
      const [columnSize, rowSize] =
        input.cellSizeAtMidpoint?.((row + sourceRow) / 2) ?? input.cellSize;
      const horizontal = Math.hypot(deltaColumn * columnSize, deltaRow * rowSize);
      const direct = Math.hypot(horizontal, receiverAltitude - sourceAltitude);
      const intervals = Math.max(
        1,
        Math.min(
          input.maximumProfileSamples + 1,
          Math.ceil(Math.max(Math.abs(deltaColumn), Math.abs(deltaRow)))
        )
      );
      let bestClearance = 0;
      let excess = 0;
      let groundSum = 0;
      for (let sample = 0; sample <= intervals; sample++) {
        const fraction = sample / intervals;
        const sampleColumn = (sourceColumn * (intervals - sample) + column * sample) / intervals;
        const sampleRow = (sourceRow * (intervals - sample) + row * sample) / intervals;
        const groundFactor = readGroundFactor(input, sampleColumn, sampleRow);
        if (!(groundFactor >= 0 && groundFactor <= 1)) return NaN;
        groundSum += (sample === 0 || sample === intervals ? 0.5 : 1) * groundFactor;
        if (sample === 0 || sample === intervals) continue;
        const elevation = interpolateElevation(input, sampleColumn, sampleRow);
        if (!Number.isFinite(elevation)) return NaN;
        const clearance =
          elevation - (sourceAltitude * (1 - fraction) + receiverAltitude * fraction);
        const roundoff =
          8 *
          Number.EPSILON *
          (Math.abs(elevation) + Math.abs(sourceAltitude) + Math.abs(receiverAltitude));
        if (clearance > roundoff && clearance >= bestClearance - roundoff) {
          const candidateExcess =
            Math.hypot(horizontal * fraction, elevation - sourceAltitude) +
            Math.hypot(horizontal * (1 - fraction), receiverAltitude - elevation) -
            direct;
          excess =
            clearance > bestClearance + roundoff
              ? candidateExcess
              : Math.max(excess, candidateExcess);
          bestClearance = Math.max(bestClearance, clearance);
        }
      }
      const effectiveGround = groundSum / intervals;
      const divergence = direct === 0 ? 11 : 11 + 20 * Math.log10(direct);
      const sourceIndex = sourceOffset / 3;
      for (const [band, frequency] of FREQUENCIES.entries()) {
        const power = sourceSoundPowerLevels[sourceIndex * FREQUENCIES.length + band];
        const absorption = input.atmosphericAbsorption[band];
        if (!Number.isFinite(absorption) || absorption < 0) return NaN;
        if (power === -Infinity) continue;
        if (!Number.isFinite(power)) return NaN;
        const ground = computeGroundAttenuation(
          band,
          effectiveGround,
          sourceHeight,
          receiverHeight,
          horizontal
        );
        const diffraction = Math.min(
          20,
          10 * Math.log10(3 + (20 * frequency * Math.max(0, excess)) / 340)
        );
        const attenuation = bestClearance > 0 ? ground + Math.max(0, diffraction - ground) : ground;
        contributions.push(
          power - divergence - (absorption * direct) / 1000 - attenuation + WEIGHTING[band]
        );
      }
    }
    if (contributions.length === 0) return -Infinity;
    const peak = Math.max(...contributions);
    const energy = contributions.reduce((sum, level) => sum + 10 ** ((level - peak) / 10), 0);
    return peak + 10 * Math.log10(energy);
  });
}

/** Source-major octave levels with all unlisted bands set to silence. */
export function makeSpectra(...sources: Readonly<Partial<Record<number, number>>>[]): Float32Array {
  return Float32Array.from(
    sources.flatMap(source => FREQUENCIES.map(frequency => source[frequency] ?? -Infinity))
  );
}
