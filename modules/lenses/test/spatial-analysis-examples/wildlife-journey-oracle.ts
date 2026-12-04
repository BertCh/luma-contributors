// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

type Tracks = {
  positions: Float32Array;
  timestamps: Float32Array;
  trackOffsets: Uint32Array;
  motionVariances: Float32Array;
  locationErrors: Float32Array;
};

/** Independent midpoint quadrature in world coordinates, enumerating segments by track. */
export function sampleBridgeDensity(tracks: Tracks, width: number, height: number, steps: number) {
  const integrals = new Float64Array(width * height);
  let totalDuration = 0;
  for (let track = 0; track + 1 < tracks.trackOffsets.length; track++) {
    for (let fix = tracks.trackOffsets[track]; fix + 1 < tracks.trackOffsets[track + 1]; fix++) {
      const duration = tracks.timestamps[fix + 1] - tracks.timestamps[fix];
      totalDuration += duration;
      for (let step = 0; step < steps; step++) {
        const fraction = (step + 0.5) / steps;
        const complement = 1 - fraction;
        const meanX =
          complement * tracks.positions[2 * fix] + fraction * tracks.positions[2 * fix + 2];
        const meanY =
          complement * tracks.positions[2 * fix + 1] + fraction * tracks.positions[2 * fix + 3];
        const variance =
          duration * fraction * complement * tracks.motionVariances[fix] +
          (complement * tracks.locationErrors[fix]) ** 2 +
          (fraction * tracks.locationErrors[fix + 1]) ** 2;
        for (let row = 0; row < height; row++) {
          for (let column = 0; column < width; column++) {
            const distanceSquared = (column + 0.5 - meanX) ** 2 + (row + 0.5 - meanY) ** 2;
            integrals[row * width + column] +=
              ((duration / steps) * Math.exp(-distanceSquared / (2 * variance))) /
              (2 * Math.PI * variance);
          }
        }
      }
    }
  }
  return integrals.map(integral => integral / totalDuration);
}

/**
 * Dense Kirchhoff reference for Circuitscape's unit-cell, average-resistance, four-neighbor case.
 * Build the matrix directly from row/column differences, ground the sink, and eliminate. It takes
 * the resistance raster, so neither edge enumeration nor conductance values come from the GPU.
 */
export function solveCircuitscapeConvention(
  resistance: Float32Array,
  width: number,
  source: number,
  sink: number
) {
  const count = resistance.length;
  const conductance = Array.from({length: count}, () => new Float64Array(count));
  for (let first = 0; first < count; first++) {
    for (let second = first + 1; second < count; second++) {
      if (!Number.isFinite(resistance[first]) || !Number.isFinite(resistance[second])) continue;
      const columnsApart = Math.abs((first % width) - (second % width));
      const rowsApart = Math.abs(Math.floor(first / width) - Math.floor(second / width));
      if (columnsApart + rowsApart !== 1) continue;
      conductance[first][second] = 1 / ((resistance[first] + resistance[second]) / 2);
      conductance[second][first] = conductance[first][second];
    }
  }

  const component = [sink];
  const seen = new Set(component);
  for (const first of component) {
    for (const [second, value] of conductance[first].entries()) {
      if (value === 0 || seen.has(second)) continue;
      seen.add(second);
      component.push(second);
    }
  }
  const cellCurrents = new Float64Array(count).fill(NaN);
  if (!seen.has(source)) return {effectiveResistance: NaN, cellCurrents, conductance};

  const unknowns = component.slice(1);
  const unknownCount = unknowns.length;
  const matrix = unknowns.map(first => [
    ...unknowns.map(second =>
      first === second
        ? conductance[first].reduce((sum, edge) => sum + edge, 0)
        : -conductance[first][second]
    ),
    Number(first === source)
  ]);
  // The grounded Laplacian is positive definite on this component, with positive pivots.
  for (let pivot = 0; pivot < unknownCount; pivot++) {
    const diagonal = matrix[pivot][pivot];
    for (let column = pivot; column <= unknownCount; column++) matrix[pivot][column] /= diagonal;
    for (let row = 0; row < unknownCount; row++) {
      if (row === pivot) continue;
      const factor = matrix[row][pivot];
      for (let column = pivot; column <= unknownCount; column++) {
        matrix[row][column] -= factor * matrix[pivot][column];
      }
    }
  }
  const potential = new Float64Array(count);
  for (const [index, cell] of unknowns.entries()) potential[cell] = matrix[index][unknownCount];
  for (const first of component) {
    let absoluteFlow = 0;
    for (const second of component) {
      absoluteFlow += conductance[first][second] * Math.abs(potential[first] - potential[second]);
    }
    // In a balanced network, max(in, out) = (in + out + |in - out|) / 2. The last term is 1
    // at either focal cell and zero elsewhere. This also checks focal currents stay enabled.
    cellCurrents[first] = (absoluteFlow + Number(first === source || first === sink)) / 2;
  }
  return {effectiveResistance: potential[source], cellCurrents, conductance};
}
