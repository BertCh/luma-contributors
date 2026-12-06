// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export const RESET_WIDTH = 3;
export const RESET_HEIGHT = 2;

/** A deterministic bank of small, asymmetric beds, water levels and owned face values. */
export function makeNearshoreResetCases() {
  let state = 0x578aa319;
  const random = () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 2 ** 32;
  };
  const count = RESET_WIDTH * RESET_HEIGHT;
  return Array.from({length: 24}, (_, index) => {
    const waterLevel = Math.fround(random() * 0.5 - 0.25);
    const elevation = Float32Array.from({length: count}, (_, cell) =>
      index === 0 || (index === 1 && cell !== 4) || (index >= 3 && random() < 0.25)
        ? 0.6 + random() * 0.4
        : -1.25 - random()
    );
    const validity = Uint32Array.from({length: count}, (_, cell) =>
      Number(index > 0 && (index === 1 || (cell + index) % 7 !== 0))
    );
    const initialState = Float32Array.from({length: 4 * count}, (_, word) =>
      word % 4 === 0 ? random() * 0.2 - 0.1 : random() - 0.5
    );
    return {elevation, validity, initialState, waterLevel};
  });
}

export function getResetReference(
  width: number,
  height: number,
  {
    elevation,
    validity,
    initialState,
    waterLevel
  }: ReturnType<typeof makeNearshoreResetCases>[number]
) {
  const count = width * height;
  const valid = (cell: number) => validity[cell] !== 0 && Number.isFinite(elevation[cell]);
  const wet = new Uint32Array(count);
  const surface = new Float64Array(count);
  const velocity = new Float64Array(2 * count);
  for (let cell = 0; cell < count; cell++) {
    const bed = elevation[cell] - waterLevel;
    surface[cell] = valid(cell) ? Math.max(initialState[4 * cell], bed) : NaN;
    // Fixtures keep all wet cells deeper than the thin-film velocity limiter.
    wet[cell] = Number(valid(cell) && initialState[4 * cell] > bed);
  }
  // Add half of each internal open face to its two cells, independently of reset's
  // per-cell gathers. Faces on the outside boundary have no adjacent cell.
  for (const [axis, stride] of [1, width].entries()) {
    for (let cell = 0; cell < count; cell++) {
      if ((axis === 0 && cell % width === width - 1) || cell + stride >= count) continue;
      const neighbor = cell + stride;
      if (!valid(cell) || !valid(neighbor)) continue;
      const halfFace = 0.5 * initialState[4 * cell + axis + 1];
      if (wet[cell]) velocity[2 * cell + axis] += halfFace;
      if (wet[neighbor]) velocity[2 * neighbor + axis] += halfFace;
    }
  }
  return {surface, wet, velocity};
}

// At unit-scale inputs the Float32 reset path uses a subtraction, two additions,
// a product and a quotient. Eight unit roundoffs allow these and one output rounding.
export const RESET_ROUNDOFF = 8 * 2 ** -24;
