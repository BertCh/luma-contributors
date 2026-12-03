// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {type FootprintScene, uniformSlice} from './particle-footprint-reference';

type Point = readonly [number, number];
type Jacobian = readonly [number, number, number, number];
export type AffineFlow = 'translation' | 'shear' | 'rotation' | 'ordered-shears';

const GRID_SIZE = 10;
const CENTER = 4.5;
const SEED_COLUMN = 6;
const SEED_ROW = 5;
const HORIZONTAL_SPEED = 0.75;
const SHEAR_RATE = 0.25;
const ANGULAR_SPEED = 0.125;

export function affineCompositionScene(flow: AffineFlow): FootprintScene {
  const field = (horizontal: number, vertical: number) => {
    const velocity = uniformSlice(GRID_SIZE, GRID_SIZE, 0);
    for (let cell = 0; cell < GRID_SIZE * GRID_SIZE; cell++) {
      const column = (cell % GRID_SIZE) + 0.5 - CENTER;
      const row = Math.floor(cell / GRID_SIZE) + 0.5 - CENTER;
      velocity.horizontal.values[cell] = horizontal * row;
      velocity.vertical.values[cell] = vertical * column;
    }
    return velocity;
  };
  const slices = {
    translation: [uniformSlice(GRID_SIZE, GRID_SIZE, HORIZONTAL_SPEED)],
    shear: [field(SHEAR_RATE, 0)],
    rotation: [field(-ANGULAR_SPEED, ANGULAR_SPEED)],
    'ordered-shears': [field(0, 0.5), field(0, 0), field(0.5, 0)]
  };
  return {
    width: GRID_SIZE,
    height: GRID_SIZE,
    release: {kind: 'cells', receptorCells: Uint32Array.of(SEED_ROW * GRID_SIZE + SEED_COLUMN)},
    velocitySlices: slices[flow],
    maximumSteps: flow === 'ordered-shears' ? 2 : 3,
    timeStep: 1,
    releaseTime: flow === 'ordered-shears' ? 2 : 0
  };
}

/** Independent closed forms for the discrete midpoint map on these interior affine fields. */
export function affineCompositionReference(flow: AffineFlow): {
  position: Point;
  jacobian: Jacobian;
} {
  const seedColumn = SEED_COLUMN + 0.5;
  const seedRow = SEED_ROW + 0.5;
  const relativeColumn = seedColumn - CENTER;
  const relativeRow = seedRow - CENTER;
  if (flow === 'translation') {
    return {position: [seedColumn - 3 * HORIZONTAL_SPEED, seedRow], jacobian: [1, 0, 0, 1]};
  }
  if (flow === 'shear') {
    return {
      position: [seedColumn - 3 * SHEAR_RATE * relativeRow, seedRow],
      jacobian: [1, 0, -3 * SHEAR_RATE, 1]
    };
  }
  if (flow === 'ordered-shears') {
    // The newest half-time field shears the column. The older one then shears the row
    // using that changed column. Reversing them moves the 1/16 diagonal correction.
    const column = relativeColumn - relativeRow / 4;
    return {
      position: [CENTER + column, seedRow - column / 4],
      jacobian: [1, -0.25, -0.25, 1.0625]
    };
  }
  // RK2 changes the radius by |1 - theta²/2 - i theta| per step and rotates by its argument.
  const real = 1 - ANGULAR_SPEED ** 2 / 2;
  const angle = 3 * Math.atan2(-ANGULAR_SPEED, real);
  const scale = Math.hypot(real, ANGULAR_SPEED) ** 3;
  const cosine = scale * Math.cos(angle);
  const sine = scale * Math.sin(angle);
  return {
    position: [
      CENTER + cosine * relativeColumn - sine * relativeRow,
      CENTER + sine * relativeColumn + cosine * relativeRow
    ],
    jacobian: [cosine, sine, -sine, cosine]
  };
}

export function nonlinearCompositionScene(): FootprintScene {
  const velocity = uniformSlice(8, 1, 0);
  velocity.horizontal.values.set([0.5, 0.5, 0.5, 1, 2.5, 2, 2, 2]);
  return {
    width: 8,
    height: 1,
    velocitySlices: [velocity],
    release: {kind: 'cells', receptorCells: Uint32Array.of(5)},
    maximumSteps: 3,
    timeStep: 1
  };
}

export function boundaryCompositionScene(): FootprintScene {
  return {
    ...nonlinearCompositionScene(),
    velocitySlices: [uniformSlice(8, 1, 2)],
    release: {kind: 'cells', receptorCells: Uint32Array.of(3, 7)}
  };
}

export function mixedTermCompositionScene(): FootprintScene {
  const size = 6;
  const still = uniformSlice(size, size, 0);
  const translate = uniformSlice(size, size, -0.25, -0.5);
  const mixed = uniformSlice(size, size, 0);
  mixed.horizontal.values[3 * size + 3] = -0.5;
  // The start velocities are zero. The first midpoint sends (2.5, 2.5) to (2.75, 3).
  // On the second map's tile the offsets are zero except for +1/2 in its upper-right corner.
  return {
    width: size,
    height: size,
    velocitySlices: [still, mixed, still, translate, still],
    release: {kind: 'cells', receptorCells: Uint32Array.of(2 * size + 2)},
    maximumSteps: 2,
    timeStep: 1,
    releaseTime: 2,
    sliceSpacing: 0.5
  };
}

export function reconvergingCompositionScene(): FootprintScene {
  const scene = nonlinearCompositionScene();
  const still = uniformSlice(8, 1, 0);
  const collapse = uniformSlice(8, 1, 0);
  for (let column = 0; column < 8; column++) {
    collapse.horizontal.values[column] = column - 2;
  }
  const [nonlinear] = scene.velocitySlices;
  // The first two steps are unchanged. The last step starts in still flow and samples
  // v(x)=x-2.5 at its midpoint time, sending every supported position to x=2.5.
  return {
    ...scene,
    releaseTime: 3,
    sliceSpacing: 0.5,
    velocitySlices: [still, collapse, still, nonlinear, nonlinear, nonlinear, nonlinear]
  };
}

/** Hand-derived paths. At x=3, the lattice offsets are -1/2 and -3/4, so the interpolated
 * next column is 3-5/8. Direct RK2 samples v(3)=3/4 and v(3-3/8)=9/16 instead.
 * Both next positions enter the constant half-pixel flow and keep the 1/16 discrepancy. */
export const NONLINEAR_COMPOSED_COLUMNS = [5.5, 3, 2.375, 1.875] as const;
export const NONLINEAR_DIRECT_COLUMNS = [5.5, 3, 2.4375, 1.9375] as const;
// The three sampled-map derivatives are 1+1/2, 1-1/4 and 1.
export const NONLINEAR_COMPOSED_JACOBIAN = [1.125, 0, 0, 1] as const;
export const NONLINEAR_PEAK_ERROR = 1 / 16;

/** Independent 1-D chord oracle. Intersect each interval with each cell instead of walking faces. */
export function getColumnChordDwell(columns: readonly number[], width: number): number[] {
  const dwell = new Array<number>(width).fill(0);
  for (let step = 1; step < columns.length; step++) {
    const first = columns[step - 1];
    const last = columns[step];
    const movement = last - first;
    if (movement === 0) {
      const cell = Math.floor(first);
      if (cell >= 0 && cell < width) dwell[cell] += 1;
      continue;
    }
    for (let cell = 0; cell < width; cell++) {
      const firstFaceTime = (cell - first) / movement;
      const secondFaceTime = (cell + 1 - first) / movement;
      const entry = Math.max(0, Math.min(firstFaceTime, secondFaceTime));
      const exit = Math.min(1, Math.max(firstFaceTime, secondFaceTime));
      if (exit > entry) {
        dwell[cell] += (Math.round(exit * 65536) - Math.round(entry * 65536)) / 65536;
      }
    }
  }
  return dwell;
}
