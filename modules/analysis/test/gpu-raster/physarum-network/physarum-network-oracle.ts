// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getPhilox4x32} from '../../../src/analysis-core/kernels/philox-random';
import {
  PHYSARUM_STEERING_PURPOSE,
  type GPUPhysarumNetworkSettings
} from '../../../src/raster-analysis/physarum-network/physarum-network-parameters';

export type PhysarumScene = {
  width: number;
  height: number;
  mask?: Uint32Array;
  trailValidity?: Uint32Array;
  attractor?: {
    values: Float32Array;
    validity?: Uint32Array;
    scale?: number;
    offset?: number;
    noDataValue?: number;
  };
};

export type PhysarumCPUState = {
  positions: Float32Array;
  headings: Float32Array;
  trail: Float32Array;
  step: number;
};

const FULL_TURN = Math.fround(2 * Math.PI);

/**
 * Small-scene reference. Agents act independently on the previous trail. It scatters each
 * source's nine shares in float64, then rounds once after decay. GPU diffusion gathers shares
 * and rounds in float32. Integer deposit sums and validity are exact in both forms.
 */
export function advancePhysarumOnCPU(
  scene: PhysarumScene,
  initial: PhysarumCPUState,
  settings: GPUPhysarumNetworkSettings,
  stepCount: number,
  seed = 0
): {state: PhysarumCPUState; validity: Uint32Array; invalidCount: number} {
  const {width, height, mask, trailValidity, attractor} = scene;
  const noDataValue =
    attractor?.noDataValue === undefined ? undefined : Math.fround(attractor.noDataValue);
  const {
    sensorDistance = 3,
    sensorAngle = Math.PI / 4,
    rotationAngle = Math.PI / 4,
    stepDistance = 1,
    depositAmount = 1,
    decay = 0.05,
    attractorWeight = 1
  } = settings;
  const positions = initial.positions.slice();
  const headings = initial.headings.slice();
  let trail = initial.trail.slice();
  const validity = Uint32Array.from(trail, (_, cell) =>
    Number((!mask || mask[cell] !== 0) && (!trailValidity || trailValidity[cell] !== 0))
  );
  const cellIndex = (column: number, row: number) => {
    const index = column + row * width;
    return column >= 0 && column < width && row >= 0 && row < height && validity[index] !== 0
      ? index
      : -1;
  };
  const concentration = (value: number) =>
    Number.isFinite(value) ? Math.min(Math.max(value, 0), 1e30) : 0;
  const depositUnits = Math.round(depositAmount * 256);
  let invalidCount = 0;
  for (let iteration = 0; iteration < stepCount; iteration++) {
    const deposits = new Uint32Array(width * height);
    const sense = (column: number, row: number, angle: number) => {
      const index = cellIndex(
        Math.floor(column + Math.cos(angle) * sensorDistance),
        Math.floor(row + Math.sin(angle) * sensorDistance)
      );
      if (index === -1) return -1;
      let bias = 0;
      if (attractor && (!attractor.validity || attractor.validity[index] !== 0)) {
        const raw = attractor.values[index];
        if (Number.isFinite(raw) && raw !== noDataValue) {
          bias = concentration(
            Math.fround(
              raw * Math.fround(attractor.scale ?? 1) + Math.fround(attractor.offset ?? 0)
            )
          );
        }
      }
      return concentration(trail[index]) + attractorWeight * bias;
    };
    for (let agent = 0; agent < headings.length; agent++) {
      const column = positions[agent * 2];
      const row = positions[agent * 2 + 1];
      const startColumn = Math.floor(column);
      const startRow = Math.floor(row);
      const start = cellIndex(startColumn, startRow);
      let heading = headings[agent];
      if (start === -1 || !Number.isFinite(heading) || Math.abs(heading) > FULL_TURN) {
        if (iteration === 0) invalidCount++;
        continue;
      }
      const forward = sense(column, row, heading);
      const positive = sense(column, row, heading + Math.fround(sensorAngle));
      const negative = sense(column, row, heading - Math.fround(sensorAngle));
      const random = getPhilox4x32(
        [agent, (initial.step + iteration) >>> 0, 0, 0],
        [seed, PHYSARUM_STEERING_PURPOSE]
      );
      let turns = 0;
      if (forward < positive && forward < negative) {
        turns = (random[0] & 1) * 2 - 1;
      } else if (forward <= Math.max(positive, negative)) {
        turns = Math.sign(positive - negative);
      }
      heading = Math.fround(heading + turns * Math.fround(rotationAngle));
      heading = Math.fround(heading - Math.floor(heading / FULL_TURN) * FULL_TURN);
      const nextColumn = Math.fround(column + Math.cos(heading) * stepDistance);
      const nextRow = Math.fround(row + Math.sin(heading) * stepDistance);
      const landingColumn = Math.floor(nextColumn);
      const landingRow = Math.floor(nextRow);
      const landing = cellIndex(landingColumn, landingRow);
      let destination = start;
      if (
        landing !== -1 &&
        Math.abs(landingColumn - startColumn) <= 1 &&
        Math.abs(landingRow - startRow) <= 1 &&
        cellIndex(startColumn, landingRow) !== -1 &&
        cellIndex(landingColumn, startRow) !== -1
      ) {
        positions[2 * agent] = nextColumn;
        positions[2 * agent + 1] = nextRow;
        destination = landing;
      } else {
        heading = Math.fround((FULL_TURN * (random[1] >>> 8)) / 2 ** 24);
      }
      headings[agent] = heading;
      deposits[destination] += depositUnits;
    }

    const spread = new Float64Array(width * height);
    for (let cell = 0; cell < spread.length; cell++) {
      if (validity[cell] === 0) continue;
      const centerColumn = cell % width;
      const centerRow = Math.floor(cell / width);
      const share = (concentration(trail[cell]) + deposits[cell] / 256) / 9;
      for (let row = centerRow - 1; row <= centerRow + 1; row++) {
        for (let column = centerColumn - 1; column <= centerColumn + 1; column++) {
          const neighbor = cellIndex(column, row);
          spread[neighbor === -1 ? cell : neighbor] += share;
        }
      }
    }
    trail = Float32Array.from(spread, (value, cell) =>
      validity[cell] === 0 ? Number.NaN : value * (1 - Math.fround(decay))
    );
  }
  return {
    state: {positions, headings, trail, step: (initial.step + stepCount) >>> 0},
    validity,
    invalidCount
  };
}

export const PHYSARUM_TEST_SETTINGS = {
  sensorDistance: 2,
  sensorAngle: Math.PI / 2,
  rotationAngle: Math.PI / 2,
  stepDistance: 0.75,
  depositAmount: 0.5,
  decay: 0.25
} satisfies GPUPhysarumNetworkSettings;

/** Seed 17, agent row 1, absolute step 0xfffffffe, Philox word 1 = 0xf12e1a51. */
export const PHYSARUM_BLOCKED_HEADING = 5.919449806213379;

/** The positive sensor has one unit of trail, which is below the ULP of the weighted bias. */
export function createPhysarumUniformAttractorScene() {
  const width = 13;
  const height = 11;
  const trail = new Float32Array(width * height);
  trail[2 + 4 * width] = 1;
  return {
    scene: {width, height, attractor: {values: new Float32Array(trail.length).fill(32768)}},
    initial: {
      positions: Float32Array.of(2.5, 2.5),
      headings: Float32Array.of(0),
      trail,
      step: 0
    },
    settings: {...PHYSARUM_TEST_SETTINGS, attractorWeight: 1024}
  };
}

/** A raw 0.1 sentinel that would dominate the positive sensor if calibrated before exclusion. */
export function createPhysarumNoDataScene(): {scene: PhysarumScene; initial: PhysarumCPUState} {
  const values = new Float32Array(25).fill(-100);
  values[2 + 4 * 5] = 0.1;
  return {
    scene: {width: 5, height: 5, attractor: {values, noDataValue: 0.1, offset: 100}},
    initial: {
      positions: Float32Array.of(2.5, 2.5),
      headings: Float32Array.of(0),
      trail: new Float32Array(25),
      step: 0
    }
  };
}

/** A flat field with one of the two side sensor cells blocked. */
export function createPhysarumTieScene(blockedSensorRow: number): {
  scene: PhysarumScene;
  initial: PhysarumCPUState;
} {
  const mask = new Uint32Array(25).fill(1);
  mask[2 + blockedSensorRow * 5] = 0;
  return {
    scene: {width: 5, height: 5, mask},
    initial: {
      positions: Float32Array.of(2.5, 2.5),
      headings: Float32Array.of(0),
      trail: new Float32Array(25).fill(4),
      step: 0
    }
  };
}

/** A two-dimensional multi-tile grid with a turn, a blocked diagonal and two invalid agents. */
export function createPhysarumTestScene(): {scene: PhysarumScene; initial: PhysarumCPUState} {
  const width = 13;
  const height = 11;
  const mask = new Uint32Array(width * height).fill(1);
  const trailValidity = mask.slice();
  mask[3 + 3 * width] = 0;
  mask[12 + 8 * width] = 0;
  trailValidity[11 + 8 * width] = 0;
  const attractor = {values: new Float32Array(width * height), validity: mask.slice(), scale: 2};
  attractor.values[2 + 4 * width] = 10;
  attractor.values[4 + 2 * width] = 50;
  attractor.validity[4 + 2 * width] = 0;
  const trail = new Float32Array(width * height);
  // Forward reads 12. The positive sensor wins only after calibrating its raw value 10.
  trail[4 + 2 * width] = 12;
  return {
    scene: {width, height, mask, trailValidity, attractor},
    initial: {
      positions: new Float32Array([2.25, 2.5, 10.75, 8.75, 12.5, 10.5, 3.5, 3.5, 5.25, 6.5]),
      headings: new Float32Array([0, Math.PI / 4, 0, 0, Number.NaN]),
      trail,
      step: 0xfffffffe
    }
  };
}
