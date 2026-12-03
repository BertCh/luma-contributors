// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  SEDIMENT_MAXIMUM_DEPTH,
  SEDIMENT_MAXIMUM_DISCHARGE,
  SEDIMENT_MAXIMUM_ELEVATION,
  SEDIMENT_MAXIMUM_VELOCITY,
  SEDIMENT_MINIMUM_FACE_TRANSFER_VOLUME,
  type GPUTerrainSedimentTransportSettings
} from '../../../src/gpu-terrain/sediment-transport/terrain-sediment-transport-parameters';

export type SedimentOracleFlow = {
  depth: readonly number[];
  mask?: readonly number[];
  duration?: number;
} & (
  | {velocity: readonly number[]; faceDischarge?: never}
  | {velocity?: never; faceDischarge: readonly number[]}
);

export type SedimentOracleInput = {
  width: number;
  height: number;
  spacing: readonly [number, number];
  elevation: readonly number[];
  sediment: readonly number[];
  mask?: readonly number[];
  flowSteps: readonly SedimentOracleFlow[];
  settings: Required<GPUTerrainSedimentTransportSettings>;
};

/** Float64 finite-volume oracle on a uniform rectangular grid, with face transfers scattered
 * into separate per-cell volume budgets. It omits float32 bed and mass-ledger rounding. */
export function computeSedimentReference(input: SedimentOracleInput) {
  const {width, height, settings} = input;
  const [columnSpacing, rowSpacing] = input.spacing;
  const area = columnSpacing * rowSpacing;
  const within = (value: number, lower: number, upper: number) => value >= lower && value <= upper;
  const hasBed = input.elevation.map(
    (bed, cell) => (input.mask?.[cell] ?? 1) !== 0 && !Number.isNaN(bed)
  );
  const validity = input.elevation.map((bed, cell) =>
    Number(
      hasBed[cell] &&
        within(bed, -SEDIMENT_MAXIMUM_ELEVATION, SEDIMENT_MAXIMUM_ELEVATION) &&
        within(input.sediment[cell], 0, SEDIMENT_MAXIMUM_DEPTH)
    )
  );
  let elevation = input.elevation.map((bed, cell) => (validity[cell] ? bed : NaN));
  let sediment = input.sediment.map((amount, cell) => (validity[cell] ? amount : NaN));
  const total = () =>
    elevation.reduce(
      (sum, bed, cell) => (validity[cell] ? sum + bed * area + sediment[cell] * area : sum),
      0
    );
  const initialMaterial = total();
  let stepCount = 0;
  let cflExceeded = 0;
  let usable = hasBed.every((present, cell) => !present || validity[cell] === 1);
  for (const flow of usable ? input.flowSteps : []) {
    const duration = flow.duration ?? settings.timeStep;
    if (!(duration >= 1e-6 && duration <= 1e6)) {
      usable = false;
      break;
    }
    const wet = (cell: number) => flow.depth[cell] > settings.dryDepth;
    const hasFlow = validity.map(
      (valid, cell) =>
        Boolean(valid) && (flow.mask?.[cell] ?? 1) !== 0 && !Number.isNaN(flow.depth[cell])
    );
    if (
      hasFlow.some(
        (present, cell) =>
          present &&
          (!within(flow.depth[cell], 0, SEDIMENT_MAXIMUM_DEPTH) ||
            (wet(cell) &&
              flow.velocity !== undefined &&
              (!within(
                flow.velocity[2 * cell],
                -SEDIMENT_MAXIMUM_VELOCITY,
                SEDIMENT_MAXIMUM_VELOCITY
              ) ||
                !within(
                  flow.velocity[2 * cell + 1],
                  -SEDIMENT_MAXIMUM_VELOCITY,
                  SEDIMENT_MAXIMUM_VELOCITY
                ))))
      )
    ) {
      usable = false;
      break;
    }
    const volumeChange = new Float64Array(width * height);
    const waterSent = new Float64Array(width * height);
    const dischargeColumn = new Float64Array(width * height);
    const dischargeRow = new Float64Array(width * height);
    const speed = (cell: number, axis: number) =>
      wet(cell) ? (flow.velocity?.[2 * cell + axis] ?? 0) : 0;
    let usableFace = true;
    const exchangeAcross = (
      first: number,
      second: number,
      axis: number,
      length: number,
      staggered: number
    ) => {
      if (!hasFlow[first] || !hasFlow[second]) return;
      const faceSpeed = (speed(first, axis) + speed(second, axis)) / 2;
      const discharge =
        flow.faceDischarge?.[staggered] ??
        faceSpeed * length * flow.depth[faceSpeed >= 0 ? first : second];
      if (
        flow.faceDischarge &&
        !within(discharge, -SEDIMENT_MAXIMUM_DISCHARGE, SEDIMENT_MAXIMUM_DISCHARGE)
      ) {
        usableFace = false;
        return;
      }
      const donor = discharge >= 0 ? first : second;
      const receiver = discharge >= 0 ? second : first;
      const waterVolume = Math.abs(discharge) * duration;
      if (flow.faceDischarge || wet(donor)) waterSent[donor] += waterVolume;
      if (!wet(donor) || waterVolume === 0) return;
      const transferred = waterVolume * (sediment[donor] / flow.depth[donor]);
      if (sediment[donor] > 0 && transferred < SEDIMENT_MINIMUM_FACE_TRANSFER_VOLUME) {
        usableFace = false;
        return;
      }
      volumeChange[donor] -= transferred;
      volumeChange[receiver] += transferred;
      const component = axis === 0 ? dischargeColumn : dischargeRow;
      component[first] += discharge / (2 * length);
      component[second] += discharge / (2 * length);
    };
    for (let row = 0; row < height; row++) {
      for (let column = 0; column < width; column++) {
        const cell = row * width + column;
        if (column + 1 < width) {
          exchangeAcross(cell, cell + 1, 0, rowSpacing, row * (width + 1) + column + 1);
        }
        if (row + 1 < height) {
          exchangeAcross(cell, cell + width, 1, columnSpacing, (width + 1) * height + cell + width);
        }
      }
    }
    if (waterSent.some((volume, cell) => hasFlow[cell] && volume > flow.depth[cell] * area)) {
      cflExceeded = 1;
      usable = false;
      break;
    }
    if (!usableFace) {
      usable = false;
      break;
    }

    const slope = (cell: number, first: number, last: number, spacing: number) => {
      const lower = validity[first] ? first : cell;
      const upper = validity[last] ? last : cell;
      const span = Number(lower !== cell) + Number(upper !== cell);
      return span ? (elevation[upper] - elevation[lower]) / (span * spacing) : 0;
    };
    const nextBed = elevation.slice();
    const nextSediment = sediment.slice();
    for (let cell = 0; cell < width * height; cell++) {
      if (!hasFlow[cell]) continue;
      const transported = (sediment[cell] * area + volumeChange[cell]) / area;
      const column = cell % width;
      const gradColumn = slope(
        cell,
        column ? cell - 1 : -1,
        column + 1 < width ? cell + 1 : -1,
        columnSpacing
      );
      const gradRow = slope(cell, cell - width, cell + width, rowSpacing);
      const tilt = Math.atan(Math.hypot(gradColumn, gradRow));
      const unitDischarge = flow.velocity
        ? flow.depth[cell] * Math.hypot(speed(cell, 0), speed(cell, 1))
        : Math.hypot(dischargeColumn[cell], dischargeRow[cell]);
      const equilibrium = wet(cell)
        ? settings.sedimentCapacity * unitDischarge * Math.sin(tilt)
        : 0;
      const gap = equilibrium - transported;
      const rate = gap > 0 ? settings.erosionRate : settings.depositionRate;
      const amount = Math.min(
        settings.maximumBedChange,
        Math.abs(gap) * Math.min(1, rate * duration)
      );
      const bedToSuspended = gap > 0 ? amount : -Math.min(transported, amount);
      nextBed[cell] -= bedToSuspended;
      nextSediment[cell] = transported + bedToSuspended;
    }
    elevation = nextBed;
    sediment = nextSediment;
    stepCount++;
  }
  const storedMaterial = total();
  return {
    elevation,
    sediment,
    validity,
    stepCount,
    cflExceeded,
    initialMaterial,
    storedMaterial,
    residual: storedMaterial - initialMaterial,
    usable
  };
}

export const SEDIMENT_TEST_SETTINGS = {
  timeStep: 0.5,
  sedimentCapacity: 0,
  erosionRate: 0,
  depositionRate: 0,
  maximumBedChange: 0.25,
  dryDepth: 1e-5,
  massTolerance: 1e-4
} satisfies Required<GPUTerrainSedimentTransportSettings>;

export const SEDIMENT_EXCHANGE_FIXTURE: SedimentOracleInput = {
  width: 2,
  height: 1,
  spacing: [2, 1],
  elevation: [4, 2],
  sediment: [0, 2],
  flowSteps: [{depth: [2, 2], velocity: [1, 0, 1, 0]}],
  settings: {...SEDIMENT_TEST_SETTINGS, sedimentCapacity: 1, erosionRate: 2, depositionRate: 2}
};

export const SEDIMENT_ADVECTION_FIXTURE: SedimentOracleInput = {
  width: 2,
  height: 2,
  spacing: [2, 1],
  elevation: [0, 0, 0, 0],
  sediment: [8, 4, 0, 0],
  flowSteps: [
    {depth: [1, 1, 1, 1], velocity: [1, 0.5, 1, 0.5, 1, 0.5, 1, 0.5]},
    {depth: [1, 1, 1, 1], velocity: [0, -0.5, 0, -0.5, 0, -0.5, 0, -0.5]}
  ],
  settings: SEDIMENT_TEST_SETTINGS
};

export const SEDIMENT_CFL_FIXTURE: SedimentOracleInput = {
  width: 2,
  height: 2,
  spacing: [1, 1],
  elevation: [0, 0, 0, 0],
  sediment: [8, 0, 0, 0],
  flowSteps: [
    {
      depth: [1, 2, 1, 1],
      duration: 1,
      faceDischarge: [99, 0.25, 99, 99, 0, 99, 99, 99, 0, 0, 99, 99]
    },
    {depth: [1, 2, 1, 1], duration: 1, faceDischarge: [0, 0.75, 0, 0, 0, 0, 0, 0, 0.75, 0, 0, 0]},
    {depth: [1, 2, 1, 1], duration: 1, faceDischarge: [0, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]}
  ],
  settings: SEDIMENT_TEST_SETTINGS
};

export const SEDIMENT_DRY_DISCHARGE_FIXTURE: SedimentOracleInput = {
  width: 2,
  height: 1,
  spacing: [1, 1],
  elevation: [0, 0],
  sediment: [1, 0],
  flowSteps: [{depth: [0, 1], duration: 1, faceDischarge: [0, 1, 0, 0, 0, 0, 0]}],
  settings: SEDIMENT_TEST_SETTINGS
};

export function getSedimentCourantEdgeFixture(excess: number): SedimentOracleInput {
  return {
    width: 2,
    height: 2,
    spacing: [1, 1],
    elevation: [0, 0, 0, 0],
    sediment: [1, 0, 0, 0],
    flowSteps: [
      {
        depth: [1, 1, 1, 1],
        duration: 1,
        faceDischarge: [0, 0.5, 0, 0, 0, 0, 0, 0, 0.5 + excess, 0, 0, 0]
      }
    ],
    settings: SEDIMENT_TEST_SETTINGS
  };
}

export const SEDIMENT_INVALID_STATE_FIXTURE: SedimentOracleInput = {
  width: 1,
  height: 1,
  spacing: [1, 1],
  elevation: [0],
  sediment: [-1],
  flowSteps: [],
  settings: SEDIMENT_TEST_SETTINGS
};

export const SEDIMENT_INVALID_FORCING_FIXTURE: SedimentOracleInput = {
  ...SEDIMENT_DRY_DISCHARGE_FIXTURE,
  flowSteps: [
    {depth: [1, 1], duration: 1, faceDischarge: [0, 0.25, 0, 0, 0, 0, 0]},
    {depth: [1, 1], velocity: [100_001, 0, 0, 0]},
    {depth: [1, 1], duration: 1, faceDischarge: [0, -1, 0, 0, 0, 0, 0]}
  ]
};
