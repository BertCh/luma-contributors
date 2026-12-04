// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  getRasterGridGeoreference,
  getRasterGroundCellSize,
  type GPURasterCellSizeMode
} from '../../../src/analysis-core/contracts/raster-grid';
import type {
  GPURasterTracerTransportBoundary,
  GPURasterTracerTransportCarrier,
  GPURasterTracerTransportScheme
} from '../../../src/gpu-terrain/tracer-transport/gpu-raster-tracer-transport';
import {
  GPU_RASTER_TRACER_TRANSPORT_COURANT_LIMIT,
  type GPURasterTracerTransportSettings
} from '../../../src/gpu-terrain/tracer-transport/raster-tracer-transport-parameters';

export type TracerTransportCase = {
  grid: GPURasterMetadata;
  depth: readonly number[];
  depthValidity?: readonly number[];
  depthScale?: number;
  depthOffset?: number;
  depthNoDataValue?: number;
  mass: readonly number[];
  faceDischargeX: readonly number[];
  faceDischargeY: readonly number[];
  settings: GPURasterTracerTransportSettings;
  cellSizeMode?: GPURasterCellSizeMode;
  boundary?: Exclude<GPURasterTracerTransportBoundary, 'periodic'>;
  carrier?: GPURasterTracerTransportCarrier;
  scheme?: GPURasterTracerTransportScheme;
  maximumIterations: number;
};

export function makeTracerCase(
  width: number,
  height: number,
  overrides: Partial<TracerTransportCase> = {}
): TracerTransportCase {
  return {
    grid: {width, height, affine: [1, 0, 0, 0, -1, 0], pixelInterpretation: 'area'},
    depth: Array<number>(width * height).fill(1),
    mass: Array<number>(width * height).fill(0),
    faceDischargeX: Array<number>((width + 1) * height).fill(0),
    faceDischargeY: Array<number>(width * (height + 1)).fill(0),
    settings: {timeStep: 0.25},
    maximumIterations: 8,
    ...overrides
  };
}

type TracerFace = {
  first: number;
  second: number;
  axis: 'column' | 'row';
  discharge: number;
  conductance: number;
};

type TracerState = {
  mass: Float64Array;
  depth: Float64Array;
  inflow: number;
  outflow: number;
};

const OUTSIDE = -1;
const MAXIMUM_FLOAT32 = Math.fround(3.4028234663852886e38);

/**
 * Float64 face-scatter CPU reference. Every face is visited once and updates both adjacent cells
 * with the same signed transfer. Input storage is rounded to float32 as it is when uploaded.
 */
export function computeTracerTransportOnCPU(input: TracerTransportCase) {
  const {grid, settings} = input;
  const {width, height} = grid;
  const cellCount = width * height;
  const mode = input.cellSizeMode ?? 'uniform';
  const timeStep = Math.fround(settings.timeStep ?? 1);
  const diffusivity = Math.fround(settings.diffusivity ?? 0);
  const decayRate = Math.fround(settings.decayRate ?? 0);
  const settlingVelocity = Math.fround(settings.settlingVelocity ?? 0);
  const dryDepth = Math.fround(settings.dryDepth ?? 1e-5);
  const maximumConcentration = Math.fround(settings.maximumConcentration ?? MAXIMUM_FLOAT32);
  const boundTolerance = Math.fround(settings.boundTolerance ?? 1e-5);
  const inflowConcentration =
    settings.inflowConcentration === undefined
      ? undefined
      : Math.fround(settings.inflowConcentration);
  const continuity = input.carrier === 'continuity';
  const minimumDuration = 2 ** -126;
  let validPlan =
    Number.isFinite(timeStep) &&
    timeStep >= minimumDuration &&
    [
      diffusivity,
      decayRate,
      settlingVelocity,
      dryDepth,
      maximumConcentration,
      boundTolerance,
      inflowConcentration ?? 0
    ].every(value => Number.isFinite(value) && value >= 0);
  const georeference = getRasterGridGeoreference(grid);
  const spacing = Array.from({length: height}, (_, row) =>
    getRasterGroundCellSize(mode, georeference, row + 0.5, height)
  );
  const area = Array.from({length: cellCount}, (_, cell) => {
    const [columnSize, rowSize] = spacing[Math.floor(cell / width)];
    return columnSize * rowSize;
  });
  const initialDepth = Float64Array.from(input.depth, (value, cell) => {
    const rounded = Math.fround(value);
    if (
      input.depthValidity?.[cell] === 0 ||
      Number.isNaN(rounded) ||
      rounded === Math.fround(input.depthNoDataValue ?? NaN)
    ) {
      return -1;
    }
    const scaled = Math.fround(rounded * Math.fround(input.depthScale ?? 1));
    const calibrated = Math.fround(scaled + Math.fround(input.depthOffset ?? 0));
    if (!Number.isFinite(rounded) || !Number.isFinite(calibrated) || calibrated < 0) {
      validPlan = false;
      return -1;
    }
    return calibrated;
  });
  const initialMass = Float64Array.from(input.mass, value => {
    const rounded = Math.fround(value);
    if (Number.isFinite(rounded)) return rounded;
    validPlan = false;
    return 0;
  });
  const wet = (depth: Float64Array, cell: number) => cell >= 0 && depth[cell] > dryDepth;
  const faces: TracerFace[] = [];
  const open = input.boundary === 'open';
  const muscl = input.scheme === 'muscl';
  function addFace(
    first: number,
    second: number,
    axis: TracerFace['axis'],
    rawDischarge: number,
    breadth: number,
    distance: number
  ) {
    const internal = first >= 0 && second >= 0;
    if (!internal && !open) return;
    if ((first >= 0 && initialDepth[first] < 0) || (second >= 0 && initialDepth[second] < 0))
      return;
    if (!Number.isFinite(Math.fround(rawDischarge))) {
      validPlan = false;
      return;
    }
    const donor = rawDischarge > 0 ? first : second;
    faces.push({
      first,
      second,
      discharge:
        continuity || donor < 0 || wet(initialDepth, donor) ? Math.fround(rawDischarge) : 0,
      conductance:
        internal && (continuity || (wet(initialDepth, first) && wet(initialDepth, second)))
          ? (diffusivity * breadth) / distance
          : 0,
      axis
    });
  }
  for (let row = 0; row < height; row++) {
    const [columnSize, rowSize] = spacing[row];
    for (let edge = 0; edge <= width; edge++) {
      const first = edge > 0 ? row * width + edge - 1 : OUTSIDE;
      const second = edge < width ? row * width + edge : OUTSIDE;
      addFace(
        first,
        second,
        'column',
        input.faceDischargeX[row * (width + 1) + edge],
        rowSize,
        columnSize
      );
    }
  }
  for (let edge = 0; edge <= height; edge++) {
    const [breadth] = getRasterGroundCellSize(mode, georeference, edge, height);
    const distance =
      (spacing[Math.max(0, edge - 1)][1] + spacing[Math.min(height - 1, edge)][1]) / 2;
    for (let column = 0; column < width; column++) {
      const first = edge > 0 ? (edge - 1) * width + column : OUTSIDE;
      const second = edge < height ? edge * width + column : OUTSIDE;
      addFace(first, second, 'row', input.faceDischargeY[edge * width + column], breadth, distance);
    }
  }

  const outgoingRates = new Float64Array(cellCount);
  const diffusionRates = new Float64Array(cellCount);
  const waterRates = new Float64Array(cellCount);
  const reconstructionFactor = muscl ? 1.5 : 1;
  for (const {first, second, discharge, conductance} of faces) {
    const diffusionWeight = continuity
      ? 1
      : Math.max(0, Math.min(initialDepth[first] ?? -1, initialDepth[second] ?? -1));
    if (first >= 0) {
      outgoingRates[first] += reconstructionFactor * Math.max(0, discharge);
      diffusionRates[first] += conductance * diffusionWeight;
      waterRates[first] -= discharge;
    }
    if (second >= 0) {
      outgoingRates[second] += reconstructionFactor * Math.max(0, -discharge);
      diffusionRates[second] += conductance * diffusionWeight;
      waterRates[second] += discharge;
    }
  }
  let stableDuration = MAXIMUM_FLOAT32;
  for (const [cell, startDepth] of initialDepth.entries()) {
    if (startDepth < 0) continue;
    const depthChange = continuity ? (timeStep * waterRates[cell]) / area[cell] : 0;
    const endDepth = startDepth + depthChange;
    if (
      !Number.isFinite(endDepth) ||
      endDepth < -(2 ** -20) * Math.max(startDepth, Math.abs(depthChange))
    ) {
      validPlan = false;
      continue;
    }
    if (Math.max(startDepth, endDepth) <= dryDepth) continue;
    const leastWetDepth = continuity
      ? Math.max(Math.min(startDepth, endDepth), dryDepth, minimumDuration)
      : startDepth;
    const rate = outgoingRates[cell] + diffusionRates[cell] * (continuity ? leastWetDepth : 1);
    if (rate > 0) {
      stableDuration = Math.min(
        stableDuration,
        (GPU_RASTER_TRACER_TRANSPORT_COURANT_LIMIT * leastWetDepth * area[cell]) / rate
      );
    }
  }
  validPlan &&= stableDuration >= minimumDuration;
  const budget = input.maximumIterations;
  const iterationLimitReached = Number(
    validPlan && (budget === 0 || timeStep / budget > stableDuration)
  );
  const iterationCount = !validPlan
    ? 0
    : iterationLimitReached
      ? budget
      : Math.min(budget, Math.max(1, Math.ceil(timeStep / stableDuration)));
  const duration = iterationLimitReached ? stableDuration : timeStep / Math.max(1, iterationCount);
  const simulatedTime = !validPlan
    ? 0
    : iterationLimitReached
      ? iterationCount * duration
      : timeStep;
  const clamp = (value: number) => Math.min(maximumConcentration, Math.max(0, value));

  function euler(state: TracerState): TracerState {
    const concentrations = Float64Array.from(state.mass, (mass, cell) =>
      wet(state.depth, cell) ? clamp(mass / state.depth[cell]) : 0
    );
    const change = new Float64Array(cellCount);
    let {inflow, outflow} = state;
    for (const {first, second, discharge, conductance, axis} of faces) {
      let amount = 0;
      if (discharge !== 0) {
        const forward = discharge > 0;
        const donor = forward ? first : second;
        let reconstructed =
          donor < 0
            ? clamp(inflowConcentration ?? concentrations[Math.max(first, second)])
            : concentrations[donor];
        if (muscl && donor >= 0) {
          const stride = axis === 'column' ? 1 : width;
          const coordinate = axis === 'column' ? donor % width : Math.floor(donor / width);
          const axisLength = axis === 'column' ? width : height;
          if (
            coordinate > 0 &&
            coordinate < axisLength - 1 &&
            wet(state.depth, donor - stride) &&
            wet(state.depth, donor + stride)
          ) {
            const leftDifference = reconstructed - concentrations[donor - stride];
            const rightDifference = concentrations[donor + stride] - reconstructed;
            if (leftDifference * rightDifference > 0) {
              const slope =
                Math.sign(leftDifference) *
                Math.min(Math.abs(leftDifference), Math.abs(rightDifference));
              reconstructed = clamp(reconstructed + (forward ? 0.5 : -0.5) * slope);
            }
          }
        }
        amount = duration * discharge * reconstructed;
      }
      if (conductance > 0 && wet(state.depth, first) && wet(state.depth, second)) {
        amount +=
          duration *
          conductance *
          Math.min(state.depth[first], state.depth[second]) *
          (concentrations[first] - concentrations[second]);
      }
      if (first >= 0) change[first] -= amount;
      if (second >= 0) change[second] += amount;
      if (first < 0 || second < 0) {
        const outward = first < 0 ? -amount : amount;
        outflow += Math.max(0, outward);
        inflow += Math.max(0, -outward);
      }
    }
    return {
      mass: state.mass.map((mass, cell) => mass + change[cell] / area[cell]),
      depth: continuity
        ? state.depth.map((depth, cell) =>
            depth < 0 ? depth : depth + (duration * waterRates[cell]) / area[cell]
          )
        : state.depth,
      inflow,
      outflow
    };
  }

  let state: TracerState = {mass: initialMass, depth: initialDepth, inflow: 0, outflow: 0};
  let reactionLoss = 0;
  for (let iteration = 0; iteration < iterationCount; iteration++) {
    const predictor = euler(state);
    if (muscl) {
      const corrector = euler(predictor);
      state = {
        mass: state.mass.map((mass, cell) => (mass + corrector.mass[cell]) / 2),
        depth: state.depth.map((depth, cell) => (depth + corrector.depth[cell]) / 2),
        inflow: (state.inflow + corrector.inflow) / 2,
        outflow: (state.outflow + corrector.outflow) / 2
      };
    } else {
      state = predictor;
    }
    state.mass = state.mass.map((value, cell) => {
      if (initialDepth[cell] < 0) return value;
      const settlingRate = wet(state.depth, cell) ? settlingVelocity / state.depth[cell] : 0;
      const exponent = (decayRate + settlingRate) * duration;
      reactionLoss += value * -Math.expm1(-exponent) * area[cell];
      return value * Math.exp(-exponent);
    });
  }
  const mass = state.mass;
  const validity = Uint32Array.from(state.depth, (_, cell) =>
    Number(validPlan && wet(state.depth, cell))
  );
  const concentration = mass.map((value, cell) =>
    validity[cell] ? value / state.depth[cell] : NaN
  );
  const boundViolationCount = concentration.filter(
    value => value < -boundTolerance || value - maximumConcentration > boundTolerance
  ).length;
  const sumMass = (values: Float64Array) =>
    values.reduce((sum, value, cell) => sum + value * area[cell], 0);
  const initialTotal = sumMass(initialMass);
  const finalTotal = sumMass(mass);
  const massBalance = {
    initialMass: initialTotal,
    totalMass: finalTotal,
    inflow: state.inflow,
    outflow: state.outflow,
    reactionLoss,
    residual: finalTotal + state.outflow + reactionLoss - state.inflow - initialTotal
  };
  return {
    mass,
    concentration,
    validity,
    iterationCount,
    iterationLimitReached,
    simulatedTime,
    boundViolationCount,
    massBalance,
    complete: Number(validPlan && !iterationLimitReached && boundViolationCount === 0),
    converged: Number(validPlan && !iterationLimitReached),
    statusValidity: Number(validPlan)
  };
}

export function makeIncreasingLatitudeTransportCase() {
  const input = makeTracerCase(2, 2, {
    grid: {width: 2, height: 2, affine: [0.05, 0, -10, 0, 0.05, 60], pixelInterpretation: 'area'},
    cellSizeMode: 'geographic',
    depth: [1, 1.5, 2, 1],
    mass: [1, 2, 3, 0.5],
    faceDischargeY: [0, 0, 1800000, -1600000, 0, 0],
    settings: {timeStep: 1, diffusivity: 1500000}
  });
  // Independent one-step calculation using WGS84 radii at row centers 60.025° and 60.075°
  // and width at the intervening face 60.05°. With diffusion, cell 1 gains 174,897
  // mass units from cell 3 but loses 999,076 to cell 0, despite zero X discharge.
  return {
    input,
    expectedWithDiffusion: [0.972578696, 1.946931061, 2.898313853, 0.682297571],
    expectedAdvectionOnly: [0.884097883, 2.051512052, 3.116076611, 0.448410395]
  };
}

export function makeBoundaryDecayCase(): TracerTransportCase {
  return makeTracerCase(1, 1, {
    mass: [1],
    faceDischargeX: [8, 8],
    boundary: 'open',
    settings: {timeStep: 1, decayRate: 1},
    maximumIterations: 9
  });
}

export function makeRunoffHandoffCase(scheme: GPURasterTracerTransportScheme): TracerTransportCase {
  return makeTracerCase(2, 1, {
    mass: [1, 1],
    faceDischargeX: [0, 0.99, 0],
    carrier: 'continuity',
    scheme,
    settings: {timeStep: 1},
    maximumIterations: 160
  });
}

export function makeSubUlpTransferCase(): TracerTransportCase {
  return makeTracerCase(4, 1, {
    mass: [1, 0, 0, 0],
    faceDischargeX: [0, 3 * 2 ** -19, 0, 250, 0],
    settings: {timeStep: 1},
    maximumIterations: 256
  });
}

export function makeSmallCarrierCase(): TracerTransportCase {
  const cellSize = 2 ** -40;
  return makeTracerCase(2, 1, {
    grid: {
      width: 2,
      height: 1,
      affine: [cellSize, 0, 0, 0, -cellSize, 0],
      pixelInterpretation: 'area'
    },
    mass: [1, 0],
    depth: [2 ** -80, 2 ** -80],
    faceDischargeX: [0, 2 ** -81, 0],
    settings: {timeStep: 2 ** -80, dryDepth: 0},
    maximumIterations: 1
  });
}

export function makeLongIntervalCase(): TracerTransportCase {
  return makeTracerCase(1, 1, {
    mass: [1],
    faceDischargeX: [0, 4],
    boundary: 'open',
    settings: {timeStep: 2 ** 126},
    maximumIterations: 1
  });
}

export function makeLargeDecayCase(): TracerTransportCase {
  return makeTracerCase(1, 1, {
    mass: [1e30],
    settings: {timeStep: 1, decayRate: 110},
    maximumIterations: 1
  });
}

export function makeGaussianTransportCase() {
  const width = 128;
  const cellSize = 0.25;
  const velocity = 1;
  const timeStep = 3;
  const diffusivity = 0.2;
  const deviation = 1.3;
  const center = 10;
  const gaussian = (column: number, time: number) => {
    const variance = deviation ** 2 + 2 * diffusivity * time;
    const distance = (column + 0.5) * cellSize - center - velocity * time;
    return (deviation / Math.sqrt(variance)) * Math.exp(-(distance ** 2) / (2 * variance));
  };
  const mass = Array.from({length: width}, (_, column) => gaussian(column, 0));
  const input = makeTracerCase(width, 1, {
    grid: {width, height: 1, affine: [cellSize, 0, 0, 0, -1, 0], pixelInterpretation: 'area'},
    mass,
    faceDischargeX: Array<number>(width + 1).fill(velocity),
    boundary: 'open',
    scheme: 'muscl',
    maximumIterations: 48,
    settings: {timeStep, diffusivity, inflowConcentration: 0, maximumConcentration: 1}
  });
  return {input, exact: mass.map((_, column) => gaussian(column, timeStep))};
}

export function makeRotatingConeCase() {
  const width = 28;
  const height = width;
  const center = width / 2;
  const offset = 5;
  const coneRadius = 4.5;
  const angularSpeed = 0.25;
  const coneAt = (column: number, row: number, centerColumn: number, centerRow: number) =>
    Math.max(0, 1 - Math.hypot(column - centerColumn, row - centerRow) / coneRadius);
  const mass = Array.from({length: width * height}, (_, cell) =>
    coneAt((cell % width) + 0.5, Math.floor(cell / width) + 0.5, center + offset, center)
  );
  const input = makeTracerCase(width, height, {
    boundary: 'open',
    scheme: 'muscl',
    maximumIterations: 72,
    mass,
    faceDischargeX: Array.from(
      {length: (width + 1) * height},
      (_, face) => -angularSpeed * (Math.floor(face / (width + 1)) + 0.5 - center)
    ),
    faceDischargeY: Array.from(
      {length: width * (height + 1)},
      (_, face) => angularSpeed * ((face % width) + 0.5 - center)
    ),
    settings: {
      timeStep: Math.PI / (2 * angularSpeed),
      inflowConcentration: 0,
      maximumConcentration: 1
    }
  });
  return {
    input,
    exact: mass.map((_, cell) =>
      coneAt((cell % width) + 0.5, Math.floor(cell / width) + 0.5, center, center + offset)
    )
  };
}

export function relativeTracerError(
  actual: ArrayLike<number>,
  expected: readonly number[]
): number {
  let error = 0;
  let scale = 0;
  for (const [index, reference] of expected.entries()) {
    error += Math.abs(actual[index] - reference);
    scale += Math.abs(reference);
  }
  return error / scale;
}
