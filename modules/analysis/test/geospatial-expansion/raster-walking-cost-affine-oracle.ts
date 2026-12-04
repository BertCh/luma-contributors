// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {CPURasterWalkingCostInput} from '../../src/raster-analysis/cost-distance/cpu-raster-walking-cost-operation';
import type {RasterWalkingCostOperationProps} from '../../src/raster-analysis/cost-distance/gpu-raster-walking-cost-operation';
import {getGPURasterWalkingCostParameterValues} from '../../src/raster-analysis/gpu-raster-walking-cost';
import {createWalkingProps} from './raster-walking-cost-operation-fixture';

type WalkingAffineCase = {
  name: string;
  grid: RasterWalkingCostOperationProps['grid'];
  cellSizeMode?: RasterWalkingCostOperationProps['cellSizeMode'];
  expectedCosts: readonly number[];
};

const SEMI_MAJOR_AXIS = 6378137;
const FLATTENING = 1 / 298.257223563;
const ECCENTRICITY_SQUARED = FLATTENING * (2 - FLATTENING);
const UNIFORM_DIAGONAL = Math.sqrt(125);

/** WGS84 ground lengths using the radii of curvature and a step's angular increments. */
function getGroundLengths(
  latitude: number,
  longitudeIncrement: number,
  latitudeIncrement: number
): readonly [east: number, north: number] {
  const curvature = 1 - ECCENTRICITY_SQUARED * Math.sin(latitude) ** 2;
  const primeVerticalRadius = SEMI_MAJOR_AXIS / Math.sqrt(curvature);
  const meridianRadius = (SEMI_MAJOR_AXIS * (1 - ECCENTRICITY_SQUARED)) / curvature ** 1.5;
  return [
    longitudeIncrement * primeVerticalRadius * Math.cos(latitude),
    latitudeIncrement * meridianRadius
  ];
}

function getGeographicStep(latitudeDegrees: number): readonly [number, number] {
  return getGroundLengths((latitudeDegrees * Math.PI) / 180, Math.PI / 180, Math.PI / 90);
}

function getMercatorStep(northing: number): readonly [number, number] {
  const latitude = Math.atan(Math.sinh(northing / SEMI_MAJOR_AXIS));
  return getGroundLengths(
    latitude,
    180000 / SEMI_MAJOR_AXIS,
    (250000 * Math.cos(latitude)) / SEMI_MAJOR_AXIS
  );
}

/** The center source reaches the eight neighbours directly on these grids. */
function getNeighborCosts(
  upperStep: readonly [number, number],
  centerEast: number,
  lowerStep: readonly [number, number]
): number[] {
  const upperDiagonal = Math.hypot(...upperStep);
  const lowerDiagonal = Math.hypot(...lowerStep);
  return [
    upperDiagonal,
    upperStep[1],
    upperDiagonal,
    centerEast,
    0,
    centerEast,
    lowerDiagonal,
    lowerStep[1],
    lowerDiagonal
  ];
}

export const ORDINARY_WALKING_GRID: WalkingAffineCase['grid'] = {
  width: 3,
  height: 3,
  affine: [5, 0, 50, 0, -10, 100],
  pixelInterpretation: 'area'
};

export const ORDINARY_WALKING_CARDINAL_WORDS = [
  [1, 0x41200000],
  [3, 0x40a00000],
  [4, 0x00000000],
  [5, 0x40a00000],
  [7, 0x41200000]
] as const;

export const ROTATED_WALKING_GRID: WalkingAffineCase['grid'] = {
  ...ORDINARY_WALKING_GRID,
  // Column (3, 4) and row (8, -6) have lengths 5 and 10. Both diagonals square to 125.
  affine: [3, 8, 50, 4, -6, 100]
};

const NEAR_LIMIT_AFFINE = [3, -6, 0, 6, 3.000007390975952, 0] as const;

const UNIFORM_WALKING_COSTS = [
  UNIFORM_DIAGONAL,
  10,
  UNIFORM_DIAGONAL,
  5,
  0,
  5,
  UNIFORM_DIAGONAL,
  10,
  UNIFORM_DIAGONAL
];

export const WALKING_AFFINE_CASES: readonly WalkingAffineCase[] = [
  {
    name: 'axis-aligned uniform',
    grid: ORDINARY_WALKING_GRID,
    expectedCosts: UNIFORM_WALKING_COSTS
  },
  {
    name: 'rotated perpendicular uniform',
    grid: ROTATED_WALKING_GRID,
    expectedCosts: UNIFORM_WALKING_COSTS
  },
  {
    name: 'packed axes just inside the orthogonality limit',
    grid: {...ORDINARY_WALKING_GRID, width: 2, height: 1, affine: NEAR_LIMIT_AFFINE},
    // Abs(cosine) is about 9.855e-7. The only step follows the (3, 6) column axis.
    expectedCosts: [0, Math.sqrt(45)]
  },
  {
    name: 'geographic area pixels',
    grid: {...ORDINARY_WALKING_GRID, affine: [1, 0, 4, 0, -2, 70]},
    cellSizeMode: 'geographic',
    // Row centers are 69°, 67°, 65°. Vertical and diagonal steps use 68° or 66°.
    expectedCosts: getNeighborCosts(
      getGeographicStep(68),
      getGeographicStep(67)[0],
      getGeographicStep(66)
    )
  },
  {
    name: 'Web Mercator point pixels',
    grid: {
      ...ORDINARY_WALKING_GRID,
      affine: [180000, 0, 600, 0, -250000, 11000000],
      pixelInterpretation: 'point'
    },
    cellSizeMode: 'web-mercator',
    // Row centers are 11000000, 10750000, 10500000. The outer steps use the midpoints.
    expectedCosts: getNeighborCosts(
      getMercatorStep(10875000),
      getMercatorStep(10750000)[0],
      getMercatorStep(10625000)
    )
  }
];

export function createWalkingAffineProps(
  grid: WalkingAffineCase['grid'],
  cellSizeMode?: WalkingAffineCase['cellSizeMode']
): RasterWalkingCostOperationProps {
  return {
    ...createWalkingProps('grass'),
    grid,
    cellSizeMode,
    model: {kind: 'grass', coefficients: [1, 0, 0, 0], downhillSlopeThreshold: -0.25},
    maximumIterations: 3
  };
}

export function createWalkingAffineInput(
  props: RasterWalkingCostOperationProps,
  source = Math.floor((props.grid.width * props.grid.height - 1) / 2)
): CPURasterWalkingCostInput {
  const length = props.grid.width * props.grid.height;
  const sources = new Uint32Array(length);
  sources[source] = 1;
  return {
    elevation: {
      id: 'elevation',
      format: 'float32',
      values: new Float32Array(length),
      validity: new Uint32Array(length).fill(1)
    },
    friction: {
      id: 'friction',
      format: 'float32',
      values: new Float32Array(length),
      validity: new Uint32Array(length).fill(1)
    },
    sources,
    // Unit distance coefficient, flat elevation and zero friction isolate ground step length.
    parameters: getGPURasterWalkingCostParameterValues(
      {model: props.model, frictionWeight: 0},
      props.grid
    )
  };
}

export const WALKING_AFFINE_REPLAY_CASES = [
  'rotated geographic update',
  'raw uniform shear',
  'raw packed angle just outside the limit',
  'raw collapsed uniform axis'
] as const;

export function createWalkingAffineReplay(scene: (typeof WALKING_AFFINE_REPLAY_CASES)[number]) {
  const geographic = scene === 'rotated geographic update';
  const grid = {
    width: 2,
    height: 1,
    affine: [1, 0, 0, 0, -1, 60],
    pixelInterpretation: 'point'
  } as const;
  const props = createWalkingAffineProps(grid, geographic ? 'geographic' : 'uniform');
  const input = createWalkingAffineInput(props, 0);
  let invalidParameters: CPURasterWalkingCostInput['parameters'] = input.parameters.slice();
  if (geographic) {
    // Perpendicular axes pass the mode-independent packer. The latitude of a horizontal
    // step's midpoint would be 60.5°, so the row-only geographic mode must refuse this block.
    invalidParameters = getGPURasterWalkingCostParameterValues(
      {model: props.model},
      {...grid, affine: [1, 1, 0, 1, -1, 60]}
    );
  } else if (scene === 'raw uniform shear') {
    invalidParameters[1] = 1;
  } else if (scene === 'raw packed angle just outside the limit') {
    // The next f32 row-Y word crosses the threshold, to about 1.017e-6.
    invalidParameters.set([
      NEAR_LIMIT_AFFINE[0],
      NEAR_LIMIT_AFFINE[1],
      NEAR_LIMIT_AFFINE[3],
      NEAR_LIMIT_AFFINE[4] + 2 ** -22
    ]);
  } else {
    // Each half-subnormal component rounds to zero in the parameter view.
    invalidParameters[0] = 2 ** -150;
    invalidParameters[2] = 2 ** -150;
  }
  const recoveredParameters = getGPURasterWalkingCostParameterValues(
    {model: props.model},
    {...grid, affine: [2, 0, 0, 0, -1, 60]}
  );
  const step = geographic ? getGeographicStep(60)[0] : 1;
  return {
    props,
    input,
    frames: [
      {parameters: input.parameters, cost: step, invalid: 0, rounds: 2},
      {parameters: invalidParameters, cost: Infinity, invalid: 1, rounds: 1},
      {parameters: recoveredParameters, cost: 2 * step, invalid: 0, rounds: 2}
    ]
  };
}
