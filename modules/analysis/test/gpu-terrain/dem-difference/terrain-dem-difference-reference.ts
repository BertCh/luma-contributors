// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';

export type DEMDifferenceFixture = {
  grid: GPURasterMetadata;
  cellSizeMode?: 'uniform' | 'geographic' | 'web-mercator';
  levelOfDetection: number;
  before: Float32Array;
  after: Float32Array;
  beforeValidity?: Uint32Array;
  afterValidity?: Uint32Array;
  coverage: Float32Array;
};

const SHEARED_GRID: GPURasterMetadata = {
  width: 4,
  height: 2,
  affine: [2, 1, 100, 1, -3, 200],
  pixelInterpretation: 'area'
};

const WEB_MERCATOR_WKT = [
  'PROJCS["WGS 84 / Pseudo-Mercator",',
  'GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563]],',
  'PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]],',
  'PROJECTION["Mercator_Auxiliary_Sphere"],UNIT["metre",1]]'
].join('');

// The structured-only variants omit the projected authority ID to exercise the CRS definition.
export const WEB_MERCATOR_CRS_FIXTURES = [
  {authority: 'EPSG:3857'},
  {wellKnownText: WEB_MERCATOR_WKT},
  {
    projectionJson: {
      type: 'ProjectedCRS',
      name: 'WGS 84 / Pseudo-Mercator',
      base_crs: {
        type: 'GeographicCRS',
        name: 'WGS 84',
        datum: {
          type: 'GeodeticReferenceFrame',
          name: 'World Geodetic System 1984',
          ellipsoid: {name: 'WGS 84', semi_major_axis: 6378137, inverse_flattening: 298.257223563}
        }
      },
      conversion: {
        name: 'Popular Visualisation Pseudo-Mercator',
        method: {name: 'Popular Visualisation Pseudo Mercator'},
        parameters: []
      },
      coordinate_system: {
        subtype: 'Cartesian',
        axis: [
          {name: 'Easting', abbreviation: 'X', direction: 'east', unit: 'metre'},
          {name: 'Northing', abbreviation: 'Y', direction: 'north', unit: 'metre'}
        ]
      }
    }
  },
  {authority: 'EPSG:3857', wellKnownText: WEB_MERCATOR_WKT}
] as const satisfies readonly NonNullable<GPURasterMetadata['coordinateReferenceSystem']>[];

export const ELLIPSOIDAL_MERCATOR_CRS_FIXTURE = {
  wellKnownText: WEB_MERCATOR_WKT.replace('Mercator_Auxiliary_Sphere', 'Mercator_1SP')
};

export function getWebMercatorUnitGainFixture(): DEMDifferenceFixture {
  const centerY = 6378137 * Math.asinh(Math.tan(Math.PI / 3));
  return {
    grid: {
      width: 1,
      height: 1,
      affine: [10, 0, 0, 0, -10, centerY + 5],
      pixelInterpretation: 'area'
    },
    cellSizeMode: 'web-mercator',
    levelOfDetection: 0,
    before: Float32Array.of(10),
    after: Float32Array.of(11),
    coverage: Float32Array.of(1)
  };
}

export function getConstantFixture(change: number): DEMDifferenceFixture {
  return {
    grid: SHEARED_GRID,
    levelOfDetection: 0,
    before: new Float32Array(8).fill(10),
    after: new Float32Array(8).fill(10 + change),
    coverage: new Float32Array(8).fill(1)
  };
}

export function getMixedFixture(): DEMDifferenceFixture {
  return {
    grid: {...SHEARED_GRID, height: 3},
    levelOfDetection: 2,
    before: new Float32Array(12).fill(10),
    after: Float32Array.of(14, 4, 12, 8, 11, 9, 100, 100, Infinity, 99, 7, 13),
    beforeValidity: Uint32Array.of(2, 2, 2, 2, 2, 2, 0, 2, 2, 0, 2, 2),
    afterValidity: Uint32Array.of(1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1),
    coverage: Float32Array.of(1, 0.5, 1, 1, 0.5, 1, 0.25, 0.75, 0.5, 0, 0.25, 0.5)
  };
}

export function getGroundAreaFixture(
  cellSizeMode: 'geographic' | 'web-mercator',
  pixelInterpretation: 'point' | 'area'
): DEMDifferenceFixture {
  return {
    grid: {
      width: 2,
      height: 2,
      affine: cellSizeMode === 'geographic' ? [0.5, 0, 4, 0, -20, 70] : [4, 0, 4, 0, -2e6, 8e6],
      pixelInterpretation,
      coordinateReferenceSystem: {
        authority: cellSizeMode === 'geographic' ? 'EPSG:4326' : 'EPSG:3857'
      }
    },
    cellSizeMode,
    levelOfDetection: 0,
    before: Float32Array.of(3, 17, 40, 8),
    after: Float32Array.of(4, 15, 44, 5),
    coverage: Float32Array.of(0.25, 0.5, 0.5, 1)
  };
}

export function getThresholdEqualityFixture(): DEMDifferenceFixture {
  return {
    grid: {...SHEARED_GRID, width: 1, height: 1},
    levelOfDetection: 0.1,
    before: Float32Array.of(0),
    after: Float32Array.of(0.1),
    coverage: Float32Array.of(1)
  };
}

export function getCancellationFixture(): DEMDifferenceFixture {
  const after = new Float32Array(513);
  after.fill(64, 0, 256);
  after.fill(-64, 256, 512);
  after[512] = 0.125;
  const coverage = new Float32Array(513).fill(1);
  coverage[512] = 1 / 256;
  return {
    grid: {
      width: 513,
      height: 1,
      affine: [128, 0, 0, 0, -128, 0],
      pixelInterpretation: 'area'
    },
    levelOfDetection: 0,
    before: new Float32Array(513),
    after,
    coverage
  };
}

/** Independent WGS84 midpoint quadrature using the ellipsoid area element N M cos(latitude). */
export function getGroundCellArea(fixture: DEMDifferenceFixture, row: number): number {
  const {grid, cellSizeMode} = fixture;
  const [columnX, rowX, , columnY, rowY, originY] = grid.affine;
  const worldArea = Math.abs(columnX * rowY - columnY * rowX);
  if (!cellSizeMode || cellSizeMode === 'uniform') return worldArea;

  const semiMajorAxis = 6378137;
  const inverseFlattening = 298.257223563;
  const flattening = 1 / inverseFlattening;
  const eccentricitySquared = flattening * (2 - flattening);
  const center = originY + rowY * (row + (grid.pixelInterpretation === 'area' ? 0.5 : 0));
  const latitude =
    cellSizeMode === 'geographic'
      ? (Math.PI / 180) * center
      : Math.atan(Math.sinh(center / semiMajorAxis));
  const sine = Math.sin(latitude);
  const cosine = Math.cos(latitude);
  const curvature = 1 - eccentricitySquared * sine * sine;
  const primeVertical = semiMajorAxis / Math.sqrt(curvature);
  const meridional = (semiMajorAxis * (1 - eccentricitySquared)) / curvature ** 1.5;
  const radiansPerUnit = cellSizeMode === 'geographic' ? Math.PI / 180 : 1 / semiMajorAxis;
  const latitudeRadiansPerUnit =
    cellSizeMode === 'geographic' ? radiansPerUnit : cosine * radiansPerUnit;
  return worldArea * radiansPerUnit * latitudeRadiansPerUnit * primeVertical * meridional * cosine;
}

/**
 * Binary64 integral over original fixture data. Sign follows xDEM's newer DEM minus older DEM
 * example. Signed net is summed directly here, independently of the two sign partitions.
 */
export function integrateDEMDifference(fixture: DEMDifferenceFixture) {
  const {grid, levelOfDetection, before, after, beforeValidity, afterValidity, coverage} = fixture;
  const thresholdWord = Math.fround(levelOfDetection);
  const terms: number[] = [];
  let invalidCount = 0;
  for (let row = 0; row < grid.height; row++) {
    const area = getGroundCellArea(fixture, row);
    for (let column = 0; column < grid.width; column++) {
      const cell = row * grid.width + column;
      const fraction = coverage[cell];
      if (fraction === 0) continue;
      const observed =
        fraction > 0 &&
        fraction <= 1 &&
        beforeValidity?.[cell] !== 0 &&
        afterValidity?.[cell] !== 0 &&
        Number.isFinite(before[cell]) &&
        Number.isFinite(after[cell]);
      if (!observed) {
        invalidCount++;
        continue;
      }
      const difference = after[cell] - before[cell];
      terms.push(
        Math.abs(Math.fround(difference)) <= thresholdWord ? 0 : difference * fraction * area
      );
    }
  }
  const validity = Number(terms.length > 0 || invalidCount === 0);
  const volume = validity
    ? [
        terms.filter(term => term > 0).reduce((sum, term) => sum + term, 0),
        terms.filter(term => term < 0).reduce((sum, term) => sum - term, 0),
        terms.reduce((sum, term) => sum + term, 0)
      ]
    : [NaN, NaN, NaN];
  return {
    volume,
    validity,
    invalidCount,
    complete: Number(validity !== 0 && invalidCount === 0),
    approximation: Number(fixture.cellSizeMode !== undefined && fixture.cellSizeMode !== 'uniform')
  };
}
