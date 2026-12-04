// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  computeWaveRefractionOnCPU,
  getGPUWaveRefractionParameterValues,
  sampleWaveBoundaryFromParent
} from '../../../src/raster-analysis/wave-refraction/index';
import {
  getSpectralDiagnosticsOracle,
  makeSpectralDiagnosticsFixture,
  makeWaveBoundary,
  makeWaveGrid
} from './wave-refraction-fixtures';

it('drops cancelled parent moments and keeps the direction of unequal opposing waves', () => {
  const grid = makeWaveGrid(8, 8, 25);
  const child = {...grid, width: 2, height: 2, affine: [25, 0, 75, 0, -25, 125] as const};
  const sample = (westEnergy: number) =>
    sampleWaveBoundaryFromParent(
      {
        grid,
        ...computeWaveRefractionOnCPU({
          grid,
          elevation: new Float32Array(64).fill(-1000),
          raysPerCell: 1,
          settings: {period: 12, directionFromDegrees: 270},
          boundary: makeWaveBoundary(grid, column =>
            column === 0 ? [westEnergy, 270] : column === 7 ? [1, 90] : [0, 0]
          )
        })
      },
      child
    );
  expect(Array.from(sample(1).energyRatio)).toEqual([0, 0, 0, 0]);
  const unbalanced = sample(1.01);
  for (const value of unbalanced.energyRatio) expect(value).toBeCloseTo(2.01, 4);
  for (const value of unbalanced.directionFromDegrees) expect(value).toBeCloseTo(270, 4);
});

it('keeps a unit sea and its density independent of step capacity on a wide short crossing', () => {
  const grid = makeWaveGrid(40000, 6, 25);
  const input = {
    grid,
    elevation: new Float32Array(grid.width * grid.height).fill(-1000),
    settings: {period: 12, directionFromDegrees: 0, stepSize: 1},
    raysPerCell: 1,
    boundary: makeWaveBoundary(grid, () => [1, 0])
  };
  for (const maximumSteps of [12, 65536]) {
    const result = computeWaveRefractionOnCPU({...input, maximumSteps});
    expect(result.energyRatio[100000]).toBeCloseTo(1, 6);
    expect(result.rayDensity[100000]).toBeCloseTo(1, 6);
    expect(result.overflow).toBe(0);
    expect(result.iterationLimitReached).toBe(0);
  }
});

it('does not flag roundoff at the physical deposit limit', () => {
  const grid = makeWaveGrid(8, 8, 25);
  const result = computeWaveRefractionOnCPU({
    grid,
    elevation: new Float32Array(64).fill(-1000),
    raysPerCell: 8,
    settings: {period: 12, directionFromDegrees: 0},
    boundary: makeWaveBoundary(grid, () => [1024, 0])
  });
  expect(result.energyRatio[27]).toBeCloseTo(1024, 3);
  expect(result.overflow).toBe(0);
});

it.each([0.1, 0.3])('accepts a coincident large-origin child with %s m cells', cellSize => {
  const grid: GPURasterMetadata = {
    ...makeWaveGrid(8, 8, cellSize),
    affine: [cellSize, 0, 500000, 0, -cellSize, 5000000]
  };
  const child: GPURasterMetadata = {
    ...grid,
    width: 4,
    height: 4,
    affine: [cellSize, 0, 500000 + 4 * cellSize, 0, -cellSize, 5000000 - 4 * cellSize]
  };
  const parent = {
    grid,
    energyRatio: new Float32Array(64).fill(1),
    direction: Float32Array.from({length: 128}, (_, word) => (word % 2 === 0 ? 1 : 0))
  };
  expect(Array.from(sampleWaveBoundaryFromParent(parent, child).energyRatio)).toEqual(
    Array(12).fill(1)
  );
  const outside: GPURasterMetadata = {
    ...child,
    affine: [cellSize, 0, child.affine[2] + cellSize / 20, 0, -cellSize, child.affine[5]]
  };
  expect(() => sampleWaveBoundaryFromParent(parent, outside)).toThrow(/extent.*pixel footprint/);
});

it('pins the lower peak bin and arrival across indistinguishable even-bin spectra', () => {
  const grid = makeWaveGrid(8, 8, 25);
  const elevation = new Float32Array(64).fill(-5000);
  const settings = {period: 12, directionFromDegrees: 270, periodBinCount: 8};
  const perturbed = {...settings, period: 12.000000000000021};
  const parameters = getGPUWaveRefractionParameterValues(settings, grid);
  expect(parameters[72]).toBe(2);
  expect(getGPUWaveRefractionParameterValues(perturbed, grid)).toEqual(parameters);
  for (const frame of [settings, perturbed]) {
    const result = computeWaveRefractionOnCPU({grid, elevation, settings: frame});
    expect(result.arrivalTime[35]).toBeCloseTo(4.43696, 4);
  }
});

it('stops an extended ray at the first dry point within a checkerboard saddle', () => {
  const grid = makeWaveGrid(8, 8, 25);
  const depth = (column: number, row: number) => {
    // Independent evaluation of the bilinear checkerboard as a product of two linear waves.
    const interpolateAxis = (coordinate: number) => {
      const sample = Math.min(7, Math.max(0, coordinate - 0.5));
      const base = Math.floor(sample);
      return (-1) ** base * (1 - 2 * (sample - base));
    };
    return interpolateAxis(column) * interpolateAxis(row);
  };
  let minimum = Infinity;
  let pathCount = 0;
  const result = computeWaveRefractionOnCPU({
    grid,
    elevation: Float32Array.from(
      {length: 64},
      (_, index) => -depth((index % 8) + 0.5, Math.floor(index / 8) + 0.5)
    ),
    boundary: makeWaveBoundary(grid, () => [1, 315]),
    raysPerCell: 8,
    settings: {period: 12, directionFromDegrees: 315, stepSize: 1, minimumDepth: 0.25},
    rayStride: 1,
    onRay: path => {
      pathCount++;
      for (let end = 2; end < path.length; end += 2) {
        for (let sample = 0; sample <= 128; sample++) {
          const fraction = sample / 128;
          minimum = Math.min(
            minimum,
            depth(
              path[end - 2] + fraction * (path[end] - path[end - 2]),
              path[end - 1] + fraction * (path[end + 1] - path[end - 1])
            )
          );
        }
      }
    }
  });
  expect(pathCount).toBeGreaterThan(8);
  expect(result.energyRatio.some(value => value > 0)).toBe(true);
  expect(minimum).toBeGreaterThan(0.25 - 1e-6);
  expect(minimum).toBeLessThan(0.25 + 1e-6);
});

it('omits energy with unavailable bearings while preserving finite zero moments', () => {
  const grid = makeWaveGrid(2, 2, 2);
  const child: GPURasterMetadata = {...grid, affine: [1, 0, 1.5, 0, -1, 2.5]};
  const parent = {
    grid,
    energyRatio: Float32Array.of(100, 1, 1, 1),
    direction: Float32Array.of(NaN, NaN, 1, 0, 1, 0, 1, 0)
  };
  const missing = sampleWaveBoundaryFromParent(parent, child);
  expect(missing.energyRatio[0]).toBe(0.75);
  expect(missing.directionFromDegrees[0]).toBe(270);
  parent.direction.set([0, 0]);
  expect(sampleWaveBoundaryFromParent(parent, child).energyRatio[0]).toBe(25.75);
});

it('rejects explicitly geographic and non-metre wave grids', () => {
  const grid = makeWaveGrid(4, 4, 0.001);
  const settings = {period: 12, periodBinCount: 3, directionFromDegrees: 270};
  for (const coordinateReferenceSystem of [
    {authority: 'EPSG:4326'},
    {
      projectionJson: {
        type: 'GeographicCRS',
        coordinate_system: {axis: [{unit: 'degree'}, {unit: 'degree'}]}
      }
    },
    {
      projectionJson: {
        type: 'ProjectedCRS',
        coordinate_system: {axis: [{unit: 'US survey foot'}, {unit: 'US survey foot'}]}
      }
    }
  ]) {
    const invalidGrid = {...grid, coordinateReferenceSystem};
    expect(() => getGPUWaveRefractionParameterValues(settings, invalidGrid)).toThrow(
      /wave-refraction.*metre/
    );
    expect(() =>
      sampleWaveBoundaryFromParent(
        {
          grid: invalidGrid,
          energyRatio: new Float32Array(16),
          direction: new Float32Array(32)
        },
        invalidGrid
      )
    ).toThrow(/wave-refraction.*metre/);
  }
});

it('rejects an extended uniform grid with an undefined one-cell gradient', () => {
  const grid = makeWaveGrid(1, 5, 25);
  expect(() =>
    computeWaveRefractionOnCPU({
      grid,
      elevation: new Float32Array(5).fill(-100),
      settings: {period: 12, periodBinCount: 3, directionFromDegrees: 270}
    })
  ).toThrow(/wave-refraction.*at least two cells/);
});

it('rejects periods whose derived angular frequencies cannot be used by float32 dispersion', () => {
  const grid = makeWaveGrid(2, 2, 25);
  for (const period of [2.4e-38, 1e-21, 1e30]) {
    expect(() =>
      getGPUWaveRefractionParameterValues(
        {period, periodBinCount: 3, directionFromDegrees: 270},
        grid
      )
    ).toThrow(/wave-refraction period/);
  }
});

it.each([
  -1, 1
])('interpolates oblique unequal moments with a partial dry footprint on row sign %i', north => {
  const grid: GPURasterMetadata = {...makeWaveGrid(2, 2, 2), affine: [2, 0, 0, 0, 2 * north, 0]};
  const child: GPURasterMetadata = {...grid, affine: [1, 0, 1.5, 0, north, 1.5 * north]};
  const parent = {
    grid,
    energyRatio: Float32Array.of(4, 2, 1, 8),
    direction: Float32Array.of(0.6, 0.8 * north, 0.8, -0.6 * north, 0, 0, -1, 0),
    validity: Uint32Array.of(1, 1, 1, 0)
  };
  const sample = sampleWaveBoundaryFromParent(parent, child);
  expect(sample.energyRatio[0]).toBe(1.75);
  // Travel moments before the common bilinear weight are east=4 and north=2.
  expect(sample.directionFromDegrees[0]).toBeCloseTo(243.43495, 4);
});

it('matches a single-period sum for both moments, a mixed shallow share and peak arrivals', () => {
  const options = makeSpectralDiagnosticsFixture();
  const actual = computeWaveRefractionOnCPU(options);
  const expected = getSpectralDiagnosticsOracle(options);
  expect(expected.boundaryShare.filter(share => share > 0.2 && share < 0.8).length).toBeGreaterThan(
    32
  );
  expect(expected.direction.some((value, word) => (word & 1) === 1 && value > 0.1)).toBe(true);
  expect(expected.direction.some((value, word) => (word & 1) === 0 && value < -0.1)).toBe(true);
  expect(Number.isFinite(expected.arrivalTime[options.westReceiver])).toBe(true);
  expect(Number.isFinite(expected.arrivalTime[options.eastReceiver])).toBe(true);
  expect(Number.isNaN(expected.arrivalTime[options.unreachedReceiver])).toBe(true);
  for (let cell = 0; cell < expected.energyRatio.length; cell++) {
    const energy = actual.energyRatio[cell];
    expect(energy).toBeCloseTo(expected.energyRatio[cell], 5);
    for (let axis = 0; axis < 2; axis++) {
      const word = 2 * cell + axis;
      expect(energy * actual.direction[word]).toBeCloseTo(
        expected.energyRatio[cell] * expected.direction[word],
        5
      );
    }
    expect(actual.boundaryShare[cell]).toBeCloseTo(expected.boundaryShare[cell], 5);
    expect(actual.arrivalTime[cell]).toBe(expected.arrivalTime[cell]);
  }
});

it('starts a near-parallel spectral ray on its true east-face chord, not the bottom line', () => {
  const grid = makeWaveGrid(4, 100000, 25);
  const settings = {
    period: 12,
    periodBinCount: 2,
    stepSize: 1,
    directionFromDegrees: 179.99994843379844
  };
  const [directionColumn, directionRow] = getGPUWaveRefractionParameterValues(
    settings,
    grid
  ).subarray(8, 10);
  const across = Math.min(0, grid.height * directionColumn) + (32 + 0.5) / 8;
  const originColumn = -across * directionRow;
  const originRow = across * directionColumn;
  const trueEntryRow = originRow + ((grid.width - originColumn) * directionRow) / directionColumn;
  expect(
    originColumn + ((grid.height - originRow) * directionColumn) / directionRow
  ).toBeGreaterThan(4.06);
  const starts: number[] = [];
  computeWaveRefractionOnCPU({
    grid,
    settings,
    elevation: new Float32Array(400000).fill(-1000),
    raysPerCell: 8,
    maximumSteps: 1,
    rayStride: 1,
    onRay: path => starts.push(path[1])
  });
  expect(starts.length).toBeGreaterThan(32);
  expect(starts[starts.length - 1]).toBeCloseTo(trueEntryRow, 0);
});

it('rejects indistinguishable nesting footprints at huge projected origins', () => {
  const grid: GPURasterMetadata = {
    ...makeWaveGrid(8, 8, 0.25),
    affine: [0.25, 0, 1e15, 0, -0.25, 1e15]
  };
  const child: GPURasterMetadata = {
    ...grid,
    width: 4,
    height: 4,
    affine: [0.25, 0, 1e15 + 1.5, 0, -0.25, 1e15 - 1]
  };
  const parent = {
    grid,
    energyRatio: new Float32Array(64).fill(1),
    direction: new Float32Array(128).fill(0.5)
  };
  expect(() => sampleWaveBoundaryFromParent(parent, child)).toThrow(
    /wave-refraction.*precision.*containment/
  );
});

it('checks the horizontal units inside compound and bound CRS definitions', () => {
  const grid = makeWaveGrid(4, 4, 0.001);
  const settings = {period: 12, periodBinCount: 3, directionFromDegrees: 270};
  const geographic = {
    type: 'GeographicCRS',
    coordinate_system: {subtype: 'ellipsoidal', axis: [{unit: 'degree'}]}
  };
  const feet = {type: 'ProjectedCRS', coordinate_system: {axis: [{unit: 'US survey foot'}]}};
  const metres = {type: 'ProjectedCRS', coordinate_system: {axis: [{unit: 'metre'}]}};
  const vertical = {type: 'VerticalCRS', coordinate_system: {axis: [{unit: 'foot'}]}};
  const compoundWKT =
    'COMPD_CS["degree plus height",GEOGCS["longitude latitude",UNIT["degree",0.0174532925199433]],VERT_CS["height",UNIT["metre",1]]]';
  const boundWKT =
    'BOUNDCRS[SOURCECRS[LOCAL_CS["feet",UNIT["foot",0.3048]]],TARGETCRS[LOCAL_CS["metres",UNIT["metre",1]]]]';
  for (const coordinateReferenceSystem of [
    {wellKnownText: compoundWKT},
    {wellKnownText: boundWKT},
    {projectionJson: {type: 'CompoundCRS', components: [geographic, vertical]}},
    {projectionJson: {type: 'CompoundCRS', components: [feet, vertical]}},
    {projectionJson: {type: 'BoundCRS', source_crs: feet, target_crs: metres}},
    {
      projectionJson: {
        type: 'BoundCRS',
        source_crs: {type: 'CompoundCRS', components: [geographic, vertical]},
        target_crs: metres
      }
    }
  ]) {
    const annotated = {...grid, coordinateReferenceSystem};
    expect(() => getGPUWaveRefractionParameterValues(settings, annotated)).toThrow(
      /wave-refraction.*metre/
    );
    expect(() =>
      sampleWaveBoundaryFromParent(
        {
          grid: annotated,
          energyRatio: new Float32Array(16),
          direction: new Float32Array(32)
        },
        annotated
      )
    ).toThrow(/wave-refraction.*metre/);
  }
  const valid = {
    ...grid,
    coordinateReferenceSystem: {
      projectionJson: {type: 'CompoundCRS', components: [metres, vertical]}
    }
  };
  expect(getGPUWaveRefractionParameterValues(settings, valid)[0]).toBe(Math.fround(0.001));
});

it('accepts the float32 encoding of the nominal inclusive lower angular frequency', () => {
  const grid = makeWaveGrid(4, 4, 25);
  const settings = {period: (2 * Math.PI) / 1e-4, directionFromDegrees: 270};
  expect(getGPUWaveRefractionParameterValues(settings, grid)[1]).toBe(Math.fround(1e-4));
  expect(() =>
    getGPUWaveRefractionParameterValues({...settings, period: settings.period * 1.001}, grid)
  ).toThrow(/wave-refraction period/);
});

it('does not launch a grazing spectral ray across the dry entrance', () => {
  const grid = makeWaveGrid(513, 2048, 25);
  const settings = {
    period: 12,
    periodBinCount: 2,
    stepSize: 1,
    directionFromDegrees: 0.0017923751039349884
  };
  const elevation = Float32Array.from({length: grid.width * grid.height}, (_, cell) =>
    cell < grid.width * 51 ? 0 : -0.5
  );
  const paths: Float32Array[] = [];
  const result = computeWaveRefractionOnCPU({
    grid,
    settings,
    elevation,
    raysPerCell: 8,
    rayStride: 1e6,
    maximumSteps: 1,
    onRay: path => paths.push(path)
  });
  expect(result.energyRatio.reduce((sum, energy) => sum + energy, 0)).toBe(0);
  expect(paths).toHaveLength(0);
});

const verticalHeight = {
  type: 'VerticalCRS',
  name: 'NGVD29 height (ftUS)',
  datum: {type: 'VerticalReferenceFrame', name: 'National Geodetic Vertical Datum 1929'},
  coordinate_system: {
    subtype: 'vertical',
    axis: [
      {
        name: 'Gravity-related height',
        abbreviation: 'H',
        direction: 'up',
        unit: {type: 'LinearUnit', name: 'US survey foot', conversion_factor: 1200 / 3937}
      }
    ]
  }
};

it.each([
  {projectionJson: verticalHeight},
  {
    wellKnownText:
      'VERTCRS["NGVD29 height (ftUS)",VDATUM["National Geodetic Vertical Datum 1929"],CS[vertical,1],AXIS["gravity-related height (H)",up,LENGTHUNIT["US survey foot",0.3048006096012192]]]'
  }
])('rejects standalone NGVD29 height in packing and nesting %#', coordinateReferenceSystem => {
  const grid = {...makeWaveGrid(4, 4, 1), coordinateReferenceSystem};
  const settings = {period: 12, directionFromDegrees: 270};
  const parent = {
    grid,
    energyRatio: new Float32Array(16).fill(1),
    direction: new Float32Array(32).fill(0.5)
  };
  expect
    .soft(() => getGPUWaveRefractionParameterValues(settings, grid))
    .toThrow(/wave-refraction.*metre/);
  expect(() => sampleWaveBoundaryFromParent(parent, grid)).toThrow(/wave-refraction.*metre/);
});

it.each([
  'WKT',
  'PROJJSON'
] as const)('accepts metre harbour survey axes and foot height in compound %s', encoding => {
  const spatialWkt =
    'ENGCRS["Harbour survey",EDATUM["Harbour datum"],CS[Cartesian,3],AXIS["Easting (E)",east,ORDER[1],LENGTHUNIT["metre",1]],AXIS["Northing (N)",north,ORDER[2],LENGTHUNIT["metre",1]],AXIS["Height (H)",up,ORDER[3],LENGTHUNIT["foot",0.3048]]]';
  const timeWkt =
    'TIMECRS["Survey time",TDATUM["Unix epoch",CALENDAR["proleptic Gregorian"],TIMEORIGIN[1970]],CS[TemporalMeasure,1],AXIS["Time (t)",future,TIMEUNIT["second",1]]]';
  const spatial = {
    type: 'EngineeringCRS',
    name: 'Harbour survey',
    datum: {type: 'EngineeringDatum', name: 'Harbour datum'},
    coordinate_system: {
      subtype: 'Cartesian',
      axis: [
        {name: 'Easting', abbreviation: 'E', direction: 'east', unit: 'metre'},
        {name: 'Northing', abbreviation: 'N', direction: 'north', unit: 'metre'},
        {
          name: 'Height',
          abbreviation: 'H',
          direction: 'up',
          unit: {type: 'LinearUnit', name: 'foot', conversion_factor: 0.3048}
        }
      ]
    }
  };
  const time = {
    type: 'TemporalCRS',
    name: 'Survey time',
    datum: {
      type: 'TemporalDatum',
      name: 'Unix epoch',
      calendar: 'proleptic Gregorian',
      time_origin: '1970-01-01'
    },
    coordinate_system: {
      subtype: 'TemporalMeasure',
      axis: [{name: 'Time', abbreviation: 't', direction: 'future', unit: 'second'}]
    }
  };
  const coordinateReferenceSystem =
    encoding === 'WKT'
      ? {wellKnownText: `COMPOUNDCRS["Harbour survey and time",${spatialWkt},${timeWkt}]`}
      : {
          projectionJson: {
            type: 'CompoundCRS',
            name: 'Harbour survey and time',
            components: [spatial, time]
          }
        };
  const grid = {...makeWaveGrid(4, 4, 25), coordinateReferenceSystem};
  const parent = {
    grid,
    energyRatio: new Float32Array(16).fill(1),
    direction: new Float32Array(32).fill(0.5)
  };
  expect
    .soft(() => getGPUWaveRefractionParameterValues({period: 12, directionFromDegrees: 270}, grid))
    .not.toThrow();
  expect(sampleWaveBoundaryFromParent(parent, grid).energyRatio[0]).toBe(1);
});
