// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createHash} from 'node:crypto';
import {describe, expect, it} from 'vitest';
import {makeGPURasterMetadata} from '../../../src/raster-analysis/raster-grid/gpu-raster-grid';
import {
  computeWaveRefractionOnCPU,
  getGPUWaveRefractionParameterValues,
  getWaveBoundaryCellIndices,
  getWaveGroupSpeed,
  getWavePeriodBins,
  GPU_WAVE_REFRACTION_MAXIMUM_PERIOD_BINS,
  GPU_WAVE_REFRACTION_PARAMETER_LENGTH,
  sampleWaveBoundaryFromParent
} from '../../../src/raster-analysis/wave-refraction/index';
import {
  getInteriorEnergyBias,
  makePlanarBeach,
  makeShoal,
  makeWaveBoundary,
  makeWaveGrid
} from './wave-refraction-fixtures';

describe('wave refraction period spread', () => {
  it('normalises frequency bins and narrows the spectrum with peak enhancement', () => {
    const period = 10;
    const peak = (2 * Math.PI) / period;
    expect(getWavePeriodBins(period, 1)).toEqual([{angularFrequency: peak, weight: 1}]);
    const peaked = getWavePeriodBins(period, 5, 3.3, [0.6, 1.4]);
    const broad = getWavePeriodBins(period, 5, 1, [0.6, 1.4]);
    for (const bins of [peaked, broad]) {
      expect(bins.reduce((sum, bin) => sum + bin.weight, 0)).toBeCloseTo(1, 12);
      expect(bins[2].angularFrequency).toBeCloseTo(peak, 12);
      expect(bins[2].weight).toBe(Math.max(...bins.map(bin => bin.weight)));
      expect(bins[1].angularFrequency - bins[0].angularFrequency).toBeCloseTo(
        bins[4].angularFrequency - bins[3].angularFrequency,
        12
      );
    }
    const getWidth = (bins: typeof peaked) =>
      Math.sqrt(
        bins.reduce(
          (variance, bin) => variance + bin.weight * (bin.angularFrequency / peak - 1) ** 2,
          0
        )
      );
    expect(getWidth(broad)).toBeGreaterThan(getWidth(peaked));
    expect(peaked[2].weight).toBeGreaterThan(broad[2].weight);
  });

  it('keeps the 56-value packing prefix and validates spectral limits', () => {
    const grid = makeWaveGrid(4, 4, 25);
    const settings = {
      period: 10,
      directionFromDegrees: 270,
      directionBinCount: 3,
      spreadingExponent: 8
    };
    const legacy = new Float32Array(56);
    const packed = getGPUWaveRefractionParameterValues(settings, grid);
    expect(getGPUWaveRefractionParameterValues(settings, grid, legacy)).toBe(legacy);
    expect(legacy).toEqual(packed.subarray(0, 56));
    const spectral = getGPUWaveRefractionParameterValues({...settings, periodBinCount: 3}, grid);
    expect(spectral.subarray(0, 56)).toEqual(legacy);
    expect(() =>
      getGPUWaveRefractionParameterValues({...settings, periodBinCount: 3}, grid, legacy)
    ).toThrow(/target/);
    expect(() => getWavePeriodBins(10, GPU_WAVE_REFRACTION_MAXIMUM_PERIOD_BINS + 1)).toThrow(
      /periodBinCount/
    );
    expect(() => getWavePeriodBins(10, 3, 0.5)).toThrow(/peakEnhancement/);
    expect(() => getWavePeriodBins(10, 3, 3.3, [1, 1])).toThrow(/frequencyRange/);
  });

  it('preserves unit energy and density on a flat deep bed with eight periods', () => {
    const grid = makeWaveGrid(32, 24, 40);
    const result = computeWaveRefractionOnCPU({
      grid,
      elevation: new Float32Array(grid.width * grid.height).fill(-5000),
      settings: {period: 14, directionFromDegrees: 270, periodBinCount: 8}
    });
    for (let row = 2; row < grid.height - 2; row++) {
      for (let column = 2; column < grid.width - 2; column++) {
        const cell = row * grid.width + column;
        expect(result.energyRatio[cell]).toBeCloseTo(1, 6);
        expect(result.rayDensity[cell]).toBeCloseTo(1, 6);
      }
    }
    expect(result.overflow).toBe(0);
  });

  it('reduces the peak behind the existing shoal as the spectrum widens', () => {
    const grid = makeWaveGrid(128, 96, 40);
    const elevation = makeShoal(128, 96, 40, 30, 6);
    const settings = {period: 14, directionFromDegrees: 270};
    const getPeak = (spectrum: {periodBinCount?: number; peakEnhancement?: number}) => {
      const {energyRatio} = computeWaveRefractionOnCPU({
        grid,
        elevation,
        settings: {...settings, ...spectrum},
        raysPerCell: 4
      });
      let maximum = 0;
      for (let row = 32; row < 64; row++) {
        for (let column = 55; column < 124; column++) {
          maximum = Math.max(maximum, energyRatio[row * grid.width + column]);
        }
      }
      return maximum;
    };
    const monochromatic = getPeak({});
    const peaked = getPeak({periodBinCount: 5, peakEnhancement: 3.3});
    const broad = getPeak({periodBinCount: 5, peakEnhancement: 1});
    expect(peaked).toBeLessThan(monochromatic);
    expect(broad).toBeLessThan(peaked);
  });

  it('conserves cross-shore flux for each period and adds their energies and moments', () => {
    const grid = makeWaveGrid(96, 112, 25);
    const elevation = makePlanarBeach(96, 112, 25, 0.03);
    const settings = {period: 12, directionFromDegrees: 250};
    const bins = getWavePeriodBins(settings.period, 5);
    const combined = computeWaveRefractionOnCPU({
      grid,
      elevation,
      settings: {...settings, periodBinCount: bins.length},
      raysPerCell: 6
    });
    const components = bins.map(bin =>
      computeWaveRefractionOnCPU({
        grid,
        elevation,
        settings: {...settings, period: (2 * Math.PI) / bin.angularFrequency},
        raysPerCell: 6
      })
    );
    const incomingCosine = Math.cos(Math.PI / 9);
    for (const column of [12, 36, 60, 84]) {
      const rowCount = 24;
      const fluxRatios = bins.map(() => 0);
      for (let row = 20; row < 20 + rowCount; row++) {
        const cell = row * grid.width + column;
        let energy = 0;
        let rowMoment = 0;
        for (const [index, bin] of bins.entries()) {
          const component = components[index];
          const localEnergy = component.energyRatio[cell];
          const localFlux = localEnergy * getWaveGroupSpeed(bin.angularFrequency, -elevation[cell]);
          const incomingFlux =
            getWaveGroupSpeed(bin.angularFrequency, -elevation[0]) * incomingCosine;
          fluxRatios[index] += (localFlux * component.direction[2 * cell]) / incomingFlux;
          energy += bin.weight * localEnergy;
          rowMoment += bin.weight * localEnergy * component.direction[2 * cell + 1];
        }
        expect(combined.energyRatio[cell]).toBeCloseTo(energy, 4);
        expect(combined.direction[2 * cell + 1]).toBeCloseTo(rowMoment / energy, 4);
      }
      // A 24-cell line samples a discrete oblique ray lattice; the flux error stays below 2%.
      for (const fluxRatio of fluxRatios)
        expect(Math.abs(fluxRatio / rowCount - 1)).toBeLessThan(0.02);
    }
    const peakBin = bins.reduce(
      (nearest, bin, index) =>
        Math.abs(bin.angularFrequency - (2 * Math.PI) / settings.period) <
        Math.abs(bins[nearest].angularFrequency - (2 * Math.PI) / settings.period)
          ? index
          : nearest,
      0
    );
    const arrivalCell = 24 * grid.width + 75;
    expect(combined.arrivalTime[arrivalCell]).toBe(components[peakBin].arrivalTime[arrivalCell]);
  });
});

describe('wave refraction varying boundary', () => {
  it('enumerates unique perimeter cells in edge order and rejects narrow grids', () => {
    expect(Array.from(getWaveBoundaryCellIndices(makeWaveGrid(2, 2, 10)))).toEqual([0, 1, 3, 2]);
    expect(Array.from(getWaveBoundaryCellIndices(makeWaveGrid(3, 5, 10)))).toEqual([
      0, 1, 2, 5, 8, 11, 14, 13, 12, 9, 6, 3
    ]);
    expect(() => getWaveBoundaryCellIndices(makeWaveGrid(1, 5, 10))).toThrow(/at least two/);
  });

  it('samples linear energy at child centres and checks CRS, orientation and containment', () => {
    const coordinateReferenceSystem = {authority: 'EPSG:32610'};
    const grid = {...makeWaveGrid(8, 8, 4), coordinateReferenceSystem};
    const childGrid = {
      ...makeGPURasterMetadata({width: 6, height: 6, cellSize: 2, origin: [8, 24]}),
      coordinateReferenceSystem
    };
    const energyRatio = Float32Array.from(
      {length: 64},
      (_, cell) => 1 + (cell % 8) / 4 + Math.floor(cell / 8) / 2
    );
    const direction = Float32Array.from({length: 128}, (_, word) => (word % 2 === 0 ? 0.8 : 0));
    const parent = {grid, energyRatio, direction};
    const boundary = sampleWaveBoundaryFromParent(parent, childGrid);
    for (const [slot, cell] of getWaveBoundaryCellIndices(childGrid).entries()) {
      const column = 1.75 + (cell % 6) / 2;
      const row = 1.75 + Math.floor(cell / 6) / 2;
      expect(boundary.energyRatio[slot]).toBe(1 + column / 4 + row / 2);
      expect(boundary.directionFromDegrees[slot]).toBe(270);
    }
    const validity = new Uint32Array(64).fill(1);
    for (const cell of [9, 10, 17, 18]) validity[cell] = 0;
    expect(sampleWaveBoundaryFromParent({...parent, validity}, childGrid).energyRatio[0]).toBe(0);
    expect(() =>
      sampleWaveBoundaryFromParent(parent, {
        ...childGrid,
        coordinateReferenceSystem: {authority: 'EPSG:32611'}
      })
    ).toThrow(/coordinate reference system/);
    expect(() =>
      sampleWaveBoundaryFromParent(parent, {...childGrid, affine: [2, 0, 8, 0, 2, 24]})
    ).toThrow(/axis orientation/);
    expect(() =>
      sampleWaveBoundaryFromParent(parent, {...childGrid, affine: [2, 0, -0.25, 0, -2, 24]})
    ).toThrow(/extent.*pixel footprint/);
  });

  it('reproduces the parent interior on a nested flat bed', () => {
    const parentGrid = makeWaveGrid(32, 32, 40);
    const childGrid = makeGPURasterMetadata({
      width: 24,
      height: 24,
      cellSize: 20,
      origin: [320, 960]
    });
    const settings = {period: 14, directionFromDegrees: 270, periodBinCount: 3};
    const parent = computeWaveRefractionOnCPU({
      grid: parentGrid,
      elevation: new Float32Array(32 * 32).fill(-1000),
      settings,
      boundary: makeWaveBoundary(parentGrid, () => [2.25, 270])
    });
    const boundary = sampleWaveBoundaryFromParent({...parent, grid: parentGrid}, childGrid);
    const child = computeWaveRefractionOnCPU({
      grid: childGrid,
      elevation: new Float32Array(24 * 24).fill(-1000),
      settings,
      boundary
    });
    for (let row = 2; row < 22; row++) {
      for (let column = 2; column < 22; column++) {
        expect(child.energyRatio[row * 24 + column]).toBeCloseTo(2.25, 6);
      }
    }
  });

  it('propagates a step along straight rays and skips unavailable or outflow entries', () => {
    const grid = makeWaveGrid(24, 24, 25);
    const elevation = new Float32Array(24 * 24).fill(-1000);
    const boundary = makeWaveBoundary(grid, (column, row) => {
      if (column === 23) return [50, 270]; // points out of the grid
      if (column !== 0) return [0, 270];
      if (row === 2) return [NaN, 270];
      if (row === 3) return [Infinity, 270];
      return [row < 12 ? 1 : 4, 270];
    });
    const result = computeWaveRefractionOnCPU({
      grid,
      elevation,
      boundary,
      settings: {period: 12, directionFromDegrees: 270},
      raysPerCell: 1
    });
    for (const column of [3, 10, 20]) {
      expect(result.energyRatio[6 * 24 + column]).toBeCloseTo(1, 6);
      expect(result.energyRatio[18 * 24 + column]).toBeCloseTo(4, 6);
      expect(result.energyRatio[2 * 24 + column]).toBe(0);
      expect(result.energyRatio[3 * 24 + column]).toBe(0);
      expect(result.rayDensity[18 * 24 + column]).toBeCloseTo(1, 6);
    }
  });

  it.each(['flat bed', 'shoal'])('agrees with a uniform front away from edges on a %s', fixture => {
    const grid = makeWaveGrid(128, 96, 40);
    const elevation =
      fixture === 'shoal' ? makeShoal(128, 96, 40, 30, 6) : new Float32Array(128 * 96).fill(-1000);
    const settings = {period: 14, directionFromDegrees: 253};
    const input = {grid, elevation, settings, raysPerCell: 6};
    const uniform = computeWaveRefractionOnCPU(input);
    const boundary = computeWaveRefractionOnCPU({
      ...input,
      boundary: makeWaveBoundary(grid, () => [1, settings.directionFromDegrees])
    });
    let maximum = 0;
    for (let row = 8; row < 88; row++) {
      for (let column = 8; column < 120; column++) {
        const cell = row * grid.width + column;
        const expected = uniform.energyRatio[cell];
        maximum = Math.max(
          maximum,
          Math.abs(boundary.energyRatio[cell] - expected) / Math.max(1, expected)
        );
      }
    }
    // The edge lattice projects at a different spacing and subcell phase than the front lattice.
    expect(maximum).toBeLessThan(fixture === 'shoal' ? 0.075 : 0.01);
    expect(
      Math.abs(getInteriorEnergyBias(grid, boundary.energyRatio, uniform.energyRatio, 8))
    ).toBeLessThan(0.002);
  });

  it('reports clipped deposits without changing geometric density', () => {
    const grid = makeWaveGrid(4, 4, 25);
    const result = computeWaveRefractionOnCPU({
      grid,
      elevation: new Float32Array(16).fill(-1000),
      settings: {period: 12, directionFromDegrees: 270},
      boundary: makeWaveBoundary(grid, () => [1e30, 270])
    });
    expect(result.overflow).toBe(1);
    expect(result.energyRatio[5]).toBeCloseTo(1024, 4);
    expect(result.rayDensity[5]).toBeCloseTo(1, 6);
  });
});

it('pins the pre-spectrum parameter prefix including the reserved word', () => {
  // Captured from 4f8e1ea2b with this grid and settings before the extended layout existed.
  const settings = {
    period: 12,
    directionFromDegrees: 240,
    directionBinCount: 7,
    spreadingExponent: 30,
    waterLevel: 1.25,
    minimumDepth: 0.5,
    stepSize: 0.75
  };
  const grid = makeWaveGrid(8, 8, 25);
  for (const target of [
    new Float32Array(56),
    new Float32Array(GPU_WAVE_REFRACTION_PARAMETER_LENGTH)
  ]) {
    getGPUWaveRefractionParameterValues(settings, grid, target);
    const prefix = new Uint8Array(target.buffer, 0, 56 * Float32Array.BYTES_PER_ELEMENT);
    expect(createHash('sha256').update(prefix).digest('hex')).toBe(
      '6a639eec09b373df3380da2e50b952eeb2504d4505e7b69384fb7b39300ec817'
    );
  }
});
