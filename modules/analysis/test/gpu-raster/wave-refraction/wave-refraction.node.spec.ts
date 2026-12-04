// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {describe, expect, it} from 'vitest';
import {
  computeWaveBreakingOnCPU,
  computeWaveRefractionOnCPU,
  getDeepWaterWaveGroupSpeed,
  getGPUWaveRefractionParameterValues,
  getWaveDirectionBins,
  getWaveGroupSpeed,
  getWaveNumber,
  getWavePhaseSpeed,
  getWaveTravelVector,
  GPU_WAVE_REFRACTION_PARAMETER_LENGTH,
  WAVE_GRAVITY
} from '../../../src/raster-analysis/wave-refraction/index';
import {makeHeadlandFixture, makePlanarBeach, makeWaveGrid} from './wave-refraction-fixtures';

// The oracle below is Snell's law and conservation of energy flux between orthogonals for
// straight, parallel contours. It is independent of the ray integration and the deposit.
function getSnellExpectation(
  angularFrequency: number,
  incidence: number,
  boundaryDepth: number,
  depth: number
) {
  const refracted = Math.asin(
    (Math.sin(incidence) * getWavePhaseSpeed(angularFrequency, depth)) /
      getWavePhaseSpeed(angularFrequency, boundaryDepth)
  );
  const energyRatio =
    (getWaveGroupSpeed(angularFrequency, boundaryDepth) /
      getWaveGroupSpeed(angularFrequency, depth)) *
    (Math.cos(incidence) / Math.cos(refracted));
  return {refracted, energyRatio};
}

describe('wave dispersion', () => {
  it('satisfies the dispersion relation from shallow to deep water', () => {
    for (const period of [4, 8, 12, 16, 22]) {
      const angularFrequency = (2 * Math.PI) / period;
      for (const depth of [0.1, 1, 5, 20, 100, 1000, 5000]) {
        const waveNumber = getWaveNumber(angularFrequency, depth);
        const ratio =
          (WAVE_GRAVITY * waveNumber * Math.tanh(waveNumber * depth)) / angularFrequency ** 2;
        expect(Math.abs(ratio - 1)).toBeLessThan(1e-12);
      }
    }
  });

  it('reaches the deep-water limits and the shoaling minimum', () => {
    const angularFrequency = (2 * Math.PI) / 10;
    expect(getWavePhaseSpeed(angularFrequency, 5000)).toBeCloseTo(
      WAVE_GRAVITY / angularFrequency,
      9
    );
    expect(getWaveGroupSpeed(angularFrequency, 5000)).toBeCloseTo(
      getDeepWaterWaveGroupSpeed(angularFrequency),
      9
    );
    // The shoaling coefficient sqrt(cg0 / cg) has the textbook minimum 0.9129.
    let minimum = Infinity;
    for (let depth = 1; depth < 200; depth += 0.05) {
      minimum = Math.min(
        minimum,
        Math.sqrt(
          getDeepWaterWaveGroupSpeed(angularFrequency) / getWaveGroupSpeed(angularFrequency, depth)
        )
      );
    }
    expect(minimum).toBeCloseTo(0.9129, 3);
  });
});

describe('wave refraction parameters', () => {
  const grid = makeWaveGrid(8, 8, 25);

  it.each([
    [6, 1.61, 6.25],
    [30, 1.87, 7.01],
    [100, 1.92, 7.16]
  ])('integrates direction weights for spreading exponent %i', (spreadingExponent, peakErrorPercent, maximumErrorPercent) => {
    const halfWidth = Math.min(2.5 * Math.sqrt(2 / (spreadingExponent + 1)), Math.PI / 2);
    for (const binCount of [1, 7, 11, 15, 16]) {
      const integrated = getWaveDirectionBins(spreadingExponent, binCount, 'integrated');
      const centre = getWaveDirectionBins(spreadingExponent, binCount);
      const binWidth = (2 * halfWidth) / binCount;
      // Independent composite midpoint integral with 8192 subintervals in every bin.
      const samplesPerBin = 8192;
      const reference = integrated.map((_, bin) => {
        let sum = 0;
        for (let sample = 0; sample < samplesPerBin; sample++) {
          const offset = -halfWidth + (bin + (sample + 0.5) / samplesPerBin) * binWidth;
          sum += Math.cos(offset / 2) ** (2 * spreadingExponent);
        }
        return sum;
      });
      const total = reference.reduce((sum, weight) => sum + weight, 0);
      expect(integrated.reduce((sum, bin) => sum + bin.weight, 0)).toBeCloseTo(1, 12);
      for (const [bin, {offset, weight}] of integrated.entries()) {
        expect(offset).toBe(centre[bin].offset);
        expect(Math.abs(weight - reference[bin] / total)).toBeLessThan(1e-6);
      }
      if (binCount === 7) {
        const errors = centre.map(({weight}, bin) => 100 * (weight / (reference[bin] / total) - 1));
        // The investigation's roughly 2% estimate holds at the peak. The small tail bins
        // have larger relative errors because centre samples miss the shape across the bin.
        expect(errors[3]).toBeCloseTo(peakErrorPercent, 2);
        expect(Math.max(...errors.map(Math.abs))).toBeCloseTo(maximumErrorPercent, 2);
      }
    }
  });

  it('reweights only the existing packed direction weights', () => {
    const settings = {
      period: 10,
      directionFromDegrees: 90,
      spreadingExponent: 30,
      directionBinCount: 7
    };
    const centre = getGPUWaveRefractionParameterValues(settings, grid);
    expect(
      getGPUWaveRefractionParameterValues({...settings, directionWeighting: 'centre'}, grid)
    ).toEqual(centre);
    const integrated = getGPUWaveRefractionParameterValues(
      {...settings, directionWeighting: 'integrated'},
      grid
    );
    const bins = getWaveDirectionBins(30, 7, 'integrated');
    for (const [bin, {weight}] of bins.entries()) {
      const slot = 10 + 3 * bin;
      expect(integrated[slot]).toBe(Math.fround(weight));
      expect(integrated[slot]).not.toBe(centre[slot]);
      integrated[slot] = centre[slot];
    }
    expect(integrated).toEqual(centre);
    expect(getWaveDirectionBins(undefined, 7, 'integrated')).toEqual(
      getWaveDirectionBins(undefined, 7)
    );
    expect(() =>
      getGPUWaveRefractionParameterValues(
        {...settings, directionWeighting: 'midpoint' as 'centre'},
        grid
      )
    ).toThrow(/wave-refraction directionWeighting/);
  });

  it('packs the travel direction in grid axes for a north-up grid', () => {
    // Coming from the west travels east: +column, no row change.
    const [eastColumn, eastRow] = getWaveTravelVector(90, grid);
    expect(eastColumn).toBeCloseTo(1, 12);
    expect(eastRow).toBeCloseTo(0, 12);
    // Travelling north decreases the row on a grid whose rows advance south.
    expect(getWaveTravelVector(0, grid)[1]).toBeCloseTo(-1, 12);
    const values = getGPUWaveRefractionParameterValues(
      {period: 10, directionFromDegrees: 270},
      grid
    );
    expect(values.length).toBe(GPU_WAVE_REFRACTION_PARAMETER_LENGTH);
    expect(values[0]).toBe(25);
    expect(values[8]).toBeCloseTo(1, 6);
    expect(values[9]).toBeCloseTo(0, 6);
    expect(values[10]).toBe(1);
  });

  it('normalises direction bins and centres them on the mean', () => {
    const bins = getWaveDirectionBins(20, 9);
    expect(bins.reduce((total, bin) => total + bin.weight, 0)).toBeCloseTo(1, 12);
    expect(bins[4].offset).toBeCloseTo(0, 12);
    expect(bins[4].weight).toBeGreaterThan(bins[0].weight);
    expect(bins[0].offset).toBeCloseTo(-bins[8].offset, 12);
  });

  it('rejects grids and settings outside the named limits', () => {
    expect(() =>
      getGPUWaveRefractionParameterValues({period: 0, directionFromDegrees: 270}, grid)
    ).toThrow(/wave-refraction period/);
    expect(() =>
      getGPUWaveRefractionParameterValues(
        {period: 10, directionFromDegrees: 270, directionBinCount: 17},
        grid
      )
    ).toThrow(/wave-refraction directionBinCount/);
    const stretched = {...grid, affine: [25, 0, 0, 0, -30, 200] as const};
    expect(() =>
      getGPUWaveRefractionParameterValues({period: 10, directionFromDegrees: 270}, stretched)
    ).toThrow(/wave-refraction grid cells must be square/);
  });
});

it('places the headland shadow edge within one degree of the tangent at 9.1 km', () => {
  const {grid, elevation, receiver, tangentBearing, tangentDistance} = makeHeadlandFixture();
  expect(tangentDistance / 1000).toBeCloseTo(9.12, 2);
  const angles = [-2, -1, -0.5, 0, 0.5, 1, 2].map(offset => tangentBearing + offset);
  const ratios = angles.map(
    directionFromDegrees =>
      computeWaveRefractionOnCPU({
        grid,
        elevation,
        settings: {period: 5, directionFromDegrees},
        raysPerCell: 6
      }).energyRatio[receiver]
  );
  expect(ratios[0]).toBeGreaterThan(0.9);
  expect(ratios[ratios.length - 1]).toBeLessThan(0.1);
  const firstShadow = ratios.findIndex(ratio => ratio < 0.5);
  expect(firstShadow).toBeGreaterThan(0);
  const lit = firstShadow - 1;
  const fraction = (ratios[lit] - 0.5) / (ratios[lit] - ratios[firstShadow]);
  const transition = angles[lit] + fraction * (angles[firstShadow] - angles[lit]);
  expect(Math.abs(transition - tangentBearing)).toBeLessThan(1);
});

describe('CPU wave refraction over a planar beach', () => {
  const width = 200;
  const height = 240;
  const cellSize = 25;
  const period = 12;
  const angularFrequency = (2 * Math.PI) / period;
  const grid = makeWaveGrid(width, height, cellSize);
  const elevation = makePlanarBeach(width, height, cellSize, 0.02);
  const boundaryDepth = -elevation[0];

  it('matches Snell refraction and shoaling for oblique incidence', () => {
    // Coming from 240 degrees travels toward 60: 30 degrees off the shore normal (east).
    const result = computeWaveRefractionOnCPU({
      grid,
      elevation,
      settings: {period, directionFromDegrees: 240},
      raysPerCell: 6
    });
    const incidence = Math.PI / 6;
    // The waves travel north-east, so rays also enter through the south edge in shallow water.
    // This row is reached only by rays that entered through the deep west edge.
    const row = 40;
    for (const column of [20, 60, 100, 140, 170, 185]) {
      const cell = row * width + column;
      const expected = getSnellExpectation(
        angularFrequency,
        incidence,
        boundaryDepth,
        -elevation[cell]
      );
      expect(result.validity[cell]).toBe(1);
      expect(Math.abs(result.energyRatio[cell] / expected.energyRatio - 1)).toBeLessThan(0.04);
      // Angle from east toward north; rows advance south, so north is the negative row axis.
      const angle = Math.atan2(-result.direction[cell * 2 + 1], result.direction[cell * 2]);
      expect(Math.abs(angle - expected.refracted)).toBeLessThan((0.5 * Math.PI) / 180);
      expect(result.boundaryShare[cell]).toBe(0);
    }
    expect(result.iterationLimitReached).toBe(0);
  });

  it('conserves shore-normal flux and times the front for normal incidence', () => {
    const result = computeWaveRefractionOnCPU({
      grid,
      elevation,
      settings: {period, directionFromDegrees: 270}
    });
    const row = 120;
    let expectedArrival = 0;
    for (let column = 0; column < 190; column++) {
      const cell = row * width + column;
      const depth = -elevation[cell];
      if ([10, 80, 150, 189].includes(column)) {
        const flux = result.energyRatio[cell] * getWaveGroupSpeed(angularFrequency, depth);
        expect(flux / getWaveGroupSpeed(angularFrequency, boundaryDepth)).toBeCloseTo(1, 2);
        expect(result.rayDensity[cell]).toBeCloseTo(1, 2);
        // The front reaches a cell centre after the integral of slowness from the west edge.
        const centreArrival =
          expectedArrival + (0.5 * cellSize) / getWavePhaseSpeed(angularFrequency, depth);
        expect(Math.abs(result.arrivalTime[cell] / centreArrival - 1)).toBeLessThan(0.01);
      }
      expectedArrival += cellSize / getWavePhaseSpeed(angularFrequency, depth);
    }
  });

  it('marks dry cells invalid and attributes shallow-boundary energy', () => {
    const result = computeWaveRefractionOnCPU({
      grid,
      elevation,
      // Travelling north along the shore: every ray enters through the south edge, and those that
      // start inshore of the deep-water depth are flagged.
      settings: {period, directionFromDegrees: 180, deepWaterDepth: 40}
    });
    const dry = 120 * width + (width - 2);
    expect(result.validity[dry]).toBe(0);
    expect(result.energyRatio[dry]).toBe(0);
    expect(Number.isNaN(result.arrivalTime[dry])).toBe(true);
    // 40 m of depth lies 2000 m offshore, 80 cells inside the shoreline at column 196.
    expect(result.boundaryShare[230 * width + 180]).toBeGreaterThan(0.99);
    expect(result.boundaryShare[230 * width + 20]).toBe(0);
  });

  it('reports rays that exhaust the step capacity', () => {
    const result = computeWaveRefractionOnCPU({
      grid,
      elevation,
      settings: {period, directionFromDegrees: 270},
      maximumSteps: 16
    });
    expect(result.iterationLimitReached).toBe(1);
  });
});

describe('CPU wave breaking', () => {
  it('adds component energies and saturates at the breaker index', () => {
    // Depths 20 m, 2 m, 1 m and a dry cell.
    const elevation = new Float32Array([-20, -2, -1, 0.5]);
    const result = computeWaveBreakingOnCPU({
      elevation,
      components: [
        {
          energyRatio: new Float32Array([1, 1, 1, 1]),
          direction: new Float32Array([1, 0, 1, 0, 1, 0, 1, 0])
        },
        {
          energyRatio: new Float32Array([4, 0, 0, 0]),
          direction: new Float32Array([0, 1, 0, 1, 0, 1, 0, 1])
        }
      ],
      settings: {heights: [1.5, 1], breakerIndex: 0.42}
    });
    // sqrt(1.5^2 * 1 + 1^2 * 4) = 2.5 m, far below saturation in 20 m.
    expect(result.unbrokenHeight[0]).toBeCloseTo(2.5, 6);
    expect(result.significantHeight[0]).toBeCloseTo(2.5, 6);
    expect(result.breakingFraction[0]).toBeCloseTo(((2.5 * Math.SQRT1_2) / (0.42 * 20)) ** 4, 8);
    // The mean direction weights (1, 0) by 2.25 and (0, 1) by 4 of an energy of 6.25. Its length,
    // 0.73, says the two trains do not travel the same way.
    expect(result.direction[0]).toBeCloseTo(2.25 / 6.25, 6);
    expect(result.direction[1]).toBeCloseTo(4 / 6.25, 6);
    // One train alone keeps its direction whole.
    expect(Array.from(result.direction.subarray(2, 4))).toEqual([1, 0]);
    // A dry cell has no direction, whatever its components hold.
    expect(Array.from(result.direction.subarray(6, 8))).toEqual([0, 0]);
    // In 2 m: Hrms = 1.06 m against a limit of 0.84 m, so the sea is saturated.
    expect(result.breakingFraction[1]).toBe(1);
    expect(result.significantHeight[1]).toBeCloseTo(0.42 * 2 * Math.SQRT2, 6);
    expect(result.unbrokenHeight[1]).toBeCloseTo(1.5, 6);
    expect(result.significantHeight[2]).toBeCloseTo(0.42 * Math.SQRT2, 6);
    expect(Array.from(result.validity)).toEqual([1, 1, 1, 0]);
    expect(result.significantHeight[3]).toBe(0);
  });

  it('carries the spread inside a train into the combined direction', () => {
    // The first train is split evenly 45 degrees either side of (1, 0), so its mean vector is
    // (cos 45, 0). The second travels along (0, 1). Their energies are equal.
    const result = computeWaveBreakingOnCPU({
      elevation: new Float32Array([-50]),
      components: [
        {energyRatio: new Float32Array([1]), direction: new Float32Array([Math.SQRT1_2, 0])},
        {energyRatio: new Float32Array([1]), direction: new Float32Array([0, 1])}
      ],
      settings: {heights: [1, 1]}
    });
    // Summing the three unit directions by energy gives (0.5 cos 45, 0.5), 54.7 degrees from the
    // column axis. Treating the first train as one direction would give 45.
    const bearing = (Math.atan2(result.direction[1], result.direction[0]) * 180) / Math.PI;
    expect(bearing).toBeCloseTo(54.7356, 3);
  });

  it('ignores a train without energy, whatever its direction holds', () => {
    const result = computeWaveBreakingOnCPU({
      elevation: new Float32Array([-50]),
      components: [
        {energyRatio: new Float32Array([1]), direction: new Float32Array([1, 0])},
        {energyRatio: new Float32Array([Number.NaN]), direction: new Float32Array([NaN, NaN])}
      ],
      settings: {heights: [1, 1]}
    });
    expect(result.unbrokenHeight[0]).toBeCloseTo(1, 6);
    expect(Array.from(result.direction)).toEqual([1, 0]);
  });

  it('decides wet and dry as the kernel does, in float32', () => {
    // In float64 the depth is 0.2500000075 and passes a 0.25 m limit; in float32 it is 0.25.
    const result = computeWaveBreakingOnCPU({
      elevation: new Float32Array([-0.15, -1e31]),
      components: [{energyRatio: new Float32Array([1, 1])}],
      settings: {heights: [1], waterLevel: 0.1, minimumDepth: 0.25}
    });
    expect(Array.from(result.validity)).toEqual([0, 0]);
    expect(() =>
      computeWaveBreakingOnCPU({
        elevation: new Float32Array([-5, -5]),
        elevationValidity: new Uint32Array([1]),
        components: [{energyRatio: new Float32Array([1, 1])}],
        settings: {heights: [1]}
      })
    ).toThrow(/elevationValidity/);
  });
});

describe('CPU wave refraction at edges and barriers', () => {
  it('lets no energy past a dry cell that one step could jump', () => {
    // A wall one cell wide. With one-cell steps a ray goes from column 2.001 to 3.001, where the
    // interpolated depth is 5 m again.
    const grid = makeWaveGrid(5, 2, 100);
    const elevation = new Float32Array([-10, -10, 0, -10, -10, -10, -10, 0, -10, -10]);
    const result = computeWaveRefractionOnCPU({
      grid,
      elevation,
      settings: {period: 10, directionFromDegrees: 270, stepSize: 1},
      raysPerCell: 1
    });
    for (const row of [0, 1]) {
      expect(result.energyRatio[row * 5 + 1]).toBeGreaterThan(0.5);
      expect(result.energyRatio[row * 5 + 3]).toBe(0);
      expect(result.energyRatio[row * 5 + 4]).toBe(0);
      expect(result.rayDensity[row * 5 + 4]).toBe(0);
    }
    expect(Array.from(result.validity)).toEqual([1, 1, 0, 1, 1, 1, 1, 0, 1, 1]);
  });

  it('keeps the whole front on a flat bed, edge cells included', () => {
    const grid = makeWaveGrid(4, 4, 100);
    const result = computeWaveRefractionOnCPU({
      grid,
      elevation: new Float32Array(16).fill(-1000),
      settings: {period: 10, directionFromDegrees: 270},
      raysPerCell: 1
    });
    // Four rays cross four cells each: sixteen cells of path, less the launch inset of 0.001.
    let total = 0;
    for (let cell = 0; cell < 16; cell++) {
      expect(result.rayDensity[cell], `cell ${cell}`).toBeCloseTo(1, 2);
      expect(result.energyRatio[cell], `cell ${cell}`).toBeCloseTo(1, 2);
      // One direction everywhere, so the mean direction has length one.
      expect(result.direction[cell * 2], `cell ${cell}`).toBeCloseTo(1, 6);
      total += result.rayDensity[cell];
    }
    expect(total).toBeCloseTo(4 * 3.999, 3);
  });

  it('shortens the mean direction where directions are spread', () => {
    const grid = makeWaveGrid(16, 16, 100);
    const result = computeWaveRefractionOnCPU({
      grid,
      elevation: new Float32Array(256).fill(-1000),
      settings: {period: 10, directionFromDegrees: 270, spreadingExponent: 5, directionBinCount: 5}
    });
    const cell = 8 * 16 + 12;
    const length = Math.hypot(result.direction[cell * 2], result.direction[cell * 2 + 1]);
    expect(length).toBeGreaterThan(0.6);
    expect(length).toBeLessThan(0.97);
  });

  it('counts a boundary cell as shallow by its own depth', () => {
    // Row 0 is 8 m deep and row 1 is 20 m, against a 10 m threshold. Rays enter at rows 0.25,
    // 0.75, 1.25 and 1.75; the second is inside the 8 m cell although the depth interpolated
    // there is 11 m.
    const grid = makeWaveGrid(4, 2, 100);
    const result = computeWaveRefractionOnCPU({
      grid,
      elevation: new Float32Array([-8, -8, -8, -8, -20, -20, -20, -20]),
      settings: {period: 10, directionFromDegrees: 270, deepWaterDepth: 10},
      raysPerCell: 2
    });
    expect(result.boundaryShare[0]).toBeGreaterThan(0.7);
    expect(result.boundaryShare[4]).toBeLessThan(0.25);
  });

  it('rejects depths and steps the kernels cannot resolve', () => {
    const grid = makeWaveGrid(8, 8, 100);
    const pack = (settings: object) =>
      getGPUWaveRefractionParameterValues(
        {period: 10, directionFromDegrees: 270, ...settings},
        grid
      );
    // The dispersion solver stops at 5 cm.
    expect(() => pack({minimumDepth: 0.01})).toThrow(/minimumDepth/);
    expect(pack({minimumDepth: 0.05})[3]).toBeCloseTo(0.05, 6);
    // On a grid 32768 cells wide a float32 coordinate moves in steps of 1/256 cell.
    const wide = makeWaveGrid(32768, 2, 100);
    expect(() =>
      getGPUWaveRefractionParameterValues(
        {period: 10, directionFromDegrees: 270, stepSize: 0.0005},
        wide
      )
    ).toThrow(/stepSize/);
    expect(() =>
      getGPUWaveRefractionParameterValues(
        {period: 10, directionFromDegrees: 270, stepSize: 0.25},
        wide
      )
    ).not.toThrow();
  });
});
