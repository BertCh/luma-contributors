// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {describe, expect, it} from 'vitest';
import {
  computeSurfZoneMetricsOnCPU,
  getDeepWaterWavelength,
  getGPUSurfZoneMetricsParameterValues,
  GPU_SURF_ZONE_METRICS_PARAMETER_LENGTH
} from '../../../src/raster-analysis/wave-refraction/index';
import {makePlanarBeach, makeWaveGrid} from './wave-refraction-fixtures';

describe('surf zone metrics parameters', () => {
  const grid = makeWaveGrid(8, 8, 20);

  it('packs the cell size and the deep-water wavelength', () => {
    const values = getGPUSurfZoneMetricsParameterValues({period: 10, waterLevel: 0.5}, grid);
    expect(values.length).toBe(GPU_SURF_ZONE_METRICS_PARAMETER_LENGTH);
    expect(values[0]).toBe(20);
    expect(values[1]).toBe(0.5);
    expect(values[3]).toBeCloseTo(0.42, 6);
    // g T^2 / (2 pi) with g = 9.80665, worked by hand: not the function the packer calls.
    expect(values[4]).toBeCloseTo(156.07768, 3);
    expect(getDeepWaterWavelength(12)).toBeCloseTo(224.75186, 4);
  });

  it('rejects settings outside their ranges', () => {
    expect(() => getGPUSurfZoneMetricsParameterValues({period: 0}, grid)).toThrow(
      /surf-zone-metrics period/
    );
    expect(() => getGPUSurfZoneMetricsParameterValues({period: 10, breakerIndex: 0}, grid)).toThrow(
      /surf-zone-metrics breakerIndex/
    );
    // A period whose wavelength overflows float32 would reach the kernel as infinity.
    expect(() => getGPUSurfZoneMetricsParameterValues({period: 1e20}, grid)).toThrow(
      /deep-water wavelength/
    );
  });
});

describe('CPU surf zone metrics on a planar beach', () => {
  const width = 64;
  const height = 48;
  const cellSize = 10;
  const slope = 0.04;
  const period = 12;
  // Deep-water wavelength of a 12 s wave, g T^2 / (2 pi), worked by hand.
  const DEEP_WAVELENGTH = 224.75186;
  const grid = makeWaveGrid(width, height, cellSize);
  const elevation = makePlanarBeach(width, height, cellSize, slope);
  const unbrokenHeight = new Float32Array(width * height).fill(2);
  // The oracle is the closed form for a plane: depth is linear in the column, so lines of equal
  // saturation run along the shore and the bed slope is the plane's.
  const getDepth = (column: number) => slope * (width - 4 - (column + 0.5)) * cellSize;

  function run(incidenceDegrees: number) {
    const incidence = (incidenceDegrees * Math.PI) / 180;
    const direction = new Float32Array(width * height * 2);
    for (let cell = 0; cell < width * height; cell++) {
      direction[cell * 2] = Math.cos(incidence);
      direction[cell * 2 + 1] = Math.sin(incidence);
    }
    return computeSurfZoneMetricsOnCPU({
      grid,
      elevation,
      unbrokenHeight,
      direction,
      settings: {period}
    });
  }

  it('reports saturation and the Iribarren number of the plane', () => {
    const result = run(0);
    const row = 20;
    for (const column of [5, 30, 50, 57]) {
      const cell = row * width + column;
      const depth = getDepth(column);
      expect(result.validity[cell]).toBe(1);
      expect(result.saturation[cell]).toBeCloseTo((2 * Math.SQRT1_2) / (0.42 * depth), 5);
      const local = Math.min(2, 0.42 * depth * Math.SQRT2);
      expect(result.iribarren[cell]).toBeCloseTo(slope / Math.sqrt(local / DEEP_WAVELENGTH), 4);
    }
    // Offshore the sea is far from saturated; at 1 m depth it is saturated.
    expect(result.saturation[row * width + 5]).toBeLessThan(0.2);
    expect(result.saturation[row * width + 57]).toBeGreaterThan(1);
  });

  it('measures the peel angle as the angle of incidence', () => {
    for (const incidence of [0, 20, 45, 70]) {
      const result = run(incidence);
      for (const column of [5, 30, 55]) {
        expect(result.peelAngle[20 * width + column]).toBeCloseTo((incidence * Math.PI) / 180, 4);
      }
    }
  });

  it('decides wet and dry as the kernel does, in float32', () => {
    const small = makeWaveGrid(2, 1, 20);
    // In float64 the first depth is 0.2500000075 and passes a 0.25 m limit; in float32 it is
    // 0.25. The second elevation and height are outside the range the kernel takes as data.
    const result = computeSurfZoneMetricsOnCPU({
      grid: small,
      elevation: new Float32Array([-0.15, -1e31]),
      unbrokenHeight: new Float32Array([1, 1]),
      direction: new Float32Array(4),
      settings: {period: 10, waterLevel: 0.1, minimumDepth: 0.25}
    });
    expect(Array.from(result.validity)).toEqual([0, 0]);
    const huge = computeSurfZoneMetricsOnCPU({
      grid: small,
      elevation: new Float32Array([-1, -1]),
      unbrokenHeight: new Float32Array([2 ** 100, 1]),
      direction: new Float32Array(4),
      settings: {period: 10}
    });
    expect(huge.saturation[0]).toBe(0);
    expect(() =>
      computeSurfZoneMetricsOnCPU({
        grid: small,
        elevation: new Float32Array([-1, -1]),
        elevationValidity: new Uint32Array([1]),
        unbrokenHeight: new Float32Array([1, 1]),
        direction: new Float32Array(4),
        settings: {period: 10}
      })
    ).toThrow(/elevationValidity/);
  });

  it('leaves dry cells and cells without a direction undefined', () => {
    const result = run(0);
    const dry = 20 * width + (width - 2);
    expect(result.validity[dry]).toBe(0);
    expect(result.saturation[dry]).toBe(0);
    expect(result.iribarren[dry]).toBe(0);
    expect(Number.isNaN(result.peelAngle[dry])).toBe(true);
    const still = computeSurfZoneMetricsOnCPU({
      grid,
      elevation,
      unbrokenHeight,
      direction: new Float32Array(width * height * 2),
      settings: {period}
    });
    expect(Number.isNaN(still.peelAngle[20 * width + 30])).toBe(true);
  });
});
