// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {describe, expect, it} from 'vitest';
import {makeGPURasterMetadata} from '../../../src/raster-analysis/raster-grid/gpu-raster-grid';
import {
  getWaveGroupSpeed,
  WAVE_GRAVITY
} from '../../../src/raster-analysis/wave-refraction/wave-dispersion';
import {
  buildNearshoreWaveComponents,
  computeNearshoreWavesOnCPU,
  getGPUNearshoreWavesParameterValues,
  getNearshoreWavesTimeStep
} from '../../../src/raster-analysis/nearshore-waves/index';
import {
  CPUWaveModel,
  resolveNearshoreComponents
} from '../../../src/raster-analysis/nearshore-waves/cpu-wave-model';
import {resolveNearshoreWavesOptions} from '../../../src/raster-analysis/nearshore-waves/nearshore-waves-parameters';

describe('nearshore waves CPU', () => {
  it('preserves a lake at rest over a bumpy bed and a wet/dry shore', () => {
    const width = 25;
    const height = 15;
    const grid = makeGPURasterMetadata({width, height, cellSize: 1});
    const waterLevel = 0.13;
    const elevation = Float32Array.from(
      {length: width * height},
      (_, index) => 0.09 * ((index % width) - 15) + 0.6 * Math.sin(index * 0.66)
    );
    const result = computeNearshoreWavesOnCPU({
      grid,
      elevation,
      maximumDepth: 3,
      frames: [{timeStep: 0.04, steps: 200, waterLevel}]
    });
    expect(result.unstable).toBe(false);
    expect(result.wet.includes(0)).toBe(true);
    expect(result.wet.includes(1)).toBe(true);
    for (let index = 0; index < elevation.length; index++) {
      const bed = Math.fround(elevation[index] - Math.fround(waterLevel));
      expect(result.surfaceElevation[index]).toBe(Math.max(bed, 0));
      expect(result.velocity[2 * index]).toBe(0);
      expect(result.velocity[2 * index + 1]).toBe(0);
    }
  });

  it('preserves a dry depression behind a sill below the still-water datum', () => {
    const width = 12;
    const grid = makeGPURasterMetadata({width, height: 2, cellSize: 1});
    const elevation = Float32Array.from({length: width * 2}, (_, index) => {
      const column = index % width;
      return column < 4 ? -1 : column < 6 ? 0.1 : -0.25;
    });
    const initialState = new Float32Array(4 * elevation.length);
    for (let index = 0; index < elevation.length; index++) {
      initialState[4 * index] = index % width < 4 ? -0.4 : elevation[index];
    }
    const result = computeNearshoreWavesOnCPU({
      grid,
      elevation,
      initialState,
      maximumDepth: 1,
      frames: [{timeStep: 0.05, steps: 50}]
    });
    expect(result.unstable).toBe(false);
    expect(result.surfaceElevation[2]).toBe(Math.fround(-0.4));
    expect(result.surfaceElevation[8]).toBe(-0.25);
    expect(result.wet[8]).toBe(0);
    expect(result.velocity.every(value => value === 0)).toBe(true);
  });

  it('keeps a raised lake motionless and reports zero instantaneous or windowed breaking', () => {
    const width = 21;
    const grid = makeGPURasterMetadata({width, height: 7});
    const elevation = Float32Array.from({length: width * 7}, (_, cell) =>
      cell % width > 17 ? 0.6 : -0.15 + 0.1 * Math.sin(cell)
    );
    elevation[17] = NaN;
    const initialState = new Float32Array(4 * elevation.length);
    for (let cell = 0; cell < elevation.length; cell++) initialState[4 * cell] = 0.4;
    const result = computeNearshoreWavesOnCPU({
      grid,
      elevation,
      initialState,
      maximumDepth: 1,
      statistics: true,
      frames: [{timeStep: 0.05, steps: 100, breakingThreshold: 0.1, accumulateStatistics: true}]
    });
    expect(result.unstable).toBe(false);
    expect(result.surfaceElevation[0]).toBe(Math.fround(0.4));
    expect(result.velocity.every(value => value === 0)).toBe(true);
    expect(result.breaking.every(value => value === 0)).toBe(true);
    expect(result.statistics!.breakingShare.every(value => value === 0)).toBe(true);
  });

  it.each([
    0, 1, 2, 3
  ])('rolls back a CFL-violating trial at an oriented interface (%s)', orientation => {
    const incomingAlongColumns = orientation < 2;
    const width = incomingAlongColumns ? 8 : 2;
    const height = incomingAlongColumns ? 2 : 8;
    const grid = makeGPURasterMetadata({width, height});
    const elevation = new Float32Array(width * height);
    const initialState = new Float32Array(4 * elevation.length);
    for (let cell = 0; cell < elevation.length; cell++) {
      const coordinate = incomingAlongColumns ? cell % width : Math.floor(cell / width);
      const shallow = coordinate < 4 === (orientation % 2 === 0);
      elevation[cell] = shallow ? -0.3 : -1.5;
      initialState[4 * cell] = shallow ? 0.05 : 0;
    }
    const maximumDepth = 1.51;
    const props = {
      grid,
      elevation,
      maximumDepth,
      initialState,
      statistics: true,
      gauges: {cells: Uint32Array.of(3, 4), sampleCapacity: 3}
    };
    const run = (speed: number) =>
      computeNearshoreWavesOnCPU({
        ...props,
        frames: [
          {
            timeStep: getNearshoreWavesTimeStep(1, maximumDepth, speed),
            accumulateStatistics: true
          }
        ]
      });
    const stable = run(0.3);
    const rejected = run(0);
    expect(stable.unstable).toBe(false);
    expect(stable.time).toBeGreaterThan(0);
    expect(rejected.unstable).toBe(true);
    expect(rejected.time).toBe(0);
    expect(rejected.surfaceElevation).toEqual(initialState.filter((_, word) => word % 4 === 0));
    expect(rejected.gauges!.cursor).toEqual(Uint32Array.of(0, 0));
    expect(rejected.statistics!.maximumCrest.every(Number.isNaN)).toBe(true);
  });

  it('keeps blocked maker faces stationary and rejects invalid control-only frames', () => {
    const width = 24;
    const grid = makeGPURasterMetadata({width, height: 8});
    const elevation = Float32Array.from({length: grid.width * grid.height}, (_, cell) => {
      const column = cell % width;
      return column === 3 ? NaN : column === 4 ? 1 : -1;
    });
    const options = {maximumDepth: 2, waveMakerSide: 'west' as const, spongeWidth: 4};
    const model = new CPUWaveModel(
      resolveNearshoreWavesOptions('nearshore-waves', grid, options),
      elevation
    );
    const settings = {timeStep: 0.04, componentCount: 1, waveMakerDepth: 1};
    const components = resolveNearshoreComponents(Float32Array.of(0.1, 6, 270, 0), 1, 1, grid)!;
    model.reset(0);
    expect(model.step(getGPUNearshoreWavesParameterValues(settings, grid), components)).toBe(true);
    for (const blocked of [2, 3, 4]) expect(model.faceColumn[3 * width + blocked]).toBe(0);
    expect(model.faceColumn[3 * width + 1]).not.toBe(0);
    const control = computeNearshoreWavesOnCPU({
      grid,
      elevation,
      maximumDepth: 2,
      frames: [{timeStep: 0.04}, {reset: true, componentCount: 1}]
    });
    expect(control.unstable).toBe(true);
    expect(control.time).toBeCloseTo(0.04);
  });

  it('publishes newly active breaking and its share with the first committed crest', () => {
    const width = 30;
    const grid = makeGPURasterMetadata({width, height: 2});
    const result = computeNearshoreWavesOnCPU({
      grid,
      elevation: new Float32Array(2 * width).fill(-1),
      maximumDepth: 2,
      waveMakerSide: 'west',
      spongeWidth: 7,
      solidSides: CHANNEL_WALLS,
      statistics: true,
      frames: [
        {
          timeStep: 0.04,
          componentCount: 1,
          components: Float32Array.of(0.1, 3, 270, Math.PI),
          breakingThreshold: 0.0001,
          accumulateStatistics: true
        }
      ]
    });
    expect(result.unstable).toBe(false);
    expect(Math.max(...result.breaking)).toBe(1);
    for (const [cell, strength] of result.breaking.entries()) {
      expect(result.statistics!.breakingShare[cell]).toBe(Number(strength > 0));
      expect(result.statistics!.maximumCrest[cell]).toBe(result.surfaceElevation[cell]);
    }
  });

  it('conserves mass in a closed basin while wetting an initially dry step', () => {
    const width = 45;
    const grid = makeGPURasterMetadata({width, height: 2, cellSize: 1});
    const elevation = Float32Array.from({length: width * 2}, (_, index) =>
      index % width < 20 ? -0.2 : 0.25
    );
    const initialState = new Float32Array(4 * elevation.length);
    let initialMass = 0;
    for (let index = 0; index < elevation.length; index++) {
      initialState[4 * index] = index % width < 20 ? 0.6 : 0.25;
      initialMass += initialState[4 * index] - elevation[index];
    }
    const result = computeNearshoreWavesOnCPU({
      grid,
      elevation,
      initialState,
      maximumDepth: 1.2,
      frames: [{timeStep: 0.03, steps: 300}]
    });
    expect(result.unstable).toBe(false);
    expect(result.wet[22]).toBe(1);
    const finalMass = result.surfaceElevation.reduce(
      (sum, value, index) => sum + value - elevation[index],
      0
    );
    const relativeError = Math.abs(finalMass - initialMass) / initialMass;
    console.log(`closed-basin relative mass error: ${relativeError.toExponential(3)}`);
    expect(relativeError).toBeLessThan(2e-5);
  });
});

const CHANNEL_WALLS = ['first-row', 'last-row'] as const;

function getHarmonicAmplitude(result: Float32Array, offset: number, count: number): number {
  const samples = result.subarray(offset, offset + count);
  const mean = samples.reduce((sum, value) => sum + value, 0) / count;
  return Math.sqrt((2 * samples.reduce((sum, value) => sum + (value - mean) ** 2, 0)) / count);
}

describe('nearshore waves coastal dynamics', () => {
  it('shoals a linear wave on a gentle plane slope within 12% of linear theory', () => {
    const width = 600;
    const cellSize = 0.5;
    const grid = makeGPURasterMetadata({width, height: 2, cellSize});
    const offshore = 2;
    const onshore = 0.8;
    const period = 8;
    const elevation = Float32Array.from(
      {length: width * 2},
      (_, index) =>
        -offshore + (offshore - onshore) * Math.max(0, Math.min(1, ((index % width) - 200) / 175))
    );
    const result = computeNearshoreWavesOnCPU({
      grid,
      elevation,
      maximumDepth: 2.1,
      waveMakerSide: 'west',
      solidSides: CHANNEL_WALLS,
      spongeWidth: 75,
      frames: [
        {
          timeStep: 0.035,
          steps: 3300,
          waveMakerDepth: offshore,
          rampDuration: 16,
          componentCount: 1,
          components: new Float32Array([0.002, period, 270, 0])
        }
      ]
    });
    expect(result.unstable).toBe(false);
    const frequency = (2 * Math.PI) / period;
    const expected = Math.sqrt(
      getWaveGroupSpeed(frequency, offshore) / getWaveGroupSpeed(frequency, onshore)
    );
    const incident = getHarmonicAmplitude(result.surfaceElevation, 104, 67);
    const shoaled = getHarmonicAmplitude(result.surfaceElevation, 406, 44);
    const ratio = shoaled / incident;
    console.log(`linear shoaling: Hs ratio ${ratio.toFixed(4)}, expected ${expected.toFixed(4)}`);
    expect(incident).toBeGreaterThan(0.001);
    expect(Math.abs(ratio / expected - 1)).toBeLessThan(0.12);
  }, 30000);

  it('retains solitary-wave speed within 4% and amplitude within 12% over about 24 depths', () => {
    const width = 390;
    const depth = 1;
    const cellSize = 0.2;
    const amplitude = 0.08;
    const grid = makeGPURasterMetadata({width, height: 2, cellSize});
    const elevation = new Float32Array(width * 2).fill(-depth);
    const initialState = new Float32Array(4 * elevation.length);
    const speed = Math.sqrt(WAVE_GRAVITY * (depth + amplitude));
    const inverseWidth = Math.sqrt((0.75 * amplitude) / depth ** 3);
    const origin = 22;
    const profile = (position: number) =>
      amplitude / Math.cosh(inverseWidth * (position - origin)) ** 2;
    for (let index = 0; index < elevation.length; index++) {
      const column = index % width;
      const faceElevation = profile((column + 1) * cellSize + (speed * 0.009) / 2);
      initialState[4 * index] = profile((column + 0.5) * cellSize);
      initialState[4 * index + 1] = (speed * faceElevation) / (depth + faceElevation);
    }
    const result = computeNearshoreWavesOnCPU({
      grid,
      elevation,
      initialState,
      maximumDepth: 1.2,
      frames: [{timeStep: 0.009, steps: 820}]
    });
    expect(result.unstable).toBe(false);
    let crest = 0;
    for (let column = 1; column < width; column++) {
      if (result.surfaceElevation[column] > result.surfaceElevation[crest]) crest = column;
    }
    const measuredSpeed = ((crest + 0.5) * cellSize - origin) / result.time;
    const amplitudeError = Math.abs(result.surfaceElevation[crest] / amplitude - 1);
    console.log(
      `solitary: distance ${((crest + 0.5) * cellSize - origin).toFixed(2)} m, speed error ${(100 * (measuredSpeed / speed - 1)).toFixed(2)}%, amplitude error ${(100 * amplitudeError).toFixed(2)}%`
    );
    expect(Math.abs(measuredSpeed / speed - 1)).toBeLessThan(0.04);
    expect(amplitudeError).toBeLessThan(0.12);
  }, 30000);

  it('limits the reflected crest from an outgoing pulse to 12% of its initial amplitude', () => {
    const width = 260;
    const grid = makeGPURasterMetadata({width, height: 2, cellSize: 0.5});
    const elevation = new Float32Array(width * 2).fill(-1);
    const initialState = new Float32Array(4 * elevation.length);
    const amplitude = 0.001;
    for (let index = 0; index < elevation.length; index++) {
      const column = index % width;
      initialState[4 * index] = amplitude * Math.exp(-((((column + 0.5) * 0.5 - 37) / 5) ** 2));
      initialState[4 * index + 1] =
        amplitude * Math.sqrt(WAVE_GRAVITY) * Math.exp(-((((column + 1) * 0.5 - 37) / 5) ** 2));
    }
    const props = {
      grid,
      elevation,
      initialState,
      maximumDepth: 1.1,
      frames: [{timeStep: 0.05, steps: 900}]
    };
    const solid = computeNearshoreWavesOnCPU(props);
    const sponge = computeNearshoreWavesOnCPU({
      ...props,
      spongeWidth: 60,
      solidSides: CHANNEL_WALLS
    });
    expect(solid.unstable).toBe(false);
    expect(sponge.unstable).toBe(false);
    const reflected = (values: Float32Array) =>
      Math.max(...values.slice(50, 187).map(Math.abs)) / amplitude;
    console.log(
      `reflection: sponge ${reflected(sponge.surfaceElevation).toFixed(4)}, wall ${reflected(solid.surfaceElevation).toFixed(4)}`
    );
    expect(reflected(solid.surfaceElevation)).toBeGreaterThan(0.7);
    expect(reflected(sponge.surfaceElevation)).toBeLessThan(0.12);
  }, 30000);
});

describe('nearshore statistics and nesting', () => {
  it('reproduces spectral variance and phase-seed replay', () => {
    const train = {
      significantHeight: 2.4,
      peakPeriod: 8,
      directionFromDegrees: 354,
      periodBinCount: 5,
      directionBinCount: 7,
      spreadingExponent: 14,
      energyRatio: 0.64,
      seed: 91
    };
    const components = buildNearshoreWaveComponents(train);
    expect(components).toHaveLength(5 * 7 * 4);
    expect(buildNearshoreWaveComponents(train)).toEqual(components);
    const other = buildNearshoreWaveComponents({...train, seed: 92});
    let variance = 0;
    for (let index = 0; index < components.length; index += 4) {
      variance += components[index] ** 2 / 2;
      expect(components[index + 1]).toBeGreaterThan(0);
      expect(components[index + 2]).toBeGreaterThanOrEqual(0);
      expect(components[index + 2]).toBeLessThanOrEqual(360);
      expect(components[index + 3]).toBeGreaterThanOrEqual(0);
      expect(components[index + 3]).toBeLessThan(2 * Math.PI);
      expect(other.slice(index, index + 3)).toEqual(components.slice(index, index + 3));
      expect(other[index + 3]).not.toBe(components[index + 3]);
    }
    expect(variance).toBeCloseTo((train.significantHeight / 4) ** 2 * train.energyRatio, 7);
  });

  it('matches offline gauge moments, freezes the window and wraps the ring', () => {
    const grid = makeGPURasterMetadata({width: 30, height: 2});
    const elevation = new Float32Array(60).fill(-1);
    const options = {
      grid,
      elevation,
      maximumDepth: 1.2,
      waveMakerSide: 'west' as const,
      solidSides: CHANNEL_WALLS,
      spongeWidth: 8,
      statistics: true
    };
    const frame = {
      timeStep: 0.05,
      componentCount: 1,
      components: new Float32Array([0.03, 3, 270, 0.8]),
      waveMakerDepth: 1,
      steps: 40,
      resetStatistics: true,
      accumulateStatistics: true
    };
    const cells = new Uint32Array([3, 6]);
    const sampled = computeNearshoreWavesOnCPU({
      ...options,
      gauges: {cells, sampleCapacity: frame.steps},
      frames: [frame]
    });
    const continued = computeNearshoreWavesOnCPU({
      ...options,
      gauges: {cells, sampleCapacity: 7},
      frames: [frame, {...frame, steps: 4, resetStatistics: false, accumulateStatistics: false}]
    });
    expect(sampled.unstable || continued.unstable).toBe(false);
    expect(continued.statistics).toEqual(sampled.statistics);
    expect(Array.from(continued.gauges!.cursor)).toEqual([44 % 7, 7]);
    expect(continued.gauges!.time[(44 - 1) % 7]).toBeCloseTo(2.2, 6);
    for (const [gauge, cell] of cells.entries()) {
      const samples = sampled.gauges!.surfaceElevation.filter(
        (_, index) => index % cells.length === gauge
      );
      const mean = samples.reduce((sum, value) => sum + value, 0) / samples.length;
      const variance =
        samples.reduce((sum, value) => sum + (value - mean) ** 2, 0) / samples.length;
      expect(sampled.statistics!.significantHeight[cell]).toBeCloseTo(4 * Math.sqrt(variance), 7);
      expect(sampled.statistics!.maximumCrest[cell]).toBe(Math.max(...samples));
      expect(sampled.statistics!.breakingShare[cell]).toBe(0);
    }
  });

  it('bounds the Froude number at every depth when maximumFroude is set', () => {
    const width = 12;
    const grid = makeGPURasterMetadata({width, height: 2, cellSize: 4});
    const elevation = new Float32Array(width * 2).fill(-1);
    // One metre of water moving at 12 m/s: a Froude number of 3.8, above the thin-film depth.
    const initialState = new Float32Array(4 * elevation.length);
    for (let cell = 0; cell < elevation.length; cell++) initialState[4 * cell + 1] = 12;
    const options = {
      grid,
      elevation,
      initialState,
      maximumDepth: 3,
      solidSides: ['west', 'east', 'first-row', 'last-row'] as const,
      frames: [{timeStep: 0.01, steps: 1}]
    };
    const free = computeNearshoreWavesOnCPU(options);
    const bounded = computeNearshoreWavesOnCPU({...options, maximumFroude: 3});
    expect(free.unstable || bounded.unstable).toBe(false);
    const fastest = (velocity: Float32Array, surface: Float32Array) => {
      let froude = 0;
      for (let cell = 0; cell < elevation.length; cell++) {
        const depth = surface[cell] - elevation[cell];
        const speed = Math.hypot(velocity[2 * cell], velocity[2 * cell + 1]);
        froude = Math.max(froude, speed / Math.sqrt(WAVE_GRAVITY * depth));
      }
      return froude;
    };
    expect(fastest(free.velocity, free.surfaceElevation)).toBeGreaterThan(3.5);
    expect(fastest(bounded.velocity, bounded.surfaceElevation)).toBeLessThanOrEqual(3.0001);
  });

  it('slows a current by Manning drag at every depth when manningAtAllDepths is set', () => {
    const width = 64;
    const grid = makeGPURasterMetadata({width, height: 2, cellSize: 4});
    const depth = 2;
    const elevation = new Float32Array(width * 2).fill(-depth);
    const initialState = new Float32Array(4 * elevation.length);
    for (let cell = 0; cell < elevation.length; cell++) initialState[4 * cell + 1] = 2;
    const manning = 0.05;
    const options = {
      grid,
      elevation,
      initialState,
      maximumDepth: 4,
      solidSides: ['west', 'east', 'first-row', 'last-row'] as const,
      // One second: the end walls are felt 7 m, or two cells, into the row.
      frames: [{timeStep: 0.01, steps: 100, manning}]
    };
    const free = computeNearshoreWavesOnCPU(options);
    const dragged = computeNearshoreWavesOnCPU({...options, manningAtAllDepths: true});
    expect(free.unstable || dragged.unstable).toBe(false);
    const middle = 2 * (width / 2);
    // du/dt = -g n² u |u| / h^(4/3): 0.039 m/s lost in a second from 2 m/s.
    const rate = (WAVE_GRAVITY * manning ** 2 * 2) / depth ** (4 / 3);
    const expected = 2 / (1 + rate);
    expect(free.velocity[middle]).toBeCloseTo(2, 3);
    expect(dragged.velocity[middle]).toBeGreaterThan(expected - 0.004);
    expect(dragged.velocity[middle]).toBeLessThan(expected + 0.004);
  });

  it('fills the shadow of an oblique sea from a lateral maker strip, in deep water only', () => {
    const size = 48;
    const grid = makeGPURasterMetadata({width: size, height: size, cellSize: 1});
    const north = grid.affine[4] < 0 ? ('first-row' as const) : ('last-row' as const);
    const depth = 2;
    const period = 3;
    // From the north-west: the waves enter through the west and the north sides.
    const components = Float32Array.of(0.05, period, 315, 0);
    const timeStep = 0.9 * getNearshoreWavesTimeStep(1, depth + 0.5, 1);
    const frame = {
      timeStep,
      components,
      componentCount: 1,
      waveMakerDepth: depth,
      rampDuration: period
    };
    const run = (bedDepth: number, lateral: boolean, periods = 7) =>
      computeNearshoreWavesOnCPU({
        grid,
        elevation: new Float32Array(size * size).fill(-bedDepth),
        maximumDepth: depth + 0.5,
        waveMakerSide: 'west',
        lateralWaveMakerSide: lateral ? north : undefined,
        spongeWidth: 10,
        statistics: true,
        frames: [
          {...frame, steps: Math.ceil((periods * period) / timeStep)},
          {
            ...frame,
            steps: Math.ceil((3 * period) / timeStep),
            resetStatistics: true,
            accumulateStatistics: true
          }
        ]
      });
    // Past the strips on the up-wave lateral side, far from the west maker: its shadow.
    const northRow = north === 'first-row' ? 14 : size - 15;
    const probe = northRow * size + 36;
    const single = run(depth, false);
    const both = run(depth, true);
    expect(single.unstable || both.unstable).toBe(false);
    const shadowed = single.statistics!.significantHeight[probe];
    const filled = both.statistics!.significantHeight[probe];
    // A sine of 0.05 m amplitude has 4 standard deviations of 0.141 m.
    expect(filled).toBeGreaterThan(0.11);
    expect(filled).toBeLessThan(0.18);
    expect(shadowed).toBeLessThan(0.6 * filled);
    // Half the maker depth is below the gate: the lateral strip only absorbs.
    const shallow = run(0.5 * depth, false, 1);
    const gated = run(0.5 * depth, true, 1);
    expect(Array.from(gated.surfaceElevation)).toEqual(Array.from(shallow.surfaceElevation));
  }, 120000);
});
