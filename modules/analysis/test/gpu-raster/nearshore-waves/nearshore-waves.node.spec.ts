// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {describe, expect, it} from 'vitest';
import {makeGPURasterMetadata} from '../../../src/raster-analysis/raster-grid/gpu-raster-grid';
import {WAVE_GRAVITY} from '../../../src/raster-analysis/wave-refraction/wave-dispersion';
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

import {
  getAiryReference,
  makeCompactSolitaryCase,
  makePlaneSlopeCase,
  makeSolitaryCase,
  measurePlaneSlope,
  measureSolitary
} from './coastal-reference';
import {
  getResetReference,
  makeNearshoreResetCases,
  RESET_HEIGHT,
  RESET_ROUNDOFF,
  RESET_WIDTH
} from './nearshore-reference';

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
    const expected = Math.sqrt(
      getAiryReference(period, offshore).groupSpeed / getAiryReference(period, onshore).groupSpeed
    );
    const incident = getHarmonicAmplitude(result.surfaceElevation, 104, 67);
    const shoaled = getHarmonicAmplitude(result.surfaceElevation, 406, 44);
    const ratio = shoaled / incident;
    console.log(`linear shoaling: Hs ratio ${ratio.toFixed(4)}, expected ${expected.toFixed(4)}`);
    expect(incident).toBeGreaterThan(0.001);
    expect(Math.abs(ratio / expected - 1)).toBeLessThan(0.12);
  }, 30000);

  it('separates incident and reflected waves and conserves forward Airy flux on a plane slope', () => {
    const {grid, elevation, options, forcing, gauges} = makePlaneSlopeCase();
    const result = computeNearshoreWavesOnCPU({
      grid,
      elevation,
      ...options,
      gauges,
      frames: [forcing]
    });
    expect(result.unstable).toBe(false);
    expect(result.gauges!.cursor).toEqual(Uint32Array.of(0, 896));
    const {offshore, onshore} = measurePlaneSlope(result.gauges!.surfaceElevation);
    expect(offshore.forward).toBeGreaterThan(0.001);
    // Allow 3% for finite cell spacing, weak nonlinearity and residual transients.
    expect(Math.abs(onshore.flux / offshore.flux - 1)).toBeLessThan(0.03);
    expect(offshore.reflection).toBeLessThan(0.03);
    expect(onshore.reflection).toBeLessThan(0.03);
  }, 60000);

  it('retains solitary-wave speed within 4% and amplitude within 12% over about 24 depths', () => {
    const {
      grid,
      elevation,
      initialState,
      maximumDepth,
      timeStep,
      steps,
      speed,
      amplitude,
      origin,
      volume,
      squaredIntegral
    } = makeSolitaryCase();
    const {width} = grid;
    const cellSize = grid.affine[0];
    const props = {grid, elevation, initialState, maximumDepth};
    const reset = computeNearshoreWavesOnCPU({
      ...props,
      frames: [{reset: true}]
    });
    const result = computeNearshoreWavesOnCPU({
      ...props,
      frames: [{timeStep, steps}]
    });
    expect(reset.unstable).toBe(false);
    for (const state of [reset, result]) {
      const measured = measureSolitary(state.surfaceElevation, width, cellSize);
      // Roundoff budget for the conserved column sum plus midpoint quadrature of the negligible tails.
      expect(Math.abs(measured.rowVolume / volume - 1)).toBeLessThan(2e-5);
      expect(Math.abs(measured.volume / (volume * grid.height * cellSize) - 1)).toBeLessThan(2e-5);
      expect(measured.rowDifference).toBe(0);
      // Allow 2% for the approximate weakly nonlinear pulse shape over the run.
      expect(Math.abs(measured.squaredIntegral / squaredIntegral - 1)).toBeLessThan(0.02);
    }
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

  it('qualifies the compact solitary pulse against the same closed-form integrals and celerity', () => {
    const {
      grid,
      elevation,
      initialState,
      maximumDepth,
      timeStep,
      steps,
      amplitude,
      origin,
      speed,
      volume,
      squaredIntegral
    } = makeCompactSolitaryCase();
    const props = {grid, elevation, initialState, maximumDepth};
    const cellSize = grid.affine[0];
    const reset = computeNearshoreWavesOnCPU({...props, frames: [{reset: true}]});
    const advanced = computeNearshoreWavesOnCPU({...props, frames: [{timeStep, steps}]});
    for (const state of [reset, advanced]) {
      expect(state.unstable).toBe(false);
      expect(state.wet).toEqual(new Uint32Array(elevation.length).fill(1));
      const measured = measureSolitary(state.surfaceElevation, grid.width, cellSize);
      expect(Math.abs(measured.rowVolume / volume - 1)).toBeLessThan(2e-5);
      expect(Math.abs(measured.volume / (volume * grid.height * cellSize) - 1)).toBeLessThan(2e-5);
      expect(measured.rowDifference).toBe(0);
      expect(Math.abs(measured.squaredIntegral / squaredIntegral - 1)).toBeLessThan(0.02);
    }
    const {crest, crestPosition} = measureSolitary(advanced.surfaceElevation, grid.width, cellSize);
    expect(advanced.time).toBe(steps * Math.fround(timeStep));
    const expectedTravel = advanced.time * speed;
    expect(Math.abs(((crest + 0.5) * cellSize - origin) / expectedTravel - 1)).toBeLessThan(0.04);
    expect(Math.abs((crestPosition - origin) / expectedTravel - 1)).toBeLessThan(0.04);
    expect(Math.abs(advanced.surfaceElevation[crest] / amplitude - 1)).toBeLessThan(0.12);
  });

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

describe('nearshore incident records and reset regressions', () => {
  const grid = makeGPURasterMetadata({width: 2, height: 2});
  const elevation = new Float32Array(4).fill(-1);

  it('preserves the realized significant height when requested bins share a packed mode', () => {
    const train = {significantHeight: 4, peakPeriod: 8, directionFromDegrees: 270, seed: 12};
    const single = buildNearshoreWaveComponents(train);
    for (const subdivision of [
      {},
      {directionBinCount: 2},
      {periodBinCount: 2, frequencyRange: [0.99999999, 1.00000001] as const},
      {directionBinCount: 2, spreadingExponent: 1e15}
    ]) {
      const components = buildNearshoreWaveComponents({...train, ...subdivision});
      const samples = Array.from({length: 64}, (_, sample) => {
        let surface = 0;
        for (let row = 0; row < components.length; row += 4) {
          surface +=
            components[row] *
            Math.cos((2 * Math.PI * sample * 8) / (64 * components[row + 1]) + components[row + 3]);
        }
        return surface;
      });
      const mean = samples.reduce((sum, value) => sum + value, 0) / samples.length;
      const variance =
        samples.reduce((sum, value) => sum + (value - mean) ** 2, 0) / samples.length;
      // Uniform samples integrate this single-frequency variance exactly; float32 amplitude
      // rounding can change the significant height by at most 4 * 2^-24 m.
      expect
        .soft(Math.abs(4 * Math.sqrt(variance) - 4), JSON.stringify(subdivision))
        .toBeLessThan(4 * 2 ** -24);
      expect.soft(components).toEqual(single);
    }
  });

  it('packs equivalent negative and positive bearings with identical canonical directions', () => {
    const train = {
      significantHeight: 1,
      peakPeriod: 8,
      directionBinCount: 2,
      spreadingExponent: 0,
      seed: 7
    };
    const positive = buildNearshoreWaveComponents({
      ...train,
      directionFromDegrees: 10
    });
    const negative = buildNearshoreWaveComponents({
      ...train,
      directionFromDegrees: -350
    });
    expect([positive[2], positive[6]]).toEqual([325, 55]);
    expect(negative).toEqual(positive);
  });

  it.each([3, 5])('accepts the public timestep bound after packing at depth %s', maximumDepth => {
    const timeStep = getNearshoreWavesTimeStep(5, maximumDepth);
    const result = computeNearshoreWavesOnCPU({
      grid: makeGPURasterMetadata({width: 2, height: 2, cellSize: 5}),
      elevation: new Float32Array(4).fill(-1.5),
      maximumDepth,
      frames: [{timeStep}]
    });
    expect(result.unstable).toBe(false);
    expect(result.time).toBe(Math.fround(timeStep));
    expect(result.surfaceElevation).toEqual(new Float32Array(4));
  });

  it('ignores face words incident on masked cells during reset', () => {
    const run = (face: number) => {
      const initialState = new Float32Array(16);
      initialState[1] = face;
      initialState[2] = face;
      initialState[9] = 0.5;
      return computeNearshoreWavesOnCPU({
        grid,
        elevation,
        maximumDepth: 2,
        initialState,
        validity: Uint32Array.of(0, 1, 1, 1),
        frames: [{reset: true}]
      });
    };
    const clear = run(0);
    expect(clear.unstable).toBe(false);
    expect(clear.surfaceElevation).toEqual(Float32Array.of(NaN, 0, 0, 0));
    expect(clear.wet).toEqual(Uint32Array.of(0, 1, 1, 1));
    expect(clear.velocity).toEqual(Float32Array.of(0, 0, 0, 0, 0.25, 0, 0.25, 0));
    expect(run(2)).toEqual(clear);
    expect(run(NaN)).toEqual(clear);
  });

  it.each([
    NaN,
    Infinity,
    -Infinity
  ])('publishes nonfinite bed %s as no-data through reset and a gauge step', maskedBed => {
    const result = computeNearshoreWavesOnCPU({
      grid,
      elevation: Float32Array.of(maskedBed, -1, 0, -1),
      maximumDepth: 2,
      gauges: {cells: Uint32Array.of(0, 1, 2, 4), sampleCapacity: 1},
      frames: [{reset: true}, {timeStep: 0.01}]
    });
    expect(result.unstable).toBe(false);
    expect(result.wet).toEqual(Uint32Array.of(0, 1, 0, 1));
    expect(result.surfaceElevation).toEqual(Float32Array.of(NaN, 0, 0, 0));
    expect(result.velocity).toEqual(new Float32Array(8));
    expect(result.gauges!.cursor).toEqual(Uint32Array.of(0, 1));
    expect(result.gauges!.surfaceElevation).toEqual(Float32Array.of(NaN, 0, 0, NaN));
  });

  it('faults at reset when a finite face velocity would overflow resident discharge', () => {
    const initialState = new Float32Array(16);
    initialState[1] = 3e38;
    const result = computeNearshoreWavesOnCPU({
      grid,
      elevation: new Float32Array(4).fill(-4),
      maximumDepth: 5,
      initialState,
      frames: [{reset: true}]
    });
    expect(result.unstable).toBe(true);
    expect(result.time).toBe(0);
    expect(result.wet).toEqual(new Uint32Array(4).fill(1));
    expect(result.velocity.every(Number.isFinite)).toBe(true);
  });
});

it('matches a float64 face-scatter and hydrostatic reference over 24 seeded beds', () => {
  const grid = makeGPURasterMetadata({
    width: RESET_WIDTH,
    height: RESET_HEIGHT,
    cellSize: 5
  });
  for (const fixture of makeNearshoreResetCases()) {
    const props = {
      grid,
      elevation: fixture.elevation,
      validity: fixture.validity,
      maximumDepth: 5
    };
    const reset = computeNearshoreWavesOnCPU({
      ...props,
      initialState: fixture.initialState,
      frames: [{reset: true, waterLevel: fixture.waterLevel}]
    });
    const expected = getResetReference(grid.width, grid.height, fixture);
    expect(reset.unstable).toBe(false);
    expect(reset.wet).toEqual(expected.wet);
    for (const [cell, surface] of expected.surface.entries()) {
      if (Number.isNaN(surface)) expect(reset.surfaceElevation[cell]).toBeNaN();
      else expect(Math.abs(reset.surfaceElevation[cell] - surface)).toBeLessThan(RESET_ROUNDOFF);
    }
    expect(
      reset.velocity.every(
        (value, word) => Math.abs(value - expected.velocity[word]) < RESET_ROUNDOFF
      )
    ).toBe(true);
    expect(reset.breaking).toEqual(new Float32Array(fixture.elevation.length));

    const restingFixture = {
      ...fixture,
      initialState: new Float32Array(fixture.initialState.length)
    };
    const restingOracle = getResetReference(grid.width, grid.height, restingFixture);
    const advance = {timeStep: 0.08, waterLevel: fixture.waterLevel};
    const resting = computeNearshoreWavesOnCPU({
      ...props,
      frames: [{...advance, reset: true}, {waterLevel: fixture.waterLevel}, advance]
    });
    expect(resting.unstable).toBe(false);
    expect(resting.time).toBe(2 * Math.fround(advance.timeStep));
    expect(resting.surfaceElevation).toEqual(Float32Array.from(restingOracle.surface));
    expect(resting.wet).toEqual(restingOracle.wet);
    expect(resting.velocity).toEqual(new Float32Array(fixture.elevation.length * 2));
    expect(resting.breaking).toEqual(new Float32Array(fixture.elevation.length));
  }
});

it('leaves the last accepted CPU state intact when component capacity is exceeded or a row is invalid', () => {
  const grid = makeGPURasterMetadata({width: 7, height: 2});
  const props = {
    grid,
    elevation: new Float32Array(14).fill(-1),
    maximumDepth: 2,
    maximumComponentCount: 2,
    waveMakerSide: 'west' as const,
    spongeWidth: 1,
    gauges: {cells: Uint32Array.of(0, 3, 14), sampleCapacity: 3},
    statistics: true
  };
  const valid = {
    timeStep: 0.04,
    componentCount: 2,
    accumulateStatistics: true,
    components: Float32Array.of(0.1, 5, 270, 0.35, 0.03, 7, 220, -0.12)
  };
  const accepted = computeNearshoreWavesOnCPU({...props, frames: [valid]});
  expect(accepted.unstable).toBe(false);
  expect(accepted.wet).toEqual(new Uint32Array(14).fill(1));
  expect(accepted.gauges!.cursor).toEqual(Uint32Array.of(1, 1));
  expect(accepted.gauges!.surfaceElevation[0]).toBeGreaterThan(0);
  expect(accepted.gauges!.surfaceElevation[2]).toBeNaN();
  const rejected = [
    {...valid, componentCount: 3},
    {...valid, components: valid.components.slice(0, 4)}
  ];
  for (const period of [0, -1, NaN, Infinity]) {
    const components = valid.components.slice();
    components[5] = period;
    rejected.push({...valid, components});
  }
  for (const frame of rejected) {
    expect(computeNearshoreWavesOnCPU({...props, frames: [valid, frame, valid]})).toEqual({
      ...accepted,
      unstable: true
    });
  }
  const reset = {reset: true, resetStatistics: true};
  expect(
    computeNearshoreWavesOnCPU({
      ...props,
      frames: [valid, rejected[0], reset, valid]
    })
  ).toEqual(accepted);
});

it('packs independent uniform directional-bin centres and variance over 24 seeds', () => {
  let seed = 0x4610d20e;
  for (let trial = 0; trial < 24; trial++) {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    const directionBinCount = 1 + (trial % 16);
    const directionFromDegrees = (seed % 1799) - 899;
    const significantHeight = (seed % 199) / 40;
    const peakPeriod = 2 + (seed % 97) / 10;
    const energyRatio = (seed % 53) / 32;
    const packed = buildNearshoreWaveComponents({
      significantHeight,
      peakPeriod,
      directionFromDegrees,
      energyRatio,
      directionBinCount,
      spreadingExponent: 0,
      directionWeighting: trial % 2 ? 'centre' : 'integrated',
      seed
    });
    expect(packed.length).toBe(4 * directionBinCount);
    let variance = 0;
    for (let bin = 0; bin < directionBinCount; bin++) {
      const direction = directionFromDegrees + ((bin + 0.5) * 180) / directionBinCount - 90;
      const canonical = direction - 360 * Math.floor(direction / 360);
      expect(packed[4 * bin + 1]).toBe(Math.fround(peakPeriod));
      // Near the equiangular bin boundaries the radian calculation can introduce
      // a binary64 error even when the independently computed degrees are exact.
      expect(Math.abs(packed[4 * bin + 2] - Math.fround(canonical))).toBeLessThan(2 ** -15);
      expect(packed[4 * bin + 3]).toBeGreaterThanOrEqual(0);
      expect(packed[4 * bin + 3]).toBeLessThan(2 * Math.PI);
      variance += packed[4 * bin] ** 2 / 2;
    }
    const expected = energyRatio * (significantHeight / 4) ** 2;
    // One float32 amplitude rounding can change its squared contribution by two unit roundoffs.
    expect(Math.abs(variance - expected)).toBeLessThan(3 * 2 ** -24 * Math.max(1, expected));
  }
});

it('packs all settings and computes the gravity-and-flow timestep over 24 varied cases', () => {
  for (const [index, fixture] of makeNearshoreResetCases().entries()) {
    const cellSize = 1 + Math.abs(fixture.elevation[0]);
    const maximumDepth = 0.5 + Math.abs(fixture.elevation[1]);
    const maximumSpeed = Math.abs(fixture.initialState[1]);
    const rowDirection = index % 2 ? 'north' : 'south';
    const grid = makeGPURasterMetadata({
      width: 3,
      height: 2,
      cellSize,
      rowDirection
    });
    const timeStep = getNearshoreWavesTimeStep(cellSize, maximumDepth, maximumSpeed);
    const courant = (timeStep * (Math.sqrt(9.80665 * maximumDepth) + maximumSpeed)) / cellSize;
    expect(Math.abs(courant - 0.4)).toBeLessThan(4 * Number.EPSILON);
    const waveMakerDepth = Math.abs(fixture.elevation[2]);
    const rampDuration = (index % 5) / 7;
    const waterLevel = fixture.waterLevel;
    const componentCount = index % 3;
    const breakingThreshold = 0.24 + index / 100;
    const manning = index / 120;
    const reset = (index & 1) > 0;
    const resetStatistics = (index & 2) > 0;
    const accumulateStatistics = (index & 4) > 0;
    const packed = getGPUNearshoreWavesParameterValues(
      {
        waterLevel,
        timeStep,
        waveMakerDepth,
        componentCount,
        rampDuration,
        breakingThreshold,
        reset,
        resetStatistics,
        accumulateStatistics,
        manning
      },
      grid
    );
    expect(packed).toEqual(
      Float32Array.of(
        waterLevel,
        timeStep,
        waveMakerDepth,
        componentCount,
        rampDuration,
        breakingThreshold,
        Number(reset),
        Number(resetStatistics),
        Number(accumulateStatistics),
        cellSize,
        rowDirection === 'north' ? 1 : -1,
        manning
      )
    );
  }
});

it('accepts the largest CPU grid side and gauge ring with one accepted sample', () => {
  const grid = makeGPURasterMetadata({width: 1024, height: 2});
  const elevation = new Float32Array(2048).fill(-1);
  elevation[1023] = 0.75;
  const result = computeNearshoreWavesOnCPU({
    grid,
    elevation,
    maximumDepth: 32,
    gauges: {cells: Uint32Array.of(1023), sampleCapacity: 65536},
    frames: [{timeStep: 0.01}]
  });
  expect(result.unstable).toBe(false);
  expect(result.wet[1022]).toBe(1);
  expect(result.wet[1023]).toBe(0);
  expect(result.wet[2047]).toBe(1);
  expect(result.gauges!.cursor).toEqual(Uint32Array.of(1, 1));
  expect(result.gauges!.surfaceElevation[0]).toBe(0.75);
  expect(result.gauges!.surfaceElevation).toHaveLength(65536);
  expect(result.gauges!.time[0]).toBe(Math.fround(0.01));
});

it('validates packed settings, train spectrum and CPU array and gauge bounds by name', () => {
  const grid = makeGPURasterMetadata({width: 2, height: 2});
  const settings = [
    [{waterLevel: NaN}, 'waterLevel must be a finite number'],
    [{timeStep: -1}, 'timeStep must be a finite number in [0, Infinity]'],
    [{waveMakerDepth: -1}, 'waveMakerDepth must be a finite number in ['],
    [{componentCount: 1025}, 'componentCount must be an integer in [0, 1024]'],
    [{rampDuration: -1}, 'rampDuration must be a finite number in [0, Infinity]'],
    [{breakingThreshold: 1.01}, 'breakingThreshold must be a finite number in [']
  ] as const;
  for (const [override, message] of settings) {
    expect(() => getGPUNearshoreWavesParameterValues(override, grid)).toThrow(
      `nearshore-waves ${message}`
    );
  }
  const train = {
    significantHeight: 1,
    peakPeriod: 8,
    directionFromDegrees: 270
  };
  const invalidTrains = [
    [
      {significantHeight: -1},
      'nearshore-waves significantHeight must be a finite number in [0, Infinity]'
    ],
    [
      {energyRatio: Infinity},
      'nearshore-waves energyRatio must be a finite number in [0, Infinity]'
    ],
    [{directionFromDegrees: NaN}, 'nearshore-waves directionFromDegrees must be a finite number'],
    [
      {spreadingExponent: -1},
      'nearshore-waves spreadingExponent must be a finite number in [0, Infinity]'
    ],
    [{seed: 2 ** 32}, 'nearshore-waves seed must be an integer in [0, 4294967295]'],
    [{directionBinCount: 17}, 'nearshore-waves directionBinCount must be an integer in [1, 16]'],
    [{periodBinCount: 9}, 'wave-refraction periodBinCount must be an integer in [1, 8]'],
    [{peakPeriod: 0}, 'wave-refraction period must be a finite number'],
    [{peakEnhancement: 100}, 'wave-refraction peakEnhancement must be a finite number in [1, 10]'],
    [{frequencyRange: [1, 1] as const}, 'wave-refraction frequencyRange must have distinct bounds']
  ] as const;
  for (const [override, message] of invalidTrains) {
    expect(() => buildNearshoreWaveComponents({...train, ...override})).toThrow(message);
  }
  const props = {
    grid,
    elevation: new Float32Array(4),
    maximumDepth: 2,
    frames: []
  };
  const invalidCpu = [
    [{elevation: new Float32Array(3)}, 'elevation must have one value per cell'],
    [{validity: new Uint32Array(5)}, 'validity must have one value per cell'],
    [{initialState: new Float32Array(8)}, 'initialState must have four values per cell'],
    [
      {frames: [{steps: 1}]},
      'frames.steps must be a nonnegative safe integer and requires a positive timeStep to advance'
    ],
    [
      {gauges: {cells: new Uint32Array(0), sampleCapacity: 1}},
      'gauges.cells.length must be an integer in [1, 1024]'
    ],
    [
      {gauges: {cells: new Uint32Array(1025), sampleCapacity: 1}},
      'gauges.cells.length must be an integer in [1, 1024]'
    ],
    [
      {gauges: {cells: Uint32Array.of(0), sampleCapacity: 65537}},
      'gauges.sampleCapacity must be an integer in [1, 65536]'
    ]
  ] as const;
  for (const [override, message] of invalidCpu) {
    expect(() => computeNearshoreWavesOnCPU({...props, ...override})).toThrow(
      `nearshore-waves ${message}`
    );
  }
});

it('makes the same oblique waves from point and area grids after translating the phase origin', () => {
  const area = makeGPURasterMetadata({
    width: 9,
    height: 3,
    origin: [90, 130]
  });
  const point = {
    ...area,
    pixelInterpretation: 'point' as const,
    affine: [1, 0, 90.5, 0, -1, 129.5] as const
  };
  const elevation = new Float32Array(27).fill(-1);
  const props = {
    elevation,
    maximumDepth: 2,
    waveMakerSide: 'west' as const,
    spongeWidth: 1,
    gauges: {cells: Uint32Array.of(0, 9, 11), sampleCapacity: 8}
  };
  const period = 4;
  const phase = 0.83;
  const waveNumber = getAiryReference(period, 1).waveNumber;
  const run = (grid: typeof area, originPhase: number) =>
    computeNearshoreWavesOnCPU({
      ...props,
      grid,
      frames: [
        {
          timeStep: 0.04,
          steps: 8,
          componentCount: 1,
          components: Float32Array.of(0.05, period, 300, originPhase)
        }
      ]
    });
  const areaRun = run(area, phase);
  const pointRun = run(point, phase - (waveNumber * (Math.sqrt(3) + 1)) / 4);
  expect(areaRun.unstable || pointRun.unstable).toBe(false);
  expect(pointRun.wet).toEqual(new Uint32Array(27).fill(1));
  const {surfaceElevation: areaSamples} = areaRun.gauges!;
  const {surfaceElevation: pointSamples} = pointRun.gauges!;
  expect(areaSamples[0]).toBeGreaterThan(0);
  expect(Math.abs(areaSamples[0] - areaSamples[1])).toBeGreaterThan(0.0001);
  // Two float32 input phase roundings change the target by at most 2 * 2^-24 * 0.05 m.
  // Eight forced steps and the resident-state roundings are covered by 32 unit roundoffs.
  expect(
    pointSamples.every((value, slot) => Math.abs(value - areaSamples[slot]) < 32 * 2 ** -24 * 0.05)
  ).toBe(true);
});

it('faults at reset if rounding wet velocity would overflow even with a finite discharge', () => {
  const grid = makeGPURasterMetadata({width: 3, height: 2});
  const elevation = new Float32Array(6).fill(-0.654321);
  const initialState = new Float32Array(24);
  const maximumFloat = (2 - 2 ** -23) * 2 ** 127;
  for (let cell = 0; cell < elevation.length; cell++) {
    initialState[4 * cell] = 0.0003;
    if (cell % grid.width < 2) initialState[4 * cell + 1] = maximumFloat;
  }
  const depth = initialState[0] - elevation[0];
  const discharge = Math.fround(maximumFloat * depth);
  expect(Number.isFinite(discharge)).toBe(true);
  expect(Math.fround(discharge / depth)).toBe(Infinity);
  const result = computeNearshoreWavesOnCPU({
    grid,
    elevation,
    initialState,
    maximumDepth: 2,
    frames: [{reset: true}]
  });
  expect(result.time).toBe(0);
  expect(result.unstable).toBe(true);
  expect(result.wet).toEqual(new Uint32Array(6).fill(1));
  expect(result.velocity.every(Number.isFinite)).toBe(true);
});

it('rejects an overflowing finite bed datum while allowing a missing-bed sample', () => {
  const grid = makeGPURasterMetadata({width: 2, height: 2});
  const gauges = {cells: Uint32Array.of(0), sampleCapacity: 2};
  const sample = {waterLevel: 3e38, timeStep: 0.001};
  const run = (bed: number) =>
    computeNearshoreWavesOnCPU({
      grid,
      elevation: new Float32Array(4).fill(bed),
      gauges,
      maximumDepth: 5,
      frames: [{...sample, reset: true}]
    });
  const missing = run(-Infinity);
  expect(missing.unstable).toBe(false);
  expect(missing.gauges!.cursor).toEqual(Uint32Array.of(1, 1));
  expect(missing.gauges!.surfaceElevation[0]).toBeNaN();
  const resetOverflow = run(-3e38);
  expect(resetOverflow.unstable).toBe(true);
  expect(resetOverflow.gauges!.cursor).toEqual(Uint32Array.of(0, 0));

  // First commit a dry but finite bed; lowering the valid relative bed past float32 must roll back.
  const continued = computeNearshoreWavesOnCPU({
    grid,
    elevation: new Float32Array(4).fill(-3e38),
    gauges,
    maximumDepth: 5,
    frames: [{waterLevel: -3e38, timeStep: 0.001}, sample]
  });
  expect(continued.unstable).toBe(true);
  expect(continued.time).toBe(Math.fround(0.001));
  expect(continued.gauges!.cursor).toEqual(Uint32Array.of(1, 1));
  expect(continued.surfaceElevation).toEqual(new Float32Array(4));
});

it('detects the loss of the entire second row in the solitary volume oracle', () => {
  const {grid, initialState, amplitude, volume} = makeCompactSolitaryCase();
  const surface = initialState.filter((_, word) => word % 4 === 0);
  surface.fill(0, grid.width);
  const cellSize = grid.affine[0];
  const measured = measureSolitary(surface, grid.width, cellSize);
  const fullVolume = volume * grid.height * cellSize;
  // A single retained row has half the analytic volume; use the same 2e-5 relative allowance.
  expect(Math.abs(measured.volume / (0.5 * fullVolume) - 1)).toBeLessThan(2e-5);
  expect(Math.abs(measured.volume / fullVolume - 1)).toBeGreaterThan(2e-5);
  // The seeded crest lies at a cell centre, so the erased row differs by the packed amplitude.
  expect(measured.rowDifference).toBe(Math.fround(amplitude));
});
