// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {getWGSLFloatLiteral} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {WAVE_DISPERSION_WGSL, WAVE_GRAVITY} from '../wave-refraction/wave-dispersion';
import {
  GPU_NEARSHORE_WAVES_MAXIMUM_COURANT,
  getPackedNearshoreWavesTimeStep,
  MINIMUM_WET_DEPTH,
  type NearshoreWavesConfiguration
} from './nearshore-waves-parameters';

export const WAVE_STATE_WORDS = 5;
export const WAVE_MEDIUM_WORDS = 6;
export const WAVE_COMPONENT_WORDS = 7;
export const WAVE_STATISTICS_WORDS = 12;

// The clock and previous water level have float32 bit patterns; remaining fields are u32.
export const WAVE_CONTROL = {
  ready: 0,
  unstable: 1,
  time: 2,
  level: 3,
  frameOK: 4,
  planned: 5,
  statisticCount: 6,
  statisticFlags: 7,
  gaugeNext: 8,
  gaugeCount: 9,
  gaugeSlot: 10,
  clockError: 11
} as const;
export const WAVE_CONTROL_WORDS = Object.keys(WAVE_CONTROL).length;

export const WAVE_CONTROL_WGSL = Object.entries(WAVE_CONTROL)
  .map(([name, offset]) => `const control_${name}: u32 = ${offset}u;`)
  .join('\n');

export function getWaveGridWGSL(configuration: NearshoreWavesConfiguration): string {
  const {
    width,
    height,
    cellSize,
    maximumDepth,
    maximumComponentCount,
    spongeWidth,
    maker,
    lateralMaker,
    maximumFroude,
    manningAtAllDepths,
    breakingViscosity,
    breakingCessationRatio,
    breakingDiffusionLimit,
    gridRowWord,
    sampleOffset,
    solid
  } = configuration;
  return /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
${GET_NAN_WGSL}
const WIDTH: u32 = ${width}u;
const HEIGHT: u32 = ${height}u;
const CELL_COUNT: u32 = WIDTH * HEIGHT;
const MEDIUM_WORDS: u32 = ${WAVE_MEDIUM_WORDS}u;
const CELL_SIZE: f32 = ${getWGSLFloatLiteral(cellSize)};
const MAXIMUM_DEPTH: f32 = ${getWGSLFloatLiteral(maximumDepth)};
const MAXIMUM_TIME_STEP: f32 = ${getWGSLFloatLiteral(getPackedNearshoreWavesTimeStep(cellSize, maximumDepth))};
const SAMPLE_OFFSET: f32 = ${getWGSLFloatLiteral(sampleOffset)};
const COMPONENT_LIMIT: u32 = ${maximumComponentCount}u;
const SPONGE_WIDTH: f32 = ${getWGSLFloatLiteral(spongeWidth)};
const WAVE_MAKER: i32 = ${maker};
const LATERAL_MAKER: i32 = ${lateralMaker};
const MAXIMUM_FROUDE: f32 = ${getWGSLFloatLiteral(maximumFroude)};
const MANNING_AT_ALL_DEPTHS: bool = ${manningAtAllDepths};
const BREAKING_VISCOSITY: f32 = ${getWGSLFloatLiteral(breakingViscosity)};
const BREAKING_MATURITY_DROP: f32 = ${getWGSLFloatLiteral(1 - breakingCessationRatio)};
const BREAKING_DIFFUSION_LIMIT: f32 = ${getWGSLFloatLiteral(breakingDiffusionLimit)};
const GRID_ROW_WORD: f32 = ${getWGSLFloatLiteral(gridRowWord)};
const NORTH_SIGN: f32 = ${getWGSLFloatLiteral(Math.sign(gridRowWord))};
const SOLID: vec4<bool> = vec4<bool>(${solid.join(', ')});
const MINIMUM_WET: f32 = ${getWGSLFloatLiteral(MINIMUM_WET_DEPTH)};
const MAXIMUM_COURANT: f32 = ${getWGSLFloatLiteral(GPU_NEARSHORE_WAVES_MAXIMUM_COURANT)};
const GRAVITY: f32 = ${getWGSLFloatLiteral(WAVE_GRAVITY)};
const TAU: f32 = 6.283185307179586;
const OUTSIDE: u32 = CELL_COUNT;
fn east(cell: u32) -> u32 { return select(OUTSIDE, cell + 1u, cell % WIDTH + 1u < WIDTH); }
fn west(cell: u32) -> u32 { return select(OUTSIDE, cell - 1u, cell % WIDTH > 0u); }
fn south(cell: u32) -> u32 { return select(OUTSIDE, cell + WIDTH, cell + WIDTH < CELL_COUNT); }
fn north(cell: u32) -> u32 { return select(OUTSIDE, cell - WIDTH, cell >= WIDTH); }
fn centre(cell: u32) -> vec2<f32> {
  return vec2<f32>(f32(cell % WIDTH) + 0.5, f32(cell / WIDTH) + 0.5);
}
`;
}

export function getBedWGSL(validity: boolean): string {
  return /* wgsl */ `
fn rawRelativeBedAt(cell: u32, level: f32) -> f32 {
  if (cell == OUTSIDE) { return getNaN(); }
  let elevationValue = elevation[elevationOffset + cell];
  if (!isFiniteValue(elevationValue) ${validity ? '|| bedValidity[bedValidityOffset + cell] == 0u' : ''}) {
    return getNaN();
  }
  return elevationValue - level;
}
fn bedAt(cell: u32, level: f32) -> f32 {
  let relativeBed = rawRelativeBedAt(cell, level);
  return select(getNaN(), relativeBed, isFiniteValue(relativeBed));
}
fn relativeBedOverflowed(relativeBed: f32) -> bool {
  // Absent or masked terrain returns a quiet NaN; infinity is finite-input overflow.
  return (bitcast<u32>(relativeBed) & 0x7fffffffu) == 0x7f800000u;
}
`;
}

export function getStateWGSL(bindingName: string): string {
  return /* wgsl */ `
fn readState(cell: u32) -> vec4<f32> {
  if (cell == OUTSIDE) { return vec4<f32>(0.0); }
  let offset = ${bindingName}Offset + 5u * cell;
  return vec4<f32>(${bindingName}[offset], ${bindingName}[offset + 1u],
    ${bindingName}[offset + 2u], ${bindingName}[offset + 4u]);
}
`;
}

export const WAVE_PARSE_COMPONENTS_WGSL = WAVE_DISPERSION_WGSL;

export const WAVE_PARSE_COMPONENTS_BODY = /* wgsl */ `
  if (index >= u32(settings[settingsOffset + 3u])) { return; }
  let offset = componentsOffset + 4u * index;
  let amplitude = components[offset];
  let period = components[offset + 1u];
  let direction = components[offset + 2u];
  let phase = components[offset + 3u];
  if (!isFiniteValue(amplitude) || amplitude < 0.0 || !isFiniteValue(period) || period <= 0.0 ||
    !isFiniteValue(direction) || !isFiniteValue(phase)) {
    atomicStore(&fault[faultOffset], 1u);
    return;
  }
  let depth = settings[settingsOffset + 2u];
  let frequency = TAU / period;
  let speed = getWaveSpeeds(frequency, depth).x;
  let waveNumber = frequency / speed;
  let bearing = ((direction % 360.0) + 180.0) * (TAU / 360.0);
  let travel = vec2<f32>(sin(bearing), cos(bearing) * NORTH_SIGN);
  if (!isFiniteValue(waveNumber) || !isFiniteValue(speed / depth) || waveNumber <= 0.0) {
    atomicStore(&fault[faultOffset], 1u);
    return;
  }
  let outputOffset = preparedOffset + 7u * index;
  prepared[outputOffset] = amplitude;
  prepared[outputOffset + 1u] = frequency;
  prepared[outputOffset + 2u] = waveNumber * travel.x;
  prepared[outputOffset + 3u] = waveNumber * travel.y;
  prepared[outputOffset + 4u] = phase;
  prepared[outputOffset + 5u] = speed * travel.x / depth;
  prepared[outputOffset + 6u] = speed * travel.y / depth;
`;
