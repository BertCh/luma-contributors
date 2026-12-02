// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {PHILOX_PURPOSES, PHILOX_WGSL} from '../../analysis-core/kernels/philox-random';
import {
  CELL_SIZE_FACTOR,
  MAXIMUM_COORDINATE_RADIUS_RATIO,
  MINIMUM_RASTER_PIXEL_RADIUS_RATIO,
  POISSON_MAXIMUM_PHASE_COUNT,
  POISSON_RASTER_INSET_FACTOR,
  POISSON_FALLBACK_PROBES_PER_ROUND,
  POISSON_PHASE_STRIDE,
  POISSON_PROBE_AXIS_COUNT
} from './poisson-disk-sample-parameters';

const PHASE_ORDER_WORD = 11;

const GRID_WGSL = /* wgsl */ `
override COLUMN_COUNT: u32;
override ROW_COUNT: u32;
override COLUMN_SUBDIVISIONS: u32;
override ROW_SUBDIVISIONS: u32;
const SEED_WORD: u32 = 0u;
const ROUND_WORD: u32 = 1u;
const RADIUS_WORD: u32 = 3u;
const ORIGIN_WORD: u32 = 4u;
const PARENT_STEP_WORD: u32 = 6u;
const TERMINAL_WORD: u32 = 8u;

fn poissonCellId(cell: vec2<u32>) -> u32 {
  return cell.y * COLUMN_COUNT + cell.x;
}

fn poissonCell(index: u32) -> vec2<u32> {
  return vec2<u32>(index % COLUMN_COUNT, index / COLUMN_COUNT);
}
`;

const GEOMETRY_WGSL = /* wgsl */ `
${GRID_WGSL}
override RASTER_INSET: f32;
const PROBE_AXIS_COUNT: u32 = ${POISSON_PROBE_AXIS_COUNT}u;
const PROBE_COUNT: u32 = ${POISSON_PROBE_AXIS_COUNT ** 2}u;
const NEIGHBOUR_REACH: i32 = ${POISSON_PHASE_STRIDE - 1};
struct PoissonCellEdges {
  lower: vec2<f32>,
  upper: vec2<f32>,
}

fn poissonCoordinates(firstWord: u32) -> vec2<f32> {
  return vec2<f32>(
    bitcast<f32>(settings[settingsOffset + firstWord]),
    bitcast<f32>(settings[settingsOffset + firstWord + 1u])
  );
}

fn poissonGridEdge(cellEdge: vec2<u32>) -> vec2<f32> {
  let subdivisions = vec2<u32>(COLUMN_SUBDIVISIONS, ROW_SUBDIVISIONS);
  let parent = cellEdge / subdivisions;
  let parentCount = vec2<u32>(COLUMN_COUNT, ROW_COUNT) / subdivisions;
  let origin = poissonCoordinates(ORIGIN_WORD);
  let parentStep = poissonCoordinates(PARENT_STEP_WORD);
  let terminal = poissonCoordinates(TERMINAL_WORD);
  let first = select(fma(parentStep, vec2<f32>(parent), origin), terminal, parent == parentCount);
  let last = select(fma(parentStep, vec2<f32>(parent + vec2<u32>(1u)), origin),
    terminal, parent + vec2<u32>(1u) >= parentCount);
  let fraction = vec2<f32>(cellEdge % subdivisions) / vec2<f32>(subdivisions);
  return fma(last - first, fraction, first);
}

fn poissonCellEdges(cell: vec2<u32>) -> PoissonCellEdges {
  let first = poissonGridEdge(cell);
  let last = poissonGridEdge(cell + vec2<u32>(1u));
  // Inset each axis from the float32 edges to stay inside the original raster pixel.
  let radius = bitcast<f32>(settings[settingsOffset + RADIUS_WORD]);
  let inset = vec2<f32>(radius * RASTER_INSET);
  return PoissonCellEdges(min(first, last) + inset, max(first, last) - inset);
}

fn poissonInterpolate(edges: PoissonCellEdges, fraction: vec2<f32>) -> vec2<f32> {
  let span = edges.upper - edges.lower;
  let point = fma(span, fraction, edges.lower);
  // A dart that rounds to an edge uses the middle of that axis. Mask edges never leak points.
  let middle = fma(span, vec2<f32>(0.5), edges.lower);
  return select(select(point, middle, point <= edges.lower), middle, point >= edges.upper);
}

fn poissonProbe(edges: PoissonCellEdges, probe: u32) -> vec2<f32> {
  let tile = vec2<u32>(probe % PROBE_AXIS_COUNT, probe / PROBE_AXIS_COUNT);
  return poissonInterpolate(edges, (vec2<f32>(tile) + vec2<f32>(0.5)) / f32(PROBE_AXIS_COUNT));
}

fn poissonConflicts(cell: vec2<u32>, point: vec2<f32>) -> bool {
  let start = max(vec2<i32>(cell) - vec2<i32>(NEIGHBOUR_REACH), vec2<i32>(0));
  let end = min(vec2<i32>(cell) + vec2<i32>(NEIGHBOUR_REACH),
    vec2<i32>(i32(COLUMN_COUNT) - 1, i32(ROW_COUNT) - 1));
  let radius = bitcast<f32>(settings[settingsOffset + RADIUS_WORD]);
  for (var row = start.y; row <= end.y; row++) {
    for (var column = start.x; column <= end.x; column++) {
      let neighbour = poissonCellId(vec2<u32>(u32(column), u32(row)));
      if (occupied[occupiedOffset + neighbour] == 0u) { continue; }
      let stored = vec2<f32>(samples[samplesOffset + 2u * neighbour],
        samples[samplesOffset + 2u * neighbour + 1u]);
      let delta = (stored - point) / radius;
      // Slightly expand the squared threshold to preserve separation through float32 rounding.
      if (dot(delta, delta) <= 1.0000152587890625) { return true; }
    }
  }
  return false;
}
`;

/** Settings are initialized for each encoding; their layout is shared by the round kernels. */
export const POISSON_SETTINGS_LENGTH = PHASE_ORDER_WORD + POISSON_MAXIMUM_PHASE_COUNT;
export const POISSON_SETTINGS_DECLARATIONS = /* wgsl */ `
override SEED: u32 = 0u;
override RADIUS: f32;
override ORIGIN_X: f32;
override ORIGIN_Y: f32;
override PARENT_STEP_X: f32;
override PARENT_STEP_Y: f32;
override TERMINAL_X: f32;
override TERMINAL_Y: f32;
`;
export const POISSON_RASTER_SETTINGS_DECLARATIONS = /* wgsl */ `
override WIDTH: u32;
override HEIGHT: u32;
override COLUMN_PARTS: u32;
override ROW_PARTS: u32;
`;

export function getPoissonSettingsBody(seedFromView: boolean, rasterFromView: boolean): string {
  const geometryWords = rasterFromView
    ? `
  let originWords = vec2<u32>(rasterWords[rasterWordsOffset], rasterWords[rasterWordsOffset + 1u]);
  let stepWords = vec2<u32>(rasterWords[rasterWordsOffset + 2u], rasterWords[rasterWordsOffset + 3u]);
  let terminalWords = vec2<u32>(rasterWords[rasterWordsOffset + 4u], rasterWords[rasterWordsOffset + 5u]);
  // Reject NaN and infinity before interpreting any packet word as a float.
  let exponentMask = vec2<u32>(0x7f800000u);
  if (any((originWords & exponentMask) == exponentMask) ||
      any((stepWords & exponentMask) == exponentMask) ||
      any((terminalWords & exponentMask) == exponentMask)) { return; }
  let origin = bitcast<vec2<f32>>(originWords);
  let step = bitcast<vec2<f32>>(stepWords);
  let terminal = bitcast<vec2<f32>>(terminalWords);
  let maximumCoordinate = RADIUS * ${MAXIMUM_COORDINATE_RADIUS_RATIO}.0;
  let subdivisions = vec2<f32>(f32(COLUMN_PARTS), f32(ROW_PARTS));
  let nominalSize = RADIUS * ${CELL_SIZE_FACTOR};
  let minimumStep = max(vec2<f32>(RADIUS * ${MINIMUM_RASTER_PIXEL_RADIUS_RATIO}),
    (subdivisions - vec2<f32>(1.0)) * nominalSize);
  // Bound the finite operands before reconstructing the terminal coordinate.
  if (any(abs(origin) > vec2<f32>(maximumCoordinate)) ||
      any(abs(terminal) > vec2<f32>(maximumCoordinate)) ||
      any(abs(step) < minimumStep * 0.999999) ||
      any(abs(step) > subdivisions * nominalSize * 1.000001)) { return; }
  let reconstructed = fma(step, vec2<f32>(f32(WIDTH), f32(HEIGHT)), origin);
  if (any(abs(reconstructed - terminal) > vec2<f32>(RADIUS * ${POISSON_RASTER_INSET_FACTOR}))) {
    return;
  }`
    : `
  let origin = vec2<f32>(ORIGIN_X, ORIGIN_Y);
  let step = vec2<f32>(PARENT_STEP_X, PARENT_STEP_Y);
  let terminal = vec2<f32>(TERMINAL_X, TERMINAL_Y);`;
  return /* wgsl */ `
  settings[settingsOffset] = ${seedFromView ? 'seedWords[seedWordsOffset]' : 'SEED'};
  settings[settingsOffset + 1u] = 0u;
  settings[settingsOffset + 2u] = 0u;
  settings[settingsOffset + 3u] = bitcast<u32>(RADIUS);
  ${rasterFromView ? 'settings[settingsOffset + 10u] = 0u;' : ''}
  ${geometryWords}
  settings[settingsOffset + 4u] = bitcast<u32>(origin.x);
  settings[settingsOffset + 5u] = bitcast<u32>(origin.y);
  settings[settingsOffset + 6u] = bitcast<u32>(step.x);
  settings[settingsOffset + 7u] = bitcast<u32>(step.y);
  settings[settingsOffset + 8u] = bitcast<u32>(terminal.x);
  settings[settingsOffset + 9u] = bitcast<u32>(terminal.y);
  settings[settingsOffset + 10u] = 1u;`;
}

export const POISSON_SHUFFLE_DECLARATIONS = /* wgsl */ `
${PHILOX_WGSL}
override PHASE_COUNT: u32;
fn poissonShufflePhases() {
  let seed = settings[settingsOffset];
  let round = settings[settingsOffset + 1u];
  for (var phase = 0u; phase < PHASE_COUNT; phase++) {
    settings[settingsOffset + ${PHASE_ORDER_WORD}u + phase] = phase;
  }
  let key = vec2<u32>(seed, ${PHILOX_PURPOSES.poissonDiskSampling.id}u);
  for (var last = PHASE_COUNT - 1u; last > 0u; last--) {
    // Word 2 is reserved for phase order here, disjoint from the bounded dart attempts.
    let randomWord = philox4x32(vec4<u32>(last, round, 0x80000000u, 0u), key).x;
    let chosen = randomWord % (last + 1u);
    let lastSlot = settingsOffset + ${PHASE_ORDER_WORD}u + last;
    let chosenSlot = settingsOffset + ${PHASE_ORDER_WORD}u + chosen;
    let lastPhase = settings[lastSlot];
    settings[lastSlot] = settings[chosenSlot];
    settings[chosenSlot] = lastPhase;
  }
}
`;

export function getPoissonGridInitialization(hasMask: boolean, hasValidity: boolean) {
  return {
    declarations: hasMask ? `${GRID_WGSL}\noverride MASK_NODATA: u32;` : '',
    body: /* wgsl */ `
  occupied[occupiedOffset + index] = 0u;
  ${
    hasMask
      ? `
  let cell = poissonCell(index);
  let pixel = cell.x / COLUMN_SUBDIVISIONS + (COLUMN_COUNT / COLUMN_SUBDIVISIONS) *
    (cell.y / ROW_SUBDIVISIONS);
  let value = mask[maskOffset + pixel];
  let enabled = value != 0u && value != MASK_NODATA && settings[settingsOffset + 10u] != 0u${hasValidity ? ' && validity[validityOffset + pixel] != 0u' : ''};
  unresolved[unresolvedOffset + index] = select(0u, 1u, enabled);`
      : 'unresolved[unresolvedOffset + index] = 1u;'
  }`
  };
}

export const POISSON_DART_DECLARATIONS = /* wgsl */ `
${GEOMETRY_WGSL}
${PHILOX_WGSL}
override PHASE_SLOT: u32;
override PHASE_COLUMNS: u32;
override DISPATCH_COLUMNS: u32;
override ATTEMPTS_PER_ROUND: u32;
const PHASE_STRIDE: u32 = ${POISSON_PHASE_STRIDE}u;
const FALLBACK_PROBES: u32 = ${POISSON_FALLBACK_PROBES_PER_ROUND}u;
const POISSON_RANDOM_NAMESPACE: u32 = ${PHILOX_PURPOSES.poissonDiskSampling.id}u;

fn poissonAccept(cellIndex: u32, point: vec2<f32>) {
  samples[samplesOffset + 2u * cellIndex] = point.x;
  samples[samplesOffset + 2u * cellIndex + 1u] = point.y;
  occupied[occupiedOffset + cellIndex] = 1u;
}
`;

export const POISSON_DART_BODY = /* wgsl */ `
  let seed = settings[settingsOffset + SEED_WORD];
  let round = settings[settingsOffset + ROUND_WORD];
  let phase = settings[settingsOffset + ${PHASE_ORDER_WORD}u + PHASE_SLOT];
  let cell = vec2<u32>(index % DISPATCH_COLUMNS, index / DISPATCH_COLUMNS) * PHASE_STRIDE +
    vec2<u32>(phase % PHASE_COLUMNS, phase / PHASE_COLUMNS);
  if (cell.x >= COLUMN_COUNT || cell.y >= ROW_COUNT) { return; }
  let cellIndex = poissonCellId(cell);
  if (unresolved[unresolvedOffset + cellIndex] == 0u || occupied[occupiedOffset + cellIndex] != 0u) {
    return;
  }
  let edges = poissonCellEdges(cell);
  let key = vec2<u32>(seed, POISSON_RANDOM_NAMESPACE);
  for (var attempt = 0u; attempt < ATTEMPTS_PER_ROUND; attempt++) {
    let words = philox4x32(vec4<u32>(cellIndex, round, attempt + 1u, 0u), key);
    let point = poissonInterpolate(edges,
      vec2<f32>(philoxOpenUnitFloat(words.x), philoxOpenUnitFloat(words.y)));
    if (!poissonConflicts(cell, point)) {
      poissonAccept(cellIndex, point);
      return;
    }
  }
  let firstProbe = philox4x32(vec4<u32>(cellIndex, 0u, 0u, 0u), key).x;
  for (var probe = 0u; probe < FALLBACK_PROBES; probe++) {
    let point = poissonProbe(edges, (firstProbe + round * FALLBACK_PROBES + probe) % PROBE_COUNT);
    if (!poissonConflicts(cell, point)) {
      poissonAccept(cellIndex, point);
      return;
    }
  }`;

export const POISSON_COVERAGE_DECLARATIONS = GEOMETRY_WGSL;
export const POISSON_COVERAGE_BODY = /* wgsl */ `
  if (unresolved[unresolvedOffset + index] == 0u) { return; }
  // Every point of an occupied cell is closer than the radius to its own sample.
  if (occupied[occupiedOffset + index] == 0u) {
    let cell = poissonCell(index);
    let edges = poissonCellEdges(cell);
    for (var probe = 0u; probe < PROBE_COUNT; probe++) {
      if (!poissonConflicts(cell, poissonProbe(edges, probe))) { return; }
    }
  }
  unresolved[unresolvedOffset + index] = 0u;`;

export const POISSON_SCATTER_BODY = /* wgsl */ `
  if (occupied[occupiedOffset + index] == 0u) { return; }
  let slot = prefix[prefixOffset + index] - 1u;
  if (slot >= CAPACITY) { return; }
  ids[idsOffset + slot] = index;
  positions[positionsOffset + 2u * slot] = samples[samplesOffset + 2u * index];
  positions[positionsOffset + 2u * slot + 1u] = samples[samplesOffset + 2u * index + 1u];`;
