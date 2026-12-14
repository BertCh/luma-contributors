// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode
} from '@luma.gl/graph/api';
import {
  createWGSLDispatchGate,
  createWGSLKernelNode
} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import {validateRasterStorageBindings} from '../raster-binding-validation';
import {RASTER_FINITE_WGSL, rasterBinding} from '../raster-kernel-utils';
import type {GPURasterSpectralNMFProps} from './gpu-raster-spectral-nmf';
import {
  createSpectralFitStatusNode,
  SPECTRAL_FIT_STATE_HEADER_WORD_COUNT,
  SPECTRAL_FIT_STATE_WGSL
} from './spectral-fit-status-kernel';
import {
  getCompleteSpectrumWGSL,
  SPECTRAL_RANDOM_WGSL,
  SPECTRAL_TOLERANCE_WGSL
} from './spectral-unmixing-parameters';

export function getRasterSpectralNMFNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: Readonly<GPURasterSpectralNMFProps>,
  maximumIterations: number
): GPUCommandNode<Parameters>[] {
  const {bandCount, cellCount, endmemberCount, output} = props;
  const operation = 'GPURasterSpectralNMF';
  const scaleOffset = SPECTRAL_FIT_STATE_HEADER_WORD_COUNT;
  const energyOffset = scaleOffset + 1;
  const objectiveOffset = energyOffset + 1;
  const usableOffset = objectiveOffset + 1;
  const abundancesOffset = usableOffset + cellCount;
  const endmembersOffset = abundancesOffset + cellCount * endmemberCount;
  const stateLength = endmembersOffset + endmemberCount * bandCount;
  validateRasterStorageBindings(graph, id, [], {'factorization state': stateLength * 4});
  const state = createTransientView(graph, `${id}-state`, 'float32', stateLength);
  const gate = createWGSLDispatchGate<Parameters>(graph, {
    id: `${id}-dispatch`,
    operation,
    shapes: [[1]]
  });
  const stateBinding = rasterBinding('state', state, true);
  const inputBindings = [
    rasterBinding('values', props.values),
    rasterBinding('parameters', props.parameters),
    ...(props.mask ? [rasterBinding('mask', props.mask)] : [])
  ];
  const layout = /* wgsl */ `
${SPECTRAL_FIT_STATE_WGSL}
const SCALE: u32 = ${scaleOffset}u;
const ENERGY: u32 = ${energyOffset}u;
const OBJECTIVE: u32 = ${objectiveOffset}u;
const USABLE: u32 = ${usableOffset}u;
const ABUNDANCES: u32 = ${abundancesOffset}u;
const ENDMEMBERS: u32 = ${endmembersOffset}u;
const ENDMEMBER_COUNT: u32 = ${endmemberCount}u;`;
  const declarations = /* wgsl */ `
${getCompleteSpectrumWGSL(cellCount, bandCount, Boolean(props.mask), true)}
${layout}
${SPECTRAL_TOLERANCE_WGSL}
fn abundanceIndex(cell: u32, member: u32) -> u32 {
  return stateOffset + ABUNDANCES + cell * ENDMEMBER_COUNT + member;
}
fn endmemberIndex(member: u32, band: u32) -> u32 {
  return stateOffset + ENDMEMBERS + member * BAND_COUNT + band;
}
fn isUsable(cell: u32) -> bool {
  return state[stateOffset + USABLE + cell] != 0.0;
}
fn normalizedValue(cell: u32, band: u32) -> f32 {
  let scale = state[stateOffset + SCALE];
  return readSpectrum(cell, band) / select(1.0, scale, scale > 0.0);
}
fn objective() -> f32 {
  var sum = 0.0;
  for (var cell = 0u; cell < CELL_COUNT; cell++) {
    if (!isUsable(cell)) { continue; }
    for (var band = 0u; band < BAND_COUNT; band++) {
      var error = -normalizedValue(cell, band);
      for (var member = 0u; member < ENDMEMBER_COUNT; member++) {
        error += state[abundanceIndex(cell, member)] * state[endmemberIndex(member, band)];
      }
      sum += error * error;
    }
  }
  return sum;
}
fn outputIsFinite(error: f32) -> bool {
  let scale = state[stateOffset + SCALE];
  let errorNorm = sqrt(error) * scale;
  if (!finite(error) || !finite(errorNorm * errorNorm)) { return false; }
  for (var entry = 0u; entry < ENDMEMBER_COUNT * BAND_COUNT; entry++) {
    if (!finite(state[stateOffset + ENDMEMBERS + entry] * scale)) { return false; }
  }
  return true;
}
fn multiplicativeUpdate(previous: f32, numerator: f32, denominator: f32) -> f32 {
  if (!finite(numerator) || !finite(denominator)) { return missing(); }
  if (denominator <= 0.0 || previous == 0.0) { return 0.0; }
  return previous * (numerator / denominator);
}`;
  const nodes: GPUCommandNode<Parameters>[] = [
    createWGSLKernelNode(graph, {
      id: `${id}-initialize`,
      operation,
      // contract-allow: single-invocation reference tier, MAXIMUM_SPECTRAL_NMF_CELL_COUNT
      invocationCount: 1,
      bindings: [...inputBindings, stateBinding, gate.binding],
      declarations: declarations + SPECTRAL_RANDOM_WGSL,
      body: /* wgsl */ `
${gate.disarmWGSL}
state[stateOffset + FIT_VALID] = 0.0;
state[stateOffset + ITERATION_COUNT] = 0.0;
state[stateOffset + CONVERGED] = 0.0;
var usableCount = 0u;
var scale = 0.0;
for (var cell = 0u; cell < CELL_COUNT; cell++) {
  let usable = usableSpectrum(cell);
  state[stateOffset + USABLE + cell] = select(0.0, 1.0, usable);
  if (!usable) { continue; }
  usableCount++;
  for (var band = 0u; band < BAND_COUNT; band++) {
    scale = max(scale, readSpectrum(cell, band));
  }
}
state[stateOffset + INVALID_COUNT] = f32(CELL_COUNT - usableCount);
if (!validTolerance(readTolerance()) || usableCount < ENDMEMBER_COUNT) { return; }

state[stateOffset + SCALE] = scale;
var energy = 0.0;
for (var cell = 0u; cell < CELL_COUNT; cell++) {
  if (isUsable(cell)) {
    for (var band = 0u; band < BAND_COUNT; band++) {
      let value = normalizedValue(cell, band);
      energy += value * value;
    }
  }
  for (var member = 0u; member < ENDMEMBER_COUNT; member++) {
    let entry = cell * ENDMEMBER_COUNT + member;
    let random = philoxUnitFloat(spectralRandomWord(entry, 706u));
    state[abundanceIndex(cell, member)] =
      select(0.0, (0.25 + 0.75 * random) / f32(ENDMEMBER_COUNT), isUsable(cell) && scale > 0.0);
  }
}
for (var entry = 0u; entry < ENDMEMBER_COUNT * BAND_COUNT; entry++) {
  let random = philoxUnitFloat(spectralRandomWord(entry, 707u));
  state[stateOffset + ENDMEMBERS + entry] = select(0.0, 0.25 + 0.75 * random, scale > 0.0);
}
state[stateOffset + ENERGY] = energy;
let error = objective();
state[stateOffset + OBJECTIVE] = error;
if (!outputIsFinite(error)) { return; }
state[stateOffset + FIT_VALID] = 1.0;
${gate.armWGSL}`
    })
  ];
  for (let iteration = 0; iteration < maximumIterations; iteration++) {
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-sweep-${iteration}`,
        operation,
        // contract-allow: single-invocation reference tier, MAXIMUM_SPECTRAL_NMF_CELL_COUNT
        invocationCount: 1,
        ...gate.getGate(0),
        bindings: [...inputBindings, stateBinding],
        declarations,
        body: /* wgsl */ `
// With X = H * W' (rows are cells), first update H by (XW)/(H(W'W)).
var gram: array<f32, ${endmemberCount ** 2}>;
for (var member = 0u; member < ENDMEMBER_COUNT; member++) {
  for (var other = 0u; other < ENDMEMBER_COUNT; other++) {
    var product = 0.0;
    for (var band = 0u; band < BAND_COUNT; band++) {
      product += state[endmemberIndex(member, band)] * state[endmemberIndex(other, band)];
    }
    gram[member * ENDMEMBER_COUNT + other] = product;
  }
}
for (var cell = 0u; cell < CELL_COUNT; cell++) {
  if (!isUsable(cell)) { continue; }
  var candidate: array<f32, ${endmemberCount}>;
  for (var member = 0u; member < ENDMEMBER_COUNT; member++) {
    var numerator = 0.0;
    for (var band = 0u; band < BAND_COUNT; band++) {
      numerator += normalizedValue(cell, band) * state[endmemberIndex(member, band)];
    }
    var denominator = 0.0;
    for (var other = 0u; other < ENDMEMBER_COUNT; other++) {
      denominator += gram[member * ENDMEMBER_COUNT + other] * state[abundanceIndex(cell, other)];
    }
    candidate[member] = multiplicativeUpdate(state[abundanceIndex(cell, member)], numerator, denominator);
    if (!finite(candidate[member])) { state[stateOffset + FIT_VALID] = 0.0; return; }
  }
  for (var member = 0u; member < ENDMEMBER_COUNT; member++) {
    state[abundanceIndex(cell, member)] = candidate[member];
  }
}

// Update W by (X'H)/(W(H'H)) using the updated H.
for (var member = 0u; member < ENDMEMBER_COUNT; member++) {
  for (var other = 0u; other < ENDMEMBER_COUNT; other++) {
    var product = 0.0;
    for (var cell = 0u; cell < CELL_COUNT; cell++) {
      if (isUsable(cell)) {
        product += state[abundanceIndex(cell, member)] * state[abundanceIndex(cell, other)];
      }
    }
    gram[member * ENDMEMBER_COUNT + other] = product;
  }
}
for (var band = 0u; band < BAND_COUNT; band++) {
  var candidate: array<f32, ${endmemberCount}>;
  for (var member = 0u; member < ENDMEMBER_COUNT; member++) {
    var numerator = 0.0;
    for (var cell = 0u; cell < CELL_COUNT; cell++) {
      if (isUsable(cell)) {
        numerator += normalizedValue(cell, band) * state[abundanceIndex(cell, member)];
      }
    }
    var denominator = 0.0;
    for (var other = 0u; other < ENDMEMBER_COUNT; other++) {
      denominator += gram[member * ENDMEMBER_COUNT + other] * state[endmemberIndex(other, band)];
    }
    candidate[member] = multiplicativeUpdate(state[endmemberIndex(member, band)], numerator, denominator);
    if (!finite(candidate[member])) { state[stateOffset + FIT_VALID] = 0.0; return; }
  }
  for (var member = 0u; member < ENDMEMBER_COUNT; member++) {
    state[endmemberIndex(member, band)] = candidate[member];
  }
}

state[stateOffset + ITERATION_COUNT] += 1.0;
let error = objective();
if (!outputIsFinite(error)) { state[stateOffset + FIT_VALID] = 0.0; return; }
let previous = state[stateOffset + OBJECTIVE];
state[stateOffset + OBJECTIVE] = error;
if (abs(previous - error) <= readTolerance() * state[stateOffset + ENERGY]) {
  state[stateOffset + CONVERGED] = 1.0;
}`
      }),
      createWGSLKernelNode(graph, {
        id: `${id}-gate-${iteration}`,
        operation,
        invocationCount: 1,
        bindings: [rasterBinding('state', state), gate.binding],
        declarations: SPECTRAL_FIT_STATE_WGSL,
        body: /* wgsl */ `
if (state[stateOffset + FIT_VALID] == 0.0 || state[stateOffset + CONVERGED] != 0.0) {
  ${gate.disarmWGSL}
}`
      })
    );
  }
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-publish-fit`,
      operation,
      invocationCount: Math.max(cellCount, bandCount * endmemberCount),
      workgroupSize: 64,
      bindings: [
        rasterBinding('state', state),
        rasterBinding('abundances', output.abundances, true),
        rasterBinding('endmembers', output.endmembers, true),
        rasterBinding('residual', output.residual, true),
        rasterBinding('validity', output.validity, true)
      ],
      declarations: /* wgsl */ `
${RASTER_FINITE_WGSL}
${layout}
const CELL_COUNT: u32 = ${cellCount}u;
const ENDMEMBER_VALUE_COUNT: u32 = ${endmemberCount * bandCount}u;`,
      body: /* wgsl */ `
let usableFit = state[stateOffset + FIT_VALID] != 0.0;
if (index == 0u) {
  var value = missing();
  if (usableFit) {
    let errorNorm = sqrt(state[stateOffset + OBJECTIVE]) * state[stateOffset + SCALE];
    value = errorNorm * errorNorm;
  }
  residual[residualOffset] = value;
}
if (index < CELL_COUNT) {
  let usable = usableFit && state[stateOffset + USABLE + index] != 0.0;
  validity[validityOffset + index] = u32(usable);
  for (var member = 0u; member < ENDMEMBER_COUNT; member++) {
    let entry = index * ENDMEMBER_COUNT + member;
    var value = missing();
    if (usable) { value = state[stateOffset + ABUNDANCES + entry]; }
    abundances[abundancesOffset + entry] = value;
  }
}
if (index < ENDMEMBER_VALUE_COUNT) {
  var value = missing();
  if (usableFit) { value = state[stateOffset + ENDMEMBERS + index] * state[stateOffset + SCALE]; }
  endmembers[endmembersOffset + index] = value;
}`
    }),
    createSpectralFitStatusNode(graph, id, operation, state, output.status)
  );
  return nodes;
}
