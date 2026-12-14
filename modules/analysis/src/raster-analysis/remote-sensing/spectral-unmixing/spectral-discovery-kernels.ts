// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode
} from '@luma.gl/graph/api';
import {getDenseCholeskyWGSL} from '../../../analysis-core/kernels/dense-solve-wgsl';
import {IS_FINITE_VALUE_WGSL} from '../../../analysis-core/kernels/wgsl-common';
import {
  createWGSLDispatchGate,
  createWGSLKernelNode
} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import {validateRasterStorageBindings} from '../raster-binding-validation';
import {RASTER_FINITE_WGSL, rasterBinding} from '../raster-kernel-utils';
import type {GPURasterEndmemberDiscoveryProps} from './gpu-raster-endmember-discovery';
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

// Full-band squared simplex volume is det(D'D) / factorial(vertexCount - 1)^2,
// where each column of D is a spectrum minus the anchor. The factorial and common
// tile scale cancel for comparisons between simplices of the same dimension.
function getSimplexVolumeWGSL(endmemberCount: number): string {
  const dimension = endmemberCount - 1;
  return /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
${getDenseCholeskyWGSL(dimension)}
const INVALID_VOLUME: f32 = -3e38;
alias SimplexRows = array<u32, ${endmemberCount}>;
fn spectrumDifference(cell: u32, anchor: u32, band: u32, scale: f32) -> f32 {
  let value = readSpectrum(cell, band);
  let reference = readSpectrum(anchor, band);
  let difference = value - reference;
  if (finite(difference)) { return difference / scale; }
  return value / scale - reference / scale;
}
fn logSquaredVolumeFromVertex(rows: SimplexRows, vertexCount: u32, anchorIndex: u32) -> f32 {
  var gram: array<f32, ${dimension ** 2}>;
  let scale = state[stateOffset + SCALE];
  let dimensions = vertexCount - 1u;
  let anchor = rows[anchorIndex];
  for (var first = 0u; first < dimensions; first++) {
    let firstCell = rows[(anchorIndex + first + 1u) % vertexCount];
    for (var second = 0u; second <= first; second++) {
      let secondCell = rows[(anchorIndex + second + 1u) % vertexCount];
      var product = 0.0;
      for (var band = 0u; band < BAND_COUNT; band++) {
        product += spectrumDifference(firstCell, anchor, band, scale) *
          spectrumDifference(secondCell, anchor, band, scale);
      }
      gram[first * ${dimension}u + second] = product;
    }
  }
  // Diagonal equilibration makes the pivot test relative to the columns' own norms.
  var factorization = factorDenseCholesky_${dimension}(&gram, dimensions, true, 1e-6);
  if (factorization.status != 0u) { return INVALID_VOLUME; }
  let volume = getDenseCholeskyLogDeterminant_${dimension}(&gram, &factorization);
  return select(INVALID_VOLUME, volume, finite(volume));
}
fn logSquaredVolume(rows: SimplexRows, vertexCount: u32) -> f32 {
  // Changing the base vertex preserves the exact volume, but changes the conditioning of D'D.
  // Keep the original order for ordinary candidates and try other vertices on pivot failure.
  for (var anchorIndex = 0u; anchorIndex < vertexCount; anchorIndex++) {
    let volume = logSquaredVolumeFromVertex(rows, vertexCount, anchorIndex);
    if (volume != INVALID_VOLUME) { return volume; }
  }
  return INVALID_VOLUME;
}
fn includesCell(rows: SimplexRows, length: u32, cell: u32) -> bool {
  for (var vertex = 0u; vertex < length; vertex++) {
    if (rows[vertex] == cell) { return true; }
  }
  return false;
}`;
}

export function getRasterEndmemberDiscoveryNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: Readonly<GPURasterEndmemberDiscoveryProps>,
  maximumIterations: number
): GPUCommandNode<Parameters>[] {
  const {bandCount, cellCount, endmemberCount, output} = props;
  const operation = 'GPURasterEndmemberDiscovery';
  const scaleOffset = SPECTRAL_FIT_STATE_HEADER_WORD_COUNT;
  const rowsOffset = scaleOffset + 1;
  const usableOffset = rowsOffset + endmemberCount;
  const stateLength = usableOffset + cellCount;
  validateRasterStorageBindings(graph, id, [], {'endmember search state': stateLength * 4});
  const state = createTransientView(graph, `${id}-state`, 'float32', stateLength);
  const gate = createWGSLDispatchGate<Parameters>(graph, {
    id: `${id}-dispatch`,
    operation,
    shapes: [[1]]
  });
  const stateBinding = rasterBinding('state', state, true);
  const bindings = [
    rasterBinding('values', props.values),
    rasterBinding('parameters', props.parameters),
    ...(props.mask ? [rasterBinding('mask', props.mask)] : []),
    stateBinding
  ];
  const declarations = /* wgsl */ `
${getCompleteSpectrumWGSL(cellCount, bandCount, Boolean(props.mask), false)}
${SPECTRAL_FIT_STATE_WGSL}
${SPECTRAL_TOLERANCE_WGSL}
const SCALE: u32 = ${scaleOffset}u;
const ROWS: u32 = ${rowsOffset}u;
const USABLE: u32 = ${usableOffset}u;
const ENDMEMBER_COUNT: u32 = ${endmemberCount}u;
${getSimplexVolumeWGSL(endmemberCount)}`;

  const nodes: GPUCommandNode<Parameters>[] = [
    createWGSLKernelNode(graph, {
      id: `${id}-initialize`,
      operation,
      // contract-allow: single-invocation reference tier, MAXIMUM_SPECTRAL_DISCOVERY_CELL_COUNT
      invocationCount: 1,
      bindings: [...bindings, gate.binding],
      declarations: declarations + SPECTRAL_RANDOM_WGSL,
      body: /* wgsl */ `
${gate.disarmWGSL}
state[stateOffset + FIT_VALID] = 0.0;
state[stateOffset + ITERATION_COUNT] = 0.0;
state[stateOffset + CONVERGED] = 0.0;
var simplex: SimplexRows;
var anchorKey = 0xffffffffu;
var usableCount = 0u;
var scale = 0.0;
for (var cell = 0u; cell < CELL_COUNT; cell++) {
  let usable = usableSpectrum(cell);
  state[stateOffset + USABLE + cell] = select(0.0, 1.0, usable);
  if (!usable) { continue; }
  let key = spectralRandomWord(cell, 705u);
  if (usableCount == 0u || key < anchorKey) { simplex[0] = cell; anchorKey = key; }
  usableCount++;
  for (var band = 0u; band < BAND_COUNT; band++) {
    scale = max(scale, abs(readSpectrum(cell, band)));
  }
}
state[stateOffset + INVALID_COUNT] = f32(CELL_COUNT - usableCount);
if (!validTolerance(readTolerance()) || usableCount < ENDMEMBER_COUNT || scale <= 0.0) { return; }
state[stateOffset + SCALE] = scale;

for (var member = 1u; member < ENDMEMBER_COUNT; member++) {
  var bestCell = 0xffffffffu;
  var bestVolume = INVALID_VOLUME;
  for (var cell = 0u; cell < CELL_COUNT; cell++) {
    if (state[stateOffset + USABLE + cell] == 0.0 || includesCell(simplex, member, cell)) { continue; }
    simplex[member] = cell;
    let volume = logSquaredVolume(simplex, member + 1u);
    if (volume > bestVolume) { bestCell = cell; bestVolume = volume; }
  }
  if (bestCell == 0xffffffffu) { return; }
  simplex[member] = bestCell;
}

for (var member = 0u; member < ENDMEMBER_COUNT; member++) {
  state[stateOffset + ROWS + member] = f32(simplex[member]);
}
state[stateOffset + FIT_VALID] = 1.0;
${gate.armWGSL}`
    })
  ];
  for (let iteration = 0; iteration < maximumIterations; iteration++) {
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-swap-${iteration}`,
        operation,
        // contract-allow: single-invocation reference tier, MAXIMUM_SPECTRAL_DISCOVERY_CELL_COUNT
        invocationCount: 1,
        ...gate.getGate(0),
        bindings,
        declarations,
        body: /* wgsl */ `
var simplex = SimplexRows(${Array.from(
          {length: endmemberCount},
          (_, member) => `u32(state[stateOffset + ROWS + ${member}u])`
        ).join(', ')});
let incumbentVolume = logSquaredVolume(simplex, ENDMEMBER_COUNT);
var bestVolume = incumbentVolume;
var bestMember = 0u;
var bestCell = 0xffffffffu;
for (var cell = 0u; cell < CELL_COUNT; cell++) {
  if (state[stateOffset + USABLE + cell] == 0.0 || includesCell(simplex, ENDMEMBER_COUNT, cell)) { continue; }
  for (var member = 0u; member < ENDMEMBER_COUNT; member++) {
    let oldCell = simplex[member];
    simplex[member] = cell;
    let volume = logSquaredVolume(simplex, ENDMEMBER_COUNT);
    simplex[member] = oldCell;
    if (volume > bestVolume) { bestVolume = volume; bestCell = cell; bestMember = member; }
  }
}
state[stateOffset + ITERATION_COUNT] += 1.0;
if (bestCell == 0xffffffffu || bestVolume - incumbentVolume <= log(1.0 + readTolerance())) {
  state[stateOffset + CONVERGED] = 1.0;
} else {
  state[stateOffset + ROWS + bestMember] = f32(bestCell);
}`
      }),
      createWGSLKernelNode(graph, {
        id: `${id}-gate-${iteration}`,
        operation,
        invocationCount: 1,
        bindings: [rasterBinding('state', state), gate.binding],
        declarations: SPECTRAL_FIT_STATE_WGSL,
        body: `if (state[stateOffset + CONVERGED] != 0.0) { ${gate.disarmWGSL} }`
      })
    );
  }
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-publish-fit`,
      operation,
      invocationCount: endmemberCount,
      bindings: [
        rasterBinding('state', state),
        rasterBinding('values', props.values),
        rasterBinding('endmembers', output.endmembers, true),
        rasterBinding('sourceCellRows', output.sourceCellRows, true),
        rasterBinding('validity', output.validity, true)
      ],
      declarations: /* wgsl */ `
${RASTER_FINITE_WGSL}
${SPECTRAL_FIT_STATE_WGSL}
const BAND_COUNT: u32 = ${bandCount}u;
const ROWS: u32 = ${rowsOffset}u;`,
      body: /* wgsl */ `
let usableFit = state[stateOffset + FIT_VALID] != 0.0;
if (index == 0u) { validity[validityOffset] = u32(usableFit); }
var cell = 0xffffffffu;
if (usableFit) { cell = u32(state[stateOffset + ROWS + index]); }
sourceCellRows[sourceCellRowsOffset + index] = cell;
for (var band = 0u; band < BAND_COUNT; band++) {
  var value = missing();
  if (usableFit) { value = values[valuesOffset + cell * BAND_COUNT + band]; }
  endmembers[endmembersOffset + index * BAND_COUNT + band] = value;
}`
    }),
    createSpectralFitStatusNode(
      graph,
      id,
      operation,
      state,
      output.status,
      output.status.approximation
    )
  );
  return nodes;
}
