// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getBinarySearchWGSL} from '../../analysis-core/kernels/binary-search-wgsl';
import {IS_FINITE_BITS_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {GPU_OFFSET_CURVE_DEFAULT_MITRE_LIMIT} from '../outline-geometry/index';
import {
  MAXIMUM_MAP_BUFFER_CLOSING_RADIUS,
  MINIMUM_MAP_BUFFER_CLOSING_RADIUS
} from './map-buffer-closing-parameters';

export const MAP_BUFFER_CLOSING_PARAMETER_DECLARATIONS = IS_FINITE_BITS_WGSL;

export const MAP_BUFFER_CLOSING_PARAMETER_WGSL = /* wgsl */ `
let radius = parameters[parametersOffset];
let valid = isFiniteBits(radius) && radius >= ${MINIMUM_MAP_BUFFER_CLOSING_RADIUS} &&
  radius <= ${MAXIMUM_MAP_BUFFER_CLOSING_RADIUS}.0;
// Use a finite placeholder for invalid frames. The handoff then withholds all expanded polygons.
let distance = select(1.0, radius, valid);
let mitreLimit = ${GPU_OFFSET_CURVE_DEFAULT_MITRE_LIMIT}.0;
expansionParameters[expansionParametersOffset] = distance;
expansionParameters[expansionParametersOffset + 1u] = mitreLimit;
expansionParameters[expansionParametersOffset + 2u] = 0.0;
expansionParameters[expansionParametersOffset + 3u] = 0.0;
contractionParameters[contractionParametersOffset] = -distance;
contractionParameters[contractionParametersOffset + 1u] = mitreLimit;
contractionParameters[contractionParametersOffset + 2u] = 0.0;
contractionParameters[contractionParametersOffset + 3u] = 0.0;
unresolvedCount[unresolvedCountOffset] = u32(!valid);
approximation[approximationOffset] = 1u;
`;

export const MAP_BUFFER_CLOSING_HANDOFF_WGSL = /* wgsl */ `
let validParameter = unresolvedCount[unresolvedCountOffset] == 0u;
let loss = (expansionOverflow[expansionOverflowOffset] |
  expansionCandidateOverflow[expansionCandidateOverflowOffset]) != 0u;
if (index == 0u) {
  expansionLoss[expansionLossOffset] = u32(validParameter && loss);
}
// Clear all live ranges on loss, including the vertex prefix.
if (loss || !validParameter) {
  featureOffsets[featureOffsetsOffset + index] = 0u;
  polygonOffsets[polygonOffsetsOffset + index] = 0u;
  ringOffsets[ringOffsetsOffset + index] = 0u;
}
// BufferSurface can walk the entire allocated ring table. Give its padding rings an owner
// using the final feature and polygon slots. Their repeated vertex offsets emit no edges.
// If all slots are live the two terminal entries already equal CAPACITY.
if (index == CAPACITY) {
  featureOffsets[featureOffsetsOffset + index] = CAPACITY;
  polygonOffsets[polygonOffsetsOffset + index] = CAPACITY;
}
`;

export const MAP_BUFFER_CLOSING_GEOMETRY_STATUS_WGSL = /* wgsl */ `
// Ring assembly counts its requirement before clipping to ring and vertex storage.
let storageLoss = ringCount[ringCountOffset] < requiredRingCount[requiredRingCountOffset];
let boundaryLoss = boundaryOverflow[boundaryOverflowOffset] != 0u;
// The aggregate delegate flag can also include a non-capacity assembly fault.
let stageLoss = overflow[overflowOffset] != 0u && !storageLoss;
let loss = candidateOverflow[candidateOverflowOffset] | expansionLoss[expansionLossOffset] |
  u32(boundaryLoss || stageLoss);
overflow[overflowOffset] = u32(storageLoss);
candidateOverflow[candidateOverflowOffset] = u32(loss != 0u);
complete[completeOffset] = u32(!storageLoss && (loss | unresolvedCount[unresolvedCountOffset]) == 0u);
`;

export const MAP_BUFFER_CLOSING_MEMBERSHIP_COVERAGE_DECLARATIONS = getBinarySearchWGSL('leftRows');

export const MAP_BUFFER_CLOSING_MEMBERSHIP_COVERAGE_WGSL = /* wgsl */ `
if (index >= featureCount[featureCountOffset] ||
    (overflow[overflowOffset] | candidateOverflow[candidateOverflowOffset]) != 0u) { return; }
let livePairCount = pairCount[pairCountOffset];
let pairRow = lowerBoundLeftRows(0u, livePairCount, index);
if (pairRow == livePairCount || leftRows[leftRowsOffset + pairRow] != index) {
  atomicAdd(&unresolvedCount[unresolvedCountOffset], 1u);
}
`;

export const MAP_BUFFER_CLOSING_MEMBERSHIP_STATUS_WGSL = /* wgsl */ `
complete[completeOffset] = u32(geometryComplete[geometryCompleteOffset] == 1u &&
  (overflow[overflowOffset] |
  candidateOverflow[candidateOverflowOffset] | unresolvedCount[unresolvedCountOffset]) == 0u);
`;
