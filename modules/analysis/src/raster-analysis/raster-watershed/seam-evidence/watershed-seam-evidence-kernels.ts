// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export const WATERSHED_SEAM_TABLE_VALIDATION_BODY = /* wgsl */ `
let label = markerLabels[markerLabelsOffset + index];
var invalid = label == 0u || label >= 0xfffffffeu;
if (index > 0u) {
  invalid = invalid || label <= markerLabels[markerLabelsOffset + index - 1u];
}
if (invalid) { atomicOr(&errors[errorsOffset], 1u); }`;

export function getWatershedSeamEvidenceBody(markerCount: number): string {
  return /* wgsl */ `
let label = labels[labelsOffset + index];
let resolved = label > 0u && label < 0xfffffffeu;
var key = 0xffffffffu;
if (resolved && errors[errorsOffset] == 0u) {
  let markerRow = lowerBoundMarkerLabels(0u, ${markerCount}u, label);
  if (markerRow < ${markerCount}u && markerLabels[markerLabelsOffset + markerRow] == label) {
    key = globalMarkerIds[globalMarkerIdsOffset + markerRow];
  }
}
keys[keysOffset + index] = key;
validity[validityOffset + index] = u32(resolved);`;
}

export const WATERSHED_SEAM_STATUS_BODY = /* wgsl */ `
complete[completeOffset] = u32(inputComplete[inputCompleteOffset] == 1u && errors[errorsOffset] == 0u);`;
