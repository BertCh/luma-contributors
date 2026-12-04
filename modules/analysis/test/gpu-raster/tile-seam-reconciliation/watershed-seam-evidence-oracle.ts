// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export const MISSING_WATERSHED_EVIDENCE = 0xffffffff;
export const UNRESOLVED_WATERSHED_LABEL = 0xfffffffe;
export const HIGH_WATERSHED_LABEL = 0xfffffffd;

/** CPU reference uses an associative label table and keeps local membership separate. */
export function computeWatershedSeamEvidence(
  labels: readonly number[],
  markerLabels: readonly number[],
  globalMarkerIds: readonly number[],
  converged: number
) {
  const resolved = (label: number) => label >= 1 && label <= HIGH_WATERSHED_LABEL;
  const table = new Map(markerLabels.map((label, row) => [label, globalMarkerIds[row]]));
  const ordered = markerLabels.every((label, row) => row === 0 || markerLabels[row - 1] < label);
  const validTable = ordered && [...table.keys()].every(resolved);
  return {
    keys: labels.map(label =>
      validTable && resolved(label)
        ? (table.get(label) ?? MISSING_WATERSHED_EVIDENCE)
        : MISSING_WATERSHED_EVIDENCE
    ),
    validity: labels.map(label => Number(resolved(label))),
    complete: Number(converged === 1 && validTable)
  };
}

// In the 4-by-3 mosaic only the upper and lower rows are valid. Each is two basins of
// width two, one per tile. The only seam pairs are (global cells 1, 2) and (9, 10).
export const WATERSHED_STRIP_PAIRS = [
  {localLabels: [7, 7], globalMarkerIds: [101, 202], equivalent: false},
  {localLabels: [42, HIGH_WATERSHED_LABEL], globalMarkerIds: [0, 0], equivalent: true}
] as const;

/** Independent two-stripe oracle driven by an explicit table of seam equivalences. */
export function getWatershedStripSeamLabels(equivalences: readonly [boolean, boolean]): number[][] {
  const missing = MISSING_WATERSHED_EVIDENCE;
  const rightTop = equivalences[0] ? 0 : 2;
  const rightBottom = equivalences[1] ? 8 : 10;
  return [
    [0, 0, missing, missing, 8, 8],
    [rightTop, rightTop, missing, missing, rightBottom, rightBottom]
  ];
}
