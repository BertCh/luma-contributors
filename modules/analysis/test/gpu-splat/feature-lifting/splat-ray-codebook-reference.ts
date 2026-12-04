// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export type SplatCodebookReferenceColumns = {
  scoreWords: readonly number[];
  validity: readonly number[];
  sourceIds: readonly number[];
};

/** Explicit CPU gather from the existing scene-order result, indexed by selected Gaussian row. */
export function gatherSplatRayCodebookReference(
  selectedRows: readonly number[],
  scene: SplatCodebookReferenceColumns
): SplatCodebookReferenceColumns {
  return {
    scoreWords: selectedRows.map(gaussianRow => scene.scoreWords[gaussianRow] ?? 0x7fc00000),
    validity: selectedRows.map(gaussianRow => scene.validity[gaussianRow] ?? 0),
    sourceIds: selectedRows.map(gaussianRow => scene.sourceIds[gaussianRow] ?? 0xffffffff)
  };
}
