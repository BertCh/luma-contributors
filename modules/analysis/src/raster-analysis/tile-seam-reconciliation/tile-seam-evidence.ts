// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';

/** Positive neighbour evidence bits on the first cell of each forward raster edge. */
export const GPU_TILE_SEAM_NEIGHBOR_BITS = Object.freeze({
  east: 1,
  south: 2,
  southeast: 4,
  southwest: 8
} as const);

/** Cross-tile evidence in tile-core row-major order, one packed uint32 per cell. */
export type GPUTileSeamEvidence = {
  /**
   * `neighbor-mask` explicitly approves each forward border neighbour with its direction bit.
   * `watershed-equivalence` supplies globally comparable basin keys; matching keys approve
   * a border neighbour, including key zero. The value 0xffffffff means no basin evidence.
   */
  kind: 'neighbor-mask' | 'watershed-equivalence';
  values: GraphDataView<'uint32'>;
};

/** Snapshot the mode and retain the live evidence view. @internal */
export function captureTileSeamEvidence(
  id: string,
  path: string,
  source: GPUTileSeamEvidence,
  length: number
): GPUTileSeamEvidence {
  validateRequirement(
    id,
    source != null && typeof source === 'object',
    `${path} must supply border evidence`
  );
  const evidence = captureConstructionFields(source, ['kind', 'values']);
  validateRequirement(
    id,
    evidence.kind === 'neighbor-mask' || evidence.kind === 'watershed-equivalence',
    `${path}.kind must be neighbor-mask or watershed-equivalence`
  );
  validateSinglePackedView(evidence.values, ['uint32'], `${id} ${path}.values`, id);
  validateViewLength(id, `${path}.values`, evidence.values, length);
  return evidence;
}

/** A border has one evidence policy, shared by both endpoints. @internal */
export function validateSeamEvidenceModes(
  id: string,
  tiles: readonly {seamEvidence?: GPUTileSeamEvidence}[]
): void {
  const kind = tiles[0]?.seamEvidence?.kind;
  for (const [tileIndex, tile] of tiles.entries()) {
    validateRequirement(
      id,
      tile.seamEvidence?.kind === kind,
      `tiles[${tileIndex}].seamEvidence must use the same mode on every tile or be omitted from all tiles`
    );
  }
}
