// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  validateCapacity,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';

const MISSING_ZONE_ID = 0xffffffff;

/**
 * Prepares string zone IDs for GPURasterFractionalCategoricalStatistics on the host.
 * The caller assigns a distinct uint32 ID to each label. The sorted dictionary fixes output row
 * order, independent of Map insertion order. Unknown labels are encoded as the missing-key word.
 * The returned views contain data to upload as coverage.zoneIds and zoneDictionary, respectively.
 */
export function encodeRasterFractionalZoneIds(
  zoneIds: readonly string[],
  zoneDictionary: ReadonlyMap<string, number>
): {zoneIds: Uint32Array; zoneDictionary: Uint32Array} {
  const id = 'encodeRasterFractionalZoneIds';
  validateCapacity(id, 'zoneDictionary.size', zoneDictionary.size, 1, MISSING_ZONE_ID);
  const numericIds = new Set<number>();
  for (const [label, numericId] of zoneDictionary) {
    validateCapacity(
      id,
      `zoneDictionary[${JSON.stringify(label)}]`,
      numericId,
      0,
      MISSING_ZONE_ID - 1
    );
    validateRequirement(id, !numericIds.has(numericId), 'zoneDictionary values must be unique');
    numericIds.add(numericId);
  }
  return {
    zoneIds: Uint32Array.from(zoneIds, label => zoneDictionary.get(label) ?? MISSING_ZONE_ID),
    zoneDictionary: Uint32Array.from(numericIds).sort()
  };
}
