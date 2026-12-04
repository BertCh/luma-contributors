// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** Reference for the gap predicate alone. The segment pass separately rejects nonincreasing time. */
export function isClosestApproachInt64Gap(start: bigint, end: bigint, maximumGap: number): boolean {
  const representedLimit = Math.fround(maximumGap);
  if (!Number.isFinite(representedLimit) || representedLimit <= 0) {
    return false;
  }
  return end - start > BigInt(Math.floor(representedLimit));
}
