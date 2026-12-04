// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** Matches the published graph's duplicate resource error for this particular ID. */
function isGraphResourceIdCollision(error: unknown, resourceId: string): error is Error {
  return (
    error instanceof Error &&
    error.message === `GPUCommandGraph resource id "${resourceId}" is already in use`
  );
}

/**
 * Declares one analysis scratch resource, starting with its requested ID. On a collision, tries
 * a distinct fallback base if supplied, then the base with suffixes `-1`, `-2`, and so on.
 * The callback must register no resources or nodes before the candidate's duplicate-ID check.
 * luma.gl's public buffer and texture factories reject a duplicate before registering it.
 * @internal
 */
export function allocateScratchResource<Resource>(
  requestedId: string,
  allocate: (resourceId: string) => Resource,
  fallbackBase = requestedId
): Resource {
  let resourceId = requestedId;
  let suffix = 0;
  for (;;) {
    try {
      return allocate(resourceId);
    } catch (error) {
      if (!isGraphResourceIdCollision(error, resourceId)) throw error;
    }
    do {
      resourceId = suffix === 0 ? fallbackBase : `${fallbackBase}-${suffix}`;
      suffix++;
    } while (resourceId === requestedId);
  }
}
