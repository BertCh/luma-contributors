// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export type OwnedResource = {destroy(): void};

/** Normalize arbitrary thrown values without losing the original cause. */
export function toError(cause: unknown): Error {
  try {
    return cause instanceof Error ? cause : new Error(String(cause), {cause});
  } catch {
    return new Error('Analysis failed with an unprintable error', {cause});
  }
}

/** The session holds the first lease. Reads and renderers may outlive its retirement. */
export function createLeases(name: string, dispose: () => void) {
  let references = 1;
  function release() {
    if (--references === 0) dispose();
  }
  function retain() {
    if (!references) throw new Error(`${name} resources have been released`);
    references++;
    let held = true;
    return () => {
      if (!held) return;
      held = false;
      release();
    };
  }
  return {retain, release};
}

/** Release consumers before producers, even when an individual destructor fails. */
export function destroyResources(name: string, resources: Iterable<OwnedResource>) {
  const failures: unknown[] = [];
  for (const resource of [...new Set(resources)].reverse()) {
    try {
      resource.destroy();
    } catch (error) {
      failures.push(error);
    }
  }
  if (failures.length) throw new AggregateError(failures, `${name} resource cleanup failed`);
}

/** Keep the original failure available even if rollback also fails. */
export function rollbackResources(
  name: string,
  resources: Iterable<OwnedResource>,
  cause: unknown,
  operation = 'setup'
): never {
  try {
    destroyResources(name, resources);
  } catch (cleanup) {
    throw new AggregateError([cause, cleanup], `${name} failed during ${operation} and cleanup`, {
      cause
    });
  }
  throw cause;
}
