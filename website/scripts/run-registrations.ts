// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** A run is registered by a sibling parameter module, even when it has no sliders. */
export function getRunRegistrations(scenePaths: Iterable<string>, parameterPaths: Iterable<string>) {
  const parameters = new Set(parameterPaths);
  const registrations = new Map<string, {scenePath: string; parameterPath: string}>();
  for (const scenePath of scenePaths) {
    if (scenePath.endsWith('.d.ts')) continue;
    const parameterPath = scenePath.replace(/\.ts$/, '.parameters.ts');
    if (!parameters.has(parameterPath)) continue;
    const id = scenePath.slice(scenePath.lastIndexOf('/') + 1, -3);
    const existing = registrations.get(id);
    if (existing) {
      throw new Error(`Duplicate website run id "${id}" in ${existing.scenePath}, ${scenePath}`);
    }
    registrations.set(id, {scenePath, parameterPath});
  }
  return registrations;
}
