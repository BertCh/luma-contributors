// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// Finds the live run of a catalog entry by id. A run lives in
// `entries/<group>/<entry-id>.ts` (the scene, imports luma.gl and the analysis operation). Its
// sibling `entries/<group>/<entry-id>.parameters.ts` registers it and can declare an empty list of
// sliders. Scenes load lazily, and parameter modules load eagerly without importing GPU code.
// The catalog checker reports scenes missing their parameter module.

import {getRunRegistrations} from '../../../scripts/run-registrations';
import type {GpuSceneLoader, GpuSceneModule, GpuSceneParameters} from '../types';
import type {RunScene} from './define-run';
import type {RunLegendItem} from './legend';

type SceneModule = {default: RunScene};

const SCENE_LOADERS = import.meta.glob<SceneModule>([
  './entries/*/*.ts',
  '!./entries/*/*.parameters.ts'
]);
const PARAMETER_FILES = import.meta.glob<GpuSceneParameters>('./entries/*/*.parameters.ts', {
  eager: true,
  import: 'parameters'
});

const LEGEND_FILES = import.meta.glob<{legend?: readonly RunLegendItem[]}>(
  './entries/*/*.parameters.ts',
  {eager: true}
);

const RUNS = getRunRegistrations(Object.keys(SCENE_LOADERS), Object.keys(PARAMETER_FILES));

/** Color key of the entry's picture, when its run declares one. */
export function getRunLegend(entryId: string): readonly RunLegendItem[] | undefined {
  const run = RUNS.get(entryId);
  return run ? LEGEND_FILES[run.parameterPath]?.legend : undefined;
}

/** True when the catalog entry has a live run of its own operation. */
export function hasRun(entryId: string): boolean {
  return RUNS.has(entryId);
}

/** Ids of every entry that has a run. */
export function listRunIds(): string[] {
  return [...RUNS.keys()].sort();
}

/** The entry's group, which is the folder name under `entries/`. */
export function getRunGroup(entryId: string): string | undefined {
  return RUNS.get(entryId)?.scenePath.split('/')[2];
}

/** Slider parameters of the entry's run, available without loading the scene. */
export function getRunParameters(entryId: string): GpuSceneParameters | undefined {
  const run = RUNS.get(entryId);
  return run ? (PARAMETER_FILES[run.parameterPath] ?? []) : undefined;
}

const loaders = new Map<string, GpuSceneLoader>();

/** Scene loader for the entry's run, for `<GpuCanvas scene={...}>`; the module is lazy. */
export function getRunScene(entryId: string): GpuSceneLoader | undefined {
  const run = RUNS.get(entryId);
  if (!run) return undefined;
  const existing = loaders.get(entryId);
  if (existing) return existing;
  const loader = async (): Promise<GpuSceneModule> => {
    const module = await SCENE_LOADERS[run.scenePath]();
    return {default: module.default, parameters: [...(PARAMETER_FILES[run.parameterPath] ?? [])]};
  };
  loaders.set(entryId, loader);
  return loader;
}
