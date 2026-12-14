// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUAnalysisOperator} from '@luma-contributors/analysis';
import {getEntrySeed} from '../../../../website/src/catalog/entry-seed';
import type {CatalogEntry} from '../../../../website/src/catalog/schema';
import {getDemo} from '../../../../website/src/gpu/demos';
import type {RunLegendItem} from '../../../../website/src/gpu/runs/legend';
import {
  getRunLegend,
  getRunParameters,
  getRunScene
} from '../../../../website/src/gpu/runs/registry';
import type {GpuSceneLoader, GpuSceneParameters} from '../../../../website/src/gpu/types';

export type LiveRunEntry = Pick<
  CatalogEntry,
  'id' | 'importPath' | 'symbol' | 'title' | 'summary' | 'explanation' | 'preview'
>;

export type LiveRun = Pick<LiveRunEntry, 'id' | 'title' | 'summary' | 'explanation'> & {
  seed: number;
  scene: GpuSceneLoader;
  parameters: GpuSceneParameters;
  legend?: readonly RunLegendItem[];
  source: 'demo' | 'run';
};

// The example's Vite plugin strips the unused documentation fields from these data modules.
const ENTRY_GROUPS = import.meta.glob<LiveRunEntry[]>(
  '../../../../website/src/catalog/entries/*.ts',
  {
    eager: true,
    import: 'entries',
    query: '?live-run'
  }
);

const RUNS_BY_OPERATOR = new Map<string, LiveRun[]>();
for (const entry of Object.values(ENTRY_GROUPS).flat()) {
  const {id, title, summary, explanation} = entry;
  const demo = getDemo(id);
  const scene = demo?.loader ?? getRunScene(id);
  if (!scene) continue;

  const identity = `${entry.importPath}:${entry.symbol}`;
  const runs = RUNS_BY_OPERATOR.get(identity) ?? [];
  runs.push({
    id,
    title,
    summary,
    explanation,
    seed: getEntrySeed(entry),
    scene,
    parameters: demo?.parameters ?? getRunParameters(id) ?? [],
    legend: getRunLegend(id),
    source: demo ? 'demo' : 'run'
  });
  RUNS_BY_OPERATOR.set(identity, runs);
}

// A single export can have multiple pages (pointcloud-surfaces and its graph operation).
// Prefer flagship demos, then use catalog IDs so file discovery order cannot choose the default.
for (const runs of RUNS_BY_OPERATOR.values()) {
  runs.sort((first, second) => {
    if (first.source !== second.source) return first.source === 'demo' ? -1 : 1;
    return first.id < second.id ? -1 : first.id > second.id ? 1 : 0;
  });
}

export function getLiveRuns(
  operator: Pick<GPUAnalysisOperator, 'package' | 'exportName'>
): readonly LiveRun[] {
  return RUNS_BY_OPERATOR.get(`${operator.package}:${operator.exportName}`) ?? [];
}

export function getLiveRun(operator: GPUAnalysisOperator): LiveRun | undefined {
  return getLiveRuns(operator)[0];
}
