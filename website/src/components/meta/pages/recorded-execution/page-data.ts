// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {FEATURED_LENS_SCENARIOS} from '../../../../lens/featured.ts';
import {
  extractRecordedExecution,
  type RecordedExecution,
  type RecordedExecutionInput
} from './recorded-execution.ts';

const FEATURED_SCENARIOS = new Set<string>(Object.values(FEATURED_LENS_SCENARIOS));
const TERRAIN_SCENARIO = 'gpu-terrain.terrain-rgb-decode';

/** Collects the page extracts alongside the models, from the same decoded source snapshots. */
export function createExplanationExecutionData() {
  const lenses: Record<string, RecordedExecution> = {};
  let terrain: RecordedExecution | undefined;
  return {
    addRecord(scenarioId: string, record: RecordedExecutionInput) {
      if (FEATURED_SCENARIOS.has(scenarioId)) lenses[scenarioId] = extractRecordedExecution(record);
      if (scenarioId === TERRAIN_SCENARIO) terrain = extractRecordedExecution(record);
    },
    serialize(): [path: string, text: string][] {
      return [
        ['lenses/recorded-execution.json', `${JSON.stringify(lenses)}\n`],
        [
          'kernels/recorded-execution.json',
          `${JSON.stringify(terrain ?? {graphs: [], shaders: []})}\n`
        ]
      ];
    }
  };
}
