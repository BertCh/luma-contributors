// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {MapDataset} from '../../session';
import type {ToolRun, ToolValues} from '../types';
import type {WorkflowResults, WorkflowStep} from '../workflow-model';
import type {ResidentRasterStep} from './resident-raster';
import {planSurfaceLink, type SurfaceLink} from './surface';

export const residentRasterLink = Symbol('workflow raster chain');

export type ResidentRasterPlan = {
  targets: string[];
  steps: ResidentRasterStep[];
  terrain?: SurfaceLink;
  /** Host publication after the shared submission. No retained device resources. */
  publish: Map<string, (run: ToolRun) => MapDataset>;
};

export function parseRasterStep(id: string, values: ToolValues): ResidentRasterStep | undefined {
  if (id === 'raster-fill') {
    const {passes = 5, minimum = 2} = values;
    if (
      typeof passes === 'number' &&
      Number.isInteger(passes) &&
      passes >= 1 &&
      passes <= 50 &&
      typeof minimum === 'number' &&
      Number.isInteger(minimum) &&
      minimum >= 1 &&
      minimum <= 8
    )
      return {kind: 'fill', passes, minimum};
  }
  if (id === 'raster-focal') {
    const {radius = 1, statistic = 'Mean'} = values;
    if (typeof radius !== 'number' || !Number.isInteger(radius) || radius < 1 || radius > 5) return;
    switch (statistic) {
      case 'Mean':
      case 'Median':
      case 'Minimum':
      case 'Maximum':
      case 'Range':
      case 'Standard deviation':
        return {kind: 'focal', radius, statistic};
    }
  }
  return;
}

/** Fuse only explicitly connected primary bands of consecutive, uncomputed steps. */
export function planResidentRaster(
  steps: readonly WorkflowStep[],
  index: number,
  values: ToolValues,
  requested: ReadonlySet<string>,
  completed: WorkflowResults
): ResidentRasterPlan | undefined {
  const plan: ResidentRasterPlan = {targets: [], steps: [], publish: new Map()};
  let field: string | undefined;
  for (let position = index; position < steps.length; position++) {
    const step = steps[position];
    if (step.engine === 'CPU' || !requested.has(step.id) || completed.has(step.id)) break;
    const settings = position === index ? values : step.values;
    // Only nonfinite gaps are carried through the resident bands. A sentinel
    // requires a separate input conversion, including when the sentinel is zero.
    if (settings['noDataValue'] !== undefined && settings['noDataValue'] !== '') break;
    if (position > index && (step.source !== steps[position - 1].id || settings['field'] !== field))
      break;
    const operation = parseRasterStep(step.toolId, settings);
    if (!operation) {
      if (plan.steps.length >= 2 && step.toolId === 'terrain-derivatives') {
        const previous = steps[position - 1];
        plan.terrain = planSurfaceLink(previous, {statistic: 'Mean', ...previous.values}, step);
      }
      break;
    }
    field = operation.kind === 'fill' ? 'Filled' : 'Focal ' + operation.statistic.toLowerCase();
    plan.targets.push(step.id);
    plan.steps.push(operation);
  }
  return plan.steps.length >= 2 ? plan : undefined;
}
