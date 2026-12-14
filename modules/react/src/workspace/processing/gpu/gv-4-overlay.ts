// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUPolygonOverlayPlanningProps} from '@luma-contributors/analysis/gpu-spatial-analysis';
import type {Device} from '@luma.gl/core/api';
import type {MapFeature} from '../../../map/features';
import type {Bounds} from '../../../map/projection';
import type {MapLayer} from '../../session';
import type {ToolImplementation, ToolInput, ToolRun, ToolValues} from '../types';
import {getPrefix, getTarget} from '../vector-common';
import {checkWorkflowStepOutput, createWorkflowBudget} from '../workflow-model';
import {
  createOverlayFrame,
  createOverlayPlan,
  extendOverlayBounds,
  inspectPolygon,
  MAXIMUM_OVERLAY_PASSES,
  MAXIMUM_OVERLAY_ROWS,
  MAXIMUM_OVERLAY_VERTICES,
  OVERLAY_CONTRIBUTOR,
  type OverlayFrame,
  packOverlayPolygons,
  runOverlayGraph,
  throwVertexLimit
} from './gv-4-overlay-graph';

type Tool = 'dissolve' | 'clip' | 'difference' | 'intersection';
type Pass = {
  leftRows: readonly number[];
  rightRows?: readonly number[];
  plan: GPUPolygonOverlayPlanningProps;
  properties?: MapFeature['properties'];
};
type Dimensions = {vertexCount: number; ringCount: number};
type OverlayInput = ToolInput & Pick<ToolRun, 'values'>;
type PreparedOverlay = {target?: MapLayer; passes: Pass[]; frame: OverlayFrame};

const NAMES = {
  dissolve: 'Dissolve',
  clip: 'Clip to polygons',
  difference: 'Erase by polygons',
  intersection: 'Intersect layers'
};
const NO_FEATURES = 'No features remain. Check the layer extents and selection.';
const POLYGON_ONLY =
  'WebGPU overlay requires polygons. Choose CPU for point, line, or mixed selections.';
const SNAP_ROUNDING =
  'WebGPU snaps edges to a float32 grid, which can close narrow gaps or remove thin slivers. Repair invalid polygons before overlay because WebGPU uses an even-odd fill for their rings.';

function checkPassCount(count: number) {
  if (count > MAXIMUM_OVERLAY_PASSES)
    throw new RangeError(
      `${OVERLAY_CONTRIBUTOR} exceeds the workspace's ${MAXIMUM_OVERLAY_PASSES} overlay pass limit (groups, source rows, or source-target pairs). Filter the layers or choose CPU.`
    );
}

function measurePolygons(
  layer: MapLayer,
  rows: readonly number[],
  inspected: WeakMap<MapFeature, ReturnType<typeof inspectPolygon>>
) {
  const dimensions = new Map<number, Dimensions>();
  const total = {vertexCount: 0, ringCount: 0};
  let bounds: Bounds = [Infinity, Infinity, -Infinity, -Infinity];
  for (const row of rows) {
    const feature = layer.features[row];
    if (!feature) throw new Error('Choose an available polygon feature.');
    let size = inspected.get(feature);
    if (!size) {
      size = inspectPolygon(feature);
      inspected.set(feature, size);
    }
    dimensions.set(row, size);
    bounds = extendOverlayBounds(bounds, size.bounds);
    total.vertexCount += size.vertexCount;
    total.ringCount += size.ringCount;
    if (total.vertexCount > MAXIMUM_OVERLAY_VERTICES) throwVertexLimit();
  }
  return {total, dimensions, bounds};
}

function planDissolve(
  input: OverlayInput,
  dimensions: ReadonlyMap<number, Dimensions>,
  step: number
): Pass[] {
  const field = input.values['field'];
  const groups = new Map<unknown, {rows: number[]; size: Dimensions}>();
  for (const row of input.rows) {
    const {properties} = input.layer.features[row];
    const value =
      field && Object.hasOwn(properties, String(field))
        ? (properties[String(field)] ?? null)
        : null;
    if (value !== null && typeof value === 'object')
      throw new Error('Choose a grouping field containing simple values.');
    let group = groups.get(value);
    if (!group) {
      group = {rows: [], size: {vertexCount: 0, ringCount: 0}};
      groups.set(value, group);
      checkPassCount(groups.size);
    }
    group.rows.push(row);
    const size = dimensions.get(row)!;
    group.size.vertexCount += size.vertexCount;
    group.size.ringCount += size.ringCount;
  }
  return Array.from(groups, ([value, {rows, size}]) => {
    const properties: MapFeature['properties'] = {featureCount: rows.length};
    if (field)
      Object.defineProperty(properties, field === 'featureCount' ? 'group' : String(field), {
        value,
        enumerable: true
      });
    return {leftRows: rows, plan: createOverlayPlan('dissolve', size, undefined, step), properties};
  });
}

function planBinary(
  tool: Exclude<Tool, 'dissolve'>,
  rows: readonly number[],
  targetRows: readonly number[],
  left: ReadonlyMap<number, Dimensions>,
  right: ReturnType<typeof measurePolygons>,
  step: number
): Pass[] {
  const operation = tool === 'difference' ? 'difference' : 'intersection';
  return rows.flatMap(leftRow => {
    const leftSize = left.get(leftRow)!;
    if (tool !== 'intersection')
      return [
        {
          leftRows: [leftRow],
          rightRows: targetRows,
          plan: createOverlayPlan(operation, leftSize, right.total, step)
        }
      ];
    return targetRows.map(rightRow => ({
      leftRows: [leftRow],
      rightRows: [rightRow],
      plan: createOverlayPlan(operation, leftSize, right.dimensions.get(rightRow)!, step)
    }));
  });
}

function prepareOverlay(input: OverlayInput, tool: Tool): PreparedOverlay {
  const {layer, rows, values} = input;
  const target = tool === 'dissolve' ? undefined : getTarget(input, values);
  if (!rows.length) throw new Error(NO_FEATURES);
  if (input.kind !== 'polygon' || (target && target.kind !== 'polygon'))
    throw new Error(POLYGON_ONLY);
  if (rows.length + (target?.features.length ?? 0) > MAXIMUM_OVERLAY_ROWS)
    throw new RangeError(
      `${OVERLAY_CONTRIBUTOR} exceeds the workspace's ${MAXIMUM_OVERLAY_ROWS.toLocaleString()} combined feature row limit. Filter the layers or choose CPU.`
    );
  if (target) checkPassCount(rows.length * (tool === 'intersection' ? target.features.length : 1));

  const inspected = new WeakMap<MapFeature, ReturnType<typeof inspectPolygon>>();
  const left = measurePolygons(layer, rows, inspected);
  const targetRows = target?.features.map((_, row) => row) ?? [];
  const right = target && measurePolygons(target, targetRows, inspected);
  const frame = createOverlayFrame(
    right ? extendOverlayBounds(left.bounds, right.bounds) : left.bounds
  );
  const passes =
    tool === 'dissolve'
      ? planDissolve(input, left.dimensions, frame.step)
      : planBinary(tool, rows, targetRows, left.dimensions, right!, frame.step);
  const outputVertices = passes.reduce((sum, {plan}) => sum + plan.output.vertexCapacity, 0);
  if (outputVertices > 1_000_000)
    throw new RangeError(
      OVERLAY_CONTRIBUTOR +
        " exceeds the workspace's 1,000,000 output vertex budget. Filter the layers or choose CPU."
    );
  return {target, passes, frame};
}

function createOverlayFeature(
  tool: Tool,
  pass: Pass,
  geometry: MapFeature['geometry'],
  input: ToolRun,
  target: MapLayer | undefined,
  prefix: string
): MapFeature {
  if (tool === 'dissolve') return {type: 'Feature', geometry, properties: pass.properties!};
  const original = input.layer.features[pass.leftRows[0]];
  if (tool !== 'intersection') return {...original, geometry, bbox: undefined};
  const properties = {...original.properties};
  for (const [key, value] of Object.entries(target!.features[pass.rightRows![0]].properties))
    properties[prefix + key] = value;
  return {type: 'Feature', geometry, properties};
}

async function runPasses(
  input: ToolRun,
  device: Device,
  tool: Tool,
  {target, passes, frame}: PreparedOverlay
) {
  const {planGPUPolygonOverlay} = await import('@luma-contributors/analysis/gpu-spatial-analysis');
  const {signal, progress, outputLimits} = input;
  signal.throwIfAborted();
  const budget = outputLimits && createWorkflowBudget(outputLimits);
  if (budget) checkWorkflowStepOutput(tool, input, input.values, budget);
  for (const {plan} of passes) {
    try {
      planGPUPolygonOverlay(device, plan);
    } catch (error) {
      throw new Error(`${error instanceof Error ? error.message : String(error)} Choose CPU.`, {
        cause: error
      });
    }
  }

  const features: MapFeature[] = [];
  const outputFields = new Set<string>();
  const prefix = tool === 'intersection' ? getPrefix(input.layer.keys, 'overlay') : '';
  for (const [index, pass] of passes.entries()) {
    progress?.(
      0.1 + 0.85 * (index / passes.length),
      `Running ${NAMES[tool]} on WebGPU (${index + 1}/${passes.length})`
    );
    signal.throwIfAborted();
    const originals = new Map<string, readonly number[]>();
    const left = packOverlayPolygons({...input, rows: pass.leftRows}, frame.origin, originals);
    const right =
      target &&
      pass.rightRows &&
      packOverlayPolygons(
        {...input, layer: target, kind: target.kind, rows: pass.rightRows},
        left.origin,
        originals
      );
    const geometry = await runOverlayGraph(device, signal, pass.plan, left, right);
    if (!geometry) {
      if (tool === 'dissolve')
        throw new Error('WebGPU snap rounding collapsed a dissolve group. Choose CPU.');
      continue;
    }
    const feature = createOverlayFeature(tool, pass, geometry, input, target, prefix);
    if (budget) {
      for (const field of Object.keys(feature.properties)) outputFields.add(field);
      const outputRows = features.length + 1;
      // Publication allocates property and column slots across the entire emitted schema.
      budget.check(outputRows, outputRows * (1 + 2 * outputFields.size));
    }
    features.push(feature);
  }
  return features;
}

export function polygonOverlayTool(tool: Tool): ToolImplementation {
  type DispatchInput = OverlayInput & Partial<Pick<ToolRun, 'engine' | 'signal'>>;
  // Dispatch passes the same active settings object and signal to supports and run.
  const pending = new WeakMap<
    ToolValues,
    {
      input: DispatchInput;
      field: ToolValues[string] | undefined;
      target: ToolValues[string] | undefined;
      prepared: PreparedOverlay;
    }
  >();
  return {
    contributors: [OVERLAY_CONTRIBUTOR],
    difference: SNAP_ROUNDING,
    supports(input: DispatchInput) {
      input.signal?.throwIfAborted();
      try {
        const prepared = prepareOverlay(input, tool);
        if (input.signal)
          pending.set(input.values, {
            input,
            field: input.values['field'],
            target: input.values['target'],
            prepared
          });
        return true;
      } catch (error) {
        if (input.engine === 'WebGPU') throw error;
        return false;
      }
    },
    async run(input) {
      const {device, signal, progress, layer, rows, values} = input;
      signal.throwIfAborted();
      if (!device || device.type !== 'webgpu' || device.isLost)
        throw new Error(NAMES[tool] + ' requires a live WebGPU device.');
      progress?.(0, 'Planning polygon overlay');
      signal.throwIfAborted();
      const cached = pending.get(values);
      pending.delete(values);
      const prepared =
        cached &&
        cached.input.signal === signal &&
        cached.input.layer === layer &&
        cached.input.layers === input.layers &&
        cached.input.rows === rows &&
        cached.input.kind === input.kind &&
        cached.field === values['field'] &&
        cached.target === values['target']
          ? cached.prepared
          : prepareOverlay(input, tool);
      const features = await runPasses(input, device, tool, prepared);
      if (!features.length) throw new Error(NO_FEATURES);
      signal.throwIfAborted();
      progress?.(1, 'Finished polygon overlay');
      const name = NAMES[tool];
      const {target} = prepared;
      const operation = target
        ? name + ' × ' + target.name
        : name + (values['field'] ? ' by ' + values['field'] : '');
      return {
        name: name + ' · ' + layer.name,
        source:
          layer.name +
          ' · ' +
          operation +
          ' · planar longitude/latitude · WebGPU (' +
          OVERLAY_CONTRIBUTOR +
          ')',
        features,
        style: {field: tool === 'dissolve' ? 'featureCount' : layer.style.field}
      };
    }
  };
}
