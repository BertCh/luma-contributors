// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type CommandEncoder, type Device} from '@luma.gl/core/api';
import {
  AnalysisValidationError,
  validateCapacity,
  validateMaximumCount
} from '@luma-contributors/analysis/analysis-core';
import {defineCommandPipeline, type CommandPipelineResult} from '../../../core/command-graph';
import {destroyResources, type OwnedResource, rollbackResources} from '../../../core/resources';
import type {MapDataset} from '../../session';
import {validateBand} from '../../../terrain/terrain';
import {getBand, getGrid, getRasterBandPrecision} from '../raster-grid';
import type {ToolRun} from '../types';
import {assembleFill, buildFill, prepareFillResult} from './gr-1-fill';
import {assembleFocal, buildFocal, type FocalOperation, prepareFocalCounts} from './gr-1-focal';
import {checkRasterBudget, MAXIMUM_RASTER_CELLS, requireRasterDevice} from './gr-1-limits';
import {readFloat32Buffer, readUint32Buffer} from './pack';
import {createRasterStorage, gridMetadata, packRasterValues} from './raster-graph';
import type {ResidentRasterInput, ResidentRasterSetup, ResidentRasterStep} from './resident-raster';
import {parseRasterStep, type ResidentRasterPlan, residentRasterLink} from './resident-raster-plan';
import {submitSurface, surfaceLink} from './surface';

type Frame =
  | {kind: 'focal'; values: Buffer; position: Buffer; counts: Buffer}
  | {kind: 'fill'; values: Buffer; filled: Buffer};
type Outputs = {values: Buffer; frames: Frame[]};
type NeighborhoodStep = Extract<ResidentRasterStep, {kind: 'fill'}> | FocalOperation;
type NeighborhoodSetup = Omit<ResidentRasterSetup, 'steps'> & {
  steps: readonly NeighborhoodStep[];
};

const OPERATION = 'atlas-raster-steps';
const MAXIMUM_WINDOW_SAMPLES = 128 * 1024 ** 2;
const MAXIMUM_RANK_COMPARISONS = 2 ** 32 - 1;
const WINDOW_SAMPLE_LIMIT = 'window sample count (choose CPU for larger jobs)';
const RANK_COMPARISON_LIMIT = 'rank comparison count (choose CPU for larger jobs)';
const FUSION_LIMITS = new Set([
  'raster step count',
  WINDOW_SAMPLE_LIMIT,
  RANK_COMPARISON_LIMIT,
  'estimated raster bytes'
]);

export function checkNeighborhoodCapacity(
  device: Device,
  {grid, steps}: NeighborhoodSetup,
  publish: boolean,
  eligibility?: Uint32Array
) {
  const {width, height} = grid;
  validateBand(device, width, height);
  const cellCount = width * height;
  validateCapacity(OPERATION, 'grid cell count', cellCount, 1, MAXIMUM_RASTER_CELLS);
  validateCapacity(OPERATION, 'raster step count', steps.length, 1, 32);
  if (eligibility && eligibility.length !== cellCount)
    throw new RangeError('The raster eligibility mask must contain one word per cell.');

  let planes = 1 + Number(Boolean(eligibility));
  let parameterWords = 0;
  let windowSamples = 0;
  let rankComparisons = 0;
  for (const step of steps) {
    if (step.kind === 'fill') {
      validateCapacity('raster-fill', 'maximum passes', step.passes, 1, 50);
      validateCapacity('raster-fill', 'minimum neighbors', step.minimum, 1, 8);
      // Validity values and flags, means, merged surface, optional eligibility and provenance.
      planes += step.passes * (4 + Number(Boolean(eligibility)) + Number(publish));
      parameterWords += 20 + (publish ? 8 * step.passes : 0);
      windowSamples += 9 * cellCount * step.passes;
    } else {
      if (
        step.kind !== 'focal' ||
        !parseRasterStep(
          'raster-focal',
          step.statistic === 'Relative position' ? {...step, statistic: 'Mean'} : step
        ) ||
        step.radius === undefined ||
        step.statistic === undefined
      )
        throw new RangeError('Choose a focal statistic and a radius between 1 and 5 cells.');
      if (step.statistic === 'Relative position' && !publish)
        throw new Error('Relative position requires a published focal result.');
      const windowSize = (step.radius * 2 + 1) ** 2;
      // Includes contributor band conversions, intermediates and terminal outputs.
      planes += 16;
      parameterWords += 36;
      windowSamples += windowSize * cellCount * (step.statistic === 'Standard deviation' ? 4 : 2);
      if (step.statistic === 'Median') rankComparisons += windowSize * (windowSize - 1) * cellCount;
    }
  }
  validateMaximumCount(OPERATION, WINDOW_SAMPLE_LIMIT, windowSamples, MAXIMUM_WINDOW_SAMPLES);
  validateMaximumCount(OPERATION, RANK_COMPARISON_LIMIT, rankComparisons, MAXIMUM_RANK_COMPARISONS);
  checkRasterBudget(
    OPERATION,
    device.limits,
    Math.max(cellCount, 8) * 4,
    (planes * cellCount + parameterWords) * 4
  );
}

/** The map requests diagnostics for publication. Standalone sessions keep intermediate bands transient. */
export async function compileNeighborhood(
  device: Device,
  {grid: original, steps}: NeighborhoodSetup,
  publish = false,
  eligibility?: Uint32Array,
  signal?: AbortSignal
) {
  signal?.throwIfAborted();
  const grid = Object.freeze({...original, affine: Object.freeze([...original.affine] as const)});
  const {width, height} = grid;
  checkNeighborhoodCapacity(device, {grid, steps}, publish, eligibility);
  const pipeline = defineCommandPipeline<void, ResidentRasterInput, Outputs>({
    id: OPERATION,
    build(context) {
      const {graph} = context;
      const length = width * height;
      const source = graph.importBuffer({
        id: 'source',
        byteLength: length * 4,
        usage: Buffer.STORAGE
      });
      let current = graph.createDataView(source, {format: 'float32', length});
      let final: Buffer | undefined;
      const frames: Frame[] = [];
      for (const [index, step] of steps.entries()) {
        signal?.throwIfAborted();
        const resources = createRasterStorage(context, grid, 'stage-' + index + '-');
        const last = index === steps.length - 1;
        if (step.kind === 'fill') {
          const {surface, filled} = buildFill(
            resources,
            current,
            step,
            publish,
            last,
            eligibility,
            signal
          );
          current = surface.view;
          final = surface.buffer;
          if (filled)
            frames.push({
              kind: 'fill',
              values: surface.buffer!,
              filled: filled.buffer
            });
        } else {
          const {summary, position, counts} = buildFocal(resources, current, step, publish, last);
          current = summary.view;
          final = summary.buffer;
          if (counts)
            frames.push({
              kind: 'focal',
              values: summary.buffer!,
              position: position.buffer!,
              counts: counts.buffer
            });
        }
      }
      const values = final!;
      return {
        outputs: {values, frames},
        bind(input) {
          validateBand(device, width, height, input.values);
          if (input.values.handle === values.handle)
            throw new Error('Raster input must not alias the session output.');
          return {parameters: undefined, buffers: {source: input.values}};
        }
      };
    }
  });
  const session = await pipeline.create(device);
  function expose({outputs, revision, retain, isCurrent}: CommandPipelineResult<Outputs>) {
    return {...outputs, grid, revision, retain, isCurrent};
  }
  return {
    run(input: ResidentRasterInput) {
      signal?.throwIfAborted();
      return expose(session.run(input));
    },
    encode(encoder: CommandEncoder, input: ResidentRasterInput) {
      signal?.throwIfAborted();
      return expose(session.encode(encoder, input));
    },
    destroy: session.destroy
  };
}

async function readFrame(frame: Frame, signal: AbortSignal, cellCount: number) {
  const values = await readFloat32Buffer(frame.values, signal, cellCount);
  if (frame.kind === 'fill') {
    const filled = await readFloat32Buffer(frame.filled, signal, cellCount);
    return {kind: frame.kind, values, filled};
  }
  const counts = await readUint32Buffer(frame.counts, signal, cellCount);
  const position =
    frame.position === frame.values
      ? values
      : await readFloat32Buffer(frame.position, signal, cellCount);
  return {kind: frame.kind, values, position, counts};
}

function getOperation(toolId: string, values: ToolRun['values']): NeighborhoodStep {
  if (toolId === 'raster-fill') {
    const step = parseRasterStep(toolId, {
      ...values,
      passes: Number(values['passes']),
      minimum: Number(values['minimum'])
    });
    if (step) return step;
    throw new Error('Choose 1–50 passes and 1–8 neighbors.');
  }
  const relative = values['statistic'] === 'Relative position';
  const step = parseRasterStep(toolId, {
    ...values,
    radius: Number(values['radius']),
    statistic: relative ? 'Mean' : values['statistic']
  });
  if (!step || step.kind !== 'focal')
    throw new Error('Choose a focal statistic and a radius between 1 and 5 cells.');
  return relative ? {...step, statistic: 'Relative position'} : step;
}

async function compileWorkflowNeighborhood(
  device: Device,
  grid: NeighborhoodSetup['grid'],
  operation: NeighborhoodStep,
  plan: ResidentRasterPlan | undefined,
  eligibility: Uint32Array | undefined,
  signal: AbortSignal
) {
  if (plan) {
    try {
      const session = await compileNeighborhood(
        device,
        {grid, steps: plan.steps},
        true,
        eligibility,
        signal
      );
      return {session, plan, steps: plan.steps};
    } catch (error) {
      if (
        !(error instanceof AnalysisValidationError) ||
        error.id !== OPERATION ||
        error.code !== 'INTEGER_RANGE' ||
        !FUSION_LIMITS.has(error.path)
      )
        throw error;
    }
  }
  // The workflow continues to request each step. Only successful fusion supplies cached frames.
  const steps = [operation];
  const session = await compileNeighborhood(device, {grid, steps}, true, eligibility, signal);
  return {session, plan: undefined, steps};
}

async function runNeighborhood(input: ToolRun, toolId: string) {
  const {signal, values, progress} = input;
  const device = requireRasterDevice(input, toolId);
  const link = input[residentRasterLink];
  const publish = link?.plan.publish.get(link.target);
  if (link && publish) {
    const result = publish(input);
    link.plan.publish.delete(link.target);
    progress?.(1, 'Published the shared WebGPU raster');
    signal.throwIfAborted();
    return {
      ...result,
      summary: [
        ...(result.summary ?? []),
        {label: 'Raster input', value: 'GPU buffer shared with the preceding step'}
      ]
    };
  }

  progress?.(0.1, 'Preparing the selected grid cells');
  signal.throwIfAborted();
  const layout = getGrid(input);
  if (!input.rows.length) throw new Error('Choose a grid with 1 to 65,536 cells.');
  const complete = layout.rows.every(row => row >= 0);
  const operation = getOperation(toolId, values);
  const requestedPlan =
    complete && link && link.target === link.plan.targets[0] ? link.plan : undefined;
  const original = getBand(input.layer, layout, values['field']);
  const band = packRasterValues(original);
  const eligibility =
    !complete && operation.kind === 'fill'
      ? Uint32Array.from(layout.rows, row => Number(row >= 0))
      : undefined;
  const {session, plan, steps} = await compileWorkflowNeighborhood(
    device,
    gridMetadata(layout),
    operation,
    requestedPlan,
    eligibility,
    signal
  );
  const terrain = plan ? plan.terrain : input[surfaceLink];
  const owned: OwnedResource[] = [session];
  const snapshots: ((run: ToolRun) => MapDataset)[] = [];
  let first: MapDataset;
  try {
    progress?.(0.5, 'Running raster neighborhoods on WebGPU');
    signal.throwIfAborted();
    const source = device.createBuffer({usage: Buffer.STORAGE, data: band});
    owned.unshift(source);
    const frame = {values: source};
    const result =
      terrain && complete && layout.width >= 3 && layout.height >= 3
        ? await submitSurface(terrain, device, signal, encoder => session.encode(encoder, frame))
        : session.run(frame);
    let measurements: Float32Array | Float64Array = original;
    let precision = getRasterBandPrecision(layout, values['field']);
    for (const [index, output] of result.frames.entries()) {
      progress?.(0.75 + (0.2 * index) / result.frames.length, 'Reading WebGPU raster results');
      const frame = await readFrame(output, signal, layout.rows.length);
      const step = steps[index];
      if (frame.kind === 'fill' && step.kind === 'fill') {
        const prepared = prepareFillResult(
          layout,
          measurements,
          precision,
          frame.values,
          frame.filled,
          step.passes
        );
        snapshots.push((run: ToolRun) => assembleFill(run, getGrid(run), prepared));
        measurements = prepared.band;
        precision = prepared.allFloat32 ? true : new Set(prepared.float32Cells);
      } else if (frame.kind === 'focal' && step.kind === 'focal') {
        const counts = prepareFocalCounts(
          step,
          measurements,
          frame.values,
          frame.position,
          frame.counts
        );
        snapshots.push((run: ToolRun) =>
          assembleFocal(run, getGrid(run), frame.values, frame.position, counts)
        );
        measurements = frame.values;
        precision = true;
      } else {
        throw new Error('The resident raster result does not match the workflow step.');
      }
    }
    first = snapshots[0](input);
    progress?.(1, 'Raster neighborhoods complete');
    signal.throwIfAborted();
  } catch (error) {
    if (terrain) delete terrain.bands;
    rollbackResources(OPERATION, owned, error, 'execution');
  }
  destroyResources(OPERATION, owned);
  if (plan)
    for (let index = 1; index < snapshots.length; index++)
      plan.publish.set(plan.targets[index], snapshots[index]);
  return first;
}

export function runFocal(input: ToolRun) {
  return runNeighborhood(input, 'raster-focal');
}

export function runFill(input: ToolRun) {
  return runNeighborhood(input, 'raster-fill');
}
