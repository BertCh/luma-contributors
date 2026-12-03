// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateRequirement} from '@luma-contributors/analysis/analysis-core';
import {addSurfacePreparationRecipe} from '@luma-contributors/analysis/gpu-spatial-analysis';
import type {Buffer} from '@luma.gl/core';
import type {GPURasterBufferBand} from '@luma.gl/graph/gpu-raster';
import type {
  CatalogGpuContext,
  CatalogParameterValue,
  CatalogRunOutput
} from '../analysis/catalog-binding-types';
import type {CatalogDataInput} from '../analysis/catalog-data-input';
import {withCatalogGpuSession, type CatalogGpuSession} from '../analysis/catalog-gpu-session';
import {
  CURATED_SURFACE_PREPARATION_BINDING,
  prepareSurfacePreparation,
  publishSurfacePreparation,
  uploadSurfacePreparationBand
} from '../curated/bindings/curated-surface-preparation-binding';
import {makeWorkflowOperationFromCatalogBinding} from './workflow-operations';
import type {
  WorkflowDocument,
  WorkflowOperationRegistry,
  WorkflowResidentRasterLayout
} from './workflow-types';

export const RESIDENT_SURFACE_INPUT = 'surface';
export const RESIDENT_SURFACE_OUTPUT = 'prepared-surface';
export const RESIDENT_SURFACE_BYTES_PER_CELL =
  Float32Array.BYTES_PER_ELEMENT + Uint32Array.BYTES_PER_ELEMENT;

/** One non-overlapping pair per edge. Execution may still use the CPU boundary on a cache hit. */
export function planWorkflowResidentSurfaces(
  document: WorkflowDocument,
  order: readonly string[],
  registry: WorkflowOperationRegistry,
  canRun: (stepId: string) => boolean
): ReadonlyMap<string, string> {
  const pairs = new Map<string, string>();
  const binding = CURATED_SURFACE_PREPARATION_BINDING;
  const operation = registry.get(binding.id);
  // An extension may supply an operation with this ID but different semantics or layout.
  if (!operation || operation !== makeWorkflowOperationFromCatalogBinding(binding)) return pairs;

  const steps = new Map(document.steps.map(step => [step.id, step]));
  const useCounts = new Map<string, number>();
  for (const step of document.steps) {
    for (const connection of Object.values(step.inputs)) {
      useCounts.set(connection.stepId, (useCounts.get(connection.stepId) ?? 0) + 1);
    }
  }
  const isEligible = (stepId: string): boolean => {
    const step = steps.get(stepId);
    return Boolean(
      step &&
        !step.disabled &&
        step.operationId === binding.id &&
        (step.engine ?? document.settings.engine) === 'auto'
    );
  };
  for (let index = 0; index + 1 < order.length; index++) {
    const producer = order[index];
    const consumer = order[index + 1];
    if (!isEligible(producer) || !isEligible(consumer) || useCounts.get(producer) !== 1)
      continue;
    const inputs = steps.get(consumer)!.inputs;
    const connection = inputs[RESIDENT_SURFACE_INPUT];
    if (
      Object.keys(inputs).length === 1 &&
      connection?.stepId === producer &&
      connection.output === RESIDENT_SURFACE_OUTPUT &&
      canRun(producer) &&
      canRun(consumer)
    ) {
      pairs.set(producer, consumer);
      index++;
    }
  }
  return pairs;
}

type ResidentBuffers = {
  layout: WorkflowResidentRasterLayout;
  values: Buffer;
  validity: Buffer;
};

/**
 * Run-local owner of the two detached catalog outputs. The consumer imports them by identity.
 * The shared inverse-distance recipe requires a finite float32 weighted numerator throughout
 * accumulation. At the catalog radius cap of 16, donor magnitudes up to 1e35 are a conservative
 * bound: at most 1088 offsets have weights at most one. Overflow can leave the cell unresolved.
 */
export class WorkflowResidentSurface {
  private buffers?: ResidentBuffers;
  private idleSignal?: AbortSignal;
  private readonly releaseOnAbort = (): void => this.release();

  constructor(readonly consumer: string) {}

  async runProducer(
    context: CatalogGpuContext,
    inputs: Readonly<Record<string, CatalogDataInput>>,
    parameters: Readonly<Record<string, CatalogParameterValue>>
  ): Promise<CatalogRunOutput> {
    const result = await this.run(context, inputs, parameters);
    const {signal} = context;
    if (signal?.aborted) {
      this.release();
      signal.throwIfAborted();
    }
    // The producer session has settled. Publication may now delay the next step indefinitely.
    this.idleSignal = signal;
    signal?.addEventListener('abort', this.releaseOnAbort, {once: true});
    return result;
  }

  runConsumer(
    context: CatalogGpuContext,
    inputs: Readonly<Record<string, CatalogDataInput>>,
    parameters: Readonly<Record<string, CatalogParameterValue>>,
    recordSubmission: (layout: WorkflowResidentRasterLayout) => void
  ): Promise<CatalogRunOutput> {
    context.signal?.throwIfAborted();
    // Once borrowed, the runner releases the buffers only after the consumer session settles.
    this.stopWatchingIdleAbort();
    if (!this.buffers)
      return CURATED_SURFACE_PREPARATION_BINDING.runDataGpu!(context, inputs, parameters);
    return this.run(context, inputs, parameters, this.buffers, recordSubmission);
  }

  release(): void {
    this.stopWatchingIdleAbort();
    const buffers = this.buffers;
    this.buffers = undefined;
    if (!buffers) return;
    try {
      buffers.values.destroy();
    } finally {
      buffers.validity.destroy();
    }
  }

  private stopWatchingIdleAbort(): void {
    this.idleSignal?.removeEventListener('abort', this.releaseOnAbort);
    this.idleSignal = undefined;
  }

  private async run(
    context: CatalogGpuContext,
    inputs: Readonly<Record<string, CatalogDataInput>>,
    parameters: Readonly<Record<string, CatalogParameterValue>>,
    resident?: ResidentBuffers,
    recordSubmission?: (layout: WorkflowResidentRasterLayout) => void
  ): Promise<CatalogRunOutput> {
    const {signal} = context;
    signal?.throwIfAborted();
    const {surface, settings} = prepareSurfacePreparation(inputs, parameters);
    const {width, height} = surface.grid;
    const cellCount = width * height;
    const id = CURATED_SURFACE_PREPARATION_BINDING.id;
    return withCatalogGpuSession(
      context.device,
      resident ? 'workflow-resident-surface-consumer' : 'workflow-resident-surface-producer',
      async session => {
        let input: GPURasterBufferBand;
        if (resident) {
          validateRequirement(
            id,
            resident.layout.width === width &&
              resident.layout.height === height &&
              surface.band.noDataValue === null,
            `surface must match the resident ${resident.layout.width} × ${resident.layout.height} grid with band.noDataValue equal to null`
          );
          input = {
            id: surface.id,
            format: 'float32',
            storage: {
              kind: 'buffer',
              values: importSurfaceColumn(session, 'values', resident.values, 'float32', cellCount)
            },
            validity: importSurfaceColumn(
              session,
              'validity',
              resident.validity,
              'uint32',
              cellCount
            )
          };
        } else {
          input = uploadSurfacePreparationBand(session, surface);
        }

        const values = session.output('values', 'float32', cellCount);
        const validity = session.output('validity', 'uint32', cellCount);
        const originalValidity = session.output('original', 'uint32', cellCount);
        const filled = session.output('filled', 'uint32', cellCount);
        const filtered = session.output('filtered', 'uint32', cellCount);
        const unresolvedCount = session.output('unresolved', 'uint32', 1);
        addSurfacePreparationRecipe(session.graph, {
          id,
          grid: surface.grid,
          input,
          maximumDistance: settings.maximumDistance,
          method: settings.method,
          ...(settings.filter
            ? {
                filter: {
                  radius: settings.radius,
                  quantile: settings.quantile,
                  borderMode: settings.borderMode,
                  noDataPolicy: settings.noDataPolicy
                }
              }
            : {}),
          output: {
            values: values.view,
            validity: validity.view,
            originalValidity: originalValidity.view,
            filled: filled.view,
            filtered: filtered.view,
            unresolvedCount: unresolvedCount.view
          }
        });
        session.run(signal);
        if (resident) recordSubmission?.(resident.layout);
        const readbacks = [
          session.readFloat32(values),
          session.readUint32(validity),
          session.readUint32(originalValidity),
          session.readUint32(filled),
          session.readUint32(filtered),
          session.readScalar(unresolvedCount)
        ] as const;
        let published: CatalogRunOutput;
        try {
          const [valueData, validityData, originalData, filledData, filteredData, unresolved] =
            await Promise.all(readbacks);
          signal?.throwIfAborted();
          published = publishSurfacePreparation(surface, settings, {
            values: valueData,
            validity: validityData,
            originalValidity: originalData,
            filled: filledData,
            filtered: filteredData,
            unresolvedCount: unresolved
          });
        } finally {
          // A failed read cannot permit session disposal while other readbacks still use it.
          await Promise.allSettled(readbacks);
        }
        signal?.throwIfAborted();
        if (!resident) {
          this.buffers = {
            layout: {width, height, byteLength: cellCount * RESIDENT_SURFACE_BYTES_PER_CELL},
            values: session.detach(values),
            validity: session.detach(validity)
          };
        }
        return {
          ...published,
          dispatchedContributors: settings.filter
            ? ['GPURasterFillNoData', 'GPURasterRankFilter']
            : ['GPURasterFillNoData']
        };
      }
    );
  }
}

function importSurfaceColumn<Format extends 'float32' | 'uint32'>(
  session: CatalogGpuSession,
  name: string,
  buffer: Buffer,
  format: Format,
  length: number
) {
  const handle = session.graph.importBuffer(
    {id: `resident-${name}`, byteLength: buffer.byteLength, usage: buffer.usage},
    buffer
  );
  return session.graph.createDataView(handle, {format, length});
}
