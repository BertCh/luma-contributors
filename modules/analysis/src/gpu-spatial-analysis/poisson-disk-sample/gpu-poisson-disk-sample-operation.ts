// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  captureConstructionFields,
  snapshotConstructionSpatialContext
} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {GPUContributorOperation} from '../../analysis-core/operations/gpu-contributor-operation';
import {snapshotRasterGrid} from '../../raster-analysis/raster-grid/raster-construction-snapshot';
import {
  GPUPoissonDiskSample,
  POISSON_STATUS_FIELDS,
  validatePoissonStatusFields,
  type GPUPoissonDiskSampleProps,
  type GPUPoissonDiskSampleStatus
} from './gpu-poisson-disk-sample';
import {
  POISSON_MAXIMUM_CELL_COUNT,
  type GPUPoissonDiskSampleRectangle
} from './poisson-disk-sample-parameters';

/** Names the graph vectors that back the sampler's input and output ports. */
export type PoissonDiskSampleOperationProps = Omit<
  GPUPoissonDiskSampleProps,
  'domain' | 'parameters' | 'rasterParameters' | 'output'
> & {
  domain:
    | GPUPoissonDiskSampleRectangle
    | {
        kind: 'raster';
        grid: GPURasterMetadata;
        /** Graph value names for the packed uint32 mask and optional validity. */
        mask: {values: string; validity?: string; noDataValue?: number};
      };
  /** One uint32 seed word. */
  parameters?: string;
  /** Six float32 raster affine words, for the raster domain. */
  rasterParameters?: string;
  /** Row capacity of each compact vector. */
  capacity: number;
  output: {
    positions: string;
    ids: string;
    status: Record<keyof GPUPoissonDiskSampleStatus, string>;
  };
};

/** Poisson-disk sampling as a named-value GPUGraph operation. */
export class GPUPoissonDiskSampleOperation extends GPUContributorOperation {
  constructor(input: PoissonDiskSampleOperationProps) {
    const props = captureConstructionFields(input, [
      'id',
      'spatialContext',
      'domain',
      'radius',
      'attemptsPerRound',
      'maximumIterations',
      'seed',
      'parameters',
      'rasterParameters',
      'capacity',
      'output'
    ]);
    const id = props.id ?? 'poisson-disk-sample';
    validateCapacity(id, 'capacity', props.capacity, 0, POISSON_MAXIMUM_CELL_COUNT);
    const kind = props.domain?.kind;
    validateRequirement(
      id,
      kind === 'raster' || kind === 'rectangle',
      'domain.kind must be rectangle or raster'
    );
    const domain =
      kind === 'raster'
        ? (() => {
            const raster = captureConstructionFields(props.domain, ['grid', 'mask']);
            validateRequirement(
              id,
              raster.grid !== undefined && Array.isArray(raster.grid.affine),
              'domain.grid must contain raster metadata and its affine'
            );
            validateRequirement(
              id,
              raster.mask !== undefined && typeof raster.mask === 'object',
              'domain.mask must name the raster mask graph value'
            );
            return {
              kind,
              grid: snapshotRasterGrid(raster.grid),
              mask: captureConstructionFields(raster.mask, ['values', 'validity', 'noDataValue'])
            };
          })()
        : {
            kind,
            bounds: Object.freeze([
              ...props.domain.bounds
            ]) as GPUPoissonDiskSampleRectangle['bounds']
          };
    const spatialContext = props.spatialContext
      ? snapshotConstructionSpatialContext(props.spatialContext)
      : undefined;
    validateRequirement(
      id,
      props.output !== undefined && typeof props.output === 'object',
      'output must name positions, ids and status graph values'
    );
    const output = captureConstructionFields(props.output, ['positions', 'ids', 'status']);
    validateRequirement(
      id,
      output.status && typeof output.status === 'object',
      'output.status must contain the named graph values'
    );
    validatePoissonStatusFields(id, output.status);
    const status = captureConstructionFields(output.status, POISSON_STATUS_FIELDS);
    super({
      id,
      inputs: {
        ...(domain.kind === 'raster'
          ? {
              mask: domain.mask.values,
              ...(domain.mask.validity === undefined ? {} : {validity: domain.mask.validity})
            }
          : {}),
        ...(props.parameters === undefined ? {} : {parameters: props.parameters}),
        ...(props.rasterParameters === undefined ? {} : {rasterParameters: props.rasterParameters})
      },
      outputs: {
        positions: {value: output.positions, format: 'float32x2', length: props.capacity},
        ids: {value: output.ids, format: 'uint32', length: props.capacity},
        ...Object.fromEntries(
          POISSON_STATUS_FIELDS.map(
            field => [field, {value: status[field], format: 'uint32', length: 1}] as const
          )
        )
      },
      emptyOutputPorts: ['positions', 'ids'],
      createContributor: getView =>
        new GPUPoissonDiskSample({
          id,
          spatialContext,
          radius: props.radius,
          seed: props.seed,
          attemptsPerRound: props.attemptsPerRound,
          maximumIterations: props.maximumIterations,
          parameters: props.parameters === undefined ? undefined : getView('parameters', 'uint32'),
          rasterParameters:
            props.rasterParameters === undefined
              ? undefined
              : getView('rasterParameters', 'float32'),
          domain:
            domain.kind === 'rectangle'
              ? domain
              : {
                  kind: 'raster',
                  grid: domain.grid,
                  mask: {
                    id: domain.mask.values,
                    format: 'uint32',
                    storage: {kind: 'buffer', values: getView('mask', 'uint32')},
                    validity:
                      domain.mask.validity === undefined
                        ? undefined
                        : getView('validity', 'uint32'),
                    noDataValue: domain.mask.noDataValue
                  }
                },
          output: {
            positions: getView<'float32x2'>('positions'),
            ids: getView<'uint32'>('ids'),
            status: {
              count: getView('count', 'uint32'),
              requiredCount: getView('requiredCount', 'uint32'),
              overflow: getView('overflow', 'uint32'),
              complete: getView('complete', 'uint32'),
              unresolvedCount: getView('unresolvedCount', 'uint32'),
              iterationCount: getView('iterationCount', 'uint32'),
              converged: getView('converged', 'uint32'),
              iterationLimitReached: getView('iterationLimitReached', 'uint32'),
              approximation: getView('approximation', 'uint32')
            }
          }
        })
    });
  }
}
