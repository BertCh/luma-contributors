// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {GPUContributorOperation} from '../../analysis-core/operations/gpu-contributor-operation';
import {snapshotRasterGrid} from '../raster-grid/raster-construction-snapshot';
import {
  validateRasterFractionalDistributionOptions,
  snapshotRasterFractionalDistributionOutput
} from './raster-fractional-distribution-options';
import {
  resolveRasterOperationBand,
  snapshotRasterOperationBand,
  validateRasterOperationBand,
  type RasterOperationBand
} from '../raster-grid/raster-operation-band';
import {
  GPURasterFractionalZonalDistribution,
  type GPURasterFractionalZonalDistributionProps,
  type GPURasterFractionalZonalDistributionOutput
} from '../gpu-raster-fractional-zonal-distribution';

/** Operation ports of the fractional distribution, all packed scalar vectors. */
export type RasterFractionalZonalDistributionOperationProps = {
  id?: string;
  grid: GPURasterMetadata;
  input: RasterOperationBand;
  zoneCount: number;
  /** Explicit length of the probabilities graph value. */
  probabilityCount: number;
  observationWeights?: string;
  cellAreas?: string;
  parameters?: string;
  /** Default uniform; non-uniform ground areas require an axis-aligned grid and no cellAreas. */
  cellSizeMode?: GPURasterFractionalZonalDistributionProps['cellSizeMode'];
  quantileMethod?: 'exactextract' | 'inverse-cdf';
  coverage: {
    zoneIds: string;
    cellIds: string;
    fractions: string;
    zoneValidity: string;
    status: {count: string; requiredCount: string; overflow: string; candidateOverflow?: string};
  };
  probabilities: string;
  output: {[Port in keyof GPURasterFractionalZonalDistributionOutput]: string};
};

/** Operation form of the vector-backed fractional zonal distribution contributor. */
export class GPURasterFractionalZonalDistributionOperation extends GPUContributorOperation {
  constructor(inputProps: RasterFractionalZonalDistributionOperationProps) {
    const captured = captureConstructionFields(inputProps, [
      'id',
      'grid',
      'input',
      'zoneCount',
      'probabilityCount',
      'observationWeights',
      'cellAreas',
      'parameters',
      'cellSizeMode',
      'quantileMethod',
      'coverage',
      'probabilities',
      'output'
    ]);
    const coverage = captureConstructionFields(captured.coverage, [
      'zoneIds',
      'cellIds',
      'fractions',
      'zoneValidity',
      'status'
    ]);
    const props = Object.freeze({
      ...captured,
      grid: snapshotRasterGrid(captured.grid),
      input: snapshotRasterOperationBand(captured.input),
      coverage: Object.freeze({
        ...coverage,
        status: captureConstructionFields(coverage.status, [
          'count',
          'requiredCount',
          'overflow',
          'candidateOverflow'
        ])
      }),
      output: snapshotRasterFractionalDistributionOutput(captured.output)
    });
    const id = props.id ?? 'raster-fractional-zonal-distribution';
    validateRasterOperationBand(id, props.input, props.grid);
    validateRasterFractionalDistributionOptions(id, props, props.cellAreas !== undefined);
    super({
      id,
      inputs: {
        values: props.input.storage.values,
        probabilities: props.probabilities,
        zoneIds: props.coverage.zoneIds,
        cellIds: props.coverage.cellIds,
        fractions: props.coverage.fractions,
        zoneValidity: props.coverage.zoneValidity,
        count: props.coverage.status.count,
        requiredCount: props.coverage.status.requiredCount,
        overflow: props.coverage.status.overflow,
        ...(props.coverage.status.candidateOverflow !== undefined
          ? {candidateOverflow: props.coverage.status.candidateOverflow}
          : {}),
        ...(props.input.validity !== undefined ? {inputValidity: props.input.validity} : {}),
        ...(props.observationWeights !== undefined
          ? {observationWeights: props.observationWeights}
          : {}),
        ...(props.cellAreas !== undefined ? {cellAreas: props.cellAreas} : {}),
        ...(props.parameters !== undefined ? {parameters: props.parameters} : {})
      },
      outputs: Object.fromEntries(
        Object.entries(props.output).map(([port, value]) => [
          port,
          {
            value,
            format:
              port === 'validity' || port === 'status' || port === 'quantileValidity'
                ? ('uint32' as const)
                : ('float32' as const),
            length:
              props.zoneCount *
              (port === 'quantiles' || port === 'quantileValidity' ? props.probabilityCount : 1)
          }
        ])
      ),
      createContributor: getView =>
        new GPURasterFractionalZonalDistribution({
          ...props,
          id,
          cellSizeMode: props.cellSizeMode,
          input: resolveRasterOperationBand(props.input, (port, format) =>
            getView(port === 'validity' ? 'inputValidity' : port, format)
          ),
          probabilities: getView('probabilities', 'float32'),
          observationWeights:
            props.observationWeights !== undefined
              ? getView('observationWeights', 'float32')
              : undefined,
          cellAreas: props.cellAreas !== undefined ? getView('cellAreas', 'float32') : undefined,
          parameters: props.parameters !== undefined ? getView('parameters', 'float32') : undefined,
          coverage: {
            zoneIds: getView('zoneIds', 'uint32'),
            cellIds: getView('cellIds', 'uint32'),
            fractions: getView('fractions', 'float32'),
            zoneValidity: getView('zoneValidity', 'uint32'),
            status: {
              count: getView('count', 'uint32'),
              requiredCount: getView('requiredCount', 'uint32'),
              overflow: getView('overflow', 'uint32'),
              candidateOverflow:
                props.coverage.status.candidateOverflow !== undefined
                  ? getView('candidateOverflow', 'uint32')
                  : undefined
            }
          },
          output: {
            means: getView<'float32'>('means'),
            populationVariances: getView<'float32'>('populationVariances'),
            sampleVariances: getView<'float32'>('sampleVariances'),
            effectiveSampleSizes: getView<'float32'>('effectiveSampleSizes'),
            weightSums: getView<'float32'>('weightSums'),
            squaredWeightSums: getView<'float32'>('squaredWeightSums'),
            coveredArea: getView<'float32'>('coveredArea'),
            validArea: getView<'float32'>('validArea'),
            quantiles: getView<'float32'>('quantiles'),
            quantileValidity: getView<'uint32'>('quantileValidity'),
            validity: getView<'uint32'>('validity'),
            status: getView<'uint32'>('status')
          }
        })
    });
  }
}
