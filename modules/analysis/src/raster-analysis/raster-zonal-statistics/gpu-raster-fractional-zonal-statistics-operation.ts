// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUContributorOperation} from '../../analysis-core/operations/gpu-contributor-operation';
import {
  GPURasterFractionalZonalStatistics,
  type GPURasterFractionalZonalStatisticsProps
} from '../gpu-raster-fractional-coverage';
import {
  resolveRasterOperationBand,
  type RasterOperationBand
} from '../raster-grid/raster-operation-band';

/** Logical graph values in place of the contributor's buffer views. */
export type RasterFractionalZonalStatisticsOperationProps = Pick<
  GPURasterFractionalZonalStatisticsProps,
  'id' | 'grid' | 'zoneCount' | 'quantity' | 'cellSizeMode'
> & {
  input: RasterOperationBand;
  parameters?: string;
  cellAreas?: string;
  coverage: {
    zoneIds: string;
    cellIds: string;
    fractions: string;
    zoneValidity: string;
    status: {count: string; requiredCount: string; overflow: string; candidateOverflow?: string};
  };
  output: {totals: string; means: string; coveredArea: string; validArea: string; validity: string};
};

/** Buffer operation form. */
export class GPURasterFractionalZonalStatisticsOperation extends GPUContributorOperation {
  constructor(props: RasterFractionalZonalStatisticsOperationProps) {
    super({
      id: props.id ?? 'fractional-zonal-statistics',
      inputs: {
        values: props.input.storage.values,
        ...(props.input.validity !== undefined ? {inputValidity: props.input.validity} : {}),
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
        ...(props.parameters !== undefined ? {parameters: props.parameters} : {}),
        ...(props.cellAreas !== undefined ? {cellAreas: props.cellAreas} : {})
      },
      outputs: {
        totals: {value: props.output.totals, format: 'float32', length: props.zoneCount},
        means: {value: props.output.means, format: 'float32', length: props.zoneCount},
        coveredArea: {value: props.output.coveredArea, format: 'float32', length: props.zoneCount},
        validArea: {value: props.output.validArea, format: 'float32', length: props.zoneCount},
        validity: {value: props.output.validity, format: 'uint32', length: props.zoneCount}
      },
      createContributor: getView =>
        new GPURasterFractionalZonalStatistics({
          ...props,
          input: resolveRasterOperationBand(props.input, (port, format) =>
            getView(port === 'validity' ? 'inputValidity' : port, format)
          ),
          parameters: props.parameters !== undefined ? getView('parameters', 'float32') : undefined,
          cellAreas: props.cellAreas !== undefined ? getView('cellAreas', 'float32') : undefined,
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
            totals: getView<'float32'>('totals'),
            means: getView<'float32'>('means'),
            coveredArea: getView<'float32'>('coveredArea'),
            validArea: getView<'float32'>('validArea'),
            validity: getView<'uint32'>('validity')
          }
        })
    });
  }
}
