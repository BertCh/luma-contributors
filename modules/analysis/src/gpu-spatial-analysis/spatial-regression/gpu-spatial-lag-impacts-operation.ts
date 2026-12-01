// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUContributorOperation} from '../../analysis-core/operations/gpu-contributor-operation';
import {GPUSpatialLagImpacts, type GPUSpatialLagImpactsProps} from './gpu-spatial-lag-impacts';
import {snapshotSpatialLagImpactsProps} from './spatial-lag-impacts-snapshot';

/** Graph-value names in place of the contributor's views. Outputs have their minimum size. */
export type SpatialLagImpactsOperationProps = Pick<
  GPUSpatialLagImpactsProps,
  | 'id'
  | 'coefficientStride'
  | 'rhoIndex'
  | 'firstPredictorIndex'
  | 'predictorCount'
  | 'rowCount'
  | 'maximumPower'
  | 'rhoBound'
> & {
  coefficients: string;
  traces: {powerTraces: string; powerSums: string; infinityNorm: string};
  status?: string;
  output: {impacts: string};
};

/** GPU impacts as a graph operation. */
export class GPUSpatialLagImpactsOperation extends GPUContributorOperation {
  constructor(props: SpatialLagImpactsOperationProps) {
    props = snapshotSpatialLagImpactsProps(props);
    const id = props.id ?? 'spatial-lag-impacts';
    super({
      id,
      inputs: {
        coefficients: props.coefficients,
        powerTraces: props.traces.powerTraces,
        powerSums: props.traces.powerSums,
        infinityNorm: props.traces.infinityNorm,
        ...(props.status !== undefined ? {status: props.status} : {})
      },
      outputs: {
        impacts: {value: props.output.impacts, format: 'float32', length: props.predictorCount * 3}
      },
      createContributor: getView =>
        new GPUSpatialLagImpacts({
          ...props,
          id,
          coefficients: getView('coefficients', 'float32'),
          traces: {
            powerTraces: getView('powerTraces', 'float32'),
            powerSums: getView('powerSums', 'float32'),
            infinityNorm: getView('infinityNorm', 'float32')
          },
          status: props.status !== undefined ? getView('status', 'uint32') : undefined,
          output: {impacts: getView<'float32'>('impacts')}
        })
    });
  }
}
