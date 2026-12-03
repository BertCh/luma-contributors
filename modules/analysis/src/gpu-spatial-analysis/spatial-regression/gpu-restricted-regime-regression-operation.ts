// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  snapshotRestrictedRegimeKernelStatus,
  snapshotRestrictedRegimeKernelInformation
} from './restricted-regime-kernel-snapshot';
import {GPUContributorOperation} from '../../analysis-core/operations/gpu-contributor-operation';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';
import type {GPUSpatialWeights} from '../spatial-weights/spatial-weights';
import type {
  RestrictedRegimeKernelStatus,
  RestrictedRegimeRobustOptions,
  RestrictedRegimeRobustOutput
} from './restricted-regime-robust';
import {
  GPURestrictedRegimeRegression,
  type GPURestrictedRegimeRegressionProps
} from './gpu-restricted-regime-regression';

/** Graph-value names of a kernel CSR, including any producer status ports. */
export type RestrictedRegimeKernelNames = {
  offsets: string;
  neighbors: string;
  weights: string;
  status?: RestrictedRegimeKernelStatus<string>;
  information?: GPUSpatialWeights['information'];
};

/** Graph names replace views; rowCount supplies the response length. */
export type RestrictedRegimeRegressionOperationProps = Pick<
  GPURestrictedRegimeRegressionProps,
  'id' | 'predictorCount' | 'regimeCount' | 'common'
> & {
  rowCount: number;
  predictors: string;
  response: string;
  regimes: string;
  mask?: string;
  robust?: RestrictedRegimeRobustOptions<RestrictedRegimeKernelNames>;
  output: {
    robust?: RestrictedRegimeRobustOutput<string, string>;
    coefficients: string;
    covariance: string;
    fitted: string;
    chow: string;
    stability?: string;
    status: string;
  };
};

/** @internal Capture the named CPU and GPU operation options and port names at construction. */
export function snapshotRestrictedRegimeRegressionOperationProps(
  input: RestrictedRegimeRegressionOperationProps
) {
  const captured = captureConstructionFields(input, [
    'id',
    'predictorCount',
    'regimeCount',
    'common',
    'rowCount',
    'predictors',
    'response',
    'regimes',
    'mask',
    'robust',
    'output'
  ]);
  const id = captured.id ?? 'restricted-regime-regression';
  const {robust: robustOutput, ...output} = captureConstructionFields(captured.output, [
    'coefficients',
    'covariance',
    'fitted',
    'chow',
    'stability',
    'status',
    'robust'
  ]);

  let robust: RestrictedRegimeRegressionOperationProps['robust'];
  if (captured.robust) {
    const type = captured.robust.type;
    if (type === 'hac') {
      const {offsets, neighbors, weights, status, information} = captured.robust.kernelWeights;
      robust = {
        type,
        kernelWeights: {
          offsets,
          neighbors,
          weights,
          status: status && snapshotRestrictedRegimeKernelStatus(id, status, 'resource-names'),
          information: snapshotRestrictedRegimeKernelInformation(information)
        }
      };
    } else {
      robust = {type, smallSample: captured.robust.smallSample};
    }
  }
  return {
    ...captured,
    id,
    common: [...captured.common],
    output: {
      ...output,
      robust:
        robustOutput &&
        captureConstructionFields(robustOutput, ['covariance', 'chow', 'stability', 'status'])
    },
    robust
  };
}

/** GPU restricted regimes as a graph operation, with the contributor's exact output sizes. */
export class GPURestrictedRegimeRegressionOperation extends GPUContributorOperation {
  constructor(input: RestrictedRegimeRegressionOperationProps) {
    const props = snapshotRestrictedRegimeRegressionOperationProps(input);
    const {id} = props;
    validateRequirement(
      id,
      Boolean(props.robust) === Boolean(props.output.robust),
      'robust and output.robust must be supplied together'
    );
    if (props.robust) {
      validateRequirement(
        id,
        props.robust.type === 'white' || props.robust.type === 'hac',
        "robust.type must be 'white' or 'hac'"
      );
      if (props.robust.type === 'white')
        validateRequirement(
          id,
          props.robust.smallSample === undefined || typeof props.robust.smallSample === 'boolean',
          'robust.smallSample must be boolean'
        );
    }
    const kernel = props.robust?.type === 'hac' ? props.robust.kernelWeights : undefined;
    const robustOutput = props.output.robust;
    const coefficientCount = props.common.reduce(
      (count, shared) => count + (shared ? 1 : props.regimeCount),
      0
    );
    super({
      id,
      inputs: {
        predictors: props.predictors,
        response: props.response,
        regimes: props.regimes,
        ...(props.mask ? {mask: props.mask} : {}),
        ...(kernel
          ? {
              kernelOffsets: kernel.offsets,
              kernelNeighbors: kernel.neighbors,
              kernelWeights: kernel.weights,
              ...Object.fromEntries(
                Object.entries(kernel.status ?? {}).map(([name, value]) => [
                  `kernel_${name}`,
                  value
                ])
              )
            }
          : {})
      },
      outputs: {
        coefficients: {
          value: props.output.coefficients,
          format: 'float32',
          length: coefficientCount
        },
        covariance: {
          value: props.output.covariance,
          format: 'float32',
          length: coefficientCount ** 2
        },
        fitted: {value: props.output.fitted, format: 'float32', length: props.rowCount},
        chow: {value: props.output.chow, format: 'float32', length: 3},
        status: {value: props.output.status, format: 'uint32', length: 1},
        ...(robustOutput
          ? {
              robustCovariance: {
                value: robustOutput.covariance,
                format: 'float32' as const,
                length: coefficientCount ** 2
              },
              robustChow: {value: robustOutput.chow, format: 'float32' as const, length: 3},
              robustStability: {
                value: robustOutput.stability,
                format: 'float32' as const,
                length: (props.predictorCount + 2) * 3
              },
              robustStatus: {value: robustOutput.status, format: 'uint32' as const, length: 1}
            }
          : {}),
        ...(props.output.stability
          ? {
              stability: {
                value: props.output.stability,
                format: 'float32' as const,
                length: (props.predictorCount + 2) * 3
              }
            }
          : {})
      },
      createContributor: getView =>
        new GPURestrictedRegimeRegression({
          ...props,
          id,
          predictors: getView('predictors', 'float32'),
          response: getView('response', 'float32'),
          regimes: getView('regimes', 'uint32'),
          mask: props.mask ? getView('mask', 'uint32') : undefined,
          robust:
            props.robust?.type === 'hac'
              ? {
                  type: 'hac',
                  kernelWeights: {
                    offsets: getView('kernelOffsets', 'uint32'),
                    neighbors: getView('kernelNeighbors', 'uint32'),
                    weights: getView('kernelWeights', 'float32'),
                    information: kernel?.information,
                    status: Object.fromEntries(
                      Object.keys(kernel?.status ?? {}).map(name => [
                        name,
                        getView(`kernel_${name}`, 'uint32')
                      ])
                    )
                  }
                }
              : props.robust,
          output: {
            robust: robustOutput
              ? {
                  covariance: getView<'float32'>('robustCovariance'),
                  chow: getView<'float32'>('robustChow'),
                  stability: getView<'float32'>('robustStability'),
                  status: getView<'uint32'>('robustStatus')
                }
              : undefined,
            coefficients: getView<'float32'>('coefficients'),
            covariance: getView<'float32'>('covariance'),
            fitted: getView<'float32'>('fitted'),
            chow: getView<'float32'>('chow'),
            status: getView<'uint32'>('status'),
            stability: props.output.stability ? getView<'float32'>('stability') : undefined
          }
        })
    });
  }
}
