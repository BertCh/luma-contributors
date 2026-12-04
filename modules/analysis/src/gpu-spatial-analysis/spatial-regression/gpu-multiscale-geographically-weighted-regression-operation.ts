// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';
import {GPUContributorOperation} from '../../analysis-core/operations/gpu-contributor-operation';
import {validateMGWRBandwidthConfidenceIntervalSelection} from './mgwr-bandwidth-confidence-intervals/mgwr-bandwidth-confidence-interval-parameters';
import {captureMGWRCoefficientConfidenceInterval} from './mgwr-coefficient-confidence-intervals/mgwr-coefficient-confidence-interval-parameters';
import {
  GPUMultiscaleGeographicallyWeightedRegression,
  type GPUMultiscaleGeographicallyWeightedRegressionProps
} from './gpu-multiscale-geographically-weighted-regression';

/**
 * Graph names replace views, with explicit rowCount. Both known-variance conditional errors
 * and full bandwidth-history-conditioned coupled-smoother inference are supported.
 */
export type MultiscaleGeographicallyWeightedRegressionOperationProps = Pick<
  GPUMultiscaleGeographicallyWeightedRegressionProps,
  | 'id'
  | 'predictorCount'
  | 'kernel'
  | 'maximumIterations'
  | 'spatialContext'
  | 'indexGridSize'
  | 'gaussianCutoff'
  | 'bandwidthCandidateCount'
  | 'bandwidthSelection'
> & {
  rowCount: number;
  positions: string;
  predictors: string;
  response: string;
  parameters: string;
  mask?: string;
  bandwidthCandidates?: string;
  bandwidthConfidenceInterval?: {
    parameters?: string;
    output: {bounds: string; validity: string};
  };
  coefficientConfidenceInterval?: {
    responses: readonly string[];
    parameters?: string;
    output: {
      bounds: string;
      validity: string;
      validCount: string;
      status: {iterationLimitReached: string};
    };
  };
  noiseVariance?: string;
  inference?: {
    varianceConvention?: 'residual-df' | 'smoother-df';
    output: {standardErrors: string; effectiveParameters: string; summary: string; status: string};
  };
  output: {
    coefficients: string;
    fitted: string;
    status: {codes: string; iterationCount: string; componentSearchIterationLimitReached?: string};
    selectedBandwidths?: string;
    /** Observation-major partial responses from the last completed sweep, intercept first. */
    partialResponses?: string;
    conditionalStandardErrors?: string;
  };
};

/** @internal Snapshot named fit outputs, including inherited or non-enumerable graph names. */
export function captureMGWRFitOperationOutput(
  output: MultiscaleGeographicallyWeightedRegressionOperationProps['output']
) {
  const captured = captureConstructionFields(output, [
    'coefficients',
    'fitted',
    'status',
    'selectedBandwidths',
    'partialResponses',
    'conditionalStandardErrors'
  ]);
  return Object.freeze({
    ...captured,
    status: captureConstructionFields(captured.status, [
      'codes',
      'iterationCount',
      'componentSearchIterationLimitReached'
    ])
  });
}

/** @internal Snapshot the named graph ports of the optional bandwidth interval. */
export function captureMGWRBandwidthConfidenceIntervalOperation(
  id: string,
  interval: MultiscaleGeographicallyWeightedRegressionOperationProps['bandwidthConfidenceInterval']
) {
  if (!interval) return undefined;
  const captured = captureConstructionFields(interval, ['parameters', 'output']);
  validateRequirement(
    id,
    Boolean(captured.output),
    'bandwidthConfidenceInterval.output requires bounds and validity graph values'
  );
  return Object.freeze({
    ...captured,
    output: captureConstructionFields(captured.output, ['bounds', 'validity'])
  });
}

/** @internal Logical binding name shared by the GPU and CPU operations. */
export function getMGWRCoefficientResamplePort(index: number) {
  return `coefficientResampleResponse${index}`;
}

/**
 * MGWR graph operation. All props are compile-time; packed
 * tolerance/bandwidth parameters, candidates, confidence levels, resamples, noise variance and data change
 * per frame.
 */
export class GPUMultiscaleGeographicallyWeightedRegressionOperation extends GPUContributorOperation {
  constructor(props: MultiscaleGeographicallyWeightedRegressionOperationProps) {
    const id = props.id ?? 'multiscale-geographically-weighted-regression';
    const {bandwidthConfidenceInterval, coefficientConfidenceInterval, ...fitProps} = props;
    props = {
      ...fitProps,
      maximumIterations: props.maximumIterations ?? 32,
      bandwidthSelection: props.bandwidthSelection ? {...props.bandwidthSelection} : undefined,
      bandwidthConfidenceInterval: captureMGWRBandwidthConfidenceIntervalOperation(
        id,
        bandwidthConfidenceInterval
      ),
      coefficientConfidenceInterval: captureMGWRCoefficientConfidenceInterval(
        id,
        coefficientConfidenceInterval,
        Boolean(fitProps.bandwidthCandidates),
        'resource-names'
      ),
      output: captureMGWRFitOperationOutput(props.output),
      inference: props.inference
        ? {...props.inference, output: {...props.inference.output}}
        : undefined
    };
    const columnCount = props.predictorCount + 1;
    const coefficientCount = props.rowCount * columnCount;
    const interval = props.bandwidthConfidenceInterval;
    const refits = props.coefficientConfidenceInterval;
    if (interval)
      validateMGWRBandwidthConfidenceIntervalSelection(
        id,
        Boolean(props.bandwidthCandidates),
        props.bandwidthSelection?.criterion
      );
    super({
      id,
      inputs: {
        positions: props.positions,
        predictors: props.predictors,
        response: props.response,
        parameters: props.parameters,
        ...(props.mask ? {mask: props.mask} : {}),
        ...(props.bandwidthCandidates ? {bandwidthCandidates: props.bandwidthCandidates} : {}),
        ...(interval?.parameters !== undefined
          ? {bandwidthConfidenceParameters: interval.parameters}
          : {}),
        ...(refits
          ? Object.fromEntries(
              refits.responses.map((value, index) => [getMGWRCoefficientResamplePort(index), value])
            )
          : {}),
        ...(refits?.parameters !== undefined
          ? {coefficientConfidenceParameters: refits.parameters}
          : {}),
        ...(props.noiseVariance ? {noiseVariance: props.noiseVariance} : {})
      },
      outputs: {
        coefficients: {
          value: props.output.coefficients,
          format: 'float32',
          length: coefficientCount
        },
        fitted: {value: props.output.fitted, format: 'float32', length: props.rowCount},
        ...(props.output.partialResponses !== undefined
          ? {
              partialResponses: {
                value: props.output.partialResponses,
                format: 'float32' as const,
                length: coefficientCount
              }
            }
          : {}),
        codes: {value: props.output.status.codes, format: 'uint32', length: props.rowCount},
        iterationCount: {value: props.output.status.iterationCount, format: 'uint32', length: 1},
        ...(props.output.status.componentSearchIterationLimitReached
          ? {
              componentSearchIterationLimitReached: {
                value: props.output.status.componentSearchIterationLimitReached,
                format: 'uint32' as const,
                length: props.predictorCount + 1
              }
            }
          : {}),
        ...(props.output.selectedBandwidths
          ? {
              selectedBandwidths: {
                value: props.output.selectedBandwidths,
                format: 'float32' as const,
                length: props.predictorCount + 1
              }
            }
          : {}),
        ...(props.output.conditionalStandardErrors
          ? {
              conditionalStandardErrors: {
                value: props.output.conditionalStandardErrors,
                format: 'float32' as const,
                length: coefficientCount
              }
            }
          : {}),
        ...(interval
          ? {
              bandwidthConfidenceBounds: {
                value: interval.output.bounds,
                format: 'float32x2' as const,
                length: columnCount
              },
              bandwidthConfidenceValidity: {
                value: interval.output.validity,
                format: 'uint32' as const,
                length: columnCount
              }
            }
          : {}),
        ...(refits
          ? {
              coefficientConfidenceBounds: {
                value: refits.output.bounds,
                format: 'float32x2' as const,
                length: coefficientCount
              },
              coefficientConfidenceValidity: {
                value: refits.output.validity,
                format: 'uint32' as const,
                length: coefficientCount
              },
              coefficientConfidenceValidCount: {
                value: refits.output.validCount,
                format: 'uint32' as const,
                length: coefficientCount
              },
              coefficientConfidenceIterationLimitReached: {
                value: refits.output.status.iterationLimitReached,
                format: 'uint32' as const,
                length: 1
              }
            }
          : {}),
        ...(props.inference
          ? {
              inferenceStandardErrors: {
                value: props.inference.output.standardErrors,
                format: 'float32' as const,
                length: coefficientCount
              },
              inferenceEffectiveParameters: {
                value: props.inference.output.effectiveParameters,
                format: 'float32' as const,
                length: props.predictorCount + 1
              },
              inferenceSummary: {
                value: props.inference.output.summary,
                format: 'float32' as const,
                length: 4
              },
              inferenceStatus: {
                value: props.inference.output.status,
                format: 'uint32' as const,
                length: 1
              }
            }
          : {})
      },
      createContributor: getView =>
        new GPUMultiscaleGeographicallyWeightedRegression({
          ...props,
          id,
          positions: getView('positions', 'float32x2'),
          predictors: getView('predictors', 'float32'),
          response: getView('response', 'float32'),
          parameters: getView('parameters', 'float32'),
          mask: props.mask ? getView('mask', 'uint32') : undefined,
          bandwidthCandidates: props.bandwidthCandidates
            ? getView('bandwidthCandidates', 'float32')
            : undefined,
          bandwidthConfidenceInterval: interval
            ? {
                parameters:
                  interval.parameters !== undefined
                    ? getView('bandwidthConfidenceParameters', 'float32')
                    : undefined,
                output: {
                  bounds: getView<'float32x2'>('bandwidthConfidenceBounds'),
                  validity: getView<'uint32'>('bandwidthConfidenceValidity')
                }
              }
            : undefined,
          coefficientConfidenceInterval: refits
            ? {
                responses: refits.responses.map((_, index) =>
                  getView(getMGWRCoefficientResamplePort(index), 'float32')
                ),
                parameters:
                  refits.parameters !== undefined
                    ? getView('coefficientConfidenceParameters', 'float32')
                    : undefined,
                output: {
                  bounds: getView<'float32x2'>('coefficientConfidenceBounds'),
                  validity: getView<'uint32'>('coefficientConfidenceValidity'),
                  validCount: getView<'uint32'>('coefficientConfidenceValidCount'),
                  status: {
                    iterationLimitReached: getView<'uint32'>(
                      'coefficientConfidenceIterationLimitReached'
                    )
                  }
                }
              }
            : undefined,
          noiseVariance: props.noiseVariance ? getView('noiseVariance', 'float32') : undefined,
          inference: props.inference
            ? {
                varianceConvention: props.inference.varianceConvention,
                output: {
                  standardErrors: getView<'float32'>('inferenceStandardErrors'),
                  effectiveParameters: getView<'float32'>('inferenceEffectiveParameters'),
                  summary: getView<'float32'>('inferenceSummary'),
                  status: getView<'uint32'>('inferenceStatus')
                }
              }
            : undefined,
          output: {
            coefficients: getView<'float32'>('coefficients'),
            fitted: getView<'float32'>('fitted'),
            partialResponses:
              props.output.partialResponses !== undefined
                ? getView<'float32'>('partialResponses')
                : undefined,
            status: {
              codes: getView<'uint32'>('codes'),
              iterationCount: getView<'uint32'>('iterationCount'),
              componentSearchIterationLimitReached: props.output.status
                .componentSearchIterationLimitReached
                ? getView<'uint32'>('componentSearchIterationLimitReached')
                : undefined
            },
            selectedBandwidths: props.output.selectedBandwidths
              ? getView<'float32'>('selectedBandwidths')
              : undefined,
            conditionalStandardErrors: props.output.conditionalStandardErrors
              ? getView<'float32'>('conditionalStandardErrors')
              : undefined
          }
        })
    });
  }
}
