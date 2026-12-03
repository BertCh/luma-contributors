// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateSamplingSeed} from './sampling-seed';
import {GPUContributorOperation} from '../../analysis-core/operations/gpu-contributor-operation';
import {
  captureConstructionFields,
  snapshotConstructionSpatialContext
} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateRequirement,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  GPUSpatialBalancedSample,
  type GPUSpatialBalancedSampleProps
} from './gpu-spatial-balanced-sample';
import {validateSurveyReplacementCounts} from './survey-sample/survey-replacement-design';

/** Graph-value props shared by the GPU operation and its CPU twin. */
export type SpatialBalancedSampleOperationProps = Pick<
  GPUSpatialBalancedSampleProps,
  'id' | 'spatialContext' | 'allocations' | 'bounds' | 'seed' | 'replicate'
> & {
  rowCount: number;
  positions: string;
  frameIds: string;
  strata?: string;
  inclusionTickets?: string;
  /** uint32 [seed, replicate], exactly as in the contributor. */
  parameters?: string;
  replacement?: {oversampleCounts: readonly number[]; mask?: string};
  output: {
    frameIds: string;
    sourceRows?: string;
    inclusionProbabilities: string;
    designWeights: string;
    poolInclusionProbabilities?: string;
    poolDesignWeights?: string;
    oversampleFrameIds?: string;
    status: string;
  };
};

/** @internal Capture schema, allocations and population settings for both backends. */
export function snapshotBalancedSampleOperation(props: SpatialBalancedSampleOperationProps) {
  const snapshot = captureConstructionFields(props, [
    'id',
    'spatialContext',
    'allocations',
    'bounds',
    'seed',
    'replicate',
    'rowCount',
    'positions',
    'frameIds',
    'strata',
    'inclusionTickets',
    'parameters',
    'replacement',
    'output'
  ]);
  const replacement = snapshot.replacement
    ? captureConstructionFields(snapshot.replacement, ['oversampleCounts', 'mask'])
    : undefined;
  if (replacement) {
    validateRequirement(
      snapshot.id ?? 'spatial-balanced-sample',
      Array.isArray(replacement.oversampleCounts),
      'replacement.oversampleCounts must be an array with one entry per allocation'
    );
  }
  return Object.freeze({
    ...snapshot,
    ...(replacement
      ? {
          replacement: Object.freeze({
            ...replacement,
            oversampleCounts: Object.freeze([...replacement.oversampleCounts])
          })
        }
      : {}),
    allocations: Object.freeze(
      snapshot.allocations.map(allocation =>
        captureConstructionFields(allocation, ['stratumId', 'sampleCount'])
      )
    ),
    bounds: Object.freeze([...snapshot.bounds]) as typeof snapshot.bounds,
    output: captureConstructionFields(snapshot.output, [
      'frameIds',
      'sourceRows',
      'inclusionProbabilities',
      'designWeights',
      'poolInclusionProbabilities',
      'poolDesignWeights',
      'oversampleFrameIds',
      'status'
    ]),
    ...(snapshot.spatialContext
      ? {spatialContext: snapshotConstructionSpatialContext(snapshot.spatialContext)}
      : {})
  });
}

/** Vector operation form. */
export class GPUSpatialBalancedSampleOperation extends GPUContributorOperation {
  constructor(props: SpatialBalancedSampleOperationProps) {
    props = snapshotBalancedSampleOperation(props);
    const id = props.id ?? 'spatial-balanced-sample';
    validateSamplingSeed(id, props.seed, props.parameters !== undefined);
    const rowCount = props.rowCount;
    const length = props.allocations.reduce(
      (total, allocation) => total + allocation.sampleCount,
      0
    );
    const replacement = props.replacement;
    const oversampleCount = replacement
      ? validateSurveyReplacementCounts(
          id,
          replacement.oversampleCounts,
          props.allocations,
          rowCount
        )
      : 0;
    validateRequirement(
      id,
      (props.output.oversampleFrameIds !== undefined) === oversampleCount > 0,
      'output.oversampleFrameIds must be supplied exactly when the total oversample count is positive'
    );
    super({
      id: props.id ?? 'spatial-balanced-sample',
      inputs: {
        positions: props.positions,
        frameIds: props.frameIds,
        ...(props.strata !== undefined ? {strata: props.strata} : {}),
        ...(props.inclusionTickets !== undefined ? {inclusionTickets: props.inclusionTickets} : {}),
        ...(props.parameters !== undefined ? {parameters: props.parameters} : {}),
        ...(replacement?.mask !== undefined ? {mask: replacement.mask} : {})
      },
      outputs: {
        frameIdsOutput: {value: props.output.frameIds, format: 'uint32', length},
        ...(props.output.sourceRows !== undefined
          ? {
              sourceRows: {value: props.output.sourceRows, format: 'uint32' as const, length}
            }
          : {}),
        ...(props.output.oversampleFrameIds !== undefined
          ? {
              oversampleFrameIds: {
                value: props.output.oversampleFrameIds,
                format: 'uint32' as const,
                length: oversampleCount
              }
            }
          : {}),
        ...(props.output.poolInclusionProbabilities !== undefined
          ? {
              poolInclusionProbabilities: {
                value: props.output.poolInclusionProbabilities,
                format: 'float32' as const,
                length
              }
            }
          : {}),
        ...(props.output.poolDesignWeights !== undefined
          ? {
              poolDesignWeights: {
                value: props.output.poolDesignWeights,
                format: 'float32' as const,
                length
              }
            }
          : {}),
        inclusionProbabilities: {
          value: props.output.inclusionProbabilities,
          format: 'float32',
          length
        },
        designWeights: {value: props.output.designWeights, format: 'float32', length},
        status: {value: props.output.status, format: 'uint32', length: props.allocations.length * 2}
      },
      createContributor: getView => {
        const positions = getView('positions', 'float32x2');
        validateViewLength(id, 'positions (rowCount)', positions, rowCount);
        return new GPUSpatialBalancedSample({
          id: props.id,
          spatialContext: props.spatialContext,
          positions,
          frameIds: getView('frameIds', 'uint32'),
          strata: props.strata !== undefined ? getView('strata', 'uint32') : undefined,
          inclusionTickets:
            props.inclusionTickets !== undefined
              ? getView('inclusionTickets', 'uint32')
              : undefined,
          parameters: props.parameters !== undefined ? getView('parameters', 'uint32') : undefined,
          allocations: props.allocations,
          bounds: props.bounds,
          seed: props.seed,
          replicate: props.replicate,
          replacement: replacement
            ? {
                oversampleCounts: replacement.oversampleCounts,
                mask: replacement.mask !== undefined ? getView('mask', 'uint32') : undefined
              }
            : undefined,
          output: {
            frameIds: getView<'uint32'>('frameIdsOutput'),
            sourceRows:
              props.output.sourceRows !== undefined ? getView('sourceRows', 'uint32') : undefined,
            oversampleFrameIds:
              props.output.oversampleFrameIds !== undefined
                ? getView('oversampleFrameIds', 'uint32')
                : undefined,
            poolInclusionProbabilities:
              props.output.poolInclusionProbabilities !== undefined
                ? getView('poolInclusionProbabilities', 'float32')
                : undefined,
            poolDesignWeights:
              props.output.poolDesignWeights !== undefined
                ? getView('poolDesignWeights', 'float32')
                : undefined,
            inclusionProbabilities: getView<'float32'>('inclusionProbabilities'),
            designWeights: getView<'float32'>('designWeights'),
            status: getView<'uint32'>('status')
          }
        });
      }
    });
  }
}
