// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUContributorOperation,
  type GPUContributorOperationOutput
} from '../../analysis-core/operations/gpu-contributor-operation';
import {
  validateCapacity,
  validateRequirement,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  validateBalancedBlockDesign,
  validateHierarchicalBlockDesign,
  validateHierarchicalMaximumFoldFraction,
  validateKNNDMBlockCandidateMethod
} from '../spatial-cross-validation/spatial-block-design-parameters';
import {
  RANGE_SEARCH_STATUS_FIELDS,
  type GPUSpatialBlockRangeSearchStatus,
  validateGPUSpatialBlockRangeCapacity,
  validateSpatialBlockRangeSearch
} from '../spatial-cross-validation/spatial-block-range-parameters';
import {
  BLOCK_POLYGON_OFFSET_FIELDS,
  BLOCK_POLYGON_STATUS_FIELDS,
  BLOCK_POLYGON_VERTEX_COUNT,
  type SpatialBlockPolygonOperationOutput,
  validateSpatialBlockPolygonCapacity
} from '../spatial-cross-validation/spatial-block-polygon-parameters';
import {
  GPUSpatialCrossValidation,
  type GPUSpatialCrossValidationProps
} from './gpu-spatial-cross-validation';
import {
  getSpatialDesignDiagnosticLength,
  MAXIMUM_PREDICTION_ROW_COUNT,
  snapshotSpatialCrossValidationProps,
  validateSpatialValidationDesignMode,
  type GPUSpatialValidationDesign
} from './spatial-validation-design';

type OperationDesign<Design = GPUSpatialValidationDesign> =
  Design extends GPUSpatialValidationDesign
    ? Omit<
        Design,
        | 'features'
        | 'predictionPositions'
        | 'candidates'
        | 'diagnostics'
        | 'response'
        | 'status'
        | 'parameters'
        | 'polygons'
      > & {
        diagnostics?: string;
      } & (Design extends {mode: 'environmental'} ? {features: string} : {}) &
        (Design extends {mode: 'balanced-blocks'} ? {response: string} : {}) &
        (Design extends {mode: 'nndm' | 'knndm'}
          ? {predictionPositions: string; predictionRowCount: number}
          : {}) &
        (Design extends {mode: 'knndm'}
          ? {
              candidates?: string;
              parameters?: string;
              status?: Partial<Record<keyof GPUSpatialBlockRangeSearchStatus, string>>;
              polygons?: SpatialBlockPolygonOperationOutput;
            }
          : {})
    : never;

/** Graph-value names replace views, with explicit row counts for shape inference. */
export type SpatialCrossValidationOperationProps = Pick<
  GPUSpatialCrossValidationProps,
  'id' | 'spatialContext' | 'foldCount' | 'seed' | 'bufferDistance'
> & {
  rowCount: number;
  positions: string;
  blocks: string;
  mask?: string;
  design?: OperationDesign;
  output: {folds: string; training: string; testing: string; counts: string; status: string};
};

/** @internal Describe the same named ports for GPU lowering and CPU execution. */
export function getSpatialCrossValidationOperationPorts(
  props: SpatialCrossValidationOperationProps
): {inputs: Record<string, string>; outputs: Record<string, GPUContributorOperationOutput>} {
  const {design, rowCount, foldCount, output} = props;
  const polygons = design?.mode === 'knndm' ? design.polygons : undefined;
  if (polygons) {
    const id = props.id ?? 'spatial-cross-validation';
    validateSpatialBlockPolygonCapacity(id, polygons.capacity, rowCount);
    validateRequirement(
      id,
      polygons.geometry?.kind === 'polygons',
      'design.polygons.geometry.kind must be polygons'
    );
    validateRequirement(
      id,
      polygons.status !== undefined && polygons.status !== null,
      'design.polygons.status must supply five graph value names'
    );
  }
  return {
    inputs: {
      positions: props.positions,
      blocks: props.blocks,
      ...(props.mask !== undefined ? {mask: props.mask} : {}),
      ...(design?.mode === 'environmental' ? {features: design.features} : {}),
      ...(design?.mode === 'balanced-blocks' ? {response: design.response} : {}),
      ...(design?.mode === 'nndm' || design?.mode === 'knndm'
        ? {predictionPositions: design.predictionPositions}
        : {}),
      ...(design?.mode === 'knndm' && design.candidates !== undefined
        ? {candidates: design.candidates}
        : {}),
      ...(design?.mode === 'knndm' && design.parameters !== undefined
        ? {parameters: design.parameters}
        : {})
    },
    outputs: {
      folds: {value: output.folds, format: 'uint32' as const, length: rowCount},
      training: {value: output.training, format: 'uint32' as const, length: rowCount * foldCount},
      testing: {value: output.testing, format: 'uint32' as const, length: rowCount * foldCount},
      counts: {value: output.counts, format: 'uint32' as const, length: foldCount * 3},
      status: {value: output.status, format: 'uint32' as const, length: foldCount},
      ...(polygons
        ? {
            polygonPositions: {
              value: polygons.geometry.positions,
              format: 'float32x2' as const,
              length: BLOCK_POLYGON_VERTEX_COUNT * polygons.capacity
            },
            polygonSourceFeatureRows: {
              value: polygons.sourceFeatureRows,
              format: 'uint32' as const,
              length: polygons.capacity
            },
            polygonFoldIds: {
              value: polygons.foldIds,
              format: 'uint32' as const,
              length: polygons.capacity
            },
            ...Object.fromEntries(
              BLOCK_POLYGON_OFFSET_FIELDS.map(
                field =>
                  [
                    `polygonGeometry.${field}`,
                    {
                      value: polygons.geometry[field],
                      format: 'uint32',
                      length: polygons.capacity + 1
                    }
                  ] as const
              )
            ),
            ...Object.fromEntries(
              BLOCK_POLYGON_STATUS_FIELDS.map(
                field =>
                  [
                    `polygonStatus.${field}`,
                    {value: polygons.status[field], format: 'uint32', length: 1}
                  ] as const
              )
            )
          }
        : {}),
      ...(design?.diagnostics !== undefined
        ? {
            diagnostics: {
              value: design.diagnostics,
              format: 'float32' as const,
              length: getSpatialDesignDiagnosticLength(design, rowCount)
            }
          }
        : {}),
      ...(design?.mode === 'knndm' && design.candidateMethod === 'continuous-range'
        ? Object.fromEntries(
            RANGE_SEARCH_STATUS_FIELDS.flatMap(field => {
              const value = design.status?.[field];
              return value === undefined
                ? []
                : [[field, {value, format: 'uint32' as const, length: 1}] as const];
            })
          )
        : {})
    }
  };
}

/** Vector operation form. */
export class GPUSpatialCrossValidationOperation extends GPUContributorOperation {
  constructor(props: SpatialCrossValidationOperationProps) {
    props = snapshotSpatialCrossValidationProps(props);
    const id = props.id ?? 'spatial-cross-validation';
    const {design, rowCount, foldCount} = props;
    if (design) validateSpatialValidationDesignMode(id, design.mode);
    if (design?.mode === 'balanced-blocks') {
      validateBalancedBlockDesign(id, design, rowCount, foldCount);
    }
    if (design?.mode === 'nndm' || design?.mode === 'knndm') {
      validateCapacity(
        id,
        'design.predictionRowCount',
        design.predictionRowCount,
        1,
        MAXIMUM_PREDICTION_ROW_COUNT
      );
    }
    if (design?.mode === 'knndm') {
      if (design.candidateMethod === 'continuous-range') {
        validateGPUSpatialBlockRangeCapacity(
          id,
          rowCount,
          foldCount,
          design.rangeSearch?.maximumIterations
        );
        validateSpatialBlockRangeSearch(
          id,
          design.rangeSearch,
          rowCount,
          foldCount,
          design.maximumFoldFraction,
          design.candidates !== undefined,
          design.candidateCount
        );
      } else {
        validateKNNDMBlockCandidateMethod(
          id,
          design.candidateMethod,
          design.candidates !== undefined
        );
      }
      if (design.candidateMethod === 'hierarchical') {
        validateHierarchicalBlockDesign(id, rowCount, foldCount, design.candidateCount);
        validateHierarchicalMaximumFoldFraction(id, foldCount, design.maximumFoldFraction);
      }
    }
    super({
      id,
      ...getSpatialCrossValidationOperationPorts(props),
      createContributor: getView => {
        const diagnostics =
          design?.diagnostics !== undefined ? getView<'float32'>('diagnostics') : undefined;
        let resolvedDesign: GPUSpatialValidationDesign | undefined;
        switch (design?.mode) {
          case 'groups':
            resolvedDesign = {...design, diagnostics};
            break;
          case 'balanced-blocks':
            resolvedDesign =
              design.responseKind === 'classes'
                ? {...design, diagnostics, response: getView('response', 'uint32')}
                : {...design, diagnostics, response: getView('response', 'float32')};
            break;
          case 'environmental':
            resolvedDesign = {...design, diagnostics, features: getView('features', 'float32')};
            break;
          case 'nndm':
          case 'knndm': {
            const predictionPositions = getView('predictionPositions', 'float32x2');
            validateViewLength(
              id,
              'design.predictionPositions',
              predictionPositions,
              design.predictionRowCount
            );
            resolvedDesign =
              design.mode === 'nndm'
                ? {...design, diagnostics, predictionPositions}
                : {
                    ...design,
                    diagnostics,
                    predictionPositions,
                    parameters:
                      design.parameters === undefined ? undefined : getView('parameters', 'uint32'),
                    status: design.status
                      ? Object.fromEntries(
                          RANGE_SEARCH_STATUS_FIELDS.map(
                            field =>
                              [
                                field,
                                design.status?.[field] === undefined
                                  ? undefined
                                  : getView<'uint32'>(field)
                              ] as const
                          )
                        )
                      : undefined,
                    polygons: design.polygons
                      ? {
                          capacity: design.polygons.capacity,
                          geometry: {
                            kind: 'polygons',
                            positions: getView<'float32x2'>('polygonPositions'),
                            featureOffsets: getView<'uint32'>('polygonGeometry.featureOffsets'),
                            polygonOffsets: getView<'uint32'>('polygonGeometry.polygonOffsets'),
                            ringOffsets: getView<'uint32'>('polygonGeometry.ringOffsets')
                          },
                          sourceFeatureRows: getView<'uint32'>('polygonSourceFeatureRows'),
                          foldIds: getView<'uint32'>('polygonFoldIds'),
                          status: {
                            count: getView<'uint32'>('polygonStatus.count'),
                            requiredCount: getView<'uint32'>('polygonStatus.requiredCount'),
                            overflow: getView<'uint32'>('polygonStatus.overflow'),
                            complete: getView<'uint32'>('polygonStatus.complete'),
                            unresolvedCount: getView<'uint32'>('polygonStatus.unresolvedCount')
                          }
                        }
                      : undefined,
                    candidates:
                      design.candidates !== undefined ? getView('candidates', 'uint32') : undefined
                  };
            break;
          }
          default:
            break;
        }
        return new GPUSpatialCrossValidation({
          id: props.id,
          spatialContext: props.spatialContext,
          positions: getView('positions', 'float32x2'),
          blocks: getView('blocks', 'uint32'),
          mask: props.mask !== undefined ? getView('mask', 'uint32') : undefined,
          foldCount,
          seed: props.seed,
          bufferDistance: props.bufferDistance,
          design: resolvedDesign,
          output: {
            folds: getView<'uint32'>('folds'),
            training: getView<'uint32'>('training'),
            testing: getView<'uint32'>('testing'),
            counts: getView<'uint32'>('counts'),
            status: getView<'uint32'>('status')
          }
        });
      }
    });
  }
}
