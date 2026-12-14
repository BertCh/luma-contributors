// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  createWGSLKernelNode,
  getWGSLFloatLiteral,
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  validateCapacity,
  validateSinglePackedView,
  validateGraphViewsBelongToGraph,
  validateRequirement,
  validateGraphOutputsDisjointFromInputs,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {validateRegressionOutputDispatches} from '../spatial-regression/regression-output-dispatches';
import {
  GET_NAN_WGSL,
  IS_FINITE_BITS_WGSL,
  IS_NAN_BITS_WGSL
} from '../../analysis-core/kernels/wgsl-common';
import type {GPUSpatialCrossValidationProps} from './gpu-spatial-cross-validation';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {snapshotWeightsSpatialContext} from '../spatial-weights/weights-construction-snapshot';
import {ROUNDED_DIFFERENCE_WGSL} from '../../analysis-core/kernels/rounded-difference-wgsl';
import {createSpatialStatisticsParameterNodes} from '../../analysis-core/kernels/spatial-statistics-parameter-nodes';
import {getValidationBufferMembershipWGSL} from './validation-buffer-membership-wgsl';
import type {SpatialCrossValidationOperationProps} from './gpu-spatial-cross-validation-operation';
import type {CPUSpatialCrossValidationOptions} from './cpu-spatial-cross-validation-operation';
import {
  createBalancedBlockDesignNode,
  createHierarchicalBlockDesignNode
} from '../spatial-cross-validation/spatial-block-design-nodes';
import {
  getHierarchicalCandidateCount,
  getHierarchicalCutSizes,
  getHierarchicalMaximumFoldSize,
  type GPUSpatialValidationBalancedBlocksDesign,
  validateBalancedBlockDesign,
  validateHierarchicalBlockDesign,
  validateHierarchicalMaximumFoldFraction,
  validateKNNDMBlockCandidateMethod
} from '../spatial-cross-validation/spatial-block-design-parameters';
import {createSpatialBlockRangeNodes} from '../spatial-cross-validation/spatial-block-range-nodes';
import {
  BLOCK_POLYGON_LINEAGE_FIELDS,
  BLOCK_POLYGON_OFFSET_FIELDS,
  BLOCK_POLYGON_STATUS_FIELDS,
  type GPUSpatialBlockPolygonOutput,
  type SpatialBlockPolygonOperationOutput,
  validateSpatialBlockPolygonOutput
} from '../spatial-cross-validation/spatial-block-polygon-parameters';
import {
  GPU_SPATIAL_BLOCK_RANGE_PARAMETER_LENGTH,
  MAXIMUM_RANGE_PREDICTION_ROW_COUNT,
  RANGE_DIAGNOSTIC_LENGTH,
  RANGE_SEARCH_STATUS_FIELDS,
  type GPUSpatialBlockRangeSearchOptions,
  type GPUSpatialBlockRangeSearchStatus,
  validateGPUSpatialBlockRangeCapacity,
  validateSpatialBlockRangeSearch
} from '../spatial-cross-validation/spatial-block-range-parameters';

const CROSS_VALIDATION_FIELDS = [
  'id',
  'rowCount',
  'spatialContext',
  'positions',
  'blocks',
  'mask',
  'design',
  'foldCount',
  'seed',
  'bufferDistance',
  'output'
] as const;

type CrossValidationPorts = GPUSpatialCrossValidationProps | SpatialCrossValidationOperationProps;
type CrossValidationInput = (CrossValidationPorts | CPUSpatialCrossValidationOptions) &
  Partial<Pick<CrossValidationPorts, 'positions' | 'blocks' | 'mask' | 'output'>> & {
    rowCount?: number;
  };
type CrossValidationSnapshot<Input> = Readonly<
  Pick<Input, Extract<keyof Input, (typeof CROSS_VALIDATION_FIELDS)[number]>>
>;
type CrossValidationDesign = NonNullable<CrossValidationInput['design']>;
type DesignKey<Design> = Design extends object ? keyof Design : never;
type DesignFields = {mode: CrossValidationDesign['mode']} & Partial<
  Record<DesignKey<CrossValidationDesign>, unknown>
>;
type DesignSnapshot<Design, Key> = Design extends object
  ? Readonly<Pick<Design, Extract<keyof Design, Key>>>
  : never;

/** @internal Capture a design without flattening the fields required by each mode. */
export function captureSpatialValidationDesign<
  Design extends DesignFields,
  const Keys extends readonly (keyof DesignFields)[]
>(
  design: Design,
  fields: Keys & (number extends Keys['length'] ? never : unknown)
): DesignSnapshot<Design, Keys[number]>;
export function captureSpatialValidationDesign<const Keys extends readonly (keyof DesignFields)[]>(
  design: DesignFields,
  fields: Keys & (number extends Keys['length'] ? never : unknown)
) {
  return captureConstructionFields<DesignFields, Keys>(design, fields);
}

/** @internal Capture the same fold configuration in the contributor and both named forms. */
export function snapshotSpatialCrossValidationProps(
  input: GPUSpatialCrossValidationProps
): CrossValidationSnapshot<GPUSpatialCrossValidationProps>;
export function snapshotSpatialCrossValidationProps(
  input: SpatialCrossValidationOperationProps
): CrossValidationSnapshot<SpatialCrossValidationOperationProps>;
export function snapshotSpatialCrossValidationProps(
  input: CPUSpatialCrossValidationOptions
): CrossValidationSnapshot<CPUSpatialCrossValidationOptions>;
export function snapshotSpatialCrossValidationProps(input: CrossValidationInput) {
  const props = captureConstructionFields(input, CROSS_VALIDATION_FIELDS);
  const output = props.output
    ? captureConstructionFields(props.output, ['folds', 'training', 'testing', 'counts', 'status'])
    : undefined;
  const spatialContext = props.spatialContext
    ? snapshotWeightsSpatialContext(props.spatialContext)
    : undefined;
  const design =
    props.design &&
    captureSpatialValidationDesign(props.design, [
      'mode',
      'features',
      'featureCount',
      'standardize',
      'maximumIterations',
      'predictionPositions',
      'predictionRowCount',
      'maximumDistance',
      'minimumTrainingFraction',
      'candidates',
      'candidateCount',
      'candidateMethod',
      'maximumFoldFraction',
      'responseKind',
      'response',
      'classCount',
      'quantileCount',
      'diagnostics',
      'rangeSearch',
      'parameters',
      'status',
      'polygons'
    ]);
  const id = props.id ?? 'spatial-cross-validation';
  const polygons = design && 'polygons' in design ? design.polygons : undefined;
  if (polygons !== undefined) {
    validateRequirement(
      id,
      design?.mode === 'knndm' && design.candidateMethod === 'continuous-range',
      'design.polygons requires design.candidateMethod continuous-range with design.mode knndm'
    );
    validateRequirement(
      id,
      typeof polygons === 'object' && polygons !== null,
      'design.polygons must supply a polygon output object'
    );
  }
  const polygonSource: Partial<GPUSpatialBlockPolygonOutput | SpatialBlockPolygonOperationOutput> =
    polygons ?? {};
  const polygonOutput = polygons
    ? captureConstructionFields(polygonSource, [
        'capacity',
        'geometry',
        ...BLOCK_POLYGON_LINEAGE_FIELDS,
        'status'
      ])
    : undefined;
  if (polygonOutput?.geometry !== undefined) {
    validateRequirement(
      id,
      typeof polygonOutput.geometry === 'object' && polygonOutput.geometry !== null,
      'design.polygons.geometry must supply a polygons port'
    );
  }
  if (polygonOutput?.status !== undefined) {
    validateRequirement(
      id,
      typeof polygonOutput.status === 'object' && polygonOutput.status !== null,
      'design.polygons.status must supply a status record'
    );
  }
  if (
    design &&
    (('rangeSearch' in design && design.rangeSearch !== undefined) ||
      ('parameters' in design && design.parameters !== undefined) ||
      ('status' in design && design.status !== undefined))
  ) {
    validateRequirement(
      id,
      design.mode === 'knndm' && design.candidateMethod === 'continuous-range',
      'design.rangeSearch, design.parameters and design.status require design.candidateMethod continuous-range with design.mode knndm'
    );
  }
  return Object.freeze({
    ...props,
    ...(output ? {output} : {}),
    ...(spatialContext ? {spatialContext} : {}),
    ...(design
      ? {
          design:
            design.mode === 'knndm' && design.candidateMethod === 'continuous-range'
              ? Object.freeze({
                  ...design,
                  ...(design.rangeSearch
                    ? {
                        rangeSearch: captureConstructionFields(design.rangeSearch, [
                          'minimumRange',
                          'maximumRange',
                          'rangeTolerance',
                          'maximumIterations'
                        ])
                      }
                    : {}),
                  ...('status' in design && design.status
                    ? {
                        status: captureWritableStatusFields(
                          id,
                          design.status,
                          RANGE_SEARCH_STATUS_FIELDS,
                          'design.status',
                          'resource-names'
                        )
                      }
                    : {}),
                  ...(polygonOutput
                    ? {
                        polygons: Object.freeze({
                          ...polygonOutput,
                          ...(polygonOutput.geometry
                            ? {
                                geometry: captureConstructionFields(polygonOutput.geometry, [
                                  'kind',
                                  'positions',
                                  ...BLOCK_POLYGON_OFFSET_FIELDS
                                ])
                              }
                            : {}),
                          ...(polygonOutput.status
                            ? {
                                status: captureWritableStatusFields(
                                  id,
                                  polygonOutput.status,
                                  BLOCK_POLYGON_STATUS_FIELDS,
                                  'design.polygons.status',
                                  'resource-names'
                                )
                              }
                            : {})
                        })
                      }
                    : {})
                })
              : design
        }
      : {})
  });
}

/**
 * Largest design row count. Fold fitting/matching uses ONE serial invocation (k-means, NNDM swaps,
 * kNNDM restarts and the nearest-neighbor tables loop over rows and prediction rows), so 256 is
 * where that invocation stays within a frame. This is the reference tier; the parallel design for
 * each fold design is described in `GPUSpatialCrossValidation`. Environmental centering is a
 * separate GPU pass before the serial fit.
 */
export const MAXIMUM_DESIGN_ROW_COUNT = 256;
/** Largest prediction-location count: NNDM and kNNDM compare every row with every location. */
export const MAXIMUM_PREDICTION_ROW_COUNT = 256;
/** Most features per row in environmental k-means, bounding the per-row distance loop. */
const MAXIMUM_FEATURE_COUNT = 8;
/** Most clusters (folds) for environmental and generated kNNDM clustering. */
const MAXIMUM_CLUSTER_COUNT = 16;
/** Most Lloyd iterations in environmental k-means. */
const MAXIMUM_ITERATION_COUNT = 1024;
/** NNDM gives every row its own fold and keeps an exclusion radius per row; 64 bounds that swap loop. */
const MAXIMUM_NNDM_ROW_COUNT = 64;
/** Most kNNDM candidate partitions: each is clustered and scored in the same serial invocation. */
const MAXIMUM_CANDIDATE_COUNT = 64;

/** Finite, reproducible designs over resident rows. Outcomes are optional strata for balanced blocks. */
export type GPUSpatialValidationDesign =
  | GPUSpatialValidationBalancedBlocksDesign
  | {
      /** Rank numeric group IDs and cycle ranks through folds; leave-group-out when groups == folds. */
      mode: 'groups';
      diagnostics?: GraphDataView<'float32'>;
    }
  | {
      mode: 'environmental';
      features: GraphDataView<'float32'>;
      featureCount: number;
      /** Standardize complete feature rows using sample standard deviations. Constant columns contribute zero. */
      standardize?: boolean;
      maximumIterations?: number;
      diagnostics?: GraphDataView<'float32'>;
    }
  | {
      mode: 'nndm';
      predictionPositions: GraphDataView<'float32x2'>;
      maximumDistance: number;
      minimumTrainingFraction?: number;
      /** Four words [status, iterations, objective, selected candidate], then one exclusion radius per row. */
      diagnostics?: GraphDataView<'float32'>;
    }
  | {
      mode: 'knndm';
      predictionPositions: GraphDataView<'float32x2'>;
      /** Explicit candidate partitions, candidate-major row fold IDs. Generated clustering graphs compose directly. */
      candidates?: GraphDataView<'uint32'>;
      /** Default 8 Lloyd restarts, or up to 8 logarithmically spaced Ward cuts in hierarchical mode. */
      candidateCount?: number;
      /** Ward overcluster cuts, square blocks with a continuous side length, or Lloyd (default). */
      candidateMethod?: 'lloyd' | 'hierarchical' | 'continuous-range';
      /** Required with continuous-range. Explicit candidates and candidateCount must be omitted. */
      rangeSearch?: GPUSpatialBlockRangeSearchOptions;
      /** Five runtime parameter words override the range, spacing, seed and maximum fold size. */
      parameters?: GraphDataView<'uint32'>;
      /** Optional per-search status scalars for continuous-range. */
      status?: GPUSpatialBlockRangeSearchStatus;
      /** Optional whole squares for the selected continuous-range design. */
      polygons?: GPUSpatialBlockPolygonOutput;
      maximumFoldFraction?: number;
      /**
       * [status, candidate count, pre-buffer Wasserstein score, selected candidate].
       * The score uses cross-fold rows before buffer exclusion. Actual training can be empty.
       * Continuous-range instead writes [status, iterationCount, score, range, KS statistic,
       * KS p-value]. Range is NaN on the seeded random fallback and on unsuccessful searches.
       */
      diagnostics?: GraphDataView<'float32'>;
    };

export function getSpatialDesignInputs(design?: GPUSpatialValidationDesign): GraphDataView[] {
  if (!design || design.mode === 'groups') return [];
  if (design.mode === 'balanced-blocks') return [design.response];
  if (design.mode === 'environmental') return [design.features];
  return [
    design.predictionPositions,
    ...(design.mode === 'knndm' && design.candidates ? [design.candidates] : []),
    ...(design.mode === 'knndm' && design.parameters ? [design.parameters] : [])
  ];
}

/** Shared construction-time mode check for views, named forms and the CPU twin. @internal */
export function validateSpatialValidationDesignMode(id: string, mode: unknown): void {
  validateRequirement(
    id,
    typeof mode === 'string' &&
      ['groups', 'environmental', 'nndm', 'knndm', 'balanced-blocks'].includes(mode),
    `design.mode must be groups, environmental, nndm, knndm or balanced-blocks; received ${String(mode)}`
  );
}

export function getSpatialBlockRangeOutputViews(
  design?: GPUSpatialValidationDesign
): Record<string, GraphDataView | undefined> {
  if (design?.mode !== 'knndm' || design.candidateMethod !== 'continuous-range') return {};
  const polygons = design.polygons;
  return Object.fromEntries<GraphDataView | undefined>([
    ...RANGE_SEARCH_STATUS_FIELDS.map(
      field => [`design.status.${field}`, design.status?.[field]] as const
    ),
    ...(polygons
      ? [
          ['design.polygons.geometry.positions', polygons.geometry?.positions] as const,
          ...BLOCK_POLYGON_OFFSET_FIELDS.map(
            field => [`design.polygons.geometry.${field}`, polygons.geometry?.[field]] as const
          ),
          ...BLOCK_POLYGON_LINEAGE_FIELDS.map(
            field => [`design.polygons.${field}`, polygons[field]] as const
          ),
          ...BLOCK_POLYGON_STATUS_FIELDS.map(
            field => [`design.polygons.status.${field}`, polygons.status?.[field]] as const
          )
        ]
      : [])
  ]);
}

/** Diagnostics retain their existing lengths for every discrete design. */
export function getSpatialDesignDiagnosticLength(
  design: {mode: string; candidateMethod?: string},
  rowCount: number
): number {
  if (design.mode === 'knndm' && design.candidateMethod === 'continuous-range') {
    return RANGE_DIAGNOSTIC_LENGTH;
  }
  return 4 + (design.mode === 'nndm' ? rowCount : 0);
}

export function validateSpatialValidationDesign(
  id: string,
  props: GPUSpatialCrossValidationProps
): void {
  const design = props.design;
  if (!design) return;
  validateSpatialValidationDesignMode(id, design.mode);
  const rows = props.positions.length;
  const identity = {id, contributor: 'GPUSpatialCrossValidation'};
  if (design.mode === 'knndm') {
    if (design.candidateMethod === 'continuous-range') {
      validateGPUSpatialBlockRangeCapacity(
        id,
        rows,
        props.foldCount,
        design.rangeSearch?.maximumIterations
      );
      validateSpatialBlockRangeSearch(
        id,
        design.rangeSearch,
        rows,
        props.foldCount,
        design.maximumFoldFraction,
        design.candidates !== undefined,
        design.candidateCount
      );
      validateSinglePackedView(
        design.predictionPositions,
        ['float32x2'],
        identity,
        'design.predictionPositions'
      );
      validateCapacity(
        id,
        'design.predictionPositions rows',
        design.predictionPositions.length,
        1,
        MAXIMUM_RANGE_PREDICTION_ROW_COUNT
      );
      if (design.parameters !== undefined) {
        validateSinglePackedView(design.parameters, ['uint32'], identity, 'design.parameters');
        validateViewLength(
          id,
          'design.parameters',
          design.parameters,
          GPU_SPATIAL_BLOCK_RANGE_PARAMETER_LENGTH
        );
      }
      if (design.diagnostics) {
        validateSinglePackedView(design.diagnostics, ['float32'], identity, 'design.diagnostics');
        validateViewLength(id, 'design.diagnostics', design.diagnostics, RANGE_DIAGNOSTIC_LENGTH);
      }
      for (const field of RANGE_SEARCH_STATUS_FIELDS) {
        const view: GraphDataView<'uint32'> | undefined = design.status?.[field];
        if (view === undefined) continue;
        const path = `design.status.${field}`;
        validateSinglePackedView(view, ['uint32'], identity, path);
        validateViewLength(id, path, view, 1);
      }
      if (design.polygons) validateSpatialBlockPolygonOutput(id, design.polygons, rows);
      const outputs = {
        ...props.output,
        'design.diagnostics': design.diagnostics,
        ...getSpatialBlockRangeOutputViews(design)
      };
      validateRegressionOutputDispatches(id, outputs, [
        [
          'design.diagnostics',
          ...RANGE_SEARCH_STATUS_FIELDS.map(field => `design.status.${field}`)
        ],
        ...(design.polygons
          ? [
              [
                'design.polygons.geometry.positions',
                ...BLOCK_POLYGON_LINEAGE_FIELDS.map(field => `design.polygons.${field}`)
              ],
              BLOCK_POLYGON_OFFSET_FIELDS.map(field => `design.polygons.geometry.${field}`),
              BLOCK_POLYGON_STATUS_FIELDS.map(field => `design.polygons.status.${field}`)
            ]
          : [])
      ]);
      validateGraphOutputsDisjointFromInputs(id, outputs, {
        positions: props.positions,
        blocks: props.blocks,
        mask: props.mask,
        'design.predictionPositions': design.predictionPositions,
        'design.parameters': design.parameters
      });
      return;
    }
    validateKNNDMBlockCandidateMethod(id, design.candidateMethod, design.candidates !== undefined);
  }
  const hierarchical = design.mode === 'knndm' && design.candidateMethod === 'hierarchical';
  if (!hierarchical && design.mode !== 'balanced-blocks') {
    validateCapacity(id, 'design rows', rows, 2, MAXIMUM_DESIGN_ROW_COUNT);
  }
  if (design.mode === 'balanced-blocks') {
    validateBalancedBlockDesign(id, design, rows, props.foldCount);
    validateSinglePackedView(
      design.response,
      [design.responseKind === 'classes' ? 'uint32' : 'float32'],
      identity,
      'design.response'
    );
    validateViewLength(id, 'design.response', design.response, rows);
  }
  if (design.mode === 'environmental') {
    validateCapacity(id, 'featureCount', design.featureCount, 1, MAXIMUM_FEATURE_COUNT);
    validateCapacity(id, 'cluster count', props.foldCount, 2, MAXIMUM_CLUSTER_COUNT);
    validateCapacity(
      id,
      'maximumIterations',
      design.maximumIterations ?? 100,
      1,
      MAXIMUM_ITERATION_COUNT
    );
    validateSinglePackedView(design.features, ['float32'], id);
    if (design.features.length !== rows * design.featureCount)
      throw new Error(`${id}: feature shape mismatch`);
  }
  if (design.mode === 'nndm' || design.mode === 'knndm') {
    if (hierarchical) {
      validateSinglePackedView(
        design.predictionPositions,
        ['float32x2'],
        identity,
        'design.predictionPositions'
      );
    } else {
      validateSinglePackedView(design.predictionPositions, ['float32x2'], id);
    }
    validateCapacity(
      id,
      hierarchical ? 'design.predictionPositions rows' : 'prediction rows',
      design.predictionPositions.length,
      1,
      MAXIMUM_PREDICTION_ROW_COUNT
    );
    if (design.mode === 'nndm') {
      if (
        rows > MAXIMUM_NNDM_ROW_COUNT ||
        props.foldCount !== rows ||
        !Number.isFinite(design.maximumDistance) ||
        design.maximumDistance < 0 ||
        design.maximumDistance > 1e18 ||
        !(
          design.minimumTrainingFraction === undefined ||
          (design.minimumTrainingFraction > 0 && design.minimumTrainingFraction < 1)
        )
      )
        throw new Error(`${id}: invalid NNDM bounds`);
    } else {
      if (hierarchical) {
        validateHierarchicalBlockDesign(id, rows, props.foldCount, design.candidateCount);
        validateHierarchicalMaximumFoldFraction(id, props.foldCount, design.maximumFoldFraction);
      } else {
        validateCapacity(
          id,
          'candidateCount',
          design.candidateCount ?? 8,
          1,
          MAXIMUM_CANDIDATE_COUNT
        );
        if (!design.candidates)
          validateCapacity(
            id,
            'generated cluster count',
            props.foldCount,
            2,
            MAXIMUM_CLUSTER_COUNT
          );
        if (design.candidates) validateSinglePackedView(design.candidates, ['uint32'], id);
        if (
          (design.candidates && design.candidates.length !== rows * (design.candidateCount ?? 8)) ||
          !(
            (design.maximumFoldFraction ?? 0.8) > 1 / props.foldCount &&
            (design.maximumFoldFraction ?? 0.8) < 1
          )
        )
          throw new Error(`${id}: invalid kNNDM candidates or balance limit`);
      }
    }
  }
  if (design.diagnostics) {
    if (design.mode === 'balanced-blocks' || hierarchical) {
      validateSinglePackedView(design.diagnostics, ['float32'], identity, 'design.diagnostics');
      validateViewLength(id, 'design.diagnostics', design.diagnostics, 4);
    } else {
      validateSinglePackedView(design.diagnostics, ['float32'], id);
      if (design.diagnostics.length !== 4 + (design.mode === 'nndm' ? rows : 0))
        throw new Error(`${id}: diagnostics shape mismatch`);
    }
    validateRegressionOutputDispatches(id, {...props.output, diagnostics: design.diagnostics}, []);
  }
  if (design.mode === 'balanced-blocks' || hierarchical) {
    validateGraphOutputsDisjointFromInputs(
      id,
      {...props.output, 'design.diagnostics': design.diagnostics},
      {
        positions: props.positions,
        blocks: design.mode === 'balanced-blocks' ? props.blocks : undefined,
        mask: props.mask,
        'design.response': design.mode === 'balanced-blocks' ? design.response : undefined,
        'design.predictionPositions':
          design.mode === 'knndm' ? design.predictionPositions : undefined
      }
    );
    return;
  }
  validateGraphOutputsDisjointFromInputs(
    id,
    [...Object.values(props.output), design.diagnostics],
    [
      ...getSpatialDesignInputs(design),
      props.positions,
      design.mode === 'groups' ? props.blocks : undefined,
      props.mask
    ]
  );
}

/** Algorithmic NNDM contract follows blockCV4.0.1; no upstream implementation is bundled. */
export function createSpatialValidationDesignNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: GPUSpatialCrossValidationProps,
  id: string
): {
  nodes: GPUCommandNode<Parameters>[];
  state: GraphDataView<'float32'>;
  adaptiveNeighbors?: GraphDataView<'uint32'>;
} {
  const design = props.design!;
  const rows = props.positions.length;
  if (design.mode === 'knndm' && design.candidateMethod === 'continuous-range') {
    return createSpatialBlockRangeNodes(graph, id, props, design, props.output.folds);
  }
  if (design.mode === 'knndm' && !design.candidates) {
    const candidateCount =
      design.candidateMethod === 'hierarchical'
        ? getHierarchicalCandidateCount(rows, props.foldCount, design.candidateCount)
        : (design.candidateCount ?? 8);
    const candidates = createTransientView(
      graph,
      `${id}-generated-candidates`,
      'uint32',
      rows * candidateCount
    );
    const generated: GPUCommandNode<Parameters>[] = [];
    if (design.candidateMethod === 'hierarchical') {
      generated.push(
        createHierarchicalBlockDesignNode(
          graph,
          id,
          props.positions,
          candidates,
          props.foldCount,
          getHierarchicalCutSizes(rows, props.foldCount, candidateCount)
        )
      );
    } else {
      const features = graph.createDataView(props.positions.buffer, {
        format: 'float32',
        length: rows * 2,
        byteOffset: props.positions.byteOffset
      });
      for (let candidate = 0; candidate < candidateCount; candidate++) {
        const folds = graph.createDataView(candidates.buffer, {
          format: 'uint32',
          length: rows,
          byteOffset: 4 * candidate * rows
        });
        generated.push(
          ...createSpatialValidationDesignNodes(
            graph,
            {
              ...props,
              seed: ((props.seed ?? 0) + candidate * 2654435761) >>> 0,
              design: {mode: 'environmental', features, featureCount: 2, standardize: false},
              output: {...props.output, folds}
            },
            `${id}-candidate-${candidate}`
          ).nodes
        );
      }
    }
    const matched = createSpatialValidationDesignNodes(
      graph,
      {...props, design: {...design, candidates, candidateCount}},
      `${id}-match`
    );
    return {state: matched.state, nodes: [...generated, ...matched.nodes]};
  }
  const state =
    design.diagnostics ??
    createTransientView(
      graph,
      `${id}-design-state`,
      'float32',
      4 + (design.mode === 'nndm' ? rows : 0)
    );
  validateGraphViewsBelongToGraph(id, graph, [...getSpatialDesignInputs(design), state]);
  if (design.mode === 'balanced-blocks') {
    return {
      state,
      nodes: [createBalancedBlockDesignNode(graph, id, props, design, props.output.folds, state)]
    };
  }
  const hierarchical = design.mode === 'knndm' && design.candidateMethod === 'hierarchical';
  const declarations = `${GET_NAN_WGSL}\n${IS_FINITE_BITS_WGSL}
fn location(row: u32) -> vec2<f32> { return vec2<f32>(positions[positionsOffset+2u*row], positions[positionsOffset+2u*row+1u]); }
fn valid(row: u32) -> bool { let point=location(row); return isFiniteBits(point.x)&&isFiniteBits(point.y)${props.mask ? '&&mask[maskOffset+row]!=0u' : ''}; }
${
  hierarchical
    ? /* wgsl */ `
fn spatialMatchDistance(first: vec2<f32>, second: vec2<f32>) -> f32 {
  let separation = distance(first, second);
  // Below 2^-63 the squared norm can enter the subnormal range or round to zero.
  // Distinguish exact coincidences, including signed zeros, from underflow.
  let firstBits = bitcast<vec2<u32>>(first);
  let secondBits = bitcast<vec2<u32>>(second);
  let changed = firstBits ^ secondBits;
  let magnitudes = (firstBits | secondBits) & vec2<u32>(0x7fffffffu);
  if (separation < 1.0842021724855044e-19 &&
    ((changed.x != 0u && magnitudes.x != 0u) || (changed.y != 0u && magnitudes.y != 0u))) {
    return getNaN();
  }
  return separation;
}`
    : ''
}
fn rowDistance(first:u32,second:u32)->f32 { return ${hierarchical ? 'spatialMatchDistance' : 'distance'}(location(first),location(second)); }`;
  const bindings: WGSLKernelBinding[] = [
    {name: 'positions', view: props.positions, type: 'f32' as const, access: 'read' as const},
    ...(props.mask
      ? [{name: 'mask', view: props.mask, type: 'u32' as const, access: 'read' as const}]
      : []),
    {name: 'folds', view: props.output.folds, type: 'u32' as const, access: 'read_write' as const},
    {name: 'state', view: state, type: 'f32' as const, access: 'read_write' as const}
  ];
  const initialize = `state[stateOffset]=0.0; state[stateOffset+1u]=0.0; state[stateOffset+2u]=getNaN(); state[stateOffset+3u]=getNaN(); for(var row=0u;row<${rows}u;row++){folds[foldsOffset+row]=0xffffffffu;}`;
  let body = initialize;
  let extraDeclarations = '';
  const parameterNodes: GPUCommandNode<Parameters>[] = [];
  const finalNodes: GPUCommandNode<Parameters>[] = [];
  let adaptiveNeighbors: GraphDataView<'uint32'> | undefined;
  if (design.mode === 'groups') {
    bindings.push({name: 'groups', view: props.blocks, type: 'u32', access: 'read'});
    body += `var ordered:array<u32,${rows}>;var count=0u;
for(var row=0u;row<${rows}u;row++){if(!valid(row)){continue;}let group=groups[groupsOffset+row];var index=count;loop{if(index==0u){break;}if(ordered[index-1u]<=group){break;}ordered[index]=ordered[index-1u];index--;}ordered[index]=group;count++;}
for(var row=0u;row<${rows}u;row++){if(!valid(row)){continue;}let group=groups[groupsOffset+row];var rank=0u;for(var other=0u;other<count;other++){if(ordered[other]>=group){break;}if(other==0u){rank++;}else if(ordered[other]!=ordered[other-1u]){rank++;}}folds[foldsOffset+row]=rank%${props.foldCount}u;}`;
  } else if (design.mode === 'environmental') {
    const columns = design.featureCount,
      clusters = props.foldCount;
    const rounding = createSpatialStatisticsParameterNodes(
      graph,
      `${id}-rounding-zero`,
      Uint32Array.of(0)
    );
    parameterNodes.push(...rounding.nodes);
    const centeredFeatures = createTransientView(
      graph,
      `${id}-centered-features`,
      'float32',
      rows * columns
    );
    // Persist the subtraction before Lloyd fitting. A separate shader cannot regroup
    // raw translated values into the centroid sums or distance calculations below.
    parameterNodes.push(
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-center-features`,
        operation: 'GPUSpatialCrossValidation',
        variant: 'center-environmental-features',
        invocationCount: columns,
        bindings: [
          {name: 'positions', view: props.positions, type: 'f32', access: 'read'},
          ...(props.mask
            ? [{name: 'mask', view: props.mask, type: 'u32' as const, access: 'read' as const}]
            : []),
          {name: 'features', view: design.features, type: 'f32', access: 'read'},
          {name: 'roundingZero', view: rounding.parameters, type: 'u32', access: 'read'},
          {name: 'centeredFeatures', view: centeredFeatures, type: 'f32', access: 'read_write'}
        ],
        declarations: `${declarations}
${ROUNDED_DIFFERENCE_WGSL}
fn complete(row:u32)->bool{if(!valid(row)){return false;}for(var column=0u;column<${columns}u;column++){if(!isFiniteBits(features[featuresOffset+row*${columns}u+column])){return false;}}return true;}`,
        body: `var origin=0.0;var minimum=0.0;var found=false;
// Retain the previous first-value shift if it is reversible. Otherwise try the
// minimum value, then raw coordinates. Recovery proves no input distinction was lost.
for(var row=0u;row<${rows}u;row++){if(complete(row)){let value=features[featuresOffset+row*${columns}u+index];if(!found){origin=value;minimum=value;found=true;}minimum=min(minimum,value);}}
for(var attempt=0u;attempt<2u;attempt++){
  var lossless=true;
  for(var row=0u;row<${rows}u;row++){
    if(!complete(row)){continue;}
    let raw=features[featuresOffset+row*${columns}u+index];
    let shifted=getRoundedDifference(raw,origin,roundingZero[roundingZeroOffset]);
    let restored=getRoundedDifference(shifted,-origin,roundingZero[roundingZeroOffset]);
    if(bitcast<u32>(restored)!=bitcast<u32>(raw)){lossless=false;break;}
  }
  if(lossless){break;}
  origin=select(minimum,0.0,attempt==1u);
}
for(var row=0u;row<${rows}u;row++){
  var value=getNaN();
  if(complete(row)){let raw=features[featuresOffset+row*${columns}u+index];value=raw;if(origin!=0.0){value=getRoundedDifference(raw,origin,roundingZero[roundingZeroOffset]);}}
  centeredFeatures[centeredFeaturesOffset+row*${columns}u+index]=value;
}`
      })
    );
    bindings.push({name: 'roundingZero', view: rounding.parameters, type: 'u32', access: 'read'});
    bindings.push({name: 'centeredFeatures', view: centeredFeatures, type: 'f32', access: 'read'});
    // NaN marks originally unusable rows. Infinite centered differences instead
    // retain their row and reach the arithmetic-failure guard, rather than being omitted.
    extraDeclarations = `${ROUNDED_DIFFERENCE_WGSL}
${IS_NAN_BITS_WGSL}
fn complete(row:u32)->bool{if(!valid(row)){return false;}for(var column=0u;column<${columns}u;column++){if(isNanBits(centeredFeatures[centeredFeaturesOffset+row*${columns}u+column])){return false;}}return true;}
fn featureDifference(row:u32,column:u32,origin:f32,center:f32,scale:f32)->f32 {
  let offset=getRoundedDifference(centeredFeatures[centeredFeaturesOffset+row*${columns}u+column],origin,roundingZero[roundingZeroOffset]);
  return getRoundedDifference(offset,center,roundingZero[roundingZeroOffset])/scale;
}
fn featureDistance(row:u32,cluster:u32,origins:array<f32,${clusters * columns}>,centers:array<f32,${clusters * columns}>,scales:array<f32,${columns}>)->f32 {
  var differences:array<f32,${columns}>;var maximum=0.0;
  for(var column=0u;column<${columns}u;column++){
    let difference=featureDifference(row,column,origins[cluster*${columns}u+column],centers[cluster*${columns}u+column],scales[column]);
    differences[column]=difference;maximum=max(maximum,abs(difference));
  }
  if((bitcast<u32>(maximum)&0x7fffffffu)==0u){return 0.0;}
  var squared=0.0;
  for(var column=0u;column<${columns}u;column++){let normalized=differences[column]/maximum;squared+=normalized*normalized;}
  return maximum*sqrt(squared);
}`;
    body += `var means:array<f32,${columns}>;var scales:array<f32,${columns}>;var origins:array<f32,${clusters * columns}>;var centers:array<f32,${clusters * columns}>;var assignments:array<u32,${rows}>;var sampleCount=0u;
for(var row=0u;row<${rows}u;row++){assignments[row]=0xffffffffu;if(!complete(row)){continue;}sampleCount++;for(var column=0u;column<${columns}u;column++){let value=centeredFeatures[centeredFeaturesOffset+row*${columns}u+column];let difference=value-means[column];means[column]+=difference/f32(sampleCount);scales[column]+=difference*(value-means[column]);}}
if(sampleCount<${clusters}u){state[stateOffset]=1.0;return;}
for(var column=0u;column<${columns}u;column++){scales[column]=${design.standardize === false ? '1.0;means[column]=0.0' : 'select(1.0,sqrt(scales[column]/f32(sampleCount-1u)),scales[column]>0.0)'};}
var seedRow=${(props.seed ?? 0) % rows}u;for(var offset=0u;offset<${rows}u;offset++){let row=(seedRow+offset)%${rows}u;if(complete(row)){seedRow=row;break;}}
for(var cluster=0u;cluster<${clusters}u;cluster++){
 if(cluster>0u){var farthest=-1.0;for(var row=0u;row<${rows}u;row++){if(!complete(row)){continue;}var nearest=3.402823e38;for(var previous=0u;previous<cluster;previous++){let squared=featureDistance(row,previous,origins,centers,scales);if(!isFiniteBits(squared)){state[stateOffset]=1.0;return;}nearest=min(nearest,squared);}if(nearest>farthest){farthest=nearest;seedRow=row;}}if(!(farthest>0.0)){state[stateOffset]=2.0;return;}}
 for(var column=0u;column<${columns}u;column++){origins[cluster*${columns}u+column]=centeredFeatures[centeredFeaturesOffset+seedRow*${columns}u+column];}}
// Keep a fixed cluster-local origin and a separate residual centroid, so fractional
// updates do not round back into the much larger origin. Compare scaled norms before
// squaring for the objective: a nonzero separation may have an unrepresentable square.
// Accumulate offsets from the current centroid, including on the raw-coordinate
// fallback. A constant cluster then has an exactly zero update even when division
// uses an approximate reciprocal; summing repeated large coordinates does not.
var converged=false;var objective=0.0;
for(var iteration=0u;iteration<${design.maximumIterations ?? 100}u;iteration++){var sums:array<f32,${clusters * columns}>;var counts:array<u32,${clusters}>;var changed=false;objective=0.0;
for(var row=0u;row<${rows}u;row++){if(!complete(row)){continue;}var nearest=3.402823e38;var selected=0u;for(var cluster=0u;cluster<${clusters}u;cluster++){let squared=featureDistance(row,cluster,origins,centers,scales);if(!isFiniteBits(squared)){state[stateOffset]=1.0;return;}if(squared<nearest){nearest=squared;selected=cluster;}}
changed=changed||assignments[row]!=selected;assignments[row]=selected;objective+=nearest*nearest;counts[selected]++;for(var column=0u;column<${columns}u;column++){sums[selected*${columns}u+column]+=featureDifference(row,column,origins[selected*${columns}u+column],centers[selected*${columns}u+column],1.0);}}
for(var cluster=0u;cluster<${clusters}u;cluster++){if(counts[cluster]==0u){state[stateOffset]=2.0;return;}for(var column=0u;column<${columns}u;column++){centers[cluster*${columns}u+column]+=sums[cluster*${columns}u+column]/f32(counts[cluster]);}}
state[stateOffset+1u]=f32(iteration+1u);if(!changed){converged=true;break;}}
if(!isFiniteBits(objective)){state[stateOffset]=1.0;return;}state[stateOffset]=select(3.0,0.0,converged);state[stateOffset+2u]=objective;if(converged){for(var row=0u;row<${rows}u;row++){folds[foldsOffset+row]=assignments[row];}}`;
  } else {
    const predictions = design.predictionPositions.length;
    bindings.push({
      name: 'prediction',
      view: design.predictionPositions,
      type: 'f32',
      access: 'read'
    });
    if (design.mode === 'nndm') {
      // Diagnostics may be reused across submissions. Clear radii before checking inputs.
      body += `for(var row=0u;row<${rows}u;row++){state[stateOffset+row+4u]=0.0;}`;
    }
    body += `var predictionDistances:array<f32,${predictions}>; for(var row=0u;row<${rows}u;row++){if(!valid(row)){state[stateOffset]=1.0;return;}}
for(var sample=0u;sample<${predictions}u;sample++){let point=vec2<f32>(prediction[predictionOffset+sample*2u],prediction[predictionOffset+sample*2u+1u]);if(!isFiniteBits(point.x)||!isFiniteBits(point.y)){state[stateOffset]=1.0;return;}var nearest=3.402823e38;for(var row=0u;row<${rows}u;row++){let separation=${hierarchical ? 'spatialMatchDistance' : 'distance'}(point,location(row));if(!isFiniteBits(separation)){state[stateOffset]=1.0;return;}nearest=min(nearest,separation);}predictionDistances[sample]=nearest;}`;
    if (design.mode === 'nndm') {
      extraDeclarations = `${getValidationBufferMembershipWGSL(0)}
fn nearer(row:u32,candidate:u32,current:u32)->bool{if(current==0xffffffffu){return true;}return isValidationNeighborCloser(location(candidate),location(row),location(current));}`;
      const distances = createTransientView(graph, `${id}-nndm-distances`, 'float32', rows * rows);
      bindings.push({name: 'distances', view: distances, type: 'f32', access: 'read_write'});
      adaptiveNeighbors = createTransientView(graph, `${id}-adaptive-neighbors`, 'uint32', rows);
      finalNodes.push(
        createWGSLKernelNode(graph, {
          id: `${id}-adaptive-neighbors`,
          operation: 'GPUSpatialCrossValidation',
          variant: 'adaptive-neighbors',
          invocationCount: rows,
          bindings: [
            {name: 'positions', view: props.positions, type: 'f32', access: 'read'},
            {name: 'distances', view: distances, type: 'f32', access: 'read'},
            {name: 'designState', view: state, type: 'f32', access: 'read'},
            {name: 'adaptiveNeighbors', view: adaptiveNeighbors, type: 'u32', access: 'read_write'}
          ],
          // Each parallel invocation scans at most MAXIMUM_NNDM_ROW_COUNT = 64 retained distances.
          declarations: `${getValidationBufferMembershipWGSL(0)}
fn location(row:u32)->vec2<f32>{return vec2<f32>(positions[positionsOffset+2u*row],positions[positionsOffset+2u*row+1u]);}`,
          body: `var selected = 0xffffffffu;
  if (designState[designStateOffset] == 0.0) {
    for (var other = 0u; other < ${rows}u; other++) {
      let value = distances[distancesOffset + index * ${rows}u + other];
      if(value>=0.0){if(selected==0xffffffffu){selected=other;}else if(isValidationNeighborCloser(location(other),location(index),location(selected))){selected=other;}}
    }
  }
  adaptiveNeighbors[adaptiveNeighborsOffset + index] = selected;`
        })
      );
      body += `var nearest:array<f32,${rows}>;var neighbors:array<u32,${rows}>;var remaining:array<u32,${rows}>;
for(var row=0u;row<${rows}u;row++){nearest[row]=3.402823e38;neighbors[row]=0xffffffffu;remaining[row]=${rows - 1}u;for(var other=0u;other<${rows}u;other++){let value=select(rowDistance(row,other),-1.0,row==other);if(!isFiniteBits(value)){state[stateOffset]=1.0;return;}distances[distancesOffset+row*${rows}u+other]=value;if(value>=0.0&&nearer(row,other,neighbors[row])){nearest[row]=value;neighbors[row]=other;}}}
var radius=3.402823e38;var chosen=0u;for(var row=0u;row<${rows}u;row++){if(nearest[row]<radius){radius=nearest[row];chosen=row;}}
for(var iteration=0u;iteration<${rows * rows + rows}u&&radius<=${getWGSLFloatLiteral(design.maximumDistance)};iteration++){
var trainingBelow=0u;var predictionBelow=0u;for(var row=0u;row<${rows}u;row++){trainingBelow+=u32(nearest[row]<=radius);}for(var sample=0u;sample<${predictions}u;sample++){predictionBelow+=u32(predictionDistances[sample]<=radius);}
let remove=f32(trainingBelow-1u)/${getWGSLFloatLiteral(rows)}>=f32(predictionBelow)/${getWGSLFloatLiteral(predictions)}&&f32(remaining[chosen])/${getWGSLFloatLiteral(rows)}>${getWGSLFloatLiteral(design.minimumTrainingFraction ?? 0.05)};
if(remove){distances[distancesOffset+chosen*${rows}u+neighbors[chosen]]=-1.0;remaining[chosen]--;nearest[chosen]=3.402823e38;neighbors[chosen]=0xffffffffu;for(var other=0u;other<${rows}u;other++){let value=distances[distancesOffset+chosen*${rows}u+other];if(value>=0.0&&nearer(chosen,other,neighbors[chosen])){nearest[chosen]=value;neighbors[chosen]=other;}}}else if(trainingBelow==${rows}u){break;}
var next=3.402823e38;for(var row=0u;row<${rows}u;row++){if(select(nearest[row]>radius,nearest[row]>=radius,remove)&&nearest[row]<next){next=nearest[row];chosen=row;}}radius=next;state[stateOffset+1u]=f32(iteration+1u);}
for(var row=0u;row<${rows}u;row++){folds[foldsOffset+row]=row;state[stateOffset+row+4u]=nearest[row];}`;
    } else {
      bindings.push({name: 'candidates', view: design.candidates!, type: 'u32', access: 'read'});
      const fitsFoldSize = hierarchical
        ? `counts[fold]<=${getHierarchicalMaximumFoldSize(rows, design.maximumFoldFraction)}u`
        : `f32(counts[fold])<=${getWGSLFloatLiteral((design.maximumFoldFraction ?? 0.8) * rows)}`;
      body += `var nearest:array<f32,${rows}>;var best=3.402823e38;var selected=0xffffffffu;
for(var candidate=0u;candidate<${design.candidateCount ?? 8}u;candidate++){var counts:array<u32,${props.foldCount}>;var validCandidate=true;for(var row=0u;row<${rows}u;row++){let fold=candidates[candidatesOffset+candidate*${rows}u+row];if(fold>=${props.foldCount}u){validCandidate=false;break;}counts[fold]++;var value=3.402823e38;for(var other=0u;other<${rows}u;other++){if(candidates[candidatesOffset+candidate*${rows}u+other]!=fold){let separation=rowDistance(row,other);if(!isFiniteBits(separation)){state[stateOffset]=1.0;return;}value=min(value,separation);}}nearest[row]=value;}
for(var fold=0u;fold<${props.foldCount}u;fold++){validCandidate=validCandidate&&counts[fold]>0u&&${fitsFoldSize};}if(!validCandidate){continue;}
var previous=0.0;var objective=0.0;for(var step=0u;step<${rows + predictions}u;step++){var next=3.402823e38;var trainBelow=0u;var predictionBelow=0u;for(var row=0u;row<${rows}u;row++){trainBelow+=u32(nearest[row]<=previous);if(nearest[row]>previous){next=min(next,nearest[row]);}}for(var sample=0u;sample<${predictions}u;sample++){predictionBelow+=u32(predictionDistances[sample]<=previous);if(predictionDistances[sample]>previous){next=min(next,predictionDistances[sample]);}}if(next==3.402823e38){break;}objective+=abs(f32(trainBelow)/${getWGSLFloatLiteral(rows)}-f32(predictionBelow)/${getWGSLFloatLiteral(predictions)})*(next-previous);previous=next;}
if(objective<best){best=objective;selected=candidate;}}
state[stateOffset+1u]=${getWGSLFloatLiteral(design.candidateCount ?? 8)};if(selected==0xffffffffu){state[stateOffset]=2.0;return;}state[stateOffset+2u]=best;state[stateOffset+3u]=f32(selected);for(var row=0u;row<${rows}u;row++){folds[foldsOffset+row]=candidates[candidatesOffset+selected*${rows}u+row];}`;
    }
  }
  return {
    state,
    adaptiveNeighbors,
    nodes: [
      ...parameterNodes,
      createWGSLKernelNode(graph, {
        id: `${id}-design`,
        operation: 'GPUSpatialCrossValidation',
        variant: design.mode,
        // contract-allow: single-invocation -- reference fold designs enforce <=256 rows (64 for NNDM), <=8 features, <=16 clusters, <=64 candidate partitions and <=1024 Lloyd iterations at construction.
        invocationCount: 1,
        bindings,
        declarations: `${declarations}\n${extraDeclarations}`,
        body
      }),
      ...finalNodes
    ]
  };
}
