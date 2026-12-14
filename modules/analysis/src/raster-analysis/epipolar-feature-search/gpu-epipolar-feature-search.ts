// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core/api';
import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import type {GPUApproximationStatusPort} from '../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateFiniteNumber,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  createFillNode,
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  DEFAULT_EPIPOLAR_SEARCH_STEPS,
  EPIPOLAR_FEATURE_SEARCH_CALIBRATED_PARAMETER_LENGTH,
  EPIPOLAR_FEATURE_SEARCH_ID,
  EPIPOLAR_FEATURE_SEARCH_LINE_PARAMETER_LENGTH,
  EPIPOLAR_FEATURE_SEARCH_PARAMETER_LENGTH,
  EPIPOLAR_SEARCH_WORKGROUP_SIZE,
  MAXIMUM_EPIPOLAR_EMBEDDING_WIDTH,
  MAXIMUM_EPIPOLAR_FEATURE_WORD_COUNT,
  MAXIMUM_EPIPOLAR_IMAGE_AXIS,
  MAXIMUM_EPIPOLAR_QUERY_COUNT,
  MAXIMUM_EPIPOLAR_RUNNER_UP_SEPARATION,
  MAXIMUM_EPIPOLAR_SEARCH_STEPS
} from './epipolar-feature-search-parameters';
import {
  EPIPOLAR_LINE_CLASSIFICATION_WGSL,
  getEpipolarFeatureSearchBody,
  getEpipolarFeatureSearchWGSL
} from './epipolar-feature-search-kernels';

const OPERATION = 'GPUEpipolarFeatureSearch';

export type GPUEpipolarFeatureSearchGrid = {
  /** Feature image width and height in pixels. Both must be multiples of patchSize. */
  width: number;
  height: number;
  /** Width and height of a square patch, in pixels. */
  patchSize: number;
  /** Packed [height / patchSize, width / patchSize, embeddingWidth], channels contiguous. */
  patchEmbeddings: GraphDataView<'float32'>;
  /** One word per patch, in row-major order. A zero excludes any positively weighted sample. */
  patchValidity?: GraphDataView<'uint32'>;
};

type ImageSize = Pick<GPUEpipolarFeatureSearchGrid, 'width' | 'height'>;

export type GPUEpipolarFeatureSearchOutput = {
  /**
   * Per query [column in B, row in B, signed cosine similarity, second-best distance ratio].
   * Found and ambiguous rows publish the best candidate. The ratio is NaN without a runner-up
   * at least minimumRunnerUpSeparation pixels away.
   * Line-outside-image and no-feature rows publish four NaNs.
   */
  matches: GraphDataView<'float32x4'>;
  /**
   * Per query status code from EPIPOLAR_FEATURE_SEARCH_STATUS.
   * 0 found, 1 ambiguous, 2 line outside image, 3 no usable feature or epipolar line.
   */
  matchStatus: GraphDataView<'uint32'>;
  /** Approximation is 1 on every submission for the discretely sampled search. */
  status: Required<Pick<GPUApproximationStatusPort, 'approximation'>>;
};

export type GPUEpipolarFeatureSearchProps = {
  id?: string;
  /** Planar image pixel coordinates, with the native pixel metric. */
  spatialContext?: GPUSpatialContext;
  /** Source and destination dense feature grids with the same embedding semantics. */
  viewA: GPUEpipolarFeatureSearchGrid;
  viewB: GPUEpipolarFeatureSearchGrid;
  /** Channel count shared by both grids. */
  embeddingWidth: number;
  /** Maximum number of uniformly spaced positions on the clipped segment, 2–128, default 64. */
  maximumSteps?: number;
  /** Inclusive distance in B pixels from the winner to a runner-up. Defaults to viewB.patchSize. */
  minimumRunnerUpSeparation?: number;
  /** One undistorted pixel-centre [column, row] per query, in the A grid used for the line geometry. */
  queryPixels: GraphDataView<'float32x2'>;
  /**
   * Optional packed [a, b, c] rows for a*column + b*row + c = 0 in view B, in query order.
   * Accepts the cross-view producer's line view directly. Missing or degenerate lines produce
   * noFeature. When supplied, this view defines the search geometry for every row. Coordinates
   * are in the feature images by default. Use originalImageGrids for resized feature images.
   */
  epipolarLines?: GraphDataView<'float32x3'>;
  /**
   * Original A and B image sizes for queryPixels and epipolarLines, respectively. Feature grids
   * must be centre-aligned full-image resizes. Matches remain in the B feature image.
   * Requires epipolarLines. Each original dimension must be an integer in [1, 65536].
   * Supply well-scaled line coefficients. After the inverse resize and coefficient bounding,
   * a largest absolute normal component below the minimum normal float32 (2^-126) yields
   * noFeature. Extremely small homogeneous lines can reach this limit during upsampling.
   */
  originalImageGrids?: {viewA: ImageSize; viewB: ImageSize};
  /**
   * With epipolarLines, one float32 word from getGPUEpipolarFeatureSearchLineParameterValues.
   * Otherwise, ten matrix words from getGPUEpipolarFeatureSearchParameterValues.
   * Use a twelve-word view for calibrated records packed with preserveExactEpipole.
   */
  parameters: GraphDataView<'float32'>;
  output: GPUEpipolarFeatureSearchOutput;
};

/**
 * Bounded dense-feature correspondence along a supplied or calibrated epipolar line.
 * Both images use integer pixel centres with rows increasing down. Bilinear interpolation
 * clamps to the outer patch centres and excludes masked or nonfinite features, components
 * above the magnitude limit and descriptors below the norm floor. Search includes both segment
 * endpoints. Equal squared distances between normalized descriptors prefer the smaller sample
 * index along the line's dominant image axis.
 *
 * Compile-time: id, spatial context, grid dimensions, originalImageGrids, patch sizes, embeddingWidth,
 * maximumSteps, minimumRunnerUpSeparation (runner-up scan bounds), query count, view layouts,
 * and presence of patchValidity and epipolarLines.
 * Per-frame: query pixels, patch embeddings and validity, line coefficients or F, and threshold.
 */
export class GPUEpipolarFeatureSearch implements GPUCommandNodeProducer {
  readonly id: string;
  private readonly plan: ReturnType<typeof resolveEpipolarFeatureSearchProps>;

  constructor(props: GPUEpipolarFeatureSearchProps) {
    this.plan = resolveEpipolarFeatureSearchProps(props);
    this.id = this.plan.id;
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {
      id,
      viewA,
      viewB,
      queryPixels,
      epipolarLines,
      parameters,
      output,
      embeddingWidth,
      maximumSteps,
      minimumRunnerUpSeparation,
      originalImageGrids
    } = this.plan;
    const views = {...getInputViews(this.plan), ...getOutputViews(output)};
    if (queryPixels.length === 0) {
      validateGraphViewsBelongToGraph(id, graph, Object.values(views));
    }
    // Empty views declare no search bindings, so they do not need a backing row.
    validateGraphChunkBindingRanges(
      graph,
      id,
      Object.fromEntries(Object.entries(views).filter(([, view]) => view?.length !== 0))
    );
    const nodes: GPUCommandNode<Parameters>[] = [];
    if (queryPixels.length > 0) {
      validateMaximumCount(
        id,
        'embeddingWidth and maximumSteps workgroup storage bytes',
        (embeddingWidth + 2 * maximumSteps) * Float32Array.BYTES_PER_ELEMENT,
        graph.device.limits.maxComputeWorkgroupStorageSize,
        'maxComputeWorkgroupStorageSize'
      );
      const matchOutputs = [
        getWGSLKernelBinding('matchOutput', output.matches, 'read_write'),
        getWGSLKernelBinding('matchStatusOutput', output.matchStatus, 'read_write')
      ];
      nodes.push(
        createWGSLKernelNode(graph, {
          id: `${id}-search`,
          operation: OPERATION,
          invocationCount: queryPixels.length * EPIPOLAR_SEARCH_WORKGROUP_SIZE,
          workgroupSize: EPIPOLAR_SEARCH_WORKGROUP_SIZE,
          guardIndex: false,
          bindings: [
            getWGSLKernelBinding('queryPixels', queryPixels),
            epipolarLines
              ? getWGSLKernelBinding('epipolarLines', epipolarLines)
              : getWGSLKernelBinding('parameters', parameters),
            getWGSLKernelBinding('embeddingsA', viewA.patchEmbeddings),
            getWGSLKernelBinding('embeddingsB', viewB.patchEmbeddings),
            ...(viewA.patchValidity
              ? [getWGSLKernelBinding('patchValidityA', viewA.patchValidity)]
              : []),
            ...(viewB.patchValidity
              ? [getWGSLKernelBinding('patchValidityB', viewB.patchValidity)]
              : []),
            ...matchOutputs
          ],
          declarations: getEpipolarFeatureSearchWGSL(
            viewA,
            viewB,
            embeddingWidth,
            maximumSteps,
            minimumRunnerUpSeparation,
            Boolean(epipolarLines),
            originalImageGrids,
            parameters.length === EPIPOLAR_FEATURE_SEARCH_CALIBRATED_PARAMETER_LENGTH
          ),
          body: getEpipolarFeatureSearchBody(Boolean(epipolarLines))
        })
      );
      if (epipolarLines) {
        nodes.push(
          createWGSLKernelNode(graph, {
            id: `${id}-classify-line-matches`,
            operation: OPERATION,
            invocationCount: queryPixels.length,
            bindings: [getWGSLKernelBinding('parameters', parameters), ...matchOutputs],
            ...EPIPOLAR_LINE_CLASSIFICATION_WGSL
          })
        );
      }
    }
    nodes.push(
      createFillNode(graph, {
        id: `${id}-publish-approximation`,
        operation: OPERATION,
        view: output.status.approximation,
        type: 'u32',
        value: '1u'
      })
    );
    return nodes;
  }
}

function resolveEpipolarFeatureSearchProps(props: GPUEpipolarFeatureSearchProps) {
  const fields = captureConstructionFields(props, [
    'id',
    'spatialContext',
    'viewA',
    'viewB',
    'embeddingWidth',
    'maximumSteps',
    'minimumRunnerUpSeparation',
    'queryPixels',
    'epipolarLines',
    'originalImageGrids',
    'parameters',
    'output'
  ]);
  const id = fields.id ?? EPIPOLAR_FEATURE_SEARCH_ID;
  const {embeddingWidth, queryPixels, epipolarLines, parameters} = fields;
  const maximumSteps = fields.maximumSteps ?? DEFAULT_EPIPOLAR_SEARCH_STEPS;
  const spatialContext = resolveGPUSpatialContext(`${id} spatialContext`, fields.spatialContext, {
    coordinateSpaces: ['planar'],
    metrics: ['native'],
    units: ['native']
  });
  validateRequirement(
    id,
    spatialContext.frame === undefined,
    'spatialContext.frame must be absent for image pixel coordinates'
  );
  validateCapacity(id, 'embeddingWidth', embeddingWidth, 1, MAXIMUM_EPIPOLAR_EMBEDDING_WIDTH);
  validateCapacity(id, 'maximumSteps', maximumSteps, 2, MAXIMUM_EPIPOLAR_SEARCH_STEPS);
  const viewA = captureFeatureGrid(id, 'viewA', fields.viewA, embeddingWidth);
  const viewB = captureFeatureGrid(id, 'viewB', fields.viewB, embeddingWidth);
  const minimumRunnerUpSeparation = fields.minimumRunnerUpSeparation ?? viewB.patchSize;
  validateFiniteNumber(
    id,
    'minimumRunnerUpSeparation',
    minimumRunnerUpSeparation,
    0,
    MAXIMUM_EPIPOLAR_RUNNER_UP_SEPARATION
  );
  validatePort(id, 'queryPixels', queryPixels, 'float32x2');
  validateCapacity(id, 'queryPixels.length', queryPixels.length, 0, MAXIMUM_EPIPOLAR_QUERY_COUNT);
  if (epipolarLines !== undefined) {
    validatePort(id, 'epipolarLines', epipolarLines, 'float32x3', queryPixels.length);
  }
  const originalImageGrids = fields.originalImageGrids;
  let originalGrids: GPUEpipolarFeatureSearchProps['originalImageGrids'];
  if (originalImageGrids !== undefined) {
    validateRequirement(
      id,
      epipolarLines !== undefined,
      'originalImageGrids requires epipolarLines'
    );
    validateRequirement(
      id,
      originalImageGrids !== null && typeof originalImageGrids === 'object',
      'originalImageGrids must supply viewA and viewB image sizes'
    );
    originalGrids = {
      viewA: captureOriginalImageSize(id, 'originalImageGrids.viewA', originalImageGrids.viewA),
      viewB: captureOriginalImageSize(id, 'originalImageGrids.viewB', originalImageGrids.viewB)
    };
  }
  validatePort(
    id,
    'parameters',
    parameters,
    'float32',
    epipolarLines
      ? EPIPOLAR_FEATURE_SEARCH_LINE_PARAMETER_LENGTH
      : parameters?.length === EPIPOLAR_FEATURE_SEARCH_CALIBRATED_PARAMETER_LENGTH
        ? EPIPOLAR_FEATURE_SEARCH_CALIBRATED_PARAMETER_LENGTH
        : EPIPOLAR_FEATURE_SEARCH_PARAMETER_LENGTH
  );

  validateRequirement(
    id,
    Boolean(fields.output) && typeof fields.output === 'object',
    'output must supply matches, matchStatus and status.approximation'
  );
  const {matches, matchStatus, status} = captureConstructionFields(fields.output, [
    'matches',
    'matchStatus',
    'status'
  ]);
  validateRequirement(
    id,
    Boolean(status) && typeof status === 'object',
    'output.status must supply approximation'
  );
  const output = {
    matches,
    matchStatus,
    status: captureWritableStatusFields(id, status, ['approximation'])
  };
  validatePort(id, 'output.matches', matches, 'float32x4', queryPixels.length);
  validatePort(id, 'output.matchStatus', matchStatus, 'uint32', queryPixels.length);
  validatePort(id, 'output.status.approximation', output.status.approximation, 'uint32', 1);

  const plan = {
    id,
    viewA,
    viewB,
    queryPixels,
    epipolarLines,
    parameters,
    output,
    embeddingWidth,
    maximumSteps,
    minimumRunnerUpSeparation,
    originalImageGrids: originalGrids
  };
  const outputViews = getOutputViews(output);
  validateDisjointWritableViews(id, outputViews, {separateDispatches: true});
  if (queryPixels.length > 0) {
    validateDisjointWritableViews(
      id,
      {'output.matches': matches, 'output.matchStatus': matchStatus},
      {strictAlignedBindings: true}
    );
  }
  validateGraphOutputsDisjointFromInputs(id, outputViews, getInputViews(plan));
  return plan;
}

function captureOriginalImageSize(id: string, name: string, supplied: ImageSize): ImageSize {
  validateRequirement(
    id,
    supplied != null && typeof supplied === 'object',
    `${name} must supply width and height`
  );
  const size = captureConstructionFields(supplied, ['width', 'height']);
  validateCapacity(id, `${name}.width`, size.width, 1, MAXIMUM_EPIPOLAR_IMAGE_AXIS);
  validateCapacity(id, `${name}.height`, size.height, 1, MAXIMUM_EPIPOLAR_IMAGE_AXIS);
  return size;
}

function captureFeatureGrid(
  id: string,
  name: string,
  supplied: GPUEpipolarFeatureSearchGrid,
  embeddingWidth: number
): GPUEpipolarFeatureSearchGrid {
  validateRequirement(
    id,
    Boolean(supplied) && typeof supplied === 'object',
    `${name} must supply width, height, patchSize and patchEmbeddings`
  );
  const grid = captureConstructionFields(supplied, [
    'width',
    'height',
    'patchSize',
    'patchEmbeddings',
    'patchValidity'
  ]);
  const {width, height, patchSize, patchEmbeddings, patchValidity} = grid;
  validateCapacity(id, `${name}.width`, width, 1, MAXIMUM_EPIPOLAR_IMAGE_AXIS);
  validateCapacity(id, `${name}.height`, height, 1, MAXIMUM_EPIPOLAR_IMAGE_AXIS);
  validateCapacity(id, `${name}.patchSize`, patchSize, 1, Math.min(width, height));
  validateRequirement(id, width % patchSize === 0, `${name}.width must be divisible by patchSize`);
  validateRequirement(
    id,
    height % patchSize === 0,
    `${name}.height must be divisible by patchSize`
  );
  const patchCount = (width / patchSize) * (height / patchSize);
  const wordCount = patchCount * embeddingWidth;
  validateCapacity(
    id,
    `${name}.patchEmbeddings.length`,
    wordCount,
    1,
    MAXIMUM_EPIPOLAR_FEATURE_WORD_COUNT
  );
  validatePort(id, `${name}.patchEmbeddings`, patchEmbeddings, 'float32', wordCount);
  if (patchValidity !== undefined) {
    validatePort(id, `${name}.patchValidity`, patchValidity, 'uint32', patchCount);
  }
  return grid;
}

function validatePort<
  Format extends 'float32' | 'float32x2' | 'float32x3' | 'float32x4' | 'uint32'
>(id: string, name: string, view: GraphDataView<Format>, format: Format, length?: number): void {
  validateSinglePackedView(view, [format], {id, contributor: OPERATION}, name);
  if (length !== undefined) validateViewLength(id, name, view, length);
  validateRequirement(
    id,
    (view.buffer.usage & Buffer.STORAGE) !== 0,
    `${name} buffer usage must include Buffer.STORAGE`
  );
}

function getInputViews({
  viewA,
  viewB,
  queryPixels,
  epipolarLines,
  parameters
}: Pick<
  GPUEpipolarFeatureSearchProps,
  'viewA' | 'viewB' | 'queryPixels' | 'epipolarLines' | 'parameters'
>) {
  return {
    'viewA.patchEmbeddings': viewA.patchEmbeddings,
    'viewA.patchValidity': viewA.patchValidity,
    'viewB.patchEmbeddings': viewB.patchEmbeddings,
    'viewB.patchValidity': viewB.patchValidity,
    queryPixels,
    epipolarLines,
    parameters
  };
}

function getOutputViews(output: GPUEpipolarFeatureSearchOutput) {
  return {
    'output.matches': output.matches,
    'output.matchStatus': output.matchStatus,
    'output.status.approximation': output.status.approximation
  };
}
