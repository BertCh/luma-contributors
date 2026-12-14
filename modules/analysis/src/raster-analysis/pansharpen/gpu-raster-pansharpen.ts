// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUReduction} from '@luma.gl/graph/gpu-primitives';
import {
  type GPURasterBand,
  type GPURasterBufferBand,
  type GPURasterMetadata
} from '@luma.gl/graph/gpu-raster';
import type {GPUStatusScalar} from '../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGraphViewsBelongToGraph,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {getAutomaticWGSLKernelWorkgroupSize} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  getRasterAlgebraInputBindingViews,
  getRasterAlgebraInputNodes,
  validateRasterAlgebraInput
} from '../raster-algebra/raster-algebra-input';
import {
  getRasterBandViews,
  snapshotRasterBand,
  validateRasterBandBelongsToGraph,
  validateRasterBuffersDistinct,
  validateRasterGrid,
  validateRasterTextureBand
} from '../raster-band-utils';
import {snapshotRasterGrid} from '../raster-grid/raster-construction-snapshot';
import {validateRasterStorageBindings} from '../raster-grid/raster-storage-preflight';
import {
  createPansharpenIntegerCalibrationNodes,
  needsPansharpenIntegerCentering
} from './pansharpen-calibration';
import {
  createPansharpenBandOutputNodes,
  createPansharpenFusionNode,
  createPansharpenGramSchmidtNodes,
  createPansharpenHighPassNode,
  createPansharpenSpectra
} from './pansharpen-kernels';
import {createPansharpenMetricsNodes} from './pansharpen-metrics-kernels';
import {
  GPU_RASTER_PANSHARPEN_PARAMETER_LENGTH,
  RASTER_PANSHARPEN_ID,
  validatePansharpenBandIds,
  type GPURasterPansharpenMethod
} from './pansharpen-parameters';
import {getPansharpenQualityWindowCount} from './pansharpen-quality-kernels';
import {
  getPansharpenReductionGroupCount,
  getPansharpenReductionPassCount,
  PANSHARPEN_GRAM_SCHMIDT_STATE_WORDS,
  PANSHARPEN_METRICS_STATE_WORDS,
  PANSHARPEN_QUALITY_STATE_WORDS,
  PANSHARPEN_REDUCTION_WIDTH
} from './pansharpen-reductions';

/** Keeps all moment counts exactly representable as float32. */
const MAXIMUM_PANSHARPEN_CELL_COUNT = 2 ** 24;
/** Bounds each high-pass invocation to at most 289 neighbors. */
const MAXIMUM_PANSHARPEN_BOX_FILTER_SIZE = 17;
/** A packed spectrum contains four float32 components. */
const PANSHARPEN_SPECTRUM_BYTE_LENGTH = 16;
/** Published raster conversion dispatches 8 by 8 cells per workgroup. */
const PANSHARPEN_STENCIL_TILE_SIZE = 8;
/** Published GPUReduction uses 256 lanes and declares three 32-bit workgroup arrays. */
const PANSHARPEN_COUNT_REDUCTION_WIDTH = 256;
const PANSHARPEN_COUNT_WORKGROUP_BYTES = PANSHARPEN_COUNT_REDUCTION_WIDTH * 3 * 4;
/** The largest state structs occupy 96 and 64 bytes per reduction lane respectively. */
const PANSHARPEN_GRAM_SCHMIDT_WORKGROUP_BYTES = PANSHARPEN_REDUCTION_WIDTH * 96;
const PANSHARPEN_METRICS_WORKGROUP_BYTES = PANSHARPEN_REDUCTION_WIDTH * 64;

/** Optional full-reference quality evaluation over the intersection of complete spectral pairs. */
export type GPURasterPansharpenMetricsOutput = {
  /** Per-band RMSE (population divisor), in multispectral input order. */
  rmse: GraphDataView<'float32'>;
  /** Per-band Wang–Bovik UIQI averaged over nonempty sliding windows. */
  uiqi: GraphDataView<'float32'>;
  /** One float32, unweighted mean of the per-band UIQI. */
  meanUiqi: GraphDataView<'float32'>;
  /** One float32, mean spectral angle in degrees, excluding pairs with a zero spectrum. */
  meanSpectralAngle: GraphDataView<'float32'>;
  /** One float32, Wald ERGAS. A zero reference mean with nonzero error makes ERGAS undefined. */
  ergas: GraphDataView<'float32'>;
  /** Optional one-row mean block quaternion Q4. Requires four multispectral bands. */
  q4?: GraphDataView<'float32'>;
  status: {
    /** One uint32, number of jointly valid fused and reference spectral pairs. */
    validCount: GPUStatusScalar;
    /** One uint32, number of spectral pairs with two nonzero spectra. */
    spectralAngleValidCount: GPUStatusScalar;
  };
};

/** Caller-owned output raster and optional quality measures. */
export type GPURasterPansharpenOutput = {
  /** One packed calibrated float32 raster per input band, preserving its position in the list. */
  bands: readonly GraphDataView<'float32'>[];
  /** One uint32 flag per grid cell, shared by all output bands. Invalid values are quiet NaN. */
  validity: GraphDataView<'uint32'>;
  status: {
    /** One uint32, number of valid fused cells. */
    validCount: GPUStatusScalar;
  };
  /** Supply together with reference. Undefined metrics are written as quiet NaN. */
  metrics?: GPURasterPansharpenMetricsOutput;
};

export type GPURasterPansharpenProps = {
  id?: string;
  /** Common grid of the PAN, already-resampled MS, fused result and optional reference. */
  grid: GPURasterMetadata;
  panchromatic: GPURasterBand;
  /** Two to four named bands already resampled to the PAN grid, in output order. */
  multispectral: readonly GPURasterBand[];
  /** Optional reference on the same grid and with the same band IDs and order. */
  reference?: readonly GPURasterBand[];
  method: GPURasterPansharpenMethod;
  /** Odd HPF box side in [1, 17] pixels. Defaults to 3. Only applicable to the HPF method. */
  boxFilterSize?: number;
  /** Six packed float32 values from getGPURasterPansharpenParameterValues. */
  parameters: GraphDataView<'float32'>;
  output: GPURasterPansharpenOutput;
};

/**
 * Fuse co-registered PAN and MS rasters in calibrated units, preserving the common grid affine.
 * Fusion uses complete spectra and a valid PAN center. HPF averages only valid PAN neighbors
 * within the clipped box. Brovey preserves the input spectrum when the weighted numerator
 * is zero or within four float32 epsilons of cancellation. GS mode 1
 * matches PAN mean and standard deviation to the simulated intensity and injects detail in
 * proportion to each band's covariance with intensity. Zero PAN or intensity variance leaves the
 * input spectrum unchanged. Overflowed fusion arithmetic invalidates the affected result.
 * Brovey requires a finite float32 PAN-to-intensity ratio. With positive PAN variance, GS
 * invalidates the supported cells if nonzero simulated intensity contrast produces a centered
 * sum of squares below the normal float32 range.
 *
 * Quality is computed on complete valid pairs with the same grid and band order. UIQI averages
 * nonempty stride-one 8 × 8 windows, reducing each axis if the raster is smaller. Q4 averages
 * nonempty 32 × 32 blocks, clipping blocks at the right and bottom edges. Each window or block
 * has equal weight in its average. A coincident zero denominator in the
 * luminance or contrast factors uses a neutral factor of one. An exactly matched zero-mean band
 * contributes zero to ERGAS. Empty support or arithmetic overflow yields NaN for affected metrics.
 *
 * Per-frame: raster/validity contents and parameter view contents (bandWeights, injectionGain and
 * resolutionRatio). Compile-time: method, grid, ordered band IDs, storage/calibration/validity
 * layout, boxFilterSize, reference presence and output bindings. Uses single packed buffer views
 * or single raster texture views, at most 2^24 cells and two to four bands. Scratch must fit
 * device storage binding limits. The contributor performs linear fusion and moment reductions
 * plus one bounded stencil in HPF. No resampling occurs here.
 */
export class GPURasterPansharpen implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  private readonly props: Readonly<GPURasterPansharpenProps>;
  private readonly cellCount: number;
  private readonly boxFilterSize: number;
  private readonly outputViews: readonly GraphDataView[];

  constructor(props: GPURasterPansharpenProps) {
    const captured = captureConstructionFields(props, [
      'id',
      'grid',
      'panchromatic',
      'multispectral',
      'reference',
      'method',
      'boxFilterSize',
      'parameters',
      'output'
    ]);
    const id = captured.id ?? RASTER_PANSHARPEN_ID;
    this.id = id;
    validateRequirement(
      id,
      Array.isArray(captured.multispectral),
      'multispectral must be an ordered band array'
    );
    validateRequirement(
      id,
      captured.reference === undefined || Array.isArray(captured.reference),
      'reference must be an ordered band array when supplied'
    );
    validateRequirement(
      id,
      captured.output !== undefined && captured.output !== null,
      'output must supply bands, validity and status'
    );
    validateRequirement(id, captured.grid != null, 'grid must supply raster metadata');
    const gridFields = captureConstructionFields(captured.grid, [
      'width',
      'height',
      'affine',
      'pixelInterpretation',
      'coordinateReferenceSystem',
      'level',
      'levelZeroOrigin'
    ]);
    validateRequirement(
      id,
      Array.isArray(gridFields.affine),
      'grid.affine must contain six finite coefficients'
    );
    validateRequirement(
      id,
      gridFields.levelZeroOrigin === undefined || Array.isArray(gridFields.levelZeroOrigin),
      'grid.levelZeroOrigin must contain two finite coordinates'
    );
    const grid = snapshotRasterGrid(gridFields);
    const panchromatic = snapshotRasterBand(captured.panchromatic);
    const multispectral = captured.multispectral.map(band => snapshotRasterBand(band));
    const reference = captured.reference?.map(band => snapshotRasterBand(band));
    const outer = captureConstructionFields(captured.output, [
      'bands',
      'validity',
      'status',
      'metrics'
    ]);
    validateRequirement(
      id,
      Array.isArray(outer.bands),
      'output.bands must be an ordered array of views'
    );
    validateRequirement(id, outer.status != null, 'output.status must supply validCount');
    const metricViews =
      outer.metrics &&
      captureConstructionFields(outer.metrics, [
        'rmse',
        'uiqi',
        'meanUiqi',
        'meanSpectralAngle',
        'ergas',
        'q4',
        'status'
      ]);
    validateRequirement(
      id,
      !metricViews || metricViews.status != null,
      'output.metrics.status must supply validCount and spectralAngleValidCount'
    );
    const metrics = metricViews && {
      ...metricViews,
      status: captureWritableStatusFields(
        id,
        metricViews.status,
        ['validCount', 'spectralAngleValidCount'],
        'output.metrics.status'
      )
    };
    const output = {
      ...outer,
      bands: [...outer.bands],
      status: captureWritableStatusFields(id, outer.status, ['validCount']),
      metrics
    };
    this.props = {...captured, grid, panchromatic, multispectral, reference, output};
    const {method, parameters} = captured;
    const cellCount = validateRasterGrid(id, grid);
    this.cellCount = cellCount;
    validateCapacity(id, 'grid cells', cellCount, 1, MAXIMUM_PANSHARPEN_CELL_COUNT);
    const [columnX, rowX, , columnY, rowY] = grid.affine;
    const determinant = columnX * rowY - rowX * columnY;
    validateRequirement(
      id,
      Number.isFinite(determinant) && determinant !== 0,
      'grid.affine must be invertible (finite nonzero determinant)'
    );
    if (grid.level !== undefined)
      validateCapacity(id, 'grid.level', grid.level, 0, Number.MAX_SAFE_INTEGER);
    validateRequirement(
      id,
      grid.levelZeroOrigin === undefined ||
        (grid.levelZeroOrigin.length === 2 && grid.levelZeroOrigin.every(Number.isFinite)),
      'grid.levelZeroOrigin must contain two finite coordinates'
    );
    validateRequirement(
      id,
      grid.pixelInterpretation === 'area' || grid.pixelInterpretation === 'point',
      'grid.pixelInterpretation must be area or point'
    );
    validateRequirement(
      id,
      ['brovey', 'fast-ihs', 'gram-schmidt', 'hpf'].includes(method),
      'method must be brovey, fast-ihs, gram-schmidt or hpf'
    );
    this.boxFilterSize = captured.boxFilterSize ?? 3;
    validateRequirement(
      id,
      method === 'hpf' || captured.boxFilterSize === undefined,
      'boxFilterSize is only supported for method hpf'
    );
    validateCapacity(
      id,
      'boxFilterSize',
      this.boxFilterSize,
      1,
      MAXIMUM_PANSHARPEN_BOX_FILTER_SIZE
    );
    validateRequirement(id, this.boxFilterSize % 2 === 1, 'boxFilterSize must be odd');
    validatePansharpenBandIds(
      id,
      'multispectral',
      multispectral.map(band => band.id)
    );
    const bandCount = multispectral.length;
    validateRequirement(
      id,
      Boolean(reference) === Boolean(metrics),
      'reference and output.metrics must be supplied together'
    );
    if (reference) {
      validateRequirement(
        id,
        reference.length === bandCount &&
          reference.every((band, index) => band.id === multispectral[index].id),
        'reference must have the same band IDs in the same order as multispectral'
      );
    }
    validateRequirement(
      id,
      output.bands.length === bandCount,
      'output.bands must have one view per multispectral band'
    );
    validateRequirement(
      id,
      !metrics?.q4 || bandCount === 4,
      'output.metrics.q4 requires exactly four multispectral bands'
    );
    validatePansharpenView(
      id,
      'parameters',
      parameters,
      'float32',
      GPU_RASTER_PANSHARPEN_PARAMETER_LENGTH
    );

    const inputs: [string, GPURasterBand][] = [
      ['panchromatic', panchromatic],
      ...multispectral.map((band, index): [string, GPURasterBand] => [
        `multispectral[${index}]`,
        band
      ]),
      ...(reference ?? []).map((band, index): [string, GPURasterBand] => [
        `reference[${index}]`,
        band
      ])
    ];
    for (const [name, band] of inputs) {
      validateRasterAlgebraInput(id, name, band, grid, cellCount);
      validateRasterTextureBand(`${id} ${name}`, band, grid);
    }
    const outputViews: GraphDataView[] = [];
    for (const [index, band] of output.bands.entries()) {
      outputViews.push(
        validatePansharpenView(id, `output.bands[${index}]`, band, 'float32', cellCount)
      );
    }
    outputViews.push(
      validatePansharpenView(id, 'output.validity', output.validity, 'uint32', cellCount),
      validatePansharpenView(id, 'output.status.validCount', output.status.validCount, 'uint32', 1)
    );
    if (metrics) {
      for (const name of [
        'rmse',
        'uiqi',
        'meanUiqi',
        'meanSpectralAngle',
        'ergas',
        'q4'
      ] as const) {
        if (name === 'q4' && metrics.q4 === undefined) continue;
        const length = name === 'rmse' || name === 'uiqi' ? bandCount : 1;
        outputViews.push(
          validatePansharpenView(id, `output.metrics.${name}`, metrics[name], 'float32', length)
        );
      }
      for (const name of ['validCount', 'spectralAngleValidCount'] as const) {
        outputViews.push(
          validatePansharpenView(
            id,
            `output.metrics.status.${name}`,
            metrics.status[name],
            'uint32',
            1
          )
        );
      }
    }
    this.outputViews = outputViews;
    validateRasterBuffersDistinct(id, outputViews, [
      parameters,
      ...inputs.flatMap(([, band]) => getRasterBandViews(band))
    ]);
    const reductionPassCount = getPansharpenReductionPassCount(cellCount);
    // At most two conversions per input, two fusion nodes plus band publication, and one
    // upstream exact count reduction. The count primitive reduces at width 256 plus publication.
    this.estimatedCommandNodeCount =
      inputs.length * 2 +
      2 +
      bandCount +
      reductionPassCount +
      1 +
      (method === 'gram-schmidt' ? reductionPassCount : Number(method === 'hpf')) +
      (metrics
        ? 1 +
          reductionPassCount +
          getPansharpenReductionPassCount(
            getPansharpenQualityWindowCount(grid.width, grid.height)
          ) +
          2
        : 0);
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props, cellCount, boxFilterSize} = this;
    const {grid, panchromatic, multispectral, reference, method, parameters, output} = props;
    const inputBands = [panchromatic, ...multispectral, ...(reference ?? [])];
    const groupCount = getPansharpenReductionGroupCount(cellCount);
    validateGraphViewsBelongToGraph(id, graph, [parameters, ...this.outputViews]);
    for (const band of inputBands) validateRasterBandBelongsToGraph(id, graph, band, []);
    const limits = graph.device.limits;
    const bandCount = multispectral.length;
    const metrics = output.metrics;
    const peakStorageBindings = Math.max(
      bandCount + 1,
      method === 'brovey' || method === 'fast-ihs' ? 5 : 6,
      metrics ? (metrics.q4 ? 8 : 7) : 0
    );
    validateRequirement(
      id,
      peakStorageBindings <= limits.maxStorageBuffersPerShaderStage,
      `selected route needs ${peakStorageBindings} storage buffers per shader stage (maxStorageBuffersPerShaderStage ${limits.maxStorageBuffersPerShaderStage})`
    );
    validateCapacity(
      id,
      'reduction workgroup size',
      PANSHARPEN_COUNT_REDUCTION_WIDTH,
      1,
      Math.min(limits.maxComputeWorkgroupSizeX, limits.maxComputeInvocationsPerWorkgroup)
    );
    validateCapacity(
      id,
      'workgroup storage bytes',
      Math.max(
        PANSHARPEN_COUNT_WORKGROUP_BYTES,
        method === 'gram-schmidt' ? PANSHARPEN_GRAM_SCHMIDT_WORKGROUP_BYTES : 0,
        metrics ? PANSHARPEN_METRICS_WORKGROUP_BYTES : 0
      ),
      1,
      limits.maxComputeWorkgroupStorageSize
    );
    const largestDispatch = Math.max(
      Math.ceil(cellCount / getAutomaticWGSLKernelWorkgroupSize(cellCount)),
      Math.ceil(cellCount / PANSHARPEN_COUNT_REDUCTION_WIDTH),
      method === 'gram-schmidt' || metrics ? groupCount : 0
    );
    validateCapacity(
      id,
      'dispatch workgroup count',
      largestDispatch,
      1,
      limits.maxComputeWorkgroupsPerDimension ** 3
    );
    if (
      inputBands.some(
        band =>
          !isCanonicalPansharpenBand(band, cellCount) &&
          !(band.storage.kind === 'buffer' && needsPansharpenIntegerCentering(band))
      )
    ) {
      const maximumExtent = PANSHARPEN_STENCIL_TILE_SIZE * limits.maxComputeWorkgroupsPerDimension;
      validateCapacity(
        id,
        'raster conversion workgroup height',
        PANSHARPEN_STENCIL_TILE_SIZE,
        1,
        limits.maxComputeWorkgroupSizeY
      );
      validateCapacity(id, 'grid.width for raster stencil dispatch', grid.width, 1, maximumExtent);
      validateCapacity(
        id,
        'grid.height for raster stencil dispatch',
        grid.height,
        1,
        maximumExtent
      );
    }
    if (inputBands.some(band => band.storage.kind === 'texture')) {
      validateCapacity(
        id,
        'sampled textures per shader stage',
        1,
        1,
        limits.maxSampledTexturesPerShaderStage
      );
    }
    validateRasterStorageBindings(
      graph,
      id,
      [
        parameters,
        ...this.outputViews,
        ...inputBands.flatMap(band => getRasterAlgebraInputBindingViews(band, cellCount))
      ],
      {
        'canonical raster plane': cellCount * 4,
        'packed spectra': cellCount * PANSHARPEN_SPECTRUM_BYTE_LENGTH,
        ...(method === 'gram-schmidt'
          ? {'Gram–Schmidt tile moments': groupCount * PANSHARPEN_GRAM_SCHMIDT_STATE_WORDS * 4}
          : {}),
        ...(metrics
          ? {
              'metrics tile moments': groupCount * PANSHARPEN_METRICS_STATE_WORDS * 4,
              'quality window moments':
                getPansharpenReductionGroupCount(
                  getPansharpenQualityWindowCount(grid.width, grid.height)
                ) *
                PANSHARPEN_QUALITY_STATE_WORDS *
                4,
              'combined metrics state':
                (PANSHARPEN_METRICS_STATE_WORDS + PANSHARPEN_QUALITY_STATE_WORDS) * 4
            }
          : {})
      }
    );

    const nodes: GPUCommandNode<Parameters>[] = [];
    const prepareBand = (name: string, band: GPURasterBand): GraphDataView<'float32'> => {
      if (isCanonicalPansharpenBand(band, cellCount)) return band.storage.values;
      const prepared = needsPansharpenIntegerCentering(band)
        ? createPansharpenIntegerCalibrationNodes(graph, `${id}-${name}`, band, cellCount)
        : getRasterAlgebraInputNodes(graph, `${id}-${name}`, band, grid);
      nodes.push(...prepared.nodes);
      return prepared.values;
    };
    const pan = prepareBand('pan', panchromatic);
    const {spectra, node: packNode} = createPansharpenSpectra(
      graph,
      `${id}-multispectral`,
      cellCount,
      multispectral.map((band, index) => prepareBand(`band-${index}`, band))
    );
    nodes.push(packNode);
    let gramSchmidtMoments: GraphDataView<'uint32'> | undefined;
    let highPassPan: GraphDataView<'float32'> | undefined;
    if (method === 'gram-schmidt') {
      const moments = createPansharpenGramSchmidtNodes(
        graph,
        id,
        cellCount,
        bandCount,
        spectra,
        pan,
        parameters
      );
      nodes.push(...moments.nodes);
      gramSchmidtMoments = moments.result;
    } else if (method === 'hpf') {
      const {node, residual} = createPansharpenHighPassNode(
        graph,
        id,
        grid.width,
        grid.height,
        boxFilterSize,
        pan
      );
      highPassPan = residual;
      nodes.push(node);
    }
    const fused = createTransientView(graph, `${id}-fused-spectra`, 'float32x4', cellCount);
    nodes.push(
      createPansharpenFusionNode(graph, {
        id,
        method,
        cellCount,
        bandCount,
        spectra,
        pan,
        parameters,
        gramSchmidtMoments,
        highPassPan,
        fused,
        validity: output.validity
      }),
      ...createPansharpenBandOutputNodes(graph, id, cellCount, fused, output.bands),
      ...new GPUReduction({
        id: `${id}-valid-count`,
        input: output.validity,
        output: output.status.validCount,
        operation: 'sum'
      }).getCommandNodes(graph)
    );
    if (reference && output.metrics) {
      const prepared = createPansharpenSpectra(
        graph,
        `${id}-reference`,
        cellCount,
        reference.map((band, index) => prepareBand(`reference-${index}`, band))
      );
      nodes.push(
        prepared.node,
        ...createPansharpenMetricsNodes(
          graph,
          id,
          grid.width,
          grid.height,
          bandCount,
          fused,
          output.validity,
          prepared.spectra,
          parameters,
          output.metrics
        )
      );
    }
    return nodes;
  }
}

function isCanonicalPansharpenBand(
  band: GPURasterBand,
  cellCount: number
): band is GPURasterBufferBand<'float32'> {
  return (
    band.storage.kind === 'buffer' &&
    band.format === 'float32' &&
    band.storage.values.length === cellCount &&
    band.validity === undefined &&
    band.noDataValue === undefined &&
    band.scale === undefined &&
    band.offset === undefined
  );
}

function validatePansharpenView<Format extends 'float32' | 'uint32'>(
  id: string,
  name: string,
  view: GraphDataView<Format> | undefined,
  format: Format,
  length: number
): GraphDataView<Format> {
  validateRequirement(id, view !== undefined, `${name} must be a packed ${format} view`);
  validateSinglePackedView(view!, [format], {id, contributor: RASTER_PANSHARPEN_ID}, name);
  validateViewLength(id, name, view!, length);
  return view!;
}
