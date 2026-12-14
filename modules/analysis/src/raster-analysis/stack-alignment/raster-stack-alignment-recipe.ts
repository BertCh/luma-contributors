// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUReduction} from '@luma.gl/graph/gpu-primitives';
import type {CompiledProjection} from '@luma.gl/graph/gpu-project';
import {
  GPURaster,
  GPURasterCategoricalOverview,
  GPURasterOverview,
  type GPURasterBufferBand,
  type GPURasterMetadata
} from '@luma.gl/graph/gpu-raster';
import {
  addPreparedRecipe,
  registerCommittedRecipeRollback
} from '../../analysis-core/graph-support/prepared-recipe';
import {
  RecipeBuilder,
  type GPURecipeResult
} from '../../analysis-core/graph-support/recipe-builder';
import type {GPURecipeStageStatusPort} from '../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateFiniteNumber,
  validateRequirement,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {GPURasterReprojection} from '../gpu-raster-reprojection';
import type {GPUPolygonRasterizationStatus} from '../polygon-rasterization/gpu-polygon-rasterization';
import {
  getRasterBandViews,
  getRasterBufferBandNodes,
  snapshotRasterGrid,
  validateRasterBuffersDistinct,
  validateRasterReprojectionCRS
} from '../raster-band-utils';
import {
  requireRasterLength,
  validateRasterExpansionBand,
  validateRasterExpansionGraph,
  validateRasterExpansionPorts
} from '../raster-expansion-utils';
import {validateRasterStorageBindings} from '../raster-grid/raster-storage-preflight';
import {GPURasterConservativeRemapping} from '../remote-sensing/gpu-raster-conservative-remapping';
import {
  getStackOverviewPlan,
  getStackRectilinearGrids,
  MAXIMUM_STACK_ALIGNMENT_BAND_COUNT,
  validateStackGrid,
  validateStackProjectionInput,
  type RasterStackOverviewPlan
} from './stack-alignment-parameters';
import {createStackAlignmentPublishNode} from './stack-alignment-kernels';

/** A calibrated float field, an exact native integer label, or an extensive total per source cell. */
export type GPURasterStackAlignmentBand = {
  sourceGrid: GPURasterMetadata;
} & (
  | {
      kind: 'continuous';
      input: GPURasterBufferBand;
      /** Bilinear is the default for continuous bands. */
      method?: 'bilinear';
      inverseProjection?: CompiledProjection;
      cellSizeMode?: never;
    }
  | {
      kind: 'continuous';
      input: GPURasterBufferBand;
      /** Average integrates valid footprint coverage in the grid's coordinate plane. */
      method: 'average';
      cellSizeMode: 'uniform';
      inverseProjection?: never;
    }
  | {
      kind: 'categorical';
      input: GPURasterBufferBand<'sint32' | 'uint32'>;
      /** Mode by default. Use nearest to upsample or explicitly project labels. */
      method?: 'mode' | 'nearest';
      inverseProjection?: CompiledProjection;
      cellSizeMode?: never;
    }
  | {
      kind: 'total';
      input: GPURasterBufferBand;
      method?: never;
      inverseProjection?: never;
      /** Cell overlap is measured in square grid units. */
      cellSizeMode: 'uniform';
    }
);

/** Dense, caller-owned destinations for one band. */
export type GPURasterStackAlignmentBandOutput = {
  /** Destination band ID, defaulting to the source-local ID. Destination IDs must be unique. */
  id?: string;
  /** Float32 for continuous or total, otherwise the input's exact signed or unsigned format. */
  values: GraphDataView<'float32' | 'sint32' | 'uint32'>;
  validity: GraphDataView<'uint32'>;
  status: {
    /** One uint32 row counting final invalid cells, including padding and clipping. */
    invalidCount: GraphDataView<'uint32'>;
  };
};

export type GPURasterStackAlignmentClip = {
  /** Polygon feature rows already rasterized on destinationGrid. UINT32_MAX means outside. */
  zones: GraphDataView<'uint32'>;
  /** Forward the polygon rasterizer's overflow flag to invalidate an incomplete clip. */
  status?: Pick<GPUPolygonRasterizationStatus, 'overflow'>;
};

export type GPURasterStackAlignmentRecipeProps = {
  id?: string;
  destinationGrid: GPURasterMetadata;
  bands: readonly GPURasterStackAlignmentBand[];
  /**
   * Optional borrowed uint32 [left, top, right, bottom) window in destination pixels. Update it
   * per submission. Outside it, write invalid padding. Malformed windows invalidate every cell.
   * Output dimensions, affine and zone indexing still use destinationGrid.
   */
  pixelBounds?: GraphDataView<'uint32'>;
  clip?: GPURasterStackAlignmentClip;
  output: {bands: readonly GPURasterStackAlignmentBandOutput[]};
};

export type GPURasterStackAlignmentRecipeResult = GPURecipeResult<
  {grid: GPURasterMetadata; bands: readonly GPURasterBufferBand[]},
  {
    /** Pre-clip destination coverage for conservative routes, in squared grid units.
     * rowStatus: 0 = valid, 1 = no valid overlap at the remapper's precision, 2 = nonfinite result.
     * Undefined for bilinear, nearest and overview routes.
     */
    remapping: readonly (
      | {coveredArea: GraphDataView<'float32'>; rowStatus: GraphDataView<'uint32'>}
      | undefined
    )[];
  }
> & {
  estimatedCommandNodeCount: number;
  /** Release privately owned reprojection parameters after destroying the compiled graph. */
  destroy(): void;
};

type StackBandPlan = {
  id: string;
  outputId: string;
  sourceGrid: GPURasterMetadata;
  input: GPURasterBufferBand;
  output: GPURasterStackAlignmentBandOutput;
} & (
  | {route: 'average' | 'mode'; overview: RasterStackOverviewPlan}
  | {route: 'bilinear' | 'nearest'; inverseProjection?: CompiledProjection}
  | {route: 'remap'; normalization: 'covered-area' | 'extensive'}
);

// A band uses at most three source/resampling passes, one publication pass, and a packed
// reduction (at most four 256-way levels for uint32-addressable inputs, plus publication).
const STACK_ALIGNMENT_COMMAND_NODE_ALLOWANCE_PER_BAND = 10;

/**
 * Align all bands on one destination grid before compositing. Retain the output grid and the
 * returned canonical buffer bands together. Float no-data is NaN and categorical no-data is
 * all-one bits; validity is authoritative. Bilinear requires every nonzero-weight tap.
 * Measurement bands accept packed float32, uint32 or sint32 source values. Source validity and
 * native nodata are checked before calibration, and resampling publishes calibrated float32.
 * Supply output.bands[].id to distinguish bands with the same source-local ID.
 *
 * Average and mode use aligned integer overviews (each scale 1–8), including partial source
 * footprints. Mode ties choose the smallest native label. Other average grids and totals use
 * planar area overlap on same-CRS axis-aligned grids with matching axis directions. Average and
 * total require cellSizeMode 'uniform' (coordinate-plane area). Conservative edges use exact
 * rational placement or a 2^-32 source-cell fixed-point fraction. Totals
 * are distributed as source-cell totals, so clipping, windowing or reduced coverage can remove
 * mass. Neither mode nor area overlap changes CRS. Supply a compiled destination-to-source
 * projection explicitly for cross-CRS bilinear or categorical nearest. Projected destination
 * positions must keep float32 input error below half a destination pixel on both axes.
 *
 * Overview sums use float32. Keep each footprint's sum of absolute calibrated samples within
 * float32 range to avoid accumulation overflow. Nonfinite results increment invalidCount.
 *
 * Grid metadata, routes, band metadata and view bindings are construction-time
 * declarations. Values, input validity, polygon zone rows and polygon overflow are reread
 * each submission, along with the optional four window edges. The recipe makes no CPU row reads.
 */
export function addRasterStackAlignmentRecipe<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: GPURasterStackAlignmentRecipeProps
): GPURasterStackAlignmentRecipeResult {
  return addPreparedRecipe(graph, props, declareAlignment);
}

function declareAlignment<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  inputProps: GPURasterStackAlignmentRecipeProps
): GPURasterStackAlignmentRecipeResult {
  const props = captureConstructionFields(inputProps, [
    'id',
    'destinationGrid',
    'bands',
    'pixelBounds',
    'clip',
    'output'
  ]);
  const id = props.id ?? 'raster-stack-alignment';
  validateRequirement(id, Array.isArray(props.bands), 'bands must be an array');
  validateRequirement(id, Array.isArray(props.output?.bands), 'output.bands must be an array');
  const cellCount = validateStackGrid(id, 'destinationGrid', props.destinationGrid);
  const destinationGrid = snapshotRasterGrid(props.destinationGrid);
  validateCapacity(id, 'bands.length', props.bands.length, 1, MAXIMUM_STACK_ALIGNMENT_BAND_COUNT);
  validateViewLength(id, 'output.bands', props.output.bands, props.bands.length);
  const estimatedCommandNodeCount =
    props.bands.length * STACK_ALIGNMENT_COMMAND_NODE_ALLOWANCE_PER_BAND;
  validateCommandNodeBudget(id, estimatedCommandNodeCount);
  const {pixelBounds} = props;
  if (pixelBounds !== undefined) {
    validateRasterExpansionPorts(id, {pixelBounds}, {pixelBounds: ['uint32']});
    validateViewLength(id, 'pixelBounds', pixelBounds, 4);
  }

  const clipFields = props.clip && captureConstructionFields(props.clip, ['zones', 'status']);
  const clip = clipFields && {
    zones: clipFields.zones,
    status: clipFields.status && captureConstructionFields(clipFields.status, ['overflow'])
  };
  const stages: GPURecipeStageStatusPort[] = [];
  if (clip) {
    validateRasterExpansionPorts(
      id,
      {clip},
      {'clip.zones': ['uint32'], 'clip.status.overflow': ['uint32']},
      clip.status ? [] : ['clip.status.overflow']
    );
    validateViewLength(id, 'clip.zones', clip.zones, cellCount);
    if (clip.status) {
      validateViewLength(id, 'clip.status.overflow', clip.status.overflow, 1);
      stages.push({stage: 'polygon-clip', status: {overflow: clip.status.overflow}});
    }
  }

  const plans = Array.from(props.bands, (band, bandIndex) =>
    planStackBand(`${id} bands[${bandIndex}]`, band, props.output.bands[bandIndex], destinationGrid)
  );
  validateRequirement(
    id,
    new Set(plans.map(plan => plan.outputId)).size === plans.length,
    'destination band IDs must be unique; set output.bands[].id for repeated source-local IDs'
  );
  const inputViews = [
    ...plans.flatMap(plan => getRasterBandViews(plan.input)),
    ...(pixelBounds ? [pixelBounds] : []),
    ...(clip ? [clip.zones] : []),
    ...(clip?.status ? [clip.status.overflow] : [])
  ];
  const outputViews = plans.flatMap(({output}) => [
    output.values,
    output.validity,
    output.status.invalidCount
  ]);
  validateRasterBuffersDistinct(id, outputViews, inputViews);
  validateRasterExpansionGraph(id, graph, [...inputViews, ...outputViews]);
  validateRasterStorageBindings(graph, id, [...inputViews, ...outputViews], {
    'destination planes': cellCount * Uint32Array.BYTES_PER_ELEMENT,
    'source planes':
      Math.max(...plans.map(({sourceGrid}) => sourceGrid.width * sourceGrid.height)) *
      Uint32Array.BYTES_PER_ELEMENT
  });

  const builder = new RecipeBuilder(graph);
  const reprojections: GPURasterReprojection[] = [];
  const destroy = () => destroyReprojections(reprojections);
  registerCommittedRecipeRollback(graph, destroy);
  const remapping: GPURasterStackAlignmentRecipeResult['intermediates']['remapping'][number][] = [];
  const bands = plans.map((plan, bandIndex): GPURasterBufferBand => {
    const bandId = `${id}-internal-band-${bandIndex}`;
    const aligned = addStackBand(
      builder,
      bandId,
      plan,
      destinationGrid,
      cellCount,
      reprojection => {
        reprojections.push(reprojection);
      }
    );
    remapping.push(aligned.remapping);
    const invalid = createTransientView(graph, `${bandId}-invalid`, 'uint32', cellCount);
    builder.addGlue(
      `${bandId}-publish`,
      createStackAlignmentPublishNode(
        graph,
        `${bandId}-publish`,
        destinationGrid.width,
        cellCount,
        pixelBounds,
        aligned,
        plan.output,
        invalid,
        clip
      )
    );
    builder.add(
      new GPUReduction({
        id: `${bandId}-invalid-count`,
        input: invalid,
        output: plan.output.status.invalidCount,
        operation: 'sum'
      })
    );
    stages.push({
      stage: `band-${bandIndex}-alignment`,
      status: {invalidCount: plan.output.status.invalidCount}
    });
    const values = getDestinationPrefix(graph, plan.output.values, cellCount);
    const validity = getDestinationPrefix(graph, plan.output.validity, cellCount);
    const {outputId} = plan;
    if (values.format === 'uint32') {
      return {
        id: outputId,
        format: 'uint32',
        validity,
        storage: {kind: 'buffer', values: values as GraphDataView<'uint32'>}
      };
    }
    if (values.format === 'sint32') {
      return {
        id: outputId,
        format: 'sint32',
        validity,
        storage: {kind: 'buffer', values: values as GraphDataView<'sint32'>}
      };
    }
    return {
      id: outputId,
      format: 'float32',
      validity,
      storage: {kind: 'buffer', values: values as GraphDataView<'float32'>}
    };
  });
  // Verify the exact views and complete grid handed to the next published raster consumer.
  new GPURaster({id: `${id} destinationGrid`, metadata: destinationGrid, bands});

  return {
    contributors: builder.contributors,
    outputs: {grid: destinationGrid, bands},
    intermediates: {remapping},
    status: {stages},
    estimatedCommandNodeCount,
    destroy
  };
}

function getDestinationPrefix<Format extends 'float32' | 'uint32' | 'sint32', Parameters>(
  graph: GPUCommandGraph<Parameters>,
  view: GraphDataView<Format>,
  length: number
): GraphDataView<Format> {
  return view.length === length
    ? view
    : graph.createDataView(view.buffer, {
        format: view.format,
        length,
        byteOffset: view.byteOffset,
        byteStride: view.byteStride,
        rowByteLength: view.rowByteLength
      });
}

function planStackBand(
  id: string,
  inputBand: GPURasterStackAlignmentBand,
  outputBand: GPURasterStackAlignmentBandOutput,
  destinationGrid: GPURasterMetadata
): StackBandPlan {
  validateRequirement(
    id,
    inputBand && typeof inputBand === 'object',
    'band must declare a kind and input'
  );
  const band = captureConstructionFields(inputBand, [
    'kind',
    'method',
    'sourceGrid',
    'input',
    'inverseProjection',
    'cellSizeMode'
  ]);
  validateRequirement(
    id,
    band.kind === 'continuous' || band.kind === 'categorical' || band.kind === 'total',
    'kind must be continuous, categorical or total'
  );
  validateRequirement(
    id,
    band.input?.storage?.kind === 'buffer',
    'input must be a buffer raster band'
  );
  const sourceCount = validateStackGrid(id, 'sourceGrid', band.sourceGrid);
  const input = {
    ...captureConstructionFields(band.input, [
      'id',
      'format',
      'validity',
      'noDataValue',
      'scale',
      'offset'
    ]),
    storage: {kind: 'buffer', values: band.input.storage.values}
  } as GPURasterBufferBand;
  const sourceGrid = snapshotRasterGrid(band.sourceGrid);
  const categorical = band.kind === 'categorical';
  if (categorical) {
    validateRequirement(
      id,
      input.format === 'uint32' || input.format === 'sint32',
      'input.format must be uint32 or sint32 for kind categorical'
    );
  }
  validateRasterExpansionBand(id, 'input', input);
  validateViewLength(id, 'input.storage.values', input.storage.values, sourceCount);
  if (input.validity) validateViewLength(id, 'input.validity', input.validity, sourceCount);
  if (categorical) {
    validateRequirement(
      id,
      (input.scale ?? 1) === 1 && (input.offset ?? 0) === 0,
      'input.scale and input.offset must be identity (1 and 0) for categorical'
    );
  } else {
    if (input.scale !== undefined) validateFiniteNumber(id, 'input.scale', input.scale);
    if (input.offset !== undefined) validateFiniteNumber(id, 'input.offset', input.offset);
  }
  if (input.noDataValue !== undefined) {
    if (input.format !== 'float32') {
      const signed = input.format === 'sint32';
      validateCapacity(
        id,
        'input.noDataValue',
        input.noDataValue,
        signed ? -0x80000000 : 0,
        signed ? 0x7fffffff : 0xffffffff
      );
    } else if (!Number.isNaN(input.noDataValue)) {
      validateFiniteNumber(id, 'input.noDataValue', input.noDataValue);
    }
  }
  new GPURaster({id: `${id} input`, metadata: sourceGrid, bands: [input]});

  validateRequirement(
    id,
    outputBand && typeof outputBand === 'object',
    'output band must supply values, validity and status'
  );
  const outputFields = captureConstructionFields(outputBand, [
    'id',
    'values',
    'validity',
    'status'
  ]);
  const outputId = outputFields.id === undefined ? input.id : outputFields.id;
  validateRequirement(
    id,
    typeof outputId === 'string' && outputId.length > 0,
    'output.id must be a nonempty string'
  );
  validateRequirement(
    id,
    outputFields.status && typeof outputFields.status === 'object',
    'output.status must contain invalidCount'
  );
  const output = {
    ...outputFields,
    status: captureWritableStatusFields(id, outputFields.status, ['invalidCount'])
  };
  validateRasterExpansionPorts(
    id,
    {output},
    {
      'output.values': [categorical ? input.format : 'float32'],
      'output.validity': ['uint32'],
      'output.status.invalidCount': ['uint32']
    }
  );
  const cellCount = destinationGrid.width * destinationGrid.height;
  requireRasterLength(output.values, cellCount, id, 'output.values');
  requireRasterLength(output.validity, cellCount, id, 'output.validity');
  validateViewLength(id, 'output.status.invalidCount', output.status.invalidCount, 1);

  const defaultMethod = {continuous: 'bilinear', categorical: 'mode', total: undefined} as const;
  const method = band.method === undefined ? defaultMethod[band.kind] : band.method;
  validateRequirement(
    id,
    categorical
      ? method === 'mode' || method === 'nearest'
      : band.kind === 'continuous'
        ? method === 'bilinear' || method === 'average'
        : method === undefined,
    'method must be bilinear or average for continuous, mode or nearest for categorical, and omitted for total'
  );
  const base = {id, outputId, sourceGrid, input, output};
  const areaResampling = method === 'average' || band.kind === 'total';
  validateRequirement(
    id,
    areaResampling ? band.cellSizeMode === 'uniform' : band.cellSizeMode === undefined,
    areaResampling
      ? 'cellSizeMode must explicitly be uniform for average and total (coordinate-plane area)'
      : 'cellSizeMode is supported only for average and total'
  );
  if (method === 'bilinear' || method === 'nearest') {
    validateRequirement(
      id,
      band.inverseProjection === undefined ||
        (band.inverseProjection?.inputFormat === 'float32x2' &&
          typeof band.inverseProjection.getShader === 'function' &&
          typeof band.inverseProjection.packParameters === 'function'),
      'inverseProjection must be a compiled destination-to-source float32x2 projection'
    );
    validateRasterReprojectionCRS(
      id,
      sourceGrid,
      destinationGrid,
      band.inverseProjection !== undefined
    );
    if (band.inverseProjection) validateStackProjectionInput(id, destinationGrid);
    return {...base, route: method, inverseProjection: band.inverseProjection};
  }
  validateRequirement(
    id,
    band.inverseProjection === undefined,
    'inverseProjection is supported only for bilinear and nearest'
  );
  validateRasterReprojectionCRS(id, sourceGrid, destinationGrid, false);
  if (method === 'mode' || method === 'average') {
    const overview = getStackOverviewPlan(sourceGrid, destinationGrid);
    if (overview) return {...base, route: method, overview};
    validateRequirement(
      id,
      method !== 'mode',
      'sourceGrid and destinationGrid must share an aligned overview lattice at integer scales 1 through 8 for mode; use nearest otherwise'
    );
  }
  return {
    ...base,
    route: 'remap',
    normalization: band.kind === 'total' ? 'extensive' : 'covered-area'
  };
}

function addStackBand<Parameters>(
  builder: RecipeBuilder<Parameters>,
  id: string,
  plan: StackBandPlan,
  destinationGrid: GPURasterMetadata,
  destinationCellCount: number,
  registerReprojection: (reprojection: GPURasterReprojection) => void
) {
  const graph = builder.graph;
  const {input, sourceGrid} = plan;
  const overview = 'overview' in plan ? plan.overview : undefined;
  const size = overview ? overview.metadata.width * overview.metadata.height : destinationCellCount;
  const values = createTransientView(graph, `${id}-values`, plan.output.values.format, size);
  const validityOrStatus = createTransientView(graph, `${id}-validity-or-status`, 'uint32', size);
  // Reprojection canonicalizes its own measurements. Convert only here when an overview
  // needs integer samples made float32, or when remapping needs calibrated values and validity.
  const convertMeasurement =
    plan.route === 'remap' || (plan.route === 'average' && input.format !== 'float32');
  const canonical = getRasterBufferBandNodes(
    graph,
    `${id}-calibrate`,
    input,
    sourceGrid,
    convertMeasurement ? 'reuse-canonical' : false
  );
  if (canonical.nodes.length) builder.addGlue(`${id}-calibrate`, canonical.nodes);
  let remapping: GPURasterStackAlignmentRecipeResult['intermediates']['remapping'][number] =
    undefined;
  if (plan.route === 'average') {
    const stage = new GPURasterOverview({
      id: `${id}-average`,
      metadata: sourceGrid,
      scale: plan.overview.scale,
      sourcePixelOrigin: [0, 0],
      input: canonical.band as GPURasterBufferBand<'float32'>,
      output: values as GraphDataView<'float32'>,
      outputValidity: validityOrStatus,
      sum: createTransientView(graph, `${id}-average-sum`, 'float32', size),
      validCount: createTransientView(graph, `${id}-average-valid-count`, 'uint32', size)
    });
    builder.addAdapter(target => stage.addToGraph(target));
  } else if (plan.route === 'mode') {
    const stage = new GPURasterCategoricalOverview({
      id: `${id}-mode`,
      metadata: sourceGrid,
      scale: plan.overview.scale,
      sourcePixelOrigin: [0, 0],
      input: input as GPURasterBufferBand<'uint32' | 'sint32'>,
      policy: 'mode',
      output: values as GraphDataView<'uint32' | 'sint32'>,
      outputValidity: validityOrStatus
    });
    builder.addAdapter(target => stage.addToGraph(target));
  } else if (plan.route === 'remap') {
    const grids = getStackRectilinearGrids(plan.id, sourceGrid, destinationGrid);
    const band = canonical.band as GPURasterBufferBand<'float32'>;
    const coveredArea = createTransientView(graph, `${id}-covered-area`, 'float32', size);
    builder.add(
      new GPURasterConservativeRemapping({
        id: `${id}-remap`,
        ...grids,
        values: band.storage.values,
        mask: band.validity,
        normalization: plan.normalization,
        preserveSmallOverlaps: true,
        output: {values: values as GraphDataView<'float32'>, coveredArea, status: validityOrStatus}
      })
    );
    remapping = {coveredArea, rowStatus: validityOrStatus};
  } else if (plan.route === 'bilinear' || plan.route === 'nearest') {
    const categorical = plan.route === 'nearest';
    const reprojection = new GPURasterReprojection({
      id: `${id}-reproject`,
      input,
      sourceGrid,
      destinationGrid,
      inverseProjection: plan.inverseProjection,
      method: plan.route,
      noDataPolicy: 'propagate',
      output: {
        values: categorical
          ? createTransientView(graph, `${id}-interpolated-float`, 'float32', size)
          : (values as GraphDataView<'float32'>),
        validity: validityOrStatus,
        labels: categorical ? (values as GraphDataView<'uint32' | 'sint32'>) : undefined
      }
    });
    registerReprojection(reprojection);
    builder.add(reprojection);
  }
  return {values, validityOrStatus, overview, remapped: plan.route === 'remap', remapping};
}

function destroyReprojections(reprojections: Iterable<GPURasterReprojection>): void {
  const errors: unknown[] = [];
  for (const reprojection of reprojections) {
    try {
      reprojection.destroy();
    } catch (error) {
      errors.push(error);
    }
  }
  if (errors.length)
    throw new AggregateError(errors, 'Raster stack alignment parameter cleanup failed');
}
