// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUGraphDataView as GraphDataView,
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer
} from '@luma.gl/graph/api';
import {GPURaster, type GPURasterBand, type GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  resolveGPUTemporalContext,
  type GPUTemporalContext,
  type GPUTemporalContextSupport
} from '../../analysis-core/contracts/temporal-context';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGraphViewsBelongToGraph,
  validateMaximumCount,
  validateRequirement,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  getRasterBandViews,
  snapshotRasterBand,
  snapshotRasterGrid,
  validateRasterBandBelongsToGraph,
  validateRasterBuffersDistinct,
  validateRasterGrid,
  validateRasterTextureBand
} from '../raster-band-utils';
import {
  requireRasterLength,
  validateRasterExpansionBand,
  validateRasterExpansionPorts
} from '../raster-expansion-utils';
import {validateRasterStorageBindings} from '../raster-grid/raster-storage-preflight';
import {
  createRasterMosaicNodes,
  getMosaicPlan,
  validateMosaicConversionDispatch,
  type RasterMosaicPlan
} from './raster-mosaic-kernels';
import {
  GPU_RASTER_MOSAIC_PARAMETER_LENGTH,
  MAXIMUM_RASTER_MOSAIC_BAND_COUNT,
  MAXIMUM_RASTER_MOSAIC_CELL_COUNT,
  MAXIMUM_RASTER_MOSAIC_SOURCE_COUNT
} from './raster-mosaic-parameters';

/** One scene already sampled on the common target grid. Band order must agree across scenes. */
export type GPURasterMosaicSource = {
  bands: readonly GPURasterBand[];
  /** Nonzero keeps the cell, zero rejects it (for example, a cloud or shadow). */
  mask?: GraphDataView<'uint32'>;
  /** Finite calibrated score, used only with highest-quality. */
  quality?: GPURasterBand;
  /** Optional calibrated distance to an irregular source edge, in pixels. Invalid/negative means zero. */
  edgeDistance?: GPURasterBand;
};

export type GPURasterMosaicRule =
  | {kind: 'first-valid'}
  | {kind: 'highest-quality'}
  | {
      kind: 'closest-date';
      /** Packed date per source, in the same relative ticks as targetDate. */
      dates: GraphDataView<'float32'>;
      temporalContext: GPUTemporalContext;
    }
  | {kind: 'median'};

/** Fit products, all indexed by sourceIndex * bandCount + bandIndex. */
export type GPURasterMosaicBalanceOutput = {
  /** Two words per fit, (gain, offset). Identity when the fit is refused. */
  coefficients: GraphDataView<'float32'>;
  /** Valid pixels in the direct overlap; on the reference row this is its own valid pixel count. */
  overlapCounts: GraphDataView<'uint32'>;
  /** RMS residual of the published transform; zero for the reference, NaN for a refused fit. */
  residual: GraphDataView<'float32'>;
  /** One GPU_RASTER_MOSAIC_FIT_STATUS code per source and band. */
  status: GraphDataView<'uint32'>;
};

/** Caller-owned targets. Only the grid prefix of each band, validity and sourceIndex is written. */
export type GPURasterMosaicOutput = {
  /** One float32 view per band, in the input band order. Invalid cells contain NaN. */
  values: readonly GraphDataView<'float32'>[];
  /** One shared validity view. One means every output band is defined, zero means missing. */
  validity: GraphDataView<'uint32'>;
  /** Crisp winner before blending; for median, the earliest source at either middle first-band rank. */
  sourceIndex: GraphDataView<'uint32'>;
  /** Required exactly when props.balance is present. */
  balance?: GPURasterMosaicBalanceOutput;
};

export type GPURasterMosaicProps = {
  id?: string;
  grid: GPURasterMetadata;
  sources: readonly GPURasterMosaicSource[];
  rule: GPURasterMosaicRule;
  /** Packed float32 settings from getGPURasterMosaicParameterValues. */
  parameters: GraphDataView<'float32'>;
  /** Enable per-band fits to the reference selected in parameters. Default false. */
  balance?: boolean;
  output: GPURasterMosaicOutput;
};

const DATE_SUPPORT = {encodings: ['float32-relative']} satisfies GPUTemporalContextSupport;

/**
 * Composites 1–16 continuous scenes with 1–16 bands each on a common grid. Use
 * GPURasterReprojection or GPURasterTileReprojection to bring each scene to that grid first.
 * Band calibration, validity, footprint and the clear mask all precede compositing. A missing
 * band removes the whole observation, and ties resolve to the lowest source index. Median is
 * componentwise with the mean of the middle pair for even counts; the seam map represents only
 * its first band. An invalid cell has source index 0xffffffff.
 *
 * Within featherWidth of any eligible source edge, feathering normalizes all eligible sources'
 * clamped distance ramps. If their sum is zero, use the crisp result. The crisp sourceIndex
 * is also the seam map for feathered cells. Supply edgeDistance for irregular edges or holes.
 * Relative weights that round or flush to zero at float32 precision contribute nothing, even
 * when multiplication by a very large band value could have produced a normal contribution.
 *
 * Optional balancing uses fixed-order tiled reductions of anchored, power-of-two-scaled float32 moments
 * over directly overlapping observations, then a second tree over the fitted residuals. A
 * refused band uses identity coefficients. Calibrated values whose correction is nonfinite are
 * excluded as whole observations. The reference is identity even when it has no valid pixels.
 * When the gain-times-value product nearly cancels the offset, corrected low bits can depend
 * on whether the GPU evaluates the multiply-add with a single rounding.
 *
 * Per-frame: all borrowed view and texture contents, including footprint bounds, reference
 * source and dates. Compile-time: grid, source/band counts and order, band metadata, rule kind,
 * date context, whether balancing is enabled, and optional bindings. Scratch is graph-owned.
 */
export class GPURasterMosaic implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  private readonly props: GPURasterMosaicProps;
  private readonly plan: RasterMosaicPlan;
  private readonly inputViews: readonly GraphDataView[];
  private readonly outputViews: readonly GraphDataView[];
  private readonly bands: readonly GPURasterBand[];

  constructor(inputProps: GPURasterMosaicProps) {
    const inputSources = inputProps.sources;
    const sourceCount = inputSources.length;
    // Resolve the ID on refusal, or after copying the list so a getter cannot change the snapshot.
    const identity = {
      get id() {
        return inputProps.id ?? 'raster-mosaic';
      },
      contributor: 'GPURasterMosaic'
    };
    validateCapacity(
      identity,
      'sources.length',
      sourceCount,
      1,
      MAXIMUM_RASTER_MOSAIC_SOURCE_COUNT
    );
    const sourceList = Object.freeze(
      Array.from({length: sourceCount}, (_, sourceIndex) => inputSources[sourceIndex])
    );
    const id = identity.id;
    const captured = captureConstructionFields(inputProps, [
      'grid',
      'rule',
      'parameters',
      'balance',
      'output'
    ]);
    this.id = id;
    const grid = snapshotRasterGrid(captured.grid);
    const cellCount = validateRasterGrid(id, grid);
    validateCapacity(id, 'grid cellCount', cellCount, 1, MAXIMUM_RASTER_MOSAIC_CELL_COUNT);
    validateRequirement(
      id,
      grid.pixelInterpretation === 'area' || grid.pixelInterpretation === 'point',
      'grid.pixelInterpretation must be area or point'
    );
    const rule = snapshotRule(captured.rule);
    validateRequirement(
      id,
      ['first-valid', 'highest-quality', 'closest-date', 'median'].includes(rule.kind),
      'rule.kind must be first-valid, highest-quality, closest-date or median'
    );
    if (rule.kind === 'closest-date') {
      validateRequirement(
        id,
        !!rule.temporalContext,
        'rule.temporalContext must declare a relative float32 date axis'
      );
      resolveGPUTemporalContext(`${id} rule.temporalContext`, rule.temporalContext, DATE_SUPPORT);
      validateRasterExpansionPorts(id, {'rule.dates': rule.dates}, {'rule.dates': ['float32']});
      validateViewLength(id, 'rule.dates', rule.dates, sourceList.length);
    }

    const output = snapshotOutput(id, captured.output);
    const bandCount = output.values.length;
    validateCapacity(id, 'output.values.length', bandCount, 1, MAXIMUM_RASTER_MOSAIC_BAND_COUNT);
    validateMaximumCount(
      id,
      'packed cellCount times source count times band count',
      cellCount * sourceList.length * bandCount,
      0xffffffff
    );
    const sources = Object.freeze(
      sourceList.map((source, sourceIndex) =>
        snapshotSource(id, source, sourceIndex, grid, cellCount, bandCount, rule.kind)
      )
    );
    const balance = captured.balance ?? false;
    validateRequirement(id, typeof balance === 'boolean', 'balance must be a boolean');
    validateRequirement(
      id,
      balance === Boolean(output.balance),
      'output.balance must be supplied exactly when balance is enabled'
    );

    validateRasterExpansionPorts(
      id,
      {parameters: captured.parameters, output},
      {
        parameters: ['float32'],
        'output.validity': ['uint32'],
        'output.sourceIndex': ['uint32'],
        ...(output.balance
          ? {
              'output.balance.coefficients': ['float32'],
              'output.balance.overlapCounts': ['uint32'],
              'output.balance.residual': ['float32'],
              'output.balance.status': ['uint32']
            }
          : {})
      }
    );
    requireRasterLength(captured.parameters, GPU_RASTER_MOSAIC_PARAMETER_LENGTH, id, 'parameters');
    requireRasterLength(output.validity, cellCount, id, 'output.validity');
    requireRasterLength(output.sourceIndex, cellCount, id, 'output.sourceIndex');
    for (const [bandIndex, values] of output.values.entries()) {
      const path = `output.values.${bandIndex}`;
      validateRasterExpansionPorts(id, {[path]: values}, {[path]: ['float32']});
      requireRasterLength(values, cellCount, id, path);
    }
    if (output.balance) {
      for (const [name, view] of Object.entries(output.balance)) {
        validateViewLength(
          id,
          `output.balance.${name}`,
          view,
          sources.length * bandCount * (name === 'coefficients' ? 2 : 1)
        );
      }
    }

    this.props = Object.freeze({...captured, grid, sources, rule, balance, output});
    this.bands = sources.flatMap(source => [
      ...source.bands,
      ...(source.quality ? [source.quality] : []),
      ...(source.edgeDistance ? [source.edgeDistance] : [])
    ]);
    this.inputViews = [
      captured.parameters,
      ...(rule.kind === 'closest-date' ? [rule.dates] : []),
      ...sources.flatMap(source => (source.mask ? [source.mask] : [])),
      ...this.bands.flatMap(getRasterBandViews)
    ];
    this.outputViews = [
      ...output.values,
      output.validity,
      output.sourceIndex,
      ...Object.values(output.balance ?? {})
    ];
    validateRasterBuffersDistinct(id, this.outputViews, this.inputViews);

    this.plan = getMosaicPlan(id, this.props, cellCount);
    this.estimatedCommandNodeCount = this.plan.estimatedCommandNodeCount;
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const views = [...this.inputViews, ...this.outputViews];
    validateGraphViewsBelongToGraph(this.id, graph, views);
    for (const band of this.bands) {
      if (band.storage.kind === 'texture')
        validateRasterBandBelongsToGraph(this.id, graph, band, []);
    }
    validateRasterStorageBindings(graph, this.id, views, this.plan.scratchByteLengths);
    validateMosaicConversionDispatch(graph.device, this.id, this.props.grid, this.plan);
    return createRasterMosaicNodes(graph, this.id, this.props, this.plan);
  }
}

function snapshotRule(rule: GPURasterMosaicRule): GPURasterMosaicRule {
  const captured = captureConstructionFields(rule, ['kind']);
  if (captured.kind !== 'closest-date') return Object.freeze({kind: captured.kind});
  // The selected discriminator came from the original accessor exactly once.
  const dates = captureConstructionFields(
    rule as Extract<GPURasterMosaicRule, {kind: 'closest-date'}>,
    ['dates', 'temporalContext']
  );
  if (!dates.temporalContext) return Object.freeze({kind: captured.kind, ...dates});
  const context = captureConstructionFields(dates.temporalContext, [
    'unit',
    'epoch',
    'encoding',
    'axis',
    'timeZone'
  ]);
  const axis = context.axis && snapshotDateAxis(context.axis);
  return Object.freeze({
    kind: captured.kind,
    dates: dates.dates,
    temporalContext: Object.freeze({...context, axis})
  });
}

function snapshotDateAxis(axis: GPUTemporalContext['axis']): GPUTemporalContext['axis'] {
  const {kind} = captureConstructionFields(axis, ['kind']);
  if (kind !== 'regular') return Object.freeze({kind});
  const {step} = captureConstructionFields(
    axis as Extract<GPUTemporalContext['axis'], {kind: 'regular'}>,
    ['step']
  );
  return Object.freeze({
    kind,
    step:
      step && typeof step === 'object'
        ? captureConstructionFields(step, ['calendarUnit', 'interval'])
        : step
  });
}

function snapshotOutput(id: string, input: GPURasterMosaicOutput): GPURasterMosaicOutput {
  const output = captureConstructionFields(input, ['values', 'validity', 'sourceIndex', 'balance']);
  const balance =
    output.balance &&
    captureWritableStatusFields(
      id,
      output.balance,
      ['coefficients', 'overlapCounts', 'residual', 'status'],
      'output.balance'
    );
  return Object.freeze({...output, values: Object.freeze([...output.values]), balance});
}

function snapshotSource(
  id: string,
  input: GPURasterMosaicSource,
  sourceIndex: number,
  grid: GPURasterMetadata,
  cellCount: number,
  bandCount: number,
  rule: GPURasterMosaicRule['kind']
): GPURasterMosaicSource {
  const path = `sources.${sourceIndex}`;
  const source = captureConstructionFields(input, ['bands', 'mask', 'quality', 'edgeDistance']);
  const bands = [...source.bands];
  validateRequirement(
    id,
    bands.length === bandCount,
    `${path}.bands must contain ${bandCount} bands to match output.values`
  );
  validateRequirement(
    id,
    rule !== 'highest-quality' || Boolean(source.quality),
    `${path}.quality must be supplied for the highest-quality rule`
  );
  if (source.mask) {
    validateRasterExpansionPorts(
      id,
      {[`${path}.mask`]: source.mask},
      {[`${path}.mask`]: ['uint32']}
    );
    requireRasterLength(source.mask, cellCount, id, `${path}.mask`);
  }

  function readBand(band: GPURasterBand, name: string): GPURasterBand {
    const snapshot = snapshotRasterBand(band);
    validateRequirement(
      id,
      snapshot.storage.kind === 'buffer' || snapshot.storage.kind === 'texture',
      `${name}.storage.kind must be buffer or texture`
    );
    validateRasterExpansionBand(id, name, snapshot);
    if (snapshot.validity) validateViewLength(id, `${name}.validity`, snapshot.validity, cellCount);
    if (snapshot.storage.kind === 'buffer') {
      validateViewLength(id, `${name}.storage.values`, snapshot.storage.values, cellCount);
      new GPURaster({id: `${id} ${name}`, metadata: grid, bands: [snapshot]});
    } else {
      validateRasterTextureBand(`${id} ${name}`, snapshot, grid);
    }
    for (const [field, value] of [
      ['scale', snapshot.scale],
      ['offset', snapshot.offset]
    ] as const) {
      validateRequirement(
        id,
        value === undefined || Number.isFinite(Math.fround(value)),
        `${name}.${field} must be finite when encoded as float32`
      );
    }
    return Object.freeze(snapshot);
  }
  return Object.freeze({
    ...source,
    bands: Object.freeze(
      bands.map((band, bandIndex) => readBand(band, `${path}.bands.${bandIndex}`))
    ),
    quality:
      rule === 'highest-quality' && source.quality
        ? readBand(source.quality, `${path}.quality`)
        : undefined,
    edgeDistance: source.edgeDistance && readBand(source.edgeDistance, `${path}.edgeDistance`)
  });
}
