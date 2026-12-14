// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  validateRasterStorageBindings,
  validateRasterBandConversionDispatch
} from './raster-grid/raster-storage-preflight';
import {
  validateCapacity,
  validateRequirement,
  getGraphOutputViews as getRasterPreflightOutputViews
} from '../analysis-core/kernels/gpu-contributor-utils';
import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPURasterBand, GPURasterHaloStage, GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  getRasterBandViews,
  getRasterBufferBandNodes,
  snapshotRasterBand,
  snapshotRasterGrid,
  validateRasterOption,
  validateRasterInputBand,
  canReuseRasterBufferBand,
  validateRasterBandBelongsToGraph
} from './raster-band-utils';
import {createWGSLKernelNode} from '../analysis-core/kernels/wgsl-kernel-nodes';
import {
  requireRasterLength,
  validateRasterExpansionGraph,
  validateRasterExpansionPorts,
  validateRasterExpansionBand,
  validateRasterExpansionViews
} from './raster-expansion-utils';
import {IS_FINITE_VALUE_WGSL} from '../analysis-core/kernels/wgsl-common';
import {captureConstructionFields} from '../analysis-core/kernels/construction-snapshot';

/** Interior quantiles insertion-sort up to (2 radius + 1) squared values in private memory. */
const MAXIMUM_RADIUS = 8;

/** Caller-owned dense outputs of {@link GPURasterRankFilter}. */
export type GPURasterRankFilterOutput = {
  values: GraphDataView<'float32'>;
  validity: GraphDataView<'uint32'>;
  changed?: GraphDataView<'uint32'>;
};

export type GPURasterRankFilterProps = {
  id?: string;
  grid: GPURasterMetadata;
  input: GPURasterBand;
  /** Square footprint radius in [0,8]. */
  radius: number;
  /** Quantile in [0,1], default 0.5. Selects floor(q * n), capped at n - 1 (SciPy rank convention). */
  quantile?: number;
  borderMode?: 'clamp' | 'nodata';
  /** Defaults to propagate. Ignore omits invalid neighbors, but
   * an invalid center always remains invalid.
   */
  noDataPolicy?: 'propagate' | 'ignore';
  output: GPURasterRankFilterOutput;
};

/**
 * Raster-native rank selection. Invalid centers remain invalid; omitted neighbors never become zeros.
 * `requiredHalo` is `radius`: execute on a halo-expanded source and keep only core outputs.
 */
export class GPURasterRankFilter implements GPUCommandNodeProducer, GPURasterHaloStage {
  readonly id: string;
  readonly props: GPURasterRankFilterProps;
  /** Receptive field in pixels (`GPURasterHaloStage` contract): the square footprint radius. */
  readonly requiredHalo: number;
  constructor(inputProps: GPURasterRankFilterProps) {
    const captured = captureConstructionFields(inputProps, [
      'id',
      'grid',
      'input',
      'radius',
      'quantile',
      'borderMode',
      'noDataPolicy',
      'output'
    ]);
    const props = Object.freeze({
      ...captured,
      input: Object.freeze(snapshotRasterBand(captured.input)),
      grid: snapshotRasterGrid(captured.grid),
      output: captureConstructionFields(captured.output, ['values', 'validity', 'changed'])
    });
    this.id = props.id ?? 'raster-rank-filter';
    validateRasterOption(this.id, 'borderMode', props.borderMode ?? 'clamp', ['clamp', 'nodata']);
    validateRasterOption(this.id, 'noDataPolicy', props.noDataPolicy ?? 'propagate', [
      'propagate',
      'ignore'
    ]);
    this.props = props;
    validateRasterExpansionBand(this.id, 'input', props.input);
    validateRasterInputBand(this.id, props.input, props.grid);
    validateRasterExpansionPorts(
      this.id,
      props,
      {
        'output.values': ['float32'],
        'output.validity': ['uint32'],
        'output.changed': ['uint32']
      },
      ['output.changed']
    );
    const count = validateRasterExpansionViews(
      this.id,
      props.grid,
      getRasterBandViews(props.input),
      Object.values(props.output)
    );
    for (const [name, view] of Object.entries(props.output)) {
      requireRasterLength(view, count, this.id, `output.${name}`);
    }
    validateCapacity(this.id, 'radius', props.radius, 0, MAXIMUM_RADIUS);
    this.requiredHalo = props.radius;
    const quantile = props.quantile ?? 0.5;
    validateRequirement(
      this.id,
      Number.isFinite(quantile) && quantile >= 0 && quantile <= 1,
      'quantile must be a finite number in [0, 1]'
    );
  }
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const storageProps = this.props;
    const storageCellCount = storageProps.grid.width * storageProps.grid.height;
    validateRasterStorageBindings(
      graph,
      this.id,
      [
        ...getRasterBandViews(storageProps.input),
        ...getRasterPreflightOutputViews(storageProps.output)
      ],
      {'canonical band planes': storageCellCount * 4}
    );

    const {id, props} = this;
    const {grid, output} = props;
    validateRasterBandBelongsToGraph(id, graph, props.input, []);
    validateRasterExpansionGraph(id, graph, [
      ...getRasterBandViews(props.input),
      ...Object.values(output)
    ]);
    if (!canReuseRasterBufferBand(props.input)) {
      validateRasterBandConversionDispatch(id, 'input', graph.device.limits, props.input, grid);
    }
    const source = getRasterBufferBandNodes(graph, id, props.input, grid, 'reuse-canonical');
    const quantile = props.quantile ?? 0.5;
    // Endpoint ranks need one running value. Match the stable sort's first minimum and last maximum.
    const endpoint = quantile === 0 || quantile === 1;
    const accumulate = endpoint
      ? `if (sampleCount == 0u || value ${quantile === 0 ? '<' : '>='} extremum) { extremum = value; }`
      : `var insertion = sampleCount;
  loop { if (insertion == 0u || samples[insertion-1u] <= value) { break; } samples[insertion] = samples[insertion-1u]; insertion--; }
  samples[insertion] = value;`;
    const selected = endpoint
      ? 'extremum'
      : `samples[${getRankIndexWGSL(quantile, (2 * props.radius + 1) ** 2)}]`;
    const missingSample = props.noDataPolicy === 'ignore' ? 'continue;' : 'valid = false; break;';
    return [
      ...source.nodes,
      createWGSLKernelNode(graph, {
        id,
        operation: 'GPURasterRankFilter',
        invocationCount: grid.width * grid.height,
        bindings: [
          {name: 'source', view: source.band.storage.values, type: 'f32', access: 'read'},
          {name: 'sourceValidity', view: source.band.validity!, type: 'u32', access: 'read'},
          {name: 'values', view: output.values, type: 'f32', access: 'read_write'},
          {name: 'validity', view: output.validity, type: 'u32', access: 'read_write'},
          ...(output.changed
            ? [
                {
                  name: 'changed',
                  view: output.changed,
                  type: 'u32' as const,
                  access: 'read_write' as const
                }
              ]
            : [])
        ],
        declarations: IS_FINITE_VALUE_WGSL,
        body: `${endpoint ? 'var extremum = 0.0;' : `var samples: array<f32, ${(2 * props.radius + 1) ** 2}>;`}
var sampleCount = 0u;
var valid = sourceValidity[sourceValidityOffset + index] != 0u && isFiniteValue(source[sourceOffset + index]);
for (var rowOffset = -${props.radius}; rowOffset <= ${props.radius} && valid; rowOffset++) {
 for (var columnOffset = -${props.radius}; columnOffset <= ${props.radius}; columnOffset++) {
  var column = i32(index % ${grid.width}u) + columnOffset; var row = i32(index / ${grid.width}u) + rowOffset;
  if (column < 0 || row < 0 || column >= ${grid.width} || row >= ${grid.height}) {
   ${props.borderMode === 'nodata' ? missingSample : `column = clamp(column, 0, ${grid.width - 1}); row = clamp(row, 0, ${grid.height - 1});`}
  }
  let sampleIndex = u32(row) * ${grid.width}u + u32(column);
  let value = source[sourceOffset + sampleIndex];
  if (sourceValidity[sourceValidityOffset + sampleIndex] == 0u || !isFiniteValue(value)) { ${missingSample} }
  ${accumulate}
  sampleCount++;
 }
}
valid = valid && sampleCount > 0u;
var result = bitcast<f32>(0x7fc00000u | (index & 0u));
if (valid) { result = ${selected}; }
values[valuesOffset+index] = result; validity[validityOffset+index] = u32(valid);
${output.changed ? 'changed[changedOffset+index] = u32(valid && result != source[sourceOffset+index]);' : ''}`
      })
    ];
  }
}

/**
 * Match Math.floor(quantile * count) without rounding a boundary up in float32.
 * For each possible count, rank / count is a lower bound on the quantile. The largest
 * such bound gives all the same ranks by integer division, except when binary64
 * multiplication itself rounds inconsistently at a tie (e.g. 3/11 times 11 and 55).
 * Emit only those exceptions. Products are bounded by 289 squared.
 */
function getRankIndexWGSL(quantile: number, maximumCount: number): string {
  let numerator = 0;
  let denominator = 1;
  for (let count = 1; count <= maximumCount; count++) {
    const rank = Math.floor(quantile * count);
    if (rank * denominator > numerator * count) {
      numerator = rank;
      denominator = count;
    }
  }
  let expression = `sampleCount * ${numerator}u / ${denominator}u`;
  for (let count = 1; count <= maximumCount; count++) {
    const rank = Math.floor(quantile * count);
    if (rank !== Math.floor((numerator * count) / denominator)) {
      expression = `select(${expression}, ${rank}u, sampleCount == ${count}u)`;
    }
  }
  return expression;
}
