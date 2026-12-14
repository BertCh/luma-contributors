// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {captureContributorProps} from '../../analysis-core/kernels/construction-snapshot';
import {snapshotRasterGrid} from '../raster-band-utils';
import {getGraphOutputViews as getRasterPreflightOutputViews} from '../../analysis-core/kernels/gpu-contributor-utils';
import {validateRasterStorageBindings} from '../raster-grid/raster-storage-preflight';
import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPURasterBand, GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  createFillNode,
  createWGSLKernelNode,
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {GPUCommandGraphNodeProducer as GPUCommandNodeProducer} from '@luma.gl/graph/api';
import {
  getBreakSearchWGSL,
  getRasterAlgebraValueWGSL,
  validateRasterAlgebraAliasing,
  validateRasterAlgebraCount,
  validateRasterAlgebraGraph,
  validateRasterAlgebraNoData,
  validateRasterAlgebraView
} from './raster-algebra-utils';
import {GPU_RASTER_RECLASSIFY_PARAMETER_LENGTH} from './reclassify-parameters';
import type {RasterAlgebraAtLeastOne} from './raster-algebra-output';

import {
  captureRasterAlgebraInput,
  getRasterAlgebraInputNodes,
  getRasterAlgebraInputViews,
  getNamedRasterAlgebraInputViews,
  isRasterAlgebraBand,
  validateRasterAlgebraInput,
  validateRasterAlgebraInputBindings
} from './raster-algebra-input';

const OPERATION = 'GPURasterReclassify';
/** Workgroup size of the privatized classify kernel; its WGSL strides depend on it. */
const CLASSIFY_WORKGROUP_SIZE = 256;

/** Caller-owned outputs of {@link GPURasterReclassify}. Provide any non-empty subset. */
export type GPURasterReclassifyOutput = RasterAlgebraAtLeastOne<{
  /** Class per row: the number of breaks below the value, `0xffffffff` for nodata rows. */
  classes?: GraphDataView<'uint32'>;
  /** `classValues[class]` per row, NaN for nodata rows. Requires `classValues`. */
  reclassified?: GraphDataView<'float32'>;
  /** Rows per class, `maximumBreakCount + 1` rows; nodata rows are not counted. */
  classCounts?: GraphDataView<'uint32'>;
}>;

/**
 * Properties for {@link GPURasterReclassify}.
 *
 * Per-frame (no recompile): the contents of `values`, `mask`, `breaks`, `classValues`, and
 * `parameters` (active break count, interval closure). Topology: `rowCount`, `breaks.length`
 * (the maximum break count), `noDataValue`, band metadata, grid dimensions, and which optional
 * views exist.
 */
export type GPURasterReclassifyProps = {
  /** Prefix for generated node IDs. Defaults to `'raster-reclassify'`. */
  id?: string;
  /** Published band (validity, native nodata and calibration honoured), or legacy float column. */
  values: GraphDataView<'float32'> | GPURasterBand;
  /** Raster grid, required when `values` is a band. */
  grid?: GPURasterMetadata;
  /** Rows to classify. Defaults to the grid cell count for a band or `values.length` for a column. */
  rowCount?: number;
  /** Optional input row filter over the raster: nonzero keeps the cell, zero marks no-data. */
  mask?: GraphDataView<'uint32'>;
  /** Optional finite nodata sentinel for legacy columns; bands use their own native sentinel. */
  noDataValue?: number;
  /** Ascending breaks; the view length is the compile-time maximum break count. */
  breaks: GraphDataView<'float32'>;
  /** Optional value per class, at least `breaks.length + 1` rows. */
  classValues?: GraphDataView<'float32'>;
  /** Per-frame float32 view written with `getGPURasterReclassifyParameterValues`. */
  parameters: GraphDataView<'float32'>;
  /** Optional exact uint32 active count (one word), clamped to breaks.length. Overrides
   * parameters[0]; pack breakCount: 0 in the float32 parameters when using this route.
   * Write with Uint32Array.of(count). Supports counts beyond float32 integer precision.
   */
  activeBreakCount?: GraphDataView<'uint32'>;
  /** Caller-owned outputs. */
  output: GPURasterReclassifyOutput;
};

/**
 * Reclassifies a float32 raster or column through a per-frame break table.
 *
 * With `n` active ascending breaks `b`, the class of a value is the number of breaks `<= value`
 * (left-closed intervals `[b[k - 1], b[k])`, the default) or `< value` (right-closed), found by
 * binary search, so classes run from `0` (below `b[0]`) to `n`. `reclassified` maps each class
 * through `classValues`, which gives threshold sliders and remap tables (for example
 * `[NaN, 1, 2, 3]` to restrict the lowest class) without recompiling. `classCounts` counts rows
 * per class with integer atomics, so it is deterministic.
 */
export class GPURasterReclassify implements GPUCommandNodeProducer {
  /** Prefix for every node ID. */
  readonly id: string;
  /** Validated properties. */
  readonly props: GPURasterReclassifyProps;
  /** Rows classified per encoding. */
  readonly rowCount: number;
  /** Compile-time maximum break count (`breaks.length`). */
  readonly maximumBreakCount: number;

  constructor(inputProps: GPURasterReclassifyProps) {
    const {id, props} = captureContributorProps(inputProps, 'raster-reclassify', {
      values: captureRasterAlgebraInput,
      grid: snapshotRasterGrid,
      rowCount: true,
      mask: true,
      noDataValue: true,
      breaks: true,
      classValues: true,
      parameters: true,
      activeBreakCount: true,
      output: {classes: true, reclassified: true, classCounts: true}
    });
    this.id = id;
    this.props = props;
    const {output} = props;
    const inputLength = validateRasterAlgebraInput(id, 'values', props.values, props.grid);
    this.rowCount = props.rowCount ?? inputLength;
    validateRasterAlgebraCount(id, 'rowCount', this.rowCount, 0, inputLength);
    validateRasterAlgebraNoData(id, props.noDataValue);
    validateRasterAlgebraView(id, 'mask', props.mask, 'uint32', this.rowCount);
    validateRasterAlgebraView(id, 'breaks', props.breaks, 'float32', 1);
    this.maximumBreakCount = props.breaks.length;
    validateRasterAlgebraView(id, 'activeBreakCount', props.activeBreakCount, 'uint32', 1);
    validateRasterAlgebraView(
      id,
      'classValues',
      props.classValues,
      'float32',
      this.maximumBreakCount + 1
    );
    validateRasterAlgebraView(
      id,
      'parameters',
      props.parameters,
      'float32',
      GPU_RASTER_RECLASSIFY_PARAMETER_LENGTH
    );
    if (!output.classes && !output.reclassified && !output.classCounts) {
      throw new Error(`${id} needs at least one output`);
    }
    if (output.reclassified && !props.classValues) {
      throw new Error(`${id} output.reclassified requires classValues`);
    }
    validateRasterAlgebraView(id, 'output.classes', output.classes, 'uint32', this.rowCount);
    validateRasterAlgebraView(
      id,
      'output.reclassified',
      output.reclassified,
      'float32',
      this.rowCount
    );
    validateRasterAlgebraView(
      id,
      'output.classCounts',
      output.classCounts,
      'uint32',
      this.maximumBreakCount + 1
    );
    validateRasterAlgebraAliasing(
      id,
      {
        'output.classes': output.classes,
        'output.reclassified': output.reclassified,
        'output.classCounts': output.classCounts
      },
      {
        ...getNamedRasterAlgebraInputViews(props.values, 'values'),
        mask: props.mask,
        breaks: props.breaks,
        classValues: props.classValues,
        parameters: props.parameters,
        activeBreakCount: props.activeBreakCount
      }
    );
  }

  /** Returns an optional class-count clear, then one classification kernel. */
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const storageProps = this.props;
    validateRasterAlgebraInputBindings(graph, this.id, [storageProps.values], storageProps.grid);
    validateRasterStorageBindings(
      graph,
      this.id,
      [
        storageProps.mask,
        storageProps.breaks,
        storageProps.classValues,
        storageProps.parameters,
        storageProps.activeBreakCount,
        ...getRasterPreflightOutputViews(storageProps.output)
      ],
      {'exact count and closure': storageProps.activeBreakCount ? 8 : 0}
    );

    const {id, props, rowCount, maximumBreakCount} = this;
    const {output} = props;
    validateRasterAlgebraGraph(id, graph, [
      ...getRasterAlgebraInputViews(props.values),
      props.mask,
      props.breaks,
      props.classValues,
      props.parameters,
      props.activeBreakCount,
      output.classes,
      output.reclassified,
      output.classCounts
    ]);
    const source = getRasterAlgebraInputNodes(graph, `${id}-input`, props.values, props.grid);
    const nodes: GPUCommandNode<Parameters>[] = [...source.nodes];
    // Merge both per-frame controls on the GPU so maximal classification still binds eight
    // storage buffers. This preserves the exact count and rereads closure on every submission.
    const exactParameters = props.activeBreakCount
      ? createTransientView(graph, `${id}-exact-parameters`, 'uint32', 2)
      : undefined;
    if (props.activeBreakCount && exactParameters) {
      nodes.push(
        createWGSLKernelNode(graph, {
          id: `${id}-pack-exact-parameters`,
          operation: OPERATION,
          invocationCount: 2,
          bindings: [
            {name: 'activeBreakCount', view: props.activeBreakCount, type: 'u32', access: 'read'},
            {name: 'parameters', view: props.parameters, type: 'f32', access: 'read'},
            {name: 'packed', view: exactParameters, type: 'u32', access: 'read_write'}
          ],
          body: 'if(index==0u){packed[packedOffset]=activeBreakCount[activeBreakCountOffset];}else{packed[packedOffset+1u]=u32(parameters[parametersOffset+1u]!=0.0);}'
        })
      );
    }
    if (output.classCounts) {
      nodes.push(
        createFillNode<Parameters>(graph, {
          id: `${id}-clear-counts`,
          operation: OPERATION,
          view: output.classCounts,
          type: 'u32',
          value: '0u',
          componentCount: maximumBreakCount + 1
        })
      );
    }
    const privatizeCounts =
      Boolean(output.classCounts) &&
      (maximumBreakCount + 1) * 4 <= graph.device.limits.maxComputeWorkgroupStorageSize;
    const bindings: WGSLKernelBinding[] = [
      {name: 'source', view: source.values, type: 'f32', access: 'read'},
      {name: 'breaks', view: props.breaks, type: 'f32', access: 'read'},
      {
        name: 'params',
        view: exactParameters ?? props.parameters,
        type: exactParameters ? 'u32' : 'f32',
        access: 'read'
      }
    ];
    if (props.mask) {
      bindings.push({name: 'validity', view: props.mask, type: 'u32', access: 'read'});
    }
    if (props.classValues) {
      bindings.push({name: 'classValues', view: props.classValues, type: 'f32', access: 'read'});
    }
    if (output.classes) {
      bindings.push({name: 'classesOut', view: output.classes, type: 'u32', access: 'read_write'});
    }
    if (output.reclassified) {
      bindings.push({
        name: 'reclassifiedOut',
        view: output.reclassified,
        type: 'f32',
        access: 'read_write'
      });
    }
    if (output.classCounts) {
      bindings.push({
        name: 'countsOut',
        view: output.classCounts,
        type: 'atomic<u32>',
        access: 'read_write'
      });
    }
    nodes.push(
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-classify`,
        operation: OPERATION,
        variant: 'classify',
        bindings,
        invocationCount: rowCount,
        // Class counts accumulate in a workgroup-private table (merged once per non-empty class)
        // when it fits, which takes the per-cell global atomic off a handful of hot addresses.
        guardIndex: !privatizeCounts,
        // The slot-clearing and merge strides below assume this size.
        workgroupSize: privatizeCounts ? CLASSIFY_WORKGROUP_SIZE : undefined,
        declarations: `const MAXIMUM_BREAK_COUNT: u32 = ${maximumBreakCount}u;
${privatizeCounts ? `var<workgroup> localCounts: array<atomic<u32>, ${maximumBreakCount + 1}>;` : ''}
const NO_DATA_CLASS: u32 = 0xffffffffu;
${getRasterAlgebraValueWGSL(isRasterAlgebraBand(props.values) ? undefined : props.noDataValue)}
${getBreakSearchWGSL('countBreaksBelow', 'breaks')}`,
        body: `${
          privatizeCounts
            ? `for (var slot = localInvocationIndex; slot <= MAXIMUM_BREAK_COUNT; slot += ${CLASSIFY_WORKGROUP_SIZE}u) {
    atomicStore(&localCounts[slot], 0u);
  }
  workgroupBarrier();
  if (index < INVOCATION_COUNT) {`
            : ''
        }
  let value = source[sourceOffset + index];
  var isValid = !isNoDataValue(value);
  ${props.mask ? 'isValid = isValid && validity[validityOffset + index] != 0u;' : ''}
  ${
    props.activeBreakCount
      ? 'let breakCount = min(params[paramsOffset], MAXIMUM_BREAK_COUNT);'
      : `let breakCountValue = params[paramsOffset];
  let breakCount = min(u32(clamp(select(0.0, breakCountValue, isFiniteValue(breakCountValue)), 0.0, 4294967040.0)), MAXIMUM_BREAK_COUNT);`
  }
  let closedRight = params[paramsOffset + 1u] != ${exactParameters ? '0u' : '0.0'};
  var classIndex = NO_DATA_CLASS;
  if (isValid) {
    classIndex = countBreaksBelow(0u, breakCount, value, closedRight);
  }
  ${output.classes ? 'classesOut[classesOutOffset + index] = classIndex;' : ''}
  ${
    output.reclassified
      ? `reclassifiedOut[reclassifiedOutOffset + index] = select(getNaN(), classValues[classValuesOffset + min(classIndex, MAXIMUM_BREAK_COUNT)], isValid);`
      : ''
  }
  ${
    !output.classCounts
      ? ''
      : privatizeCounts
        ? `if (isValid) {
    atomicAdd(&localCounts[classIndex], 1u);
  }
  }
  workgroupBarrier();
  for (var slot = localInvocationIndex; slot <= MAXIMUM_BREAK_COUNT; slot += ${CLASSIFY_WORKGROUP_SIZE}u) {
    let partial = atomicLoad(&localCounts[slot]);
    if (partial != 0u) {
      atomicAdd(&countsOut[countsOutOffset + slot], partial);
    }
  }`
        : 'if (isValid) {\n    atomicAdd(&countsOut[countsOutOffset + classIndex], 1u);\n  }'
  }`
      })
    );
    return nodes;
  }
}
