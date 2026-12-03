// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandNode,
  GPUCommandNodeProducer,
  GraphDataView
} from '@luma.gl/graph/gpu-core';
import {
  GPURaster,
  type GPURasterBufferBand,
  type GPURasterMetadata
} from '@luma.gl/graph/gpu-raster';
import type {
  GPUCompletenessStatusPort,
  GPUIterationStatusPort
} from '../../analysis-core/contracts/status';
import {getGraphViewBufferIdentity} from '../../analysis-core/graph-support/buffer-identity';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {validateDisjointWritableViews} from '../../analysis-core/kernels/graph-chunk-dispatch';
import type {
  GPUCompactOutput,
  GPUStatusScalar
} from '../../analysis-core/kernels/gpu-contributor-types';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateCompactOutput,
  validateFiniteNumber,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength,
  validateWritableBuffersDisjointFromReadOnly
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {getSegmentSumDispatchShape} from '../../analysis-core/kernels/sorted-segment-sums';
import {preflightWGSLKernelNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {snapshotRasterBand, snapshotRasterGrid, validateRasterGrid} from '../raster-band-utils';
import {validateRasterStorageBindings} from '../raster-grid/raster-storage-preflight';
import {
  COMPONENT_DENSE_WORKGROUP_DIMENSION,
  COMPONENT_WORKGROUP_SIZE,
  DEFAULT_COMPONENT_ITERATIONS,
  getComponentCommandNodeEstimate,
  GPU_RASTER_CONNECTED_COMPONENTS_PARAMETER_LENGTH,
  MAXIMUM_COMPONENT_CELL_COUNT,
  MAXIMUM_COMPONENT_ITERATIONS,
  MAXIMUM_FOREGROUND_CLASSES,
  validateComponentValueScale
} from './connected-components-parameters';
import {getRasterConnectedComponentNodes} from './connected-components-kernels';

const OPERATION = 'GPURasterConnectedComponents';
const TABLE_FIELDS = [
  'ids',
  'classValues',
  'cellCount',
  'minimumColumn',
  'minimumRow',
  'maximumColumn',
  'maximumRow',
  'touchesRasterEdge'
] as const;
const VALUE_FIELDS = ['validCount', 'sum', 'mean'] as const;
const STATUS_FIELDS = [
  'count',
  'requiredCount',
  'overflow',
  'componentCount',
  'iterationCount',
  'converged',
  'iterationLimitReached',
  'complete'
] as const;

/** Default minimum-cell labels, or zero-based ranks ordered by those minima. */
export type GPURasterComponentLabelMode = 'minimum-cell' | 'dense';

/** Exact native integer class samples. */
export type GPURasterComponentClassFormat = 'uint32' | 'sint32';

/** Optional float32 statistics for a second band. */
export type GPURasterComponentValueOutput = {
  /** Number of finite, valid calibrated values in the component. */
  validCount: GraphDataView<'uint32'>;
  /** Fixed-order float32 sum. Zero if there are no valid values. */
  sum: GraphDataView<'float32'>;
  /** Sum divided by validCount. NaN if there are no valid values or the sum is non-finite. */
  mean: GraphDataView<'float32'>;
};

/** All status views are packed one-row uint32 outputs. */
export type GPURasterComponentStatus = Pick<GPUCompactOutput['status'], 'count'> &
  Required<GPUIterationStatusPort & GPUCompletenessStatusPort> & {
    /** Number of rows in the current partition before table truncation, including on exhaustion. */
    requiredCount: GPUStatusScalar;
    /** One when the capacity truncated the current partition's table, including on exhaustion. */
    overflow: GPUStatusScalar;
    /**
     * Exact number of components before table truncation when converged.
     * GPU_RASTER_COMPONENT_COUNT_UNAVAILABLE when the iteration budget was exhausted.
     */
    componentCount: GPUStatusScalar;
  };

/** Caller-owned table in increasing minimum-cell order. Rows at or above status.count are unused. */
export type GPURasterComponentTable = {
  /** First cell of each component, as a zero-based row-major linear index. Also its sparse ID. */
  ids: GPUCompactOutput['ids'];
  /** Class of each component. Must have the same native format as the categorical band. */
  classValues: GraphDataView<GPURasterComponentClassFormat>;
  cellCount: GraphDataView<'uint32'>;
  minimumColumn: GraphDataView<'uint32'>;
  minimumRow: GraphDataView<'uint32'>;
  maximumColumn: GraphDataView<'uint32'>;
  maximumRow: GraphDataView<'uint32'>;
  /** 1 when the component has a cell on any of the four outer raster edges. */
  touchesRasterEdge: GraphDataView<'uint32'>;
  values?: GPURasterComponentValueOutput;
  status: GPURasterComponentStatus;
};

/** Caller-owned label raster, eligibility bitmap and component table. */
export type GPURasterConnectedComponentsOutput = {
  /** Raster-aligned labels. Missing or excluded cells receive GPU_RASTER_COMPONENT_NO_LABEL. */
  labels: GraphDataView<'uint32'>;
  /** 1 for every labelled cell, including one whose component did not fit in the table. */
  validity: GraphDataView<'uint32'>;
  components: GPURasterComponentTable;
};

export type GPURasterConnectedComponentsProps = {
  /** Prefix for graph resources and validation diagnostics. */
  id?: string;
  grid: GPURasterMetadata;
  /**
   * Buffer-backed categorical band with identity calibration and optional native nodata.
   * The unsigned category 0xffffffff is always missing.
   */
  input: GPURasterBufferBand<GPURasterComponentClassFormat>;
  /**
   * Optional native class allowlist of up to 64 entries in any order. Omit to keep all
   * observed classes, including zero. An empty view selects no classes.
   */
  foregroundClasses?: GraphDataView<GPURasterComponentClassFormat>;
  /** Defaults to 4. */
  connectivity?: 4 | 8;
  /** Defaults to 'minimum-cell'. */
  labelMode?: GPURasterComponentLabelMode;
  /** Weak-component round budget, 1–1024. Defaults to 32. */
  maximumIterations?: number;
  /**
   * Optional float32 value band on the same lattice. Requires output.components.values.
   * A nonzero scale must pack as a normal float32 value.
   */
  valueBand?: GPURasterBufferBand<'float32'>;
  /**
   * Optional packed uint32 per-frame settings from getGPURasterConnectedComponentsParameterValues.
   * When supplied, these settings override both bands' nodata and the value band's calibration.
   * Without this view, the contributor uses the supplied band metadata.
   */
  parameters?: GraphDataView<'uint32'>;
  output: GPURasterConnectedComponentsOutput;
};

/**
 * Labels equal-class components of a categorical raster and measures them in cell coordinates.
 *
 * Per-frame: contents of the categorical band, foreground class view, value band, masks and
 * parameters. Parameters can change nodata and value calibration between encodings.
 * Compile-time: ID, grid, connectivity, label mode, budget, all view shapes and optional ports,
 * both bands' formats and the fallback metadata used without parameters. Extents follow
 * the supplied raster's row order, including on a negative or sheared affine.
 *
 * Table capacity is the common column length (zero through the grid cell count). Overflow drops
 * only table rows, starting with the largest roots. Status.complete certifies convergence and
 * a whole table. On budget exhaustion (converged = 0, iterationLimitReached = 1), the current
 * forest is flattened and published. Its groups stay within true components but can split them.
 * The compact counts, overflow, dense ranks and table then describe the partial groups, and the
 * exact componentCount is unavailable.
 *
 * Floating statistics use a fixed reduction order at float32 precision. Extreme inputs can
 * overflow intermediate sums, making both statistics backend-dependent. A non-finite sum
 * yields NaN in the mean column, even when the mathematical mean fits in float32. Invalid
 * value samples never change the topology or cell counts.
 */
export class GPURasterConnectedComponents implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  private readonly props: GPURasterConnectedComponentsProps;
  private readonly cellCount: number;
  private readonly capacity: number;
  private readonly inputs: Readonly<Record<string, GraphDataView | undefined>>;
  private readonly outputs: Readonly<Record<string, GraphDataView>>;

  constructor(props: GPURasterConnectedComponentsProps) {
    const captured = captureConstructionFields(props, [
      'id',
      'grid',
      'input',
      'foregroundClasses',
      'connectivity',
      'labelMode',
      'maximumIterations',
      'valueBand',
      'parameters',
      'output'
    ]);
    const id = captured.id ?? 'raster-connected-components';
    this.id = id;
    const connectivity = captured.connectivity ?? 4;
    const labelMode = captured.labelMode ?? 'minimum-cell';
    const maximumIterations = captured.maximumIterations ?? DEFAULT_COMPONENT_ITERATIONS;
    const grid = snapshotRasterGrid(captured.grid);
    const input = captureComponentBand(id, 'input', captured.input);
    const valueBand =
      captured.valueBand && captureComponentBand(id, 'valueBand', captured.valueBand);
    const output = captureComponentOutput(id, captured.output);

    this.cellCount = validateRasterGrid(id, grid);
    validateMaximumCount(id, 'grid cell count', this.cellCount, MAXIMUM_COMPONENT_CELL_COUNT);
    validateRequirement(
      id,
      connectivity === 4 || connectivity === 8,
      'connectivity must be 4 or 8'
    );
    validateRequirement(
      id,
      labelMode === 'minimum-cell' || labelMode === 'dense',
      "labelMode must be 'minimum-cell' or 'dense'"
    );
    validateCapacity(id, 'maximumIterations', maximumIterations, 1, MAXIMUM_COMPONENT_ITERATIONS);
    validateRequirement(
      id,
      input.format === 'uint32' || input.format === 'sint32',
      'input.format must be uint32 or sint32'
    );
    validateRequirement(
      id,
      (input.scale ?? 1) === 1 && (input.offset ?? 0) === 0,
      'input.scale and input.offset must be identity (1 and 0)'
    );
    new GPURaster({id: `${id} input`, metadata: grid, bands: [input]});

    const {foregroundClasses} = captured;
    if (foregroundClasses) {
      validateSinglePackedView(foregroundClasses, [input.format], `${id} foregroundClasses`);
      validateCapacity(
        id,
        'foregroundClasses length',
        foregroundClasses.length,
        0,
        MAXIMUM_FOREGROUND_CLASSES
      );
    }
    const {components} = output;
    validateRequirement(
      id,
      Boolean(valueBand) === Boolean(components.values),
      'valueBand and output.components.values must be supplied together'
    );
    if (valueBand) {
      validateRequirement(id, valueBand.format === 'float32', 'valueBand.format must be float32');
      if (valueBand.scale !== undefined)
        validateComponentValueScale(id, 'valueBand.scale', valueBand.scale);
      if (valueBand.offset !== undefined)
        validateFiniteNumber(id, 'valueBand.offset', valueBand.offset);
      new GPURaster({id: `${id} valueBand`, metadata: grid, bands: [valueBand]});
    }
    const {parameters} = captured;
    if (parameters !== undefined) {
      validateSinglePackedView(parameters, ['uint32'], `${id} parameters`);
      validateViewLength(
        id,
        'parameters',
        parameters,
        GPU_RASTER_CONNECTED_COMPONENTS_PARAMETER_LENGTH
      );
    }

    validateCompactOutput(id, components, 'output.components');
    const capacity = components.ids.length;
    validateCapacity(id, 'output.components capacity', capacity, 0, this.cellCount);
    this.capacity = capacity;
    const {values, status, ...columns} = components;
    for (const name of TABLE_FIELDS) {
      const view = columns[name];
      const path = `output.components.${name}`;
      validateSinglePackedView(
        view,
        [name === 'classValues' ? input.format : 'uint32'],
        `${id} ${path}`
      );
      validateViewLength(id, path, view, capacity);
    }
    if (values) {
      for (const name of VALUE_FIELDS) {
        const view: GraphDataView = values[name];
        const path = `output.components.values.${name}`;
        validateSinglePackedView(
          view,
          [name === 'validCount' ? 'uint32' : 'float32'],
          `${id} ${path}`
        );
        validateViewLength(id, path, view, capacity);
      }
    }
    for (const name of STATUS_FIELDS) {
      const view = status[name];
      const path = `output.components.status.${name}`;
      validateSinglePackedView(view, ['uint32'], `${id} ${path}`);
      validateViewLength(id, path, view, 1);
    }
    for (const [name, view] of Object.entries({labels: output.labels, validity: output.validity})) {
      validateSinglePackedView(view, ['uint32'], `${id} output.${name}`);
      validateViewLength(id, `output.${name}`, view, this.cellCount);
    }

    this.inputs = {
      'input.storage.values': input.storage.values,
      'input.validity': input.validity,
      foregroundClasses,
      parameters,
      'valueBand.storage.values': valueBand?.storage.values,
      'valueBand.validity': valueBand?.validity
    };
    this.outputs = {
      'output.labels': output.labels,
      'output.validity': output.validity,
      ...prefixComponentViews('output.components', columns),
      ...prefixComponentViews('output.components.values', values ?? {}),
      ...prefixComponentViews('output.components.status', status)
    };
    validateGraphOutputsDisjointFromInputs(id, this.outputs, this.inputs);
    validateDisjointWritableViews(id, this.outputs, {separateDispatches: true});
    validateComponentOutputBindings(id, output);
    this.estimatedCommandNodeCount = getComponentCommandNodeEstimate(
      this.cellCount,
      maximumIterations,
      capacity > 0,
      valueBand !== undefined
    );
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
    this.props = {
      id,
      grid,
      input,
      valueBand,
      parameters,
      foregroundClasses,
      connectivity,
      labelMode,
      maximumIterations,
      output
    };
  }

  /** Declares the GPU stages without submission, readback or CPU data inspection. */
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props, cellCount, capacity} = this;
    const views = [...Object.values(this.inputs), ...Object.values(this.outputs)];
    validateGraphViewsBelongToGraph(id, graph, views);
    validateRasterStorageBindings(
      graph,
      id,
      views.filter(view => view && view.length > 0),
      {
        'raster cell plane': cellCount * 4,
        'component adjacency offsets': (cellCount + 1) * 4,
        'component adjacency neighbors': cellCount * (props.connectivity === 8 ? 4 : 2) * 4,
        'iteration dispatch gate': 24,
        'value segment offsets': capacity && props.valueBand ? (capacity + 1) * 4 : 0
      }
    );

    const {limits} = graph.device;
    validateRequirement(id, graph.device.type === 'webgpu', 'device must support WebGPU');
    validateRequirement(
      id,
      limits.maxComputeWorkgroupSizeX >= COMPONENT_WORKGROUP_SIZE &&
        limits.maxComputeInvocationsPerWorkgroup >= COMPONENT_WORKGROUP_SIZE &&
        limits.maxComputeWorkgroupSizeY >= COMPONENT_DENSE_WORKGROUP_DIMENSION,
      'device must support a 256-thread linear and an 8 × 8 raster workgroup'
    );
    validateMaximumCount(
      id,
      'storage bindings per shader stage',
      7,
      limits.maxStorageBuffersPerShaderStage
    );
    validateMaximumCount(
      id,
      'grid width',
      props.grid.width,
      COMPONENT_DENSE_WORKGROUP_DIMENSION * limits.maxComputeWorkgroupsPerDimension
    );
    validateMaximumCount(
      id,
      'grid height',
      props.grid.height,
      COMPONENT_DENSE_WORKGROUP_DIMENSION * limits.maxComputeWorkgroupsPerDimension
    );
    const {layout: solverLayout} = preflightWGSLKernelNode(graph, {
      id,
      operation: `${id} grid cell count`,
      bindings: [],
      invocationCount: cellCount,
      workgroupSize: COMPONENT_WORKGROUP_SIZE
    });
    if (capacity && props.valueBand) {
      const [invocationCount, workgroupSize] = getSegmentSumDispatchShape(capacity);
      preflightWGSLKernelNode(graph, {
        id,
        operation: `${id} output.components capacity`,
        bindings: [],
        invocationCount,
        workgroupSize
      });
    }

    const solverWorkgroupCount = solverLayout.x * solverLayout.y * solverLayout.z;
    return getRasterConnectedComponentNodes(
      graph,
      id,
      OPERATION,
      props,
      cellCount,
      capacity,
      solverWorkgroupCount
    );
  }
}

function validateComponentOutputBindings(
  id: string,
  output: GPURasterConnectedComponentsOutput
): void {
  const {components, validity} = output;
  const {status} = components;
  const {requiredCount, converged, iterationCount, ...published} = status;
  const statusPrefix = 'output.components.status';
  // Dense compaction requires distinct buffers across all its ports, including its two
  // caller-owned outputs. Its other ports use separate transient buffers.
  validateRequirement(
    id,
    getGraphViewBufferIdentity(validity) !== getGraphViewBufferIdentity(requiredCount),
    'output.validity must use a separate buffer from output.components.status.requiredCount'
  );

  const publishedViews = prefixComponentViews(statusPrefix, published);
  const convergenceView = prefixComponentViews(statusPrefix, {converged});
  validateDisjointWritableViews(id, publishedViews, {strictAlignedBindings: true});
  validateWritableBuffersDisjointFromReadOnly(id, publishedViews, {
    ...convergenceView,
    [`${statusPrefix}.requiredCount`]: requiredCount
  });
  validateWritableBuffersDisjointFromReadOnly(
    id,
    prefixComponentViews(statusPrefix, {iterationCount}),
    convergenceView
  );

  if (components.ids.length === 0) return;
  const {
    ids,
    classValues,
    cellCount,
    minimumColumn,
    minimumRow,
    maximumColumn,
    maximumRow,
    touchesRasterEdge,
    values
  } = components;
  const tablePrefix = 'output.components';
  const minimums = prefixComponentViews(tablePrefix, {minimumColumn, minimumRow});
  const extents = {...minimums, ...prefixComponentViews(tablePrefix, {maximumColumn, maximumRow})};
  const countView = prefixComponentViews(tablePrefix, {cellCount});
  // Identity, patch extent accumulation and patch extent finalization bind these columns.
  validateDisjointWritableViews(id, prefixComponentViews(tablePrefix, {ids, classValues}), {
    strictAlignedBindings: true
  });
  validateDisjointWritableViews(id, extents, {strictAlignedBindings: true});
  validateWritableBuffersDisjointFromReadOnly(id, minimums, countView);
  validateWritableBuffersDisjointFromReadOnly(
    id,
    prefixComponentViews(tablePrefix, {touchesRasterEdge}),
    {...countView, ...extents}
  );
  if (values) {
    const valuePrefix = 'output.components.values';
    const {mean, sum, validCount} = values;
    validateWritableBuffersDisjointFromReadOnly(
      id,
      prefixComponentViews(valuePrefix, {mean}),
      prefixComponentViews(valuePrefix, {sum, validCount})
    );
  }
}

function captureComponentBand<Format extends GPURasterComponentClassFormat | 'float32'>(
  id: string,
  path: string,
  band: GPURasterBufferBand<Format>
): GPURasterBufferBand<Format> {
  validateRequirement(id, band != null, `${path} must be a buffer-backed raster band`);
  const captured = snapshotRasterBand(band);
  validateRequirement(
    id,
    captured.storage.kind === 'buffer',
    `${path}.storage.kind must be buffer`
  );
  return captured as GPURasterBufferBand<Format>;
}

function captureComponentOutput(
  id: string,
  output: GPURasterConnectedComponentsOutput
): GPURasterConnectedComponentsOutput {
  validateRequirement(id, output != null, 'output must contain labels, validity and components');
  const captured = captureConstructionFields(output, ['labels', 'validity', 'components']);
  validateRequirement(
    id,
    captured.components != null,
    'output.components must contain table columns and status'
  );
  const components = captureConstructionFields(captured.components, [
    ...TABLE_FIELDS,
    'values',
    'status'
  ]);
  validateRequirement(
    id,
    components.status != null,
    'output.components.status must contain one-row uint32 views'
  );
  const status = captureWritableStatusFields(
    id,
    components.status,
    STATUS_FIELDS,
    'output.components.status'
  );
  const values = components.values && captureConstructionFields(components.values, VALUE_FIELDS);
  return {...captured, components: {...components, status, values}};
}

function prefixComponentViews(prefix: string, views: Readonly<Record<string, GraphDataView>>) {
  return Object.fromEntries(
    Object.entries(views).map(([name, view]) => [`${prefix}.${name}`, view])
  );
}
