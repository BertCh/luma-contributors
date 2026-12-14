// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPUGeneratedGeometryStatusPort} from '../../analysis-core/contracts/status';
import {
  GPU_PLANAR_SPATIAL_CONTEXT_SUPPORT,
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {validateDisjointWritableViews} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {validateRasterStorageBindings} from '../../raster-analysis/raster-grid/raster-storage-preflight';
import {GPU_RASTER_MASK_POLYGONS_MAXIMUM_CELL_COUNT} from '../../raster-analysis/mask-polygons/gpu-raster-mask-polygons';
import {
  FOOTPRINT_LIVE_FIELDS,
  FOOTPRINT_REGULARIZATION_ID,
  FOOTPRINT_STATUS_FIELDS,
  GPU_FOOTPRINT_REGULARIZATION_PARAMETER_LENGTH
} from './footprint-regularization-parameters';
import {
  createFootprintRegularizationNodes,
  FOOTPRINT_STATE_LENGTH
} from './footprint-regularization-nodes';

// Full-view limits match mask simplification. The per-footprint solver cap is separate.
const MAXIMUM_VERTEX_CAPACITY = 5 * GPU_RASTER_MASK_POLYGONS_MAXIMUM_CELL_COUNT;
const REQUIRED_STORAGE_BINDINGS = 7;
// One initializer, two offset checks, copy, fit and seven publications.
const MAXIMUM_COMMAND_NODES = 12;
const INPUT_COLUMNS = [
  'positions',
  'ringOffsets',
  'polygonOffsets',
  'polygonClassValue',
  'sourceFeatureRows',
  'sourceFeatureIds',
  'sourcePolygonArea'
] as const;
// Protect the entire mask-simplification status port from downstream writes.
const INPUT_STATUS_FIELDS = [
  ...FOOTPRINT_LIVE_FIELDS,
  'complete',
  'overflow',
  'inputIncomplete',
  'candidateOverflow',
  'converged',
  'invalidCount',
  'iterationLimitReached',
  'requiredCount',
  'requiredRingCount',
  'requiredVertexCount',
  'approximation',
  'unresolvedCount'
] as const;

type InputStatus = Required<
  Pick<
    GPUGeneratedGeometryStatusPort,
    (typeof FOOTPRINT_LIVE_FIELDS)[number] | 'complete' | 'overflow'
  >
> &
  Pick<
    GPUGeneratedGeometryStatusPort,
    | 'approximation'
    | 'candidateOverflow'
    | 'converged'
    | 'invalidCount'
    | 'iterationLimitReached'
    | 'requiredCount'
    | 'requiredRingCount'
    | 'requiredVertexCount'
    | 'unresolvedCount'
  > & {inputIncomplete?: GraphDataView<'uint32'>};

/** One explicitly closed shell followed by its explicitly closed holes in each polygon row. */
export type GPUFootprintRegularizationInput = {
  positions: GraphDataView<'float32x2'>;
  ringOffsets: GraphDataView<'uint32'>;
  polygonOffsets: GraphDataView<'uint32'>;
  polygonClassValue: GraphDataView<'uint32'>;
  sourceFeatureRows: GraphDataView<'uint32'>;
  sourceFeatureIds?: GraphDataView<'uint32'>;
  /** Optional producer area attribute, carried through verbatim. */
  sourcePolygonArea?: GraphDataView<'float32'>;
  /** Final geometry evidence is carried in complete, overflow and optional inputIncomplete. */
  status: InputStatus;
};

/**
 * One uint32 per field. Complete certifies the published live result when upstream geometry
 * is certified and its layout is usable, including original-geometry fallbacks. InputIncomplete
 * reports upstream loss or an unusable layout. Overflow is zero because storage covers the
 * input. Approximation is one if any footprint changed.
 */
export type GPUFootprintRegularizationStatus = Required<
  Pick<
    GPUGeneratedGeometryStatusPort & {inputIncomplete: GraphDataView<'uint32'>},
    (typeof FOOTPRINT_STATUS_FIELDS)[number]
  >
>;

export type GPUFootprintRegularizationOutput = {
  /** Packed positions with the same capacity as the input. Only the live prefix is written. */
  positions: GraphDataView<'float32x2'>;
  /** One word per polygon capacity row. One if any coordinate word changed, zero for pass-through. */
  regularized: GraphDataView<'uint32'>;
  status: GPUFootprintRegularizationStatus;
};

/** Consumable live geometry, with the input topology and provenance views carried by identity. */
export type GPURegularizedFootprintPort = Omit<GPUFootprintRegularizationInput, 'status'> & {
  status: GPUFootprintRegularizationStatus &
    Required<
      Pick<
        GPUGeneratedGeometryStatusPort,
        'requiredCount' | 'requiredRingCount' | 'requiredVertexCount'
      >
    >;
};

export type GPUFootprintRegularizationProps = {
  id?: string;
  input: GPUFootprintRegularizationInput;
  spatialContext?: GPUSpatialContext;
  /** Per-frame settings from getGPUFootprintRegularizationParameterValues. */
  parameters: GraphDataView<'float32'>;
  output: GPUFootprintRegularizationOutput;
};

/**
 * Squares near-orthogonal building polygons in a planar frame. Every candidate is accepted or
 * rejected as a whole footprint. Rejected footprints retain their source words.
 * Boundary checks are quadratic and capped at 64 stored vertices per footprint. Larger footprints
 * pass through. Add after the mask simplifier, then pass polygons and polygons.status.count to
 * the live reconciliation polygon adapter. That adapter supports a polygon capacity of 16,384.
 *
 * Compile-time: view shapes, optional views, spatialContext. Per-frame: contents of all views.
 */
export class GPUFootprintRegularization implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount = MAXIMUM_COMMAND_NODES;
  readonly spatialContext: GPUSpatialContext;
  readonly polygons: GPURegularizedFootprintPort;
  private readonly input: GPUFootprintRegularizationInput;
  private readonly output: GPUFootprintRegularizationOutput;
  private readonly parameters: GraphDataView<'float32'>;

  constructor(props: GPUFootprintRegularizationProps) {
    const {
      id = FOOTPRINT_REGULARIZATION_ID,
      input,
      output,
      spatialContext,
      parameters
    } = captureConstructionFields(props, ['id', 'input', 'output', 'spatialContext', 'parameters']);
    this.id = id;
    this.spatialContext = resolveGPUSpatialContext(`${id} spatialContext`, spatialContext, {
      ...GPU_PLANAR_SPATIAL_CONTEXT_SUPPORT,
      measure: 'distance'
    });
    validateRequirement(
      id,
      input && typeof input === 'object',
      'input must be a live polygon port'
    );
    validateRequirement(
      id,
      output && typeof output === 'object',
      'output must be a caller-owned port'
    );
    const inputFields = captureConstructionFields(input, [...INPUT_COLUMNS, 'status']);
    const outputFields = captureConstructionFields(output, ['positions', 'regularized', 'status']);
    validateRequirement(
      id,
      inputFields.status && typeof inputFields.status === 'object',
      'input.status must provide live polygon status'
    );
    validateRequirement(
      id,
      outputFields.status && typeof outputFields.status === 'object',
      'output.status must provide regularization status'
    );
    this.input = {
      ...inputFields,
      status: captureConstructionFields(inputFields.status, INPUT_STATUS_FIELDS)
    };
    this.output = {
      ...outputFields,
      status: captureWritableStatusFields(id, outputFields.status, FOOTPRINT_STATUS_FIELDS)
    };
    this.parameters = parameters;

    validatePacked(id, 'input.positions', this.input.positions, 'float32x2');
    validateCapacity(
      id,
      'input.positions length',
      this.input.positions.length,
      0,
      MAXIMUM_VERTEX_CAPACITY
    );
    for (const name of ['ringOffsets', 'polygonOffsets'] as const) {
      const path = `input.${name}`;
      validatePacked(id, path, this.input[name], 'uint32');
      validateCapacity(
        id,
        `${path} length`,
        this.input[name].length,
        1,
        GPU_RASTER_MASK_POLYGONS_MAXIMUM_CELL_COUNT + 1
      );
    }
    const polygonCapacity = this.input.polygonOffsets.length - 1;
    for (const name of [
      'polygonClassValue',
      'sourceFeatureRows',
      'sourceFeatureIds',
      'sourcePolygonArea'
    ] as const) {
      const view = this.input[name];
      if (view === undefined && (name === 'sourceFeatureIds' || name === 'sourcePolygonArea')) {
        continue;
      }
      const path = `input.${name}`;
      validatePacked(id, path, view, name === 'sourcePolygonArea' ? 'float32' : 'uint32');
      validateRequirement(
        id,
        view.length >= polygonCapacity,
        `${path} must have at least ${polygonCapacity} rows (polygon capacity)`
      );
    }
    for (const name of INPUT_STATUS_FIELDS) {
      const view = this.input.status[name];
      if (
        view !== undefined ||
        name === 'complete' ||
        name === 'overflow' ||
        name === 'count' ||
        name === 'ringCount' ||
        name === 'vertexCount'
      ) {
        validatePacked(id, `input.status.${name}`, view, 'uint32', 1);
      }
    }
    for (const name of FOOTPRINT_STATUS_FIELDS) {
      validatePacked(id, `output.status.${name}`, this.output.status[name], 'uint32', 1);
    }
    validatePacked(
      id,
      'parameters',
      parameters,
      'float32',
      GPU_FOOTPRINT_REGULARIZATION_PARAMETER_LENGTH
    );
    validatePacked(
      id,
      'output.positions',
      this.output.positions,
      'float32x2',
      this.input.positions.length
    );
    validatePacked(id, 'output.regularized', this.output.regularized, 'uint32', polygonCapacity);
    validateGraphOutputsDisjointFromInputs(id, this.outputViews, this.inputViews);
    validateDisjointWritableViews(id, this.outputViews, {separateDispatches: true});
    if (polygonCapacity > 0 && this.output.positions.length > 0) {
      validateDisjointWritableViews(id, {
        'output.positions': this.output.positions,
        'output.regularized': this.output.regularized
      });
    }
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);

    const {count, ringCount, vertexCount} = this.output.status;
    this.polygons = Object.freeze({
      ...this.input,
      positions: this.output.positions,
      status: Object.freeze({
        ...this.output.status,
        requiredCount: count,
        requiredRingCount: ringCount,
        requiredVertexCount: vertexCount
      })
    });
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, input, output, parameters} = this;
    const views = [...Object.values(this.inputViews), ...Object.values(this.outputViews)];
    validateGraphViewsBelongToGraph(id, graph, views);
    validateMaximumCount(
      id,
      'required storage bindings',
      REQUIRED_STORAGE_BINDINGS,
      graph.device.limits.maxStorageBuffersPerShaderStage,
      'maxStorageBuffersPerShaderStage'
    );
    validateRasterStorageBindings(
      graph,
      id,
      views.filter(view => view && view.length > 0)
    );
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      'live state scratch',
      4 * FOOTPRINT_STATE_LENGTH,
      'requires space for the live polygon status'
    );
    return createFootprintRegularizationNodes(graph, {id, input, output, parameters});
  }

  private get inputViews(): Record<string, GraphDataView | undefined> {
    const {status, ...columns} = this.input;
    return {
      ...namedViews('input', columns),
      ...namedViews('input.status', status),
      parameters: this.parameters
    };
  }

  private get outputViews(): Record<string, GraphDataView> {
    const {status, ...columns} = this.output;
    return {...namedViews('output', columns), ...namedViews('output.status', status)};
  }
}

function namedViews<View>(prefix: string, map: Record<string, View>): Record<string, View> {
  return Object.fromEntries(Object.entries(map).map(([name, view]) => [`${prefix}.${name}`, view]));
}

function validatePacked(
  id: string,
  path: string,
  view: GraphDataView | undefined,
  format: 'uint32' | 'float32' | 'float32x2',
  length?: number
): asserts view is GraphDataView {
  validateSinglePackedView(view!, [format], `${id} ${path}`, id);
  if (length !== undefined) {
    validateViewLength(id, path, view!, length);
  }
}
