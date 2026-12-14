// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUGraphDataView as GraphDataView,
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer
} from '@luma.gl/graph/api';
import {
  createGPUSpatialFrameFromCRS,
  type GPUIterationStatusPort,
  type GPUSpatialContext,
  resolveGPUSpatialContext,
  validateCapacity,
  validateCommandNodeBudget,
  validateDisjointWritableViews,
  validateGPUStorageBindingByteLength,
  validateGraphChunkBindingRanges,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateOption,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '@luma-contributors/analysis/analysis-core';
import {getCoreDefaultBuffer} from '../../analysis-core/graph-support/buffer-identity';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {validateStatusFields} from '../../analysis-core/kernels/gpu-contributor-utils';
import {getWindingNumberNodes} from './winding-number-kernels';
import {
  GPU_WINDING_NUMBER_DEFAULT_TILE_BUDGET,
  GPU_WINDING_NUMBER_MAXIMUM_MESH_POSITION_COUNT,
  GPU_WINDING_NUMBER_MAXIMUM_PRIMITIVE_COUNT,
  GPU_WINDING_NUMBER_MAXIMUM_QUERY_COUNT,
  GPU_WINDING_NUMBER_MAXIMUM_TILE_BUDGET,
  GPU_WINDING_NUMBER_TILE_SIZE
} from './winding-number-parameters';

const WINDING_NUMBER_STATUS_FIELDS = [
  'iterationCount',
  'converged',
  'iterationLimitReached'
] as const;

export type GPUWindingNumberOutput = {
  /** Signed winding, including any partial sum. NaN for invalid rows. */
  windingNumber: GraphDataView<'float32'>;
  /** One if validity is one and the published signed winding is at least the threshold. */
  inside: GraphDataView<'uint32'>;
  /** Zero at a detected boundary, for nonfinite values, or for malformed processed geometry. */
  validity: GraphDataView<'uint32'>;
  /** Scalar counts and flags for tile traversal, independent of row validity. */
  status: Readonly<Required<GPUIterationStatusPort>>;
};

export type GPUWindingNumberMeshInput = {
  kind: 'triangle-mesh';
  positions: GraphDataView<'float32x3'>;
  /** Vertex rows for each oriented triangle. Outward triples contribute positive winding. */
  triangles: GraphDataView<'uint32x3'>;
  queries: GraphDataView<'float32x3'>;
};

export type GPUWindingNumberRingInput = {
  kind: 'polygon-rings';
  positions: GraphDataView<'float32x2'>;
  /** Prefix offsets spanning all vertices. Each ring closes implicitly. CCW winding is positive. */
  ringOffsets: GraphDataView<'uint32'>;
  queries: GraphDataView<'float32x2'>;
};

export type GPUWindingNumberProps = {
  id?: string;
  /** Use one common Cartesian coordinate frame. Geographic angles are unsupported. */
  spatialContext?: GPUSpatialContext;
  /** Maximum iterations per query, in [0, 256]. One iteration processes up to 64 primitives. Defaults to 64. */
  maximumIterations?: number;
  /** One float32 signed inside threshold. When omitted, the threshold is 0.5. */
  parameters?: GraphDataView<'float32'>;
  output: GPUWindingNumberOutput;
} & (GPUWindingNumberMeshInput | GPUWindingNumberRingInput);

/**
 * Exhaustive signed winding number of each query in one mesh or ring collection.
 * Uses a fixed primitive order, with one bounded pass per tile. A short budget publishes the
 * prefix sum and provisional classification, with convergence zero and iterationLimitReached one.
 * Ambiguous orientation and boundary decisions use exact predicates on the supplied coordinates.
 * Winding accumulates in float32, so classification close to the threshold is sensitive to
 * rounding. Degenerate primitives contribute zero.
 * This reference contributor accepts up to 65,536 queries and 16,384 triangles or ring edges.
 *
 * Compile-time: id, spatialContext, kind, maximumIterations, packed view shapes and parameters presence.
 * Per-frame: position, index, offset and query contents, and the threshold in parameters.
 */
export class GPUWindingNumber implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  readonly spatialContext: GPUSpatialContext;
  private readonly props: GPUWindingNumberProps;
  private readonly primitiveCount: number;
  private readonly processedTileCount: number;

  constructor(props: GPUWindingNumberProps) {
    const common = captureConstructionFields(props, [
      'id',
      'kind',
      'spatialContext',
      'maximumIterations',
      'parameters',
      'output'
    ]);
    const id = common.id ?? 'winding-number';
    this.id = id;
    validateOption(id, 'kind', common.kind, ['triangle-mesh', 'polygon-rings']);
    validateRequirement(id, Boolean(common.output), 'output must supply the caller-owned views');
    const output = captureConstructionFields(common.output, [
      'windingNumber',
      'inside',
      'validity',
      'status'
    ]);
    validateRequirement(
      id,
      Boolean(output.status),
      'output.status must supply the three status views'
    );
    validateStatusFields(
      id,
      output.status,
      WINDING_NUMBER_STATUS_FIELDS,
      name =>
        `output.status.${String(name)} is unsupported; use iterationCount, converged or iterationLimitReached`
    );
    const status = captureConstructionFields(output.status, WINDING_NUMBER_STATUS_FIELDS);
    this.spatialContext = resolveGPUSpatialContext(`${id} spatialContext`, common.spatialContext);
    const {frame} = this.spatialContext;
    const crsFrame = frame?.crs ? createGPUSpatialFrameFromCRS(frame.crs) : undefined;
    validateRequirement(
      id,
      frame?.unit?.degreesPerUnit === undefined &&
        crsFrame?.unit?.degreesPerUnit === undefined &&
        !['EPSG:4258', 'EPSG:4269', 'EPSG:4979'].includes(crsFrame?.id ?? ''),
      'spatialContext.frame must identify Cartesian coordinates'
    );
    const captured = {
      ...common,
      spatialContext: this.spatialContext,
      output: Object.freeze({...output, status})
    };
    const input: GPUWindingNumberProps =
      common.kind === 'triangle-mesh'
        ? Object.freeze({
            ...captured,
            kind: common.kind,
            ...captureConstructionFields(props as GPUWindingNumberMeshInput, [
              'positions',
              'triangles',
              'queries'
            ])
          })
        : Object.freeze({
            ...captured,
            kind: common.kind,
            ...captureConstructionFields(props as GPUWindingNumberRingInput, [
              'positions',
              'ringOffsets',
              'queries'
            ])
          });
    this.props = input;
    const coordinateFormat = input.kind === 'triangle-mesh' ? 'float32x3' : 'float32x2';
    validateSinglePackedView(input.positions, [coordinateFormat], `${id} positions`);
    validateSinglePackedView(input.queries, [coordinateFormat], `${id} queries`);
    validateCapacity(
      id,
      'queries.length',
      input.queries.length,
      0,
      GPU_WINDING_NUMBER_MAXIMUM_QUERY_COUNT
    );
    if (input.kind === 'triangle-mesh') {
      validateSinglePackedView(input.triangles, ['uint32x3'], `${id} triangles`);
      validateCapacity(
        id,
        'triangles.length',
        input.triangles.length,
        0,
        GPU_WINDING_NUMBER_MAXIMUM_PRIMITIVE_COUNT
      );
      validateCapacity(
        id,
        'positions.length',
        input.positions.length,
        input.triangles.length > 0 ? 1 : 0,
        GPU_WINDING_NUMBER_MAXIMUM_MESH_POSITION_COUNT
      );
      this.primitiveCount = input.triangles.length;
    } else {
      validateSinglePackedView(input.ringOffsets, ['uint32'], `${id} ringOffsets`);
      validateCapacity(
        id,
        'positions.length',
        input.positions.length,
        input.positions.length === 0 ? 0 : 3,
        GPU_WINDING_NUMBER_MAXIMUM_PRIMITIVE_COUNT
      );
      validateCapacity(
        id,
        'ringOffsets.length',
        input.ringOffsets.length,
        input.positions.length === 0 ? 1 : 2,
        Math.floor(input.positions.length / 3) + 1
      );
      this.primitiveCount = input.positions.length;
    }
    if (input.parameters !== undefined) {
      validateSinglePackedView(input.parameters, ['float32'], `${id} parameters`);
      validateViewLength(id, 'parameters', input.parameters, 1);
    }
    const outputs = this.getOutputViews();
    for (const [name, view] of Object.entries(outputs)) {
      validateSinglePackedView(
        view,
        [name === 'output.windingNumber' ? 'float32' : 'uint32'],
        `${id} ${name}`
      );
      if (name.startsWith('output.status.')) {
        validateViewLength(id, name, view, 1);
      } else {
        validateRequirement(
          id,
          view.length >= input.queries.length,
          `${name}.length must be at least queries.length (${input.queries.length})`
        );
      }
    }
    const maximumIterations =
      common.maximumIterations === undefined
        ? GPU_WINDING_NUMBER_DEFAULT_TILE_BUDGET
        : common.maximumIterations;
    validateCapacity(
      id,
      'maximumIterations',
      maximumIterations,
      0,
      GPU_WINDING_NUMBER_MAXIMUM_TILE_BUDGET
    );
    this.processedTileCount =
      input.queries.length === 0
        ? 0
        : Math.min(
            maximumIterations,
            Math.ceil(this.primitiveCount / GPU_WINDING_NUMBER_TILE_SIZE)
          );
    const boundOutputs = this.getOutputViews(true);
    validateGraphOutputsDisjointFromInputs(id, outputs, this.getInputViews());
    validateDisjointWritableViews(id, boundOutputs, {strictAlignedBindings: true});
    validateWindingImportHandles(id, boundOutputs, this.getInputViews(true));
    const ringNodeCount =
      input.kind === 'polygon-rings' ? 2 + Number(this.processedTileCount > 0) : 0;
    this.estimatedCommandNodeCount =
      input.queries.length === 0 ? 1 : 3 + ringNodeCount + this.processedTileCount;
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    validateGraphViewsBelongToGraph(this.id, graph, [
      ...Object.values(this.getInputViews()),
      ...Object.values(this.getOutputViews())
    ]);
    validateGraphChunkBindingRanges(graph, this.id, {
      ...this.getInputViews(true),
      ...this.getOutputViews(true)
    });
    validateGPUStorageBindingByteLength(
      graph.device,
      this.id,
      'query accumulation',
      this.props.queries.length * 4,
      'reduce queries.length'
    );
    if (this.props.kind === 'polygon-rings' && this.processedTileCount > 0) {
      validateGPUStorageBindingByteLength(
        graph.device,
        this.id,
        'ring edge successors',
        Math.min(this.primitiveCount, this.processedTileCount * GPU_WINDING_NUMBER_TILE_SIZE) * 4,
        'reduce maximumIterations or positions.length'
      );
    }
    return getWindingNumberNodes(graph, {
      id: this.id,
      props: this.props,
      primitiveCount: this.primitiveCount,
      processedTileCount: this.processedTileCount
    });
  }

  private getInputViews(boundOnly = false): Readonly<Record<string, GraphDataView | undefined>> {
    const {props} = this;
    if (boundOnly && props.queries.length === 0) return {};
    const bindsPrimitives = !boundOnly || this.processedTileCount > 0;
    return {
      positions: bindsPrimitives ? props.positions : undefined,
      queries: props.queries,
      parameters: props.parameters,
      ...(props.kind === 'triangle-mesh'
        ? {triangles: bindsPrimitives ? props.triangles : undefined}
        : {ringOffsets: props.ringOffsets})
    };
  }

  private getOutputViews(boundOnly = false): Readonly<Record<string, GraphDataView>> {
    const {output} = this.props;
    return {
      ...(!boundOnly || this.props.queries.length > 0
        ? {
            'output.windingNumber': output.windingNumber,
            'output.inside': output.inside,
            'output.validity': output.validity
          }
        : {}),
      'output.status.iterationCount': output.status.iterationCount,
      'output.status.converged': output.status.converged,
      'output.status.iterationLimitReached': output.status.iterationLimitReached
    };
  }
}

function validateWindingImportHandles(
  id: string,
  outputs: Readonly<Record<string, GraphDataView>>,
  inputs: Readonly<Record<string, GraphDataView | undefined>>
): void {
  // Encode also checks aliases introduced later through buffer overrides.
  const writable = new Map<object, {name: string; handle: GraphDataView['buffer']}>();
  for (const [name, view] of Object.entries({...outputs, ...inputs})) {
    if (!view?.buffer.defaultBuffer) continue;
    const buffer = getCoreDefaultBuffer(view.buffer.defaultBuffer);
    const {handle} = buffer;
    const physical =
      (typeof handle === 'object' && handle !== null) || typeof handle === 'function'
        ? handle
        : buffer;
    const previous = writable.get(physical);
    validateRequirement(
      id,
      !previous || previous.handle === view.buffer,
      `${name} and ${previous?.name} must use one graph handle for the same writable physical buffer`
    );
    if (!previous && Object.hasOwn(outputs, name)) {
      writable.set(physical, {name, handle: view.buffer});
    }
  }
}
