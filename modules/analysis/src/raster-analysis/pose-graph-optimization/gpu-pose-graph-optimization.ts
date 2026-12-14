// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core/api';
import {
  getViewElementOffset,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPUSolverStatusPort} from '../../analysis-core/contracts/inference';
import {
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import {getKnownGPUSpatialFrameUnit} from '../../analysis-core/contracts/spatial-frame';
import {getGraphViewPhysicalBufferIdentity} from '../../analysis-core/graph-support/buffer-identity';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCommandNodeBudget,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  EDGE_BLOCK_WORDS,
  EDGE_TERM_WORDS,
  NODE_ITERATE_WORDS,
  NODE_SYSTEM_WORDS,
  NODE_TERM_WORDS
} from './pose-graph-optimization-kernels';
import {
  estimatePoseGraphOptimizationNodes,
  getPoseGraphOptimizationNodes
} from './pose-graph-optimization-nodes';
import {
  POSE_GRAPH_INFORMATION_WORD_COUNT,
  POSE_GRAPH_OPTIMIZATION_ID,
  POSE_GRAPH_PARAMETER_COUNT,
  POSE_GRAPH_WORDS_PER_POSE,
  resolvePoseGraphOptimizationShape,
  type PoseGraphOptimizationShape
} from './pose-graph-optimization-parameters';

export type GPUPoseGraphOptimizationStatus = Required<GPUSolverStatusPort> & {
  /** One for a usable retained estimate on convergence or an iteration-budget exit. */
  validity: GraphDataView<'uint32'>;
};

export type GPUPoseGraphOptimizationOutput = {
  /** Last accepted world-to-camera 3×4 matrices. The first input record is copied word for word. */
  worldToCamera: GraphDataView<'float32'>;
  /** Sum of retained robust edge losses, or NaN if no usable objective was evaluated. */
  objective: GraphDataView<'float32'>;
  /** Five distinct one-word destinations. See POSE_GRAPH_TERMINATION for code values. */
  status: GPUPoseGraphOptimizationStatus;
};

export type GPUPoseGraphOptimizationProps = PoseGraphOptimizationShape & {
  id?: string;
  /** Local Cartesian scene with translation in metres. */
  spatialContext?: GPUSpatialContext;
  /** Twelve row-major [R | t] words per node, mapping the local world's points into the node frame. */
  initialWorldToCamera: GraphDataView<'float32'>;
  /** One [source, destination] per edge. Endpoints must be distinct and in range. */
  edgeNodes: GraphDataView<'uint32x2'>;
  /** 21 words per edge. SPD information in the solver's residual frame, lower triangle, rotation first. */
  information: GraphDataView<'float32'>;
  /** CSR start per node plus a sentinel equal to 2 * edgeCount. */
  rowOffsets: GraphDataView<'uint32'>;
  /** Increasing 2 * edge + side per row. Side 0 is source and 1 is destination. */
  incidences: GraphDataView<'uint32'>;
  /** Values from getGPUPoseGraphOptimizationParameterValues. */
  parameters: GraphDataView<'float32'>;
  output: GPUPoseGraphOptimizationOutput;
} & (
    | {
        /** Twelve row-major words per edge, mapping destination camera points into the source camera. */
        destinationToSource: GraphDataView<'float32'>;
        sourceToDestination?: never;
      }
    | {
        destinationToSource?: never;
        /** Twelve words per edge, mapping source camera points into the destination, as in depth odometry. */
        sourceToDestination: GraphDataView<'float32'>;
      }
  );

type PoseGraphSnapshot = Readonly<
  Omit<
    GPUPoseGraphOptimizationProps,
    keyof PoseGraphOptimizationShape | 'output' | 'destinationToSource' | 'sourceToDestination'
  > &
    Required<PoseGraphOptimizationShape> & {
      measurement: Readonly<{
        port: 'destinationToSource' | 'sourceToDestination';
        records: GraphDataView<'float32'>;
      }>;
      output: Readonly<
        Omit<GPUPoseGraphOptimizationOutput, 'status'> & {
          status: Readonly<GPUPoseGraphOptimizationStatus>;
        }
      >;
    }
>;

const STATUS_FIELDS = [
  'code',
  'validity',
  'iterationCount',
  'converged',
  'iterationLimitReached'
] as const;

/**
 * Sparse SE(3) Gauss–Newton or adaptive Marquardt optimization with a fixed first pose.
 * Losses act on the Mahalanobis radius of Log(Z^-1 Ti^-1 Tj), using camera-to-world Ti and Tj
 * internally and a destination-to-source measurement Z. Increments are right-multiplied
 * SE(3) exponentials. Both odometry and loop constraints use the shared matrix layout.
 *
 * Compile-time: ID, spatial context, node and edge counts, outer and linear iteration
 * budgets and the port layouts. Per-frame: buffer contents, loss and tolerances.
 * Invalid data are reported via GPU status. Later gated rounds preserve the last accepted pose
 * and objective. All pose, graph, and solver data stay GPU-resident between dispatches.
 * Every squared whitened edge residual must fit finite float32, including for robust losses
 * and zero-round objective queries. An out-of-range initial objective yields the diverged code and NaN.
 */
export class GPUPoseGraphOptimization implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  readonly props: PoseGraphSnapshot;

  constructor(props: GPUPoseGraphOptimizationProps) {
    const snapshot = captureConstructionFields(props, [
      'id',
      'spatialContext',
      'nodeCount',
      'edgeCount',
      'maximumIterations',
      'maximumLinearIterations',
      'initialWorldToCamera',
      'edgeNodes',
      'destinationToSource',
      'sourceToDestination',
      'information',
      'rowOffsets',
      'incidences',
      'parameters',
      'output'
    ]);
    const id = snapshot.id ?? POSE_GRAPH_OPTIMIZATION_ID;
    const shape = resolvePoseGraphOptimizationShape(id, snapshot);
    const {destinationToSource, sourceToDestination, ...fixedProps} = snapshot;
    const measurementRecords = destinationToSource ?? sourceToDestination;
    validateRequirement(
      id,
      measurementRecords != null && !(destinationToSource != null && sourceToDestination != null),
      'exactly one of destinationToSource and sourceToDestination must supply a packed pose view'
    );
    const measurementPort =
      destinationToSource != null ? 'destinationToSource' : 'sourceToDestination';
    const measurement = Object.freeze({port: measurementPort, records: measurementRecords});
    const spatialContext = resolveGPUSpatialContext(
      `${id} spatialContext`,
      snapshot.spatialContext === undefined
        ? {coordinateSpace: 'planar', metric: 'native', units: 'meters'}
        : snapshot.spatialContext,
      {
        coordinateSpaces: ['planar'],
        metrics: ['native'],
        units: ['meters'],
        measure: 'distance'
      }
    );

    const frame = spatialContext.frame;
    const unit =
      frame?.unit ??
      (frame?.crs ? getKnownGPUSpatialFrameUnit(frame.crs.trim().toUpperCase()) : undefined);
    validateRequirement(
      id,
      unit?.metersPerUnit === undefined || unit.metersPerUnit === 1,
      'spatialContext.frame.unit.metersPerUnit must be 1 for metre poses and measurements'
    );

    validateRequirement(
      id,
      snapshot.output != null && typeof snapshot.output === 'object',
      'output must supply worldToCamera, objective and status views'
    );
    const output = captureConstructionFields(snapshot.output, [
      'worldToCamera',
      'objective',
      'status'
    ]);
    validateRequirement(
      id,
      output.status != null && typeof output.status === 'object',
      'output.status must supply code, validity, iterationCount, converged and iterationLimitReached'
    );
    const status = captureWritableStatusFields(id, output.status, STATUS_FIELDS);
    const inputs = {
      initialWorldToCamera: snapshot.initialWorldToCamera,
      edgeNodes: snapshot.edgeNodes,
      [measurementPort]: measurementRecords,
      information: snapshot.information,
      rowOffsets: snapshot.rowOffsets,
      incidences: snapshot.incidences,
      parameters: snapshot.parameters
    };
    const outputs = {
      'output.worldToCamera': output.worldToCamera,
      'output.objective': output.objective,
      'output.status.code': status.code,
      'output.status.validity': status.validity,
      'output.status.iterationCount': status.iterationCount,
      'output.status.converged': status.converged,
      'output.status.iterationLimitReached': status.iterationLimitReached
    };
    const {nodeCount, edgeCount, maximumIterations, maximumLinearIterations} = shape;
    const layouts = [
      [
        'initialWorldToCamera',
        inputs.initialWorldToCamera,
        'float32',
        nodeCount * POSE_GRAPH_WORDS_PER_POSE
      ],
      ['edgeNodes', inputs.edgeNodes, 'uint32x2', edgeCount],
      [measurementPort, measurementRecords, 'float32', edgeCount * POSE_GRAPH_WORDS_PER_POSE],
      ['information', inputs.information, 'float32', edgeCount * POSE_GRAPH_INFORMATION_WORD_COUNT],
      ['rowOffsets', inputs.rowOffsets, 'uint32', nodeCount + 1],
      ['incidences', inputs.incidences, 'uint32', 2 * edgeCount],
      ['parameters', inputs.parameters, 'float32', POSE_GRAPH_PARAMETER_COUNT],
      [
        'output.worldToCamera',
        output.worldToCamera,
        'float32',
        nodeCount * POSE_GRAPH_WORDS_PER_POSE
      ],
      ['output.objective', output.objective, 'float32', 1],
      ...STATUS_FIELDS.map(field => [`output.status.${field}`, status[field], 'uint32', 1] as const)
    ] as const;
    for (const [name, view, format, length] of layouts) {
      validateSinglePackedView(view, [format], {id, contributor: 'GPUPoseGraphOptimization'}, name);
      validateViewLength(id, name, view, length);
      validateRequirement(
        id,
        (view.buffer.usage & Buffer.STORAGE) !== 0,
        `${name} buffer usage must include Buffer.STORAGE`
      );
    }
    const outputStorage = new Map<object, string>();
    for (const [name, view] of Object.entries(outputs)) {
      const identity = getGraphViewPhysicalBufferIdentity(view);
      const previous = outputStorage.get(identity);
      validateRequirement(
        id,
        previous === undefined,
        `${name} must use storage distinct from ${previous}`
      );
      outputStorage.set(identity, name);
    }
    validateGraphOutputsDisjointFromInputs(id, outputs, inputs);
    this.estimatedCommandNodeCount = estimatePoseGraphOptimizationNodes(
      nodeCount,
      maximumIterations,
      maximumLinearIterations
    );
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
    this.id = id;
    this.props = Object.freeze({
      ...fixedProps,
      ...shape,
      measurement,
      spatialContext,
      output: Object.freeze({...output, status})
    });
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props} = this;
    const {output, nodeCount, edgeCount} = props;
    const views = {
      initialWorldToCamera: props.initialWorldToCamera,
      edgeNodes: props.edgeNodes,
      [props.measurement.port]: props.measurement.records,
      information: props.information,
      rowOffsets: props.rowOffsets,
      incidences: props.incidences,
      parameters: props.parameters,
      'output.worldToCamera': output.worldToCamera,
      'output.objective': output.objective,
      ...Object.fromEntries(
        STATUS_FIELDS.map(field => [`output.status.${field}`, output.status[field]])
      )
    };
    validateGraphViewsBelongToGraph(id, graph, Object.values(views));
    const hint = 'reduce nodeCount or edgeCount, or use a device with a larger binding limit';
    for (const [name, view] of Object.entries(views)) {
      validateGPUStorageBindingByteLength(
        graph.device,
        id,
        name,
        getViewElementOffset(view) * 4 + view.length * view.rowByteLength,
        hint
      );
    }
    for (const [name, words] of [
      ['edge blocks', EDGE_BLOCK_WORDS * edgeCount],
      ['information factors', 36 * edgeCount],
      ['edge reduction terms', EDGE_TERM_WORDS * edgeCount],
      ['node system', NODE_SYSTEM_WORDS * nodeCount],
      ['node iterates', NODE_ITERATE_WORDS * nodeCount],
      ['node reduction terms', NODE_TERM_WORDS * nodeCount]
    ] as const) {
      validateGPUStorageBindingByteLength(graph.device, id, name, words * 4, hint);
    }
    return getPoseGraphOptimizationNodes(graph, id, props);
  }
}
