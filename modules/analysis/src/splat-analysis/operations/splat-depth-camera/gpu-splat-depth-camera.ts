// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../../analysis-core/contracts/spatial-context';
import type {
  GPUCandidateStatusPort,
  GPUCompletenessStatusPort
} from '../../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  snapshotConstructionSpatialContext
} from '../../../analysis-core/kernels/construction-snapshot';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateRequirement,
  validateSinglePackedView,
  validateStatusFields,
  validateViewLength
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {GPU_SPLAT_MAXIMUM_RAY_COUNT, type GPUSplatRaycastOutput} from '../gpu-splat-raycast';
import {
  createSplatDepthCameraAxialNode,
  createSplatDepthCameraSampleNode,
  createSplatDepthCameraStatusNode
} from './splat-depth-camera-kernels';
import {
  GPU_SPLAT_DEPTH_CAMERA_PARAMETER_LENGTH,
  SPLAT_DEPTH_CAMERA_ID
} from './splat-depth-camera-parameters';

const HIT_FIELDS = ['hitDistances', 'hitNormals', 'rowStatus'] as const;
const OUTPUT_FIELDS = ['range', 'incidenceAngle', 'validity', 'axialDepth'] as const;
const STATUS_FIELDS = ['candidateOverflow', 'complete'] as const;

/** Raycast destinations to use as camera inputs. Supply all four views from the same batch. */
export type GPUSplatDepthCameraRaycast = Required<
  Pick<GPUSplatRaycastOutput, (typeof HIT_FIELDS)[number]>
> & {
  status: Required<GPUCandidateStatusPort>;
};

/** The camera's caller-owned scalar status, rewritten on each submission. */
export type GPUSplatDepthCameraStatus = Required<
  GPUCandidateStatusPort & GPUCompletenessStatusPort
>;

/** One row per ray in input order, with one uint32 validity word per return. */
export type GPUSplatDepthCameraOutput = {
  /** Measured radial range in scene units. NaN when validity is zero. */
  range: GraphDataView<'float32'>;
  /** Optional measured camera-axis Z in scene units. NaN without a valid forward return. */
  axialDepth?: GraphDataView<'float32'>;
  /** Clean acute incidence angle in radians, measured from the normal. NaN when invalid. */
  incidenceAngle: GraphDataView<'float32'>;
  /** One for a measured return. Zero for a miss, rejected input, clipped range or dropout. */
  validity: GraphDataView<'uint32'>;
  /** candidateOverflow forwards raycast loss. complete also requires usable camera settings. */
  status: GPUSplatDepthCameraStatus;
};

export type GPUSplatDepthCameraProps = {
  id?: string;
  /** Local planar Cartesian scene context with a common linear unit along each axis. */
  spatialContext?: GPUSpatialContext;
  /** The same origin-direction raycast inputs, in the same row (pixel) order. */
  directions: GraphDataView<'float32x3'>;
  /**
   * One scene-space camera +Z direction. Ray origins must share the camera origin's axial
   * coordinate. Supply together with output.axialDepth.
   */
  cameraForward?: GraphDataView<'float32x3'>;
  /** Use first-surface or another selected-hit mode whose distances and normals correspond. */
  raycast: GPUSplatDepthCameraRaycast;
  /** Exactly seven packed words from getGPUSplatDepthCameraParameterValues. */
  parameters: GraphDataView<'uint32'>;
  /** Packed destinations disjoint from inputs, with non-overlapping writable bindings. */
  output: GPUSplatDepthCameraOutput;
};

/**
 * Measures one radial range per ray from an origin-direction GPUSplatRaycast. Use 'first-surface'
 * for opacity-threshold occlusion, and pass the same directions to both contributors. The caller
 * creates and orders the pixel rays. Configure the raycast segment for the desired hit selection
 * interval; camera clipping rejects the selected hit and cannot search for another one.
 *
 * Incidence comes from the selected Gaussian's shortest axis, using the acute angle to the ray.
 * Finite, nonzero directions and normals use the splat family's significand-based normalization,
 * including vectors that mix normal and subnormal float32 components.
 * A clean range inside the inclusive interval receives incidence-dependent dropout and optional
 * Gaussian error, then optional half-up quantization. The measured value must also be in the
 * inclusive interval. A disabled noise model preserves each accepted clean range exactly.
 * Truncated rows publish no measurement. The batch can contain usable rows when other rays
 * overflow. complete certifies that the adapter finished with usable settings and no reported
 * raycast candidate loss; misses and simulated dropouts are ordinary complete results.
 *
 * Per-frame: all bound view contents, including the seed, clipping and noise parameters.
 * Compile-time: id, spatialContext, view shapes and identities, and ray count (0 through
 * GPU_SPLAT_MAXIMUM_RAY_COUNT). Single packed views. No traversal, scratch, or readback.
 */
export class GPUSplatDepthCamera implements GPUCommandNodeProducer {
  readonly id: string;
  readonly spatialContext: GPUSpatialContext;
  readonly estimatedCommandNodeCount: number;

  private readonly plan: Pick<
    GPUSplatDepthCameraProps,
    'directions' | 'cameraForward' | 'raycast' | 'parameters' | 'output'
  >;
  private readonly views: Readonly<Record<string, GraphDataView>>;

  constructor(props: GPUSplatDepthCameraProps) {
    const {
      id = SPLAT_DEPTH_CAMERA_ID,
      spatialContext,
      directions,
      cameraForward,
      raycast,
      parameters,
      output
    } = captureConstructionFields(props, [
      'id',
      'spatialContext',
      'directions',
      'cameraForward',
      'raycast',
      'parameters',
      'output'
    ]);
    this.id = id;
    this.spatialContext = snapshotConstructionSpatialContext(
      resolveGPUSpatialContext(`${id} spatialContext`, spatialContext, {
        coordinateSpaces: ['planar'],
        metrics: ['native'],
        measure: 'distance'
      })
    );
    validateRequirement(
      id,
      raycast != null && typeof raycast === 'object',
      'raycast must contain hit and status views'
    );
    validateRequirement(
      id,
      output != null && typeof output === 'object',
      'output must contain measurement and status views'
    );
    const {status: raycastStatus, ...hitViews} = captureConstructionFields(raycast, [
      ...HIT_FIELDS,
      'status'
    ]);
    const {status: outputStatus, ...measurementViews} = captureConstructionFields(output, [
      ...OUTPUT_FIELDS,
      'status'
    ]);
    validateRequirement(
      id,
      raycastStatus != null && typeof raycastStatus === 'object',
      'raycast.status must contain a one-row uint32 candidateOverflow view'
    );
    validateStatusFields(
      id,
      raycastStatus,
      ['candidateOverflow'],
      field => `raycast.status.${String(field)} must be candidateOverflow`
    );
    const capturedRaycastStatus = captureConstructionFields(raycastStatus, ['candidateOverflow']);
    validateRequirement(
      id,
      outputStatus != null && typeof outputStatus === 'object',
      'output.status must contain two named one-row uint32 views'
    );
    validateStatusFields(
      id,
      outputStatus,
      STATUS_FIELDS,
      field => `output.status.${String(field)} must be one of ${STATUS_FIELDS.join(', ')}`
    );
    const capturedOutputStatus = captureConstructionFields(outputStatus, STATUS_FIELDS);

    validateSinglePackedView(directions, ['float32x3'], `${id} directions`, id);
    const rayCount = directions.length;
    validateCapacity(id, 'directions rows', rayCount, 0, GPU_SPLAT_MAXIMUM_RAY_COUNT);
    validateSinglePackedView(parameters, ['uint32'], `${id} parameters`, id);
    validateViewLength(id, 'parameters', parameters, GPU_SPLAT_DEPTH_CAMERA_PARAMETER_LENGTH);
    const {axialDepth} = measurementViews;
    validateRequirement(
      id,
      (cameraForward !== undefined) === (axialDepth !== undefined),
      'cameraForward and output.axialDepth must be supplied together'
    );
    if (cameraForward !== undefined) {
      validateSinglePackedView(cameraForward, ['float32x3'], `${id} cameraForward`, id);
      validateViewLength(id, 'cameraForward', cameraForward, 1);
    }

    const rowViews = {
      'raycast.hitDistances': {view: hitViews.hitDistances, format: 'float32'},
      'raycast.hitNormals': {view: hitViews.hitNormals, format: 'float32x3'},
      'raycast.rowStatus': {view: hitViews.rowStatus, format: 'uint32'},
      'output.range': {view: measurementViews.range, format: 'float32'},
      ...(axialDepth !== undefined
        ? {'output.axialDepth': {view: axialDepth, format: 'float32'} as const}
        : {}),
      'output.incidenceAngle': {view: measurementViews.incidenceAngle, format: 'float32'},
      'output.validity': {view: measurementViews.validity, format: 'uint32'}
    } as const;
    for (const [name, {view, format}] of Object.entries(rowViews)) {
      validateSinglePackedView(view, [format], `${id} ${name}`, id);
      validateViewLength(id, name, view, rayCount);
    }
    const upstreamLoss = {
      'raycast.status.candidateOverflow': capturedRaycastStatus.candidateOverflow
    };
    const statusViews = {
      'output.status.candidateOverflow': capturedOutputStatus.candidateOverflow,
      'output.status.complete': capturedOutputStatus.complete
    };
    for (const [name, view] of Object.entries({...upstreamLoss, ...statusViews})) {
      validateSinglePackedView(view, ['uint32'], `${id} ${name}`, id);
      validateViewLength(id, name, view, 1);
    }

    const inputs = {
      directions,
      ...(cameraForward ? {cameraForward} : {}),
      parameters,
      'raycast.hitDistances': hitViews.hitDistances,
      'raycast.hitNormals': hitViews.hitNormals,
      'raycast.rowStatus': hitViews.rowStatus,
      ...upstreamLoss
    };
    const measurements = {
      'output.range': measurementViews.range,
      'output.incidenceAngle': measurementViews.incidenceAngle,
      'output.validity': measurementViews.validity
    };
    const destinations = {
      ...measurements,
      ...(axialDepth ? {'output.axialDepth': axialDepth} : {}),
      ...statusViews
    };
    validateGraphOutputsDisjointFromInputs(id, destinations, inputs);
    if (rayCount > 0) {
      validateDisjointWritableViews(id, measurements, {strictAlignedBindings: true});
      if (axialDepth) {
        validateRequirement(
          id,
          axialDepth.buffer !== measurementViews.range.buffer,
          'output.axialDepth must use a different buffer from output.range'
        );
      }
    }
    validateDisjointWritableViews(id, statusViews, {strictAlignedBindings: true});
    // Measurement and status kernels run separately. Their logical outputs still cannot overlap.
    validateDisjointWritableViews(id, destinations, {separateDispatches: true});

    this.plan = {
      directions,
      cameraForward,
      parameters,
      raycast: {...hitViews, status: capturedRaycastStatus},
      output: {...measurementViews, status: capturedOutputStatus}
    };
    this.views = {...inputs, ...destinations};
    this.estimatedCommandNodeCount = rayCount > 0 ? 2 + Number(axialDepth !== undefined) : 1;
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, plan} = this;
    validateGraphViewsBelongToGraph(id, graph, Object.values(this.views));
    validateGraphChunkBindingRanges(
      graph,
      id,
      plan.directions.length > 0
        ? this.views
        : {
            parameters: plan.parameters,
            'raycast.status.candidateOverflow': plan.raycast.status.candidateOverflow,
            'output.status.candidateOverflow': plan.output.status.candidateOverflow,
            'output.status.complete': plan.output.status.complete
          }
    );
    const nodes: GPUCommandNode<Parameters>[] = [];
    if (plan.directions.length > 0) {
      nodes.push(createSplatDepthCameraSampleNode(graph, id, plan));
      if (plan.cameraForward && plan.output.axialDepth) {
        nodes.push(
          createSplatDepthCameraAxialNode(
            graph,
            id,
            plan.directions,
            plan.cameraForward,
            plan.output.range,
            plan.output.axialDepth
          )
        );
      }
    }
    nodes.push(createSplatDepthCameraStatusNode(graph, id, plan));
    return nodes;
  }
}
