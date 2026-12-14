// luma.gl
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
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../../analysis-core/contracts/spatial-context';
import type {GPUInvalidStatusPort} from '../../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateRequirement
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {
  createFillNode,
  createWGSLKernelNode
} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import {getSplatTransformReductionNodeCount} from '../gpu-splat-transform-validity';
import {validateSplatWritableStatus, type GPUSplatScene} from '../splat-scene';
import {getSplatToTripletBody, SPLAT_TO_TRIPLET_WGSL} from './splat-triplet-kernels';
import {GPU_SPLAT_TRIPLET_MAXIMUM_ROWS} from './splat-triplet-limits';
import {
  createSplatTripletIdentityNode,
  preflightSplatTripletBindings,
  validateSplatTripletOutputBuffers,
  validateSplatTripletView,
  type GPUSplatTripletIdentity
} from './splat-triplet-ports';

const DEFAULT_IDENTIFIER = 'gpu-splat-to-triplet';
const OPERATION = 'GPUSplatToTriplet';
const STATUS_FIELDS = ['invalidCount'] as const;

/** Packed Gaussian geometry and material/source references in a local Cartesian frame. */
export type GPUSplatTripletScene = GPUSplatTripletIdentity &
  Pick<GPUSplatScene, 'positions' | 'scales' | 'rotations' | 'mask'>;

/** Caller-owned triplet rows, identity columns, and diagnostics. */
export type GPUSplatToTripletOutput = GPUSplatTripletIdentity & {
  /** Three float32x3 rows per Gaussian, ordered as centre, first endpoint, second endpoint. */
  positions: GraphDataView<'float32x3'>;
  /** One for a usable triangle at stored precision, zero otherwise. */
  validity: GraphDataView<'uint32'>;
  /** Unmasked rows that lack usable Gaussian geometry or a representable triplet. */
  status: Required<Pick<GPUInvalidStatusPort, (typeof STATUS_FIELDS)[number]>>;
};

/** Construction props for {@link GPUSplatToTriplet}. */
export type GPUSplatToTripletProps = {
  /** Graph node and scratch resource ID prefix. */
  id?: string;
  scene: GPUSplatTripletScene;
  /** Local Cartesian context, defaulting to native planar coordinates. */
  spatialContext?: GPUSpatialContext;
  /** Packed destinations on separate buffers, disjoint from inputs. */
  output: GPUSplatToTripletOutput;
};

/**
 * Converts flat Gaussians to an ordered centre and two in-plane one-sigma endpoints. The
 * shortest local scale is omitted (first X/Y/Z axis wins ties) and may be zero. The remaining
 * axes are visited cyclically after the omitted axis, so triangle winding follows that axis.
 * The rotation follows GPUSplatTransform's normalized [w, x, y, z] local-to-scene convention.
 *
 * Row i owns positions [3i, 3i + 3) and identity row i. Skipped or rejected geometry is zero,
 * and IDs copy through bit for bit. For the float32 differences of stored points, nonzero edge
 * maxima must be in [2^-63, 2^63] and angle sine must exceed 2^-12. Validity certifies triangle
 * usability only. At (8192, 8192, 0), each requested XY scale of 3/2048 rounds to an edge of
 * 1/512, so recovered variances are 16/9 times the originals even though the triangle is valid.
 * Use a local origin where the coordinate spacing is small compared with the retained scales.
 *
 * Compile-time: id, spatialContext, packed view identities and sizes, and presence of a mask.
 * Per-frame: all view contents. All scale values must be finite and nonnegative. A nonzero
 * shortest scale is discarded, so the output represents only the two-axis covariance.
 */
export class GPUSplatToTriplet implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  readonly props: Readonly<GPUSplatToTripletProps>;
  private readonly views;

  constructor(props: GPUSplatToTripletProps) {
    const fields = captureConstructionFields(props, ['id', 'scene', 'spatialContext', 'output']);
    const identifier = fields.id ?? DEFAULT_IDENTIFIER;
    const identity = {id: identifier, contributor: OPERATION};
    validateRequirement(identifier, fields.scene != null, 'scene must be given');
    validateRequirement(identifier, fields.output != null, 'output must be given');
    const scene = captureConstructionFields(fields.scene, [
      'positions',
      'scales',
      'rotations',
      'materialIds',
      'sourceIds',
      'mask'
    ]);
    const outputPorts = captureConstructionFields(fields.output, [
      'positions',
      'validity',
      'materialIds',
      'sourceIds',
      'status'
    ]);
    validateSplatWritableStatus(identifier, outputPorts.status, STATUS_FIELDS);
    const status = captureWritableStatusFields(identifier, outputPorts.status, STATUS_FIELDS);
    const output = Object.freeze({...outputPorts, status});
    validateSplatTripletView(identity, 'scene.positions', scene.positions, 'float32x3');
    const rowCount = scene.positions.length;
    validateCapacity(
      identifier,
      'scene.positions.length',
      rowCount,
      0,
      GPU_SPLAT_TRIPLET_MAXIMUM_ROWS
    );
    validateSplatTripletView(identity, 'scene.scales', scene.scales, 'float32x3', rowCount);
    validateSplatTripletView(identity, 'scene.rotations', scene.rotations, 'float32x4', rowCount);
    validateSplatTripletView(identity, 'scene.materialIds', scene.materialIds, 'uint32', rowCount);
    validateSplatTripletView(identity, 'scene.sourceIds', scene.sourceIds, 'uint32', rowCount);
    if (scene.mask !== undefined) {
      validateSplatTripletView(identity, 'scene.mask', scene.mask, 'uint32', rowCount);
    }
    validateSplatTripletView(
      identity,
      'output.positions',
      output.positions,
      'float32x3',
      3 * rowCount
    );
    validateSplatTripletView(identity, 'output.validity', output.validity, 'uint32', rowCount);
    validateSplatTripletView(
      identity,
      'output.materialIds',
      output.materialIds,
      'uint32',
      rowCount
    );
    validateSplatTripletView(identity, 'output.sourceIds', output.sourceIds, 'uint32', rowCount);
    validateSplatTripletView(
      identity,
      'output.status.invalidCount',
      status.invalidCount,
      'uint32',
      1
    );
    this.views = {
      inputs: {
        'scene.positions': scene.positions,
        'scene.scales': scene.scales,
        'scene.rotations': scene.rotations,
        'scene.materialIds': scene.materialIds,
        'scene.sourceIds': scene.sourceIds,
        'scene.mask': scene.mask
      },
      outputs: {
        'output.positions': output.positions,
        'output.validity': output.validity,
        'output.materialIds': output.materialIds,
        'output.sourceIds': output.sourceIds
      },
      status: {'output.status.invalidCount': status.invalidCount}
    };
    validateSplatTripletOutputBuffers(identifier, this.views.inputs, {
      ...this.views.outputs,
      ...this.views.status
    });
    const spatialContext = resolveGPUSpatialContext(identifier, fields.spatialContext, {
      coordinateSpaces: ['planar'],
      metrics: ['native']
    });
    this.id = identifier;
    this.props = Object.freeze({...fields, scene, output, spatialContext});
    this.estimatedCommandNodeCount =
      rowCount === 0 ? 1 : 2 + getSplatTransformReductionNodeCount(rowCount);
    validateCommandNodeBudget(identifier, this.estimatedCommandNodeCount);
  }

  /** Declares packed triplet conversion, identity copies, and a parallel invalid-count sum. */
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {scene, output} = this.props;
    const rowCount = scene.positions.length;
    const {invalidCount} = output.status;
    const {inputs, outputs, status} = this.views;
    preflightSplatTripletBindings(
      graph,
      this.id,
      inputs,
      outputs,
      status,
      rowCount,
      scene.mask ? 7 : 6
    );
    if (rowCount === 0) {
      return [
        createFillNode(graph, {
          id: `${this.id}-clear-invalid`,
          operation: OPERATION,
          view: invalidCount,
          type: 'u32',
          value: '0u'
        })
      ];
    }
    const invalidRows = createTransientView(graph, `${this.id}-invalid-rows`, 'uint32', rowCount);
    return [
      createWGSLKernelNode(graph, {
        id: `${this.id}-encode`,
        operation: OPERATION,
        invocationCount: rowCount,
        bindings: [
          {name: 'scenePositions', view: scene.positions, type: 'f32', access: 'read'},
          {name: 'sceneScales', view: scene.scales, type: 'f32', access: 'read'},
          {name: 'sceneRotations', view: scene.rotations, type: 'f32', access: 'read'},
          ...(scene.mask
            ? [{name: 'sceneMask', view: scene.mask, type: 'u32', access: 'read'} as const]
            : []),
          {name: 'outputPositions', view: output.positions, type: 'f32', access: 'read_write'},
          {name: 'outputValidity', view: output.validity, type: 'u32', access: 'read_write'},
          {name: 'invalidRows', view: invalidRows, type: 'u32', access: 'read_write'}
        ],
        declarations: SPLAT_TO_TRIPLET_WGSL,
        body: getSplatToTripletBody(Boolean(scene.mask))
      }),
      createSplatTripletIdentityNode(graph, this.id, OPERATION, scene, output),
      ...new GPUReduction({
        id: `${this.id}-sum-invalid`,
        input: invalidRows,
        output: invalidCount,
        operation: 'sum'
      }).getCommandNodes(graph)
    ];
  }
}
