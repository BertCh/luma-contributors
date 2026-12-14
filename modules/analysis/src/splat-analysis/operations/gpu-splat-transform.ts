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
} from '../../analysis-core/contracts/spatial-context';
import type {GPUInvalidStatusPort} from '../../analysis-core/contracts/status';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateFiniteNumber,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {createFillNode, createWGSLKernelNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  createSplatTransformValidityNode,
  getSplatTransformReductionNodeCount,
  getSplatTransformQuaternionWords,
  getSplatTransformUnitQuaternion,
  GPU_SPLAT_TRANSFORM_MAXIMUM_ROWS
} from './gpu-splat-transform-validity';
import {getSplatRotationMatrixValues, SPLAT_COVARIANCE_WGSL} from './splat-covariance-wgsl';
import {
  snapshotSplatScene,
  validateSplatScene,
  validateSplatWritableStatus,
  type GPUSplatScene
} from './splat-scene';

const IDENTIFIER = 'gpu-splat-transform';
const STATUS_FIELDS = ['invalidCount'] as const;

/** Float32 parameter words: quaternion, uniform scale, and translation. */
export const GPU_SPLAT_TRANSFORM_PARAMETER_LENGTH = 8;

/** Per-frame similarity in the local Cartesian scene frame. */
export type GPUSplatTransformSettings = {
  /** Rotation quaternion in [w, x, y, z] order. */
  rotation: readonly [number, number, number, number];
  /** Uniform positive multiplier for positions and Gaussian axes. */
  scale: number;
  /** Translation applied after rotation and scale. */
  translation: readonly [number, number, number];
};

/**
 * Packs a finite similarity into eight float32 words: [w, x, y, z, scale, tx, ty, tz].
 * Rotations use unit quaternion words. Near a cancelling matrix diagonal, binary scaling
 * preserves the original component ratios for the shared GPU correction.
 */
export function getGPUSplatTransformParameterValues(
  settings: GPUSplatTransformSettings
): Float32Array {
  const rotationInput = settings.rotation;
  validateRequirement(
    IDENTIFIER,
    rotationInput?.length === 4,
    'rotation must have four finite quaternion components'
  );
  const rotation = [
    rotationInput[0],
    rotationInput[1],
    rotationInput[2],
    rotationInput[3]
  ] as const;
  const unit = getSplatTransformUnitQuaternion(IDENTIFIER, 'rotation', rotation);
  const matrix = getSplatRotationMatrixValues(rotation);
  // Match the shared rotation helper's cancellation band on the three diagonal lanes.
  const packedRotation = [0, 4, 8].some(word => Math.abs(matrix[word]) <= 2 ** -12)
    ? getSplatTransformQuaternionWords(IDENTIFIER, 'rotation', rotation)
    : unit;
  validateFiniteNumber(IDENTIFIER, 'scale', settings.scale);
  validateRequirement(
    IDENTIFIER,
    Math.fround(settings.scale) > 0,
    'scale must be positive in float32'
  );
  validateRequirement(
    IDENTIFIER,
    settings.translation?.length === 3,
    'translation must have three components'
  );
  for (const [index, component] of settings.translation.entries()) {
    validateFiniteNumber(IDENTIFIER, `translation[${index}]`, component);
  }
  return new Float32Array([...packedRotation, settings.scale, ...settings.translation]);
}

/** Caller-owned geometry and invalid input count, rewritten on every run. */
export type GPUSplatTransformOutput = {
  /** Transformed centres, one packed row per input. */
  positions: GraphDataView<'float32x3'>;
  /** Transformed one-sigma lengths, one packed row per input. */
  scales: GraphDataView<'float32x3'>;
  /** Transformed unit quaternions, one packed row per input. */
  rotations: GraphDataView<'float32x4'>;
  /** Number of unmasked invalid input rows. */
  status: Required<Pick<GPUInvalidStatusPort, (typeof STATUS_FIELDS)[number]>>;
};

/** Construction ports of {@link GPUSplatTransform}. */
export type GPUSplatTransformProps = {
  /** Graph node and scratch resource ID prefix. */
  id?: string;
  /** Decoded packed scene columns. */
  scene: GPUSplatScene;
  /** Per-frame similarity packed by {@link getGPUSplatTransformParameterValues}. */
  parameters: GraphDataView<'float32'>;
  /** Local Cartesian context, defaulting to native planar coordinates. */
  spatialContext?: GPUSpatialContext;
  /** Geometry destinations and status on separate buffers. */
  output: GPUSplatTransformOutput;
};

/**
 * Aligns Gaussian splats in a local Cartesian frame by a similarity, p′ = s R p + t.
 * Local one-sigma lengths become s times the input lengths. The orientation is the normalized
 * Hamilton product q_R q, with nonnegative w. For w = 0 the first nonzero vector component is
 * positive, so antipodal representations produce the same orientation.
 *
 * Per-frame: scene contents and parameters (rotation, scale, translation). Compile-time: id,
 * spatialContext, scene and parameter view identities and shapes, and output views. Geographic
 * degrees and chunked columns are unsupported. There is no general affine input because shearing a
 * Gaussian requires an eigendecomposition to recover its axes. Opacity and other attributes are
 * reused from the original scene by the caller.
 *
 * Invalid and masked rows are copied unchanged. status.invalidCount counts unmasked invalid
 * rows and is rewritten each run. GPU arithmetic is float32. Use the
 * translation to place data near a local origin. At 1e6 units the float32 spacing is 0.0625.
 * Keep the scaled, rotated position and final translated position in float32 range.
 * Even an identity transform re-encodes orientations as float32 unit quaternions. Very thin
 * splats whose axes depend on exact cancellation in the source quaternion can change which
 * samples they cover after this re-encoding.
 *
 * GPU_SPLAT_TRANSFORM_MAXIMUM_ROWS = 8,388,608 keeps the packed quaternion column within a
 * default WebGPU storage binding (128 MiB). Actual aligned bindings must fit the target device.
 */
export class GPUSplatTransform implements GPUCommandNodeProducer {
  /** Graph node and scratch resource ID prefix. */
  readonly id: string;
  /** Number of command nodes for the fixed scene shape. */
  readonly estimatedCommandNodeCount: number;
  /** Snapshotted construction ports. */
  readonly props: Readonly<GPUSplatTransformProps>;

  /** Validates the scene, the parameter block and all output shapes before declaring work. */
  constructor(props: GPUSplatTransformProps) {
    const fields = captureConstructionFields(props, [
      'id',
      'scene',
      'parameters',
      'spatialContext',
      'output'
    ]);
    const id = fields.id ?? IDENTIFIER;
    this.id = id;
    validateRequirement(id, fields.scene != null, 'scene must be given');
    const scene = snapshotSplatScene(fields.scene);
    const rowCount = validateSplatScene(id, scene);
    validateCapacity(
      id,
      'scene.positions.length',
      rowCount,
      0,
      GPU_SPLAT_TRANSFORM_MAXIMUM_ROWS,
      'GPU_SPLAT_TRANSFORM_MAXIMUM_ROWS'
    );
    validateSinglePackedView(fields.parameters, ['float32'], `${id} parameters`);
    validateViewLength(id, 'parameters', fields.parameters, GPU_SPLAT_TRANSFORM_PARAMETER_LENGTH);
    validateRequirement(id, fields.output != null, 'output must be given');
    const output = captureConstructionFields(fields.output, [
      'positions',
      'scales',
      'rotations',
      'status'
    ]);
    validateSplatWritableStatus(id, output.status, STATUS_FIELDS);
    const status = captureConstructionFields(output.status, STATUS_FIELDS);
    const outputs = {
      'output.positions': output.positions,
      'output.scales': output.scales,
      'output.rotations': output.rotations,
      'output.status.invalidCount': status.invalidCount
    };
    validateSinglePackedView(output.positions, ['float32x3'], `${id} output.positions`);
    validateSinglePackedView(output.scales, ['float32x3'], `${id} output.scales`);
    validateSinglePackedView(output.rotations, ['float32x4'], `${id} output.rotations`);
    validateSinglePackedView(status.invalidCount, ['uint32'], `${id} output.status.invalidCount`);
    validateViewLength(id, 'output.positions', output.positions, rowCount);
    validateViewLength(id, 'output.scales', output.scales, rowCount);
    validateViewLength(id, 'output.rotations', output.rotations, rowCount);
    validateViewLength(id, 'output.status.invalidCount', status.invalidCount, 1);
    validateGraphOutputsDisjointFromInputs(id, outputs, {
      ...Object.fromEntries(Object.entries(scene).map(([name, view]) => [`scene.${name}`, view])),
      parameters: fields.parameters
    });
    for (const [name, view] of Object.entries(outputs)) {
      validateGraphOutputsDisjointFromInputs(
        id,
        {[name]: view},
        Object.fromEntries(Object.entries(outputs).filter(([otherName]) => otherName !== name))
      );
    }
    this.props = Object.freeze({
      ...fields,
      scene,
      spatialContext: resolveGPUSpatialContext(id, fields.spatialContext, {
        coordinateSpaces: ['planar'],
        metrics: ['native']
      }),
      output: Object.freeze({...output, status})
    });
    this.estimatedCommandNodeCount =
      rowCount === 0 ? 1 : 2 + getSplatTransformReductionNodeCount(rowCount);
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  /** Declares validity, transform and parallel invalid-count work on the supplied graph. */
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {scene, parameters, output} = this.props;
    const rowCount = scene.positions.length;
    const invalidCount = output.status.invalidCount;
    const operation = 'GPUSplatTransform';
    validateGraphViewsBelongToGraph(this.id, graph, [
      ...Object.values(scene),
      parameters,
      output.positions,
      output.scales,
      output.rotations,
      invalidCount
    ]);
    if (rowCount === 0) {
      validateGraphChunkBindingRanges(graph, this.id, {'output.status.invalidCount': invalidCount});
      return [
        createFillNode(graph, {
          id: `${this.id}-clear-invalid`,
          operation,
          view: invalidCount,
          type: 'u32',
          value: '0u'
        })
      ];
    }

    validateGraphChunkBindingRanges(graph, this.id, {
      'scene.positions': scene.positions,
      'scene.scales': scene.scales,
      'scene.rotations': scene.rotations,
      'scene.opacities': scene.opacities,
      'scene.mask': scene.mask,
      parameters,
      'output.positions': output.positions,
      'output.scales': output.scales,
      'output.rotations': output.rotations,
      'output.status.invalidCount': invalidCount
    });
    validateGPUStorageBindingByteLength(
      graph.device,
      this.id,
      'row flags',
      rowCount * 4,
      'reduce scene.positions.length'
    );
    const invalidRows = createTransientView(graph, `${this.id}-invalid-rows`, 'uint32', rowCount);
    const eligibleRows = createTransientView(graph, `${this.id}-eligible-rows`, 'uint32', rowCount);
    return [
      createSplatTransformValidityNode(graph, this.id, operation, scene, invalidRows, eligibleRows),
      createWGSLKernelNode(graph, {
        id: `${this.id}-apply`,
        operation,
        invocationCount: rowCount,
        bindings: [
          {name: 'positions', view: scene.positions, type: 'u32', access: 'read'},
          {name: 'scales', view: scene.scales, type: 'u32', access: 'read'},
          {name: 'rotations', view: scene.rotations, type: 'u32', access: 'read'},
          {name: 'parameters', view: parameters, type: 'f32', access: 'read'},
          {name: 'eligibleRows', view: eligibleRows, type: 'u32', access: 'read'},
          {name: 'outputPositions', view: output.positions, type: 'u32', access: 'read_write'},
          {name: 'outputScales', view: output.scales, type: 'u32', access: 'read_write'},
          {name: 'outputRotations', view: output.rotations, type: 'u32', access: 'read_write'}
        ],
        declarations: SPLAT_COVARIANCE_WGSL,
        body: `let positionIndex = positionsOffset + 3u * index;
let scaleIndex = scalesOffset + 3u * index;
let rotationIndex = rotationsOffset + 4u * index;
var position = vec3u(positions[positionIndex], positions[positionIndex + 1u], positions[positionIndex + 2u]);
var scale = vec3u(scales[scaleIndex], scales[scaleIndex + 1u], scales[scaleIndex + 2u]);
var rotation = vec4u(rotations[rotationIndex], rotations[rotationIndex + 1u], rotations[rotationIndex + 2u], rotations[rotationIndex + 3u]);
if (eligibleRows[eligibleRowsOffset + index] != 0u) {
  let rotationWords = vec4f(parameters[parametersOffset], parameters[parametersOffset + 1u], parameters[parametersOffset + 2u], parameters[parametersOffset + 3u]);
  let frameRotation = getSplatUnitQuaternion(rotationWords);
  let multiplier = parameters[parametersOffset + 4u];
  let translation = vec3f(parameters[parametersOffset + 5u], parameters[parametersOffset + 6u], parameters[parametersOffset + 7u]);
  // Keep the established second normalization for the base matrix. Only the shared
  // diagonal correction uses the original packed component ratios.
  let axes = correctSplatRotationDiagonal(rotationWords,
    getSplatRotationFromUnitQuaternion(getSplatUnitQuaternion(frameRotation)));
  let sourcePosition = bitcast<vec3f>(position);
  var rotatedPosition: vec3f;
  if (multiplier < 1.0) {
    // Scale first so a representable shrinking transform can rotate near-limit coordinates.
    rotatedPosition = axes * (sourcePosition * multiplier);
  } else {
    rotatedPosition = (axes * sourcePosition) * multiplier;
  }
  position = bitcast<vec3u>(rotatedPosition + translation);
  scale = bitcast<vec3u>(multiplier * bitcast<vec3f>(scale));
  // The shared normalizer decodes significands before arithmetic to preserve subnormals.
  let source = getSplatUnitQuaternion(bitcast<vec4f>(rotation));
  let product = getSplatUnitQuaternion(vec4f(
    frameRotation.x * source.x - dot(frameRotation.yzw, source.yzw),
    frameRotation.x * source.yzw + source.x * frameRotation.yzw + cross(frameRotation.yzw, source.yzw)
  ));
  let negative = product.x < 0.0
    || (product.x == 0.0 && (product.y < 0.0
      || (product.y == 0.0 && (product.z < 0.0 || (product.z == 0.0 && product.w < 0.0)))));
  let canonical = select(product, -product, negative);
  rotation = bitcast<vec4u>(select(canonical, vec4f(0.0), canonical == vec4f(0.0)));
}
let targetPositionIndex = outputPositionsOffset + 3u * index;
let targetScaleIndex = outputScalesOffset + 3u * index;
let targetRotationIndex = outputRotationsOffset + 4u * index;
outputPositions[targetPositionIndex] = position.x;
outputPositions[targetPositionIndex + 1u] = position.y;
outputPositions[targetPositionIndex + 2u] = position.z;
outputScales[targetScaleIndex] = scale.x;
outputScales[targetScaleIndex + 1u] = scale.y;
outputScales[targetScaleIndex + 2u] = scale.z;
outputRotations[targetRotationIndex] = rotation.x;
outputRotations[targetRotationIndex + 1u] = rotation.y;
outputRotations[targetRotationIndex + 2u] = rotation.z;
outputRotations[targetRotationIndex + 3u] = rotation.w;`
      }),
      ...new GPUReduction({
        id: `${this.id}-invalid-count`,
        input: invalidRows,
        output: invalidCount,
        operation: 'sum'
      }).getCommandNodes(graph)
    ];
  }
}
