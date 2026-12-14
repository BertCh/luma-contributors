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
import type {GPUInvalidStatusPort, GPUStatusScalar} from '../../analysis-core/contracts/status';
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
  GPU_SPLAT_TRANSFORM_MAXIMUM_ROWS
} from './gpu-splat-transform-validity';
import {SPLAT_COVARIANCE_WGSL} from './splat-covariance-wgsl';
import {GPU_SPLAT_DEFAULT_SUPPORT_SIGMA} from './splat-limits';
import {
  snapshotSplatScene,
  validateSplatScene,
  validateSplatWritableStatus,
  type GPUSplatScene
} from './splat-scene';

const IDENTIFIER = 'gpu-splat-selection';
const STATUS_FIELDS = ['keptCount', 'invalidCount'] as const;
const CLASS_LIST_OFFSET = 20;
const CLASS_COUNT_OFFSET = 19;
const SUPPORT_SIGMA_OFFSET = 18;

/** Maximum semantic class comparisons per row, keeping the per-thread search short and bounded. */
export const GPU_SPLAT_SELECTION_MAXIMUM_CLASSES = 32;

/** Uint32 parameter words, including 32 exact uint32 class IDs and bitcast float32 geometry. */
export const GPU_SPLAT_SELECTION_PARAMETER_LENGTH =
  CLASS_LIST_OFFSET + GPU_SPLAT_SELECTION_MAXIMUM_CLASSES;

/** Criteria and semantic list capacity fixed when a selection graph is built. */
export type GPUSplatSelectionCriteria = {
  /** Enable the oriented box test. */
  box?: boolean;
  /** Enable the sphere test. */
  sphere?: boolean;
  /** Enable the closed opacity interval. */
  opacityRange?: boolean;
  /** Enable the closed interval on the largest one-sigma axis. */
  largestScaleRange?: boolean;
  /** Enable membership filtering against scene.semanticIds. */
  classes?: {
    /** Include listed classes or exclude them. */
    mode: 'include' | 'exclude';
    /** Maximum number of IDs per frame, from 0 through GPU_SPLAT_SELECTION_MAXIMUM_CLASSES. */
    capacity: number;
  };
};

/** Per-frame numbers for the enabled splat selection criteria. */
export type GPUSplatSelectionSettings = {
  /** Oriented box in scene units, with a local-to-scene rotation in [w, x, y, z] order. */
  box?: {
    center: readonly [number, number, number];
    halfSizes: readonly [number, number, number];
    rotation: readonly [number, number, number, number];
  };
  /** Sphere in scene units. */
  sphere?: {center: readonly [number, number, number]; radius: number};
  /** Inclusive minimum and maximum opacity in [0, 1]. */
  opacityRange?: readonly [number, number];
  /** Inclusive minimum and maximum largest one-sigma axis, in scene units. */
  largestScaleRange?: readonly [number, number];
  /** Exact uint32 IDs, including 0xffffffff when the unclassified category should match. */
  classIds?: readonly number[];
  /** Multiplier for the bounding sphere in extent mode. Defaults to 3. */
  supportSigma?: number;
};

function validateSelectionCriteria(id: string, criteria: GPUSplatSelectionCriteria): void {
  validateRequirement(id, criteria != null, 'criteria must be given');
  if (criteria.classes) {
    const {mode, capacity} = criteria.classes;
    validateRequirement(
      id,
      mode === 'include' || mode === 'exclude',
      "criteria.classes.mode must be 'include' or 'exclude'"
    );
    validateCapacity(
      id,
      'criteria.classes.capacity',
      capacity,
      0,
      GPU_SPLAT_SELECTION_MAXIMUM_CLASSES,
      'GPU_SPLAT_SELECTION_MAXIMUM_CLASSES'
    );
  }
}

function validateSelectionVector(name: string, values: readonly number[], length: number): void {
  validateRequirement(
    IDENTIFIER,
    values?.length === length,
    `${name} must have ${length} components`
  );
  for (let index = 0; index < length; index++) {
    validateFiniteNumber(IDENTIFIER, `${name}[${index}]`, values[index]);
  }
}

function validateSelectionInterval(
  name: string,
  range: readonly [number, number],
  opacity: boolean
): void {
  validateSelectionVector(name, range, 2);
  validateRequirement(
    IDENTIFIER,
    range[0] >= 0 && range[0] <= range[1] && (!opacity || range[1] <= 1),
    `${name} must be an ordered inclusive interval ${opacity ? 'in [0, 1]' : 'of nonnegative scales'}`
  );
}

/**
 * Packs the per-frame settings for the same criteria used at construction. The box uses words
 * 0–9 (centre, half sizes, rotation), sphere 10–13 (centre, radius), opacity 14–15,
 * largest scale 16–17, supportSigma 18, class count 19, and exact class IDs 20–51.
 * The box quaternion is binary-scaled for normalization on the GPU.
 * Omitted enabled class IDs are an empty list. Enabled geometric and range criteria require values.
 */
export function getGPUSplatSelectionParameterValues(
  criteria: GPUSplatSelectionCriteria,
  settings: GPUSplatSelectionSettings
): Uint32Array {
  validateSelectionCriteria(IDENTIFIER, criteria);
  const values = new Uint32Array(GPU_SPLAT_SELECTION_PARAMETER_LENGTH);
  const floats = new Float32Array(values.buffer);
  if (criteria.box) {
    const box = settings.box;
    validateRequirement(IDENTIFIER, box != null, 'box must be given when criteria.box is enabled');
    validateSelectionVector('box.center', box.center, 3);
    validateSelectionVector('box.halfSizes', box.halfSizes, 3);
    validateRequirement(
      IDENTIFIER,
      box.halfSizes.every(size => size >= 0),
      'box.halfSizes must be nonnegative'
    );
    floats.set(box.center, 0);
    floats.set(box.halfSizes, 3);
    floats.set(getSplatTransformQuaternionWords(IDENTIFIER, 'box.rotation', box.rotation), 6);
  }
  if (criteria.sphere) {
    const sphere = settings.sphere;
    validateRequirement(
      IDENTIFIER,
      sphere != null,
      'sphere must be given when criteria.sphere is enabled'
    );
    validateSelectionVector('sphere.center', sphere.center, 3);
    validateFiniteNumber(IDENTIFIER, 'sphere.radius', sphere.radius);
    validateRequirement(IDENTIFIER, sphere.radius >= 0, 'sphere.radius must be nonnegative');
    floats.set(sphere.center, 10);
    floats[13] = sphere.radius;
  }
  if (criteria.opacityRange) {
    const range = settings.opacityRange;
    validateRequirement(
      IDENTIFIER,
      range != null,
      'opacityRange must be given when criteria.opacityRange is enabled'
    );
    validateSelectionInterval('opacityRange', range, true);
    floats.set(range, 14);
  }
  if (criteria.largestScaleRange) {
    const range = settings.largestScaleRange;
    validateRequirement(
      IDENTIFIER,
      range != null,
      'largestScaleRange must be given when criteria.largestScaleRange is enabled'
    );
    validateSelectionInterval('largestScaleRange', range, false);
    floats.set(range, 16);
  }
  const supportSigma = settings.supportSigma ?? GPU_SPLAT_DEFAULT_SUPPORT_SIGMA;
  validateFiniteNumber(IDENTIFIER, 'supportSigma', supportSigma);
  validateRequirement(IDENTIFIER, supportSigma >= 0, 'supportSigma must be nonnegative');
  floats[SUPPORT_SIGMA_OFFSET] = supportSigma;
  if (criteria.classes) {
    const classIds = settings.classIds ?? [];
    validateCapacity(
      IDENTIFIER,
      'classIds.length',
      classIds.length,
      0,
      criteria.classes.capacity,
      'criteria.classes.capacity'
    );
    for (let index = 0; index < classIds.length; index++) {
      validateCapacity(IDENTIFIER, `classIds[${index}]`, classIds[index], 0);
    }
    values[CLASS_COUNT_OFFSET] = classIds.length;
    values.set(classIds, CLASS_LIST_OFFSET);
  }
  return values;
}

/** Caller-owned mask and scalar counts, rewritten on every run. */
export type GPUSplatSelectionOutput = {
  /** One uint32 per scene row: 1 keeps and 0 rejects. */
  mask: GraphDataView<'uint32'>;
  /** Exact counts for kept rows and unmasked invalid input rows. */
  status: Required<Pick<GPUInvalidStatusPort, 'invalidCount'>> & {
    /** Number of ones in the sparse mask. Use the mask to identify the kept rows. */
    keptCount: GPUStatusScalar;
  };
};

/** Construction ports of {@link GPUSplatSelection}. */
export type GPUSplatSelectionProps = {
  /** Graph node and scratch resource ID prefix. */
  id?: string;
  /** Decoded packed scene columns. Class filtering requires scene.semanticIds. */
  scene: GPUSplatScene;
  /** Criteria and class list capacity fixed for this graph. */
  criteria: GPUSplatSelectionCriteria;
  /** Centre tests by default, or conservative Gaussian extent tests. */
  regionMode?: 'centers' | 'extent';
  /** Per-frame settings packed by {@link getGPUSplatSelectionParameterValues}. */
  parameters: GraphDataView<'uint32'>;
  /** Local Cartesian context, defaulting to native planar coordinates. */
  spatialContext?: GPUSpatialContext;
  /** Mask and status destinations on separate buffers. */
  output: GPUSplatSelectionOutput;
};

/**
 * Selects valid Gaussian splats that pass the input mask and every enabled criterion. In box
 * space, centre mode tests abs(Rᵀ(p − c)) ≤ halfSizes componentwise. A sphere tests length(p − c)
 * ≤ radius. In centre mode, a sphere with a packed float32 radius of zero requires exact equality
 * of all three represented centre coordinates, including subnormals. Both signs of zero compare
 * equal. Exactness applies after float32 packing. Even adjacent subnormal words are distinct.
 * Extent mode uses a circumscribing sphere of radius supportSigma × max(scale): test
 * its radius against the nearest point of the box, or add it to the sphere radius for a
 * centre-distance test. The latter mode conservatively keeps some ellipsoids that miss a region.
 * Range endpoints and spatial boundaries are inclusive. Empty class lists exclude no classes
 * in exclude mode and keep no classes in include mode.
 *
 * Per-frame: scene contents and numeric settings in parameters. Compile-time: id, criteria
 * presence and class mode/capacity, regionMode, spatialContext, view identities and shapes,
 * and output. No chunked columns, geographic coordinates or footprint polygon test. The
 * calculations use float32 in a local Cartesian scene frame.
 *
 * A positive-radius sphere can keep a centre just outside its boundary. For radius 5 about
 * the origin, (3, 4, 2^-26) can compare equal to the boundary when the smallest squared
 * displacement rounds away in the sum of minor-axis squares.
 *
 * Invalid and masked rows have zero output mask. status.keptCount counts ones in the full-length
 * output mask. status.invalidCount counts unmasked invalid input rows. Both are rewritten
 * on every run.
 *
 * GPU_SPLAT_TRANSFORM_MAXIMUM_ROWS = 8,388,608 keeps the quaternion column within one default
 * storage binding (128 MiB). Actual aligned bindings must fit the target device.
 * GPU_SPLAT_SELECTION_MAXIMUM_CLASSES = 32 bounds the number of class comparisons per row.
 */
export class GPUSplatSelection implements GPUCommandNodeProducer {
  /** Graph node and scratch resource ID prefix. */
  readonly id: string;
  /** Number of command nodes for the fixed scene shape. */
  readonly estimatedCommandNodeCount: number;
  /** Snapshotted construction ports and criteria. */
  readonly props: Readonly<GPUSplatSelectionProps>;

  /** Validates input and output shapes, criteria and context before declaring work. */
  constructor(props: GPUSplatSelectionProps) {
    const fields = captureConstructionFields(props, [
      'id',
      'scene',
      'criteria',
      'regionMode',
      'parameters',
      'spatialContext',
      'output'
    ]);
    const id = fields.id ?? IDENTIFIER;
    this.id = id;
    validateRequirement(id, fields.criteria != null, 'criteria must be given');
    const criteriaFields = captureConstructionFields(fields.criteria, [
      'box',
      'sphere',
      'opacityRange',
      'largestScaleRange',
      'classes'
    ]);
    const criteria = Object.freeze({
      ...criteriaFields,
      classes: criteriaFields.classes
        ? captureConstructionFields(criteriaFields.classes, ['mode', 'capacity'])
        : undefined
    });
    validateSelectionCriteria(id, criteria);
    const regionMode = fields.regionMode ?? 'centers';
    validateRequirement(
      id,
      regionMode === 'centers' || regionMode === 'extent',
      "regionMode must be 'centers' or 'extent'"
    );
    validateRequirement(id, fields.scene != null, 'scene must be given');
    const scene = snapshotSplatScene(fields.scene);
    const rowCount = validateSplatScene(id, scene, {semanticIds: Boolean(criteria.classes)});
    validateCapacity(
      id,
      'scene.positions.length',
      rowCount,
      0,
      GPU_SPLAT_TRANSFORM_MAXIMUM_ROWS,
      'GPU_SPLAT_TRANSFORM_MAXIMUM_ROWS'
    );
    validateSinglePackedView(fields.parameters, ['uint32'], `${id} parameters`);
    validateViewLength(id, 'parameters', fields.parameters, GPU_SPLAT_SELECTION_PARAMETER_LENGTH);
    validateRequirement(id, fields.output != null, 'output must be given');
    const output = captureConstructionFields(fields.output, ['mask', 'status']);
    validateSplatWritableStatus(id, output.status, STATUS_FIELDS);
    const status = captureConstructionFields(output.status, STATUS_FIELDS);
    const outputs = {
      'output.mask': output.mask,
      'output.status.keptCount': status.keptCount,
      'output.status.invalidCount': status.invalidCount
    };
    for (const [name, view] of Object.entries(outputs)) {
      validateSinglePackedView(view, ['uint32'], `${id} ${name}`);
      validateViewLength(id, name, view, name === 'output.mask' ? rowCount : 1);
      validateGraphOutputsDisjointFromInputs(
        id,
        {[name]: view},
        Object.fromEntries(Object.entries(outputs).filter(([otherName]) => otherName !== name))
      );
    }
    validateGraphOutputsDisjointFromInputs(id, outputs, {
      ...Object.fromEntries(Object.entries(scene).map(([name, view]) => [`scene.${name}`, view])),
      parameters: fields.parameters
    });
    this.props = Object.freeze({
      ...fields,
      scene,
      criteria,
      regionMode,
      spatialContext: resolveGPUSpatialContext(id, fields.spatialContext, {
        coordinateSpaces: ['planar'],
        metrics: ['native']
      }),
      output: Object.freeze({...output, status})
    });
    this.estimatedCommandNodeCount =
      rowCount === 0 ? 2 : 2 + 2 * getSplatTransformReductionNodeCount(rowCount);
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  /** Declares validity, mask evaluation and both parallel reductions. */
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {scene, criteria, parameters, output} = this.props;
    const extent = this.props.regionMode === 'extent';
    const rowCount = scene.positions.length;
    const {keptCount, invalidCount} = output.status;
    const operation = 'GPUSplatSelection';
    const statusViews = {
      'output.status.keptCount': keptCount,
      'output.status.invalidCount': invalidCount
    };
    validateGraphViewsBelongToGraph(this.id, graph, [
      ...Object.values(scene),
      parameters,
      output.mask,
      keptCount,
      invalidCount
    ]);
    if (rowCount === 0) {
      validateGraphChunkBindingRanges(graph, this.id, statusViews);
      return Object.entries(statusViews).map(([name, view]) =>
        createFillNode(graph, {
          id: `${this.id}-clear-${name}`,
          operation,
          view,
          type: 'u32',
          value: '0u'
        })
      );
    }
    const usesPosition = Boolean(criteria.box || criteria.sphere);
    const usesExactSphereCenter = Boolean(criteria.sphere && !extent);
    const usesScale = Boolean(criteria.largestScaleRange || (extent && usesPosition));
    const usesParameters = usesPosition || usesScale || criteria.opacityRange || criteria.classes;
    const semanticIds = criteria.classes ? scene.semanticIds : undefined;
    validateGraphChunkBindingRanges(graph, this.id, {
      ...statusViews,
      'scene.positions': scene.positions,
      'scene.scales': scene.scales,
      'scene.rotations': scene.rotations,
      'scene.opacities': scene.opacities,
      'scene.mask': scene.mask,
      'scene.semanticIds': semanticIds,
      parameters: usesParameters ? parameters : undefined,
      'output.mask': output.mask
    });
    validateGPUStorageBindingByteLength(
      graph.device,
      this.id,
      'invalid row flags',
      rowCount * 4,
      'reduce scene.positions.length'
    );
    const invalidRows = createTransientView(graph, `${this.id}-invalid-rows`, 'uint32', rowCount);
    const sphereDistanceTest = `let sphereDelta = getSelectionDisplacement(position, readParameterVector(10u));
let sphereRadius = readParameter(13u) * sphereDelta.w;
let sphereSupport = getSelectionSupport(supportSigma, supportScale, sphereDelta.w);
if (!isWithinSelectionRadius(sphereDelta.xyz, sphereRadius, sphereSupport)) { return; }`;
    const sphereTest = extent
      ? sphereDistanceTest
      : `// Subtraction can flush a nonzero subnormal displacement. Read the stored words.
if ((parameters[parametersOffset + 13u] & 0x7fffffffu) == 0u) {
  let sphereCenterWords = vec3u(parameters[parametersOffset + 10u], parameters[parametersOffset + 11u], parameters[parametersOffset + 12u]);
  let zero = vec3u(0u);
  let magnitudeMask = vec3u(0x7fffffffu);
  let canonicalPosition = select(positionWords, zero, (positionWords & magnitudeMask) == zero);
  let canonicalCenter = select(sphereCenterWords, zero, (sphereCenterWords & magnitudeMask) == zero);
  if (!all(canonicalPosition == canonicalCenter)) { return; }
} else {
${sphereDistanceTest}
}`;
    return [
      createSplatTransformValidityNode(graph, this.id, operation, scene, invalidRows),
      createWGSLKernelNode(graph, {
        id: `${this.id}-select`,
        operation,
        // contract-allow: single-invocation row-local semantic IDs only; capacity is validated against GPU_SPLAT_SELECTION_MAXIMUM_CLASSES = 32.
        invocationCount: rowCount,
        bindings: [
          {name: 'invalidRows', view: invalidRows, type: 'u32', access: 'read'},
          {name: 'outputMask', view: output.mask, type: 'u32', access: 'read_write'},
          ...(usesParameters
            ? [{name: 'parameters', view: parameters, type: 'u32', access: 'read'} as const]
            : []),
          ...(usesPosition
            ? [
                {
                  name: 'positions',
                  view: scene.positions,
                  type: usesExactSphereCenter ? 'u32' : 'f32',
                  access: 'read'
                } as const
              ]
            : []),
          ...(usesScale
            ? [{name: 'scales', view: scene.scales, type: 'f32', access: 'read'} as const]
            : []),
          ...(criteria.opacityRange
            ? [{name: 'opacities', view: scene.opacities, type: 'f32', access: 'read'} as const]
            : []),
          ...(scene.mask
            ? [{name: 'sceneMask', view: scene.mask, type: 'u32', access: 'read'} as const]
            : []),
          ...(semanticIds
            ? [{name: 'semanticIds', view: semanticIds, type: 'u32', access: 'read'} as const]
            : [])
        ],
        declarations: usesParameters
          ? `${SPLAT_COVARIANCE_WGSL}
fn readParameter(word: u32) -> f32 {
  return bitcast<f32>(parameters[parametersOffset + word]);
}
fn readParameterVector(word: u32) -> vec3f {
  return vec3f(readParameter(word), readParameter(word + 1u), readParameter(word + 2u));
}
fn getSelectionDisplacement(position: vec3f, center: vec3f) -> vec4f {
  let delta = position - center;
  // Leave room for the rotation, norm and radius addition at the upper end of float32.
  if (any(abs(delta) > vec3f(0x1p125))
      || !isSplatFinite(delta.x) || !isSplatFinite(delta.y) || !isSplatFinite(delta.z)) {
    return vec4f(position * 0.25 - center * 0.25, 0.25);
  }
  return vec4f(delta, 1.0);
}
fn getSelectionBoxDisplacement(delta: vec3f, rotation: vec4f) -> vec3f {
  let axes = getSplatRotationMatrix(rotation);
  let magnitudes = abs(rotation.yzw);
  let activeAxes = u32(magnitudes.x > 0.0) + u32(magnitudes.y > 0.0) + u32(magnitudes.z > 0.0);
  if (activeAxes == 1u && abs(rotation.x) == max(max(magnitudes.x, magnitudes.y), magnitudes.z)) {
    // Compare exact axis-aligned box faces directly in scene coordinates. Even with an
    // exact zero diagonal, a rounded off-diagonal can move a point across a face.
    return vec3f(dot(sign(axes[0]), delta), dot(sign(axes[1]), delta), dot(sign(axes[2]), delta));
  }
  return transpose(axes) * delta;
}
fn isWithinSelectionRadius(delta: vec3f, radius: f32, support: f32) -> bool {
  let lengths = abs(delta);
  let planarMaximum = max(lengths.x, lengths.y);
  let major = max(planarMaximum, lengths.z);
  let minor = vec2f(min(lengths.x, lengths.y), min(planarMaximum, lengths.z));
  if (major == 0.0 || !isSplatFinite(support)) { return true; }
  let baseRadius = max(radius, support);
  let padding = min(radius, support);
  if (major == baseRadius && padding == 0.0) { return all(minor == vec2f(0.0)); }

  // Square only after rescaling all lengths by the same power of two. Compare the
  // minor-axis squares against the factored difference (base + padding)^2 - major^2.
  // Keeping padding separate preserves a small support at a large region boundary.
  let shift = clamp(-frexp(max(major, baseRadius)).exp, -126, 126);
  let wide = ldexp(major, shift);
  let base = ldexp(baseRadius, shift);
  let extra = ldexp(padding, shift);
  let sides = ldexp(minor, vec2i(shift));
  let sideSquares = dot(sides, sides);
  let gap = ldexp(baseRadius - major, shift);
  if (major > baseRadius) {
    return sideSquares <= (extra + gap) * (base + wide + extra);
  }
  return sideSquares - gap * (base + wide) <= extra * (2.0 * base + extra);
}
fn getSelectionSupport(sigma: f32, scale: f32, factor: f32) -> f32 {
  // Scale the larger operand first so a small scale or sigma does not underflow prematurely.
  return (max(sigma, scale) * factor) * min(sigma, scale);
}`
          : '',
        body: `outputMask[outputMaskOffset + index] = 0u;
if (invalidRows[invalidRowsOffset + index] != 0u${scene.mask ? ' || sceneMask[sceneMaskOffset + index] == 0u' : ''}) { return; }
${
  usesScale
    ? `let scaleIndex = scalesOffset + 3u * index;
let largestScale = max(max(scales[scaleIndex], scales[scaleIndex + 1u]), scales[scaleIndex + 2u]);
${criteria.largestScaleRange ? 'if (largestScale < readParameter(16u) || largestScale > readParameter(17u)) { return; }' : ''}`
    : ''
}
${
  criteria.opacityRange
    ? `let opacity = opacities[opacitiesOffset + index];
if (opacity < readParameter(14u) || opacity > readParameter(15u)) { return; }`
    : ''
}
${
  criteria.box || criteria.sphere
    ? `let positionIndex = positionsOffset + 3u * index;
${
  criteria.sphere && !extent
    ? `let positionWords = vec3u(positions[positionIndex], positions[positionIndex + 1u], positions[positionIndex + 2u]);
let position = bitcast<vec3f>(positionWords);`
    : `let position = vec3f(positions[positionIndex], positions[positionIndex + 1u], positions[positionIndex + 2u]);`
}
${
  extent
    ? `let supportSigma = readParameter(${SUPPORT_SIGMA_OFFSET}u);
let supportScale = largestScale;`
    : 'let supportSigma = 0.0; let supportScale = 0.0;'
}
${
  criteria.box
    ? `let boxDelta = getSelectionDisplacement(position, readParameterVector(0u));
let boxRotation = vec4f(readParameter(6u), readParameter(7u), readParameter(8u), readParameter(9u));
let boxExcess = abs(getSelectionBoxDisplacement(boxDelta.xyz, boxRotation)) - readParameterVector(3u) * boxDelta.w;
let boxSupport = getSelectionSupport(supportSigma, supportScale, boxDelta.w);
if (!isWithinSelectionRadius(max(boxExcess, vec3f(0.0)), 0.0, boxSupport)) { return; }`
    : ''
}
${criteria.sphere ? sphereTest : ''}
`
    : ''
}
${
  criteria.classes
    ? `let semanticId = semanticIds[semanticIdsOffset + index];
let classCount = min(parameters[parametersOffset + ${CLASS_COUNT_OFFSET}u], ${criteria.classes.capacity}u);
var classMatches = false;
for (var classIndex = 0u; classIndex < classCount; classIndex++) {
  if (semanticId == parameters[parametersOffset + ${CLASS_LIST_OFFSET}u + classIndex]) {
    classMatches = true;
    break;
  }
}
if (classMatches != bool(${Number(criteria.classes.mode === 'include')}u)) { return; }`
    : ''
}
outputMask[outputMaskOffset + index] = 1u;`
      }),
      ...new GPUReduction({
        id: `${this.id}-kept-count`,
        input: output.mask,
        output: keptCount,
        operation: 'sum'
      }).getCommandNodes(graph),
      ...new GPUReduction({
        id: `${this.id}-invalid-count`,
        input: invalidRows,
        output: invalidCount,
        operation: 'sum'
      }).getCommandNodes(graph)
    ];
  }
}
