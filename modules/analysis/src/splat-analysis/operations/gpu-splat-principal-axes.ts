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
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../analysis-core/kernels/graph-chunk-dispatch';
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
import {createSpatialStatisticsParameterNodes} from '../../analysis-core/kernels/spatial-statistics-parameter-nodes';
import {
  createFillNode,
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {SPLAT_AXIS_DOMINANT_COMPONENT_WGSL} from './gpu-splat-principal-axes-dominant-component-wgsl';
import {SPLAT_COVARIANCE_WGSL} from './splat-covariance-wgsl';
import {
  snapshotSplatScene,
  validateSplatScene,
  validateSplatWritableStatus,
  type GPUSplatScene
} from './splat-scene';

const IDENTIFIER = 'gpu-splat-principal-axes';
const DEFAULT_DEGENERACY_TOLERANCE = 1e-5;
// At the row cap the published sum needs at most three 256-way passes and a publish.
const MAXIMUM_REDUCTION_NODES = 4;
const STATUS_FIELDS = ['invalidCount'] as const;

/** Maximum scene rows so the six covariance words per row fit in a 128 MiB binding. */
export const GPU_SPLAT_PRINCIPAL_AXES_MAXIMUM_ROWS = 5592405;

/** Number of packed float32 covariance words per scene row. */
export const GPU_SPLAT_PRINCIPAL_AXES_COVARIANCE_STRIDE = 6;

/** Number of packed parameter words: the relative eigenvalue degeneracy tolerance. */
export const GPU_SPLAT_PRINCIPAL_AXES_PARAMETER_LENGTH = 1;

/** Upper bound on elongation and flattening, keeping the ratio denominator away from zero. */
export const GPU_SPLAT_PRINCIPAL_AXES_MAXIMUM_RATIO = 1000000;

/** Status bit 1: unmasked row failed scene validation. */
export const GPU_SPLAT_PRINCIPAL_AXES_STATUS_INVALID = 1;
/** Status bit 2: the input mask excluded the row before validation. */
export const GPU_SPLAT_PRINCIPAL_AXES_STATUS_MASKED = 2;
/** Status bit 4: the relative gap of at least one adjacent pair is within the tolerance. */
export const GPU_SPLAT_PRINCIPAL_AXES_STATUS_DEGENERATE = 4;
/** Status bit 8: a valid unmasked row has a largest variance that exceeds float32. */
export const GPU_SPLAT_PRINCIPAL_AXES_STATUS_VARIANCE_OVERFLOW = 8;

const EXCLUDED_ROW_BITS =
  GPU_SPLAT_PRINCIPAL_AXES_STATUS_INVALID |
  GPU_SPLAT_PRINCIPAL_AXES_STATUS_MASKED |
  GPU_SPLAT_PRINCIPAL_AXES_STATUS_VARIANCE_OVERFLOW;

/** Numeric settings for {@link GPUSplatPrincipalAxes}. */
export type GPUSplatPrincipalAxesSettings = {
  /**
   * Relative eigenvalue gap in [0, 1], inclusive. Each adjacent pair uses its larger
   * eigenvalue as denominator. Defaults to 1e-5.
   */
  degeneracyTolerance?: number;
};

function packParameters(
  identifier: string,
  {degeneracyTolerance = DEFAULT_DEGENERACY_TOLERANCE}: GPUSplatPrincipalAxesSettings
): Float32Array {
  validateFiniteNumber(identifier, 'degeneracyTolerance', degeneracyTolerance, 0, 1);
  return new Float32Array([degeneracyTolerance]);
}

/** Packs one float32 word for the per-frame degeneracy tolerance. */
export function getGPUSplatPrincipalAxesParameterValues(
  settings: GPUSplatPrincipalAxesSettings = {}
): Float32Array {
  return packParameters(IDENTIFIER, settings);
}

/** Caller-owned outputs in scene row order, all rewritten on each run. */
export type GPUSplatPrincipalAxesOutput = {
  /** Descending covariance eigenvalues, in squared scene units. */
  eigenvalues: GraphDataView<'float32x3'>;
  /** Scene-frame unit eigenvector for the largest eigenvalue. */
  majorAxes?: GraphDataView<'float32x3'>;
  /** Scene-frame unit eigenvector for the middle eigenvalue. */
  middleAxes?: GraphDataView<'float32x3'>;
  /** Scene-frame unit eigenvector for the smallest eigenvalue. */
  minorAxes?: GraphDataView<'float32x3'>;
  /** Packed float32 words, six per row in order xx, xy, xz, yy, yz, zz. */
  covariances: GraphDataView<'float32'>;
  /** Fractional anisotropy, elongation s1/s2 and flattening s2/s3, in that order. */
  anisotropy?: GraphDataView<'float32x3'>;
  /** One word per row: 0 clean, bit 1 invalid, bit 2 masked, bit 4 near-degenerate, bit 8 variance overflow. */
  rowStatus: GraphDataView<'uint32'>;
  /** Optional one-row uint32 invalidCount, counting invalid unmasked rows. */
  status?: Required<Pick<GPUInvalidStatusPort, 'invalidCount'>>;
};

/** Scene, result ports and per-frame settings for {@link GPUSplatPrincipalAxes}. */
export type GPUSplatPrincipalAxesProps = GPUSplatPrincipalAxesSettings & {
  /** Graph node ID prefix and construction error prefix. */
  id?: string;
  /** Gaussian parameters in one packed view per column. */
  scene: GPUSplatScene;
  /** Native planar context in a linear local Cartesian frame. */
  spatialContext?: GPUSpatialContext;
  /** Per-frame settings from the packer. Overrides a literal degeneracyTolerance when supplied. */
  parameters?: GraphDataView<'float32'>;
  /** Caller-owned result views. */
  output: GPUSplatPrincipalAxesOutput;
};

const SCALE_SOURCE = /* wgsl */ `
  let scaleIndex = scalesOffset + 3u * index;
  let scale = vec3f(scales[scaleIndex], scales[scaleIndex + 1u], scales[scaleIndex + 2u]);
  let scaleWords = bitcast<vec3u>(scale);`;

const ROTATION_SOURCE = /* wgsl */ `
  let rotationIndex = rotationsOffset + 4u * index;
  let rotation = vec4f(rotations[rotationIndex], rotations[rotationIndex + 1u],
    rotations[rotationIndex + 2u], rotations[rotationIndex + 3u]);`;

const PRINCIPAL_AXES_WGSL = /* wgsl */ `
// Positive float encodings sort as unsigned integers, even if subnormals flush in arithmetic.
// Adjacent strict exchanges preserve the original axis order on exact ties.
fn getSplatPrincipalOrder(scales: vec3u) -> vec3u {
  var order = vec3u(0u, 1u, 2u);
  if (scales[order.x] < scales[order.y]) { order = order.yxz; }
  if (scales[order.y] < scales[order.z]) { order = order.xzy; }
  if (scales[order.x] < scales[order.y]) { order = order.yxz; }
  return order;
}

fn getSplatPrincipalScaleParts(words: vec2u) -> vec4u {
  let exponents = words >> vec2u(23u);
  let significands = (words & vec2u(0x007fffffu)) |
    select(vec2u(0u), vec2u(0x00800000u), exponents != vec2u(0u));
  return vec4u(significands, max(exponents, vec2u(1u)));
}

fn getSplatPrincipalScaleFraction(smaller: u32, larger: u32) -> f32 {
  let parts = getSplatPrincipalScaleParts(vec2u(smaller, larger));
  // Both input scales are positive, so the divisor significand is in [1, 16777215].
  return ldexp(f32(parts.x) / f32(parts.y), i32(parts.z) - i32(parts.w));
}

fn isSplatPrincipalPairDegenerate(smaller: u32, larger: u32, tolerance: f32) -> bool {
  let parts = getSplatPrincipalScaleParts(vec2u(smaller, larger));
  let exponentGap = parts.w - parts.z;
  let fraction = ldexp(f32(parts.x) / f32(parts.y), -i32(exponentGap));
  var difference = 1.0 - fraction;
  if (exponentGap <= 1u) {
    // Align the significands before subtracting, keeping the near-tie gap exact
    // and preventing reassociation into a rounded quotient subtracted from one.
    let largerAligned = parts.y << exponentGap;
    difference = f32(largerAligned - parts.x) / f32(largerAligned);
  }
  return difference * (1.0 + fraction) <= tolerance;
}
`;

const CAPPED_RATIO_WGSL = /* wgsl */ `
fn getSplatPrincipalCappedRatio(fraction: f32) -> f32 {
  // Fixed output convention (GPU_SPLAT_PRINCIPAL_AXES_MAXIMUM_RATIO).
  let maximumRatio = 1000000.0;
  if (fraction <= 1.0 / maximumRatio) { return maximumRatio; }
  return min(maximumRatio, 1.0 / fraction);
}
`;

const SIGN_WGSL = /* wgsl */ `
fn orientSplatPrincipalAxis(axis: vec3f, rotation: vec4u, localAxis: u32) -> vec3f {
  let dominant = getSplatAxisDominantComponent(axis, rotation, localAxis);
  return select(axis, -axis, axis[dominant] < 0.0);
}
`;

const VALUE_OUTPUT_FIELDS = [
  'covariances',
  'majorAxes',
  'middleAxes',
  'minorAxes',
  'anisotropy'
] as const;

function writeTriplet(name: string, value: string): string {
  return /* wgsl */ `
    let ${name}Value = ${value};
    ${name}[${name}Offset + 3u * index] = ${name}Value.x;
    ${name}[${name}Offset + 3u * index + 1u] = ${name}Value.y;
    ${name}[${name}Offset + 3u * index + 2u] = ${name}Value.z;
  `;
}

function writeCovariance(matrix: string): string {
  const entries = ['[0][0]', '[1][0]', '[2][0]', '[1][1]', '[2][1]', '[2][2]'];
  return entries
    .map(
      (entry, word) =>
        `covariances[covariancesOffset + ${GPU_SPLAT_PRINCIPAL_AXES_COVARIANCE_STRIDE}u * index + ${word}u] = ${matrix}${entry};`
    )
    .join('\n');
}

const COMPUTE_COVARIANCE_WGSL = /* wgsl */ `
fn getSplatPrincipalCovariance(scale: vec3f, rotation: vec4f) -> mat3x3f {
  let largest = max(max(scale.x, scale.y), scale.z);
  if (largest < 0x1p63f) { return getSplatCovariance(scale, rotation); }
  // Near the float32 ceiling, rotation rounding can push an entry over range. Compute
  // at quarter variance and clamp the restored entries to the finite range.
  let quarterCovariance = getSplatCovariance(0.5 * scale, rotation);
  let quarterMaximum = vec3f(bitcast<f32>(0x7e7fffffu));
  return 4.0 * mat3x3f(
    clamp(quarterCovariance[0], -quarterMaximum, quarterMaximum),
    clamp(quarterCovariance[1], -quarterMaximum, quarterMaximum),
    clamp(quarterCovariance[2], -quarterMaximum, quarterMaximum)
  );
}
`;

/**
 * Reports the covariance and principal directions of each Gaussian in the local Cartesian scene
 * frame. For normalized rotation R and one-sigma scales s, Sigma = R diag(s²) Rᵀ. Its descending
 * eigenvalues are λ = (s1², s2², s3²) and its unit eigenvectors are the corresponding columns
 * of R. Exact scale ties retain the original x, y, z order. Each axis is signed to make the
 * quaternion rotation column's largest-magnitude component positive, with exact ties resolved
 * x, y, z before rounding the vector output. When all three axes are requested, right-handedness
 * takes precedence over the minor axis's sign. With tied shortest scales, the minor
 * axis uses the last tied local axis in the stable ordering. GPUSplatShapeStatistics
 * uses the first tied local axis as its normal, so the two directions can be perpendicular.
 *
 * The optional dimensionless triplet is fractional anisotropy
 * sqrt(3/2) × |λ − mean(λ)| / |λ|, elongation s1/s2 and flattening s2/s3. The ratios saturate at
 * GPU_SPLAT_PRINCIPAL_AXES_MAXIMUM_RATIO (1000000) to avoid a tiny divisor.
 *
 * Per-frame: scene contents including mask, and degeneracyTolerance. If parameters is omitted,
 * the constructor setting initializes a graph-owned parameter view.
 * Compile-time: id, spatialContext, all view identities and shapes including optional outputs.
 * The parameters view has exactly
 * GPU_SPLAT_PRINCIPAL_AXES_PARAMETER_LENGTH (1) float32 word. Supply one packed view per scene
 * column with at most GPU_SPLAT_PRINCIPAL_AXES_MAXIMUM_ROWS (5592405) rows to fit the six covariance
 * words per row in 128 MiB. Actual aligned bindings must fit the target device.
 *
 * A zero rowStatus word means the row is usable without a near tie. Bits 1, 2 and 8 mark
 * invalid, masked and variance-overflow rows respectively and stand alone. These rows write zero
 * to all numeric outputs. Masking precedes scene validation. The optional status.invalidCount
 * counts bit 1 only. Bit 4 marks an adjacent eigenvalue gap within the
 * inclusive tolerance relative to the larger eigenvalue of that pair. Gaps are derived from the
 * scales before the variances round. This flag preserves the values and the chosen axes, which
 * may be non-unique. All supplied results are rewritten on every run. Computation is float32:
 * tiny variances can round to zero. Positive scales at or above 2^64 set bit 8.
 * For cross-covariances that nearly cancel, absolute rounding error scales with the sum of the
 * magnitudes of the contributing rotated variances.
 *
 * Use GPUSplatTransform to place coordinates near a local origin. Geographic degrees and chunked
 * inputs are unsupported. This class uses each splat's own covariance without fitting
 * neighbourhoods or rendering. GPUSplatShapeStatistics reports sorted one-sigma lengths,
 * linearity, planarity, sphericity and other shape descriptors.
 */
export class GPUSplatPrincipalAxes implements GPUCommandNodeProducer {
  /** Contributor ID used for graph nodes and validation messages. */
  readonly id: string;
  /** Upper bound on command nodes including the optional reduction. */
  readonly estimatedCommandNodeCount: number;
  /** Resolved native planar coordinate context. */
  readonly spatialContext: GPUSpatialContext;
  private readonly rowCount: number;
  private readonly scene: Readonly<GPUSplatScene>;
  private readonly output: Readonly<GPUSplatPrincipalAxesOutput>;
  private readonly parameters?: GraphDataView<'float32'>;
  private readonly literalParameters?: Float32Array;

  /** Snapshots and validates the scene, settings and result ports. */
  constructor(props: GPUSplatPrincipalAxesProps) {
    const fields = captureConstructionFields(props, [
      'id',
      'scene',
      'spatialContext',
      'parameters',
      'degeneracyTolerance',
      'output'
    ]);
    const identifier = fields.id ?? IDENTIFIER;
    this.id = identifier;
    this.spatialContext = resolveGPUSpatialContext(identifier, fields.spatialContext, {
      coordinateSpaces: ['planar'],
      metrics: ['native']
    });
    validateRequirement(identifier, fields.scene != null, 'scene must be given');
    this.scene = snapshotSplatScene(fields.scene);
    this.rowCount = validateSplatScene(identifier, this.scene);
    validateCapacity(
      identifier,
      'scene.positions.length',
      this.rowCount,
      0,
      GPU_SPLAT_PRINCIPAL_AXES_MAXIMUM_ROWS,
      'GPU_SPLAT_PRINCIPAL_AXES_MAXIMUM_ROWS'
    );
    this.parameters = fields.parameters;
    if (this.parameters) {
      validateSinglePackedView(this.parameters, ['float32'], `${identifier} parameters`);
      validateViewLength(
        identifier,
        'parameters',
        this.parameters,
        GPU_SPLAT_PRINCIPAL_AXES_PARAMETER_LENGTH
      );
    } else {
      this.literalParameters = packParameters(identifier, fields);
    }
    validateRequirement(identifier, fields.output != null, 'output must be given');
    const sourceStatus = fields.output.status;
    if (sourceStatus !== undefined) {
      validateSplatWritableStatus(identifier, sourceStatus, STATUS_FIELDS);
    }
    const output = captureConstructionFields(fields.output, [
      ...VALUE_OUTPUT_FIELDS,
      'eigenvalues',
      'rowStatus'
    ]);
    for (const name of ['eigenvalues', 'covariances', 'rowStatus'] as const) {
      validateRequirement(identifier, output[name] != null, `output.${name} must be given`);
    }
    const status = sourceStatus
      ? captureConstructionFields(sourceStatus, STATUS_FIELDS)
      : undefined;
    if (status) {
      validateRequirement(
        identifier,
        status.invalidCount != null,
        'output.status.invalidCount must be given'
      );
    }
    this.output = Object.freeze({...output, status});
    const {eigenvalues, majorAxes, middleAxes, minorAxes, covariances, anisotropy, rowStatus} =
      this.output;
    for (const [name, view, format, length] of [
      ['output.eigenvalues', eigenvalues, 'float32x3', this.rowCount],
      ['output.majorAxes', majorAxes, 'float32x3', this.rowCount],
      ['output.middleAxes', middleAxes, 'float32x3', this.rowCount],
      ['output.minorAxes', minorAxes, 'float32x3', this.rowCount],
      ['output.anisotropy', anisotropy, 'float32x3', this.rowCount],
      [
        'output.covariances',
        covariances,
        'float32',
        this.rowCount * GPU_SPLAT_PRINCIPAL_AXES_COVARIANCE_STRIDE
      ],
      ['output.rowStatus', rowStatus, 'uint32', this.rowCount],
      ['output.status.invalidCount', status?.invalidCount, 'uint32', 1]
    ] as const) {
      if (view === undefined) continue;
      validateSinglePackedView(view, [format], `${identifier} ${name}`);
      validateViewLength(identifier, name, view, length);
    }

    const described = {
      'output.majorAxes': majorAxes,
      'output.middleAxes': middleAxes,
      'output.minorAxes': minorAxes,
      'output.covariances': covariances,
      'output.anisotropy': anisotropy
    };
    const classified = {'output.eigenvalues': eigenvalues, 'output.rowStatus': rowStatus};
    const outputs = {
      ...described,
      ...classified,
      'output.status.invalidCount': status?.invalidCount
    };
    const {positions, scales, rotations, opacities, mask, colors, semanticIds} = this.scene;
    validateGraphOutputsDisjointFromInputs(identifier, outputs, {
      'scene.positions': positions,
      'scene.scales': scales,
      'scene.rotations': rotations,
      'scene.opacities': opacities,
      'scene.mask': mask,
      'scene.colors': colors,
      'scene.semanticIds': semanticIds,
      parameters: this.parameters
    });
    validateDisjointWritableViews(identifier, outputs, {separateDispatches: true});
    if (this.rowCount > 0) {
      validateDisjointWritableViews(identifier, classified, {strictAlignedBindings: true});
      validateDisjointWritableViews(identifier, described, {strictAlignedBindings: true});
      validateGraphOutputsDisjointFromInputs(identifier, described, {
        'output.rowStatus': rowStatus
      });
    }
    this.estimatedCommandNodeCount = this.rowCount
      ? 2 + Number(!this.parameters) + (status ? 1 + MAXIMUM_REDUCTION_NODES : 0)
      : Number(Boolean(status));
    validateCommandNodeBudget(identifier, this.estimatedCommandNodeCount);
  }

  /** Declares row results and the optional invalid-count reduction for the caller's graph. */
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, rowCount, output, parameters} = this;
    const {positions, scales, rotations, opacities, mask, colors, semanticIds} = this.scene;
    const {
      eigenvalues,
      majorAxes,
      middleAxes,
      minorAxes,
      covariances,
      anisotropy,
      rowStatus,
      status
    } = output;
    const invalidCount = status?.invalidCount;
    const rowBindings = {
      'scene.positions': positions,
      'scene.scales': scales,
      'scene.rotations': rotations,
      'scene.opacities': opacities,
      'scene.mask': mask,
      parameters,
      'output.eigenvalues': eigenvalues,
      'output.majorAxes': majorAxes,
      'output.middleAxes': middleAxes,
      'output.minorAxes': minorAxes,
      'output.covariances': covariances,
      'output.anisotropy': anisotropy,
      'output.rowStatus': rowStatus
    };
    validateGraphViewsBelongToGraph(id, graph, [
      ...Object.values(rowBindings),
      colors,
      semanticIds
    ]);
    validateGraphChunkBindingRanges(graph, id, {
      ...(rowCount > 0 ? rowBindings : {}),
      'output.status.invalidCount': invalidCount
    });
    if (rowCount === 0) {
      return invalidCount
        ? [
            createFillNode(graph, {
              id: `${id}-clear-invalid-count`,
              operation: id,
              view: invalidCount,
              type: 'u32',
              value: '0u'
            })
          ]
        : [];
    }
    if (invalidCount) {
      validateGPUStorageBindingByteLength(
        graph.device,
        id,
        'invalid flags',
        rowCount * 4,
        'use a smaller packed scene'
      );
    }
    const settings = createSpatialStatisticsParameterNodes(
      graph,
      `${id}-parameters`,
      parameters ?? this.literalParameters!
    );
    const axesRequested = majorAxes || middleAxes || minorAxes;
    const rightHanded = Boolean(majorAxes && middleAxes && minorAxes);
    const nodes = [
      ...settings.nodes,
      createWGSLKernelNode(graph, {
        id: `${id}-classify`,
        operation: id,
        invocationCount: rowCount,
        bindings: [
          getWGSLKernelBinding('positions', positions),
          getWGSLKernelBinding('scales', scales),
          getWGSLKernelBinding('rotations', rotations),
          getWGSLKernelBinding('opacities', opacities),
          ...(mask ? [getWGSLKernelBinding('mask', mask)] : []),
          getWGSLKernelBinding('parameters', settings.parameters),
          getWGSLKernelBinding('eigenvalues', eigenvalues, 'read_write'),
          getWGSLKernelBinding('rowStatus', rowStatus, 'read_write')
        ],
        declarations: SPLAT_COVARIANCE_WGSL + PRINCIPAL_AXES_WGSL,
        body: /* wgsl */ `
          let statusIndex = rowStatusOffset + index;
          ${
            mask
              ? `if (mask[maskOffset + index] == 0u) {
                  rowStatus[statusIndex] = ${GPU_SPLAT_PRINCIPAL_AXES_STATUS_MASKED}u;
                  ${writeTriplet('eigenvalues', 'vec3f(0.0)')}
                  return;
                }`
              : ''
          }
          let positionIndex = positionsOffset + 3u * index;
          let position = vec3f(positions[positionIndex], positions[positionIndex + 1u],
            positions[positionIndex + 2u]);
          ${SCALE_SOURCE}
          ${ROTATION_SOURCE}
          if (!isSplatRowValid(position, scale, rotation, opacities[opacitiesOffset + index])) {
            rowStatus[statusIndex] = ${GPU_SPLAT_PRINCIPAL_AXES_STATUS_INVALID}u;
            ${writeTriplet('eigenvalues', 'vec3f(0.0)')}
            return;
          }
          if (any(scaleWords >= vec3u(bitcast<u32>(0x1p64f)))) {
            rowStatus[statusIndex] = ${GPU_SPLAT_PRINCIPAL_AXES_STATUS_VARIANCE_OVERFLOW}u;
            ${writeTriplet('eigenvalues', 'vec3f(0.0)')}
            return;
          }
          let order = getSplatPrincipalOrder(scaleWords);
          let sorted = vec3f(scale[order.x], scale[order.y], scale[order.z]);
          ${writeTriplet('eigenvalues', 'sorted * sorted')}
          let tolerance = parameters[parametersOffset];
          let nearTie = isSplatPrincipalPairDegenerate(scaleWords[order.y], scaleWords[order.x], tolerance)
            || isSplatPrincipalPairDegenerate(scaleWords[order.z], scaleWords[order.y], tolerance);
          rowStatus[statusIndex] = select(0u, ${GPU_SPLAT_PRINCIPAL_AXES_STATUS_DEGENERATE}u, nearTie);
        `
      }),
      createWGSLKernelNode(graph, {
        id: `${id}-describe`,
        operation: id,
        invocationCount: rowCount,
        bindings: [
          getWGSLKernelBinding('scales', scales),
          getWGSLKernelBinding('rotations', rotations),
          getWGSLKernelBinding('rowStatus', rowStatus),
          ...VALUE_OUTPUT_FIELDS.flatMap(name => {
            const view = output[name];
            return view ? [getWGSLKernelBinding(name, view, 'read_write')] : [];
          })
        ],
        declarations:
          SPLAT_COVARIANCE_WGSL +
          COMPUTE_COVARIANCE_WGSL +
          (axesRequested || anisotropy ? PRINCIPAL_AXES_WGSL : '') +
          (axesRequested ? SPLAT_AXIS_DOMINANT_COMPONENT_WGSL + SIGN_WGSL : '') +
          (anisotropy ? CAPPED_RATIO_WGSL : ''),
        body: /* wgsl */ `
          if ((rowStatus[rowStatusOffset + index] & ${EXCLUDED_ROW_BITS}u) != 0u) {
            let missingCovariance = mat3x3f();
            ${writeCovariance('missingCovariance')}
            ${VALUE_OUTPUT_FIELDS.slice(1)
              .map(name => (output[name] ? writeTriplet(name, 'vec3f(0.0)') : ''))
              .join('')}
            return;
          }
          ${SCALE_SOURCE}
          ${ROTATION_SOURCE}
          let covariance = getSplatPrincipalCovariance(scale, rotation);
          ${writeCovariance('covariance')}
          ${axesRequested || anisotropy ? 'let order = getSplatPrincipalOrder(scaleWords);' : ''}
          ${axesRequested ? 'let axes = getSplatRotationMatrix(rotation); let rotationWords = bitcast<vec4u>(rotation);' : ''}
          ${majorAxes ? 'let major = orientSplatPrincipalAxis(axes[order.x], rotationWords, order.x);' : ''}
          ${middleAxes ? 'let middle = orientSplatPrincipalAxis(axes[order.y], rotationWords, order.y);' : ''}
          ${minorAxes ? 'var minor = orientSplatPrincipalAxis(axes[order.z], rotationWords, order.z);' : ''}
          ${rightHanded ? 'if (dot(cross(major, middle), minor) < 0.0) { minor = -minor; }' : ''}
          ${majorAxes ? writeTriplet('majorAxes', 'major') : ''}
          ${middleAxes ? writeTriplet('middleAxes', 'middle') : ''}
          ${minorAxes ? writeTriplet('minorAxes', 'minor') : ''}
          ${
            anisotropy
              ? `
                let middleFraction = getSplatPrincipalScaleFraction(scaleWords[order.y], scaleWords[order.x]);
                let smallestFraction = getSplatPrincipalScaleFraction(scaleWords[order.z], scaleWords[order.x]);
                let flatteningFraction = getSplatPrincipalScaleFraction(scaleWords[order.z], scaleWords[order.y]);
                // Normalize eigenvalues by the largest before squaring, so the norm is in [1, sqrt(3)].
                let variances = vec3f(1.0, middleFraction * middleFraction, smallestFraction * smallestFraction);
                let deviations = variances - vec3f((variances.x + variances.y + variances.z) / 3.0);
                let fractionalAnisotropy = sqrt(1.5 * dot(deviations, deviations) / dot(variances, variances));
                ${writeTriplet(
                  'anisotropy',
                  `vec3f(min(1.0, fractionalAnisotropy),
                    getSplatPrincipalCappedRatio(middleFraction),
                    getSplatPrincipalCappedRatio(flatteningFraction))`
                )}
              `
              : ''
          }
        `
      })
    ];
    if (invalidCount) {
      const invalidFlags = createTransientView(graph, `${id}-invalid-flags`, 'uint32', rowCount);
      nodes.push(
        createWGSLKernelNode(graph, {
          id: `${id}-collect-invalid`,
          operation: id,
          invocationCount: rowCount,
          bindings: [
            getWGSLKernelBinding('rowStatus', rowStatus),
            getWGSLKernelBinding('invalidFlags', invalidFlags, 'read_write')
          ],
          body: /* wgsl */ `
            invalidFlags[invalidFlagsOffset + index] =
              u32((rowStatus[rowStatusOffset + index] & ${GPU_SPLAT_PRINCIPAL_AXES_STATUS_INVALID}u) != 0u);
          `
        }),
        ...new GPUReduction({
          id: `${id}-invalid-count`,
          input: invalidFlags,
          output: invalidCount,
          operation: 'sum'
        }).getCommandNodes(graph)
      );
    }
    return nodes;
  }
}
