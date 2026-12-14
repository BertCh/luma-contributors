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
import type {GPUInvalidStatusPort, GPUStatusScalar} from '../../analysis-core/contracts/status';
import {
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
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
  getWGSLFloatLiteral,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {SPLAT_COVARIANCE_WGSL} from './splat-covariance-wgsl';
import {
  snapshotSplatScene,
  validateSplatScene,
  validateSplatWritableStatus,
  type GPUSplatScene
} from './splat-scene';
import {
  SPLAT_SHAPE_FACING_WGSL,
  SPLAT_SHAPE_FLAG_WGSL,
  SPLAT_SHAPE_SCALE_WORDS_WGSL
} from './gpu-splat-shape-statistics-numerics';

const SHAPE_STATISTICS_ID = 'gpu-splat-shape-statistics';
const MAXIMUM_FLOAT32 = Math.fround(3.4028234663852886e38);
const MAXIMUM_REDUCTION_NODES = 4;

/** Maximum scene rows so the 16-byte quaternion rows fit a 128 MiB storage binding. */
export const GPU_SPLAT_SHAPE_STATISTICS_MAXIMUM_ROWS = 8388608;

/** Float32 words for four thresholds, an orientation code, and the three viewpoint coordinates. */
export const GPU_SPLAT_SHAPE_STATISTICS_PARAMETER_LENGTH = 8;

/** Status bit 1: unmasked row with an invalid position, scale, rotation or opacity. */
export const GPU_SPLAT_SHAPE_STATISTICS_STATUS_INVALID = 1;
/** Status bit 2: the middle-to-largest scale ratio is below the needle threshold. */
export const GPU_SPLAT_SHAPE_STATISTICS_STATUS_NEEDLE = 2;
/** Status bit 4: the largest scale exceeds the size threshold. */
export const GPU_SPLAT_SHAPE_STATISTICS_STATUS_OVERSIZED = 4;
/** Status bit 8: the row opacity is below the opacity threshold. */
export const GPU_SPLAT_SHAPE_STATISTICS_STATUS_NEAR_TRANSPARENT = 8;
/** Status bit 16: the shortest scale is tied or its relative gap is below the ambiguity threshold. */
export const GPU_SPLAT_SHAPE_STATISTICS_STATUS_AMBIGUOUS_NORMAL = 16;
/** Status bit 32: the input mask excluded this row. */
export const GPU_SPLAT_SHAPE_STATISTICS_STATUS_MASKED = 32;

/** Per-frame shape thresholds and normal orientation. */
export type GPUSplatShapeStatisticsSettings = {
  /** Flag a needle when `s2 / s1` is below this ratio in [0, 1]. Defaults to 0.1. */
  needleThreshold?: number;
  /** Flag when `s1` exceeds this size in scene units. Defaults to the largest finite float32. */
  oversizedThreshold?: number;
  /** Flag when opacity is below this value in [0, 1]. Defaults to 1 / 255. */
  nearTransparentThreshold?: number;
  /** Flag when `(s2 - s3) / s1` is below this ratio in [0, 1]. Defaults to 0.01. */
  ambiguousNormalThreshold?: number;
  /** Keep the axis sign (default), flip toward the viewpoint, or make z nonnegative. */
  orientation?: 'none' | 'viewpoint' | 'up';
  /** Viewpoint in the scene frame. Required with viewpoint orientation. */
  viewpoint?: readonly [number, number, number];
};

/** Packs per-frame settings into float32 words for a caller-owned GPUParameterBuffer. */
export function getGPUSplatShapeStatisticsParameterValues(
  settings: GPUSplatShapeStatisticsSettings = {}
): Float32Array {
  return packShapeParameters(SHAPE_STATISTICS_ID, settings);
}

function packShapeParameters(id: string, settings: GPUSplatShapeStatisticsSettings): Float32Array {
  const {
    needleThreshold = 0.1,
    oversizedThreshold = MAXIMUM_FLOAT32,
    nearTransparentThreshold = 1 / 255,
    ambiguousNormalThreshold = 0.01,
    orientation = 'none',
    viewpoint
  } = settings;
  validateFiniteNumber(id, 'needleThreshold', needleThreshold, 0, 1);
  validateFiniteNumber(id, 'oversizedThreshold', oversizedThreshold, 0, MAXIMUM_FLOAT32);
  validateFiniteNumber(id, 'nearTransparentThreshold', nearTransparentThreshold, 0, 1);
  validateFiniteNumber(id, 'ambiguousNormalThreshold', ambiguousNormalThreshold, 0, 1);
  validateRequirement(
    id,
    orientation === 'none' || orientation === 'viewpoint' || orientation === 'up',
    "orientation must be 'none', 'viewpoint' or 'up'"
  );
  validateRequirement(
    id,
    viewpoint === undefined ? orientation !== 'viewpoint' : viewpoint?.length === 3,
    'viewpoint must have three coordinates when supplied and is required for viewpoint orientation'
  );
  const [viewpointX, viewpointY, viewpointZ] = viewpoint ?? [0, 0, 0];
  validateFiniteNumber(id, 'viewpoint[0]', viewpointX);
  validateFiniteNumber(id, 'viewpoint[1]', viewpointY);
  validateFiniteNumber(id, 'viewpoint[2]', viewpointZ);
  return new Float32Array([
    needleThreshold,
    oversizedThreshold,
    nearTransparentThreshold,
    ambiguousNormalThreshold,
    orientation === 'viewpoint' ? 1 : orientation === 'up' ? 2 : 0,
    viewpointX,
    viewpointY,
    viewpointZ
  ]);
}

/** Optional one-row uint32 status views, rewritten every run. */
export type GPUSplatShapeStatisticsStatus = Pick<GPUInvalidStatusPort, 'invalidCount'> & {
  /** Number of rows with any row-status bit set, including masked rows. */
  flaggedCount?: GPUStatusScalar;
};

/**
 * Caller-owned packed views in scene row order. Only the per-row flags view is required.
 * Shape measures describe retained, eligible scene rows. Each emitted simplify representative
 * contributes once. The status tallies still follow the row flag rules below.
 */
export type GPUSplatShapeStatisticsOutput = {
  /** Shortest local axis rotated into the scene frame and oriented as requested.
   * On a shortest-scale tie, the first local axis wins. Principal axes uses the last tied
   * axis for its stable descending eigensystem, so its minor axis can differ by 90 degrees. */
  normals?: GraphDataView<'float32x3'>;
  /** One-sigma lengths in descending order. */
  sortedScales?: GraphDataView<'float32x3'>;
  /** Linearity, planarity and sphericity, in that order. */
  shapes?: GraphDataView<'float32x3'>;
  /** One-sigma ellipsoid volume, major-axis disc area and integrated opacity mass, in that order. */
  measures?: GraphDataView<'float32x3'>;
  /** Zero for a clean row. Bits 1, 2, 4, 8, 16 and 32 indicate invalid, needle, oversized,
   * near-transparent, ambiguous normal and masked, respectively. Masked and invalid each stand
   * alone. The four shape flags can be combined. */
  rowStatus: GraphDataView<'uint32'>;
  /** Optional one-row uint32 tallies. `invalidCount` counts only unmasked invalid scene rows. */
  status?: GPUSplatShapeStatisticsStatus;
};

/** Scene and output ports plus per-frame parameters or constructor settings. */
export type GPUSplatShapeStatisticsProps = GPUSplatShapeStatisticsSettings & {
  /** Prefix for graph node IDs and construction errors. */
  id?: string;
  /** One packed view per scene column. */
  scene: GPUSplatScene;
  /** Native planar coordinates in a linear local Cartesian frame. */
  spatialContext?: GPUSpatialContext;
  /** Packed per-frame settings. When supplied, this view overrides the constructor settings. */
  parameters?: GraphDataView<'float32'>;
  /** Caller-owned result buffers. */
  output: GPUSplatShapeStatisticsOutput;
};

const STATUS_FIELDS = ['flaggedCount', 'invalidCount'] as const;
const PACKED_SCALE_SOURCE = /* wgsl */ `
  let scale = vec3f(scales[scalesOffset + 3u * index],
    scales[scalesOffset + 3u * index + 1u], scales[scalesOffset + 3u * index + 2u]);`;
const PACKED_POSITION_SOURCE = /* wgsl */ `
  let position = vec3f(positions[positionsOffset + 3u * index],
    positions[positionsOffset + 3u * index + 1u], positions[positionsOffset + 3u * index + 2u]);`;
const PACKED_ROTATION_SOURCE = /* wgsl */ `
  let rotation = vec4f(rotations[rotationsOffset + 4u * index],
    rotations[rotationsOffset + 4u * index + 1u], rotations[rotationsOffset + 4u * index + 2u],
    rotations[rotationsOffset + 4u * index + 3u]);`;
const SORT_SCALE_SOURCE = /* wgsl */ `
  let scaleWords = bitcast<vec3u>(scale);
  let firstPairMaximum = max(scaleWords.x, scaleWords.y);
  let firstPairMinimum = min(scaleWords.x, scaleWords.y);
  let largest = max(firstPairMaximum, scaleWords.z);
  let smallest = min(firstPairMinimum, scaleWords.z);
  let middle = max(firstPairMinimum, min(firstPairMaximum, scaleWords.z));`;
const EXCLUDED_ROW_BITS =
  GPU_SPLAT_SHAPE_STATISTICS_STATUS_INVALID | GPU_SPLAT_SHAPE_STATISTICS_STATUS_MASKED;

const MEASURE_WGSL = /* wgsl */ `
// Multiply bounded mantissas, then restore the scale from their combined exponent.
fn getSplatShapeMeasure(scaleWords: vec3u, opacityWord: u32, coefficient: f32) -> f32 {
  if (opacityWord == 0u) { return 0.0; }
  let first = getSplatShapeWordParts(scaleWords.x);
  let second = getSplatShapeWordParts(scaleWords.y);
  let third = getSplatShapeWordParts(scaleWords.z);
  let opacity = getSplatShapeWordParts(opacityWord);
  let firstParts = frexp(f32(first.x));
  let secondParts = frexp(f32(second.x));
  let thirdParts = frexp(f32(third.x));
  let opacityParts = frexp(f32(opacity.x));
  let product = frexp(firstParts.fract * secondParts.fract * thirdParts.fract * opacityParts.fract * coefficient);
  let exponent = firstParts.exp + secondParts.exp + thirdParts.exp + opacityParts.exp + product.exp
    + i32(first.y + second.y + third.y + opacity.y) - 596;
  if (exponent > 128) { return bitcast<f32>(0x7f7fffffu); }
  return ldexp(product.fract, exponent);
}`;

function writeTriplet(name: string, value: string): string {
  return `
    let ${name}Value = ${value};
    ${name}[${name}Offset + 3u * index] = ${name}Value.x;
    ${name}[${name}Offset + 3u * index + 1u] = ${name}Value.y;
    ${name}[${name}Offset + 3u * index + 2u] = ${name}Value.z;`;
}

/**
 * Describes each Gaussian in a local Cartesian scene without a camera or rendering. With
 * descending one-sigma scales `s1 >= s2 >= s3`, the descriptors are linearity
 * `(s1 - s2) / s1`, planarity `(s2 - s3) / s1`, and sphericity `s3 / s1`. These use the
 * conventions of the point-cloud feature triplet (whose third value is called scattering), but
 * use the splat's own one-sigma lengths in place of a neighbourhood's covariance eigenvalues.
 * Measures are `4π/3 * s1*s2*s3`, `π * s1*s2`, and `opacity * (2π)^(3/2) * s1*s2*s3`.
 * The normal is the rotated shortest local axis, with ties resolved in x, y, z order.
 * GPUSplatPrincipalAxes retains a stable descending eigensystem, so its minor axis is the last
 * tied local axis and can be perpendicular to this normal.
 * A viewpoint on the normal's tangent plane preserves the axis sign.
 *
 * Per-frame: scene contents (including mask) and parameters (four thresholds, orientation and
 * viewpoint). When no parameters view is supplied, the graph uploads snapshotted settings
 * as data through the same shader bindings. Compile-time: id, spatial context, view layouts
 * and which optional views are supplied. Needs single packed columns,
 * up to GPU_SPLAT_SHAPE_STATISTICS_MAXIMUM_ROWS (8388608) to fit 16-byte rotations in 128 MiB.
 * The parameters view has exactly GPU_SPLAT_SHAPE_STATISTICS_PARAMETER_LENGTH (8) float32 words.
 *
 * Every supplied output is rewritten on each run. Masked and invalid rows get zero triplets and
 * the corresponding exclusive flags bit. Valid rows may carry the needle, oversized,
 * near-transparent and ambiguous-normal bits. A tied shortest scale always flags ambiguity.
 * The optional flaggedCount includes every nonzero rowStatus and invalidCount excludes masked rows.
 * The descriptor values are float32. Near a threshold or tangent viewpoint, integer arithmetic
 * preserves the comparison of the uploaded float32 coordinates and scales. Measures above the
 * finite float32 range saturate to its maximum, and subnormal results can round to zero. Area is in squared scene units, volume and mass in
 * cubed scene units. Use GPUSplatTransform to move positions near a local origin before
 * processing. This operation does not estimate normals from neighbours or reproject a scene.
 */
export class GPUSplatShapeStatistics implements GPUCommandNodeProducer {
  /** Contributor ID used for graph nodes and validation messages. */
  readonly id: string;
  /** Upper bound on the declared kernels, including published reduction passes. */
  readonly estimatedCommandNodeCount: number;
  /** Resolved linear native planar scene context. */
  readonly spatialContext: GPUSpatialContext;
  private readonly rowCount: number;
  private readonly scene: Readonly<GPUSplatScene>;
  private readonly output: Readonly<GPUSplatShapeStatisticsOutput>;
  private readonly parameters?: GraphDataView<'float32'>;
  private readonly literalParameters?: Float32Array;

  /** Snapshots and validates the shapes and bindings of the contributor's ports. */
  constructor(props: GPUSplatShapeStatisticsProps) {
    const fields = captureConstructionFields(props, [
      'id',
      'scene',
      'output',
      'spatialContext',
      'parameters',
      'needleThreshold',
      'oversizedThreshold',
      'nearTransparentThreshold',
      'ambiguousNormalThreshold',
      'orientation',
      'viewpoint'
    ]);
    this.id = fields.id ?? SHAPE_STATISTICS_ID;
    this.spatialContext = resolveGPUSpatialContext(this.id, fields.spatialContext, {
      coordinateSpaces: ['planar'],
      metrics: ['native']
    });
    validateRequirement(this.id, fields.scene != null, 'scene must be given');
    this.scene = snapshotSplatScene(fields.scene);
    validateCapacity(
      this.id,
      'scene.positions.length',
      this.scene.positions?.length,
      0,
      GPU_SPLAT_SHAPE_STATISTICS_MAXIMUM_ROWS,
      'GPU_SPLAT_SHAPE_STATISTICS_MAXIMUM_ROWS'
    );
    this.rowCount = validateSplatScene(this.id, this.scene);
    validateRequirement(this.id, fields.output != null, 'output must be given');
    const output = captureConstructionFields(fields.output, [
      'normals',
      'sortedScales',
      'shapes',
      'measures',
      'rowStatus',
      'status'
    ]);
    const sourceStatus = output.status;
    if (sourceStatus !== undefined) {
      validateSplatWritableStatus(this.id, sourceStatus, STATUS_FIELDS);
    }
    this.output = Object.freeze({
      ...output,
      status: sourceStatus
        ? Object.freeze(captureConstructionFields(sourceStatus, STATUS_FIELDS))
        : undefined
    });
    this.parameters = fields.parameters;
    if (this.parameters) {
      validateSinglePackedView(this.parameters, ['float32'], `${this.id} parameters`);
      validateViewLength(
        this.id,
        'parameters',
        this.parameters,
        GPU_SPLAT_SHAPE_STATISTICS_PARAMETER_LENGTH
      );
    } else {
      this.literalParameters = packShapeParameters(this.id, fields);
    }
    validateRequirement(this.id, output.rowStatus != null, 'output.rowStatus must be given');
    const {normals, sortedScales, shapes, measures, rowStatus, status} = this.output;
    for (const [name, view, format, length] of [
      ['output.rowStatus', rowStatus, 'uint32', this.rowCount],
      ['output.normals', normals, 'float32x3', this.rowCount],
      ['output.sortedScales', sortedScales, 'float32x3', this.rowCount],
      ['output.shapes', shapes, 'float32x3', this.rowCount],
      ['output.measures', measures, 'float32x3', this.rowCount],
      ['output.status.flaggedCount', status?.flaggedCount, 'uint32', 1],
      ['output.status.invalidCount', status?.invalidCount, 'uint32', 1]
    ] as const) {
      if (view === undefined) continue;
      validateSinglePackedView(view, [format], `${this.id} ${name}`);
      validateViewLength(this.id, name, view, length);
    }
    const rowOutputs = {
      'output.normals': normals,
      'output.sortedScales': sortedScales,
      'output.shapes': shapes,
      'output.measures': measures
    };
    const otherOutputs = {
      ...rowOutputs,
      'output.status.flaggedCount': status?.flaggedCount,
      'output.status.invalidCount': status?.invalidCount
    };
    const outputs = {...otherOutputs, 'output.rowStatus': rowStatus};
    validateGraphOutputsDisjointFromInputs(this.id, outputs, {
      'scene.positions': this.scene.positions,
      'scene.scales': this.scene.scales,
      'scene.rotations': this.scene.rotations,
      'scene.opacities': this.scene.opacities,
      'scene.mask': this.scene.mask,
      'scene.colors': this.scene.colors,
      'scene.semanticIds': this.scene.semanticIds,
      parameters: this.parameters
    });
    validateGraphOutputsDisjointFromInputs(this.id, otherOutputs, {'output.rowStatus': rowStatus});
    validateDisjointWritableViews(this.id, outputs, {separateDispatches: true});
    if (this.rowCount > 0) {
      // These are the only outputs written together. Normals and each status word have separate passes.
      validateDisjointWritableViews(
        this.id,
        {'output.sortedScales': sortedScales, 'output.shapes': shapes, 'output.measures': measures},
        {strictAlignedBindings: true}
      );
    }
    const statusCount =
      Number(Boolean(status?.flaggedCount)) + Number(Boolean(status?.invalidCount));
    // 8388608 rows need at most three 256-way reduction levels and a final publish.
    this.estimatedCommandNodeCount =
      this.rowCount === 0
        ? statusCount
        : 1 +
          Number(this.literalParameters !== undefined) +
          Number(Boolean(normals)) +
          Number(Boolean(sortedScales || shapes || measures)) +
          Number(statusCount > 0) +
          statusCount * MAXIMUM_REDUCTION_NODES;
    validateCommandNodeBudget(this.id, this.estimatedCommandNodeCount);
  }

  /** Declares shape, normal and status passes. The caller owns submission and readback. */
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, output, rowCount, parameters} = this;
    const {positions, scales, rotations, opacities, mask, colors, semanticIds} = this.scene;
    const {normals, sortedScales, shapes, measures, rowStatus, status} = output;
    const rowBindings = {
      'scene.positions': positions,
      'scene.scales': scales,
      'scene.rotations': rotations,
      'scene.opacities': opacities,
      'scene.mask': mask,
      parameters,
      'output.rowStatus': rowStatus,
      'output.normals': normals,
      'output.sortedScales': sortedScales,
      'output.shapes': shapes,
      'output.measures': measures
    };
    validateGraphViewsBelongToGraph(id, graph, [
      colors,
      semanticIds,
      ...(!rowCount ? Object.values(rowBindings) : [])
    ]);
    validateGraphChunkBindingRanges(graph, id, {
      ...(rowCount ? rowBindings : {}),
      'output.status.flaggedCount': status?.flaggedCount,
      'output.status.invalidCount': status?.invalidCount
    });
    const statusOutputs = STATUS_FIELDS.flatMap(name => {
      const view = status?.[name];
      return view ? [{name, view}] : [];
    });
    if (!rowCount) {
      return statusOutputs.map(({name, view}) =>
        createFillNode(graph, {
          id: `${id}-clear-${name}`,
          operation: id,
          view,
          type: 'u32',
          value: '0u'
        })
      );
    }
    if (statusOutputs.length) {
      validateGPUStorageBindingByteLength(
        graph.device,
        id,
        'status flag scratch',
        rowCount * 4,
        'use a smaller packed scene'
      );
    }
    const settings = createSpatialStatisticsParameterNodes(
      graph,
      `${id}-parameters`,
      parameters ?? this.literalParameters!
    );
    const parameterBinding = getWGSLKernelBinding('parameters', settings.parameters);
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
          parameterBinding,
          ...(mask ? [getWGSLKernelBinding('mask', mask)] : []),
          getWGSLKernelBinding('rowStatus', rowStatus, 'read_write')
        ],
        declarations: SPLAT_COVARIANCE_WGSL + SPLAT_SHAPE_FLAG_WGSL,
        body: /* wgsl */ `
          let statusIndex = rowStatusOffset + index;
          ${
            mask
              ? `if (mask[maskOffset + index] == 0u) {
            rowStatus[statusIndex] = ${GPU_SPLAT_SHAPE_STATISTICS_STATUS_MASKED}u;
            return;
          }`
              : ''
          }
          ${PACKED_POSITION_SOURCE}
          ${PACKED_SCALE_SOURCE}
          ${PACKED_ROTATION_SOURCE}
          let opacity = opacities[opacitiesOffset + index];
          if (!isSplatRowValid(position, scale, rotation, opacity)) {
            rowStatus[statusIndex] = ${GPU_SPLAT_SHAPE_STATISTICS_STATUS_INVALID}u;
            return;
          }
          ${SORT_SCALE_SOURCE}
          let needle = isSplatNeedle(middle, largest, parameters[parametersOffset]);
          let oversized = largest > (bitcast<u32>(parameters[parametersOffset + 1u]) & 0x7fffffffu);
          let nearTransparent = (bitcast<u32>(opacity) & 0x7fffffffu) < (bitcast<u32>(parameters[parametersOffset + 2u]) & 0x7fffffffu);
          let ambiguous = middle == smallest ||
            isSplatShapeGapBelow(middle, smallest, largest, bitcast<u32>(parameters[parametersOffset + 3u]) & 0x7fffffffu);
          rowStatus[statusIndex] = select(0u, ${GPU_SPLAT_SHAPE_STATISTICS_STATUS_NEEDLE}u, needle)
            | select(0u, ${GPU_SPLAT_SHAPE_STATISTICS_STATUS_OVERSIZED}u, oversized)
            | select(0u, ${GPU_SPLAT_SHAPE_STATISTICS_STATUS_NEAR_TRANSPARENT}u, nearTransparent)
            | select(0u, ${GPU_SPLAT_SHAPE_STATISTICS_STATUS_AMBIGUOUS_NORMAL}u, ambiguous);`
      })
    ];
    if (sortedScales || shapes || measures) {
      const outputs = Object.entries({sortedScales, shapes, measures});
      nodes.push(
        createWGSLKernelNode(graph, {
          id: `${id}-descriptors`,
          operation: id,
          invocationCount: rowCount,
          bindings: [
            getWGSLKernelBinding('scales', scales),
            getWGSLKernelBinding('rowStatus', rowStatus),
            ...(measures ? [getWGSLKernelBinding('opacities', opacities)] : []),
            ...outputs.flatMap(([name, view]) =>
              view ? [getWGSLKernelBinding(name, view, 'read_write')] : []
            )
          ],
          declarations:
            (shapes || measures ? SPLAT_SHAPE_SCALE_WORDS_WGSL : '') +
            (measures ? MEASURE_WGSL : ''),
          body: /* wgsl */ `
          if ((rowStatus[rowStatusOffset + index] & ${EXCLUDED_ROW_BITS}u) != 0u) {
            ${outputs.map(([name, view]) => (view ? writeTriplet(name, 'vec3f(0.0)') : '')).join('')}
            return;
          }
          ${PACKED_SCALE_SOURCE}
          ${SORT_SCALE_SOURCE}
          ${sortedScales ? writeTriplet('sortedScales', 'bitcast<vec3f>(vec3u(largest, middle, smallest))') : ''}
          ${
            shapes
              ? writeTriplet(
                  'shapes',
                  `vec3f(
            getSplatShapeGapRatio(largest, middle, largest),
            getSplatShapeGapRatio(middle, smallest, largest),
            getSplatShapeGapRatio(smallest, 0u, largest))`
                )
              : ''
          }
          ${
            measures
              ? writeTriplet(
                  'measures',
                  `vec3f(
            getSplatShapeMeasure(vec3u(largest, middle, smallest), 0x3f800000u, ${getWGSLFloatLiteral((4 * Math.PI) / 3)}),
            getSplatShapeMeasure(vec3u(largest, middle, 0x3f800000u), 0x3f800000u, ${getWGSLFloatLiteral(Math.PI)}),
            getSplatShapeMeasure(vec3u(largest, middle, smallest),
              bitcast<u32>(opacities[opacitiesOffset + index]) & 0x7fffffffu, ${getWGSLFloatLiteral((2 * Math.PI) ** 1.5)}))`
                )
              : ''
          }`
        })
      );
    }
    if (normals) {
      nodes.push(
        createWGSLKernelNode(graph, {
          id: `${id}-normals`,
          operation: id,
          invocationCount: rowCount,
          bindings: [
            getWGSLKernelBinding('scales', scales),
            getWGSLKernelBinding('rotations', rotations),
            getWGSLKernelBinding('positions', positions),
            parameterBinding,
            getWGSLKernelBinding('rowStatus', rowStatus),
            getWGSLKernelBinding('normals', normals, 'read_write')
          ],
          declarations: SPLAT_COVARIANCE_WGSL + SPLAT_SHAPE_FACING_WGSL,
          body: /* wgsl */ `
          if ((rowStatus[rowStatusOffset + index] & ${EXCLUDED_ROW_BITS}u) != 0u) {
            ${writeTriplet('normals', 'vec3f(0.0)')}
            return;
          }
          ${PACKED_SCALE_SOURCE}
          ${PACKED_ROTATION_SOURCE}
          var normal = getSplatShortestAxis(scale, rotation);
          let orientation = parameters[parametersOffset + 4u];
          if (orientation == 1.0) {
            ${PACKED_POSITION_SOURCE}
            let viewpoint = vec3f(parameters[parametersOffset + 5u], parameters[parametersOffset + 6u], parameters[parametersOffset + 7u]);
            if (isSplatShapeFacingAway(normal, scale, rotation, position, viewpoint)) { normal = -normal; }
          } else if (orientation == 2.0 && normal.z < 0.0) {
            normal = -normal;
          }
          ${writeTriplet('normals', 'normal')}`
        })
      );
    }
    if (statusOutputs.length) {
      const reductions = statusOutputs.map(({name, view}) => ({
        name,
        view,
        scratch: createTransientView(graph, `${id}-${name}-flags`, 'uint32', rowCount)
      }));
      nodes.push(
        createWGSLKernelNode(graph, {
          id: `${id}-summary-flags`,
          operation: id,
          invocationCount: rowCount,
          bindings: [
            getWGSLKernelBinding('rowStatus', rowStatus),
            ...reductions.map(({name, scratch}) =>
              getWGSLKernelBinding(name, scratch, 'read_write')
            )
          ],
          body: /* wgsl */ `
          let flags = rowStatus[rowStatusOffset + index];
          ${reductions
            .map(
              ({name}) =>
                `${name}[${name}Offset + index] = u32(${
                  name === 'flaggedCount'
                    ? 'flags != 0u'
                    : `(flags & ${GPU_SPLAT_SHAPE_STATISTICS_STATUS_INVALID}u) != 0u`
                });`
            )
            .join('\n')}`
        })
      );
      for (const {name, view, scratch} of reductions) {
        nodes.push(
          ...new GPUReduction({
            id: `${id}-${name}`,
            input: scratch,
            output: view,
            operation: 'sum'
          }).getCommandNodes(graph)
        );
      }
    }
    return nodes;
  }
}
