// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/**
 * Shared splat walk for image and query products. Call `prepareSplatComposite` from the
 * contributor's constructor, then return `getSplatCompositeNodes(graph, plan)` from
 * `getCommandNodes`. The frame and binding maps are snapshotted in the plan.
 *
 * Hooks share `index: u32` (pixel or query row), `position: vec2f` (pixel coordinates),
 * and `outside: bool`. `declarations` is module scope. `initialize` declares product state
 * before the walk. `visit` sees `row: u32`, uncapped `rawAlpha: f32`, capped `alpha: f32`,
 * `weight: f32`, incoming `transmittance: f32`, `depth: f32`, and `recordOffset: u32`
 * (the logical first word, relative to the records view). A visit occurs only after capped
 * alpha passes the threshold. Set `stop = true` to include the row and stop, or `break`
 * directly from the hook to stop before including it. In unordered mode, weight equals
 * alpha and incoming transmittance is one.
 *
 * Ordered visits can read `tile`, the half-open CSR bounds `[firstPair, endPair)`,
 * `listedCount = endPair - firstPair`, and the capped prefix length `walkCount`, all
 * `u32`. The current pair is at `firstPair + candidate`. Depths are ascending, with ties
 * by row. These tile bounds are scoped to the walk.
 *
 * `remainingTransparency: vec2f` holds the running complement product in both modes,
 * with the rounded value in `.x` and its residual in `.y`. Read it before the current
 * row in `visit` and after the walk in `finish`. Use `isSplatBelowFloor(left, right)` for
 * a strict comparison of normalized two-word values, `getSplatComplement(alpha, capped,
 * roundingMask)` for a two-word complement (pass `false` for thresholds), and
 * `multiplySplatTransparency(left, right, roundingMask)` for a two-word product.
 * Represent a scalar threshold as `vec2f(threshold, 0.0)` and pass the provided
 * `roundingMask` unchanged to the rounding helpers. `getSplatRounded(value, roundingMask)`
 * preserves a float32 rounding boundary. The ordered walk's floor is the two-word
 * product of `SPLAT_FLOOR_FACTOR` with itself.
 *
 * With `includePreciseCompositing: true`, `visit` also receives `visitWeight: vec2f`
 * and `transparencyAfterVisit: vec2f`, both rounded value then residual. The latter
 * assumes the visit is included. A hook that breaks before inclusion still leaves the
 * running transparency at its incoming value. Use `isSplatWeightGreater(left, right)`
 * to compare weights. Apply depth and row tie-breaking only when both words are equal.
 * A capped visit uses `SPLAT_CAPPED_ALPHA: vec2f` (decimal 0.99) for weight and
 * `SPLAT_CAPPED_COMPLEMENT: vec2f` (decimal 0.01) for attenuation in both walk modes.
 * Every visit exposes the two-word alpha as `alphaWords: vec2f`. The scalar
 * `weight: f32` rounds the sum of both weight words in either hook mode.
 * Use `splatReachesOpacity(transparency, threshold, roundingMask)` in either hook for an
 * inclusive opacity crossing. The encoded float32 0.99 word means decimal 0.99, and
 * thresholds of one or greater are unreachable for a finite walk.
 * Pass `transparencyAfterVisit` for a prefix decision and
 * `remainingTransparency` for the final result. A surface requires positive weight.
 *
 * `finish` runs for empty tiles and outside queries. It receives `opacity: f32`, final
 * `transmittance: f32`, `contributionCount: u32`, and `truncated: bool`. The last flag
 * means the current tile exceeds the walk cap. The scalar candidate overflow covers
 * all tiles and frame loss in either dispatch mode.
 * With precise compositing enabled, `hasPositiveWeight: bool` indicates that the walk
 * included a positive-weight visit. `walkWouldContinue: bool` is true inside the image
 * when the walk reached the end of its allowed prefix without breaking, setting
 * `stop`, or crossing the ordered transparency floor. Use `truncated && walkWouldContinue`
 * for pixel-local truncation that could have affected the result.
 *
 * Set `includeFirstOmittedDepth: true` on an ordered walk to read `firstOmittedDepth: f32`
 * in `finish` when `truncated` is true. This is the depth of the first listed row the
 * walk did not inspect, including after an early stop. Rows skipped by the alpha test
 * were inspected. An out-of-range row index yields NaN. The depth describes only the CSR
 * list the frame supplied.
 *
 * `minimumAlpha` filters the rounded float32 response. A small off-centre falloff can
 * round to the same alpha as the centre and pass a threshold set exactly at that value.
 *
 * Additional bindings define `readName(row)` and, for outputs, `writeName(row, value)`;
 * names begin with a lowercase letter. The builtin `readRecords(word)` is available
 * when the frame has rows and pair capacity. Atomic outputs expose the raw array and its
 * generated `nameOffset` in 32-bit words. The caller owns product-specific input and
 * output lengths and any initialization of shared atomic outputs.
 *
 * @example
 * ```ts
 * const plan = prepareSplatComposite({
 *   id: 'gpu-splat-example',
 *   frame,
 *   dispatch: {kind: 'image'},
 *   parameters, // float32 word 0 is the minimum contributing alpha
 *   outputs: {density},
 *   candidateOverflow,
 *   initialize: 'var alphaSum = 0.0;',
 *   visit: 'alphaSum += alpha;',
 *   finish: 'writeDensity(index, alphaSum);'
 * });
 * const nodes = getSplatCompositeNodes(graph, plan);
 * ```
 *
 * @internal
 */

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {getGraphViewPhysicalBufferIdentity} from '../../analysis-core/graph-support/buffer-identity';
import {allocateScratchResource} from '../../analysis-core/kernels/allocate-scratch-resource';
import {COMPENSATED_SUM_WGSL} from '../../analysis-core/kernels/compensated-sum-wgsl';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateFiniteNumber,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateGPUStorageBindingByteLength,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {validateKernelNamespace} from '../../analysis-core/kernels/kernel-namespace';
import {MULTIPLICATION_ROUNDING_ERROR_WGSL} from '../../analysis-core/kernels/multiplication-rounding-error-wgsl';
import {createSpatialStatisticsParameterNodes} from '../../analysis-core/kernels/spatial-statistics-parameter-nodes';
import {GET_NAN_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {validateWGSLIdentifier} from '../../analysis-core/kernels/wgsl-identifiers';
import {
  createWGSLKernelNode,
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {SPLAT_COVARIANCE_WGSL} from './splat-covariance-wgsl';
import {
  GPU_SPLAT_FRAME_RECORD_AMPLITUDE,
  GPU_SPLAT_FRAME_RECORD_CONIC_A,
  GPU_SPLAT_FRAME_RECORD_CONIC_B,
  GPU_SPLAT_FRAME_RECORD_CONIC_C,
  GPU_SPLAT_FRAME_RECORD_DEPTH,
  GPU_SPLAT_FRAME_RECORD_MEAN_X,
  GPU_SPLAT_FRAME_RECORD_MEAN_Y,
  GPU_SPLAT_FRAME_RECORD_RADIUS,
  createSplatPrecisionCullCountView,
  snapshotSplatFrameStatus,
  validateSplatFramePortSnapshot,
  type SplatFramePortSnapshot
} from './splat-frame-port';
import {
  GPU_SPLAT_DEFAULT_MAXIMUM_TILE_SPLATS,
  GPU_SPLAT_DEFAULT_MINIMUM_ALPHA,
  GPU_SPLAT_FRAME_RECORD_STRIDE,
  GPU_SPLAT_MAXIMUM_ALPHA,
  GPU_SPLAT_MAXIMUM_TILE_SPLATS,
  GPU_SPLAT_TRANSMITTANCE_FLOOR
} from './splat-limits';

const OUTPUT_FORMATS = ['float32', 'uint32', 'float32x2', 'float32x3', 'float32x4'] as const;
const INPUT_FORMATS = [...OUTPUT_FORMATS, 'unorm8x4'] as const;

type SplatCompositeOutputView = GraphDataView<(typeof OUTPUT_FORMATS)[number]>;
type SplatCompositeInputView = GraphDataView<(typeof INPUT_FORMATS)[number]>;

/** Constructor-time shape and product WGSL for one splat walk. @internal */
export type SplatCompositeProps = {
  /** Graph-wide contributor ID and node ID prefix. */
  id: string;
  /** Operation name used in workload estimates. Defaults to the contributor ID. */
  operation?: string;
  /** Frame produced by the projection and tile-binning stage. */
  frame: SplatFramePortSnapshot;
  /** One invocation per pixel centre, or per exact packed query position. Defaults to image. */
  dispatch?: {kind: 'image'} | {kind: 'positions'; positions: GraphDataView<'float32x2'>};
  /** Slice frames default to unordered. Perspective and orthographic frames default to ordered. */
  walk?: 'ordered' | 'unordered';
  /** Float32 settings bound as `readParameters(word)`. Contents may change between submissions. */
  parameters?: GraphDataView<'float32'>;
  /** Fixed settings for a graph-owned parameter block when no caller view is supplied. */
  initialParameterValues?: Float32Array;
  /** Index into parameters for minimum alpha. Defaults to zero. */
  minimumAlphaIndex?: number;
  /** Minimum alpha in [0, 1] if parameters are absent. Defaults to 1 / 255. */
  minimumAlpha?: number;
  /** Maximum listed rows inspected per invocation. Defaults to GPU_SPLAT_DEFAULT_MAXIMUM_TILE_SPLATS. */
  maximumTileSplats?: number;
  /** Packed read-only fields. `unorm8x4` is unpacked as `vec4f`. */
  inputs?: Readonly<Record<string, SplatCompositeInputView>>;
  /** Packed writable fields supporting typed read and write accessors. */
  outputs?: Readonly<Record<string, SplatCompositeOutputView>>;
  /** Product outputs written in other nodes. Checked for packing and aliasing, never bound here. */
  additionalOutputs?: Readonly<Record<string, SplatCompositeOutputView>>;
  /** Writable atomic u32 fields accessed directly from product WGSL. */
  atomicOutputs?: Readonly<Record<string, GraphDataView<'uint32'>>>;
  /** One uint32 row, reset each run and set on frame or tile candidate loss. */
  candidateOverflow: GraphDataView<'uint32'>;
  /** Keep projection precision separate from capacity and publish it to this status. */
  precisionStatus?: {precisionCullCount?: GraphDataView<'uint32'>};
  /** Module-scope helpers and constants. */
  declarations?: string;
  /** Function-scope statements before the walk. */
  initialize?: string;
  /** Loop-scope statements for each contributing row. */
  visit?: string;
  /** Exposes two-word weights, post-visit transparency, and exact walk decisions to hooks. */
  includePreciseCompositing?: boolean;
  /** Exposes `firstOmittedDepth` to the ordered finish hook when the local tile is over cap. */
  includeFirstOmittedDepth?: boolean;
  /** Function-scope statements after the walk. */
  finish: string;
};

type SplatCompositeKernel = {
  id: string;
  bindings: readonly WGSLKernelBinding[];
  invocationCount: number;
  declarations?: string;
  body: string;
};

/** Validated compositing plan. Build one per contributor and reuse it for graph declaration. @internal */
export type SplatCompositePlan = Readonly<{
  id: string;
  operation: string;
  invocationCount: number;
  views: readonly (GraphDataView | undefined)[];
  reset: SplatCompositeKernel;
  precisionCullCount?: GraphDataView<'uint32'>;
  imageOverflow?: SplatCompositeKernel;
  walk?: SplatCompositeKernel;
  initialParameterWords?: readonly number[];
  initialParameterBindingIndex?: number;
  estimatedCommandNodeCount: number;
}>;

const FRAME_FIELDS = [
  'cameraKind',
  'width',
  'height',
  'tileSize',
  'rowCount',
  'cameraParameters',
  'records',
  'tileOffsets',
  'sceneRows',
  'status'
] as const;
const RESERVED_BINDINGS = new Set([
  'candidateOverflow',
  'frameOverflow',
  'framePrecisionCullCount',
  'precisionCullCount',
  'sceneRows',
  'parameters',
  'queryPositions',
  'records',
  'tileOffsets'
]);

const SPLAT_COMPOSITE_SUM_WGSL = COMPENSATED_SUM_WGSL.replaceAll(
  'getAdditionRoundingError',
  'getSplatAdditionRoundingError'
)
  .replaceAll('addCompensated', 'addSplatCompensated')
  .replaceAll('getCompensated', 'getSplatCompensated');

// The 0.99 cap is decimal in the compositing rule. Its exact complement is 0.01.
const CAPPED_ALPHA_COMPLEMENT = 0.01;
const TRANSMITTANCE_FLOOR_FACTOR = Math.sqrt(GPU_SPLAT_TRANSMITTANCE_FLOOR);

const SPLAT_COMPOSITE_ROUNDING_WGSL = /* wgsl */ `
${MULTIPLICATION_ROUNDING_ERROR_WGSL.replaceAll('getMultiplicationRoundingError', 'getSplatMultiplicationRoundingError')}
const SPLAT_CAPPED_ALPHA = vec2f(${Math.fround(GPU_SPLAT_MAXIMUM_ALPHA)}, ${GPU_SPLAT_MAXIMUM_ALPHA - Math.fround(GPU_SPLAT_MAXIMUM_ALPHA)});
const SPLAT_CAPPED_COMPLEMENT = vec2f(${Math.fround(CAPPED_ALPHA_COMPLEMENT)}, ${CAPPED_ALPHA_COMPLEMENT - Math.fround(CAPPED_ALPHA_COMPLEMENT)});
const SPLAT_FLOOR_FACTOR = vec2f(${Math.fround(TRANSMITTANCE_FLOOR_FACTOR)}, ${TRANSMITTANCE_FLOOR_FACTOR - Math.fround(TRANSMITTANCE_FLOOR_FACTOR)});
// The first CSR offset is zero. Since it comes from storage, the compiler cannot fuse
// the rounded value into a later operation whose residual depends on that rounding.
fn getSplatRounded(value: f32, roundingMask: u32) -> f32 {
  return bitcast<f32>(bitcast<u32>(value) ^ roundingMask);
}

fn getSplatSumOfProducts(first: vec2f, second: vec2f, roundingMask: u32) -> f32 {
  let firstProduct = getSplatRounded(first.x * first.y, roundingMask);
  let secondProduct = getSplatRounded(second.x * second.y, roundingMask);
  let sum = firstProduct + secondProduct;
  // Keep the product residuals in integer arithmetic so contraction cannot discard them.
  let correction = getSplatMultiplicationRoundingError(first.x, first.y, firstProduct)
    + getSplatMultiplicationRoundingError(second.x, second.y, secondProduct);
  return sum + correction;
}

fn getSplatTransparencyRoundingError(first: f32, second: f32, sum: f32) -> f32 {
  // Below this magnitude the general helper cannot scale a residual with ldexp.
  // If the rounded sum kept the first operand, the untouched second operand is the residual.
  if (abs(second) < 0x1p-103f && bitcast<u32>(sum) == bitcast<u32>(first)) {
    return second;
  }
  return getSplatAdditionRoundingError(first, second, sum);
}

fn getSplatComplement(alpha: f32, capped: bool, roundingMask: u32) -> vec2f {
  if (capped) {
    return SPLAT_CAPPED_COMPLEMENT;
  }
  let high = getSplatRounded(1.0 - alpha, roundingMask);
  return vec2f(high, getSplatTransparencyRoundingError(1.0, -alpha, high));
}

fn multiplySplatTransparency(first: vec2f, second: vec2f, roundingMask: u32) -> vec2f {
  let product = getSplatRounded(first.x * second.x, roundingMask);
  let correction = (getSplatMultiplicationRoundingError(first.x, second.x, product)
    + first.x * second.y) + first.y * second.x;
  let high = getSplatRounded(product + correction, roundingMask);
  return vec2f(high, getSplatTransparencyRoundingError(product, correction, high));
}

fn isSplatBelowFloor(transparency: vec2f, transparencyFloor: vec2f) -> bool {
  return transparency.x < transparencyFloor.x ||
    (transparency.x == transparencyFloor.x && transparency.y < transparencyFloor.y);
}
`;

const SPLAT_PRECISE_COMPOSITING_WGSL = /* wgsl */ `
fn splatReachesOpacity(transparency: vec2f, threshold: f32, roundingMask: u32) -> bool {
  if (!isSplatFinite(threshold) || threshold >= 1.0) { return false; }
  let complement = getSplatComplement(threshold, threshold == SPLAT_CAPPED_ALPHA.x, roundingMask);
  return !isSplatBelowFloor(complement, transparency);
}

fn isSplatWeightGreater(left: vec2f, right: vec2f) -> bool {
  return isSplatBelowFloor(right, left);
}
`;

const SPLAT_COMPOSITE_CONIC_WGSL = /* wgsl */ `
fn getSplatConicQuadratic(conic: vec3f, position: vec2f, mean: vec2f, roundingMask: u32) -> f32 {
  let displacement = vec2f(
    getSplatRounded(position.x - mean.x, roundingMask),
    getSplatRounded(position.y - mean.y, roundingMask));
  let firstTerm = conic.x * displacement.x * displacement.x;
  let lastTerm = conic.z * displacement.y * displacement.y;
  let crossTerm = conic.y * displacement.x * displacement.y;
  let expanded = firstTerm + lastTerm + 2.0 * crossTerm;
  // The expanded expression is well conditioned away from the narrow principal direction.
  if (isSplatFinite(expanded) && expanded > 0.0625 * max(firstTerm, lastTerm)) {
    return expanded;
  }
  let displacementCorrection = vec2f(
    getSplatAdditionRoundingError(position.x, -mean.x, displacement.x),
    getSplatAdditionRoundingError(position.y, -mean.y, displacement.y));

  let crossMagnitude = abs(conic.y);
  if (crossMagnitude <= min(conic.x, conic.z)) {
    // Split the diagonally dominant form into three nonnegative squares. Along a diagonal,
    // differences A - abs(B) and C - abs(B) preserve the small principal coefficient.
    let signedSecond = select(-displacement.y, displacement.y, conic.y >= 0.0);
    let diagonalHigh = getSplatRounded(displacement.x + signedSecond, roundingMask);
    let diagonalCorrection = getSplatAdditionRoundingError(displacement.x, signedSecond, diagonalHigh)
      + (displacementCorrection.x + select(-displacementCorrection.y, displacementCorrection.y, conic.y >= 0.0));
    let diagonal = diagonalHigh + diagonalCorrection;
    return (conic.x - crossMagnitude) * displacement.x * displacement.x
      + (conic.z - crossMagnitude) * displacement.y * displacement.y
      + crossMagnitude * diagonal * diagonal;
  }

  // Pivoted completion of the square: Q = pivot * (along + B/pivot * across)^2
  // + (smaller - B^2/pivot) * across^2. Normalize by a power of two before taking
  // the product differences to keep the determinant products within the float32 range.
  let swapAxes = conic.z > conic.x;
  let pivot = select(conic.x, conic.z, swapAxes);
  let smaller = select(conic.z, conic.x, swapAxes);
  if (!(pivot > 0.0) || !isSplatFinite(pivot)) { return expanded; }
  let pivotParts = frexp(pivot);
  let scaledPivot = pivotParts.fract;
  let scaledCross = ldexp(conic.y, -pivotParts.exp);
  let along = select(displacement.x, displacement.y, swapAxes);
  let across = select(displacement.y, displacement.x, swapAxes);
  let alongCorrection = select(displacementCorrection.x, displacementCorrection.y, swapAxes);
  let acrossCorrection = select(displacementCorrection.y, displacementCorrection.x, swapAxes);
  let numerator = getSplatSumOfProducts(vec2f(scaledPivot, along), vec2f(scaledCross, across), roundingMask)
    + getSplatSumOfProducts(vec2f(scaledPivot, alongCorrection), vec2f(scaledCross, acrossCorrection), roundingMask);
  let offset = numerator / scaledPivot;
  let residual = max(0.0, getSplatSumOfProducts(vec2f(scaledPivot, smaller), vec2f(-scaledCross, conic.y), roundingMask))
    / scaledPivot;
  return pivot * offset * offset + residual * across * across;
}
`;

const SPLAT_COMPOSITE_HELPER_NAMES = [
  SPLAT_COVARIANCE_WGSL,
  SPLAT_COMPOSITE_SUM_WGSL,
  SPLAT_COMPOSITE_ROUNDING_WGSL,
  SPLAT_COMPOSITE_CONIC_WGSL
].flatMap(source => Array.from(source.matchAll(/^fn\s+(\w+)\s*\(/gm), match => match[1]));
const SPLAT_PRECISE_HELPER_NAMES = Array.from(
  SPLAT_PRECISE_COMPOSITING_WGSL.matchAll(/^fn\s+(\w+)\s*\(/gm),
  match => match[1]
);

/** Checks one dimensionless threshold for packing into a float32 unit interval. @internal */
export function validateSplatCompositeThreshold(id: string, name: string, value: number): void {
  validateFiniteNumber(id, name, value, 0, 1);
}

/** Validates and snapshots the inputs and product hooks for a bounded walk. @internal */
export function prepareSplatComposite(props: SplatCompositeProps): SplatCompositePlan {
  const {id, operation = props.id, candidateOverflow, parameters} = props;
  const suppliedFrame = props.frame;
  validateRequirement(id, suppliedFrame != null, 'frame must be given');
  const frameFields = captureConstructionFields(suppliedFrame, FRAME_FIELDS);
  const frameSnapshot = {
    ...frameFields,
    status: snapshotSplatFrameStatus(id, frameFields.status)
  };
  const {frame, layout} = validateSplatFramePortSnapshot(id, frameSnapshot);
  const {tileColumns, tileCount} = layout;

  const maximumTileSplats = props.maximumTileSplats ?? GPU_SPLAT_DEFAULT_MAXIMUM_TILE_SPLATS;
  validateCapacity(
    id,
    'maximumTileSplats',
    maximumTileSplats,
    1,
    GPU_SPLAT_MAXIMUM_TILE_SPLATS,
    'GPU_SPLAT_MAXIMUM_TILE_SPLATS'
  );
  const minimumAlpha = props.minimumAlpha ?? GPU_SPLAT_DEFAULT_MINIMUM_ALPHA;
  const minimumAlphaIndex = props.minimumAlphaIndex ?? 0;
  const suppliedInitialValues = parameters ? undefined : props.initialParameterValues;
  if (parameters) {
    validateSinglePackedView(parameters, ['float32'], `${id} parameters`);
    validateCapacity(id, 'minimumAlphaIndex', minimumAlphaIndex, 0, parameters.length - 1);
  } else if (suppliedInitialValues) {
    validateCapacity(
      id,
      'minimumAlphaIndex',
      minimumAlphaIndex,
      0,
      suppliedInitialValues.length - 1
    );
    validateSplatCompositeThreshold(id, 'minimumAlpha', suppliedInitialValues[minimumAlphaIndex]);
  } else {
    validateSplatCompositeThreshold(id, 'minimumAlpha', minimumAlpha);
  }

  const dispatch = props.dispatch ?? {kind: 'image'};
  validateRequirement(
    id,
    dispatch.kind === 'image' || dispatch.kind === 'positions',
    "dispatch.kind must be 'image' or 'positions'"
  );
  const queryPositions = dispatch.kind === 'positions' ? dispatch.positions : undefined;
  const walk = props.walk ?? (frame.cameraKind === 'slice' ? 'unordered' : 'ordered');
  validateRequirement(
    id,
    walk === 'ordered' || walk === 'unordered',
    "walk must be 'ordered' or 'unordered'"
  );
  const includePreciseCompositing = props.includePreciseCompositing === true;
  const includeFirstOmittedDepth = props.includeFirstOmittedDepth === true;
  validateRequirement(
    id,
    !includeFirstOmittedDepth || walk === 'ordered',
    "includeFirstOmittedDepth requires walk 'ordered'"
  );
  if (dispatch.kind === 'positions') {
    validateSinglePackedView(dispatch.positions, ['float32x2'], `${id} dispatch.positions`);
    validateCapacity(id, 'dispatch.positions rows', dispatch.positions.length, 0);
  }
  const invocationCount = queryPositions ? queryPositions.length : frame.width * frame.height;

  const inputs = Object.entries(props.inputs ?? {});
  const outputs = Object.entries(props.outputs ?? {});
  const additionalOutputs = Object.entries(props.additionalOutputs ?? {});
  const allOutputs = [...outputs, ...additionalOutputs];
  const atomicOutputs = Object.entries(props.atomicOutputs ?? {});
  validateSplatCompositeBindings(
    id,
    inputs,
    allOutputs,
    atomicOutputs,
    includePreciseCompositing ? SPLAT_PRECISE_HELPER_NAMES : []
  );
  validateSinglePackedView(candidateOverflow, ['uint32'], `${id} output.status.candidateOverflow`);
  validateViewLength(id, 'output.status.candidateOverflow', candidateOverflow, 1);
  const suppliedPrecisionCullCount = props.precisionStatus?.precisionCullCount;
  if (suppliedPrecisionCullCount !== undefined) {
    validateSinglePackedView(
      suppliedPrecisionCullCount,
      ['uint32'],
      `${id} output.status.precisionCullCount`
    );
    validateViewLength(id, 'output.status.precisionCullCount', suppliedPrecisionCullCount, 1);
  }
  const writableViews: Readonly<Record<string, GraphDataView>> = {
    ...Object.fromEntries(allOutputs.map(([name, view]) => [`output.${name}`, view])),
    ...Object.fromEntries(atomicOutputs.map(([name, view]) => [`output.${name}`, view])),
    'output.status.candidateOverflow': candidateOverflow,
    ...(suppliedPrecisionCullCount === undefined
      ? {}
      : {'output.status.precisionCullCount': suppliedPrecisionCullCount})
  };
  const readableViews = {
    ...Object.fromEntries(inputs),
    'dispatch.positions': queryPositions,
    parameters,
    'frame.records': frame.records,
    'frame.tileOffsets': frame.tileOffsets,
    'frame.sceneRows': frame.sceneRows,
    'frame.cameraParameters': frame.cameraParameters,
    ...Object.fromEntries(
      Object.entries(frame.status).map(([name, view]) => [`frame.status.${name}`, view])
    )
  };
  validateGraphOutputsDisjointFromInputs(id, writableViews, readableViews);
  const writableBuffers = new Map();
  for (const [name, view] of Object.entries(writableViews)) {
    const buffer = getGraphViewPhysicalBufferIdentity(view);
    const previous = writableBuffers.get(buffer);
    validateRequirement(
      id,
      previous === undefined,
      `${name} must use a different buffer from ${previous}`
    );
    writableBuffers.set(buffer, name);
  }

  const writableStatus = getSplatCompositeBinding(
    'candidateOverflow',
    candidateOverflow,
    'read_write'
  );
  const atomicStatus = {...writableStatus, type: 'atomic<u32>'} as const;

  const hasCandidates = frame.rowCount > 0 && frame.sceneRows.length > 0;
  const initialParameterValues =
    suppliedInitialValues ??
    (!parameters && hasCandidates ? Float32Array.of(minimumAlpha) : undefined);
  const canOverflow = hasCandidates && frame.sceneRows.length > maximumTileSplats;
  const tileOffsets = getSplatCompositeBinding('tileOffsets', frame.tileOffsets, 'read');
  // Frame CSR offsets end at the frame's live count. Clamp to physical pair capacity as well.
  const tileRange = /* wgsl */ `
let firstPair = min(readTileOffsets(tile), ${frame.sceneRows.length}u);
let endPair = clamp(readTileOffsets(tile + 1u), firstPair, ${frame.sceneRows.length}u);`;
  const checkTileOverflow = /* wgsl */ `let tile = index;
${tileRange}
if (endPair - firstPair > ${maximumTileSplats}u) {
  atomicOr(&candidateOverflow[candidateOverflowOffset], 1u);
}`;
  const imageOverflow =
    canOverflow && (!queryPositions || invocationCount === 0)
      ? {
          id: `${id}-tile-overflow`,
          bindings: [tileOffsets, atomicStatus],
          invocationCount: tileCount,
          declarations: getSplatCompositeAccessors('tileOffsets', frame.tileOffsets),
          body: checkTileOverflow
        }
      : undefined;

  const readBindings: [string, SplatCompositeInputView][] = [...inputs];
  if (hasCandidates)
    readBindings.push(
      ['records', frame.records],
      ['tileOffsets', frame.tileOffsets],
      ['sceneRows', frame.sceneRows]
    );
  if (parameters) readBindings.push(['parameters', parameters]);
  const initialParameterBindingIndex = initialParameterValues ? readBindings.length : undefined;
  if (queryPositions) readBindings.push(['queryPositions', queryPositions]);
  const readAccessors = readBindings.map(([name, view]) => getSplatCompositeAccessors(name, view));
  if (initialParameterBindingIndex !== undefined) {
    readAccessors.splice(
      initialParameterBindingIndex,
      0,
      getSplatCompositeAccessors('parameters', {format: 'float32', rowByteLength: 4})
    );
  }
  const bindings: WGSLKernelBinding[] = [
    ...readBindings.map(([name, view]) => getSplatCompositeBinding(name, view, 'read')),
    ...outputs.map(([name, view]) => getSplatCompositeBinding(name, view, 'read_write')),
    ...atomicOutputs.map(([name, view]) => ({
      name,
      view,
      type: 'atomic<u32>' as const,
      access: 'read_write' as const
    }))
  ];
  if (queryPositions && canOverflow) bindings.push(atomicStatus);

  const minimumAlphaExpression = `readParameters(${parameters || suppliedInitialValues ? minimumAlphaIndex : 0}u)`;
  const weightWords = includePreciseCompositing ? 'visitWeight' : 'weightWords';
  const position = queryPositions
    ? 'readQueryPositions(index)'
    : `vec2f(f32(index % ${frame.width}u), f32(index / ${frame.width}u)) + vec2f(0.5)`;
  const outside = queryPositions
    ? `!isSplatFinite(position.x) || !isSplatFinite(position.y)
  || any(position < vec2f(0.0)) || any(position >= vec2f(${frame.width}.0, ${frame.height}.0))`
    : 'false';
  const walkBody = hasCandidates
    ? /* wgsl */ `
if (!outside) {
  let tile = (u32(position.y) / ${frame.tileSize}u) * ${tileColumns}u + u32(position.x) / ${frame.tileSize}u;
  ${tileRange}
  let listedCount = endPair - firstPair;
  truncated = listedCount > ${maximumTileSplats}u;
  let walkCount = min(listedCount, ${maximumTileSplats}u);${includeFirstOmittedDepth ? '\n  var nextSplatPair = firstPair;' : ''}
  let minimumAlpha = ${minimumAlphaExpression};
  ${
    walk === 'ordered'
      ? `// Form the floor with the same two-word product. Two capped rows land exactly on it.
  let transparencyFloor = multiplySplatTransparency(SPLAT_FLOOR_FACTOR, SPLAT_FLOOR_FACTOR, roundingMask);`
      : ''
  }
  var stop = false;
  ${includePreciseCompositing ? 'var candidate = 0u;\n  for (;' : 'for (var candidate = 0u;'} candidate < walkCount; candidate++) {
    let row = readSceneRows(firstPair + candidate);${includeFirstOmittedDepth ? '\n    nextSplatPair = firstPair + candidate + 1u;' : ''}
    if (row >= ${frame.rowCount}u) { continue; }
    let recordOffset = row * ${GPU_SPLAT_FRAME_RECORD_STRIDE}u;
    if (!(readRecords(recordOffset + ${GPU_SPLAT_FRAME_RECORD_RADIUS}u) > 0.0)) { continue; }
    let mean = vec2f(
      readRecords(recordOffset + ${GPU_SPLAT_FRAME_RECORD_MEAN_X}u),
      readRecords(recordOffset + ${GPU_SPLAT_FRAME_RECORD_MEAN_Y}u));
    let conic = vec3f(
      readRecords(recordOffset + ${GPU_SPLAT_FRAME_RECORD_CONIC_A}u),
      readRecords(recordOffset + ${GPU_SPLAT_FRAME_RECORD_CONIC_B}u),
      readRecords(recordOffset + ${GPU_SPLAT_FRAME_RECORD_CONIC_C}u));
    let quadratic = getSplatConicQuadratic(conic, position, mean, roundingMask);
    if (!isSplatFinite(quadratic)) { continue; }
    let amplitude = readRecords(recordOffset + ${GPU_SPLAT_FRAME_RECORD_AMPLITUDE}u);
    let rawAlpha = amplitude * exp(-0.5 * max(quadratic, 0.0));
    let alpha = min(SPLAT_CAPPED_ALPHA.x, rawAlpha);
    if (!(alpha >= minimumAlpha)) { continue; }
    let depth = readRecords(recordOffset + ${GPU_SPLAT_FRAME_RECORD_DEPTH}u);
    let transmittance = ${walk === 'ordered' ? 'remainingTransparency.x' : '1.0'};
    let capped = rawAlpha >= SPLAT_CAPPED_ALPHA.x;
    let alphaWords = select(vec2f(alpha, 0.0), SPLAT_CAPPED_ALPHA, capped);
    let ${weightWords} = ${walk === 'ordered' ? 'multiplySplatTransparency(remainingTransparency, alphaWords, roundingMask)' : 'alphaWords'};
    let weight = getSplatRounded(${weightWords}.x + ${weightWords}.y, roundingMask);
    ${
      includePreciseCompositing
        ? `let complement = getSplatComplement(alpha, capped, roundingMask);
    let transparencyAfterVisit = multiplySplatTransparency(remainingTransparency, complement, roundingMask);`
        : ''
    }
    ${props.visit ?? ''}
    contributionCount++;
    ${
      includePreciseCompositing
        ? 'remainingTransparency = transparencyAfterVisit;'
        : `let complement = getSplatComplement(alpha, capped, roundingMask);
    remainingTransparency = multiplySplatTransparency(remainingTransparency, complement, roundingMask);`
    }
    if (stop${walk === 'ordered' ? ' || isSplatBelowFloor(remainingTransparency, transparencyFloor)' : ''}) { break; }
  }${includePreciseCompositing ? '\n  walkWouldContinue = candidate == walkCount;' : ''}${
    includeFirstOmittedDepth
      ? `
  if (truncated) {
    let omittedRow = readSceneRows(nextSplatPair);
    if (omittedRow < ${frame.rowCount}u) {
      firstOmittedDepth = readRecords(omittedRow * ${GPU_SPLAT_FRAME_RECORD_STRIDE}u + ${GPU_SPLAT_FRAME_RECORD_DEPTH}u);
    }
  }`
      : ''
  }
}`
    : '';
  const walkKernel =
    invocationCount > 0
      ? {
          id: `${id}-composite`,
          bindings,
          invocationCount:
            queryPositions && canOverflow ? Math.max(invocationCount, tileCount) : invocationCount,
          declarations: [
            SPLAT_COVARIANCE_WGSL,
            SPLAT_COMPOSITE_SUM_WGSL,
            SPLAT_COMPOSITE_ROUNDING_WGSL,
            ...(includePreciseCompositing ? [SPLAT_PRECISE_COMPOSITING_WGSL] : []),
            hasCandidates ? SPLAT_COMPOSITE_CONIC_WGSL : '',
            ...(includeFirstOmittedDepth
              ? [GET_NAN_WGSL.replace('getNaN', 'getSplatOmittedDepthNaN')]
              : []),
            ...readAccessors,
            ...outputs.map(([name, view]) => getSplatCompositeAccessors(name, view, true)),
            props.declarations
          ].join('\n'),
          body: /* wgsl */ `
${
  queryPositions && canOverflow
    ? `if (index < ${tileCount}u) {
  ${checkTileOverflow}
}
if (index >= ${invocationCount}u) { return; }`
    : ''
}
let position = ${position};
let outside = ${outside};
let roundingMask = ${hasCandidates ? 'readTileOffsets(0u)' : '0u'};
var remainingTransparency = vec2f(1.0, 0.0);
var contributionCount = 0u;
var truncated = false;${includeFirstOmittedDepth ? '\nvar firstOmittedDepth = getSplatOmittedDepthNaN();' : ''}
${includePreciseCompositing ? 'var walkWouldContinue = !outside;\n' : ''}${props.initialize ?? ''}
${walkBody}
let transmittance = remainingTransparency.x;
let opacityHigh = getSplatRounded(1.0 - transmittance, roundingMask);
let opacity = opacityHigh + (getSplatAdditionRoundingError(1.0, -transmittance, opacityHigh) - remainingTransparency.y);${includePreciseCompositing ? '\nlet hasPositiveWeight = isSplatBelowFloor(remainingTransparency, vec2f(1.0, 0.0));' : ''}
${props.finish}`
        }
      : undefined;

  const precisionCullCount = props.precisionStatus
    ? (suppliedPrecisionCullCount ?? createSplatPrecisionCullCountView(id, candidateOverflow))
    : undefined;
  const framePrecisionCullCount = frame.status.precisionCullCount;
  const framePrecisionValue = 'framePrecisionCullCount[framePrecisionCullCountOffset]';
  const frameLoss = ['frameOverflow[frameOverflowOffset] != 0u'];
  if (!precisionCullCount) frameLoss.push(`${framePrecisionValue} != 0u`);
  const reset = {
    id: `${id}-reset-overflow`,
    bindings: [
      getSplatCompositeBinding('frameOverflow', frame.status.overflow, 'read'),
      getSplatCompositeBinding('framePrecisionCullCount', framePrecisionCullCount, 'read'),
      writableStatus,
      ...(precisionCullCount
        ? [getSplatCompositeBinding('precisionCullCount', precisionCullCount, 'read_write')]
        : [])
    ],
    invocationCount: 1,
    body: [
      `candidateOverflow[candidateOverflowOffset] = select(0u, 1u, ${frameLoss.join(' || ')});`,
      precisionCullCount
        ? `precisionCullCount[precisionCullCountOffset] = ${framePrecisionValue};`
        : ''
    ].join('\n')
  };
  return {
    id,
    operation,
    invocationCount,
    precisionCullCount,
    views: [...Object.values(readableViews), ...Object.values(writableViews)],
    reset,
    imageOverflow,
    walk: walkKernel,
    initialParameterWords: initialParameterValues
      ? Array.from(
          new Uint32Array(
            initialParameterValues.buffer,
            initialParameterValues.byteOffset,
            initialParameterValues.length
          )
        )
      : undefined,
    initialParameterBindingIndex,
    estimatedCommandNodeCount:
      1 +
      Number(Boolean(imageOverflow)) +
      Number(Boolean(walkKernel)) +
      Number(Boolean(walkKernel && initialParameterValues))
  };
}

/** Declares status publication and the compositing dispatch from a validated plan. @internal */
export function getSplatCompositeNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  plan: SplatCompositePlan,
  settingsFallbackId?: string
): GPUCommandNode<Parameters>[] {
  return declareSplatCompositeNodes(graph, plan, settingsFallbackId).nodes;
}

/** Declares a composite and returns its optional graph-owned settings view for downstream passes. @internal */
export function declareSplatCompositeNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  plan: SplatCompositePlan,
  settingsFallbackId?: string
): {nodes: GPUCommandNode<Parameters>[]; initialParameters?: GraphDataView<'float32'>} {
  const {initialParameterBindingIndex, initialParameterWords, imageOverflow} = plan;
  const {reset} = plan;
  let {walk} = plan;
  validateGraphViewsBelongToGraph(plan.id, graph, plan.views);
  validateGraphChunkBindingRanges(
    graph,
    plan.id,
    Object.fromEntries(
      [reset, imageOverflow, walk].flatMap(
        kernel => kernel?.bindings.map(({name, view}) => [name, view]) ?? []
      )
    )
  );
  let initialParameters: GraphDataView<'float32'> | undefined;
  let parameterNodes: GPUCommandNode<Parameters>[] = [];
  if (walk && initialParameterWords && initialParameterBindingIndex !== undefined) {
    validateGPUStorageBindingByteLength(
      graph.device,
      plan.id,
      'initialParameterValues',
      initialParameterWords.length * Float32Array.BYTES_PER_ELEMENT,
      'reduce the initial parameter count'
    );
    const parameterValues = new Float32Array(Uint32Array.from(initialParameterWords).buffer);
    const settingsId = `${plan.id}-settings`;
    const createSettings = (resourceId: string) =>
      createSpatialStatisticsParameterNodes(graph, resourceId, parameterValues);
    const uploaded = allocateScratchResource(settingsId, createSettings, settingsFallbackId);
    initialParameters = uploaded.parameters;
    parameterNodes = uploaded.nodes;
    const bindings = [...walk.bindings];
    bindings.splice(
      initialParameterBindingIndex,
      0,
      getSplatCompositeBinding('parameters', initialParameters, 'read')
    );
    walk = {...walk, bindings};
  }
  const nodes = [reset, imageOverflow, walk].flatMap(kernel =>
    kernel
      ? [
          // contract-allow: single-invocation. Each pixel or query serially visits its tile's
          // ordered or unordered prefix; construction enforces GPU_SPLAT_MAXIMUM_TILE_SPLATS = 65536.
          createWGSLKernelNode(graph, {...kernel, operation: plan.operation})
        ]
      : []
  );
  return {nodes: [...parameterNodes, ...nodes], initialParameters};
}

function validateSplatCompositeBindings(
  id: string,
  inputs: readonly (readonly [string, SplatCompositeInputView])[],
  outputs: readonly (readonly [string, SplatCompositeOutputView])[],
  atomicOutputs: readonly (readonly [string, GraphDataView<'uint32'>])[],
  extraHelperNames: readonly string[]
): void {
  const names = new Set(RESERVED_BINDINGS);
  for (const [name] of [...inputs, ...outputs, ...atomicOutputs]) {
    validateWGSLIdentifier(id, 'composite binding', name);
    validateRequirement(
      id,
      /^[a-z]/.test(name) && !names.has(name),
      `composite binding ${name} must start with a lowercase letter and be unique and unreserved`
    );
    names.add(name);
  }
  validateKernelNamespace(
    id,
    [...names].map(name => ({name})),
    [],
    [
      'splatAccessorRow',
      'splatAccessorValue',
      'splatAccessorAddress',
      ...SPLAT_COMPOSITE_HELPER_NAMES,
      ...extraHelperNames,
      ...['sceneRows', 'parameters', 'queryPositions', 'records', 'tileOffsets'].map(
        name => `read${getSplatCompositeBindingTitle(name)}`
      ),
      ...[...inputs, ...outputs].map(([name]) => `read${getSplatCompositeBindingTitle(name)}`),
      ...outputs.map(([name]) => `write${getSplatCompositeBindingTitle(name)}`)
    ]
  );
  for (const [name, view] of inputs)
    validateSinglePackedView(view, INPUT_FORMATS, `${id} input.${name}`);
  for (const [name, view] of outputs)
    validateSinglePackedView(view, OUTPUT_FORMATS, `${id} output.${name}`);
  for (const [name, view] of atomicOutputs)
    validateSinglePackedView(view, ['uint32'], `${id} output.${name}`);
}

function getSplatCompositeBinding(
  name: string,
  view: SplatCompositeInputView,
  access: WGSLKernelBinding['access']
): WGSLKernelBinding {
  return {
    name,
    view,
    type: view.format === 'uint32' || view.format === 'unorm8x4' ? 'u32' : 'f32',
    access
  };
}

function getSplatCompositeAccessors(
  name: string,
  view: Pick<SplatCompositeInputView, 'format' | 'rowByteLength'>,
  writable = false
): string {
  const title = getSplatCompositeBindingTitle(name);
  if (view.format === 'unorm8x4') {
    return `fn read${title}(splatAccessorRow: u32) -> vec4f { return unpack4x8unorm(${name}[${name}Offset + splatAccessorRow]); }`;
  }
  const stride = view.rowByteLength / 4;
  const valueType = stride > 1 ? `vec${stride}f` : view.format === 'uint32' ? 'u32' : 'f32';
  const words = Array.from(
    {length: stride},
    (_, component) => `${name}[splatAccessorAddress + ${component}u]`
  );
  const address = `let splatAccessorAddress = ${name}Offset + splatAccessorRow * ${stride}u;`;
  const read = stride > 1 ? `${valueType}(${words.join(', ')})` : words[0];
  const write = words
    .map(
      (word, component) =>
        `${word} = ${stride > 1 ? `splatAccessorValue[${component}u]` : 'splatAccessorValue'};`
    )
    .join(' ');
  return `fn read${title}(splatAccessorRow: u32) -> ${valueType} { ${address} return ${read}; }
${writable ? `fn write${title}(splatAccessorRow: u32, splatAccessorValue: ${valueType}) { ${address} ${write} }` : ''}`;
}

function getSplatCompositeBindingTitle(name: string): string {
  return name[0].toUpperCase() + name.slice(1);
}
