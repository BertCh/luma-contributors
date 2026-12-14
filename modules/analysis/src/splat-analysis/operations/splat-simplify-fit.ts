// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {GPU_SPLAT_VOXEL_MERGE_FLAGS} from './gpu-splat-voxel-merge';
import {SPLAT_COVARIANCE_WGSL} from './splat-covariance-wgsl';
import type {GPUSplatScene} from './splat-scene';
import {
  getSplatSimplifyColorWGSL,
  SPLAT_SIMPLIFY_OPERATION,
  SPLAT_SIMPLIFY_PARAMETERS_WGSL
} from './splat-simplify-keys';
import {MERGE_WEIGHT_STRIDE} from './splat-voxel-merge-nodes';
import {
  SPLAT_MERGE_FIT_WGSL,
  SPLAT_MERGE_MASS_WGSL,
  SPLAT_MERGE_POSITION_WGSL,
  SPLAT_MERGE_READ_MASS_WGSL,
  SPLAT_MERGE_ROTATION_WGSL
} from './splat-voxel-merge-wgsl';

/** Per-group fit state: geometry words, flags, attribute weights, decision and four RGBA words. @internal */
export const SIMPLIFY_FIT_WORDS = 20;

/** Shared field offsets for grouping, fit decisions and publication. @internal */
export const SPLAT_SIMPLIFY_LAYOUT_WGSL = /* wgsl */ `
const FIT_WORDS: u32 = ${SIMPLIFY_FIT_WORDS}u;
const FIT_FLAGS: u32 = 11u;
const FIT_HEAVIEST: u32 = 12u;
const FIT_EXPONENT: u32 = 13u;
const FIT_INVERSE_WEIGHT: u32 = 14u;
const FIT_DECISION: u32 = 15u;
const FIT_COLOR: u32 = 16u;
const COPY_SOURCE: u32 = 0u;
const ACCEPT_MERGE: u32 = 1u;
const GROUP_TOO_LARGE: u32 = 2u;
`;

/** Fits one Gaussian per bounded segment, retaining enough state to decide and publish later. @internal */
export function getSplatSimplifyFitNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: {
    id: string;
    scene: GPUSplatScene;
    sortedRows: GraphDataView<'uint32'>;
    highKeys: GraphDataView<'uint32'>;
    starts: GraphDataView<'uint32'>;
    parameters: GraphDataView<'float32'>;
    passKey: number;
    maximumRowsPerGroup: number;
  }
) {
  const {id, scene, sortedRows, highKeys, starts, parameters, passKey, maximumRowsPerGroup} = props;
  const {positions, scales, rotations, opacities, colors} = scene;
  const rowCount = positions.length;
  const fit = createTransientView(graph, `${id}-fits`, 'uint32', rowCount * SIMPLIFY_FIT_WORDS);
  const weights = createTransientView(
    graph,
    `${id}-mass-words`,
    'uint32',
    rowCount * MERGE_WEIGHT_STRIDE
  );
  const flags = GPU_SPLAT_VOXEL_MERGE_FLAGS;
  const nodes = [
    createWGSLKernelNode(graph, {
      id: `${id}-mass`,
      operation: SPLAT_SIMPLIFY_OPERATION,
      bindings: [
        getWGSLKernelBinding('scales', scales),
        getWGSLKernelBinding('opacities', opacities),
        getWGSLKernelBinding('highKeys', highKeys),
        getWGSLKernelBinding('weights', weights, 'read_write')
      ],
      invocationCount: rowCount,
      constants: {PASS_KEY: passKey},
      declarations: /* wgsl */ `override PASS_KEY: u32; ${SPLAT_MERGE_MASS_WGSL}`,
      body: /* wgsl */ `
        if (highKeys[highKeysOffset + index] >= PASS_KEY) { return; }
        let offset = scalesOffset + 3u * index;
        let scale = vec3f(scales[offset], scales[offset + 1u], scales[offset + 2u]);
        let mass = getMergeMass(scale, opacities[opacitiesOffset + index]);
        let massOffset = weightsOffset + 4u * index;
        weights[massOffset] = mass.words.x;
        weights[massOffset + 1u] = mass.words.y;
        weights[massOffset + 2u] = mass.words.z;
        weights[massOffset + 3u] = bitcast<u32>(mass.exponent);`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-fit`,
      operation: SPLAT_SIMPLIFY_OPERATION,
      bindings: [
        getWGSLKernelBinding('positions', positions),
        getWGSLKernelBinding('scales', scales),
        getWGSLKernelBinding('rotations', rotations),
        getWGSLKernelBinding('weights', weights),
        getWGSLKernelBinding('parameters', parameters),
        getWGSLKernelBinding('starts', starts),
        getWGSLKernelBinding('sortedRows', sortedRows),
        getWGSLKernelBinding('fit', fit, 'read_write')
      ],
      // contract-allow: single-invocation stable passes across one key run, bounded by
      // maximumRowsPerGroup, GPU_SPLAT_SIMPLIFY_MAXIMUM_ROWS_PER_GROUP = 4096.
      invocationCount: rowCount,
      constants: {PASS_KEY: passKey, MAXIMUM_ROWS_PER_GROUP: maximumRowsPerGroup},
      declarations: /* wgsl */ `
        override PASS_KEY: u32;
        override MAXIMUM_ROWS_PER_GROUP: u32;
        ${SPLAT_SIMPLIFY_LAYOUT_WGSL}
        ${SPLAT_COVARIANCE_WGSL}
        ${SPLAT_SIMPLIFY_PARAMETERS_WGSL}
        ${SPLAT_MERGE_POSITION_WGSL}
        ${SPLAT_MERGE_ROTATION_WGSL}
        ${SPLAT_MERGE_MASS_WGSL}
        ${SPLAT_MERGE_READ_MASS_WGSL}
        ${SPLAT_MERGE_FIT_WGSL}`,
      body: /* wgsl */ `
        if (index >= starts[startsOffset]) { return; }
        let fitOffsetRow = fitOffset + index * FIT_WORDS;
        fit[fitOffsetRow + FIT_DECISION] = COPY_SOURCE;
        fit[fitOffsetRow + FIT_FLAGS] = 0u;
        let segment = startsOffset + 1u + 2u * index;
        let start = starts[segment];
        let count = starts[segment + 2u] - start;
        if (starts[segment + 1u] >= PASS_KEY || count < 2u) { return; }
        if (count > MAXIMUM_ROWS_PER_GROUP) {
          fit[fitOffsetRow + FIT_DECISION] = GROUP_TOO_LARGE;
          return;
        }

        var heaviestRow = sortedRows[sortedRowsOffset + start];
        var heaviest = makeMergeMass(vec3u(0u), 0);
        for (var member = 0u; member < count; member++) {
          let row = sortedRows[sortedRowsOffset + start + member];
          let mass = readMergeMass(row);
          if (mass.words.x != 0u && isMergeMassGreater(mass, heaviest)) {
            heaviest = mass;
            heaviestRow = row;
          }
        }

        let zeroMass = heaviest.words.x == 0u;
        var rowFlags = select(0u, ${flags.ZERO_MASS}u, zeroMass);
        let anchor = getMergePosition(heaviestRow);
        let anchorScale = getMergeScale(heaviestRow);
        let anchorRotation = getMergeRotation(heaviestRow);
        var extent = getMergeMaximumComponent(anchorScale);
        var identical = true;
        var weightSum = 0.0;
        var weightError = 0.0;
        var exactWeight = vec4u(0u);
        var discardedWeightCount = 0u;
        for (var member = 0u; member < count; member++) {
          let row = sortedRows[sortedRowsOffset + start + member];
          let mass = readMergeMass(row);
          let weight = select(getMergeWeight(mass, heaviest.exponent), 1.0, zeroMass);
          if (mass.words.x != 0u) {
            let shifted = shiftMergeMass(mass.words, heaviest.exponent - mass.exponent);
            exactWeight = addMergeMassWords(exactWeight, shifted.words);
            discardedWeightCount += u32(shifted.discarded);
          }
          if (weight <= 0.0) {
            if (mass.words.x != 0u) { rowFlags |= ${flags.NUMERICAL_APPROXIMATION}u; }
            continue;
          }
          let position = getMergePosition(row);
          let relativePosition = position - anchor;
          if (!isMergeVectorFinite(relativePosition)) {
            fit[fitOffsetRow + FIT_FLAGS] = ${flags.NUMERICAL_APPROXIMATION}u;
            return;
          }
          let scale = getMergeScale(row);
          let rotation = getMergeRotation(row);
          extent = max(extent, max(getMergeMaximumComponent(relativePosition), getMergeMaximumComponent(scale)));
          identical = identical && all(bitcast<vec3u>(position) == bitcast<vec3u>(anchor)) &&
            all(bitcast<vec3u>(scale) == bitcast<vec3u>(anchorScale)) &&
            all(bitcast<vec4u>(rotation) == bitcast<vec4u>(anchorRotation));
          addMergeWeight(&weightSum, &weightError, weight);
        }

        weightSum = getMergeWeightTotal(weightSum, weightError);
        let inverseWeight = 1.0 / weightSum;
        var mean = anchor;
        var mergedScale: vec3f;
        var rotation: vec4f;
        if (identical) {
          let order = getMergeScaleOrder(anchorScale);
          let axes = getSplatRotationMatrix(anchorRotation);
          mergedScale = vec3f(anchorScale[order.x], anchorScale[order.y], anchorScale[order.z]);
          rotation = getMergeQuaternion(axes[order.x], axes[order.y]);
        } else {
          let unit = frexp(max(extent, 0x1p-126)).exp;
          var weightedOffset = vec3f(0.0);
          var offsetError = vec3f(0.0);
          for (var member = 0u; member < count; member++) {
            let row = sortedRows[sortedRowsOffset + start + member];
            let weight = select(getMergeWeight(readMergeMass(row), heaviest.exponent), 1.0, zeroMass);
            if (weight > 0.0) {
              let term = weight * getMergeUnitVector(getMergePosition(row) - anchor, -unit);
              let next = weightedOffset + term;
              offsetError += getMergeVectorAddError(weightedOffset, term, next);
              weightedOffset = next;
            }
          }
          let meanOffset = (weightedOffset + offsetError) * inverseWeight;
          mean = anchor + getMergeUnitVector(meanOffset, unit);

          // Centre spread and source axes are rows of a square root of the covariance.
          // Reduce their rows with QR before any squaring and diagonalize the factor directly.
          var factor = mat3x3f();
          for (var member = 0u; member < count; member++) {
            let row = sortedRows[sortedRowsOffset + start + member];
            let weight = select(getMergeWeight(readMergeMass(row), heaviest.exponent), 1.0, zeroMass);
            if (weight > 0.0) {
              let offset = getMergeUnitVector(getMergePosition(row) - anchor, -unit) - meanOffset;
              appendMergeFactor(&factor, offset * sqrt(weight * inverseWeight));
            }
          }
          var minimumVariance = 0.0;
          for (var member = 0u; member < count; member++) {
            let row = sortedRows[sortedRowsOffset + start + member];
            let weight = select(getMergeWeight(readMergeMass(row), heaviest.exponent), 1.0, zeroMass);
            if (weight > 0.0) {
              let scales = getMergeUnitVector(getMergeScale(row), -unit) * sqrt(weight * inverseWeight);
              let axes = getSplatRotationMatrix(getMergeRotation(row));
              appendMergeFactor(&factor, axes[0] * scales.x);
              appendMergeFactor(&factor, axes[1] * scales.y);
              appendMergeFactor(&factor, axes[2] * scales.z);
              let minimumScale = min(scales.x, min(scales.y, scales.z));
              minimumVariance += minimumScale * minimumScale;
            }
          }
          var columns = transpose(factor);
          var basis = mat3x3f(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0), vec3f(0.0, 0.0, 1.0));
          var rotating = true;
          for (var sweep = 0u; sweep < 16u; sweep++) {
            let firstPair = rotateMergeFactor(&columns, &basis, 0u, 1u);
            let secondPair = rotateMergeFactor(&columns, &basis, 0u, 2u);
            let thirdPair = rotateMergeFactor(&columns, &basis, 1u, 2u);
            rotating = firstPair || secondPair || thirdPair;
            if (!rotating) { break; }
          }
          let lengths = vec3f(getMergeNorm(columns[0]), getMergeNorm(columns[1]), getMergeNorm(columns[2]));
          let order = getMergeScaleOrder(lengths);
          // Every source covariance dominates min(scale)^2 I. An appreciably smaller
          // recovered scale indicates thickness lost even in the factor arithmetic.
          if (rotating || !isMergeVectorFinite(lengths) || lengths[order.x] <= 0.0 ||
              lengths[order.x] < 0.995 * sqrt(minimumVariance)) {
            fit[fitOffsetRow + FIT_FLAGS] = ${flags.NUMERICAL_APPROXIMATION}u;
            return;
          }
          mergedScale = getMergeUnitVector(vec3f(lengths[order.x], lengths[order.y], lengths[order.z]), unit);
          rotation = getMergeQuaternion(basis[order.x], basis[order.y]);
        }

        if (!isMergeVectorFinite(mean) || !isMergeVectorFinite(mergedScale)) {
          fit[fitOffsetRow + FIT_FLAGS] = ${flags.NUMERICAL_APPROXIMATION}u;
          return;
        }
        let minimumScale = vec3f(getMergeMinimumScale());
        if (any(mergedScale < minimumScale)) { rowFlags |= ${flags.SCALE_FLOORED}u; }
        mergedScale = max(mergedScale, minimumScale);
        if (mergedScale.z > getMaximumMergedScale()) { return; }

        var opacity = 0.0;
        if (!zeroMass) {
          let volume = getMergeMass(mergedScale, 1.0);
          let saturation = classifyMergeSaturation(exactWeight, discardedWeightCount, heaviest.exponent, volume);
          if (saturation == 1u) {
            rowFlags |= ${flags.OPACITY_SATURATED}u;
            opacity = 1.0;
          } else {
            if (saturation == 2u) { rowFlags |= ${flags.NUMERICAL_APPROXIMATION}u; }
            let fitted = getMergeFittedOpacity(weightSum, heaviest.exponent, volume);
            opacity = fitted.opacity;
            if (fitted.lostPositiveMass) { rowFlags |= ${flags.NUMERICAL_APPROXIMATION}u; }
          }
        }
        ${[
          'mean.x',
          'mean.y',
          'mean.z',
          'mergedScale.x',
          'mergedScale.y',
          'mergedScale.z',
          'rotation.x',
          'rotation.y',
          'rotation.z',
          'rotation.w',
          'opacity'
        ]
          .map((field, index) => `fit[fitOffsetRow + ${index}u] = bitcast<u32>(${field});`)
          .join('\n')}
        fit[fitOffsetRow + FIT_FLAGS] = rowFlags;
        fit[fitOffsetRow + FIT_HEAVIEST] = heaviestRow;
        fit[fitOffsetRow + FIT_EXPONENT] = bitcast<u32>(heaviest.exponent);
        fit[fitOffsetRow + FIT_INVERSE_WEIGHT] = bitcast<u32>(inverseWeight);
        fit[fitOffsetRow + FIT_DECISION] = ACCEPT_MERGE;`
    })
  ];
  if (colors) {
    const packed = colors.format === 'unorm8x4';
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-fit-colors`,
        operation: SPLAT_SIMPLIFY_OPERATION,
        bindings: [
          getWGSLKernelBinding('starts', starts),
          getWGSLKernelBinding('sortedRows', sortedRows),
          getWGSLKernelBinding('weights', weights),
          {name: 'colors', view: colors, type: 'u32', access: 'read'},
          getWGSLKernelBinding('fit', fit, 'read_write')
        ],
        // contract-allow: single-invocation each colour walk is over an accepted equal-key
        // run bounded by maximumRowsPerGroup, GPU_SPLAT_SIMPLIFY_MAXIMUM_ROWS_PER_GROUP = 4096.
        invocationCount: rowCount,
        constants: {MAXIMUM_ROWS_PER_GROUP: maximumRowsPerGroup},
        declarations: /* wgsl */ `
          override MAXIMUM_ROWS_PER_GROUP: u32;
          ${SPLAT_SIMPLIFY_LAYOUT_WGSL}
          ${SPLAT_COVARIANCE_WGSL}
          ${SPLAT_MERGE_MASS_WGSL}
          ${SPLAT_MERGE_READ_MASS_WGSL}
          ${getSplatSimplifyColorWGSL(packed)}`,
        body: /* wgsl */ `
          if (index >= starts[startsOffset]) { return; }
          let offset = fitOffset + index * FIT_WORDS;
          if (fit[offset + FIT_DECISION] != ACCEPT_MERGE) { return; }
          let segment = startsOffset + 1u + 2u * index;
          let start = starts[segment];
          let count = min(starts[segment + 2u] - start, MAXIMUM_ROWS_PER_GROUP);
          let exponent = bitcast<i32>(fit[offset + FIT_EXPONENT]);
          let inverseWeight = bitcast<f32>(fit[offset + FIT_INVERSE_WEIGHT]);
          let zeroMass = (fit[offset + FIT_FLAGS] & ${flags.ZERO_MASS}u) != 0u;
          var color = vec4f(0.0);
          for (var member = 0u; member < count; member++) {
            let sourceRow = sortedRows[sortedRowsOffset + start + member];
            let weight = select(getMergeWeight(readMergeMass(sourceRow), exponent), 1.0, zeroMass);
            if (weight > 0.0) {
              let sampleColor = getSimplifyColor(sourceRow);
              let finite = isSimplifyColorFinite(sampleColor);
              if (!all(finite)) { fit[offset + FIT_FLAGS] |= ${flags.COLOR_APPROXIMATION}u; }
              color += select(vec4f(0.0), sampleColor, finite) * (weight * inverseWeight);
            }
          }
          let finite = isSimplifyColorFinite(color);
          if (!all(finite)) { fit[offset + FIT_FLAGS] |= ${flags.COLOR_APPROXIMATION}u; }
          color = select(vec4f(0.0), color, finite);
          ${
            packed
              ? 'fit[offset + FIT_COLOR] = pack4x8unorm(color);'
              : ['x', 'y', 'z', 'w']
                  .map(
                    (axis, index) =>
                      `fit[offset + FIT_COLOR + ${index}u] = bitcast<u32>(color.${axis});`
                  )
                  .join('\n')
          }`
      })
    );
  }
  return {nodes, fit};
}
