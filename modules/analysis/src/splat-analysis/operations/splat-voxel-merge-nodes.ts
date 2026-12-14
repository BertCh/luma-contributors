// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUScan} from '@luma.gl/graph/gpu-primitives';
import {getBinarySearchWGSL} from '../../analysis-core/kernels/binary-search-wgsl';
import {createSpatialStatisticsParameterNodes} from '../../analysis-core/kernels/spatial-statistics-parameter-nodes';
import {SCALED_QUOTIENT_WGSL} from '../../analysis-core/kernels/scaled-quotient-wgsl';
import {createStableLexicographicIndexSortNodes} from '../../analysis-core/kernels/stable-lexicographic-index-sort';
import {GET_NAN_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  createFillNode,
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {GPU_SPLAT_VOXEL_MERGE_FLAGS, type GPUSplatVoxelMergeOutput} from './gpu-splat-voxel-merge';
import {SPLAT_COVARIANCE_WGSL} from './splat-covariance-wgsl';
import type {GPUSplatScene} from './splat-scene';
import {getSplatSimplifyColorWGSL} from './splat-simplify-keys';
import type {GPUSplatVoxelGrid} from './splat-voxel-grid';
import {
  SPLAT_MERGE_CELL_WGSL,
  SPLAT_MERGE_FACE_WGSL,
  SPLAT_MERGE_FIT_WGSL,
  SPLAT_MERGE_GRID_WGSL,
  SPLAT_MERGE_MASS_WGSL,
  SPLAT_MERGE_POSITION_WGSL,
  SPLAT_MERGE_READ_MASS_WGSL,
  SPLAT_MERGE_ROTATION_WGSL
} from './splat-voxel-merge-wgsl';

/** Per-frame candidate-overflow and emitted approximation flags. @internal */
export const MERGE_DIAGNOSTIC_WORDS = 2;
/** Sorted start and retained length of each emitted run. @internal */
export const MERGE_SEGMENT_STRIDE = 2;
/** Exact mass significand (96 bits) and exponent. @internal */
export const MERGE_WEIGHT_STRIDE = 4;
/** Packed finish state: scene columns, per-row flags and optional attribute weights. @internal */
export const MERGE_FIT_STRIDE = 15;

const OPERATION = 'GPUSplatVoxelMerge';

type MergeNodeProps = {
  id: string;
  scene: GPUSplatScene;
  parameters?: GraphDataView<'float32'>;
  initialValues: Float32Array;
  dimensions: GPUSplatVoxelGrid['dimensions'];
  cellCount: number;
  maximumOutputRows: number;
  maximumRowsPerVoxel: number;
  output: GPUSplatVoxelMergeOutput;
};

const GRID_CONSTANTS = `
override COLUMNS: u32;
override ROWS: u32;
`;
const SEGMENT_AND_FIT_WGSL = /* wgsl */ `
const SEGMENT_STRIDE: u32 = ${MERGE_SEGMENT_STRIDE}u;
const FIT_STRIDE: u32 = ${MERGE_FIT_STRIDE}u;
`;

/** Declares the indexed merge, with storage proportional to input and compact output capacities. @internal */
export function getSplatVoxelMergeNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: MergeNodeProps
): GPUCommandNode<Parameters>[] {
  const {scene, id, cellCount, initialValues, maximumRowsPerVoxel, maximumOutputRows, output} =
    props;
  const {positions, scales, rotations, opacities, mask} = scene;
  const [columns, rows, layers] = props.dimensions;
  const gridConstants = {COLUMNS: columns, ROWS: rows, LAYERS: layers};
  const rowCount = positions.length;
  const {parameters, nodes} = createSpatialStatisticsParameterNodes(
    graph,
    `${id}-frame-parameters`,
    props.parameters ?? initialValues
  );
  const diagnostics = createTransientView(
    graph,
    `${id}-diagnostics`,
    'uint32',
    MERGE_DIAGNOSTIC_WORDS
  );
  const segments = createTransientView(
    graph,
    `${id}-segments`,
    'uint32',
    1 + MERGE_SEGMENT_STRIDE * maximumOutputRows
  );
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-initialize`,
      operation: OPERATION,
      bindings: [
        getWGSLKernelBinding('diagnostics', diagnostics, 'read_write'),
        getWGSLKernelBinding('segments', segments, 'read_write')
      ],
      invocationCount: 1,
      body: /* wgsl */ `
        diagnostics[diagnosticsOffset] = 0u;
        diagnostics[diagnosticsOffset + 1u] = 0u;
        segments[segmentsOffset] = 0u;
      `
    })
  );

  let sortedKeys: GraphDataView<'uint32'> | undefined;
  if (rowCount > 0) {
    const keys = createTransientView(graph, `${id}-keys`, 'uint32', rowCount);
    const sourceRows = createTransientView(graph, `${id}-source-rows`, 'uint32', rowCount);
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-keys`,
        operation: OPERATION,
        bindings: [
          getWGSLKernelBinding('positions', positions),
          getWGSLKernelBinding('scales', scales),
          getWGSLKernelBinding('rotations', rotations),
          getWGSLKernelBinding('opacities', opacities),
          ...(mask ? [getWGSLKernelBinding('mask', mask)] : []),
          getWGSLKernelBinding('parameters', parameters),
          getWGSLKernelBinding('keys', keys, 'read_write'),
          getWGSLKernelBinding('sourceRows', sourceRows, 'read_write')
        ],
        invocationCount: rowCount,
        constants: {...gridConstants, CELL_COUNT: cellCount},
        declarations: /* wgsl */ `
        ${GRID_CONSTANTS}
        override CELL_COUNT: u32;
        override LAYERS: u32;
        ${SPLAT_COVARIANCE_WGSL}
        ${SCALED_QUOTIENT_WGSL}
        ${SPLAT_MERGE_FACE_WGSL}
        ${SPLAT_MERGE_GRID_WGSL}
        ${SPLAT_MERGE_CELL_WGSL}
        ${SPLAT_MERGE_POSITION_WGSL}
        ${SPLAT_MERGE_ROTATION_WGSL}
        fn getMergeCellCoordinate(position: f32, origin: f32, cellSize: f32, axisCount: u32) -> f32 {
          var difference = position - origin;
          var power = 0;
          if (!isSplatFinite(difference)) {
            difference = position * 0.5 - origin * 0.5;
            power = 1;
          }
          if (difference <= 0.0) { return 0.0; }
          // An obviously out-of-grid quotient may exceed float32. Reject it before scaling.
          let extent = f32(axisCount);
          let exponent = frexp(difference).exp - frexp(cellSize).exp + power;
          if (exponent > frexp(extent).exp) { return extent; }
          return getScaledQuotient(difference, cellSize, 1.0, power);
        }
        fn getMergeCellAxis(position: f32, origin: f32, cellSize: f32, axisCount: u32) -> u32 {
          let coordinate = getMergeCellCoordinate(position, origin, cellSize, axisCount);
          let proposed = min(u32(coordinate), axisCount);
          if (!isMergeAtOrAboveFace(position, origin, cellSize, proposed)) {
            return select(proposed - 1u, axisCount, proposed == 0u);
          }
          if (proposed < axisCount && isMergeAtOrAboveFace(position, origin, cellSize, proposed + 1u)) {
            return proposed + 1u;
          }
          return proposed;
        }
        fn classifyMergeRow(row: u32) -> u32 {
          // Exclusion keys sort after every cell, in contiguous reason groups.
          ${mask ? 'if (mask[maskOffset + row] == 0u) { return CELL_COUNT; }' : ''}
          let position = getMergePosition(row);
          let opacity = opacities[opacitiesOffset + row];
          if (!isSplatRowValid(position, getMergeScale(row), getMergeRotation(row), opacity)) {
            return CELL_COUNT + 1u;
          }
          if (!isMergeParametersValid()) { return CELL_COUNT + 3u; }
          let origin = getMergeOrigin();
          let cellSize = getMergeCellSize();
          let cell = vec3u(getMergeCellAxis(position.x, origin.x, cellSize, COLUMNS),
            getMergeCellAxis(position.y, origin.y, cellSize, ROWS),
            getMergeCellAxis(position.z, origin.z, cellSize, LAYERS));
          if (any(cell >= vec3u(COLUMNS, ROWS, LAYERS))) { return CELL_COUNT + 2u; }
          return getMergeCellKey(cell);
        }
      `,
        body: /* wgsl */ `
        keys[keysOffset + index] = classifyMergeRow(index);
        sourceRows[sourceRowsOffset + index] = index;
      `
      })
    );
    const sort = createStableLexicographicIndexSortNodes(graph, {
      id: `${id}-sort`,
      operation: OPERATION,
      indices: sourceRows,
      indicesAreIdentity: true,
      keys: [{view: keys, keyBits: Math.ceil(Math.log2(cellCount + 4))}]
    });
    nodes.push(...sort.nodes);
    sortedKeys = sort.sortedPrimaryKeys;
    const sortedRows = sort.sortedIndices;
    const headFlags = createTransientView(graph, `${id}-head-flags`, 'uint32', rowCount);
    const ranks = createTransientView(graph, `${id}-ranks`, 'uint32', rowCount);
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-mark-heads`,
        operation: OPERATION,
        bindings: [
          getWGSLKernelBinding('sortedKeys', sortedKeys),
          getWGSLKernelBinding('headFlags', headFlags, 'read_write'),
          getWGSLKernelBinding('diagnostics', diagnostics, 'atomic')
        ],
        invocationCount: rowCount,
        constants: {
          CELL_COUNT: cellCount,
          ROW_COUNT: rowCount,
          MAXIMUM_ROWS_PER_VOXEL: maximumRowsPerVoxel
        },
        declarations:
          'override CELL_COUNT: u32; override ROW_COUNT: u32; override MAXIMUM_ROWS_PER_VOXEL: u32;',
        body: /* wgsl */ `
          let key = sortedKeys[sortedKeysOffset + index];
          let head = key < CELL_COUNT && (index == 0u || key != sortedKeys[sortedKeysOffset + index - 1u]);
          headFlags[headFlagsOffset + index] = u32(head);
          let firstDropped = index + MAXIMUM_ROWS_PER_VOXEL;
          if (head && firstDropped < ROW_COUNT && sortedKeys[sortedKeysOffset + firstDropped] == key) {
            atomicOr(&diagnostics[diagnosticsOffset], 1u);
          }
        `
      }),
      ...new GPUScan({id: `${id}-rank-heads`, input: headFlags, output: ranks}).getCommandNodes(
        graph
      ),
      createWGSLKernelNode(graph, {
        id: `${id}-compact-segments`,
        operation: OPERATION,
        bindings: [
          getWGSLKernelBinding('headFlags', headFlags),
          getWGSLKernelBinding('ranks', ranks),
          ...(maximumOutputRows > 0 ? [getWGSLKernelBinding('sortedKeys', sortedKeys)] : []),
          getWGSLKernelBinding('segments', segments, 'read_write')
        ],
        invocationCount: maximumOutputRows > 0 ? rowCount : 1,
        declarations:
          maximumOutputRows > 0
            ? SEGMENT_AND_FIT_WGSL + getBinarySearchWGSL('sortedKeys')
            : undefined,
        body:
          maximumOutputRows > 0
            ? /* wgsl */ `
          let rank = ranks[ranksOffset + index];
          let head = headFlags[headFlagsOffset + index];
          if (index == ${rowCount - 1}u) {
            segments[segmentsOffset] = rank + head;
          }
          if (head == 0u || rank >= ${maximumOutputRows}u) { return; }
          let key = sortedKeys[sortedKeysOffset + index];
          let end = upperBoundSortedKeys(index + 1u, min(index + ${maximumRowsPerVoxel}u, ${rowCount}u), key);
          let segmentOffset = segmentsOffset + 1u + rank * SEGMENT_STRIDE;
          segments[segmentOffset] = index;
          segments[segmentOffset + 1u] = end - index;
        `
            : /* wgsl */ `
          let last = ${rowCount - 1}u;
          segments[segmentsOffset] = ranks[ranksOffset + last] + headFlags[headFlagsOffset + last];
        `
      })
    );
    if (output.outputRows) {
      nodes.push(
        maximumOutputRows === 0
          ? createFillNode(graph, {
              id: `${id}-clear-source-map`,
              operation: OPERATION,
              view: output.outputRows,
              type: 'u32',
              value: '0xffffffffu'
            })
          : createWGSLKernelNode(graph, {
              id: `${id}-map-source-rows`,
              operation: OPERATION,
              bindings: [
                getWGSLKernelBinding('sortedRows', sortedRows),
                getWGSLKernelBinding('headFlags', headFlags),
                getWGSLKernelBinding('ranks', ranks),
                getWGSLKernelBinding('segments', segments),
                getWGSLKernelBinding('outputRows', output.outputRows, 'read_write')
              ],
              invocationCount: rowCount,
              declarations: SEGMENT_AND_FIT_WGSL,
              body: /* wgsl */ `
          // The inclusive head count is the one-based rank of the run containing this row.
          let onePastRank = ranks[ranksOffset + index] + headFlags[headFlagsOffset + index];
          var outputRow = 0xffffffffu;
          if (onePastRank > 0u && onePastRank <= ${maximumOutputRows}u) {
            let rank = onePastRank - 1u;
            let segmentOffset = segmentsOffset + 1u + rank * SEGMENT_STRIDE;
            let first = segments[segmentOffset];
            let end = first + segments[segmentOffset + 1u];
            // Excluded keys sort after all occupied runs, beyond the last run's retained end.
            if (index >= first && index < end) {
              outputRow = rank;
            }
          }
          let sourceRow = sortedRows[sortedRowsOffset + index];
          outputRows[outputRowsOffset + sourceRow] = outputRow;
        `
            })
      );
    }
    if (maximumOutputRows > 0) {
      nodes.push(
        ...getMergeFitNodes(graph, {
          ...props,
          parameters,
          diagnostics,
          segments,
          keys,
          sortedRows
        })
      );
    }
  }
  nodes.push(
    ...getMergeStatusNodes(graph, {
      id,
      parameters,
      sortedKeys,
      diagnostics,
      segments,
      output,
      maximumOutputRows,
      cellCount,
      rowCount
    })
  );
  if (output.mask.length > 0) {
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-publish-mask`,
        operation: OPERATION,
        bindings: [
          getWGSLKernelBinding('count', output.status.count),
          getWGSLKernelBinding('mask', output.mask, 'read_write'),
          getWGSLKernelBinding('positions', output.positions, 'read_write')
        ],
        invocationCount: output.mask.length,
        declarations: GET_NAN_WGSL,
        body: /* wgsl */ `
          let live = index < count[countOffset];
          mask[maskOffset + index] = u32(live);
          if (!live) {
            let offset = positionsOffset + 3u * index;
            let missing = getNaN();
            positions[offset] = missing;
            positions[offset + 1u] = missing;
            positions[offset + 2u] = missing;
          }
        `
      })
    );
  }
  return nodes;
}

function getMergeFitNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: MergeNodeProps & {
    parameters: GraphDataView<'float32'>;
    diagnostics: GraphDataView<'uint32'>;
    segments: GraphDataView<'uint32'>;
    keys: GraphDataView<'uint32'>;
    sortedRows: GraphDataView<'uint32'>;
  }
): GPUCommandNode<Parameters>[] {
  const {
    id,
    scene,
    output,
    cellCount,
    maximumOutputRows,
    maximumRowsPerVoxel,
    parameters,
    diagnostics,
    segments,
    keys,
    sortedRows
  } = props;
  const {positions, scales, rotations, opacities} = scene;
  const rowCount = positions.length;
  const weights = createTransientView(
    graph,
    `${id}-weights`,
    'uint32',
    MERGE_WEIGHT_STRIDE * rowCount
  );
  const fit = createTransientView(
    graph,
    `${id}-fit`,
    'uint32',
    MERGE_FIT_STRIDE * maximumOutputRows
  );
  const flags = GPU_SPLAT_VOXEL_MERGE_FLAGS;
  const nodes = [
    createWGSLKernelNode(graph, {
      id: `${id}-weights`,
      operation: OPERATION,
      bindings: [
        getWGSLKernelBinding('scales', scales),
        getWGSLKernelBinding('opacities', opacities),
        getWGSLKernelBinding('keys', keys),
        getWGSLKernelBinding('weights', weights, 'read_write')
      ],
      invocationCount: rowCount,
      constants: {CELL_COUNT: cellCount},
      declarations: /* wgsl */ `override CELL_COUNT: u32; ${SPLAT_MERGE_MASS_WGSL}`,
      body: /* wgsl */ `
        if (keys[keysOffset + index] >= CELL_COUNT) { return; }
        let offset = scalesOffset + 3u * index;
        let scale = vec3f(scales[offset], scales[offset + 1u], scales[offset + 2u]);
        let mass = getMergeMass(scale, opacities[opacitiesOffset + index]);
        let massOffset = weightsOffset + 4u * index;
        weights[massOffset] = mass.words.x;
        weights[massOffset + 1u] = mass.words.y;
        weights[massOffset + 2u] = mass.words.z;
        weights[massOffset + 3u] = bitcast<u32>(mass.exponent);
      `
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-fit-moments`,
      operation: OPERATION,
      bindings: [
        getWGSLKernelBinding('positions', positions),
        getWGSLKernelBinding('scales', scales),
        getWGSLKernelBinding('rotations', rotations),
        getWGSLKernelBinding('weights', weights),
        getWGSLKernelBinding('parameters', parameters),
        getWGSLKernelBinding('segments', segments),
        getWGSLKernelBinding('sortedRows', sortedRows),
        getWGSLKernelBinding('fit', fit, 'read_write')
      ],
      // contract-allow: single-invocation one lane per occupied voxel, with each stable source
      // walk bounded by maximumRowsPerVoxel, GPU_SPLAT_VOXEL_MERGE_MAXIMUM_ROWS_PER_VOXEL = 4096.
      invocationCount: maximumOutputRows,
      constants: {
        MAXIMUM_ROWS_PER_VOXEL: maximumRowsPerVoxel
      },
      declarations: /* wgsl */ `
        override MAXIMUM_ROWS_PER_VOXEL: u32;
        ${SEGMENT_AND_FIT_WGSL}
        ${SPLAT_COVARIANCE_WGSL}
        ${SPLAT_MERGE_GRID_WGSL}
        ${SPLAT_MERGE_POSITION_WGSL}
        ${SPLAT_MERGE_ROTATION_WGSL}
        ${SPLAT_MERGE_MASS_WGSL}
        ${SPLAT_MERGE_READ_MASS_WGSL}
        ${SPLAT_MERGE_FIT_WGSL}
      `,
      body: /* wgsl */ `
        if (index >= segments[segmentsOffset]) { return; }
        let segmentOffset = segmentsOffset + 1u + index * SEGMENT_STRIDE;
        let start = segments[segmentOffset];
        let count = min(segments[segmentOffset + 1u], MAXIMUM_ROWS_PER_VOXEL);
        let firstRow = sortedRows[sortedRowsOffset + start];
        var heaviestRow = firstRow;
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
        let anchor = getMergePosition(heaviestRow);
        let anchorScale = getMergeScale(heaviestRow);
        let anchorRotation = getMergeRotation(heaviestRow);
        var identical = true;
        var magnitude = getMergeMaximumComponent(anchorScale);
        var weightSum = 0.0;
        var weightError = 0.0;
        var exactWeight = vec4u(0u);
        var discardedWeightCount = 0u;
        var lostWeight = false;
        for (var member = 0u; member < count; member++) {
          let row = sortedRows[sortedRowsOffset + start + member];
          let mass = readMergeMass(row);
          let weight = select(getMergeWeight(mass, heaviest.exponent), 1.0, zeroMass);
          if (mass.words.x != 0u) {
            let shifted = shiftMergeMass(mass.words, heaviest.exponent - mass.exponent);
            exactWeight = addMergeMassWords(exactWeight, shifted.words);
            discardedWeightCount += u32(shifted.discarded);
          }
          if (weight > 0.0) {
            let position = getMergePosition(row);
            let scale = getMergeScale(row);
            let rotation = getMergeRotation(row);
            identical = identical && all(bitcast<vec3u>(position) == bitcast<vec3u>(anchor)) &&
              all(bitcast<vec3u>(scale) == bitcast<vec3u>(anchorScale)) &&
              all(bitcast<vec4u>(rotation) == bitcast<vec4u>(anchorRotation));
            magnitude = max(magnitude, max(getMergeMaximumComponent(position - anchor),
              getMergeMaximumComponent(scale)));
            addMergeWeight(&weightSum, &weightError, weight);
          } else if (mass.words.x != 0u) {
            lostWeight = true;
          }
        }
        weightSum = getMergeWeightTotal(weightSum, weightError);
        let inverseWeight = 1.0 / max(weightSum, 0.5);
        var rawScale: vec3f;
        var mergedPosition = anchor;
        var mergedRotation: vec4f;
        let numericalFailure = !isSplatFinite(magnitude);
        var unfinished = false;
        if (identical || numericalFailure) {
          let order = getMergeScaleOrder(anchorScale);
          let axes = getSplatRotationMatrix(anchorRotation);
          rawScale = vec3f(anchorScale[order.x], anchorScale[order.y], anchorScale[order.z]);
          mergedRotation = getMergeQuaternion(axes[order.x], axes[order.y]);
        } else {
          let unit = frexp(max(magnitude, 0x1p-126)).exp;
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
          mergedPosition = anchor + getMergeUnitVector(meanOffset, unit);
          var factor = mat3x3f();
          // Insert the centre-spread rows before source axes, so a new long direction cannot
          // cancel an already accumulated thin source axis.
          for (var member = 0u; member < count; member++) {
            let row = sortedRows[sortedRowsOffset + start + member];
            let weight = select(getMergeWeight(readMergeMass(row), heaviest.exponent), 1.0, zeroMass);
            if (weight > 0.0) {
              let offset = getMergeUnitVector(getMergePosition(row) - anchor, -unit) - meanOffset;
              appendMergeFactor(&factor, offset * sqrt(weight * inverseWeight));
            }
          }
          for (var member = 0u; member < count; member++) {
            let row = sortedRows[sortedRowsOffset + start + member];
            let weight = select(getMergeWeight(readMergeMass(row), heaviest.exponent), 1.0, zeroMass);
            if (weight > 0.0) {
              let scale = getMergeUnitVector(getMergeScale(row), -unit) * sqrt(weight * inverseWeight);
              let axes = getSplatRotationMatrix(getMergeRotation(row));
              appendMergeFactor(&factor, axes[0] * scale.x);
              appendMergeFactor(&factor, axes[1] * scale.y);
              appendMergeFactor(&factor, axes[2] * scale.z);
            }
          }
          var columns = transpose(factor);
          var vectors = mat3x3f(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0), vec3f(0.0, 0.0, 1.0));
          for (var sweep = 0u; sweep < 16u; sweep++) {
            let first = rotateMergeFactor(&columns, &vectors, 0u, 1u);
            let second = rotateMergeFactor(&columns, &vectors, 0u, 2u);
            let third = rotateMergeFactor(&columns, &vectors, 1u, 2u);
            unfinished = first || second || third;
            if (!unfinished) { break; }
          }
          let lengths = vec3f(getMergeNorm(columns[0]), getMergeNorm(columns[1]), getMergeNorm(columns[2]));
          let order = getMergeScaleOrder(lengths);
          rawScale = getMergeUnitVector(vec3f(lengths[order.x], lengths[order.y], lengths[order.z]), unit);
          mergedRotation = getMergeQuaternion(vectors[order.x], vectors[order.y]);
        }
        let minimumScale = getMergeMinimumScale();
        var mergedScale = max(rawScale, vec3f(minimumScale));
        var opacity = 0.0;
        var rowFlags = select(0u, ${flags.ZERO_MASS}u, zeroMass);
        if (lostWeight || unfinished) { rowFlags |= ${flags.NUMERICAL_APPROXIMATION}u; }
        if (numericalFailure || !isMergeVectorFinite(rawScale) ||
            !isMergeVectorFinite(mergedPosition)) {
          rowFlags |= ${flags.NUMERICAL_APPROXIMATION}u;
          mergedPosition = getMergePosition(firstRow);
          mergedScale = vec3f(minimumScale);
          mergedRotation = vec4f(1.0, 0.0, 0.0, 0.0);
        } else {
          if (any(rawScale < vec3f(minimumScale))) { rowFlags |= ${flags.SCALE_FLOORED}u; }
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
        }

        let offset = fitOffset + index * FIT_STRIDE;
        fit[offset] = bitcast<u32>(mergedPosition.x);
        fit[offset + 1u] = bitcast<u32>(mergedPosition.y);
        fit[offset + 2u] = bitcast<u32>(mergedPosition.z);
        fit[offset + 3u] = bitcast<u32>(mergedScale.x);
        fit[offset + 4u] = bitcast<u32>(mergedScale.y);
        fit[offset + 5u] = bitcast<u32>(mergedScale.z);
        fit[offset + 6u] = bitcast<u32>(mergedRotation.x);
        fit[offset + 7u] = bitcast<u32>(mergedRotation.y);
        fit[offset + 8u] = bitcast<u32>(mergedRotation.z);
        fit[offset + 9u] = bitcast<u32>(mergedRotation.w);
        fit[offset + 10u] = bitcast<u32>(opacity);
        fit[offset + 11u] = rowFlags;
        fit[offset + 12u] = heaviestRow;
        fit[offset + 13u] = bitcast<u32>(heaviest.exponent);
        fit[offset + 14u] = bitcast<u32>(inverseWeight);
      `
    })
  ];

  if (scene.colors || scene.semanticIds) {
    const colors = scene.colors;
    const packedColor = colors?.format === 'unorm8x4';
    const semanticIds = scene.semanticIds;
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-attributes`,
        operation: OPERATION,
        bindings: [
          getWGSLKernelBinding('segments', segments),
          getWGSLKernelBinding('fit', fit, colors ? 'read_write' : 'read'),
          ...(colors && output.colors
            ? [
                getWGSLKernelBinding('weights', weights),
                getWGSLKernelBinding('sortedRows', sortedRows),
                {name: 'colors', view: colors, type: 'u32', access: 'read'} as const,
                {
                  name: 'outputColors',
                  view: output.colors,
                  type: packedColor ? 'u32' : 'f32',
                  access: 'read_write'
                } as const
              ]
            : []),
          ...(semanticIds && output.semanticIds
            ? [
                getWGSLKernelBinding('semanticIds', semanticIds),
                getWGSLKernelBinding('outputSemanticIds', output.semanticIds, 'read_write')
              ]
            : [])
        ],
        // contract-allow: single-invocation one lane per output row; colour walk bounded by
        // maximumRowsPerVoxel, GPU_SPLAT_VOXEL_MERGE_MAXIMUM_ROWS_PER_VOXEL = 4096.
        invocationCount: maximumOutputRows,
        constants: colors ? {MAXIMUM_ROWS_PER_VOXEL: maximumRowsPerVoxel} : {},
        declarations: /* wgsl */ `
        ${SEGMENT_AND_FIT_WGSL}
        ${
          colors
            ? `override MAXIMUM_ROWS_PER_VOXEL: u32;
          ${SPLAT_COVARIANCE_WGSL}
          ${SPLAT_MERGE_MASS_WGSL}
          ${SPLAT_MERGE_READ_MASS_WGSL}
          ${getSplatSimplifyColorWGSL(packedColor)}
        `
            : ''
        }
      `,
        body: /* wgsl */ `
        if (index >= segments[segmentsOffset]) { return; }
        let offset = fitOffset + index * FIT_STRIDE;
        ${
          semanticIds
            ? `
          let heaviestRow = fit[offset + 12u];
          outputSemanticIds[outputSemanticIdsOffset + index] = semanticIds[semanticIdsOffset + heaviestRow];
        `
            : ''
        }
        ${
          colors
            ? `
          let segmentOffset = segmentsOffset + 1u + index * SEGMENT_STRIDE;
          let start = segments[segmentOffset];
          let count = min(segments[segmentOffset + 1u], MAXIMUM_ROWS_PER_VOXEL);
          let maximumExponent = bitcast<i32>(fit[offset + 13u]);
          let inverseWeight = bitcast<f32>(fit[offset + 14u]);
          let zeroMass = (fit[offset + 11u] & ${flags.ZERO_MASS}u) != 0u;
          var approximate = false;
          var color = vec4f(0.0);
          for (var member = 0u; member < count; member++) {
            let row = sortedRows[sortedRowsOffset + start + member];
            let weight = select(getMergeWeight(readMergeMass(row), maximumExponent), 1.0, zeroMass);
            if (weight > 0.0) {
              let value = getSimplifyColor(row);
              let valid = isSimplifyColorFinite(value);
              approximate = approximate || !all(valid);
              color += select(vec4f(0.0), value, valid) * (weight * inverseWeight);
            }
          }
          let valid = isSimplifyColorFinite(color);
          color = select(vec4f(0.0), color, valid);
          if (approximate || !all(valid)) { fit[offset + 11u] |= ${flags.COLOR_APPROXIMATION}u; }
          ${
            packedColor
              ? 'outputColors[outputColorsOffset + index] = pack4x8unorm(color);'
              : `let outputOffset = outputColorsOffset + 4u * index;
          outputColors[outputOffset] = color.x;
          outputColors[outputOffset + 1u] = color.y;
          outputColors[outputOffset + 2u] = color.z;
          outputColors[outputOffset + 3u] = color.w;`
          }
        `
            : ''
        }
      `
      })
    );
  }

  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-publish-scene`,
      operation: OPERATION,
      bindings: [
        getWGSLKernelBinding('segments', segments),
        getWGSLKernelBinding('fit', fit),
        getWGSLKernelBinding('positions', output.positions, 'read_write'),
        getWGSLKernelBinding('scales', output.scales, 'read_write'),
        getWGSLKernelBinding('rotations', output.rotations, 'read_write'),
        getWGSLKernelBinding('opacities', output.opacities, 'read_write'),
        getWGSLKernelBinding('sourceCounts', output.sourceCounts, 'read_write')
      ],
      invocationCount: maximumOutputRows,
      declarations: SEGMENT_AND_FIT_WGSL,
      body: /* wgsl */ `
      if (index >= segments[segmentsOffset]) { return; }
      let offset = fitOffset + index * FIT_STRIDE;
      ${[0, 1, 2].map(axis => `positions[positionsOffset + 3u * index + ${axis}u] = bitcast<f32>(fit[offset + ${axis}u]);`).join('\n')}
      ${[0, 1, 2].map(axis => `scales[scalesOffset + 3u * index + ${axis}u] = bitcast<f32>(fit[offset + ${axis + 3}u]);`).join('\n')}
      ${[0, 1, 2, 3].map(component => `rotations[rotationsOffset + 4u * index + ${component}u] = bitcast<f32>(fit[offset + ${component + 6}u]);`).join('\n')}
      opacities[opacitiesOffset + index] = bitcast<f32>(fit[offset + 10u]);
      let segmentOffset = segmentsOffset + 1u + index * SEGMENT_STRIDE;
      sourceCounts[sourceCountsOffset + index] = segments[segmentOffset + 1u];
    `
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-publish-row-status`,
      operation: OPERATION,
      bindings: [
        getWGSLKernelBinding('segments', segments),
        getWGSLKernelBinding('fit', fit),
        getWGSLKernelBinding('rowStatus', output.rowStatus, 'read_write'),
        getWGSLKernelBinding('diagnostics', diagnostics, 'atomic')
      ],
      invocationCount: maximumOutputRows,
      declarations: SEGMENT_AND_FIT_WGSL,
      body: /* wgsl */ `
      if (index >= segments[segmentsOffset]) { return; }
      let rowFlags = fit[fitOffset + index * FIT_STRIDE + 11u];
      rowStatus[rowStatusOffset + index] = rowFlags;
      if (rowFlags != 0u) { atomicOr(&diagnostics[diagnosticsOffset + 1u], 1u); }
    `
    })
  );
  return nodes;
}

function getMergeStatusNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: {
    id: string;
    parameters: GraphDataView<'float32'>;
    sortedKeys?: GraphDataView<'uint32'>;
    diagnostics: GraphDataView<'uint32'>;
    segments: GraphDataView<'uint32'>;
    output: GPUSplatVoxelMergeOutput;
    maximumOutputRows: number;
    cellCount: number;
    rowCount: number;
  }
): GPUCommandNode<Parameters>[] {
  const {
    id,
    parameters,
    sortedKeys,
    diagnostics,
    segments,
    output,
    maximumOutputRows,
    cellCount,
    rowCount
  } = props;
  const {
    count,
    requiredCount,
    overflow,
    invalidCount,
    candidateOverflow,
    approximation,
    complete,
    maskedCount
  } = output.status;
  return [
    createWGSLKernelNode(graph, {
      id: `${id}-publish-cardinality`,
      operation: OPERATION,
      bindings: [
        getWGSLKernelBinding('segments', segments),
        ...(sortedKeys ? [getWGSLKernelBinding('sortedKeys', sortedKeys)] : []),
        getWGSLKernelBinding('count', count, 'read_write'),
        getWGSLKernelBinding('requiredCount', requiredCount, 'read_write'),
        getWGSLKernelBinding('overflow', overflow, 'read_write'),
        getWGSLKernelBinding('invalidCount', invalidCount, 'read_write'),
        ...(maskedCount ? [getWGSLKernelBinding('maskedCount', maskedCount, 'read_write')] : [])
      ],
      invocationCount: 1,
      constants: {
        MAXIMUM_OUTPUT_ROWS: maximumOutputRows,
        ...(sortedKeys ? {ROW_COUNT: rowCount, CELL_COUNT: cellCount} : {})
      },
      declarations: /* wgsl */ `
        override MAXIMUM_OUTPUT_ROWS: u32;
        ${
          sortedKeys
            ? `override ROW_COUNT: u32; override CELL_COUNT: u32;
          ${getBinarySearchWGSL('sortedKeys')}`
            : ''
        }
      `,
      body: /* wgsl */ `
        let required = segments[segmentsOffset];
        count[countOffset] = min(required, MAXIMUM_OUTPUT_ROWS);
        requiredCount[requiredCountOffset] = required;
        overflow[overflowOffset] = u32(required > MAXIMUM_OUTPUT_ROWS);
        ${
          sortedKeys
            ? `
          let firstInvalid = lowerBoundSortedKeys(0u, ROW_COUNT, CELL_COUNT + 1u);
          let afterInvalid = lowerBoundSortedKeys(firstInvalid, ROW_COUNT, CELL_COUNT + 2u);
          invalidCount[invalidCountOffset] = afterInvalid - firstInvalid;
          ${maskedCount ? 'maskedCount[maskedCountOffset] = firstInvalid - lowerBoundSortedKeys(0u, firstInvalid, CELL_COUNT);' : ''}
        `
            : `invalidCount[invalidCountOffset] = 0u;
          ${maskedCount ? 'maskedCount[maskedCountOffset] = 0u;' : ''}`
        }
      `
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-publish-completeness`,
      operation: OPERATION,
      bindings: [
        getWGSLKernelBinding('diagnostics', diagnostics),
        getWGSLKernelBinding('parameters', parameters),
        ...(sortedKeys ? [getWGSLKernelBinding('sortedKeys', sortedKeys)] : []),
        getWGSLKernelBinding('candidateOverflow', candidateOverflow, 'read_write'),
        getWGSLKernelBinding('approximation', approximation, 'read_write'),
        ...(complete
          ? [
              getWGSLKernelBinding('segments', segments),
              getWGSLKernelBinding('complete', complete, 'read_write')
            ]
          : [])
      ],
      invocationCount: 1,
      constants: {
        ...(complete ? {MAXIMUM_OUTPUT_ROWS: maximumOutputRows} : {}),
        ...(sortedKeys ? {ROW_COUNT: rowCount, CELL_COUNT: cellCount} : {})
      },
      declarations: /* wgsl */ `
        ${complete ? 'override MAXIMUM_OUTPUT_ROWS: u32;' : ''}
        ${sortedKeys ? 'override ROW_COUNT: u32; override CELL_COUNT: u32;' : ''}
        ${SPLAT_COVARIANCE_WGSL}
        ${SPLAT_MERGE_GRID_WGSL}
      `,
      body: /* wgsl */ `
        let candidateLoss = diagnostics[diagnosticsOffset];
        let localizationLoss = ${sortedKeys ? 'sortedKeys[sortedKeysOffset + ROW_COUNT - 1u] == CELL_COUNT + 3u' : 'false'};
        let approximate = candidateLoss != 0u || diagnostics[diagnosticsOffset + 1u] != 0u ||
          localizationLoss || !isMergeParametersValid();
        candidateOverflow[candidateOverflowOffset] = candidateLoss;
        approximation[approximationOffset] = u32(approximate);
        ${complete ? 'complete[completeOffset] = u32(!approximate && segments[segmentsOffset] <= MAXIMUM_OUTPUT_ROWS);' : ''}
      `
    })
  ];
}
