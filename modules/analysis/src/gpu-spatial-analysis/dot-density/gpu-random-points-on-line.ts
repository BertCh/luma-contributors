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
import {GPUScan} from '@luma.gl/graph/gpu-primitives';
import {
  createFillNode,
  createPublishNode,
  createWGSLKernelNode
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {GPUCompactOutput} from '../../analysis-core/kernels/gpu-contributor-types';
import {
  validateCompactOutput,
  validateRequirement,
  validateGraphOutputsDisjointFromInputs,
  validateGPUStorageBindingByteLength,
  validateSinglePackedView
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  GPU_PLANAR_SPATIAL_CONTEXT_SUPPORT,
  resolveGPUSpatialContext,
  type GPULineGeometryFields,
  type GPUSpatialContext
} from '../../analysis-core/contracts/index';
import {getDotSlotCountLimit} from './dot-density-constants';
import {GPU_DOT_DENSITY_PARAMETER_LENGTH} from './dot-density-parameters';
import {PHILOX_PURPOSES, PHILOX_WGSL} from '../../analysis-core/kernels/philox-random';
import {IS_FINITE_BITS_WGSL, IS_FINITE_FLOAT_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {getReadPointWGSL} from '../shared/spatial-wgsl-point-helpers';

import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {validateDotSamplingLogicalOutputs} from './dot-density-sampling';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {SCALED_PLANAR_DISTANCE_WGSL} from '../../analysis-core/kernels/scaled-planar-distance-wgsl';
import {getWeightsPortKeys} from '../spatial-weights/weights-construction-snapshot';

const OPERATION = 'GPURandomPointsOnLine';
const NONE = '0xffffffffu';
const STATUS_FIELDS = ['count', 'overflow', 'candidateOverflow', 'requiredCount'] as const;

// Uniform line sampling weights segments by length.
const SPATIAL_CONTEXT_SUPPORT = Object.freeze({
  ...GPU_PLANAR_SPATIAL_CONTEXT_SUPPORT,
  measure: 'distance'
});

/** Philox key word 1 of the line-position draw (`PHILOX_PURPOSES` registry). */
export const RANDOM_POINTS_ON_LINE_PURPOSE = PHILOX_PURPOSES.randomPointsOnLine.id;

/** Caller-owned outputs of {@link GPURandomPointsOnLine}. */
export type GPURandomPointsOnLineOutput = {
  /** Point positions, capacity rows. Rows past `points.count` are NaN. */
  positions: GraphDataView<'float32x2'>;
  /**
   * Compact point list: `ids` holds the line row of each point (capacity rows, `0xffffffff` past
   * the count), `count = min(total, capacity)` is safe as an instance count, and `overflow` is 1
   * when the final total exceeds capacity. Optional candidateOverflow reports a per-line count
   * clamp; requiredCount counts retained requests and is then a lower bound.
   */
  points: GPUCompactOutput;
  /**
   * Optional position of each point along its line as a fraction `[0, 1)` of the line's length,
   * capacity rows. Rows past `points.count` are NaN.
   */
  fractions?: GraphDataView<'float32'>;
};

/** Properties for {@link GPURandomPointsOnLine}. */
export type GPURandomPointsOnLineProps = GPULineGeometryFields & {
  /** Prefix for generated node and transient IDs. Defaults to `'random-points-on-line'`. */
  id?: string;
  /**
   * Coordinate and metric contract of the line positions. Planar/native only (omitted means
   * planar/native): arc length is measured in coordinate space. Other contexts throw at construction.
   */
  spatialContext?: GPUSpatialContext;
  /** Number of points to place on each line, one row per line. */
  counts: GraphDataView<'uint32'>;
  /** Per-frame uint32 parameters written with `getGPUDotDensityParameterValues` (only `seed` is read). */
  parameters: GraphDataView<'uint32'>;
  /** Caller-owned outputs. The capacity is `output.positions.length`. */
  output: GPURandomPointsOnLineOutput;
};

/**
 * Places `counts[line]` uniformly random points along each linestring, like GeoPandas
 * `GeoSeries.sample_points(size)` on lines (uniform in arc length) and the line counterpart of
 * {@link GPURandomPointsInPolygon}.
 *
 * Point `j` of line `l` sits at arc length `u * length(l)` with
 * `u = philox((l, j, 0, 0), (seed, 3))`, so it depends on neither the other lines nor the count:
 * raising a count only appends points and existing points never move (a stable prefix). Lines
 * with fewer than two vertices, zero or non-finite length draw no points. Segment lengths are
 * summed in vertex order by one thread per line, so results are bitwise reproducible. Output order
 * is by line, then rank, with offsets from an exclusive prefix scan, and capacity, count and
 * overflow semantics are those of {@link GPURandomPointsInPolygon}.
 *
 * Precision: lengths and interpolation use float32 significands in planar input coordinates.
 * A line with subnormal segment lengths keeps separate exponents for arc lengths through sampling.
 * Use extent-relative coordinates for long lines far from the origin.
 */
export class GPURandomPointsOnLine implements GPUCommandNodeProducer {
  /** Prefix for graph node and transient IDs. */
  readonly id: string;
  /** Validated properties. */
  readonly props: GPURandomPointsOnLineProps;
  /** Resolved coordinate and metric contract (planar/native). */
  readonly spatialContext: GPUSpatialContext;
  /** Number of input lines. */
  readonly lineCount: number;

  constructor(props: GPURandomPointsOnLineProps) {
    const captured = captureConstructionFields(props, [
      'id',
      'positions',
      'lineOffsets',
      'counts',
      'parameters',
      'spatialContext',
      'output'
    ]);
    const id = captured.id ?? 'random-points-on-line';
    const outputFields = captureConstructionFields(captured.output, [
      'positions',
      'points',
      'fractions'
    ]);
    const hasPointsMap = outputFields.points !== null && typeof outputFields.points === 'object';
    const points = hasPointsMap
      ? captureConstructionFields(outputFields.points, ['ids', 'status'])
      : outputFields.points;
    const status = points?.status;
    const hasStatusMap = status && typeof status === 'object';
    if (hasStatusMap) {
      for (const field of getWeightsPortKeys(status)) {
        if (STATUS_FIELDS.some(supported => supported === field)) continue;
        validateRequirement(
          id,
          (status as Record<PropertyKey, unknown>)[field] === undefined,
          `output.points.status.${String(field)} is unsupported; use count, overflow, candidateOverflow or requiredCount`
        );
      }
    }
    props = {
      ...captured,
      output: Object.freeze({
        ...outputFields,
        points: hasPointsMap
          ? Object.freeze({
              ...points,
              status: hasStatusMap ? captureConstructionFields(status, STATUS_FIELDS) : status
            })
          : points
      })
    };
    this.id = id;
    this.spatialContext = resolveGPUSpatialContext(
      id,
      props.spatialContext,
      SPATIAL_CONTEXT_SUPPORT
    );
    this.props = Object.freeze({
      ...props,
      spatialContext: props.spatialContext && this.spatialContext
    });
    const {output} = props;
    validateSinglePackedView(props.positions, ['float32x2'], `${id} positions`);
    validateSinglePackedView(props.lineOffsets, ['uint32'], `${id} lineOffsets`);
    validateSinglePackedView(props.counts, ['uint32'], `${id} counts`);
    validateSinglePackedView(props.parameters, ['uint32'], `${id} parameters`);
    if (props.lineOffsets.length < 2) {
      throw new Error(`${id} lineOffsets needs at least one line`);
    }
    this.lineCount = props.lineOffsets.length - 1;
    if (props.counts.length !== this.lineCount) {
      throw new Error(`${id} counts must have one row per line`);
    }
    if (props.parameters.length < GPU_DOT_DENSITY_PARAMETER_LENGTH) {
      throw new Error(
        `${id} parameters must contain ${GPU_DOT_DENSITY_PARAMETER_LENGTH} uint32 rows`
      );
    }
    validateSinglePackedView(output.positions, ['float32x2'], `${id} output.positions`);
    validateCompactOutput(id, output.points, 'output.points');
    const capacity = output.positions.length;
    validateRequirement(
      id,
      getDotSlotCountLimit(this.lineCount, capacity) > capacity ||
        Boolean(output.points.status.candidateOverflow),
      'output.points.status.candidateOverflow is required when the per-line limit can hide loss below final capacity'
    );
    if (capacity < 1 || output.points.ids.length !== capacity) {
      throw new Error(
        `${id} output.positions and output.points.ids must share a positive capacity`
      );
    }
    if (output.fractions) {
      validateSinglePackedView(output.fractions, ['float32'], `${id} output.fractions`);
      if (output.fractions.length !== capacity) {
        throw new Error(`${id} output.fractions must have capacity rows`);
      }
    }
    validateDotSamplingLogicalOutputs(
      id,
      Object.fromEntries(getOutputs(props).map((view, index) => [`output ${index}`, view]))
    );
    validateDisjointWritableViews(id, {positions: output.positions, fractions: output.fractions});
    validateDisjointWritableViews(id, {
      count: output.points.status.count,
      overflow: output.points.status.overflow,
      candidateOverflow: output.points.status.candidateOverflow,
      requiredCount: output.points.status.requiredCount
    });
    validateGraphOutputsDisjointFromInputs(id, getOutputs(props), getInputs(props));
  }

  /** Returns the `lengths`, `counts`, scan, `total`, `locate`, `sample` and publish nodes. */
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props, lineCount} = this;
    const {output} = props;
    validateGraphChunkBindingRanges(
      graph,
      id,
      Object.fromEntries([
        ...getInputs(props).map((view, index) => [`input ${index}`, view] as const),
        ...getOutputs(props).map((view, index) => [`output ${index}`, view] as const)
      ])
    );
    for (const [name, byteLength] of [
      ['line prefix scratch', Math.max(props.positions.length, 1) * 8],
      ['point slot scratch', output.positions.length * 8]
    ] as const)
      validateGPUStorageBindingByteLength(
        graph.device,
        id,
        name,
        byteLength,
        'reduce line rows or output capacity'
      );
    const capacity = output.positions.length;
    const limit = getDotSlotCountLimit(lineCount, capacity);
    // Each record carries a length and an exponent, with a sentinel for ordinary f32 lengths.
    const arcLengths = createTransientView(
      graph,
      `${id}-arc-lengths`,
      'float32x2',
      Math.max(props.positions.length, 1)
    );
    const lineCounts = createTransientView(graph, `${id}-line-counts`, 'uint32', lineCount);
    const lineOffsets = createTransientView(graph, `${id}-line-offsets`, 'uint32', lineCount);
    const clampFlag = createTransientView(graph, `${id}-clamped`, 'uint32', 1);
    const total = createTransientView(graph, `${id}-total`, 'uint32', 1);
    const pointSlots = createTransientView(graph, `${id}-point-slots`, 'uint32', capacity * 2);
    const lineDistance = /* wgsl */ `
${getReadPointWGSL('readVertex', 'positions')}
${IS_FINITE_BITS_WGSL}
${SCALED_PLANAR_DISTANCE_WGSL}

// This exponent is outside the range of a nonzero distance between float32 vertices.
const RAW_LINE_EXPONENT: i32 = -256;
// A frexp significand of 0.5 at exponent -125 is the smallest normal float32.
const MINIMUM_NORMAL_LINE_EXPONENT: i32 = -125;

fn rawLineDistance(value: f32) -> PlanarDistanceValue {
  return PlanarDistanceValue(value, RAW_LINE_EXPONENT);
}

fn normalizeLineDistance(value: PlanarDistanceValue) -> PlanarDistanceValue {
  if (value.exponent == RAW_LINE_EXPONENT) {
    return getPlanarDistanceValue(value.significand, 0);
  }
  return value;
}

fn segmentDistance(vertex: u32) -> PlanarDistanceValue {
  let start = readVertex(vertex);
  let end = readVertex(vertex + 1u);
  let delta = end - start;
  let exponent = (bitcast<u32>(max(abs(delta.x), abs(delta.y))) >> 23u) & 0xffu;
  // Fast path with headroom for the sum of two squares (largest component in [2^-62, 2^63)).
  if (exponent >= 65u && exponent < 190u && isFiniteBits(delta.x) && isFiniteBits(delta.y)) {
    return rawLineDistance(sqrt(delta.x * delta.x + delta.y * delta.y));
  }
  if (!isFiniteBits(start.x) || !isFiniteBits(start.y) || !isFiniteBits(end.x) || !isFiniteBits(end.y)) {
    return rawLineDistance(sqrt(delta.x * delta.x + delta.y * delta.y));
  }
  if (bitcast<u32>(start.x) == bitcast<u32>(end.x) &&
      bitcast<u32>(start.y) == bitcast<u32>(end.y)) {
    return rawLineDistance(0.0);
  }
  // Read the endpoints again in scaled form. The direct difference may have flushed to zero.
  let distance = getPlanarDistanceVectorLength(getPlanarDistanceVector(end, start));
  if (distance.exponent < MINIMUM_NORMAL_LINE_EXPONENT) {
    return distance;
  }
  return rawLineDistance(convertPlanarDistanceValue(distance));
}`;

    const nodes: GPUCommandNode<Parameters>[] = [
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-lengths`,
        operation: OPERATION,
        variant: 'lengths',
        bindings: [
          {name: 'positions', view: props.positions, type: 'f32', access: 'read'},
          {name: 'inputLineOffsets', view: props.lineOffsets, type: 'u32', access: 'read'},
          {name: 'arcLengths', view: arcLengths, type: 'f32', access: 'read_write'}
        ],
        invocationCount: lineCount,
        declarations: `${lineDistance}
fn writeArcLength(vertex: u32, distance: PlanarDistanceValue) {
  let base = arcLengthsOffset + 2u * vertex;
  arcLengths[base] = distance.significand;
  arcLengths[base + 1u] = f32(distance.exponent);
}`,
        // The running sum is kept per vertex so that sampling can binary-search the arc length
        // instead of re-walking the line for every point.
        body: `let first = inputLineOffsets[inputLineOffsetsOffset + index];
  let last = inputLineOffsets[inputLineOffsetsOffset + index + 1u];
  if (last <= first) { return; }
  var total = rawLineDistance(0.0);
  for (var vertex = first; vertex + 1u < last; vertex = vertex + 1u) {
    writeArcLength(vertex, total);
    let distance = segmentDistance(vertex);
    if (!isFiniteBits(distance.significand)) {
      total = distance;
      break;
    }
    if (total.exponent == RAW_LINE_EXPONENT && distance.exponent == RAW_LINE_EXPONENT) {
      total.significand += distance.significand;
      if (!isFiniteBits(total.significand)) { break; }
    } else {
      total = addPlanarDistanceValues(normalizeLineDistance(total), normalizeLineDistance(distance));
    }
  }
  writeArcLength(last - 1u, total);`
      }),
      createFillNode<Parameters>(graph, {
        id: `${id}-clear-clamped`,
        operation: OPERATION,
        view: clampFlag,
        type: 'u32',
        value: '0u'
      }),
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-counts`,
        operation: OPERATION,
        variant: 'counts',
        bindings: [
          {name: 'sourceCounts', view: props.counts, type: 'u32', access: 'read'},
          {name: 'inputLineOffsets', view: props.lineOffsets, type: 'u32', access: 'read'},
          {name: 'arcLengths', view: arcLengths, type: 'f32', access: 'read'},
          {name: 'lineCounts', view: lineCounts, type: 'u32', access: 'read_write'},
          {name: 'clampFlag', view: clampFlag, type: 'atomic<u32>', access: 'read_write'}
        ],
        invocationCount: lineCount,
        declarations: `const LINE_LIMIT: u32 = ${limit}u;
${IS_FINITE_FLOAT_WGSL}`,
        body: `let first = inputLineOffsets[inputLineOffsetsOffset + index];
  let last = inputLineOffsets[inputLineOffsetsOffset + index + 1u];
  var count = 0u;
  if (last > first) {
    let base = arcLengthsOffset + 2u * (last - 1u);
    let lineLength = arcLengths[base];
    let finiteLength = isFiniteFloat(lineLength) && arcLengths[base + 1u] <= 128.0;
    count = select(0u, sourceCounts[sourceCountsOffset + index], finiteLength && lineLength > 0.0);
  }
  if (count > LINE_LIMIT) {
    count = LINE_LIMIT;
    atomicStore(&clampFlag[clampFlagOffset], 1u);
  }
  lineCounts[lineCountsOffset + index] = count;`
      }),
      ...new GPUScan({
        id: `${id}-line-scan`,
        input: lineCounts,
        output: lineOffsets,
        mode: 'exclusive'
      }).getCommandNodes(graph),
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-total`,
        operation: OPERATION,
        variant: 'total',
        bindings: [
          {name: 'lineCounts', view: lineCounts, type: 'u32', access: 'read'},
          {name: 'lineOffsets', view: lineOffsets, type: 'u32', access: 'read'},
          {name: 'totalOut', view: total, type: 'u32', access: 'read_write'}
        ],
        invocationCount: 1,
        body: `let last = ${lineCount - 1}u;
  totalOut[totalOutOffset] = lineOffsets[lineOffsetsOffset + last] + lineCounts[lineCountsOffset + last];`
      }),
      // Line and rank of every published point (binary search on the inclusive prefix).
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-locate`,
        operation: OPERATION,
        variant: 'locate',
        bindings: [
          {name: 'lineCounts', view: lineCounts, type: 'u32', access: 'read'},
          {name: 'lineOffsets', view: lineOffsets, type: 'u32', access: 'read'},
          {name: 'total', view: total, type: 'u32', access: 'read'},
          {name: 'pointSlots', view: pointSlots, type: 'u32', access: 'read_write'},
          {name: 'lineIds', view: output.points.ids, type: 'u32', access: 'read_write'}
        ],
        invocationCount: capacity,
        declarations: `const LINE_COUNT: u32 = ${lineCount}u;`,
        body: `let count = min(total[totalOffset], ${capacity}u);
  if (index >= count) {
    pointSlots[pointSlotsOffset + 2u * index] = ${NONE};
    pointSlots[pointSlotsOffset + 2u * index + 1u] = 0u;
    lineIds[lineIdsOffset + index] = ${NONE};
    return;
  }
  var low = 0u;
  var high = LINE_COUNT - 1u;
  while (low < high) {
    let middle = (low + high) / 2u;
    if (lineOffsets[lineOffsetsOffset + middle] + lineCounts[lineCountsOffset + middle] > index) {
      high = middle;
    } else {
      low = middle + 1u;
    }
  }
  pointSlots[pointSlotsOffset + 2u * index] = low;
  pointSlots[pointSlotsOffset + 2u * index + 1u] = index - lineOffsets[lineOffsetsOffset + low];
  lineIds[lineIdsOffset + index] = low;`
      }),
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-sample`,
        operation: OPERATION,
        variant: output.fractions ? 'sample-fractions' : 'sample',
        bindings: [
          {name: 'positions', view: props.positions, type: 'f32', access: 'read'},
          {name: 'inputLineOffsets', view: props.lineOffsets, type: 'u32', access: 'read'},
          {name: 'arcLengths', view: arcLengths, type: 'f32', access: 'read'},
          {name: 'pointSlots', view: pointSlots, type: 'u32', access: 'read'},
          {name: 'parameters', view: props.parameters, type: 'u32', access: 'read'},
          {name: 'pointsOut', view: output.positions, type: 'f32', access: 'read_write'},
          ...(output.fractions
            ? [{name: 'fractionsOut', view: output.fractions, type: 'f32', access: 'read_write'}]
            : [])
        ] as never,
        invocationCount: capacity,
        declarations: `${PHILOX_WGSL}${lineDistance}

fn readArcLength(vertex: u32) -> PlanarDistanceValue {
  let base = arcLengthsOffset + 2u * vertex;
  return PlanarDistanceValue(arcLengths[base], i32(arcLengths[base + 1u]));
}

fn getRemainingArcLength(arcTarget: PlanarDistanceValue, prefix: PlanarDistanceValue) -> PlanarDistanceValue {
  return addPlanarDistanceValues(arcTarget, negatePlanarDistanceValue(normalizeLineDistance(prefix)));
}

fn arcLengthExceeds(prefix: PlanarDistanceValue, arcTarget: PlanarDistanceValue) -> bool {
  if (arcTarget.exponent == RAW_LINE_EXPONENT) { return prefix.significand > arcTarget.significand; }
  return getRemainingArcLength(arcTarget, prefix).significand < 0.0;
}

fn interpolateLineCoordinate(start: f32, end: f32, fraction: PlanarDistanceValue) -> f32 {
  let offset = multiplyPlanarDistanceValues(getPlanarDistanceDifference(end, start), fraction);
  return convertPlanarDistanceValue(addPlanarDistanceValues(getPlanarDistanceValue(start, 0), offset));
}`,
        body: `var nanBits = 0x7fc00000u;
  var point = vec2<f32>(bitcast<f32>(nanBits));
  var fraction = bitcast<f32>(nanBits);
  let line = pointSlots[pointSlotsOffset + 2u * index];
  if (line != ${NONE}) {
    let rank = pointSlots[pointSlotsOffset + 2u * index + 1u];
    let random = philox4x32(vec4<u32>(line, rank, 0u, 0u), vec2<u32>(parameters[parametersOffset], ${RANDOM_POINTS_ON_LINE_PURPOSE}u));
    fraction = philoxUnitFloat(random.x);
    let first = inputLineOffsets[inputLineOffsetsOffset + line];
    let last = inputLineOffsets[inputLineOffsetsOffset + line + 1u];
    let lineLength = readArcLength(last - 1u);
    var arcTarget = rawLineDistance(0.0);
    if (lineLength.exponent == RAW_LINE_EXPONENT) {
      arcTarget = rawLineDistance(fraction * lineLength.significand);
    } else {
      arcTarget = multiplyPlanarDistanceValues(getPlanarDistanceValue(fraction, 0), lineLength);
    }
    // First segment whose cumulative end exceeds the target (arc lengths are non-decreasing); zero
    // length segments never qualify. No such segment means rounding put the target at or past the
    // summed length, so the point clamps to the final vertex.
    var low = first;
    var high = last - 1u;
    while (low < high) {
      let middle = (low + high) / 2u;
      if (arcLengthExceeds(readArcLength(middle + 1u), arcTarget)) {
        high = middle;
      } else {
        low = middle + 1u;
      }
    }
    if (low + 1u < last && arcLengthExceeds(readArcLength(low + 1u), arcTarget)) {
      let travelled = readArcLength(low);
      let distance = segmentDistance(low);
      if (arcTarget.exponent == RAW_LINE_EXPONENT) {
        let segmentFraction = (arcTarget.significand - travelled.significand) / distance.significand;
        point = mix(readVertex(low), readVertex(low + 1u), segmentFraction);
      } else {
        let remaining = getRemainingArcLength(arcTarget, travelled);
        let segment = normalizeLineDistance(distance);
        let segmentFraction = getPlanarDistanceValue(remaining.significand / segment.significand,
          remaining.exponent - segment.exponent);
        let start = readVertex(low);
        let end = readVertex(low + 1u);
        point = vec2f(interpolateLineCoordinate(start.x, end.x, segmentFraction),
          interpolateLineCoordinate(start.y, end.y, segmentFraction));
      }
    } else {
      point = readVertex(last - 1u);
    }
  }
  pointsOut[pointsOutOffset + 2u * index] = point.x;
  pointsOut[pointsOutOffset + 2u * index + 1u] = point.y;
  ${output.fractions ? 'fractionsOut[fractionsOutOffset + index] = fraction;' : ''}`
      }),
      createPublishNode<Parameters>(graph, {
        id: `${id}-publish`,
        operation: OPERATION,
        requiredCount: total,
        output: output.points,
        candidateOverflowSources: output.points.status.candidateOverflow ? [clampFlag] : []
      })
    ];
    return nodes;
  }
}

/** Returns every read-only view of a random-points-on-line contributor. */
function getInputs(props: GPURandomPointsOnLineProps): GraphDataView[] {
  return [props.positions, props.lineOffsets, props.counts, props.parameters];
}

/** Returns every writable view of a random-points-on-line contributor. */
function getOutputs(props: GPURandomPointsOnLineProps): (GraphDataView | undefined)[] {
  const {output} = props;
  return [
    output.positions,
    output.points.ids,
    output.points.status.count,
    output.points.status.overflow,
    output.points.status.candidateOverflow,
    output.points.status.requiredCount,
    output.fractions
  ];
}
