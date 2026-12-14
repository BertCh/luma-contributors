// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUSort} from '@luma.gl/graph/gpu-primitives';
import {validateAnalysisIndexView} from '../../analysis-core/kernels/gpu-contributor-utils';
import {ROUNDED_DIFFERENCE_WGSL} from '../../analysis-core/kernels/rounded-difference-wgsl';
import type {GPUCommandGraphNodeProducer as GPUCommandNodeProducer} from '@luma.gl/graph/api';
import {createWGSLKernelNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  validateCapacity,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateGPUStorageBindingByteLength,
  validateSinglePackedView
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {validateSpatialOutputViews} from '../spatial-clustering/spatial-output-validation';

const OPERATION = 'GPUClassificationFit';
/** Lanes of the per-class statistics workgroup. */
const STATISTICS_WORKGROUP_SIZE = 256;
const MAXIMUM_CLASS_COUNT = 256;
/** Published auto sort uses local bitonic through 256 rows, then 16-bucket radix histograms. */
const CLASSIFICATION_FIT_SORT_WORKGROUP_SIZE = 256;
const CLASSIFICATION_FIT_SORT_BUCKET_COUNT = 16;

/** Rows of the optional `summary` output of {@link GPUClassificationFit}. */
export const GPU_CLASSIFICATION_FIT_SUMMARY_LENGTH = 5;
/** Row of `summary` holding GADF, `1 - ADCM / ADAM`. */
export const GPU_CLASSIFICATION_FIT_GADF = 0;
/** Row of `summary` holding ADCM, the summed absolute deviation around class medians. */
export const GPU_CLASSIFICATION_FIT_ADCM = 1;
/** Row of `summary` holding ADAM, the summed absolute deviation around the overall median. */
export const GPU_CLASSIFICATION_FIT_ADAM = 2;
/** Row of `summary` holding GVF, `1 - SDCM / total sum of squares` (not in mapclassify). */
export const GPU_CLASSIFICATION_FIT_GVF = 3;
/**
 * Row of `summary` holding mapclassify's `Classifier.tss`: despite the name, the summed squared
 * deviation of each value from its own class mean (SDCM).
 */
export const GPU_CLASSIFICATION_FIT_TSS = 4;

/**
 * Caller-owned outputs of {@link GPUClassificationFit}. Every per-class view has `classCount + 1`
 * rows: rows `0..k-1` describe each class, and the last row (`k`) describes all counted rows
 * together (the "overall" statistics: ADAM, TSS).
 */
export type GPUClassificationFitOutput = {
  /** Counted rows per class (last row: all counted rows). */
  counts: GraphDataView<'uint32'>;
  /** Exact median per class, numpy convention (mean of the two middle values). 0 for an empty class. */
  medians: GraphDataView<'float32'>;
  /** Sum of absolute deviations from the class median (last row: ADAM). */
  absoluteDeviations: GraphDataView<'float32'>;
  /** Sum of squared deviations from the class mean (last row: total sum of squares about the overall mean). */
  squaredDeviations: GraphDataView<'float32'>;
  /** Optional five rows: GADF, ADCM, ADAM, GVF, TSS (see the `GPU_CLASSIFICATION_FIT_*` row indices). */
  summary?: GraphDataView<'float32'>;
};

/**
 * Properties for {@link GPUClassificationFit}.
 *
 * Topology: `classCount`, view lengths and which optional views exist. Per-frame: view contents.
 */
export type GPUClassificationFitProps = {
  /** Prefix for generated node IDs. Defaults to `'classification-fit'`. */
  id?: string;
  /** Packed float32 values that were classified. */
  values: GraphDataView<'float32'>;
  /**
   * Class per value (same length as `values`), `0..classCount-1`, for example the output of
   * `GPUClassAssignment`. Rows with a class at or above `classCount` (such as the no-class value
   * of masked or NaN rows) are not counted.
   */
  classes: GraphDataView<'uint32'>;
  /** Number of classes `k`, 1 to 256. */
  classCount: number;
  /** Optional row selection (same length as `values`): zero rows are not counted. */
  mask?: GraphDataView<'uint32'>;
  /** Caller-owned outputs. */
  output: GPUClassificationFitOutput;
};

/**
 * Goodness of fit of a classification, matching mapclassify 2.11 `Classifier.adcm` /
 * `get_adcm()`, `get_gadf()` and `get_tss()`:
 *
 * - `ADCM = sum over classes of sum |x - median(class)|`
 * - `ADAM = sum |x - median(all)|`
 * - `GADF = 1 - ADCM / ADAM`
 * - `TSS` (mapclassify's name) `= sum over classes of sum (x - mean(class))^2`, which is the
 *   within-class sum of squares (SDCM), not a total sum of squares
 * - `GVF = 1 - TSS / sum (x - mean(all))^2` (extension; mapclassify 2.11 has no `gvf`)
 *
 * Confirmed from the mapclassify 2.11.0 source: medians use `np.median` (mean of the two middle
 * values for an even count); empty classes are skipped and add 0 (here: count 0, median 0, all
 * deviations 0); `get_gadf()` returns 1 when ADAM is 0 (a constant column), as this class does.
 * The same convention is used for GVF when its denominator is 0. At extreme magnitudes, the
 * ratios use power-of-two-scaled deviations while dimensional outputs retain their original units.
 * Published medians use the original middle observations.
 *
 * Method: a stable sort by value key, then a stable sort by class, leaves every class as a
 * contiguous ascending-value segment (plus the value-ordered list of all counted rows for the
 * overall statistics). Each class workgroup binary-searches its segment bounds, reads the exact
 * medians at their positions and sums its segment with strided lanes and a fixed-order tree
 * reduction, so the work is two radix sorts plus one pass over the values in total, with no
 * atomics and bit-reproducible results. Rows are
 * counted only when they have a class below `classCount`, pass the mask, and hold a finite value
 * (NaN and infinities are skipped).
 *
 * Deviations from mapclassify: sums and the median average are float32 (and accumulate in a
 * fixed tree order rather than index order), so results agree to float32 precision, not bitwise. Requires at
 * least one row.
 */
export class GPUClassificationFit implements GPUCommandNodeProducer {
  /** Prefix for every node ID. */
  readonly id: string;
  /** Validated properties. */
  readonly props: GPUClassificationFitProps;

  constructor(props: GPUClassificationFitProps) {
    props = {...props, output: {...props.output}};
    const id = props.id ?? 'classification-fit';
    this.id = id;
    this.props = props;
    const {values, classes, classCount, mask, output} = props;
    validateSinglePackedView(values, ['float32'], `${id} values`);
    validateAnalysisIndexView(classes, `${id} classes`);
    validateCapacity(id, 'classCount', classCount, 1, MAXIMUM_CLASS_COUNT);
    if (values.length < 1) {
      throw new Error(`${id} values must hold at least one row`);
    }
    if (classes.length !== values.length) {
      throw new Error(`${id} classes length must equal values length`);
    }
    if (mask) {
      validateAnalysisIndexView(mask, `${id} mask`);
      if (mask.length !== values.length) {
        throw new Error(`${id} mask length must equal values length`);
      }
    }
    const slots = classCount + 1;
    validateAnalysisIndexView(output.counts, `${id} counts`);
    validateSinglePackedView(output.medians, ['float32'], `${id} medians`);
    validateSinglePackedView(output.absoluteDeviations, ['float32'], `${id} absoluteDeviations`);
    validateSinglePackedView(output.squaredDeviations, ['float32'], `${id} squaredDeviations`);
    for (const [name, view] of [
      ['counts', output.counts],
      ['medians', output.medians],
      ['absoluteDeviations', output.absoluteDeviations],
      ['squaredDeviations', output.squaredDeviations]
    ] as const) {
      if (view.length !== slots) {
        throw new Error(`${id} ${name} length must equal classCount + 1`);
      }
    }
    if (output.summary) {
      validateSinglePackedView(output.summary, ['float32'], `${id} summary`);
      if (output.summary.length !== GPU_CLASSIFICATION_FIT_SUMMARY_LENGTH) {
        throw new Error(`${id} summary length must equal the summary layout`);
      }
    }
    validateGraphOutputsDisjointFromInputs(
      id,
      [
        output.counts,
        output.medians,
        output.absoluteDeviations,
        output.squaredDeviations,
        output.summary
      ],
      [values, classes, mask]
    );
    validateSpatialOutputViews(id, output, [
      [output.counts, output.medians, output.absoluteDeviations, output.squaredDeviations],
      ...(output.summary
        ? [{read: [output.absoluteDeviations, output.squaredDeviations], write: [output.summary]}]
        : [])
    ]);
  }

  /**
   * Returns the key-build, value sort, class-key, class sort, statistics and publication nodes.
   */
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props} = this;
    const {values, classes, classCount, mask, output} = props;
    validateGraphViewsBelongToGraph(id, graph, [
      values,
      classes,
      mask,
      output.counts,
      output.medians,
      output.absoluteDeviations,
      output.squaredDeviations,
      output.summary
    ]);
    const rows = values.length;
    const slots = classCount + 1;
    validateGraphChunkBindingRanges(graph, id, {values, classes, mask, ...output});
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      'scaled deviations scratch',
      slots * 3 * 4,
      'reduce classCount'
    );
    for (const [name, byteLength] of [
      ['sorted row scratch', rows * 4],
      [
        'sort histogram',
        rows > CLASSIFICATION_FIT_SORT_WORKGROUP_SIZE
          ? Math.ceil(rows / CLASSIFICATION_FIT_SORT_WORKGROUP_SIZE) *
            CLASSIFICATION_FIT_SORT_BUCKET_COUNT *
            4
          : 0
      ]
    ] as const)
      validateGPUStorageBindingByteLength(graph.device, id, name, byteLength, 'reduce values rows');
    const valueKeys = createTransientView(graph, `${id}-value-keys`, 'uint32', rows);
    const rowIds = createTransientView(graph, `${id}-row-ids`, 'uint32', rows);
    const sortedValueKeys = createTransientView(graph, `${id}-sorted-value-keys`, 'uint32', rows);
    const rowsByValue = createTransientView(graph, `${id}-rows-by-value`, 'uint32', rows);
    const classKeys = createTransientView(graph, `${id}-class-keys`, 'uint32', rows);
    const sortedClassKeys = createTransientView(graph, `${id}-sorted-class-keys`, 'uint32', rows);
    const rowsByClass = createTransientView(graph, `${id}-rows-by-class`, 'uint32', rows);
    // One triple per slot: scaled absolute deviation, scaled squared deviation and base exponent.
    const deviations = createTransientView(graph, `${id}-scaled-deviations`, 'float32', slots * 3);
    // The exact sum of squares about the mean is at most rows * magnitude^2. Below the
    // cutoff it is under 2^126, leaving a factor of four before float32 overflow.
    const deviationOverflowExponent = Math.floor((126 - Math.ceil(Math.log2(rows))) / 2);
    const constants = `const ROWS: u32 = ${rows}u;
const CLASSES: u32 = ${classCount}u;
const UNCOUNTED_KEY: u32 = 0xffffffffu;`;
    const nodes: GPUCommandNode<Parameters>[] = [
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-keys`,
        operation: OPERATION,
        variant: 'keys',
        bindings: [
          {name: 'values', view: values, type: 'f32', access: 'read'},
          {name: 'classes', view: classes, type: 'u32', access: 'read'},
          ...(mask
            ? [{name: 'mask', view: mask, type: 'u32' as const, access: 'read' as const}]
            : []),
          {name: 'valueKeys', view: valueKeys, type: 'u32', access: 'read_write'},
          {name: 'rowIds', view: rowIds, type: 'u32', access: 'read_write'}
        ],
        invocationCount: rows,
        declarations: constants,
        body: `let value = values[valuesOffset + index];
  let bits = bitcast<u32>(value);
  // WGSL gives no NaN guarantees to comparisons: counted values have a non-all-ones exponent.
  let counted = (bits & 0x7f800000u) != 0x7f800000u && classes[classesOffset + index] < CLASSES
    && ${mask ? 'mask[maskOffset + index] != 0u' : 'true'};
  // Order-preserving key; the all-ones key (above every finite value) marks uncounted rows.
  let key = select(bits ^ 0x80000000u, ~bits, (bits & 0x80000000u) != 0u);
  valueKeys[valueKeysOffset + index] = select(UNCOUNTED_KEY, key, counted);
  rowIds[rowIdsOffset + index] = index;`
      }),
      ...new GPUSort({
        id: `${id}-value-sort`,
        keys: valueKeys,
        values: rowIds,
        outputKeys: sortedValueKeys,
        outputValues: rowsByValue
      }).getCommandNodes(graph),
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-class-keys`,
        operation: OPERATION,
        variant: 'class-keys',
        bindings: [
          {name: 'sortedValueKeys', view: sortedValueKeys, type: 'u32', access: 'read'},
          {name: 'rowsByValue', view: rowsByValue, type: 'u32', access: 'read'},
          {name: 'classes', view: classes, type: 'u32', access: 'read'},
          {name: 'classKeys', view: classKeys, type: 'u32', access: 'read_write'}
        ],
        invocationCount: rows,
        declarations: constants,
        // Uncounted rows take the key CLASSES, which sorts after every class.
        body: `let counted = sortedValueKeys[sortedValueKeysOffset + index] != UNCOUNTED_KEY;
  classKeys[classKeysOffset + index] =
    select(CLASSES, classes[classesOffset + rowsByValue[rowsByValueOffset + index]], counted);`
      }),
      // Stable, so rows stay in ascending value order inside each class.
      ...new GPUSort({
        id: `${id}-class-sort`,
        keys: classKeys,
        values: rowsByValue,
        outputKeys: sortedClassKeys,
        outputValues: rowsByClass,
        keyBits: Math.max(1, Math.ceil(Math.log2(classCount + 1)))
      }).getCommandNodes(graph),
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-stats`,
        operation: OPERATION,
        variant: 'stats',
        bindings: [
          {name: 'values', view: values, type: 'f32', access: 'read'},
          {name: 'sortedClassKeys', view: sortedClassKeys, type: 'u32', access: 'read'},
          {name: 'rowsByValue', view: rowsByValue, type: 'u32', access: 'read'},
          {name: 'rowsByClass', view: rowsByClass, type: 'u32', access: 'read'},
          {name: 'counts', view: output.counts, type: 'u32', access: 'read_write'},
          {name: 'medians', view: output.medians, type: 'f32', access: 'read_write'},
          {name: 'deviations', view: deviations, type: 'f32', access: 'read_write'}
        ],
        // One workgroup per class slot (plus the all-rows slot): the lanes stride over the slot's
        // sorted segment and tree-reduce each sum, so the depth is segment / 256 + log 256, not
        // the whole segment on one invocation. Every lane reaches every barrier.
        invocationCount: (classCount + 1) * STATISTICS_WORKGROUP_SIZE,
        workgroupSize: STATISTICS_WORKGROUP_SIZE,
        guardIndex: false,
        declarations: `${constants}
const LANES: u32 = ${STATISTICS_WORKGROUP_SIZE}u;
${ROUNDED_DIFFERENCE_WGSL}
var<workgroup> scratch: array<f32, ${STATISTICS_WORKGROUP_SIZE}>;

fn reduceSum(value: f32, lane: u32) -> f32 {
  workgroupBarrier();
  scratch[lane] = value;
  workgroupBarrier();
  for (var stride = LANES / 2u; stride > 0u; stride = stride / 2u) {
    if (lane < stride) {
      scratch[lane] += scratch[lane + stride];
    }
    workgroupBarrier();
  }
  return scratch[0];
}

// First position in sortedClassKeys whose key is at least bound. In-kernel on purpose:
// GPUGallopingSearch is a batch node and would add a pass and a buffer.
fn lowerBound(bound: u32) -> u32 {
  var low = 0u;
  var high = ROWS;
  while (low < high) {
    let middle = low + (high - low) / 2u;
    if (sortedClassKeys[sortedClassKeysOffset + middle] < bound) {
      low = middle + 1u;
    } else {
      high = middle;
    }
  }
  return low;
}

fn valueAt(slot: u32, position: u32) -> f32 {
  // Slot CLASSES (all counted rows) reads the value-ordered rows, a class slot its class segment.
  let row = select(
    rowsByClass[rowsByClassOffset + position],
    rowsByValue[rowsByValueOffset + position],
    slot == CLASSES
  );
  return values[valuesOffset + row];
}

fn getDeviationExponent(minimum: f32, maximum: f32) -> i32 {
  let magnitude = max(abs(minimum), abs(maximum));
  let magnitudeExponent = (bitcast<u32>(magnitude) >> 23u) & 255u;
  if (magnitudeExponent >= 127u + ${deviationOverflowExponent}u) {
    return frexp(magnitude).exp - 1;
  }
  // Scale tiny observations before subtraction. Adjacent normal observations can have a
  // subnormal difference even when their own bits are normal.
  let tinyExponent = 127u - 60u;
  if (magnitude > 0.0 && magnitudeExponent < tinyExponent) {
    return max(-126, frexp(magnitude).exp - 1);
  }
  let span = maximum - minimum;
  // The observations can also share an offset large relative to their nonzero span.
  let spanExponent = (bitcast<u32>(span) >> 23u) & 255u;
  if (span > 0.0 && spanExponent < tinyExponent) {
    return frexp(span).exp - 1;
  }
  return 0;
}

fn scaleObservation(value: f32, exponent: i32) -> f32 {
  if (exponent == 0) { return value; }
  return ldexp(value, exponent);
}

fn getMedianMidpoint(lower: f32, upper: f32, extreme: bool) -> f32 {
  // Opposite signs allow addition before halving, even for the largest finite endpoints.
  if (((bitcast<u32>(lower) ^ bitcast<u32>(upper)) & 0x80000000u) != 0u) {
    if (extreme) { return ldexp(lower + upper, -1); }
    return lower * 0.5 + upper * 0.5;
  }
  return lower + (upper - lower) * 0.5;
}`,
        body: `let slot = index / LANES;
  let lane = localInvocationIndex;
  let start = select(lowerBound(slot), 0u, slot == CLASSES);
  let end = lowerBound(select(slot + 1u, CLASSES, slot == CLASSES));
  let count = end - start;
  var median = 0.0;
  var publishedMedian = 0.0;
  var exponent = 0i;
  if (count > 0u) {
    exponent = getDeviationExponent(valueAt(slot, start), valueAt(slot, end - 1u));
    let lower = valueAt(slot, start + (count - 1u) / 2u);
    let upper = valueAt(slot, start + count / 2u);
    if (exponent == 0) {
      median = getMedianMidpoint(lower, upper, false);
      publishedMedian = median;
    } else {
      median = getMedianMidpoint(scaleObservation(lower, -exponent),
        scaleObservation(upper, -exponent), true);
      if (count % 2u == 1u) {
        publishedMedian = lower;
      } else {
        // A wide class may contain two tiny central observations. Choose any upward
        // scale for the midpoint from those two values alone.
        let midpointExponent = min(0, getDeviationExponent(lower, upper));
        publishedMedian = scaleObservation(getMedianMidpoint(
          scaleObservation(lower, -midpointExponent),
          scaleObservation(upper, -midpointExponent), true), midpointExponent);
      }
    }
  }
  var partialSum = 0.0;
  // Class keys are generated in 0..CLASSES and CLASSES <= 256. Their high bits are a
  // GPU-resident zero that fixes subtraction rounding without another storage binding.
  let runtimeZero = sortedClassKeys[sortedClassKeysOffset] >> 9u;
  let origin = median;
  for (var position = start + lane; position < end; position += LANES) {
    let value = scaleObservation(valueAt(slot, position), -exponent);
    partialSum += getRoundedDifference(value, origin, runtimeZero);
  }
  let mean = reduceSum(partialSum, lane) / f32(max(count, 1u));
  var partialAbsolute = 0.0;
  var partialSquared = 0.0;
  for (var position = start + lane; position < end; position += LANES) {
    let value = scaleObservation(valueAt(slot, position), -exponent);
    partialAbsolute += abs(value - median);
    let centered = getRoundedDifference(getRoundedDifference(value, origin, runtimeZero), mean, runtimeZero);
    partialSquared += centered * centered;
  }
  let absolute = reduceSum(partialAbsolute, lane);
  let squared = reduceSum(partialSquared, lane);
  if (lane == 0u) {
    counts[countsOffset + slot] = count;
    medians[mediansOffset + slot] = publishedMedian;
    let base = deviationsOffset + 3u * slot;
    deviations[base] = absolute;
    deviations[base + 1u] = squared;
    deviations[base + 2u] = f32(exponent);
  }`
      }),
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-${output.summary ? 'summary' : 'deviations'}`,
        operation: OPERATION,
        variant: output.summary ? 'summary' : 'deviations',
        bindings: [
          {name: 'deviations', view: deviations, type: 'f32', access: 'read'},
          {
            name: 'absoluteDeviations',
            view: output.absoluteDeviations,
            type: 'f32',
            access: 'read_write'
          },
          {
            name: 'squaredDeviations',
            view: output.squaredDeviations,
            type: 'f32',
            access: 'read_write'
          },
          ...(output.summary
            ? [
                {
                  name: 'summary',
                  view: output.summary,
                  type: 'f32' as const,
                  access: 'read_write' as const
                }
              ]
            : [])
        ],
        invocationCount: slots,
        declarations: `const CLASSES: u32 = ${classCount}u;

struct ScaledDeviation {
  value: f32,
  exponent: i32,
}

fn restoreUnits(deviation: ScaledDeviation) -> f32 {
  if (deviation.exponent == 0) { return deviation.value; }
  // A squared deviation can carry twice the exponent of a finite observation.
  let halfExponent = deviation.exponent / 2;
  return ldexp(ldexp(deviation.value, halfExponent), deviation.exponent - halfExponent);
}

fn loadDeviation(slot: u32, degree: u32) -> ScaledDeviation {
  let base = deviationsOffset + 3u * slot;
  return ScaledDeviation(deviations[base + degree - 1u], i32(deviations[base + 2u]) * i32(degree));
}

${
  output.summary
    ? `
fn addDeviation(total: ScaledDeviation, term: ScaledDeviation) -> ScaledDeviation {
  if (term.value == 0.0) { return total; }
  if (total.value == 0.0) { return term; }
  if (total.exponent == term.exponent) {
    return ScaledDeviation(total.value + term.value, total.exponent);
  }
  let commonExponent = max(total.exponent, term.exponent);
  return ScaledDeviation(
    ldexp(total.value, total.exponent - commonExponent) +
    ldexp(term.value, term.exponent - commonExponent),
    commonExponent
  );
}

fn getFit(within: ScaledDeviation, overall: ScaledDeviation) -> f32 {
  if (within.value == 0.0 || overall.value == 0.0) { return 1.0; }
  var numerator = within.value;
  var denominator = overall.value;
  if (within.exponent != overall.exponent) {
    let commonExponent = max(within.exponent, overall.exponent);
    numerator = ldexp(numerator, within.exponent - commonExponent);
    denominator = ldexp(denominator, overall.exponent - commonExponent);
  }
  // A rounded reciprocal and fused subtraction can leave a residual even for equal sums.
  // Compare the scaled words before division and keep the ordinary expression below.
  if ((within.exponent != 0 || overall.exponent != 0) &&
      bitcast<u32>(numerator) == bitcast<u32>(denominator)) {
    return 0.0;
  }
  return 1.0 - numerator / denominator;
}`
    : ''
}`,
        body: `let absolute = loadDeviation(index, 1u);
  let squared = loadDeviation(index, 2u);
  absoluteDeviations[absoluteDeviationsOffset + index] = restoreUnits(absolute);
  squaredDeviations[squaredDeviationsOffset + index] = restoreUnits(squared);
  ${
    output.summary
      ? `if (index == CLASSES) {
    var withinAbsolute = ScaledDeviation(0.0, 0);
    var withinSquared = ScaledDeviation(0.0, 0);
    for (var slot = 0u; slot < CLASSES; slot++) {
      withinAbsolute = addDeviation(withinAbsolute, loadDeviation(slot, 1u));
      withinSquared = addDeviation(withinSquared, loadDeviation(slot, 2u));
    }
    summary[summaryOffset + ${GPU_CLASSIFICATION_FIT_GADF}u] = getFit(withinAbsolute, absolute);
    summary[summaryOffset + ${GPU_CLASSIFICATION_FIT_ADCM}u] = restoreUnits(withinAbsolute);
    summary[summaryOffset + ${GPU_CLASSIFICATION_FIT_ADAM}u] = restoreUnits(absolute);
    summary[summaryOffset + ${GPU_CLASSIFICATION_FIT_GVF}u] = getFit(withinSquared, squared);
    summary[summaryOffset + ${GPU_CLASSIFICATION_FIT_TSS}u] = restoreUnits(withinSquared);
  }`
      : ''
  }`
      })
    ];
    return nodes;
  }
}
