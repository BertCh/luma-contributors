// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateCPUHostOffsets} from '../../analysis-core/operations/compact-host-offsets';

import {CPUAnalysisOperation} from '../../analysis-core/operations/cpu-analysis-operation';
import {getContributorOutputDeclarations} from '../../analysis-core/operations/contributor-output-declarations';
import {
  resolveGPUSpatialContext,
  GPU_PLANAR_OR_GREAT_CIRCLE_SPATIAL_CONTEXT_SUPPORT,
  getGPUGreatCircleRadius,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import {
  resolveGPUTemporalContext,
  type GPUTemporalContext
} from '../../analysis-core/contracts/temporal-context';
import {
  getTypedArrayName,
  validateCapacity,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  getCPUOperationFloat32Rows,
  getCPUOperationUint32Rows
} from '../../analysis-core/operations/cpu-operation-rows';
import {
  computeLongitudeDelta,
  computeCosLatitude,
  computeCentralAngle,
  wrapLongitude
} from '../../analysis-core/kernels/cpu-geodesic';
import {GPU_LINE_SIMPLIFICATION_PARAMETER_LENGTH} from './line-simplification-parameters';
import {snapshotLineSimplificationOperationProps} from './line-simplification-snapshot';
import {
  GPULineSimplificationOperation,
  type LineSimplificationOperationProps
} from './gpu-line-simplification-operation';
import {joinTimeWords} from '../../dataframe-analysis/time-window-filter/time-words';

/** Packed line rows; importance is required in selection-only mode. */
export type CPULineSimplificationInput = {
  /** By default offsets describe an in-bounds position window. Compact storage spans all rows. */
  storage?: 'compact' | 'resident-capacity';
  positions: Float32Array;
  lineOffsets: Uint32Array;
  /** Float32 times or two uint32 words (low, high) per Int64 time. */
  timestamps?: Float32Array | Uint32Array;
  parameters?: Float32Array;
  importance?: Float32Array;
};
/** Settings for the pure computation; an explicit iteration budget limits unfinished work. */
export type CPULineSimplificationOptions = {
  spatialContext?: GPUSpatialContext;
  temporalContext?: GPUTemporalContext;
  method?: 'douglas-peucker' | 'visvalingam';
  metric?: 'segment' | 'time-ratio';
  computeImportance?: boolean;
  finishSpanLimit?: number;
  maximumIterations?: number;
  capacity?: number;
};
/** Same fixed-size and compact columns as GPULineSimplification. */
export type CPULineSimplificationResult = {
  importance: Float32Array;
  ids: Uint32Array;
  outputMask: Uint32Array;
  lineCounts: Uint32Array;
  lineStarts: Uint32Array;
  count: Uint32Array;
  requiredCount: Uint32Array;
  overflow: Uint32Array;
  candidateOverflow: Uint32Array;
  converged: Uint32Array;
  iterationCount: Uint32Array;
};

function validateLineOffsets(
  id: string,
  {lineOffsets, storage}: CPULineSimplificationInput,
  rowCount: number
): void {
  if (storage !== undefined) {
    validateCPUHostOffsets(id, 'lineOffsets', lineOffsets, rowCount, {storage});
    return;
  }
  validateRequirement(
    id,
    lineOffsets.length >= 1,
    `lineOffsets length ${lineOffsets.length} must include a terminal offset`
  );
  let previousOffset = 0;
  for (let index = 0; index < lineOffsets.length; index++) {
    const offset = lineOffsets[index];
    validateRequirement(
      id,
      offset >= previousOffset && offset <= rowCount,
      `lineOffsets[${index}] must be nondecreasing and <= child count ${rowCount}; received ${offset}`
    );
    previousOffset = offset;
  }
}

function resolveOptions(id: string, options: CPULineSimplificationOptions): number | undefined {
  validateRequirement(
    id,
    options.method === undefined ||
      options.method === 'douglas-peucker' ||
      options.method === 'visvalingam',
    'method must be douglas-peucker or visvalingam'
  );
  validateRequirement(
    id,
    options.metric === undefined || options.metric === 'segment' || options.metric === 'time-ratio',
    'metric must be segment or time-ratio'
  );
  const context = resolveGPUSpatialContext(id, options.spatialContext, {
    ...GPU_PLANAR_OR_GREAT_CIRCLE_SPATIAL_CONTEXT_SUPPORT,
    measure: options.method === 'visvalingam' ? 'area' : 'distance'
  });
  const radius = getGPUGreatCircleRadius(context);
  validateRequirement(
    id,
    options.method !== 'visvalingam' ||
      (radius === undefined && (options.metric ?? 'segment') === 'segment'),
    'method visvalingam requires planar positions and metric segment'
  );
  validateCapacity(id, 'finishSpanLimit', options.finishSpanLimit ?? 32, 0);
  return radius;
}

function computeDistance(
  input: {positions: Float32Array; timestamps: Float32Array | undefined},
  options: CPULineSimplificationOptions,
  radius: number | undefined,
  row: number,
  first: number,
  last: number
): number {
  const positions = input.positions;
  const pointX = positions[row * 2];
  const pointY = positions[row * 2 + 1];
  const firstX = positions[first * 2];
  const firstY = positions[first * 2 + 1];
  const lastX = positions[last * 2];
  const lastY = positions[last * 2 + 1];
  let fraction = 0;
  if (options.metric === 'time-ratio') {
    const timestamps = input.timestamps!;
    const duration = timestamps[last] - timestamps[first];
    if (duration > 0) fraction = (timestamps[row] - timestamps[first]) / duration;
    const expectedX =
      firstX + fraction * (radius === undefined ? lastX - firstX : wrapLongitude(lastX - firstX));
    const expectedY = firstY + fraction * (lastY - firstY);
    return radius === undefined
      ? Math.hypot(pointX - expectedX, pointY - expectedY)
      : radius *
          computeCentralAngle(
            (computeLongitudeDelta(pointX, expectedX) * Math.PI) / 180,
            pointY,
            expectedY
          );
  }
  if (radius === undefined) {
    const segmentX = lastX - firstX;
    const segmentY = lastY - firstY;
    const offsetX = pointX - firstX;
    const offsetY = pointY - firstY;
    const squared = segmentX * segmentX + segmentY * segmentY;
    const projection = offsetX * segmentX + offsetY * segmentY;
    if (squared <= 0 || projection <= 0) return Math.hypot(offsetX, offsetY);
    if (projection >= squared) return Math.hypot(pointX - lastX, pointY - lastY);
    return Math.abs(segmentX * offsetY - segmentY * offsetX) / Math.sqrt(squared);
  }
  // geodesicSegmentFraction and geodesicSegmentDistance, including their separate seam deltas.
  const cosine = computeCosLatitude(pointY);
  const startX = computeLongitudeDelta(pointX, firstX) * cosine;
  const startY = firstY - pointY;
  const segmentX = computeLongitudeDelta(firstX, lastX) * cosine;
  const segmentY = lastY - firstY;
  const squared = segmentX * segmentX + segmentY * segmentY;
  if ((firstX !== lastX || firstY !== lastY) && squared > 0)
    fraction = Math.max(0, Math.min(1, -(startX * segmentX + startY * segmentY) / squared));
  const longitudeOffset =
    computeLongitudeDelta(pointX, firstX) + fraction * computeLongitudeDelta(firstX, lastX);
  const latitudeOffset = firstY - pointY + fraction * (lastY - firstY);
  const term =
    Math.sin((latitudeOffset * Math.PI) / 360) ** 2 +
    computeCosLatitude(pointY) *
      computeCosLatitude(pointY + latitudeOffset) *
      Math.sin((longitudeOffset * Math.PI) / 360) ** 2;
  return Math.min(
    2 * radius * Math.asin(Math.sqrt(Math.max(0, Math.min(1, term)))),
    radius *
      computeCentralAngle((computeLongitudeDelta(pointX, firstX) * Math.PI) / 180, pointY, firstY),
    radius *
      computeCentralAngle((computeLongitudeDelta(pointX, lastX) * Math.PI) / 180, pointY, lastY)
  );
}

function getTrackRelativeTimestamps(
  words: Uint32Array,
  lineOffsets: Uint32Array,
  rowCount: number
): Float32Array {
  const timestamps = new Float32Array(rowCount);
  for (let line = 0; line + 1 < lineOffsets.length; line++) {
    const first = Math.min(lineOffsets[line], rowCount);
    const end = Math.min(lineOffsets[line + 1], rowCount);
    if (first === end) continue;
    const origin = joinTimeWords(words[2 * first], words[2 * first + 1]);
    for (let row = first; row < end; row++) {
      const difference = joinTimeWords(words[2 * row], words[2 * row + 1]) - origin;
      const magnitude = difference < 0n ? -difference : difference;
      // Subtract with BigInt, then round each word before summing, as in the GPU converter.
      const high = Math.fround(Number(magnitude >> 32n));
      const low = Math.fround(Number(magnitude & 0xffffffffn));
      const ticks = high * 2 ** 32 + low;
      timestamps[row] = difference < 0n ? -ticks : ticks;
    }
  }
  return timestamps;
}

/**
 * Keep live interior rows in an indexed min-heap ordered by (raw area, original row).
 * Unlinking one row changes at most two triangles. Each update costs O(log n), so a
 * complete line takes O(n log n) time and O(n) space. All links are line-local.
 */
function computeVisvalingamAreas(
  positions: Float32Array,
  importance: number[],
  first: number,
  last: number,
  removals: number
): void {
  const end = last - first;
  const previous = new Uint32Array(end + 1);
  const next = new Uint32Array(end + 1);
  const areas = new Float64Array(end + 1);
  const slots = new Uint32Array(end + 1);
  const heap = new Uint32Array(end - 1);
  let size = heap.length;

  function computeArea(row: number): number {
    const origin = 2 * (first + previous[row]);
    const middle = 2 * (first + row);
    const target = 2 * (first + next[row]);
    return (
      Math.abs(
        (positions[middle] - positions[origin]) * (positions[target + 1] - positions[origin + 1]) -
          (positions[middle + 1] - positions[origin + 1]) * (positions[target] - positions[origin])
      ) / 2
    );
  }

  function precedes(left: number, right: number): boolean {
    return areas[left] < areas[right] || (areas[left] === areas[right] && left < right);
  }

  function placeRow(slot: number, row: number): void {
    heap[slot] = row;
    slots[row] = slot;
  }

  function siftDown(slot: number, row: number): void {
    while (2 * slot + 1 < size) {
      let child = 2 * slot + 1;
      if (child + 1 < size && precedes(heap[child + 1], heap[child])) child++;
      if (!precedes(heap[child], row)) break;
      placeRow(slot, heap[child]);
      slot = child;
    }
    placeRow(slot, row);
  }

  function updateNeighbor(row: number, floor: number): void {
    if (row === 0 || row === end) return;
    // Live rows store their effective-area floor separately from the raw heap key.
    importance[first + row] = Math.max(importance[first + row], floor);
    const oldArea = areas[row];
    areas[row] = computeArea(row);
    let slot = slots[row];
    if (areas[row] > oldArea) {
      siftDown(slot, row);
    } else if (areas[row] < oldArea) {
      while (slot > 0) {
        const parent = Math.floor((slot - 1) / 2);
        if (!precedes(row, heap[parent])) break;
        placeRow(slot, heap[parent]);
        slot = parent;
      }
      placeRow(slot, row);
    }
  }

  for (let row = 1; row < end; row++) {
    previous[row] = row - 1;
    next[row] = row + 1;
    areas[row] = computeArea(row);
    placeRow(row - 1, row);
  }
  for (let slot = Math.floor(size / 2) - 1; slot >= 0; slot--) siftDown(slot, heap[slot]);

  for (let removed = 0; removed < removals; removed++) {
    const row = heap[0];
    const effectiveArea = Math.max(areas[row], importance[first + row]);
    importance[first + row] = effectiveArea;
    size--;
    if (size === 0) break;
    siftDown(0, heap[size]);
    next[previous[row]] = next[row];
    previous[next[row]] = previous[row];
    updateNeighbor(previous[row], effectiveArea);
    updateNeighbor(next[row], effectiveArea);
  }
  for (let slot = 0; slot < size; slot++) importance[first + heap[slot]] = Infinity;
}

/**
 * Computes a complete Douglas-Peucker split tree or sequential Visvalingam-Whyatt effective
 * areas, then selects rows using the packed tolerance. Intermediates stay in float64, including
 * comparisons to tolerance; the returned importance column is rounded only after selection.
 * Offsets can describe a window of the positions array. Selected IDs use the original row indices.
 *
 * What differs from the GPU contributor:
 * - An explicit maximumIterations binds the CPU rounds; omission leaves the CPU uncapped. Douglas-Peucker is
 *   complete; Visvalingam uses global smallest-(area,row) sequential removal per line, with the
 *   effective-area floor propagated to surviving neighbors, rather than a parallel approximation.
 * - Distances/areas use float64 (ordinary division and square root), not the GPU's defined f32
 *   floor operations. Near ties and tolerance boundaries can therefore select different rows.
 *   Word times are rebased per line with exact Int64 subtraction and converted to float32 before
 *   calculating time ratios, as on the GPU.
 * - At the explicit limit, unresolved Visvalingam rows have infinite importance; unresolved
 *   Douglas-Peucker rows retain the parent split bound. converged is 0.
 *   iterationCount is the logical split-round count for
 *   Douglas-Peucker (honoring finishSpanLimit), or the maximum sequential removals in one line
 *   for Visvalingam (at least 1). The latter is not the GPU's parallel round count.
 * - Unused ids slots are zero; the GPU leaves them unwritten. Only the first count slots are
 *   meaningful. Per-line counts/starts are unclamped, as on the GPU.
 * - Nonfinite positions or timestamps used by the metric throw an Error naming the argument. GPU results for them
 *   and subnormal arithmetic are unspecified; finite subnormals are evaluated in float64 here.
 * - Finite inputs whose GPU intermediates overflow are evaluated in float64. If the final
 *   importance exceeds the float32 range, it rounds to positive Infinity.
 *
 * @throws For inconsistent arrays, offsets invalid for the chosen storage, or unsupported options.
 */
export function computeLineSimplificationOnCPU(
  input: CPULineSimplificationInput,
  options: CPULineSimplificationOptions = {}
): CPULineSimplificationResult {
  const id = 'computeLineSimplificationOnCPU';
  const radius = resolveOptions(id, options);
  const rowCount = input.positions.length / 2;
  if (!Number.isInteger(rowCount)) throw new Error('positions must contain float32x2 rows');
  if (!input.positions.every(Number.isFinite)) throw new Error('positions must be finite');
  validateLineOffsets(id, input, rowCount);
  const {timestamps} = input;
  const timestampArrayName = getTypedArrayName(timestamps);
  const wordTimes = timestampArrayName === 'Uint32Array';
  if (timestamps !== undefined) {
    validateRequirement(
      id,
      wordTimes || timestampArrayName === 'Float32Array',
      'timestamps must be a Float32Array or Uint32Array'
    );
    validateRequirement(
      id,
      timestamps.length === rowCount * (wordTimes ? 2 : 1),
      wordTimes
        ? `timestamps length must be ${2 * rowCount} words, two per position`
        : 'timestamps length must equal positions row count'
    );
  }
  let relativeTimestamps: Float32Array | undefined;
  if (options.metric === 'time-ratio' && options.computeImportance !== false) {
    validateRequirement(
      id,
      timestamps !== undefined && (wordTimes || timestamps.every(Number.isFinite)),
      'timestamps must contain one finite value per position'
    );
    if (options.temporalContext) {
      resolveGPUTemporalContext(`${id} temporalContext`, options.temporalContext, {
        encodings: [wordTimes ? 'int64-words' : 'float32-relative'],
        axisKinds: ['irregular']
      });
    }
    relativeTimestamps = wordTimes
      ? getTrackRelativeTimestamps(timestamps as Uint32Array, input.lineOffsets, rowCount)
      : (timestamps as Float32Array);
  }
  const distanceInput = {positions: input.positions, timestamps: relativeTimestamps};
  if (
    options.computeImportance === false &&
    (!input.importance || input.importance.length !== rowCount)
  )
    throw new Error('importance length must equal positions row count');
  if (input.parameters && input.parameters.length < GPU_LINE_SIMPLIFICATION_PARAMETER_LENGTH)
    throw new Error(`parameters must contain ${GPU_LINE_SIMPLIFICATION_PARAMETER_LENGTH} values`);
  const capacity = options.capacity ?? rowCount;
  validateCapacity('computeLineSimplificationOnCPU', 'capacity', capacity, 0);
  const maximumIterations = options.maximumIterations ?? Number.MAX_SAFE_INTEGER;
  validateCapacity(
    'computeLineSimplificationOnCPU',
    'maximumIterations',
    maximumIterations,
    1,
    Number.MAX_SAFE_INTEGER
  );
  const lineCount = input.lineOffsets.length - 1;
  const importance =
    options.computeImportance === false
      ? Array.from(input.importance!)
      : Array<number>(rowCount).fill(0);
  let iterationCount = 1;
  let converged = 1;
  if (options.computeImportance !== false)
    for (let line = 0; line < lineCount; line++) {
      const first = Math.min(input.lineOffsets[line], rowCount);
      const last = Math.min(input.lineOffsets[line + 1], rowCount) - 1;
      if (last < first) continue;
      importance[first] = Infinity;
      importance[last] = Infinity;
      if (options.method === 'visvalingam') {
        const interiorCount = last - first - 1;
        if (interiorCount < 1) continue;
        const removals = Math.min(interiorCount, maximumIterations);
        iterationCount = Math.max(iterationCount, removals);
        computeVisvalingamAreas(input.positions, importance, first, last, removals);
        if (removals < interiorCount) converged = 0;
      } else {
        const pending = [{first, last, parent: Infinity, round: 1}];
        while (pending.length > 0) {
          const interval = pending.pop()!;
          if (interval.last - interval.first < 2) continue;
          if (interval.round > maximumIterations) {
            converged = 0;
            for (let row = interval.first + 1; row < interval.last; row++)
              importance[row] = interval.parent;
            continue;
          }
          iterationCount = Math.max(iterationCount, interval.round);
          let bestDistance = 0;
          let bestRow = -1;
          for (let row = interval.first + 1; row < interval.last; row++) {
            const distance = computeDistance(
              distanceInput,
              options,
              radius,
              row,
              interval.first,
              interval.last
            );
            if (distance > bestDistance) {
              bestDistance = distance;
              bestRow = row;
            }
          }
          if (bestRow < 0) continue;
          const value = Math.min(bestDistance, interval.parent);
          importance[bestRow] = value;
          const round =
            interval.last - interval.first - 1 <= (options.finishSpanLimit ?? 32)
              ? interval.round
              : interval.round + 1;
          pending.push(
            {first: interval.first, last: bestRow, parent: value, round},
            {first: bestRow, last: interval.last, parent: value, round}
          );
        }
      }
    }
  const result: CPULineSimplificationResult = {
    importance: new Float32Array(importance),
    ids: new Uint32Array(capacity),
    outputMask: new Uint32Array(rowCount),
    lineCounts: new Uint32Array(lineCount),
    lineStarts: new Uint32Array(lineCount),
    count: new Uint32Array(1),
    requiredCount: new Uint32Array(1),
    overflow: new Uint32Array(1),
    candidateOverflow: new Uint32Array(1),
    converged: new Uint32Array([converged]),
    iterationCount: new Uint32Array([iterationCount])
  };
  // The packer defines [tolerance, 0, 0, 0]; it exposes a length constant, no offset constants.
  const [tolerance] = input.parameters ?? [Infinity];
  let total = 0;
  for (let line = 0; line < lineCount; line++) {
    result.lineStarts[line] = total;
    const start = Math.min(input.lineOffsets[line], rowCount);
    const end = Math.min(input.lineOffsets[line + 1], rowCount);
    for (let row = start; row < end; row++)
      if (importance[row] > tolerance) {
        result.outputMask[row] = 1;
        if (total < capacity) result.ids[total] = row;
        total++;
        result.lineCounts[line]++;
      }
  }
  result.count[0] = Math.min(total, capacity);
  result.requiredCount[0] = total;
  result.overflow[0] = total > capacity ? 1 : 0;
  return result;
}

/** CPU simplification honors explicit iteration budgets; neighborhood scheduling remains sequential. */
export class CPULineSimplificationOperation extends CPUAnalysisOperation {
  constructor(
    props: LineSimplificationOperationProps & {storage?: 'compact' | 'resident-capacity'}
  ) {
    const storage = props.storage;
    props = snapshotLineSimplificationOperationProps(props);
    const id = props.id ?? 'line-simplification';
    validateRequirement(
      id,
      storage === undefined || ['compact', 'resident-capacity'].includes(storage),
      `storage must be compact or resident-capacity; received ${storage}`
    );
    resolveOptions(id, props);
    validateCapacity(id, 'rowCount', props.rowCount, 0);
    validateCapacity(id, 'lineCount', props.lineCount, 0);
    validateCapacity(id, 'capacity', props.capacity ?? props.rowCount, 0);
    validateCapacity(id, 'maximumIterations', props.maximumIterations ?? 64);
    if (props.method === 'visvalingam')
      validateCapacity(id, 'neighborhoodRadius', props.neighborhoodRadius ?? 3);
    validateRequirement(
      id,
      props.computeImportance !== false || props.output?.ids !== undefined,
      'computeImportance=false requires output.ids'
    );
    validateRequirement(
      id,
      props.computeImportance !== false ||
        (props.output?.status?.converged === undefined &&
          props.output?.status?.iterationCount === undefined),
      'output convergence diagnostics require computeImportance'
    );
    validateRequirement(
      id,
      props.output?.ids === undefined ||
        (props.parameters !== undefined &&
          props.output.status?.count !== undefined &&
          props.output.status.overflow !== undefined),
      'output.ids requires parameters and status.count/overflow'
    );
    validateRequirement(
      id,
      props.metric !== 'time-ratio' ||
        props.computeImportance === false ||
        props.timestamps !== undefined,
      'metric time-ratio requires timestamps'
    );
    const temporalContext =
      props.metric === 'time-ratio' && props.computeImportance !== false
        ? props.temporalContext
        : undefined;
    if (temporalContext) {
      resolveGPUTemporalContext(`${id} temporalContext`, temporalContext, {
        axisKinds: ['irregular'],
        encodings: ['float32-relative', 'int64-words']
      });
    }
    const computationOptions = {...props, temporalContext: undefined};
    validateRequirement(
      id,
      props.output?.ids !== undefined ||
        [
          props.output?.outputMask,
          props.output?.lineCounts,
          props.output?.lineStarts,
          props.output?.status?.count,
          props.output?.status?.overflow,
          props.output?.status?.candidateOverflow,
          props.output?.status?.requiredCount
        ].every(value => value === undefined),
      'selection columns require output.ids'
    );
    const operation = new GPULineSimplificationOperation(props);
    super({
      id,
      inputs: operation.inputs,
      outputs: getContributorOutputDeclarations(operation.outputs),
      execute({inputs}) {
        const positions = getCPUOperationFloat32Rows(id, inputs, 'positions', 'float32x2');
        const lineOffsets = getCPUOperationUint32Rows(id, inputs, 'lineOffsets');
        const timeInput = inputs['timestamps'];
        const wordTimes = typeof timeInput === 'object' && timeInput.format === 'uint32x2';
        const timestamps =
          props.timestamps === undefined
            ? undefined
            : wordTimes
              ? getCPUOperationUint32Rows(id, inputs, 'timestamps', 'uint32x2')
              : getCPUOperationFloat32Rows(id, inputs, 'timestamps');
        if (temporalContext) {
          const encoding = wordTimes ? 'int64-words' : 'float32-relative';
          validateRequirement(
            id,
            temporalContext.encoding === encoding,
            `temporalContext.encoding must be ${encoding}; received ${temporalContext.encoding}`
          );
        }
        if (positions.length !== props.rowCount * 2)
          throw new Error(`${id} positions length must equal rowCount`);
        if (lineOffsets.length !== props.lineCount + 1)
          throw new Error(`${id} lineOffsets length must equal lineCount + 1`);
        const result = computeLineSimplificationOnCPU(
          {
            positions,
            lineOffsets,
            storage,
            timestamps,
            parameters:
              props.parameters !== undefined
                ? getCPUOperationFloat32Rows(id, inputs, 'parameters')
                : undefined,
            importance:
              props.computeImportance === false
                ? getCPUOperationFloat32Rows(id, inputs, 'importance')
                : undefined
          },
          computationOptions
        );
        return Object.fromEntries(
          Object.entries(operation.outputs).map(([port, output]) => [
            output.value,
            result[port as keyof CPULineSimplificationResult]
          ])
        );
      }
    });
  }
}
