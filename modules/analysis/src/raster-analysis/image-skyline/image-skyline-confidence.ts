// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import {createTransientView, type GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {GPUSort} from '@luma.gl/graph/gpu-primitives';
import type {GPUImageSkylineOutput} from './gpu-image-skyline';
import {
  SKYLINE_FLAG_SPIKES,
  SKYLINE_REJECT_SPIKES,
  SKYLINE_SPIKE_DECLARATIONS
} from './image-skyline-boundary-kernels';
import {SKYLINE_FIT_STATE, SKYLINE_PARAMETER_WORDS} from './image-skyline-fit-kernels';
import type {ImageSkylineNodeBuilder} from './image-skyline-nodes';

/** Bound both local upper medians to at most 129 columns, including the center. */
const MAXIMUM_MEDIAN_RADIUS = 64;

const RUN_DECLARATIONS = /* wgsl */ `
override WIDTH: u32;
override JUMP_TOLERANCE: f32;
fn sameRun(left: u32, right: u32) -> bool {
  let first = rawColumns[rawColumnsOffset + 2u * left];
  let second = rawColumns[rawColumnsOffset + 2u * right];
  return (first < 0.0 && second < 0.0) ||
    (first >= 0.0 && second >= 0.0 && abs(first - second) <= JUMP_TOLERANCE);
}
`;

// Jump over each known interval to grow both ends in parallel. Keep the highest row of the run.
const JOIN_RUNS = /* wgsl */ `
  let base = runsOffset + 3u * index;
  var first = runs[base];
  var last = runs[base + 1u];
  var top = bitcast<f32>(runs[base + 2u]);
  if (first > 0u && sameRun(first - 1u, first)) {
    let neighbour = runsOffset + 3u * (first - 1u);
    first = runs[neighbour];
    top = min(top, bitcast<f32>(runs[neighbour + 2u]));
  }
  if (last + 1u < WIDTH && sameRun(last, last + 1u)) {
    let neighbour = runsOffset + 3u * (last + 1u);
    last = runs[neighbour + 1u];
    top = min(top, bitcast<f32>(runs[neighbour + 2u]));
  }
  let destinationBase = destinationOffset + 3u * index;
  destination[destinationBase] = first;
  destination[destinationBase + 1u] = last;
  destination[destinationBase + 2u] = bitcast<u32>(top);
`;

const WEIGH_RUNS = /* wgsl */ `
  let base = runsOffset + 3u * index;
  let first = runs[base];
  let last = runs[base + 1u];
  let top = bitcast<f32>(runs[base + 2u]);
  let row = rawColumns[rawColumnsOffset + 2u * index];
  let length = f32(last - first + 1u);
  var weight = 0.0;
  if (row >= 0.0) {
    var factor = smoothstep(0.01 * f32(WIDTH), 0.06 * f32(WIDTH), length);
    var tallerThanLeft = true;
    var tallerThanRight = true;
    if (first > 0u) {
      let neighbour = rawColumns[rawColumnsOffset + 2u * (first - 1u)];
      tallerThanLeft = neighbour < 0.0 || neighbour - top > 0.03 * f32(HEIGHT);
    }
    if (last + 1u < WIDTH) {
      let neighbour = rawColumns[rawColumnsOffset + 2u * (last + 1u)];
      tallerThanRight = neighbour < 0.0 || neighbour - top > 0.03 * f32(HEIGHT);
    }
    if (length < 0.12 * f32(WIDTH) && tallerThanLeft && tallerThanRight) { factor = 0.0; }
    weight = rawColumns[rawColumnsOffset + 2u * index + 1u] * factor;
  }
  continuity[continuityOffset + index] = weight;
  let eligible = row >= 0.0 && weight > 0.0 && weight >= parameters[parametersOffset + MINIMUM_CONFIDENCE];
  medianKeys[medianKeysOffset + index] = select(0xffffffffu, bitcast<u32>(row), eligible);
`;

const TREND_DECLARATIONS = /* wgsl */ `
override WIDTH: u32;
override HEIGHT: u32;
override TREND_RADIUS: u32;
const MISSING_ROW = 0xffffffffu;

fn globalTrend() -> u32 {
  var first = 0u;
  var end = WIDTH;
  for (var step = 0u; step < 32u && first < end; step++) {
    let middle = first + (end - first) / 2u;
    if (sortedKeys[sortedKeysOffset + middle] == MISSING_ROW) { end = middle; }
    else { first = middle + 1u; }
  }
  if (first == 0u) { return MISSING_ROW; }
  return sortedKeys[sortedKeysOffset + first / 2u];
}

fn localTrend(column: u32, row: f32) -> u32 {
  let first = column - min(column, TREND_RADIUS);
  let end = min(WIDTH, column + TREND_RADIUS + 1u);
  var count = 0u;
  var lower = MISSING_ROW;
  var upper = 0u;
  for (var neighbour = first; neighbour < end; neighbour++) {
    let key = medianKeys[medianKeysOffset + neighbour];
    if (key != MISSING_ROW) {
      count++;
      lower = min(lower, key);
      upper = max(upper, key);
    }
  }
  if (2u * count <= TREND_RADIUS) { return globalTrend(); }
  // The trend cannot attenuate the column when even the highest sample is within 5% of image height.
  if ((bitcast<f32>(upper) - row) / f32(HEIGHT) <= 0.05) { return upper; }
  for (var step = 0u; step < 32u && lower < upper; step++) {
    let pivot = lower + (upper - lower) / 2u;
    var noGreater = 0u;
    for (var neighbour = first; neighbour < end; neighbour++) {
      noGreater += u32(medianKeys[medianKeysOffset + neighbour] <= pivot);
    }
    if (noGreater > count / 2u) { upper = pivot; } else { lower = pivot + 1u; }
  }
  return lower;
}
`;

const WEIGH_TREND = /* wgsl */ `
  let offset = rawColumnsOffset + 2u * index;
  var row = rawColumns[offset];
  var weight = continuity[continuityOffset + index];
  let threshold = parameters[parametersOffset + MINIMUM_CONFIDENCE];
  if (row >= 0.0 && weight > 0.0 && weight >= threshold) {
    let trend = localTrend(index, row);
    if (trend != MISSING_ROW) {
      let rise = (bitcast<f32>(trend) - row) / f32(HEIGHT);
      weight *= 1.0 - smoothstep(0.05, 0.12, rise);
    }
  }
  if (row < 0.0 || weight <= 0.0 || weight < threshold) {
    row = -1.0;
    weight = 0.0;
  }
  filtered[filteredOffset + 2u * index] = row;
  filtered[filteredOffset + 2u * index + 1u] = weight;
`;

/** Rigi continuity, local and global trend weighting, and narrow-spike rejection. */
export function addImageSkylineColumnNodes<Parameters>(
  builder: ImageSkylineNodeBuilder<Parameters>,
  props: {
    id: string;
    width: number;
    height: number;
    rawColumns: GraphDataView<'float32'>;
    parameters: GraphDataView<'float32'>;
    state: GraphDataView<'uint32'>;
    output: Pick<GPUImageSkylineOutput, 'skylineRow' | 'confidence' | 'validity'>;
  }
): void {
  const {graph, kernel, nodes, bindFloat, bindUint} = builder;
  const {id, width, height, rawColumns, parameters, state, output} = props;
  const parameterBinding = bindFloat('parameters', parameters);
  const rawBinding = bindFloat('rawColumns', rawColumns);
  const runLevels = Math.ceil(Math.log2(width));
  const runViews = [
    createTransientView(graph, `${id}-runs-even`, 'uint32', 3 * width),
    ...(runLevels ? [createTransientView(graph, `${id}-runs-odd`, 'uint32', 3 * width)] : [])
  ];
  kernel('init-runs', {
    invocationCount: width,
    bindings: [rawBinding, bindUint('destination', runViews[0], true)],
    body: /* wgsl */ `
      let base = destinationOffset + 3u * index;
      destination[base] = index;
      destination[base + 1u] = index;
      destination[base + 2u] = bitcast<u32>(rawColumns[rawColumnsOffset + 2u * index]);
    `
  });
  for (let level = 0; level < runLevels; level++) {
    kernel(`join-runs-${level}`, {
      invocationCount: width,
      bindings: [
        rawBinding,
        bindUint('runs', runViews[level % 2]),
        bindUint('destination', runViews[1 - (level % 2)], true)
      ],
      declarations: RUN_DECLARATIONS,
      constants: {WIDTH: width, JUMP_TOLERANCE: Math.max(3, 0.012 * height)},
      body: JOIN_RUNS
    });
  }

  const continuity = createTransientView(graph, `${id}-continuity`, 'float32', width);
  const medianKeys = createTransientView(graph, `${id}-trend-keys`, 'uint32', width);
  kernel('weigh-runs', {
    invocationCount: width,
    bindings: [
      rawBinding,
      bindUint('runs', runViews[runLevels % 2]),
      parameterBinding,
      bindFloat('continuity', continuity, true),
      bindUint('medianKeys', medianKeys, true)
    ],
    declarations: SKYLINE_PARAMETER_WORDS + 'override WIDTH: u32; override HEIGHT: u32;',
    constants: {WIDTH: width, HEIGHT: height},
    body: WEIGH_RUNS
  });

  const sortedKeys = createTransientView(graph, `${id}-sorted-trend-keys`, 'uint32', width);
  const sortedPayload = createTransientView(graph, `${id}-sorted-trend-payload`, 'uint32', width);
  nodes.push(
    ...new GPUSort({
      id: `${id}-sort-trend`,
      keys: medianKeys,
      values: medianKeys,
      outputKeys: sortedKeys,
      outputValues: sortedPayload,
      algorithm: 'bitonic'
    }).getCommandNodes(graph)
  );

  const filtered = createTransientView(graph, `${id}-filtered-columns`, 'float32', 2 * width);
  kernel('weigh-trend', {
    invocationCount: width,
    bindings: [
      rawBinding,
      bindFloat('continuity', continuity),
      bindUint('medianKeys', medianKeys),
      bindUint('sortedKeys', sortedKeys),
      parameterBinding,
      bindFloat('filtered', filtered, true)
    ],
    declarations: SKYLINE_PARAMETER_WORDS + TREND_DECLARATIONS,
    constants: {
      WIDTH: width,
      HEIGHT: height,
      TREND_RADIUS: Math.min(MAXIMUM_MEDIAN_RADIUS, Math.round(0.1 * width))
    },
    body: WEIGH_TREND
  });

  const spikes = createTransientView(graph, `${id}-spikes`, 'uint32', width);
  // The spike median searches at least twice the maximum rejected run length on each side.
  const maximumSpikeWidth = Math.min(
    MAXIMUM_MEDIAN_RADIUS / 2,
    Math.max(2, Math.round(0.02 * width))
  );
  kernel('flag-spikes', {
    invocationCount: width,
    bindings: [bindFloat('rawColumns', filtered), bindUint('spikes', spikes, true)],
    declarations: SKYLINE_SPIKE_DECLARATIONS,
    constants: {
      WIDTH: width,
      MEDIAN_RADIUS: Math.min(
        MAXIMUM_MEDIAN_RADIUS,
        Math.max(2 * maximumSpikeWidth, Math.round(0.04 * width))
      ),
      MINIMUM_RISE: Math.max(3, 0.01 * height)
    },
    body: SKYLINE_FLAG_SPIKES
  });

  kernel('publish-columns', {
    invocationCount: width,
    bindings: [
      bindUint('state', state),
      bindFloat('rawColumns', filtered),
      bindUint('spikes', spikes),
      {name: 'skylineRow', view: output.skylineRow, type: 'u32', access: 'read_write'},
      bindFloat('confidence', output.confidence, true),
      ...(output.validity ? [bindUint('validity', output.validity, true)] : [])
    ],
    declarations:
      SKYLINE_FIT_STATE +
      /* wgsl */ `
      override WIDTH: u32;
      override MAXIMUM_SPIKE_WIDTH: u32;
    `,
    constants: {WIDTH: width, MAXIMUM_SPIKE_WIDTH: maximumSpikeWidth},
    body: /* wgsl */ `
      ${SKYLINE_REJECT_SPIKES}
      let row = rawColumns[rawColumnsOffset + 2u * index];
      let weight = rawColumns[rawColumnsOffset + 2u * index + 1u];
      let usable = state[stateOffset + INVALID_COUNT] == 0u && row >= 0.0 && !rejectedSpike;
      skylineRow[skylineRowOffset + index] = select(0x7fc00000u, bitcast<u32>(row), usable);
      confidence[confidenceOffset + index] = select(0.0, weight, usable);
      ${output.validity ? 'validity[validityOffset + index] = u32(usable);' : ''}
    `
  });
}
