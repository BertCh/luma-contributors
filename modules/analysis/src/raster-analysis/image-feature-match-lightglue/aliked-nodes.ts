// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import {GPUMatMul, GPUSort} from '@luma.gl/graph/gpu-primitives';
import {IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  alignedAlikedPosition,
  alikedNormalizeRow,
  sampleAlikedMap,
  SELU_WGSL,
  SIGMOID_WGSL
} from './aliked-kernels';
import type {LightGluePlan} from './gpu-image-feature-match-lightglue';
import {
  ALIKED_DESCRIPTOR_DIMENSIONS as DESCRIPTOR_DIMENSIONS,
  ALIKED_SAMPLE_POSITIONS,
  ALIKED_WEIGHTS
} from './image-feature-match-lightglue-parameters';
import {
  binding,
  type FloatView,
  type LightGlueCommands,
  type UIntView
} from './image-feature-match-lightglue-nodes';

type Tensor = {width: number; height: number; channels: number; view: FloatView};
export type AlikedFeatures = {
  coordinates: FloatView;
  descriptors: FloatView;
  validity: UIntView;
  invalidCount: UIntView;
};

const BRANCH_CHANNELS = 32;
const POOL_WORKGROUP_SIZE = 64;

export function extractAliked<Parameters>(
  commands: LightGlueCommands<Parameters>,
  side: 'first' | 'second',
  plan: LightGluePlan,
  parameterValidity: UIntView
): AlikedFeatures {
  const {graph, nodes, kernel, reduce, copy, gate, observe} = commands;
  const floats = (name: string, length: number) => commands.floats(`${side}-${name}`, length);
  const words = (name: string, length: number) => commands.words(`${side}-${name}`, length);
  const image = plan[side];
  const {width, height, paddedWidth, paddedHeight, left, top} = image;
  const pixels = width * height;
  const {keypointCount, parameters} = plan;
  const weightView = plan.weights.aliked;
  const destination = plan.output[side];
  const name = (stage: string) => `${side}-${stage}`;
  const tensor = (stage: string, width: number, height: number, channels: number): Tensor => ({
    width,
    height,
    channels,
    view: floats(stage, width * height * channels)
  });

  const pixelInvalid = words('invalid-pixels', pixels);
  const invalidCount = words('invalid-count', 1);
  const imageBindings = image.bands.flatMap((band, channel) => [
    binding(`band${channel}`, band.values),
    ...(band.validity ? [binding(`valid${channel}`, band.validity)] : [])
  ]);
  const checked = image.bands.map((band, channel) => {
    const value = `band${channel}[band${channel}Offset + index]`;
    return `(isFiniteValue(${value}) && ${value} >= 0.0 && ${value} <= 1.0${
      band.validity ? ` && valid${channel}[valid${channel}Offset + index] != 0u` : ''
    })`;
  });
  kernel(name('flag-invalid-pixels'), {
    invocationCount: pixels,
    bindings: [...imageBindings, binding('invalidOut', pixelInvalid, 'read_write')],
    declarations: IS_FINITE_VALUE_WGSL,
    body: `invalidOut[invalidOutOffset + index] = select(1u, 0u, ${checked.join(' && ')});`
  });
  reduce(name('invalid-pixel-count'), pixelInvalid, invalidCount, 'sum');
  const input = tensor('rgb', paddedWidth, paddedHeight, 3);
  kernel(name('replicate-pad'), {
    invocationCount: paddedWidth * paddedHeight,
    bindings: [
      ...image.bands.map((band, channel) => binding(`band${channel}`, band.values)),
      binding('invalidCount', invalidCount),
      binding('result', input.view, 'read_write')
    ],
    body: `
  let x = u32(clamp(i32(index % ${paddedWidth}u) - ${left}, 0, ${width - 1}));
  let y = u32(clamp(i32(index / ${paddedWidth}u) - ${top}, 0, ${height - 1}));
  let pixel = y * ${width}u + x;
  let base = resultOffset + index * 3u;
  if (invalidCount[invalidCountOffset] != 0u) {
    result[base] = 0.0; result[base + 1u] = 0.0; result[base + 2u] = 0.0;
    return;
  }
  ${[0, 1, 2]
    .map(channel => {
      const source = image.bands.length === 1 ? 0 : channel;
      return `result[base + ${channel}u] = band${source}[band${source}Offset + pixel];`;
    })
    .join('\n  ')}`
  });

  function convolution(
    stage: string,
    source: Tensor,
    activation = '',
    residual?: Tensor,
    offsets?: Tensor
  ) {
    const weight = ALIKED_WEIGHTS.get(`${stage}.w`);
    const bias = ALIKED_WEIGHTS.entries.get(`${stage}.b`);
    const [channels, inputChannels, filter] = weight.shape;
    const pad = Math.floor(filter / 2);
    const result = tensor(stage, source.width, source.height, channels);
    const limit = Math.max(source.width, source.height) / 4;
    const declarations = [sampleAlikedMap('source', source), SELU_WGSL, SIGMOID_WGSL].join('\n');
    kernel(name(stage), {
      invocationCount: result.view.length,
      bindings: [
        binding('source', source.view),
        binding('weight', weightView),
        ...(residual ? [binding('residual', residual.view)] : []),
        ...(offsets ? [binding('offsets', offsets.view)] : []),
        binding('result', result.view, 'read_write')
      ],
      declarations,
      body: `
  let pixel = index / ${channels}u;
  let outputChannel = index % ${channels}u;
  let point = vec2i(i32(pixel % ${source.width}u), i32(pixel / ${source.width}u));
  var value = ${bias ? `weight[weightOffset + ${bias.offset}u + outputChannel]` : '0.0'};
  for (var position = 0u; position < ${filter ** 2}u; position++) {
    let field = point + vec2i(i32(position % ${filter}u) - ${pad}, i32(position / ${filter}u) - ${pad});
    ${
      offsets
        ? `
    let offsetBase = offsetsOffset + pixel * 18u + position * 2u;
    let offset = clamp(vec2f(offsets[offsetBase + 1u], offsets[offsetBase]),
      vec2f(-${limit.toFixed(2)}), vec2f(${limit.toFixed(2)}));
    let warped = vec2f(field) + offset;`
        : ''
    }
    for (var channel = 0u; channel < ${inputChannels}u; channel++) {
      let coefficient = weight[weightOffset + ${weight.offset}u + (outputChannel * ${inputChannels}u + channel) * ${filter ** 2}u + position];
      value += coefficient * ${offsets ? 'sample_source(warped, channel)' : 'load_source(field, channel)'};
    }
  }
  ${residual ? 'value += residual[residualOffset + index];' : ''}
  result[resultOffset + index] = ${activation ? `${activation}(value)` : 'value'};`
    });
    if (offsets) observe(name(`${stage}-deformed`), result.view);
    return result;
  }
  function pool(stage: string, source: Tensor, stride: number) {
    const {channels} = source;
    const result = tensor(stage, source.width / stride, source.height / stride, channels);
    kernel(name(stage), {
      invocationCount: result.view.length,
      bindings: [binding('source', source.view), binding('result', result.view, 'read_write')],
      body: `
  let pixel = index / ${channels}u;
  let channel = index % ${channels}u;
  let base = ((pixel / ${result.width}u) * ${source.width}u + pixel % ${result.width}u) * ${stride}u;
  var value = 0.0;
  for (var y = 0u; y < ${stride}u; y++) {
    for (var x = 0u; x < ${stride}u; x++) {
      value += source[sourceOffset + (base + y * ${source.width}u + x) * ${channels}u + channel];
    }
  }
  result[resultOffset + index] = value / ${stride ** 2}.0;`
    });
    return result;
  }
  const first = convolution('block1.conv2', convolution('block1.conv1', input, 'selu'), 'selu');
  const encoder = [first];
  for (const [index, stride] of [2, 4, 4].entries()) {
    const block = `block${index + 2}`;
    const pooled = pool(`${block}-average`, encoder[index], stride);
    const shortcut = convolution(`${block}.down`, pooled);
    function blockConvolution(stage: string, source: Tensor, residual?: Tensor) {
      const offsets = index === 0 ? undefined : convolution(`${stage}.offset`, source);
      return convolution(stage, source, 'selu', residual, offsets);
    }
    encoder.push(
      blockConvolution(`${block}.conv2`, blockConvolution(`${block}.conv1`, pooled), shortcut)
    );
  }
  const branches = encoder.map((source, index) => {
    const branch = convolution(`agg${index + 1}`, source, 'selu');
    observe(name(`branch-${index}`), branch.view);
    return branch;
  });
  const contributions = branches.map((source, index) =>
    convolution(`score.in${index + 1}`, source)
  );
  const scoreSum = tensor('score-sum', paddedWidth, paddedHeight, 8);
  kernel(name('score-align-and-sum'), {
    invocationCount: scoreSum.view.length,
    bindings: [
      ...contributions.map((map, index) => binding(`branch${index}`, map.view)),
      binding('result', scoreSum.view, 'read_write')
    ],
    declarations: [
      SELU_WGSL,
      ...contributions.map((map, index) => sampleAlikedMap(`branch${index}`, map))
    ].join('\n'),
    body: `
  let pixel = index / 8u;
  let point = vec2f(f32(pixel % ${paddedWidth}u), f32(pixel / ${paddedWidth}u));
  let channel = index % 8u;
  result[resultOffset + index] = selu(${contributions
    .map(
      (map, index) =>
        `sample_branch${index}(${alignedAlikedPosition('point', map, paddedWidth, paddedHeight)}, channel)`
    )
    .join(' + ')});`
  });
  const scorePadded = convolution(
    'score.c3',
    convolution('score.c2', convolution('score.c1', scoreSum, 'selu'), 'selu'),
    'sigmoid'
  );
  const score = tensor('score', width, height, 1);
  kernel(name('crop-score'), {
    invocationCount: pixels,
    bindings: [binding('source', scorePadded.view), binding('result', score.view, 'read_write')],
    body: `result[resultOffset + index] = source[sourceOffset + (index / ${width}u + ${top}u) * ${paddedWidth}u + index % ${width}u + ${left}u];`
  });
  observe(name('score'), score.view);

  const forNeighbors = (body: string) => `
  let center = vec2i(i32(index % ${width}u), i32(index / ${width}u));
  for (var dy = -2; dy <= 2; dy++) {
    for (var dx = -2; dx <= 2; dx++) {
      let point = center + vec2i(dx, dy);
      if (any(point < vec2i(0)) || any(point >= vec2i(${width}, ${height}))) { continue; }
      let neighbor = u32(point.y) * ${width}u + u32(point.x);
      ${body}
    }
  }`;
  function maxima(stage: string, values: FloatView, previous?: UIntView, suppression?: UIntView) {
    const flags = words(stage, pixels);
    kernel(name(stage), {
      invocationCount: pixels,
      bindings: [
        binding('values', values),
        ...(previous && suppression
          ? [binding('previous', previous), binding('suppression', suppression)]
          : []),
        binding('flags', flags, 'read_write')
      ],
      body: `
  let value = values[valuesOffset + index];
  var best = value;
  ${forNeighbors('best = max(best, values[valuesOffset + neighbor]);')}
  flags[flagsOffset + index] = ${
    previous && suppression
      ? 'previous[previousOffset + index] | select(0u, 1u, value == best && suppression[suppressionOffset + index] == 0u)'
      : 'select(0u, 1u, value == best)'
  };`
    });
    return flags;
  }
  let maximaFlags = maxima('nms-initial', score.view);
  for (let round = 0; round < 2; round++) {
    const suppression = words(`nms-suppression-${round}`, pixels);
    const remaining = floats(`nms-remaining-${round}`, pixels);
    kernel(name(`nms-suppress-${round}`), {
      invocationCount: pixels,
      bindings: [
        binding('values', score.view),
        binding('maxima', maximaFlags),
        binding('suppression', suppression, 'read_write'),
        binding('remaining', remaining, 'read_write')
      ],
      body: `
  var suppressed = 0u;
  ${forNeighbors('suppressed |= maxima[maximaOffset + neighbor];')}
  suppression[suppressionOffset + index] = suppressed;
  remaining[remainingOffset + index] = select(values[valuesOffset + index], 0.0, suppressed != 0u);`
    });
    maximaFlags = maxima(`nms-maxima-${round}`, remaining, maximaFlags, suppression);
  }

  const keys = words('detector-keys', pixels);
  const rows = words('detector-rows', pixels);
  const eligible = floats('detector-nms', pixels);
  const eligibleRows = words('eligible-rows', pixels);
  kernel(name('score-border'), {
    invocationCount: pixels,
    bindings: [
      binding('score', score.view),
      binding('maxima', maximaFlags),
      binding('invalidCount', invalidCount),
      binding('parameterValid', parameterValidity),
      binding('eligible', eligible, 'read_write'),
      binding('eligibleRows', eligibleRows, 'read_write'),
      binding('keys', keys, 'read_write'),
      binding('rows', rows, 'read_write')
    ],
    declarations: IS_FINITE_VALUE_WGSL,
    body: `
  let x = index % ${width}u;
  let y = index / ${width}u;
  let inside = x >= 2u && x < ${width - 2}u && y >= 2u && y < ${height - 2}u;
  let confidence = score[scoreOffset + index];
  let candidate = inside && invalidCount[invalidCountOffset] == 0u &&
    parameterValid[parameterValidOffset] != 0u && maxima[maximaOffset + index] != 0u &&
    isFiniteValue(confidence) && confidence > 0.0;
  let value = select(0.0, confidence, candidate);
  eligible[eligibleOffset + index] = value;
  eligibleRows[eligibleRowsOffset + index] = select(0u, 1u, candidate);
  keys[keysOffset + index] = bitcast<u32>(value);
  rows[rowsOffset + index] = index;`
  });
  observe(name('nms'), eligible);
  const sortedKeys = words('sorted-keys', pixels);
  const sortedRows = words('sorted-rows', pixels);
  nodes.push(
    ...new GPUSort({
      id: `${plan.id}-${name('sort')}`,
      keys,
      values: rows,
      outputKeys: sortedKeys,
      outputValues: sortedRows,
      direction: 'descending',
      algorithm: 'bitonic'
    }).getCommandNodes(graph)
  );
  // Summing deviations from one pixel gives a constant map an exact zero mean deviation.
  const deviations = floats('score-deviations', pixels);
  kernel(name('center-scores'), {
    invocationCount: pixels,
    bindings: [binding('score', score.view), binding('deviations', deviations, 'read_write')],
    body: 'deviations[deviationsOffset + index] = score[scoreOffset + index] - score[scoreOffset];'
  });
  const sum = floats('score-deviation-sum', 1);
  reduce(name('score-sum-reduce'), deviations, sum, 'sum');
  const accepted = words('accepted', pixels);
  kernel(name('detect-threshold'), {
    invocationCount: pixels,
    bindings: [
      binding('sumIn', sum),
      binding('parameters', parameters),
      binding('sorted', sortedKeys),
      binding('sortedRows', sortedRows),
      binding('eligibleRows', eligibleRows),
      binding('deviations', deviations),
      binding('accepted', accepted, 'read_write')
    ],
    body: `
  let threshold = parameters[parametersOffset];
  let originalRow = sortedRows[sortedRowsOffset + index];
  let meanDeviation = sumIn[sumInOffset] / ${pixels}.0;
  let aboveCutoff = select(
    deviations[deviationsOffset + originalRow] > meanDeviation,
    bitcast<f32>(sorted[sortedOffset + index]) > threshold,
    bitcast<f32>(sorted[sortedOffset]) > threshold);
  accepted[acceptedOffset + index] = select(0u, 1u, eligibleRows[eligibleRowsOffset + originalRow] != 0u && aboveCutoff);`
  });
  const required = words('required', 1);
  const count = words('count', 1);
  reduce(name('accepted-count'), accepted, required, 'sum');
  kernel(name('clamp-count'), {
    invocationCount: 1,
    bindings: [binding('required', required), binding('count', count, 'read_write')],
    body: `count[countOffset] = min(required[requiredOffset], ${keypointCount}u);`
  });
  copy(name('output-required-count'), required, destination.status.requiredCount);
  copy(name('output-count'), count, destination.status.count);
  copy(name('output-invalid-count'), invalidCount, destination.status.invalidCount);
  kernel(name('output-detection-overflow'), {
    invocationCount: 1,
    bindings: [
      binding('required', required),
      binding('overflow', destination.status.overflow, 'read_write')
    ],
    body: `overflow[overflowOffset] = select(0u, 1u, required[requiredOffset] > ${keypointCount}u);`
  });

  function featureGate(stage: string, lanes: number, perRow: number) {
    return gate(name(stage), count, 0, keypointCount, perRow, lanes);
  }
  const coordinates = floats('coordinates', keypointCount * 2);
  const scores = floats('keypoint-scores', keypointCount);
  kernel(name('dkd-refine'), {
    ...featureGate('dkd-gate', POOL_WORKGROUP_SIZE, 1),
    invocationCount: keypointCount,
    workgroupSize: POOL_WORKGROUP_SIZE,
    bindings: [
      binding('sorted', sortedRows),
      binding('count', count),
      binding('score', score.view),
      binding('coordinates', coordinates, 'read_write'),
      binding('scores', scores, 'read_write')
    ],
    declarations: sampleAlikedMap('score', score),
    body: `
  if (index >= count[countOffset]) { return; }
  let pixel = sorted[sortedOffset + index];
  let center = vec2i(i32(pixel % ${width}u), i32(pixel / ${width}u));
  var best = 0.0;
  for (var y = -2; y <= 2; y++) {
    for (var x = -2; x <= 2; x++) {
      best = max(best, load_score(center + vec2i(x, y), 0u));
    }
  }
  var sum = 0.0;
  var moment = vec2f(0.0);
  for (var y = -2; y <= 2; y++) {
    for (var x = -2; x <= 2; x++) {
      let point = vec2i(x, y);
      let weight = exp((load_score(center + point, 0u) - best) / 0.1);
      moment += weight * vec2f(point);
      sum += weight;
    }
  }
  let refined = vec2f(center) + moment / sum;
  coordinates[coordinatesOffset + index * 2u] = refined.x;
  coordinates[coordinatesOffset + index * 2u + 1u] = refined.y;
  scores[scoresOffset + index] = sample_score(refined, 0u);`
  });

  const dimensions = DESCRIPTOR_DIMENSIONS;
  const positions = ALIKED_SAMPLE_POSITIONS;
  const branchBindings = branches.map((branch, index) => binding(`branch${index}`, branch.view));
  const branchDeclarations = branches.map((branch, index) =>
    sampleAlikedMap(`branch${index}`, branch)
  );
  function gatherNormalized(stage: string, samples: number, offsets?: FloatView) {
    const result = floats(stage, keypointCount * samples * dimensions);
    const position = offsets
      ? `
  let sample = group % ${positions * 4}u;
  let position = sample / 4u;
  let part = sample % 4u;
  let offset = offsetsOffset + row * ${positions * 2}u + position;
  let limit = ${(Math.max(width, height) / 4).toFixed(2)};
  let displacement = clamp(vec2f(offsets[offset], offsets[offset + ${positions}u]), vec2f(-limit), vec2f(limit));
  let corner = vec2i(floor(keypoint + displacement)) + vec2i(i32(part % 2u), i32(part / 2u));`
      : `
  let patchPosition = group % 9u;
  let base = clamp(vec2i(floor(keypoint)) - vec2i(1), vec2i(0), vec2i(${width - 4}, ${height - 4}));
  let corner = base + vec2i(i32(patchPosition % 3u), i32(patchPosition / 3u));`;
    kernel(name(stage), {
      ...featureGate(`${stage}-gate`, dimensions, samples * dimensions),
      invocationCount: result.length,
      workgroupSize: dimensions,
      guardIndex: false,
      bindings: [
        ...branchBindings,
        binding('coordinates', coordinates),
        binding('count', count),
        ...(offsets ? [binding('offsets', offsets)] : []),
        binding('result', result, 'read_write')
      ],
      declarations: [...branchDeclarations, alikedNormalizeRow(dimensions)].join('\n'),
      body: `
  let group = index / ${dimensions}u;
  let lane = index % ${dimensions}u;
  let row = group / ${samples}u;
  var value = 0.0;
  if (row < count[countOffset]) {
    let keypoint = vec2f(coordinates[coordinatesOffset + row * 2u], coordinates[coordinatesOffset + row * 2u + 1u]);
    ${position}
    if (all(corner >= vec2i(0)) && all(corner < vec2i(${width}, ${height}))) {
      let point = vec2f(corner + vec2i(${left}, ${top}));
      let channel = lane % ${BRANCH_CHANNELS}u;
      switch lane / ${BRANCH_CHANNELS}u {
        ${branches
          .map(
            (map, index) =>
              `case ${index}u: { value = sample_branch${index}(${alignedAlikedPosition('point', map, paddedWidth, paddedHeight)}, channel); }`
          )
          .join('\n')}
        default: {}
      }
    }
  }
  let normalized = normalizeAliked(value, lane);
  if (row < count[countOffset]) { result[resultOffset + index] = normalized.value; }`
    });
    return result;
  }

  const patches = gatherNormalized('sddh-patches', 9);
  const patchProjection = floats('sddh-patch-projection', keypointCount * 32);
  const offsets = floats('sddh-offsets', keypointCount * 32);
  for (const [stage, source, result, filter, channels] of [
    ['desc.offset1', patches, patchProjection, 9, dimensions],
    ['desc.offset2', patchProjection, offsets, 1, 32]
  ] as const) {
    const weight = ALIKED_WEIGHTS.get(`${stage}.w`);
    const bias = ALIKED_WEIGHTS.get(`${stage}.b`);
    kernel(name(stage), {
      ...featureGate(`${stage}-gate`, POOL_WORKGROUP_SIZE, 32),
      invocationCount: result.length,
      workgroupSize: POOL_WORKGROUP_SIZE,
      bindings: [
        binding('source', source),
        binding('count', count),
        binding('weights', weightView),
        binding('result', result, 'read_write')
      ],
      declarations: SELU_WGSL,
      body: `
  let row = index / 32u;
  if (row >= count[countOffset]) { return; }
  let outputChannel = index % 32u;
  var value = weights[weightsOffset + ${bias.offset}u + outputChannel];
  for (var position = 0u; position < ${filter}u; position++) {
    for (var channel = 0u; channel < ${channels}u; channel++) {
      let weightIndex = (outputChannel * ${channels}u + channel) * ${filter}u + position;
      value += weights[weightsOffset + ${weight.offset}u + weightIndex] *
        source[sourceOffset + (row * ${filter}u + position) * ${channels}u + channel];
    }
  }
  result[resultOffset + index] = ${filter === 9 ? 'selu(value)' : 'value'};`
    });
  }
  observe(name('offsets'), offsets);
  const corners = gatherNormalized('sddh-corners', positions * 4, offsets);
  const samples = floats('sddh-samples', keypointCount * positions * dimensions);
  kernel(name('sddh-blend'), {
    ...featureGate('sddh-blend-gate', POOL_WORKGROUP_SIZE, positions * dimensions),
    invocationCount: samples.length,
    workgroupSize: POOL_WORKGROUP_SIZE,
    bindings: [
      binding('corners', corners),
      binding('offsets', offsets),
      binding('coordinates', coordinates),
      binding('count', count),
      binding('result', samples, 'read_write')
    ],
    body: `
  let sample = index / ${dimensions}u;
  let row = sample / ${positions}u;
  if (row >= count[countOffset]) { return; }
  let position = sample % ${positions}u;
  let offset = offsetsOffset + row * ${positions * 2}u + position;
  let limit = ${(Math.max(width, height) / 4).toFixed(2)};
  let displacement = clamp(vec2f(offsets[offset], offsets[offset + ${positions}u]), vec2f(-limit), vec2f(limit));
  let coordinate = vec2f(coordinates[coordinatesOffset + row * 2u], coordinates[coordinatesOffset + row * 2u + 1u]);
  let fraction = fract(coordinate + displacement);
  let base = cornersOffset + sample * ${4 * dimensions}u + index % ${dimensions}u;
  let upper = mix(corners[base], corners[base + ${dimensions}u], fraction.x);
  let lower = mix(corners[base + ${2 * dimensions}u], corners[base + ${3 * dimensions}u], fraction.x);
  result[resultOffset + index] = mix(upper, lower, fraction.y);`
  });
  const transformed = floats('sddh-transformed-samples', samples.length);
  const sampleWeight = ALIKED_WEIGHTS.get('desc.sf.w');
  kernel(name('sddh-transform'), {
    invocationCount: samples.length,
    bindings: [
      binding('samples', samples),
      binding('weights', weightView),
      binding('count', count),
      binding('result', transformed, 'read_write')
    ],
    declarations: SELU_WGSL,
    body: `
  let row = index / ${dimensions * positions}u;
  if (row >= count[countOffset]) { result[resultOffset + index] = 0.0; return; }
  let base = (index / ${dimensions}u) * ${dimensions}u;
  let weightBase = weightsOffset + ${sampleWeight.offset}u + (index % ${dimensions}u) * ${dimensions}u;
  var value = 0.0;
  for (var channel = 0u; channel < ${dimensions}u; channel++) {
    value += samples[samplesOffset + base + channel] * weights[weightBase + channel];
  }
  result[resultOffset + index] = selu(value);`
  });
  const aggregate = ALIKED_WEIGHTS.get('desc.agg.w');
  const descriptorWeight = graph.createDataView(weightView.buffer, {
    format: 'float32',
    length: aggregate.length,
    byteOffset: weightView.byteOffset + aggregate.offset * 4
  });
  const raw = floats('raw-descriptors', keypointCount * dimensions);
  nodes.push(
    ...new GPUMatMul({
      id: `${plan.id}-${name('sddh-aggregate')}`,
      left: transformed,
      right: descriptorWeight,
      output: raw,
      m: keypointCount,
      k: dimensions * positions,
      n: dimensions
    }).getCommandNodes(graph)
  );
  const descriptors = floats('descriptors', raw.length);
  const validity = words('validity', keypointCount);
  kernel(name('normalize-descriptors'), {
    invocationCount: descriptors.length,
    workgroupSize: dimensions,
    guardIndex: false,
    bindings: [
      binding('source', raw),
      binding('count', count),
      binding('result', descriptors, 'read_write'),
      binding('validity', validity, 'read_write')
    ],
    declarations: alikedNormalizeRow(dimensions),
    body: `
  let row = index / ${dimensions}u;
  let lane = index % ${dimensions}u;
  let value = select(0.0, source[sourceOffset + min(index, INVOCATION_COUNT - 1u)], row < count[countOffset]);
  let normalized = normalizeAliked(value, lane);
  let valid = row < count[countOffset] && normalized.valid;
  if (index < INVOCATION_COUNT) {
    if (lane == 0u) { validity[validityOffset + row] = select(0u, 1u, valid); }
    result[resultOffset + index] = select(0.0, normalized.value, valid);
  }`
  });
  // The caller's columns can occupy nonoverlapping ranges of the same buffer.
  for (const [label, source, target] of [
    ['coordinates', coordinates, destination.coordinates],
    ['scores', scores, destination.scores]
  ] as const) {
    const stride = label === 'coordinates' ? 2 : 1;
    kernel(name(`output-${label}`), {
      invocationCount: target.length,
      bindings: [
        binding('source', source),
        binding('count', count),
        binding('destination', target, 'read_write')
      ],
      body: `if (index / ${stride}u < count[countOffset]) {
    destination[destinationOffset + index] = source[sourceOffset + index];
  }`
    });
  }
  copy(name('output-validity'), validity, destination.validity);
  copy(name('output-descriptors'), descriptors, destination.descriptors);
  return {coordinates, descriptors, validity, invalidCount};
}
