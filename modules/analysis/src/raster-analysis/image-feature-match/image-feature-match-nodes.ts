// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  GPUCompaction,
  GPUReduction,
  GPUSort,
  type GraphDataView,
  type GPUCommandGraph,
  type GPUCommandNode
} from '@luma.gl/graph/gpu-core';
import {GPUSimilaritySearch} from '@luma.gl/graph/gpu-vector-search';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding,
  validateGPUStorageBindingByteLength,
  validateRequirement
} from '@luma-contributors/analysis/analysis-core';
import {captureGraphCommandNodes} from '../../analysis-core/kernels/gpu-contributor-utils';
import type {WGSLKernelProps} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {GET_QUIET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {createXFeatAffineNodes} from './image-feature-match-affine';
import type {
  GPUImageFeatureMatchKeypoints,
  ImageInput,
  resolveImageFeatureMatchProps
} from './gpu-image-feature-match';
import {
  getXFeatBilinearSampler,
  getXFeatCandidateBody,
  getXFeatConvolutionConstants,
  getXFeatGatherBody,
  getXFeatResizeCoordinates,
  getXFeatSoftmaxBody,
  XFEAT_CONVOLUTION_BODY,
  XFEAT_CONVOLUTION_DECLARATIONS,
  XFEAT_DENSE_NORMALIZATION_BODY,
  type XFeatTensorShape
} from './image-feature-match-kernels';
import {type XFeatConvolution, XFEAT_DESCRIPTOR_DIMENSIONS} from './image-feature-match-parameters';

const OPERATION = 'GPUImageFeatureMatch';
const binding = getWGSLKernelBinding;
type Plan = ReturnType<typeof resolveImageFeatureMatchProps>;
type FloatView = GraphDataView<'float32'>;
type Tensor = XFeatTensorShape & {view: FloatView};
type DeclareXFeatKernel<Parameters> = (
  name: string,
  props: Omit<WGSLKernelProps<Parameters>, 'id' | 'operation'>
) => void;

export type XFeatStage =
  | 'normalized'
  | 'residual'
  | 'block2'
  | 'block3'
  | 'block4'
  | 'block5'
  | 'pyramid'
  | 'descriptors'
  | 'reliability'
  | 'logits'
  | 'heatmap'
  | 'unit-descriptors';

/** The observer exposes intermediate tensors to the independent GPU/CPU comparison. @internal */
export function createImageFeatureMatchNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  plan: Plan,
  observe?: (
    image: 'first' | 'second',
    stage: XFeatStage,
    view: FloatView
  ) => readonly GPUCommandNode<Parameters>[]
): readonly GPUCommandNode<Parameters>[] {
  const {id, architecture, weights, parameters, keypointCount, output} = plan;
  validateRequirement(
    id,
    graph === plan.graph,
    'input and output views must belong to the target graph'
  );
  // Construction validates each port and scratch binding. Check the captured maximum against
  // the graph's active device limit before declaring resources.
  validateGPUStorageBindingByteLength(
    graph.device,
    id,
    'largest planned storage binding',
    plan.largestStorageBindingByteLength,
    'use smaller images, fewer keypoints or additional weight shards'
  );
  const nodes: GPUCommandNode<Parameters>[] = [];
  const kernel: DeclareXFeatKernel<Parameters> = (name, props) => {
    nodes.push(createWGSLKernelNode(graph, {id: `${id}-${name}`, operation: OPERATION, ...props}));
  };
  const transient = <Format extends 'float32' | 'uint32'>(
    name: string,
    format: Format,
    length: number
  ) => createTransientView(graph, `${id}-${name}`, format, length);
  const floats = (name: string, length: number) => transient(name, 'float32', length);
  const words = (name: string, length: number) => transient(name, 'uint32', length);
  const tensor = (name: string, width: number, height: number, channels = 1): Tensor => ({
    width,
    height,
    channels,
    view: floats(name, width * height * channels)
  });
  function reduce<Format extends 'float32' | 'uint32'>(
    name: string,
    source: GraphDataView<Format>,
    destination: GraphDataView<Format>
  ) {
    nodes.push(
      ...new GPUReduction({
        id: `${id}-${name}`,
        input: source,
        output: destination,
        operation: 'sum'
      }).getCommandNodes(graph)
    );
  }
  function copyScalar(
    name: string,
    source: GraphDataView<'uint32'>,
    destination: GraphDataView<'uint32'>
  ) {
    kernel(name, {
      bindings: [binding('source', source), binding('destination', destination, 'read_write')],
      invocationCount: 1,
      body: 'destination[destinationOffset] = source[sourceOffset];'
    });
  }
  function resize(name: string, source: Tensor, destination: Tensor) {
    kernel(name, {
      bindings: [
        binding('source', source.view),
        binding('destination', destination.view, 'read_write')
      ],
      invocationCount: destination.view.length,
      declarations: getXFeatBilinearSampler('source', source, 'clamp'),
      body: `
let position = vec2<u32>(index % ${destination.width}u, index / ${destination.width}u);
destination[destinationOffset + index] = sample_source(${getXFeatResizeCoordinates(source, destination)}, 0u);`
    });
  }
  function convolve(prefix: string, source: Tensor, layer: XFeatConvolution) {
    const name = `${prefix}-${layer.name}`;
    const destination = tensor(
      name,
      source.width / layer.stride,
      source.height / layer.stride,
      layer.outputChannels
    );
    const layout = weights.layers[layer.name];
    kernel(name, {
      bindings: [
        binding('source', source.view),
        binding('weights', weights.shards[layout.shard]),
        binding('destination', destination.view, 'read_write')
      ],
      invocationCount: destination.view.length,
      declarations: XFEAT_CONVOLUTION_DECLARATIONS,
      constants: getXFeatConvolutionConstants(source, destination, layer, layout.offset),
      body: XFEAT_CONVOLUTION_BODY
    });
    return destination;
  }
  function infer(
    prefix: 'first' | 'second',
    image: ImageInput,
    destination: GPUImageFeatureMatchKeypoints
  ) {
    const {width, height, sourceWidth, sourceHeight, bands} = image;
    const pixels = width * height;
    const cellWidth = width / 8;
    const cellHeight = height / 8;
    const cellPixels = cellWidth * cellHeight;
    const step = (name: string, props: ParametersOfKernel) => kernel(`${prefix}-${name}`, props);
    type ParametersOfKernel = Omit<WGSLKernelProps<Parameters>, 'id' | 'operation'>;
    function record(stage: XFeatStage, view: FloatView) {
      if (observe) nodes.push(...observe(prefix, stage, view));
    }
    const grey = tensor(`${prefix}-grey`, sourceWidth, sourceHeight);
    const invalid = words(`${prefix}-invalid-flags`, grey.view.length);
    const invalidCount = destination.status.invalidCount ?? words(`${prefix}-invalid-count`, 1);
    const sampleNames = bands.map((_, index) => `band${index}`);
    const masks = bands.flatMap(({validity}, index) =>
      validity ? [binding(`mask${index}`, validity)] : []
    );
    step('grayscale', {
      bindings: [
        ...bands.map(({values}, index) => binding(sampleNames[index], values)),
        ...masks,
        binding('grey', grey.view, 'read_write'),
        binding('invalid', invalid, 'read_write')
      ],
      invocationCount: grey.view.length,
      declarations: IS_FINITE_VALUE_WGSL,
      body: `
${sampleNames.map((name, index) => `let sample${index} = ${name}[${name}Offset + index];`).join('\n')}
let accepted = ${bands
        .flatMap(({validity}, index) => [
          `(isFiniteValue(sample${index}) && sample${index} >= 0.0 && sample${index} <= 1.0)`,
          ...(validity ? [`mask${index}[mask${index}Offset + index] != 0u`] : [])
        ])
        .join(' && ')};
invalid[invalidOffset + index] = select(1u, 0u, accepted);
grey[greyOffset + index] = select(0.0,
  (${bands.map((_, index) => `sample${index}`).join(' + ')}) / ${bands.length}.0, accepted);`
    });
    reduce(`${prefix}-reduce-invalid`, invalid, invalidCount);

    let intensity = grey;
    if (width !== sourceWidth || height !== sourceHeight) {
      intensity = tensor(`${prefix}-resized`, width, height);
      resize(`${prefix}-resize`, grey, intensity);
    }
    const intensitySum = floats(`${prefix}-intensity-sum`, 1);
    const deviations = floats(`${prefix}-deviations`, pixels);
    const deviationSum = floats(`${prefix}-deviation-sum`, 1);
    const normalized = tensor(`${prefix}-normalized`, width, height);
    reduce(`${prefix}-sum-intensity`, intensity.view, intensitySum);
    const centered = `let centered = source[sourceOffset + index] - total[totalOffset] / ${pixels}.0;`;
    step('square-deviations', {
      bindings: [
        binding('source', intensity.view),
        binding('total', intensitySum),
        binding('deviations', deviations, 'read_write')
      ],
      invocationCount: pixels,
      body: `${centered} deviations[deviationsOffset + index] = centered * centered;`
    });
    reduce(`${prefix}-sum-deviations`, deviations, deviationSum);
    step('instance-normalization', {
      bindings: [
        binding('source', intensity.view),
        binding('total', intensitySum),
        binding('variance', deviationSum),
        binding('destination', normalized.view, 'read_write')
      ],
      invocationCount: pixels,
      body: `${centered} destination[destinationOffset + index] = centered * inverseSqrt(variance[varianceOffset] / ${pixels}.0 + 1e-5);`
    });
    record('normalized', normalized.view);

    const pooled = tensor(`${prefix}-pooled`, width / 4, height / 4);
    step('pool-skip', {
      bindings: [
        binding('source', normalized.view),
        binding('destination', pooled.view, 'read_write')
      ],
      invocationCount: pooled.view.length,
      body: `
let anchor = (index / ${pooled.width}u) * 4u * ${width}u + (index % ${pooled.width}u) * 4u;
var total = 0.0;
for (var row = 0u; row < 4u; row++) {
  for (var column = 0u; column < 4u; column++) {
    total += source[sourceOffset + anchor + row * ${width}u + column];
  }
}
destination[destinationOffset + index] = total / 16.0;`
    });
    const runBlock = (source: Tensor, layers: readonly XFeatConvolution[]) =>
      layers.reduce((last, layer) => convolve(prefix, last, layer), source);
    const skip = convolve(prefix, pooled, architecture.skip);
    const firstBlock = runBlock(normalized, architecture.block1);
    const residual = tensor(`${prefix}-residual`, skip.width, skip.height, skip.channels);
    step('add-skip', {
      bindings: [
        binding('source', firstBlock.view),
        binding('skip', skip.view),
        binding('destination', residual.view, 'read_write')
      ],
      invocationCount: residual.view.length,
      body: 'destination[destinationOffset + index] = source[sourceOffset + index] + skip[skipOffset + index];'
    });
    record('residual', residual.view);
    const secondBlock = runBlock(residual, architecture.block2);
    const thirdBlock = runBlock(secondBlock, architecture.block3);
    const fourthBlock = runBlock(thirdBlock, architecture.block4);
    const fifthBlock = runBlock(fourthBlock, architecture.block5);
    record('block2', secondBlock.view);
    record('block3', thirdBlock.view);
    record('block4', fourthBlock.view);
    record('block5', fifthBlock.view);
    const pyramid = tensor(`${prefix}-pyramid`, cellWidth, cellHeight, thirdBlock.channels);
    step('add-pyramid', {
      bindings: [
        binding('fine', thirdBlock.view),
        binding('middle', fourthBlock.view),
        binding('coarse', fifthBlock.view),
        binding('destination', pyramid.view, 'read_write')
      ],
      invocationCount: pyramid.view.length,
      declarations:
        getXFeatBilinearSampler('middle', fourthBlock, 'clamp') +
        getXFeatBilinearSampler('coarse', fifthBlock, 'clamp'),
      body: `
let channel = index % ${pyramid.channels}u;
let pixel = index / ${pyramid.channels}u;
let position = vec2<u32>(pixel % ${cellWidth}u, pixel / ${cellWidth}u);
destination[destinationOffset + index] = fine[fineOffset + index] +
  sample_middle(${getXFeatResizeCoordinates(fourthBlock, pyramid)}, channel) +
  sample_coarse(${getXFeatResizeCoordinates(fifthBlock, pyramid)}, channel);`
    });
    record('pyramid', pyramid.view);
    const descriptors = runBlock(pyramid, architecture.fusion);
    const reliability = runBlock(descriptors, architecture.reliability);
    record('descriptors', descriptors.view);
    record('reliability', reliability.view);

    const unfolded = tensor(`${prefix}-unfolded`, cellWidth, cellHeight, 64);
    step('unfold-cells', {
      bindings: [
        binding('source', normalized.view),
        binding('destination', unfolded.view, 'read_write')
      ],
      invocationCount: unfolded.view.length,
      body: `
let cell = index / 64u;
let channel = index % 64u;
let column = (cell % ${cellWidth}u) * 8u + channel % 8u;
let row = (cell / ${cellWidth}u) * 8u + channel / 8u;
destination[destinationOffset + index] = source[sourceOffset + row * ${width}u + column];`
    });
    const logits = runBlock(unfolded, architecture.keypoints);
    record('logits', logits.view);
    const heatmap = floats(`${prefix}-heatmap`, pixels);
    step('spatial-softmax', {
      bindings: [binding('logits', logits.view), binding('heatmap', heatmap, 'read_write')],
      invocationCount: cellPixels,
      body: getXFeatSoftmaxBody(width)
    });
    record('heatmap', heatmap);
    const unitDescriptors = tensor(
      `${prefix}-unit-descriptors`,
      cellWidth,
      cellHeight,
      XFEAT_DESCRIPTOR_DIMENSIONS
    );
    step('normalize-descriptor-map', {
      bindings: [
        binding('source', descriptors.view),
        binding('destination', unitDescriptors.view, 'read_write')
      ],
      invocationCount: cellPixels,
      declarations: IS_FINITE_VALUE_WGSL + GET_QUIET_NAN_WGSL,
      body: XFEAT_DENSE_NORMALIZATION_BODY
    });
    record('unit-descriptors', unitDescriptors.view);
    const keys = words(`${prefix}-keys`, pixels);
    const rows = words(`${prefix}-rows`, pixels);
    const flags = words(`${prefix}-candidate-flags`, pixels);
    const sortedKeys = words(`${prefix}-sorted-keys`, pixels);
    const sortedRows = words(`${prefix}-sorted-rows`, pixels);
    step('nms-and-rank-keys', {
      bindings: [
        binding('heatmap', heatmap),
        binding('reliability', reliability.view),
        binding('invalidCount', invalidCount),
        binding('parameters', parameters),
        binding('keys', keys, 'read_write'),
        binding('rows', rows, 'read_write'),
        binding('flags', flags, 'read_write')
      ],
      invocationCount: pixels,
      declarations: getXFeatBilinearSampler('reliability', reliability, 'zero'),
      body: getXFeatCandidateBody(width, height)
    });
    reduce(`${prefix}-required-keypoints`, flags, destination.status.requiredCount);
    nodes.push(
      ...new GPUSort({
        id: `${id}-${prefix}-sort-keypoints`,
        keys,
        values: rows,
        outputKeys: sortedKeys,
        outputValues: sortedRows,
        algorithm: 'bitonic',
        direction: 'ascending'
      }).getCommandNodes(graph)
    );
    step('sample-top-keypoints', {
      bindings: [
        binding('sortedKeys', sortedKeys),
        binding('sortedRows', sortedRows),
        binding('source', unitDescriptors.view),
        binding('coordinates', destination.coordinates, 'read_write'),
        binding('scores', destination.scores, 'read_write'),
        binding('descriptors', destination.descriptors, 'read_write'),
        binding('validity', destination.validity, 'read_write')
      ],
      invocationCount: keypointCount,
      declarations:
        IS_FINITE_VALUE_WGSL + getXFeatBilinearSampler('source', unitDescriptors, 'zero'),
      body: getXFeatGatherBody(width, height, sourceWidth, sourceHeight)
    });
    step('publish-keypoint-counts', {
      bindings: [
        binding('required', destination.status.requiredCount),
        binding('count', destination.status.count, 'read_write'),
        binding('overflow', destination.status.overflow, 'read_write')
      ],
      invocationCount: 1,
      body: `
let total = required[requiredOffset];
count[countOffset] = min(${keypointCount}u, total);
overflow[overflowOffset] = select(0u, 1u, total > ${keypointCount}u);`
    });
    return invalidCount;
  }

  const invalidFirst = infer('first', plan.first, output.first);
  const invalidSecond = infer('second', plan.second, output.second);
  function search(
    name: string,
    dataset: GPUImageFeatureMatchKeypoints,
    queries: GPUImageFeatureMatchKeypoints
  ) {
    const outputIds = words(`${name}-ids`, keypointCount);
    const outputScores = floats(`${name}-scores`, keypointCount);
    const resultCounts = words(`${name}-counts`, keypointCount);
    const matrix = (features: GPUImageFeatureMatchKeypoints) => ({
      dimensions: XFEAT_DESCRIPTOR_DIMENSIONS,
      rowCount: keypointCount,
      chunks: [
        {
          values: features.descriptors,
          rowCount: keypointCount,
          rowStride: XFEAT_DESCRIPTOR_DIMENSIONS,
          sourceRowOffset: 0,
          byteOffset: features.descriptors.byteOffset,
          validity: features.validity
        }
      ]
    });
    const nearest = new GPUSimilaritySearch({
      id: `${id}-${name}`,
      queries: matrix(queries),
      dataset: matrix(dataset),
      outputIds,
      outputScores,
      resultCounts,
      k: 1,
      metric: 'cosine'
    });
    nodes.push(...captureGraphCommandNodes(graph, () => nearest.addToGraph(graph)));
    return {outputIds, outputScores};
  }
  const forward = search('first-to-second', output.second, output.first);
  const backward = search('second-to-first', output.first, output.second);
  const rows = words('match-rows', keypointCount);
  const flags = words('match-flags', keypointCount);
  const compacted = words('compacted-matches', keypointCount);
  const matchCount = words('match-count', 1);
  kernel('select-mutual-matches', {
    bindings: [
      binding('forward', forward.outputIds),
      binding('backward', backward.outputIds),
      binding('scores', forward.outputScores, 'read_write'),
      binding('firstDescriptors', output.first.descriptors),
      binding('secondDescriptors', output.second.descriptors),
      binding('parameters', parameters),
      binding('rows', rows, 'read_write'),
      binding('flags', flags, 'read_write')
    ],
    invocationCount: keypointCount,
    body: `
rows[rowsOffset + index] = index;
let rightRow = forward[forwardOffset + index];
let threshold = parameters[parametersOffset + 1u];
var accept = false;
if (rightRow < ${keypointCount}u && threshold >= -1.0 && threshold <= 1.0 &&
    backward[backwardOffset + rightRow] == index) {
  var score = clamp(scores[scoresOffset + index], -1.0, 1.0);
  // The search's two rounded square roots can make identical unit descriptors score below one.
  if (threshold == 1.0 && score < threshold) {
    let firstStart = firstDescriptorsOffset + index * ${XFEAT_DESCRIPTOR_DIMENSIONS}u;
    let secondStart = secondDescriptorsOffset + rightRow * ${XFEAT_DESCRIPTOR_DIMENSIONS}u;
    var identical = true;
    for (var component = 0u; component < ${XFEAT_DESCRIPTOR_DIMENSIONS}u; component++) {
      if (firstDescriptors[firstStart + component] != secondDescriptors[secondStart + component]) {
        identical = false;
        break;
      }
    }
    if (identical) {
      score = 1.0;
      scores[scoresOffset + index] = score;
    }
  }
  accept = score >= threshold;
}
flags[flagsOffset + index] = select(0u, 1u, accept);`
  });
  nodes.push(
    ...new GPUCompaction({
      id: `${id}-compact-matches`,
      input: rows,
      flags,
      output: compacted,
      count: matchCount
    }).getCommandNodes(graph)
  );
  const matches = output.matches;
  kernel('publish-matches', {
    bindings: [
      binding('matchCount', matchCount),
      binding('compacted', compacted),
      binding('forward', forward.outputIds),
      binding('sourceScores', forward.outputScores),
      binding('leftRows', matches.leftRows, 'read_write'),
      binding('rightRows', matches.rightRows, 'read_write'),
      binding('scores', matches.scores, 'read_write')
    ],
    invocationCount: matches.capacity,
    body: `
if (index >= matchCount[matchCountOffset]) { return; }
let row = compacted[compactedOffset + index];
leftRows[leftRowsOffset + index] = row;
rightRows[rightRowsOffset + index] = forward[forwardOffset + row];
scores[scoresOffset + index] = clamp(sourceScores[sourceScoresOffset + row], -1.0, 1.0);`
  });
  copyScalar('publish-required-matches', matchCount, matches.status.requiredCount);
  kernel('publish-match-counts', {
    bindings: [
      binding('required', matchCount),
      binding('count', matches.status.count, 'read_write'),
      binding('overflow', matches.status.overflow, 'read_write')
    ],
    invocationCount: 1,
    body: `
let total = required[requiredOffset];
count[countOffset] = min(${matches.capacity}u, total);
overflow[overflowOffset] = select(0u, 1u, total > ${matches.capacity}u);`
  });
  if (matches.status.complete) {
    kernel('publish-completeness', {
      bindings: [
        binding('overflow', matches.status.overflow),
        binding('invalidFirst', invalidFirst),
        binding('invalidSecond', invalidSecond),
        binding('parameters', parameters),
        binding('complete', matches.status.complete, 'read_write')
      ],
      invocationCount: 1,
      body: `
let detection = parameters[parametersOffset];
let cosine = parameters[parametersOffset + 1u];
complete[completeOffset] = select(0u, 1u, invalidFirst[invalidFirstOffset] == 0u &&
  invalidSecond[invalidSecondOffset] == 0u && overflow[overflowOffset] == 0u &&
  detection >= 0.0 && detection <= 1.0 && cosine >= -1.0 && cosine <= 1.0);`
    });
  }
  if (output.affine) {
    nodes.push(
      ...createXFeatAffineNodes(graph, {
        id,
        maximumIterations: plan.maximumIterations,
        keypointCount,
        parameters,
        compacted,
        matchCount,
        forward: forward.outputIds,
        first: output.first.coordinates,
        second: output.second.coordinates,
        output: output.affine
      })
    );
  }
  return nodes;
}
