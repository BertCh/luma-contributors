// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraph, GPUCommandGraphNode as GPUCommandNode} from '@luma.gl/graph/api';
import {createContributorTransientView} from '../../analysis-core/kernels/contributor-transient-view';
import {
  createWGSLDispatchGate,
  createWGSLKernelNode,
  getWGSLKernelBinding,
  type WGSLKernelProps
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  GET_ORDERED_KEY_FROM_BITS_WGSL,
  GET_ZERO_NORMALIZED_ORDERED_KEY_FROM_BITS_WGSL,
  IS_FINITE_VALUE_WGSL
} from '../../analysis-core/kernels/wgsl-common';
import type {GPUForestInferenceModelShape} from '../forest-inference/forest-inference-parameters';
import {
  COMPARE_FOREST_SPLITS_WGSL,
  EVALUATE_FOREST_SPLITS_WGSL,
  FOREST_CLASS_TOTAL_WGSL,
  FOREST_TRAINING_LAYOUT_WGSL,
  INITIALIZE_FOREST_WGSL,
  PUBLISH_FOREST_STATUS_WGSL,
  ROUTE_FOREST_DRAWS_WGSL,
  TALLY_FOREST_HISTOGRAM_WGSL,
  getFinalizeForestLevelWGSL,
  getPrepareDrawsWGSL,
  getSeededBootstrapDeclarations
} from './forest-training-kernels';
import {
  FOREST_TRAINING_CANDIDATE_STRIDE,
  FOREST_TRAINING_DRAW_STRIDE,
  FOREST_TRAINING_OPERATION,
  FOREST_TRAINING_PROGRESS_LENGTH,
  FOREST_TRAINING_WORKGROUP_SIZE,
  getForestTrainingLevels
} from './forest-training-parameters';
import type {GPUForestTrainingProps} from './gpu-forest-training';

export function getForestTrainingCommandNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: Readonly<GPUForestTrainingProps>,
  model: Readonly<GPUForestInferenceModelShape>,
  scratchShape: {drawCount: number; candidateCount: number; histogramWordCount: number}
): GPUCommandNode<Parameters>[] {
  const {drawCount, candidateCount, histogramWordCount} = scratchShape;
  const {output, bootstrapRows, parameters, binEdges} = props;
  const operation = FOREST_TRAINING_OPERATION;
  const createScratch = (name: string, length: number) =>
    createContributorTransientView(graph, `${id}-internal-${name}`, 'uint32', length);
  const draws = createScratch('draws', drawCount * FOREST_TRAINING_DRAW_STRIDE);
  const histogram = createScratch('histogram', histogramWordCount);
  const progress = createScratch('progress', FOREST_TRAINING_PROGRESS_LENGTH);
  const candidates =
    candidateCount > 0
      ? createScratch('split-candidates', candidateCount * FOREST_TRAINING_CANDIDATE_STRIDE)
      : undefined;

  const levels = getForestTrainingLevels(props);
  const workgroupSize = FOREST_TRAINING_WORKGROUP_SIZE;
  const gate = createWGSLDispatchGate(graph, {
    id: `${id}-internal-level-dispatch`,
    operation,
    shapes: [
      [drawCount, workgroupSize],
      ...levels.flatMap(level => {
        const counts = [level.histogramWordCount, drawCount * level.featureCount, level.nodeCount];
        if (!level.terminal) counts.push(level.nodeCount * level.featureCount);
        return counts.map(count => [count, workgroupSize] as const);
      })
    ]
  });

  const nodes: GPUCommandNode<Parameters>[] = [];
  const declare = (
    name: string,
    kernel: Omit<WGSLKernelProps<Parameters>, 'id' | 'operation' | 'variant' | 'workgroupSize'>
  ) => {
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-${name}`,
        operation,
        variant: name.replace(/-depth-\d+$/, ''),
        workgroupSize,
        ...kernel
      })
    );
  };
  const bind = getWGSLKernelBinding;
  const declarations = /* wgsl */ `${FOREST_TRAINING_LAYOUT_WGSL}
const ROW_COUNT: u32 = ${props.rowCount}u;
const BIN_COUNT: u32 = ${props.binCount}u;
const OUTPUT_COUNT: u32 = ${props.outputCount}u;
const TREE_COUNT: u32 = ${model.treeCount}u;
const SLOTS_PER_TREE: u32 = ${model.nodeCount / model.treeCount}u;
const BOOTSTRAP_ROW_COUNT: u32 = ${props.bootstrapRowCount}u;
const WORDS_PER_FEATURE: u32 = ${(props.binCount + 1) * props.outputCount}u;
`;
  declare('initialize', {
    bindings: [
      bind('nodes', output.nodes, 'read_write'),
      bind('trees', output.trees, 'read_write'),
      bind('leafValues', output.leafValues, 'read_write'),
      bind('progress', progress, 'read_write'),
      gate.binding
    ],
    invocationCount: model.nodeCount,
    declarations,
    body: `${INITIALIZE_FOREST_WGSL}
if (index == 0u) {
  progress[progressOffset] = 0u;
  progress[progressOffset + 1u] = 0u;
  ${gate.armWGSL}
}`
  });

  declare('prepare-draws', {
    bindings: [
      bind('draws', draws, 'read_write'),
      bind('labels', props.labels),
      bind('progress', progress, 'atomic'),
      bind('trees', output.trees, 'atomic'),
      bootstrapRows ? bind('bootstrapRows', bootstrapRows) : bind('seedWords', parameters!)
    ],
    invocationCount: drawCount,
    declarations: declarations + (bootstrapRows ? '' : getSeededBootstrapDeclarations()),
    body: getPrepareDrawsWGSL(Boolean(bootstrapRows))
  });

  for (const [depth, level] of levels.entries()) {
    const gateBase = 1 + 4 * depth;
    const levelDeclarations = /* wgsl */ `${declarations}
const LEVEL_START: u32 = ${level.start}u;
const LEVEL_WIDTH: u32 = ${level.width}u;
const LEVEL_FEATURE_COUNT: u32 = ${level.featureCount}u;
`;
    declare(`clear-histogram-depth-${depth}`, {
      ...gate.getGate(gateBase),
      bindings: [bind('histogram', histogram, 'read_write')],
      invocationCount: level.histogramWordCount,
      body: 'histogram[histogramOffset + index] = 0u;'
    });
    declare(`tally-histogram-depth-${depth}`, {
      ...gate.getGate(gateBase + 1),
      bindings: [
        bind('draws', draws),
        bind('bins', props.featureBins),
        bind('histogram', histogram, 'atomic')
      ],
      invocationCount: drawCount * level.featureCount,
      declarations: levelDeclarations,
      body: TALLY_FOREST_HISTOGRAM_WGSL
    });
    if (!level.terminal) {
      declare(`evaluate-splits-depth-${depth}`, {
        ...gate.getGate(gateBase + 3),
        bindings: [bind('histogram', histogram), bind('candidates', candidates!, 'read_write')],
        invocationCount: level.nodeCount * level.featureCount,
        declarations: levelDeclarations + FOREST_CLASS_TOTAL_WGSL + COMPARE_FOREST_SPLITS_WGSL,
        body: EVALUATE_FOREST_SPLITS_WGSL
      });
    }
    declare(`finalize-level-depth-${depth}`, {
      ...gate.getGate(gateBase + 2),
      bindings: [
        bind('histogram', histogram),
        bind('leafValues', output.leafValues, 'read_write'),
        ...(level.terminal
          ? []
          : [
              bind('nodes', output.nodes, 'read_write'),
              bind('candidates', candidates!),
              bind('progress', progress, 'atomic')
            ])
      ],
      invocationCount: level.nodeCount,
      declarations:
        levelDeclarations +
        FOREST_CLASS_TOTAL_WGSL +
        (level.terminal ? '' : COMPARE_FOREST_SPLITS_WGSL),
      body: getFinalizeForestLevelWGSL(level.terminal)
    });
    if (!level.terminal) {
      // If no tree split at this depth, there are no draws to route and no later live nodes.
      declare(`advance-level-depth-${depth}`, {
        bindings: [bind('progress', progress, 'read_write'), gate.binding],
        invocationCount: 1,
        body: `
if (progress[progressOffset + 1u] == 0u) {
  ${gate.disarmWGSL}
}
progress[progressOffset + 1u] = 0u;`
      });
      declare(`route-draws-depth-${depth}`, {
        ...gate.getGate(0),
        bindings: [
          bind('draws', draws, 'read_write'),
          bind('bins', props.featureBins),
          bind('nodes', output.nodes)
        ],
        invocationCount: drawCount,
        declarations,
        body: ROUTE_FOREST_DRAWS_WGSL
      });
    }
  }

  if (binEdges && props.binCount > 1) {
    declare('validate-bin-edges', {
      bindings: [bind('binEdges', binEdges), bind('progress', progress, 'atomic')],
      invocationCount: binEdges.length,
      declarations:
        GET_ORDERED_KEY_FROM_BITS_WGSL +
        GET_ZERO_NORMALIZED_ORDERED_KEY_FROM_BITS_WGSL +
        IS_FINITE_VALUE_WGSL,
      body: `
let boundary = binEdges[binEdgesOffset + index];
let key = getZeroNormalizedOrderedKeyFromBits(bitcast<u32>(boundary));
var invalid = !isFiniteValue(boundary);
if (index % ${props.binCount - 1}u != 0u) {
  let prior = binEdges[binEdgesOffset + index - 1u];
  invalid = invalid || key <= getZeroNormalizedOrderedKeyFromBits(bitcast<u32>(prior));
}
if (invalid) { atomicAdd(&progress[progressOffset], 1u); }`
    });
  }
  if (binEdges && props.maximumDepth > 0) {
    declare('publish-raw-thresholds', {
      bindings: [
        bind('nodes', output.nodes, 'read_write'),
        ...(props.binCount > 1 ? [bind('binEdges', binEdges)] : [])
      ],
      invocationCount: model.nodeCount,
      declarations,
      body: `
let nodeBase = nodesOffset + index * NODE_WORDS;
let feature = nodes[nodeBase];
if (feature == MISSING) { return; }
let splitBin = u32(bitcast<f32>(nodes[nodeBase + 3u]));
// The final bin only distinguishes finite inputs from missing inputs.
nodes[nodeBase + 3u] = 0x7f800000u;
${
  props.binCount > 1
    ? `if (splitBin < BIN_COUNT - 1u) {
  nodes[nodeBase + 3u] = bitcast<u32>(binEdges[binEdgesOffset + feature * (BIN_COUNT - 1u) + splitBin]);
  nodes[nodeBase + 4u] |= 16u;
}`
    : ''
}`
    });
  }

  declare('publish', {
    bindings: [
      bind('progress', progress),
      bind('complete', output.status.complete, 'read_write'),
      bind('invalidCount', output.status.invalidCount, 'read_write'),
      bind('inferenceParameters', output.parameters, 'read_write')
    ],
    invocationCount: 1,
    declarations,
    body: PUBLISH_FOREST_STATUS_WGSL
  });
  return nodes;
}
