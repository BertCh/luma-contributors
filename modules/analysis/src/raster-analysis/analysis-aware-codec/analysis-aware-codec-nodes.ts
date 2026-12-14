// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core/api';
import {GPUReduction} from '@luma.gl/graph/gpu-primitives';
import {
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPURasterBufferBand, GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {createContributorTransientView} from '../../analysis-core/kernels/contributor-transient-view';
import {
  validateMaximumCount,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  createFillNode,
  createWGSLKernelNode,
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {GPURasterBlockCodec} from '../block-codec/index';
import {GPURasterBlockCompressedStatistics} from '../block-compressed-statistics/index';
import type {AnalysisAwareCodecCandidatePlan} from './analysis-aware-codec-candidates';
import {
  ANALYSIS_AWARE_CODEC_SELECT_WGSL,
  ANALYSIS_AWARE_CODEC_TABLE_WGSL,
  getAnalysisAwareCompareWGSL,
  getAnalysisAwareScoreWGSL
} from './analysis-aware-codec-kernels';
import {ANALYSIS_AWARE_CODEC_SCORE_WORD_COUNT} from './analysis-aware-codec-parameters';
import type {
  GPUAnalysisAwareCodecSelectionProps,
  GPUAnalysisAwareCodecTask,
  GPUAnalysisAwareCodecTaskResult
} from './gpu-analysis-aware-codec-selection';

const OPERATION = 'GPUAnalysisAwareCodecSelection';
type WordView = GraphDataView<'uint32'>;
type SelectionInputs = Pick<
  GPUAnalysisAwareCodecSelectionProps,
  'grid' | 'band' | 'task' | 'parameters' | 'output'
> & {
  id: string;
  candidates: readonly AnalysisAwareCodecCandidatePlan[];
};
type SelectionNodeContext<Parameters> = {
  graph: GPUCommandGraph<Parameters>;
  id: string;
  createScratch: <Format extends 'uint32' | 'float32'>(
    name: string,
    format: Format,
    length: number,
    usage?: number
  ) => GraphDataView<Format>;
};

export function getAnalysisAwareCodecNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  {id, grid, band, task, parameters, output, candidates}: SelectionInputs
): GPUCommandNode<Parameters>[] {
  const scratchPrefix = `${id}-internal`;
  const context: SelectionNodeContext<Parameters> = {
    graph,
    id,
    createScratch: (name, format, length, usage) =>
      createContributorTransientView(graph, `${scratchPrefix}-${name}`, format, length, {usage})
  };
  const {createScratch} = context;
  const scores = createScratch(
    'scores',
    'uint32',
    candidates.length * ANALYSIS_AWARE_CODEC_SCORE_WORD_COUNT
  );
  const {nodes, result: reference} = getTaskNodes(context, 'reference', grid, band, task);
  const {core} = task;
  // An empty core writes one neutral comparison row, keeping scratch and reductions nonempty.
  const comparisonCount = core ? Math.max(1, core.width * core.height) : task.rowCount;
  const comparisonKernel = getAnalysisAwareCompareWGSL(
    task.kind,
    core && {...core, gridWidth: grid.width}
  );
  for (const [index, candidate] of candidates.entries()) {
    const candidateId = candidate.id;
    const scope = `candidate-${index}`;
    const codecComplete = candidate.kind === 'uncompressed' ? undefined : candidate.complete;
    let result = reference;
    if (candidate.kind === 'bc4') {
      const evaluated = getBlockCodecTaskNodes(context, scope, candidate, grid, band, task);
      nodes.push(...evaluated.nodes);
      result = evaluated.result;
    } else if (candidate.kind === 'decoded') {
      const decoded = getTaskNodes(context, `${scope}-task`, grid, candidate.band, task);
      nodes.push(...decoded.nodes);
      result = decoded.result;
    }
    const differences = createScratch(`${scope}-differences`, 'uint32', comparisonCount);
    const included = createScratch(`${scope}-included`, 'uint32', comparisonCount);
    const reducedError = createScratch(`${scope}-reduced-error`, 'uint32', 1);
    const reducedCount = createScratch(`${scope}-reduced-count`, 'uint32', 1);
    const exactTolerance =
      task.kind === 'statistic'
        ? {
            rows: createScratch(`${scope}-exceeds-tolerance`, 'uint32', comparisonCount),
            any: createScratch(`${scope}-any-exceeds-tolerance`, 'uint32', 1)
          }
        : undefined;
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${candidateId}-compare`,
        operation: OPERATION,
        variant: `compare-${task.kind}`,
        invocationCount: comparisonCount,
        bindings: [
          read('referenceValues', reference.values),
          read('referenceValidity', reference.validity),
          read('decodedValues', result.values),
          read('decodedValidity', result.validity),
          write('differences', differences),
          write('included', included),
          ...(exactTolerance
            ? [read('tolerance', parameters), write('exceedsTolerance', exactTolerance.rows)]
            : [])
        ],
        ...comparisonKernel
      }),
      ...new GPUReduction({
        id: `${scratchPrefix}-${scope}-reduce-error`,
        input: differences,
        output: reducedError,
        operation: task.kind === 'statistic' ? 'max' : 'sum'
      }).getCommandNodes(graph),
      ...new GPUReduction({
        id: `${scratchPrefix}-${scope}-reduce-count`,
        input: included,
        output: reducedCount,
        operation: 'sum'
      }).getCommandNodes(graph),
      ...(exactTolerance
        ? new GPUReduction({
            id: `${scratchPrefix}-${scope}-reduce-exceeds-tolerance`,
            input: exactTolerance.rows,
            output: exactTolerance.any,
            operation: 'max'
          }).getCommandNodes(graph)
        : []),
      createWGSLKernelNode(graph, {
        id: `${candidateId}-score`,
        operation: OPERATION,
        variant: `score-${task.kind}`,
        // contract-allow: single-invocation Exact division walks 18 words with at most 32 steps per word.
        invocationCount: 1,
        bindings: [
          read('reducedError', reducedError),
          read('reducedCount', reducedCount),
          read('tolerance', parameters),
          read('referenceComplete', reference.status.complete),
          read('decodedComplete', result.status.complete),
          ...(codecComplete ? [read('codecComplete', codecComplete)] : []),
          ...(exactTolerance ? [read('anyExceedsTolerance', exactTolerance.any)] : []),
          write('scores', scores)
        ],
        constants: {
          CANDIDATE_INDEX: index,
          ENCODED_BYTE_LENGTH: candidate.encodedByteLength,
          IS_LOSSY: candidate.kind === 'uncompressed' ? 0 : 1
        },
        ...getAnalysisAwareScoreWGSL(task.kind, codecComplete !== undefined)
      })
    );
  }
  const {table, status, selectedCandidateIndex} = output;
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-table`,
      operation: OPERATION,
      variant: 'publish-table',
      invocationCount: candidates.length,
      bindings: [
        read('scores', scores),
        write('encodedByteLength', table.encodedByteLength),
        write('taskError', table.error),
        write('count', table.count),
        write('validity', table.validity),
        write('withinTolerance', table.withinTolerance)
      ],
      ...ANALYSIS_AWARE_CODEC_TABLE_WGSL
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-selection`,
      operation: OPERATION,
      variant: 'publish-selection',
      // contract-allow: single-invocation Scans at most GPU_ANALYSIS_AWARE_CODEC_MAXIMUM_CANDIDATE_COUNT = 16 summaries.
      invocationCount: 1,
      bindings: [
        read('scores', scores),
        write('selectedIndex', selectedCandidateIndex),
        write('complete', status.complete),
        write('validity', status.validity),
        write('approximation', status.approximation)
      ],
      constants: {CANDIDATE_LENGTH: candidates.length},
      ...ANALYSIS_AWARE_CODEC_SELECT_WGSL
    })
  );
  return nodes;
}

function getTaskNodes<Parameters>(
  {graph, id: ownerId, createScratch}: SelectionNodeContext<Parameters>,
  scope: string,
  grid: Readonly<GPURasterMetadata>,
  band: GPURasterBufferBand<'float32'>,
  task: GPUAnalysisAwareCodecTask
): {nodes: GPUCommandNode<Parameters>[]; result: GPUAnalysisAwareCodecTaskResult} {
  const id = `${ownerId}-${scope}`;
  const {rowCount, kind, estimatedCommandNodeCount} = task;
  const usage = Buffer.STORAGE | Buffer.COPY_DST;
  const validity = createScratch(`${scope}-result-validity`, 'uint32', rowCount, usage);
  const status = Object.freeze({
    complete: createScratch(`${scope}-result-complete`, 'uint32', 1, usage)
  });
  const result = Object.freeze(
    kind === 'statistic'
      ? {
          kind,
          values: createScratch(`${scope}-result-values`, 'float32', rowCount, usage),
          validity,
          status
        }
      : {
          kind,
          values: createScratch(`${scope}-result-values`, 'uint32', rowCount, usage),
          validity,
          status
        }
  );
  const nodes = task.getCommandNodes(graph, {
    id: `${id}-adapter`,
    grid,
    band,
    inputs: task.inputs ?? {},
    result
  });
  validateRequirement(
    id,
    Array.isArray(nodes) && nodes.length > 0,
    'task.getCommandNodes must return at least one command node'
  );
  validateMaximumCount(
    id,
    'task.getCommandNodes returned command node count',
    nodes.length,
    estimatedCommandNodeCount
  );
  return {nodes: [...nodes], result};
}

function getBlockCodecTaskNodes<Parameters>(
  context: SelectionNodeContext<Parameters>,
  scope: string,
  candidate: Extract<AnalysisAwareCodecCandidatePlan, {kind: 'bc4'}>,
  grid: Readonly<GPURasterMetadata>,
  band: GPURasterBufferBand<'float32'>,
  task: GPUAnalysisAwareCodecTask
): {nodes: GPUCommandNode<Parameters>[]; result: GPUAnalysisAwareCodecTaskResult} {
  const {graph, createScratch} = context;
  const {id, layout} = candidate;
  const compressed = createScratch(`${scope}-compressed`, 'uint32', layout.compressedWordCount);
  const maximumError = createScratch(`${scope}-block-error`, 'float32', layout.blockCount);
  const encoder = new GPURasterBlockCodec({
    id: `${id}-encode`,
    mode: 'encode',
    grid,
    band,
    output: {compressed, maximumError}
  });
  const encodeNodes = encoder.getCommandNodes(graph);
  if (task.compressedFocal !== undefined) {
    const evaluated = getCompressedFocalTaskNodes(
      context,
      `${scope}-task`,
      grid,
      {compressed, maximumError},
      layout.cellCount,
      task.compressedFocal
    );
    return {nodes: [...encodeNodes, ...evaluated.nodes], result: evaluated.result};
  }
  const usage = Buffer.STORAGE | (task.copyRaster === true ? Buffer.COPY_SRC : 0);
  const values = createScratch(`${scope}-decoded`, 'float32', layout.cellCount, usage);
  const validity = createScratch(`${scope}-decoded-validity`, 'uint32', layout.cellCount, usage);
  const decoder = new GPURasterBlockCodec({
    id: `${id}-decode`,
    mode: 'decode',
    grid,
    compressed,
    output: {values, validity}
  });
  const decodeNodes = decoder.getCommandNodes(graph);
  const decoded = getTaskNodes(
    context,
    `${scope}-task`,
    grid,
    {id: band.id, format: 'float32', storage: {kind: 'buffer', values}, validity},
    task
  );
  return {
    nodes: [...encodeNodes, ...decodeNodes, ...decoded.nodes],
    result: decoded.result
  };
}

function getCompressedFocalTaskNodes<Parameters>(
  {graph, id: ownerId, createScratch}: SelectionNodeContext<Parameters>,
  scope: string,
  grid: Readonly<GPURasterMetadata>,
  encoded: {compressed: WordView; maximumError: GraphDataView<'float32'>},
  cellCount: number,
  {radius, statistic}: NonNullable<GPUAnalysisAwareCodecTask['compressedFocal']>
): {nodes: GPUCommandNode<Parameters>[]; result: GPUAnalysisAwareCodecTaskResult} {
  const id = `${ownerId}-${scope}`;
  const output = {
    minimum: createScratch(`${scope}-minimum`, 'float32', cellCount),
    maximum: createScratch(`${scope}-maximum`, 'float32', cellCount),
    mean: createScratch(`${scope}-mean`, 'float32', cellCount),
    maximumError: createScratch(`${scope}-maximum-error`, 'float32', cellCount),
    validCount: createScratch(`${scope}-valid-count`, 'uint32', cellCount),
    validity: createScratch(`${scope}-result-validity`, 'uint32', cellCount)
  };
  const complete = createScratch(`${scope}-result-complete`, 'uint32', 1);
  const focal = new GPURasterBlockCompressedStatistics({
    id: `${id}-focal`,
    grid,
    ...encoded,
    mode: 'focal',
    radius,
    output
  });
  return {
    nodes: [
      ...focal.getCommandNodes(graph),
      // The scan writes every row. The separate candidate certificate still gates scoring.
      createFillNode(graph, {
        id: `${id}-complete`,
        operation: OPERATION,
        view: complete,
        type: 'u32',
        value: '1u'
      })
    ],
    result: {
      kind: 'statistic',
      values: output[statistic],
      validity: output.validity,
      status: {complete}
    }
  };
}

function read(name: string, view: GraphDataView): WGSLKernelBinding {
  return {name, view, type: 'u32', access: 'read'};
}

function write(name: string, view: GraphDataView): WGSLKernelBinding {
  return {name, view, type: 'u32', access: 'read_write'};
}
