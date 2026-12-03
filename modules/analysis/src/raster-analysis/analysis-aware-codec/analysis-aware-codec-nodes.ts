// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {
  createTransientView,
  GPUReduction,
  type GPUCommandGraph,
  type GPUCommandNode,
  type GraphDataView
} from '@luma.gl/graph/gpu-core';
import type {GPURasterBufferBand, GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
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

export function getAnalysisAwareCodecNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  {id, grid, band, task, parameters, output, candidates}: SelectionInputs
): GPUCommandNode<Parameters>[] {
  const scores = createTransientView(
    graph,
    `${id}-scores`,
    'uint32',
    candidates.length * ANALYSIS_AWARE_CODEC_SCORE_WORD_COUNT
  );
  const {nodes, result: reference} = getTaskNodes(graph, `${id}-reference`, grid, band, task);
  for (const [index, candidate] of candidates.entries()) {
    const candidateId = candidate.id;
    const codecComplete = candidate.kind === 'uncompressed' ? undefined : candidate.complete;
    let result = reference;
    if (candidate.kind === 'bc4') {
      const evaluated = getBlockCodecTaskNodes(graph, candidate, grid, band, task);
      nodes.push(...evaluated.nodes);
      result = evaluated.result;
    } else if (candidate.kind === 'decoded') {
      const decoded = getTaskNodes(graph, `${candidateId}-task`, grid, candidate.band, task);
      nodes.push(...decoded.nodes);
      result = decoded.result;
    }
    const differences = createTransientView(
      graph,
      `${candidateId}-differences`,
      'uint32',
      task.rowCount
    );
    const included = createTransientView(graph, `${candidateId}-included`, 'uint32', task.rowCount);
    const reducedError = createTransientView(graph, `${candidateId}-reduced-error`, 'uint32', 1);
    const reducedCount = createTransientView(graph, `${candidateId}-reduced-count`, 'uint32', 1);
    const exactTolerance =
      task.kind === 'statistic'
        ? {
            rows: createTransientView(
              graph,
              `${candidateId}-exceeds-tolerance`,
              'uint32',
              task.rowCount
            ),
            any: createTransientView(graph, `${candidateId}-any-exceeds-tolerance`, 'uint32', 1)
          }
        : undefined;
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${candidateId}-compare`,
        operation: OPERATION,
        variant: `compare-${task.kind}`,
        invocationCount: task.rowCount,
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
        ...getAnalysisAwareCompareWGSL(task.kind)
      }),
      ...new GPUReduction({
        id: `${candidateId}-reduce-error`,
        input: differences,
        output: reducedError,
        operation: task.kind === 'statistic' ? 'max' : 'sum'
      }).getCommandNodes(graph),
      ...new GPUReduction({
        id: `${candidateId}-reduce-count`,
        input: included,
        output: reducedCount,
        operation: 'sum'
      }).getCommandNodes(graph),
      ...(exactTolerance
        ? new GPUReduction({
            id: `${candidateId}-reduce-exceeds-tolerance`,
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
  graph: GPUCommandGraph<Parameters>,
  id: string,
  grid: Readonly<GPURasterMetadata>,
  band: GPURasterBufferBand<'float32'>,
  task: GPUAnalysisAwareCodecTask
): {nodes: GPUCommandNode<Parameters>[]; result: GPUAnalysisAwareCodecTaskResult} {
  const {rowCount, kind, estimatedCommandNodeCount} = task;
  const usage = Buffer.STORAGE | Buffer.COPY_DST;
  const validity = createTransientView(graph, `${id}-result-validity`, 'uint32', rowCount, usage);
  const status = Object.freeze({
    complete: createTransientView(graph, `${id}-result-complete`, 'uint32', 1, usage)
  });
  const result = Object.freeze(
    kind === 'statistic'
      ? {
          kind,
          values: createTransientView(graph, `${id}-result-values`, 'float32', rowCount, usage),
          validity,
          status
        }
      : {
          kind,
          values: createTransientView(graph, `${id}-result-values`, 'uint32', rowCount, usage),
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
  graph: GPUCommandGraph<Parameters>,
  candidate: Extract<AnalysisAwareCodecCandidatePlan, {kind: 'bc4'}>,
  grid: Readonly<GPURasterMetadata>,
  band: GPURasterBufferBand<'float32'>,
  task: GPUAnalysisAwareCodecTask
): {nodes: GPUCommandNode<Parameters>[]; result: GPUAnalysisAwareCodecTaskResult} {
  const {id, layout} = candidate;
  const compressed = createTransientView(
    graph,
    `${id}-compressed`,
    'uint32',
    layout.compressedWordCount
  );
  const maximumError = createTransientView(
    graph,
    `${id}-block-error`,
    'float32',
    layout.blockCount
  );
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
      graph,
      `${id}-task`,
      grid,
      {compressed, maximumError},
      layout.cellCount,
      task.compressedFocal
    );
    return {nodes: [...encodeNodes, ...evaluated.nodes], result: evaluated.result};
  }
  const usage = Buffer.STORAGE | (task.copyRaster === true ? Buffer.COPY_SRC : 0);
  const values = createTransientView(graph, `${id}-decoded`, 'float32', layout.cellCount, usage);
  const validity = createTransientView(
    graph,
    `${id}-decoded-validity`,
    'uint32',
    layout.cellCount,
    usage
  );
  const decoder = new GPURasterBlockCodec({
    id: `${id}-decode`,
    mode: 'decode',
    grid,
    compressed,
    output: {values, validity}
  });
  const decodeNodes = decoder.getCommandNodes(graph);
  const decoded = getTaskNodes(
    graph,
    `${id}-task`,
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
  graph: GPUCommandGraph<Parameters>,
  id: string,
  grid: Readonly<GPURasterMetadata>,
  encoded: {compressed: WordView; maximumError: GraphDataView<'float32'>},
  cellCount: number,
  {radius, statistic}: NonNullable<GPUAnalysisAwareCodecTask['compressedFocal']>
): {nodes: GPUCommandNode<Parameters>[]; result: GPUAnalysisAwareCodecTaskResult} {
  const output = {
    minimum: createTransientView(graph, `${id}-minimum`, 'float32', cellCount),
    maximum: createTransientView(graph, `${id}-maximum`, 'float32', cellCount),
    mean: createTransientView(graph, `${id}-mean`, 'float32', cellCount),
    maximumError: createTransientView(graph, `${id}-maximum-error`, 'float32', cellCount),
    validCount: createTransientView(graph, `${id}-valid-count`, 'uint32', cellCount),
    validity: createTransientView(graph, `${id}-result-validity`, 'uint32', cellCount)
  };
  const complete = createTransientView(graph, `${id}-result-complete`, 'uint32', 1);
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
