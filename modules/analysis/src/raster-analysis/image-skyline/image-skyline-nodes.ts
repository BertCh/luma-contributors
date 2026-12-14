// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import {Buffer} from '@luma.gl/core/api';
import {
  createTransientView,
  type GPUGraphDataView as GraphDataView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode
} from '@luma.gl/graph/api';
import {GPUReduction, GPUScan, GPUSegmentedReduction} from '@luma.gl/graph/gpu-primitives';
import {
  createWGSLDispatchGate,
  createWGSLKernelNode
} from '@luma-contributors/analysis/analysis-core';
import type {
  WGSLKernelBinding,
  WGSLKernelProps
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {ImageSkylinePlan} from './gpu-image-skyline';
import {
  SKYLINE_ADVANCE_COLUMN,
  SKYLINE_ADVANCE_DECLARATIONS,
  SKYLINE_ADVANCE_WIDE_COLUMN,
  SKYLINE_BACKTRACK_COLUMNS_BODY,
  SKYLINE_CAPPED_EDGES,
  SKYLINE_COLUMN_OBSERVATION,
  SKYLINE_COMPARE_COST,
  SKYLINE_PREFIX_DECLARATIONS,
  SKYLINE_PREFIX_INPUT,
  SKYLINE_RANGE_MINIMUM_DECLARATIONS,
  SKYLINE_STORE_COST,
  SKYLINE_UNARY_COST
} from './image-skyline-boundary-kernels';
import {addImageSkylineColumnNodes} from './image-skyline-confidence';
import {IMAGE_DIMENSIONS, SKYLINE_COLOUR} from './image-skyline-feature-kernels';
import {addImageSkylineFeatures} from './image-skyline-feature-nodes';
import {
  SKYLINE_ACCUMULATE_DECLARATIONS,
  SKYLINE_ACCUMULATE_FIT,
  SKYLINE_FIT_STATE,
  SKYLINE_MERGE_FIT,
  SKYLINE_MODEL_PROBABILITY,
  SKYLINE_PARAMETER_WORDS,
  SKYLINE_SOLVE_DECLARATIONS,
  SKYLINE_SOLVE_FIT
} from './image-skyline-fit-kernels';

import {
  SKYLINE_BACKTRACK_COLUMNS,
  SKYLINE_FIT_DISPATCH_STRIDE_WORDS,
  SKYLINE_FIT_SAMPLE_STEP,
  SKYLINE_FIT_STATISTIC_COUNT,
  SKYLINE_FIT_WORKGROUP_SIZE
} from './image-skyline-parameters';

const OPERATION = 'GPUImageSkyline';
const WORKGROUP_SIZE = 64;

export type ImageSkylineNodeBuilder<Parameters> = {
  graph: GPUCommandGraph<Parameters>;
  nodes: GPUCommandNode<Parameters>[];
  kernel: (suffix: string, props: Omit<WGSLKernelProps<Parameters>, 'id' | 'operation'>) => void;
  bindFloat: typeof bindFloat;
  bindUint: typeof bindUint;
};

function bindFloat(name: string, view: GraphDataView<'float32'>, write = false): WGSLKernelBinding {
  return {name, view, type: 'f32', access: write ? 'read_write' : 'read'};
}

function bindUint(name: string, view: GraphDataView<'uint32'>, write = false): WGSLKernelBinding {
  return {name, view, type: 'u32', access: write ? 'read_write' : 'read'};
}

/** Shared by the production graph and the isolated column-publication GPU spec. */
export function createImageSkylineNodeBuilder<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string
): ImageSkylineNodeBuilder<Parameters> {
  const nodes: GPUCommandNode<Parameters>[] = [];
  const kernel: ImageSkylineNodeBuilder<Parameters>['kernel'] = (suffix, props) => {
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-${suffix}`,
        operation: OPERATION,
        workgroupSize: WORKGROUP_SIZE,
        ...props
      })
    );
  };
  return {graph, nodes, kernel, bindFloat, bindUint};
}

export function createImageSkylineNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  plan: ImageSkylinePlan
): readonly GPUCommandNode<Parameters>[] {
  const {
    id,
    image,
    width,
    height,
    pixelCount,
    statesPerColumn,
    stateCount,
    maximumRowStep,
    rangeMinimumLevels,
    maximumIterations,
    sampleColumns,
    sampleCount,
    fitLevelLengths,
    dispatchTableLength,
    probabilityScale,
    parameters,
    output
  } = plan;
  const builder = createImageSkylineNodeBuilder(graph, id);
  const {nodes, kernel} = builder;
  const floatView = (name: string, length: number) =>
    createTransientView(graph, `${id}-${name}`, 'float32', length);
  const uintView = (name: string, length: number) =>
    createTransientView(graph, `${id}-${name}`, 'uint32', length);
  const parameterBinding = bindFloat('parameters', parameters);
  const dimensions = {WIDTH: width, HEIGHT: height, PIXEL_COUNT: pixelCount};
  const prefixConstants = {
    WIDTH: width,
    HEIGHT: height,
    STATES_PER_COLUMN: statesPerColumn,
    PROBABILITY_SCALE: probabilityScale
  };
  const colourDeclarations = IMAGE_DIMENSIONS + SKYLINE_COLOUR;
  const {colours, textureValues, edge, polarity, prior} = addImageSkylineFeatures(builder, plan);

  const fitState = uintView('fit-state', 6);
  const readState = bindUint('state', fitState);
  const writeState = bindUint('state', fitState, true);
  const validity = image.validity;
  const invalidCount = validity && uintView('invalid-pixel-count', 1);
  if (validity && invalidCount) {
    const invalidFlags = uintView('invalid-pixel-flags', pixelCount);
    kernel('invalid-pixel-flags', {
      invocationCount: pixelCount,
      bindings: [bindUint('validity', validity), bindUint('invalidFlags', invalidFlags, true)],
      body: 'invalidFlags[invalidFlagsOffset + index] = u32(validity[validityOffset + index] == 0u);'
    });
    nodes.push(
      ...new GPUReduction({
        id: `${id}-count-invalid`,
        input: invalidFlags,
        output: invalidCount,
        operation: 'sum'
      }).getCommandNodes(graph)
    );
  }
  kernel('reset-fit-status', {
    invocationCount: 1,
    bindings: [writeState, ...(invalidCount ? [bindUint('invalidCount', invalidCount)] : [])],
    declarations: SKYLINE_FIT_STATE,
    body: /* wgsl */ `
      state[stateOffset + ITERATION_COUNT] = 0u;
      let invalid = ${invalidCount ? 'invalidCount[invalidCountOffset]' : '0u'};
      let exhausted = u32(${maximumIterations === 0} && invalid == 0u);
      state[stateOffset + FAILED_TO_CONVERGE] = exhausted;
      state[stateOffset + LIMIT_REACHED] = exhausted;
      state[stateOffset + INVALID_COUNT] = invalid;
    `
  });

  const probabilityWords = uintView('column-probabilities', stateCount);
  const segmentFlags = uintView('column-starts', stateCount);
  const prefix = uintView('column-prefix', stateCount);
  const unary = floatView('unary', 2 * stateCount);
  const costs = [
    floatView('even-costs', 2 * statesPerColumn),
    floatView('odd-costs', 2 * statesPerColumn)
  ];
  const rangeMinima = rangeMinimumLevels
    ? [
        uintView('even-range-minima', 4 * statesPerColumn),
        uintView('odd-range-minima', 4 * statesPerColumn)
      ]
    : undefined;
  const backpointers = uintView('backpointers', stateCount);
  const terminalWords = floatView('terminal-words', statesPerColumn);
  const minimumHead = floatView('minimum-cost-head', 1);
  const minimumCorrection = floatView('minimum-cost-correction', 1);
  const terminalCandidates = uintView('terminal-candidates', statesPerColumn);
  const finalRow = uintView('final-row', 1);
  const cappedEdges = floatView('capped-edges', stateCount);
  const columnOffsets = uintView('edge-column-offsets', width + 1);
  const peakEdges = floatView('peak-edges', width);
  kernel('capped-edges', {
    invocationCount: stateCount,
    bindings: [
      bindFloat('edge', edge),
      bindFloat('cappedEdges', cappedEdges, true),
      bindUint('columnOffsets', columnOffsets, true)
    ],
    declarations: 'override WIDTH: u32; override HEIGHT: u32; override STATES_PER_COLUMN: u32;',
    constants: {WIDTH: width, HEIGHT: height, STATES_PER_COLUMN: statesPerColumn},
    body: SKYLINE_CAPPED_EDGES
  });
  nodes.push(
    ...new GPUSegmentedReduction({
      id: `${id}-peak-edges`,
      input: cappedEdges,
      segmentOffsets: columnOffsets,
      output: peakEdges,
      operation: 'max'
    }).getCommandNodes(graph)
  );

  function traceBoundary(stage: string, sky: GraphDataView<'float32'>) {
    kernel(`${stage}-prefix-input`, {
      invocationCount: stateCount,
      bindings: [
        bindFloat('sky', sky),
        bindUint('probabilityWords', probabilityWords, true),
        bindUint('segmentFlags', segmentFlags, true)
      ],
      declarations: SKYLINE_PREFIX_DECLARATIONS,
      constants: prefixConstants,
      body: SKYLINE_PREFIX_INPUT
    });
    nodes.push(
      ...new GPUScan({
        id: `${id}-${stage}-prefix`,
        input: probabilityWords,
        output: prefix,
        segmentFlags
      }).getCommandNodes(graph)
    );
    kernel(`${stage}-unary`, {
      invocationCount: stateCount,
      bindings: [
        bindUint('prefix', prefix),
        bindFloat('cappedEdges', cappedEdges),
        bindFloat('peakEdges', peakEdges),
        parameterBinding,
        bindFloat('unary', unary, true)
      ],
      declarations: SKYLINE_PREFIX_DECLARATIONS + SKYLINE_PARAMETER_WORDS,
      constants: prefixConstants,
      body: SKYLINE_UNARY_COST
    });
    for (let column = 0; column < width; column++) {
      const previousCosts = column === 0 ? unary : costs[1 - (column % 2)];
      const useRangeMinima = column > 0 && rangeMinima !== undefined;
      if (useRangeMinima) {
        const transition = `${stage}-viterbi-range-${column}`;
        kernel(`${transition}-init`, {
          invocationCount: statesPerColumn,
          bindings: [bindUint('destination', rangeMinima[0], true)],
          body: /* wgsl */ `
            for (var entry = 0u; entry < 4u; entry++) {
              destination[destinationOffset + 4u * index + entry] = index;
            }
          `
        });
        for (let level = 0; level < rangeMinimumLevels; level++) {
          kernel(`${transition}-merge-${level}`, {
            invocationCount: statesPerColumn,
            bindings: [
              bindFloat('previous', previousCosts),
              parameterBinding,
              bindUint('minima', rangeMinima[level % 2]),
              bindUint('destination', rangeMinima[1 - (level % 2)], true)
            ],
            declarations:
              SKYLINE_PARAMETER_WORDS +
              SKYLINE_COMPARE_COST +
              SKYLINE_RANGE_MINIMUM_DECLARATIONS +
              'override STATES_PER_COLUMN: u32; override SHIFT: u32;',
            constants: {STATES_PER_COLUMN: statesPerColumn, SHIFT: 2 ** level},
            body: /* wgsl */ `
              let choices = joinRanges(index, SHIFT, STATES_PER_COLUMN, parameters[parametersOffset + JUMP_COST]);
              for (var entry = 0u; entry < 4u; entry++) {
                destination[destinationOffset + 4u * index + entry] = choices[entry];
              }
            `
          });
        }
      }
      kernel(`${stage}-viterbi-${column}`, {
        invocationCount: statesPerColumn,
        bindings: [
          bindFloat('unary', unary),
          parameterBinding,
          bindFloat('previous', previousCosts),
          ...(useRangeMinima ? [bindUint('minima', rangeMinima[rangeMinimumLevels % 2])] : []),
          bindFloat('current', costs[column % 2], true),
          bindUint('backpointers', backpointers, true)
        ],
        declarations:
          SKYLINE_PARAMETER_WORDS +
          SKYLINE_COMPARE_COST +
          SKYLINE_STORE_COST +
          (useRangeMinima
            ? SKYLINE_RANGE_MINIMUM_DECLARATIONS +
              'override COLUMN: u32; override STATES_PER_COLUMN: u32; override FINAL_SHIFT: u32;'
            : SKYLINE_ADVANCE_DECLARATIONS),
        constants: {
          COLUMN: column,
          STATES_PER_COLUMN: statesPerColumn,
          ...(useRangeMinima
            ? {FINAL_SHIFT: maximumRowStep + 1 - 2 ** rangeMinimumLevels}
            : {MAXIMUM_ROW_STEP: maximumRowStep})
        },
        body: useRangeMinima ? SKYLINE_ADVANCE_WIDE_COLUMN : SKYLINE_ADVANCE_COLUMN
      });
    }

    const finalCosts = costs[(width - 1) % 2];
    // Minimize the leading word, then the correction among rows with that lead.
    kernel(`${stage}-terminal-heads`, {
      invocationCount: statesPerColumn,
      bindings: [bindFloat('costs', finalCosts), bindFloat('words', terminalWords, true)],
      body: 'words[wordsOffset + index] = costs[costsOffset + 2u * index];'
    });
    function reduceTerminalWords(suffix: string, minimum: GraphDataView<'float32'>) {
      nodes.push(
        ...new GPUReduction({
          id: `${id}-${stage}-terminal-${suffix}`,
          input: terminalWords,
          output: minimum,
          operation: 'min'
        }).getCommandNodes(graph)
      );
    }
    reduceTerminalWords('minimum-head', minimumHead);
    kernel(`${stage}-terminal-corrections`, {
      invocationCount: statesPerColumn,
      bindings: [
        bindFloat('costs', finalCosts),
        bindFloat('minimumHead', minimumHead),
        bindFloat('words', terminalWords, true)
      ],
      body: /* wgsl */ `
        let offset = costsOffset + 2u * index;
        words[wordsOffset + index] = select(bitcast<f32>(0x7f7fffffu), costs[offset + 1u],
          costs[offset] == minimumHead[minimumHeadOffset]);
      `
    });
    reduceTerminalWords('minimum-correction', minimumCorrection);
    kernel(`${stage}-terminal-candidates`, {
      invocationCount: statesPerColumn,
      bindings: [
        bindFloat('costs', finalCosts),
        bindFloat('minimumHead', minimumHead),
        bindFloat('minimumCorrection', minimumCorrection),
        bindUint('candidates', terminalCandidates, true)
      ],
      body: /* wgsl */ `
        let offset = costsOffset + 2u * index;
        let cheapest = costs[offset] == minimumHead[minimumHeadOffset] &&
          costs[offset + 1u] == minimumCorrection[minimumCorrectionOffset];
        candidates[candidatesOffset + index] = select(0xffffffffu, index, cheapest);
      `
    });
    nodes.push(
      ...new GPUReduction({
        id: `${id}-${stage}-terminal-row`,
        input: terminalCandidates,
        output: finalRow,
        operation: 'min'
      }).getCommandNodes(graph)
    );
    const boundary = uintView(`${stage}-boundary`, width);
    for (let endColumn = width - 1; endColumn >= 0; endColumn -= SKYLINE_BACKTRACK_COLUMNS) {
      kernel(`${stage}-backtrack-${endColumn}`, {
        invocationCount: 1,
        bindings: [
          bindUint('finalRow', finalRow),
          bindUint('backpointers', backpointers),
          bindUint('boundary', boundary, true)
        ],
        declarations: /* wgsl */ `
          override WIDTH: u32;
          override STATES_PER_COLUMN: u32;
          override END_COLUMN: u32;
          override FIRST_COLUMN: u32;
        `,
        constants: {
          WIDTH: width,
          STATES_PER_COLUMN: statesPerColumn,
          END_COLUMN: endColumn,
          FIRST_COLUMN: Math.max(0, endColumn - SKYLINE_BACKTRACK_COLUMNS + 1)
        },
        body: SKYLINE_BACKTRACK_COLUMNS_BODY
      });
    }
    return boundary;
  }

  function fitAndTrace() {
    const model = floatView('model', 25);
    const fitLevels = fitLevelLengths.map((length, level) =>
      floatView(`fit-level-${level}`, length * SKYLINE_FIT_STATISTIC_COUNT)
    );

    const dispatchTemplate = createWGSLDispatchGate(graph, {
      id: `${id}-fit-dispatch-template`,
      operation: OPERATION,
      shapes: [
        [fitLevelLengths[0] * SKYLINE_FIT_WORKGROUP_SIZE, SKYLINE_FIT_WORKGROUP_SIZE],
        ...fitLevelLengths
          .slice(1)
          .map(length => [length * SKYLINE_FIT_STATISTIC_COUNT, WORKGROUP_SIZE] as const),
        [1, WORKGROUP_SIZE]
      ]
    });
    const dispatchWords = dispatchTemplate.view.length;
    kernel('fit-dispatch-template', {
      invocationCount: 1,
      bindings: [dispatchTemplate.binding],
      body: dispatchTemplate.armWGSL
    });
    // Each round gets its own slot. Alternation keeps the current indirect buffer
    // distinct from the storage buffer that a successful solve uses to arm its successor.
    const dispatchTables = ['even', 'odd'].map(parity =>
      createTransientView(
        graph,
        `${id}-${parity}-fit-dispatch`,
        'uint32',
        dispatchTableLength,
        Buffer.STORAGE | Buffer.INDIRECT
      )
    );
    const dispatchTemplateBinding = bindUint('dispatchTemplate', dispatchTemplate.view);
    function getFitRoundDispatch(iteration: number) {
      const table = dispatchTables[iteration % 2];
      const byteOffset =
        Math.floor(iteration / 2) *
        SKYLINE_FIT_DISPATCH_STRIDE_WORDS *
        Uint32Array.BYTES_PER_ELEMENT;
      return graph.createDataView(table.buffer, {
        format: 'uint32',
        length: dispatchWords,
        byteOffset
      });
    }

    function fitModel(stage: string, previousBoundary?: GraphDataView<'uint32'>) {
      kernel(`${stage}-begin-fit`, {
        invocationCount: dispatchTableLength,
        bindings: [
          writeState,
          bindFloat('model', model, true),
          dispatchTemplateBinding,
          bindUint('evenDispatch', dispatchTables[0], true),
          bindUint('oddDispatch', dispatchTables[1], true)
        ],
        declarations: SKYLINE_FIT_STATE + 'override DISPATCH_WORDS: u32;',
        constants: {DISPATCH_WORDS: dispatchWords},
        body: /* wgsl */ `
          let shouldFit = state[stateOffset + INVALID_COUNT] == 0u;
          var argument = 0u;
          if (shouldFit && index < DISPATCH_WORDS) {
            argument = dispatchTemplate[dispatchTemplateOffset + index];
          }
          evenDispatch[evenDispatchOffset + index] = argument;
          oddDispatch[oddDispatchOffset + index] = 0u;
          if (index == 0u) {
            state[stateOffset + ACTIVE_FIT] = u32(shouldFit);
            state[stateOffset + VALID_MODEL] = 0u;
            for (var term = 0u; term < 25u; term++) { model[modelOffset + term] = 0.0; }
          }
        `
      });
      for (let iteration = 0; iteration < maximumIterations; iteration++) {
        const round = `${stage}-fit-${iteration}`;
        const currentDispatch = getFitRoundDispatch(iteration);
        const lastIteration = iteration === maximumIterations - 1;
        const nextDispatch = lastIteration ? undefined : getFitRoundDispatch(iteration + 1);
        const gate = (slot: number) => ({
          condition: {
            id: `${id}-${round}-dispatch-${slot}`,
            source: 'gpu' as const,
            mode: 'indirect' as const,
            buffer: currentDispatch.buffer,
            byteOffset: currentDispatch.byteOffset + 3 * slot * Uint32Array.BYTES_PER_ELEMENT
          },
          extraResources: [{buffer: currentDispatch, usage: 'indirect' as const}]
        });
        kernel(`${round}-accumulate`, {
          ...gate(0),
          invocationCount: fitLevelLengths[0] * SKYLINE_FIT_WORKGROUP_SIZE,
          workgroupSize: SKYLINE_FIT_WORKGROUP_SIZE,
          guardIndex: false,
          bindings: [
            bindFloat('colours', colours),
            bindFloat('prior', prior),
            bindUint('previousBoundary', previousBoundary ?? fitState),
            parameterBinding,
            bindFloat('model', model),
            bindFloat('partials', fitLevels[0], true)
          ],
          declarations:
            colourDeclarations + SKYLINE_PARAMETER_WORDS + SKYLINE_ACCUMULATE_DECLARATIONS,
          constants: {
            ...dimensions,
            SAMPLE_COUNT: sampleCount,
            SAMPLE_COLUMNS: sampleColumns,
            GROUP_COUNT: fitLevelLengths[0],
            SAMPLE_STEP: SKYLINE_FIT_SAMPLE_STEP,
            IS_REFIT: Number(Boolean(previousBoundary)),
            IS_REWEIGHT: Number(iteration > 0)
          },
          body: SKYLINE_ACCUMULATE_FIT
        });
        for (let level = 1; level < fitLevels.length; level++) {
          kernel(`${round}-reduce-${level}`, {
            ...gate(level),
            invocationCount: fitLevels[level].length,
            bindings: [
              bindFloat('partials', fitLevels[level - 1]),
              bindFloat('merged', fitLevels[level], true)
            ],
            declarations: 'override SOURCE_LENGTH: u32;',
            constants: {SOURCE_LENGTH: fitLevelLengths[level - 1]},
            body: SKYLINE_MERGE_FIT
          });
        }
        kernel(`${round}-solve`, {
          ...gate(fitLevelLengths.length),
          invocationCount: 1,
          bindings: [
            bindFloat('totals', fitLevels[fitLevels.length - 1]),
            bindFloat('model', model, true),
            writeState,
            parameterBinding,
            ...(nextDispatch
              ? [dispatchTemplateBinding, bindUint('nextDispatch', nextDispatch, true)]
              : [])
          ],
          declarations:
            SKYLINE_SOLVE_DECLARATIONS +
            `fn solveSkyModel() { ${SKYLINE_SOLVE_FIT} }` +
            (nextDispatch ? 'override DISPATCH_WORDS: u32;' : ''),
          constants: {
            LAST_ITERATION: Number(lastIteration),
            ...(nextDispatch ? {DISPATCH_WORDS: dispatchWords} : {})
          },
          body: /* wgsl */ `
            solveSkyModel();
            ${
              nextDispatch
                ? /* wgsl */ `
            if (state[stateOffset + ACTIVE_FIT] != 0u) {
              for (var word = 0u; word < DISPATCH_WORDS; word++) {
                nextDispatch[nextDispatchOffset + word] = dispatchTemplate[dispatchTemplateOffset + word];
              }
            }
            `
                : ''
            }
          `
        });
      }
    }

    function detectBoundary(
      stage: string,
      fallback: GraphDataView<'float32'>,
      previousBoundary?: GraphDataView<'uint32'>
    ) {
      fitModel(stage, previousBoundary);
      const sky = floatView(`${stage}-sky`, pixelCount);
      kernel(`${stage}-probability`, {
        invocationCount: pixelCount,
        bindings: [
          bindFloat('colours', colours),
          bindFloat('textureValues', textureValues),
          bindFloat('model', model),
          readState,
          bindFloat('fallback', fallback),
          bindFloat('sky', sky, true)
        ],
        declarations: colourDeclarations + SKYLINE_FIT_STATE,
        constants: dimensions,
        body: SKYLINE_MODEL_PROBABILITY
      });
      return {sky, boundary: traceBoundary(stage, sky)};
    }

    const seed = detectBoundary('seed', prior);
    return detectBoundary('refit', seed.sky, seed.boundary);
  }

  const {sky, boundary} =
    maximumIterations === 0 ? {sky: prior, boundary: traceBoundary('prior', prior)} : fitAndTrace();
  const rawColumns = floatView('raw-columns', 2 * width);
  kernel('subpixel-columns', {
    invocationCount: width,
    bindings: [
      bindUint('boundary', boundary),
      bindFloat('sky', sky),
      bindFloat('edge', edge),
      bindFloat('polarity', polarity),
      bindFloat('rawColumns', rawColumns, true)
    ],
    declarations: 'override WIDTH: u32; override HEIGHT: u32;',
    constants: {WIDTH: width, HEIGHT: height},
    body: SKYLINE_COLUMN_OBSERVATION
  });
  addImageSkylineColumnNodes(builder, {
    id,
    width,
    height,
    rawColumns,
    parameters,
    state: fitState,
    output
  });
  kernel('publish-mask', {
    invocationCount: pixelCount,
    bindings: [
      readState,
      bindUint('boundary', boundary),
      bindUint('skyMask', output.skyMask, true),
      ...(output.skyProbability
        ? [bindFloat('sky', sky), bindFloat('skyProbability', output.skyProbability, true)]
        : [])
    ],
    declarations: SKYLINE_FIT_STATE + 'override WIDTH: u32;',
    constants: {WIDTH: width},
    body: /* wgsl */ `
      let complete = state[stateOffset + INVALID_COUNT] == 0u;
      let row = index / WIDTH;
      let column = index % WIDTH;
      skyMask[skyMaskOffset + index] = u32(complete && row < boundary[boundaryOffset + column]);
      ${output.skyProbability ? 'skyProbability[skyProbabilityOffset + index] = select(0.0, sky[skyOffset + index], complete);' : ''}
    `
  });
  const status = output.status;
  const statusBindings: WGSLKernelBinding[] = [];
  const statusWrites: string[] = [];
  for (const [name, expression] of [
    ['complete', 'u32(state[stateOffset + INVALID_COUNT] == 0u)'],
    ['iterationCount', 'state[stateOffset + ITERATION_COUNT]'],
    [
      'converged',
      'u32(state[stateOffset + INVALID_COUNT] == 0u && state[stateOffset + FAILED_TO_CONVERGE] == 0u)'
    ],
    ['iterationLimitReached', 'state[stateOffset + LIMIT_REACHED]'],
    ['invalidCount', 'state[stateOffset + INVALID_COUNT]'],
    ['approximation', 'u32(state[stateOffset + INVALID_COUNT] == 0u)']
  ] as const) {
    const view = status?.[name];
    if (view) {
      statusBindings.push(bindUint(name, view, true));
      statusWrites.push(`${name}[${name}Offset] = ${expression};`);
    }
  }
  if (statusBindings.length) {
    kernel('publish-status', {
      invocationCount: 1,
      bindings: [readState, ...statusBindings],
      declarations: SKYLINE_FIT_STATE,
      body: statusWrites.join('\n')
    });
  }
  return nodes;
}
