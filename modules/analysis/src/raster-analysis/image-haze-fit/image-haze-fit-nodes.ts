// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUHistogram} from '@luma.gl/graph/gpu-primitives';
import {GPURasterDilation} from '@luma.gl/graph/gpu-raster';
import {
  getFixedPointHeadroomBits,
  getFixedPointMagnitudeUnitExponent
} from '../../analysis-core/kernels/fixed-point-accumulator';
import {captureGraphCommandNodes} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  createFillNode,
  createWGSLDispatchGate,
  createWGSLKernelNode,
  type WGSLKernelBinding,
  type WGSLKernelProps
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import type {ImageHazeFitPlan} from './gpu-image-haze-fit';
import {
  HAZE_BAND_COUNT,
  HAZE_CHANNEL_COUNT,
  HAZE_PARAMETERS_WGSL,
  HAZE_RADIX_DIGIT_COUNT,
  HAZE_RANK_COUNT,
  HAZE_SEARCH_CANDIDATE_COUNT,
  HAZE_SKY_KEY_BYTE_COUNT,
  HAZE_WORKGROUP_SIZE
} from './image-haze-fit-parameters';
import {
  getHazeFitInitBody,
  getHazeReweightBody,
  HAZE_COEFFICIENT_WORD_COUNT,
  HAZE_DEHAZE_BODY,
  HAZE_FIT_STATE_WGSL,
  HAZE_FIT_STATE_WORD_COUNT,
  HAZE_OBJECTIVE_WGSL,
  HAZE_REFINE_BODY,
  HAZE_SCORE_BODY
} from './image-haze-solve-kernels';
import {
  getHazeAccumulateBandDeclarations,
  getHazeClassifyBody,
  getHazeLoadBandBody,
  getHazeSummarizeDeclarations,
  HAZE_ACCUMULATE_BAND_BODY,
  HAZE_BAND_WORD_COUNT,
  HAZE_BRIGHT_SKY_COUNT_BODY,
  HAZE_DEPTH_EDGE_BODY,
  HAZE_DEPTH_EDGE_DECLARATIONS,
  HAZE_GROUP_COUNT,
  HAZE_GROUPS_WGSL,
  HAZE_LUMINANCE_RADIX_BODY,
  getHazePickDigitBody,
  HAZE_RADIX_DIGIT_WGSL,
  HAZE_RGB_RADIX_WGSL,
  HAZE_RGB_RADIX_BODY,
  HAZE_RGB_RANKS_BODY,
  HAZE_SKY_CUTOFF_WGSL,
  HAZE_SKY_KEY_WORD_COUNT,
  HAZE_SKY_RANK_BODY,
  HAZE_SKY_SAMPLE_WGSL,
  HAZE_STATISTIC_WORD_COUNT,
  HAZE_SUMMARIZE_BODY
} from './image-haze-statistics-kernels';

const OPERATION = 'GPUImageHazeFit';
const RADIX_SHIFTS = [24, 16, 8, 0] as const;
const SKY_RADIX_SHIFTS = Array.from(
  {length: HAZE_SKY_KEY_BYTE_COUNT},
  (_, index) => 8 * (HAZE_SKY_KEY_BYTE_COUNT - 1 - index)
);
const FIT_DECLARATIONS = HAZE_GROUPS_WGSL + HAZE_FIT_STATE_WGSL + HAZE_PARAMETERS_WGSL;

function readFloat(name: string, view: GraphDataView<'float32'>): WGSLKernelBinding {
  return {name, view, type: 'f32', access: 'read'};
}

function writeFloat(name: string, view: GraphDataView<'float32' | 'float32x3'>): WGSLKernelBinding {
  return {name, view, type: 'f32', access: 'read_write'};
}

function readUint(name: string, view: GraphDataView<'uint32'>): WGSLKernelBinding {
  return {name, view, type: 'u32', access: 'read'};
}

function writeUint(name: string, view: GraphDataView<'uint32'>, atomic = false): WGSLKernelBinding {
  return {name, view, type: atomic ? 'atomic<u32>' : 'u32', access: 'read_write'};
}

/** @internal */
export function createImageHazeFitNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  plan: ImageHazeFitPlan
): readonly GPUCommandNode<Parameters>[] {
  const {id, pixelCount, width, height, depthEdgeRadius, maximumIterations, output} = plan;
  const nodes: GPUCommandNode<Parameters>[] = [];
  const kernel = (suffix: string, props: Omit<WGSLKernelProps<Parameters>, 'id' | 'operation'>) =>
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-${suffix}`,
        operation: OPERATION,
        workgroupSize: HAZE_WORKGROUP_SIZE,
        ...props
      })
    );
  const float = (name: string, length: number) =>
    createTransientView(graph, `${id}-${name}`, 'float32', length);
  const uint = (name: string, length: number) =>
    createTransientView(graph, `${id}-${name}`, 'uint32', length);
  const clear = (suffix: string, view: GraphDataView<'uint32'>, componentCount = view.length) =>
    nodes.push(
      createFillNode(graph, {
        id: `${id}-${suffix}`,
        operation: OPERATION,
        view,
        type: 'u32',
        value: '0u',
        componentCount
      })
    );

  const samples = float('samples', 4 * pixelCount);
  const edges = uint('edges', pixelCount);
  const groups = uint('groups', pixelCount);
  const counts = uint('group-counts', HAZE_GROUP_COUNT);
  const parameters = readFloat('parameters', plan.parameters);
  plan.bands.forEach((band, channel) => {
    const cameraRange = channel === 3 ? plan.cameraRange : undefined;
    kernel(`load-band-${channel}`, {
      invocationCount: pixelCount,
      bindings: [
        readFloat('inputValues', band.values),
        writeFloat('samples', samples),
        ...(band.validity ? [readUint('inputValidity', band.validity)] : []),
        ...(cameraRange
          ? [
              readUint('cameraRangeComplete', cameraRange.complete),
              readUint('skyMask', cameraRange.sky)
            ]
          : [])
      ],
      declarations: IS_FINITE_VALUE_WGSL,
      body: getHazeLoadBandBody(
        channel,
        band.scale,
        band.offset,
        band.noDataValue,
        Boolean(band.validity),
        Boolean(cameraRange)
      )
    });
  });
  kernel('depth-edges', {
    invocationCount: pixelCount,
    bindings: [readFloat('samples', samples), parameters, writeUint('edges', edges)],
    declarations: HAZE_PARAMETERS_WGSL + HAZE_DEPTH_EDGE_DECLARATIONS,
    constants: {IMAGE_WIDTH: width, IMAGE_HEIGHT: height},
    body: HAZE_DEPTH_EDGE_BODY
  });
  let expandedEdges = edges;
  if (depthEdgeRadius > 0) {
    expandedEdges = uint('expanded-edges', pixelCount);
    const edgeValidity = uint('expanded-edge-validity', pixelCount);
    const dilation = new GPURasterDilation({
      id: `${id}-expand-depth-edges`,
      width,
      height,
      radius: depthEdgeRadius,
      mode: 'binary',
      structuringElement: 'square',
      input: {id: 'depth-edges', format: 'uint32', storage: {kind: 'buffer', values: edges}},
      output: expandedEdges,
      outputValidity: edgeValidity
    });
    nodes.push(...captureGraphCommandNodes(graph, () => dilation.addToGraph(graph)));
  }
  kernel('classify-samples', {
    invocationCount: pixelCount,
    bindings: [
      readFloat('samples', samples),
      parameters,
      readUint('edges', expandedEdges),
      writeUint('groups', groups),
      ...(plan.mask ? [readUint('mask', plan.mask)] : []),
      ...(plan.skyMask ? [readUint('skyMask', plan.skyMask)] : [])
    ],
    declarations: HAZE_GROUPS_WGSL + HAZE_PARAMETERS_WGSL,
    body: getHazeClassifyBody(Boolean(plan.mask), Boolean(plan.skyMask))
  });
  nodes.push(
    ...new GPUHistogram({
      id: `${id}-cohort-histogram`,
      input: groups,
      output: counts,
      domain: [0, HAZE_GROUP_COUNT]
    }).getCommandNodes(graph)
  );

  const skyChoice = uint('sky-choice', 1);
  const skyRanks = uint('sky-luminance-rank', HAZE_SKY_KEY_WORD_COUNT + 1);
  const rgbRanks = uint('rgb-ranks', 2 * HAZE_RANK_COUNT);
  const histogram = uint('rank-histogram', HAZE_RANK_COUNT * HAZE_RADIX_DIGIT_COUNT);
  const brightCount = uint('bright-sky-count', 1);
  kernel('prepare-sky-rank', {
    invocationCount: 1,
    bindings: [
      readUint('counts', counts),
      parameters,
      writeUint('skyChoice', skyChoice),
      writeUint('ranks', skyRanks)
    ],
    declarations: HAZE_GROUPS_WGSL + HAZE_PARAMETERS_WGSL,
    body: HAZE_SKY_RANK_BODY
  });
  const commonSamples = [
    readFloat('samples', samples),
    readUint('groups', groups),
    readUint('skyChoice', skyChoice)
  ];
  for (const phase of ['luminance', 'rgb'] as const) {
    if (phase === 'rgb') {
      clear('reset-bright-count', brightCount);
      kernel('count-bright-sky', {
        invocationCount: pixelCount,
        bindings: [
          ...commonSamples,
          readUint('skyRanks', skyRanks),
          writeUint('brightCount', brightCount, true)
        ],
        declarations: HAZE_GROUPS_WGSL + HAZE_SKY_SAMPLE_WGSL + HAZE_SKY_CUTOFF_WGSL,
        body: HAZE_BRIGHT_SKY_COUNT_BODY
      });
      kernel('prepare-rgb-ranks', {
        invocationCount: HAZE_RANK_COUNT,
        bindings: [
          readUint('counts', counts),
          readUint('brightCount', brightCount),
          writeUint('ranks', rgbRanks)
        ],
        declarations: HAZE_GROUPS_WGSL,
        body: HAZE_RGB_RANKS_BODY
      });
    }
    const luminance = phase === 'luminance';
    const selectionCount = luminance ? 1 : HAZE_RANK_COUNT;
    const ranks = luminance ? skyRanks : rgbRanks;
    const wordDeclaration = luminance ? 'override SKY_WORD: u32;' : '';
    for (const shift of luminance ? SKY_RADIX_SHIFTS : RADIX_SHIFTS) {
      const constants = {
        DIGIT_SHIFT: shift % 32,
        ...(luminance ? {SKY_WORD: Math.floor(shift / 32)} : {})
      };
      const prefix = `${phase}-digit-${shift}`;
      clear(`${prefix}-reset`, histogram, selectionCount * HAZE_RADIX_DIGIT_COUNT);
      kernel(`${prefix}-histogram`, {
        invocationCount: pixelCount,
        bindings: [
          ...commonSamples,
          readUint('ranks', ranks),
          writeUint('histogram', histogram, true),
          ...(luminance ? [] : [readUint('skyRanks', skyRanks)])
        ],
        declarations:
          HAZE_GROUPS_WGSL +
          HAZE_SKY_SAMPLE_WGSL +
          HAZE_RADIX_DIGIT_WGSL +
          (luminance ? wordDeclaration : HAZE_SKY_CUTOFF_WGSL + HAZE_RGB_RADIX_WGSL),
        constants,
        body: luminance ? HAZE_LUMINANCE_RADIX_BODY : HAZE_RGB_RADIX_BODY
      });
      kernel(`${prefix}-select`, {
        invocationCount: selectionCount,
        bindings: [writeUint('ranks', ranks), readUint('histogram', histogram)],
        declarations: HAZE_GROUPS_WGSL + 'override DIGIT_SHIFT: u32;' + wordDeclaration,
        constants,
        body: getHazePickDigitBody(luminance)
      });
    }
  }

  const statistics = uint(
    'dark-tail-statistics',
    HAZE_BAND_COUNT * HAZE_CHANNEL_COUNT * HAZE_STATISTIC_WORD_COUNT
  );
  const bands = float('dark-band-table', HAZE_BAND_COUNT * HAZE_BAND_WORD_COUNT);
  // Log ranges have a fixed magnitude bound. The selected upper rank sets each intensity scale.
  const logUnitExponent = getFixedPointMagnitudeUnitExponent(90, pixelCount);
  const headroomBits = getFixedPointHeadroomBits(pixelCount);
  clear('reset-dark-tail-statistics', statistics);
  kernel('accumulate-dark-tail-statistics', {
    invocationCount: pixelCount,
    bindings: [
      readFloat('samples', samples),
      readUint('groups', groups),
      readUint('ranks', rgbRanks),
      writeUint('statistics', statistics, true)
    ],
    declarations:
      HAZE_GROUPS_WGSL + getHazeAccumulateBandDeclarations(logUnitExponent, headroomBits),
    body: HAZE_ACCUMULATE_BAND_BODY
  });
  kernel('summarize-distance-bands', {
    invocationCount: HAZE_BAND_COUNT,
    bindings: [
      readUint('statistics', statistics),
      readUint('counts', counts),
      readUint('ranks', rgbRanks),
      parameters,
      writeFloat('bands', bands)
    ],
    declarations:
      HAZE_GROUPS_WGSL +
      HAZE_PARAMETERS_WGSL +
      getHazeSummarizeDeclarations(logUnitExponent, headroomBits),
    body: HAZE_SUMMARIZE_BODY
  });

  const state = float('fit-state', HAZE_FIT_STATE_WORD_COUNT);
  const weights = float('weights', HAZE_BAND_COUNT * HAZE_CHANNEL_COUNT);
  const coefficients = float('coefficients', HAZE_COEFFICIENT_WORD_COUNT * HAZE_CHANNEL_COUNT);
  const candidateCount = HAZE_CHANNEL_COUNT * HAZE_SEARCH_CANDIDATE_COUNT;
  const scores = float('search-scores', candidateCount);
  const gate = createWGSLDispatchGate(graph, {
    id: `${id}-fit-gate`,
    operation: OPERATION,
    shapes: [
      [candidateCount, HAZE_WORKGROUP_SIZE],
      [HAZE_CHANNEL_COUNT, HAZE_WORKGROUP_SIZE]
    ]
  });
  kernel('initialize-fit', {
    invocationCount: 1,
    bindings: [
      readFloat('bands', bands),
      readUint('ranks', rgbRanks),
      readUint('brightCount', brightCount),
      parameters,
      writeFloat('state', state),
      writeFloat('weights', weights),
      gate.binding
    ],
    declarations: FIT_DECLARATIONS + GET_NAN_WGSL,
    body: getHazeFitInitBody(gate.armWGSL, gate.disarmWGSL)
  });
  const objectiveBindings = [
    parameters,
    readFloat('state', state),
    readFloat('bands', bands),
    readFloat('weights', weights)
  ];
  for (let iteration = 0; iteration < maximumIterations; iteration++) {
    kernel(`score-extinction-${iteration}`, {
      invocationCount: candidateCount,
      ...gate.getGate(0),
      bindings: [...objectiveBindings, writeFloat('scores', scores)],
      declarations: FIT_DECLARATIONS + HAZE_OBJECTIVE_WGSL,
      body: HAZE_SCORE_BODY
    });
    kernel(`refine-extinction-${iteration}`, {
      invocationCount: HAZE_CHANNEL_COUNT,
      ...gate.getGate(1),
      bindings: [
        ...objectiveBindings,
        readFloat('scores', scores),
        writeFloat('coefficients', coefficients)
      ],
      declarations: FIT_DECLARATIONS + HAZE_OBJECTIVE_WGSL,
      body: HAZE_REFINE_BODY
    });
    kernel(`update-robust-fit-${iteration}`, {
      invocationCount: 1,
      bindings: [
        parameters,
        readFloat('bands', bands),
        readFloat('coefficients', coefficients),
        writeFloat('state', state),
        writeFloat('weights', weights),
        gate.binding
      ],
      declarations: FIT_DECLARATIONS,
      body: getHazeReweightBody(gate.disarmWGSL)
    });
  }

  kernel('publish-coefficients', {
    invocationCount: HAZE_CHANNEL_COUNT,
    bindings: [
      readFloat('state', state),
      writeFloat('airlight', output.airlight),
      writeFloat('extinction', output.extinction),
      ...(output.darkRadiance ? [writeFloat('darkRadiance', output.darkRadiance)] : [])
    ],
    declarations: HAZE_FIT_STATE_WGSL + GET_NAN_WGSL,
    body: `
      let fitted = state[stateOffset + FIT_AVAILABLE] != 0.0 && state[stateOffset + FIT_ITERATION_COUNT] > 0.0;
      airlight[airlightOffset + index] = state[stateOffset + FIT_AIRLIGHT + index];
      extinction[extinctionOffset + index] = select(getNaN(), state[stateOffset + FIT_PREVIOUS + 2u * index], fitted);
      ${output.darkRadiance ? 'darkRadiance[darkRadianceOffset + index] = select(getNaN(), state[stateOffset + FIT_PREVIOUS + 2u * index + 1u], fitted);' : ''}
    `
  });
  kernel('dehaze', {
    invocationCount: pixelCount,
    bindings: [
      readFloat('state', state),
      parameters,
      readFloat('samples', samples),
      writeFloat('dehazed', output.dehazed),
      writeUint('validity', output.validity)
    ],
    declarations: FIT_DECLARATIONS + GET_NAN_WGSL,
    body: HAZE_DEHAZE_BODY
  });
  const diagnosticFields = [
    ['skySampleCount', output.skySampleCount, 'brightCount[brightCountOffset]'],
    ['bandCount', output.bandCount, 'u32(state[stateOffset + FIT_BAND_COUNT])'],
    ['approximation', output.status?.approximation, '1u'],
    ['invalidCount', output.status?.invalidCount, 'counts[countsOffset + INVALID_GROUP]']
  ] as const;
  const iterationFields = [
    [
      'complete',
      output.status?.complete,
      'select(0u, 1u, converged && brightCount[brightCountOffset] > 0u)'
    ],
    ['iterationCount', output.status?.iterationCount, 'iterationCount'],
    ['converged', output.status?.converged, 'select(0u, 1u, converged)'],
    [
      'iterationLimitReached',
      output.status?.iterationLimitReached,
      'select(0u, 1u, state[stateOffset + FIT_AVAILABLE] != 0.0 && iterationCount > 0u && !converged)'
    ]
  ] as const;
  for (const [name, fields] of [
    ['diagnostics', diagnosticFields],
    ['iteration-status', iterationFields]
  ] as const) {
    const destinations = fields.flatMap(([field, view, expression]) =>
      view ? [{field, view, expression}] : []
    );
    if (destinations.length > 0) {
      kernel(name, {
        invocationCount: 1,
        bindings: [
          readFloat('state', state),
          readUint('brightCount', brightCount),
          readUint('counts', counts),
          ...destinations.map(({field, view}) => writeUint(`${field}Out`, view))
        ],
        declarations: HAZE_GROUPS_WGSL + HAZE_FIT_STATE_WGSL,
        body: `
          let iterationCount = u32(state[stateOffset + FIT_ITERATION_COUNT]);
          let converged = state[stateOffset + FIT_CONVERGED] > 0.0;
          ${destinations.map(({field, expression}) => `${field}Out[${field}OutOffset] = ${expression};`).join('\n')}
        `
      });
    }
  }
  return nodes;
}
