// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUReduction} from '@luma.gl/graph/gpu-primitives';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {createWGSLKernelNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {ORDER_STATISTIC_WGSL} from '../../dataframe-analysis/column-classification/order-statistic-wgsl';
import {
  GPU_POLYGON_RASTERIZATION_NO_ZONE,
  type GPUPolygonRasterizationProps
} from '../../raster-analysis/polygon-rasterization/index';
import type {GPURoofStatisticsOutput} from './roof-statistics-recipe';

const OPERATION = 'GPURoofStatisticsRecipe';
const NO_ZONE_DECLARATION = `const NO_ZONE: u32 = ${GPU_POLYGON_RASTERIZATION_NO_ZONE}u;`;

/**
 * Reverses all four GeoArrow levels, so the rasterizer's lowest row is the original highest row.
 * Reversing vertex traversal leaves crossings unchanged: the rasterizer always orients each
 * nonhorizontal edge bottom-to-top before computing its crossing.
 */
export function getReversedRoofFootprints<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  footprints: GPURoofStatisticsPropsFootprints
) {
  const positions = createTransientView(
    graph,
    `${id}-reverse-positions`,
    'float32x2',
    footprints.positions.length
  );
  const positionsNode = createWGSLKernelNode(graph, {
    id: `${id}-reverse-position-order`,
    operation: OPERATION,
    invocationCount: positions.length,
    bindings: [
      {name: 'positionsIn', view: footprints.positions, type: 'u32', access: 'read'},
      {name: 'positionsOut', view: positions, type: 'u32', access: 'read_write'}
    ],
    body: /* wgsl */ `
  let reversed = 2u * (INVOCATION_COUNT - 1u - index);
  positionsOut[positionsOutOffset + 2u * index] = positionsIn[positionsInOffset + reversed];
  positionsOut[positionsOutOffset + 2u * index + 1u] = positionsIn[positionsInOffset + reversed + 1u];`
  });
  const nodes = [positionsNode];
  function reverseOffsets(name: string, source: GraphDataView<'uint32'>) {
    const reversed = createTransientView(graph, `${id}-reverse-${name}`, 'uint32', source.length);
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-reverse-${name}-order`,
        operation: OPERATION,
        invocationCount: source.length,
        bindings: [
          {name: 'offsetsIn', view: source, type: 'u32', access: 'read'},
          {name: 'offsetsOut', view: reversed, type: 'u32', access: 'read_write'}
        ],
        body: /* wgsl */ `
  let last = INVOCATION_COUNT - 1u;
  offsetsOut[offsetsOutOffset + index] =
    offsetsIn[offsetsInOffset + last] - offsetsIn[offsetsInOffset + last - index];`
      })
    );
    return reversed;
  }
  const featureOffsets = reverseOffsets('feature-offsets', footprints.featureOffsets);
  const polygonOffsets = reverseOffsets('polygon-offsets', footprints.polygonOffsets);
  const ringOffsets = reverseOffsets('ring-offsets', footprints.ringOffsets);
  return {
    nodes,
    footprints: {
      positions,
      featureOffsets,
      polygonOffsets,
      ringOffsets,
      crossingCapacity: footprints.crossingCapacity
    }
  };
}

type GPURoofStatisticsPropsFootprints = Pick<
  GPUPolygonRasterizationProps,
  'positions' | 'featureOffsets' | 'polygonOffsets' | 'ringOffsets' | 'crossingCapacity'
>;

export function getRoofParameterValidationNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  parameters: {
    rasterization: GraphDataView<'float32'>;
    derivatives: GraphDataView<'float32'>;
    expected: {rasterization: Float32Array; derivatives: Float32Array};
  },
  placementInvalid: GraphDataView<'uint32'>,
  derivativeInvalid: GraphDataView<'uint32'>
) {
  const placementWords = new Uint32Array(parameters.expected.rasterization.buffer);
  const derivativeWords = new Uint32Array(parameters.expected.derivatives.buffer);
  const gridWords = [
    ...Array.from(placementWords, (value, word) => ({binding: 'rasterization', word, value})),
    ...[0, 1, 5, 6].map(word => ({binding: 'derivatives', word, value: derivativeWords[word]}))
  ].map((entry, index) => ({...entry, constant: `GRID_WORD_${index}`}));
  const checkWords = (name: string) =>
    gridWords
      .filter(({binding}) => binding === name)
      .map(({binding, word, constant}) => `${binding}[${binding}Offset + ${word}u] == ${constant}`)
      .join(' &&\n    ');
  return createWGSLKernelNode(graph, {
    id: `${id}-validate-parameters`,
    operation: OPERATION,
    invocationCount: 1,
    bindings: [
      {name: 'rasterization', view: parameters.rasterization, type: 'u32', access: 'read'},
      {name: 'derivatives', view: parameters.derivatives, type: 'u32', access: 'read'},
      {name: 'placementInvalid', view: placementInvalid, type: 'u32', access: 'read_write'},
      {name: 'derivativeInvalid', view: derivativeInvalid, type: 'u32', access: 'read_write'}
    ],
    constants: Object.fromEntries(gridWords.map(({constant, value}) => [constant, value])),
    declarations: `${IS_FINITE_VALUE_WGSL}
${gridWords.map(({constant}) => `override ${constant}: u32;`).join('\n')}`,
    body: /* wgsl */ `
  let placementMatches = ${checkWords('rasterization')};
  let derivativesMatch = ${checkWords('derivatives')};
  let zFactor = bitcast<f32>(derivatives[derivativesOffset + 2u]);
  placementInvalid[placementInvalidOffset] = u32(!placementMatches);
  derivativeInvalid[derivativeInvalidOffset] =
    u32(!derivativesMatch || !isFiniteValue(zFactor) || zFactor <= 0.0);`
  });
}

export function getRoofZoneNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  footprintCount: number,
  inputs: {
    forwardZones: GraphDataView<'uint32'>;
    reverseZones: GraphDataView<'uint32'>;
    forwardOverflow: GraphDataView<'uint32'>;
    reverseOverflow: GraphDataView<'uint32'>;
    placementInvalid: GraphDataView<'uint32'>;
  },
  output: {
    zones: GraphDataView<'uint32'>;
    unresolvedCount: GraphDataView<'uint32'>;
    candidateOverflow: GraphDataView<'uint32'>;
  }
) {
  const overflowBindings = [
    {name: 'forwardOverflow', view: inputs.forwardOverflow, type: 'u32', access: 'read'},
    {name: 'reverseOverflow', view: inputs.reverseOverflow, type: 'u32', access: 'read'},
    {name: 'placementInvalid', view: inputs.placementInvalid, type: 'u32', access: 'read'}
  ] as const;
  const overflowSource =
    'forwardOverflow[forwardOverflowOffset] != 0u || reverseOverflow[reverseOverflowOffset] != 0u';
  const overlaps = createTransientView(graph, `${id}-overlaps`, 'uint32', output.zones.length);
  return [
    createWGSLKernelNode(graph, {
      id: `${id}-detect-overlap`,
      operation: OPERATION,
      invocationCount: output.zones.length,
      bindings: [
        ...overflowBindings,
        {name: 'forwardZones', view: inputs.forwardZones, type: 'u32', access: 'read'},
        {name: 'reverseZones', view: inputs.reverseZones, type: 'u32', access: 'read'},
        {name: 'overlaps', view: overlaps, type: 'u32', access: 'read_write'}
      ],
      declarations: NO_ZONE_DECLARATION,
      body: /* wgsl */ `
  if (${overflowSource} || placementInvalid[placementInvalidOffset] != 0u) {
    overlaps[overlapsOffset + index] = 0u;
    return;
  }
  let lowest = forwardZones[forwardZonesOffset + index];
  let reversed = reverseZones[reverseZonesOffset + index];
  var highest = NO_ZONE;
  if (reversed != NO_ZONE) { highest = ${footprintCount - 1}u - reversed; }
  overlaps[overlapsOffset + index] = u32(lowest != highest);`
    }),
    ...new GPUReduction({
      id: `${id}-count-overlaps`,
      input: overlaps,
      output: output.unresolvedCount,
      operation: 'sum'
    }).getCommandNodes(graph),
    createWGSLKernelNode(graph, {
      id: `${id}-publish-zones`,
      operation: OPERATION,
      invocationCount: output.zones.length,
      bindings: [
        ...overflowBindings,
        {name: 'forwardZones', view: inputs.forwardZones, type: 'u32', access: 'read'},
        {name: 'unresolved', view: output.unresolvedCount, type: 'u32', access: 'read'},
        {name: 'zonesOut', view: output.zones, type: 'u32', access: 'read_write'},
        {
          name: 'candidateOverflow',
          view: output.candidateOverflow,
          type: 'u32',
          access: 'read_write'
        }
      ],
      declarations: NO_ZONE_DECLARATION,
      body: /* wgsl */ `
  let overflowed = ${overflowSource};
  let unavailable = overflowed || placementInvalid[placementInvalidOffset] != 0u ||
    unresolved[unresolvedOffset] != 0u;
  zonesOut[zonesOutOffset + index] = select(forwardZones[forwardZonesOffset + index], NO_ZONE, unavailable);
  if (index == 0u) { candidateOverflow[candidateOverflowOffset] = u32(overflowed); }`
    })
  ];
}

/** A slope contributes only if the entire Horn stencil belongs to one footprint. */
export function getRoofSlopeValidityNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  grid: GPURasterMetadata,
  zones: GraphDataView<'uint32'>,
  derivativeInvalid: GraphDataView<'uint32'>,
  derivativeValidity: GraphDataView<'uint32'>,
  slopeValidity: GraphDataView<'uint32'>
) {
  const {width, height: rowCount} = grid;
  return createWGSLKernelNode(graph, {
    id: `${id}-slope-support`,
    operation: OPERATION,
    variant: 'interior-stencil',
    invocationCount: width * rowCount,
    bindings: [
      {name: 'zones', view: zones, type: 'u32', access: 'read'},
      {name: 'derivativeInvalid', view: derivativeInvalid, type: 'u32', access: 'read'},
      {name: 'derivativeValidity', view: derivativeValidity, type: 'u32', access: 'read'},
      {name: 'slopeValidity', view: slopeValidity, type: 'u32', access: 'read_write'}
    ],
    declarations: /* wgsl */ `
const WIDTH: u32 = ${width}u;
const HEIGHT: u32 = ${rowCount}u;
${NO_ZONE_DECLARATION}`,
    body: /* wgsl */ `
  let column = index % WIDTH;
  let row = index / WIDTH;
  let zone = zones[zonesOffset + index];
  slopeValidity[slopeValidityOffset + index] = 0u;
  if (zone == NO_ZONE || column == 0u || column + 1u >= WIDTH || row == 0u || row + 1u >= HEIGHT ||
      derivativeInvalid[derivativeInvalidOffset] != 0u || derivativeValidity[derivativeValidityOffset + index] == 0u) {
    return;
  }
  let first = index - WIDTH - 1u;
  for (var neighborRow = 0u; neighborRow < 3u; neighborRow++) {
    for (var neighborColumn = 0u; neighborColumn < 3u; neighborColumn++) {
      if (zones[zonesOffset + first + neighborRow * WIDTH + neighborColumn] != zone) { return; }
    }
  }
  slopeValidity[slopeValidityOffset + index] = 1u;`
  });
}

export function getRoofStatisticsStatusNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  status: GPURoofStatisticsOutput['status'],
  inputs: {
    distributionComplete: GraphDataView<'uint32'>;
    invalidEdges: GraphDataView<'uint32'>;
    placementInvalid: GraphDataView<'uint32'>;
    derivativeInvalid: GraphDataView<'uint32'>;
    unresolvedCount: GraphDataView<'uint32'>;
    probabilities?: GraphDataView<'float32'>;
  }
) {
  const {
    distributionComplete,
    invalidEdges,
    placementInvalid,
    derivativeInvalid,
    unresolvedCount,
    probabilities
  } = inputs;
  return createWGSLKernelNode(graph, {
    id: `${id}-status`,
    operation: OPERATION,
    variant: 'status',
    // addRoofStatisticsRecipe validates heightProbabilities.length against MAXIMUM_PROBABILITY_COUNT = 32.
    // contract-allow: single-invocation Checks at most 32 requested probabilities.
    invocationCount: 1,
    bindings: [
      {name: 'distributionComplete', view: distributionComplete, type: 'u32', access: 'read'},
      {name: 'invalidEdges', view: invalidEdges, type: 'u32', access: 'read'},
      {name: 'placementInvalid', view: placementInvalid, type: 'u32', access: 'read'},
      {name: 'derivativeInvalid', view: derivativeInvalid, type: 'u32', access: 'read'},
      {name: 'unresolved', view: unresolvedCount, type: 'u32', access: 'read'},
      ...(probabilities
        ? [{name: 'probabilities', view: probabilities, type: 'f32', access: 'read'} as const]
        : []),
      {name: 'complete', view: status.complete, type: 'u32', access: 'read_write'},
      {name: 'invalidInput', view: status.invalidInput, type: 'u32', access: 'read_write'}
    ],
    declarations: probabilities ? ORDER_STATISTIC_WGSL : '',
    body: /* wgsl */ `
  var invalid = invalidEdges[invalidEdgesOffset] != 0u || placementInvalid[placementInvalidOffset] != 0u ||
    derivativeInvalid[derivativeInvalidOffset] != 0u;
  ${
    probabilities
      ? `for (var probabilityIndex = 0u; probabilityIndex < ${probabilities.length}u; probabilityIndex++) {
    invalid = !isOrderStatisticProbability(probabilities[probabilitiesOffset + probabilityIndex]) || invalid;
  }`
      : ''
  }
  invalidInput[invalidInputOffset] = u32(invalid);
  complete[completeOffset] = u32(distributionComplete[distributionCompleteOffset] != 0u &&
    unresolved[unresolvedOffset] == 0u && !invalid);`
  });
}
