// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode
} from '@luma.gl/graph/api';
import {GPUReduction, GPUScan, GPUSort} from '@luma.gl/graph/gpu-primitives';
import {getBinarySearchWGSL} from '../../analysis-core/kernels/binary-search-wgsl';
import {validateMaximumCount} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding as bind,
  getWGSLFloatLiteral
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {GET_NAN_WGSL, IS_FINITE_FLOAT_WGSL} from '../../analysis-core/kernels/wgsl-common';
import type {GPUViewFactorHitsProps} from './gpu-view-factor-hits';
import {
  COUNT_VIEW_FACTOR_HITS_BODY,
  getEmitViewFactorHitsWGSL,
  RECIPROCITY_BODY,
  RECIPROCITY_SEARCH_WGSL,
  TRACE_VIEW_FACTOR_WGSL,
  VIEW_FACTOR_GRID_WGSL,
  VIEW_FACTOR_SORT_WGSL
} from './view-factor-hits-kernels';
import {
  MAXIMUM_CELL_SIZE,
  MAXIMUM_SCALED_ELEVATION,
  MINIMUM_CELL_SIZE,
  VIEW_FACTOR_PARAMETERS_WGSL
} from './view-factor-radiosity-parameters';

const OPERATION = 'GPUViewFactorHits';

type ViewFactorHitPlan = Pick<
  GPUViewFactorHitsProps,
  'parameters' | 'elevation' | 'output' | 'samplesPerElement'
> & {
  width: number;
  height: number;
  elementCount: number;
  elementsPerCell: number;
  maximumRayCells: number;
  capacity: number;
};

export function getViewFactorHitNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  plan: ViewFactorHitPlan,
  primitiveAllowance: number
): GPUCommandNode<Parameters>[] {
  const {
    width,
    height,
    elementCount,
    elementsPerCell,
    samplesPerElement,
    capacity,
    maximumRayCells,
    elevation,
    parameters,
    output
  } = plan;
  const {status} = output;
  const cellCount = width * height;
  const rayCount = elementCount * samplesPerElement;
  const elevations = createTransientView(graph, `${id}-elevations`, 'uint32', cellCount);
  const invalidRows = createTransientView(graph, `${id}-invalid-rows`, 'uint32', cellCount);
  const keys = createTransientView(graph, `${id}-ray-keys`, 'uint32', rayCount);
  const payload = createTransientView(graph, `${id}-ray-payload`, 'uint32', rayCount);
  const sortedKeys = createTransientView(graph, `${id}-sorted-keys`, 'uint32', rayCount);
  const sortedPayload = createTransientView(graph, `${id}-sorted-payload`, 'uint32', rayCount);
  const requiredRows = createTransientView(
    graph,
    `${id}-required-rows`,
    'uint32',
    elementCount + 1
  );
  const requiredOffsets = createTransientView(
    graph,
    `${id}-required-offsets`,
    'uint32',
    elementCount + 1
  );
  const unresolvedRows = createTransientView(
    graph,
    `${id}-unresolved-rows`,
    'uint32',
    elementCount
  );
  const escapedSamples = createTransientView(
    graph,
    `${id}-escaped-samples`,
    'uint32',
    elementCount
  );
  const gridConstants = {WIDTH: width, HEIGHT: height, ELEMENTS_PER_CELL: elementsPerCell};
  const sortConstants = {ELEMENT_COUNT: elementCount, SAMPLES_PER_ELEMENT: samplesPerElement};
  const sort = new GPUSort({
    id: `${id}-sort-rays`,
    keys,
    values: payload,
    outputKeys: sortedKeys,
    outputValues: sortedPayload,
    algorithm: 'radix',
    keyBits: Math.ceil(Math.log2(elementCount * (elementCount + 4)))
  }).getCommandNodes(graph);
  const scan = new GPUScan({
    id: `${id}-scan-rows`,
    input: requiredRows,
    output: requiredOffsets
  }).getCommandNodes(graph);
  const invalid = new GPUReduction({
    id: `${id}-sum-invalid`,
    input: invalidRows,
    output: status.invalidCount,
    operation: 'sum'
  }).getCommandNodes(graph);
  const unresolved = new GPUReduction({
    id: `${id}-sum-unresolved`,
    input: unresolvedRows,
    output: status.unresolvedCount,
    operation: 'sum'
  }).getCommandNodes(graph);
  validateMaximumCount(
    id,
    'sort, scan and reduction command node count',
    sort.length + scan.length + invalid.length + unresolved.length,
    primitiveAllowance
  );
  const hasCapacity = capacity > 0;
  const searchSortedKeys = getBinarySearchWGSL('sortedKeys');
  const statusValues = {
    count: 'min(required, CAPACITY)',
    requiredCount: 'required',
    overflow: 'u32(overflowed)',
    complete:
      'u32(!overflowed && invalidCount[invalidCountOffset] == 0u && unresolvedCount[unresolvedCountOffset] == 0u)',
    approximation: '1u'
  } as const;
  const statusWrites = Object.keys(statusValues) as (keyof typeof statusValues)[];

  return [
    createWGSLKernelNode(graph, {
      id: `${id}-prepare-dsm`,
      operation: OPERATION,
      invocationCount: cellCount,
      bindings: [
        {...bind('raw', elevation.storage.values), type: 'u32'},
        bind('parameters', parameters),
        bind('elevations', elevations, 'read_write'),
        bind('invalidRows', invalidRows, 'read_write'),
        ...(elevation.validity ? [bind('inputValidity', elevation.validity)] : [])
      ],
      declarations: `${IS_FINITE_FLOAT_WGSL}${VIEW_FACTOR_PARAMETERS_WGSL}
const MINIMUM_CELL_SIZE: f32 = ${getWGSLFloatLiteral(MINIMUM_CELL_SIZE)};
const MAXIMUM_CELL_SIZE: f32 = ${getWGSLFloatLiteral(MAXIMUM_CELL_SIZE)};
const MAXIMUM_ELEVATION: f32 = ${getWGSLFloatLiteral(MAXIMUM_SCALED_ELEVATION)};`,
      body: /* wgsl */ `
  let rawBits = raw[rawOffset + index];
  let rawMagnitude = rawBits & 0x7fffffffu;
  let sizes = cellSizes();
  let scale = elevationScale();
  let scaleBits = bitcast<u32>(scale) & 0x7fffffffu;
  let noDataBits = rawNoDataBits();
  let noDataMagnitude = noDataBits & 0x7fffffffu;
  var valid = isFiniteFloat(sizes.x) && isFiniteFloat(sizes.y) &&
    all(sizes >= vec2f(MINIMUM_CELL_SIZE)) && all(sizes <= vec2f(MAXIMUM_CELL_SIZE)) &&
    scaleBits >= 0x00800000u && scaleBits < 0x7f800000u && noDataMagnitude != 0x7f800000u &&
    rawMagnitude < 0x7f800000u
    ${elevation.validity ? '&& inputValidity[inputValidityOffset + index] != 0u' : ''};
  if (valid && noDataMagnitude < 0x7f800000u) {
    // Compare the stored words so a subnormal sentinel cannot match zero on an FTZ adapter.
    valid = rawBits != noDataBits && (noDataMagnitude != 0u || rawMagnitude != 0u);
  }
  if (valid) {
    let scaledHeight = bitcast<f32>(rawBits) * scale;
    valid = isFiniteFloat(scaledHeight) && abs(scaledHeight) <= MAXIMUM_ELEVATION;
  }
  // Store raw heights. Applying the scale before subtraction could erase a real wall.
  elevations[elevationsOffset + index] = select(0x7fc00000u, rawBits, valid);
  invalidRows[invalidRowsOffset + index] = u32(!valid);`
    }),
    ...invalid,
    createWGSLKernelNode(graph, {
      id: `${id}-element-area`,
      operation: OPERATION,
      invocationCount: elementCount,
      bindings: [
        bind('parameters', parameters),
        bind('elevations', elevations),
        bind('area', output.area, 'read_write')
      ],
      declarations: `${VIEW_FACTOR_PARAMETERS_WGSL}${VIEW_FACTOR_GRID_WGSL}`,
      constants: gridConstants,
      body: /* wgsl */ `
  let facet = getFacet(index, elevationScale());
  if (facet.normalSign == 0) {
    area[areaOffset + index] = 0.0;
    return;
  }
  let sizes = cellSizes();
  let columnSize = sizes.x;
  let rowSize = sizes.y;
  var facetArea = columnSize * rowSize;
  if (facet.face != 0u) {
    facetArea = facet.rise * select(columnSize, rowSize, facet.face == 1u);
  }
  area[areaOffset + index] = facetArea;`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-trace-rays`,
      operation: OPERATION,
      invocationCount: rayCount,
      bindings: [
        bind('elevations', elevations),
        bind('parameters', parameters),
        bind('keys', keys, 'read_write'),
        bind('payload', payload, 'read_write')
      ],
      declarations: `${VIEW_FACTOR_PARAMETERS_WGSL}${TRACE_VIEW_FACTOR_WGSL}`,
      constants: {...gridConstants, ...sortConstants, MAXIMUM_RAY_CELLS: maximumRayCells},
      body: /* wgsl */ `
  let element = index / SAMPLES_PER_ELEMENT;
  let scale = elevationScale();
  let outcome = traceFacetRay(getFacet(element, scale), index % SAMPLES_PER_ELEMENT, element, scale);
  keys[keysOffset + index] = sortKey(element, outcome);
  payload[payloadOffset + index] = index;`
    }),
    ...sort,
    createWGSLKernelNode(graph, {
      id: `${id}-count-hits`,
      operation: OPERATION,
      invocationCount: elementCount + 1,
      bindings: [
        bind('sortedKeys', sortedKeys),
        bind('requiredRows', requiredRows, 'read_write'),
        bind('unresolvedRows', unresolvedRows, 'read_write'),
        bind('escapedSamples', escapedSamples, 'read_write'),
        bind('skyFraction', output.skyFraction, 'read_write'),
        bind('belowHorizonEscapeFraction', output.belowHorizonEscapeFraction, 'read_write')
      ],
      declarations: `${VIEW_FACTOR_SORT_WGSL}${GET_NAN_WGSL}\n${searchSortedKeys}`,
      constants: sortConstants,
      body: COUNT_VIEW_FACTOR_HITS_BODY
    }),
    ...scan,
    ...unresolved,
    createWGSLKernelNode(graph, {
      id: `${id}-publish-offsets`,
      operation: OPERATION,
      invocationCount: elementCount + 1,
      bindings: [
        bind('requiredOffsets', requiredOffsets),
        bind('offsets', output.offsets, 'read_write')
      ],
      declarations: 'override CAPACITY: u32;',
      constants: {CAPACITY: capacity},
      body: 'offsets[offsetsOffset + index] = min(requiredOffsets[requiredOffsetsOffset + index], CAPACITY);'
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-publish-hits`,
      operation: OPERATION,
      invocationCount: elementCount,
      bindings: [
        bind('requiredOffsets', requiredOffsets),
        bind('escapedSamples', escapedSamples),
        bind('unresolvedRows', unresolvedRows),
        bind('rowSum', output.rowSum, 'read_write'),
        bind('validity', output.validity, 'read_write'),
        ...(hasCapacity
          ? [
              bind('sortedKeys', sortedKeys),
              bind('targets', output.targets, 'read_write'),
              bind('weights', output.weights, 'read_write')
            ]
          : [])
      ],
      declarations: `override CAPACITY: u32;
${GET_NAN_WGSL}
${VIEW_FACTOR_SORT_WGSL}
${hasCapacity ? searchSortedKeys : ''}`,
      constants: {
        CAPACITY: capacity,
        SAMPLES_PER_ELEMENT: samplesPerElement,
        ...(hasCapacity ? {ELEMENT_COUNT: elementCount} : {})
      },
      body: getEmitViewFactorHitsWGSL(hasCapacity)
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-reciprocity`,
      operation: OPERATION,
      invocationCount: elementCount,
      bindings: [
        bind('reciprocityError', output.reciprocityError, 'read_write'),
        ...(hasCapacity
          ? [
              bind('offsets', output.offsets),
              bind('area', output.area),
              bind('targets', output.targets),
              bind('weights', output.weights)
            ]
          : [])
      ],
      declarations: hasCapacity ? RECIPROCITY_SEARCH_WGSL : '',
      body: hasCapacity
        ? RECIPROCITY_BODY
        : 'reciprocityError[reciprocityErrorOffset + index] = 0.0;'
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-publish-status`,
      operation: OPERATION,
      invocationCount: 1,
      bindings: [
        bind('requiredOffsets', requiredOffsets),
        bind('invalidCount', status.invalidCount),
        bind('unresolvedCount', status.unresolvedCount),
        ...statusWrites.map(name => bind(name, status[name], 'read_write'))
      ],
      declarations: 'override ELEMENT_COUNT: u32; override CAPACITY: u32;',
      constants: {ELEMENT_COUNT: elementCount, CAPACITY: capacity},
      body: `
  let required = requiredOffsets[requiredOffsetsOffset + ELEMENT_COUNT];
  let overflowed = required > CAPACITY;
  ${statusWrites.map(name => `${name}[${name}Offset] = ${statusValues[name]};`).join('\n  ')}`
    })
  ];
}
