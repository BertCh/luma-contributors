// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode
} from '@luma.gl/graph/api';
import {GPUAdaptiveSpMV, GPUReduction} from '@luma.gl/graph/gpu-primitives';
import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  createWGSLDispatchGate,
  createWGSLKernelNode,
  getWGSLKernelBinding as bind
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {GET_NAN_WGSL} from '../../analysis-core/kernels/wgsl-common';
import type {GPUGraphSignalFilterProps} from './gpu-graph-signal-filter';
import {
  getFilterKindsWGSL,
  getGraphSignalFirstBasisBody,
  getValidateFilterParametersWGSL,
  getValidateGraphSignalBody,
  GRAPH_SIGNAL_ACCUMULATE_BODY,
  GRAPH_SIGNAL_CHEBYSHEV_BODY,
  GRAPH_SIGNAL_COEFFICIENT_BODY,
  GRAPH_SIGNAL_COEFFICIENT_WGSL,
  GRAPH_SIGNAL_CONTROL_LENGTH,
  GRAPH_SIGNAL_CONTROL_WGSL,
  GRAPH_SIGNAL_FINALIZE_VALUES_WGSL,
  GRAPH_SIGNAL_POWER_ROW_BODY,
  NORMALIZE_GRAPH_SIGNAL_BODY,
  VALIDATE_GRAPH_SIGNAL_WGSL,
  VALIDATE_WEIGHTED_GRAPH_SIGNAL_WGSL
} from './graph-signal-filter-kernels';
import {GPU_GRAPH_SIGNAL_FILTER_MAXIMUM_ROW_LENGTH} from './graph-signal-filter-parameters';

const OPERATION = 'GPUGraphSignalFilter';
// Public packed scalar-row and workgroup-row SpMV use one dispatch per block of 4096 rows.
const SPMV_ROW_BLOCK_LENGTH = 4096;
// Short CSR rows use one lane each to avoid launching a whole workgroup per road vertex.
const SPMV_SCALAR_ROW_AVERAGE_LENGTH = 16;
const REDUCTION_ROW_BLOCK_LENGTH = 256;

function getReductionShapes(vertexCount: number): [number, number][] {
  const shapes: [number, number][] = [];
  let length = vertexCount;
  do {
    shapes.push([length, REDUCTION_ROW_BLOCK_LENGTH]);
    length = Math.ceil(length / REDUCTION_ROW_BLOCK_LENGTH);
  } while (length > 1);
  // The indirect helper takes a layout with at least two lanes. The resulting one workgroup
  // still runs the upstream finalizer with its own one-lane shader.
  shapes.push([2, 2]);
  return shapes;
}

export function getGraphSignalFilterCommandNodeCount(
  vertexCount: number,
  edgeCount: number,
  maximumIterations: number,
  polynomialDegree: number
): number {
  const reductionCount = getReductionShapes(vertexCount).length;
  const multiplyCount = Math.ceil(vertexCount / SPMV_ROW_BLOCK_LENGTH);
  const power = maximumIterations > 0;
  const filter = polynomialDegree > 0;
  const baseCount = 5 + reductionCount;
  if (edgeCount === 0 || (!power && !filter)) return baseCount;
  const powerCount = power ? 1 + maximumIterations * (multiplyCount + reductionCount + 2) : 0;
  const filterCount = filter ? 3 + polynomialDegree * (multiplyCount + 2) : 0;
  return baseCount + 1 + powerCount + filterCount;
}

export function getGraphSignalFilterNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  plan: Required<Omit<GPUGraphSignalFilterProps, 'id'>>,
  vertexCount: number
): GPUCommandNode<Parameters>[] {
  const {topology, signal, parameters, filters, polynomialDegree, maximumIterations, output} = plan;
  const {offsets, neighbors, weights} = topology;
  const {filtered, validity, lambdaUpperBound, status} = output;
  const edgeCount = neighbors.length;
  const hasEdges = edgeCount > 0;
  const power = hasEdges && maximumIterations > 0;
  const filter = hasEdges && polynomialDegree > 0;
  const valueCount = vertexCount * filters.length;
  const filterKinds = getFilterKindsWGSL(filters);
  const rowData =
    power || filter
      ? createTransientView(graph, `${id}-row-data`, 'float32x2', vertexCount)
      : undefined;
  const invalidRows = createTransientView(graph, `${id}-invalid-rows`, 'uint32', vertexCount);
  const activeRows = power
    ? createTransientView(graph, `${id}-active-rows`, 'uint32', vertexCount)
    : undefined;
  const control = createTransientView(
    graph,
    `${id}-control`,
    'uint32',
    GRAPH_SIGNAL_CONTROL_LENGTH
  );
  const weightedViews = hasEdges ? [bind('neighbors', neighbors), bind('weights', weights)] : [];
  const certificate = topology.status?.complete;
  const nodes: GPUCommandNode<Parameters>[] = [
    createWGSLKernelNode(graph, {
      id: `${id}-validate-vertices`,
      operation: OPERATION,
      invocationCount: vertexCount,
      bindings: [
        bind('signal', signal),
        bind('offsets', offsets),
        ...weightedViews,
        ...(rowData ? [bind('rowData', rowData, 'read_write')] : []),
        bind('invalidRows', invalidRows, 'read_write'),
        ...(activeRows ? [bind('activeRows', activeRows, 'read_write')] : [])
      ],
      declarations: hasEdges ? VALIDATE_WEIGHTED_GRAPH_SIGNAL_WGSL : VALIDATE_GRAPH_SIGNAL_WGSL,
      constants: {VERTEX_COUNT: vertexCount, EDGE_COUNT: edgeCount},
      body: getValidateGraphSignalBody(hasEdges, Boolean(rowData), Boolean(activeRows))
    }),
    ...new GPUReduction({
      id: `${id}-reduce-invalid-vertices`,
      input: invalidRows,
      output: status.invalidCount,
      operation: 'sum'
    }).getCommandNodes(graph)
  ];

  const vectors = rowData
    ? ['first', 'second'].map(parity =>
        createTransientView(graph, `${id}-${parity}-vector`, 'float32', vertexCount)
      )
    : undefined;
  const sparseProduct = vectors
    ? createTransientView(graph, `${id}-sparse-product`, 'float32', vertexCount)
    : undefined;
  const normalizedWeights = vectors
    ? createTransientView(graph, `${id}-normalized-weights`, 'float32', edgeCount)
    : undefined;
  const strategy =
    edgeCount <= SPMV_SCALAR_ROW_AVERAGE_LENGTH * vertexCount ? 'scalar-row' : 'workgroup-row';
  const multipliers =
    vectors && sparseProduct && normalizedWeights
      ? vectors.map(
          (vector, parity) =>
            new GPUAdaptiveSpMV({
              id: `${id}-multiply-${parity}`,
              rowOffsets: offsets,
              columnIndices: neighbors,
              values: normalizedWeights,
              vector,
              output: sparseProduct,
              columns: vertexCount,
              strategy
            })
        )
      : [];
  const multiplyNodes = multipliers.map(producer => producer.getCommandNodes(graph));
  const multiplyShapes = multipliers.map((producer, parity) => {
    const scheduleDetails = producer.explain(graph);
    const schedule = multiplyNodes[parity];
    validateRequirement(
      id,
      scheduleDetails.strategy === strategy &&
        schedule.length === Math.ceil(vertexCount / SPMV_ROW_BLOCK_LENGTH),
      'packed CSR multiply must emit one command per 4096-vertex block'
    );
    return schedule.map(node => {
      const groups = node.workload?.maximumWorkgroupCount ?? 0;
      validateRequirement(
        id,
        node.type === 'compute' &&
          !node.condition &&
          !node.dependsOn?.length &&
          node.workload?.commandCount === 1 &&
          groups >= 1 &&
          groups <= graph.device.limits.maxComputeWorkgroupsPerDimension,
        'packed CSR multiply must use one ungated one-dimensional dispatch per block'
      );
      return [groups * scheduleDetails.workgroupSize, scheduleDetails.workgroupSize] as const;
    });
  });
  const sparseShapes = multiplyShapes[0] ?? [];
  validateRequirement(
    id,
    multiplyShapes.every(
      shapes =>
        shapes.length === sparseShapes.length &&
        shapes.every(
          ([count, size], index) =>
            count === sparseShapes[index][0] && size === sparseShapes[index][1]
        )
    ),
    'packed CSR multiply must use matching dispatch layouts for both recurrence buffers'
  );
  const reductionShapes = power ? getReductionShapes(vertexCount) : [];
  const dispatch = vectors
    ? createWGSLDispatchGate(graph, {
        id: `${id}-dispatch`,
        operation: OPERATION,
        shapes: [
          [vertexCount],
          [valueCount],
          ...sparseShapes,
          ...reductionShapes,
          ...(filter ? [[filters.length * polynomialDegree] as const] : [])
        ]
      })
    : undefined;
  const multiplySlot = 2;
  const reductionSlot = multiplySlot + sparseShapes.length;
  const coefficientSlot = reductionSlot + reductionShapes.length;

  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-initialize`,
      operation: OPERATION,
      invocationCount: 1,
      bindings: [
        bind('invalidCount', status.invalidCount),
        bind('parameters', parameters),
        bind('control', control, 'read_write'),
        ...(certificate ? [bind('certificate', certificate)] : []),
        ...(dispatch ? [dispatch.binding] : [])
      ],
      declarations: `${GRAPH_SIGNAL_CONTROL_WGSL}${getValidateFilterParametersWGSL(filters)}`,
      body: /* wgsl */ `
  let inputIncomplete = ${certificate ? 'certificate[certificateOffset] != 1u' : 'false'};
  let usable = !inputIncomplete && invalidCount[invalidCountOffset] == 0u && validParameters();
  let runPower = usable && ${power};
  control[controlOffset + USABLE] = u32(usable);
  control[controlOffset + INPUT_INCOMPLETE] = u32(inputIncomplete);
  control[controlOffset + ITERATION_COUNT] = 0u;
  control[controlOffset + CONVERGED] = u32(usable && ${!hasEdges});
  control[controlOffset + LAMBDA_BITS] = bitcast<u32>(${hasEdges ? '2.0 * BOUND_PADDING' : '0.0f'});
  control[controlOffset + NUMERICAL_FAILURE] = 0u;
  ${dispatch ? `if (runPower) { ${dispatch.armWGSL} } else { ${dispatch.disarmWGSL} }` : ''}
`
    })
  );

  if (normalizedWeights && rowData) {
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-normalize-weights`,
        operation: OPERATION,
        invocationCount: vertexCount,
        bindings: [
          bind('control', control),
          bind('rowData', rowData),
          bind('offsets', offsets),
          ...weightedViews,
          bind('normalizedWeights', normalizedWeights, 'read_write')
        ],
        declarations: `${GRAPH_SIGNAL_CONTROL_WGSL}
const MAXIMUM_ROW_LENGTH: u32 = ${GPU_GRAPH_SIGNAL_FILTER_MAXIMUM_ROW_LENGTH}u;`,
        body: NORMALIZE_GRAPH_SIGNAL_BODY
      })
    );
  }

  if (power && vectors && sparseProduct && rowData && activeRows && dispatch) {
    const quotients = createTransientView(graph, `${id}-quotients`, 'float32', vertexCount);
    const extent = createTransientView(graph, `${id}-quotient-extent`, 'float32', 2);
    const reduction = new GPUReduction({
      id: `${id}-reduce-quotient-extent`,
      input: quotients,
      mask: activeRows,
      output: extent,
      operation: 'extent'
    }).getCommandNodes(graph);
    validateRequirement(
      id,
      reduction.length === reductionShapes.length &&
        reduction.every(
          node => node.type === 'compute' && !node.condition && !node.dependsOn?.length
        ),
      'power quotient reduction must match the packed 256-row hierarchy and scalar finalizer'
    );
    // The updater writes the next round's indirect arguments. Alternate their buffers to
    // avoid simultaneous indirect and writable-storage use, and give each round its own slot
    // so a skipped updater cannot leave a later round armed.
    const updateSlotCount = Math.ceil(maximumIterations / 2);
    const updateGates = ['even', 'odd'].map(parity =>
      createWGSLDispatchGate(graph, {
        id: `${id}-${parity}-power-update`,
        operation: OPERATION,
        shapes: Array.from({length: updateSlotCount}, () => [2, 2] as const)
      })
    );
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-seed-power`,
        operation: OPERATION,
        invocationCount: Math.max(vertexCount, updateSlotCount),
        bindings: [
          bind('control', control),
          bind('powerVector', vectors[0], 'read_write'),
          bind('evenUpdates', updateGates[0].view, 'read_write'),
          bind('oddUpdates', updateGates[1].view, 'read_write')
        ],
        declarations: `${GRAPH_SIGNAL_CONTROL_WGSL}
override VERTEX_COUNT: u32;
override UPDATE_SLOT_COUNT: u32;`,
        constants: {VERTEX_COUNT: vertexCount, UPDATE_SLOT_COUNT: updateSlotCount},
        body: /* wgsl */ `
  if (index < VERTEX_COUNT) {
    powerVector[powerVectorOffset + index] = 1.0;
  }
  if (index < UPDATE_SLOT_COUNT) {
    let evenSlot = evenUpdatesOffset + 3u * index;
    let oddSlot = oddUpdatesOffset + 3u * index;
    evenUpdates[evenSlot] = u32(index == 0u && control[controlOffset + USABLE] != 0u);
    evenUpdates[evenSlot + 1u] = 1u;
    evenUpdates[evenSlot + 2u] = 1u;
    oddUpdates[oddSlot] = 0u;
    oddUpdates[oddSlot + 1u] = 1u;
    oddUpdates[oddSlot + 2u] = 1u;
  }
`
      })
    );
    for (let iteration = 0; iteration < maximumIterations; iteration++) {
      const parity = iteration % 2;
      const roundId = `${id}-power-${iteration}`;
      const updateGate = updateGates[parity].getGate(Math.floor(iteration / 2));
      const nextUpdate =
        iteration + 1 < maximumIterations ? updateGates[1 - parity].view : undefined;
      nodes.push(
        ...gateNodes(multiplyNodes[parity], roundId, multiplySlot, dispatch),
        createWGSLKernelNode(graph, {
          id: `${roundId}-quotients`,
          operation: OPERATION,
          invocationCount: vertexCount,
          bindings: [
            bind('powerVector', vectors[parity]),
            bind('nextVector', vectors[1 - parity], 'read_write'),
            bind('rowData', rowData),
            bind('sparseProduct', sparseProduct),
            bind('quotients', quotients, 'read_write'),
            bind('control', control)
          ],
          declarations: GRAPH_SIGNAL_CONTROL_WGSL,
          body: GRAPH_SIGNAL_POWER_ROW_BODY,
          ...dispatch.getGate(0)
        }),
        ...gateNodes(reduction, roundId, reductionSlot, dispatch),
        createWGSLKernelNode(graph, {
          id: `${roundId}-update-bound`,
          operation: OPERATION,
          invocationCount: 1,
          bindings: [
            bind('extent', extent),
            bind('parameters', parameters),
            bind('control', control, 'read_write'),
            dispatch.binding,
            ...(nextUpdate ? [bind('nextUpdates', nextUpdate, 'read_write')] : [])
          ],
          declarations: `${GRAPH_SIGNAL_CONTROL_WGSL}
${nextUpdate ? 'override NEXT_UPDATE_WORD: u32;' : ''}`,
          constants: nextUpdate
            ? {NEXT_UPDATE_WORD: 3 * Math.floor((iteration + 1) / 2)}
            : undefined,
          body: /* wgsl */ `
  let lower = extent[extentOffset];
  let upper = extent[extentOffset + 1u];
  let previous = bitcast<f32>(control[controlOffset + LAMBDA_BITS]);
  control[controlOffset + LAMBDA_BITS] = bitcast<u32>(min(previous, upper * BOUND_PADDING));
  control[controlOffset + ITERATION_COUNT] += 1u;
  if (upper - lower <= parameters[parametersOffset]) {
    control[controlOffset + CONVERGED] = 1u;
    ${dispatch.disarmWGSL}
    return;
  }
  ${nextUpdate ? 'nextUpdates[nextUpdatesOffset + NEXT_UPDATE_WORD] = 1u;' : ''}
`,
          ...updateGate
        })
      );
    }
  }

  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-initialize-bands`,
      operation: OPERATION,
      invocationCount: valueCount,
      bindings: [
        bind('signal', signal),
        bind('filtered', filtered, 'read_write'),
        bind('control', control)
      ],
      declarations: `${GRAPH_SIGNAL_CONTROL_WGSL}${filterKinds}${GET_NAN_WGSL}
override VERTEX_COUNT: u32;`,
      constants: {VERTEX_COUNT: vertexCount},
      body: /* wgsl */ `
  let band = index / VERTEX_COUNT;
  let vertex = index % VERTEX_COUNT;
  let usable = control[controlOffset + USABLE] != 0u;
  let initial = select(0.0, signal[signalOffset + vertex], FILTER_KINDS[band] == HEAT);
  filtered[filteredOffset + index] = select(getNaN(), initial, usable);
`
    })
  );

  if (filter && vectors && sparseProduct && rowData && dispatch) {
    const coefficients = createTransientView(
      graph,
      `${id}-coefficients`,
      'float32',
      filters.length * polynomialDegree
    );
    const firstResponse =
      polynomialDegree > 1
        ? createTransientView(graph, `${id}-first-response`, 'float32', vertexCount)
        : undefined;
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-start-polynomial`,
        operation: OPERATION,
        invocationCount: 1,
        bindings: [bind('control', control), dispatch.binding],
        declarations: GRAPH_SIGNAL_CONTROL_WGSL,
        body: /* wgsl */ `
  let usable = control[controlOffset + USABLE] != 0u;
  if (usable && control[controlOffset + LAMBDA_BITS] != 0u) {
    ${dispatch.armWGSL}
  } else {
    ${dispatch.disarmWGSL}
  }
`
      }),
      createWGSLKernelNode(graph, {
        id: `${id}-coefficients`,
        operation: OPERATION,
        invocationCount: coefficients.length,
        bindings: [
          bind('parameters', parameters),
          bind('control', control),
          bind('coefficients', coefficients, 'read_write')
        ],
        declarations: `${GRAPH_SIGNAL_CONTROL_WGSL}${filterKinds}${GRAPH_SIGNAL_COEFFICIENT_WGSL}`,
        constants: {POLYNOMIAL_DEGREE: polynomialDegree},
        body: GRAPH_SIGNAL_COEFFICIENT_BODY,
        ...dispatch.getGate(coefficientSlot)
      }),
      createWGSLKernelNode(graph, {
        id: `${id}-seed-polynomial`,
        operation: OPERATION,
        invocationCount: vertexCount,
        bindings: [bind('signal', signal), bind('basis', vectors[0], 'read_write')],
        body: 'basis[basisOffset + index] = signal[signalOffset + index];',
        ...dispatch.getGate(0)
      })
    );
    for (let term = 1; term <= polynomialDegree; term++) {
      const parity = (term - 1) % 2;
      const termId = `${id}-chebyshev-${term}`;
      const nextBasis = vectors[1 - parity];
      const firstTerm = term === 1;
      nodes.push(
        ...gateNodes(multiplyNodes[parity], termId, multiplySlot, dispatch),
        createWGSLKernelNode(graph, {
          id: `${termId}-basis`,
          operation: OPERATION,
          invocationCount: vertexCount,
          bindings: [
            bind('control', control),
            bind('rowData', rowData),
            bind('sparseProduct', sparseProduct),
            bind('currentBasis', vectors[parity]),
            bind('nextBasis', nextBasis, 'read_write'),
            ...(firstResponse
              ? [bind('firstResponse', firstResponse, firstTerm ? 'read_write' : 'read')]
              : [])
          ],
          declarations: `${GRAPH_SIGNAL_CONTROL_WGSL}${firstTerm ? '' : 'override TERM: u32;'}`,
          constants: firstTerm ? undefined : {TERM: term},
          body: firstTerm
            ? getGraphSignalFirstBasisBody(Boolean(firstResponse))
            : GRAPH_SIGNAL_CHEBYSHEV_BODY,
          ...dispatch.getGate(0)
        }),
        createWGSLKernelNode(graph, {
          id: `${termId}-accumulate`,
          operation: OPERATION,
          invocationCount: valueCount,
          bindings: [
            bind('coefficients', coefficients),
            bind('basis', nextBasis),
            bind('filtered', filtered, 'read_write')
          ],
          declarations:
            'override TERM: u32; override VERTEX_COUNT: u32; override POLYNOMIAL_DEGREE: u32;',
          constants: {TERM: term, VERTEX_COUNT: vertexCount, POLYNOMIAL_DEGREE: polynomialDegree},
          body: GRAPH_SIGNAL_ACCUMULATE_BODY,
          ...dispatch.getGate(1)
        })
      );
    }
  }

  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-finalize-bands`,
      operation: OPERATION,
      invocationCount: valueCount,
      bindings: [
        bind('filtered', filtered, 'read_write'),
        bind('validity', validity, 'read_write'),
        bind('control', control, 'atomic')
      ],
      declarations: GRAPH_SIGNAL_FINALIZE_VALUES_WGSL,
      body: /* wgsl */ `
  let usable = atomicLoad(&control[controlOffset + USABLE]) != 0u;
  let finite = isFiniteFloat(filtered[filteredOffset + index]);
  if (!finite) {
    filtered[filteredOffset + index] = getNaN();
    if (usable) { atomicOr(&control[controlOffset + NUMERICAL_FAILURE], 1u); }
  }
  validity[validityOffset + index] = u32(usable && finite);
`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-publish-status`,
      operation: OPERATION,
      invocationCount: 1,
      bindings: [
        bind('control', control),
        bind('lambdaUpperBound', lambdaUpperBound, 'read_write'),
        bind('iterationCount', status.iterationCount, 'read_write'),
        bind('converged', status.converged, 'read_write'),
        bind('iterationLimitReached', status.iterationLimitReached, 'read_write'),
        bind('complete', status.complete, 'read_write'),
        bind('approximation', status.approximation, 'read_write'),
        bind('inputIncomplete', status.inputIncomplete, 'read_write')
      ],
      declarations: `${GRAPH_SIGNAL_CONTROL_WGSL}${GET_NAN_WGSL}`,
      body: /* wgsl */ `
  let usable = control[controlOffset + USABLE] != 0u;
  let didConverge = control[controlOffset + CONVERGED] != 0u;
  let bound = bitcast<f32>(control[controlOffset + LAMBDA_BITS]);
  lambdaUpperBound[lambdaUpperBoundOffset] = select(getNaN(), bound, usable);
  iterationCount[iterationCountOffset] = control[controlOffset + ITERATION_COUNT];
  converged[convergedOffset] = u32(didConverge);
  iterationLimitReached[iterationLimitReachedOffset] = u32(usable && !didConverge);
  complete[completeOffset] = u32(usable && control[controlOffset + NUMERICAL_FAILURE] == 0u);
  approximation[approximationOffset] = u32(usable && bound > 0.0);
  inputIncomplete[inputIncompleteOffset] = control[controlOffset + INPUT_INCOMPLETE];
`
    })
  );
  validateRequirement(
    id,
    nodes.length <=
      getGraphSignalFilterCommandNodeCount(
        vertexCount,
        edgeCount,
        maximumIterations,
        polynomialDegree
      ),
    'packed CSR filter must fit its construction command node estimate'
  );
  return nodes;
}

function gateNodes<Parameters>(
  templates: readonly GPUCommandNode<Parameters>[],
  roundId: string,
  firstSlot: number,
  dispatch: ReturnType<typeof createWGSLDispatchGate<Parameters>>
): GPUCommandNode<Parameters>[] {
  return templates.map((node, index) => {
    validateRequirement(
      roundId,
      node.type === 'compute',
      'indirect dispatch requires a compute node'
    );
    const {condition, extraResources} = dispatch.getGate(firstSlot + index);
    return {
      ...node,
      id: `${roundId}-${node.id}`,
      condition,
      resources: [...(node.resources ?? []), ...extraResources]
    };
  });
}
