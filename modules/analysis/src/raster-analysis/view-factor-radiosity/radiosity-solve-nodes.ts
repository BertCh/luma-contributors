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
  createFillNode,
  createWGSLDispatchGate,
  createWGSLKernelNode,
  getWGSLKernelBinding as bind
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {GET_NAN_WGSL, IS_FINITE_FLOAT_WGSL} from '../../analysis-core/kernels/wgsl-common';
import type {GPURadiositySolveProps} from './gpu-radiosity-solve';
import {
  getEvaluateRadiosityBody,
  getPrepareRadiosityBody,
  EVALUATE_RADIOSITY_WGSL,
  PREPARE_RADIOSITY_WGSL,
  RADIOSITY_CONTROL_LENGTH,
  SOLVE_CONTROL_WGSL
} from './radiosity-solve-kernels';

const OPERATION = 'GPURadiositySolve';
const REDUCTION_WORKGROUP_SIZE = 256;

// The published workgroup-row strategy uses one dispatch per block of up to 4096 packed rows.
// Capacity and packed binding checks ensure full-size blocks fit. Check the declared plan as well.
const SPMV_ROW_BLOCK_LENGTH = 4096;

export function getRadiositySpMVNodeAllowance(length: number): number {
  return Math.ceil(length / SPMV_ROW_BLOCK_LENGTH);
}

/** 256 rows per GPUReduction workgroup, then the published primitive's finalizer. */
export function getRadiosityReductionShapes(length: number): [number, number][] {
  const shapes: [number, number][] = [];
  for (let remaining = length; ; remaining = Math.ceil(remaining / REDUCTION_WORKGROUP_SIZE)) {
    shapes.push([remaining, REDUCTION_WORKGROUP_SIZE]);
    if (remaining <= REDUCTION_WORKGROUP_SIZE) break;
  }
  shapes.push([1, REDUCTION_WORKGROUP_SIZE]);
  return shapes;
}

export function getRadiositySolveNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  plan: Required<Omit<GPURadiositySolveProps, 'id'>>,
  elementCount: number
): GPUCommandNode<Parameters>[] {
  const {hits, emission, reflectance, parameters, maximumIterations, output} = plan;
  const {status} = output;
  const capacity = hits.targets.length;
  const hasCapacity = capacity > 0;
  const materials = createTransientView(graph, `${id}-materials`, 'float32x2', elementCount);
  const invalidRows = createTransientView(graph, `${id}-invalid-rows`, 'uint32', elementCount);
  const firstEstimate = createTransientView(graph, `${id}-first-estimate`, 'float32', elementCount);
  const secondEstimate = createTransientView(
    graph,
    `${id}-second-estimate`,
    'float32',
    elementCount
  );
  const residualRows = createTransientView(graph, `${id}-residual-rows`, 'uint32', elementCount);
  const maximumResidual = createTransientView(graph, `${id}-maximum-residual`, 'uint32', 1);
  const control = createTransientView(graph, `${id}-control`, 'uint32', RADIOSITY_CONTROL_LENGTH);
  const incoming = hasCapacity
    ? createTransientView(graph, `${id}-incoming`, 'float32', elementCount)
    : undefined;
  const multiply = incoming
    ? [firstEstimate, secondEstimate].map(
        (vector, parity) =>
          new GPUAdaptiveSpMV({
            id: `${id}-spmv-${parity}`,
            rowOffsets: hits.offsets,
            columnIndices: hits.targets,
            values: hits.weights,
            columns: elementCount,
            vector,
            output: incoming,
            strategy: 'workgroup-row'
          })
      )
    : [];
  const multiplyNodes = multiply.map(producer => producer.getCommandNodes(graph));
  const multiplyShapes = multiply.map((producer, parity) => {
    const {workgroupSize, strategy} = producer.explain(graph);
    const nodes = multiplyNodes[parity];
    validateRequirement(
      id,
      strategy === 'workgroup-row' &&
        nodes.length >= 1 &&
        nodes.length <= getRadiositySpMVNodeAllowance(elementCount),
      'radiosity SpMV must fit the packed workgroup-row command budget'
    );
    return nodes.map(node => {
      const groups = node.workload?.maximumWorkgroupCount ?? 0;
      validateRequirement(
        id,
        node.type === 'compute' &&
          !node.condition &&
          !node.dependsOn?.length &&
          node.workload?.commandCount === 1 &&
          groups >= 1 &&
          groups <= graph.device.limits.maxComputeWorkgroupsPerDimension,
        'radiosity SpMV nodes must provide one ungated one-dimensional compute dispatch'
      );
      return [groups * workgroupSize, workgroupSize] as const;
    });
  });
  const spmvShapes = multiplyShapes[0] ?? [];
  validateRequirement(
    id,
    multiplyShapes.every(
      shapes =>
        shapes.length === spmvShapes.length &&
        shapes.every(
          ([count, size], index) => count === spmvShapes[index][0] && size === spmvShapes[index][1]
        )
    ),
    'radiosity SpMV dispatch layout must match for both Jacobi buffers'
  );
  const reductionShapes = getRadiosityReductionShapes(elementCount);
  const dispatch = createWGSLDispatchGate(graph, {
    id: `${id}-iteration-dispatch`,
    operation: OPERATION,
    shapes: [[elementCount], ...reductionShapes, ...spmvShapes]
  });
  const residualReduction = new GPUReduction({
    id: `${id}-reduce-residual`,
    input: residualRows,
    output: maximumResidual,
    operation: 'max'
  }).getCommandNodes(graph);
  const invalidReduction = new GPUReduction({
    id: `${id}-reduce-invalid`,
    input: invalidRows,
    output: status.invalidCount,
    operation: 'sum'
  }).getCommandNodes(graph);
  validateRequirement(
    id,
    residualReduction.length === reductionShapes.length &&
      invalidReduction.length <= reductionShapes.length &&
      residualReduction.every(node => node.type === 'compute'),
    'convergence reduction must match the documented 256-row hierarchy and scalar finalizer'
  );

  const sparsePayload = hasCapacity
    ? [bind('targets', hits.targets), bind('weights', hits.weights)]
    : [];
  const nodes = [
    createWGSLKernelNode(graph, {
      id: `${id}-pack-materials`,
      operation: OPERATION,
      invocationCount: elementCount,
      bindings: [
        bind('emission', emission),
        bind('reflectance', reflectance),
        bind('materials', materials, 'read_write')
      ],
      body: /* wgsl */ `
  materials[materialsOffset + 2u * index] = emission[emissionOffset + index];
  materials[materialsOffset + 2u * index + 1u] = reflectance[reflectanceOffset + index];`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-prepare-rows`,
      operation: OPERATION,
      invocationCount: elementCount,
      bindings: [
        bind('offsets', hits.offsets),
        ...sparsePayload,
        bind('hitValidity', hits.validity),
        bind('certificate', hits.status.complete),
        bind('materials', materials, 'read_write'),
        bind('invalidRows', invalidRows, 'read_write')
      ],
      declarations: PREPARE_RADIOSITY_WGSL,
      constants: {CAPACITY: capacity, ...(hasCapacity ? {ELEMENT_COUNT: elementCount} : {})},
      body: getPrepareRadiosityBody(hasCapacity)
    }),
    ...invalidReduction,
    createFillNode(graph, {
      id: `${id}-zero-estimate`,
      operation: OPERATION,
      view: firstEstimate,
      type: 'f32',
      value: '0.0'
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-initialize`,
      operation: OPERATION,
      invocationCount: 1,
      bindings: [
        bind('certificate', hits.status.complete),
        bind('parameters', parameters),
        bind('invalidCount', status.invalidCount),
        bind('control', control, 'read_write'),
        dispatch.binding
      ],
      declarations: `${SOLVE_CONTROL_WGSL}\n${IS_FINITE_FLOAT_WGSL}`,
      body: /* wgsl */ `
  let inputIncomplete = certificate[certificateOffset] != 1u;
  let tolerance = parameters[parametersOffset];
  let usable = !inputIncomplete && invalidCount[invalidCountOffset] == 0u &&
    isFiniteFloat(tolerance) && bitcast<u32>(tolerance) <= 0x80000000u;
  control[controlOffset + RUNNING] = u32(usable);
  control[controlOffset + ITERATION_COUNT] = 0u;
  control[controlOffset + CONVERGED] = 0u;
  control[controlOffset + LIMIT_REACHED] = 0u;
  control[controlOffset + RESIDUAL_BITS] = NONFINITE_RESIDUAL;
  control[controlOffset + INPUT_INCOMPLETE] = u32(inputIncomplete);
  control[controlOffset + USABLE] = u32(usable);
  if (usable) { ${dispatch.armWGSL} } else { ${dispatch.disarmWGSL} }`
    })
  ];

  // One extra evaluation measures the returned iterate even when no updates are budgeted.
  for (let iterationIndex = 0; iterationIndex <= maximumIterations; iterationIndex++) {
    const parity = iterationIndex % 2;
    const even = parity === 0;
    const iterationId = `${id}-iteration-${iterationIndex}`;
    for (const [block, node] of (multiplyNodes[parity] ?? []).entries()) {
      if (node.type !== 'compute') continue;
      const {condition, extraResources} = dispatch.getGate(1 + reductionShapes.length + block);
      nodes.push({
        ...node,
        id: `${iterationId}-${node.id}`,
        condition,
        resources: [...(node.resources ?? []), ...extraResources]
      });
    }
    nodes.push(
      createWGSLKernelNode(graph, {
        id: iterationId,
        operation: OPERATION,
        invocationCount: elementCount,
        bindings: [
          bind('materials', materials),
          bind('estimate', even ? firstEstimate : secondEstimate),
          bind('candidate', even ? secondEstimate : firstEstimate, 'read_write'),
          bind('residualRows', residualRows, 'read_write'),
          ...(incoming ? [bind('incoming', incoming)] : [])
        ],
        declarations: EVALUATE_RADIOSITY_WGSL,
        body: getEvaluateRadiosityBody(hasCapacity),
        ...dispatch.getGate(0)
      })
    );
    for (const [level, node] of residualReduction.entries()) {
      if (node.type !== 'compute') continue;
      const {condition, extraResources} = dispatch.getGate(level + 1);
      nodes.push({
        ...node,
        id: `${node.id}-${iterationIndex}`,
        condition,
        resources: [...(node.resources ?? []), ...extraResources]
      });
    }
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${iterationId}-finish`,
        operation: OPERATION,
        invocationCount: 1,
        bindings: [
          bind('control', control, 'read_write'),
          bind('maximumResidual', maximumResidual),
          bind('parameters', parameters),
          dispatch.binding
        ],
        declarations: `${SOLVE_CONTROL_WGSL}\noverride HAS_BUDGET: u32;`,
        constants: {HAS_BUDGET: Number(iterationIndex < maximumIterations)},
        body: /* wgsl */ `
  if (control[controlOffset + RUNNING] == 0u) { return; }
  let residualBits = maximumResidual[maximumResidualOffset];
  let toleranceBits = bitcast<u32>(parameters[parametersOffset]) & 0x7fffffffu;
  control[controlOffset + RESIDUAL_BITS] = residualBits;
  if (residualBits == NONFINITE_RESIDUAL) {
    control[controlOffset + USABLE] = 0u;
  } else if (residualBits <= toleranceBits) {
    control[controlOffset + CONVERGED] = 1u;
  } else if (HAS_BUDGET != 0u) {
    control[controlOffset + ITERATION_COUNT] += 1u;
    return;
  } else {
    control[controlOffset + LIMIT_REACHED] = 1u;
  }
  control[controlOffset + RUNNING] = 0u;
  ${dispatch.disarmWGSL}`
      })
    );
  }

  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-publish-rows`,
      operation: OPERATION,
      invocationCount: elementCount,
      bindings: [
        bind('control', control),
        bind('materials', materials),
        bind('firstEstimate', firstEstimate),
        bind('secondEstimate', secondEstimate),
        bind('radiosity', output.radiosity, 'read_write'),
        bind('validity', output.validity, 'read_write')
      ],
      declarations: `${SOLVE_CONTROL_WGSL}${GET_NAN_WGSL}`,
      body: /* wgsl */ `
  let valid = control[controlOffset + USABLE] != 0u && materials[materialsOffset + 2u * index] >= 0.0;
  var result = getNaN();
  if (valid) {
    if ((control[controlOffset + ITERATION_COUNT] & 1u) == 0u) {
      result = firstEstimate[firstEstimateOffset + index];
    } else {
      result = secondEstimate[secondEstimateOffset + index];
    }
  }
  radiosity[radiosityOffset + index] = result;
  validity[validityOffset + index] = u32(valid);`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-publish-status`,
      operation: OPERATION,
      invocationCount: 1,
      bindings: [
        bind('control', control),
        bind('residual', output.residual, 'read_write'),
        bind('iterationCount', status.iterationCount, 'read_write'),
        bind('converged', status.converged, 'read_write'),
        bind('iterationLimitReached', status.iterationLimitReached, 'read_write'),
        bind('complete', status.complete, 'read_write'),
        bind('approximation', status.approximation, 'read_write'),
        bind('inputIncomplete', status.inputIncomplete, 'read_write')
      ],
      declarations: `${SOLVE_CONTROL_WGSL}${GET_NAN_WGSL}`,
      body: /* wgsl */ `
  let usable = control[controlOffset + USABLE] != 0u;
  var residualValue = getNaN();
  if (usable) {
    residualValue = bitcast<f32>(control[controlOffset + RESIDUAL_BITS]);
  }
  residual[residualOffset] = residualValue;
  iterationCount[iterationCountOffset] = control[controlOffset + ITERATION_COUNT];
  converged[convergedOffset] = control[controlOffset + CONVERGED];
  complete[completeOffset] = control[controlOffset + CONVERGED];
  iterationLimitReached[iterationLimitReachedOffset] = control[controlOffset + LIMIT_REACHED];
  approximation[approximationOffset] = control[controlOffset + LIMIT_REACHED];
  inputIncomplete[inputIncompleteOffset] = control[controlOffset + INPUT_INCOMPLETE];`
    })
  );
  return nodes;
}
