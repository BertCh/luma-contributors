// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {CPUAnalysisOperation} from '../../../analysis-core/operations/cpu-analysis-operation';
import {type CPUCallbackProps} from '@luma.gl/graph/api';
import {captureConstructionFields} from '../../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateMaximumCount,
  validateRequirement
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {
  getCPUOperationFloat32Rows,
  getCPUOperationUint32Rows
} from '../../../analysis-core/operations/cpu-operation-rows';
import {validateOperationGraphNames} from '../../../analysis-core/operations/gpu-contributor-operation';
import {
  CPU_RESISTANCE_MAXIMUM_EDGE_COUNT,
  CPU_RESISTANCE_MAXIMUM_ITERATION_WORK,
  CPU_RESISTANCE_MAXIMUM_VERTEX_COUNT,
  getResistanceIterationOptions,
  RESISTANCE_CONNECTIVITY_ID,
  RESISTANCE_CONNECTIVITY_MAXIMUM_EDGE_COUNT,
  RESISTANCE_CONNECTIVITY_MAXIMUM_ITERATIONS,
  RESISTANCE_CONNECTIVITY_MAXIMUM_VERTEX_COUNT,
  validateResistanceArrayShape,
  validateResistanceTerminals
} from './resistance-parameters';
import {createFloat64ResistanceSystem, solveFloat64Resistance} from './sparse-resistance-float64';

type ResistanceOptions = {
  id?: string;
  vertexCount: number;
  source: number;
  sink: number;
  maximumIterations?: number;
  tolerance?: number;
};

export type CPUResistanceConnectivityInput = ResistanceOptions & {
  edges: Uint32Array;
  conductances: Float32Array;
};

export type CPUResistanceConnectivityResult = {
  potentials: Float32Array;
  currents: Float32Array;
  /** [Effective resistance, true maximum residual, dissipated energy, recursive residual norm]. */
  diagnostics: Float32Array;
  /** [Converged, iteration count, reachable, invalid edge count]. */
  status: Uint32Array;
};

function solveConnectivity(
  vertexCount: number,
  edges: Uint32Array,
  conductances: Float32Array,
  source: number,
  sink: number,
  maximumIterations: number,
  tolerance: number
): CPUResistanceConnectivityResult {
  const system = createFloat64ResistanceSystem(vertexCount, edges, conductances);
  const potentials = new Float32Array(vertexCount).fill(NaN);
  const {reachable, iterationCount, maximumResidual, recursiveResidualNorm} =
    solveFloat64Resistance(
      system,
      source,
      sink,
      maximumIterations,
      tolerance,
      'identity',
      potentials
    );
  const currents = new Float32Array(conductances.length).fill(NaN);
  let energy = NaN;
  const converged = reachable && maximumResidual <= tolerance;
  if (reachable) {
    energy = 0;
    for (let edge = 0; edge < conductances.length; edge++) {
      const first = edges[2 * edge];
      const second = edges[2 * edge + 1];
      const conductance = conductances[edge];
      // A barrier reports zero current even with an endpoint outside the grounded component.
      if (conductance === 0) {
        if (converged) currents[edge] = 0;
        continue;
      }
      if (system.labels[first] !== system.labels[sink]) continue;
      const difference = potentials[first] - potentials[second];
      const current = conductance * difference;
      energy += current * difference;
      if (converged) currents[edge] = current;
    }
    for (let vertex = 0; vertex < vertexCount; vertex++) {
      if (system.labels[vertex] !== system.labels[sink]) potentials[vertex] = NaN;
    }
  }
  return {
    potentials,
    currents,
    diagnostics: Float32Array.of(
      converged ? potentials[source] : NaN,
      maximumResidual,
      energy,
      recursiveResidualNorm
    ),
    status: Uint32Array.of(
      Number(converged),
      iterationCount,
      Number(reachable),
      system.invalidCount
    )
  };
}

function validateCPUResistanceWork(
  id: string,
  vertexCount: number,
  edgeCount: number,
  maximumIterations: number
): void {
  validateMaximumCount(
    id,
    'maximumIterations * (edgeCount + vertexCount)',
    maximumIterations * (edgeCount + vertexCount),
    CPU_RESISTANCE_MAXIMUM_ITERATION_WORK
  );
}

/**
 * Binary64 grounded conjugate gradients with the legacy packed outputs and masking rules.
 *
 * What differs from the GPU contributor:
 * - Iteration uses float64. Current balance, energy and currents are computed from the published
 *   float32 voltages with float64 arithmetic. Borderline statuses and iteration counts can differ.
 * - The CPU route accepts borrowed packed arrays and bounds CPU storage and total iteration
 *   work independently of the legacy recipe. Voltages outside the float32 range cannot certify.
 */
export function computeResistanceConnectivityOnCPU(
  input: CPUResistanceConnectivityInput
): CPUResistanceConnectivityResult {
  const {vertexCount, edges, conductances, source, sink} = input;
  const {maximumIterations, tolerance} = validateCPUResistanceInput(input);
  return solveConnectivity(
    vertexCount,
    edges,
    conductances,
    source,
    sink,
    maximumIterations,
    tolerance
  );
}

export function validateCPUResistanceInput(input: CPUResistanceConnectivityInput) {
  const {id = RESISTANCE_CONNECTIVITY_ID, vertexCount, edges, conductances, source, sink} = input;
  const edgeCount = conductances.length;
  validateResistanceTerminals(id, vertexCount, source, sink, CPU_RESISTANCE_MAXIMUM_VERTEX_COUNT);
  validateCapacity(id, 'conductances.length', edgeCount, 0, CPU_RESISTANCE_MAXIMUM_EDGE_COUNT);
  validateResistanceArrayShape(id, edgeCount, edges, conductances);
  const {maximumIterations, tolerance} = getResistanceIterationOptions(
    id,
    input.maximumIterations,
    input.tolerance,
    CPU_RESISTANCE_MAXIMUM_ITERATION_WORK
  );
  validateCPUResistanceWork(id, vertexCount, edgeCount, maximumIterations);
  return {maximumIterations, tolerance};
}

/** Logical vector names and compile-time shape of the mixed-graph resistance recipe. */
export type ResistanceConnectivityOperationProps = ResistanceOptions & {
  edges: string;
  conductances: string;
  edgeCount: number;
  output: {potentials: string; currents: string; diagnostics: string; status: string};
};

/** Named-value counterpart of the legacy recipe result. */
export type CPUResistanceConnectivityRecipeResult = {
  outputs: {potentials: string; currents: string; diagnostics: string};
  status: string;
  provenance: {
    edges: string;
    conductances: string;
    source: number;
    sink: number;
    injection: number;
    tolerance: number;
    maximumIterations: number;
    solver: 'grounded-conjugate-gradient';
  };
};

/** CPU resistance stage in a mixed GPUGraph. The declared input vectors supply values each run. */
export class CPUResistanceConnectivityOperation extends CPUAnalysisOperation {
  readonly result: CPUResistanceConnectivityRecipeResult;

  constructor(props: ResistanceConnectivityOperationProps) {
    const {operationProps, result} = getConnectivityOperation(props, 'cpu');
    super(operationProps);
    this.result = result;
  }
}

/** @internal The deprecated mixed recipe keeps the original shape and iteration limits. */
export function createLegacyResistanceConnectivityStage(
  props: ResistanceConnectivityOperationProps
) {
  const {operationProps, result} = getConnectivityOperation(props, 'legacy');
  return {operation: new CPUAnalysisOperation(operationProps), result};
}

function getConnectivityOperation(
  props: ResistanceConnectivityOperationProps,
  limits: 'cpu' | 'legacy'
): {operationProps: CPUCallbackProps; result: CPUResistanceConnectivityRecipeResult} {
  const captured = captureConstructionFields(props, [
    'id',
    'vertexCount',
    'edgeCount',
    'source',
    'sink',
    'maximumIterations',
    'tolerance',
    'edges',
    'conductances',
    'output'
  ]);
  const {id = RESISTANCE_CONNECTIVITY_ID, vertexCount, edgeCount, source, sink} = captured;
  validateRequirement(
    id,
    typeof captured.output === 'object' && captured.output !== null,
    'output must name all four destination vectors'
  );
  const {potentials, currents, diagnostics, status} = captureConstructionFields(captured.output, [
    'potentials',
    'currents',
    'diagnostics',
    'status'
  ]);
  const legacy = limits === 'legacy';
  validateResistanceTerminals(
    id,
    vertexCount,
    source,
    sink,
    legacy ? RESISTANCE_CONNECTIVITY_MAXIMUM_VERTEX_COUNT : CPU_RESISTANCE_MAXIMUM_VERTEX_COUNT
  );
  validateCapacity(
    id,
    'edgeCount',
    edgeCount,
    legacy ? 1 : 0,
    legacy ? RESISTANCE_CONNECTIVITY_MAXIMUM_EDGE_COUNT : CPU_RESISTANCE_MAXIMUM_EDGE_COUNT
  );
  const {maximumIterations, tolerance} = getResistanceIterationOptions(
    id,
    captured.maximumIterations,
    captured.tolerance,
    legacy ? RESISTANCE_CONNECTIVITY_MAXIMUM_ITERATIONS : CPU_RESISTANCE_MAXIMUM_ITERATION_WORK
  );
  if (!legacy) validateCPUResistanceWork(id, vertexCount, edgeCount, maximumIterations);
  const inputs = {edges: captured.edges, conductances: captured.conductances};
  validateOperationGraphNames(id, inputs, {potentials, currents, diagnostics, status});
  validateRequirement(
    id,
    inputs.edges !== inputs.conductances,
    'edges and conductances must name distinct graph values'
  );

  return {
    operationProps: {
      id,
      inputs,
      outputs: {
        [potentials]: {type: 'vector', format: 'float32', length: vertexCount},
        [currents]: {type: 'vector', format: 'float32', length: edgeCount},
        [diagnostics]: {type: 'vector', format: 'float32x4', length: 1},
        [status]: {type: 'vector', format: 'uint32x4', length: 1}
      },
      execute({inputs: values}) {
        const edges = getCPUOperationUint32Rows(id, values, 'edges', 'uint32x2');
        const conductances = getCPUOperationFloat32Rows(id, values, 'conductances');
        validateResistanceArrayShape(id, edgeCount, edges, conductances);
        const result = solveConnectivity(
          vertexCount,
          edges,
          conductances,
          source,
          sink,
          maximumIterations,
          tolerance
        );
        return {
          [potentials]: result.potentials,
          [currents]: result.currents,
          [diagnostics]: result.diagnostics,
          [status]: result.status
        };
      }
    },
    result: {
      outputs: {potentials, currents, diagnostics},
      status,
      provenance: {
        ...inputs,
        source,
        sink,
        injection: 1,
        tolerance,
        maximumIterations,
        solver: 'grounded-conjugate-gradient'
      }
    }
  };
}
