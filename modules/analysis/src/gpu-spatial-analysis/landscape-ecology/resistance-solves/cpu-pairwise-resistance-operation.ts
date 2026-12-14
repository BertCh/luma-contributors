// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {CPUAnalysisOperation} from '../../../analysis-core/operations/cpu-analysis-operation';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../../analysis-core/kernels/construction-snapshot';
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
  validateResistanceArrayShape
} from './resistance-parameters';
import {createFloat64ResistanceSystem, solveFloat64Resistance} from './sparse-resistance-float64';

const OPERATION = 'pairwise-resistance';
/** At most 496 result rows from the focal list's strict upper triangle. */
export const PAIRWISE_RESISTANCE_MAXIMUM_FOCAL_COUNT = 32;
/** Bound the edge and vertex workload of the budgeted iterations across all pairs. */
export const PAIRWISE_RESISTANCE_MAXIMUM_ITERATION_WORK = CPU_RESISTANCE_MAXIMUM_ITERATION_WORK;
const STATUS_FIELDS = [
  'complete',
  'invalidCount',
  'unresolvedCount',
  'iterationLimitReached'
] as const;

type PairwiseResistanceOptions = {
  id?: string;
  vertexCount: number;
  maximumIterations?: number;
  tolerance?: number;
};

export type CPUPairwiseResistanceInput = PairwiseResistanceOptions & {
  edges: Uint32Array;
  conductances: Float32Array;
  /** Vertex indices in the caller's focal order. */
  focalNodes: Uint32Array;
};

export type CPUPairwiseResistanceResult = {
  /** Two uint32 vertex indices per pair, in strict upper-triangle focal order. */
  pairs: Uint32Array;
  /** Inverse conductance units. A reachable unfinished solve may publish a finite candidate. */
  resistance: Float32Array;
  /** 1 for a certified finite resistance, otherwise 0. */
  validity: Uint32Array;
  status: {
    /** 1 when every pair was certified or proven disconnected. */
    complete: Uint32Array;
    /** Exact number of invalid edge rows. Any invalid edge suppresses every solve. */
    invalidCount: Uint32Array;
    /** Number of pair rows with bad focal indices or without a definitive outcome. */
    unresolvedCount: Uint32Array;
    /** 1 if any unresolved pair used its entire iteration budget. */
    iterationLimitReached: Uint32Array;
  };
};

function getPairwiseShape(
  id: string,
  vertexCount: number,
  edgeCount: number,
  focalCount: number,
  maximumIterations: number | undefined,
  tolerance: number | undefined
) {
  validateCapacity(id, 'vertexCount', vertexCount, 1, CPU_RESISTANCE_MAXIMUM_VERTEX_COUNT);
  validateCapacity(id, 'edgeCount', edgeCount, 0, CPU_RESISTANCE_MAXIMUM_EDGE_COUNT);
  validateCapacity(id, 'focalCount', focalCount, 2, PAIRWISE_RESISTANCE_MAXIMUM_FOCAL_COUNT);
  const options = getResistanceIterationOptions(
    id,
    maximumIterations,
    tolerance,
    PAIRWISE_RESISTANCE_MAXIMUM_ITERATION_WORK
  );
  validateRequirement(
    id,
    options.tolerance < 1,
    'tolerance must be less than 1 for unit injection'
  );
  const pairCount = (focalCount * (focalCount - 1)) / 2;
  validateMaximumCount(
    id,
    'pairCount * maximumIterations * (edgeCount + vertexCount)',
    pairCount * options.maximumIterations * (edgeCount + vertexCount),
    PAIRWISE_RESISTANCE_MAXIMUM_ITERATION_WORK
  );
  return {...options, pairCount};
}

function solveFocalPairs(
  vertexCount: number,
  edges: Uint32Array,
  conductances: Float32Array,
  focalNodes: Uint32Array,
  {pairCount, maximumIterations, tolerance}: ReturnType<typeof getPairwiseShape>
): CPUPairwiseResistanceResult {
  const system = createFloat64ResistanceSystem(vertexCount, edges, conductances);
  const pairs = new Uint32Array(2 * pairCount);
  const resistance = new Float32Array(pairCount).fill(NaN);
  const validity = new Uint32Array(pairCount);
  let unresolvedCount = 0;
  let iterationLimitReached = 0;
  let row = 0;
  for (let left = 0; left < focalNodes.length; left++) {
    for (let right = left + 1; right < focalNodes.length; right++, row++) {
      const source = focalNodes[left];
      const sink = focalNodes[right];
      pairs[2 * row] = source;
      pairs[2 * row + 1] = sink;
      if (system.invalidCount > 0 || source >= vertexCount || sink >= vertexCount) {
        unresolvedCount++;
        continue;
      }
      if (system.labels[source] !== system.labels[sink]) continue;
      if (source === sink) {
        resistance[row] = 0;
        validity[row] = 1;
        continue;
      }
      const solved = solveFloat64Resistance(
        system,
        source,
        sink,
        maximumIterations,
        tolerance,
        'jacobi'
      );
      const candidate = Math.fround(solved.voltage[source]);
      if (Number.isFinite(candidate) && candidate >= 0) {
        resistance[row] = candidate;
        if (solved.maximumResidual <= tolerance) {
          validity[row] = 1;
          continue;
        }
      }
      unresolvedCount++;
      if (solved.iterationCount === maximumIterations && !(solved.maximumResidual <= tolerance)) {
        iterationLimitReached = 1;
      }
    }
  }

  return {
    pairs,
    resistance,
    validity,
    status: {
      complete: Uint32Array.of(Number(unresolvedCount === 0)),
      invalidCount: Uint32Array.of(system.invalidCount),
      unresolvedCount: Uint32Array.of(unresolvedCount),
      iterationLimitReached: Uint32Array.of(iterationLimitReached)
    }
  };
}

/**
 * Evaluate the strict upper triangle of the focal list, in focal input order. Repeated vertex
 * indices have zero resistance to themselves. A proven disconnected pair has NaN resistance and
 * zero validity and counts as resolved. Out-of-range focal indices remain in the pair IDs and
 * make their pair rows unresolved. Only positive, non-self conductances connect vertices.
 *
 * What differs from the GPU contributor:
 * - The sparse GPU recipe solves one pair and publishes voltages and currents. This CPU batch
 *   shares a prepared edge list and component labels, and publishes only per-pair resistance.
 * - Each solve uses binary64 Jacobi-PCG and independently checks absolute current balance,
 *   including sink extraction, before marking a finite float32 resistance as valid.
 */
export function computePairwiseResistanceOnCPU(
  input: CPUPairwiseResistanceInput
): CPUPairwiseResistanceResult {
  const {id = OPERATION, vertexCount, edges, conductances, focalNodes} = input;
  const edgeCount = conductances.length;
  const shape = getPairwiseShape(
    id,
    vertexCount,
    edgeCount,
    focalNodes.length,
    input.maximumIterations,
    input.tolerance
  );
  validateResistanceArrayShape(id, edgeCount, edges, conductances);
  return solveFocalPairs(vertexCount, edges, conductances, focalNodes, shape);
}

/** Logical graph vector names and fixed input/output shapes for the mixed CPU stage. */
export type PairwiseResistanceOperationProps = PairwiseResistanceOptions & {
  edges: string;
  conductances: string;
  focalNodes: string;
  edgeCount: number;
  focalCount: number;
  output: {
    pairs: string;
    resistance: string;
    validity: string;
    status: {[Field in keyof CPUPairwiseResistanceResult['status']]: string};
  };
};

/** Pairwise resistance in a mixed GPUGraph, with caller-named result and status vectors. */
export class CPUPairwiseResistanceOperation extends CPUAnalysisOperation {
  constructor(props: PairwiseResistanceOperationProps) {
    const captured = captureConstructionFields(props, [
      'id',
      'vertexCount',
      'edgeCount',
      'focalCount',
      'maximumIterations',
      'tolerance',
      'edges',
      'conductances',
      'focalNodes',
      'output'
    ]);
    const {id = OPERATION, vertexCount, edgeCount, focalCount} = captured;
    validateRequirement(
      id,
      typeof captured.output === 'object' && captured.output !== null,
      'output must name the pair, resistance, validity and status vectors'
    );
    const {pairs, resistance, validity, status} = captureConstructionFields(captured.output, [
      'pairs',
      'resistance',
      'validity',
      'status'
    ]);
    validateRequirement(
      id,
      typeof status === 'object' && status !== null,
      'output.status must name all four scalar vectors'
    );
    const {complete, invalidCount, unresolvedCount, iterationLimitReached} =
      captureWritableStatusFields(id, status, STATUS_FIELDS, 'output.status', 'resource-names');
    const shape = getPairwiseShape(
      id,
      vertexCount,
      edgeCount,
      focalCount,
      captured.maximumIterations,
      captured.tolerance
    );
    const inputs = {
      edges: captured.edges,
      conductances: captured.conductances,
      focalNodes: captured.focalNodes
    };
    validateOperationGraphNames(id, inputs, {
      pairs,
      resistance,
      validity,
      complete,
      invalidCount,
      unresolvedCount,
      iterationLimitReached
    });
    validateRequirement(
      id,
      new Set(Object.values(inputs)).size === 3,
      'edges, conductances and focalNodes must name distinct graph values'
    );

    super({
      id,
      inputs,
      outputs: {
        [pairs]: {type: 'vector', format: 'uint32x2', length: shape.pairCount},
        [resistance]: {type: 'vector', format: 'float32', length: shape.pairCount},
        [validity]: {type: 'vector', format: 'uint32', length: shape.pairCount},
        [complete]: {type: 'vector', format: 'uint32', length: 1},
        [invalidCount]: {type: 'vector', format: 'uint32', length: 1},
        [unresolvedCount]: {type: 'vector', format: 'uint32', length: 1},
        [iterationLimitReached]: {type: 'vector', format: 'uint32', length: 1}
      },
      execute({inputs: values}) {
        const edges = getCPUOperationUint32Rows(id, values, 'edges', 'uint32x2');
        const conductances = getCPUOperationFloat32Rows(id, values, 'conductances');
        const focalNodes = getCPUOperationUint32Rows(id, values, 'focalNodes');
        validateResistanceArrayShape(id, edgeCount, edges, conductances);
        validateRequirement(
          id,
          focalNodes.length === focalCount,
          `focalNodes must have ${focalCount} rows`
        );
        const result = solveFocalPairs(vertexCount, edges, conductances, focalNodes, shape);
        return {
          [pairs]: result.pairs,
          [resistance]: result.resistance,
          [validity]: result.validity,
          [complete]: result.status.complete,
          [invalidCount]: result.status.invalidCount,
          [unresolvedCount]: result.status.unresolvedCount,
          [iterationLimitReached]: result.status.iterationLimitReached
        };
      }
    });
  }
}
