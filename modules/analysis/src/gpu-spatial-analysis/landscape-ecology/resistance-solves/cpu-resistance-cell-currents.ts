// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {CPUResistanceConnectivityInput} from './cpu-resistance-connectivity-operation';
import {createFloat64ResistanceSystem, solveFloat64Resistance} from './sparse-resistance-float64';
import {validateCPUResistanceInput} from './cpu-resistance-connectivity-operation';

/** Cell current is the greater of total incoming and outgoing current at each vertex. */
export function computeResistanceCellCurrentsOnCPU(input: CPUResistanceConnectivityInput) {
  const {vertexCount, edges, conductances, source, sink} = input;
  const {maximumIterations, tolerance} = validateCPUResistanceInput(input);
  const system = createFloat64ResistanceSystem(vertexCount, edges, conductances);
  const {voltage, reachable, maximumResidual, iterationCount} = solveFloat64Resistance(
    system,
    source,
    sink,
    maximumIterations,
    tolerance,
    'jacobi'
  );
  const converged = reachable && maximumResidual <= tolerance;
  const effectiveResistance = converged ? voltage[source] : NaN;
  const cellCurrents = new Float64Array(vertexCount).fill(NaN);
  const validity = new Uint32Array(vertexCount);
  const status = {
    complete: Number(converged || (!reachable && system.invalidCount === 0)),
    reachable: Number(reachable),
    converged: Number(converged),
    iterationCount,
    iterationLimitReached: Number(!converged && iterationCount >= maximumIterations),
    invalidCount: system.invalidCount
  };

  if (converged) {
    const inflow = new Float64Array(vertexCount);
    const outflow = new Float64Array(vertexCount);
    const sinkComponent = system.labels[sink];
    for (let edge = 0; edge < conductances.length; edge++) {
      const first = edges[2 * edge];
      const second = edges[2 * edge + 1];
      if (conductances[edge] === 0 || system.labels[first] !== sinkComponent) continue;
      const current = conductances[edge] * (voltage[first] - voltage[second]);
      const positive = Math.max(current, 0);
      const negative = Math.max(-current, 0);
      outflow[first] += positive;
      inflow[second] += positive;
      outflow[second] += negative;
      inflow[first] += negative;
    }
    for (let cell = 0; cell < vertexCount; cell++) {
      if (system.labels[cell] !== sinkComponent) continue;
      cellCurrents[cell] = Math.max(inflow[cell], outflow[cell]);
      validity[cell] = 1;
    }
  }

  return {effectiveResistance, maximumResidual, cellCurrents, validity, status};
}
