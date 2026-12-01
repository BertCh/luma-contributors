// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {computeMantelTestOnCPU} from '../../../src/gpu-spatial-analysis/space-time-tests/cpu-mantel-test-operation';
import {getGPUSpaceTimeParameterValues} from '../../../src/gpu-spatial-analysis/space-time-tests/space-time-parameters';
import {computeSpatialWeightsAlgebraOnCPU} from '../../../src/gpu-spatial-analysis/spatial-weights/cpu-spatial-weights-algebra-operation';

// This regression depends on the direct CPU Mantel change in C5-2/handoff.md.
it('suppresses a certificate-only failure on weights from CPU algebra and recovers', () => {
  const complete = Uint32Array.of(0);
  const source = {
    offsets: Uint32Array.of(0, 2, 3, 3),
    neighbors: Uint32Array.of(1, 2, 2),
    weights: Float32Array.of(1, 1, 1),
    distances: Float32Array.of(1, 4, 3),
    status: {complete}
  };
  function runMantel(certificate: number) {
    complete[0] = certificate;
    const weights = computeSpatialWeightsAlgebraOnCPU(
      {left: source, right: source},
      {operation: 'union', capacity: 3, distances: true}
    );
    expect(weights.status.candidateOverflow[0]).toBe(0);
    expect(weights.status.complete?.[0]).toBe(certificate);
    return computeMantelTestOnCPU(
      {
        ...weights,
        distances: weights.distances!,
        times: Float32Array.of(0, 1, 4),
        parameters: getGPUSpaceTimeParameterValues({seed: 1, permutationCount: 3})
      },
      {maximumPermutations: 3}
    );
  }
  const failed = runMantel(0);
  expect(failed.statistics.every(Number.isNaN)).toBe(true);
  expect(failed.summary.every(Number.isNaN)).toBe(true);
  expect(failed.permutationCount[0]).toBe(0);
  expect(failed.usablePermutationCount[0]).toBe(0);
  const recovered = runMantel(1);
  expect(recovered.statistics[0]).toBeCloseTo(1);
  expect(recovered.permutationCount[0]).toBe(3);
});
