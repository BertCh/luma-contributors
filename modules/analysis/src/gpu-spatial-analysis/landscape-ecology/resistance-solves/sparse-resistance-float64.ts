// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** Prepared edge-list Laplacian shared by the binary64 single-pair and focal-pair solves. */
type ResistanceSystem = {
  edges: Uint32Array;
  conductances: Float32Array;
  labels: Uint32Array;
  inverseDiagonal: Float64Array;
  invalidCount: number;
};

function findComponent(labels: Uint32Array, vertex: number): number {
  while (labels[vertex] !== vertex) {
    labels[vertex] = labels[labels[vertex]];
    vertex = labels[vertex];
  }
  return vertex;
}

/** Borrow the packed arrays. Validate edge values, join positive edges and build the diagonal once. */
export function createFloat64ResistanceSystem(
  vertexCount: number,
  edges: Uint32Array,
  conductances: Float32Array
): ResistanceSystem {
  const labels = Uint32Array.from({length: vertexCount}, (_, vertex) => vertex);
  const ranks = new Uint32Array(vertexCount);
  const inverseDiagonal = new Float64Array(vertexCount);
  let invalidCount = 0;
  for (let edge = 0; edge < conductances.length; edge++) {
    const first = edges[2 * edge];
    const second = edges[2 * edge + 1];
    const conductance = conductances[edge];
    if (
      first >= vertexCount ||
      second >= vertexCount ||
      !Number.isFinite(conductance) ||
      conductance < 0
    ) {
      invalidCount++;
      continue;
    }
    if (conductance === 0 || first === second) continue;
    inverseDiagonal[first] += conductance;
    inverseDiagonal[second] += conductance;
    const firstRoot = findComponent(labels, first);
    const secondRoot = findComponent(labels, second);
    if (firstRoot === secondRoot) continue;
    if (ranks[firstRoot] < ranks[secondRoot]) {
      labels[firstRoot] = secondRoot;
    } else {
      labels[secondRoot] = firstRoot;
      if (ranks[firstRoot] === ranks[secondRoot]) ranks[firstRoot]++;
    }
  }
  for (let vertex = 0; vertex < vertexCount; vertex++) {
    labels[vertex] = findComponent(labels, vertex);
    if (inverseDiagonal[vertex] > 0) inverseDiagonal[vertex] = 1 / inverseDiagonal[vertex];
  }
  return {edges, conductances, labels, inverseDiagonal, invalidCount};
}

function multiplyResistanceLaplacian(
  {edges, conductances}: ResistanceSystem,
  values: Float64Array | Float32Array,
  product: Float64Array
): void {
  product.fill(0);
  for (let edge = 0; edge < conductances.length; edge++) {
    const first = edges[2 * edge];
    const second = edges[2 * edge + 1];
    const conductance = conductances[edge];
    if (conductance === 0 || first === second) continue;
    const flow = conductance * (values[first] - values[second]);
    product[first] += flow;
    product[second] -= flow;
  }
}

function measureResistanceResidual(
  system: ResistanceSystem,
  voltage: Float64Array | Float32Array,
  product: Float64Array,
  source: number,
  sink: number
): number {
  multiplyResistanceLaplacian(system, voltage, product);
  let maximumResidual = 0;
  for (let vertex = 0; vertex < system.labels.length; vertex++) {
    if (system.labels[vertex] !== system.labels[sink]) continue;
    if (!Number.isFinite(voltage[vertex])) return Infinity;
    const injection = Number(vertex === source) - Number(vertex === sink);
    maximumResidual = Math.max(maximumResidual, Math.abs(product[vertex] - injection));
  }
  return maximumResidual;
}

/**
 * Binary64 grounded-Laplacian CG, promoted from the sparse GPU test's Jacobi-PCG reference.
 * The legacy recipe uses the same recurrence with an identity preconditioner. Each edge adds
 * equal and opposite flow to its endpoints. The sink row is zeroed only for iteration, so the
 * independently recomputed current balance still includes the sink's unit extraction. When
 * supplied, `publishedVoltage` receives the rounded candidate and is used for this balance check.
 */
export function solveFloat64Resistance(
  system: ResistanceSystem,
  source: number,
  sink: number,
  maximumIterations: number,
  tolerance: number,
  preconditioner: 'identity' | 'jacobi',
  publishedVoltage?: Float32Array
) {
  const {labels, inverseDiagonal, invalidCount} = system;
  const vertexCount = labels.length;
  const voltage = new Float64Array(vertexCount);
  const reachable = invalidCount === 0 && labels[source] === labels[sink];
  if (!reachable) {
    return {voltage, reachable, iterationCount: 0, maximumResidual: NaN, recursiveResidualNorm: 1};
  }

  const residual = new Float64Array(vertexCount);
  const direction = new Float64Array(vertexCount);
  const product = new Float64Array(vertexCount);
  const diagonal = preconditioner === 'jacobi' ? inverseDiagonal : undefined;
  residual[source] = 1;
  direction[source] = diagonal?.[source] ?? 1;
  let residualDotPreconditioned = direction[source];
  let residualSquared = 1;
  let iterationCount = 0;
  let maximumResidual: number | undefined;
  const measureCandidate = () => {
    publishedVoltage?.set(voltage);
    return measureResistanceResidual(system, publishedVoltage ?? voltage, product, source, sink);
  };
  while (iterationCount < maximumIterations) {
    if (Math.sqrt(residualSquared) <= tolerance) {
      maximumResidual = measureCandidate();
      if (maximumResidual <= tolerance) break;
    }
    if (!(residualDotPreconditioned > 0)) break;
    multiplyResistanceLaplacian(system, direction, product);
    product[sink] = 0;
    let curvature = 0;
    for (let vertex = 0; vertex < vertexCount; vertex++) {
      curvature += direction[vertex] * product[vertex];
    }
    if (!(curvature > 0) || !Number.isFinite(curvature)) break;
    const step = residualDotPreconditioned / curvature;
    if (!Number.isFinite(step)) break;
    let nextResidualDotPreconditioned = 0;
    residualSquared = 0;
    for (let vertex = 0; vertex < vertexCount; vertex++) {
      voltage[vertex] += step * direction[vertex];
      residual[vertex] -= step * product[vertex];
      const squared = residual[vertex] ** 2;
      residualSquared += squared;
      nextResidualDotPreconditioned += squared * (diagonal?.[vertex] ?? 1);
    }
    iterationCount++;
    maximumResidual = undefined;
    const scale = nextResidualDotPreconditioned / residualDotPreconditioned;
    for (let vertex = 0; vertex < vertexCount; vertex++) {
      direction[vertex] = residual[vertex] * (diagonal?.[vertex] ?? 1) + scale * direction[vertex];
    }
    residualDotPreconditioned = nextResidualDotPreconditioned;
  }

  return {
    voltage,
    reachable,
    iterationCount,
    maximumResidual: maximumResidual ?? measureCandidate(),
    recursiveResidualNorm: Math.sqrt(residualSquared)
  };
}
