// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPUBoundedResultStatusPort} from '../../analysis-core/contracts/status';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateMaximumCount,
  validateOption,
  validateRequirement,
  validateSinglePackedView,
  validateStatusFields,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  getGraphSignalFilterCommandNodeCount,
  getGraphSignalFilterNodes
} from './graph-signal-filter-nodes';
import {
  GRAPH_SIGNAL_FILTER_ID,
  GRAPH_SIGNAL_FILTER_KINDS,
  GPU_GRAPH_SIGNAL_FILTER_MAXIMUM_EDGE_COUNT,
  GPU_GRAPH_SIGNAL_FILTER_MAXIMUM_FILTER_COUNT,
  GPU_GRAPH_SIGNAL_FILTER_MAXIMUM_ITERATIONS,
  GPU_GRAPH_SIGNAL_FILTER_MAXIMUM_POLYNOMIAL_DEGREE,
  GPU_GRAPH_SIGNAL_FILTER_MAXIMUM_VERTEX_COUNT,
  type GPUGraphSignalFilterBand
} from './graph-signal-filter-parameters';

const STATUS_FIELDS = [
  'invalidCount',
  'iterationCount',
  'converged',
  'iterationLimitReached',
  'complete',
  'approximation',
  'inputIncomplete'
] as const;

/** Packed symmetric weighted CSR on explicit vertex rows. */
export type GPUGraphSignalFilterTopology = {
  /** Starts at zero, is nondecreasing, and ends at neighbors.length, with no spare slots. */
  offsets: GraphDataView<'uint32'>;
  /** Strictly ascending unique vertex indices per row. Self loops are allowed. */
  neighbors: GraphDataView<'uint32'>;
  /** A positive weight per slot, with identical float32 weights for reciprocal entries. */
  weights: GraphDataView<'float32'>;
  /** If supplied, a value other than one suppresses results. */
  status?: {complete: GraphDataView<'uint32'>};
};

/** One uint32 row for each status word. */
export type GPUGraphSignalFilterStatus = Required<
  Pick<GPUBoundedResultStatusPort, Exclude<(typeof STATUS_FIELDS)[number], 'inputIncomplete'>>
> & {
  /** One when the incoming topology certificate is present and differs from one. */
  inputIncomplete: GraphDataView<'uint32'>;
};

export type GPUGraphSignalFilterOutput = {
  /** Band-major float32 values: index = filterIndex * vertexCount + vertex. Invalid rows are NaN. */
  filtered: GraphDataView<'float32'>;
  /** A uint32 per filtered value, one when usable. */
  validity: GraphDataView<'uint32'>;
  /** One float32: upper endpoint of the polynomial interval, or NaN on invalid input. */
  lambdaUpperBound: GraphDataView<'float32'>;
  status: GPUGraphSignalFilterStatus;
};

export type GPUGraphSignalFilterProps = {
  id?: string;
  topology: GPUGraphSignalFilterTopology;
  /** One finite float32 signal value of magnitude at most 2^60 per vertex. */
  signal: GraphDataView<'float32'>;
  /** Unique names in output order. Transfer function kinds are fixed for a compiled graph. */
  filters: readonly GPUGraphSignalFilterBand[];
  /** Use getGPUGraphSignalFilterParameterValues to pack the live tolerance and scales. */
  parameters: GraphDataView<'float32'>;
  /** Degree of the Chebyshev polynomial. Defaults to 48. */
  polynomialDegree?: number;
  /** Budget for the spectral bound, independent of polynomialDegree. Defaults to 16. */
  maximumIterations?: number;
  output: GPUGraphSignalFilterOutput;
};

/**
 * Filters one graph-vertex signal with the symmetric normalized Laplacian
 * L = D^(-1/2) (D - W) D^(-1/2). An isolated vertex has a zero Laplacian row. A self
 * loop contributes once to D and cancels in D - W. Graph coordinates are unnecessary.
 * The denominator uses float32 row degrees, so a contribution smaller than the local
 * rounding resolution can disappear from the degree. The diagonal numerator sums
 * non-self weights separately to retain the contribution of weak off-diagonal edges.
 *
 * Transfer functions at eigenvalue lambda are exp(-scale * lambda) for heat, the difference
 * between the short- and long-scale heat kernels for band-pass, and g(scale * lambda) for
 * the Hammond et al. spectral wavelet with a C1 transition from x to 2/x on [1, 2].
 * All bands share one sparse polynomial basis. The approximation is anchored at lambda = 0.
 *
 * A positive-vector power iteration bounds the spectral radius of the entrywise absolute
 * Laplacian, which bounds lambda_max(L). The universal bound of two, with float32 padding,
 * is also used. The upper bound remains usable at a budget exit. Convergence certifies
 * the comparison matrix's float32 quotient spread met tolerance. A graph with no stored
 * edges converges without iterations.
 *
 * Complete certifies that every requested polynomial value is usable. Approximation marks
 * a polynomial evaluated on a nonzero interval. InvalidCount counts vertex rows with a bad
 * signal, CSR span, local edge data or reciprocal edge. Bad parameters, any invalid vertex
 * row or an incomplete topology suppress all bands. Nonfinite computed values are invalid.
 *
 * Per-frame: contents of all views, including CSR, topology certificate, signal and parameters.
 * Compile-time: view identities and lengths, ID, filters' names and kinds, polynomialDegree,
 * and maximumIterations. Packed views only.
 */
export class GPUGraphSignalFilter implements GPUCommandNodeProducer {
  readonly id: string;
  readonly vertexCount: number;
  readonly estimatedCommandNodeCount: number;

  private readonly plan: Required<Omit<GPUGraphSignalFilterProps, 'id'>>;

  constructor(props: GPUGraphSignalFilterProps) {
    const captured = captureConstructionFields(props, [
      'id',
      'topology',
      'signal',
      'filters',
      'parameters',
      'polynomialDegree',
      'maximumIterations',
      'output'
    ]);
    const id = captured.id ?? GRAPH_SIGNAL_FILTER_ID;
    const polynomialDegree = captured.polynomialDegree ?? 48;
    const maximumIterations = captured.maximumIterations ?? 16;
    validateCapacity(
      id,
      'polynomialDegree',
      polynomialDegree,
      0,
      GPU_GRAPH_SIGNAL_FILTER_MAXIMUM_POLYNOMIAL_DEGREE,
      'GPU_GRAPH_SIGNAL_FILTER_MAXIMUM_POLYNOMIAL_DEGREE'
    );
    validateCapacity(
      id,
      'maximumIterations',
      maximumIterations,
      0,
      GPU_GRAPH_SIGNAL_FILTER_MAXIMUM_ITERATIONS,
      'GPU_GRAPH_SIGNAL_FILTER_MAXIMUM_ITERATIONS'
    );
    validateRequirement(id, captured.topology != null, 'topology must supply packed CSR views');
    const topologyPorts = captureConstructionFields(captured.topology, [
      'offsets',
      'neighbors',
      'weights',
      'status'
    ]);
    const inputStatus = topologyPorts.status;
    if (inputStatus !== undefined) {
      validateRequirement(
        id,
        inputStatus !== null && typeof inputStatus === 'object',
        'topology.status must supply complete'
      );
      validateStatusFields(
        id,
        inputStatus,
        ['complete'],
        field => `topology.status.${String(field)} is unsupported; supply only complete`
      );
    }
    const topology = {
      ...topologyPorts,
      status: inputStatus ? captureConstructionFields(inputStatus, ['complete']) : undefined
    };
    const {signal, parameters} = captured;
    validateView(id, 'topology.offsets', topology.offsets, 'uint32');
    const vertexCount = topology.offsets.length - 1;
    validateCapacity(
      id,
      'topology vertex count',
      vertexCount,
      1,
      GPU_GRAPH_SIGNAL_FILTER_MAXIMUM_VERTEX_COUNT,
      'GPU_GRAPH_SIGNAL_FILTER_MAXIMUM_VERTEX_COUNT'
    );
    validateView(id, 'topology.neighbors', topology.neighbors, 'uint32');
    const edgeCount = topology.neighbors.length;
    validateMaximumCount(
      id,
      'topology.neighbors length',
      edgeCount,
      GPU_GRAPH_SIGNAL_FILTER_MAXIMUM_EDGE_COUNT,
      'GPU_GRAPH_SIGNAL_FILTER_MAXIMUM_EDGE_COUNT'
    );
    validateView(id, 'topology.weights', topology.weights, 'float32', edgeCount);
    if (topology.status) {
      validateView(id, 'topology.status.complete', topology.status.complete, 'uint32', 1);
    }
    validateView(id, 'signal', signal, 'float32', vertexCount);

    const requestedFilters = captured.filters;
    validateRequirement(id, Array.isArray(requestedFilters), 'filters must be an array');
    const filterCount = requestedFilters.length;
    validateCapacity(
      id,
      'filters.length',
      filterCount,
      1,
      GPU_GRAPH_SIGNAL_FILTER_MAXIMUM_FILTER_COUNT,
      'GPU_GRAPH_SIGNAL_FILTER_MAXIMUM_FILTER_COUNT'
    );
    const names = new Set<string>();
    const filters: GPUGraphSignalFilterBand[] = [];
    for (let index = 0; index < filterCount; index++) {
      const filter: GPUGraphSignalFilterBand = requestedFilters[index];
      validateRequirement(
        id,
        filter != null && typeof filter === 'object',
        `filters[${index}] must supply name and kind`
      );
      const band = captureConstructionFields(filter, ['name', 'kind']);
      validateRequirement(
        id,
        typeof band.name === 'string' && band.name.trim().length > 0 && !names.has(band.name),
        `filters[${index}].name must be a unique nonempty string`
      );
      names.add(band.name);
      validateOption(id, `filters[${index}].kind`, band.kind, GRAPH_SIGNAL_FILTER_KINDS);
      filters.push(band);
    }
    validateView(id, 'parameters', parameters, 'float32', 1 + 2 * filterCount);

    validateRequirement(id, captured.output != null, 'output must be supplied');
    const outputPorts = captureConstructionFields(captured.output, [
      'filtered',
      'validity',
      'lambdaUpperBound',
      'status'
    ]);
    validateRequirement(
      id,
      outputPorts.status != null && typeof outputPorts.status === 'object',
      'output.status must be supplied'
    );
    validateStatusFields(
      id,
      outputPorts.status,
      STATUS_FIELDS,
      field => `output.status.${String(field)} is unsupported`
    );
    const status = captureConstructionFields(outputPorts.status, STATUS_FIELDS);
    const output = {...outputPorts, status};
    for (const name of STATUS_FIELDS) {
      validateView(id, `output.status.${name}`, status[name], 'uint32', 1);
    }
    validateView(id, 'output.filtered', output.filtered, 'float32', vertexCount * filterCount);
    validateView(id, 'output.validity', output.validity, 'uint32', vertexCount * filterCount);
    validateView(id, 'output.lambdaUpperBound', output.lambdaUpperBound, 'float32', 1);
    const {inputs, outputs} = getNamedViews(topology, signal, parameters, output);
    validateDisjointWritableViews(id, outputs, {strictAlignedBindings: true});
    validateGraphOutputsDisjointFromInputs(id, outputs, inputs);
    this.estimatedCommandNodeCount = getGraphSignalFilterCommandNodeCount(
      vertexCount,
      edgeCount,
      maximumIterations,
      polynomialDegree
    );
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
    this.id = id;
    this.vertexCount = vertexCount;
    this.plan = {
      topology,
      signal,
      parameters,
      filters,
      polynomialDegree,
      maximumIterations,
      output
    };
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {topology, signal, parameters, output, filters, polynomialDegree, maximumIterations} =
      this.plan;
    const {inputs, outputs} = getNamedViews(topology, signal, parameters, output);
    validateGraphViewsBelongToGraph(this.id, graph, [
      ...Object.values(inputs),
      ...Object.values(outputs)
    ]);
    validateGraphChunkBindingRanges(graph, this.id, {
      ...inputs,
      'topology.neighbors': topology.neighbors.length ? topology.neighbors : undefined,
      'topology.weights': topology.weights.length ? topology.weights : undefined,
      ...outputs
    });
    const sparse = topology.weights.length > 0 && (maximumIterations > 0 || polynomialDegree > 0);
    for (const [name, length] of [
      ['invalid row scratch', 4 * this.vertexCount],
      ['row data scratch', sparse ? 8 * this.vertexCount : 0],
      ['normalized weights scratch', sparse ? 4 * topology.weights.length : 0],
      ['first basis response scratch', sparse && polynomialDegree > 1 ? 4 * this.vertexCount : 0],
      ['coefficients scratch', sparse ? 4 * polynomialDegree * filters.length : 0]
    ] as const) {
      if (length === 0) continue;
      validateGPUStorageBindingByteLength(
        graph.device,
        this.id,
        name,
        length,
        'reduce the graph or filter bank'
      );
      validateMaximumCount(
        this.id,
        `${name} byteLength`,
        length,
        graph.device.limits.maxBufferSize
      );
    }
    return getGraphSignalFilterNodes(graph, this.id, this.plan, this.vertexCount);
  }
}

function validateView(
  id: string,
  name: string,
  view: GraphDataView,
  format: 'float32' | 'uint32',
  length?: number
): void {
  validateSinglePackedView(view, [format], {id, contributor: id}, name);
  if (length !== undefined) validateViewLength(id, name, view, length);
}

function getNamedViews(
  topology: GPUGraphSignalFilterTopology,
  signal: GraphDataView<'float32'>,
  parameters: GraphDataView<'float32'>,
  output: GPUGraphSignalFilterOutput
) {
  return {
    inputs: {
      'topology.offsets': topology.offsets,
      'topology.neighbors': topology.neighbors,
      'topology.weights': topology.weights,
      'topology.status.complete': topology.status?.complete,
      signal,
      parameters
    },
    outputs: {
      'output.filtered': output.filtered,
      'output.validity': output.validity,
      'output.lambdaUpperBound': output.lambdaUpperBound,
      ...Object.fromEntries(
        STATUS_FIELDS.map(name => [`output.status.${name}`, output.status[name]])
      )
    }
  };
}
