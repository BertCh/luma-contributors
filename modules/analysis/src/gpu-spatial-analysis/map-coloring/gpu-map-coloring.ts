// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandNode,
  type GraphDataView
} from '@luma.gl/graph/gpu-core';
import type {GPUCommandNodeProducer} from '@luma.gl/graph/gpu-core';
import {createFillNode, createWGSLKernelNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateSinglePackedView
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  createRasterIterationFinalizeNode,
  createRasterIterationGateNode,
  createRasterIterationResetNode,
  createRasterIterationState,
  getRasterIterationCondition,
  validateRasterIterations
} from '../../raster-analysis/cost-distance/raster-relaxation';
import {HASH_UINT32_WGSL} from '../../analysis-core/kernels/hash-uint32';
import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {validateGPUStorageBindingByteLength} from '../../analysis-core/kernels/gpu-contributor-utils';
import {validateGeographicDistributionViews} from '../geographic-distribution/geographic-distribution-validation';
import {validateGeometryReadWriteViews} from '../../analysis-core/graph-support/geometry-storage-validation';
import type {GPUSpatialWeights} from '../spatial-weights/spatial-weights';
import {
  getGPUSpatialWeightsChunkDispatches,
  getGPUSpatialWeightsLossViews,
  getGPUSpatialWeightsOrChunksViews,
  validateGPUSpatialWeightsOrChunks,
  type GPUChunkedSpatialWeights
} from '../spatial-weights/gpu-chunked-spatial-weights';
import {getWeightsRowBodyWGSL} from '../spatial-regression/chunked-weights-kernels';
import type {GPUIterationStatusPort} from '../../analysis-core/contracts/status';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {snapshotWeightsPort} from '../spatial-weights/weights-construction-snapshot';

const OPERATION = 'GPUMapColoring';

/** Degree comparison of the largest-degree-first order, placed before the hash comparison. */
const DEGREE_COMPARISON_WGSL = `
  if (otherDegree != rowDegree) {
    return otherDegree > rowDegree;
  }`;

/** Color value of a row that was not colored (only when `converged` is 0). */
export const GPU_MAP_COLORING_UNCOLORED = 0xffffffff;

/** Default compile-time cap on coloring rounds. */
export const GPU_MAP_COLORING_DEFAULT_MAXIMUM_ITERATIONS = 64;

/** Number of `uint32` words in the per-frame `parameters` view of {@link GPUMapColoring}. */
export const GPU_MAP_COLORING_PARAMETER_LENGTH = 1;

/**
 * Order in which rows claim colors.
 *
 * - `'largest-degree-first'`: rows with more neighbors go first (Welsh-Powell order inside
 *   Jones-Plassmann). Ties break by the seeded hash, then by lower row ID.
 * - `'random'`: seeded hash only, then lower row ID.
 */
export type GPUMapColoringPriority = 'largest-degree-first' | 'random';

/** Per-frame settings of {@link GPUMapColoring}, packed by {@link getGPUMapColoringParameterValues}. */
export type GPUMapColoringSettings = {
  /**
   * Seed of the hashed priorities, a uint32. Default 0. Different seeds give different valid
   * colorings (with `'largest-degree-first'` the seed only orders rows of equal degree).
   */
  seed?: number;
};

/**
 * Packs {@link GPUMapColoringSettings} into the {@link GPU_MAP_COLORING_PARAMETER_LENGTH} `uint32`
 * words of the `parameters` view: `[seed]`.
 *
 * @throws If `seed` is not an integer in `[0, 2^32 - 1]`.
 */
export function getGPUMapColoringParameterValues(
  settings: GPUMapColoringSettings = {}
): Uint32Array {
  const seed = settings.seed ?? 0;
  if (!Number.isInteger(seed) || seed < 0 || seed > 0xffffffff) {
    throw new Error('GPUMapColoring seed must be a uint32');
  }
  return Uint32Array.of(seed);
}

/** Caller-owned outputs of {@link GPUMapColoring}. */
export type GPUMapColoringOutput = {
  /**
   * Color index per row, from 0. A row that did not finish within `maximumIterations` holds
   * {@link GPU_MAP_COLORING_UNCOLORED}; every row does when the weights status reports loss.
   */
  colors: GraphDataView<'uint32'>;
  /** Optional one-row output: number of colors used (largest color plus one). */
  colorCount?: GraphDataView<'uint32'>;
  /**
   * Optional one-row output: number of neighbor pairs `(i, j)` with `j > i` whose rows share a
   * color. 0 certifies a proper coloring only for symmetric adjacency and completed coloring
   * (`converged` is 1). Uncolored rows never conflict.
   */
  conflictCount?: GraphDataView<'uint32'>;
  /**
   * Optional status words: `converged` is 1 when every row was colored within
   * `maximumIterations`, else 0; `iterationCount` is the number of rounds that ran.
   */
  status?: Pick<GPUIterationStatusPort, 'converged' | 'iterationCount'>;
};

/**
 * Properties for {@link GPUMapColoring}.
 *
 * Compile-time (needs a new graph): view lengths, `maximumIterations` and which optional outputs
 * are present. Per-frame: the contents of `weights` and `parameters` (the seed).
 */
export type GPUMapColoringProps = {
  /** Prefix for generated node and transient IDs. Defaults to `'map-coloring'`. */
  id?: string;
  /**
   * Square self-join adjacency, usually `GPUContiguityWeights` output (rook for maps, queen to also
   * separate polygons that touch at a point). Only the pattern is used, so weights of any value
   * work. The pattern must be symmetric (`j` in row `i` implies `i` in row `j`); an asymmetric
   * pattern can yield a color conflict. `conflictCount` counts an equal-color CSR entry only
   * when `neighbor > row`; descending entries such as `1 -> 0` are not counted. Zero reported
   * conflicts therefore do not certify a proper coloring for an asymmetric pattern.
   * Weights from `GPUNeighborSearch` carry their own `spatialContext`; topology-only weights
   * may omit it. No context check is needed because coloring uses only adjacency.
   * When `weights.status` (or a chunk's status) carries `overflow` or `candidateOverflow`, a
   * nonzero flag suppresses the coloring: every row is uncolored, `colorCount` and
   * `conflictCount` are 0 and `converged` is 0.
   */
  weights: GPUSpatialWeights | GPUChunkedSpatialWeights;
  /**
   * Per-frame settings: {@link GPU_MAP_COLORING_PARAMETER_LENGTH} `uint32` words written with
   * {@link getGPUMapColoringParameterValues}.
   */
  parameters: GraphDataView<'uint32'>;
  /** Caller-owned outputs. */
  output: GPUMapColoringOutput;
  /**
   * Compile-time cap on rounds, in `[1, 1024]`. Default 64. Each round adds two nodes, and
   * rounds after convergence are skipped on the GPU. Hashed priorities need about `O(log n)` rounds
   * on map graphs; the longest decreasing-priority chain bounds the count. Largest-degree-first
   * chains are a short run per distinct degree, so planar maps need a few rounds more than
   * `'random'`; the default is still ample.
   */
  maximumIterations?: number;
  /**
   * Compile-time row order, `'largest-degree-first'` (default) or `'random'`. The result is a
   * proper, seed-deterministic coloring equal to sequential greedy in that order. Largest-degree-first
   * usually needs fewer colors. The degree of a row is its CSR row length, so self loops and
   * duplicate entries count (a contiguity pattern has neither); the order stays a strict total
   * order, so correctness never depends on the degree being exact.
   */
  priority?: GPUMapColoringPriority;
};

/**
 * Greedy parallel graph coloring of polygon contiguity (Jones-Plassmann, largest degree first), so adjacent polygons
 * never share a color: the classic "map coloring" for choropleth-free categorical maps.
 *
 * **Algorithm.** Rows are ordered by priority: by default descending degree (CSR row length), ties
 * broken by a seeded integer hash of the row ID, then by the lowest ID (`priority: 'random'` uses
 * the hash and ID only). In each round every uncolored row whose priority is higher than
 * every uncolored neighbor takes the lowest color not used by its colored neighbors (first free
 * slot of 32-color bit windows). Such rows are never adjacent. Each round is one fused pass that
 * reads and writes colors with atomics (see the kernel comment); the result equals sequential greedy coloring in priority order and is deterministic for a given
 * seed.
 *
 * **Quality.** The color count is not minimal: greedy coloring uses at most `maxDegree + 1`
 * colors, and the four-color theorem's bound is not targeted. Largest-degree-first typically saves
 * a color over random order; expect about 4 to 5 colors on typical planar subdivisions. Try several
 * seeds (graphs per seed) and keep the one with the fewest colors if that matters.
 *
 * **Verification.** `conflictCount` counts neighbor pairs that share a color; it is 0 for a symmetric
 * pattern. `output.status.converged` reports whether every row finished within `maximumIterations`.
 * Incomplete adjacency (a nonzero `overflow` or `candidateOverflow` in the weights status)
 * suppresses the coloring: every row is uncolored and `converged` is 0.
 *
 * Consumes a contiguity (adjacency) pattern only, so it takes no `spatialContext`.
 */
export class GPUMapColoring implements GPUCommandNodeProducer {
  /** Prefix for every node and transient ID. */
  readonly id: string;
  /** Validated properties. */
  readonly props;
  /** Compile-time round cap. */
  readonly maximumIterations: number;
  /** Row order. */
  readonly priority: GPUMapColoringPriority;

  constructor(inputProps: GPUMapColoringProps) {
    const captured = captureConstructionFields(inputProps, [
      'id',
      'weights',
      'parameters',
      'maximumIterations',
      'priority',
      'output'
    ]);
    const outputSnapshot = captureConstructionFields(captured.output, [
      'colors',
      'colorCount',
      'conflictCount',
      'status'
    ]);
    const props = Object.freeze({
      ...captured,
      weights: snapshotWeightsPort(captured.weights),
      output: Object.freeze({
        ...outputSnapshot,
        ...(outputSnapshot.status
          ? {
              status: captureConstructionFields(outputSnapshot.status, [
                'converged',
                'iterationCount'
              ])
            }
          : {})
      })
    });
    const id = props.id ?? 'map-coloring';
    this.id = id;
    this.props = props;
    this.maximumIterations = props.maximumIterations ?? GPU_MAP_COLORING_DEFAULT_MAXIMUM_ITERATIONS;
    validateRasterIterations(id, 'maximumIterations', this.maximumIterations);
    this.priority = props.priority ?? 'largest-degree-first';
    if (this.priority !== 'largest-degree-first' && this.priority !== 'random') {
      throw new Error(`${id} priority must be 'largest-degree-first' or 'random'`);
    }
    const rows = validateGPUSpatialWeightsOrChunks(id, props.weights);
    const {output} = props;
    validateSinglePackedView(props.parameters, ['uint32'], `${id} parameters`);
    if (props.parameters.length < GPU_MAP_COLORING_PARAMETER_LENGTH) {
      throw new Error(`${id} parameters must hold ${GPU_MAP_COLORING_PARAMETER_LENGTH} uint32`);
    }
    validateSinglePackedView(output.colors, ['uint32'], `${id} output.colors`);
    if (output.colors.length !== rows) {
      throw new Error(`${id} output.colors length must equal the weights row count`);
    }
    for (const [name, view] of [
      ['colorCount', output.colorCount],
      ['conflictCount', output.conflictCount],
      ['status.converged', output.status?.converged],
      ['status.iterationCount', output.status?.iterationCount]
    ] as const) {
      if (view) {
        validateSinglePackedView(view, ['uint32'], `${id} output.${name}`);
        if (view.length < 1) {
          throw new Error(`${id} output.${name} must hold one uint32`);
        }
      }
    }
    validateGraphOutputsDisjointFromInputs(id, getOutputs(output), [
      ...getGPUSpatialWeightsOrChunksViews(props.weights),
      props.parameters
    ]);
    validateGeographicDistributionViews(
      id,
      {},
      {
        colors: output.colors,
        colorCount: output.colorCount,
        conflictCount: output.conflictCount,
        converged: output.status?.converged,
        iterationCount: output.status?.iterationCount
      },
      [
        {reads: {}, writes: {colors: output.colors, colorCount: output.colorCount}},
        {
          reads: {},
          writes: {
            converged: output.status?.converged,
            iterationCount: output.status?.iterationCount
          }
        }
      ]
    );
    // Conflict verification reads colors while writing the scalar. Separate aligned ranges
    // still cannot mix read-only and writable storage uses of one physical buffer.
    validateGeometryReadWriteViews(id, [output.colors], [output.conflictCount]);
  }

  /** Returns the clear, gated round, and verification nodes in dependency order. */
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props, maximumIterations, priority} = this;
    const {weights, parameters, output} = props;
    const {colors} = output;
    const dispatches = getGPUSpatialWeightsChunkDispatches(weights);
    validateGraphChunkBindingRanges(graph, id, {
      parameters,
      ...Object.fromEntries(getOutputs(output).map((view, index) => [`output.${index}`, view])),
      ...Object.fromEntries(
        dispatches.flatMap((dispatch, index) => [
          [`offsets.${index}`, dispatch.weights.offsets],
          [`neighbors.${index}`, dispatch.weights.neighbors]
        ])
      )
    });
    for (const [name, bytes] of [
      ['color iteration status scratch', 16],
      ['color indirect dispatch scratch', 12],
      ['color count scratch', 4],
      ...(priority === 'largest-degree-first' && !dispatches[0].isWhole
        ? [['color degree scratch', colors.length * 4]]
        : [])
    ] as [string, number][])
      validateGPUStorageBindingByteLength(graph.device, id, name, bytes, 'reduce row count');
    validateGraphViewsBelongToGraph(id, graph, [
      ...getGPUSpatialWeightsOrChunksViews(weights),
      parameters,
      ...getOutputs(output)
    ]);
    const rows = colors.length;
    const state = createRasterIterationState(graph, `${id}-rounds`, OPERATION, rows, id);
    const colorCount =
      output.colorCount ?? createTransientView(graph, `${id}-color-count`, 'uint32', 1);
    // The seed is read per frame from `parameters`, so the source is the same for every seed.
    const degreeFirst = priority === 'largest-degree-first';
    const priorityWGSL = `const UNCOLORED: u32 = ${GPU_MAP_COLORING_UNCOLORED}u;

${HASH_UINT32_WGSL}
fn priorityHash(value: u32, seed: u32) -> u32 {
  return hashUint32(value ^ seed);
}

// True when row 'other' is claimed before row 'index' (a strict total order: no two rows tie).
fn outranks(other: u32, otherDegree: u32, index: u32, rowDegree: u32, seed: u32) -> bool {${degreeFirst ? DEGREE_COMPARISON_WGSL : ''}
  let otherHash = priorityHash(other, seed);
  let rowHash = priorityHash(index, seed);
  return otherHash > rowHash || (otherHash == rowHash && other < index);
}`;

    const nodes: GPUCommandNode<Parameters>[] = [
      createFillNode<Parameters>(graph, {
        id: `${id}-colors-clear`,
        operation: OPERATION,
        view: colors,
        type: 'u32',
        value: `${GPU_MAP_COLORING_UNCOLORED}u`
      }),
      createFillNode<Parameters>(graph, {
        id: `${id}-color-count-clear`,
        operation: OPERATION,
        view: colorCount,
        type: 'u32',
        value: '0u',
        componentCount: 1
      }),
      createRasterIterationResetNode<Parameters>(graph, {
        id: `${id}-rounds-reset`,
        operation: OPERATION,
        state
      })
    ];
    // A neighbor's degree lives in the chunk that owns its row, so chunked weights gather the row
    // degrees once; a whole CSR reads them from `offsets` directly.
    const degrees =
      degreeFirst && !dispatches[0].isWhole
        ? createTransientView(graph, `${id}-degrees`, 'uint32', rows)
        : undefined;
    if (degrees) {
      nodes.push(
        ...dispatches.map(dispatch =>
          createWGSLKernelNode<Parameters>(graph, {
            id: `${id}-degrees${dispatch.idSuffix}`,
            operation: OPERATION,
            variant: 'degrees',
            bindings: [
              {name: 'offsets', view: dispatch.weights.offsets, type: 'u32', access: 'read'},
              {name: 'degrees', view: degrees, type: 'u32', access: 'read_write'}
            ],
            invocationCount: dispatch.rowCount,
            declarations: dispatch.constantsWGSL,
            body: `degrees[degreesOffset + WEIGHTS_ROW_START + index] = offsets[offsetsOffset + index + 1u] - offsets[offsetsOffset + index];`
          })
        )
      );
    }
    for (let round = 0; round < maximumIterations; round++) {
      const roundId = `${id}-round-${round}`;
      const gate = getRasterIterationCondition<Parameters>(state, roundId);
      nodes.push(
        // One fused pass per round. A row colors itself as soon as every higher-priority neighbor
        // is colored, reading neighbor colors with atomic loads while other rows write theirs. That
        // is race free for the result: an uncolored row only ever sees colored neighbors that
        // outrank it (a lower-priority neighbor waits for this row), and those colors are final, so
        // the outcome is still sequential greedy in priority order for any scheduling. Rows that
        // see a neighbor colored earlier in the same round finish sooner than in a two-phase
        // round, so fewer rounds are needed.
        ...dispatches.map(dispatch => {
          const otherDegreeWGSL = degreeFirst
            ? degrees
              ? 'degrees[degreesOffset + other]'
              : 'offsets[offsetsOffset + other + 1u] - offsets[offsetsOffset + other]'
            : '0u';
          return createWGSLKernelNode<Parameters>(graph, {
            id: `${roundId}-select${dispatch.idSuffix}`,
            operation: OPERATION,
            variant: 'select-apply',
            bindings: [
              {name: 'offsets', view: dispatch.weights.offsets, type: 'u32', access: 'read'},
              {name: 'neighbors', view: dispatch.weights.neighbors, type: 'u32', access: 'read'},
              {name: 'parameters', view: parameters, type: 'u32', access: 'read'},
              {name: 'colors', view: colors, type: 'atomic<u32>', access: 'read_write'},
              {name: 'status', view: state.status, type: 'atomic<u32>', access: 'read_write'},
              {name: 'colorCount', view: colorCount, type: 'atomic<u32>', access: 'read_write'},
              ...(degrees
                ? [{name: 'degrees', view: degrees, type: 'u32', access: 'read'} as const]
                : [])
            ],
            invocationCount: dispatch.rowCount,
            declarations: `${priorityWGSL}${dispatch.constantsWGSL ? `\n${dispatch.constantsWGSL}` : ''}`,
            body: getWeightsRowBodyWGSL(
              id,
              dispatch,
              getRowOffset => `if (atomicLoad(&colors[colorsOffset + index]) != UNCOLORED) {
    return;
  }
  let begin = ${getRowOffset('index')};
  let end = ${getRowOffset('index', 1)};
  let seed = parameters[parametersOffset];
  let rowDegree = ${degreeFirst ? 'end - begin' : '0u'};
  // One neighbor pass finds both a blocking (uncolored, higher-priority) neighbor and the used
  // colors of the first 32-color window.
  var used = 0u;
  var blocked = false;
  for (var slot = begin; slot < end; slot++) {
    let other = neighbors[neighborsOffset + slot];
    if (other == index) {
      continue;
    }
    let color = atomicLoad(&colors[colorsOffset + other]);
    if (color == UNCOLORED) {
      let otherDegree = ${otherDegreeWGSL};
      if (outranks(other, otherDegree, index, rowDegree, seed)) {
        blocked = true;
        break;
      }
    } else if (color < 32u) {
      used = used | (1u << color);
    }
  }
  if (blocked) {
    atomicStore(&status[statusOffset], 1u);
    return;
  }
  var chosen = UNCOLORED;
  if (used != 0xffffffffu) {
    chosen = firstTrailingBit(~used);
  } else {
    // Rare: 32 or more colors used around this row; scan the following windows.
    var base = 32u;
    for (var window = 1u; window <= (end - begin) / 32u; window++) {
      var windowUsed = 0u;
      for (var slot = begin; slot < end; slot++) {
        let other = neighbors[neighborsOffset + slot];
        let color = atomicLoad(&colors[colorsOffset + other]);
        if (other != index && color != UNCOLORED && color >= base && color < base + 32u) {
          windowUsed = windowUsed | (1u << (color - base));
        }
      }
      if (windowUsed != 0xffffffffu) {
        chosen = base + firstTrailingBit(~windowUsed);
        break;
      }
      base += 32u;
    }
  }
  if (chosen != UNCOLORED) {
    atomicStore(&colors[colorsOffset + index], chosen);
    atomicMax(&colorCount[colorCountOffset], chosen + 1u);
  }`
            ),
            condition: gate.condition,
            extraResources: gate.extraResources
          });
        }),
        createRasterIterationGateNode<Parameters>(graph, {
          id: `${roundId}-gate`,
          operation: OPERATION,
          state,
          maximumIterations: maximumIterations
        })
      );
    }
    if (output.status?.converged || output.status?.iterationCount) {
      nodes.push(
        createRasterIterationFinalizeNode<Parameters>(graph, {
          id: `${id}-status`,
          operation: OPERATION,
          state,
          converged: output.status?.converged,
          iterationCount: output.status?.iterationCount
        })
      );
    }
    if (output.conflictCount) {
      nodes.push(
        createFillNode<Parameters>(graph, {
          id: `${id}-conflicts-clear`,
          operation: OPERATION,
          view: output.conflictCount,
          type: 'u32',
          value: '0u',
          componentCount: 1
        }),
        ...dispatches.map(dispatch =>
          createWGSLKernelNode<Parameters>(graph, {
            id: `${id}-conflicts${dispatch.idSuffix}`,
            operation: OPERATION,
            variant: 'conflicts',
            bindings: [
              {name: 'offsets', view: dispatch.weights.offsets, type: 'u32', access: 'read'},
              {name: 'neighbors', view: dispatch.weights.neighbors, type: 'u32', access: 'read'},
              {name: 'colors', view: colors, type: 'u32', access: 'read'},
              {
                name: 'conflictCount',
                view: output.conflictCount!,
                type: 'atomic<u32>',
                access: 'read_write'
              }
            ],
            invocationCount: dispatch.rowCount,
            ...(dispatch.constantsWGSL ? {declarations: dispatch.constantsWGSL} : {}),
            body: getWeightsRowBodyWGSL(
              id,
              dispatch,
              getRowOffset => `let color = colors[colorsOffset + index];
  var conflicts = 0u;
  if (color != ${GPU_MAP_COLORING_UNCOLORED}u) {
    for (var slot = ${getRowOffset('index')}; slot < ${getRowOffset('index', 1)}; slot++) {
      let other = neighbors[neighborsOffset + slot];
      if (other > index && colors[colorsOffset + other] == color) {
        conflicts++;
      }
    }
  }
  if (conflicts > 0u) {
    atomicAdd(&conflictCount[conflictCountOffset], conflicts);
  }`
            )
          })
        )
      );
    }
    nodes.push(...this.getIncompleteWeightsNodes(graph));
    return nodes;
  }

  /**
   * Suppresses the coloring when the adjacency may be incomplete (decision LR-D4): a truncated
   * neighbor list can let neighbors share a color while `conflictCount`, which checks only the
   * stored pairs, reports none. When any `status.overflow` or `status.candidateOverflow` of the
   * weights (whole or per chunk) is nonzero, every row is written
   * {@link GPU_MAP_COLORING_UNCOLORED}, `colorCount` and `conflictCount` are 0 and `converged`
   * is 0. The normal writers restore the outputs on the next complete frame.
   */
  private getIncompleteWeightsNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): GPUCommandNode<Parameters>[] {
    const {id, props} = this;
    const {output} = props;
    const losses = getGPUSpatialWeightsLossViews(props.weights);
    if (losses.length === 0) {
      return [];
    }
    validateGraphChunkBindingRanges(
      graph,
      id,
      Object.fromEntries(losses.map((view, index) => [`weights loss ${index}`, view]))
    );
    const scalars: (readonly [string, GraphDataView<'uint32'>])[] = [];
    for (const [name, view] of [
      ['colorCount', output.colorCount],
      ['conflictCount', output.conflictCount],
      ['converged', output.status?.converged]
    ] as const) {
      if (view) {
        scalars.push([name, view]);
      }
    }
    return losses.flatMap((loss, lossIndex) => [
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-incomplete-${lossIndex}`,
        operation: OPERATION,
        variant: 'incomplete-input',
        bindings: [
          {name: 'loss', view: loss, type: 'u32', access: 'read'},
          {name: 'colors', view: output.colors, type: 'u32', access: 'read_write'}
        ],
        invocationCount: output.colors.length,
        body: `if (loss[lossOffset] != 0u) {
    colors[colorsOffset + index] = ${GPU_MAP_COLORING_UNCOLORED}u;
  }`
      }),
      // Scalar outputs may share a buffer: their ordinary writers also run separately.
      ...scalars.map(([name, view]) =>
        createWGSLKernelNode<Parameters>(graph, {
          id: `${id}-incomplete-${lossIndex}-${name}`,
          operation: OPERATION,
          variant: `incomplete-input-${name}`,
          bindings: [
            {name: 'loss', view: loss, type: 'u32', access: 'read'},
            {name, view, type: 'u32', access: 'read_write'}
          ],
          invocationCount: 1,
          body: `if (loss[lossOffset] != 0u) { ${name}[${name}Offset] = 0u; }`
        })
      )
    ]);
  }
}

/** Returns every caller-owned output view of a map-coloring contributor. */
function getOutputs(output: GPUMapColoringOutput): (GraphDataView | undefined)[] {
  return [
    output.colors,
    output.colorCount,
    output.conflictCount,
    output.status?.converged,
    output.status?.iterationCount
  ];
}
