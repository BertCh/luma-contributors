// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GET_NAN_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import type {VertexFormat} from '@luma.gl/core';
import {
  registerRecipeContributor,
  isRecipeDeclaration,
  scheduleRecipeStage
} from './prepared-recipe';
import {getCoreDefaultBuffer} from '../../analysis-core/contracts/network-topology';
import {
  createTransientView,
  GPUReduction,
  GPUScan,
  type GPUCommandGraph,
  type GPUCommandNode,
  type GPUCommandNodeProducer,
  GraphDataView,
  GraphVectorView
} from '@luma.gl/graph/gpu-core';
import {
  createWGSLKernelNode,
  type WGSLKernelBinding,
  type WGSLKernelProps
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  captureGraphCommandNodes,
  getGraphViewChunks,
  isGraphVectorView,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateSinglePackedView,
  validateRequirement,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import type {GPUCellAggregationFamily, GPUCellTable} from '../cell-aggregation/index';
import {GPUCellTopology, getCellTopologyStride} from '../cell-topology/index';
import type {GPURecipeStatusPort} from '../../analysis-core/contracts/index';
import {getGPUSpatialWeightsCapacityPlan} from '../spatial-weights/spatial-weights';
import type {GPUSpatialWeights, GPUSpatialWeightsOutput} from '../spatial-weights/index';

const RECIPE_GEOMETRY_FIELDS = [
  'kind',
  'positions',
  'lineOffsets',
  'featureOffsets',
  'polygonOffsets',
  'ringOffsets'
] as const;
type RecipeGeometryFields = {kind: string; positions: unknown} & Partial<
  Record<(typeof RECIPE_GEOMETRY_FIELDS)[number], unknown>
>;
type RecipeGeometrySnapshot<Geometry> = Geometry extends RecipeGeometryFields
  ? {
      readonly [Field in keyof Geometry as Field extends (typeof RECIPE_GEOMETRY_FIELDS)[number]
        ? Field
        : never]: Geometry[Field];
    }
  : never;

/** Capture row-based recipe geometry without evaluating unused caller identifiers. @internal */
export function snapshotRecipeGeometryRows<Geometry extends RecipeGeometryFields>(
  geometry: Geometry
): RecipeGeometrySnapshot<Geometry>;
export function snapshotRecipeGeometryRows(geometry: RecipeGeometryFields) {
  return captureConstructionFields(geometry, RECIPE_GEOMETRY_FIELDS);
}

/** Packed reducer keys with join destinations preserving the ordinary point chunk layout. @internal */
export function createRecipeRowAssignments<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  positions: GraphDataView<'float32x2'> | GraphVectorView<'float32x2'>,
  featureCount?: number
): {values: GraphDataView<'uint32'>; output: GraphDataView<'uint32'> | GraphVectorView<'uint32'>} {
  const length = featureCount ?? positions.length;
  const values = getOrCreateView(graph, id, 'uint32', length);
  if (featureCount !== undefined || !isGraphVectorView(positions)) return {values, output: values};
  let rowOffset = 0;
  const data = getGraphViewChunks(positions).map(chunk => {
    const view = new GraphDataView(values.buffer, {
      format: 'uint32',
      length: chunk.length,
      byteOffset: values.byteOffset + rowOffset * 4,
      byteStride: 4,
      rowByteLength: 4
    });
    rowOffset += chunk.length;
    return view;
  });
  return {
    values,
    output: new GraphVectorView({
      id,
      name: id,
      format: 'uint32',
      length,
      valueLength: length,
      stride: 1,
      byteStride: 4,
      rowByteLength: 4,
      data
    })
  };
}

/** Destination names, including inherited and nonenumerable ports. @internal */
export function getRecipeDestinationKeys(...selections: (object | undefined)[]): string[] {
  const names = new Set<string>();
  for (const selection of selections) {
    for (
      let descriptor = selection;
      descriptor && descriptor !== Object.prototype;
      descriptor = Object.getPrototypeOf(descriptor)
    ) {
      // Stop at Object.prototype from the selection's realm. A caller-created null-prototype
      // map still contributes its own ports, as do custom prototypes above this intrinsic.
      const prototypeConstructor = Object.getOwnPropertyDescriptor(
        descriptor,
        'constructor'
      )?.value;
      if (
        Object.getPrototypeOf(descriptor) === null &&
        typeof prototypeConstructor === 'function' &&
        Function.prototype.toString.call(prototypeConstructor) ===
          Function.prototype.toString.call(Object) &&
        prototypeConstructor.prototype === descriptor
      )
        break;
      for (const name of Object.getOwnPropertyNames(descriptor))
        if (name !== 'constructor') names.add(name);
    }
  }
  return [...names];
}

/**
 * The only caller-ownership override categories accepted by recipes.
 *
 * `inputs` reuses a caller-owned value produced before the recipe, `output` publishes terminal
 * values, and `scratch` exposes storage that only connects recipe stages. Algorithm parameters
 * remain ordinary recipe properties because they are not ownership overrides.
 */
export type GPURecipeOverrides<
  Inputs extends object = Record<never, never>,
  Outputs extends object = Record<never, never>,
  Scratch extends object = Record<never, never>
> = {
  inputs?: Inputs;
  /** Caller-owned terminal destinations. Omitted leaves use graph-owned transient storage. */
  output?: Outputs;
  scratch?: Scratch;
};

/**
 * Capture consumed destination paths without evaluating unrelated caller metadata.
 * Graph views retain their identity and tuples are copied before allocating recipe storage.
 * @internal
 */
export function resolveRecipeDestinations<Outputs extends object>(
  id: string,
  props: {output?: Outputs}
): Outputs | undefined {
  // Published CJS and ESM views have different constructors. Inspect their own data fields
  // without evaluating a destination map's unrelated accessors during discrimination.
  const isResource = (value: object): boolean => {
    const field = (name: string): unknown => Object.getOwnPropertyDescriptor(value, name)?.value;
    return (
      value instanceof GraphDataView ||
      (typeof field('format') === 'string' &&
        typeof field('length') === 'number' &&
        ((typeof field('buffer') === 'object' &&
          field('buffer') !== null &&
          typeof field('byteOffset') === 'number' &&
          typeof field('byteStride') === 'number' &&
          typeof field('rowByteLength') === 'number') ||
          (Array.isArray(field('data')) && Array.isArray(field('chunks')))))
    );
  };
  const capture = (value: unknown): unknown => {
    if (Array.isArray(value)) return Array.from(value, capture);
    if (value === null || typeof value !== 'object' || isResource(value)) return value;

    const source = value as Record<string, unknown>;
    const captured = new Map<string, unknown>();
    const read = (key: string): unknown => {
      if (!captured.has(key)) captured.set(key, capture(source[key]));
      return captured.get(key);
    };
    // Read only paths consumed by the declaration, including inherited ports and get-only
    // proxies whose unrelated metadata getters may not be safe to evaluate.
    return new Proxy(
      {},
      {
        get: (_target, key) => (typeof key === 'string' ? read(key) : undefined),
        has: (_target, key) => typeof key === 'string' && read(key) !== undefined,
        ownKeys: () => Object.keys(source),
        getOwnPropertyDescriptor: (_target, key) =>
          Object.prototype.hasOwnProperty.call(source, key)
            ? {configurable: true, enumerable: true}
            : undefined,
        set: () => false
      }
    );
  };
  return capture(props.output) as Outputs | undefined;
}

/** Fields every recipe result carries. */
export type GPURecipeResult<
  Outputs extends Record<string, unknown> = Record<string, unknown>,
  Intermediates extends Record<string, unknown> = Record<string, unknown>
> = {
  /** Contributors the recipe added to the graph, in declaration (execution) order. */
  contributors: readonly GPUCommandNodeProducer<never>[];
  /** Stable named terminal outputs. */
  outputs: Outputs;
  /** Useful named ports between stages; graph-owned views are not readback-capable. */
  intermediates: Intermediates;
  /** GPU-resident completeness and convergence views, grouped by the responsible stage. */
  status: GPURecipeStatusPort;
};

/**
 * Collects contributors and schedules them in chain order. The deferred mode constructs and
 * expands every stage before `addDeferredStages` schedules the recipe's command nodes.
 * @internal
 */
export class RecipeBuilder<Parameters> {
  readonly contributors: GPUCommandNodeProducer<Parameters>[] = [];
  /** Names of the glue stages added with {@link RecipeBuilder.addGlue}, in declaration order. */
  readonly glueStages: {stage: string; nodes: readonly GPUCommandNode<Parameters>[]}[] = [];

  constructor(
    readonly graph: GPUCommandGraph<Parameters>,
    /** Hold stages until `addDeferredStages`, so every constructor can validate first. */
    private readonly deferGraphAddition = isRecipeDeclaration(graph)
  ) {}

  /** Records and returns `contributor`; schedules it now unless graph addition is deferred. */
  add<Contributor extends GPUCommandNodeProducer<Parameters>>(
    contributor: Contributor
  ): Contributor {
    registerRecipeContributor(this.graph, contributor);
    if (isRecipeDeclaration(this.graph))
      scheduleRecipeStage(this.graph, () => this.graph.add(contributor));
    else if (!this.deferGraphAddition) this.graph.add(contributor);
    this.contributors.push(contributor);
    return contributor;
  }

  /**
   * Adds raw glue nodes (adapter kernels that are not a contributor) under a stage name. The
   * nodes join the graph in call order (on flush in deferred mode), and appear in {@link RecipeBuilder.contributors} as
   * one producer, so a recipe result lists every stage it added, and in
   * {@link RecipeBuilder.glueStages} under `stage`.
   */
  addGlue(
    stage: string,
    nodes: GPUCommandNode<Parameters> | readonly GPUCommandNode<Parameters>[]
  ): void {
    const stageNodes = 'type' in nodes ? [nodes] : nodes;
    if (isRecipeDeclaration(this.graph))
      scheduleRecipeStage(this.graph, () => this.graph.add(stageNodes));
    else if (!this.deferGraphAddition) this.graph.add(stageNodes);
    this.glueStages.push({stage, nodes: stageNodes});
    this.contributors.push({getCommandNodes: () => stageNodes});
  }

  /** Records a published addToGraph stage or raw adapter as one ordered contributor. */
  addAdapter(addNodes: (graph: GPUCommandGraph<Parameters>) => void): void {
    this.add({getCommandNodes: graph => captureGraphCommandNodes(graph, () => addNodes(graph))});
  }

  /** Expands all deferred stages before scheduling any, preserving declaration order. */
  addDeferredStages(): void {
    // The enclosing recipe owns the ordered ledger, including interleaved raw stages.
    if (isRecipeDeclaration(this.graph)) return;
    validateRequirement(
      'RecipeBuilder',
      this.deferGraphAddition,
      'deferred graph addition must be enabled'
    );
    const nodes = this.contributors.flatMap(contributor => [
      ...contributor.getCommandNodes(this.graph)
    ]);
    this.graph.add(nodes);
  }
}

/** One count produced by {@link addRecipeCountNodes}. @internal */
export type RecipeCount = {
  /** Name of the count; the per-row value is bound as `${name}Values` in the row body. */
  name: string;
  /** Caller-owned or graph-owned one-row uint32 view receiving the total. */
  output: GraphDataView<'uint32'>;
  /** WGSL `u32` expression for the row's contribution, evaluated once per invocation. */
  value: string;
};

/** Properties of {@link addRecipeCountNodes}. @internal */
export type RecipeCountNodesProps = {
  /** Stage name, also the node ID prefix. */
  id: string;
  /** Operation name reported in the workload estimate. */
  operation: string;
  /** Number of rows (cells, groups, samples) the counts cover; one invocation per row. */
  rowCount: number;
  bindings: readonly WGSLKernelBinding[];
  declarations?: string;
  /** WGSL statements that run before the counts' `value` expressions, for shared locals. */
  prelude?: string;
  counts: readonly RecipeCount[];
};

/** Validate scalar storage interpretation independently of the supplied view's format. */
function validateRecipeKernelBinding(id: string, binding: WGSLKernelBinding): void {
  switch (binding.type) {
    case 'f32':
      validateSinglePackedView(
        binding.view,
        ['float32', 'float32x2', 'float32x3', 'float32x4'],
        id
      );
      break;
    case 'u32':
    case 'atomic<u32>':
      validateSinglePackedView(binding.view, ['uint32', 'uint32x2', 'uint32x3', 'uint32x4'], id);
      break;
    case 'i32':
    case 'atomic<i32>':
      validateSinglePackedView(binding.view, ['sint32', 'sint32x2', 'sint32x3', 'sint32x4'], id);
      break;
  }
}

/**
 * Adds a row-parallel kernel that writes one uint32 contribution per row for each count, then a
 * published `GPUReduction` sum per count. Replaces a single invocation looping over every row.
 * Integer sums are exact, so the totals equal the serial loop's. The kernel may also write other
 * per-row outputs from `prelude`.
 * @internal
 */
export function addRecipeCountNodes<Parameters>(
  builder: RecipeBuilder<Parameters>,
  props: RecipeCountNodesProps
): void {
  const {graph} = builder;
  // Same boundary checks as the recipe kernels: graph-owned, packed, outputs disjoint from inputs.
  validateGraphViewsBelongToGraph(
    props.id,
    graph,
    props.bindings.map(binding => binding.view)
  );
  for (const binding of props.bindings) validateRecipeKernelBinding(props.id, binding);
  validateGraphOutputsDisjointFromInputs(
    props.id,
    props.bindings.filter(binding => binding.access !== 'read').map(binding => binding.view),
    props.bindings.filter(binding => binding.access === 'read').map(binding => binding.view)
  );
  const values = props.counts.map(count =>
    createTransientView(graph, `${props.id}-${count.name}-values`, 'uint32', props.rowCount)
  );
  builder.addGlue(props.id, [
    createWGSLKernelNode<Parameters>(graph, {
      id: props.id,
      operation: props.operation,
      variant: 'count-rows',
      bindings: [
        ...props.bindings,
        ...props.counts.map(
          (count, index) =>
            ({
              name: `${count.name}Values`,
              view: values[index],
              type: 'u32',
              access: 'read_write'
            }) as const
        )
      ],
      invocationCount: props.rowCount,
      declarations: props.declarations,
      body: `${props.prelude ?? ''}
${props.counts
  .map(count => `${count.name}Values[${count.name}ValuesOffset + index] = ${count.value};`)
  .join('\n')}`
    })
  ]);
  props.counts.forEach((count, index) => {
    builder.add(
      new GPUReduction({
        id: `${props.id}-${count.name}-sum`,
        input: values[index],
        output: count.output,
        operation: 'sum'
      })
    );
  });
}

/**
 * Returns `provided` when given, else a graph-owned transient view. Transient views carry data
 * between nodes but cannot be read back, so pass a caller-owned view for every result you need.
 * @internal
 */
export function getOrCreateView<Format extends VertexFormat, Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  format: Format,
  length: number,
  provided?: GraphDataView<Format>
): GraphDataView<Format> {
  return provided ?? createTransientView(graph, id, format, length);
}

/** Caller-provided parts of a recipe-allocated {@link GPUCellTable}. @internal */
export type ProvidedCellTable = Omit<Partial<GPUCellTable>, 'status'> & {
  status?: Partial<GPUCellTable['status']>;
};

/** Caller-provided parts of a recipe-allocated {@link GPUSpatialWeightsOutput}. @internal */
export type ProvidedSpatialWeightsOutput = Partial<GPUSpatialWeights> & {
  status?: Partial<GPUSpatialWeightsOutput['status']>;
};

/**
 * Creates a {@link GPUSpatialWeightsOutput} with `rowCount + 1` offsets, the slot capacity of
 * `getGPUSpatialWeightsCapacityPlan({rowCount, capacity})` (the same plan the caller's grow loop
 * reads back with the published `requiredCount`), an `overflow` flag and a `requiredCount`
 * scalar. Each view is `provided` when given, else graph-owned.
 * @internal
 */
export function createTransientSpatialWeights<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  rowCount: number,
  capacity: number,
  provided?: ProvidedSpatialWeightsOutput
): GPUSpatialWeightsOutput {
  const slots = getGPUSpatialWeightsCapacityPlan({rowCount, capacity}).capacity;
  return {
    offsets: getOrCreateView(graph, `${id}-offsets`, 'uint32', rowCount + 1, provided?.offsets),
    neighbors: getOrCreateView(graph, `${id}-neighbors`, 'uint32', slots, provided?.neighbors),
    weights: getOrCreateView(graph, `${id}-weights`, 'float32', slots, provided?.weights),
    ...(provided?.distances ? {distances: provided.distances} : {}),
    status: {
      ...(provided?.status?.count ? {count: provided.status.count} : {}),
      overflow: getOrCreateView(graph, `${id}-overflow`, 'uint32', 1, provided?.status?.overflow),
      requiredCount: getOrCreateView(
        graph,
        `${id}-required-count`,
        'uint32',
        1,
        provided?.status?.requiredCount
      ),
      ...(provided?.status?.candidateOverflow
        ? {candidateOverflow: provided.status.candidateOverflow}
        : {})
    }
  };
}

/**
 * Adds one node writing `offsets[i] = i` for `i` in `[0, count]` and returns the `count + 1`
 * view: the feature or polygon offsets of a layout with one part per row. With `builder`, the node
 * is registered as a named glue stage of the recipe.
 * @internal
 */
export function createIdentityOffsetsNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  count: number,
  builder?: RecipeBuilder<Parameters>
): GraphDataView<'uint32'> {
  const offsets = createTransientView(graph, `${id}-offsets`, 'uint32', count + 1);
  const node = createWGSLKernelNode<Parameters>(graph, {
    id: `${id}-offsets`,
    operation: 'GPURecipeIdentityOffsets',
    bindings: [{name: 'offsets', view: offsets, type: 'u32', access: 'read_write'}],
    invocationCount: count + 1,
    body: 'offsets[offsetsOffset + index] = index;'
  });
  if (builder) builder.addGlue(`${id}-identity-offsets`, node);
  else graph.add(node);
  return offsets;
}

/**
 * Adapter: turns a cell table into the per-row analysis columns the statistics read.
 *
 * `values[i]` is `sumValues[i]` when the table has it, else the row count as f32. `mask[i]` is 1
 * for occupied rows and 0 for the empty tail of the capacity-bounded table. An optional
 * status.sumOverflow suppresses occupied sum values with NaN, retaining the occupancy mask.
 * @internal
 */
export function addCellTableColumnsNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  table: Pick<GPUCellTable, 'counts' | 'sumValues'> & {
    status?: Pick<GPUCellTable['status'], 'sumOverflow'>;
  },
  output: {values: GraphDataView<'float32'>; mask: GraphDataView<'uint32'>}
): void {
  const rows = table.counts.length;
  const sumOverflow = table.sumValues ? table.status?.sumOverflow : undefined;
  graph.add(
    createWGSLKernelNode<Parameters>(graph, {
      id: `${id}-cell-table-columns`,
      operation: 'GPURecipeCellTableColumns',
      bindings: [
        {name: 'counts', view: table.counts, type: 'u32', access: 'read'},
        ...(table.sumValues
          ? [{name: 'sumValues', view: table.sumValues, type: 'f32', access: 'read'} as const]
          : []),
        ...(sumOverflow
          ? [{name: 'sumOverflow', view: sumOverflow, type: 'u32', access: 'read'} as const]
          : []),
        {name: 'columnValues', view: output.values, type: 'f32', access: 'read_write'},
        {name: 'columnMask', view: output.mask, type: 'u32', access: 'read_write'}
      ],
      invocationCount: rows,
      declarations: sumOverflow ? GET_NAN_WGSL : undefined,
      body: `let rowCount = counts[countsOffset + index];
  columnValues[columnValuesOffset + index] = ${
    table.sumValues
      ? sumOverflow
        ? 'select(sumValues[sumValuesOffset + index], getNaN(), rowCount > 0u && sumOverflow[sumOverflowOffset] != 0u)'
        : 'sumValues[sumValuesOffset + index]'
      : 'f32(rowCount)'
  };
  columnMask[columnMaskOffset + index] = select(0u, 1u, rowCount > 0u);`
    })
  );
}

/** Throws a recipe-prefixed error when `condition` is false. @internal */
export function assertRecipe(id: string, condition: unknown, message: string): asserts condition {
  if (!condition) {
    throw new Error(`${id} ${message}`);
  }
}

/**
 * WGSL for a binary search of a 64-bit cell key in a sorted table of little-endian `(low, high)`
 * `uint32x2` rows, as written by `GPUCellAggregation`. Defines `${functionName}(key: vec2u) -> u32`
 * with `key = vec2u(high, low)`, returning the row or `0xffffffffu` when the key is absent.
 * `tableName` must be a bound `u32` array (with its generated `${tableName}Offset` constant) and
 * `countExpression` a WGSL `u32` expression for the number of occupied leading rows.
 * @internal
 */
export function getCellKeySearchWGSL(
  functionName: string,
  tableName: string,
  countExpression: string
): string {
  return `fn ${functionName}(key: vec2u) -> u32 {
  let rowCount = ${countExpression};
  var low = 0u;
  var high = rowCount;
  loop {
    if (low >= high) {
      break;
    }
    let middle = low + (high - low) / 2u;
    let middleLow = ${tableName}[${tableName}Offset + 2u * middle];
    let middleHigh = ${tableName}[${tableName}Offset + 2u * middle + 1u];
    if (middleHigh < key.x || (middleHigh == key.x && middleLow < key.y)) {
      low = middle + 1u;
    } else {
      high = middle;
    }
  }
  if (low < rowCount && ${tableName}[${tableName}Offset + 2u * low] == key.y && ${tableName}[${tableName}Offset + 2u * low + 1u] == key.x) {
    return low;
  }
  return 0xffffffffu;
}`;
}

/** Properties of {@link addCellDiskWeightsNodes}. @internal */
export type CellDiskWeightsProps = {
  family: GPUCellAggregationFamily;
  /** Sorted, unique study cell keys (`uint32x2` little-endian rows); occupied rows lead. */
  cells: GraphDataView<'uint32x2'>;
  /** One-row scalar with the number of occupied leading rows of `cells`. */
  count: GraphDataView<'uint32'>;
  /** Per-row mask for the topology: nonzero rows get a neighborhood. */
  mask: GraphDataView<'uint32'>;
  /** Grid distance of the disk, `k >= 1`. */
  rings: number;
  /** Output CSR (`rows + 1` offsets, `neighborCapacity` slots). */
  weights: GPUSpatialWeights;
  /** One-row scalar receiving 1 when `neighborCapacity` truncated the CSR. */
  overflow: GraphDataView<'uint32'>;
  /** Optional one-row scalar receiving the unclamped slot total, for the capacity grow loop. */
  requiredCount?: GraphDataView<'uint32'>;
};

/**
 * Builds a binary topological CSR over a sorted cell table: `GPUCellTopology` disk of radius
 * `rings`, a binary search of every disk key in the table, a count pass, an inclusive scan, and a
 * write pass that stores each row's neighbor indices (self excluded, ascending) with weight 1.
 * Neighbors absent from the table are dropped. When the total exceeds the slot capacity the
 * offsets are clamped to it and `overflow` is set. Returns the topology stride.
 * @internal
 */
export function addCellDiskWeightsNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  builder: RecipeBuilder<Parameters>,
  id: string,
  props: CellDiskWeightsProps
): number {
  const {cells, weights} = props;
  const rows = cells.length;
  const capacity = weights.neighbors.length;
  const diskCells = createTransientView(
    graph,
    `${id}-disk-cells`,
    'uint32x2',
    rows * getCellTopologyStride(props.family, {type: 'disk', k: props.rings})
  );
  const topology = builder.add(
    new GPUCellTopology({
      id: `${id}-disk`,
      family: props.family,
      operation: {type: 'disk', k: props.rings},
      cells,
      mask: props.mask,
      output: {
        cells: diskCells
      }
    })
  );
  const stride = topology.stride;
  const counts = createTransientView(graph, `${id}-slot-counts`, 'uint32', rows);
  const inclusive = createTransientView(graph, `${id}-slot-ends`, 'uint32', rows);
  const declarations = `const STRIDE: u32 = ${stride}u;
const ROWS: u32 = ${rows}u;
const CAPACITY: u32 = ${capacity}u;
const NOT_FOUND: u32 = 0xffffffffu;`;
  const searchDeclarations = `${declarations}
${getCellKeySearchWGSL('findStudyCell', 'cells', 'countScalar[countScalarOffset]')}`;
  // Reads disk entry `entry` of this row as vec2u(high, low); zero entries are padding.
  const readEntry = `let entryLow = disk[diskOffset + 2u * (index * STRIDE + entry)];
    let entryHigh = disk[diskOffset + 2u * (index * STRIDE + entry) + 1u];
    if (entryLow == 0u && entryHigh == 0u) {
      continue;
    }
    let found = findStudyCell(vec2u(entryHigh, entryLow));
    if (found == NOT_FOUND || found == index) {
      continue;
    }`;
  builder.addGlue(
    'slot-counts',
    createWGSLKernelNode<Parameters>(graph, {
      id: `${id}-slot-counts`,
      operation: 'GPUCellDiskWeights',
      variant: 'count',
      bindings: [
        {name: 'disk', view: diskCells, type: 'u32', access: 'read'},
        {name: 'cells', view: cells, type: 'u32', access: 'read'},
        {name: 'countScalar', view: props.count, type: 'u32', access: 'read'},
        {name: 'slotCounts', view: counts, type: 'u32', access: 'read_write'}
      ],
      invocationCount: rows,
      declarations: searchDeclarations,
      body: `var count = 0u;
  for (var entry = 0u; entry < STRIDE; entry++) {
    ${readEntry}
    count++;
  }
  slotCounts[slotCountsOffset + index] = count;`
    })
  );
  builder.add(
    new GPUScan({id: `${id}-slot-scan`, input: counts, output: inclusive, mode: 'inclusive'})
  );
  builder.addGlue(
    'offsets',
    createWGSLKernelNode<Parameters>(graph, {
      id: `${id}-offsets`,
      operation: 'GPUCellDiskWeights',
      variant: 'offsets',
      bindings: [
        {name: 'slotEnds', view: inclusive, type: 'u32', access: 'read'},
        {name: 'rowOffsets', view: weights.offsets, type: 'u32', access: 'read_write'},
        {name: 'overflow', view: props.overflow, type: 'u32', access: 'read_write'},
        ...(props.requiredCount
          ? [
              {
                name: 'requiredCount',
                view: props.requiredCount,
                type: 'u32' as const,
                access: 'read_write' as const
              }
            ]
          : [])
      ],
      invocationCount: rows + 1,
      declarations,
      body: `var rowOffset = 0u;
  if (index > 0u) {
    rowOffset = min(slotEnds[slotEndsOffset + index - 1u], CAPACITY);
  }
  rowOffsets[rowOffsetsOffset + index] = rowOffset;
  if (index == ROWS) {
    overflow[overflowOffset] = select(0u, 1u, slotEnds[slotEndsOffset + ROWS - 1u] > CAPACITY);
    ${props.requiredCount ? 'requiredCount[requiredCountOffset] = slotEnds[slotEndsOffset + ROWS - 1u];' : ''}
  }`
    })
  );
  builder.addGlue(
    'write',
    createWGSLKernelNode<Parameters>(graph, {
      id: `${id}-write`,
      operation: 'GPUCellDiskWeights',
      variant: 'write',
      bindings: [
        {name: 'disk', view: diskCells, type: 'u32', access: 'read'},
        {name: 'cells', view: cells, type: 'u32', access: 'read'},
        {name: 'countScalar', view: props.count, type: 'u32', access: 'read'},
        {name: 'slotEnds', view: inclusive, type: 'u32', access: 'read'},
        {name: 'neighbors', view: weights.neighbors, type: 'u32', access: 'read_write'},
        {name: 'weightValues', view: weights.weights, type: 'f32', access: 'read_write'}
      ],
      invocationCount: rows,
      declarations: searchDeclarations,
      body: `var start = 0u;
  if (index > 0u) {
    start = slotEnds[slotEndsOffset + index - 1u];
  }
  var written = 0u;
  for (var entry = 0u; entry < STRIDE; entry++) {
    ${readEntry}
    let slot = start + written;
    if (slot < CAPACITY) {
      neighbors[neighborsOffset + slot] = found;
      weightValues[weightValuesOffset + slot] = 1.0;
    }
    written++;
  }
  // Ascending neighbor index within the row (insertion sort of the slots that fit).
  let stored = select(0u, min(written, CAPACITY - start), start < CAPACITY);
  for (var i = 1u; i < stored; i++) {
    let value = neighbors[neighborsOffset + start + i];
    var j = i;
    loop {
      if (j == 0u || neighbors[neighborsOffset + start + j - 1u] <= value) {
        break;
      }
      neighbors[neighborsOffset + start + j] = neighbors[neighborsOffset + start + j - 1u];
      j--;
    }
    neighbors[neighborsOffset + start + j] = value;
  }`
    })
  );
  return stride;
}

/** Exact output sizes keep recipe indexing independent of caller buffer capacity. @internal */
export function getRecipeView<Format extends VertexFormat, Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  format: Format,
  length: number,
  provided?: GraphDataView<Format>
): GraphDataView<Format> {
  if (provided) {
    validateSinglePackedView(provided, [format], id);
    // The provided view must have the exact row count promised by the recipe output.
    validateViewLength(id, 'provided output', provided, length);
    validateGraphViewsBelongToGraph(id, graph, [provided]);
  }
  return getOrCreateView(graph, id, format, length, provided);
}
/** Recipe arithmetic follows the same ownership and packed-layout contract as contributors. @internal */
export function createRecipeKernelNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: WGSLKernelProps<Parameters>
) {
  validateGraphViewsBelongToGraph(
    props.id,
    graph,
    props.bindings.map(binding => binding.view)
  );
  for (const binding of props.bindings) validateRecipeKernelBinding(props.id, binding);
  validateGraphOutputsDisjointFromInputs(
    props.id,
    props.bindings.filter(binding => binding.access !== 'read').map(binding => binding.view),
    props.bindings.filter(binding => binding.access === 'read').map(binding => binding.view)
  );
  return createWGSLKernelNode(graph, props);
}

/** Validate the whole recipe boundary, including buffers used by nonadjacent stages. @internal */
export function validateRecipeBoundary<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  inputs: readonly (GraphDataView | undefined)[],
  outputs: readonly (GraphDataView | undefined)[]
): void {
  validateGraphViewsBelongToGraph(id, graph, [...inputs, ...outputs]);
  validateGraphOutputsDisjointFromInputs(id, outputs, inputs);
  const buffers = outputs
    .filter(view => view !== undefined)
    .map(view =>
      view.buffer.defaultBuffer ? getCoreDefaultBuffer(view.buffer.defaultBuffer) : view.buffer
    );
  // Independent named outputs must not share a buffer, even through disjoint views.
  validateRequirement(
    id,
    new Set(buffers).size === buffers.length,
    'outputs must not share a buffer'
  );
}
