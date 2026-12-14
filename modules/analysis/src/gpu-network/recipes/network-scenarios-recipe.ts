// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {addPreparedRecipe} from '../../gpu-spatial-analysis/recipes/prepared-recipe';

import {GPUReduction} from '@luma.gl/graph/gpu-primitives';
import {type GPUCommandGraph, type GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {
  GPUNetworkCostMatrix,
  type GPUNetworkCostMatrixProps
} from '../network-accessibility/gpu-network-cost-matrix';
import {GPUNetworkAccessibility} from '../network-accessibility/gpu-network-accessibility';
import {
  createRecipeKernelNode as createWGSLKernelNode,
  getRecipeView as getOrCreateView,
  validateRecipeBoundary
} from '../../gpu-spatial-analysis/recipes/recipe-utils';
import {
  validateCapacity,
  validateGraphOutputsDisjointFromInputs,
  validateRequirement,
  validateSinglePackedView
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {getGPUNetworkTopologyViews} from '../../analysis-core/contracts/network-topology';
import type {GPUNetworkCostMatrixResult} from '../../analysis-core/contracts/network-cost-matrix-result';
import {IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  addRecipeCountNodes,
  RecipeBuilder,
  type GPURecipeResult
} from '../../gpu-spatial-analysis/recipes/recipe-utils';

export type GPUNetworkDisruptionOutput = {
  baselineCosts: GraphDataView<'float32'>;
  scenarioCosts: GraphDataView<'float32'>;
  costDifferences: GraphDataView<'float32'>;
  /** Per pair: 1 when complete source/search evidence shows a reached trip became unreachable within the common (smaller) horizon. */
  newlyUnreachable: GraphDataView<'uint32'>;
  baselineAccessibility: GraphDataView<'float32'>;
  scenarioAccessibility: GraphDataView<'float32'>;
  accessibilityDifferences: GraphDataView<'float32'>;
};
type NetworkDisruptionSearch =
  | Omit<Extract<GPUNetworkCostMatrixProps, {topology: object}>, 'id' | 'output'>
  | Omit<Extract<GPUNetworkCostMatrixProps, {nodedTopology: object}>, 'id' | 'output'>;

export type GPUNetworkDisruptionRecipeProps = {
  id?: string;
  search: NetworkDisruptionSearch;
  rowCount: number;
  /** Zero closes a CSR edge slot. Original nodes, parallel edges and source slots remain stable. */
  edgeMask?: GraphDataView<'uint32'>;
  replacementCosts?: GraphDataView<'float32'>;
  opportunityWeights: GraphDataView<'float32'>;
  parameters: GraphDataView<'float32'>;
  /**
   * Reuse a retained baseline; caller owns invalidation. Supply its effective costLimit, or null
   * for an unbounded baseline. Omission explicitly binds reuse to search.costLimit and the same
   * search configuration, as in the original API.
   * A retained noded baseline must also retain status.sourceComplete; its source evidence cannot
   * be inferred from a current noding submission.
   */
  baseline?: {
    costs: GraphDataView<'float32'>;
    costLimit?: GraphDataView<'float32'> | null;
    status: {converged: GraphDataView<'uint32'>; sourceComplete?: GraphDataView<'uint32'>};
  };
  outputs?: Partial<GPUNetworkDisruptionOutput>;
};

/** Routing evidence and score certificates for a disruption comparison. */
export type GPUNetworkDisruptionRecipeResult = GPURecipeResult<GPUNetworkDisruptionOutput> & {
  status: GPURecipeResult<GPUNetworkDisruptionOutput>['status'] & {
    baselineRoutingComplete: GraphDataView<'uint32'>;
    scenarioRoutingComplete: GraphDataView<'uint32'>;
    baselineAccessibilityComplete: GraphDataView<'uint32'>;
    scenarioAccessibilityComplete: GraphDataView<'uint32'>;
    accessibilityComplete: GraphDataView<'uint32'>;
  };
};

/** Compare directed routing scenarios without compaction or Infinity - Infinity arithmetic. */
export function addNetworkDisruptionRecipe<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: GPUNetworkDisruptionRecipeProps
): GPUNetworkDisruptionRecipeResult {
  return addPreparedRecipe(graph, props, declareNetworkDisruptionRecipe);
}

function declareNetworkDisruptionRecipe<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: GPUNetworkDisruptionRecipeProps
): GPUNetworkDisruptionRecipeResult {
  const id = props.id ?? 'network-disruption-recipe';
  const builder = new RecipeBuilder(graph);
  const {topology: exactTopology, nodedTopology: noded, ...searchOptions} = props.search;
  validateRequirement(
    id,
    (exactTopology === undefined) !== (noded === undefined),
    'search.topology and search.nodedTopology require exactly one network input'
  );
  const topology = noded?.topology ?? exactTopology;
  validateRequirement(id, topology != null, 'search network must contain a topology');
  const columnCount = props.search.targetNodes?.length ?? topology.offsets.length - 1;
  const edgeCount = topology.weights.length;
  const pairCount = props.rowCount * columnCount;
  validateRequirement(
    id,
    !noded || !props.baseline || Boolean(props.baseline.status.sourceComplete),
    'baseline.status.sourceComplete is required when reusing a retained noded baseline; retain its source build certificate'
  );
  if (
    !Number.isSafeInteger(props.rowCount) ||
    props.rowCount < 1 ||
    props.opportunityWeights.length !== columnCount ||
    (props.edgeMask && props.edgeMask.length !== edgeCount) ||
    (props.replacementCosts && props.replacementCosts.length !== edgeCount)
  ) {
    throw new Error(`${id}: inconsistent scenario dimensions`);
  }
  const provided = props.outputs ?? {};
  if (props.baseline && provided.baselineCosts && props.baseline.costs !== provided.baselineCosts) {
    throw new Error(`${id}: retained baseline is the baseline output`);
  }
  const outputs: GPUNetworkDisruptionOutput = {
    baselineCosts: getOrCreateView(
      graph,
      `${id}-baseline-costs`,
      'float32',
      pairCount,
      props.baseline?.costs ?? provided.baselineCosts
    ),
    scenarioCosts: getOrCreateView(
      graph,
      `${id}-scenario-costs`,
      'float32',
      pairCount,
      provided.scenarioCosts
    ),
    costDifferences: getOrCreateView(
      graph,
      `${id}-cost-differences`,
      'float32',
      pairCount,
      provided.costDifferences
    ),
    newlyUnreachable: getOrCreateView(
      graph,
      `${id}-newly-unreachable`,
      'uint32',
      pairCount,
      provided.newlyUnreachable
    ),
    baselineAccessibility: getOrCreateView(
      graph,
      `${id}-baseline-accessibility`,
      'float32',
      props.rowCount,
      provided.baselineAccessibility
    ),
    scenarioAccessibility: getOrCreateView(
      graph,
      `${id}-scenario-accessibility`,
      'float32',
      props.rowCount,
      provided.scenarioAccessibility
    ),
    accessibilityDifferences: getOrCreateView(
      graph,
      `${id}-accessibility-differences`,
      'float32',
      props.rowCount,
      provided.accessibilityDifferences
    )
  };
  validateOutputOwnership(graph, id, Object.values(outputs), [
    ...getGPUNetworkTopologyViews(topology),
    props.search.startNodes,
    props.search.startRows,
    props.search.startCosts,
    props.search.targetNodes,
    props.search.costLimit,
    props.edgeMask,
    props.replacementCosts,
    props.opportunityWeights,
    props.parameters,
    props.baseline?.status?.converged,
    props.baseline?.status?.sourceComplete,
    noded?.nodes.status.count,
    noded?.pieces.status.overflow,
    noded?.pieces.status.candidateOverflow,
    noded?.status?.overflow,
    noded?.status?.uncertainCount,
    props.baseline?.costLimit ?? undefined
  ]);
  if (props.baseline)
    validateGraphOutputsDisjointFromInputs(
      id,
      Object.values(outputs).filter(view => view !== outputs.baselineCosts),
      [props.baseline.costs]
    );
  const baselineConverged = getOrCreateView(
    graph,
    `${id}-baseline-converged`,
    'uint32',
    1,
    props.baseline?.status?.converged
  );
  const scenarioConverged = getOrCreateView(graph, `${id}-scenario-converged`, 'uint32', 1);
  const baselineSourceComplete = props.baseline
    ? props.baseline.status.sourceComplete
    : noded
      ? getOrCreateView(graph, `${id}-baseline-source-complete`, 'uint32', 1)
      : undefined;
  const scenarioSourceComplete = noded
    ? getOrCreateView(graph, `${id}-scenario-source-complete`, 'uint32', 1)
    : undefined;
  if (!props.baseline)
    builder.add(
      new GPUNetworkCostMatrix({
        ...searchOptions,
        ...(noded ? {nodedTopology: noded} : {topology}),
        id: `${id}-baseline`,
        output: {
          costs: outputs.baselineCosts,
          status: {converged: baselineConverged, sourceComplete: baselineSourceComplete}
        }
      })
    );
  const weights = getOrCreateView(graph, `${id}-weights`, 'float32', edgeCount);
  builder.addGlue(
    'closures',
    createWGSLKernelNode(graph, {
      id: `${id}-closures`,
      operation: id,
      invocationCount: edgeCount,
      bindings: [
        {
          name: 'source',
          view: props.replacementCosts ?? topology.weights,
          type: 'f32',
          access: 'read'
        },
        {name: 'destination', view: weights, type: 'f32', access: 'read_write'},
        ...(props.edgeMask
          ? [{name: 'mask', view: props.edgeMask, type: 'u32' as const, access: 'read' as const}]
          : [])
      ],
      body: `destination[destinationOffset + index] = ${props.edgeMask ? 'select(-1.0, source[sourceOffset + index], mask[maskOffset + index] != 0u)' : 'source[sourceOffset + index]'};`
    })
  );
  const scenarioTopology = {...topology, weights};
  builder.add(
    new GPUNetworkCostMatrix({
      ...searchOptions,
      id: `${id}-scenario`,
      ...(noded
        ? {nodedTopology: {...noded, topology: scenarioTopology}}
        : {topology: scenarioTopology}),
      output: {
        costs: outputs.scenarioCosts,
        status: {converged: scenarioConverged, sourceComplete: scenarioSourceComplete}
      }
    })
  );
  const addRoutingComplete = (
    name: string,
    converged: GraphDataView<'uint32'>,
    sourceComplete: GraphDataView<'uint32'> | undefined
  ) => {
    if (!sourceComplete) return converged;
    const complete = getOrCreateView(graph, `${id}-${name}-routing-complete`, 'uint32', 1);
    builder.addGlue(
      `${name}-routing-complete`,
      createWGSLKernelNode(graph, {
        id: `${id}-${name}-routing-complete`,
        operation: id,
        invocationCount: 1,
        bindings: [
          {name: 'converged', view: converged, type: 'u32', access: 'read'},
          {name: 'sourceComplete', view: sourceComplete, type: 'u32', access: 'read'},
          {name: 'complete', view: complete, type: 'u32', access: 'read_write'}
        ],
        body: 'complete[completeOffset] = u32(converged[convergedOffset] != 0u && sourceComplete[sourceCompleteOffset] != 0u);'
      })
    );
    return complete;
  };
  const baselineRoutingComplete = addRoutingComplete(
    'baseline',
    baselineConverged,
    baselineSourceComplete
  );
  const scenarioRoutingComplete = addRoutingComplete(
    'scenario',
    scenarioConverged,
    scenarioSourceComplete
  );
  const baselineLimit =
    props.baseline?.costLimit !== undefined
      ? (props.baseline.costLimit ?? undefined)
      : props.search.costLimit;
  const baselineAccessibilityComplete = getOrCreateView(
    graph,
    `${id}-baseline-accessibility-complete`,
    'uint32',
    1
  );
  const scenarioAccessibilityComplete = getOrCreateView(
    graph,
    `${id}-scenario-accessibility-complete`,
    'uint32',
    1
  );
  for (const [name, costs, cumulative, converged, complete] of [
    [
      'baseline',
      outputs.baselineCosts,
      outputs.baselineAccessibility,
      baselineRoutingComplete,
      baselineAccessibilityComplete
    ],
    [
      'scenario',
      outputs.scenarioCosts,
      outputs.scenarioAccessibility,
      scenarioRoutingComplete,
      scenarioAccessibilityComplete
    ]
  ] as const)
    builder.add(
      new GPUNetworkAccessibility({
        id: `${id}-${name}-accessibility`,
        costs,
        orientation: 'origin-rows',
        opportunityWeights: props.opportunityWeights,
        parameters: props.parameters,
        cumulative,
        costsComplete: converged,
        costLimit: name === 'baseline' ? baselineLimit : props.search.costLimit,
        status: {complete}
      })
    );
  builder.addGlue(
    'differences',
    createWGSLKernelNode(graph, {
      id: `${id}-differences`,
      operation: id,
      invocationCount: pairCount,
      declarations: IS_FINITE_VALUE_WGSL,
      bindings: [
        {name: 'before', view: outputs.baselineCosts, type: 'f32', access: 'read'},
        {name: 'after', view: outputs.scenarioCosts, type: 'f32', access: 'read'},
        {name: 'beforeConverged', view: baselineRoutingComplete, type: 'u32', access: 'read'},
        {name: 'afterConverged', view: scenarioRoutingComplete, type: 'u32', access: 'read'},
        {name: 'difference', view: outputs.costDifferences, type: 'f32', access: 'read_write'},
        {name: 'unreachable', view: outputs.newlyUnreachable, type: 'u32', access: 'read_write'},
        ...(baselineLimit
          ? [
              {
                name: 'beforeLimit',
                view: baselineLimit,
                type: 'f32' as const,
                access: 'read' as const
              }
            ]
          : []),
        ...(props.search.costLimit
          ? [
              {
                name: 'afterLimit',
                view: props.search.costLimit,
                type: 'f32' as const,
                access: 'read' as const
              }
            ]
          : [])
      ],
      body: `let valid = beforeConverged[beforeConvergedOffset] != 0u && afterConverged[afterConvergedOffset] != 0u;
let first = before[beforeOffset + index]; let second = after[afterOffset + index];
var delta = bitcast<f32>(0x7fc00000u | (index & 0u));
if (valid && isFiniteValue(first) && isFiniteValue(second)) { delta = second - first; }
difference[differenceOffset + index] = delta;
var commonLimit = bitcast<f32>(0x7f800000u | (index & 0u));
var horizonsKnown = true;
${baselineLimit ? 'let beforeHorizon = beforeLimit[beforeLimitOffset]; horizonsKnown = horizonsKnown && (bitcast<u32>(beforeHorizon) & 0x7fffffffu) <= 0x7f800000u; commonLimit = min(commonLimit, beforeHorizon);' : ''}
${props.search.costLimit ? 'let afterHorizon = afterLimit[afterLimitOffset]; horizonsKnown = horizonsKnown && (bitcast<u32>(afterHorizon) & 0x7fffffffu) <= 0x7f800000u; commonLimit = min(commonLimit, afterHorizon);' : ''}
let afterOutside = second == bitcast<f32>(0x7f800000u | (index & 0u)) || (isFiniteValue(second) && second > commonLimit);
unreachable[unreachableOffset + index] = select(0u, 1u, valid && horizonsKnown && isFiniteValue(first) && first <= commonLimit && afterOutside);`
    })
  );
  const accessibilityComplete = getOrCreateView(graph, `${id}-accessibility-complete`, 'uint32', 1);
  builder.addGlue(
    'accessibility-complete',
    createWGSLKernelNode(graph, {
      id: `${id}-accessibility-complete`,
      operation: id,
      invocationCount: 1,
      bindings: [
        {name: 'beforeComplete', view: baselineAccessibilityComplete, type: 'u32', access: 'read'},
        {name: 'afterComplete', view: scenarioAccessibilityComplete, type: 'u32', access: 'read'},
        {name: 'complete', view: accessibilityComplete, type: 'u32', access: 'read_write'}
      ],
      body: 'complete[completeOffset] = u32(beforeComplete[beforeCompleteOffset] != 0u && afterComplete[afterCompleteOffset] != 0u);'
    })
  );
  builder.addGlue(
    'accessibility-delta',
    createWGSLKernelNode(graph, {
      id: `${id}-accessibility-delta`,
      operation: id,
      invocationCount: props.rowCount,
      declarations: IS_FINITE_VALUE_WGSL,
      bindings: [
        {name: 'before', view: outputs.baselineAccessibility, type: 'f32', access: 'read'},
        {name: 'after', view: outputs.scenarioAccessibility, type: 'f32', access: 'read'},
        {
          name: 'difference',
          view: outputs.accessibilityDifferences,
          type: 'f32',
          access: 'read_write'
        },
        {name: 'beforeComplete', view: baselineAccessibilityComplete, type: 'u32', access: 'read'},
        {name: 'afterComplete', view: scenarioAccessibilityComplete, type: 'u32', access: 'read'}
      ],
      body: `var delta = bitcast<f32>(0x7fc00000u | (index & 0u)); let first = before[beforeOffset + index]; let second = after[afterOffset + index];
if (beforeComplete[beforeCompleteOffset] != 0u && afterComplete[afterCompleteOffset] != 0u && isFiniteValue(first) && isFiniteValue(second)) { delta = second - first; }
difference[differenceOffset + index] = delta;`
    })
  );
  return {
    contributors: builder.contributors,
    outputs,
    intermediates: {
      weights,
      originNodes: props.search.startNodes,
      targetNodes: props.search.targetNodes,
      topology
    },
    status: {
      baselineRoutingComplete,
      scenarioRoutingComplete,
      baselineAccessibilityComplete,
      scenarioAccessibilityComplete,
      accessibilityComplete,
      stages: [
        {
          stage: 'baseline-routing',
          status: {converged: baselineConverged, complete: baselineRoutingComplete}
        },
        {
          stage: 'scenario-routing',
          status: {converged: scenarioConverged, complete: scenarioRoutingComplete}
        },
        {stage: 'baseline-accessibility', status: {complete: baselineAccessibilityComplete}},
        {stage: 'scenario-accessibility', status: {complete: scenarioAccessibilityComplete}},
        {stage: 'accessibility', status: {complete: accessibilityComplete}}
      ]
    }
  };
}

export type GPUFacilityScenarioOutput = {
  accessibility: GraphDataView<'float32'>;
  /** Per demand row. NaN means unknown, and +Infinity means confirmed unreachable. */
  nearestCosts: GraphDataView<'float32'>;
  /** Per demand row. 0xffffffff means no confirmed nearest facility. */
  nearestFacilities: GraphDataView<'uint32'>;
  /** One row: valid demand with a confirmed nearest cost at or below the threshold. */
  coveredDemand: GraphDataView<'float32'>;
  /** One row: valid demand confirmed to have no facility within the threshold. */
  uncoveredDemand: GraphDataView<'float32'>;
  /** One row: demand omitted because it is negative or nonfinite. */
  invalidDemandCount: GraphDataView<'uint32'>;
  /** Matrix input only. One row: valid demand whose coverage cannot be determined. */
  unknownDemand?: GraphDataView<'float32'>;
  /** Matrix input only. One row: 1 when accessibility and coverage totals are complete. */
  complete?: GraphDataView<'uint32'>;
};
export type GPUFacilityScenarioRecipeProps = {
  id?: string;
  demand: GraphDataView<'float32'>;
  supply: GraphDataView<'float32'>;
  facilityMask: GraphDataView<'uint32'>;
  parameters: GraphDataView<'float32'>;
  outputs?: Partial<GPUFacilityScenarioOutput>;
} & (
  | {
      /** Raw facility-major costs. The caller certifies complete demand-to-facility costs. */
      costs: GraphDataView<'float32'>;
      matrix?: never;
    }
  | {
      /** Reverse-search result with facilities in rows, demand in columns, and convergence. */
      matrix: GPUNetworkCostMatrixResult;
      costs?: never;
    }
);
/** Evaluate one live facility scenario against a reusable matrix. Selection is a separate objective. */
export function addFacilityScenarioRecipe<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: GPUFacilityScenarioRecipeProps
): GPURecipeResult<GPUFacilityScenarioOutput> {
  return addPreparedRecipe(graph, snapshotFacilityScenario(props), declareFacilityScenarioRecipe);
}

function snapshotFacilityScenario(props: GPUFacilityScenarioRecipeProps) {
  const snapshot = captureConstructionFields(props, [
    'id',
    'matrix',
    'costs',
    'demand',
    'supply',
    'facilityMask',
    'parameters',
    'outputs'
  ]);
  return Object.freeze({
    ...snapshot,
    matrix:
      snapshot.matrix &&
      captureConstructionFields(snapshot.matrix, [
        'values',
        'rowCount',
        'columnCount',
        'startNodes',
        'startRows',
        'targetNodes',
        'direction',
        'converged',
        'sourceComplete',
        'costLimit'
      ]),
    outputs:
      snapshot.outputs &&
      captureConstructionFields(snapshot.outputs, [
        'accessibility',
        'nearestCosts',
        'nearestFacilities',
        'coveredDemand',
        'uncoveredDemand',
        'invalidDemandCount',
        'unknownDemand',
        'complete'
      ])
  });
}

function declareFacilityScenarioRecipe<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: ReturnType<typeof snapshotFacilityScenario>
): GPURecipeResult<GPUFacilityScenarioOutput> {
  const id = props.id ?? 'facility-scenario-recipe';
  const {matrix} = props;
  validateRequirement(
    id,
    (matrix === undefined) !== (props.costs === undefined),
    'matrix and costs require exactly one input'
  );
  const costs = matrix?.values ?? props.costs;
  const costName = matrix ? 'matrix.values' : 'costs';
  validateRequirement(id, costs !== undefined, `${costName} must supply a packed float32 view`);
  validateSinglePackedView(costs, ['float32'], `${id} ${costName}`);
  validateSinglePackedView(props.demand, ['float32'], `${id} demand`);
  validateSinglePackedView(props.supply, ['float32'], `${id} supply`);
  validateSinglePackedView(props.facilityMask, ['uint32'], `${id} facilityMask`);
  const demandCount = props.demand.length;
  const facilityCount = props.supply.length;
  validateCapacity(id, 'demand rows', demandCount);
  validateCapacity(id, 'supply rows', facilityCount);
  validateCapacity(
    id,
    'facilityMask rows',
    props.facilityMask.length,
    facilityCount,
    facilityCount
  );
  const costCount = demandCount * facilityCount;
  validateCapacity(id, 'demand rows * supply rows', costCount);
  validateCapacity(id, `${costName} rows`, costs.length, costCount, costCount);
  if (matrix) {
    validateCapacity(id, 'matrix.rowCount', matrix.rowCount, facilityCount, facilityCount);
    validateCapacity(id, 'matrix.columnCount', matrix.columnCount, demandCount, demandCount);
    validateRequirement(
      id,
      matrix.direction === 'target-to-start',
      "matrix.direction must be 'target-to-start' for facility rows and demand-to-facility trips"
    );
    validateRequirement(
      id,
      Boolean(matrix.converged),
      'matrix.converged must supply one uint32 row'
    );
    for (const [name, view, format] of [
      ['matrix.converged', matrix.converged, 'uint32'],
      ['matrix.sourceComplete', matrix.sourceComplete, 'uint32'],
      ['matrix.costLimit', matrix.costLimit, 'float32']
    ] as const) {
      if (view === undefined) continue;
      validateSinglePackedView(view, [format], `${id} ${name}`);
      validateCapacity(id, `${name} rows`, view.length, 1, 1);
    }
  }
  const provided = props.outputs ?? {};
  validateRequirement(
    id,
    matrix !== undefined ||
      (provided.complete === undefined && provided.unknownDemand === undefined),
    'outputs.complete and outputs.unknownDemand require matrix input'
  );
  const complete = matrix
    ? getOrCreateView(graph, `${id}-complete`, 'uint32', 1, provided.complete)
    : undefined;
  const unknownDemand = matrix
    ? getOrCreateView(graph, `${id}-unknown`, 'float32', 1, provided.unknownDemand)
    : undefined;
  const outputs: GPUFacilityScenarioOutput = {
    accessibility: getOrCreateView(
      graph,
      `${id}-accessibility`,
      'float32',
      demandCount,
      provided.accessibility
    ),
    nearestCosts: getOrCreateView(
      graph,
      `${id}-nearest-costs`,
      'float32',
      demandCount,
      provided.nearestCosts
    ),
    nearestFacilities: getOrCreateView(
      graph,
      `${id}-nearest-facilities`,
      'uint32',
      demandCount,
      provided.nearestFacilities
    ),
    coveredDemand: getOrCreateView(graph, `${id}-covered`, 'float32', 1, provided.coveredDemand),
    uncoveredDemand: getOrCreateView(
      graph,
      `${id}-uncovered`,
      'float32',
      1,
      provided.uncoveredDemand
    ),
    invalidDemandCount: getOrCreateView(
      graph,
      `${id}-invalid`,
      'uint32',
      1,
      provided.invalidDemandCount
    ),
    ...(complete && unknownDemand ? {complete, unknownDemand} : {})
  };
  validateOutputOwnership(graph, id, Object.values(outputs), [
    costs,
    matrix?.converged,
    matrix?.sourceComplete,
    matrix?.costLimit,
    matrix?.startNodes,
    matrix?.startRows,
    matrix?.targetNodes,
    props.demand,
    props.supply,
    props.facilityMask,
    props.parameters
  ]);
  const builder = new RecipeBuilder(graph);
  let routingComplete = matrix?.converged;
  if (routingComplete && matrix?.sourceComplete) {
    const combined = getOrCreateView(graph, `${id}-routing-complete`, 'uint32', 1);
    builder.addGlue(
      'routing-complete',
      createWGSLKernelNode(graph, {
        id: `${id}-routing-complete`,
        operation: id,
        invocationCount: 1,
        bindings: [
          {name: 'converged', view: routingComplete, type: 'u32', access: 'read'},
          {name: 'sourceComplete', view: matrix.sourceComplete, type: 'u32', access: 'read'},
          {name: 'complete', view: combined, type: 'u32', access: 'read_write'}
        ],
        body: 'complete[completeOffset] = u32(converged[convergedOffset] != 0u && sourceComplete[sourceCompleteOffset] != 0u);'
      })
    );
    routingComplete = combined;
  }
  const costLimit = matrix?.costLimit;
  const supply = getOrCreateView(graph, `${id}-active-supply`, 'float32', facilityCount);
  builder.addGlue(
    'supply',
    createWGSLKernelNode(graph, {
      id: `${id}-supply`,
      operation: id,
      invocationCount: facilityCount,
      bindings: [
        {name: 'source', view: props.supply, type: 'f32', access: 'read'},
        {name: 'mask', view: props.facilityMask, type: 'u32', access: 'read'},
        {name: 'destination', view: supply, type: 'f32', access: 'read_write'}
      ],
      body: 'destination[destinationOffset + index] = select(0.0, source[sourceOffset + index], mask[maskOffset + index] != 0u);'
    })
  );
  builder.add(
    new GPUNetworkAccessibility({
      id: `${id}-accessibility`,
      costs,
      costsComplete: routingComplete,
      costLimit,
      opportunityWeights: supply,
      parameters: props.parameters,
      gravity: outputs.accessibility,
      status: complete && {complete}
    })
  );
  builder.addGlue(
    'nearest',
    createWGSLKernelNode(graph, {
      id: `${id}-nearest`,
      operation: id,
      invocationCount: demandCount,
      declarations: IS_FINITE_VALUE_WGSL,
      bindings: [
        {name: 'costs', view: costs, type: 'f32', access: 'read'},
        {name: 'mask', view: props.facilityMask, type: 'u32', access: 'read'},
        {name: 'nearest', view: outputs.nearestCosts, type: 'f32', access: 'read_write'},
        {name: 'facility', view: outputs.nearestFacilities, type: 'u32', access: 'read_write'},
        ...(routingComplete
          ? [{name: 'complete', view: routingComplete, type: 'u32', access: 'read'} as const]
          : []),
        ...(costLimit
          ? [{name: 'limit', view: costLimit, type: 'f32', access: 'read'} as const]
          : [])
      ],
      body: `var minimum = bitcast<f32>(0x7f800000u | (index & 0u)); var selected = 0xffffffffu;
${routingComplete ? 'let routingIncomplete = complete[completeOffset] == 0u;' : ''}
${costLimit ? 'let horizon = limit[limitOffset]; var haveActive = false;' : ''}
for (var candidate = 0u; candidate < ${facilityCount}u; candidate++) {
  if (mask[maskOffset + candidate] == 0u) { continue; }
  ${
    routingComplete
      ? `if (routingIncomplete) {
    minimum = bitcast<f32>(0x7fc00000u | (index & 0u));
    break;
  }`
      : ''
  }
  ${costLimit ? 'haveActive = true;' : ''}
  let cost = costs[costsOffset + candidate * ${demandCount}u + index];
  if (isFiniteValue(cost) && cost >= 0.0 && cost < minimum${costLimit ? ' && cost <= horizon' : ''}) { minimum = cost; selected = candidate; }
}
${costLimit ? 'if (haveActive && selected == 0xffffffffu && bitcast<u32>(horizon) != 0x7f800000u) { minimum = bitcast<f32>(0x7fc00000u | (index & 0u)); }' : ''}
nearest[nearestOffset + index] = minimum; facility[facilityOffset + index] = selected;`
    })
  );
  const covered = getOrCreateView(graph, `${id}-covered-values`, 'float32', demandCount);
  const uncovered = getOrCreateView(graph, `${id}-uncovered-values`, 'float32', demandCount);
  const unknown = unknownDemand
    ? getOrCreateView(graph, `${id}-unknown-values`, 'float32', demandCount)
    : undefined;
  addRecipeCountNodes(builder, {
    id: `${id}-summary`,
    operation: id,
    rowCount: demandCount,
    declarations: IS_FINITE_VALUE_WGSL,
    bindings: [
      {name: 'demand', view: props.demand, type: 'f32', access: 'read'},
      {name: 'nearest', view: outputs.nearestCosts, type: 'f32', access: 'read'},
      {name: 'parameters', view: props.parameters, type: 'f32', access: 'read'},
      {name: 'covered', view: covered, type: 'f32', access: 'read_write'},
      {name: 'uncovered', view: uncovered, type: 'f32', access: 'read_write'},
      ...(complete
        ? [{name: 'complete', view: complete, type: 'u32', access: 'read'} as const]
        : []),
      ...(unknown
        ? [{name: 'unknown', view: unknown, type: 'f32', access: 'read_write'} as const]
        : [])
    ],
    prelude: `let weight = demand[demandOffset + index];
let cost = nearest[nearestOffset + index];
let valid = isFiniteValue(weight) && weight >= 0.0;
let reached = isFiniteValue(cost) && cost <= parameters[parametersOffset];
${unknown ? 'let known = complete[completeOffset] != 0u || (bitcast<u32>(cost) & 0x7fffffffu) <= 0x7f800000u;' : ''}
covered[coveredOffset + index] = select(0.0, weight, valid && reached);
uncovered[uncoveredOffset + index] = select(0.0, weight, valid && !reached${unknown ? ' && known' : ''});
${unknown ? 'unknown[unknownOffset + index] = select(0.0, weight, valid && !known);' : ''}`,
    counts: [{name: 'invalid', output: outputs.invalidDemandCount, value: 'u32(!valid)'}]
  });
  for (const [name, input, output] of [
    ['covered', covered, outputs.coveredDemand],
    ['uncovered', uncovered, outputs.uncoveredDemand],
    ...(unknown && unknownDemand ? [['unknown', unknown, unknownDemand] as const] : [])
  ] as const) {
    builder.add(new GPUReduction({id: `${id}-summary-${name}`, input, output, operation: 'sum'}));
  }
  return {
    contributors: builder.contributors,
    outputs,
    intermediates: {activeSupply: supply, costs},
    status: {
      stages: [
        ...(routingComplete
          ? [{stage: 'routing', status: {converged: matrix?.converged, complete: routingComplete}}]
          : []),
        ...(complete ? [{stage: 'accessibility', status: {complete}}] : []),
        {
          stage: 'demand-summary',
          status: {invalidCount: outputs.invalidDemandCount, ...(complete ? {complete} : {})}
        }
      ]
    }
  };
}

/** Ownership is checked across stages, not only for bindings within one arithmetic pass. */
function validateOutputOwnership<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  outputs: readonly GraphDataView[],
  inputs: readonly (GraphDataView | undefined)[]
): void {
  validateRecipeBoundary(graph, id, inputs, outputs);
}
