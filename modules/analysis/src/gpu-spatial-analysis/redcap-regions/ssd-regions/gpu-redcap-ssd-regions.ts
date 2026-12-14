// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUReduction} from '@luma.gl/graph/gpu-primitives';
import type {GPUCompletenessStatusPort} from '../../../analysis-core/contracts/status';
import {captureWritableStatusFields} from '../../../analysis-core/kernels/construction-snapshot';
import {validateDisjointWritableViews} from '../../../analysis-core/kernels/graph-chunk-dispatch';
import {
  getGraphOutputViews,
  validateCapacity,
  validateCommandNodeBudget,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {createWGSLKernelNode} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import {GET_NAN_WGSL} from '../../../analysis-core/kernels/wgsl-common';
import {createStandardizeColumnsNode} from '../../spatial-regionalization/regionalization-inputs';
import {GPU_MINIMUM_SPANNING_TREE_MAXIMUM_COLUMNS} from '../../spatial-regionalization/gpu-spatial-weights-minimum-spanning-tree';
import {getGPUSpatialWeightsLossAndCompletenessViews} from '../../spatial-weights/gpu-chunked-spatial-weights';
import {validateSpatialStatisticsBindings} from '../../spatial-weights/spatial-statistics-bindings';
import {
  validateGPUSpatialWeights,
  type GPUSpatialWeights
} from '../../spatial-weights/spatial-weights';
import {validateWeightsOverflowEvidence} from '../../spatial-weights/spatial-weights-loss';
import {
  snapshotWeightsDescription,
  snapshotWeightsFields
} from '../../spatial-weights/weights-construction-snapshot';
import {GPU_REDCAP_SSD_FOREST_CUT_MAXIMUM_ROWS} from '../ssd-forest-cut/redcap-ssd-forest-cut-parameters';
import {
  createRedcapFirstOrderNodes,
  REDCAP_FIRST_ORDER_COMMAND_NODE_ALLOWANCE,
  REDCAP_FIRST_ORDER_MAXIMUM_SLOTS
} from './redcap-first-order-nodes';
import {
  GPU_REDCAP_SSD_MAXIMUM_ROWS,
  GPU_REDCAP_SSD_PARAMETER_LENGTH,
  REDCAP_SSD_ID,
  type GPURedcapSSDConstraint,
  type GPURedcapSSDLinkage
} from './redcap-ssd-parameters';
import {
  getRedcapCutBodyWGSL,
  getRedcapCutDeclarations,
  getRedcapForestWGSL,
  REDCAP_FOREST_HEADER_LENGTH,
  REDCAP_NO_CUT
} from './redcap-ssd-wgsl';

/** Four direct kernels: agglomerate, evaluate masks, tie-break and publish labels. */
const REDCAP_BASE_COMMAND_NODES = 4;
/** Published GPUReduction reduces up to 256 input rows per next-level row. */
const REDCAP_REDUCTION_ROWS_PER_GROUP = 256;

export type GPURedcapSSDRegionsOutput = {
  /** Smallest member row of each region, or 0xffffffff when a cut is unavailable. */
  labels: GraphDataView<'uint32'>;
  /** One scalar, zero when a cut is unavailable. */
  regionCount?: GraphDataView<'uint32'>;
  /** One scalar, within-region SSD in the selected attribute scale, or NaN if no cut exists. */
  objective?: GraphDataView<'float32'>;
  status?: Pick<GPUCompletenessStatusPort, 'complete'> & {
    /** Nonzero for producer loss, a zero certificate or malformed/asymmetric CSR. */
    inputIncomplete?: GraphDataView<'uint32'>;
    /** Counts non-finite attribute cells. Any such cell makes the cut unavailable. */
    invalidCount?: GraphDataView<'uint32'>;
    /** Numerical work that withholds the cut. The reference route counts under-resolved row pairs. */
    unresolvedCount?: GraphDataView<'uint32'>;
  };
};

export type GPURedcapSSDRegionsProps = {
  id?: string;
  /** Packed, symmetric contiguity CSR. Only the topology is read. */
  weights: GPUSpatialWeights;
  /** Row-major attributes. */
  values: GraphDataView<'float32'>;
  columnCount?: number;
  /** Population standardization per column. Defaults to true. */
  standardize?: boolean;
  /** Defaults to average (Euclidean dissimilarity). Ward minimizes the increase in SSD. */
  linkage?: GPURedcapSSDLinkage;
  /** Defaults to full order. Ward requires full order. */
  constraint?: GPURedcapSSDConstraint;
  /** Packed uint32 [regionCount, minimumRegionSize]. */
  parameters: GraphDataView<'uint32'>;
  output: GPURedcapSSDRegionsOutput;
};

/**
 * Reference-tier REDCAP for 1–16 rows and 1–32 attribute columns. An agglomeration considers
 * only spatially adjacent cluster pairs. Full-order scores include all cross-cluster pairs,
 * first-order scores include only contiguity pairs, and Ward uses the centroid/size criterion.
 * First-order complete linkage inserts the longest crossing contiguity edge. Other modes
 * insert the shortest original contiguity bridge.
 * Score ties use ascending cluster representatives; bridge ties use ascending endpoint pairs.
 *
 * Enumerates every mask with the requested number of cuts in that forest, enforcing the row
 * floor for every component. The minimum float32 within-region SSD wins, with ties by the
 * smallest cut mask in merge order. This is a global optimum over cuts of the constructed
 * forest, subject to float32 rounding. A nonzero scaled attribute difference below 2^-61 can
 * make a squared contribution subnormal after division by region size. Such pairs withhold
 * the cut and are counted in status.unresolvedCount. The unscaled output objective can overflow.
 *
 * Compile-time: shapes, linkage, constraint, standardize and presence of outputs/status views.
 * Per-frame: attribute/CSR/status contents and the two parameter words. The complete word
 * certifies a feasible minimum-SSD partition at the exact requested region count.
 *
 * Explicit `linkage: 'single', constraint: 'first-order'` above 16 rows uses a minimum
 * spanning forest and scores zero or one removed edge, up to the supplied-forest scorer's
 * row and device limits. Tree ties use lower-row CSR slots. Equal eligible cut gains use
 * the resulting deterministic preorder. Use `getGPURedcapSSDForestCutParameterValues` to
 * pack counts and floors above 16. Other linkage configurations retain the reference cap.
 */
export class GPURedcapSSDRegions implements GPUCommandNodeProducer {
  readonly id: string;
  readonly props: GPURedcapSSDRegionsProps;
  readonly estimatedCommandNodeCount: number;
  private readonly rowCount: number;
  private readonly useScalableFirstOrder: boolean;

  constructor(input: GPURedcapSSDRegionsProps) {
    const captured = snapshotWeightsFields(input, [
      'id',
      'weights',
      'values',
      'columnCount',
      'standardize',
      'linkage',
      'constraint',
      'parameters',
      'output'
    ]);
    const output = snapshotWeightsFields(captured.output, [
      'labels',
      'regionCount',
      'objective',
      'status'
    ]);
    const id = captured.id ?? REDCAP_SSD_ID;
    const props = Object.freeze({
      ...captured,
      weights: snapshotWeightsDescription(captured.weights),
      output: Object.freeze({
        ...output,
        status: output.status
          ? captureWritableStatusFields(id, output.status, [
              'complete',
              'inputIncomplete',
              'invalidCount',
              'unresolvedCount'
            ])
          : undefined
      })
    });
    this.id = id;
    this.props = props;
    validateRequirement(id, !('chunks' in props.weights), 'weights must be a single packed CSR');
    this.rowCount = validateGPUSpatialWeights(id, props.weights);
    validateWeightsOverflowEvidence(id, props.weights);
    this.useScalableFirstOrder =
      this.rowCount > GPU_REDCAP_SSD_MAXIMUM_ROWS &&
      props.linkage === 'single' &&
      props.constraint === 'first-order';
    validateCapacity(
      id,
      'weights row count',
      this.rowCount,
      1,
      this.useScalableFirstOrder
        ? GPU_REDCAP_SSD_FOREST_CUT_MAXIMUM_ROWS
        : GPU_REDCAP_SSD_MAXIMUM_ROWS
    );
    if (this.useScalableFirstOrder) {
      validateCapacity(
        id,
        'weights.neighbors length',
        props.weights.neighbors.length,
        1,
        REDCAP_FIRST_ORDER_MAXIMUM_SLOTS
      );
    }
    const columnCount = props.columnCount ?? 1;
    validateCapacity(id, 'columnCount', columnCount, 1, GPU_MINIMUM_SPANNING_TREE_MAXIMUM_COLUMNS);
    validateRequirement(
      id,
      props.linkage === undefined ||
        ['single', 'average', 'complete', 'ward'].includes(props.linkage),
      "linkage must be 'single', 'average', 'complete' or 'ward'"
    );
    validateRequirement(
      id,
      props.constraint === undefined || ['first-order', 'full-order'].includes(props.constraint),
      "constraint must be 'first-order' or 'full-order'"
    );
    validateRequirement(
      id,
      props.linkage !== 'ward' || props.constraint !== 'first-order',
      "constraint must be 'full-order' for linkage 'ward'"
    );
    validateSinglePackedView(props.values, ['float32'], `${id} values`);
    validateViewLength(id, 'values', props.values, this.rowCount * columnCount);
    validateSinglePackedView(props.parameters, ['uint32'], `${id} parameters`);
    validateViewLength(id, 'parameters', props.parameters, GPU_REDCAP_SSD_PARAMETER_LENGTH);
    validateSinglePackedView(output.labels, ['uint32'], `${id} output.labels`);
    validateViewLength(id, 'output.labels', output.labels, this.rowCount);

    const outputs = this.getOutputViews();
    for (const [name, view] of Object.entries(outputs)) {
      if (!view || name === 'output.labels') continue;
      validateSinglePackedView(
        view,
        [name === 'output.objective' ? 'float32' : 'uint32'],
        `${id} ${name}`
      );
      validateViewLength(id, name, view, 1);
    }
    validateDisjointWritableViews(id, outputs, {separateDispatches: true});
    validateGraphOutputsDisjointFromInputs(id, outputs, [
      props.values,
      props.parameters,
      ...getGraphOutputViews(props.weights)
    ]);
    if (this.useScalableFirstOrder) {
      this.estimatedCommandNodeCount = REDCAP_FIRST_ORDER_COMMAND_NODE_ALLOWANCE;
      validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
      return;
    }
    // There are two nonempty packed reductions. Each has at least one level and a final pass.
    const levelCount = Math.max(
      1,
      Math.ceil((this.rowCount - 1) / Math.log2(REDCAP_REDUCTION_ROWS_PER_GROUP))
    );
    const scalarCount = Object.values(outputs).filter(Boolean).length - 1;
    this.estimatedCommandNodeCount =
      REDCAP_BASE_COMMAND_NODES +
      Number(props.standardize !== false) +
      2 * (levelCount + 1) +
      scalarCount;
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  private getOutputViews() {
    const {output} = this.props;
    return {
      'output.labels': output.labels,
      'output.regionCount': output.regionCount,
      'output.objective': output.objective,
      'output.status.complete': output.status?.complete,
      'output.status.inputIncomplete': output.status?.inputIncomplete,
      'output.status.invalidCount': output.status?.invalidCount,
      'output.status.unresolvedCount': output.status?.unresolvedCount
    };
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props, rowCount} = this;
    if (this.useScalableFirstOrder) {
      validateGraphViewsBelongToGraph(id, graph, [
        ...getGraphOutputViews(props.weights),
        props.values,
        props.parameters,
        ...Object.values(this.getOutputViews())
      ]);
      return createRedcapFirstOrderNodes(graph, id, props, rowCount);
    }
    const {
      weights,
      output,
      columnCount = 1,
      linkage = 'average',
      constraint = 'full-order'
    } = props;
    const sources = getGPUSpatialWeightsLossAndCompletenessViews(weights, id);
    const checks = [
      ...sources.loss.map(view => ({view, comparison: '!='})),
      ...sources.complete.map(view => ({view, comparison: '=='}))
    ];
    const forestLength = REDCAP_FOREST_HEADER_LENGTH + 2 * (rowCount - 1) + rowCount ** 2;
    const candidateCount = 2 ** (rowCount - 1);
    validateSpatialStatisticsBindings(graph, id, props, {
      forest: 4 * forestLength,
      candidates: 4 * candidateCount,
      'standardized values': 4 * rowCount * columnCount
    });
    validateGraphViewsBelongToGraph(id, graph, [
      ...getGraphOutputViews(weights),
      props.values,
      props.parameters,
      ...Object.values(this.getOutputViews())
    ]);

    const nodes: GPUCommandNode<Parameters>[] = [];
    let values = props.values;
    if (props.standardize !== false) {
      values = createTransientView(graph, `${id}-scaled`, 'float32', rowCount * columnCount);
      nodes.push(
        createStandardizeColumnsNode(graph, {
          id: `${id}-standardize`,
          operation: REDCAP_SSD_ID,
          values: props.values,
          scaled: values,
          rowCount,
          columnCount
        })
      );
    }

    const forest = createTransientView(graph, `${id}-forest-data`, 'uint32', forestLength);
    const candidates = createTransientView(graph, `${id}-cut-candidates`, 'uint32', candidateCount);
    const selectedCost = createTransientView(graph, `${id}-selected-cost`, 'uint32', 1);
    const selectedMask = createTransientView(graph, `${id}-selected-mask`, 'uint32', 1);
    const forestBinding = {name: 'forest', view: forest, type: 'u32', access: 'read'} as const;
    const candidateBinding = {
      name: 'candidates',
      view: candidates,
      type: 'u32',
      access: 'read_write'
    } as const;
    const costBinding = {
      name: 'selectedCost',
      view: selectedCost,
      type: 'u32',
      access: 'read'
    } as const;
    const maskBinding = {
      name: 'selectedMask',
      view: selectedMask,
      type: 'u32',
      access: 'read'
    } as const;
    const cutDeclarations = getRedcapCutDeclarations(rowCount);
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-agglomerate`,
        operation: REDCAP_SSD_ID,
        variant: `${constraint}-${linkage}`,
        // contract-allow: single-invocation — at most 16 rows, 32 columns and 15 tree joins.
        invocationCount: 1,
        bindings: [
          {...forestBinding, access: 'read_write'},
          {name: 'values', view: values, type: 'f32', access: 'read'},
          {name: 'offsets', view: weights.offsets, type: 'u32', access: 'read'},
          {name: 'neighbors', view: weights.neighbors, type: 'u32', access: 'read'},
          ...checks.map(
            ({view}, index) =>
              ({
                name: `loss${index}`,
                view,
                type: 'u32',
                access: 'read'
              }) as const
          )
        ],
        ...getRedcapForestWGSL(
          rowCount,
          columnCount,
          weights.neighbors.length,
          linkage,
          constraint,
          checks
            .map(({comparison}, index) => `|| loss${index}[loss${index}Offset] ${comparison} 0u`)
            .join(' ')
        )
      }),
      createWGSLKernelNode(graph, {
        id: `${id}-evaluate-cuts`,
        operation: REDCAP_SSD_ID,
        variant: 'evaluate-cuts',
        invocationCount: candidateCount,
        bindings: [
          forestBinding,
          candidateBinding,
          {name: 'parameters', view: props.parameters, type: 'u32', access: 'read'}
        ],
        declarations: cutDeclarations,
        body: getRedcapCutBodyWGSL(rowCount)
      }),
      ...new GPUReduction({
        id: `${id}-min-cost`,
        input: candidates,
        output: selectedCost,
        operation: 'min'
      }).getCommandNodes(graph),
      createWGSLKernelNode(graph, {
        id: `${id}-tie-break-cuts`,
        operation: REDCAP_SSD_ID,
        variant: 'tie-break-cuts',
        invocationCount: candidateCount,
        bindings: [candidateBinding, costBinding],
        body: `let score = selectedCost[selectedCostOffset];
  const missing = ${REDCAP_NO_CUT}u;
  candidates[candidatesOffset + index] = select(missing, index,
    score != missing && candidates[candidatesOffset + index] == score);`
      }),
      ...new GPUReduction({
        id: `${id}-min-mask`,
        input: candidates,
        output: selectedMask,
        operation: 'min'
      }).getCommandNodes(graph),
      createWGSLKernelNode(graph, {
        id: `${id}-labels`,
        operation: REDCAP_SSD_ID,
        variant: 'publish-labels',
        // contract-allow: single-invocation — at most 16 rows and 15 tree joins.
        invocationCount: 1,
        bindings: [
          forestBinding,
          maskBinding,
          {name: 'labels', view: output.labels, type: 'u32', access: 'read_write'}
        ],
        declarations: cutDeclarations,
        body: `let chosen = selectedMask[selectedMaskOffset];
  if (chosen == MISSING) {
    for (var row = 0u; row < ROWS; row++) { labels[labelsOffset + row] = MISSING; }
    return;
  }
  var result = getCutLabels(chosen);
  for (var row = 0u; row < ROWS; row++) { labels[labelsOffset + row] = result[row]; }`
      })
    );
    const scalarOutputs = [
      [
        'region-count',
        output.regionCount,
        'u32',
        `select(0u, ${rowCount}u - forest[forestOffset] + countOneBits(chosen), valid)`
      ],
      [
        'objective',
        output.objective,
        'f32',
        'select(getNaN(), (bitcast<f32>(selectedCost[selectedCostOffset]) * scale) * scale, valid)'
      ],
      ['complete', output.status?.complete, 'u32', 'select(0u, 1u, valid)'],
      ['input-incomplete', output.status?.inputIncomplete, 'u32', 'forest[forestOffset + 2u]'],
      ['invalid-count', output.status?.invalidCount, 'u32', 'forest[forestOffset + 1u]'],
      ['unresolved-count', output.status?.unresolvedCount, 'u32', 'forest[forestOffset + 4u]']
    ] as const;
    for (const [name, view, type, expression] of scalarOutputs) {
      if (!view) continue;
      nodes.push(
        createWGSLKernelNode(graph, {
          id: `${id}-publish-${name}`,
          operation: REDCAP_SSD_ID,
          variant: `publish-${name}`,
          invocationCount: 1,
          bindings: [
            forestBinding,
            maskBinding,
            ...(name === 'objective' ? [costBinding] : []),
            {name: 'result', view, type, access: 'read_write'}
          ],
          declarations: name === 'objective' ? GET_NAN_WGSL : '',
          body: `let chosen = selectedMask[selectedMaskOffset];
  let valid = chosen != ${REDCAP_NO_CUT}u;
  ${name === 'objective' ? 'let scale = bitcast<f32>(forest[forestOffset + 3u]);' : ''}
  result[resultOffset] = ${expression};`
        })
      );
    }
    return nodes;
  }
}
