// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPUSpatialContext} from '../../../analysis-core/contracts/spatial-context';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../../analysis-core/kernels/construction-snapshot';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength,
  validateWritableBuffersDisjointFromReadOnly
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {
  snapshotSplatScene,
  validateSplatScene,
  type GPUSplatScene
} from '../../operations/splat-scene';
import {
  resolveSplatTransportSpatialContext,
  type GPUSplatTransportMorphOutput,
  type GPUSplatTransportMorphProps
} from '../gpu-splat-transport-morph';
import {
  createSplatBlockedTransportMorphNodes,
  usesDenseSplatTransportBlock,
  type SplatTransportBlockLayout
} from './splat-blocked-transport-morph-nodes';
import type {SplatTransportPairOutput} from '../splat-transport-morph-nodes';
import {
  GPU_SPLAT_BLOCKED_TRANSPORT_MORPH_MAXIMUM_BLOCKS,
  GPU_SPLAT_BLOCKED_TRANSPORT_MORPH_MAXIMUM_BLOCK_ROWS,
  GPU_SPLAT_TRANSPORT_MORPH_MAXIMUM_ITERATIONS,
  GPU_SPLAT_TRANSPORT_MORPH_PARAMETER_LENGTH
} from '../splat-transport-morph-parameters';

const ID = 'gpu-splat-blocked-transport-morph';

const PAIR_OUTPUT_FORMATS = {
  positions: 'float32x3',
  scales: 'float32x3',
  rotations: 'float32x4',
  opacities: 'float32',
  colors: 'float32x4',
  transportMass: 'float32',
  validity: 'uint32',
  sourceRows: 'uint32',
  destinationRows: 'uint32',
  barycentricPositions: 'float32x3'
} as const satisfies Record<keyof SplatTransportPairOutput, GraphDataView['format']>;

export type GPUSplatTransportBlock = {
  /** Number of consecutive source rows assigned to this compatibility block. */
  sourceCount: number;
  /** Number of consecutive destination rows assigned to this compatibility block. */
  destinationCount: number;
};

export type GPUSplatTransportBlockDiagnostics = {
  /** Eligible source rows in the block divided by eligible source rows in the scene. */
  sourceMass: GraphDataView<'float32'>;
  /** Eligible destination rows in the block divided by eligible destination rows in the scene. */
  destinationMass: GraphDataView<'float32'>;
  /** Mass budget of the published coupling, zero if the block could not produce a plan. */
  matchedMass: GraphDataView<'float32'>;
  /** Source share left outside the published coupling's budget. */
  sourceUnmatchedMass: GraphDataView<'float32'>;
  /** Destination share left outside the published coupling's budget. */
  destinationUnmatchedMass: GraphDataView<'float32'>;
  /** Maximum absolute error in the normalized block plan before weighting, as used for convergence. */
  maximumMarginalError: GraphDataView<'float32'>;
  /** Full Sinkhorn sweeps completed by the block. */
  iterationCount: GraphDataView<'uint32'>;
  /** One for a solved block meeting tolerance or a valid empty coupling. */
  converged: GraphDataView<'uint32'>;
  /** One when a published plan used its full sweep budget without convergence. */
  iterationLimitReached: GraphDataView<'uint32'>;
  /** Unmasked, unusable input rows in both sides of the block. */
  invalidCount: GraphDataView<'uint32'>;
  /** Eligible pairs in the block whose cost or Gaussian geodesic could not be computed. */
  unresolvedCount: GraphDataView<'uint32'>;
  /** One when converged and free of invalid rows and unresolved pairs. Allows known unmatched mass. */
  complete: GraphDataView<'uint32'>;
  /** One for a published entropic plan with a positive mass budget. */
  approximation: GraphDataView<'uint32'>;
};

export type GPUSplatBlockedTransportMorphOutput = Omit<
  GPUSplatTransportMorphOutput,
  'maximumMarginalError' | 'status'
> & {
  /** One row per compatibility block, in declaration order, for every column. */
  blockDiagnostics: GPUSplatTransportBlockDiagnostics;
};

export type GPUSplatBlockedTransportMorphProps = Omit<
  GPUSplatTransportMorphProps,
  'search' | 'source' | 'destination' | 'output'
> & {
  /** Opt in to exhaustive pair evaluation within each compatible block. */
  search: 'exhaustive';
  /** Two packed decoded scenes with colors, each ordered by the supplied compatibility blocks. */
  source: GPUSplatScene;
  destination: GPUSplatScene;
  /** One to 64 disjoint compatible blocks, covering both scene views in order. */
  blocks: readonly GPUSplatTransportBlock[];
  output: GPUSplatBlockedTransportMorphOutput;
};

const PAIR_OUTPUT_FIELDS = [
  'positions',
  'scales',
  'rotations',
  'opacities',
  'colors',
  'transportMass',
  'validity',
  'sourceRows',
  'destinationRows',
  'barycentricPositions'
] as const;
const MORPH_BLOCK_DIAGNOSTIC_FORMATS = {
  sourceMass: 'float32',
  destinationMass: 'float32',
  matchedMass: 'float32',
  sourceUnmatchedMass: 'float32',
  destinationUnmatchedMass: 'float32',
  maximumMarginalError: 'float32',
  iterationCount: 'uint32',
  converged: 'uint32',
  iterationLimitReached: 'uint32',
  invalidCount: 'uint32',
  unresolvedCount: 'uint32',
  complete: 'uint32',
  approximation: 'uint32'
} as const satisfies Record<keyof GPUSplatTransportBlockDiagnostics, GraphDataView['format']>;
const DIAGNOSTIC_FIELDS = [
  'sourceMass',
  'destinationMass',
  'matchedMass',
  'sourceUnmatchedMass',
  'destinationUnmatchedMass',
  'maximumMarginalError',
  'iterationCount',
  'converged',
  'iterationLimitReached',
  'invalidCount',
  'unresolvedCount',
  'complete',
  'approximation'
] as const;

/**
 * Semantic-block Gaussian transport in a common local Cartesian frame. The caller orders rows
 * within each scene so counterparts occupy corresponding contiguous blocks and provides the
 * block lengths. Each eligible row has equal mass within its full scene. A two-sided block
 * solves a balanced log-domain coupling with uniform local marginals, then weights it by the
 * smaller scene mass share. Surplus and unavailable transport are reported per block.
 *
 * Pair outputs concatenate block-local row-major rectangles, with no slots between blocks.
 * Pair row IDs and the barycentric output refer to rows of the full supplied scenes. A sole
 * two-sided block within the dense limits follows the original solve and publication path.
 *
 * Compile-time: search, blocks, view shapes and identities, contexts and maximumIterations.
 * Per-frame: scene and parameter view contents. The inherited tolerance uses normalized block
 * probabilities. The block lengths bound dense scratch per block and the graph's command budget
 * limits the combination of two-sided blocks and sweeps.
 */
export class GPUSplatBlockedTransportMorph implements GPUCommandNodeProducer {
  readonly id: string;
  readonly output: GPUSplatBlockedTransportMorphOutput;
  readonly spatialContext: GPUSpatialContext;
  readonly estimatedCommandNodeCount: number;

  private readonly source: GPUSplatScene;
  private readonly destination: GPUSplatScene;
  private readonly parameters: GraphDataView<'float32'>;
  private readonly maximumIterations: number;
  private readonly blocks: readonly SplatTransportBlockLayout[];
  private readonly bindingViews: Record<string, GraphDataView>;
  private readonly unboundViews: readonly GraphDataView[];

  constructor(props: GPUSplatBlockedTransportMorphProps) {
    const fields = captureConstructionFields(props, [
      'id',
      'search',
      'source',
      'destination',
      'blocks',
      'parameters',
      'maximumIterations',
      'spatialContext',
      'destinationSpatialContext',
      'output'
    ]);
    const id = fields.id ?? ID;
    this.id = id;
    validateRequirement(id, fields.search === 'exhaustive', "search must be 'exhaustive'");
    this.spatialContext = resolveSplatTransportSpatialContext(
      id,
      fields.spatialContext,
      fields.destinationSpatialContext
    );
    validateRequirement(id, fields.source != null, 'source must be given');
    validateRequirement(id, fields.destination != null, 'destination must be given');
    const source = snapshotSplatScene(fields.source);
    const destination = snapshotSplatScene(fields.destination);
    validateSplatScene(`${id} source`, source, {colors: true});
    validateSplatScene(`${id} destination`, destination, {colors: true});

    const inputBlocks = fields.blocks;
    validateRequirement(id, Array.isArray(inputBlocks), 'blocks must be an array');
    const blockCount = inputBlocks.length;
    validateCapacity(
      id,
      'blocks.length',
      blockCount,
      1,
      GPU_SPLAT_BLOCKED_TRANSPORT_MORPH_MAXIMUM_BLOCKS
    );
    // Copy the validated number of descriptors before reading any descriptor's counts.
    const declaredBlocks = Array.from(
      {length: blockCount},
      (_, blockIndex) => inputBlocks[blockIndex]
    );
    const capturedBlocks = declaredBlocks.map((block, blockIndex) => {
      validateRequirement(
        id,
        block !== null && typeof block === 'object',
        `blocks[${blockIndex}] must give sourceCount and destinationCount`
      );
      return captureConstructionFields(block, ['sourceCount', 'destinationCount']);
    });
    let sourceRowBase = 0;
    let destinationRowBase = 0;
    let pairRowBase = 0;
    let twoSidedCount = 0;
    const blocks: SplatTransportBlockLayout[] = [];
    for (const [blockIndex, {sourceCount, destinationCount}] of capturedBlocks.entries()) {
      const name = `blocks[${blockIndex}]`;
      for (const [side, count] of [
        ['sourceCount', sourceCount],
        ['destinationCount', destinationCount]
      ] as const) {
        validateCapacity(
          id,
          `${name}.${side}`,
          count,
          0,
          GPU_SPLAT_BLOCKED_TRANSPORT_MORPH_MAXIMUM_BLOCK_ROWS
        );
      }
      validateRequirement(
        id,
        sourceCount + destinationCount > 0,
        `${name} must contain at least one scene row`
      );
      const pairCount = sourceCount * destinationCount;
      blocks.push({
        sourceCount,
        destinationCount,
        sourceRowBase,
        destinationRowBase,
        pairRowBase,
        pairCount
      });
      sourceRowBase += sourceCount;
      destinationRowBase += destinationCount;
      pairRowBase += pairCount;
      twoSidedCount += Number(pairCount > 0);
    }
    validateViewLength(
      id,
      'source.positions (sum of blocks.sourceCount)',
      source.positions,
      sourceRowBase
    );
    validateViewLength(
      id,
      'destination.positions (sum of blocks.destinationCount)',
      destination.positions,
      destinationRowBase
    );
    const maximumIterations = fields.maximumIterations ?? 64;
    validateCapacity(
      id,
      'maximumIterations',
      maximumIterations,
      0,
      GPU_SPLAT_TRANSPORT_MORPH_MAXIMUM_ITERATIONS
    );
    const solveNodeCount = usesDenseSplatTransportBlock(blocks) ? 11 : 12;
    this.estimatedCommandNodeCount =
      twoSidedCount * (solveNodeCount + 5 * maximumIterations) +
      (blocks.length - twoSidedCount) * 2 +
      1 +
      DIAGNOSTIC_FIELDS.length;
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);

    const parameters = fields.parameters;
    validateSinglePackedView(parameters, ['float32'], `${id} parameters`, id);
    validateViewLength(id, 'parameters', parameters, GPU_SPLAT_TRANSPORT_MORPH_PARAMETER_LENGTH);
    validateRequirement(id, fields.output != null, 'output must be given');
    const capturedOutput = captureConstructionFields(fields.output, [
      ...PAIR_OUTPUT_FIELDS,
      'blockDiagnostics'
    ] as const);
    const diagnostics = capturedOutput.blockDiagnostics;
    validateRequirement(
      id,
      diagnostics !== null && typeof diagnostics === 'object',
      'output.blockDiagnostics must be given as an object'
    );
    const blockDiagnostics = captureWritableStatusFields(
      id,
      diagnostics,
      DIAGNOSTIC_FIELDS,
      'output.blockDiagnostics'
    );
    const output = Object.freeze({...capturedOutput, blockDiagnostics});
    const layouts = [
      ...PAIR_OUTPUT_FIELDS.map(
        name =>
          [
            `output.${name}`,
            output[name],
            PAIR_OUTPUT_FORMATS[name],
            name === 'barycentricPositions' ? sourceRowBase : pairRowBase
          ] as const
      ),
      ...DIAGNOSTIC_FIELDS.map(
        name =>
          [
            `output.blockDiagnostics.${name}`,
            blockDiagnostics[name],
            MORPH_BLOCK_DIAGNOSTIC_FORMATS[name],
            blocks.length
          ] as const
      )
    ];
    for (const [name, view, format, length] of layouts) {
      validateSinglePackedView(view, [format], `${id} ${name}`, id);
      validateViewLength(id, name, view, length);
    }
    const outputs = Object.fromEntries(layouts.map(([name, view]) => [name, view]));
    const inputs = Object.fromEntries([
      ...Object.entries(source).map(([name, view]) => [`source.${name}`, view] as const),
      ...Object.entries(destination).map(([name, view]) => [`destination.${name}`, view] as const),
      ['parameters', parameters] as const
    ]);
    validateGraphOutputsDisjointFromInputs(id, outputs, inputs);
    validateDisjointWritableViews(id, outputs, {separateDispatches: true});
    if (pairRowBase > 0) {
      const attributes = {
        'output.positions': output.positions,
        'output.opacities': output.opacities,
        'output.colors': output.colors
      };
      const shape = {
        'output.scales': output.scales,
        'output.rotations': output.rotations,
        'output.validity': output.validity,
        'output.sourceRows': output.sourceRows,
        'output.destinationRows': output.destinationRows
      };
      validateDisjointWritableViews(id, attributes);
      validateDisjointWritableViews(id, shape);
      validateWritableBuffersDisjointFromReadOnly(
        id,
        {...attributes, ...shape, 'output.barycentricPositions': output.barycentricPositions},
        {'output.transportMass': output.transportMass}
      );
    }
    this.source = source;
    this.destination = destination;
    this.parameters = parameters;
    this.maximumIterations = maximumIterations;
    this.blocks = blocks;
    // Empty columns and caller semantic IDs still belong to this graph, but no dispatch binds them.
    const bindingViews: Record<string, GraphDataView> = {};
    const unboundViews: GraphDataView[] = [];
    for (const [name, view] of Object.entries({...inputs, ...outputs})) {
      if (!view) continue;
      if (
        view.length === 0 ||
        name === 'source.semanticIds' ||
        name === 'destination.semanticIds'
      ) {
        unboundViews.push(view);
      } else {
        bindingViews[name] = view;
      }
    }
    this.bindingViews = bindingViews;
    this.unboundViews = unboundViews;
    this.output = output;
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    validateGraphViewsBelongToGraph(this.id, graph, this.unboundViews);
    validateGraphChunkBindingRanges(graph, this.id, this.bindingViews);
    return createSplatBlockedTransportMorphNodes(
      graph,
      this.id,
      this.source,
      this.destination,
      this.parameters,
      this.maximumIterations,
      this.output,
      this.blocks
    );
  }
}
