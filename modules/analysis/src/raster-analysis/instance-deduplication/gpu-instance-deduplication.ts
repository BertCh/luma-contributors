// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPURasterBand, GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import type {GPUBoundedResultStatusPort} from '../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {validateDisjointWritableViews} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  snapshotRasterBand,
  snapshotRasterGrid,
  validateRasterBandBelongsToGraph
} from '../raster-band-utils';
import {validateRasterStorageBindings} from '../raster-grid/raster-storage-preflight';
import {getInstanceDeduplicationBoxNodes} from './instance-deduplication-boxes';
import {
  MAXIMUM_DEDUPLICATION_BOX_COUNT,
  MAXIMUM_SOFT_DEDUPLICATION_BOX_COUNT,
  MAXIMUM_DEDUPLICATION_TILE_COUNT
} from './instance-deduplication-layout';
import {
  getInstanceDeduplicationMaskNodes,
  planInstanceDeduplicationMasks,
  type InstanceDeduplicationMaskPlan
} from './instance-deduplication-masks';
import {INSTANCE_DEDUPLICATION_PARAMETER_LENGTH} from './instance-deduplication-parameters';

const BOX_STATUS_FIELDS = [
  'count',
  'requiredCount',
  'overflow',
  'complete',
  'invalidCount'
] as const;
const MASK_STATUS_FIELDS = [
  'candidateOverflow',
  'iterationCount',
  'converged',
  'iterationLimitReached',
  'complete',
  'invalidCount'
] as const;

/** Caller-owned compact box result. Only rows below status.count are written. */
export type GPUInstanceDeduplicationBoxOutput = {
  /** Input row indices in selection order. */
  ids: GraphDataView<'uint32'>;
  /** Original hard-NMS or adjusted soft-NMS scores, in the same order as ids. */
  scores: GraphDataView<'float32'>;
  /**
   * complete certifies usable parameters, zero invalid boxes and the untruncated selection.
   * invalidCount counts rejected input boxes. requiredCount counts selected valid boxes before
   * clipping to ids.length. An unusable parameter view produces an empty selection.
   */
  status: Required<Pick<GPUBoundedResultStatusPort, (typeof BOX_STATUS_FIELDS)[number]>>;
};

export type GPUInstanceDeduplicationBoxProps = {
  id?: string;
  mode: 'boxes';
  /** Common, native planar coordinate frame. Defaults to native planar coordinates. */
  spatialContext?: GPUSpatialContext;
  /**
   * Packed [minimumX, minimumY, maximumX, maximumY] rows. Each coordinate is zero or normal
   * float32 with magnitude at most 2^60. Both float32 spans and their product must be normal.
   */
  boxes: GraphDataView<'float32x4'>;
  scores: GraphDataView<'float32'>;
  /** The missing-category sentinel 0xffffffff excludes the row in class-aware mode. */
  classIds: GraphDataView<'uint32'>;
  /** Defaults to false. */
  classAgnostic?: boolean;
  /** Defaults to hard greedy NMS. Linear and Gaussian modes rerank after each decay. */
  suppression?: 'hard' | 'linear' | 'gaussian';
  /** Defaults to the mode's supported maximum. Also bounds the compact output capacity. */
  maximumBoxes?: number;
  /** Packed float32 IoU threshold, minimum soft-NMS score and Gaussian sigma. */
  parameters: GraphDataView<'float32'>;
  output: GPUInstanceDeduplicationBoxOutput;
};

export type GPUInstanceDeduplicationMaskTile = {
  /** Integer placement in the common grid's column and row ordering. */
  columnOffset: number;
  rowOffset: number;
  width: number;
  height: number;
  /** Each live local label identifies one row in [0, instanceCount). Background is 0xffffffff. */
  instanceCount: number;
  /** Uncalibrated uint32 labels, with optional raster no-data and validity. */
  labels: GPURasterBand<'uint32'>;
};

/** Caller-owned mask result with one row per declared input instance, in tile/local-label order. */
export type GPUInstanceDeduplicationMaskOutput = {
  /** Minimum zero-based global input instance row in each component. */
  globalIds: GraphDataView<'uint32'>;
  /** Distinct labeled common-grid cells in the component, repeated for each member. */
  mergedArea: GraphDataView<'uint32'>;
  /**
   * candidateOverflow means pairCapacity discarded qualifying edges. Convergence describes the
   * retained graph. iterationCount includes the no-change round that certifies convergence.
   * complete certifies usable parameters, zero malformed observed labels, no lost qualifying pairs
   * and a fixed point. invalidCount counts malformed observed tile cells.
   */
  status: Required<Pick<GPUBoundedResultStatusPort, (typeof MASK_STATUS_FIELDS)[number]>>;
};

export type GPUInstanceDeduplicationMaskProps = {
  id?: string;
  mode: 'masks';
  /** Shared area-pixel grid. The affine determines axis order and tile georeferencing. */
  grid: GPURasterMetadata;
  tiles: readonly GPUInstanceDeduplicationMaskTile[];
  /** Total declared instances. Defaults to 256. */
  maximumInstances?: number;
  /** Number of qualifying edges retained, in lexicographic global input-row order. */
  pairCapacity: number;
  /** Maximum connected-component rounds. Defaults to 16 and must be in [1, 64]. */
  maximumIterations?: number;
  /** Packed float32 IoU threshold as the first of three parameter words. */
  parameters: GraphDataView<'float32'>;
  output: GPUInstanceDeduplicationMaskOutput;
};

export type GPUInstanceDeduplicationProps =
  | GPUInstanceDeduplicationBoxProps
  | GPUInstanceDeduplicationMaskProps;

export type GPUInstanceDeduplicationOutput =
  | GPUInstanceDeduplicationBoxOutput
  | GPUInstanceDeduplicationMaskOutput;

/** Snapshot a concrete status shape and refuse other requested destinations. */
function snapshotStatus<const Fields extends readonly string[]>(
  id: string,
  status: Record<Fields[number], GraphDataView<'uint32'>>,
  fields: Fields & (number extends Fields['length'] ? never : unknown)
): Readonly<Record<Fields[number], GraphDataView<'uint32'>>> {
  validateRequirement(
    id,
    status !== null && typeof status === 'object',
    'output.status must provide the named result views'
  );
  const captured = captureWritableStatusFields<
    Record<Fields[number], GraphDataView<'uint32'>>,
    Fields
  >(id, status, fields);
  for (const name of fields) {
    validateView(id, `output.status.${name}`, captured[name as Fields[number]], 'uint32', 1);
  }
  return captured;
}

function validateView<Format extends 'float32' | 'float32x4' | 'uint32'>(
  id: string,
  name: string,
  view: GraphDataView<Format>,
  format: Format,
  length?: number
): void {
  validateSinglePackedView(view, [format], {id, contributor: 'GPUInstanceDeduplication'}, name);
  if (length !== undefined) validateViewLength(id, name, view, length);
}

/**
 * Bounded deduplication (reference tier). Hard NMS uses a parallel pairwise bitmask followed by a
 * serial, score-ordered greedy resolve. Soft NMS uses an IoU matrix and a bounded serial rerank.
 * Mask matching uses per-overlap integer counts and deterministic GPU-gated union rounds. Merged areas count the pixel union, including observed parts outside the overlaps.
 *
 * Compile-time: mode, shape, capacities, spatial context or grid/tile placement, class policy,
 * score-decay mode, iteration budget, and which raster metadata and optional validity views exist.
 * Per-frame: all GPU view contents, including the threshold and soft-NMS score parameters.
 */
export class GPUInstanceDeduplication implements GPUCommandNodeProducer {
  readonly id: string;
  readonly props: GPUInstanceDeduplicationProps;
  readonly estimatedCommandNodeCount: number;
  private readonly maskPlan?: InstanceDeduplicationMaskPlan;

  constructor(inputProps: GPUInstanceDeduplicationProps) {
    const shared = captureConstructionFields(inputProps, ['id', 'mode', 'parameters', 'output']);
    const id = shared.id ?? 'instance-deduplication';
    this.id = id;
    validateRequirement(
      id,
      shared.mode === 'boxes' || shared.mode === 'masks',
      "mode must be 'boxes' or 'masks'"
    );
    validateRequirement(
      id,
      shared.output !== null && typeof shared.output === 'object',
      'output must provide caller-owned result views'
    );
    validateView(
      id,
      'parameters',
      shared.parameters,
      'float32',
      INSTANCE_DEDUPLICATION_PARAMETER_LENGTH
    );

    if (shared.mode === 'boxes') {
      const boxes = captureConstructionFields(inputProps as GPUInstanceDeduplicationBoxProps, [
        'boxes',
        'scores',
        'classIds',
        'classAgnostic',
        'suppression',
        'maximumBoxes',
        'spatialContext'
      ]);
      const output = captureConstructionFields(shared.output as GPUInstanceDeduplicationBoxOutput, [
        'ids',
        'scores',
        'status'
      ]);
      const props = Object.freeze({
        ...shared,
        ...boxes,
        mode: 'boxes' as const,
        spatialContext: resolveGPUSpatialContext(id, boxes.spatialContext),
        output: Object.freeze({
          ...output,
          status: snapshotStatus(id, output.status, BOX_STATUS_FIELDS)
        })
      });
      const suppression = props.suppression ?? 'hard';
      validateRequirement(
        id,
        ['hard', 'linear', 'gaussian'].includes(suppression),
        "suppression must be 'hard', 'linear' or 'gaussian'"
      );
      validateRequirement(
        id,
        props.classAgnostic === undefined || typeof props.classAgnostic === 'boolean',
        'classAgnostic must be a boolean'
      );
      const limit =
        suppression === 'hard'
          ? MAXIMUM_DEDUPLICATION_BOX_COUNT
          : MAXIMUM_SOFT_DEDUPLICATION_BOX_COUNT;
      const maximumBoxes = props.maximumBoxes ?? limit;
      validateCapacity(id, 'maximumBoxes', maximumBoxes, 0, limit);
      validateView(id, 'boxes', props.boxes, 'float32x4');
      validateCapacity(id, 'boxes.length', props.boxes.length, 0, maximumBoxes);
      validateView(id, 'scores', props.scores, 'float32', props.boxes.length);
      validateView(id, 'classIds', props.classIds, 'uint32', props.boxes.length);
      validateView(id, 'output.ids', output.ids, 'uint32');
      validateCapacity(id, 'output.ids.length', output.ids.length, 0, maximumBoxes);
      validateView(id, 'output.scores', output.scores, 'float32', output.ids.length);
      this.props = props;
      // A 1,024-row bitonic network has 55 comparator stages plus setup and publication.
      this.estimatedCommandNodeCount = suppression === 'hard' ? 64 : 5;
    } else {
      const masks = captureConstructionFields(inputProps as GPUInstanceDeduplicationMaskProps, [
        'grid',
        'tiles',
        'maximumInstances',
        'pairCapacity',
        'maximumIterations'
      ]);
      const output = captureConstructionFields(
        shared.output as GPUInstanceDeduplicationMaskOutput,
        ['globalIds', 'mergedArea', 'status']
      );
      validateRequirement(
        id,
        Array.isArray(masks.tiles),
        'tiles must be an array of placed label bands'
      );
      const tileCount = masks.tiles.length;
      validateCapacity(id, 'tiles.length', tileCount, 1, MAXIMUM_DEDUPLICATION_TILE_COUNT);
      validateRequirement(
        id,
        masks.grid !== null && typeof masks.grid === 'object' && Array.isArray(masks.grid.affine),
        'grid must have a six-coefficient raster affine'
      );
      const props = Object.freeze({
        ...shared,
        ...masks,
        mode: 'masks' as const,
        grid: snapshotRasterGrid(masks.grid),
        tiles: Object.freeze(
          Array.from({length: tileCount}, (_, index) => {
            const tile = masks.tiles[index];
            validateRequirement(
              id,
              tile !== null && typeof tile === 'object',
              `tiles[${index}] must be a placed label band`
            );
            const captured = captureConstructionFields(tile, [
              'columnOffset',
              'rowOffset',
              'width',
              'height',
              'instanceCount',
              'labels'
            ]);
            validateRequirement(
              id,
              captured.labels?.storage?.kind === 'buffer' ||
                captured.labels?.storage?.kind === 'texture',
              `tiles[${index}].labels.storage.kind must be 'buffer' or 'texture'`
            );
            // The raster helper retains the input format and view identities at runtime.
            return Object.freeze({
              ...captured,
              labels: Object.freeze(snapshotRasterBand(captured.labels)) as GPURasterBand<'uint32'>
            });
          })
        ),
        output: Object.freeze({
          ...output,
          status: snapshotStatus(id, output.status, MASK_STATUS_FIELDS)
        })
      });
      this.maskPlan = planInstanceDeduplicationMasks(id, props);
      validateView(id, 'output.globalIds', output.globalIds, 'uint32', this.maskPlan.instanceCount);
      validateView(
        id,
        'output.mergedArea',
        output.mergedArea,
        'uint32',
        this.maskPlan.instanceCount
      );
      this.props = props;
      // Covers label conversion, overlap and area passes, the published scan and four nodes
      // per declared mask union round (reset, propose, apply and update dispatch).
      this.estimatedCommandNodeCount =
        32 + props.tiles.length * 4 + this.maskPlan.overlaps.length + this.maskPlan.iterations * 4;
    }
    const {inputs, outputs} = getPorts(this.props);
    validateDisjointWritableViews(id, outputs, {strictAlignedBindings: true});
    validateGraphOutputsDisjointFromInputs(id, outputs, inputs);
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props, maskPlan} = this;
    const {inputs, outputs} = getPorts(props);
    const views = [...Object.values(inputs), ...Object.values(outputs)];
    validateGraphViewsBelongToGraph(id, graph, views);
    if (props.mode === 'boxes') {
      const count = props.boxes.length;
      const hard = (props.suppression ?? 'hard') === 'hard';
      validateRasterStorageBindings(graph, id, views, {
        'box pair matrix': count * (hard ? Math.ceil(count / 32) : count) * 4,
        'box order or score state': count * 4,
        'box control': 12
      });
      return getInstanceDeduplicationBoxNodes(graph, id, props);
    }
    if (maskPlan) {
      for (const tile of maskPlan.tiles)
        validateRasterBandBelongsToGraph(id, graph, tile.labels, []);
      const instanceSlots = Math.max(1, maskPlan.instanceCount);
      validateRasterStorageBindings(graph, id, views, {
        'mask atlas': maskPlan.atlasCellCount * 4,
        'largest native label or validity plane':
          Math.max(...maskPlan.tiles.map(tile => tile.cellCount)) * 4,
        'mask instance pairs': instanceSlots ** 2 * 4,
        'mask overlap marginals': instanceSlots * props.tiles.length * 4,
        'mask union roots or proposals': instanceSlots * 4,
        'mask retained pairs': props.pairCapacity * 4,
        'mask round state': 16,
        'mask indirect dispatch slots': 24
      });
      return getInstanceDeduplicationMaskNodes(graph, id, props, maskPlan);
    }
    return [];
  }
}

function getPorts(props: GPUInstanceDeduplicationProps): {
  inputs: Record<string, GraphDataView>;
  outputs: Record<string, GraphDataView>;
} {
  const inputs: Record<string, GraphDataView> = {parameters: props.parameters};
  const outputs: Record<string, GraphDataView> = {};
  if (props.mode === 'boxes') {
    Object.assign(inputs, {boxes: props.boxes, scores: props.scores, classIds: props.classIds});
    Object.assign(outputs, {'output.ids': props.output.ids, 'output.scores': props.output.scores});
  } else {
    for (const [index, tile] of props.tiles.entries()) {
      const prefix = `tiles[${index}].labels`;
      if (tile.labels.storage.kind === 'buffer')
        inputs[`${prefix}.values`] = tile.labels.storage.values;
      if (tile.labels.validity) inputs[`${prefix}.validity`] = tile.labels.validity;
    }
    Object.assign(outputs, {
      'output.globalIds': props.output.globalIds,
      'output.mergedArea': props.output.mergedArea
    });
  }
  for (const [name, view] of Object.entries(props.output.status))
    outputs[`output.status.${name}`] = view;
  return {inputs, outputs};
}
