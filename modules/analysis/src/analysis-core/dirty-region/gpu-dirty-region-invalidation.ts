// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) Robert Christie
// SPDX-FileCopyrightText: Copyright (c) Rigi contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPURasterScalarFormat} from '@luma.gl/graph/gpu-raster';
import type {
  GPUCardinalityPort,
  GPUCompletenessStatusPort,
  GPUInvalidStatusPort
} from '../contracts/status';
import {validateWritableImportHandles} from '../counter-random-stream/validate-writable-import-handles';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../kernels/construction-snapshot';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGraphOutputsDisjointFromInputs,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength,
  validateWritableBuffersDisjointFromReadOnly
} from '../kernels/gpu-contributor-utils';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../kernels/graph-chunk-dispatch';
import {validateKernelNamespace} from '../kernels/kernel-namespace';
import {
  createDirtyRegionStageNodes,
  DIRTY_RASTER_GENERATED_NAMES,
  DIRTY_RASTER_PREDECLARED_NAMES
} from './dirty-region-kernels';
import {
  DIRTY_REGION_BOUNDS_WORD_COUNT,
  DIRTY_REGION_CELLS_PER_TILE,
  DIRTY_REGION_ID,
  DIRTY_REGION_PARAMETER_WORD_COUNT,
  GPU_DIRTY_REGION_TILE_SIZE,
  MAXIMUM_DIRTY_REGION_CELL_COUNT,
  MAXIMUM_DIRTY_REGION_STAGE_BINDING_COUNT,
  MAXIMUM_DIRTY_REGION_STAGE_COUNT
} from './dirty-region-parameters';

const NODES_PER_STAGE = 4;
const STATUS_FIELDS = ['complete', 'invalidCount'] as const;
const STAGE_STATUS_FIELDS = ['count'] as const;
const RASTER_FORMATS = ['float32', 'uint32', 'sint32'] as const;

export type GPUDirtyRasterBinding = {
  /** Shader array name, with a generated `<name>Offset` in elements. */
  name: string;
  view: GraphDataView<GPURasterScalarFormat>;
  /** A raster has one value per cell. An auxiliary read holds parameters or lookup entries. */
  kind: 'raster' | 'auxiliary';
  /** Each read-write binding is an imported persistent cache with one value per raster cell. */
  access: 'read' | 'read_write';
};

export type GPUDirtyRasterStage = {
  /** Integer maximum influence in pixels along either axis. Zero is pointwise. */
  radius: number;
  /** Packed external inputs, earlier raster caches, and persistent writable output rasters. */
  bindings: readonly GPUDirtyRasterBinding[];
  /**
   * WGSL declarations defining `fn recomputeDirtyCell(column: u32, row: u32, cellIndex: u32)`.
   * The function reads all necessary halo samples from the bound full rasters and writes only
   * its own cell in each output, including validity when used. It must fully overwrite each
   * result from inputs independent of the previous output value. `RASTER_WIDTH` and `RASTER_HEIGHT`
   * are available as u32 overrides. The function must be deterministic and independent of
   * dispatch coverage, with no barriers or in-place neighbor writes.
   */
  source: string;
};

export type GPUDirtyRegionStageOutput = {
  /** Four uint32 words in half-open column/row order, or four zeros for an empty region. */
  pixelBounds: GraphDataView<'uint32'>;
  /** One uint32 flag per 8×8 tile in row-major order, including partial edge tiles. */
  tileMask: GraphDataView<'uint32'>;
  /** Exact number of tiles intersecting pixelBounds, including those at partial raster edges. */
  status: Pick<GPUCardinalityPort, 'count'>;
};

export type GPUDirtyRegionInvalidationOutput = {
  /** Caller-owned planning outputs in the same order as the stage declarations. */
  stages: readonly GPUDirtyRegionStageOutput[];
  /**
   * `complete` certifies the dirty-region plan for a well-formed edit, including an empty edit.
   * `invalidCount` is one for a reversed rectangle or a firstStage outside the chain, zero otherwise.
   * The certificate concerns the plan. Cache contents depend on the caller's edit and stage contracts.
   */
  status: Required<
    Pick<GPUCompletenessStatusPort & GPUInvalidStatusPort, 'complete' | 'invalidCount'>
  >;
};

export type GPUDirtyRegionInvalidationProps = {
  id?: string;
  /** All stages use one row-major raster grid, in pixel coordinates. */
  width: number;
  height: number;
  /** Five packed uint32 words: [minimum column, minimum row, maximum column, maximum row, firstStage]. */
  parameters: GraphDataView<'uint32'>;
  stages: readonly GPUDirtyRasterStage[];
  output: GPUDirtyRegionInvalidationOutput;
};

function validateWordView(id: string, path: string, view: GraphDataView<'uint32'>, length: number) {
  validateSinglePackedView(view, ['uint32'], `${id} ${path}`, id);
  validateViewLength(id, path, view, length);
}

/** Validate logical ranges after imported writable storage has a unique graph handle. */
function validateForwardCacheReads(id: string, stages: readonly GPUDirtyRasterStage[]) {
  type CacheRange = {path: string; begin: number; end: number};
  const downstreamWrites = new Map<GraphDataView['buffer'], CacheRange[]>();
  for (let stageIndex = stages.length - 1; stageIndex >= 0; stageIndex--) {
    const {bindings} = stages[stageIndex];
    for (const [bindingIndex, {access, view}] of bindings.entries()) {
      if (access !== 'read') continue;
      const end = view.byteOffset + view.length * view.rowByteLength;
      const laterWrite = downstreamWrites
        .get(view.buffer)
        ?.find(range => range.begin < end && view.byteOffset < range.end);
      validateRequirement(
        id,
        laterWrite === undefined,
        `stages[${stageIndex}].bindings[${bindingIndex}].view must not overlap a cache written by later ${laterWrite?.path}`
      );
    }
    for (const [bindingIndex, {access, view}] of bindings.entries()) {
      if (access !== 'read_write') continue;
      const ranges = downstreamWrites.get(view.buffer) ?? [];
      ranges.push({
        path: `stages[${stageIndex}].bindings[${bindingIndex}].view`,
        begin: view.byteOffset,
        end: view.byteOffset + view.length * view.rowByteLength
      });
      downstreamWrites.set(view.buffer, ranges);
    }
  }
}

/**
 * Recomputes a chain of same-grid local raster stages against caller-owned persistent caches.
 * Seed the first submission with the full raster. On later submissions the rectangle must cover
 * every input edit since the caches were last current, and every radius must bound all affected
 * cells in either axis. Stage parameter edits use the full raster at the first affected stage.
 * The raster stage determines no-data, affine-aware numerics and boundary handling. A footprint
 * that reaches across a raster seam or otherwise skips distant cells needs a conservative radius.
 *
 * Compile-time: id, width, height, stage order, radii, WGSL, and view layouts. Per-frame: all view
 * contents. For empty or malformed edits every mask and count is cleared and all caches are kept.
 * Exact pixel rectangles are propagated. Only dispatch rounds them outward to whole tiles.
 */
export class GPUDirtyRegionInvalidation implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  private readonly props;
  private readonly boundViews: Readonly<Record<string, GraphDataView>>;
  private readonly tileColumnCount: number;
  private readonly tileCount: number;

  constructor(inputProps: GPUDirtyRegionInvalidationProps) {
    const common = captureConstructionFields(inputProps, ['id', 'width', 'height', 'parameters']);
    this.id = common.id ?? DIRTY_REGION_ID;
    const {id} = this;
    const {width, height, parameters} = common;
    validateCapacity(id, 'width', width, 1, MAXIMUM_DIRTY_REGION_CELL_COUNT);
    validateCapacity(id, 'height', height, 1, MAXIMUM_DIRTY_REGION_CELL_COUNT);
    const cellCount = width * height;
    validateMaximumCount(id, 'width * height cells', cellCount, MAXIMUM_DIRTY_REGION_CELL_COUNT);
    this.tileColumnCount = Math.ceil(width / GPU_DIRTY_REGION_TILE_SIZE);
    this.tileCount = this.tileColumnCount * Math.ceil(height / GPU_DIRTY_REGION_TILE_SIZE);

    const stagesSource = inputProps.stages;
    const inputOutput = inputProps.output;
    validateRequirement(
      id,
      Boolean(Array.isArray(stagesSource)),
      'stages must be an ordered array'
    );
    validateCapacity(id, 'stages.length', stagesSource.length, 1, MAXIMUM_DIRTY_REGION_STAGE_COUNT);
    const inputStages = stagesSource.slice();
    validateRequirement(
      id,
      Boolean(inputOutput),
      'output must supply the stage outputs and status'
    );
    const outputFields = captureConstructionFields(inputOutput, ['stages', 'status']);
    validateRequirement(
      id,
      Boolean(Array.isArray(outputFields.stages)),
      'output.stages must be an ordered array'
    );
    validateRequirement(
      id,
      outputFields.stages.length === inputStages.length,
      `output.stages.length must equal stages.length (${inputStages.length})`
    );
    const inputStageOutputs = outputFields.stages.slice();
    validateWordView(id, 'parameters', parameters, DIRTY_REGION_PARAMETER_WORD_COUNT);

    validateRequirement(
      id,
      Boolean(outputFields.status),
      'output.status must supply complete and invalidCount'
    );
    const status = captureWritableStatusFields(id, outputFields.status, STATUS_FIELDS);
    validateWordView(id, 'output.status.complete', status.complete, 1);
    validateWordView(id, 'output.status.invalidCount', status.invalidCount, 1);
    const statusViews = {
      'output.status.complete': status.complete,
      'output.status.invalidCount': status.invalidCount
    };
    const planningViews: Record<string, GraphDataView> = {...statusViews};
    const rasterViews: Record<string, GraphDataView> = {};
    const rasterWrites: Record<string, GraphDataView> = {};

    const stages = Array.from(inputStages, (inputStage, stageIndex) => {
      const path = `stages[${stageIndex}]`;
      validateRequirement(id, Boolean(inputStage), `${path} must supply a raster stage`);
      const stage = captureConstructionFields(inputStage, ['radius', 'source', 'bindings']);
      validateCapacity(id, `${path}.radius`, stage.radius, 0, Math.max(width, height));
      validateRequirement(
        id,
        typeof stage.source === 'string' && stage.source.trim().length > 0,
        `${path}.source must supply WGSL for recomputeDirtyCell`
      );
      validateRequirement(
        id,
        Boolean(Array.isArray(stage.bindings)),
        `${path}.bindings must be an array`
      );
      validateCapacity(
        id,
        `${path}.bindings.length`,
        stage.bindings.length,
        1,
        MAXIMUM_DIRTY_REGION_STAGE_BINDING_COUNT
      );
      const reads: Record<string, GraphDataView> = {};
      const writes: Record<string, GraphDataView> = {};
      const bindings = Array.from(stage.bindings.slice(), (inputBinding, bindingIndex) => {
        const bindingPath = `${path}.bindings[${bindingIndex}]`;
        validateRequirement(
          id,
          Boolean(inputBinding),
          `${bindingPath} must supply a raster binding`
        );
        const binding = captureConstructionFields(inputBinding, ['name', 'view', 'kind', 'access']);
        validateRequirement(
          id,
          binding.access === 'read' || binding.access === 'read_write',
          `${bindingPath}.access must be read or read_write`
        );
        validateRequirement(
          id,
          binding.kind === 'raster' || (binding.kind === 'auxiliary' && binding.access === 'read'),
          `${bindingPath}.kind must be raster or a read-only auxiliary`
        );
        validateRequirement(
          id,
          !DIRTY_RASTER_PREDECLARED_NAMES.has(binding.name),
          `${bindingPath}.name must not shadow a generated WGSL builtin (${binding.name})`
        );
        validateSinglePackedView(binding.view, RASTER_FORMATS, `${id} ${bindingPath}.view`, id);
        if (binding.kind === 'raster') {
          validateViewLength(id, `${bindingPath}.view`, binding.view, cellCount);
        } else {
          validateCapacity(id, `${bindingPath}.view.length`, binding.view.length, 1);
        }
        rasterViews[bindingPath] = binding.view;
        if (binding.access === 'read_write') {
          validateRequirement(
            id,
            !binding.view.buffer.transient,
            `${bindingPath}.view must use an imported persistent raster cache`
          );
          writes[bindingPath] = binding.view;
          rasterWrites[bindingPath] = binding.view;
        } else {
          reads[bindingPath] = binding.view;
        }
        return binding;
      });
      validateRequirement(
        id,
        Object.keys(writes).length > 0,
        `${path}.bindings must have at least one read_write raster cache`
      );
      validateKernelNamespace(
        `${id} ${path}.bindings`,
        [{name: 'dirtyBounds'}, ...bindings],
        [],
        [
          'main',
          'INVOCATION_COUNT',
          'WGSL_KERNEL_DISPATCH_X',
          'WGSL_KERNEL_DISPATCH_Y',
          ...DIRTY_RASTER_GENERATED_NAMES
        ]
      );
      validateWritableBuffersDisjointFromReadOnly(id, writes, reads);
      validateDisjointWritableViews(id, writes, {strictAlignedBindings: true});
      return Object.freeze({...stage, bindings: Object.freeze(bindings)});
    });

    const stageOutputs = Array.from(inputStageOutputs, (inputStageOutput, stageIndex) => {
      const path = `output.stages[${stageIndex}]`;
      validateRequirement(id, Boolean(inputStageOutput), `${path} must supply a stage output`);
      const stageOutput = captureConstructionFields(inputStageOutput, [
        'pixelBounds',
        'tileMask',
        'status'
      ]);
      validateRequirement(id, Boolean(stageOutput.status), `${path}.status must supply count`);
      const stageStatus = captureWritableStatusFields(
        id,
        stageOutput.status,
        STAGE_STATUS_FIELDS,
        `${path}.status`
      );
      validateWordView(
        id,
        `${path}.pixelBounds`,
        stageOutput.pixelBounds,
        DIRTY_REGION_BOUNDS_WORD_COUNT
      );
      validateWordView(id, `${path}.tileMask`, stageOutput.tileMask, this.tileCount);
      validateWordView(id, `${path}.status.count`, stageStatus.count, 1);
      planningViews[`${path}.pixelBounds`] = stageOutput.pixelBounds;
      planningViews[`${path}.tileMask`] = stageOutput.tileMask;
      planningViews[`${path}.status.count`] = stageStatus.count;
      return Object.freeze({...stageOutput, status: stageStatus});
    });
    for (const [stageIndex, stageOutput] of stageOutputs.entries()) {
      const path = `output.stages[${stageIndex}]`;
      const previousBounds = stageOutputs[stageIndex - 1]?.pixelBounds;
      const bounds = {[`${path}.pixelBounds`]: stageOutput.pixelBounds};
      const planWrites = {
        ...bounds,
        [`${path}.status.count`]: stageOutput.status.count,
        ...(stageIndex === 0 ? statusViews : {})
      };
      validateDisjointWritableViews(id, planWrites, {strictAlignedBindings: true});
      validateWritableBuffersDisjointFromReadOnly(id, planWrites, {
        [`output.stages[${stageIndex - 1}].pixelBounds`]: previousBounds
      });
      validateWritableBuffersDisjointFromReadOnly(
        id,
        {[`${path}.tileMask`]: stageOutput.tileMask},
        bounds
      );
    }

    validateGraphOutputsDisjointFromInputs(id, planningViews, {parameters, ...rasterViews});
    validateGraphOutputsDisjointFromInputs(id, rasterWrites, {parameters});
    const writableViews = {...planningViews, ...rasterWrites};
    validateDisjointWritableViews(id, writableViews, {separateDispatches: true});
    validateWritableImportHandles(id, writableViews, {parameters, ...rasterViews});
    validateForwardCacheReads(id, stages);
    this.boundViews = Object.freeze({parameters, ...planningViews, ...rasterViews});
    this.estimatedCommandNodeCount = NODES_PER_STAGE * stages.length;
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
    this.props = Object.freeze({
      ...common,
      stages: Object.freeze(stages),
      output: Object.freeze({status, stages: Object.freeze(stageOutputs)})
    });
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props, tileColumnCount, tileCount} = this;
    validateGraphChunkBindingRanges(graph, id, this.boundViews);
    const limits = graph.device.limits;
    validateMaximumCount(
      id,
      'tile workgroup size',
      DIRTY_REGION_CELLS_PER_TILE,
      Math.min(limits.maxComputeWorkgroupSizeX, limits.maxComputeInvocationsPerWorkgroup)
    );
    for (const [stageIndex, stage] of props.stages.entries()) {
      validateMaximumCount(
        id,
        `stages[${stageIndex}].bindings.length with dirty bounds`,
        stage.bindings.length + 1,
        limits.maxStorageBuffersPerShaderStage
      );
    }
    return props.stages.flatMap((stage, stageIndex) =>
      createDirtyRegionStageNodes(graph, {
        id: `${id}-stage-${stageIndex}`,
        width: props.width,
        height: props.height,
        tileColumnCount,
        tileCount,
        stageIndex,
        stageCount: props.stages.length,
        stage,
        parameters: props.parameters,
        previousBounds: props.output.stages[stageIndex - 1]?.pixelBounds,
        output: props.output.stages[stageIndex],
        status: props.output.status
      })
    );
  }
}
