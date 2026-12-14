// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUMask} from '@luma.gl/graph/gpu-primitives';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {sliceGraphChunkGroupView} from '../../analysis-core/kernels/graph-chunk-groups';
import {
  validateCapacity,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {GPU_SPLAT_MAXIMUM_VOXEL_SCENE_ROWS} from '../operations/gpu-splat-to-voxel-grid';
import {
  snapshotSplatScene,
  validateSplatScene,
  type GPUSplatScene
} from '../operations/splat-scene';
import {SPLAT_MEASUREMENT_OPERATION} from './splat-measurement-parameters';

/** Bounds page port maps and the two graph staging passes per nonempty page. */
export const SPLAT_MEASUREMENT_MAXIMUM_PAGES = 256;

/** One caller-owned decoded page in the shared measurement frame. */
export type GPUSplatMeasurementPage = {
  scene: GPUSplatScene;
  /**
   * One packed uint32 per scene row. Mark exactly one finest-level occurrence of each splat
   * nonzero across all pages. Mark hierarchy parents and extra halo copies zero. A retained
   * splat reaches every supported grid centre, including across its source page boundary.
   * The page's optional scene.mask further filters the retained rows.
   */
  ownershipMask: GraphDataView<'uint32'>;
};

/** A caller-prepared finest-level frontier stored in resident pages. */
export type GPUSplatMeasurementPagedScene = {
  /**
   * One to 256 pages in one native Cartesian frame. Empty pages are allowed. Total row capacity,
   * including masked rows, sets the density quantization. For packed parity, use an equivalent
   * packed scene with the same total row capacity and combined mask.
   */
  pages: readonly GPUSplatMeasurementPage[];
};

export type SplatMeasurementScenePlan = {
  rowCount: number;
  stagingCommandNodeCount: number;
} & (
  | {kind: 'packed'; scene: GPUSplatScene}
  | {
      kind: 'paged';
      pages: readonly GPUSplatMeasurementPage[];
      populatedPages: readonly GPUSplatMeasurementPage[];
    }
);

export function captureSplatMeasurementScene(
  id: string,
  name: 'scene' | 'comparisonScene',
  input: GPUSplatScene | GPUSplatMeasurementPagedScene
): SplatMeasurementScenePlan {
  validateRequirement(id, input != null && typeof input === 'object', `${name} must be given`);
  if ('positions' in input || !('pages' in input)) {
    const scene = snapshotSplatScene(input);
    const rowCount = validateSplatScene(name === 'scene' ? id : `${id} comparisonScene`, scene);
    validateMaximumCount(id, `${name} row count`, rowCount, GPU_SPLAT_MAXIMUM_VOXEL_SCENE_ROWS);
    return {kind: 'packed', scene, rowCount, stagingCommandNodeCount: 0};
  }

  const {pages} = captureConstructionFields(input, ['pages']);
  validateRequirement(id, Array.isArray(pages), `${name}.pages must be an array`);
  const pageCount = pages.length;
  validateCapacity(id, `${name}.pages count`, pageCount, 1, SPLAT_MEASUREMENT_MAXIMUM_PAGES);
  // Read a fixed number of indexed references before invoking any nested getters.
  const pageReferences = Array.from(
    {length: pageCount},
    (_, pageIndex): GPUSplatMeasurementPage => pages[pageIndex]
  );
  let rowCount = 0;
  const capturedPages = pageReferences.map((page, pageIndex) => {
    const path = `${name}.pages[${pageIndex}]`;
    validateRequirement(id, page != null && typeof page === 'object', `${path} must be a page`);
    const {scene, ownershipMask} = captureConstructionFields(page, ['scene', 'ownershipMask']);
    validateRequirement(
      id,
      scene != null && typeof scene === 'object',
      `${path}.scene must be given as an object`
    );
    const capturedScene = snapshotSplatScene(scene);
    const length = validateSplatScene(`${id} ${path}`, capturedScene);
    validateRequirement(id, ownershipMask != null, `${path}.ownershipMask must be given`);
    validateSinglePackedView(
      ownershipMask,
      ['uint32'],
      {id, contributor: SPLAT_MEASUREMENT_OPERATION},
      `${path}.ownershipMask`
    );
    validateViewLength(id, `${path}.ownershipMask`, ownershipMask, length);
    rowCount += length;
    return {scene: capturedScene, ownershipMask};
  });
  validateMaximumCount(
    id,
    `${name}.pages total row count`,
    rowCount,
    GPU_SPLAT_MAXIMUM_VOXEL_SCENE_ROWS
  );
  const populatedPages = capturedPages.filter(({scene}) => scene.positions.length > 0);
  return {
    kind: 'paged',
    pages: capturedPages,
    rowCount,
    populatedPages,
    stagingCommandNodeCount:
      populatedPages.length > 1
        ? 2 * populatedPages.length
        : Number(populatedPages[0]?.scene.mask !== undefined)
  };
}

/** Largest staged binding. A single populated page stages a mask only when it needs intersection. */
export function getSplatMeasurementStagingByteLength(
  plan: Extract<SplatMeasurementScenePlan, {kind: 'paged'}>
): number {
  return plan.rowCount * (plan.populatedPages.length > 1 ? 16 : 4 * plan.stagingCommandNodeCount);
}

/**
 * The existing voxelizer accepts one packed row domain. Gather on the GPU with storage-only
 * inputs, preserving the exact source words and using the combined masks as eligibility.
 * Each source row has one invocation per staging pass, and disjoint row intervals
 * cover the staging views. The existing global voxel and cube indices own every sample and face.
 */
export function addSplatMeasurementPageNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  nodes: GPUCommandNode<Parameters>[],
  id: string,
  plan: SplatMeasurementScenePlan
): GPUSplatScene {
  if (plan.kind === 'packed') return plan.scene;
  const [firstPage] = plan.populatedPages;
  if (!firstPage) return plan.pages[0].scene;
  if (plan.populatedPages.length === 1) {
    const {scene, ownershipMask} = firstPage;
    if (!scene.mask) return {...scene, mask: ownershipMask};
    const mask = createTransientView(graph, `${id}-mask`, 'uint32', plan.rowCount);
    nodes.push(
      ...new GPUMask({
        id: `${id}-intersect`,
        inputs: [ownershipMask, scene.mask],
        output: mask,
        operation: 'and'
      }).getCommandNodes(graph)
    );
    return {...scene, mask};
  }

  const packed = {
    positions: createTransientView(graph, `${id}-positions`, 'float32x3', plan.rowCount),
    scales: createTransientView(graph, `${id}-scales`, 'float32x3', plan.rowCount),
    rotations: createTransientView(graph, `${id}-rotations`, 'float32x4', plan.rowCount),
    opacities: createTransientView(graph, `${id}-opacities`, 'float32', plan.rowCount),
    mask: createTransientView(graph, `${id}-mask`, 'uint32', plan.rowCount)
  };
  let rowBase = 0;
  for (const [pageIndex, {scene, ownershipMask}] of plan.pages.entries()) {
    const invocationCount = scene.positions.length;
    if (invocationCount === 0) continue;
    const positions = sliceGraphChunkGroupView(graph, packed.positions, rowBase, invocationCount);
    const scales = sliceGraphChunkGroupView(graph, packed.scales, rowBase, invocationCount);
    const rotations = sliceGraphChunkGroupView(graph, packed.rotations, rowBase, invocationCount);
    const mask = sliceGraphChunkGroupView(graph, packed.mask, rowBase, invocationCount);
    const opacities = sliceGraphChunkGroupView(graph, packed.opacities, rowBase, invocationCount);
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-${pageIndex}-geometry`,
        operation: SPLAT_MEASUREMENT_OPERATION,
        invocationCount,
        bindings: [
          getWordBinding('sourcePositions', scene.positions),
          getWordBinding('sourceScales', scene.scales),
          getWordBinding('sourceRotations', scene.rotations),
          getWordBinding('packedPositions', positions, 'read_write'),
          getWordBinding('packedScales', scales, 'read_write'),
          getWordBinding('packedRotations', rotations, 'read_write')
        ],
        body: /* wgsl */ `
          let triple = 3u * index;
          let quaternion = 4u * index;
          packedPositions[packedPositionsOffset + triple] = sourcePositions[sourcePositionsOffset + triple];
          packedPositions[packedPositionsOffset + triple + 1u] = sourcePositions[sourcePositionsOffset + triple + 1u];
          packedPositions[packedPositionsOffset + triple + 2u] = sourcePositions[sourcePositionsOffset + triple + 2u];
          packedScales[packedScalesOffset + triple] = sourceScales[sourceScalesOffset + triple];
          packedScales[packedScalesOffset + triple + 1u] = sourceScales[sourceScalesOffset + triple + 1u];
          packedScales[packedScalesOffset + triple + 2u] = sourceScales[sourceScalesOffset + triple + 2u];
          packedRotations[packedRotationsOffset + quaternion] = sourceRotations[sourceRotationsOffset + quaternion];
          packedRotations[packedRotationsOffset + quaternion + 1u] = sourceRotations[sourceRotationsOffset + quaternion + 1u];
          packedRotations[packedRotationsOffset + quaternion + 2u] = sourceRotations[sourceRotationsOffset + quaternion + 2u];
          packedRotations[packedRotationsOffset + quaternion + 3u] = sourceRotations[sourceRotationsOffset + quaternion + 3u];`
      }),
      createWGSLKernelNode(graph, {
        id: `${id}-${pageIndex}-eligibility`,
        operation: SPLAT_MEASUREMENT_OPERATION,
        invocationCount,
        bindings: [
          getWGSLKernelBinding('ownershipMask', ownershipMask),
          ...(scene.mask ? [getWGSLKernelBinding('sceneMask', scene.mask)] : []),
          getWGSLKernelBinding('packedMask', mask, 'read_write'),
          getWordBinding('sourceOpacities', scene.opacities),
          getWordBinding('packedOpacities', opacities, 'read_write')
        ],
        body: /* wgsl */ `
          let owned = ownershipMask[ownershipMaskOffset + index] != 0u;
          let included = ${scene.mask ? 'sceneMask[sceneMaskOffset + index] != 0u' : 'true'};
          packedMask[packedMaskOffset + index] = select(0u, 1u, owned && included);
          packedOpacities[packedOpacitiesOffset + index] = sourceOpacities[sourceOpacitiesOffset + index];`
      })
    );
    rowBase += invocationCount;
  }
  return packed;
}

function getWordBinding(name: string, view: GraphDataView, access: 'read' | 'read_write' = 'read') {
  // Copy storage words directly, preserving even nonfinite and subnormal encodings.
  return {...getWGSLKernelBinding(name, view, access), type: 'u32' as const};
}
