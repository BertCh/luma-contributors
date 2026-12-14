// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {createStableLexicographicIndexSortNodes} from '../../analysis-core/kernels/stable-lexicographic-index-sort';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {GPUSplatSimplifyKey} from './gpu-splat-simplify';
import {SPLAT_COVARIANCE_WGSL} from './splat-covariance-wgsl';
import type {GPUSplatScene} from './splat-scene';
import {
  getSplatSimplifyColorBinsWGSL,
  getSplatSimplifyNormalKeyWGSL,
  SPLAT_SIMPLIFY_CELL_WGSL
} from './splat-simplify-key-wgsl';
import {
  SPLAT_MERGE_CELL_WGSL,
  SPLAT_MERGE_GRID_WGSL,
  SPLAT_MERGE_POSITION_WGSL,
  SPLAT_MERGE_ROTATION_WGSL
} from './splat-voxel-merge-wgsl';

/** Shared WGSL operation name for simplify nodes. @internal */
export const SPLAT_SIMPLIFY_OPERATION = 'GPUSplatSimplify';

/** Shared parameter accessors and checks for the simplify frame layout. @internal */
export const SPLAT_SIMPLIFY_PARAMETERS_WGSL = /* wgsl */ `
${SPLAT_MERGE_GRID_WGSL}
fn getMaximumMergedScale() -> f32 { return parameters[parametersOffset + 5u]; }
fn areSimplifyParametersValid() -> bool {
  let maximumScale = getMaximumMergedScale();
  return isMergeParametersValid() && isSplatFinite(maximumScale) &&
    maximumScale >= getMergeMinimumScale();
}
`;

/** Reads RGBA from a raw uint32 binding, preserving input bits on the separate copy path. @internal */
export function getSplatSimplifyColorWGSL(packed: boolean): string {
  return /* wgsl */ `
  fn getSimplifyColor(row: u32) -> vec4f {
    ${
      packed
        ? 'return unpack4x8unorm(colors[colorsOffset + row]);'
        : `let offset = colorsOffset + 4u * row;
         return bitcast<vec4f>(vec4u(colors[offset], colors[offset + 1u], colors[offset + 2u], colors[offset + 3u]));`
    }
  }
  fn isSimplifyColorFinite(color: vec4f) -> vec4<bool> {
    return vec4<bool>(isSplatFinite(color.x), isSplatFinite(color.y),
      isSplatFinite(color.z), isSplatFinite(color.w));
  }`;
}

function getAppendKeyWGSL(expression: string, bits: number): string {
  if (bits === 0) return '';
  if (bits === 32) return `high = low; low = ${expression};`;
  return `high = (high << ${bits}u) | (low >> ${32 - bits}u);
    low = (low << ${bits}u) | ${expression};`;
}

/** Produces stable row indices and the two words used to identify each group. @internal */
export function getSplatSimplifyKeyNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: {
    id: string;
    scene: GPUSplatScene;
    groupIds?: GraphDataView<'uint32'>;
    key: GPUSplatSimplifyKey;
    voxelBits: number;
    parameters: GraphDataView<'float32'>;
    diagnostics: GraphDataView<'uint32'>;
  }
) {
  const {id, scene, key, groupIds, voxelBits, parameters, diagnostics} = props;
  const {positions, scales, rotations, opacities, mask} = scene;
  const {voxel, colorLevels, normalLevels, semanticClass} = key;
  const rowCount = positions.length;
  const normalAxisBits = normalLevels === undefined ? 0 : Math.ceil(Math.log2(normalLevels));
  const normalBits = normalLevels === undefined ? 0 : 2 + 2 * normalAxisBits;
  const colorAxisBits = colorLevels === undefined ? 0 : Math.ceil(Math.log2(colorLevels));
  const colorBits = 4 * colorAxisBits;
  const keyBits = groupIds ? 32 : voxelBits + normalBits + colorBits + (semanticClass ? 32 : 0);
  const tagShift = Math.max(0, keyBits - 32);
  const passKey = 2 ** tagShift;
  const maskedKey = 2 * passKey;
  const invalidKey = 3 * passKey;
  const geometry = createTransientView(graph, `${id}-geometry-key`, 'uint32', 3 * rowCount);
  const highKeys = createTransientView(graph, `${id}-high-keys`, 'uint32', rowCount);
  const lowKeys = createTransientView(graph, `${id}-low-keys`, 'uint32', rowCount);
  const indices = createTransientView(graph, `${id}-source-indices`, 'uint32', rowCount);
  const colors = colorLevels === undefined ? undefined : scene.colors!;
  const semanticIds = semanticClass ? scene.semanticIds! : undefined;
  const packedColors = colors?.format === 'unorm8x4';
  const nodes = [
    createWGSLKernelNode(graph, {
      id: `${id}-geometry-keys`,
      operation: SPLAT_SIMPLIFY_OPERATION,
      bindings: [
        getWGSLKernelBinding('positions', positions),
        getWGSLKernelBinding('scales', scales),
        getWGSLKernelBinding('rotations', rotations),
        getWGSLKernelBinding('opacities', opacities),
        getWGSLKernelBinding('parameters', parameters),
        getWGSLKernelBinding('geometry', geometry, 'read_write'),
        ...(mask ? [getWGSLKernelBinding('mask', mask)] : [])
      ],
      invocationCount: rowCount,
      constants: voxel
        ? {COLUMNS: voxel.dimensions[0], ROWS: voxel.dimensions[1], LAYERS: voxel.dimensions[2]}
        : undefined,
      declarations: /* wgsl */ `
        ${SPLAT_COVARIANCE_WGSL}
        ${SPLAT_SIMPLIFY_PARAMETERS_WGSL}
        ${SPLAT_MERGE_POSITION_WGSL}
        ${SPLAT_MERGE_ROTATION_WGSL}
        ${
          voxel
            ? `
          override COLUMNS: u32;
          override ROWS: u32;
          override LAYERS: u32;
          ${SPLAT_MERGE_CELL_WGSL}
          ${SPLAT_SIMPLIFY_CELL_WGSL}`
            : ''
        }
        ${normalLevels === undefined ? '' : getSplatSimplifyNormalKeyWGSL(normalLevels, normalAxisBits)}
        fn getSimplifyGeometry(row: u32) -> vec3u {
          ${mask ? 'if (mask[maskOffset + row] == 0u) { return vec3u(0u, 0u, 2u); }' : ''}
          let position = getMergePosition(row);
          let scale = getMergeScale(row);
          let rotation = getMergeRotation(row);
          if (!isSplatRowValid(position, scale, rotation, opacities[opacitiesOffset + row])) {
            return vec3u(0u, 0u, 3u);
          }
          if (!areSimplifyParametersValid()) { return vec3u(0u, 0u, 1u); }
          var low = 0u;
          var high = 0u;
          ${
            voxel
              ? `
            let origin = getMergeOrigin();
            let cellSize = getMergeCellSize();
            let extent = vec3u(COLUMNS, ROWS, LAYERS);
            let coordinate = vec3u(
              getSimplifyCellCoordinate(position.x, origin.x, cellSize, COLUMNS),
              getSimplifyCellCoordinate(position.y, origin.y, cellSize, ROWS),
              getSimplifyCellCoordinate(position.z, origin.z, cellSize, LAYERS));
            if (any(coordinate >= extent)) { return vec3u(0u, 0u, 1u); }
            low = getMergeCellKey(coordinate);`
              : ''
          }
          ${getAppendKeyWGSL('getSimplifyNormalKey(scale, rotation)', normalBits)}
          return vec3u(low, high, 0u);
        }`,
      body: /* wgsl */ `
        let keyWords = getSimplifyGeometry(index);
        let offset = geometryOffset + 3u * index;
        geometry[offset] = keyWords.x;
        geometry[offset + 1u] = keyWords.y;
        geometry[offset + 2u] = keyWords.z;`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-combine-keys`,
      operation: SPLAT_SIMPLIFY_OPERATION,
      bindings: [
        getWGSLKernelBinding('geometry', geometry),
        getWGSLKernelBinding('indices', indices, 'read_write'),
        getWGSLKernelBinding('highKeys', highKeys, 'read_write'),
        getWGSLKernelBinding('lowKeys', lowKeys, 'read_write'),
        ...(groupIds ? [getWGSLKernelBinding('groupIds', groupIds)] : []),
        ...(semanticIds ? [getWGSLKernelBinding('semanticIds', semanticIds)] : []),
        ...(colors
          ? [
              {name: 'colors', view: colors, type: 'u32' as const, access: 'read' as const},
              getWGSLKernelBinding('diagnostics', diagnostics, 'atomic')
            ]
          : [])
      ],
      invocationCount: rowCount,
      declarations: colors
        ? SPLAT_COVARIANCE_WGSL +
          getSplatSimplifyColorWGSL(packedColors) +
          getSplatSimplifyColorBinsWGSL(colorLevels!, packedColors)
        : undefined,
      body: /* wgsl */ `
        let offset = geometryOffset + 3u * index;
        var classification = geometry[offset + 2u];
        var high = geometry[offset + 1u];
        var low = geometry[offset];
        indices[indicesOffset + index] = index;
        if (classification == 0u) {
          ${
            groupIds
              ? `low = groupIds[groupIdsOffset + index];
              if (low == 0xffffffffu) { classification = 1u; }`
              : `
              ${
                colors
                  ? `
                let color = getSimplifyColor(index);
                if (all(isSimplifyColorFinite(color))) {
                  let bins = getSimplifyColorBins(${packedColors ? 'index' : 'color'});
                  let colorKey = (bins.x << ${3 * colorAxisBits}u) | (bins.y << ${2 * colorAxisBits}u) |
                    (bins.z << ${colorAxisBits}u) | bins.w;
                  ${getAppendKeyWGSL('colorKey', colorBits)}
                } else {
                  classification = 1u;
                  atomicOr(&diagnostics[diagnosticsOffset + 1u], 1u);
                }`
                  : ''
              }
              ${semanticIds ? getAppendKeyWGSL('semanticIds[semanticIdsOffset + index]', 32) : ''}
              `
          }
        }
        highKeys[highKeysOffset + index] = select(high, classification << ${tagShift}u, classification != 0u);
        lowKeys[lowKeysOffset + index] = select(low, 0u, classification != 0u);`
    })
  ];
  const sort = createStableLexicographicIndexSortNodes(graph, {
    id: `${id}-key-order`,
    operation: SPLAT_SIMPLIFY_OPERATION,
    indices,
    indicesAreIdentity: true,
    keys: [
      {view: highKeys, keyBits: tagShift + 2},
      {view: lowKeys, keyBits: Math.max(1, Math.min(keyBits, 32))}
    ]
  });
  nodes.push(...sort.nodes);
  return {
    nodes,
    highKeys,
    lowKeys,
    sortedHighKeys: sort.sortedPrimaryKeys,
    sortedRows: sort.sortedIndices,
    passKey,
    maskedKey,
    invalidKey
  };
}
