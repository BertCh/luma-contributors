// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  createWGSLKernelNode,
  getWGSLFloatLiteral,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {appendCleanupComponents} from '../segmentation-topology-cleanup/segmentation-topology-cleanup-components';
import {
  CLEANUP_PROBABILITY_WGSL,
  GPU_SEGMENTATION_TOPOLOGY_CLEANUP_PARAMETER_LENGTH
} from '../segmentation-topology-cleanup/segmentation-topology-cleanup-parameters';
import type {TiledSegmentationCleanupPlan} from './gpu-tiled-segmentation-topology-cleanup';
import type {SeamTileLayout} from './tile-seam-layout';

const MISSING = '0xffffffffu';
const MINIMUM_NORMAL_PROBABILITY = 2 ** -126;
const read = getWGSLKernelBinding;
const write = (name: string, view: GraphDataView) => read(name, view, 'read_write');

/** Forms valid, four-connected tile regions by instance ID before evaluating seam evidence. @internal */
export function appendTiledCleanupObservations<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  nodes: GPUCommandNode<Parameters>[],
  {id, operation, shape, tiles, probability, parameters}: TiledSegmentationCleanupPlan
) {
  const {grid, cellCount, maximumIterations} = shape;
  const makeWords = (name: string, length = 1) =>
    createTransientView(graph, `${id}-${name}`, 'uint32', length);
  const settingsValidity = makeWords('observation-settings-validity');
  const effectiveSettings = createTransientView(
    graph,
    `${id}-assembled-settings`,
    'float32',
    GPU_SEGMENTATION_TOPOLOGY_CLEANUP_PARAMETER_LENGTH
  );
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-prepare-settings`,
      operation,
      invocationCount: 1,
      bindings: [
        read('settings', parameters),
        write('effectiveSettings', effectiveSettings),
        write('settingsValidity', settingsValidity)
      ],
      declarations: CLEANUP_PROBABILITY_WGSL,
      body: /* wgsl */ `
  let cut = settings[settingsOffset];
  let isZero = (bitcast<u32>(cut) & 0x7fffffffu) == 0u;
  effectiveSettings[effectiveSettingsOffset] = select(cut, ${getWGSLFloatLiteral(MINIMUM_NORMAL_PROBABILITY)}, isZero);
  effectiveSettings[effectiveSettingsOffset + 1u] = settings[settingsOffset + 1u];
  settingsValidity[settingsValidityOffset] = u32(hasValidParameters());`
    })
  );

  const observations = makeWords('observation-mask', cellCount);
  const noData = Math.fround(probability.noDataValue ?? NaN);
  // A subnormal nodata sentinel cannot match an admitted probability.
  const checkNoData =
    noData === 0 || (noData >= MINIMUM_NORMAL_PROBABILITY && noData <= 1)
      ? ` && value != ${getWGSLFloatLiteral(noData)}`
      : '';
  const checkValidity = probability.validity
    ? ' && inputValidity[inputValidityOffset + index] != 0u'
    : '';
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-observation-mask`,
      operation,
      invocationCount: cellCount,
      bindings: [
        read('probabilities', probability.storage.values),
        read('settings', parameters),
        ...(probability.validity ? [read('inputValidity', probability.validity)] : []),
        write('observations', observations)
      ],
      declarations: CLEANUP_PROBABILITY_WGSL,
      body: /* wgsl */ `
  let value = probabilities[probabilitiesOffset + index];
  observations[observationsOffset + index] = u32(hasValidParameters() && isProbability(value)${checkNoData}${checkValidity});`
    })
  );

  const preparedTiles = tiles.map(tile => {
    const {tileIndex, width, height, cleanup} = tile;
    const tileCellCount = width * height;
    const categories = makeWords(`masked-instances-${tileIndex}`, tileCellCount);
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-mask-instances-${tileIndex}`,
        operation,
        invocationCount: tileCellCount,
        bindings: [
          read('observations', observations),
          read('tileValidity', cleanup.validity),
          read('classes', cleanup.classes),
          read('instances', cleanup.instanceIds),
          write('categories', categories)
        ],
        body: /* wgsl */ `${getGlobalCellWGSL(tile, grid.width)}
  let classValue = classes[classesOffset + index];
  let eligible = observations[observationsOffset + cell] != 0u &&
    tileValidity[tileValidityOffset + index] != 0u && classValue != 0u && classValue != ${MISSING};
  categories[categoriesOffset + index] = select(${MISSING}, instances[instancesOffset + index], eligible);`
      })
    );
    const {roots, converged, iterationCount} = appendCleanupComponents(graph, nodes, {
      id: `${id}-masked-components-${tileIndex}`,
      width,
      height,
      connectivity: 4,
      categories,
      enabled: settingsValidity,
      maximumIterations
    });
    const labels = makeWords(`masked-labels-${tileIndex}`, tileCellCount);
    const complete = makeWords(`masked-complete-${tileIndex}`);
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-publish-masked-labels-${tileIndex}`,
        operation,
        invocationCount: tileCellCount,
        bindings: [
          read('roots', roots),
          read('converged', converged),
          read('tileComplete', cleanup.status.complete),
          write('labels', labels),
          write('complete', complete)
        ],
        // Singleton labels on exhaustion prevent an uncertified component from joining two seams.
        body: /* wgsl */ `
  let root = roots[rootsOffset + index];
  let finished = converged[convergedOffset] != 0u;
  labels[labelsOffset + index] = select(select(index, root, finished), ${MISSING}, root == ${MISSING});
  if (index == 0u) { complete[completeOffset] = u32(finished && tileComplete[tileCompleteOffset] != 0u); }`
      })
    );
    return {labels, complete, converged, iterationCount};
  });
  return {observations, effectiveSettings, preparedTiles};
}

/** Maps one tile-core invocation to the corresponding global pixel index. @internal */
export function getGlobalCellWGSL({width, pixelBounds}: SeamTileLayout, gridWidth: number): string {
  const [startColumn, startRow] = pixelBounds;
  return /* wgsl */ `let column = ${startColumn}u + index % ${width}u;
  let row = ${startRow}u + index / ${width}u;
  let cell = row * ${gridWidth}u + column;`;
}
