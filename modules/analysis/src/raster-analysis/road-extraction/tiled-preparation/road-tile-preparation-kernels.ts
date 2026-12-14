// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  GPURasterClosing,
  GPURasterThreshold,
  GPURasterTileCoreExtract
} from '@luma.gl/graph/gpu-raster';
import {captureGraphCommandNodes} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {
  createFillNode,
  createWGSLKernelNode
} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import {IS_FINITE_VALUE_WGSL} from '../../../analysis-core/kernels/wgsl-common';
import {GPURasterReconstruction} from '../../gpu-raster-reconstruction';
import type {GPURoadTilePreparationOutput} from './gpu-road-tile-preparation';
import type {RoadPreparationWindow} from './road-tile-preparation-layout';

const OPERATION = 'GPURoadTilePreparation';

export function getRoadTilePreparationNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  windows: readonly RoadPreparationWindow[],
  thresholds: GraphDataView<'float32'>,
  closingRadius: number,
  maximumIterations: number,
  output: GPURoadTilePreparationOutput
) {
  const scratchId = `${id}-internal`;
  // Four words: usable thresholds, all windows converged, budget exhausted, maximum rounds used.
  const state = createTransientView(graph, `${scratchId}-state`, 'uint32', 4);
  const thresholdWord = (word: number) =>
    graph.createDataView(thresholds.buffer, {
      format: 'float32',
      length: 1,
      byteOffset: thresholds.byteOffset + word * 4
    });
  const lowThresholdView = thresholdWord(0);
  const highThresholdView = thresholdWord(1);
  const initialize = createWGSLKernelNode(graph, {
    id: `${scratchId}-initialize-status`,
    operation: OPERATION,
    invocationCount: 1,
    declarations: IS_FINITE_VALUE_WGSL,
    bindings: [
      {name: 'thresholds', view: thresholds, type: 'f32', access: 'read'},
      {name: 'state', view: state, type: 'u32', access: 'read_write'}
    ],
    body: `let lower = thresholds[thresholdsOffset];
  let upper = thresholds[thresholdsOffset + 1u];
  state[stateOffset] = u32(isFiniteValue(lower) && isFiniteValue(upper) &&
    0.0 <= lower && lower <= upper && upper <= 1.0);
  state[stateOffset + 1u] = 1u;
  state[stateOffset + 2u] = 0u;
  state[stateOffset + 3u] = 0u;`
  });

  const windowNodes = windows.flatMap((window, windowIndex) => {
    const windowId = `${scratchId}-window-${windowIndex}`;
    const {width, height, pixelBounds} = window;
    const length = width * height;
    const plane = (name: string) =>
      createTransientView(graph, `${windowId}-${name}`, 'uint32', length);
    const floatPlane = (name: string) =>
      createTransientView(graph, `${windowId}-${name}`, 'float32', length);
    const domain = plane('domain');
    const marker = floatPlane('marker');
    const constraint = floatPlane('constraint');
    const reconstructed = floatPlane('reconstructed');
    const binary = plane('binary');
    const reconstructionStatus = {
      converged: createTransientView(graph, `${windowId}-converged`, 'uint32', 1),
      iterationCount: createTransientView(graph, `${windowId}-iteration-count`, 'uint32', 1),
      iterationLimitReached: createTransientView(graph, `${windowId}-iteration-limit`, 'uint32', 1)
    };
    const clearNodes = [
      createFillNode(graph, {
        id: `${windowId}-clear-domain`,
        operation: OPERATION,
        view: domain,
        type: 'u32',
        value: '0u'
      }),
      ...(
        [
          ['marker', marker],
          ['constraint', constraint]
        ] as const
      ).map(([name, view]) =>
        createFillNode(graph, {
          id: `${windowId}-clear-${name}`,
          operation: OPERATION,
          view,
          type: 'f32',
          value: '0.0'
        })
      )
    ];
    const gatherNodes = window.tiles.flatMap(tile => {
      const tileId = `${windowId}-tile-${tile.tileIndex}`;
      const tileLength = tile.width * tile.height;
      const tileDomain = createTransientView(graph, `${tileId}-domain`, 'uint32', tileLength);
      const tileWeak = createTransientView(graph, `${tileId}-weak`, 'uint32', tileLength);
      const tileStrong = createTransientView(graph, `${tileId}-strong`, 'uint32', tileLength);
      const thresholdNodes = captureGraphCommandNodes(graph, () => {
        const common = {width: tile.width, height: tile.height, input: tile.input};
        new GPURasterThreshold({
          ...common,
          id: `${tileId}-domain-pass`,
          operation: 'range',
          threshold: [0, 1],
          output: tileDomain
        }).addToGraph(graph);
        new GPURasterThreshold({
          ...common,
          id: `${tileId}-weak-pass`,
          threshold: lowThresholdView,
          output: tileWeak
        }).addToGraph(graph);
        new GPURasterThreshold({
          ...common,
          id: `${tileId}-strong-pass`,
          threshold: highThresholdView,
          output: tileStrong
        }).addToGraph(graph);
      });
      const gather = createWGSLKernelNode(graph, {
        id: `${tileId}-place-core`,
        operation: OPERATION,
        invocationCount: tileLength,
        declarations: `override CORE_WIDTH: u32;
override WINDOW_WIDTH: u32;
override START_COLUMN: u32;
override START_ROW: u32;`,
        constants: {
          CORE_WIDTH: tile.width,
          WINDOW_WIDTH: width,
          START_COLUMN: tile.pixelBounds[0] - pixelBounds[0],
          START_ROW: tile.pixelBounds[1] - pixelBounds[1]
        },
        bindings: [
          {name: 'sourceDomain', view: tileDomain, type: 'u32', access: 'read'},
          {name: 'sourceWeak', view: tileWeak, type: 'u32', access: 'read'},
          {name: 'sourceStrong', view: tileStrong, type: 'u32', access: 'read'},
          {name: 'state', view: state, type: 'u32', access: 'read'},
          {name: 'domain', view: domain, type: 'u32', access: 'read_write'},
          {name: 'constraint', view: constraint, type: 'f32', access: 'read_write'},
          {name: 'marker', view: marker, type: 'f32', access: 'read_write'}
        ],
        body: `let column = START_COLUMN + index % CORE_WIDTH;
  let row = START_ROW + index / CORE_WIDTH;
  let destination = row * WINDOW_WIDTH + column;
  let observed = sourceDomain[sourceDomainOffset + index];
  let weak = observed & state[stateOffset] & sourceWeak[sourceWeakOffset + index];
  domain[domainOffset + destination] = observed;
  constraint[constraintOffset + destination] = f32(weak);
  marker[markerOffset + destination] = f32(weak & sourceStrong[sourceStrongOffset + index]);`
      });
      return [...thresholdNodes, gather];
    });
    const reconstructionNodes = new GPURasterReconstruction({
      id: `${windowId}-reconstruction`,
      // Only row and column distances participate in reconstruction.
      grid: {width, height, affine: [1, 0, 0, 0, -1, 0], pixelInterpretation: 'area'},
      marker,
      mask: constraint,
      method: 'dilation',
      connectivity: 8,
      maximumIterations,
      output: {
        values: reconstructed,
        validity: plane('reconstruction-validity'),
        status: reconstructionStatus
      }
    }).getCommandNodes(graph);
    const publishBinary = createWGSLKernelNode(graph, {
      id: `${windowId}-publish-binary`,
      operation: OPERATION,
      invocationCount: length,
      bindings: [
        {name: 'reconstructed', view: reconstructed, type: 'f32', access: 'read'},
        {name: 'binary', view: binary, type: 'u32', access: 'read_write'}
      ],
      body: 'binary[binaryOffset + index] = u32(reconstructed[reconstructedOffset + index] == 1.0);'
    });
    const accumulateStatus = createWGSLKernelNode(graph, {
      id: `${windowId}-collect-status`,
      operation: OPERATION,
      invocationCount: 1,
      bindings: [
        {name: 'converged', view: reconstructionStatus.converged, type: 'u32', access: 'read'},
        {
          name: 'iterationCount',
          view: reconstructionStatus.iterationCount,
          type: 'u32',
          access: 'read'
        },
        {
          name: 'iterationLimitReached',
          view: reconstructionStatus.iterationLimitReached,
          type: 'u32',
          access: 'read'
        },
        {name: 'state', view: state, type: 'u32', access: 'read_write'}
      ],
      body: `if (state[stateOffset] != 0u) {
    let stable = converged[convergedOffset];
    state[stateOffset + 1u] = state[stateOffset + 1u] & stable;
    state[stateOffset + 2u] = state[stateOffset + 2u] | iterationLimitReached[iterationLimitReachedOffset];
  }
  state[stateOffset + 3u] = max(state[stateOffset + 3u], iterationCount[iterationCountOffset]);`
    });
    const morphologyNodes = captureGraphCommandNodes(graph, () => {
      const hysteresis = binaryBand(`${windowId}-hysteresis`, binary, domain);
      let closed = hysteresis;
      if (closingRadius > 0) {
        const closedValues = plane('closed');
        const closedValidity = plane('closed-validity');
        new GPURasterClosing({
          id: `${windowId}-closing`,
          width,
          height,
          mode: 'binary',
          input: hysteresis,
          radius: closingRadius,
          structuringElement: 'square',
          borderMode: 'clamp',
          noDataPolicy: 'ignore',
          output: closedValues,
          outputValidity: closedValidity
        }).addToGraph(graph);
        closed = binaryBand(`${windowId}-closed-mask`, closedValues, closedValidity);
      }
      for (const tile of window.tiles) {
        const tileId = `${windowId}-tile-${tile.tileIndex}`;
        const destination = output.tiles[tile.tileIndex];
        const common = {
          availablePixelBounds: pixelBounds,
          corePixelBounds: tile.pixelBounds,
          outputValidity: destination.validity
        };
        new GPURasterTileCoreExtract({
          ...common,
          id: `${tileId}-extract-hysteresis`,
          input: hysteresis,
          output: destination.hysteresis
        }).addToGraph(graph);
        new GPURasterTileCoreExtract({
          ...common,
          id: `${tileId}-extract-closed`,
          input: closed,
          output: destination.values
        }).addToGraph(graph);
      }
    });
    return [
      ...clearNodes,
      ...gatherNodes,
      ...reconstructionNodes,
      publishBinary,
      accumulateStatus,
      ...morphologyNodes
    ];
  });
  const {status} = output;
  const publish = createWGSLKernelNode(graph, {
    id: `${scratchId}-publish-status`,
    operation: OPERATION,
    invocationCount: 1,
    bindings: [
      {name: 'state', view: state, type: 'u32', access: 'read'},
      {name: 'complete', view: status.complete, type: 'u32', access: 'read_write'},
      {name: 'validity', view: status.validity, type: 'u32', access: 'read_write'},
      {name: 'converged', view: status.converged, type: 'u32', access: 'read_write'},
      {name: 'iterationCount', view: status.iterationCount, type: 'u32', access: 'read_write'},
      {
        name: 'iterationLimitReached',
        view: status.iterationLimitReached,
        type: 'u32',
        access: 'read_write'
      }
    ],
    body: `let usable = state[stateOffset];
  let stable = usable & state[stateOffset + 1u];
  complete[completeOffset] = stable;
  validity[validityOffset] = usable;
  converged[convergedOffset] = stable;
  iterationCount[iterationCountOffset] = state[stateOffset + 3u];
  iterationLimitReached[iterationLimitReachedOffset] = state[stateOffset + 2u];`
  });
  return [initialize, ...windowNodes, publish];
}

function binaryBand(
  id: string,
  values: GraphDataView<'uint32'>,
  validity: GraphDataView<'uint32'>
) {
  return {id, format: 'uint32', storage: {kind: 'buffer', values}, validity} as const;
}
