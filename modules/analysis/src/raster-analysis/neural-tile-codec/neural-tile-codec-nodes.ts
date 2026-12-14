// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUReduction} from '@luma.gl/graph/gpu-primitives';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {GPUDenseNetwork} from '../../analysis-core/dense-network/index';
import {GPU_FITTING_MAXIMUM_FOURIER_PHASE} from '../../analysis-core/kernels/gpu-fitting-coordinate-encoder';
import {
  createFillNode,
  createWGSLKernelNode,
  getWGSLFloatLiteral,
  type WGSLKernelBinding,
  type WGSLKernelProps
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {GPURasterNeuralField} from '../neural-field/index';
import {NEURAL_FIELD_MAXIMUM_BATCH_SIZE} from '../neural-field/neural-field-parameters';
import {getNeuralFieldFourierWGSL} from '../neural-field/neural-field-wgsl';
import {getRasterBufferBandNodes} from '../raster-band-utils';
import type {GPURepresentationErrorReport} from '../representation-error/index';
import type {
  GPURasterNeuralTileCodecDecodeProps,
  GPURasterNeuralTileCodecEncodedSlice,
  GPURasterNeuralTileCodecEncodeProps,
  GPURasterNeuralTileCodecRaster
} from './gpu-raster-neural-tile-codec';
import {
  getNeuralCodecWindow,
  getNeuralCodecWindowParameters,
  type NeuralCodecTile,
  type NeuralTileCodecPlan
} from './neural-tile-codec-parameters';
import {
  MODEL_HEADER_WGSL,
  PACK_WEIGHTS_WGSL,
  READ_WEIGHT_WGSL,
  SOURCE_MASK_WGSL,
  TILE_TOPOLOGY_WGSL,
  TILE_WEIGHT_WGSL,
  VALIDATE_TIME_WGSL
} from './neural-tile-codec-wgsl';

const OPERATION = 'GPURasterNeuralTileCodec';
type FloatView = GraphDataView<'float32'>;
type WordView = GraphDataView<'uint32'>;
type FieldControls = Pick<GPURasterNeuralTileCodecDecodeProps, 'denseControls' | 'frequencies'>;
type Window = NeuralCodecTile['halo'];

function read(name: string, view: GraphDataView): WGSLKernelBinding {
  return {name, view, type: view.format === 'float32' ? 'f32' : 'u32', access: 'read'};
}

function write(name: string, view: FloatView | WordView): WGSLKernelBinding {
  return {...read(name, view), access: 'read_write'};
}

function atomicWord(name: string, view: WordView): WGSLKernelBinding {
  return {name, view, type: 'atomic<u32>', access: 'read_write'};
}

function codecNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: Omit<WGSLKernelProps<Parameters>, 'operation'>
) {
  return createWGSLKernelNode(graph, {...props, operation: OPERATION});
}

function initialize<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  view: FloatView | WordView
) {
  return createFillNode(graph, {
    id,
    operation: OPERATION,
    view,
    type: view.format === 'float32' ? 'f32' : 'u32',
    value: view.format === 'float32' ? '0.0' : '0u'
  });
}

function declareWindowGrid<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  tile: NeuralCodecTile,
  window: Window,
  sourceGrid: GPURasterMetadata,
  destinationGrid: GPURasterMetadata,
  tileSize: number
) {
  const values = getNeuralCodecWindowParameters(
    tileSize,
    tile,
    window,
    sourceGrid,
    destinationGrid
  );
  const gridParameters = createTransientView(
    graph,
    `${id}-grid-parameters`,
    'float32',
    values.length
  );
  const node = codecNode(graph, {
    id: `${id}-initialize-grid`,
    variant: 'normalized-tile-affine',
    invocationCount: 1,
    bindings: [write('grid', gridParameters)],
    body: Array.from(
      values,
      (value, index) => `grid[gridOffset + ${index}u] = ${getWGSLFloatLiteral(value)};`
    ).join('\n')
  });
  // The nested neural field uses the packed normalized affine for sampling. The window's parent
  // affine supplies the coordinate frame and its dimensions supply row stride.
  const grid = {...destinationGrid, width: window.width, height: window.height};
  return {grid, gridParameters, node};
}

export function getNeuralCodecEncodeNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: Readonly<GPURasterNeuralTileCodecEncodeProps>,
  plan: NeuralTileCodecPlan,
  report: GPURepresentationErrorReport
): readonly GPUCommandNode<Parameters>[] {
  const {grid, output} = props;
  const {encoded, reconstruction, status} = output;
  const {cellCount, tiles} = plan;
  const canonical = getRasterBufferBandNodes(
    graph,
    `${id}-source`,
    props.band,
    grid,
    'reuse-canonical'
  );
  const bandValues = canonical.band.storage.values;
  const bandValidity = canonical.band.validity!;
  // [maximum iteration count, any limit exit, failed nonempty fits, nonempty fits].
  const summary = createTransientView(graph, `${id}-summary`, 'uint32', 4);
  const nodes: GPUCommandNode<Parameters>[] = [
    ...canonical.nodes,
    initialize(graph, `${id}-reset-fit`, summary),
    codecNode(graph, {
      id: `${id}-encode-validity`,
      variant: 'bit-pack-nodata',
      invocationCount: encoded.validity.length,
      bindings: [
        read('bandValues', bandValues),
        read('bandValidity', bandValidity),
        write('validity', encoded.validity)
      ],
      declarations: IS_FINITE_VALUE_WGSL + 'override CELL_COUNT: u32;',
      constants: {CELL_COUNT: cellCount},
      body: `var word = 0u;
  for (var lane = 0u; lane < 32u; lane++) {
    let cell = index * 32u + lane;
    if (cell < CELL_COUNT && bandValidity[bandValidityOffset + cell] != 0u
        && isFiniteValue(bandValues[bandValuesOffset + cell])) {
      word |= 1u << lane;
    }
  }
  validity[validityOffset + index] = word;`
    })
  ];
  for (const tile of tiles) {
    nodes.push(
      ...getFitTileNodes(graph, `${id}-fit-${tile.index}`, props, plan, tile, bandValues, summary)
    );
  }
  const decoded = getSliceDecodeNodes(
    graph,
    `${id}-round-trip`,
    props,
    plan,
    grid,
    grid,
    props.tileSize,
    props.haloSize ?? 1,
    encoded,
    reconstruction.values,
    reconstruction.validity
  );
  nodes.push(...decoded.nodes, ...report.getCommandNodes(graph));
  nodes.push(
    codecNode(graph, {
      id: `${id}-fit-status`,
      variant: 'aggregate-tile-training-status',
      invocationCount: 1,
      bindings: [
        read('summary', summary),
        write('iterations', status.iterationCount),
        write('limited', status.iterationLimitReached),
        write('invalid', status.invalidCount),
        write('converged', status.converged)
      ],
      body: `let exhausted = summary[summaryOffset + 1u];
  let failures = summary[summaryOffset + 2u];
  iterations[iterationsOffset] = summary[summaryOffset];
  limited[limitedOffset] = exhausted;
  invalid[invalidOffset] = failures;
  converged[convergedOffset] = u32(summary[summaryOffset + 3u] > 0u && failures == 0u && exhausted == 0u);`
    })
  );
  nodes.push(
    codecNode(graph, {
      id: `${id}-encode-status`,
      variant: 'certify-packed-round-trip',
      invocationCount: 1,
      bindings: [
        read('summary', summary),
        read('fault', decoded.fault),
        read('reportComplete', output.error.status.complete),
        read('reportCounts', output.error.global.counts),
        write('complete', status.complete),
        write('approximation', status.approximation)
      ],
      body: `complete[completeOffset] = u32(summary[summaryOffset + 2u] == 0u && fault[faultOffset] == 0u
    && reportComplete[reportCompleteOffset] == 1u
    && reportCounts[reportCountsOffset + 2u] == 0u && reportCounts[reportCountsOffset + 3u] == 0u);
  approximation[approximationOffset] = 1u;`
    })
  );
  return nodes;
}

function getFitTileNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: Readonly<GPURasterNeuralTileCodecEncodeProps>,
  plan: NeuralTileCodecPlan,
  tile: NeuralCodecTile,
  bandValues: GraphDataView,
  summary: WordView
): readonly GPUCommandNode<Parameters>[] {
  const {layout} = plan;
  const sourceGrid = props.grid;
  const {initialWeights, warmStart, output, maximumIterations} = props;
  const {encoded} = output;
  const {halo} = tile;
  const training = declareWindowGrid(graph, id, tile, halo, sourceGrid, sourceGrid, props.tileSize);
  const cellCount = halo.width * halo.height;
  const values = createTransientView(graph, `${id}-values`, 'float32', cellCount);
  const validity = createTransientView(graph, `${id}-validity`, 'uint32', cellCount);
  const hasSamples = createTransientView(graph, `${id}-has-samples`, 'uint32', 1);
  const weights = createTransientView(graph, `${id}-weights`, 'float32', layout.parameterCount);
  const magnitudes = createTransientView(
    graph,
    `${id}-magnitudes`,
    'uint32',
    layout.parameterCount
  );
  const maximum = createTransientView(graph, `${id}-maximum`, 'uint32', 1);
  const status = {
    complete: createTransientView(graph, `${id}-complete`, 'uint32', 1),
    approximation: createTransientView(graph, `${id}-approximation`, 'uint32', 1),
    iterationCount: createTransientView(graph, `${id}-iterations`, 'uint32', 1),
    converged: createTransientView(graph, `${id}-converged`, 'uint32', 1),
    iterationLimitReached: createTransientView(graph, `${id}-limited`, 'uint32', 1),
    invalidCount: createTransientView(graph, `${id}-invalid`, 'uint32', 1)
  };
  const nodes: GPUCommandNode<Parameters>[] = [
    training.node,
    codecNode(graph, {
      id: `${id}-crop`,
      variant: 'gather-clipped-training-halo',
      invocationCount: cellCount,
      bindings: [
        read('bandValues', bandValues),
        read('maskWords', encoded.validity),
        write('values', values),
        write('validity', validity)
      ],
      declarations: `override SOURCE_START: u32; override SOURCE_WIDTH: u32; override WINDOW_WIDTH: u32;`,
      constants: {
        SOURCE_START: halo.row * sourceGrid.width + halo.column,
        SOURCE_WIDTH: sourceGrid.width,
        WINDOW_WIDTH: halo.width
      },
      body: `let cell = SOURCE_START + (index / WINDOW_WIDTH) * SOURCE_WIDTH + index % WINDOW_WIDTH;
  values[valuesOffset + index] = bandValues[bandValuesOffset + cell];
  validity[validityOffset + index] = (maskWords[maskWordsOffset + cell / 32u] >> (cell % 32u)) & 1u;`
    }),
    ...new GPUReduction({
      id: `${id}-has-data`,
      input: validity,
      output: hasSamples,
      operation: 'max'
    }).getCommandNodes(graph)
  ];
  const warmTileIndex = warmStart?.kind === 'previous' ? tile.index : tile.predecessor;
  const warmModels =
    warmStart?.kind === 'previous'
      ? warmStart.models
      : warmStart?.kind === 'neighbor' && warmTileIndex !== undefined
        ? encoded.models
        : undefined;
  let startWeights = initialWeights;
  if (warmModels && warmTileIndex !== undefined) {
    startWeights = createTransientView(graph, `${id}-seed`, 'float32', layout.parameterCount);
    const invalidBytes = createTransientView(
      graph,
      `${id}-invalid-seed-bytes`,
      'uint32',
      layout.parameterCount
    );
    const invalidSeed = createTransientView(graph, `${id}-invalid-seed`, 'uint32', 1);
    const modelStart = warmTileIndex * layout.modelWordsPerTile;
    nodes.push(
      codecNode(graph, {
        id: `${id}-validate-warm-start`,
        variant: 'check-active-warm-start-bytes',
        invocationCount: layout.parameterCount,
        bindings: [read('models', warmModels), write('invalidBytes', invalidBytes)],
        declarations: READ_WEIGHT_WGSL + 'override MODEL_START: u32;',
        constants: {MODEL_START: modelStart},
        body: `invalidBytes[invalidBytesOffset + index] = u32(readSignedWeight(MODEL_START, index) == -128);`
      }),
      ...new GPUReduction({
        id: `${id}-invalid-warm-start`,
        input: invalidBytes,
        output: invalidSeed,
        operation: 'max'
      }).getCommandNodes(graph)
    );
    nodes.push(
      codecNode(graph, {
        id: `${id}-warm-start`,
        variant: 'dequantize-seed-or-use-cold-start',
        invocationCount: layout.parameterCount,
        bindings: [
          read('models', warmModels),
          read('invalidSeed', invalidSeed),
          read('initialWeights', initialWeights),
          write('weights', startWeights)
        ],
        declarations: READ_WEIGHT_WGSL + 'override MODEL_START: u32;',
        constants: {MODEL_START: modelStart},
        body: `let header = models[modelsOffset + MODEL_START];
  var value = initialWeights[initialWeightsOffset + index];
  if (usableModel(header) && invalidSeed[invalidSeedOffset] == 0u) {
    value = restoreWeight(readSignedWeight(MODEL_START, index), bitcast<f32>(header));
  }
  weights[weightsOffset + index] = value;`
      })
    );
  }
  nodes.push(
    ...new GPURasterNeuralField({
      id: `${id}-field`,
      mode: 'fit',
      grid: training.grid,
      gridParameters: training.gridParameters,
      spatialContext: props.spatialContext,
      model: plan.field.model,
      denseControls: props.denseControls,
      frequencies: props.frequencies,
      initialWeights: startWeights,
      adamParameters: props.adamParameters,
      minibatchParameters: props.minibatchParameters,
      maximumIterations,
      batchSize: Math.min(props.batchSize ?? NEURAL_FIELD_MAXIMUM_BATCH_SIZE, cellCount),
      bands: [{id: `${id}-band`, format: 'float32', storage: {kind: 'buffer', values}, validity}],
      output: {
        weights,
        status,
        lossHistory: createTransientView(graph, `${id}-loss`, 'float32', maximumIterations + 1)
      }
    }).getCommandNodes(graph)
  );
  const modelStart = tile.index * layout.modelWordsPerTile;
  nodes.push(
    codecNode(graph, {
      id: `${id}-absolute-weights`,
      variant: 'float-magnitude-words',
      invocationCount: layout.parameterCount,
      bindings: [read('weights', weights), write('magnitudes', magnitudes)],
      body: 'magnitudes[magnitudesOffset + index] = bitcast<u32>(weights[weightsOffset + index]) & 0x7fffffffu;'
    }),
    ...new GPUReduction({
      id: `${id}-maximum-weight`,
      input: magnitudes,
      output: maximum,
      operation: 'max'
    }).getCommandNodes(graph),
    codecNode(graph, {
      id: `${id}-publish-model-header`,
      variant: 'model-magnitude-and-fit-summary',
      invocationCount: 1,
      bindings: [
        read('hasSamples', hasSamples),
        read('fitComplete', status.complete),
        read('maximum', maximum),
        read('iterations', status.iterationCount),
        read('limited', status.iterationLimitReached),
        write('models', encoded.models),
        write('summary', summary)
      ],
      declarations: MODEL_HEADER_WGSL + 'override MODEL_START: u32;',
      constants: {MODEL_START: modelStart},
      body: `let nonempty = hasSamples[hasSamplesOffset] != 0u;
  let largest = maximum[maximumOffset];
  let usable = fitComplete[fitCompleteOffset] == 1u && largest < FAILED_HEADER;
  var header = EMPTY_HEADER;
  if (nonempty) {
    header = select(FAILED_HEADER, select(0u, largest, largest >= 0x00800000u), usable);
    summary[summaryOffset] = max(summary[summaryOffset], iterations[iterationsOffset]);
    summary[summaryOffset + 1u] |= u32(usable && limited[limitedOffset] != 0u);
    summary[summaryOffset + 2u] += u32(!usable);
    summary[summaryOffset + 3u] += 1u;
  }
  models[modelsOffset + MODEL_START] = header;`
    }),
    codecNode(graph, {
      id: `${id}-pack`,
      variant: 'four-signed-weights-per-word',
      invocationCount: layout.modelWordsPerTile - 1,
      bindings: [read('weights', weights), write('models', encoded.models)],
      declarations: MODEL_HEADER_WGSL + 'override MODEL_START: u32; override PARAMETER_COUNT: u32;',
      constants: {MODEL_START: modelStart, PARAMETER_COUNT: layout.parameterCount},
      body: PACK_WEIGHTS_WGSL
    })
  );
  return nodes;
}

function getSliceDecodeNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  controls: FieldControls,
  plan: NeuralTileCodecPlan,
  sourceGrid: GPURasterMetadata,
  destinationGrid: GPURasterMetadata,
  tileSize: number,
  haloSize: number,
  encoded: GPURasterNeuralTileCodecEncodedSlice,
  values: FloatView,
  validity?: WordView
): {nodes: GPUCommandNode<Parameters>[]; fault: WordView} {
  const cellCount = destinationGrid.width * destinationGrid.height;
  // Interleaved weighted mean and accumulated weight. Fixed tile order gives one writer per
  // cell per dispatch and graph dependencies serialize updates between overlapping tiles.
  const blended = createTransientView(graph, `${id}-blend`, 'float32', 2 * cellCount);
  const fault = createTransientView(graph, `${id}-fault`, 'uint32', 1);
  const nodes = [
    initialize(graph, `${id}-reset-blend`, blended),
    initialize(graph, `${id}-reset-fault`, fault)
  ];
  for (const tile of plan.tiles) {
    const window = getNeuralCodecWindow(tile.halo, sourceGrid, destinationGrid);
    if (!window.width || !window.height) continue;
    const tileId = `${id}-tile-${tile.index}`;
    const evaluation = declareWindowGrid(
      graph,
      tileId,
      tile,
      window,
      sourceGrid,
      destinationGrid,
      tileSize
    );
    const {parameterCount, modelWordsPerTile} = plan.layout;
    const modelStart = tile.index * modelWordsPerTile;
    const windowCellCount = window.width * window.height;
    const weights = createTransientView(graph, `${tileId}-weights`, 'float32', parameterCount);
    const predictions = createTransientView(
      graph,
      `${tileId}-predictions`,
      'float32',
      windowCellCount
    );
    const complete = createTransientView(graph, `${tileId}-complete`, 'uint32', 1);
    const coordinates = createTransientView(
      graph,
      `${tileId}-coordinates`,
      'float32',
      2 * windowCellCount
    );
    const features = controls.frequencies
      ? createTransientView(
          graph,
          `${tileId}-features`,
          'float32',
          plan.field.layout.featureCount * windowCellCount
        )
      : coordinates;
    const tileWeights = createTransientView(
      graph,
      `${tileId}-blend-weights`,
      'float32',
      windowCellCount
    );
    const candidates = createTransientView(
      graph,
      `${tileId}-requested-cells`,
      'uint32',
      windowCellCount
    );
    const firstRequested = createTransientView(graph, `${tileId}-first-requested`, 'uint32', 1);
    const windowConstants = {
      WINDOW_COLUMN: window.column,
      WINDOW_ROW: window.row,
      WINDOW_WIDTH: window.width,
      DESTINATION_WIDTH: destinationGrid.width
    };
    nodes.push(
      evaluation.node,
      codecNode(graph, {
        id: `${tileId}-classify`,
        variant: 'classify-requested-halo-cells',
        invocationCount: windowCellCount,
        bindings: [
          read('maskWords', encoded.validity),
          write('tileWeights', tileWeights),
          write('candidates', candidates)
        ],
        declarations: TILE_TOPOLOGY_WGSL + SOURCE_MASK_WGSL + TILE_WEIGHT_WGSL,
        constants: {
          ...windowConstants,
          HALO_SIZE: haloSize,
          SOURCE_WIDTH: sourceGrid.width,
          SOURCE_HEIGHT: sourceGrid.height,
          DESTINATION_HEIGHT: destinationGrid.height,
          CORE_COLUMN: tile.core.column,
          CORE_ROW: tile.core.row,
          CORE_END_COLUMN: tile.core.column + tile.core.width,
          CORE_END_ROW: tile.core.row + tile.core.height
        },
        body: `let cell = tileCell(index);
  var weight = 0.0;
  if (sourceCellIsValid(cell)) {
    let horizontal = tileWeight(cell.x, CORE_COLUMN, CORE_END_COLUMN, SOURCE_WIDTH, DESTINATION_WIDTH);
    let vertical = tileWeight(cell.y, CORE_ROW, CORE_END_ROW, SOURCE_HEIGHT, DESTINATION_HEIGHT);
    weight = horizontal * vertical;
  }
  tileWeights[tileWeightsOffset + index] = weight;
  candidates[candidatesOffset + index] = select(0xffffffffu, index, weight > 0.0);`
      }),
      ...new GPUReduction({
        id: `${tileId}-pick-requested-cell`,
        input: candidates,
        output: firstRequested,
        operation: 'min'
      }).getCommandNodes(graph),
      codecNode(graph, {
        id: `${tileId}-coordinates`,
        variant: 'substitute-requested-coordinate-for-inactive-rows',
        invocationCount: windowCellCount,
        bindings: [
          read('grid', evaluation.gridParameters),
          read('tileWeights', tileWeights),
          read('firstRequested', firstRequested),
          write('coordinates', coordinates)
        ],
        declarations: 'override WINDOW_WIDTH: u32;',
        constants: {WINDOW_WIDTH: window.width},
        body: `let first = firstRequested[firstRequestedOffset];
  var coordinate = vec2<f32>(0.0);
  if (first != 0xffffffffu) {
    let cell = select(first, index, tileWeights[tileWeightsOffset + index] > 0.0);
    let column = f32(cell % WINDOW_WIDTH);
    let row = f32(cell / WINDOW_WIDTH);
    coordinate = vec2<f32>(
      column * grid[gridOffset] + row * grid[gridOffset + 1u] + grid[gridOffset + 2u],
      column * grid[gridOffset + 3u] + row * grid[gridOffset + 4u] + grid[gridOffset + 5u]);
  }
  coordinates[coordinatesOffset + 2u * index] = coordinate.x;
  coordinates[coordinatesOffset + 2u * index + 1u] = coordinate.y;`
      }),
      codecNode(graph, {
        id: `${tileId}-restore`,
        variant: 'unpack-signed-weights',
        invocationCount: parameterCount,
        bindings: [read('models', encoded.models), write('weights', weights)],
        declarations: READ_WEIGHT_WGSL + GET_NAN_WGSL + 'override MODEL_START: u32;',
        constants: {MODEL_START: modelStart},
        body: `let header = models[modelsOffset + MODEL_START];
  var value = 0.0;
  if (usableModel(header)) {
    let signedWeight = readSignedWeight(MODEL_START, index);
    if (signedWeight == -128) { value = getNaN(); }
    else { value = restoreWeight(signedWeight, bitcast<f32>(header)); }
  }
  weights[weightsOffset + index] = value;`
      })
    );
    if (controls.frequencies) {
      nodes.push(
        codecNode(graph, {
          id: `${tileId}-fourier`,
          variant: 'shared-neural-field-fourier-features',
          invocationCount: windowCellCount * plan.field.frequencyCount,
          bindings: [
            read('coordinates', coordinates),
            read('frequencies', controls.frequencies),
            write('features', features)
          ],
          declarations: IS_FINITE_VALUE_WGSL + GET_NAN_WGSL,
          body: getNeuralFieldFourierWGSL(
            plan.field.frequencyCount,
            GPU_FITTING_MAXIMUM_FOURIER_PHASE
          )
        })
      );
    }
    nodes.push(
      ...new GPUDenseNetwork({
        id: `${tileId}-network`,
        rowCount: windowCellCount,
        inputWidth: plan.field.layout.featureCount,
        layers: plan.field.layers,
        inputs: features,
        parameters: weights,
        controls: controls.denseControls,
        output: {predictions, status: {complete}}
      }).getCommandNodes(graph),
      codecNode(graph, {
        id: `${tileId}-blend`,
        variant: 'feather-overlapping-halos',
        invocationCount: predictions.length,
        bindings: [
          read('models', encoded.models),
          read('complete', complete),
          read('predictions', predictions),
          read('tileWeights', tileWeights),
          write('blended', blended),
          atomicWord('fault', fault)
        ],
        declarations: MODEL_HEADER_WGSL + TILE_TOPOLOGY_WGSL + 'override MODEL_START: u32;',
        constants: {...windowConstants, MODEL_START: modelStart},
        body: `let weight = tileWeights[tileWeightsOffset + index];
  if (weight == 0.0) { return; }
  if (!usableModel(models[modelsOffset + MODEL_START]) || complete[completeOffset] != 1u) {
    atomicOr(&fault[faultOffset], 1u);
    return;
  }
  let cell = tileCell(index);
  let entry = blendedOffset + 2u * (cell.y * DESTINATION_WIDTH + cell.x);
  let priorWeight = blended[entry + 1u];
  let totalWeight = priorWeight + weight;
  let value = predictions[predictionsOffset + index];
  if (priorWeight == 0.0) { blended[entry] = value; }
  else if (value != blended[entry]) {
    blended[entry] = blended[entry] * (priorWeight / totalWeight) + value * (weight / totalWeight);
  }
  blended[entry + 1u] = totalWeight;`
      })
    );
  }
  nodes.push(
    codecNode(graph, {
      id: `${id}-raster`,
      variant: 'restore-nodata-on-output-grid',
      invocationCount: cellCount,
      bindings: [
        read('blended', blended),
        read('maskWords', encoded.validity),
        write('values', values),
        ...(validity ? [write('validity', validity)] : []),
        atomicWord('fault', fault)
      ],
      declarations:
        IS_FINITE_VALUE_WGSL + GET_NAN_WGSL + SOURCE_MASK_WGSL + 'override DESTINATION_WIDTH: u32;',
      constants: {
        SOURCE_WIDTH: sourceGrid.width,
        SOURCE_HEIGHT: sourceGrid.height,
        DESTINATION_WIDTH: destinationGrid.width,
        DESTINATION_HEIGHT: destinationGrid.height
      },
      body: `let expected = sourceCellIsValid(vec2<u32>(index % DESTINATION_WIDTH, index / DESTINATION_WIDTH));
  let value = blended[blendedOffset + 2u * index];
  let weight = blended[blendedOffset + 2u * index + 1u];
  let valid = expected && weight > 0.0 && isFiniteValue(value);
  if (expected && !valid) { atomicOr(&fault[faultOffset], 1u); }
  values[valuesOffset + index] = select(getNaN(), value, valid);
  ${validity ? 'validity[validityOffset + index] = u32(valid);' : ''}`
    })
  );
  return {nodes, fault};
}

export function getNeuralCodecDecodeNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: Readonly<GPURasterNeuralTileCodecDecodeProps>,
  plan: NeuralTileCodecPlan,
  destinationGrid: GPURasterMetadata
): readonly GPUCommandNode<Parameters>[] {
  const {grid, encoded, tileSize, haloSize = 1, temporal, output} = props;
  const cellCount = destinationGrid.width * destinationGrid.height;
  const lowerValues = temporal
    ? createTransientView(graph, `${id}-lower-values`, 'float32', cellCount)
    : output.values;
  const lower = getSliceDecodeNodes(
    graph,
    `${id}-lower`,
    props,
    plan,
    grid,
    destinationGrid,
    tileSize,
    haloSize,
    encoded,
    lowerValues,
    temporal ? undefined : output.validity
  );
  const {status} = output;
  if (!temporal) {
    return [
      ...lower.nodes,
      codecNode(graph, {
        id: `${id}-certificate`,
        variant: 'slice-certificate',
        invocationCount: 1,
        bindings: [
          read('fault', lower.fault),
          write('complete', status.complete),
          write('approximation', status.approximation)
        ],
        body: `complete[completeOffset] = u32(fault[faultOffset] == 0u);
  approximation[approximationOffset] = 1u;`
      })
    ];
  }
  const upperValues = createTransientView(graph, `${id}-upper-values`, 'float32', cellCount);
  const upper = getSliceDecodeNodes(
    graph,
    `${id}-upper`,
    props,
    plan,
    grid,
    destinationGrid,
    tileSize,
    haloSize,
    temporal.upper,
    upperValues
  );
  const publicationFault = createTransientView(graph, `${id}-time-fault`, 'uint32', 1);
  return [
    ...lower.nodes,
    ...upper.nodes,
    initialize(graph, `${id}-reset-time-fault`, publicationFault),
    getTemporalPublicationNode(
      graph,
      id,
      temporal.parameters,
      lowerValues,
      upperValues,
      publicationFault,
      output
    ),
    codecNode(graph, {
      id: `${id}-certificate`,
      variant: 'temporal-certificate',
      invocationCount: 1,
      bindings: [
        read('parameters', temporal.parameters),
        read('lowerFault', lower.fault),
        read('upperFault', upper.fault),
        read('publicationFault', publicationFault),
        write('complete', status.complete),
        write('approximation', status.approximation)
      ],
      declarations: IS_FINITE_VALUE_WGSL + VALIDATE_TIME_WGSL,
      body: `let queryTime = parameters[parametersOffset + 2u];
  let atLower = queryTime == parameters[parametersOffset];
  let atUpper = queryTime == parameters[parametersOffset + 1u];
  complete[completeOffset] = u32(timeIntervalIsUsable() && publicationFault[publicationFaultOffset] == 0u
    && (atUpper || lowerFault[lowerFaultOffset] == 0u) && (atLower || upperFault[upperFaultOffset] == 0u));
  approximation[approximationOffset] = 1u;`
    })
  ];
}

function getTemporalPublicationNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  parameters: FloatView,
  lowerValues: FloatView,
  upperValues: FloatView,
  publicationFault: WordView,
  output: GPURasterNeuralTileCodecRaster
) {
  return codecNode(graph, {
    id: `${id}-interpolate`,
    variant: 'linear-time-interpolation',
    invocationCount: output.values.length,
    bindings: [
      read('parameters', parameters),
      read('lowerValues', lowerValues),
      read('upperValues', upperValues),
      write('values', output.values),
      write('validity', output.validity),
      atomicWord('fault', publicationFault)
    ],
    declarations: IS_FINITE_VALUE_WGSL + GET_NAN_WGSL + VALIDATE_TIME_WGSL,
    body: `var value = getNaN();
  if (timeIntervalIsUsable()) {
    let lowerTime = parameters[parametersOffset];
    let upperTime = parameters[parametersOffset + 1u];
    let queryTime = parameters[parametersOffset + 2u];
    let lowerValue = lowerValues[lowerValuesOffset + index];
    let upperValue = upperValues[upperValuesOffset + index];
    if (queryTime == lowerTime) { value = lowerValue; }
    else if (queryTime == upperTime) { value = upperValue; }
    else if (isFiniteValue(lowerValue) && isFiniteValue(upperValue)) {
      let span = upperTime - lowerTime;
      let lowerWeight = (upperTime - queryTime) / span;
      let upperWeight = (queryTime - lowerTime) / span;
      value = lowerValue;
      if (lowerValue != upperValue) {
        value = lowerValue * lowerWeight + upperValue * upperWeight;
      }
      if (!isFiniteValue(value)) { atomicOr(&fault[faultOffset], 1u); }
    }
  }
  let valid = isFiniteValue(value);
  values[valuesOffset + index] = select(getNaN(), value, valid);
  validity[validityOffset + index] = u32(valid);`
  });
}
