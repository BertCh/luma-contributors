// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPURadiositySolveParameterValues,
  getGPUViewFactorHitsParameterValues,
  GPURadiositySolve,
  GPUViewFactorHits,
  makeGPURasterBand,
  makeGPURasterMetadata
} from '@luma-contributors/analysis/raster-analysis';
import type {Buffer, Device} from '@luma.gl/core';
import {createTransientView, type GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {
  assertWebGPU,
  createEmptyStorageBuffer,
  createStorageBuffer,
  GraphRunner,
  importBufferView
} from '../../../demos/kit';
import {defineOperationRun, type RunBuffer, type RunSceneContext} from '../../define-run';
import {chooseSticky, createPointIndex, getRasterCellCenter} from '../../pick';
import {addKernelPass} from '../geometry-construction-overlay/shared/kernel';
import {drawRaster} from './support/bands';
import {parameters} from './view-factor-radiosity.parameters';

const COLUMNS = 15;
const ROWS = 9;
const ELEMENTS_PER_CELL = 3;
const SAMPLES_PER_ELEMENT = 48;
const DEFAULT_COLUMN = 6;
const DEFAULT_ROW = 4;

function createCanyonInputs(aspect: number) {
  const bounds = [0, 0, aspect, 1] as const;
  // Widen the headless fixture's narrow, deep canyon so light can spread across its floor.
  const elevations = Float32Array.from({length: COLUMNS * ROWS}, (_, cell) => {
    const column = cell % COLUMNS;
    const row = Math.floor(cell / COLUMNS);
    return column < 6 || column >= (row < DEFAULT_ROW ? 10 : 9) ? 5 : 0;
  });
  const centers = Float32Array.from({length: 2 * elevations.length}, (_, coordinate) => {
    const cell = Math.floor(coordinate / 2);
    return getRasterCellCenter(COLUMNS, ROWS, bounds, cell % COLUMNS, Math.floor(cell / COLUMNS))[
      coordinate % 2
    ];
  });
  const grid = makeGPURasterMetadata({
    width: COLUMNS,
    height: ROWS,
    cellSize: [(aspect * ROWS) / COLUMNS, 1],
    origin: [0, ROWS],
    rowDirection: 'south'
  });
  return {
    grid,
    elevations,
    centers,
    index: createPointIndex(centers),
    emitter: DEFAULT_ROW * COLUMNS + DEFAULT_COLUMN
  };
}

async function prepareVisibility(
  device: Device,
  {grid, elevations}: ReturnType<typeof createCanyonInputs>,
  seed: number
) {
  const elementCount = elevations.length * ELEMENTS_PER_CELL;
  const capacity = elementCount * SAMPLES_PER_ELEMENT;
  const buffers: Buffer[] = [];
  const destroy = () => {
    for (const buffer of buffers) buffer.destroy();
  };
  try {
    const allocate = (length: number) => {
      const buffer = createEmptyStorageBuffer(device, length);
      buffers.push(buffer);
      return buffer;
    };
    const offsets = allocate(elementCount + 1);
    const targets = allocate(capacity);
    const weights = allocate(capacity);
    const validity = allocate(elementCount);
    const complete = allocate(1);
    const importHits = (graph: GPUCommandGraph<void>) => ({
      offsets: importBufferView(graph, 'hit-offsets', offsets, 'uint32', elementCount + 1),
      targets: importBufferView(graph, 'hit-targets', targets, 'uint32', capacity),
      weights: importBufferView(graph, 'hit-weights', weights, 'float32', capacity),
      validity: importBufferView(graph, 'hit-validity', validity, 'uint32', elementCount),
      status: {complete: importBufferView(graph, 'hit-complete', complete, 'uint32', 1)}
    });
    const elevationBuffer = createStorageBuffer(device, elevations);
    buffers.push(elevationBuffer);
    const parameterWords = getGPUViewFactorHitsParameterValues(grid, {seed});
    const parameterBuffer = createStorageBuffer(device, parameterWords);
    try {
      const importElevation = (graph: GPUCommandGraph<void>): RunBuffer<'float32'> => ({
        id: 'elevation',
        format: 'float32',
        length: elevations.length,
        buffer: elevationBuffer,
        view: importBufferView(graph, 'elevation', elevationBuffer, 'float32', elevations.length),
        write: values => elevationBuffer.write(values)
      });
      const runner = await GraphRunner.create(device, 'radiosity-visibility', graph => {
        const hits = importHits(graph);
        const elementValues = (name: string) =>
          createTransientView(graph, name, 'float32', elementCount);
        const status = (name: string) => createTransientView(graph, name, 'uint32', 1);
        graph.add(
          new GPUViewFactorHits({
            grid,
            elevation: makeGPURasterBand(importElevation(graph).view, grid),
            parameters: importBufferView(
              graph,
              'hit-parameters',
              parameterBuffer,
              'uint32',
              parameterWords.length
            ),
            samplesPerElement: SAMPLES_PER_ELEMENT,
            maximumVisibilityBytes: 8 * capacity,
            output: {
              ...hits,
              area: elementValues('area'),
              skyFraction: elementValues('sky-fraction'),
              belowHorizonEscapeFraction: elementValues('below-horizon-escape-fraction'),
              rowSum: elementValues('row-sum'),
              reciprocityError: elementValues('reciprocity-error'),
              status: {
                ...hits.status,
                count: status('hit-count'),
                requiredCount: status('hit-required-count'),
                overflow: status('hit-overflow'),
                invalidCount: status('hit-invalid-count'),
                unresolvedCount: status('hit-unresolved-count'),
                approximation: status('hit-approximation')
              }
            }
          })
        );
      });
      try {
        runner.run();
      } finally {
        runner.destroy();
      }
      return {importElevation, importHits, destroy};
    } finally {
      parameterBuffer.destroy();
    }
  } catch (error) {
    destroy();
    throw error;
  }
}

function createSolveScene(
  canyon: ReturnType<typeof createCanyonInputs>,
  visibility: Awaited<ReturnType<typeof prepareVisibility>>
) {
  return defineOperationRun({
    parameters,
    rebuildOn: ['maximumIterations'],
    buildCache: 5,
    createInputs: () => canyon,
    build(builder, inputs, {maximumIterations}) {
      const cellCount = inputs.elevations.length;
      const elementCount = cellCount * ELEMENTS_PER_CELL;
      const elevation = visibility.importElevation(builder.graph);
      const status = (name: string) => builder.allocate(name, 'uint32', 1).view;

      const emission = builder.allocate('emission', 'float32', elementCount);
      const reflectance = builder.allocate('reflectance', 'float32', elementCount);
      const radiosity = builder.allocate('radiosity', 'float32', elementCount);
      const tolerance = builder.upload(
        'solve-parameters',
        'float32',
        getGPURadiositySolveParameterValues(0.0001)
      );
      builder.graph.add(
        new GPURadiositySolve({
          hits: visibility.importHits(builder.graph),
          emission: emission.view,
          reflectance: reflectance.view,
          maximumIterations,
          parameters: tolerance.view,
          output: {
            radiosity: radiosity.view,
            validity: builder.allocate('solve-validity', 'uint32', elementCount).view,
            residual: builder.allocate('residual', 'float32', 1).view,
            status: {
              invalidCount: status('solve-invalid-count'),
              iterationCount: status('iteration-count'),
              converged: status('converged'),
              iterationLimitReached: status('iteration-limit-reached'),
              complete: status('solve-complete'),
              approximation: status('solve-approximation'),
              inputIncomplete: status('input-incomplete')
            }
          }
        })
      );

      const tops = builder.allocate('top-radiosity', 'float32', cellCount);
      addKernelPass(builder, {
        id: 'draw-top-radiosity',
        invocationCount: cellCount,
        bindings: [
          {name: 'radiosity', buffer: radiosity, access: 'read'},
          {name: 'tops', buffer: tops, access: 'read_write'}
        ],
        body: `tops[topsOffset + index] = radiosity[radiosityOffset + ${ELEMENTS_PER_CELL}u * index];`
      });
      const emissionValues = new Float32Array(elementCount);
      const reflectanceValues = new Float32Array(elementCount);
      return {
        outputs: {elevation, tops},
        update({reflectance: value}) {
          const sourceColumn = inputs.emitter % COLUMNS;
          const sourceRow = Math.floor(inputs.emitter / COLUMNS);
          for (let cell = 0; cell < cellCount; cell++) {
            const distanceSquared =
              ((cell % COLUMNS) - sourceColumn) ** 2 +
              (Math.floor(cell / COLUMNS) - sourceRow) ** 2;
            const firstElement = cell * ELEMENTS_PER_CELL;
            emissionValues.fill(
              Math.exp(-distanceSquared / 1.5),
              firstElement,
              firstElement + ELEMENTS_PER_CELL
            );
          }
          emission.write(emissionValues);
          reflectance.write(reflectanceValues.fill(value));
        }
      };
    },
    interaction: {
      kind: 'place',
      hint: 'move the emitter',
      rest: [(DEFAULT_COLUMN + 0.5) / COLUMNS, (DEFAULT_ROW + 0.5) / ROWS],
      resolve(pointer, {inputs, outputs, peek}) {
        const cell = chooseSticky(inputs.index, pointer.x, pointer.y, inputs.emitter);
        const changed = cell !== inputs.emitter;
        inputs.emitter = cell;
        const radiosity = peek(outputs.tops)?.[cell];
        return {
          rerun: changed,
          glyphs: [
            {shape: 'crosshair', at: [inputs.centers[2 * cell], inputs.centers[2 * cell + 1]]}
          ],
          readout:
            radiosity !== undefined && Number.isFinite(radiosity)
              ? `radiosity ${radiosity.toFixed(2)}`
              : 'emitter'
        };
      }
    },
    draw: ({outputs}) => [
      drawRaster({columns: COLUMNS, rows: ROWS}, outputs.elevation, {context: true, range: [0, 5]}),
      drawRaster({columns: COLUMNS, rows: ROWS}, outputs.tops, {range: [0, 0.75], smoothing: true})
    ]
  });
}

async function runRadiosity(context: RunSceneContext) {
  assertWebGPU(context.device);
  const canyon = createCanyonInputs(context.width / context.height);
  context.reportStartupStage?.('build');
  // All solver builds for this scene share the visibility generated from its canyon and seed.
  const visibility = await prepareVisibility(context.device, canyon, context.seed);
  try {
    const scene = await createSolveScene(canyon, visibility)(context);
    return {
      ...scene,
      destroy() {
        try {
          scene.destroy();
        } finally {
          visibility.destroy();
        }
      }
    };
  } catch (error) {
    visibility.destroy();
    throw error;
  }
}

export default Object.assign(runRadiosity, {parameters});
