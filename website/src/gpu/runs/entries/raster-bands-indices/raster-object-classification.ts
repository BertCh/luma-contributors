// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {readScikitLearnForestModel} from '@luma-contributors/analysis/dataframe-analysis';
import {
  addRasterObjectClassificationRecipe,
  makeGPURasterBand,
  makeGPURasterMetadata
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import {parameters} from './raster-object-classification.parameters';
import {drawRaster} from './support/bands';
import {getCellAt, getCellBox} from './support/gestures';

const COLUMNS = 6;
const ROWS = 4;
const CELL_COUNT = COLUMNS * ROWS;
const SEGMENT_CAPACITY = 4;
const CLASSES = ['Class 0', 'Class 1'];

// The headless fixture has a one-cell hole, a separating stripe and a masked seed.
const SURFACE_MASK = ['111011', '101011', '111011', '000000'];

function createIllustrativeForest(bandMeanThreshold: number, faceCountThreshold: number) {
  return readScikitLearnForestModel({
    format: 'sklearn-forest',
    version: 1,
    estimator: 'RandomForestClassifier',
    n_features_in: 4,
    classes: CLASSES,
    trees: [
      {
        children_left: [1, 2, -1, -1, -1],
        children_right: [4, 3, -1, -1, -1],
        feature: [1, 3, -2, -2, -2],
        threshold: [bandMeanThreshold, faceCountThreshold, -2, -2, -2],
        missing_go_to_left: [0, 1, 0, 0, 0],
        value: [
          [4, 10],
          [4, 1],
          [4, 0],
          [0, 1],
          [0, 9]
        ]
      }
    ]
  });
}

export default defineOperationRun({
  parameters,
  caption:
    'Classify sparse watershed segments with an illustrative tree and trace the class regions.',
  createInputs({world}) {
    const grid = makeGPURasterMetadata({
      width: COLUMNS,
      height: ROWS,
      cellSize: [world.width / COLUMNS, world.height / ROWS],
      origin: [0, world.height]
    });
    const markers = new Uint32Array(CELL_COUNT);
    markers.set([16777217, 0, 0, 0, 7, 16777216]);
    markers[7] = 99;
    const validity = Uint32Array.from(SURFACE_MASK.join(''), Number);
    const surface = Float32Array.from(validity, (_, cell) => Math.floor(cell / COLUMNS));
    const firstBand = Float32Array.from(validity, (_, cell) => (cell % COLUMNS) + 1);
    const columnMeans = [4, 4, 4, 0, 10, 8];
    const secondBand = Float32Array.from(validity, (_, cell) => columnMeans[cell % COLUMNS]);
    return {grid, columns: COLUMNS, rows: ROWS, markers, validity, surface, firstBand, secondBand};
  },
  build(builder, inputs, values) {
    const {grid} = inputs;
    const surface = builder.upload('surface', 'float32', inputs.surface);
    const validity = builder.upload('surface-validity', 'uint32', inputs.validity);
    const band = (id: string, data: Float32Array) =>
      makeGPURasterBand(builder.upload(id, 'float32', data).view, grid, {id});
    const markers = builder.upload('markers', 'uint32', inputs.markers);
    const model = createIllustrativeForest(values.bandMeanThreshold, values.faceCountThreshold);
    const forestNodes = builder.upload('forest-nodes', 'uint32', model.nodes);
    const labels = builder.allocate('segment-labels', 'uint32', CELL_COUNT);
    const classes = builder.allocate('class-ids', 'uint32', CELL_COUNT);
    const positions = builder.allocate('positions', 'float32x2', 5 * CELL_COUNT);
    const ringOffsets = builder.allocate('ring-offsets', 'uint32', CELL_COUNT + 1);
    const ringCount = builder.allocate('ring-count', 'uint32', 1);
    const polygonCount = builder.allocate('polygon-count', 'uint32', 1);
    const word = (name: string) => builder.allocate(name, 'uint32', 1).view;

    addRasterObjectClassificationRecipe(builder.graph, {
      grid,
      input: makeGPURasterBand(surface.view, grid, {id: 'surface', validity: validity.view}),
      markers: markers.view,
      bands: [band('first-band', inputs.firstBand), band('second-band', inputs.secondBand)],
      forest: {
        model,
        nodes: forestNodes.view,
        trees: builder.upload('forest-trees', 'uint32', model.trees).view,
        leafValues: builder.upload('forest-leaf-values', 'float32', model.leafValues).view,
        parameters: builder.upload('forest-parameters', 'float32', model.parameters).view
      },
      output: {
        segmentLabels: labels.view,
        segmentIds: builder.allocate('segment-ids', 'uint32', SEGMENT_CAPACITY).view,
        features: builder.allocate('features', 'float32', 4 * SEGMENT_CAPACITY).view,
        segmentPredictions: builder.allocate('segment-predictions', 'float32', SEGMENT_CAPACITY)
          .view,
        segmentValidity: builder.allocate('segment-validity', 'uint32', SEGMENT_CAPACITY).view,
        classIds: classes.view,
        validity: builder.allocate('class-validity', 'uint32', CELL_COUNT).view,
        polygons: {
          positions: positions.view,
          polygonOffsets: builder.allocate('polygon-offsets', 'uint32', CELL_COUNT + 1).view,
          ringOffsets: ringOffsets.view,
          polygonClassValue: builder.allocate('polygon-class-values', 'uint32', CELL_COUNT).view,
          polygonArea: builder.allocate('polygon-area', 'float32', CELL_COUNT).view,
          sourceFeatureRows: builder.allocate('source-rows', 'uint32', CELL_COUNT).view,
          status: {
            count: polygonCount.view,
            ringCount: ringCount.view,
            vertexCount: word('vertex-count'),
            requiredCount: word('required-polygon-count'),
            requiredRingCount: word('required-ring-count'),
            requiredVertexCount: word('required-vertex-count'),
            overflow: word('polygon-overflow'),
            complete: word('polygon-complete')
          }
        },
        status: {
          watershed: {converged: word('converged'), iterationLimitReached: word('iteration-limit')},
          segments: {
            count: word('segment-count'),
            requiredCount: word('required-segment-count'),
            overflow: word('segment-overflow')
          },
          classification: {invalidCount: word('invalid-classification-count')},
          complete: word('complete')
        }
      }
    });
    return {
      outputs: {surface, labels, classes, positions, ringOffsets, ringCount, polygonCount},
      update(current) {
        forestNodes.write(
          createIllustrativeForest(current.bandMeanThreshold, current.faceCountThreshold).nodes
        );
      }
    };
  },
  async afterRun({outputs, read, upload}) {
    const [positionBytes, offsetBytes, countBytes] = await Promise.all([
      read(outputs.positions),
      read(outputs.ringOffsets),
      read(outputs.ringCount)
    ]);
    const positions = new Float32Array(
      positionBytes.buffer,
      positionBytes.byteOffset,
      positionBytes.byteLength / 4
    );
    const offsets = new Uint32Array(
      offsetBytes.buffer,
      offsetBytes.byteOffset,
      offsetBytes.byteLength / 4
    );
    const [ringCount] = new Uint32Array(countBytes.buffer, countBytes.byteOffset, 1);
    if (!ringCount) return undefined;

    // The GPU returns closed rings. The line layer needs one row for each consecutive XY pair.
    const segments = new Float32Array(4 * (offsets[ringCount] - ringCount));
    let position = 0;
    for (let ring = 0; ring < ringCount; ring++) {
      for (let vertex = offsets[ring]; vertex + 1 < offsets[ring + 1]; vertex++) {
        segments.set(positions.subarray(2 * vertex, 2 * vertex + 4), position);
        position += 4;
      }
    }
    return upload('region-outlines', 'float32x4', segments);
  },
  interaction: {
    kind: 'probe',
    hint: 'inspect a segment',
    rest: [0.25, 0.125],
    resolve(pointer, {inputs, outputs, world, peek}) {
      const {row, column, index} = getCellAt(inputs, world, pointer);
      const classId = peek(outputs.classes)?.[index];
      const segmentId = peek(outputs.labels)?.[index];
      const polygonCount = peek(outputs.polygonCount)?.[0];
      const classLabel =
        classId === undefined ? 'Reading class' : (CLASSES[classId] ?? 'Unclassified');
      return {
        focus: segmentId ? segmentId : undefined,
        glyphs: [getCellBox(inputs, world, column, row)],
        readout:
          classLabel +
          `${segmentId ? ` · segment ${segmentId}` : ''}` +
          `${polygonCount === undefined ? '' : ` · ${polygonCount} regions`}`
      };
    }
  },
  draw: ({inputs, outputs, extra, extraIsCurrent, interaction}) => [
    drawRaster(inputs, outputs.surface, {context: true, range: [0, ROWS - 1]}),
    drawRaster(inputs, outputs.classes, {ramp: 'categorical', range: [0, 1]}),
    drawRaster(inputs, outputs.labels, {
      highlight: {
        id: typeof interaction.focus === 'number' ? interaction.focus : undefined,
        ids: outputs.labels,
        color: [1, 1, 1, 0.24]
      }
    }),
    ...(extra && extraIsCurrent ? [{layer: 'lines' as const, segments: extra, radius: 1.6}] : [])
  ]
});
