// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUFeatureConflationParameterValues,
  GPU_FEATURE_CONFLATION_PARAMETER_LENGTH,
  GPU_OBJECT_LINEAGE_NO_ROW,
  GPUFeatureConflation,
  GPUObjectLineage
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {defineOperationRun, type RunBuffer, type RunBuilder} from '../../define-run';
import type {RunGlyph} from '../../interaction';
import {chooseSticky, createPointIndex} from '../../pick';
import {parameters} from './object-lineage.parameters';
import {
  createRingSegments,
  getPolygonPort,
  PolygonBuilder,
  uploadPolygonSet
} from './shared/polygons';

type Footprint = readonly [west: number, south: number, east: number, north: number];
type Point = [number, number];

// A footprint splits and rejoins, as in the real-conflation headless test. A separate
// footprint moves far enough that raising minimumMatchScore can break its lineage.
const SURVEYS: readonly (readonly Footprint[])[] = [
  [
    [2, 5, 8, 8],
    [2, 2.5, 6, 4]
  ],
  [
    [2, 5, 8, 6.5],
    [2, 6.5, 8, 8],
    [2.75, 2.25, 6.75, 3.75]
  ],
  [
    [2, 5, 8, 8],
    [3.5, 2, 7.5, 3.5]
  ]
];
const SURVEY_WIDTH = 10;
const SURVEY_HEIGHT = 10;
const SCENE_WIDTH = SURVEYS.length * SURVEY_WIDTH;
const EVENT_CAPACITY = 32;

function addTransition(
  builder: RunBuilder,
  previous: ReturnType<typeof getPolygonPort>,
  next: ReturnType<typeof getPolygonPort>,
  index: number
) {
  const id = `survey-transition-${index}`;
  const leftCount = previous.featureOffsets.length - 1;
  const rightCount = next.featureOffsets.length - 1;
  const pairCapacity = leftCount * rightCount;
  const uint = (name: string, length = 1) =>
    builder.allocate(`${id}-out-${name}`, 'uint32', length).view;
  const features = (side: string, length: number) => ({
    matchRows: uint(`${side}-matches`, length),
    componentRows: uint(`${side}-components`, length),
    changeClasses: uint(`${side}-changes`, length),
    validity: uint(`${side}-validity`, length)
  });
  const settings = builder.allocate(
    `${id}-parameters`,
    'float32',
    GPU_FEATURE_CONFLATION_PARAMETER_LENGTH
  );
  const conflation = {
    leftRows: uint('left-rows', pairCapacity),
    rightRows: uint('right-rows', pairCapacity),
    scores: builder.allocate(`${id}-out-scores`, 'float32x3', pairCapacity).view,
    distances: builder.allocate(`${id}-out-distances`, 'float32x4', pairCapacity).view,
    left: features('left', leftCount),
    right: features('right', rightCount),
    status: {
      count: uint('count'),
      requiredCount: uint('required-count'),
      overflow: uint('overflow'),
      invalidCount: uint('invalid-count'),
      unresolvedCount: uint('unresolved-count'),
      complete: uint('complete'),
      approximation: uint('approximation'),
      iterationCount: uint('iteration-count'),
      converged: uint('converged'),
      iterationLimitReached: uint('iteration-limit-reached')
    }
  };
  builder.graph.add(
    new GPUFeatureConflation({
      id,
      left: previous,
      right: next,
      parameters: settings.view,
      maximumVerticesPerFeature: 4,
      maximumIterations: 8,
      output: conflation
    })
  );
  return {conflation, parameters: settings.view, settings};
}

async function readUint32(buffer: RunBuffer<'uint32'>) {
  const bytes = await buffer.buffer.readAsync();
  return new Uint32Array(bytes.buffer, bytes.byteOffset, buffer.length);
}

export default defineOperationRun({
  parameters,
  caption:
    'Three synthetic surveys. Colors show object IDs. Lines join observations in split, merge, move or modify events.',
  createInputs({world}) {
    const centers: Point[] = [];
    const indices: number[] = [];
    const owners: number[] = [];
    const outlines: number[] = [];
    const corners: number[] = [];
    const epochs = SURVEYS.map((footprints, epoch) => {
      const x = (coordinate: number) =>
        ((epoch * SURVEY_WIDTH + coordinate) * world.width) / SCENE_WIDTH;
      const y = (coordinate: number) => (coordinate * world.height) / SURVEY_HEIGHT;
      const polygons = new PolygonBuilder();
      const areas: number[] = [];
      const lengths: number[] = [];
      for (const [west, south, east, north] of footprints) {
        polygons.addFeature([
          [
            [west, south],
            [east, south],
            [east, north],
            [west, north]
          ]
        ]);
        areas.push((east - west) * (north - south));
        lengths.push(2 * (east - west + north - south));
        const row = centers.length;
        centers.push([x((west + east) / 2), y((south + north) / 2)]);
        corners.push(x(west), y(south), x(east), y(south), x(east), y(north), x(west), y(north));
        const vertex = row * 4;
        indices.push(vertex, vertex + 1, vertex + 2, vertex, vertex + 2, vertex + 3);
        owners.push(row, row);
      }
      const polygonsForEpoch = polygons.build();
      const displayCorners = corners.slice(-footprints.length * 8);
      outlines.push(
        ...createRingSegments({...polygonsForEpoch, positions: Float32Array.from(displayCorners)})
      );
      return {
        polygons: polygonsForEpoch,
        areas: Float32Array.from(areas),
        lengths: Float32Array.from(lengths)
      };
    });
    return {
      epochs,
      centers,
      indices: Uint32Array.from(indices),
      owners: Uint32Array.from(owners),
      corners: Float32Array.from(corners),
      outlines: Float32Array.from(outlines),
      index: createPointIndex(Float32Array.from(centers.flat())),
      focus: -1
    };
  },
  build(builder, inputs) {
    const geometries = inputs.epochs.map(({polygons}, epoch) =>
      getPolygonPort(uploadPolygonSet(builder, `epoch-${epoch}`, polygons))
    );
    const transitions = geometries
      .slice(1)
      .map((next, index) => addTransition(builder, geometries[index], next, index));
    const epochs = inputs.epochs.map(({areas, lengths}, epoch) => ({
      areas: builder.upload(`epoch-${epoch}-areas`, 'float32', areas).view,
      lengths: builder.upload(`epoch-${epoch}-lengths`, 'float32', lengths).view
    }));
    const observationCount = inputs.centers.length;
    const uint = (name: string, length = 1) => builder.allocate(name, 'uint32', length);
    const objectIds = uint('object-ids', observationCount);
    const count = uint('event-count');
    const source = uint('event-source', EVENT_CAPACITY);
    const destination = uint('event-destination', EVENT_CAPACITY);
    builder.graph.add(
      new GPUObjectLineage({
        epochs,
        transitions,
        output: {
          objectIds: objectIds.view,
          history: {
            objectIds: uint('history-ids', observationCount).view,
            observationRows: uint('history-rows', observationCount).view,
            epochs: uint('history-epochs', observationCount).view,
            geometryMetrics: builder.allocate('history-metrics', 'float32x2', observationCount)
              .view,
            validity: uint('history-validity', observationCount).view
          },
          events: {
            epochs: uint('event-epochs', EVENT_CAPACITY).view,
            eventTypes: uint('event-types', EVENT_CAPACITY).view,
            sourceObservationRows: source.view,
            destinationObservationRows: destination.view,
            confidence: builder.allocate('event-confidence', 'float32', EVENT_CAPACITY).view
          },
          status: {
            count: count.view,
            requiredCount: uint('required-count').view,
            overflow: uint('overflow').view,
            complete: uint('complete').view,
            inputIncomplete: uint('input-incomplete').view,
            invalidCount: uint('invalid-count').view,
            approximation: uint('approximation').view
          }
        }
      })
    );
    return {
      outputs: {
        objectIds,
        count,
        source,
        destination,
        positions: builder.upload('corners', 'float32x2', inputs.corners),
        indices: builder.upload('triangles', 'uint32', inputs.indices),
        owners: builder.upload('triangle-owners', 'uint32', inputs.owners),
        outlines: builder.upload('outlines', 'float32x4', inputs.outlines)
      },
      update({minimumMatchScore, minimumGroupIoU}) {
        const values = getGPUFeatureConflationParameterValues({
          searchDistance: 0,
          minimumMatchScore,
          minimumGroupIoU
        });
        for (const {settings} of transitions) settings.write(values);
      }
    };
  },
  async afterRun({inputs, outputs, upload}) {
    const [count, source, destination] = await Promise.all(
      [outputs.count, outputs.source, outputs.destination].map(readUint32)
    );
    const lines: number[] = [];
    for (let row = 0; row < count[0]; row++) {
      const from = inputs.centers[source[row]];
      const to = inputs.centers[destination[row]];
      if (from && to) lines.push(...from, ...to);
    }
    return lines.length ? upload('event-links', 'float32x4', Float32Array.from(lines)) : null;
  },
  interaction: {
    kind: 'probe',
    hint: 'trace an object',
    rest: [0.5, 0.275],
    resolve(pointer, {inputs, outputs, peek}) {
      const row = chooseSticky(inputs.index, pointer.x, pointer.y, inputs.focus);
      inputs.focus = row;
      if (row < 0) return {};
      const ids = peek(outputs.objectIds);
      const objectId = ids?.[row];
      const glyphs: RunGlyph[] = [{shape: 'crosshair', at: inputs.centers[row]}];
      if (!ids || objectId === undefined || objectId === GPU_OBJECT_LINEAGE_NO_ROW) {
        return {glyphs, readout: ids ? 'Lineage withheld' : 'Reading object ID'};
      }
      let observationCount = 0;
      for (const [observation, id] of ids.entries()) {
        if (id !== objectId) continue;
        observationCount++;
        if (observation !== row) glyphs.push({shape: 'dot', at: inputs.centers[observation]});
      }
      return {
        glyphs,
        spotlight: {at: inputs.centers[row], radius: 0.18},
        readout: `ID ${objectId} · ${observationCount} ${observationCount === 1 ? 'observation' : 'observations'}`
      };
    }
  },
  draw: ({inputs, outputs, extra}) => [
    {layer: 'lines', segments: outputs.outlines, context: true},
    ...(extra ? [{layer: 'lines' as const, segments: extra, radius: 2.5, alpha: 0.8}] : []),
    {
      layer: 'polygons',
      positions: outputs.positions,
      indices: outputs.indices,
      owners: outputs.owners,
      values: outputs.objectIds,
      triangleCount: inputs.owners.length,
      ramp: 'categorical',
      range: [0, inputs.centers.length - 1],
      alpha: 0.82
    },
    {
      layer: 'text',
      context: true,
      labels: SURVEYS.map((_, epoch) => ({
        text: `Survey ${epoch + 1}`,
        at: [(epoch + 0.5) / SURVEYS.length, 0.11],
        space: 'canvas',
        role: 'title'
      }))
    }
  ]
});
