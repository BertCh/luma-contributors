// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUSplatMeasurementParameterValues,
  GPUSplatMeasurement,
  GPU_SPLAT_MEASUREMENT_PARAMETER_LENGTH
} from '@luma-contributors/analysis/splat-analysis';
import {defineOperationRun} from '../../define-run';
import {addSplatDisplayKernel, DISPLAY_NO_DATA, formatFloat} from './_lib/display';
import {allocateSplatStatus} from './_lib/graph';
import {parameters} from './splat-measurement.parameters';

const GRID = {origin: [-16, -10, -7.5], cellSize: 1, dimensions: [32, 20, 15]} as const;
const [COLUMNS, ROWS, LAYERS] = GRID.dimensions;
const SLICE = 7;
const CELL_COUNT = COLUMNS * ROWS * LAYERS;
const CENTRES = [-3, -0.5, 0, 3, 0.5, 0] as const;
const REST = [0.5, 0.5] as const;
const RING_SEGMENT_COUNT = 64;

export default defineOperationRun({
  parameters,
  caption:
    'Signed distance in metres on a synthetic z = 0 slice. Negative values are inside. The ring radius shows the probe’s 3D distance to the sampled surface.',
  createInputs({world}) {
    return {
      world,
      probe: [world.width * REST[0], world.height * (1 - REST[1])] as [number, number]
    };
  },
  build(builder, {world, probe}) {
    const metresToWorldX = world.width / (COLUMNS * GRID.cellSize);
    const metresToWorldY = world.height / (ROWS * GRID.cellSize);
    // As in the GPU fixture, upload packed decoded Gaussians and query the same grid as the field.
    const scene = {
      positions: builder.upload('centres', 'float32x3', Float32Array.from(CENTRES)).view,
      scales: builder.upload('scales', 'float32x3', Float32Array.of(3.2, 2.3, 1.7, 2.8, 2.5, 2.1))
        .view,
      rotations: builder.upload('rotations', 'float32x4', Float32Array.of(1, 0, 0, 0, 1, 0, 0, 0))
        .view,
      opacities: builder.upload('opacities', 'float32', Float32Array.of(0.85, 0.78)).view
    };
    const settings = builder.allocate(
      'settings',
      'float32',
      GPU_SPLAT_MEASUREMENT_PARAMETER_LENGTH
    );
    const query = builder.allocate('query', 'float32x3', 1);
    const queryDistance = builder.allocate('query-distance', 'float32', 1);
    const queryValidity = builder.allocate('query-validity', 'uint32', 1);
    const surfaceArea = builder.allocate('surface-area', 'float32', 1);
    const field = builder.allocate('signed-distance', 'float32', CELL_COUNT);
    const validity = builder.allocate('field-validity', 'uint32', CELL_COUNT);
    const status = allocateSplatStatus(builder, 'measurement', [
      'invalidCount',
      'candidateOverflow',
      'unresolvedCount',
      'approximation',
      'complete'
    ]);
    builder.graph.add(
      new GPUSplatMeasurement({
        scene,
        grid: GRID,
        parameters: settings.view,
        maximumTriangles: 4096,
        queries: {kind: 'point', positions: query.view},
        output: {
          surfaceArea: surfaceArea.view,
          queries: {distance: queryDistance.view, validity: queryValidity.view},
          signedDistanceField: {distance: field.view, validity: validity.view},
          status: status.views
        }
      })
    );
    const slice = builder.allocate('distance-slice', 'float32', COLUMNS * ROWS);
    // Select z = 0 and put the northmost voxel row first for the raster renderer.
    addSplatDisplayKernel(builder, {
      id: 'measurement-slice',
      count: slice.length,
      bindings: {
        field: {buffer: field, type: 'f32', access: 'read'},
        validity: {buffer: validity, type: 'u32', access: 'read'},
        display: {buffer: slice, type: 'f32', access: 'read_write'}
      },
      body: `let voxel = index % ${COLUMNS}u + ${COLUMNS}u * (${ROWS - 1 + ROWS * SLICE}u - index / ${COLUMNS}u);
display[displayOffset + index] = select(${DISPLAY_NO_DATA}, field[fieldOffset + voxel], validity[validityOffset + voxel] != 0u);`
    });
    const distanceRing = builder.allocate('distance-ring', 'float32x4', RING_SEGMENT_COUNT);
    const ringCount = builder.allocate('distance-ring-count', 'uint32', 1);
    // Draw the z = 0 cross-section of the sphere with the measured distance as its radius.
    addSplatDisplayKernel(builder, {
      id: 'measurement-distance-ring',
      count: distanceRing.length,
      bindings: {
        query: {buffer: query, type: 'f32', access: 'read'},
        distance: {buffer: queryDistance, type: 'f32', access: 'read'},
        validity: {buffer: queryValidity, type: 'u32', access: 'read'},
        segments: {buffer: distanceRing, type: 'f32', access: 'read_write'},
        segmentCount: {buffer: ringCount, type: 'u32', access: 'read_write'}
      },
      body: `let radius = distance[distanceOffset];
let hasRing = validity[validityOffset] != 0u && radius > 0.0;
if (index == 0u) {
  segmentCount[segmentCountOffset] = select(0u, ${RING_SEGMENT_COUNT}u, hasRing);
}
if (!hasRing) { return; }
let origin = vec2f(${formatFloat(GRID.origin[0])}, ${formatFloat(GRID.origin[1])});
let scale = vec2f(${formatFloat(metresToWorldX)}, ${formatFloat(metresToWorldY)});
let center = (vec2f(query[queryOffset], query[queryOffset + 1u]) - origin) * scale;
let angleStep = ${formatFloat((2 * Math.PI) / RING_SEGMENT_COUNT)};
let startAngle = f32(index) * angleStep;
let endAngle = f32((index + 1u) % ${RING_SEGMENT_COUNT}u) * angleStep;
let start = center + radius * vec2f(cos(startAngle), sin(startAngle)) * scale;
let end = center + radius * vec2f(cos(endAngle), sin(endAngle)) * scale;
let segment = segmentsOffset + index * 4u;
segments[segment] = start.x;
segments[segment + 1u] = start.y;
segments[segment + 2u] = end.x;
segments[segment + 3u] = end.y;`
    });
    const centres = builder.upload(
      'splat-context',
      'float32x2',
      Float32Array.of(
        (CENTRES[0] - GRID.origin[0]) * metresToWorldX,
        (CENTRES[1] - GRID.origin[1]) * metresToWorldY,
        (CENTRES[3] - GRID.origin[0]) * metresToWorldX,
        (CENTRES[4] - GRID.origin[1]) * metresToWorldY
      )
    );
    return {
      outputs: {
        slice,
        centres,
        distanceRing,
        ringCount,
        queryDistance,
        queryValidity,
        surfaceArea,
        complete: status.buffers.complete
      },
      update(values) {
        settings.write(
          getGPUSplatMeasurementParameterValues(
            {
              isovalue: values.isovalue,
              supportSigma: values.supportSigma
            },
            GRID
          )
        );
        query.write(
          Float32Array.of(
            GRID.origin[0] + probe[0] / metresToWorldX,
            GRID.origin[1] + probe[1] / metresToWorldY,
            0
          )
        );
      }
    };
  },
  draw: ({outputs}) => [
    {layer: 'dots', context: true, positions: outputs.centres, radius: 2.5},
    {
      layer: 'raster',
      values: outputs.slice,
      columns: COLUMNS,
      rows: ROWS,
      ramp: 'diverging',
      range: [-4, 4],
      alpha: 0.88,
      smoothing: true
    },
    {
      layer: 'lines',
      segments: outputs.distanceRing,
      count: outputs.ringCount,
      radius: 2.5
    }
  ],
  interaction: {
    kind: 'place',
    hint: 'move the probe',
    rest: REST,
    resolve(pointer, {inputs, outputs, peek}) {
      const moved = pointer.x !== inputs.probe[0] || pointer.y !== inputs.probe[1];
      inputs.probe[0] = pointer.x;
      inputs.probe[1] = pointer.y;
      const distance = peek(outputs.queryDistance)?.[0];
      const valid = peek(outputs.queryValidity)?.[0];
      const area = peek(outputs.surfaceArea)?.[0];
      const complete = peek(outputs.complete)?.[0];
      const distanceText =
        moved || distance === undefined || valid === undefined
          ? 'Measuring distance…'
          : valid && Number.isFinite(distance)
            ? `Distance ${distance.toFixed(2)} m`
            : 'Distance unavailable';
      const areaText =
        area === undefined || complete === undefined
          ? ''
          : ` · ${complete ? 'Area' : 'Partial area'} ${area.toFixed(1)} m²`;
      return {
        rerun: moved,
        glyphs: [{shape: 'crosshair', at: inputs.probe}],
        readout: distanceText + areaText
      };
    }
  }
});
