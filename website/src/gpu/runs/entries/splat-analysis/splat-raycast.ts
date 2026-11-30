// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// The raycast fan shows which segments reached a first surface in the synthetic mountain survey.
// Dots mark the selected peaks and carry the GPU's hit distances, while misses run to tMax.

import {
  getGPUSplatRaycastParameterValues,
  GPUSplatRaycast,
  validateSplatRayGridQueryCompatibility
} from '@luma-contributors/analysis/splat-analysis';
import {defineOperationRun} from '../../define-run';
import {createLegend} from '../../text';
import {addSplatMapPoints} from './_lib/display';
import {allocateSplatStatus, uploadSplatScene} from './_lib/graph';
import {createSplatSceneData, getMapOfWorld, getWorldOfMap, type SplatPosition} from './_lib/scene';
import {addSceneRayGrid} from './_lib/splat-ray-grid-support';
import {addRaycastMapLines, createRaycastDirections, RAY_COUNT} from './_lib/splat-raycast-support';
import {parameters} from './splat-raycast.parameters';

const HIT_COLOR = [0.14, 0.61, 0.8] as const;

export default defineOperationRun({
  parameters,
  caption:
    'Rays tilt 50° down over a synthetic mountain survey. Move the origin at ' +
    'summit-station height. Dot color shows first-surface range in metres. Muted rays reach tMax.',
  createInputs: ({aspect}) => {
    const data = createSplatSceneData(aspect);
    const origin: SplatPosition = data.station;
    return {data, origin};
  },
  build(builder, inputs) {
    const {data} = inputs;
    validateSplatRayGridQueryCompatibility(data.count);
    const scene = uploadSplatScene(builder, data);
    let submissionCount = 0;
    const grid = addSceneRayGrid(builder, data, scene.scene, 40, 8, () => submissionCount === 1);
    const origins = builder.allocate('ray-origins', 'float32x3', RAY_COUNT);
    const directions = builder.upload('ray-directions', 'float32x3', createRaycastDirections());
    const settings = builder.upload(
      'raycast-settings',
      'float32',
      getGPUSplatRaycastParameterValues()
    );
    const hitDistances = builder.allocate('ray-hit-distances', 'float32', RAY_COUNT);
    const hitPositions = builder.allocate('ray-hit-positions', 'float32x3', RAY_COUNT);
    const status = allocateSplatStatus(builder, 'raycast', ['candidateOverflow']);
    builder.graph.add(
      new GPUSplatRaycast({
        scene: scene.scene,
        rayGrid: grid.port,
        origins: origins.view,
        directions: directions.view,
        parameters: settings.view,
        hitMode: 'first-surface',
        maximumRayCells: 64,
        maximumCellSplats: 512,
        maximumCellResponses: 128,
        output: {
          hitDistances: hitDistances.view,
          hitPositions: hitPositions.view,
          status: status.views
        }
      })
    );
    const hitPoints = addSplatMapPoints(builder, 'raycast-returns', data, hitPositions);
    const context = addSplatMapPoints(builder, 'raycast-context', data, scene.positions);
    const segments = addRaycastMapLines(builder, data, origins, directions, settings, hitPositions);
    const originValues = new Float32Array(RAY_COUNT * 3);
    return {
      outputs: {...segments, hitPoints, hitDistances, context, ...status.buffers},
      update: current => {
        settings.write(
          getGPUSplatRaycastParameterValues({
            firstSurfaceOpacity: current.firstSurfaceOpacity,
            tMax: current.tMax
          })
        );
        for (let index = 0; index < RAY_COUNT; index++) {
          originValues.set(inputs.origin, index * 3);
        }
        origins.write(originValues);
        submissionCount++;
      }
    };
  },
  interaction: {
    kind: 'place',
    hint: 'move the origin',
    rest: ({inputs, toUnit}) => toUnit(getWorldOfMap(inputs.data, ...inputs.data.summit)),
    resolve(pointer, {inputs, outputs, values, peek}) {
      const {data} = inputs;
      const [east, north] = getMapOfWorld(data, pointer.x, pointer.y);
      // Snap relative to the station so returning to rest rewrites its exact original position.
      const snappedEast = data.station[0] + Math.round(east - data.station[0]);
      const snappedNorth = data.station[1] + Math.round(north - data.station[1]);
      const moved = snappedEast !== inputs.origin[0] || snappedNorth !== inputs.origin[1];
      if (moved) inputs.origin = [snappedEast, snappedNorth, data.station[2]];
      const distances = peek(outputs.hitDistances);
      let hitCount = 0;
      let nearest = Infinity;
      let farthest = -Infinity;
      for (const distance of distances ?? []) {
        if (!Number.isFinite(distance)) continue;
        hitCount++;
        nearest = Math.min(nearest, distance);
        farthest = Math.max(farthest, distance);
      }
      const hitRange = hitCount ? ` · ${nearest.toFixed(0)}–${farthest.toFixed(0)} m` : '';
      const loss = peek(outputs.candidateOverflow)?.[0] ? ' (overflow)' : '';
      return {
        rerun: moved,
        glyphs: [
          {shape: 'crosshair', at: getWorldOfMap(data, snappedEast, snappedNorth), size: 4.5}
        ],
        readout:
          `${distances ? hitCount : '…'}/${RAY_COUNT} hits${loss}${hitRange}` +
          ` · tMax ${values.tMax} m`
      };
    }
  },
  draw: ({outputs, theme}) => [
    {
      layer: 'dots',
      context: true,
      positions: outputs.context.positions,
      values: outputs.context.elevations,
      logarithmic: true,
      range: [2, 9],
      radius: 3,
      alpha: 0.78
    },
    {layer: 'lines', segments: outputs.misses, color: [...theme.muted, 0.52], radius: 1},
    {layer: 'lines', segments: outputs.hits, color: [...HIT_COLOR, 0.9], radius: 1.4},
    {
      layer: 'dots',
      positions: outputs.hitPoints.positions,
      color: [...theme.ink, 0.9],
      radius: 5
    },
    {
      layer: 'dots',
      positions: outputs.hitPoints.positions,
      values: outputs.hitDistances,
      logarithmic: true,
      range: [0, Math.log2(760)],
      radius: 3.9
    },
    {
      layer: 'text',
      ...createLegend({
        entries: [
          {label: 'first surface', swatch: HIT_COLOR},
          {label: 'no hit', swatch: theme.muted}
        ]
      })
    }
  ]
});
