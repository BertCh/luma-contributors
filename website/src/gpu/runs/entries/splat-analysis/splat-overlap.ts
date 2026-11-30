// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// GPUSplatOverlap on a north-up map. Each centre is colored by its strongest overlap;
// a halo grows with the number of pairs that reach the selected threshold.

import {
  getGPUSplatOverlapParameterValues,
  GPUSplatOverlap
} from '@luma-contributors/analysis/splat-analysis';
import {defineOperationRun} from '../../define-run';
import type {RunGlyph} from '../../interaction';
import {chooseSticky, createPointIndex} from '../../pick';
import {addSplatDisplayKernel, addSplatMapPoints, DISPLAY_NO_DATA} from './_lib/display';
import {allocateSplatStatus, uploadSplatScene} from './_lib/graph';
import {getWorldOfMap} from './_lib/scene';
import {
  addFieldSplatNeighbors,
  createFieldSplatScene,
  getFieldForestReferenceRow
} from './_lib/splat-overlap-support';
import {parameters} from './splat-overlap.parameters';

const SEARCH_RADIUS = 24;
const MAXIMUM_HALO_COUNT = 12;
const NO_PARTNER = 0xffffffff;

export default defineOperationRun({
  parameters,
  caption:
    'Each retained splat in this thinned synthetic survey is compared only with other retained ' +
    'splats within 24 m. Color shows maximum overlap and halo size shows pairs reaching ' +
    `minimumOverlap, with the largest halo for ${MAXIMUM_HALO_COUNT}+ pairs. The highest splat ` +
    'represents stacked centres on the map.',
  createInputs: ({aspect}) => {
    const data = createFieldSplatScene(aspect);
    const map = new Float32Array(data.count * 2);
    const representatives = new Map<string, number>();
    for (let row = 0; row < data.count; row++) {
      const [east, north] = data.positions.subarray(row * 3, row * 3 + 2);
      map.set(getWorldOfMap(data, east, north), row * 2);
      const key = `${map[row * 2]},${map[row * 2 + 1]}`;
      const previous = representatives.get(key);
      if (
        previous === undefined ||
        data.positions[row * 3 + 2] > data.positions[previous * 3 + 2]
      ) {
        representatives.set(key, row);
      }
    }
    const visibility = new Uint32Array(data.count);
    for (const row of representatives.values()) visibility[row] = 1;
    const pickPositions = Float32Array.from(map, (coordinate, index) =>
      visibility[Math.floor(index / 2)] ? coordinate : Number.NaN
    );
    const posterRow = getFieldForestReferenceRow(data, -185, -100, visibility);
    const posterCentre: [number, number] = [map[posterRow * 2], map[posterRow * 2 + 1]];
    return {
      data,
      map,
      visibility,
      pointIndex: createPointIndex(pickPositions),
      pickedRow: -1,
      posterCentre
    };
  },
  build(builder, {data, visibility}, values) {
    const scene = uploadSplatScene(builder, data);
    const {neighbors} = addFieldSplatNeighbors(builder, scene.positions, data, SEARCH_RADIUS);
    const settings = builder.upload(
      'overlap-settings',
      'float32',
      getGPUSplatOverlapParameterValues()
    );
    const maximum = builder.allocate('maximum-overlaps', 'float32', data.count);
    const maximumRows = builder.allocate('maximum-overlap-rows', 'uint32', data.count);
    const counts = builder.allocate('overlap-counts', 'uint32', data.count);
    const status = allocateSplatStatus(builder, 'overlap', ['candidateOverflow', 'invalidCount']);
    builder.graph.add(
      new GPUSplatOverlap({
        scene: scene.scene,
        neighbors,
        parameters: settings.view,
        weightedBy: values.weightedBy === 1 ? 'opacity' : 'none',
        output: {
          overlaps: builder.allocate('overlaps', 'float32', data.count * neighbors.capacity).view,
          maximumOverlaps: maximum.view,
          maximumOverlapRows: maximumRows.view,
          overlapSums: builder.allocate('overlap-sums', 'float32', data.count).view,
          overlapCounts: counts.view,
          rowStatus: builder.allocate('overlap-row-status', 'uint32', data.count).view,
          status: status.views
        }
      })
    );

    const mapVisibility = builder.upload('overlap-map-visibility', 'uint32', visibility);
    const {positions} = addSplatMapPoints(
      builder,
      'overlap-map',
      data,
      scene.positions,
      mapVisibility
    );
    // Convert counts for the halo scale and hide the halo when no pair reached the threshold.
    const halo = builder.allocate('overlap-halos', 'float32', data.count);
    const haloPositions = builder.allocate('overlap-halo-positions', 'float32x2', data.count);
    addSplatDisplayKernel(builder, {
      id: 'overlap-halo-display',
      count: data.count,
      bindings: {
        counts: {buffer: counts, type: 'u32', access: 'read'},
        positions: {buffer: positions, type: 'f32', access: 'read'},
        halo: {buffer: halo, type: 'f32', access: 'read_write'},
        haloPositions: {buffer: haloPositions, type: 'f32', access: 'read_write'}
      },
      body: `let count = counts[countsOffset + index];
let word = index * 2u;
let place = vec2f(positions[positionsOffset + word], positions[positionsOffset + word + 1u]);
let haloCentre = select(vec2f(${DISPLAY_NO_DATA}), place, count > 0u);
haloPositions[haloPositionsOffset + word] = haloCentre.x;
haloPositions[haloPositionsOffset + word + 1u] = haloCentre.y;
halo[haloOffset + index] = f32(count);`
    });
    return {
      outputs: {positions, maximum, maximumRows, counts, halo, haloPositions, ...status.buffers},
      update: current =>
        settings.write(getGPUSplatOverlapParameterValues({minimumOverlap: current.minimumOverlap}))
    };
  },
  rebuildOn: ['weightedBy'],
  interaction: {
    kind: 'probe',
    hint: 'probe a splat',
    rest: ({inputs, toUnit}) => toUnit(inputs.posterCentre),
    resolve(pointer, {inputs, outputs, values, peek}) {
      const row = chooseSticky(inputs.pointIndex, pointer.x, pointer.y, inputs.pickedRow);
      inputs.pickedRow = row;
      const atRow = (target: number): [number, number] => [
        inputs.map[target * 2],
        inputs.map[target * 2 + 1]
      ];
      const at = atRow(row);
      const glyphs: RunGlyph[] = [{shape: 'crosshair', at}];
      const partner = peek(outputs.maximumRows)?.[row];
      if (partner !== undefined && partner < inputs.data.count) {
        const to = atRow(partner);
        if (to[0] !== at[0] || to[1] !== at[1]) glyphs.push({shape: 'line', from: at, to});
      }
      const maximum = peek(outputs.maximum)?.[row];
      const count = peek(outputs.counts)?.[row];
      const overflow = peek(outputs.candidateOverflow)?.[0];
      const invalid = peek(outputs.invalidCount)?.[0];
      let result = 'maximumOverlaps …';
      if (maximum !== undefined && partner !== undefined) {
        if (!Number.isFinite(maximum)) result = 'Overlap unresolved';
        else if (partner === NO_PARTNER) result = 'No eligible neighbor';
        else result = `maximumOverlaps ${maximum.toFixed(2)}`;
      }
      const loss = overflow ? ' (overflow)' : '';
      const invalidRows = invalid ? ` · ${invalid} invalid` : '';
      const pairLabel = count === 1 ? 'pair' : 'pairs';
      return {
        glyphs,
        readout:
          `${result}${loss} · ${count ?? '…'} ${pairLabel} at ` +
          `minimumOverlap ${values.minimumOverlap.toFixed(2)}${invalidRows}`
      };
    }
  },
  draw: ({outputs, theme}) => [
    {
      layer: 'dots',
      positions: outputs.haloPositions,
      values: outputs.halo,
      color: [...theme.muted, 1],
      radius: 8,
      range: [0, MAXIMUM_HALO_COUNT],
      sizeByValue: true,
      alpha: 0.68
    },
    {
      layer: 'dots',
      positions: outputs.positions,
      values: outputs.maximum,
      radius: 2.4,
      range: [0, 1]
    }
  ]
});
