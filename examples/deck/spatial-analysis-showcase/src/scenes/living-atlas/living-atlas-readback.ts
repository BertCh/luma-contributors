// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer} from '@luma.gl/core/api';
import {
  getLivingAtlasPosition,
  LIVING_ATLAS_BUILDINGS,
  LIVING_ATLAS_LABELS,
  LIVING_ATLAS_ROUTES,
  type LivingAtlasFrame
} from './living-atlas-data';
import type {LivingAtlasOutputs} from './living-atlas-graph';

/** Shared layout for the Deck frame's copy and the display decoder. */
export function createLivingAtlasReadback(outputs: LivingAtlasOutputs) {
  const sources: {buffer: Buffer; size: number}[] = [];
  let byteLength = 0;
  function add(buffer: Buffer, format: 'float32' | 'uint32') {
    const offset = byteLength;
    const length = buffer.byteLength / 4;
    sources.push({buffer, size: buffer.byteLength});
    byteLength += buffer.byteLength;
    return (bytes: ArrayBuffer) =>
      format === 'float32'
        ? new Float32Array(bytes, offset, length)
        : new Uint32Array(bytes, offset, length);
  }
  const labelBoxes = add(outputs.labels.boxes, 'float32');
  const labelValidity = add(outputs.labels.validity, 'uint32');
  const labelOpacity = add(outputs.labels.opacity, 'float32');
  const labelAppearances = add(outputs.labels.status.appearanceCount, 'uint32');
  const labelDepartures = add(outputs.labels.status.disappearanceCount, 'uint32');
  const labelComplete = add(outputs.labels.status.complete, 'uint32');
  const buildingCount = add(outputs.buildings.status.count, 'uint32');
  const buildingComplete = add(outputs.buildings.status.complete, 'uint32');
  const buildingRows = add(outputs.buildings.sourceFeatureRows, 'uint32');
  const buildingPositions = add(outputs.buildings.positions, 'float32');
  const buildingOffsets = add(outputs.buildings.geometryOffsets, 'uint32');
  const flowPositions = add(outputs.flows.paths, 'float32');
  const flowOffsets = add(outputs.flows.lineOffsets, 'uint32');

  function getGeographicPath(positions: Float32Array | Uint32Array, start: number, end: number) {
    return Array.from({length: end - start}, (_, index) => {
      const word = (start + index) * 2;
      return getLivingAtlasPosition([positions[word], positions[word + 1]]);
    });
  }

  return {
    sources,
    byteLength,
    decode(bytes: ArrayBuffer, frame: LivingAtlasFrame) {
      const boxes = labelBoxes(bytes);
      const validity = labelValidity(bytes);
      const opacity = labelOpacity(bytes);
      const labels = LIVING_ATLAS_LABELS.flatMap(({id, name, anchor}, row) => {
        if (validity[row] === 0) return [];
        const box = row * 4;
        const offset: [number, number] = [
          (boxes[box] + boxes[box + 2]) / 2 - frame.anchors[row * 2],
          (boxes[box + 1] + boxes[box + 3]) / 2 - frame.anchors[row * 2 + 1]
        ];
        return [
          {id, name, position: getLivingAtlasPosition(anchor), offset, opacity: opacity[row]}
        ];
      });
      const count = buildingCount(bytes)[0];
      const sourceRows = buildingRows(bytes);
      const positions = buildingPositions(bytes);
      const offsets = buildingOffsets(bytes);
      const buildings = Array.from({length: count}, (_, row) => ({
        id: LIVING_ATLAS_BUILDINGS[sourceRows[row]].id,
        polygon: getGeographicPath(positions, offsets[row], offsets[row + 1])
      }));
      const paths = flowPositions(bytes);
      const pathOffsets = flowOffsets(bytes);
      const flows = LIVING_ATLAS_ROUTES.map(({id}, row) => ({
        id,
        path: getGeographicPath(paths, pathOffsets[row], pathOffsets[row + 1])
      }));
      return {
        labels,
        buildings,
        flows,
        appearanceCount: labelAppearances(bytes)[0],
        disappearanceCount: labelDepartures(bytes)[0],
        labelsComplete: labelComplete(bytes)[0] === 1,
        buildingsComplete: buildingComplete(bytes)[0] === 1
      };
    }
  };
}

export type LivingAtlasDisplay = ReturnType<ReturnType<typeof createLivingAtlasReadback>['decode']>;
