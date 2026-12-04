// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {WebMercatorViewport} from '../../../../examples/deck/spatial-analysis-showcase/src/engine/showcase-deck-test-adapter';
import {
  LIVING_ATLAS_BUILDINGS,
  LIVING_ATLAS_CAMERA_PATH,
  LIVING_ATLAS_FLOW_NODES,
  LIVING_ATLAS_LABELS,
  LIVING_ATLAS_ROUTES
} from '../../../../examples/deck/spatial-analysis-showcase/src/scenes/living-atlas/living-atlas-data';
import {bundleEdgesOracle} from '../../../analysis/test/gpu-network/edge-bundling/edge-bundling-oracle';
import {generalizeOnCPU} from '../../../analysis/test/gpu-spatial-analysis/map-generalization/map-generalization-oracle';
import {
  createEmptyHistory,
  placeTemporalLabelsOnCPU
} from '../../../analysis/test/gpu-spatial-analysis/temporal-label-placement/temporal-label-placement-oracle';

const WIDTH = 800;
const HEIGHT = 480;
const MISSING_POSITION = 0xffffffff;

// These four independent barriers cover both sides of the reference viewport in half-height tiles.
const VIEWPORT_BARRIERS = [
  [-128, 0, 0, 240],
  [-128, 240, 0, 480],
  [800, 0, 928, 240],
  [800, 240, 928, 480]
] as const;

export const REPLAY_VIEWPORTS = LIVING_ATLAS_CAMERA_PATH.map(
  camera => new WebMercatorViewport({width: WIDTH, height: HEIGHT, ...camera})
);

export const EDGE_VIEWPORT = {
  width: WIDTH,
  height: HEIGHT,
  zoom: 13,
  project([longitude]: number[]): number[] {
    if (longitude === -30) return [40, 240]; // Quay: right is the only fit.
    if (longitude > -29.99) return [726, 90]; // Marina: right box touches the viewport edge.
    if (longitude > -30) return [760, 240]; // Market: left is the only fit.
    return [400, 10]; // Depot: neither box fits vertically.
  }
};

/** Independent flat Web Mercator and exhaustive label, polygon and path references. */
export function getLivingAtlasOracle(cameraIndices: readonly number[]) {
  let history = createEmptyHistory(4);
  return cameraIndices.map(cameraIndex => {
    const {longitude, latitude, zoom} = LIVING_ATLAS_CAMERA_PATH[cameraIndex];
    const worldSize = 512 * 2 ** zoom;
    const mercatorNorth = (degrees: number) => Math.asinh(Math.tan((degrees * Math.PI) / 180));
    const inputs = LIVING_ATLAS_LABELS.map(({anchor, priority}) => {
      const screenX = WIDTH / 2 + (worldSize * (-30 + anchor[0] / 1000 - longitude)) / 360;
      const screenY =
        HEIGHT / 2 -
        (worldSize * (mercatorNorth(anchor[1] / 1000) - mercatorNorth(latitude))) / (2 * Math.PI);
      const horizontal = Math.round(16 * screenX) / 16;
      const vertical = Math.round(16 * screenY) / 16;
      const top = vertical - 12;
      const bottom = vertical + 12;
      const alternatives = [
        [horizontal + 6, horizontal + 74],
        [horizontal - 74, horizontal - 6]
      ];
      const mask = Number(
        top >= 0 &&
          bottom <= HEIGHT &&
          alternatives.some(([left, right]) => left >= 0 && right <= WIDTH)
      );
      return {
        anchor: (mask ? [horizontal, vertical] : [0, 0]) as [number, number],
        size: [68, 24] as const,
        tier: priority,
        mask
      };
    });
    const labels = placeTemporalLabelsOnCPU(
      {
        labels: inputs,
        obstacleBoxes: VIEWPORT_BARRIERS,
        candidatePositions: ['right', 'left'],
        cellSize: 256,
        gap: 6,
        opacityIncrease: 1,
        opacityDecrease: 1
      },
      history
    );
    history = labels.history;
    const selectedBuildings = generalizeOnCPU(
      LIVING_ATLAS_BUILDINGS.map(building => building.ring),
      'typification',
      {targetScale: 1, targetFeatureCount: zoom < 14 ? 3 : 6}
    );
    return {
      inputs,
      labels,
      choices: labels.draw.map(draw => draw?.position ?? MISSING_POSITION),
      stableLabelIds: labels.draw.flatMap((draw, row) =>
        draw ? [LIVING_ATLAS_LABELS[row].id] : []
      ),
      historyWords: history.flatMap(row => [
        row.position === MISSING_POSITION ? 0 : row.position + 1,
        Number(row.admitted),
        row.opacity * 2 ** 24,
        Number(row.visible)
      ]),
      buildings: selectedBuildings,
      stableBuildingIds: selectedBuildings.sourceFeatureRows.map(
        row => LIVING_ATLAS_BUILDINGS[row].id
      )
    };
  });
}

export function getLivingAtlasBundleOracle(activeIterations = 1) {
  return bundleEdgesOracle({
    positions: Float32Array.from(LIVING_ATLAS_FLOW_NODES.flat()),
    sources: LIVING_ATLAS_ROUTES.map(route => route.source),
    targets: LIVING_ATLAS_ROUTES.map(route => route.destination),
    pointsPerEdge: 8,
    iterations: 1,
    densityResolution: 32,
    activeIterations,
    kernelRadius: 0.16
  });
}
