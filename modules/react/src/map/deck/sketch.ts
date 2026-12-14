// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {crossesAntimeridian, type Coordinate} from '../projection';
import {hasArea, hasSelfIntersection} from '../selection';

export function getClosedSketchError(
  vertices: readonly Coordinate[],
  screenPath: readonly Coordinate[],
  pixelsPerDegree: number
) {
  if (crossesAntimeridian([...vertices, vertices[0]])) {
    return 'Shorten edges that span more than 180° of longitude.';
  }
  const intersection = 'Edges must not cross or touch. Undo a vertex to continue.';
  if (hasSelfIntersection(screenPath)) return intersection;

  // Match Canvas: projected and geographic edges have different topology.
  const [originLongitude, originLatitude] = vertices[0];
  const geographic = ([longitude, latitude]: readonly number[]): Coordinate => [
    (longitude - originLongitude) * pixelsPerDegree,
    (latitude - originLatitude) * pixelsPerDegree
  ];
  if (!hasArea(vertices, geographic)) {
    return 'The ring needs area in longitude and latitude. Undo a vertex to continue.';
  }
  return hasSelfIntersection(vertices.map(geographic)) ? intersection : '';
}

export function paintSketch(
  context: CanvasRenderingContext2D,
  path: readonly Coordinate[],
  closed: boolean,
  selecting: boolean
) {
  if (!path.length) return;
  context.save();
  context.beginPath();
  context.moveTo(...path[0]);
  for (const point of path.slice(1)) context.lineTo(...point);
  if (closed || selecting) {
    context.closePath();
    context.fillStyle = '#3455dc26';
    context.fill('evenodd');
  }
  context.strokeStyle = '#3455dc';
  context.lineWidth = 2.5;
  if (selecting) context.setLineDash([5, 3]);
  context.stroke();
  context.setLineDash([]);
  if (!selecting) {
    context.lineWidth = 2;
    context.fillStyle = 'white';
    for (const [left, top] of path) {
      context.beginPath();
      context.arc(left, top, 4, 0, 2 * Math.PI);
      context.fill();
      context.stroke();
    }
  }
  context.restore();
}
