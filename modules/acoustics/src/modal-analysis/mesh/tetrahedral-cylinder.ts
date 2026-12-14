// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validatePositiveParameter} from '../modal-sampling';
import {
  appendTetrahedralPrism,
  createLinearTetrahedralMesh,
  type TetrahedralMesh,
  validateMeshDivisions
} from './tetrahedral-mesh';

/** Meshes a solid cylinder or tube in metres along +z from 0 to height.
 * The central disk uses a shared axis node on each layer and conforming triangular prisms. */
export function createCylinderTetrahedralMesh(options: {
  radius: number;
  height: number;
  radialDivisions: number;
  angularDivisions: number;
  heightDivisions: number;
  /** Inner radius in metres, default 0. */
  innerRadius?: number;
}): TetrahedralMesh {
  const {
    radius,
    height,
    radialDivisions,
    angularDivisions,
    heightDivisions,
    innerRadius = 0
  } = options;
  validatePositiveParameter(radius, 'cylinder radius');
  validatePositiveParameter(height, 'cylinder height');
  validateMeshDivisions(radialDivisions, 'radialDivisions');
  validateMeshDivisions(angularDivisions, 'angularDivisions', 3);
  validateMeshDivisions(heightDivisions, 'heightDivisions');
  if (!(innerRadius >= 0 && innerRadius < radius)) {
    throw new RangeError('innerRadius must be nonnegative and less than radius.');
  }
  const solid = innerRadius === 0;
  const firstRing = solid ? 1 : 0;
  const layerSize = solid
    ? 1 + radialDivisions * angularDivisions
    : (radialDivisions + 1) * angularDivisions;
  const positions = new Float64Array(3 * layerSize * (heightDivisions + 1));
  const triangles: number[] = [];

  function getRingNode(ring: number, angle: number): number {
    return (solid ? 1 : 0) + (ring - firstRing) * angularDivisions + angle;
  }

  for (let layer = 0; layer <= heightDivisions; layer++) {
    const heightValue = height * (layer / heightDivisions);
    if (solid) {
      positions[3 * layer * layerSize + 2] = heightValue;
    }
    for (let ring = firstRing; ring <= radialDivisions; ring++) {
      const ringRadius = innerRadius + (radius - innerRadius) * (ring / radialDivisions);
      for (let angle = 0; angle < angularDivisions; angle++) {
        const radians = (2 * Math.PI * angle) / angularDivisions;
        const offset = 3 * (layer * layerSize + getRingNode(ring, angle));
        positions[offset] = ringRadius * Math.cos(radians);
        positions[offset + 1] = ringRadius * Math.sin(radians);
        positions[offset + 2] = heightValue;
      }
    }
  }

  for (let angle = 0; angle < angularDivisions; angle++) {
    const nextAngle = (angle + 1) % angularDivisions;
    const lesser = Math.min(angle, nextAngle);
    const greater = Math.max(angle, nextAngle);
    if (solid) {
      triangles.push(0, getRingNode(1, lesser), getRingNode(1, greater));
    }
    for (let ring = firstRing; ring < radialDivisions; ring++) {
      const innerFirst = getRingNode(ring, lesser);
      const innerSecond = getRingNode(ring, greater);
      const outerFirst = getRingNode(ring + 1, lesser);
      const outerSecond = getRingNode(ring + 1, greater);
      triangles.push(innerFirst, innerSecond, outerSecond, innerFirst, outerFirst, outerSecond);
    }
  }

  const elements: number[] = [];
  for (let layer = 0; layer < heightDivisions; layer++) {
    const start = layer * layerSize;
    const end = start + layerSize;
    for (let offset = 0; offset < triangles.length; offset += 3) {
      const first = triangles[offset];
      const second = triangles[offset + 1];
      const third = triangles[offset + 2];
      appendTetrahedralPrism(
        positions,
        elements,
        start + first,
        start + second,
        start + third,
        end + first,
        end + second,
        end + third
      );
    }
  }
  return createLinearTetrahedralMesh(positions, elements);
}
