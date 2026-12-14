// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createCylinderTetrahedralMesh} from '../mesh/tetrahedral-cylinder';
import {validatePositiveParameter} from '../modal-sampling';
import {
  computeBoundaryTriangleArea,
  computeEquivalentRadius,
  selectBoundaryTriangles
} from './boundary-selection';
import {createDiskTriangleMesh} from './disk-triangle-mesh';
import {
  type InstrumentGeometry,
  resolveInstrumentParameters,
  type TimpaniParameters,
  validateInstrumentCount
} from './instrument-geometry-types';

/** Creates a prestressed PET head at z = 0, rigid kettle air and an exterior
 * air-loading cap. Dimensions are in metres, tension N/m and surface density kg/m². */
export function createTimpaniGeometry(parameters: TimpaniParameters): InstrumentGeometry {
  const {
    kind,
    material,
    diameter,
    depth,
    tension,
    surfaceDensity,
    ventRadius,
    headRings,
    airAngularDivisions,
    airHeightDivisions
  } = resolveInstrumentParameters(parameters);
  for (const [label, value] of Object.entries({diameter, depth, tension, surfaceDensity})) {
    validatePositiveParameter(value, `Timpani ${label}`);
  }
  validateInstrumentCount(headRings, 'Timpani headRings', 4, 12);
  validateInstrumentCount(airAngularDivisions, 'Timpani airAngularDivisions', 12, 28);
  validateInstrumentCount(airHeightDivisions, 'Timpani airHeightDivisions', 3, 7);
  const radius = diameter / 2;
  if (!(ventRadius >= 0 && ventRadius < 0.15 * radius)) {
    throw new RangeError(
      'Timpani ventRadius must be nonnegative and smaller than 15% of the head radius.'
    );
  }
  const structureLabel = 'Head';
  const kettleLabel = 'Kettle';
  const capLabel = 'Exterior air cap';
  const kettle = createCylinderTetrahedralMesh({
    radius,
    height: depth,
    radialDivisions: 3,
    angularDivisions: airAngularDivisions,
    heightDivisions: airHeightDivisions
  });
  // Truncated paraboloid with a flat bottom, sized by the approximately 0.14 m³
  // measured by Rossing (Scientific American, 1982). The rigid walls omit copper shell modes.
  const bottomRadiusFraction = 0.6;
  for (let node = 0; node < kettle.nodeCount; node++) {
    const offset = 3 * node;
    const heightFraction = kettle.nodePositions[offset + 2] / depth;
    const sectionScale = Math.sqrt(
      bottomRadiusFraction ** 2 + (1 - bottomRadiusFraction ** 2) * heightFraction
    );
    const radialFraction =
      Math.hypot(kettle.nodePositions[offset], kettle.nodePositions[offset + 1]) / radius;
    // A vent occupies the central polygon. Grade the innermost ring toward it,
    // merging back to the regular radial grid toward the top.
    const radialScale =
      ventRadius > 0 && radialFraction > 0 && radialFraction < 0.5
        ? heightFraction +
          ((1 - heightFraction) * ventRadius) / (sectionScale * radius * radialFraction)
        : 1;
    kettle.nodePositions[offset] *= sectionScale * radialScale;
    kettle.nodePositions[offset + 1] *= sectionScale * radialScale;
    kettle.nodePositions[offset + 2] -= depth;
  }
  const kettleBoundaries: InstrumentGeometry['fluids'][number]['boundaryConditions'] = [];
  if (ventRadius > 0) {
    const boundaryTriangles = selectBoundaryTriangles(
      kettle,
      position => position[2] === -depth && Math.hypot(position[0], position[1]) <= ventRadius
    );
    kettleBoundaries.push({
      kind: 'open-end',
      boundaryTriangles,
      radius: computeEquivalentRadius(computeBoundaryTriangleArea(kettle, boundaryTriangles)),
      label: 'Kettle vent'
    });
  }

  // Finite baffled loading volume: the annulus in z=0 is rigid and the outer
  // boundaries set p=0. This approximates the reactive near field, without modeling outgoing waves.
  const capRadius = 2 * radius;
  const capHeight = 1.5 * radius;
  const cap = createCylinderTetrahedralMesh({
    radius: capRadius,
    height: capHeight,
    radialDivisions: 4,
    angularDivisions: airAngularDivisions,
    heightDivisions: airHeightDivisions
  });
  const release = selectBoundaryTriangles(
    cap,
    (position, normal) => normal[2] > 0.5 || (position[2] > 0 && Math.abs(normal[2]) < 0.5)
  );
  return {
    kind,
    solids: [],
    membranes: [
      {
        label: structureLabel,
        mesh: createDiskTriangleMesh({radius, ringCount: headRings}),
        tension,
        surfaceDensity,
        elevation: 0,
        lossFactor: material.lossFactor
      }
    ],
    fluids: [
      {label: kettleLabel, mesh: kettle, enclosed: true, boundaryConditions: kettleBoundaries},
      {
        label: capLabel,
        mesh: cap,
        enclosed: false,
        boundaryConditions: [{kind: 'pressure-release', boundaryTriangles: release}]
      }
    ],
    interfaces: [
      {structureLabel, fluidLabel: kettleLabel, side: 'lower', region: {kind: 'all'}},
      {structureLabel, fluidLabel: capLabel, side: 'upper', region: {kind: 'all'}}
    ],
    excitationPoints: [{label: 'Playing spot', position: [0.75 * radius, 0, 0]}],
    listener: {position: [0, 0, 1.5]}
  };
}
