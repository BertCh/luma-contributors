// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createChurchBellProfile} from '../finite-element/bell-profiles';
import {createCylinderTetrahedralMesh} from '../mesh/tetrahedral-cylinder';
import {createRevolvedShellTetrahedralMesh} from '../mesh/tetrahedral-revolved-shell';
import {
  type ChurchBellParameters,
  type InstrumentGeometry,
  resolveInstrumentParameters,
  type TubularBellParameters,
  validateInstrumentCount
} from './instrument-geometry-types';

/** Creates a free bronze church bell from createChurchBellProfile, a tune-to-target profile
 * (not a published casting) whose axisymmetric partials were tuned to 0.5/1/1.2/1.5/2.
 * Lip diameter and strike location are in metres. */
export function createChurchBellGeometry(parameters: ChurchBellParameters): InstrumentGeometry {
  const {kind, material, lipDiameter, angularDivisions, profileDivisions} =
    resolveInstrumentParameters(parameters);
  validateInstrumentCount(angularDivisions, 'Church bell angularDivisions', 10, 22);
  validateInstrumentCount(profileDivisions, 'Church bell profileDivisions', 10, 20);
  const profile = createChurchBellProfile({lipDiameter});
  // Free shell with a closed crown; clapper, mounting and air loading are omitted.
  const mesh = createRevolvedShellTetrahedralMesh({
    ...profile,
    angularDivisions,
    profileDivisions,
    thicknessDivisions: 1
  });
  const [radius, height] = profile.profile[profile.profile.length - 1];
  // The clapper hits the inner side of the sound bow. The last station's normal
  // is inclined 61 degrees to the radial tangent, as in createChurchBellProfile.
  const soundBow = profile.thickness(1) / 2;
  const angle = (61 * Math.PI) / 180;
  return {
    kind,
    solids: [{label: 'Bell shell', mesh, material}],
    membranes: [],
    fluids: [],
    interfaces: [],
    excitationPoints: [
      {
        label: 'Sound bow strike',
        position: [radius - soundBow * Math.sin(angle), 0, height - soundBow * Math.cos(angle)]
      }
    ],
    listener: {position: [0, 2 * lipDiameter, -lipDiameter]}
  };
}

/** Creates a free brass chime, neglecting its hanger and air load. Tube
 * dimensions and the strike location are in metres. */
export function createTubularBellGeometry(parameters: TubularBellParameters): InstrumentGeometry {
  const {kind, material, radius, innerRadius, length, angularDivisions, heightDivisions} =
    resolveInstrumentParameters(parameters);
  validateInstrumentCount(angularDivisions, 'Tubular bell angularDivisions', 8, 24);
  validateInstrumentCount(heightDivisions, 'Tubular bell heightDivisions', 6, 16);
  if (!(innerRadius > 0)) throw new RangeError('Tubular bell innerRadius must be positive.');
  const mesh = createCylinderTetrahedralMesh({
    radius,
    innerRadius,
    height: length,
    angularDivisions,
    heightDivisions,
    radialDivisions: 1
  });
  return {
    kind,
    solids: [{label: 'Chime tube', mesh, material}],
    membranes: [],
    fluids: [],
    interfaces: [],
    excitationPoints: [{label: 'End strike', position: [radius, 0, length]}],
    listener: {position: [1, 0, length / 2]}
  };
}
