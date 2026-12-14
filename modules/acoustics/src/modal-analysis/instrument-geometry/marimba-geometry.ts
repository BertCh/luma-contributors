// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {computeSolidModesForMesh} from '../finite-element/solid-modal-model';
import {convertToQuadraticTetrahedralMesh} from '../mesh/tetrahedral-mesh';
import {validatePositiveParameter} from '../modal-sampling';
import {createAcousticModalModel} from '../structural-acoustic/acoustic-modal-model';
import {AIR_AT_20_CELSIUS} from '../structural-acoustic/structural-acoustic-types';
import {
  computeBoundaryTriangleArea,
  computeEquivalentRadius,
  selectBoundaryTriangles
} from './boundary-selection';
import {
  type InstrumentGeometry,
  type MarimbaParameters,
  resolveInstrumentParameters,
  validateInstrumentCount
} from './instrument-geometry-types';
import {createStructuredGridTetrahedralMesh} from './structured-grid-mesh';

/** Creates a free T10 rosewood bar and a stopped resonator with a radiating
 * gap. Dimensions are in metres. A tuned tube uses the uncoupled FEM frequencies in Hz. */
export function createMarimbaGeometry(parameters: MarimbaParameters): InstrumentGeometry {
  const {
    kind,
    material,
    length,
    width,
    thickness,
    tubeRadius,
    gap,
    tubeLength,
    barLengthDivisions,
    tubeHeightDivisions
  } = resolveInstrumentParameters(parameters);
  for (const [label, dimension] of Object.entries({length, width, thickness, tubeRadius, gap})) {
    validatePositiveParameter(dimension, `Marimba ${label}`);
  }
  validateInstrumentCount(barLengthDivisions, 'Marimba barLengthDivisions', 4, 24);
  validateInstrumentCount(tubeHeightDivisions, 'Marimba tubeHeightDivisions', 4, 20);
  if (thickness >= width) {
    throw new RangeError('Marimba thickness must be less than width for vertical first bending.');
  }
  const halfWidth = (Math.sqrt(Math.PI) * tubeRadius) / 2;
  if (2 * halfWidth > Math.min(width, length)) {
    throw new RangeError('Marimba resonator footprint must fit under the bar.');
  }
  // Put a bar mesh line on each edge of the mouth. This lets the wetted
  // quadrature integrate the footprint without sampling a partially wet triangle.
  const outerLength = length / 2 - halfWidth;
  const outerDivisions = Math.max(1, Math.round((barLengthDivisions * outerLength) / length));
  const outerStations = Array.from(
    {length: outerDivisions},
    (_, division) => halfWidth + (outerLength * (division + 1)) / outerDivisions
  );
  const mouthCoordinates = [-halfWidth, 0, halfWidth];
  const longitudinal =
    outerLength === 0
      ? mouthCoordinates
      : [
          ...outerStations.map(position => -position).reverse(),
          ...mouthCoordinates,
          ...outerStations
        ];
  const transverse =
    width / 2 === halfWidth ? mouthCoordinates : [-width / 2, ...mouthCoordinates, width / 2];
  const bar = convertToQuadraticTetrahedralMesh(
    createStructuredGridTetrahedralMesh({
      divisions: [longitudinal.length - 1, transverse.length - 1, 1],
      axisCoordinates: [
        Float64Array.from(longitudinal),
        Float64Array.from(transverse),
        Float64Array.of(0, thickness)
      ]
    }).mesh
  );
  const structureLabel = 'Bar';
  const fluidLabel = 'Resonator';

  function createResonator(height: number): InstrumentGeometry['fluids'][number] {
    validatePositiveParameter(height, 'Marimba tubeLength');
    // Match the cylindrical cross-section area on a tensor grid. The first
    // plane-wave resonance depends primarily on axial length and mouth inertance.
    // The top slice is the gap, rigid above (moving bar), open at its four lateral faces.
    // Apply a circular-equivalent radiation impedance to each slit independently.
    // This approximation omits mutual radiation impedance and the exterior near field.
    const transverse = Float64Array.of(-halfWidth, 0, halfWidth);
    const vertical = Float64Array.from({length: tubeHeightDivisions + 2}, (_, layer) =>
      layer > tubeHeightDivisions ? 0 : -gap - height * (1 - layer / tubeHeightDivisions)
    );
    const {mesh} = createStructuredGridTetrahedralMesh({
      divisions: [2, 2, tubeHeightDivisions + 1],
      axisCoordinates: [transverse, transverse, vertical]
    });
    const boundaryConditions = [0, 1].flatMap(axis =>
      [-1, 1].map(sign => {
        const boundaryTriangles = selectBoundaryTriangles(
          mesh,
          (position, normal) => position[2] > -gap && sign * normal[axis] > 0.5
        );
        const radius = computeEquivalentRadius(
          computeBoundaryTriangleArea(mesh, boundaryTriangles)
        );
        return {
          kind: 'open-end' as const,
          boundaryTriangles,
          radius,
          label: `Gap slit ${axis + 1} (${sign})`
        };
      })
    );
    return {
      label: fluidLabel,
      mesh,
      boundaryConditions,
      enclosed: true
    };
  }

  let height: number;
  if (tubeLength === 'tuned') {
    const target = computeSolidModesForMesh({mesh: bar, material, modeCount: 1}).frequencies[0];
    const quarterWavelength = AIR_AT_20_CELSIUS.soundSpeed / (4 * target);
    const solveFrequency = (lengthMetres: number) =>
      createAcousticModalModel({
        ...createResonator(lengthMetres),
        modeCount: 1
      }).frequencies[0];
    let lower = Math.max(quarterWavelength * 0.001, gap * 0.001);
    let upper = 2 * quarterWavelength;
    if (lower >= upper || solveFrequency(lower) < target || solveFrequency(upper) > target) {
      throw new RangeError(
        'Marimba tube tuning is outside the bracket set by the gap and quarter wavelength.'
      );
    }
    height = quarterWavelength;
    for (let iteration = 0; iteration < 24; iteration++) {
      const frequency = solveFrequency(height);
      if (Math.abs(frequency / target - 1) <= 0.001) break;
      if (frequency > target) lower = height;
      else upper = height;
      height = (lower + upper) / 2;
      if (iteration === 23) throw new Error('Marimba tube tuning did not converge.');
    }
  } else {
    height = tubeLength;
  }

  return {
    kind,
    solids: [{label: structureLabel, mesh: bar, material}],
    membranes: [],
    fluids: [createResonator(height)],
    interfaces: [
      {
        structureLabel,
        fluidLabel,
        side: 'lower',
        region: {kind: 'plane', elevation: 0, tolerance: 1e-9, halfWidth}
      }
    ],
    excitationPoints: [{label: 'Centre strike', position: [0, 0, thickness]}],
    listener: {position: [0, 0.5, 1]}
  };
}
