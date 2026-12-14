// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validatePositiveParameter} from '../modal-sampling';
import {
  computeBoundaryTriangleArea,
  computeEquivalentRadius,
  selectBoundaryTriangles
} from './boundary-selection';
import {
  type HarpParameters,
  type InstrumentGeometry,
  resolveInstrumentParameters,
  validateInstrumentCount
} from './instrument-geometry-types';
import {createStructuredGridTetrahedralMesh} from './structured-grid-mesh';

/** Creates a tapered spruce soundboard and an enclosed soundbox in metres,
 * with a clamped board rim, rigid walls and back aperture channels. */
export function createHarpGeometry(parameters: HarpParameters): InstrumentGeometry {
  const {
    kind,
    material,
    length,
    trebleWidth,
    bassWidth,
    trebleDepth,
    bassDepth,
    trebleThickness,
    bassThickness,
    backThickness,
    holeCount,
    holeWidth,
    holeLength,
    widthDivisions
  } = resolveInstrumentParameters(parameters);
  for (const [label, dimension] of Object.entries({
    length,
    trebleWidth,
    bassWidth,
    trebleDepth,
    bassDepth,
    trebleThickness,
    bassThickness,
    backThickness,
    holeWidth,
    holeLength
  })) {
    validatePositiveParameter(dimension, `Harp ${label}`);
  }
  validateInstrumentCount(holeCount, 'Harp holeCount', 3, 5);
  validateInstrumentCount(widthDivisions, 'Harp widthDivisions', 3, 7);
  if (holeWidth >= Math.min(trebleWidth, bassWidth) || holeLength >= length / (holeCount + 1)) {
    throw new RangeError('Harp apertures must fit inside the back with space between them.');
  }

  const rows = [0];
  const holeRows: number[] = [];
  for (let hole = 0; hole < holeCount; hole++) {
    const center = length * ((hole + 1) / (holeCount + 1));
    const start = center - holeLength / 2;
    rows.push((rows[rows.length - 1] + start) / 2, start);
    holeRows.push(rows.length - 1);
    rows.push(center + holeLength / 2);
  }
  rows.push((rows[rows.length - 1] + length) / 2, length);

  // Most harp shells are curved or faceted. A trapezoid of rectangular cross
  // sections approximates the enclosed volume and preserves individual necks,
  // without including shell flexure, string downbearing or the central batten.
  const holeColumn = Math.floor(widthDivisions / 2);
  const transverse = Float64Array.from({length: widthDivisions + 1}, (_, column) => column);
  const longitudinal = Float64Array.from(rows);
  const layers = Float64Array.of(0, 1, 2, 3, 4);
  const grid = {
    divisions: [widthDivisions, rows.length - 1, layers.length - 1] as const,
    axisCoordinates: [transverse, longitudinal, layers] as const,
    mapPosition(position: Float64Array, [column, , layer]: readonly [number, number, number]) {
      const fraction = position[1] / length;
      const width = trebleWidth + fraction * (bassWidth - trebleWidth);
      const depth = trebleDepth + fraction * (bassDepth - trebleDepth);
      const thickness = trebleThickness + fraction * (bassThickness - trebleThickness);
      position[0] =
        column <= holeColumn
          ? -width / 2 + (((width - holeWidth) / 2) * column) / holeColumn
          : holeWidth / 2 +
            (((width - holeWidth) / 2) * (column - holeColumn - 1)) /
              (widthDivisions - holeColumn - 1);
      position[2] = [-depth - backThickness, -depth, -depth / 2, 0, thickness][layer];
    }
  };
  const board = createStructuredGridTetrahedralMesh({
    ...grid,
    includeCell: (_column, _row, layer) => layer === 3
  });
  const cavity = createStructuredGridTetrahedralMesh({
    ...grid,
    includeCell: (column, row, layer) =>
      layer === 1 || layer === 2 || (layer === 0 && column === holeColumn && holeRows.includes(row))
  });
  const fixed = [];
  for (let node = 0; node < board.mesh.nodeCount; node++) {
    const column = board.nodeGridIndices[3 * node];
    const row = board.nodeGridIndices[3 * node + 1];
    if (column === 0 || column === widthDivisions || row === 0 || row === rows.length - 1)
      fixed.push(node);
  }
  const backFaces = selectBoundaryTriangles(cavity.mesh, (_position, normal) => normal[2] < -0.5);
  const openings = holeRows.map((row, hole) => {
    const boundaryTriangles = backFaces.filter(triangle =>
      [0, 1, 2].every(corner => {
        const node = cavity.mesh.boundaryTriangles[3 * triangle + corner];
        return (
          cavity.nodeGridIndices[3 * node + 2] === 0 &&
          cavity.nodeGridIndices[3 * node + 1] >= row &&
          cavity.nodeGridIndices[3 * node + 1] <= row + 1
        );
      })
    );
    return {
      kind: 'open-end' as const,
      label: `Back opening ${hole + 1}`,
      boundaryTriangles,
      flange: 'flanged' as const,
      radius: computeEquivalentRadius(computeBoundaryTriangleArea(cavity.mesh, boundaryTriangles))
    };
  });
  const structureLabel = 'Soundboard';
  const fluidLabel = 'Soundbox';
  return {
    kind,
    solids: [
      {label: structureLabel, mesh: board.mesh, material, fixedNodes: Uint32Array.from(fixed)}
    ],
    membranes: [],
    fluids: [{label: fluidLabel, mesh: cavity.mesh, boundaryConditions: openings, enclosed: true}],
    interfaces: [{structureLabel, fluidLabel, side: 'lower', region: {kind: 'all'}}],
    excitationPoints: [
      {label: 'String attachment', position: [0, length / 2, (trebleThickness + bassThickness) / 2]}
    ],
    listener: {position: [0, length / 2, 1.5]}
  };
}
