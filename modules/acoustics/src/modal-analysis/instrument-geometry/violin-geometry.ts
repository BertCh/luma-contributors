// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {SolidElementMaterial} from '../finite-element/tetrahedral-elements';
import {type MaterialFrame, VIOLIN_SPRUCE} from '../materials';
import {validatePositiveParameter} from '../modal-sampling';
import {computeBoundaryTriangleArea, computeEquivalentRadius} from './boundary-selection';
import {
  type InstrumentGeometry,
  resolveInstrumentParameters,
  validateInstrumentCount,
  type ViolinParameters
} from './instrument-geometry-types';
import {createStructuredGridTetrahedralMesh, type StructuredGridMesh} from './structured-grid-mesh';

const OUTLINE_STATIONS = [
  0, 0.08, 0.22, 0.32, 0.39, 0.43, 0.54, 0.59, 0.64, 0.74, 0.85, 0.94, 1
] as const;
// The two narrow slots approximate the area of f-holes (Nia et al., 2015,
// doi:10.1098/rspa.2014.0905). Their curved eyes and wings are omitted.
const TRANSVERSE_STATIONS = [-1, -0.76, -0.59, -0.45, -0.33, -0.22, 0, 0.29, 0.45, 0.59, 0.76, 1];
const HOLE_COLUMNS = [2, 8] as const;
const BASS_BAR_COLUMN = 4;
const POST_COLUMN = 7;
const POST_STATION = 5;
// Strobel, Useful Measurements for Violin Makers, and Rossing (ed.),
// The Science of String Instruments, ch. 13: spruce linings and end blocks.
const LINING_THICKNESS = 0.002;
const LINING_HEIGHT = 0.006;
const LOWER_BLOCK_DEPTH = 0.014;
const UPPER_BLOCK_DEPTH = 0.015;
const LOWER_BLOCK_HALF_WIDTH = 0.045 / 2;
const UPPER_BLOCK_HALF_WIDTH = 0.05 / 2;

const PLATE_FRAME: MaterialFrame = {grainDirection: [0, 1, 0], radialDirection: [1, 0, 0]};
const CORPUS_LABEL = 'Violin corpus';
const CAVITY_LABEL = 'Body cavity';
const BACK_INNER_LAYER = 1;
const TOP_INNER_LAYER = 4;
const TOP_OUTER_LAYER = 5;

function subdivideStations(stations: readonly number[], subdivisions: number): Float64Array {
  return Float64Array.from({length: (stations.length - 1) * subdivisions + 1}, (_, index) => {
    const station = Math.floor(index / subdivisions);
    const fraction = (index % subdivisions) / subdivisions;
    return fraction === 0
      ? stations[station]
      : stations[station] * (1 - fraction) + stations[station + 1] * fraction;
  });
}

// A curtate cycloid provides the transverse recurve found in measured arches
// (Mottola, Savart Journal 1, 2011, Comparison of Arching Profiles).
function computeCrossArch(transverse: number, halfWidth: number, rise: number): number {
  const fraction = Math.abs(transverse);
  if (fraction >= 1 || rise <= 0) return 0;
  if (fraction === 0) return rise;
  const radius = halfWidth / Math.PI;
  const offset = Math.min(rise / 2, radius);
  let lower = 0;
  let upper = Math.PI;
  for (let iteration = 0; iteration < 28; iteration++) {
    const angle = (lower + upper) / 2;
    if (radius * angle + offset * Math.sin(angle) < fraction * halfWidth) lower = angle;
    else upper = angle;
  }
  return (rise / 2) * (1 + Math.cos((lower + upper) / 2));
}

function getBoundaryKeys(grid: StructuredGridMesh, width: number, length: number): string[] {
  const {mesh, nodeGridIndices} = grid;
  return Array.from({length: mesh.boundaryTriangles.length / 3}, (_, triangle) =>
    Array.from(mesh.boundaryTriangles.subarray(3 * triangle, 3 * triangle + 3), node => {
      const column = nodeGridIndices[3 * node];
      const row = nodeGridIndices[3 * node + 1];
      const layer = nodeGridIndices[3 * node + 2];
      return column + width * (row + length * layer);
    })
      .sort((first, second) => first - second)
      .join(':')
  );
}

/** Creates a free violin corpus with conforming glued rib joints and a radiating air cavity,
 * or its separate free plates for tap-tone analysis. Geometry is in metres. */
export function createViolinGeometry(parameters: ViolinParameters): InstrumentGeometry {
  const {
    kind,
    material,
    backMaterial,
    ribMaterial,
    assembly,
    length,
    upperBoutWidth,
    waistWidth,
    lowerBoutWidth,
    ribHeight,
    ribThickness,
    topThickness,
    backThickness,
    archHeight,
    bassBarHeight,
    soundPostDiameter,
    longitudinalSubdivisions,
    transverseSubdivisions
  } = resolveInstrumentParameters(parameters);
  for (const [label, dimension] of Object.entries({
    length,
    upperBoutWidth,
    waistWidth,
    lowerBoutWidth,
    ribHeight,
    ribThickness,
    topThickness,
    backThickness,
    archHeight,
    bassBarHeight
  })) {
    validatePositiveParameter(dimension, `Violin ${label}`);
  }
  if (bassBarHeight >= ribHeight / 2) {
    throw new RangeError('Violin bassBarHeight must be below half the rib height.');
  }
  if (
    !Number.isFinite(soundPostDiameter) ||
    soundPostDiameter < 0 ||
    soundPostDiameter >= waistWidth
  ) {
    throw new RangeError('Violin soundPostDiameter must be nonnegative and below the waist width.');
  }
  validateInstrumentCount(longitudinalSubdivisions, 'Violin longitudinalSubdivisions', 1, 2);
  validateInstrumentCount(transverseSubdivisions, 'Violin transverseSubdivisions', 1, 2);
  if (assembly !== 'corpus' && assembly !== 'free-plates') {
    throw new RangeError('Violin assembly must be corpus or free-plates.');
  }

  // The end-block faces already split the first and last outline intervals.
  // Leave those short spans unchanged during longitudinal refinement.
  const keepStation = (_value: number, index: number, coordinates: Float64Array) =>
    index === 0 ||
    index === coordinates.length - 1 ||
    (index >= longitudinalSubdivisions && index < coordinates.length - longitudinalSubdivisions);
  const widths = subdivideStations(
    [
      0.15 * lowerBoutWidth,
      0.704 * lowerBoutWidth,
      lowerBoutWidth,
      0.908 * lowerBoutWidth,
      1.21 * waistWidth,
      waistWidth,
      waistWidth,
      1.01 * waistWidth,
      0.82 * upperBoutWidth,
      upperBoutWidth,
      0.862 * upperBoutWidth,
      0.605 * upperBoutWidth,
      0.16 * upperBoutWidth
    ],
    longitudinalSubdivisions
  ).filter(keepStation);
  const lengthStations = subdivideStations(OUTLINE_STATIONS, longitudinalSubdivisions).filter(
    keepStation
  );
  const widthStations = subdivideStations(TRANSVERSE_STATIONS, transverseSubdivisions);
  const longitudinal = Float64Array.of(
    0,
    ...lengthStations.map(station => ribThickness + (length - 2 * ribThickness) * station),
    length
  );
  // Include the inner end-block faces in both meshes, at the same physical
  // positions at each resolution. Bounds keep custom small bodies meshable.
  const lowerBlockEnd =
    ribThickness + Math.min(LOWER_BLOCK_DEPTH, (longitudinal[2] - longitudinal[1]) / 2);
  const upperBlockStart =
    length -
    ribThickness -
    Math.min(
      UPPER_BLOCK_DEPTH,
      0.75 * (longitudinal[longitudinal.length - 2] - longitudinal[longitudinal.length - 3])
    );
  const rows = [
    ...longitudinal.subarray(0, 2),
    lowerBlockEnd,
    ...longitudinal.subarray(2, -2),
    upperBlockStart,
    ...longitudinal.subarray(-2)
  ];
  const transverse = Float64Array.of(-3, -2, ...widthStations, 2, 3);
  const widthDivisions = transverse.length - 1;
  const lengthDivisions = rows.length - 1;

  // The extra outline cells form the rib wall. Scale its transverse offset
  // by the local outline slope to approximate constant normal wall thickness.
  const outerHalfWidths = [...widths].map(width => width / 2);
  const widthAtLowerBlock =
    widths[0] +
    ((widths[1] - widths[0]) * (lowerBlockEnd - longitudinal[1])) /
      (longitudinal[2] - longitudinal[1]);
  const widthAtUpperBlock =
    widths[widths.length - 1] +
    ((widths[widths.length - 2] - widths[widths.length - 1]) *
      (longitudinal[longitudinal.length - 2] - upperBlockStart)) /
      (longitudinal[longitudinal.length - 2] - longitudinal[longitudinal.length - 3]);
  outerHalfWidths.splice(1, 0, widthAtLowerBlock / 2);
  outerHalfWidths.splice(outerHalfWidths.length - 1, 0, widthAtUpperBlock / 2);
  outerHalfWidths.unshift(widths[0] / 2);
  outerHalfWidths.push(widths[widths.length - 1] / 2);
  const ribInnerHalfWidths = outerHalfWidths.map((width, row) => {
    const before = Math.max(0, row - 1);
    const after = Math.min(lengthDivisions, row + 1);
    const slope = (outerHalfWidths[after] - outerHalfWidths[before]) / (rows[after] - rows[before]);
    return width - ribThickness * Math.hypot(1, slope);
  });
  const liningInnerHalfWidths = ribInnerHalfWidths.map(width => width - LINING_THICKNESS);
  if (2 * ribThickness >= length || liningInnerHalfWidths.some(width => width <= 0)) {
    throw new RangeError('Violin ribThickness and lining must fit inside the outline.');
  }

  const lowerBlockRow = 1;
  const upperBlockRow = lengthDivisions - 2;
  const liningHeight = Math.min(LINING_HEIGHT, ribHeight / 4);
  function computeBodyStation(position: number): number {
    return Math.max(0, Math.min(1, (position - ribThickness) / (length - 2 * ribThickness)));
  }
  const cellStations = rows.slice(1).map((end, row) => computeBodyStation((end + rows[row]) / 2));
  const postRow = rows.findIndex(
    position => Math.abs(computeBodyStation(position) - OUTLINE_STATIONS[POST_STATION]) < 1e-12
  );
  function isRib(column: number, row: number): boolean {
    return (
      column === 0 || column === widthDivisions - 1 || row === 0 || row === lengthDivisions - 1
    );
  }

  function isLining(column: number, layer: number): boolean {
    return (
      (column === 1 || column === widthDivisions - 2) &&
      (layer === BACK_INNER_LAYER || layer === TOP_INNER_LAYER - 1)
    );
  }

  function isEndBlock(column: number, row: number): boolean {
    if (row !== lowerBlockRow && row !== upperBlockRow) return false;
    const halfWidth = row === lowerBlockRow ? LOWER_BLOCK_HALF_WIDTH : UPPER_BLOCK_HALF_WIDTH;
    const transverseOuter = Math.max(
      Math.abs(transverse[column]),
      Math.abs(transverse[column + 1])
    );
    const width = Math.max(liningInnerHalfWidths[row], liningInnerHalfWidths[row + 1]);
    return transverseOuter <= 1 && transverseOuter * width <= halfWidth;
  }

  function isHole(column: number, row: number): boolean {
    const station = Math.floor((column - 2) / transverseSubdivisions);
    return (
      (station === HOLE_COLUMNS[0] || station === HOLE_COLUMNS[1]) &&
      cellStations[row] >= OUTLINE_STATIONS[4] &&
      cellStations[row] < OUTLINE_STATIONS[7]
    );
  }

  function isBassBar(column: number, row: number): boolean {
    return (
      Math.floor((column - 2) / transverseSubdivisions) === BASS_BAR_COLUMN &&
      cellStations[row] >= OUTLINE_STATIONS[2] &&
      cellStations[row] < OUTLINE_STATIONS[10]
    );
  }

  function computePlateSection(transversePosition: number, station: number, halfWidth: number) {
    // Curtin, VSA Papers 1(2), 2006, describes ~3 mm between the f-holes
    // tapering to ~2.4 mm in the bouts. The back has a thicker central island.
    const central = Math.sin(Math.PI * station) ** 2;
    const crossGrain = 1 - transversePosition ** 2;
    const topGraduated = topThickness * (0.89 + 0.11 * central * crossGrain);
    const backGraduated = backThickness * (0.73 + 0.27 * central ** 2 * crossGrain ** 2);
    const topArch = computeCrossArch(
      transversePosition,
      halfWidth,
      (archHeight - topThickness) * central
    );
    const backArch = computeCrossArch(
      transversePosition,
      halfWidth,
      (archHeight - backThickness) * central
    );
    return {topGraduated, backGraduated, topArch, backArch};
  }

  const layers = Float64Array.of(0, 1, 2, 3, 4, 5);
  const grid = {
    divisions: [widthDivisions, lengthDivisions, layers.length - 1] as const,
    axisCoordinates: [transverse, Float64Array.from(rows), layers] as const,
    mapPosition(position: Float64Array, [column, row, layer]: readonly [number, number, number]) {
      const transversePosition = Math.max(-1, Math.min(1, position[0]));
      const station = computeBodyStation(position[1]);
      const halfWidth = liningInnerHalfWidths[row];
      const {topGraduated, backGraduated, topArch, backArch} = computePlateSection(
        transversePosition,
        station,
        halfWidth
      );
      const barStart = OUTLINE_STATIONS[2];
      const barEnd = OUTLINE_STATIONS[10];
      const barFraction = Math.max(0, Math.min(1, (station - barStart) / (barEnd - barStart)));
      // Taper the glued bar towards its ends, keeping a finite 1 mm end facet.
      const barDepth =
        Math.min(0.001, bassBarHeight) +
        (bassBarHeight - Math.min(0.001, bassBarHeight)) * Math.sin(Math.PI * barFraction);
      const width =
        Math.abs(transverse[column]) === 3
          ? outerHalfWidths[row]
          : Math.abs(transverse[column]) === 2
            ? ribInnerHalfWidths[row]
            : halfWidth;
      position[0] = transversePosition * width;
      position[2] = [
        -backArch - backGraduated,
        -backArch,
        -backArch + liningHeight,
        ribHeight +
          topArch -
          (transversePosition >= TRANSVERSE_STATIONS[BASS_BAR_COLUMN] &&
          transversePosition <= TRANSVERSE_STATIONS[BASS_BAR_COLUMN + 1]
            ? barDepth
            : liningHeight),
        ribHeight + topArch,
        ribHeight + topArch + topGraduated
      ][layer];
    }
  };
  const isTop = (column: number, row: number, layer: number) =>
    (layer === TOP_INNER_LAYER && !isHole(column, row)) ||
    (layer === TOP_INNER_LAYER - 1 && isBassBar(column, row));
  const bridgeFraction = 0.45;
  const excitationPoints: InstrumentGeometry['excitationPoints'] = [
    {
      label: 'Bridge',
      position: [0, bridgeFraction * length, ribHeight + archHeight]
    }
  ];
  const listener: InstrumentGeometry['listener'] = {position: [0, length / 2, 1]};

  if (assembly === 'free-plates') {
    const top = createStructuredGridTetrahedralMesh({...grid, includeCell: isTop});
    const back = createStructuredGridTetrahedralMesh({
      ...grid,
      includeCell: (_column, _row, layer) => layer === 0
    });
    return {
      kind,
      solids: [
        {label: 'Top plate and bass bar', mesh: top.mesh, material, materialFrame: PLATE_FRAME},
        {label: 'Back plate', mesh: back.mesh, material: backMaterial, materialFrame: PLATE_FRAME}
      ],
      membranes: [],
      fluids: [],
      interfaces: [],
      excitationPoints,
      listener
    };
  }

  function isCorpus(column: number, row: number, layer: number): boolean {
    return (
      layer === 0 ||
      isTop(column, row, layer) ||
      isRib(column, row) ||
      (layer < TOP_INNER_LAYER && (isLining(column, layer) || isEndBlock(column, row)))
    );
  }
  const corpus = createStructuredGridTetrahedralMesh({...grid, includeCell: isCorpus});
  const cavity = createStructuredGridTetrahedralMesh({
    ...grid,
    includeCell: (column, row, layer) => !isCorpus(column, row, layer)
  });

  const cellsPerLayer = widthDivisions * lengthDivisions;
  const back = {material: backMaterial};
  const ribMaterials = new Map<number, SolidElementMaterial>();
  const liningMaterials = new Map<number, SolidElementMaterial>();
  const endBlock: SolidElementMaterial = {
    material: VIOLIN_SPRUCE,
    materialFrame: {grainDirection: [0, 0, 1], radialDirection: [1, 0, 0]}
  };
  const elementMaterials = Array.from(corpus.cellOfElement, cell => {
    const layer = Math.floor(cell / cellsPerLayer);
    if (layer === 0) return back;
    const footprint = cell % cellsPerLayer;
    const row = Math.floor(footprint / widthDivisions);
    const column = footprint % widthDivisions;
    if (isTop(column, row, layer)) return undefined;
    const isMaple = isRib(column, row);
    if (!isMaple && isEndBlock(column, row)) return endBlock;
    const materials = isMaple ? ribMaterials : liningMaterials;
    let rib = materials.get(footprint);
    if (!rib) {
      // Bent maple runs around the outline, with the radial axis in the plane
      // of a quarter-sawn rib (vertical) and the tangential axis through it.
      const side = column < widthDivisions / 2 ? -1 : 1;
      rib = {
        material: isMaple ? ribMaterial : VIOLIN_SPRUCE,
        materialFrame: {
          grainDirection:
            row === 0 || row === lengthDivisions - 1
              ? [1, 0, 0]
              : [
                  side * (outerHalfWidths[row + 1] - outerHalfWidths[row]),
                  rows[row + 1] - rows[row],
                  0
                ],
          radialDirection: [0, 0, 1]
        }
      };
      materials.set(footprint, rib);
    }
    return rib;
  });

  const springNodes: [number, number] = [-1, -1];
  for (let node = 0; node < corpus.mesh.nodeCount; node++) {
    const [column, row, layer] = corpus.nodeGridIndices.subarray(3 * node, 3 * node + 3);
    if (column === 2 + POST_COLUMN * transverseSubdivisions && row === postRow) {
      if (layer === BACK_INNER_LAYER) springNodes[0] = node;
      if (layer === TOP_INNER_LAYER) springNodes[1] = node;
    }
  }
  // Strobel's nominal 6 mm spruce post, linearized about its installed contact.
  // Axial stiffness EA/L uses the actual arch-to-arch span. End contact is a
  // point and the link neglects soundpost inertia and bending.
  const postLength =
    corpus.mesh.nodePositions[3 * springNodes[1] + 2] -
    corpus.mesh.nodePositions[3 * springNodes[0] + 2];
  const postModulus = VIOLIN_SPRUCE.youngsModulus;
  const axialSprings =
    soundPostDiameter === 0
      ? []
      : [
          {
            nodes: springNodes,
            stiffness: (postModulus * Math.PI * (soundPostDiameter / 2) ** 2) / postLength
          }
        ];

  const openingFaces: [number[], number[]] = [[], []];
  for (let offset = 0; offset < cavity.mesh.boundaryTriangles.length; offset += 3) {
    const nodes = cavity.mesh.boundaryTriangles.subarray(offset, offset + 3);
    if (nodes.every(node => cavity.nodeGridIndices[3 * node + 2] === TOP_OUTER_LAYER)) {
      const hole = cavity.mesh.nodePositions[3 * nodes[0]] < 0 ? 0 : 1;
      openingFaces[hole].push(offset / 3);
    }
  }
  const openings = openingFaces.map((faces, hole) => {
    const boundaryTriangles = Uint32Array.from(faces);
    return {
      kind: 'open-end' as const,
      label: hole === 0 ? 'Bass f-hole' : 'Treble f-hole',
      boundaryTriangles,
      radius: computeEquivalentRadius(computeBoundaryTriangleArea(cavity.mesh, boundaryTriangles)),
      flange: 'flanged' as const
    };
  });
  const cavityFaces = new Set(getBoundaryKeys(cavity, transverse.length, rows.length));
  const wetted = getBoundaryKeys(corpus, transverse.length, rows.length).flatMap((key, index) =>
    cavityFaces.has(key) ? [index] : []
  );

  return {
    kind,
    solids: [
      {
        label: CORPUS_LABEL,
        mesh: corpus.mesh,
        material,
        materialFrame: PLATE_FRAME,
        elementMaterials,
        axialSprings
      }
    ],
    membranes: [],
    fluids: [
      {label: CAVITY_LABEL, mesh: cavity.mesh, boundaryConditions: openings, enclosed: true}
    ],
    interfaces: [
      {
        structureLabel: CORPUS_LABEL,
        fluidLabel: CAVITY_LABEL,
        side: 'all',
        region: {kind: 'all'},
        boundaryTriangles: Uint32Array.from(wetted)
      }
    ],
    excitationPoints,
    listener
  };
}
