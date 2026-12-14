// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/*
 * A fluid potential φ gives v = ∇φ and p = −ρφ̇. The two outward-normal interface
 * loads are equal and opposite in power: −ρLᵀφ̇ in the structural equation and
 * +ρL u̇ in the fluid equation. Here L = ∫ N_f (N_s·n_s)ᵀ dS. In mass-normalized
 * modes Γ_ab = ρ∫(Φ_a·n_s) Ψ_b dS in s⁻¹. The units of Φ and Ψ are kg⁻¹ᐟ² and
 * m kg⁻¹ᐟ² s⁻¹, respectively. The coupled system uses energy coordinates
 * [q̇, ṙ, Ω_s q, Ω_f⁺ r⁺] so its undamped generator is skew and the energy is
 * half the squared state norm. A closed cavity's uniform mode retains its
 * velocity row and contributes compression stiffness. Damping is the first-order
 * average over each Schur pair, appropriate for lightly damped isolated modes.
 */

import {computeBeamCharacteristicRoots} from '../bar-modes';
import type {SolidModalOptions} from '../finite-element/solid-modal-model';
import type {Vector3Tuple} from '../modal-model';
import {createAcousticModalModel} from '../structural-acoustic/acoustic-modal-model';
import {
  type CoupledModalSystem,
  createCoupledModalSystem
} from '../structural-acoustic/coupled-modal-system';
import {createMembraneStructuralPart} from '../structural-acoustic/membrane-finite-element';
import type {
  AcousticModalModel,
  StructuralAcousticInterface,
  StructuralModalPart
} from '../structural-acoustic/structural-acoustic-types';
import {
  createSolidStructuralPart,
  selectSurfaceSamples
} from '../structural-acoustic/structural-parts';
import {createChurchBellGeometry, createTubularBellGeometry} from './bell-geometry';
import {createHarpGeometry} from './harp-geometry';
import {computeInstrumentCacheKey} from './instrument-cache-key';
import {
  type InstrumentGeometry,
  type InstrumentModalSystemOptions,
  type InstrumentParameters,
  type ResolvedInstrumentParameters,
  resolveInstrumentModalOptions,
  resolveInstrumentParameters,
  type WettedRegion
} from './instrument-geometry-types';
import {createMarimbaGeometry} from './marimba-geometry';
import {createTimpaniGeometry} from './timpani-geometry';
import {createViolinGeometry} from './violin-geometry';

/** Transferable instrument modal data in SI units, with wall-clock diagnostics in seconds. */
export interface InstrumentModalSystemResult {
  cacheKey: string;
  parameters: ResolvedInstrumentParameters;
  geometryKind: InstrumentGeometry['kind'];
  parts: StructuralModalPart[];
  fluids: AcousticModalModel[];
  interfaces: StructuralAcousticInterface[];
  system: CoupledModalSystem;
  listener: InstrumentGeometry['listener'];
  excitationPoints: InstrumentGeometry['excitationPoints'];
  timings: {
    /** Includes any preliminary FEM solves used to tune the geometry. */
    meshingSeconds: number;
    structuralSeconds: number[];
    fluidSeconds: number[];
    couplingSeconds: number;
    totalSeconds: number;
  };
  degreeCounts: {structural: number[]; fluid: number[]};
}

function createInstrumentGeometry(parameters: InstrumentParameters): InstrumentGeometry {
  switch (parameters.kind) {
    case 'marimba-bar':
      return createMarimbaGeometry(parameters);
    case 'timpani':
      return createTimpaniGeometry(parameters);
    case 'violin-body':
      return createViolinGeometry(parameters);
    case 'harp-soundbox':
      return createHarpGeometry(parameters);
    case 'church-bell':
      return createChurchBellGeometry(parameters);
    case 'tubular-bell':
      return createTubularBellGeometry(parameters);
  }
}

function includesPosition(region: WettedRegion, position: Vector3Tuple): boolean {
  return (
    region.kind === 'all' ||
    (Math.abs(position[2] - region.elevation) <= region.tolerance &&
      Math.max(Math.abs(position[0]), Math.abs(position[1])) <= (region.halfWidth ?? Infinity))
  );
}

function selectInstrumentInterfaces(
  geometry: InstrumentGeometry,
  parts: StructuralModalPart[]
): StructuralAcousticInterface[] {
  return geometry.interfaces.map(
    ({structureLabel, fluidLabel, side, region, boundaryTriangles}) => {
      const partIndex = parts.findIndex(part => part.label === structureLabel);
      const fluidIndex = geometry.fluids.findIndex(fluid => fluid.label === fluidLabel);
      const {surface} = parts[partIndex];
      let surfaceSampleIndices: Uint32Array;
      if (boundaryTriangles) {
        // Solid boundary quadrature keeps mesh face order. Exact matching includes
        // the vertical ribs and slot walls as well as both inside plate faces.
        const samplesPerTriangle =
          surface.sampleCount / (geometry.solids[partIndex].mesh.boundaryTriangles.length / 3);
        surfaceSampleIndices = Uint32Array.from(
          {length: boundaryTriangles.length * samplesPerTriangle},
          (_, index) =>
            boundaryTriangles[Math.floor(index / samplesPerTriangle)] * samplesPerTriangle +
            (index % samplesPerTriangle)
        );
      } else {
        surfaceSampleIndices = selectSurfaceSamples(surface, (position, normal) => {
          // The tolerance excludes nominally vertical sidewalls on mapped meshes.
          const matchesSide =
            side === 'all' || (side === 'upper' ? normal[2] > 1e-9 : normal[2] < -1e-9);
          return matchesSide && includesPosition(region, position);
        });
      }
      if (surfaceSampleIndices.length === 0) {
        throw new Error(
          `Instrument interface ${structureLabel} → ${fluidLabel} has no wetted quadrature.`
        );
      }
      return {partIndex, fluidIndex, surfaceSampleIndices};
    }
  );
}

function getSolidEigenOptions(
  parameters: ResolvedInstrumentParameters
): SolidModalOptions['eigenOptions'] {
  if (parameters.kind === 'tubular-bell') {
    const {material, length, radius, innerRadius} = parameters;
    // Scale the negative shift by the free-free beam's first elastic rate
    // squared. In a very slender tube the generic shell-thickness estimate
    // puts the factorization too close to the six rigid-body poles.
    const [root] = computeBeamCharacteristicRoots('free-free', 1);
    const squaredRadiusOfGyration = (radius ** 2 + innerRadius ** 2) / 4;
    const eigenvalue =
      ((root / length) ** 4 * squaredRadiusOfGyration * material.youngsModulus) / material.density;
    return {shift: -0.1 * eigenvalue};
  }
  if (parameters.kind === 'violin-body') {
    // A thin plate's bending rate scales as sqrt(E/ρ) h/L². A negative
    // shift on that scale regularizes the six rigid motions and remains
    // below the first elastic eigenvalue of the free plates and corpus.
    const {material, length, topThickness} = parameters;
    const bendingRate =
      (Math.PI * Math.sqrt(material.youngsModulus / material.density) * topThickness) / length ** 2;
    return {shift: -(bendingRate ** 2)};
  }
  return undefined;
}

/** Collects each ordinary ArrayBuffer once for a structured-clone transfer list.
 * Transfers move ownership of the numeric arrays to the recipient. */
export function collectInstrumentTransferables(result: InstrumentModalSystemResult): ArrayBuffer[] {
  const buffers = new Set<ArrayBuffer>();
  const visited = new Set<object>();
  function collect(value: unknown): void {
    if (!value || typeof value !== 'object' || visited.has(value)) return;
    visited.add(value);
    if (ArrayBuffer.isView(value)) {
      if (value.buffer instanceof ArrayBuffer) buffers.add(value.buffer);
    } else if (value instanceof ArrayBuffer) {
      buffers.add(value);
    } else {
      for (const child of Object.values(value)) collect(child);
    }
  }
  collect(result);
  return [...buffers];
}

/** Meshes, solves and couples an instrument synchronously for use in a Worker.
 * Geometry is in metres, modes are in Hz and timings are in seconds. */
export function buildInstrumentModalSystem(
  parameters: InstrumentParameters,
  options?: InstrumentModalSystemOptions
): InstrumentModalSystemResult {
  const start = Date.now();
  const resolved = resolveInstrumentParameters(parameters);
  const cacheKey = computeInstrumentCacheKey(resolved, options);
  const {structuralModeCount, fluidModeCount, maximumFrequency} = resolveInstrumentModalOptions(
    resolved.kind,
    options
  );
  const geometry = createInstrumentGeometry(resolved);
  const eigenOptions = getSolidEigenOptions(resolved);
  const meshingSeconds = (Date.now() - start) / 1000;
  const structuralSeconds: number[] = [];
  const fluidSeconds: number[] = [];
  const parts = [
    ...geometry.solids.map(solid => {
      const partStart = Date.now();
      const part = createSolidStructuralPart({
        ...solid,
        modeCount: structuralModeCount,
        eigenOptions
      });
      structuralSeconds.push((Date.now() - partStart) / 1000);
      return part;
    }),
    ...geometry.membranes.map(membrane => {
      const partStart = Date.now();
      const part = createMembraneStructuralPart({...membrane, modeCount: structuralModeCount});
      structuralSeconds.push((Date.now() - partStart) / 1000);
      return part;
    })
  ];
  const fluids = geometry.fluids.map(fluid => {
    const fluidStart = Date.now();
    const model = createAcousticModalModel({
      ...fluid,
      modeCount: fluidModeCount,
      // The air neck and bulk have very different element sizes. A relative
      // residual of 1e-7 is well below the cavity mesh error.
      eigenOptions: resolved.kind === 'violin-body' ? {tolerance: 1e-7} : undefined
    });
    fluidSeconds.push((Date.now() - fluidStart) / 1000);
    return model;
  });
  const couplingStart = Date.now();
  const interfaces = selectInstrumentInterfaces(geometry, parts);
  const enclosedFluidIndices = geometry.fluids.flatMap(({enclosed}, index) =>
    enclosed ? [index] : []
  );
  const system = createCoupledModalSystem({
    parts,
    fluids,
    interfaces,
    enclosedFluidIndices,
    maximumFrequency
  });
  return {
    cacheKey,
    parameters: resolved,
    geometryKind: geometry.kind,
    parts,
    fluids,
    interfaces,
    system,
    listener: geometry.listener,
    excitationPoints: geometry.excitationPoints,
    timings: {
      meshingSeconds,
      structuralSeconds,
      fluidSeconds,
      couplingSeconds: (Date.now() - couplingStart) / 1000,
      totalSeconds: (Date.now() - start) / 1000
    },
    degreeCounts: {
      structural: parts.map(({statistics}) => statistics.degreeCount),
      fluid: fluids.map(({statistics}) => statistics.degreeCount)
    }
  };
}
