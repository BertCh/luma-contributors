// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {SolidAssemblyOptions} from '../finite-element/tetrahedral-elements';
import {
  MATERIALS,
  type MaterialName,
  type MaterialProperties,
  VIOLIN_MAPLE,
  VIOLIN_SPRUCE
} from '../materials';
import type {TetrahedralMesh} from '../mesh/tetrahedral-mesh';
import type {Vector3Tuple} from '../modal-model';
import type {
  AcousticBoundaryCondition,
  RadiationListener
} from '../structural-acoustic/structural-acoustic-types';
import type {TriangleMesh2D} from './disk-triangle-mesh';

/** Rectangular bar and under-bar resonator dimensions in metres. */
export interface MarimbaParameters {
  kind: 'marimba-bar';
  material?: MaterialName | MaterialProperties;
  length?: number;
  width?: number;
  thickness?: number;
  tubeRadius?: number;
  tubeLength?: number | 'tuned';
  gap?: number;
  /** Nominal longitudinal cell count. The mesh includes the resonator footprint edges. */
  barLengthDivisions?: number;
  tubeHeightDivisions?: number;
}

/** Timpani geometry in metres, membrane tension in N/m and surface density in kg/m². */
export interface TimpaniParameters {
  kind: 'timpani';
  material?: MaterialName | MaterialProperties;
  diameter?: number;
  depth?: number;
  tension?: number;
  surfaceDensity?: number;
  ventRadius?: number;
  headRings?: number;
  airAngularDivisions?: number;
  airHeightDivisions?: number;
}

/** Violin outline, arch heights, plate and rib dimensions in metres. */
export interface ViolinParameters {
  kind: 'violin-body';
  /** Wood for the top plate and bass bar. Defaults to orthotropic spruce. */
  material?: MaterialName | MaterialProperties;
  backMaterial?: MaterialName | MaterialProperties;
  ribMaterial?: MaterialName | MaterialProperties;
  /** The default corpus is glued to the ribs. Free plates omit ribs, post and cavity. */
  assembly?: 'corpus' | 'free-plates';
  length?: number;
  upperBoutWidth?: number;
  waistWidth?: number;
  lowerBoutWidth?: number;
  ribHeight?: number;
  ribThickness?: number;
  topThickness?: number;
  backThickness?: number;
  /** Exterior crest height above the plate’s rim glue plane. */
  archHeight?: number;
  bassBarHeight?: number;
  /** Spruce soundpost diameter, or zero to omit the link. */
  soundPostDiameter?: number;
  /** Subdivisions per outline station interval. */
  longitudinalSubdivisions?: number;
  /** Subdivisions per transverse interval, including the f-hole slots. */
  transverseSubdivisions?: number;
}

/** Harp soundbox dimensions and linearly varying soundboard thickness in metres. */
export interface HarpParameters {
  kind: 'harp-soundbox';
  material?: MaterialName | MaterialProperties;
  length?: number;
  trebleWidth?: number;
  bassWidth?: number;
  trebleDepth?: number;
  bassDepth?: number;
  trebleThickness?: number;
  bassThickness?: number;
  backThickness?: number;
  holeCount?: number;
  /** Aperture width in metres at the exterior of the back. */
  holeWidth?: number;
  /** Aperture length in metres along the body. */
  holeLength?: number;
  widthDivisions?: number;
}

/** Church bell lip diameter in metres and dimensionless mesh counts. */
export interface ChurchBellParameters {
  kind: 'church-bell';
  material?: MaterialName | MaterialProperties;
  lipDiameter?: number;
  angularDivisions?: number;
  profileDivisions?: number;
}

/** Open tubular bell dimensions in metres and dimensionless mesh counts. */
export interface TubularBellParameters {
  kind: 'tubular-bell';
  material?: MaterialName | MaterialProperties;
  length?: number;
  radius?: number;
  innerRadius?: number;
  angularDivisions?: number;
  heightDivisions?: number;
}

/** Instrument description using SI dimensions, optionally with explicit materials. */
export type InstrumentParameters =
  | MarimbaParameters
  | TimpaniParameters
  | ViolinParameters
  | HarpParameters
  | ChurchBellParameters
  | TubularBellParameters;

/** Data-only selector for wetted quadrature, with distances in metres. A plane's
 * optional square footprint is centred at x = y = 0. */
export type WettedRegion =
  | {kind: 'all'}
  | {kind: 'plane'; elevation: number; tolerance: number; halfWidth?: number};

/** Transferable parts and interface descriptions in SI units. Upper and lower faces
 * have positive and negative outward z normals, respectively. */
export interface InstrumentGeometry {
  kind: InstrumentParameters['kind'];
  solids: (Pick<SolidAssemblyOptions, 'materialFrame' | 'elementMaterials' | 'axialSprings'> & {
    label: string;
    mesh: TetrahedralMesh;
    material: MaterialProperties;
    fixedNodes?: Uint32Array;
  })[];
  membranes: {
    label: string;
    mesh: TriangleMesh2D;
    tension: number;
    surfaceDensity: number;
    elevation: number;
    lossFactor?: number;
  }[];
  fluids: {
    label: string;
    mesh: TetrahedralMesh;
    boundaryConditions: AcousticBoundaryCondition[];
    /** Wetted structural samples are excluded from direct exterior radiation. */
    enclosed: boolean;
  }[];
  interfaces: {
    structureLabel: string;
    fluidLabel: string;
    side: 'upper' | 'lower' | 'all';
    region: WettedRegion;
    /** Exact wetted faces in the structural mesh's boundary triangle order. */
    boundaryTriangles?: Uint32Array;
  }[];
  excitationPoints: {label: string; position: Vector3Tuple}[];
  listener: RadiationListener;
}

type ResolvedMaterial<Parameters> = Omit<Required<Parameters>, 'material'> & {
  material: MaterialProperties;
};

/** Fully specified instrument geometry and SI material properties used to build and hash it. @internal */
export type ResolvedInstrumentParameters<
  Parameters extends InstrumentParameters = InstrumentParameters
> = Parameters extends ViolinParameters
  ? Omit<ResolvedMaterial<Parameters>, 'backMaterial' | 'ribMaterial'> & {
      backMaterial: MaterialProperties;
      ribMaterial: MaterialProperties;
    }
  : ResolvedMaterial<Parameters>;

function resolveMaterial(material: MaterialName | MaterialProperties): MaterialProperties {
  const {name, density, youngsModulus, poissonRatio, lossFactor, orthotropic} =
    typeof material === 'string' ? MATERIALS[material] : material;
  return {
    name,
    density,
    youngsModulus,
    poissonRatio,
    lossFactor,
    ...(orthotropic && {orthotropic})
  };
}

// Biaxially oriented PET, Mylar physical properties bulletin, DuPont Teijin Films.
// The effective tensile stiffness of a prestressed ideal membrane comes from tension.
const POLYESTER = {
  name: 'PET (Mylar)',
  density: 1390,
  youngsModulus: 4.8e9,
  poissonRatio: 0.38,
  lossFactor: 0.02
};

/** Resolves instrument dimensions in metres, tension in N/m and structural material in SI units. @internal */
export function resolveInstrumentParameters<Parameters extends InstrumentParameters>(
  parameters: Parameters
): ResolvedInstrumentParameters<Parameters>;
export function resolveInstrumentParameters(
  parameters: InstrumentParameters
): ResolvedInstrumentParameters {
  const {kind} = parameters;
  switch (kind) {
    case 'marimba-bar': {
      // Rossing, Science of Percussion Instruments (2000), marimba chapter:
      // straight rosewood beam and stopped quarter-wave resonator. These are representative
      // dimensions for a low-register blank, without a tuning undercut or suspension cord.
      const width = parameters.width ?? 0.06;
      return {
        kind,
        material: resolveMaterial(parameters.material ?? 'wood-rosewood'),
        length: parameters.length ?? 0.45,
        width,
        thickness: parameters.thickness ?? 0.018,
        // The square of equivalent area fits under the bar with a small side margin.
        tubeRadius: parameters.tubeRadius ?? (width / Math.sqrt(Math.PI)) * 0.9,
        gap: parameters.gap ?? 0.02,
        tubeLength: parameters.tubeLength ?? 'tuned',
        barLengthDivisions: parameters.barLengthDivisions ?? 12,
        tubeHeightDivisions: parameters.tubeHeightDivisions ?? 10
      };
    }
    case 'timpani': {
      // Rossing, The Physics of Kettledrums, Scientific American (1982), 26-inch kettle,
      // approximately 0.14 m³. The default tension gives a concert pitch in the low register.
      const diameter = parameters.diameter ?? 0.65;
      const material = resolveMaterial(parameters.material ?? POLYESTER);
      return {
        kind,
        material,
        diameter,
        depth: parameters.depth ?? (0.62 / 0.65) * diameter,
        tension: parameters.tension ?? 1700,
        surfaceDensity: parameters.surfaceDensity ?? material.density * (0.26 / POLYESTER.density),
        ventRadius: parameters.ventRadius ?? 0,
        headRings: parameters.headRings ?? 7,
        airAngularDivisions: parameters.airAngularDivisions ?? 21,
        airHeightDivisions: parameters.airHeightDivisions ?? 5
      };
    }
    case 'violin-body':
      // Strobel, Useful Measurements for Violin Makers, full-size violin dimensions.
      // Rounded Betts Stradivari outline: 356 mm long, 168.5/208 mm bouts.
      // Nia et al. (2015), doi:10.1098/rspa.2014.0905, f-hole geometry and air resonance.
      return {
        kind,
        material: resolveMaterial(parameters.material ?? VIOLIN_SPRUCE),
        backMaterial: resolveMaterial(parameters.backMaterial ?? VIOLIN_MAPLE),
        ribMaterial: resolveMaterial(parameters.ribMaterial ?? VIOLIN_MAPLE),
        assembly: parameters.assembly ?? 'corpus',
        length: parameters.length ?? 0.356,
        upperBoutWidth: parameters.upperBoutWidth ?? 0.168,
        waistWidth: parameters.waistWidth ?? 0.11,
        lowerBoutWidth: parameters.lowerBoutWidth ?? 0.208,
        ribHeight: parameters.ribHeight ?? 0.031,
        ribThickness: parameters.ribThickness ?? 0.0011,
        topThickness: parameters.topThickness ?? 0.0028,
        backThickness: parameters.backThickness ?? 0.0035,
        archHeight: parameters.archHeight ?? 0.015,
        bassBarHeight: parameters.bassBarHeight ?? 0.009,
        soundPostDiameter: parameters.soundPostDiameter ?? 0.006,
        longitudinalSubdivisions: parameters.longitudinalSubdivisions ?? 1,
        transverseSubdivisions: parameters.transverseSubdivisions ?? 1
      };
    case 'harp-soundbox':
      // Le Carrou et al., Identification of A0 and T1 Modes in the Concert Harp
      // (JASA 2007), measured about 0.029 m³ of air and a 6 mm shell. The trapezoid
      // spans representative pedal-harp widths; Camac's concert boards taper 2–10 mm.
      return {
        kind,
        material: resolveMaterial(parameters.material ?? 'spruce'),
        length: parameters.length ?? 1.2,
        trebleWidth: parameters.trebleWidth ?? 0.09,
        bassWidth: parameters.bassWidth ?? 0.44,
        trebleDepth: parameters.trebleDepth ?? 0.034,
        bassDepth: parameters.bassDepth ?? 0.121,
        trebleThickness: parameters.trebleThickness ?? 0.0025,
        bassThickness: parameters.bassThickness ?? 0.01,
        backThickness: parameters.backThickness ?? 0.006,
        holeCount: parameters.holeCount ?? 4,
        holeWidth: parameters.holeWidth ?? 0.05,
        holeLength: parameters.holeLength ?? 0.045,
        widthDivisions: parameters.widthDivisions ?? 4
      };
    case 'church-bell':
      return {
        kind,
        material: resolveMaterial(parameters.material ?? 'bronze-bell'),
        lipDiameter: parameters.lipDiameter ?? 0.5,
        angularDivisions: parameters.angularDivisions ?? 18,
        profileDivisions: parameters.profileDivisions ?? 18
      };
    case 'tubular-bell': {
      // Fletcher & Rossing, The Physics of Musical Instruments (1998), bar
      // percussion chapter: freely suspended hollow cylindrical chimes.
      const radius = parameters.radius ?? 0.02;
      return {
        kind,
        material: resolveMaterial(parameters.material ?? 'brass'),
        length: parameters.length ?? 1,
        radius,
        innerRadius: parameters.innerRadius ?? 0.85 * radius,
        // 24 facets retain the circular section's radius of gyration within 0.6%.
        angularDivisions: parameters.angularDivisions ?? 24,
        heightDivisions: parameters.heightDivisions ?? 12
      };
    }
  }
}

/** Validates bounds on a dimensionless mesh count before allocating a Worker mesh. @internal */
export function validateInstrumentCount(
  value: number,
  name: string,
  minimum: number,
  maximum: number
): void {
  if (!Number.isInteger(value) || value < minimum || value > maximum) {
    throw new RangeError(`${name} must be an integer between ${minimum} and ${maximum}.`);
  }
}

/** Modal basis sizes per part and cavity and an optional coupled cutoff in Hz. */
export interface InstrumentModalSystemOptions {
  structuralModeCount?: number;
  fluidModeCount?: number;
  maximumFrequency?: number;
}

/** Resolves dimensionless basis sizes and the coupled cutoff in Hz. @internal */
export function resolveInstrumentModalOptions(
  kind: InstrumentParameters['kind'],
  options: InstrumentModalSystemOptions = {}
): {structuralModeCount: number; fluidModeCount: number; maximumFrequency?: number} {
  const structuralModeCount =
    options.structuralModeCount ?? (kind === 'church-bell' ? 22 : kind === 'timpani' ? 18 : 8);
  const hasFluid = kind !== 'church-bell' && kind !== 'tubular-bell';
  const fluidModeCount = hasFluid ? (options.fluidModeCount ?? (kind === 'timpani' ? 36 : 10)) : 0;
  const maximumFrequency =
    options.maximumFrequency === Infinity ? undefined : options.maximumFrequency;
  validateInstrumentCount(structuralModeCount, 'Instrument structuralModeCount', 0, 40);
  validateInstrumentCount(fluidModeCount, 'Instrument fluidModeCount', 0, 80);
  if (maximumFrequency !== undefined && !(maximumFrequency >= 0)) {
    throw new RangeError('Instrument maximumFrequency must be nonnegative in Hz.');
  }
  return {structuralModeCount, fluidModeCount, maximumFrequency};
}
