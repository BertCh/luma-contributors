---
title: Modal analysis
description: Compute resonant frequencies, damping, and structural mode shapes analytically or with finite elements.
---

<!--
SPDX-License-Identifier: MIT
SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
-->

# Modal analysis

Import from `@luma-contributors/acoustics/modal-analysis`. Compute the natural modes of a
structure from its geometry, material, and supports. Use the frequency functions when you
need partials only. The model builders also sample the shapes and provide damping ratios
and radiation weights for [synthesis and animation](./README.md#shared-modal-data).

## Choose an API

| Task | API |
| --- | --- |
| Model a pinned string | `computeStringFrequencies`, `computeStringInharmonicity`, and `createStringModalModel`. Solve for a target pitch with `solveStringTensionForFrequency` or `solveStringLengthForFrequency`. |
| Model a bending bar | `computeBarFrequencies` and `createBarModalModel` for uniform sections or supported undercut profiles. Use `solveBarLengthForFrequency`, `solveBarThicknessForFrequency`, or `solveBarUndercutForPartialRatios` to tune the geometry. |
| Model a membrane or plate | `computeMembraneFrequencies`, `createMembraneModalModel`, `solveMembraneTensionForFrequency`, and the `computeCircularPlateFrequencies`, `computeRectangularPlateFrequencies`, `createCircularPlateModalModel`, and `createRectangularPlateModalModel` functions. |
| Model a custom structure | `createBeamModalModel` for a varying beam, `createSolidModalModel` for a tetrahedral mesh, and `createAxisymmetricModalModel` for a revolved cross-section. `createChurchBellProfile` and `solveBellScaleForFrequency` provide bell geometry and uniform scaling. |
| Solve assembled matrix systems | `solveGeneralizedSymmetricEigenproblem` for dense matrices and `solveSparseGeneralizedEigenproblem` for sparse matrices, with `SparseMatrixBuilder` for assembly. |
| Compute loss and radiation | `computeDampingRatios`, `computeDecayTime60`, `computeRadiationWeightsFromSurface`, `computeThinBodyRadiationWeights`, `computeModalMultipoleMoments`, and `computeRadiationDampingRatios`. |

```ts
import {
  createMembraneModalModel,
  solveMembraneTensionForFrequency
} from '@luma-contributors/acoustics/modal-analysis';

const geometry = {radius: 0.2, arealDensity: 0.5};
const tension = solveMembraneTensionForFrequency({...geometry, frequency: 120});
const model = createMembraneModalModel({...geometry, tension, modeCount: 6});
const frequencies = model.frequencies;
```

## Models and units

Use metres for dimensions, kg/m³ for material density, Pa for Young's modulus, and Hz
for frequency. String tension is in newtons and linear density in kg/m. A flexible
pinned string has partials at integer multiples of `sqrt(tension / linearDensity) / (2 * length)`.
Bending stiffness raises the higher partials by the factor `sqrt(1 + B * partial ** 2)`,
where the inharmonicity `B` comes from core stiffness, tension and length.
Pinned-string weights give the bridge-force magnitude per unit modal displacement,
including both tension and bending shear, `|T·φ′(L) − EI·φ‴(L)|`.

Membrane tension is force per unit rim length in N/m and areal density is in kg/m².
For a fixed circular rim the vibration pattern is a Bessel function in radius and a
sine or cosine in angle. Frequency is the Bessel root multiplied by
`sqrt(tension / arealDensity) / (2 * Math.PI * radius)`. Positive circular orders can
have equal-frequency cosine and sine partners. The membrane builder includes them by
default, subject to the mode count. Set `includeDegenerateModes: false` for cosine
representatives only.

Bars and plates vibrate through bending. Uniform bars use the Euler–Bernoulli
characteristic roots for their support condition. The variable-section beam solver
assembles bending stiffness and mass from local cross-sections. Plate models treat
the plate as thin, with support conditions specific to its geometry. Solid elements
solve an elastic stiffness and mass system. The axisymmetric solver separates angular
orders of a revolved section.

A solid's `material.orthotropic` can specify the three Young's moduli, the three shear
moduli and the three major Poisson ratios. The solid solver uses reciprocal Poisson
ratios and requires positive strain energy. `materialFrame` supplies
`grainDirection` and `radialDirection` in mesh coordinates. The defaults are x and y.
`elementMaterials` can override either the material or the frame for each element.
Materials without the orthotropic constants use isotropic elasticity.

`createChurchBellProfile` supplies a smooth minor-third bell profile. Its thickness
and sound-bow parameters were tuned so the axisymmetric finite-element solve gives
hum/prime/tierce/quint/nominal ratios of approximately 0.5/1/1.2/1.5/2. The profile
is a tune-to-target inverse design, not a measured or published casting. The same
profile supplies the geometry for `createChurchBellGeometry`.

By default, bar, plate, membrane, beam and solid surface models use a compact simple-source
pressure estimate. It combines the volume displacement and the direction-averaged dipole in
quadrature. At angular frequency ω and distance r, their gains per unit modal velocity
are ρωV/(4πr) and ρωkD/(√3·4πr), where k is the acoustic wavenumber.

Set `radiationModel: 'thin-body-dipole'` on a bar, beam, or plate to use the pressure
jump between its two faces. `computeThinBodyRadiationWeights` sums the complex far-field
contributions, retaining propagation phase across the body. It returns the square root
of the mean squared pressure over the full sphere, in Pa per unit modal velocity at the
reference distance. With `includeRadiationDamping` enabled, the builders use the same
mean-square pressure to calculate radiated power and modal damping.

The beam model uses Lamb's added mass per unit length, ρπb²/4 for strip width b.
It applies to thin, slender beams whose width is small relative to the axial scale of the
bending shape. The default `'axial-line'` assumes an acoustically compact width. Set
`stripCrossSection: 'lamb-strip'` to retain phase across the strip while using the same
compact added mass. For rectangular and circular plates the compact model solves the
incompressible flow on both faces with a panel discretization. It assumes the acoustic
wavenumber times the plate radius or half-diagonal is much less than one. The circular
rim is represented by panel centres
inside the disk. [Williams, 1983](https://doi.org/10.1121/1.389683).

The percussion builders in physical-synthesis default to `stripCrossSection: 'lamb-strip'`
for marimba bars since 2026-12-08; `'axial-line'` remains available as the compact legacy model.
`computeSlenderTubeRadiationWeights` models a tube in bending as a line of transverse
dipoles with displaced plus added area 2πa² per unit length. With `crossSection:
'rigid-cylinder'` it applies the exact infinite-cylinder correction (2/(πx²))/|H₁′(x)|,
x = ka·sinθ, so the weights stay bounded for ka > 1. The tubular bell selects it with
`radiationModel: 'transverse-dipole'` and `radiationDamping: 'far-field-power'`, which gives radiation
damping ζ = P/(2ωE) from the same far-field power. Both have been the tubular-bell defaults since
2026-12-08; `'line-volume'` and `'compact-multipole'` remain available as the legacy options. The bell's decay times depend mainly on
the assumed brass loss factor, ζ = 2.5e-4 (Q = 2000). That value is an assumption, not a
measurement, and it is the main uncertainty: at the strike note (ka ≈ 0.8) the radiation
damping is of the same size. `computeBoxedPlateRadiationWeights` treats a board on a closed box
as a simple-source surface in free space (spherical RMS), so antisymmetric board modes
radiate. The harp soundboard selects it with `radiationModel: 'boxed-simple-source'` (default
off). The timpani builder's `radiationDamping: 'far-field-power'` option is also default off.
Open item: it needs a timpani kettle cavity model first. Without the kettle's air stiffness
the (0,1) mode sits too low, and its monopole radiation damping comes out below the fixed 0.017.

Marimba bar material loss: `materialDamping: 'constant-loss'` has been the default since 2026-12-08.
It replaces the √f wood law (`'square-root-loss'`, still available as the legacy option) with a
frequency-independent rosewood loss factor η = 0.004. Hill (2011, UIUC REU) fitted
partial decays f1, f4, f10 and f20 on C2–C6 bars of a resonator-less Yamaha YM-5100A and found a
flat total η of 0.0036–0.0068 (mean 0.0045). Rossing (Percussive Notes Research Edition) measured
bar-only T60 of 3.2 s at E3 and 0.5 s at E6. The √f law matches E3 but over-damps the top octave
about 2.5× and every upper partial; Chaigne and Doutaut's α = a0 + a2ω² is not used, because the
marimba data are flat in η.

Marimba resonator coupling: with graduated cylindrical tubes of inner diameter equal to the bar
width (La Favre's per-note bar and resonator tables, lafavre.us/marimba-bars.htm, show inner
diameter / width of 0.95–1.16) and constant loss, the two-way bar–tube model gives f0 T60 of
0.41 s at C6, close to Rossing's 0.4 s at E6 with resonator, but 2.68 s at F3 against his 1.5 s
at E3. Widening the tube does not close that gap, because the bar and tube reach critical
coupling. With coupling rate g, bar decay rate γb and tube decay rate γt (radiation plus wall
loss), the two poles stay distinct while g < |γt − γb|/2. Beyond that they hybridise into two
modes with equal bar-energy share, and both decay at about (γb + γt)/2. So the tube can at most
raise the bar's decay rate to the mean of the two rates; more coupling then only splits the
frequencies. At E3 (live 58.9 mm rosewood bar, constant loss, bar-only T60 3.34 s), changing only
the tube diameter gives:

| Tube diameter | g (s⁻¹) | γt (s⁻¹) | Bar-like pole share | Two-way f0 T60 | Ratio to bar-only |
| --- | --- | --- | --- | --- | --- |
| 59 mm | 3.1 | 5.7 | 0.76 | 2.34 s | 0.70 |
| 65 mm | 3.8 | 5.6 | 0.51 | 1.82 s | 0.54 |
| 75 mm | 5.1 | 5.6 | 0.50 | 1.82 s | 0.54 |
| 110 mm | — | — | 0.50 | 1.55 s | 0.47 |

Rossing's ratio with resonator at E3 is about 0.47 (3.2 s → 1.5 s). Tubes of realistic width
plateau at about 0.54. The remaining gap needs a larger tube loss rate γt, not more coupling.
The 110 mm row matches only because γt rises with radius. Candidates are cited physics not yet
in the model: the coupling area of a mouth a few centimetres under a bar wider than the tube
(the model uses S = 0.6·πr²), flanged-mouth radiation, and wall losses. The likely physical reason is that
concert instruments do not use plain cylinders in the low octave: the Yamaha YM-5100A lists
Helmholtz resonators for C–F and rounded-rectangle resonators for F#–A#, and other makers use
oversized or doubled bass tubes. Those shapes are not modelled, so the low register stays long
with cylindrical tubes of ID = bar width.

Harp body (`createHarpSoundboardModel({body: 'tapered-soundbox'})`, default off; the default
stays the flat plate): a tapered orthotropic board with its string bar, coupled to
the soundbox cavity modes through Γ in the real momentum-substituted pencil
M = diag(I, Ω_f⁻²), K = [[Ω_s² + ΓΓᵀ, −Γ], [−Γᵀ, I]], with board and sound-hole radiation.
With structural ζ = 0.02 (Q ≈ 25) it fixes the treble collapses of the flat plate but moves them
to other notes: whether f0 or H2 radiates depends on the modal pattern along the bridge line,
not on damping (halving or doubling Q barely changes the f0 share). Five transverse spruce ribs
reduce the notes with an f0 share below 15 % over 30–180 ms from 11 (flat plate) to 4, but
the bass notes at 65–98 Hz, at or below the first coupled mode near 105 Hz, still fail. A flexible
back plate adds a 67 Hz mode and makes 48–52 worse. The first mode's bridge mobility is about
0.045 m/(N·s) at Q 25 with an effective mass near 1 kg, and a heavier string bar does not change
that. The same machinery applies to the timpani kettle (membrane over a closed cavity).

Timpani kettle (parked, not in the library): the head's cosine membrane modes coupled order by
order to the kettle air of `createTimpaniGeometry` through Γ, with the closed kettle's uniform
pressure mode as the stiffness (ρc²/V)·s·sᵀ (s = ∫φ dS) and only the exterior half of the
baffled added mass. At MIDI 41 (head radius 0.4 m) it shortens (0,1) to T60 ≈ 0.5–0.66 s against
≈ 3 s for (1,1), and with a converged cavity basis (15 × 56 × 24 mesh, modes to 6 kHz; changes
below 0.5 %) puts (2,1)/(1,1) at 1.517 and (3,1)/(1,1) at 2.015, against about 1.5 and 2.
The kettle-side mass through Γ is 112–140 % of the removed baffled half for orders 1–3, and up to
a third of it comes from cavity modes above 1.2 kHz, so a coarse basis leaves those modes 2–5 %
sharp; keeping the two-sided mass as well over-shoots the other way (1.535 and 2.059).
Open item: (0,1)/(1,1) stays at 1.007 against about 0.85 measured. A 15 mm vent adds a 22 Hz
Helmholtz pole but moves (0,1) only +3 % (ζ +0.00024). The geometry's kettle is deep
(depth 0.954 × diameter, section radius² = R²(0.36 + 0.64h)), V = 0.68πR²·depth ≈ 0.26 m³ at
R = 0.4 m. Since the air spring scales as 1/V, a first-order estimate (fixed masses) needs
V ≈ 1.6× larger, about 0.41 m³, to bring (0,1) to 0.85 × (1,1); a shallower bowl of
0.6 × diameter (V ≈ 0.16 m³) would raise (0,1) to about 1.22 × (1,1). A real bowl is not larger
than this one, so the remaining gap points at kettle-wall compliance or (0,1) exterior radiation
mass, not at the volume. Requirements before adoption: retune the head tension, because the
cavity lowers (1,1) from 87.3 to 82.7 Hz (−96 cents); use the 6 × 32 × 10 mesh with modes to
6 kHz (within 0.3 % of converged) and precompute it, because the converged build takes about
12 s.

Axisymmetric models use compact moments for circumferential orders 0 and 1. For higher
orders the solver integrates the revolved normal displacement against the far-field
propagation phase. Each ring contributes a Bessel factor of its angular order. At small
arguments this factor approaches `(kᵣr/2)^m/m!`. The spherical mean-square pressure
sets both the pressure gain and the radiated-power contribution to the bell's modal
damping. The solver caps the radiation contribution to the damping ratio at 0.05.
This simple-source approximation represents the normal-velocity source layer and
omits scattering and the surface pressure layer.

The volumetric church-bell builder uses the solid model's compact monopole and
dipole terms for damping. Those terms give zero radiation damping for orders 2
and higher in the rotationally symmetric limit.

Damping ratios are dimensionless. Material loss and, where supported, radiation
contribute to the decay. `computeDecayTime60` converts a frequency and damping ratio
to the time in seconds for an amplitude drop of 60 dB.

## Reference checks

- For the ideal pinned string, the fundamental agrees with the tension and linear
  density formula within `1e-9` Hz. Other cases compare stiff-string partials
  against the inharmonicity formula.
  [string-modes.node.spec.ts](https://github.com/visgl/luma-contributors/blob/master/modules/acoustics/test/modal-analysis/string-modes.node.spec.ts)
- The nonrigid free-free beam roots agree with their reference roots within `1e-8`.
  The fixed circular membrane's first four distinct frequency ratios agree with
  1:1.594:2.136:2.296 within 0.1%. Its sampled mass norms and tested cross-mode inner
  product agree with the unit and zero targets within `1e-3`.
  [bar-modes.node.spec.ts](https://github.com/visgl/luma-contributors/blob/master/modules/acoustics/test/modal-analysis/bar-modes.node.spec.ts),
  [membrane-modes.node.spec.ts](https://github.com/visgl/luma-contributors/blob/master/modules/acoustics/test/modal-analysis/membrane-modes.node.spec.ts)
- The baffled membrane's `(0,1)` added mass agrees with an independent static
  Rayleigh integral within relative error `1e-5`.
  [membrane-modes.node.spec.ts](https://github.com/visgl/luma-contributors/blob/master/modules/acoustics/test/modal-analysis/membrane-modes.node.spec.ts)
- The solid free-free bar spec compares bending pairs with Euler–Bernoulli frequencies
  within 3% on its mesh and checks the eigenproblem residuals separately.
  [solid-modes.node.spec.ts](https://github.com/visgl/luma-contributors/blob/master/modules/acoustics/test/modal-analysis/solid-modes.node.spec.ts)
- The axisymmetric solver checks clamped circular-plate frequencies against Leissa's
  tabulated eigenvalues (NASA SP-160, table 2.1). The same spec separately checks the
  church-bell ratio regression against its finer-mesh baseline.
  [axisymmetric-modal-model.node.spec.ts](https://github.com/visgl/luma-contributors/blob/master/modules/acoustics/test/modal-analysis/axisymmetric-modal-model.node.spec.ts)
- The Timoshenko element reproduces the first three frequencies from the simply
  supported dispersion equation and the free-free continuum boundary determinant
  to within 0.1% for rectangular beams with length-to-thickness ratios of 5 to 30.
- Orthotropic T10 beam bending agrees with the free-free beam reference, including
  first-order shear and rotary inertia, within 0.5% with grain along and across
  the beam. A simply supported rectangular T10 plate agrees with Kirchhoff's
  orthotropic frequency within 2% in both material frames.
  [Orthotropic solid specs](https://github.com/visgl/luma-contributors/blob/master/modules/acoustics/test/modal-analysis/solid-orthotropic.node.spec.ts)

## Violin body

`buildInstrumentModalSystem({kind: 'violin-body'})` solves one free structural
corpus and one air cavity. A 356 mm outline with 168/208 mm bouts and a 110 mm waist
carries the graduated plates, 31 × 1.1 mm flexible maple ribs, 6 × 2 mm spruce
linings and simplified spruce end blocks. The top has a tapered bass bar, and a
6 mm spruce soundpost near the treble foot contributes an axial stiffness
`EA/L` of about 6 MN/m for the default span. The cavity couples to the inside
faces of the plates and ribs and radiates through two straight f-hole slots.
[Violin dimensions and rib construction](https://makingtheviolin.pro/measurements/),
[soundpost mechanics](https://www.repository.cam.ac.uk/items/ff459c73-9ddc-4d96-b606-e34fbd43bc86)

The default plates use orthotropic Sitka spruce and sugar maple as proxies for
Norway spruce and European maple. The plates' grain follows the body axis and
the ribs' grain follows the outline. Use `assembly: 'free-plates'` to compute
free tap tones for the separate top and back. `ribMaterial`, `ribThickness` and
`soundPostDiameter` control the corresponding components. `archHeight` measures
the outer crest from the plane of the rim joint. Longitudinal and transverse
subdivisions control in-plane resolution independently.
[USDA Wood Handbook, Tables 5–1 and 5–2](https://research.fs.usda.gov/treesearch/62244),
[sugar-maple radial–tangential shear ratio](https://doi.org/10.1080/17480272.2022.2071166)

| Subdivisions per interval | Structure / air DOFs | Coupled A0 | First three structure-dominated modes | Free top M2 / M5 | Free back M2 / M5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 × 1 | 25,926 / 4,763 | 255 Hz | 515 / 532 / 590 Hz | 153 / 340 Hz | 170 / 352 Hz |
| 2 × 2 | 63,954 / 15,341 | 247 Hz | 484 / 502 / 550 Hz | 150 / 327 Hz | 170 / 342 Hz |

The first three structure-dominated modes occupy the measured corpus region,
though the lowest is above a typical CBR near 400 Hz. The labels CBR, B1− and B1+
require comparison with measured mode shapes. Relative frequency changes of
up to 7% on refinement indicate the remaining mesh sensitivity. The model uses
faceted arches, omits corner blocks and bridge and neck mass, and represents
the post as a massless point-contact spring. Its structural loss uses the top
material's loss factor for the entire corpus.
[Bissinger's measured signature modes](https://strad3d.org/files/bissinger/JASA%202012%20dynamic%20filter%20model.pdf),
[Curtin's free-plate measurements](https://josephcurtinstudios.com/wp-content/uploads/2017/06/taptones_vsapapers.pdf)

## Modeling limits

Analytic results depend on the ideal support, cross-section, and material assumptions.
FEM results depend on the mesh resolution and element order. A mode limit or maximum
frequency truncates the model, including any angular partners beyond the cutoff.

`createBeamModalModel` accepts `beamTheory: 'timoshenko'` for transverse shear
and rotary inertia in a rectangular section. Its shear stiffness uses 5/6 of
the product of section area and shear modulus. Supply `material.shearModulus` in
pascals or use the isotropic default E/(2(1 + ν)). The solver can also use the
default Euler–Bernoulli element.

The sparse eigensolver checks the relative residual of the generalized
eigenproblem. With default settings it also accepts a normwise backward error
at the roundoff scale of the sparse solve. It evaluates residuals after Ritz values
settle and at restart or the iteration limit. An explicit tolerance controls the
relative residual.

Optional membrane air loading treats air as added mass. The default enabled
`'plane-wave'` option uses air density divided by modal wavenumber.
`airLoading: {model: 'baffled-mode'}` uses the mode-specific mass of one baffled face
from `computeBaffledMembraneAddedMass(radius, airDensity, circularOrder, root)` in
kg/m². It assumes incompressible air and neglects coupling between modes. The
[physical synthesis timpani](./physical-synthesis.md#percussion-models) uses the same
added-mass calculation for two faces.
