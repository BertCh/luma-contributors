# Computational Orchestra: design brief

Status date: 2026-12-07. Working brief for the `@luma-contributors/acoustics` package and the
`digi-orc` showcase (sibling checkout `../digi-orc`). Shared by all coordinators and implementers.
When work finishes, open items move to `roadmap.md` and this brief shrinks to the decisions.

**Done (2026-12-07):** Phase 1 library work — all six families, the three GPU contributors with CPU
twins, and the Node verification bar below (string, bar, membrane, stiff string, FFT, eigensolver
residuals, image-source decay, rendered pitch within 5 cents; figures in
[findings](./findings.md#acoustics)). Open library items are roadmap ACO-1 to ACO-13; user docs are in
[`docs/acoustics`](../docs/acoustics/README.md). Milestones M0–M7 remain the showcase's.

## Guiding principle

One mathematical model per instrument produces both what is seen and what is heard. Modal
coefficients `q_i(t)` drive audio synthesis (`p(t) = sum_i dq_i/dt * radiation_i`, with `radiation_i` the far-field
pressure per unit modal velocity, see `ModalModel.radiationWeights`) and mesh deformation
(`u(x,t) = sum_i q_i(t) * phi_i(x)`). Frequencies, partials and decay come from physical parameters
(length, tension, density, Young's modulus, thickness, damping), never from tuning tables, except
where a "tune to pitch" solver explicitly inverts the physics (e.g. picks a bar length for a note).

## Constraints from this repository

- Upstream-first (see `AGENTS.md`): only published `@luma.gl/*` public entry points. No forks,
  re-exports or `_internal` imports. Missing luma.gl capability becomes a draft in
  `dev-docs/upstream-drafts/` plus an entry in `upstream-proposals.md`; nothing is filed or pushed.
- Code style: strict TS, no abbreviated names, SPDX headers on every first-party file
  (`SPDX-License-Identifier: MIT`, `SPDX-FileCopyrightText: Copyright (c) vis.gl contributors`).
- GPU contributors follow `dev-docs/contributor-contract.md` (class implementing
  `GPUCommandNodeProducer`, `GPU<Name>Props`/`GPU<Name>Output`, validation at construction with
  the named-limit helpers from `@luma-contributors/analysis/analysis-core`, CPU twin, specs).
- CPU DSP code (audio-rate synthesis, schedulers) is plain TypeScript with no DOM dependency so
  that it runs in Node specs, in an `AudioWorkletGlobalScope`, and in a `Worker`.
- Audio deadlines: 128 frames at 48 kHz = 2.67 ms. Audio-rate synthesis never waits on the GPU.

## Package layout: `modules/acoustics` (`@luma-contributors/acoustics`, private, alpha)

Dependency direction: `acoustics -> analysis -> @luma.gl/graph, @luma.gl/core, @luma.gl/shaders`.
`@luma.gl/engine` is allowed only in examples/tests, as for other packages; the showcase app owns
the scene and `AudioController`.

| Family (subpath export) | Contents |
| --- | --- |
| `signal-processing` | Radix-2 FFT/IFFT (CPU, Float64), real FFT helpers, STFT, FFT convolution, biquad/one-pole filters, peak picking, WAV (PCM16/float32) encoding, `GPUFourierTransform` contributor (batched radix-2 Stockham in WGSL) |
| `modal-analysis` | Dense symmetric generalized eigensolver (Cholesky + Jacobi), sparse CSR + shift-invert Lanczos for the lowest modes, FEM assembly: Euler-Bernoulli beam elements, Kirchhoff/Mindlin plate or linear-tetrahedron solids; analytic references (string, membrane with Bessel zeros, free-free bar). Output: `ModalModel {frequencies, dampingRatios, modeShapes (vertex x mode), radiation weights}` |
| `wave-simulation` | `GPUWaveEquation1D`/`GPUWaveEquation2D` FDTD contributors (leapfrog, stiffness term, damping, strike/boundary masks) with CPU twins; pressure-field visualization textures |
| `room-acoustics` | Shoebox image-source method with frequency-dependent absorption (octave bands) -> impulse response; Sabine/Eyring RT60; material table (wood, stone, concrete, fabric, glass, audience); optional GPU stochastic ray tracer for late reverb energy |
| `physical-synthesis` | Excitation models (pluck, strike with Hertzian contact, bow friction, breath/reed); instrument models: modal resonator bank (bars, bells, plates, membranes), digital waveguide string with dispersion/loss filters (Karplus-Strong family), stiff piano string with nonlinear hammer, clarinet (reed + cylindrical bore waveguide), flute (jet + bore); offline renderer and an AudioWorklet processor module; all return per-block modal amplitudes for animation |
| `performance` | Standard MIDI File parser, score model (notes, tempo map, velocity, articulation), performance scheduler mapping notes to physical actions (strike force, pluck position, bow pressure, breath pressure), audio-clock master timeline, render-ahead chunking |

Each family has `index.ts`; the package root holds only `index.ts` re-exporting families.

## Audio route through luma.gl

`@luma.gl/engine` 10.0.0 `AudioController` sources are only decoded audio (`audio[].data` or `uri`)
or oscillators; emitter panners are private. Therefore:

1. **Scripted performance (public API today).** Render each instrument's part ahead of playback
   with the offline renderer, encode WAV bytes, and pass them as `audio[].data` to an
   `AudioController` with one positional emitter per instrument bound to its scene node. Room
   response from `room-acoustics` is encoded as WAV and used as an `impulseResponse` environment.
   Re-render (in a Worker) when materials/geometry/room change.
2. **Interactive striking.** Render the single strike offline (modal synthesis of one strike is
   milliseconds) and schedule it as a new source; if that is not possible without rebuilding the
   controller, record the limitation.
3. **Upstream draft:** an external-source input on `AudioController` (e.g. `sources[].node` taking
   a caller-owned `AudioNode`, or `connectEmitterInput(emitterIndex, node)`) so AudioWorklet
   synthesizers can feed luma's spatial emitters in real time. Also draft any other gap found.

## Showcase: `../digi-orc` ("The Computational Orchestra")

Vite + React + TypeScript app consuming `@luma-contributors/acoustics` from source (Vite alias to
`../luma-contributors/modules/acoustics/src`) and published `@luma.gl/*` 10.0.x from npm.

Stages (build in order; each stage must work before the next):

1. Percussion ensemble: marimba, tubular bells/gong, timpani/drum. Click to strike; geometry-derived
   resonances; exaggerated modal deformation on the mesh.
2. Strings and winds: harp/plucked string, piano, violin (bowed), flute/clarinet.
3. Concert hall: positional emitters, movable listener (orbit/walk), room size and wall material
   editing -> recomputed impulse response.
4. Instrument laboratory: edit material (wood/steel/glass/aluminium), dimensions, boundary
   conditions; auto-tune; import a simple mesh and strike it.

Flagship: a Bach piece (public-domain composition, note data authored in the repository, e.g. a
two-part invention or chorale) played entirely through physical synthesis. View modes while
playing: normal, displacement field, individual resonant modes, acoustic pressure field (2D FDTD
slice), spectrum/spectrogram.

## Verification bar

- Physics specs in Node: string fundamental equals `(1/2L) sqrt(T/mu)` within 0.5 %, free-free bar
  ratios 1 : 2.756 : 5.404, circular membrane ratios 1 : 1.594 : 2.136, inharmonicity of a stiff
  string matches `f_n = n f_0 sqrt(1 + B n^2)`, FFT round-trip and Parseval, eigensolver residuals,
  image-source RT60 within a stated tolerance of Sabine for a diffuse shoebox.
- Every accuracy claim is checked against an independent reference (analytic formula, cited
  literature value or a different numerical method), never the formula the implementation is built
  from, with a tolerance that excludes the nearest plausible wrong physics (about 10x the measured
  error for method-accuracy claims). Checks that only guard the implementation are labelled as
  regression checks.
- Rendered audio: measured fundamental (via FFT peak) matches the target note within 5 cents.
- GPU contributors: CPU-twin agreement specs in the headless project.
- Showcase: `npm run build` passes; app loads and plays in a browser.

## Research-backed decisions (2026-12-07)

Full reports with sources: `../digi-orc/docs/research/physics.md` and `architecture.md`
(`[V]` = verified from a source, `[K]` = textbook value to re-check before hard assertions).

### Model choice per instrument

| Instrument | Real-time / render-ahead model | Key physics and test targets |
| --- | --- | --- |
| Marimba, vibraphone | Modal bank from 1D Hermite beam with variable cross-section (undercut, Chaigne and Doutaut 1997) + Hertzian mallet `F = K x^alpha`, alpha 1.5–2.8 | Uniform free-free bar 1 : 2.756 : 5.404 : 8.933; tuned undercut 1 : 4 : 10 (xylophone 1 : 3). Rosewood, loss factor rising with frequency |
| Tubular bells, church bell, gong | Modal bank from axisymmetric shell / T10 FEM | Bell hum 0.5, prime 1, tierce 1.2, quint 1.5, nominal 2.0; hum decays slowest. Bronze loss factor about 1e-4 to 1e-3, flat |
| Timpani, drum | Modal bank from membrane (Bessel zeros) with air-loading correction | Ideal 1 : 1.593 : 2.136 : 2.295; air-loaded timpani about 1 : 1.50 : 1.98 : 2.44 `[K]` |
| Harp, guitar | Digital waveguide, Thiran fractional delay, physical loss filter | `f1 = (1/2L) sqrt(T/mu)` within 0.5 % |
| Violin | Waveguide + McIntyre/Schumacher/Woodhouse friction curve | Helmholtz motion, pitch within 5 cents |
| Piano | Waveguide + dispersion allpass + Bank–Välimäki loss filter, or modal string (Bank et al. 2010); felt hammer `F = K x^p`, p about 2 (bass) to 4 (treble) | `f_n = n f0 sqrt(1 + B n^2)`, B from Fletcher's formula (never the B = 0.4 figure that circulates) |
| Clarinet | Reed nonlinearity + cylindrical bore waveguide (Guillemain et al. 2005) | Odd harmonics dominate; oscillation threshold near gamma ≈ 1/3 |
| Flute | Jet-drive model (STK/PASP) | Pitch within 5 cents; overblowing to octave |

Cross-cutting choices:
- **Damping**: per-mode loss factor plus a radiation term, not Rayleigh damping (which makes metals
  sound plastic). Wood loss factor about 0.005–0.02 rising with frequency; metals about 1e-4–1e-3.
- **FEM**: linear tetrahedra lock in bending; use quadratic tetrahedra (T10) for arbitrary meshes and
  dedicated beam / axisymmetric shell models for bars and bells.
- **Radiation**: pressure weights derived from mode shapes. The marimba uses the Lamb strip,
  tubular bells use the rigid-cylinder transverse dipole, and the harp uses a boxed simple-source
  plate. KleinPAT FFAT maps are patented (US 12,354,579): cite, do not implement.
- **Rooms**: image sources of order 2–4 with octave-band absorption and scattering, plus a stochastic
  late tail whose per-band T60 comes from the same material table; display T60, EDT and C80. 2D FDTD
  (Courant 1/sqrt(2)) is for visuals and low frequencies only; 3D hall FDTD is out of reach in a browser.
- **Licensing**: reimplement from papers. STK is MIT-style (keep notice if ported); Faust libraries are
  LGPL (do not hand-translate); NESS is not open source; Bach note data is authored here from public-
  domain editions (Bach-Gesellschaft via IMSLP), not copied from Mutopia (CC BY-SA) or KernScores
  (CC BY-NC-SA).

### Architecture tiers

- **Tier A (default, no cross-origin isolation)**: a Worker pool runs `physical-synthesis` render-ahead
  per instrument and returns stems plus modal-amplitude frames at one frame per 128-sample block
  (375 Hz at 48 kHz). The main thread encodes WAV and schedules sources with
  `AudioSourceProperties.when` on the AudioContext clock. `OfflineAudioContext` is not available in
  Workers.
- **Tier B (flagged, after the upstream AudioController change)**: an AudioWorklet orchestra node with a
  SharedArrayBuffer ring for modal frames, TypeScript first and Rust WASM SIMD only if a stress page
  shows the target phone cannot run about 3k modes. Requires COOP/COEP (or coi-serviceworker).
- **Clock**: animation reads `getOutputTimestamp()` mapped through `performance.now()`, falling back to
  `currentTime - outputLatency`, re-read every frame (Bluetooth changes it).
- **Memory**: decoded audio is float32: 8 mono stems cost about 138 MB per 90 s. Desktop budget
  200 MB, mobile 120 MB; this is the strongest argument for the upstream external-source proposal.
- **HRTF**: luma resets panners to equal-power unless the authored listener sets
  `spatializationModel: 'HRTF'`; the app must set it.

### Repertoire

- Milestone piece: Invention No. 8 in F major, BWV 779 (two voices, about one minute): marimba + harp.
- Flagship: arrangement of "Jesu, Joy of Man's Desiring", BWV 147/10 (60–90 s, about 500–900 notes):
  triplet line violin/flute then marimba, chorale tune clarinet doubled by bells, bass harp, timpani
  at cadences.

### Showcase experience

- Stage: semicircle on a raked stage; percussion at the back, winds middle, strings front; a listener
  seat at row 8 centre.
- Score-driven camera: one shot per phrase (at least 4 s), lead instrument by note density; shot
  grammar wide orbit → lead close-up with modal overlay → picture-in-picture spectrogram during
  counterpoint → overhead pressure field at climaxes → listener seat with energy-decay curve at the
  final cadence. Any drag hands over control; a Director toggle returns to auto.
- View modes share one modal data stream: normal; displacement (diverging map, labelled
  "×N exaggerated, motion slowed"); modes (mode strip with frequency, ratio, T60, radiation; click to
  solo; Chladni sand on bars/plates); pressure field (2D FDTD at ear height); spectrogram with
  predicted partial ticks over measured peaks.
- Instrument Lab (Chromaphone/Modalys-style object + exciter): Shape → Material → Boundary → Tune →
  Strike (strike point weights modes by φ_i(x)) → Compare, with a one-line "why" for every edit.
- Accessibility: phrase-level physical captions in a polite live region with transcript,
  `prefers-reduced-motion`, colour-blind-safe maps, keyboard striking. Mobile: DPR ≤ 1.5, FDTD 128²,
  HRTF only on the focused instrument.

## Milestones

| Milestone | Scope | Acceptance |
| --- | --- | --- |
| M0 Sync spine | Score model, audio clock, `when` scheduling, HRTF listener | 20 scheduled strikes; visual impact within ±1 frame on wired output; HRTF confirmed |
| M1 Percussion render-ahead | Worker pool, stems + modal frames, Invention No. 8 on marimba (+ bells/drum) | Renders < 10 s on an M1 laptop; fundamentals within 5 cents; no animation drift > 10 ms after 60 s; decoded memory overlay |
| M2 View modes and captions | Normal, displacement, modes (solo playback), spectrogram with theory ticks; captions; reduced motion | All modes during playback; no critical axe findings; keyboard-only run-through |
| M3 Strings, winds, flagship | Harp, violin, piano, clarinet, flute; BWV 147/10 arrangement; camera track + Director | Renders < 20 s desktop; memory within budget; no clicks at chunk boundaries (spectral-flux spec) |
| M4 Concert hall | IR rebuild in a Worker on room/material edits; GPU 2D FDTD pressure view; walk mode | T60 readout within tolerance of Eyring; IR rebuild < 1 s; 60 fps desktop / 30 fps mobile at 128² |
| M5 Instrument Lab | Shape/Material/Boundary/Tune/Strike/Compare; eigensolve in a Worker | Auto-tune within 5 cents; mode list < 300 ms after an edit; single strike < 50 ms |
| M6 Real-time tier | AudioWorklet orchestra node, SAB frames, optional WASM SIMD | 12 instruments < 50 % of a render quantum, no underruns over 5 min; falls back to Tier A |
| M7 Deploy and polish | Cloudflare Pages with headers (GitHub Pages mirror), optional Opus fallback mix | First load ≤ 5 MB; Lighthouse performance ≥ 80 on mid-tier mobile |

Library work (current Phase 1) feeds M1–M5. Upstream draft for AudioController external sources gates
M6. Items to verify before they become hard spec assertions: Chaigne–Askenfelt per-note hammer data,
Rigaud's fitted inharmonicity curve, Fletcher and Rossing timpani ratios.

## Physical coherence (requirement, 2026-12-07)

Everything seen and heard comes from one simulation state, at the right place in space. No abstract
animation: what moves on screen is the simulated physical interaction.

1. **Per-element sources.** Every sounding element (each bar, string, membrane, bell, tube, body) is
   its own source at its world position with its own radiation/directivity. Elements render as
   separate stems (or element groups when the emitter budget is exceeded: per-element for the
   focused instrument, clustered elsewhere, documented). Early reflections are computed per source
   position (image sources per source–listener pair); the late tail is shared per room.
2. **Simulated exciters, rendered from their state.**
   - Mallet/hammer: a mass on a Hertzian contact spring; the solve yields position, felt compression,
     contact force and rebound over time; the rendered mallet/hammer follows that trajectory.
   - Bow: position along the string, velocity, normal force and stick/slip state per block; the
     string's actual displacement profile (sum of travelling waves) shows the Helmholtz corner.
   - Pluck: finger/plectrum initial shape and release; piano: hammer flight, contact, damper.
   - Winds: reed opening and bore pressure profile; flute jet deflection.
3. **Gesture planning.** Each note's impact/onset time is fixed by the score; exciter motion is solved
   backwards (approach, travel between bars/strings, recovery) so contact happens exactly then.
4. **Coupling.** String → bridge → body/soundboard modes; bar → resonator air column; membrane ↔
   kettle air. Coupled bodies vibrate visibly and radiate.
5. **Radiation from real motion.** The pressure-field view is driven by the surface normal velocity
   of the elements in the slice, not by placeholder pulses.
6. **Honest time scale.** Displacements are exaggerated and motion is shown stroboscopically (true
   shape, slowed phase), labelled. A slow-motion mode replays a single interaction (strike, bow
   stroke, pluck) at 1/100 speed with its contact force and mode excitation plotted.

Library support required (`physical-synthesis`): an `InteractionState` stream per voice, one frame
per 128-sample block, carrying exciter kinematics (position, velocity, compression, force,
stick/slip), contact point, and element displacement (modal amplitudes or sampled string profile);
per-element stems from the chunked renderer; a gesture planner in `performance`; per-source image
sources in `room-acoustics`.

## Volumetric simulation (requirement, 2026-12-07)

Pressure and vibration are simulated in 3D, and every solid part and enclosed air volume of an
instrument is a simulated body. Limits are stated honestly in the UI.

### 3D acoustic field
- `GPUWaveEquation3D` contributor: 7-point leapfrog FDTD (Courant ≤ 1/sqrt(3)), frequency-
  independent wall impedance per surface material (from the room material table; band-dependent is a
  later item), absorbing outer boundary, voxelized obstacle masks from instrument meshes,
  velocity sources on voxelized surfaces.
- Two grids: **hall grid** (whole room, low frequency, about 0.5–2M cells, valid to about
  150–250 Hz at ≥ 6–10 points per wavelength) and **near-field grid** per focused instrument (about
  2 m box, 1–2 cm cells) for radiation patterns. Report cost via an `estimateWaveSimulationCost` 3D
  variant.
- Driven by the surface normal velocity of the vibrating parts (modal velocities × mode shapes on
  voxelized boundary cells), never by placeholder pulses.
- Audio: hybrid room response per source position: 3D FDTD below a crossover (about 150–250 Hz,
  computed offline in slowed time) + image sources/late tail above, crossfaded with matched levels.
- Visualization: volume ray-marching of a 3D pressure texture, movable slice planes, wavefront
  isosurfaces, optional air-velocity particles; always labelled slowed/low-frequency.

### Volumetric instruments
- Solid parts as T10 FEM bodies reduced to modes (bar, bell, timpani shell and head, violin plates,
  bass bar, bridge, harp soundboard, piano soundboard). Air volumes as acoustic FEM (pressure
  formulation) reduced to modes: marimba resonator tubes, timpani kettle, violin body cavity
  (Helmholtz A0), clarinet and flute bores, harp soundbox.
- Structural–acoustic coupling through the interface coupling matrix (fluid–structure modal
  coupling), so e.g. timpani head modes are air-loaded by the real kettle volume and violin A0/B1
  modes emerge from plates + cavity.
- Strings stay 1D waveguides/modal strings and couple at bridges/soundboards.
- Modal reduction runs in Workers at load and is cached (content hash of geometry + material).
- One state: the coupled modal coordinates drive audio, mesh deformation, InteractionState and the
  surface velocities injected into the 3D grids.

## Wave-based sound path (plan, 2026-12-07)

Air is linear, so first-principles sound = (nonlinear exciter physics) → (linear structural ringing)
→ (exact acoustic transfer through air to the ears). Full-wave audio at 20 kHz needs ~2–3 mm cells and
~250k steps/s (≈10¹³ cell updates per second of sound for 1 m³; ~2,000× slower than real time on the
measured 4.5×10⁹/s GPU), so the wave equation is used where it is exact and affordable:

1. **GPU acoustic transfer functions.** Per element surface patch → listener ears/seat, computed by
   GPU 3D FDTD (near-field grid ≈ 2–4 kHz; hall grid ≈ 200 Hz) with the voxelized scene, replacing the
   monopole/dipole radiation approximation; above the grid limit, image sources/rays (the high-frequency
   limit of the same equation) with matched levels. Recomputed in the background when geometry,
   materials or the listener seat change; cached.
2. **GPU modal synthesis.** Linear modal ringing for all elements on the GPU (render-ahead; parallel
   over modes/elements, linear recurrence via scan over time chunks), driven by CPU-computed nonlinear
   contact forces (mallet/bow/reed/hammer). CPU twin and agreement specs.
3. **Convolution.** Surface velocity ⊗ transfer function → ear pressure (GPU FFT convolution in
   render-ahead), binaural from the ear positions; luma emitters carry the result.
4. **Reference render.** Fully coupled band-limited GPU simulation of a single interaction (structure
   FDTD/FEM + air FDTD), offline, played A/B against the real-time path; it is the independent
   reference for the reduced models' specs.

Status 2026-12-07: items 2 and 3 have a first implementation in the `gpu-synthesis` family
([docs](../docs/acoustics/gpu-synthesis.md)). Mallet and hammer contact moved into the GPU kernels
(one lane per active contact); bow and reed stay on the CPU (ACO-16). Strings and membranes are
finite-difference banks; strings drive modal bodies one way (ACO-17). The app adapter is ACO-15.
