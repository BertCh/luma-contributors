# @luma-contributors/acoustics

This private alpha package provides tools for acoustic simulation, instrument synthesis, and
animation driven by the same physical models.

## Package exports

Subpaths are relative to `@luma-contributors/acoustics`.

| Subpath | Contents |
| --- | --- |
| `.` | Exports the seven families. |
| `./signal-processing` | Computes FFTs and spectrograms, convolves signals, filters octave bands, and finds spectral peaks. Includes dynamics processing, WAV encoding and decoding, and a GPU spectrogram implementation. |
| `./modal-analysis` | Computes resonant modes for strings, bars, membranes, and plates. Includes dense and sparse eigensolvers, finite-element models for beams and solids, and damping and radiation calculations. |
| `./wave-simulation` | Simulates one- and two-dimensional wave fields with finite differences on the CPU or GPU. Includes helpers for grid planning, stable time steps, and mode frequencies. |
| `./room-acoustics` | Renders shoebox-room impulse responses using image sources, octave-band absorption, and a diffuse late tail. Includes room and material presets, reverberation estimates, and decay and clarity measurements. |
| `./physical-synthesis` | Provides modal percussion and voices for plucked and bowed strings, piano, clarinet, and flute. Renders offline audio and modal frames for animation and provides an AudioWorklet processor factory. |
| `./physical-synthesis/worklet` | Registers the physical-synthesis processor in an AudioWorklet and exports its name. |
| `./gpu-synthesis` | Renders scheduled stiff strings, membranes and modal bodies (with Hertz mallet contact) on the GPU in 512-frame blocks, with float32 CPU twins, a CPU fallback engine, and a GPU multiple-input multiple-output convolver. |
| `./performance` | Parses MIDI files, builds scores and tempo maps, and turns notes into timed instrument actions. Includes a playhead and render-ahead chunk planning. |

## Loading the worklet in Vite

Use `?worker&url` to bundle the registration module and its imports into one file, then load it
on an existing audio context.

```ts
import {PHYSICAL_SYNTHESIS_PROCESSOR_NAME} from '@luma-contributors/acoustics/physical-synthesis';
import workletUrl from '@luma-contributors/acoustics/physical-synthesis/worklet?worker&url';

await audioContext.audioWorklet.addModule(workletUrl);
const node = new AudioWorkletNode(audioContext, PHYSICAL_SYNTHESIS_PROCESSOR_NAME, {
  outputChannelCount: [2]
});
```

Apps with a source alias can point the same Vite query at
`src/physical-synthesis/physical-synthesis-worklet.ts` in the package checkout.

Dependency direction is acoustics → analysis → @luma.gl.

See the [Computational Orchestra design brief](../../dev-docs/computational-orchestra.md).
This package is [MIT licensed](../../LICENSE).
