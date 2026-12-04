// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {ground} from '../../cartography/grounds';
import {defineScene} from '../scene';
import {
  formatNeuralGlobePosition,
  NEURAL_GLOBE_BOUNDS,
  NEURAL_GLOBE_ERROR_RANGE,
  NEURAL_GLOBE_FIELD_RANGE,
  NEURAL_GLOBE_FRAME_COUNT,
  NEURAL_GLOBE_PLAYBACK_STEP,
  type NeuralGlobeOptions
} from './neural-globe/neural-globe-field';

export default defineScene<NeuralGlobeOptions>({
  id: 'neural-globe',
  title: 'Neural Globe',
  chapter: 'raster',
  order: 82,
  summary:
    'Stream a synthetic scalar field through two compact Fourier tiles and measure the error after decoding.',
  contributors: ['GPURasterNeuralTileCodec'],
  datasets: [],
  initialView: {longitude: 0, latitude: 0, zoom: 0.8},
  basemap: ground('abyss'),
  furniture: {
    title: {title: 'Neural Globe', subtitle: 'Five synthetic frames · two overlapping tiles'}
  },
  options: [
    {
      kind: 'select',
      id: 'display',
      label: 'Map shows',
      apply: 'param',
      default: 'source',
      options: [
        {value: 'source', label: 'Source field'},
        {value: 'decoded', label: 'Decoded field'},
        {value: 'absoluteError', label: 'Absolute error'}
      ]
    },
    {
      kind: 'slider',
      id: 'frameIndex',
      label: 'Frame position',
      apply: 'param',
      min: 0,
      max: NEURAL_GLOBE_FRAME_COUNT - 1,
      step: NEURAL_GLOBE_PLAYBACK_STEP,
      default: 0,
      format: formatNeuralGlobePosition
    },
    {kind: 'toggle', id: 'play', label: 'Play', apply: 'param', default: false}
  ],
  story: [
    {
      id: 'source-field',
      title: 'Follow the source field',
      headline: 'A moving wave on a longitude–latitude grid',
      textAlternative: 'A colored grid shows the sum of three waves over most of the world map.',
      body: 'The source is the sum of three analytic waves sampled at the centers of a 48 × 24 grid. Scrub through the five frames and the times in between to follow the shifting pattern. Hover a cell for its source, decoded value, and absolute difference.',
      camera: {bounds: NEURAL_GLOBE_BOUNDS},
      options: {display: 'source', frameIndex: 0, play: false},
      controls: ['display', 'frameIndex', 'play'],
      readouts: ['frame']
    },
    {
      id: 'packed-frames',
      title: 'Decode the packed frame',
      headline: 'Each tile learns a compact Fourier readout',
      textAlternative:
        'The decoded grid uses the same color scale and footprint as the source grid.',
      body: 'The GPU fits two tiles and packs their weights as signed eight-bit values. At intermediate times the receiver decodes both adjacent frames and blends their predictions by time. Frame 1 starts from a fixed initializer. Each later frame starts from the preceding frame’s quantized tile weights.',
      camera: {bounds: NEURAL_GLOBE_BOUNDS},
      options: {display: 'decoded'},
      controls: ['display', 'frameIndex', 'play'],
      readouts: ['frame', 'fit', 'size', 'decodeTime']
    },
    {
      id: 'tile-overlap',
      title: 'Inspect the tile seam',
      headline: 'The tiles feather across the prime meridian',
      textAlternative:
        'The two decode samples immediately west and east of zero longitude lie within the overlapping tile halos.',
      body: 'Hover near 3° N at 3.5° W and 3.5° E to compare the nearest cell centers on opposite sides of the seam. Both predictions blend over the six-column overlap. The error view reveals how far each decoded sample lies from its own source value.',
      camera: {bounds: [-31.5, -24, 31.5, 30]},
      annotations: [
        {kind: 'point', coordinate: [-3.5, 3], text: 'West probe'},
        {kind: 'point', coordinate: [3.5, 3], text: 'East probe'}
      ],
      options: {display: 'decoded', play: false},
      controls: ['display', 'frameIndex'],
      readouts: ['frame', 'maximumError']
    },
    {
      id: 'measured-error',
      title: 'Measure the reconstruction error',
      headline: 'The difference is reported in source units',
      textAlternative:
        'A sequential color ramp shows absolute reconstruction error, with separate root mean square and maximum errors for the frame.',
      body: 'The error map compares the decoded field with the analytic source at the displayed time. RMSE and maximum error summarize valid cells. Decode time is wall time from starting the decode submission through readback, including preceding GPU queue delay. The size comparison includes model words, validity bits, and one copy of the shared model settings for the slice or pair.',
      camera: {bounds: NEURAL_GLOBE_BOUNDS},
      options: {display: 'absoluteError'},
      controls: ['display', 'frameIndex', 'play'],
      readouts: ['frame', 'rmse', 'maximumError', 'decodeTime', 'size']
    }
  ],
  legends: ({display}) =>
    display === 'absoluteError'
      ? [
          {
            kind: 'ramp',
            title: 'Absolute error',
            ramp: 'inferno',
            extent: NEURAL_GLOBE_ERROR_RANGE,
            note: 'Values above 0.25 share the top color.'
          }
        ]
      : [
          {
            kind: 'ramp',
            title: 'Synthetic scalar',
            ramp: 'diverging',
            extent: NEURAL_GLOBE_FIELD_RANGE,
            midpoint: 0
          }
        ],
  readouts: [
    {id: 'frame', label: 'Frame position displayed', format: 'text'},
    {id: 'fit', label: 'Tile fit', format: 'text'},
    {id: 'size', label: 'Encoded / source bytes', format: 'text'},
    {id: 'decodeTime', label: 'Decode with readback', format: 'text'},
    {id: 'rmse', label: 'RMSE', format: 'text'},
    {id: 'maximumError', label: 'Maximum absolute error', format: 'text'}
  ],
  create: async context => (await import('./neural-globe/index')).createNeuralGlobeScene(context)
});
