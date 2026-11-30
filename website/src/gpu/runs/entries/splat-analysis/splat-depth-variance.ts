// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// GPUSplatDepthVariance shows where one camera pixel blends depths from separated surfaces.
// A perspective view makes the crowns and the ridge silhouette stand out. The two requested
// rasters show weighted standard deviation and the number of depth layers in the same blend.

import {
  getGPUSplatDepthVarianceParameterValues,
  GPU_SPLAT_DEPTH_VARIANCE_AMBIGUITY,
  GPUSplatDepthVariance
} from '@luma-contributors/analysis/splat-analysis';
import type {Color} from '../../../demos/kit';
import {defineOperationRun} from '../../define-run';
import {createLegend} from '../../text';
import {addSplatMaskedRaster} from './_lib/display';
import {
  addSplatFrame,
  allocateSplatStatus,
  getSplatImageSize,
  getSplatOrbitCamera,
  uploadSplatScene
} from './_lib/graph';
import {createSplatSceneData} from './_lib/scene';
import {createSplatRasterProbe} from './_lib/splat-coverage-support';
import {parameters} from './splat-depth-variance.parameters';

const AMBIGUITY_LABELS = [
  [GPU_SPLAT_DEPTH_VARIANCE_AMBIGUITY.NUMERICAL_FAILURE, 'numerical failure'],
  [GPU_SPLAT_DEPTH_VARIANCE_AMBIGUITY.TRUNCATED, 'truncated'],
  [GPU_SPLAT_DEPTH_VARIANCE_AMBIGUITY.LOW_OPACITY, 'low opacity'],
  [GPU_SPLAT_DEPTH_VARIANCE_AMBIGUITY.HIGH_DISPERSION, 'high spread'],
  [GPU_SPLAT_DEPTH_VARIANCE_AMBIGUITY.MULTIPLE_SURFACES, 'multiple surfaces'],
  [GPU_SPLAT_DEPTH_VARIANCE_AMBIGUITY.FLOATER, 'floater']
] as const;

const MAXIMUM_LOG_DEVIATION = 8;
const MAXIMUM_LAYER_COUNT = 50;
const DEVIATION_LEGEND = [
  {label: '≤1 m', value: 1},
  {label: '8 m', value: 8},
  {label: '64 m', value: 64},
  {label: '≥256 m', value: 256}
];
const LAYER_LEGEND = [
  {label: '0', value: 0},
  {label: '20', value: 20},
  {label: '40', value: 40},
  {label: '≥50', value: 50}
];

/** Match the raster shader's interpolation between sequential ramp stops. */
function getLegendSwatch(ramp: readonly Color[], fraction: number): Color {
  const scaled = fraction * (ramp.length - 1);
  const lower = Math.min(Math.floor(scaled), ramp.length - 2);
  const first = ramp[lower];
  const second = ramp[lower + 1];
  const weight = scaled - lower;
  return [
    first[0] + (second[0] - first[0]) * weight,
    first[1] + (second[1] - first[1]) * weight,
    first[2] + (second[2] - first[2]) * weight
  ];
}

export default defineOperationRun({
  parameters,
  caption: `Depth spread in metres on a log color scale, or layer count, in a synthetic mountain.
    Layers split at gaps greater than 0.25 m between eligible visits.`,
  createInputs: ({aspect, world}) => {
    const size = getSplatImageSize(aspect);
    return {data: createSplatSceneData(aspect), size, probe: createSplatRasterProbe(size, world)};
  },
  build(builder, {data, size}) {
    const pixelCount = size.width * size.height;
    const {scene} = uploadSplatScene(builder, data);
    const frame = addSplatFrame(builder, {id: 'frame', scene, cameraKind: 'perspective', ...size});
    frame.writeCamera(getSplatOrbitCamera(data, size));
    const settings = builder.upload(
      'depth-variance-settings',
      'float32',
      getGPUSplatDepthVarianceParameterValues()
    );
    const standardDeviation = builder.allocate('standard-deviation', 'float32', pixelCount);
    const layerCount = builder.allocate('layer-count', 'uint32', pixelCount);
    const ambiguity = builder.allocate('ambiguity', 'uint32', pixelCount);
    const validity = builder.allocate('validity', 'uint32', pixelCount);
    const status = allocateSplatStatus(builder, 'depth-variance', [
      'candidateOverflow',
      'ambiguousCount'
    ]);
    builder.graph.add(
      new GPUSplatDepthVariance({
        frame: frame.port,
        parameters: settings.view,
        output: {
          standardDeviation: standardDeviation.view,
          layerCount: layerCount.view,
          ambiguity: ambiguity.view,
          validity: validity.view,
          status: status.views
        }
      })
    );
    return {
      outputs: {
        standardDeviation: addSplatMaskedRaster(
          builder,
          'deviation-display',
          standardDeviation,
          validity
        ),
        layerCount: addSplatMaskedRaster(builder, 'layer-count-display', layerCount, validity),
        ambiguity,
        ...status.buffers
      },
      update: ({minimumAlpha, minimumOpacity}) =>
        settings.write(getGPUSplatDepthVarianceParameterValues({minimumAlpha, minimumOpacity}))
    };
  },
  interaction: {
    kind: 'probe',
    hint: 'probe depth spread',
    rest: [0.51, 0.58],
    resolve(pointer, {inputs, outputs, values, peek}) {
      const {index, centre} = inputs.probe(pointer.x, pointer.y);
      const product = values.output === 0 ? 'standardDeviation' : 'layerCount';
      const value = peek(outputs[product])?.[index];
      const loss = peek(outputs.candidateOverflow)?.[0] ? ' (overflow)' : '';
      const flags = peek(outputs.ambiguity)?.[index] ?? 0;
      const labels = AMBIGUITY_LABELS.filter(([bit]) => (flags & bit) !== 0).map(
        ([, label]) => label
      );
      let measurement = '…';
      if (value !== undefined) {
        measurement = Number.isFinite(value)
          ? product === 'standardDeviation'
            ? `${value.toFixed(1)} m`
            : String(value)
          : 'no data';
      }
      return {
        glyphs: [{shape: 'crosshair', at: centre}],
        readout: [`${product} ${measurement}${loss}`, ...labels].join(' · ')
      };
    }
  },
  draw: ({inputs, outputs, values, theme}) => {
    const showDeviation = values.output === 0;
    const entries = (showDeviation ? DEVIATION_LEGEND : LAYER_LEGEND).map(({label, value}) => ({
      label,
      swatch: getLegendSwatch(
        theme.ramp,
        showDeviation ? Math.log2(value) / MAXIMUM_LOG_DEVIATION : value / MAXIMUM_LAYER_COUNT
      )
    }));
    return [
      {
        layer: 'raster',
        values: showDeviation ? outputs.standardDeviation : outputs.layerCount,
        columns: inputs.size.width,
        rows: inputs.size.height,
        range: showDeviation ? [0, MAXIMUM_LOG_DEVIATION] : [0, MAXIMUM_LAYER_COUNT],
        logarithmic: showDeviation,
        smoothing: showDeviation
      },
      {
        layer: 'text',
        ...createLegend({title: showDeviation ? 'Depth spread' : 'Layer count', entries})
      }
    ];
  }
});
