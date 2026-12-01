// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// GPUSplatDepth on the synthetic mountain scene: one perspective frame, and the four depths the
// contributor can take from each pixel's front-to-back blend (weighted mean, median, first
// surface, largest weight). All four are requested once; the `output` control only chooses which
// one is drawn, so it never recompiles. Pixels whose accumulated opacity stays under
// `minimumOpacity` are invalid and stay empty (the sky, and thin forest crowns as it rises).

import {
  getGPUSplatDepthParameterValues,
  GPU_SPLAT_DEFAULT_MINIMUM_ALPHA,
  GPUSplatDepth,
  type GPUSplatDepthStatistic
} from '@luma-contributors/analysis/splat-analysis';
import {defineOperationRun, type RunBuffer} from '../../define-run';
import {addSplatMaskedRaster, getSplatPixel} from './_lib/display';
import {
  addSplatFrame,
  allocateSplatStatus,
  getSplatImageSize,
  getSplatOrbitCamera,
  getSplatOrbitDistance,
  uploadSplatScene
} from './_lib/graph';
import {createSplatSceneData} from './_lib/scene';
import {DEPTH_STATISTICS, parameters} from './splat-depth.parameters';

const PRODUCTS = ['expected', 'median', 'firstSurface', 'maximumWeight'] as const;
type Product = (typeof PRODUCTS)[number];
type Outputs = Record<GPUSplatDepthStatistic, RunBuffer<'float32'>> & {
  candidateOverflow: RunBuffer<'uint32'>;
  precisionCullCount: RunBuffer<'uint32'>;
};

export default defineOperationRun({
  parameters,
  caption:
    'Camera depth of the visible surface through every pixel, in metres. Synthetic mountain scene; empty pixels did not reach minimumOpacity.',
  createInputs: ({aspect, world}) => {
    const data = createSplatSceneData(aspect);
    const distance = getSplatOrbitDistance(data);
    return {
      data,
      size: getSplatImageSize(aspect),
      world,
      range: [distance * 0.62, distance * 1.36] as const
    };
  },
  build(builder, inputs) {
    const {data, size} = inputs;
    const pixelCount = size.width * size.height;
    const scene = uploadSplatScene(builder, data);
    const frame = addSplatFrame(builder, {
      id: 'frame',
      scene: scene.scene,
      cameraKind: 'perspective',
      ...size
    });
    const settings = builder.upload('depth-settings', 'float32', getGPUSplatDepthParameterValues());
    const status = allocateSplatStatus(builder, 'depth', [
      'candidateOverflow',
      'precisionCullCount'
    ]);
    const products = Object.fromEntries(
      PRODUCTS.map(product => [
        product,
        {
          depth: builder.allocate(`${product}-depth`, 'float32', pixelCount),
          validity: builder.allocate(`${product}-validity`, 'uint32', pixelCount)
        }
      ])
    ) as Record<Product, {depth: RunBuffer<'float32'>; validity: RunBuffer<'uint32'>}>;
    const depth = new GPUSplatDepth({
      frame: frame.port,
      parameters: settings.view,
      output: {
        expected: {
          depth: products.expected.depth.view,
          validity: products.expected.validity.view
        },
        median: {depth: products.median.depth.view, validity: products.median.validity.view},
        firstSurface: {
          depth: products.firstSurface.depth.view,
          validity: products.firstSurface.validity.view
        },
        maximumWeight: {
          depth: products.maximumWeight.depth.view,
          validity: products.maximumWeight.validity.view
        },
        status: status.views
      }
    });
    builder.graph.add(depth);
    // Display: blank each product's invalid pixels so the layer leaves them empty.
    const outputs = {
      ...Object.fromEntries(
        PRODUCTS.map(product => [
          depth.port[product].statistic,
          addSplatMaskedRaster(
            builder,
            `${product}-display`,
            products[product].depth,
            products[product].validity
          )
        ])
      ),
      ...status.buffers
    } as Outputs;
    frame.writeCamera(getSplatOrbitCamera(data, size));
    return {
      outputs,
      update: current =>
        settings.write(
          getGPUSplatDepthParameterValues({
            minimumAlpha: GPU_SPLAT_DEFAULT_MINIMUM_ALPHA,
            minimumOpacity: current.minimumOpacity,
            firstSurfaceOpacity: current.firstSurfaceOpacity
          })
        )
    };
  },
  // The pointer is a depth probe: the four depths of the pixel under it, side by side.
  interaction: {
    kind: 'probe',
    hint: 'probe a pixel',
    rest: [0.5, 0.5],
    resolve(pointer, {inputs, outputs, values, peek}) {
      const pixel = getSplatPixel(inputs.size, inputs.world, pointer.x, pointer.y);
      const read = (statistic: GPUSplatDepthStatistic) => {
        const depth = peek(outputs[statistic])?.[pixel.index];
        return depth === undefined
          ? '…'
          : Number.isFinite(depth)
            ? `${depth.toFixed(0)} m`
            : 'none';
      };
      const chosen = DEPTH_STATISTICS[values.output] ?? 'expected';
      const other = chosen === 'expected' ? 'first-surface' : 'expected';
      const capacityLoss = peek(outputs.candidateOverflow)?.[0];
      const precisionCullCount = peek(outputs.precisionCullCount)?.[0];
      return {
        glyphs: [{shape: 'crosshair', at: [pointer.x, pointer.y]}],
        readout:
          `${chosen} ${read(chosen)} · ${other} ${read(other)}` +
          (capacityLoss ? ' · raster capacity loss' : '') +
          (precisionCullCount ? ` · ${precisionCullCount} projection precision culls` : '')
      };
    }
  },
  draw: ({inputs, outputs, values}) => [
    {
      layer: 'raster',
      values: outputs[DEPTH_STATISTICS[values.output] ?? 'expected'],
      columns: inputs.size.width,
      rows: inputs.size.height,
      range: inputs.range,
      hillshade: 0.55,
      elevation: 0.08
    }
  ]
});
