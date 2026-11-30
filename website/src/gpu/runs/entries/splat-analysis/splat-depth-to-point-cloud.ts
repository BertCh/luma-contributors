// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// A north-up map of the first surfaces sampled by an orbiting camera. Muted splat centres
// show the whole survey, so gaps in the elevation-coloured points reveal occlusion and coverage.

import {
  getGPUSplatDepthParameterValues,
  GPUSplatDepth,
  GPUSplatDepthToPointCloud
} from '@luma-contributors/analysis/splat-analysis';
import {defineOperationRun} from '../../define-run';
import {createLegend} from '../../text';
import {addSplatDisplayKernel, addSplatMapPoints} from './_lib/display';
import {
  addSplatFrame,
  allocateSplatStatus,
  getSplatImageSize,
  getSplatOrbitCamera,
  SPLAT_DEFAULT_ORBIT,
  type SplatOrbit,
  uploadSplatScene
} from './_lib/graph';
import {createSplatSceneData, getWorldOfMap} from './_lib/scene';
import {parameters} from './splat-depth-to-point-cloud.parameters';

const IMAGE_ROWS = 96;
const ELEVATION_BREAKS = [125, 250, 375] as const;
const ELEVATION_COLORS = [
  [0.17, 0.49, 0.72],
  [0.15, 0.57, 0.4],
  [0.72, 0.46, 0.15],
  [0.78, 0.29, 0.4]
] as const;
const ELEVATION_LEGEND = createLegend({
  title: 'Elevation',
  entries: [
    `<${ELEVATION_BREAKS[0]} m`,
    `${ELEVATION_BREAKS[0]}–<${ELEVATION_BREAKS[1]} m`,
    `${ELEVATION_BREAKS[1]}–<${ELEVATION_BREAKS[2]} m`,
    `${ELEVATION_BREAKS[2]} m+`
  ].map((label, index) => ({label, swatch: ELEVATION_COLORS[index]}))
});

export default defineOperationRun({
  parameters,
  caption: 'Camera depth mapped north-up. The arrow shows camera aim. Synthetic mountain survey.',
  createInputs: ({aspect}) => {
    const orbit: SplatOrbit = {...SPLAT_DEFAULT_ORBIT};
    return {data: createSplatSceneData(aspect), size: getSplatImageSize(aspect, IMAGE_ROWS), orbit};
  },
  build(builder, {data, size, orbit}, values) {
    const {stride} = values;
    const pixelCount = size.width * size.height;
    const sampledCount = Math.ceil(size.width / stride) * Math.ceil(size.height / stride);
    const scene = uploadSplatScene(builder, data);
    const frame = addSplatFrame(builder, {
      id: 'frame',
      scene: scene.scene,
      cameraKind: 'perspective',
      pairsPerRow: 6,
      ...size
    });
    const depthSettings = builder.upload(
      'depth-settings',
      'float32',
      getGPUSplatDepthParameterValues()
    );
    const depthStatus = allocateSplatStatus(builder, 'depth', ['candidateOverflow']);
    const depth = new GPUSplatDepth({
      frame: frame.port,
      depthKind: 'z',
      parameters: depthSettings.view,
      output: {
        firstSurface: {
          depth: builder.allocate('first-surface-depth', 'float32', pixelCount).view,
          validity: builder.allocate('first-surface-validity', 'uint32', pixelCount).view
        },
        status: depthStatus.views
      }
    });
    builder.graph.add(depth);
    const depthRaster = depth.port.firstSurface;
    if (!depthRaster) throw new Error('splat-depth-to-point-cloud: expected a first-surface port');

    const positions = builder.allocate('cloud-positions', 'float32x3', sampledCount);
    const validity = builder.allocate('cloud-validity', 'uint32', sampledCount);
    const status = allocateSplatStatus(builder, 'cloud', [
      'invalidDepthCount',
      'candidateOverflow'
    ]);
    builder.graph.add(
      new GPUSplatDepthToPointCloud({
        depthRaster,
        stride,
        output: {positions: positions.view, validity: validity.view, status: status.views}
      })
    );
    const cloud = addSplatMapPoints(builder, 'cloud-display', data, positions, validity);
    const elevationBands = builder.allocate('elevation-bands', 'uint32', sampledCount);
    const bandTerms = ELEVATION_BREAKS.map(edge => `select(0u, 1u, elevation >= ${edge}.0)`);
    addSplatDisplayKernel(builder, {
      id: 'cloud-elevation-bands',
      count: sampledCount,
      bindings: {
        elevations: {buffer: cloud.elevations, type: 'f32', access: 'read'},
        bands: {buffer: elevationBands, type: 'u32', access: 'read_write'}
      },
      body: `let elevation = elevations[elevationsOffset + index];
let band = ${bandTerms.join(' +\n  ')};
bands[bandsOffset + index] = select(0xffffffffu, band, abs(elevation) < 1.0e20);`
    });
    return {
      outputs: {
        centres: addSplatMapPoints(builder, 'centre-context', data, scene.positions),
        cloud: cloud.positions,
        elevationBands,
        status: status.buffers
      },
      update: current => {
        frame.writeCamera(getSplatOrbitCamera(data, size, orbit));
        depthSettings.write(
          getGPUSplatDepthParameterValues({firstSurfaceOpacity: current.firstSurfaceOpacity})
        );
      }
    };
  },
  rebuildOn: ['stride'],
  interaction: {
    kind: 'aim',
    hint: 'fly the camera',
    rest: [0.5, 0.5],
    resolve(pointer, {inputs: {data, orbit}, outputs, peek}) {
      const bearing = SPLAT_DEFAULT_ORBIT.bearing + (pointer.unitX - 0.5) * 360;
      const elevation = SPLAT_DEFAULT_ORBIT.elevation + (0.5 - pointer.unitY) * 30;
      const rerun = bearing !== orbit.bearing || elevation !== orbit.elevation;
      orbit.bearing = bearing;
      orbit.elevation = elevation;

      // The orbit lies off-map. Place the direction marker just inside the map edge.
      const angle = (bearing * Math.PI) / 180;
      const east = Math.sin(angle);
      const north = Math.cos(angle);
      const edge = Math.min(
        data.extent.halfEast / Math.abs(east),
        data.extent.halfNorth / Math.abs(north)
      );
      const marker = getWorldOfMap(data, east * edge * 0.9, north * edge * 0.9);
      const arrowTip = getWorldOfMap(data, east * edge * 0.74, north * edge * 0.74);
      const candidateOverflow = peek(outputs.status.candidateOverflow)?.[0];
      const invalidDepthCount = peek(outputs.status.invalidDepthCount)?.[0];
      const compass = ((Math.round(bearing) % 360) + 360) % 360;
      const loss = candidateOverflow ? ' (candidate loss)' : '';
      const invalid = invalidDepthCount ? ` · ${invalidDepthCount} invalid depths` : '';
      return {
        rerun,
        glyphs: [
          {shape: 'arrow', from: marker, to: arrowTip},
          {shape: 'dot', at: marker}
        ],
        readout: `camera from ${compass}°${loss} · ${elevation.toFixed(0)}° up${invalid}`
      };
    }
  },
  draw: ({outputs}) => [
    {layer: 'dots', context: true, positions: outputs.centres.positions, radius: 1.7, alpha: 0.4},
    {
      layer: 'dots',
      positions: outputs.cloud,
      values: outputs.elevationBands,
      ramp: 'categorical',
      categories: ELEVATION_COLORS,
      radius: 2.5
    },
    {layer: 'text', ...ELEVATION_LEGEND}
  ]
});
