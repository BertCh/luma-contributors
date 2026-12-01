// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// Three perspective first-surface views update one TSDF volume. East–up slices show where
// their signed distances approach zero. Sliding north or south selects a slice of that volume.

import {
  getGPUSplatTSDFFusionParameterValues,
  GPU_SPLAT_TSDF_FUSION_PARAMETER_LENGTH,
  GPUSplatTSDFFusion,
  type GPUSplatVoxelGrid
} from '@luma-contributors/analysis/splat-analysis';
import {defineOperationRun} from '../../define-run';
import {chooseSticky, createPointIndex, getRasterCellCenter} from '../../pick';
import {createLegend, mergeText} from '../../text';
import {getSplatPixel} from './_lib/display';
import {
  allocateSplatStatus,
  getSplatImageSize,
  getSplatOrbitCamera,
  getSplatOrbitDistance,
  uploadSplatScene
} from './_lib/graph';
import {createSplatSceneData} from './_lib/scene';
import {addTSDFObservation, addTSDFSections} from './_lib/splat-tsdf-fusion-support';
import {parameters} from './splat-tsdf-fusion.parameters';

const CAMERA_ORBITS = [
  {bearing: 205, elevation: 48},
  {bearing: 55, elevation: 57},
  {bearing: 320, elevation: 66}
] as const;
const CELL_SIZE = 16;
const SECTION_BOTTOM = -64;
const SECTION_ROWS = 42;
const SECTION_COUNT = 21;
const SUMMIT_SLICE = (SECTION_COUNT - 1) / 2;
const SECTION_ALPHA = 0.75;
const SECTION_TRACK = {left: 0.72, bottom: 0.28, top: 0.72};

function getSectionTrackPosition(sliceIndex: number): number {
  const {bottom, top} = SECTION_TRACK;
  return bottom + ((top - bottom) * sliceIndex) / (SECTION_COUNT - 1);
}

export default defineOperationRun({
  parameters,
  caption: `Three cameras measure the synthetic mountain. Positive distances face the cameras,
    zero is near the inferred surface, and blank voxels are unobserved. Use the right track
    to change northing and point at the slice to read its normalized signed distances.`,
  createInputs({aspect, world}) {
    const data = createSplatSceneData(aspect);
    const size = getSplatImageSize(aspect, 64);
    const distance = getSplatOrbitDistance(data) * Math.max(1, aspect / 2);
    const cameras = CAMERA_ORBITS.map(orbit =>
      getSplatOrbitCamera(data, size, {...orbit, distance})
    );
    const section = getSplatImageSize(aspect, SECTION_ROWS);
    const visibleColumns = Math.max(1, Math.round(section.width * SECTION_TRACK.left));
    const sectionEnd = visibleColumns / section.width;
    const trackX = (sectionEnd + 1) / 2;
    const westEdge = data.summit[0] - (visibleColumns * CELL_SIZE) / 2;
    const grid: GPUSplatVoxelGrid = {
      origin: [westEdge, data.summit[1] - (SECTION_COUNT * CELL_SIZE) / 2, SECTION_BOTTOM],
      dimensions: [visibleColumns, SECTION_COUNT, section.height],
      cellSize: CELL_SIZE
    };
    const sectionIndex = createPointIndex(
      Array.from({length: SECTION_COUNT}, (_, index) => [0, getSectionTrackPosition(index)]).flat()
    );
    // A fixed reference point on the west flank while the pointer is on the track.
    const referenceColumn = Math.max(0.5, (data.summit[0] - 264 - westEdge) / CELL_SIZE);
    const referenceProbe = [
      (referenceColumn / section.width) * world.width,
      ((216 - SECTION_BOTTOM) / (section.height * CELL_SIZE)) * world.height
    ] as const;
    return {
      data,
      size,
      cameras,
      grid,
      section,
      sectionIndex,
      sectionEnd,
      trackX,
      referenceProbe,
      sliceIndex: SUMMIT_SLICE
    };
  },
  build(builder, {data, size, cameras, grid, section}, values) {
    const {scene} = uploadSplatScene(builder, data);
    const cellCount = grid.dimensions.reduce((total, dimension) => total * dimension, 1);
    const distances = builder.allocate('tsdf-distances', 'float32', cellCount);
    const weights = builder.allocate('tsdf-weights', 'float32', cellCount);
    const settings = builder.allocate(
      'tsdf-settings',
      'float32',
      GPU_SPLAT_TSDF_FUSION_PARAMETER_LENGTH
    );
    const observations = cameras.map((camera, index) => {
      const id = `tsdf-view-${index}`;
      const depthRaster = addTSDFObservation(builder, `${id}-depth`, scene, size, camera);
      const status = allocateSplatStatus(builder, id, [
        'count',
        'nonfiniteDepthCount',
        'candidateOverflow',
        'precisionCullCount',
        'invalidParameters',
        'complete'
      ]);
      builder.graph.add(
        new GPUSplatTSDFFusion({
          id,
          depthRaster,
          grid,
          truncation: values['truncation'],
          maximumWeight: values['maximumWeight'],
          parameters: settings.view,
          reset: index === 0,
          output: {distances: distances.view, weights: weights.view, status: status.views}
        })
      );
      return status.buffers;
    });
    return {
      outputs: {...addTSDFSections(builder, grid, section.width, distances, weights), observations},
      update: ({truncation, maximumWeight}) =>
        settings.write(getGPUSplatTSDFFusionParameterValues({truncation, maximumWeight}, grid))
    };
  },
  interaction: {
    kind: 'drag',
    hint: 'move the slice',
    // Rest on the divider so the first glide into the raster preserves the summit slice.
    rest: ({inputs}) => [inputs.sectionEnd, 0.5],
    resolve(pointer, {inputs, outputs, world, peek}) {
      const onTrack = pointer.unitX >= inputs.sectionEnd;
      const sliceIndex = onTrack
        ? chooseSticky(inputs.sectionIndex, 0, 1 - pointer.unitY, inputs.sliceIndex)
        : inputs.sliceIndex;
      inputs.sliceIndex = sliceIndex;
      const northing = inputs.grid.origin[1] + (sliceIndex + 0.5) * inputs.grid.cellSize;
      const {section} = inputs;
      const [probeX, probeY] = onTrack ? inputs.referenceProbe : [pointer.x, pointer.y];
      const pixel = getSplatPixel(section, world, probeX, probeY);
      const at = getRasterCellCenter(
        section.width,
        section.height,
        [0, 0, world.width, world.height],
        pixel.column,
        pixel.row
      );
      const trackX = world.width * inputs.trackX;
      const [columns, sliceCount, rows] = inputs.grid.dimensions;
      const elevationRow = rows - 1 - pixel.row;
      const column = Math.min(pixel.column, columns - 1);
      const voxelIndex = column + columns * (sliceIndex + sliceCount * elevationRow);
      const distance = peek(outputs.maskedField)?.[voxelIndex];
      const diagnostics = outputs.observations.map(status => ({
        capacityLoss: peek(status.candidateOverflow)?.[0],
        precisionCullCount: peek(status.precisionCullCount)?.[0],
        invalidParameters: peek(status.invalidParameters)?.[0],
        nonfiniteDepthCount: peek(status.nonfiniteDepthCount)?.[0],
        complete: peek(status.complete)?.[0]
      }));
      const issues = [
        diagnostics.some(status => status.capacityLoss) && 'raster capacity loss',
        diagnostics.some(status => status.precisionCullCount) && 'projection precision loss',
        diagnostics.some(status => status.invalidParameters) && 'invalid fusion settings',
        diagnostics.some(status => status.nonfiniteDepthCount) && 'nonfinite depth',
        diagnostics.some(
          status =>
            status.complete === 0 &&
            !status.capacityLoss &&
            !status.precisionCullCount &&
            !status.invalidParameters &&
            !status.nonfiniteDepthCount
        ) && 'incomplete observation'
      ].filter(Boolean);
      const sample =
        distance === undefined ? '…' : Number.isFinite(distance) ? distance.toFixed(2) : 'blank';
      return {
        focus: sliceIndex,
        glyphs: [
          {shape: 'crosshair', at},
          {
            shape: 'line',
            from: [trackX, world.height * SECTION_TRACK.bottom],
            to: [trackX, world.height * SECTION_TRACK.top]
          },
          {shape: 'dot', at: [trackX, world.height * getSectionTrackPosition(sliceIndex)]}
        ],
        readout: [`N ${northing} m · TSDF ${sample}`, ...issues].join(' · ')
      };
    }
  },
  draw: ({inputs, outputs, interaction, theme}) => {
    const sliceIndex = typeof interaction.focus === 'number' ? interaction.focus : SUMMIT_SLICE;
    const [red, green, blue] = theme.background;
    const swatch = ([valueRed, valueGreen, valueBlue]: readonly number[]) =>
      [
        red + SECTION_ALPHA * (valueRed - red),
        green + SECTION_ALPHA * (valueGreen - green),
        blue + SECTION_ALPHA * (valueBlue - blue)
      ] as const;
    return [
      {
        layer: 'raster',
        values: outputs.sections[sliceIndex],
        columns: inputs.section.width,
        rows: inputs.section.height,
        ramp: 'diverging',
        range: [-1, 1],
        alpha: SECTION_ALPHA,
        smoothing: true
      },
      {
        layer: 'text',
        ...mergeText(
          createLegend({
            corner: 'top-left',
            title: 'TSDF',
            entries: [
              {label: '+1', swatch: swatch(theme.diverging[5])},
              {label: '0', swatch: swatch(theme.diverging[2])},
              {label: '−1', swatch: swatch(theme.diverging[0])},
              {label: 'blank', swatch: [red, green, blue]}
            ]
          }),
          {
            labels: [{text: 'N', space: 'canvas', at: [inputs.trackX, 0.2], role: 'title'}]
          }
        )
      }
    ];
  }
});
