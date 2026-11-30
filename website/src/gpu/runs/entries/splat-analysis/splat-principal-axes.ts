// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// GPUSplatPrincipalAxes in perspective. Segments follow the chosen scene-space eigenvector
// from −2 to +2 standard deviations. Near ties keep their computed axes and change color.

import {
  getGPUSplatCameraParameterValues,
  getGPUSplatPrincipalAxesParameterValues,
  GPU_SPLAT_PRINCIPAL_AXES_COVARIANCE_STRIDE,
  GPU_SPLAT_PRINCIPAL_AXES_STATUS_DEGENERATE,
  GPU_SPLAT_PRINCIPAL_AXES_STATUS_INVALID,
  GPU_SPLAT_PRINCIPAL_AXES_STATUS_MASKED,
  GPU_SPLAT_PRINCIPAL_AXES_STATUS_VARIANCE_OVERFLOW,
  GPUSplatPrincipalAxes
} from '@luma-contributors/analysis/splat-analysis';
import {defineOperationRun} from '../../define-run';
import {chooseSticky, createPointIndex} from '../../pick';
import {createLegend} from '../../text';
import {addSplatViewPoints} from './_lib/display';
import {
  allocateSplatStatus,
  getSplatImageSize,
  getSplatOrbitCamera,
  uploadSplatScene
} from './_lib/graph';
import {createSplatSceneData} from './_lib/scene';
import {addSplatAxisSegments, sampleSplatAxisCentres} from './_lib/splat-principal-axes-support';
import {DEGENERACY_TOLERANCES, parameters} from './splat-principal-axes.parameters';

const AXES = ['majorAxes', 'middleAxes', 'minorAxes'] as const;
const SEPARATED_COLOR = 0;
const NEAR_TIE_COLOR = 1;

export default defineOperationRun({
  parameters,
  caption:
    'Principal directions at sampled centres in a synthetic mountain survey. ' +
    'Segments span ±2 standard deviations. Color marks rows with a near-tied eigenvalue pair.',
  createInputs({aspect, world}) {
    const data = createSplatSceneData(aspect);
    const image = getSplatImageSize(aspect);
    const camera = getSplatOrbitCamera(data, image, {bearing: 205, elevation: 22, distance: 950});
    const sample = sampleSplatAxisCentres(data.positions, camera, image, world);
    const pointIndex = createPointIndex(sample.centres);
    return {
      data,
      world,
      image,
      camera,
      sample,
      pointIndex: {
        ...pointIndex,
        nearest: (east: number, north: number) => pointIndex.nearest(east, north, sample.pickRadius)
      },
      previousSample: -1
    };
  },
  build(builder, {data, world, image, camera, sample}) {
    const {scene, positions} = uploadSplatScene(builder, data);
    const settings = builder.upload(
      'axes-settings',
      'float32',
      getGPUSplatPrincipalAxesParameterValues()
    );
    const eigenvalues = builder.allocate('eigenvalues', 'float32x3', data.count);
    const covariances = builder.allocate(
      'covariances',
      'float32',
      data.count * GPU_SPLAT_PRINCIPAL_AXES_COVARIANCE_STRIDE
    );
    const majorAxes = builder.allocate('major-axes', 'float32x3', data.count);
    const middleAxes = builder.allocate('middle-axes', 'float32x3', data.count);
    const minorAxes = builder.allocate('minor-axes', 'float32x3', data.count);
    const rowStatus = builder.allocate('row-status', 'uint32', data.count);
    const status = allocateSplatStatus(builder, 'axes', ['invalidCount']);
    builder.graph.add(
      new GPUSplatPrincipalAxes({
        scene,
        parameters: settings.view,
        output: {
          eigenvalues: eigenvalues.view,
          majorAxes: majorAxes.view,
          middleAxes: middleAxes.view,
          minorAxes: minorAxes.view,
          covariances: covariances.view,
          rowStatus: rowStatus.view,
          status: status.views
        }
      })
    );
    const cameraWords = builder.upload(
      'camera',
      'float32',
      getGPUSplatCameraParameterValues(camera)
    );
    const sampleRows = builder.upload('sample-rows', 'uint32', sample.rows);
    const centres = addSplatViewPoints(
      builder,
      'axes-centres',
      positions,
      cameraWords,
      image,
      world
    );
    const segments = [majorAxes, middleAxes, minorAxes].map((axes, component) =>
      addSplatAxisSegments(builder, AXES[component], {
        sampleRows,
        positions,
        camera: cameraWords,
        image,
        world,
        axes,
        eigenvalues,
        rowStatus,
        component
      })
    );
    return {
      outputs: {
        centres: centres.positions,
        segments,
        eigenvalues,
        rowStatus,
        invalidCount: status.buffers.invalidCount
      },
      update: current =>
        settings.write(
          getGPUSplatPrincipalAxesParameterValues({
            degeneracyTolerance: DEGENERACY_TOLERANCES[current.degeneracyTolerance]
          })
        )
    };
  },
  interaction: {
    kind: 'probe',
    hint: 'probe an axis',
    rest: [0.5, 0.5],
    resolve(pointer, {inputs, outputs, values, peek}) {
      const atRest = pointer.unitX === 0.5 && pointer.unitY === 0.5;
      const previous = inputs.previousSample;
      const keepPrevious =
        !atRest &&
        previous >= 0 &&
        inputs.pointIndex.distanceTo(previous, pointer.x, pointer.y) <= inputs.sample.pickRadius;
      const sample = chooseSticky(
        inputs.pointIndex,
        pointer.x,
        pointer.y,
        keepPrevious ? previous : -1
      );
      inputs.previousSample = sample;
      const invalidCount = peek(outputs.invalidCount)?.[0];
      const invalid = invalidCount ? `invalidCount ${invalidCount} · ` : '';
      if (sample < 0) return {readout: `${invalid}No sampled axis here`, spotlight: null};
      const row = inputs.sample.rows[sample];
      const component = values.output;
      const variance = peek(outputs.eigenvalues)?.[3 * row + component];
      const flags = peek(outputs.rowStatus)?.[row] ?? 0;
      const at = [
        inputs.sample.centres[2 * sample],
        inputs.sample.centres[2 * sample + 1]
      ] as const;
      const qualifier =
        flags & GPU_SPLAT_PRINCIPAL_AXES_STATUS_VARIANCE_OVERFLOW
          ? 'variance overflow'
          : flags & GPU_SPLAT_PRINCIPAL_AXES_STATUS_INVALID
            ? 'invalid'
            : flags & GPU_SPLAT_PRINCIPAL_AXES_STATUS_MASKED
              ? 'masked'
              : variance === undefined
                ? '…'
                : `${variance.toPrecision(3)} m² variance`;
      const nearTie =
        flags & GPU_SPLAT_PRINCIPAL_AXES_STATUS_DEGENERATE ? 'Row has near tie · ' : '';
      return {
        glyphs: [{shape: 'crosshair', at}],
        spotlight: {at, radius: 0.19},
        readout: `${invalid}${nearTie}${AXES[component]} ${qualifier}`
      };
    }
  },
  draw: ({outputs, values, theme}) => {
    const {separated, nearTie} = outputs.segments[values.output];
    return [
      {layer: 'dots', context: true, positions: outputs.centres, radius: 1.1, alpha: 0.45},
      {
        layer: 'lines',
        segments: separated,
        color: [...theme.categories[SEPARATED_COLOR], 1],
        radius: 1.7
      },
      {
        layer: 'lines',
        segments: nearTie,
        color: [...theme.categories[NEAR_TIE_COLOR], 1],
        radius: 1.7
      },
      {
        layer: 'text',
        ...createLegend({
          title: 'Eigenvalue pairs',
          entries: [
            {label: 'All separated', swatch: SEPARATED_COLOR},
            {label: 'Any near tie', swatch: NEAR_TIE_COLOR}
          ]
        })
      }
    ];
  }
});
