// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  createWGSLKernelNode,
  validateCapacity,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength,
  type WGSLKernelBinding
} from '@luma-contributors/analysis/analysis-core';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {createContributorTransientView} from '../../analysis-core/kernels/contributor-transient-view';
import {
  GET_QUIET_NAN_SEEDED_WGSL,
  GUARDED_ATAN2_WGSL,
  IS_FINITE_VALUE_WGSL
} from '../../analysis-core/kernels/wgsl-common';
import {snapshotRasterGrid, validateRasterGrid} from '../raster-band-utils';
import {WAVE_GRAVITY} from './wave-dispersion';
import {
  GPU_WAVE_KINEMATIC_BATHYMETRY_DEFAULT_DIRECTIONS,
  GPU_WAVE_KINEMATIC_BATHYMETRY_DEFAULT_WAVELENGTHS,
  GPU_WAVE_KINEMATIC_BATHYMETRY_MAXIMUM_DIRECTIONS,
  GPU_WAVE_KINEMATIC_BATHYMETRY_MAXIMUM_WAVELENGTHS,
  GPU_WAVE_KINEMATIC_BATHYMETRY_PARAMETER_LENGTH,
  WAVE_KINEMATIC_BATHYMETRY_ID,
  WAVE_KINEMATIC_BATHYMETRY_SLOTS,
  getWaveKinematicBathymetryBinCount,
  getWaveKinematicBathymetryWindowGrid
} from './wave-kinematic-bathymetry-parameters';

const OPERATION = 'GPUWaveKinematicBathymetry';
const SLOTS = WAVE_KINEMATIC_BATHYMETRY_SLOTS;

/**
 * Output ports of {@link GPUWaveKinematicBathymetry}. Every view holds one value per window, on
 * the grid `getWaveKinematicBathymetryWindowGrid` returns.
 */
export type GPUWaveKinematicBathymetryOutput = {
  /**
   * Water depth in metres under the surface the images show. NaN where the window fails a
   * threshold or the waves do not feel the bed.
   */
  depth: GraphDataView<'float32'>;
  /**
   * Wavelength of the peak wave in metres. Zero where the window fails a threshold or the
   * spectrum peaks at the first or last candidate wavelength.
   */
  wavelength?: GraphDataView<'float32'>;
  /**
   * Phase speed of the peak wave in metres per second. Zero where the window fails or the lag is
   * too long to tell how far the wave moved.
   */
  celerity?: GraphDataView<'float32'>;
  /**
   * `[column, row]` unit vector of travel of the peak wave. Zero where the window fails, where
   * the wave did not move between the images, and where the lag is too long to tell which way it
   * moved.
   */
  direction?: GraphDataView<'float32x2'>;
  /**
   * Share of the window's image variance carried by the peak wave, 0 to 1, corrected for the
   * smoothing of the projection. Zero where too few pixels hold data.
   */
  quality?: GraphDataView<'float32'>;
  /** One where `depth` holds a depth. */
  validity: GraphDataView<'uint32'>;
};

/** Props of {@link GPUWaveKinematicBathymetry}. */
export type GPUWaveKinematicBathymetryProps = {
  /** Contributor and node ID prefix. Defaults to `wave-kinematic-bathymetry`. */
  id?: string;
  /** Image grid: axis-aligned square pixels in metres with columns advancing east. Compile-time. */
  grid: GPURasterMetadata;
  /** First image, one float32 per pixel. NaN marks no data. Any linear brightness unit. */
  first: GraphDataView<'float32'>;
  /** Validity of the first image, one uint32 per pixel: zero marks no data. Omit when NaN does. */
  firstValidity?: GraphDataView<'uint32'>;
  /** Second image on the same grid, `timeLag` seconds later. NaN marks no data. */
  second: GraphDataView<'float32'>;
  /** Validity of the second image, one uint32 per pixel: zero marks no data. */
  secondValidity?: GraphDataView<'uint32'>;
  /** Side of the analysis window in pixels, 16 to 96. Compile-time. */
  windowSize: number;
  /** Step between windows in pixels, 1 to `windowSize`. Compile-time. */
  windowStride: number;
  /** Candidate wave directions across the half plane. Compile-time. Defaults to 24. */
  directionCount?: number;
  /** Candidate wavelengths, spaced by a constant ratio. Compile-time. Defaults to 24. */
  wavelengthCount?: number;
  /** `GPU_WAVE_KINEMATIC_BATHYMETRY_PARAMETER_LENGTH` float32 values. Per-frame. */
  parameters: GraphDataView<'float32'>;
  output: GPUWaveKinematicBathymetryOutput;
};

/**
 * Estimates water depth from the motion of waves between two images taken a moment apart, such as
 * two bands of one satellite pass.
 *
 * For each window the images are tapered, projected on each candidate direction, and transformed
 * at each candidate wavelength. The strongest cross-spectrum gives the wavelength and direction of
 * the dominant wave; its phase gives how far the wave moved, so its speed; and linear dispersion
 * `c^2 = (g / k) tanh(k depth)` gives the depth that explains that speed.
 *
 * A window whose spectrum peaks at the first or last candidate wavelength has not resolved its
 * wave and reports nothing but `quality`.
 *
 * Two images fix the phase advance only up to a whole turn. The advance is taken as the smallest
 * one, which is right when the lag is shorter than half the wave period. Where the wave could
 * also have moved the other way round without exceeding its deep-water speed, the window reports
 * its wavelength and quality and no speed, direction or depth.
 *
 * Model limits: one wave per window, so crossing seas give the stronger one. A pattern that does
 * not move, such as the bed seen through clear water, pulls the phase toward zero and the depth
 * shallow. Depth is that under
 * the water level at the time of the images. It is resolved only where the waves feel the bed,
 * shallower than about a quarter of the wavelength at the default `maximumCelerityRatio` of 0.9,
 * and its error grows toward that limit: a relative error in celerity is amplified two to six
 * times in depth, and far more if the ratio is raised. Currents and wave nonlinearity near breaking add
 * to the measured speed and deepen the estimate. Images must be co-registered to well under the
 * distance a wave moves between them.
 *
 * Compile-time: grid dimensions, `windowSize`, `windowStride`, `directionCount`,
 * `wavelengthCount` and the optional outputs. Per-frame: everything in `parameters`.
 */
export class GPUWaveKinematicBathymetry implements GPUCommandNodeProducer {
  readonly id: string;
  /** Grid of the outputs: one cell per analysis window. */
  readonly windowGrid: GPURasterMetadata;
  private readonly props: Readonly<GPUWaveKinematicBathymetryProps>;
  private readonly directionCount: number;
  private readonly wavelengthCount: number;
  private readonly windowCount: number;

  constructor(props: GPUWaveKinematicBathymetryProps) {
    const captured = captureConstructionFields(props, [
      'id',
      'grid',
      'first',
      'firstValidity',
      'second',
      'secondValidity',
      'windowSize',
      'windowStride',
      'directionCount',
      'wavelengthCount',
      'parameters',
      'output'
    ]);
    this.id = captured.id ?? WAVE_KINEMATIC_BATHYMETRY_ID;
    const {id} = this;
    const grid = snapshotRasterGrid(captured.grid);
    const output = captureConstructionFields(captured.output, [
      'depth',
      'wavelength',
      'celerity',
      'direction',
      'quality',
      'validity'
    ]);
    this.props = Object.freeze({...captured, grid, output});

    const pixelCount = validateRasterGrid(id, grid);
    this.windowGrid = getWaveKinematicBathymetryWindowGrid(
      grid,
      captured.windowSize,
      captured.windowStride
    );
    this.windowCount = this.windowGrid.width * this.windowGrid.height;
    const {windowCount} = this;
    this.directionCount =
      captured.directionCount ?? GPU_WAVE_KINEMATIC_BATHYMETRY_DEFAULT_DIRECTIONS;
    this.wavelengthCount =
      captured.wavelengthCount ?? GPU_WAVE_KINEMATIC_BATHYMETRY_DEFAULT_WAVELENGTHS;
    // Three directions and three wavelengths are the fewest a peak can be refined across.
    validateCapacity(
      id,
      'directionCount',
      this.directionCount,
      3,
      GPU_WAVE_KINEMATIC_BATHYMETRY_MAXIMUM_DIRECTIONS
    );
    validateCapacity(
      id,
      'wavelengthCount',
      this.wavelengthCount,
      3,
      GPU_WAVE_KINEMATIC_BATHYMETRY_MAXIMUM_WAVELENGTHS
    );
    for (const name of ['first', 'second'] as const) {
      validateSinglePackedView(captured[name], ['float32'], `${id} ${name}`);
      validateViewLength(id, name, captured[name], pixelCount);
    }
    for (const name of ['firstValidity', 'secondValidity'] as const) {
      const view = captured[name];
      if (!view) continue;
      validateSinglePackedView(view, ['uint32'], `${id} ${name}`);
      validateViewLength(id, name, view, pixelCount);
    }
    validateSinglePackedView(captured.parameters, ['float32'], `${id} parameters`);
    validateRequirement(
      id,
      captured.parameters.length >= GPU_WAVE_KINEMATIC_BATHYMETRY_PARAMETER_LENGTH,
      `parameters must contain at least ${GPU_WAVE_KINEMATIC_BATHYMETRY_PARAMETER_LENGTH} float32 values`
    );
    validateRequirement(
      id,
      output.depth !== undefined && output.validity !== undefined,
      'output must provide depth and validity'
    );
    for (const name of ['depth', 'wavelength', 'celerity', 'quality'] as const) {
      const view = output[name];
      if (!view) continue;
      validateSinglePackedView(view, ['float32'], `${id} output.${name}`);
      validateViewLength(id, `output.${name}`, view, windowCount);
    }
    if (output.direction) {
      validateSinglePackedView(output.direction, ['float32x2'], `${id} output.direction`);
      validateViewLength(id, 'output.direction', output.direction, windowCount);
    }
    validateSinglePackedView(output.validity, ['uint32'], `${id} output.validity`);
    validateViewLength(id, 'output.validity', output.validity, windowCount);
    validateGraphOutputsDisjointFromInputs(
      id,
      {
        'output.depth': output.depth,
        'output.wavelength': output.wavelength,
        'output.celerity': output.celerity,
        'output.direction': output.direction,
        'output.quality': output.quality,
        'output.validity': output.validity
      },
      {
        first: captured.first,
        firstValidity: captured.firstValidity,
        second: captured.second,
        secondValidity: captured.secondValidity,
        parameters: captured.parameters
      }
    );
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props, windowCount, directionCount, wavelengthCount} = this;
    const {output, grid, windowSize, windowStride} = props;
    const recordCount = windowCount * directionCount;
    // The spectrum scratch is the largest binding: four float32 words per window and direction.
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      'spectrum scratch',
      recordCount * 16,
      'increase windowStride or reduce directionCount'
    );
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      'first',
      grid.width * grid.height * 4,
      'reduce the image size'
    );
    validateGraphViewsBelongToGraph(id, graph, [
      props.first,
      props.firstValidity,
      props.second,
      props.secondValidity,
      props.parameters,
      output.depth,
      output.wavelength,
      output.celerity,
      output.direction,
      output.quality,
      output.validity
    ]);
    // Per window and direction: phase advance, peak magnitude, signed wavelength, quality.
    const spectrum = createContributorTransientView(
      graph,
      `${id}-internal-spectrum`,
      'float32',
      recordCount * 4
    );
    const parametersBinding: WGSLKernelBinding = {
      name: 'parameters',
      view: props.parameters,
      type: 'f32',
      access: 'read'
    };
    const binCount = getWaveKinematicBathymetryBinCount(windowSize);
    const sizes = `w${windowSize}-s${windowStride}-d${directionCount}-k${wavelengthCount}`;
    const constants = /* wgsl */ `
override GRID_WIDTH: u32;
override WINDOW_COLUMNS: u32;
const WINDOW_SIZE: u32 = ${windowSize}u;
const WINDOW_STRIDE: u32 = ${windowStride}u;
const DIRECTION_COUNT: u32 = ${directionCount}u;
const WAVELENGTH_COUNT: u32 = ${wavelengthCount}u;
const BIN_COUNT: u32 = ${binCount}u;
const PI: f32 = 3.14159265358979;

// Offset of the vertex of the parabola through three equally spaced samples, within half a step.
fn getPeakOffset(low: f32, peak: f32, high: f32) -> f32 {
  let curvature = low - 2.0 * peak + high;
  if (!(curvature < 0.0)) { return 0.0; }
  return clamp(0.5 * (low - high) / curvature, -0.5, 0.5);
}`;
    const nodes: GPUCommandNode<Parameters>[] = [];

    const spectrumBindings: WGSLKernelBinding[] = [
      parametersBinding,
      {name: 'first', view: props.first, type: 'f32', access: 'read'},
      {name: 'second', view: props.second, type: 'f32', access: 'read'},
      {name: 'spectrum', view: spectrum, type: 'f32', access: 'read_write'}
    ];
    for (const name of ['firstValidity', 'secondValidity'] as const) {
      const view = props[name];
      if (view) spectrumBindings.push({name, view, type: 'u32', access: 'read'});
    }
    nodes.push(
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-spectrum`,
        operation: OPERATION,
        variant: `spectrum-${sizes}${props.firstValidity ? '-first-validity' : ''}${props.secondValidity ? '-second-validity' : ''}`,
        bindings: spectrumBindings,
        invocationCount: recordCount,
        constants: {GRID_WIDTH: grid.width, WINDOW_COLUMNS: this.windowGrid.width},
        declarations: /* wgsl */ `${constants}
${IS_FINITE_VALUE_WGSL}
${GUARDED_ATAN2_WGSL}

fn getWavelength(position: f32) -> f32 {
  let shortest = parameters[parametersOffset + ${SLOTS.minimumWavelength}u];
  let longest = parameters[parametersOffset + ${SLOTS.maximumWavelength}u];
  return shortest * pow(longest / shortest, position / f32(WAVELENGTH_COUNT - 1u));
}

// A pixel counts when both images hold a value there and neither marks it as no data.
fn hasPixel(pixel: u32, value: vec2<f32>) -> bool {
  return isFiniteValue(value.x) && isFiniteValue(value.y)${
    props.firstValidity ? ' && firstValidity[firstValidityOffset + pixel] != 0u' : ''
  }${props.secondValidity ? ' && secondValidity[secondValidityOffset + pixel] != 0u' : ''};
}`,
        body: /* wgsl */ `
  let windowIndex = index / DIRECTION_COUNT;
  let directionIndex = index % DIRECTION_COUNT;
  let origin = (windowIndex / WINDOW_COLUMNS) * WINDOW_STRIDE * GRID_WIDTH +
    (windowIndex % WINDOW_COLUMNS) * WINDOW_STRIDE;
  // The window size and candidate counts are compile-time, so these are not data-sized loops.
  var taper: array<f32, WINDOW_SIZE>;
  for (var offset = 0u; offset < WINDOW_SIZE; offset++) {
    taper[offset] = 0.5 - 0.5 * cos(2.0 * PI * (f32(offset) + 0.5) / f32(WINDOW_SIZE));
  }
  var weightSum = 0.0;
  var valueSum = vec2<f32>(0.0);
  var validCount = 0u;
  // Brightness is measured from the first pixel with data, so a large constant level does not
  // use up the float32 digits the waves need.
  var reference = vec2<f32>(0.0);
  for (var row = 0u; row < WINDOW_SIZE; row++) {
    for (var column = 0u; column < WINDOW_SIZE; column++) {
      let pixel = origin + row * GRID_WIDTH + column;
      let value = vec2<f32>(first[firstOffset + pixel], second[secondOffset + pixel]);
      if (hasPixel(pixel, value)) {
        if (validCount == 0u) { reference = value; }
        let weight = taper[row] * taper[column];
        weightSum += weight;
        valueSum += weight * (value - reference);
        validCount++;
      }
    }
  }
  var record = vec4<f32>(0.0);
  // The product can round a hair above a whole count, so the count gets that much slack.
  let required = parameters[parametersOffset + ${SLOTS.minimumValidFraction}u] *
    f32(WINDOW_SIZE * WINDOW_SIZE);
  if (f32(validCount) + 0.01 >= required && weightSum > 0.0) {
    let mean = valueSum / weightSum;
    let angle = PI * (f32(directionIndex) + 0.5) / f32(DIRECTION_COUNT);
    let axis = vec2<f32>(cos(angle), sin(angle));
    let center = f32(WINDOW_SIZE) / 2.0;
    // The projection of the tapered window on the direction: by the projection-slice theorem its
    // transform is the transform of the window along that direction.
    var bins: array<vec2<f32>, BIN_COUNT>;
    var variance = vec2<f32>(0.0);
    var weightSquareSum = 0.0;
    // How unevenly pixels fall between bins: zero when every pixel lands on one bin.
    var splitSum = 0.0;
    for (var row = 0u; row < WINDOW_SIZE; row++) {
      for (var column = 0u; column < WINDOW_SIZE; column++) {
        let pixel = origin + row * GRID_WIDTH + column;
        let value = vec2<f32>(first[firstOffset + pixel], second[secondOffset + pixel]);
        if (hasPixel(pixel, value)) {
          let weight = taper[row] * taper[column];
          let weighted = weight * (value - reference - mean);
          variance += weighted * weighted;
          weightSquareSum += weight * weight;
          let position = (f32(column) + 0.5 - center) * axis.x +
            (f32(row) + 0.5 - center) * axis.y + f32(BIN_COUNT - 1u) / 2.0;
          let low = u32(floor(position));
          let fraction = position - floor(position);
          splitSum += weight * fraction * (1.0 - fraction);
          bins[low] += (1.0 - fraction) * weighted;
          bins[low + 1u] += fraction * weighted;
        }
      }
    }
    // Each image is scaled by its own spread, so the units of brightness cancel before any
    // product of the two is formed.
    let spread = sqrt(variance);
    if (spread.x > 0.0 && spread.y > 0.0) {
      var magnitudes: array<f32, WAVELENGTH_COUNT>;
      var phases: array<f32, WAVELENGTH_COUNT>;
      var peak = 0u;
      let pixelSize = parameters[parametersOffset + ${SLOTS.pixelSize}u];
      for (var candidate = 0u; candidate < WAVELENGTH_COUNT; candidate++) {
        let phaseStep = 2.0 * PI * pixelSize / getWavelength(f32(candidate));
        var firstTransform = vec2<f32>(0.0);
        var secondTransform = vec2<f32>(0.0);
        for (var bin = 0u; bin < BIN_COUNT; bin++) {
          let phase = phaseStep * (f32(bin) - f32(BIN_COUNT - 1u) / 2.0);
          let rotation = vec2<f32>(cos(phase), -sin(phase));
          firstTransform += bins[bin].x * rotation;
          secondTransform += bins[bin].y * rotation;
        }
        firstTransform /= spread.x;
        secondTransform /= spread.y;
        // The cross-spectrum: the first transform times the conjugate of the second.
        let crossSpectrum = vec2<f32>(
          firstTransform.x * secondTransform.x + firstTransform.y * secondTransform.y,
          firstTransform.y * secondTransform.x - firstTransform.x * secondTransform.y
        );
        // Sharing a pixel between two bins smooths the projection and weakens a wave of this
        // length by this factor, which is at least one half at four pixels per wave.
        let response = 1.0 - 2.0 * (1.0 - cos(phaseStep)) * splitSum / weightSum;
        magnitudes[candidate] = length(crossSpectrum) / response;
        phases[candidate] = guardedAtan2(crossSpectrum.y, crossSpectrum.x);
        if (magnitudes[candidate] > magnitudes[peak]) { peak = candidate; }
      }
      if (magnitudes[peak] > 0.0) {
        // A spectrum no higher inside the range than at one of its ends has no peak there: the
        // wavelength is negated to say so.
        var offset = 0.0;
        var interior = -1.0;
        if (peak > 0u && peak < WAVELENGTH_COUNT - 1u &&
            magnitudes[peak] > magnitudes[0] &&
            magnitudes[peak] > magnitudes[WAVELENGTH_COUNT - 1u]) {
          offset = getPeakOffset(magnitudes[peak - 1u], magnitudes[peak], magnitudes[peak + 1u]);
          interior = 1.0;
        }
        record = vec4<f32>(
          phases[peak],
          magnitudes[peak],
          interior * getWavelength(f32(peak) + offset),
          min(2.0 * magnitudes[peak] * weightSquareSum / (weightSum * weightSum), 1.0)
        );
      }
    }
  }
  spectrum[spectrumOffset + 4u * index] = record.x;
  spectrum[spectrumOffset + 4u * index + 1u] = record.y;
  spectrum[spectrumOffset + 4u * index + 2u] = record.z;
  spectrum[spectrumOffset + 4u * index + 3u] = record.w;`
      })
    );

    const depthBindings: WGSLKernelBinding[] = [
      parametersBinding,
      {name: 'spectrum', view: spectrum, type: 'f32', access: 'read'},
      {name: 'depth', view: output.depth, type: 'f32', access: 'read_write'},
      {name: 'validity', view: output.validity, type: 'u32', access: 'read_write'}
    ];
    for (const name of ['wavelength', 'celerity', 'direction', 'quality'] as const) {
      const view = output[name];
      if (view) depthBindings.push({name, view, type: 'f32', access: 'read_write'});
    }
    const optional = ['wavelength', 'celerity', 'direction', 'quality'].filter(
      name => output[name as keyof GPUWaveKinematicBathymetryOutput]
    );
    nodes.push(
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-depth`,
        operation: OPERATION,
        variant: `depth-${sizes}${optional.map(name => `-${name}`).join('')}`,
        bindings: depthBindings,
        invocationCount: windowCount,
        constants: {GRID_WIDTH: grid.width, WINDOW_COLUMNS: this.windowGrid.width},
        declarations: /* wgsl */ `${constants}
${GET_QUIET_NAN_SEEDED_WGSL}

fn getMagnitude(windowIndex: u32, directionIndex: u32) -> f32 {
  return spectrum[spectrumOffset + 4u * (windowIndex * DIRECTION_COUNT + directionIndex) + 1u];
}`,
        body: /* wgsl */ `
  var best = 0u;
  for (var directionIndex = 1u; directionIndex < DIRECTION_COUNT; directionIndex++) {
    if (getMagnitude(index, directionIndex) > getMagnitude(index, best)) { best = directionIndex; }
  }
  let record = spectrumOffset + 4u * (index * DIRECTION_COUNT + best);
  let phase = spectrum[record];
  let magnitude = spectrum[record + 1u];
  let peakQuality = spectrum[record + 3u];
  var resolved = vec4<f32>(0.0);
  var travel = vec2<f32>(0.0);
  var bedDepth = getQuietNaN(index);
  var hasDepth = false;
  // A spectrum still rising at the end of the wavelength range has not resolved the wave.
  if (magnitude > 0.0 && spectrum[record + 2u] > 0.0 &&
      peakQuality >= parameters[parametersOffset + ${SLOTS.minimumQuality}u]) {
    // The spectrum is symmetric, so the neighbours of the first and last direction wrap.
    let offset = getPeakOffset(
      getMagnitude(index, (best + DIRECTION_COUNT - 1u) % DIRECTION_COUNT),
      magnitude,
      getMagnitude(index, (best + 1u) % DIRECTION_COUNT)
    );
    let angle = PI * (f32(best) + 0.5 + offset) / f32(DIRECTION_COUNT);
    let peakWavelength = spectrum[record + 2u];
    let waveNumber = 2.0 * PI / peakWavelength;
    let timeLag = parameters[parametersOffset + ${SLOTS.timeLag}u];
    resolved = vec4<f32>(peakWavelength, 0.0, 0.0, 0.0);
    // The phase is known up to a whole turn. If the wave could have gone the other way round
    // without exceeding its deep-water speed, the images do not say how it moved.
    let deepWaterAdvance = sqrt(${WAVE_GRAVITY} * waveNumber) * timeLag;
    if (2.0 * PI - abs(phase) > deepWaterAdvance) {
      let speed = abs(phase) / (waveNumber * timeLag);
      // tanh(k depth), from linear dispersion.
      let celerityRatio = speed * speed * waveNumber / ${WAVE_GRAVITY};
      resolved.y = speed;
      // A wave that did not move has no direction of travel.
      if (phase != 0.0) {
        travel = select(1.0, -1.0, phase < 0.0) * vec2<f32>(cos(angle), sin(angle));
      }
      if (celerityRatio > 0.0 &&
          celerityRatio < parameters[parametersOffset + ${SLOTS.maximumCelerityRatio}u]) {
        bedDepth = atanh(celerityRatio) / waveNumber;
        hasDepth = true;
      }
    }
  }
  depth[depthOffset + index] = bedDepth;
  validity[validityOffset + index] = select(0u, 1u, hasDepth);
  ${output.wavelength ? 'wavelength[wavelengthOffset + index] = resolved.x;' : ''}
  ${output.celerity ? 'celerity[celerityOffset + index] = resolved.y;' : ''}
  ${
    output.direction
      ? `direction[directionOffset + 2u * index] = travel.x;
  direction[directionOffset + 2u * index + 1u] = travel.y;`
      : ''
  }
  ${output.quality ? 'quality[qualityOffset + index] = peakQuality;' : ''}`
      })
    );
    return nodes;
  }

  addToGraph<Parameters>(graph: GPUCommandGraph<Parameters>): void {
    graph.add(this);
  }
}
