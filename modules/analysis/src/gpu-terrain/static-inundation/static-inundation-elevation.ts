// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {
  GPURasterBand,
  GPURasterBufferBand,
  GPURasterMetadata
} from '@luma.gl/graph/gpu-raster';
import {
  createFillNode,
  createWGSLKernelNode,
  getWGSLFloatLiteral,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {GET_QUIET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import type {NativeBandCalibration} from '../../raster-analysis/band-calibration/band-calibration-encoding';
import {
  getRasterBufferBandNodes,
  getRasterLabelBandNodes
} from '../../raster-analysis/raster-band-utils';

export type StaticInundationElevation = {
  band: GPURasterBufferBand<'float32'> & {validity: GraphDataView<'uint32'>};
  complete?: GraphDataView<'uint32'>;
};

// Every integer in this centered range has an exact float32 representation.
const MAXIMUM_EXACT_ELEVATION_DELTA = 2 ** 24;
const OPERATION = 'GPUTerrainStaticInundation';

/** Materializes one DEM for both connectivity modes, preserving native integer nodata. @internal */
export function getStaticInundationElevationNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  grid: GPURasterMetadata,
  elevation: GPURasterBand,
  calibration: NativeBandCalibration | undefined
): StaticInundationElevation & {nodes: GPUCommandNode<Parameters>[]} {
  const scratch = `${id}-internal-dem`;
  if (!calibration) {
    const canonical = getRasterBufferBandNodes(graph, scratch, elevation, grid, true);
    // A canonical gather always provides one float32 value and one validity word per cell.
    const values = canonical.band.storage.values as GraphDataView<'float32'>;
    return {
      nodes: canonical.nodes,
      band: {
        id: scratch,
        format: 'float32',
        storage: {kind: 'buffer', values},
        validity: canonical.band.validity!
      }
    };
  }

  const raw = getRasterLabelBandNodes(graph, scratch, elevation, grid);
  const cellCount = grid.width * grid.height;
  const values = createTransientView(graph, `${scratch}-values`, 'float32', cellCount);
  const validity = createTransientView(graph, `${scratch}-validity`, 'uint32', cellCount);
  const complete = createTransientView(graph, `${scratch}-complete`, 'uint32', 1);
  const {scale, offset: centeredOffset, integerOriginKey} = calibration;
  const constantElevation = integerOriginKey === undefined;
  const rawSample = 'rawElevation[rawElevationOffset + index]';
  const orderedSample =
    elevation.format === 'sint32' ? `bitcast<u32>(${rawSample}) ^ 0x80000000u` : rawSample;
  const initialize = createFillNode(graph, {
    id: `${scratch}-initialize`,
    operation: OPERATION,
    view: complete,
    type: 'u32',
    value: '1u'
  });
  const calibrate = createWGSLKernelNode(graph, {
    id: `${scratch}-rebase`,
    operation: OPERATION,
    variant: 'integer-elevation-rebase',
    invocationCount: cellCount,
    bindings: [
      getWGSLKernelBinding('rawElevation', raw.band.storage.values),
      getWGSLKernelBinding('rawValidity', raw.band.validity!),
      getWGSLKernelBinding('elevation', values, 'read_write'),
      getWGSLKernelBinding('elevationValidity', validity, 'read_write'),
      getWGSLKernelBinding('elevationComplete', complete, 'atomic')
    ],
    declarations: `${GET_QUIET_NAN_WGSL}\n${IS_FINITE_VALUE_WGSL}`,
    body: /* wgsl */ `
  var calibrated = getQuietNaN();
  var observed = false;
  if (rawValidity[rawValidityOffset + index] != 0u) {
    ${
      constantElevation
        ? `calibrated = ${getWGSLFloatLiteral(centeredOffset)};
    observed = true;`
        : `
    // Bias signed words into increasing unsigned order so the distance fits in u32.
    let ordered = ${orderedSample};
    let origin = ${integerOriginKey}u;
    let distance = max(ordered, origin) - min(ordered, origin);
    if (distance <= ${MAXIMUM_EXACT_ELEVATION_DELTA}u) {
      let centered = select(-f32(distance), f32(distance), ordered >= origin);
      calibrated = fma(centered, ${getWGSLFloatLiteral(scale)}, ${getWGSLFloatLiteral(centeredOffset)});
      observed = isFiniteValue(calibrated);
    }
    if (!observed) { atomicStore(&elevationComplete[elevationCompleteOffset], 0u); }`
    }
  }
  elevation[elevationOffset + index] = select(getQuietNaN(), calibrated, observed);
  elevationValidity[elevationValidityOffset + index] = select(0u, 1u, observed);`
  });
  return {
    nodes: [...raw.nodes, initialize, calibrate],
    band: {id: scratch, format: 'float32', storage: {kind: 'buffer', values}, validity},
    complete
  };
}
