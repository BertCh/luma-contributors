// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterBufferBand} from '@luma.gl/graph/gpu-raster';
import {captureConstructionFields} from '../../../analysis-core/kernels/construction-snapshot';
import {validateRequirement} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {
  GPUContributorOperation,
  type GPUContributorOperationOutput
} from '../../../analysis-core/operations/gpu-contributor-operation';
import {
  capturePlaneSweepOutputStatus,
  GPUImagePlaneSweepDepth,
  resolvePlaneSweepShape,
  type GPUImagePlaneSweepDepthProps
} from './gpu-image-plane-sweep-depth';

type PlaneSweepBandPort = {values: string; validity?: string};

export type ImagePlaneSweepDepthOperationProps = Pick<
  GPUImagePlaneSweepDepthProps,
  'id' | 'device' | 'grid' | 'viewCount' | 'planeCount' | 'minimumSupport' | 'spatialContext'
> & {
  referenceImageWindow?: Omit<
    NonNullable<GPUImagePlaneSweepDepthProps['referenceImageWindow']>,
    'sourcePixelOrigin'
  > & {sourcePixelOrigin: string};
  image: PlaneSweepBandPort;
  intrinsics: string;
  extrinsics: string;
  parameters: string;
  prior?: PlaneSweepBandPort;
  inputStatus?: {complete?: string};
  output: {
    depth: string;
    selectedPlane: string;
    support: string;
    ambiguity: string;
    validity: string;
    points?: {positions: string; pixelRows: string; validity: string};
    status: {complete: string; approximation: string};
  };
};

/** Calibrated plane-sweep stereo as a named-value operation in a published GPUGraph. */
export class GPUImagePlaneSweepDepthOperation extends GPUContributorOperation {
  constructor(props: ImagePlaneSweepDepthOperationProps) {
    const {
      id,
      device,
      width,
      height,
      viewCount,
      planeCount,
      minimumSupport,
      pixelCount,
      spatialContext,
      referenceImageWindow
    } = resolvePlaneSweepShape(props);
    const {image, intrinsics, extrinsics, parameters, prior, inputStatus, output} =
      captureConstructionFields(props, [
        'image',
        'intrinsics',
        'extrinsics',
        'parameters',
        'prior',
        'inputStatus',
        'output'
      ]);
    validateRequirement(id, Boolean(image), 'image must supply a graph name for values');
    const imagePorts = captureConstructionFields(image, ['values', 'validity']);
    validateRequirement(
      id,
      prior !== null,
      'prior must supply a graph name for values when defined'
    );
    const priorPorts =
      prior === undefined ? undefined : captureConstructionFields(prior, ['values', 'validity']);
    const inputComplete =
      inputStatus && captureConstructionFields(inputStatus, ['complete']).complete;
    validateRequirement(
      id,
      Boolean(output),
      'output must supply depth, selectedPlane, support, ambiguity, validity and status'
    );
    const {depth, selectedPlane, support, ambiguity, validity, points, status} =
      captureConstructionFields(output, [
        'depth',
        'selectedPlane',
        'support',
        'ambiguity',
        'validity',
        'points',
        'status'
      ]);
    const {complete, approximation} = capturePlaneSweepOutputStatus(id, status, 'resource-names');
    validateRequirement(
      id,
      points === undefined || (points !== null && typeof points === 'object'),
      'output.points must be an object with graph names for positions, pixelRows and validity'
    );
    const pointPorts =
      points === undefined
        ? undefined
        : captureConstructionFields(points, ['positions', 'pixelRows', 'validity']);
    const inputs: Record<string, string> = {
      imageValues: imagePorts.values,
      intrinsics,
      extrinsics,
      parameters
    };
    if (referenceImageWindow) inputs['sourcePixelOrigin'] = referenceImageWindow.sourcePixelOrigin;
    if (imagePorts.validity !== undefined) inputs['imageMask'] = imagePorts.validity;
    if (priorPorts) {
      inputs['priorValues'] = priorPorts.values;
      if (priorPorts.validity !== undefined) inputs['priorMask'] = priorPorts.validity;
    }
    if (inputComplete !== undefined) inputs['inputComplete'] = inputComplete;
    const outputs: Record<string, GPUContributorOperationOutput> = {
      depth: {value: depth, format: 'float32', length: pixelCount},
      selectedPlane: {value: selectedPlane, format: 'uint32', length: pixelCount},
      support: {value: support, format: 'uint32', length: pixelCount},
      ambiguity: {value: ambiguity, format: 'float32', length: pixelCount},
      validity: {value: validity, format: 'uint32', length: pixelCount},
      complete: {value: complete, format: 'uint32', length: 1},
      approximation: {value: approximation, format: 'uint32', length: 1}
    };
    if (pointPorts) {
      outputs['pointPositions'] = {
        value: pointPorts.positions,
        format: 'float32x3',
        length: pixelCount
      };
      outputs['pointPixelRows'] = {
        value: pointPorts.pixelRows,
        format: 'uint32',
        length: pixelCount
      };
      outputs['pointValidity'] = {value: pointPorts.validity, format: 'uint32', length: pixelCount};
    }
    super({
      id,
      inputs,
      outputs,
      createContributor: getView => {
        const band = (
          name: 'image' | 'prior',
          hasMask: boolean
        ): GPURasterBufferBand<'float32'> => ({
          id: name,
          format: 'float32',
          storage: {kind: 'buffer', values: getView(`${name}Values`, 'float32')},
          validity: hasMask ? getView(`${name}Mask`, 'uint32') : undefined
        });
        return new GPUImagePlaneSweepDepth({
          id,
          device,
          spatialContext,
          grid: {width, height},
          referenceImageWindow: referenceImageWindow && {
            sourceWidth: referenceImageWindow.sourceWidth,
            sourceHeight: referenceImageWindow.sourceHeight,
            sourcePixelOrigin: getView('sourcePixelOrigin', 'uint32')
          },
          viewCount,
          planeCount,
          minimumSupport,
          image: band('image', imagePorts.validity !== undefined),
          intrinsics: getView('intrinsics', 'float32'),
          extrinsics: getView('extrinsics', 'float32'),
          parameters: getView('parameters', 'float32'),
          prior:
            priorPorts === undefined ? undefined : band('prior', priorPorts.validity !== undefined),
          inputStatus:
            inputComplete === undefined
              ? undefined
              : {complete: getView('inputComplete', 'uint32')},
          output: {
            depth: getView<'float32'>('depth'),
            selectedPlane: getView<'uint32'>('selectedPlane'),
            support: getView<'uint32'>('support'),
            ambiguity: getView<'float32'>('ambiguity'),
            validity: getView<'uint32'>('validity'),
            points: pointPorts && {
              positions: getView<'float32x3'>('pointPositions'),
              pixelRows: getView<'uint32'>('pointPixelRows'),
              validity: getView<'uint32'>('pointValidity')
            },
            status: {
              complete: getView<'uint32'>('complete'),
              approximation: getView<'uint32'>('approximation')
            }
          }
        });
      }
    });
  }
}
