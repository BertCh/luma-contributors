// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {CPUAnalysisOperation} from '../../analysis-core/operations/cpu-analysis-operation';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {getCPUOperationFloat32Rows} from '../../analysis-core/operations/cpu-operation-rows';
import {validateOperationGraphNames} from '../../analysis-core/operations/gpu-contributor-operation';
import {RPC00BTransform} from './cpu-rpc-transform';
import {
  CPU_RPC_TRANSFORM_MAXIMUM_POINT_COUNT,
  type RPC00BTransformProps
} from './rpc-transform-parameters';

export type CPURPCGeographicToPixelOperationProps = Omit<
  RPC00BTransformProps,
  'maximumIterations' | 'maximumReprojectionResidual'
> & {
  pointCount: number;
  /** float32x3 in [longitude, latitude, ellipsoidal height] order. */
  ground: string;
  output: {
    /** float32x2 in tile-relative, pixel-center [line, sample] order. */
    lineSample: string;
    validity: string;
  };
};

/** Dense input-aligned results of the CPU forward camera transform. */
export type CPURPCGeographicToPixelResult = {
  /** float32x2 rows in tile-relative, pixel-center [line, sample] order; NaN where invalid. */
  lineSample: Float32Array;
  /** 1 where the point projects to a finite float32 pixel, otherwise 0. */
  validity: Uint32Array;
};

/**
 * Array form of {@link CPURPCGeographicToPixelOperation}: maps float32x3
 * [longitude, latitude, ellipsoidal height] rows to tile-relative [line, sample] rows.
 */
export function computeRPCGeographicToPixelOnCPU(
  ground: Float32Array,
  props: RPC00BTransformProps
): CPURPCGeographicToPixelResult {
  const id = props.id ?? 'rpc-geographic-to-pixel';
  validateRequirement(id, ground.length % 3 === 0, 'ground must contain whole float32x3 rows');
  const pointCount = ground.length / 3;
  validateCapacity(id, 'pointCount', pointCount, 0, CPU_RPC_TRANSFORM_MAXIMUM_POINT_COUNT);
  return projectRPCGroundRows(new RPC00BTransform({...props, id}), ground, pointCount);
}

function projectRPCGroundRows(
  camera: RPC00BTransform,
  grounds: ArrayLike<number>,
  pointCount: number
): CPURPCGeographicToPixelResult {
  const lineSample = new Float32Array(2 * pointCount).fill(NaN);
  const validity = new Uint32Array(pointCount);
  for (let pointIndex = 0; pointIndex < pointCount; pointIndex++) {
    const groundStart = 3 * pointIndex;
    const result = camera.geographicToPixel([
      grounds[groundStart],
      grounds[groundStart + 1],
      grounds[groundStart + 2]
    ]);
    const line = Math.fround(result.lineSample[0]);
    const sample = Math.fround(result.lineSample[1]);
    if (result.validity && Number.isFinite(line) && Number.isFinite(sample)) {
      lineSample[2 * pointIndex] = line;
      lineSample[2 * pointIndex + 1] = sample;
      validity[pointIndex] = 1;
    }
  }
  return {lineSample, validity};
}

/** Named mixed-graph adapter for the CPU forward camera transform. */
export class CPURPCGeographicToPixelOperation extends CPUAnalysisOperation {
  constructor(inputProps: CPURPCGeographicToPixelOperationProps) {
    const props = captureConstructionFields(inputProps, [
      'id',
      'model',
      'spatialContext',
      'imageOrigin',
      'pixelInterpretation',
      'denominatorTolerance',
      'pointCount',
      'ground',
      'output'
    ]);
    const {id = 'rpc-geographic-to-pixel', pointCount, ground} = props;
    validateCapacity(id, 'pointCount', pointCount, 0, CPU_RPC_TRANSFORM_MAXIMUM_POINT_COUNT);
    validateRequirement(
      id,
      props.output !== null && typeof props.output === 'object',
      'output must supply lineSample and validity graph names'
    );
    const {lineSample, validity: validityName} = captureConstructionFields(props.output, [
      'lineSample',
      'validity'
    ]);
    const output = {lineSample, validity: validityName};
    validateOperationGraphNames(id, {ground}, output);
    const camera = new RPC00BTransform({...props, id});
    super({
      id,
      inputs: {ground},
      outputs: {
        [output.lineSample]: {type: 'vector', format: 'float32x2', length: pointCount},
        [output.validity]: {type: 'vector', format: 'uint32', length: pointCount}
      },
      execute({inputs}) {
        const grounds = getCPUOperationFloat32Rows(id, inputs, 'ground', 'float32x3');
        validateRequirement(
          id,
          grounds.length === 3 * pointCount,
          'ground must contain pointCount float32x3 rows'
        );
        const {lineSample: lineSamples, validity} = projectRPCGroundRows(
          camera,
          grounds,
          pointCount
        );
        return {[output.lineSample]: lineSamples, [output.validity]: validity};
      }
    });
  }
}
