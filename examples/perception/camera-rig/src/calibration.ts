// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core/api';
import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {
  GPUAbsolutePoseConsensus,
  getGPUAbsolutePoseConsensusParameterValues
} from '../../../../modules/analysis/src/gpu-spatial-analysis/absolute-pose-consensus/index';
import {
  GPURigExtrinsicCalibration,
  getGPURigExtrinsicCalibrationParameterValues
} from '../../../../modules/analysis/src/raster-analysis/rig-extrinsic-calibration/index';
import {
  composePoseRecords,
  GPU_POSE_RECORD_LAYOUT,
  packGPUPoseRecord,
  projectPinhole
} from '../../../../modules/analysis/src/analysis-core/contracts/camera-geometry';
import {
  CAMERAS,
  CALIBRATION_POINTS,
  PINHOLE,
  PINHOLE_RECORD,
  cameraToWorld,
  worldToCamera,
  type Camera
} from './scene';
import {
  addRigKernel,
  readWords,
  RigGraph,
  RigResources,
  submitRigGraph,
  type Column
} from './resources';

// Bound each startup solve while leaving room for refinement after consensus.
const REPLAY_TARGET_MAXIMUM_ITERATIONS = 24;

export type CameraEstimate = {
  camera: Camera;
  translationErrorMeters: number;
  rotationErrorDegrees: number;
  residualRadians: number;
  residualMeters: number;
  edgeCount: number;
  initialResidualRadians: number;
  initialResidualMeters: number;
};

export type ReplayCalibration = {
  cameraToRig: Column<'float32'>;
  startupCameraToRig: Float32Array;
  validity: Column<'uint32'>;
  complete: Column<'uint32'>;
};

/** Certify each geometric source only when both its record and the whole rig solve are usable. */
export function addCameraInputCertificates(
  graph: RigGraph,
  cameraValidity: GraphDataView<'uint32'>,
  solveComplete: GraphDataView<'uint32'>,
  certificates: GraphDataView<'uint32'>
): void {
  addRigKernel(
    graph,
    'certify-calibrated-cameras',
    certificates.length,
    [
      ['cameraValidity', cameraValidity],
      ['solveComplete', solveComplete],
      ['certificates', certificates, 'write']
    ],
    '',
    /* wgsl */ `
    certificates[certificatesOffset + index] = u32(
      cameraValidity[cameraValidityOffset + index] == 1u && solveComplete[solveCompleteOffset] == 1u
    );
  `
  );
}

function fromAnchoredPose(anchor: Camera, words: DataView, cameraIndex: number): Camera {
  const {wordCount, rowStride, translationX} = GPU_POSE_RECORD_LAYOUT;
  const start = wordCount * Float32Array.BYTES_PER_ELEMENT * cameraIndex;
  const cameraToRig = packGPUPoseRecord(
    Array.from({length: wordCount}, (_, index) => words.getFloat32(start + index * 4, true))
  );
  const pose = composePoseRecords(cameraToRig, cameraToWorld(anchor));
  return {
    ...CAMERAS[cameraIndex],
    right: [pose[0], pose[rowStride], pose[2 * rowStride]],
    down: [pose[1], pose[rowStride + 1], pose[2 * rowStride + 1]],
    forward: [pose[2], pose[rowStride + 2], pose[2 * rowStride + 2]],
    origin: [pose[translationX], pose[translationX + rowStride], pose[translationX + 2 * rowStride]]
  };
}

/** Simulated non-coplanar target measurements, with a small fixed pixel localization error. */
function calibrationObservations(
  camera: Camera,
  cameraIndex: number,
  frameSet: number
): Float32Array {
  return Float32Array.from(
    CALIBRATION_POINTS.flatMap((point, row) => {
      const [column, pixelRow] = projectPinhole(worldToCamera(camera, point), PINHOLE_RECORD);
      const noisePhase = frameSet * (2.4 + 0.8 * cameraIndex);
      return [
        column + 0.04 * Math.sin(row + cameraIndex + noisePhase),
        pixelRow + 0.04 * Math.cos(2 * row + cameraIndex - noisePhase)
      ];
    })
  );
}

/** Accept a fixed-intrinsics target pose only after consensus and refinement succeed. */
export function addReplayTargetPose(
  graph: RigGraph,
  resources: RigResources,
  world: GraphDataView<'float32x3'>,
  cameraIndex: number,
  frameSet: number,
  maximumIterations = REPLAY_TARGET_MAXIMUM_ITERATIONS
) {
  const camera = CAMERAS[cameraIndex];
  const pointCount = world.length;
  const solverId = `rig-pnp-${frameSet}-${cameraIndex}`;
  const parameters = getGPUAbsolutePoseConsensusParameterValues('p3p', {
    camera: PINHOLE,
    seed: 19,
    scenario: frameSet * CAMERAS.length + cameraIndex,
    inlierThreshold: 0.5,
    tolerance: 1e-4,
    correspondenceCount: pointCount
  });
  const consensusValidity = resources.column('pose-validity', 'uint32', 1);
  const iterationLimitReached = resources.column('target-budget', 'uint32', 1);
  const accepted = resources.column('target-accepted', 'uint32', 1);
  const output = {
    transform: graph.view(resources.column('target-to-camera', 'float32', 13)),
    validity: graph.view(consensusValidity),
    inliers: graph.view(resources.column('target-inliers', 'uint32', pointCount)),
    inlierCount: graph.view(resources.column('target-inlier-count', 'uint32', 1)),
    truncatedCost: graph.view(resources.column('target-cost', 'float32', 1)),
    status: {
      iterationCount: graph.view(resources.column('target-iterations', 'uint32', 1)),
      converged: graph.view(resources.column('target-converged', 'uint32', 1)),
      iterationLimitReached: graph.view(iterationLimitReached)
    }
  };
  graph.add(
    new GPUAbsolutePoseConsensus({
      id: solverId,
      mode: 'p3p',
      source: world,
      target: graph.view(
        resources.column(
          'target-pixels',
          'float32x2',
          pointCount,
          calibrationObservations(camera, cameraIndex, frameSet)
        )
      ),
      hypothesisCount: 24,
      maximumIterations,
      parameters: graph.view(
        resources.column('pnp-parameters', 'uint32', parameters.length, parameters)
      ),
      output
    })
  );
  const acceptance = graph.view(accepted);
  addRigKernel(
    graph,
    `${solverId}-accept`,
    1,
    [
      ['poseValidity', output.validity],
      ['converged', output.status.converged],
      ['iterationLimitReached', output.status.iterationLimitReached],
      ['accepted', acceptance, 'write']
    ],
    '',
    /* wgsl */ `
    accepted[acceptedOffset] = u32(poseValidity[poseValidityOffset] == 1u &&
      converged[convergedOffset] == 1u && iterationLimitReached[iterationLimitReachedOffset] == 0u);
  `
  );
  return {
    pose: {transform: output.transform, validity: acceptance},
    consensusValidity,
    iterationLimitReached,
    accepted
  };
}

export async function estimateRig(device: Device): Promise<CameraEstimate[]> {
  const retained = new RigResources(device);
  try {
    return (await calibrateReplayRig(device, retained)).estimates;
  } finally {
    retained.destroy();
  }
}

/** Publish the refined calibration to the caller's resource lifetime. */
export async function calibrateReplayRig(
  device: Device,
  retained: RigResources
): Promise<{estimates: CameraEstimate[]; calibration: ReplayCalibration}> {
  const resources = new RigResources(device);
  const graph = new RigGraph(device, {id: 'camera-rig-calibration'});
  try {
    const scalar = (name: string) => graph.view(resources.column(name, 'uint32', 1));
    const pointCount = CALIBRATION_POINTS.length;
    const world = graph.view(
      resources.column(
        'calibration-target',
        'float32x3',
        pointCount,
        Float32Array.from(CALIBRATION_POINTS.flat())
      )
    );
    const fitTarget = (cameraIndex: number, frameSet: number) =>
      addReplayTargetPose(graph, resources, world, cameraIndex, frameSet).pose;
    const targetPoses = CAMERAS.map((_, cameraIndex) => fitTarget(cameraIndex, 0));

    const observations = [
      [0, 1],
      [1, 2],
      [2, 3],
      [3, 0],
      [0, 2],
      [1, 3]
    ].map(([leftCamera, rightCamera]) => ({
      kind: 'known-target' as const,
      frameSet: 0,
      leftCamera,
      rightCamera,
      leftPose: targetPoses[leftCamera],
      rightPose: targetPoses[rightCamera]
    }));
    observations.push({
      kind: 'known-target',
      frameSet: 1,
      leftCamera: 0,
      rightCamera: 2,
      leftPose: fitTarget(0, 1),
      rightPose: fitTarget(2, 1)
    });
    const parameters = getGPURigExtrinsicCalibrationParameterValues();
    const settings = graph.view(
      resources.column('rig-parameters', 'uint32', parameters.length, parameters)
    );
    const addCalibration = (id: string, maximumIterations: number, outputs: RigResources) => {
      const cameraToRig = outputs.column(
        'camera-to-rig',
        'float32',
        GPU_POSE_RECORD_LAYOUT.wordCount * CAMERAS.length
      );
      const validity = outputs.column('rig-validity', 'uint32', CAMERAS.length);
      const residuals = resources.column('rig-residuals', 'float32x2', CAMERAS.length);
      const complete = outputs.column('rig-complete', 'uint32', 1);
      const edgeCounts = resources.column('rig-edge-counts', 'uint32', CAMERAS.length);
      graph.add(
        new GPURigExtrinsicCalibration({
          id,
          cameraCount: CAMERAS.length,
          observations,
          maximumIterations,
          hypothesisCount: 1,
          parameters: settings,
          output: {
            cameraToRig: graph.view(cameraToRig),
            validity: graph.view(validity),
            residuals: graph.view(residuals),
            edgeCounts: graph.view(edgeCounts),
            edgeStatus: graph.view(
              resources.column('rig-edge-status', 'uint32', observations.length)
            ),
            status: {
              code: scalar('rig-code'),
              complete: graph.view(complete),
              inputIncomplete: scalar('rig-input-incomplete'),
              iterationCount: scalar('rig-iterations'),
              converged: scalar('rig-converged'),
              iterationLimitReached: scalar('rig-budget')
            }
          }
        })
      );
      return {cameraToRig, validity, residuals, complete, edgeCounts};
    };
    // The zero-iteration publication measures the same edges at the propagation seed.
    // Its poses and convergence certificate are unused; only the independent baseline is displayed.
    const initial = addCalibration('rig-seed', 0, resources);
    const {cameraToRig, validity, residuals, complete, edgeCounts} = addCalibration(
      'rig-refined',
      12,
      retained
    );
    submitRigGraph(device, resources.compile(graph));
    const [poseValues, flags, residualValues, certificate, counts, initialResiduals] =
      await Promise.all(
        [cameraToRig, validity, residuals, complete, edgeCounts, initial.residuals].map(readWords)
      );
    if (certificate.getUint32(0, true) !== 1)
      throw new Error('Calibration could not certify the full rig');
    const estimates = CAMERAS.map((truth, cameraIndex) => {
      if (flags.getUint32(cameraIndex * 4, true) !== 1)
        throw new Error(`Calibration did not connect ${truth.name}`);
      const camera = fromAnchoredPose(CAMERAS[0], poseValues, cameraIndex);
      const translationErrorMeters = Math.hypot(
        ...camera.origin.map((component, axis) => component - truth.origin[axis])
      );
      const basisDistanceSquared = (['right', 'down', 'forward'] as const).reduce(
        (sum, basis) =>
          sum +
          camera[basis].reduce(
            (distance, component, axis) => distance + (component - truth[basis][axis]) ** 2,
            0
          ),
        0
      );
      return {
        camera,
        translationErrorMeters,
        rotationErrorDegrees:
          (2 * Math.asin(Math.min(1, Math.sqrt(basisDistanceSquared / 8))) * 180) / Math.PI,
        residualRadians: residualValues.getFloat32(cameraIndex * 8, true),
        residualMeters: residualValues.getFloat32(cameraIndex * 8 + 4, true),
        edgeCount: counts.getUint32(cameraIndex * 4, true),
        initialResidualRadians: initialResiduals.getFloat32(cameraIndex * 8, true),
        initialResidualMeters: initialResiduals.getFloat32(cameraIndex * 8 + 4, true)
      };
    });
    const startupCameraToRig = Float32Array.from({length: cameraToRig.length}, (_, word) =>
      poseValues.getFloat32(word * 4, true)
    );
    return {estimates, calibration: {cameraToRig, startupCameraToRig, validity, complete}};
  } finally {
    resources.destroy();
  }
}
