// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, CommandEncoder, Device, Texture} from '@luma.gl/core';
import {
  createTransientView,
  GPUCommandGraph,
  type CompiledGPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPURasterBufferBand} from '@luma.gl/graph/gpu-raster';
import {
  GPU_FRAME_STAMP_LAYOUT,
  GPU_PINHOLE_RECORD_LAYOUT,
  GPU_POSE_RECORD_LAYOUT
} from '../../../src/analysis-core/contracts/camera-geometry';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {DEPTH_REPROJECTION_PARAMETER_COUNT} from '../../../src/raster-analysis/depth-reprojection/index';
import {
  getMonocularDepthWeightLayout,
  GPURasterMonocularDepth
} from '../../../src/raster-analysis/monocular-depth/index';
import {
  getRaftSmallWeightLayout,
  GPURasterOpticalFlow
} from '../../../src/raster-analysis/optical-flow/index';
import {VIDEO_FRAME_IDENTITY_WORD_COUNT} from '../../../src/raster-analysis/video-frame-tensor/index';
import {GPUDepthUnprojection} from '../../../src/raster-analysis/depth-unprojection/index';
import {
  getGPUObjectPropagationParameterValues,
  GPUObjectPropagation
} from '../../../src/raster-analysis/object-propagation/index';
import {GPUDepthTSDFFusion} from '../../../src/raster-analysis/voxelization/depth-tsdf-fusion/index';
import {getGPUVolumeVoxelizationParameterValues} from '../../../src/raster-analysis/voxelization/voxelization-parameters';
import {createOutputBuffer, readUint32, submitGraph} from '../../utils/gpu-contributor-test-utils';
import {SYNTHETIC_DEPTH_MODEL, depthWeights} from '../monocular-depth/monocular-depth-test-data';
import {randomWeights} from '../optical-flow/raft-small-test-data';
import {
  ANALYSIS_SIZE,
  FRAME_COUNT,
  REPLAY_HEIGHT,
  REPLAY_STAGES,
  REPLAY_WIDTH,
  type ReplayStage,
  type ReplayStep
} from './perception-replay';
import {addReplayDepthCalibration, retainInferredReplayDepth} from './replay-depth';
import {
  addReplayOutputSummary,
  addReplayStageCounter,
  decodeReplayOutputSummary,
  REPLAY_OUTPUT_SUMMARY_WORDS
} from './replay-evidence';
import {
  COMPETING_COPY_BYTES,
  COMPETING_COPY_SENTINEL,
  getResidentMemoryEvidence
} from './replay-report';
import {
  addProductionDepthReprojection,
  addProductionVideoTensor,
  getProductionReprojectionParameters,
  getProductionReprojectionTransform,
  getReplayPinholeRecord,
  PRODUCTION_VIDEO_TEXTURE_FORMAT
} from './replay-production-stages';
import {REPLAY_TEXTURE_USAGE, uploadReplayVideoFrame} from './replay-video-tensor';

export const VOLUME_DIMENSIONS = [24, 20, 24] as const;
export const FLOW_ITERATIONS = 1;
export const MODEL_INPUT_LIMIT = 70;
const PIXEL_COUNT = ANALYSIS_SIZE ** 2;
const VOLUME_CELL_COUNT = VOLUME_DIMENSIONS[0] * VOLUME_DIMENSIONS[1] * VOLUME_DIMENSIONS[2];
const GRID = {width: ANALYSIS_SIZE, height: ANALYSIS_SIZE};
const COLOR_PLANES = ['red', 'green', 'blue'] as const;

type ReplayWords = Float32Array | Uint32Array;
type ResourceWrapper = {id: string; buffer: Buffer};
type ImportedFormat = 'float32' | 'uint32' | 'float32x3' | 'float32x4';

type FrameInput = {
  rgba: Uint8Array<ArrayBuffer>;
  cameraToWorld: Float32Array;
  maskBox: Float32Array;
  mask: Uint32Array;
  stamp: Uint32Array;
};

function importViews(graph: GPUCommandGraph) {
  return function view<Format extends ImportedFormat>(resource: ResourceWrapper, format: Format) {
    return importGraphBuffer(graph, resource.id, resource.buffer, format);
  };
}

/** Keeps all stage boundaries resident and reuses one backing per resource throughout the replay. */
export function createReplayPipeline(device: Device, withCompetingBuffers = false) {
  const buffers: Buffer[] = [];
  const compiledGraphs = new Map<ReplayStage, CompiledGPUCommandGraph>();
  let videoTexture: Texture | undefined;
  let diagnosticsGraph: CompiledGPUCommandGraph | undefined;
  const executionCounts = new Uint32Array(REPLAY_STAGES.length);
  const outputSummary = new Uint32Array(REPLAY_OUTPUT_SUMMARY_WORDS);

  function allocate(id: string, wordCount: number, values?: ReplayWords) {
    const buffer = createOutputBuffer(device, wordCount);
    buffers.push(buffer);
    if (values) buffer.write(values);
    return {id, buffer};
  }

  function compile(
    stageName: ReplayStage,
    counts: ResourceWrapper,
    addNodes: (graph: GPUCommandGraph) => GraphDataView
  ) {
    const graph = new GPUCommandGraph(device, {id: `perception-budget-${stageName}`});
    const stageOutput = addNodes(graph);
    addReplayStageCounter(graph, importViews(graph)(counts, 'uint32'), stageName, stageOutput);
    compiledGraphs.set(stageName, graph.compile());
  }

  function destroy() {
    diagnosticsGraph?.destroy();
    for (const compiled of compiledGraphs.values()) compiled.destroy();
    for (const buffer of buffers) buffer.destroy();
    videoTexture?.destroy();
  }

  try {
    const textureFormat = PRODUCTION_VIDEO_TEXTURE_FORMAT;
    const texture = device.createTexture({
      format: textureFormat,
      width: REPLAY_WIDTH,
      height: REPLAY_HEIGHT,
      usage: REPLAY_TEXTURE_USAGE
    });
    videoTexture = texture;
    const stageCounts = allocate('stage-counts', executionCounts.length);
    const finalOutputSummary = allocate('output-summary', outputSummary.length);
    const copyWordCount = COMPETING_COPY_BYTES / Uint32Array.BYTES_PER_ELEMENT;
    const competingCopy = withCompetingBuffers
      ? {
          source: allocate(
            'competing-copy-source',
            copyWordCount,
            Uint32Array.of(COMPETING_COPY_SENTINEL)
          ),
          destination: allocate('competing-copy-destination', copyWordCount)
        }
      : undefined;
    const currentColor = allocate('current-color', 3 * PIXEL_COUNT);
    const previousColor = allocate('previous-color', 3 * PIXEL_COUNT);
    const colorValidity = allocate('color-validity', PIXEL_COUNT);
    const previousColorValidity = allocate('previous-color-validity', PIXEL_COUNT);
    const colorComplete = allocate('color-complete', 1);
    const videoIdentity = {
      stamp: allocate('video-frame-stamp', GPU_FRAME_STAMP_LAYOUT.wordCount),
      output: allocate('video-frame-identity', VIDEO_FRAME_IDENTITY_WORD_COUNT)
    };
    const depthComplete = allocate('depth-complete', 1);
    const flowComplete = allocate('flow-complete', 1);
    const flowHorizontal = allocate('flow-horizontal', PIXEL_COUNT);
    const flowVertical = allocate('flow-vertical', PIXEL_COUNT);
    const flowValidity = allocate('flow-validity', PIXEL_COUNT);
    const maskValues = allocate('mask-values', PIXEL_COUNT);
    const maskValidity = allocate('mask-validity', PIXEL_COUNT);
    const flowHistory = {
      horizontal: allocate('previous-to-reference-horizontal', PIXEL_COUNT),
      vertical: allocate('previous-to-reference-vertical', PIXEL_COUNT)
    };
    const composedFlow = {
      horizontal: allocate('current-to-reference-horizontal', PIXEL_COUNT),
      vertical: allocate('current-to-reference-vertical', PIXEL_COUNT)
    };
    const warpValues = allocate('warp-values', PIXEL_COUNT);
    const warpValidity = allocate('warp-validity', PIXEL_COUNT);
    const warpCoverage = allocate('warp-coverage', PIXEL_COUNT);
    const allValid = new Uint32Array(PIXEL_COUNT).fill(1);
    const visibility = allocate('visibility', PIXEL_COUNT, allValid);
    const currentDepth = allocate('current-depth', PIXEL_COUNT);
    const currentDepthValidity = allocate('current-depth-validity', PIXEL_COUNT);
    const inferredDepth = allocate('inferred-depth-cache', PIXEL_COUNT);
    const inferredDepthValidity = allocate('inferred-depth-validity-cache', PIXEL_COUNT);
    const frameGap = new Uint32Array(1);
    const replayTransforms = Array.from({length: FRAME_COUNT}, (_, gap) =>
      getProductionReprojectionTransform(gap, 0)
    );
    const projectionInputs = {
      parameters: allocate(
        'depth-reprojection-parameters',
        DEPTH_REPROJECTION_PARAMETER_COUNT,
        getProductionReprojectionParameters(GRID)
      ),
      previousToCurrent: allocate('depth-previous-to-current', GPU_POSE_RECORD_LAYOUT.wordCount),
      frameGap: allocate('depth-frame-gap', 1)
    };
    const cameraToWorld = allocate('camera-to-world', GPU_POSE_RECORD_LAYOUT.wordCount);
    const intrinsics = allocate(
      'intrinsics',
      GPU_PINHOLE_RECORD_LAYOUT.wordCount,
      getReplayPinholeRecord(GRID)
    );
    const placement = getGPUVolumeVoxelizationParameterValues({
      origin: [-0.5, -0.625, 0.75],
      voxelSize: 1 / 16
    });
    const volumePlacement = allocate('volume-placement', placement.length, placement);
    const cachedBox = allocate('cached-box', 4);
    const cachedAge = allocate('cached-object-age', 1);
    const objectIds = allocate('object-ids', 1, Uint32Array.of(0));
    const propagatedBox = allocate('propagated-box', 4);
    const propagatedAge = allocate('propagated-object-age', 1);
    const objectParameters = getGPUObjectPropagationParameterValues({});
    const objectParameterBuffer = allocate(
      'object-parameters',
      objectParameters.length,
      objectParameters
    );
    const adjacentFrameGap = allocate('object-frame-gap', 1);
    const objectFrameGap = new Uint32Array(1);
    let colorReference: Pick<ReplayStep, 'frameIndex' | 'timestampMicroseconds'> | undefined;
    let lastFrame: typeof colorReference;
    const points = allocate('points', 3 * PIXEL_COUNT);
    const pointValidity = allocate('point-validity', PIXEL_COUNT);
    const unprojectionComplete = allocate('unprojection-complete', 1);
    const fusionValidity = allocate('volume-validity', VOLUME_CELL_COUNT);
    const volumeDistances = allocate('volume-distances', VOLUME_CELL_COUNT);
    const volumeWeights = allocate('volume-weights', VOLUME_CELL_COUNT);
    const integratedVoxels = allocate('integrated-voxels', 1);
    const fusionComplete = allocate('fusion-complete', 1);
    const fusionInputIncomplete = allocate('fusion-input-incomplete', 1);
    const fusionNonfinite = allocate('fusion-nonfinite', 1);
    const fusionInvalidParameters = allocate('fusion-invalid-parameters', 1);
    const volumeReset = new Float32Array(VOLUME_CELL_COUNT);
    const rasterReset = new Uint32Array(PIXEL_COUNT);
    const scalarReset = Uint32Array.of(0);

    function colorBands(
      graph: GPUCommandGraph,
      resource: ResourceWrapper,
      validityResource: ResourceWrapper
    ) {
      const view = importViews(graph);
      const packed = view(resource, 'float32');
      const validity = view(validityResource, 'uint32');
      function colorBand(channel: 0 | 1 | 2): GPURasterBufferBand<'float32'> {
        return {
          id: COLOR_PLANES[channel],
          format: 'float32',
          validity,
          storage: {
            kind: 'buffer',
            values: graph.createDataView(packed.buffer, {
              format: 'float32',
              length: PIXEL_COUNT,
              byteOffset: channel * PIXEL_COUNT * Float32Array.BYTES_PER_ELEMENT
            })
          }
        };
      }
      return [colorBand(0), colorBand(1), colorBand(2)] as const;
    }

    function depthViews(graph: GPUCommandGraph, depth: ResourceWrapper, validity: ResourceWrapper) {
      const view = importViews(graph);
      return {depth: view(depth, 'float32'), validity: view(validity, 'uint32')};
    }

    compile('preprocessing', stageCounts, graph => {
      const view = importViews(graph);
      const complete = view(colorComplete, 'uint32');
      const output = {
        tensor: view(currentColor, 'float32'),
        validity: view(colorValidity, 'uint32'),
        status: {complete}
      };
      const size = [ANALYSIS_SIZE, ANALYSIS_SIZE] as const;
      addProductionVideoTensor(graph, texture, size, view(videoIdentity.stamp, 'uint32'), {
        ...output,
        frameIdentity: view(videoIdentity.output, 'uint32')
      });
      return complete;
    });

    const depthLayout = getMonocularDepthWeightLayout(SYNTHETIC_DEPTH_MODEL);
    const depthShards = depthWeights(depthLayout).map((values, index) =>
      allocate(`depth-weights-${index}`, values.length, values)
    );
    compile('depth', stageCounts, graph => {
      const view = importViews(graph);
      const relativeDepth = createTransientView(
        graph,
        'depth-internal-relative',
        'float32',
        PIXEL_COUNT
      );
      const relativeValidity = createTransientView(
        graph,
        'depth-internal-relative-validity',
        'uint32',
        PIXEL_COUNT
      );
      const complete = view(depthComplete, 'uint32');
      graph.add(
        new GPURasterMonocularDepth({
          device,
          grid: GRID,
          image: colorBands(graph, currentColor, colorValidity),
          maximumInputSize: MODEL_INPUT_LIMIT,
          model: SYNTHETIC_DEPTH_MODEL,
          weights: {buffers: depthShards.map(shard => view(shard, 'float32'))},
          output: {depth: relativeDepth, validity: relativeValidity, status: {complete}}
        })
      );
      const calibrated = depthViews(graph, currentDepth, currentDepthValidity);
      addReplayDepthCalibration(
        graph,
        {depth: relativeDepth, validity: relativeValidity, complete},
        calibrated
      );
      return calibrated.validity;
    });

    const flowLayout = getRaftSmallWeightLayout();
    const flowWeights = allocate(
      'raft-small-weights',
      flowLayout.elementCount,
      randomWeights(flowLayout)
    );
    compile('opticalFlow', stageCounts, graph => {
      const view = importViews(graph);
      const complete = view(flowComplete, 'uint32');
      graph.add(
        new GPURasterOpticalFlow({
          grid: GRID,
          // Inverse mask gather needs target-to-previous flow.
          first: colorBands(graph, currentColor, colorValidity),
          second: colorBands(graph, previousColor, previousColorValidity),
          normalization: 'zero-to-one',
          weights: {layout: flowLayout, values: view(flowWeights, 'float32')},
          maximumIterations: FLOW_ITERATIONS,
          output: {
            flow: {u: view(flowHorizontal, 'float32'), v: view(flowVertical, 'float32')},
            validity: view(flowValidity, 'uint32'),
            status: {complete}
          }
        })
      );
      return complete;
    });

    compile('maskPropagation', stageCounts, graph => {
      const view = importViews(graph);
      const coverage = view(warpCoverage, 'uint32');
      graph.add(
        new GPUObjectPropagation({
          id: 'production-object-propagation',
          grid: GRID,
          objectCount: 1,
          objects: {
            boxes: view(cachedBox, 'float32x4'),
            objectIds: view(objectIds, 'uint32'),
            age: view(cachedAge, 'uint32')
          },
          frameGap: view(adjacentFrameGap, 'uint32'),
          parameters: view(objectParameterBuffer, 'float32'),
          input: {
            id: 'cached-mask',
            format: 'uint32',
            storage: {kind: 'buffer', values: view(maskValues, 'uint32')},
            validity: view(maskValidity, 'uint32')
          },
          flow: {
            u: view(flowHorizontal, 'float32'),
            v: view(flowVertical, 'float32')
          },
          previousToReference: {
            u: view(flowHistory.horizontal, 'float32'),
            v: view(flowHistory.vertical, 'float32')
          },
          flowValidity: view(flowValidity, 'uint32'),
          flowComplete: view(flowComplete, 'uint32'),
          visibility: view(visibility, 'uint32'),
          output: {
            boxes: view(propagatedBox, 'float32x4'),
            age: view(propagatedAge, 'uint32'),
            objectIds: view(allocate('propagated-object-ids', 1), 'uint32'),
            propagatedFraction: view(allocate('object-propagated-fraction', 1), 'float32'),
            validity: view(allocate('propagated-object-validity', 1), 'uint32'),
            drift: view(allocate('object-drift', 1), 'uint32'),
            currentToReference: {
              u: view(composedFlow.horizontal, 'float32'),
              v: view(composedFlow.vertical, 'float32')
            },
            mask: {
              values: view(warpValues, 'uint32'),
              validity: view(warpValidity, 'uint32'),
              coverage
            },
            status: {
              complete: view(allocate('object-propagation-complete', 1), 'uint32'),
              unresolvedCount: view(allocate('object-propagation-unresolved', 1), 'uint32')
            }
          }
        })
      );
      return coverage;
    });

    compile('depthReprojection', stageCounts, graph => {
      const view = importViews(graph);
      const input = depthViews(graph, inferredDepth, inferredDepthValidity);
      const projected = depthViews(graph, currentDepth, currentDepthValidity);
      addProductionDepthReprojection(
        graph,
        GRID,
        input,
        view(projectionInputs.previousToCurrent, 'float32'),
        view(projectionInputs.frameGap, 'uint32'),
        view(projectionInputs.parameters, 'float32'),
        {
          ...projected,
          age: view(allocate('reprojected-pixel-age', PIXEL_COUNT), 'uint32'),
          pixelStatus: view(allocate('reprojected-pixel-status', PIXEL_COUNT), 'uint32'),
          propagatedFraction: view(allocate('reprojected-pixel-fraction', PIXEL_COUNT), 'float32')
        }
      );
      return projected.validity;
    });

    compile('unprojection', stageCounts, graph => {
      const view = importViews(graph);
      const complete = view(unprojectionComplete, 'uint32');
      graph.add(
        new GPUDepthUnprojection({
          id: 'production-depth-unprojection',
          grid: GRID,
          depth: {
            id: 'current-depth',
            format: 'float32',
            storage: {kind: 'buffer', values: view(currentDepth, 'float32')},
            validity: view(currentDepthValidity, 'uint32')
          },
          intrinsics: view(intrinsics, 'float32'),
          cameraToWorld: view(cameraToWorld, 'float32'),
          output: {
            positions: view(points, 'float32x3'),
            pixelRows: view(allocate('point-pixel-rows', PIXEL_COUNT), 'uint32'),
            validity: view(pointValidity, 'uint32'),
            status: {
              complete,
              approximation: view(allocate('unprojection-approximation', 1), 'uint32'),
              converged: view(allocate('unprojection-converged', 1), 'uint32'),
              iterationLimitReached: view(allocate('unprojection-iteration-limit', 1), 'uint32')
            }
          }
        })
      );
      return complete;
    });

    compile('fusion', stageCounts, graph => {
      const view = importViews(graph);
      const complete = view(fusionComplete, 'uint32');
      graph.add(
        new GPUDepthTSDFFusion({
          id: 'production-depth-tsdf-fusion',
          image: GRID,
          depth: {
            id: 'current-depth',
            format: 'float32',
            storage: {kind: 'buffer', values: view(currentDepth, 'float32')},
            validity: view(currentDepthValidity, 'uint32')
          },
          cameraToWorld: view(cameraToWorld, 'float32'),
          intrinsics: view(intrinsics, 'float32'),
          grid: {dimensions: VOLUME_DIMENSIONS, parameters: view(volumePlacement, 'float32')},
          truncation: 1 / 8,
          maximumWeight: 32,
          output: {
            distances: view(volumeDistances, 'float32'),
            weights: view(volumeWeights, 'float32'),
            validity: view(fusionValidity, 'uint32'),
            status: {
              count: view(integratedVoxels, 'uint32'),
              complete,
              inputIncomplete: view(fusionInputIncomplete, 'uint32'),
              invalidCount: view(fusionNonfinite, 'uint32'),
              invalidParameters: view(fusionInvalidParameters, 'uint32')
            }
          }
        })
      );
      return complete;
    });

    const outputGraph = new GPUCommandGraph(device, {id: 'perception-budget-output-evidence'});
    const outputView = importViews(outputGraph);
    addReplayOutputSummary(
      outputGraph,
      {
        maskCoverage: outputView(warpCoverage, 'uint32'),
        positions: outputView(points, 'float32x3'),
        pointValidity: outputView(pointValidity, 'uint32'),
        volumeWeights: outputView(volumeWeights, 'float32')
      },
      outputView(finalOutputSummary, 'uint32')
    );
    const compiledOutputGraph = outputGraph.compile();
    diagnosticsGraph = compiledOutputGraph;

    const stageMemory = Object.fromEntries(
      [...compiledGraphs.entries()].map(([stageName, {stats}]) => [
        stageName,
        {
          graphNodes: stats.nodeOrder.length,
          transientBufferBytes: stats.physicalTransientBytes,
          transientTextureBytes: stats.physicalTransientTextureBytes
        }
      ])
    );
    const callerBufferBytes = buffers.reduce((total, buffer) => total + buffer.byteLength, 0);
    const weightBytes = [...depthShards, flowWeights].reduce(
      (total, weight) => total + weight.buffer.byteLength,
      0
    );
    const callerTextureBytes = texture.width * texture.height * 4;
    const graphTransientBytes = [...compiledGraphs.values()].reduce(
      (total, {stats}) => total + stats.physicalTransientResourceBytes,
      compiledOutputGraph.stats.physicalTransientResourceBytes
    );

    return {
      stages: compiledGraphs,
      memory: {
        ...getResidentMemoryEvidence(callerBufferBytes, callerTextureBytes, graphTransientBytes),
        weightBytes,
        competitionBufferBytes: competingCopy
          ? competingCopy.source.buffer.byteLength + competingCopy.destination.buffer.byteLength
          : 0,
        stages: stageMemory
      },
      status: {
        preprocessedColor: currentColor.buffer,
        colorComplete: colorComplete.buffer,
        depthComplete: depthComplete.buffer,
        flowComplete: flowComplete.buffer,
        unprojectionComplete: unprojectionComplete.buffer,
        fusionComplete: fusionComplete.buffer,
        integratedVoxels: integratedVoxels.buffer
      },
      videoIdentity: videoIdentity.output.buffer,
      objectAge: cachedAge.buffer,
      propagatedMask: {
        values: warpValues.buffer,
        validity: warpValidity.buffer
      },
      flowInput: {
        referenceColor: previousColor.buffer,
        horizontal: flowHorizontal.buffer,
        vertical: flowVertical.buffer,
        validity: flowValidity.buffer,
        complete: flowComplete.buffer
      },
      async readExecutionEvidence() {
        finalOutputSummary.buffer.write(outputSummary);
        submitGraph(device, compiledOutputGraph);
        const [counts, summary, [competingCopySentinel]] = await Promise.all([
          readUint32(stageCounts.buffer),
          readUint32(finalOutputSummary.buffer),
          competingCopy ? readUint32(competingCopy.destination.buffer, 1) : [0]
        ]);
        return {counts, competingCopySentinel, ...decodeReplayOutputSummary(summary)};
      },
      reset() {
        colorReference = undefined;
        lastFrame = undefined;
        // Zero weight denotes unobserved TSDF; fusion ignores the initial distance at zero weight.
        volumeWeights.buffer.write(volumeReset);
        volumeDistances.buffer.write(volumeReset);
        stageCounts.buffer.write(executionCounts);
        warpCoverage.buffer.write(rasterReset);
        pointValidity.buffer.write(rasterReset);
        for (const resource of [
          currentColor,
          colorComplete,
          depthComplete,
          flowComplete,
          fusionComplete,
          integratedVoxels,
          unprojectionComplete
        ]) {
          resource.buffer.write(scalarReset);
        }
        competingCopy?.destination.buffer.write(scalarReset);
      },
      submitCompetingCopy() {
        if (!competingCopy) throw new Error('Competing copies are measured by the fixed replay');
        const encoder = device.createCommandEncoder({id: 'perception-budget-competing-copy'});
        try {
          encoder.copyBufferToBuffer({
            sourceBuffer: competingCopy.source.buffer,
            destinationBuffer: competingCopy.destination.buffer,
            size: COMPETING_COPY_BYTES
          });
          device.submit(encoder.finish());
        } finally {
          encoder.destroy();
        }
      },
      startFrame(step: ReplayStep, frame: FrameInput) {
        uploadReplayVideoFrame(texture, frame.rgba, step.timestampMicroseconds);
        cameraToWorld.buffer.write(frame.cameraToWorld);
        videoIdentity.stamp.buffer.write(frame.stamp);
        if (
          lastFrame &&
          (step.frameIndex <= lastFrame.frameIndex ||
            step.timestampMicroseconds < lastFrame.timestampMicroseconds)
        ) {
          colorReference = undefined;
          cachedAge.buffer.write(scalarReset);
          flowComplete.buffer.write(scalarReset);
          maskValidity.buffer.write(rasterReset);
          warpCoverage.buffer.write(rasterReset);
        }
        if (step.refreshMask) {
          // The fresh detection is the reference frame. Seed the history with identity flow.
          flowHistory.horizontal.buffer.write(rasterReset);
          flowHistory.vertical.buffer.write(rasterReset);
          maskValues.buffer.write(frame.mask);
          maskValidity.buffer.write(allValid);
          cachedBox.buffer.write(frame.maskBox);
          cachedAge.buffer.write(scalarReset);
        } else if (colorReference) {
          objectFrameGap[0] = step.frameIndex - colorReference.frameIndex;
          adjacentFrameGap.buffer.write(objectFrameGap);
        }
      },
      prepareDepthReprojection(frameIndex: number, sourceFrameIndex: number) {
        const gap = frameIndex - sourceFrameIndex;
        projectionInputs.previousToCurrent.buffer.write(replayTransforms[gap]);
        frameGap[0] = gap;
        projectionInputs.frameGap.buffer.write(frameGap);
      },
      endFrame(encoder: CommandEncoder, step: ReplayStep, stages: readonly ReplayStage[]) {
        function copy(source: ResourceWrapper, destination: ResourceWrapper) {
          encoder.copyBufferToBuffer({
            sourceBuffer: source.buffer,
            destinationBuffer: destination.buffer,
            size: source.buffer.byteLength
          });
        }
        const propagated = stages.includes('maskPropagation');
        // Keep the previous image paired with the composed mask flow. Without a
        // detection the most recent image just seeds the next optical-flow input.
        if (step.refreshMask || propagated || step.maskSourceFrame === null) {
          copy(currentColor, previousColor);
          copy(colorValidity, previousColorValidity);
          colorReference = step;
        }
        retainInferredReplayDepth(
          encoder,
          step,
          {depth: currentDepth.buffer, validity: currentDepthValidity.buffer},
          {depth: inferredDepth.buffer, validity: inferredDepthValidity.buffer}
        );
        if (propagated) {
          copy(composedFlow.horizontal, flowHistory.horizontal);
          copy(composedFlow.vertical, flowHistory.vertical);
          copy(propagatedAge, cachedAge);
        }
        lastFrame = step;
      },
      destroy
    };
  } catch (error) {
    destroy();
    throw error;
  }
}
