// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUCrossViewPointQuery,
  getGPUCrossViewPointQueryParameterValues
} from '../../../../modules/analysis/src/raster-analysis/cross-view-point-query/index';
import {AnalysisValidationError} from '@luma-contributors/analysis/analysis-core';
import {
  GPU_PINHOLE_RECORD_LAYOUT,
  type GPUPinholeIntrinsics
} from '../../../../modules/analysis/src/analysis-core/contracts/camera-geometry';
import {
  createGPUQueryScene,
  SpatialPerceptionQuery,
  type GPUQueryView,
  type SpatialQueryLocation,
  type SpatialQueryPublication,
  type SpatialQueryTrack
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {GPU_MULTI_CAMERA_VISIBILITY} from '../../../../modules/analysis/src/pointcloud-analysis/multi-camera-association/index';
import type {ReplayPipeline, RigSnapshot} from './pipeline';
import {rasterBand, readWords, RigResources, type Column} from './resources';
import {CAMERAS, CLASS_NAME, IMAGE, PIXELS, STEP_MILLISECONDS, type Position} from './scene';

function readPinhole(records: DataView, camera: number): GPUPinholeIntrinsics {
  const {wordCount, fx, fy, cx, cy} = GPU_PINHOLE_RECORD_LAYOUT;
  const read = (word: number) => records.getFloat32((camera * wordCount + word) * 4, true);
  return {fx: read(fx), fy: read(fy), cx: read(cx), cy: read(cy)};
}

const incompleteLocation = (visibility: 'no-depth' | 'invalid') =>
  ({value: {point: null, visibility}, status: {complete: 0, inputIncomplete: 1}}) as const;

type HistoryFrame = Pick<RigSnapshot, 'replayGeneration' | 'frame'>;
type TrackSample = Omit<SpatialQueryTrack['samples'][number], 'time' | 'position'> & {
  readonly frame: number;
  readonly timestampMicroseconds: number;
  readonly position: Position | null;
};

export class RigHistory {
  private readonly history = new Map<number, TrackSample[]>();
  private replayGeneration?: symbol;

  push(snapshot: HistoryFrame & Pick<RigSnapshot, 'tracks'>): void {
    if (snapshot.replayGeneration !== this.replayGeneration) {
      this.history.clear();
      this.replayGeneration = snapshot.replayGeneration;
    }
    for (const track of snapshot.tracks) {
      const samples = this.history.get(track.id) ?? [];
      samples.push({
        frame: snapshot.frame,
        timestampMicroseconds: Math.round(snapshot.frame * STEP_MILLISECONDS * 1000),
        position: track.measured ? [...track.position] : null,
        visibility: track.measured
          ? 'observed'
          : track.views.includes(GPU_MULTI_CAMERA_VISIBILITY.centerOccluded)
            ? 'occluded'
            : 'missing'
      });
      this.history.set(track.id, samples);
    }
  }

  clear(): void {
    this.history.clear();
    this.replayGeneration = undefined;
  }

  samples(id: number, snapshot: HistoryFrame): readonly TrackSample[] {
    if (snapshot.replayGeneration !== this.replayGeneration) return [];
    return (this.history.get(id) ?? []).filter(sample => sample.frame <= snapshot.frame);
  }
}

/** Separate paths at an unmeasured sample or a missing replay ordinal. */
export function trackTrailSegments(samples: readonly TrackSample[]): Position[][] {
  const paths: Position[][] = [];
  let path: Position[] = [];
  let lastFrame = -1;
  for (const sample of samples) {
    if (!sample.position || sample.frame !== lastFrame + 1) {
      if (path.length > 1) paths.push(path);
      path = [];
    }
    if (sample.position) path.push(sample.position);
    lastFrame = sample.frame;
  }
  if (path.length > 1) paths.push(path);
  return paths;
}

export function rigQuery(pipeline: ReplayPipeline, snapshot: RigSnapshot, history: RigHistory) {
  return new SpatialPerceptionQuery({
    openQuery() {
      pipeline.requireCurrentSnapshot(snapshot);
      return {
        crossView(point, viewB): SpatialQueryPublication<SpatialQueryLocation> {
          const first = CAMERAS.findIndex(camera => camera.name === point.view);
          const second = CAMERAS.findIndex(camera => camera.name === viewB);
          if (first < 0 || second < 0 || first === second) {
            throw new Error('Select two different cameras for cross-view projection');
          }
          const source = snapshot.selection.cameras[first];
          const destination = snapshot.selection.cameras[second];
          if (source.status !== 'fresh' || destination.status !== 'fresh') {
            return {read: () => incompleteLocation('no-depth')};
          }
          const captureTimes = [source.frame.source, destination.frame.source];
          return {
            read: async () => {
              pipeline.requireCurrentSnapshot(snapshot);
              const {cameraInputComplete, calibrationComplete} = pipeline.columns;
              const [cameraCertificates, rigCertificate] = await Promise.all(
                [cameraInputComplete, calibrationComplete].map(readWords)
              );
              pipeline.requireCurrentSnapshot(snapshot);
              if (
                rigCertificate.getUint32(0, true) !== 1 ||
                cameraCertificates.getUint32(first * 4, true) !== 1 ||
                cameraCertificates.getUint32(second * 4, true) !== 1
              )
                return incompleteLocation('invalid');
              const [cameraPoses, pinholes] = await Promise.all(
                [pipeline.columns.cameraToRig, pipeline.columns.intrinsics].map(readWords)
              );
              pipeline.requireCurrentSnapshot(snapshot);
              let transform: Float32Array;
              let settings: Float32Array;
              try {
                transform = pipeline.crossViewPose(first, second, cameraPoses);
                settings = getGPUCrossViewPointQueryParameterValues({
                  first: readPinhole(pinholes, first),
                  second: readPinhole(pinholes, second),
                  relativeDepthTolerance: 0.025
                });
              } catch (reason) {
                if (reason instanceof AnalysisValidationError) return incompleteLocation('invalid');
                throw reason;
              }
              const resources = new RigResources(pipeline.device);
              try {
                const sceneQuery = createGPUQueryScene({
                  id: 'camera-rig-query',
                  device: pipeline.device,
                  bindScene(graph) {
                    const importHandle = (id: string, {buffer}: Column) =>
                      graph.importBuffer(
                        {id, byteLength: buffer.byteLength, usage: buffer.usage},
                        buffer
                      );
                    const view = <Format extends 'float32' | 'float32x2' | 'uint32'>(
                      id: string,
                      column: Column<Format>
                    ) =>
                      graph.createDataView(importHandle(id, column), {
                        format: column.format,
                        length: column.length
                      });
                    const {depth, validity} = pipeline.columns;
                    const depthHandle = importHandle('camera-rig-depth', depth);
                    const validityHandle = importHandle('camera-rig-validity', validity);
                    const band = (cameraIndex: number) => {
                      const byteOffset = 4 * PIXELS * cameraIndex;
                      return rasterBand(
                        CAMERAS[cameraIndex].name,
                        graph.createDataView(depthHandle, {
                          format: 'float32',
                          length: PIXELS,
                          byteOffset
                        }),
                        graph.createDataView(validityHandle, {
                          format: 'uint32',
                          length: PIXELS,
                          byteOffset
                        })
                      );
                    };
                    const views = new Map<string, GPUQueryView>(
                      [first, second].map(
                        (index, capture) =>
                          [
                            CAMERAS[index].name,
                            {
                              media: {
                                mediaIndex: index,
                                kind: 'video',
                                width: IMAGE.width,
                                height: IMAGE.height,
                                timestampMicroseconds: captureTimes[capture]
                              },
                              metricFrame: 'rig-local metres, Z up'
                            }
                          ] as const
                      )
                    );
                    return {
                      views,
                      projectPoint(_viewA, _viewB, queryPixels) {
                        const output = {
                          pixels: view(
                            'projected-pixel',
                            resources.column('projected-pixel', 'float32x2', 1)
                          ),
                          rowStatus: view(
                            'row-status',
                            resources.column('row-status', 'uint32', 1)
                          ),
                          status: {
                            complete: view(
                              'complete',
                              resources.column('query-complete', 'uint32', 1)
                            ),
                            approximation: view(
                              'approximation',
                              resources.column('query-approximation', 'uint32', 1)
                            )
                          }
                        };
                        graph.add(
                          new GPUCrossViewPointQuery({
                            firstGrid: IMAGE,
                            secondGrid: IMAGE,
                            firstDepth: band(first),
                            secondDepth: band(second),
                            queryPixels,
                            viewAToViewB: view(
                              'view-a-to-view-b',
                              resources.column(
                                'view-a-to-view-b',
                                'float32',
                                transform.length,
                                transform
                              )
                            ),
                            parameters: view(
                              'query-settings',
                              resources.column(
                                'query-settings',
                                'float32',
                                settings.length,
                                settings
                              )
                            ),
                            output
                          })
                        );
                        return output;
                      }
                    };
                  }
                });
                const {value, status} = await sceneQuery.dispatch({
                  name: 'locateInView',
                  arguments: {point, viewB}
                });
                return {value, status};
              } finally {
                resources.destroy();
              }
            }
          };
        },
        countObjects(className) {
          return {
            read: () => ({
              value: className === CLASS_NAME ? snapshot.trackCount : 0,
              status: {complete: snapshot.trackComplete ? 1 : 0}
            })
          };
        },
        objectTrack(id) {
          const samples = history
            .samples(id, snapshot)
            .map(({timestampMicroseconds, position, visibility}) => ({
              time: timestampMicroseconds / 1_000_000,
              position,
              visibility
            }));
          return {
            read: () => ({
              value: {objectId: id, frame: 'rig-local metres, Z up', samples},
              status: {complete: snapshot.trackComplete && samples.length > 0 ? 1 : 0}
            })
          };
        },
        submit() {
          pipeline.requireCurrentSnapshot(snapshot);
        },
        close() {}
      };
    }
  });
}
