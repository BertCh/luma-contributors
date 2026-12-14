// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {readPackedBuffer, validateRequirement} from '@luma-contributors/analysis/analysis-core';
import {
  createGPUComputationRecord,
  describeGPUCommandGraph,
  getGPUComputationAdapter,
  GPUComputationRecorder
} from '@luma-contributors/analysis/computation-record';
import {
  gpuRasterStackAlignmentRecipe,
  describeRasterWindow,
  getGPURasterMosaicParameterValues,
  GPURasterBandCalibration,
  GPURasterMedoidComposite,
  GPURasterMosaic,
  GPURasterNBR
} from '@luma-contributors/analysis/raster-analysis';
import type {Device} from '@luma.gl/core/api';
import {GPUCommandGraph, type GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {GPURasterNDVI, type GPURasterBufferBand} from '@luma.gl/graph/gpu-raster';
import {addCogWindowToGraph} from '../../data/remote/cog-resident';
import {createGraphBufferImporter, submitGraph} from '../../engine/graph-buffers';
import {SpatialAnalysisResources} from '../../engine/resources';
import {
  SENTINEL_L2A_BANDS,
  SENTINEL_L2A_ID,
  validateSentinelL2AInputs,
  type SentinelL2AAcquisition,
  type SentinelL2AInputs
} from './sentinel-l2a-input';
import {
  addSentinelCompositePlanes,
  addSentinelIndexSlice,
  addSentinelNativeValidity
} from './sentinel-l2a-kernels';

type Format = 'uint32' | 'float32';
type AcquisitionCalibrations = ReturnType<typeof validateSentinelL2AInputs>[number][number];

/** Records the nodes scheduled by each scene stage through the graph's public pass declarations. */
class SentinelL2AStageGraph extends GPUCommandGraph<undefined> {
  private readonly stageNodes = new Map<string, string[]>();
  private currentStage?: string[];

  addStage<Result>(id: string, declare: () => Result): Result {
    validateRequirement(
      SENTINEL_L2A_ID,
      !this.currentStage && !this.stageNodes.has(id),
      `stage ${id} must be unique and declared outside another stage`
    );
    const nodeIds: string[] = [];
    this.currentStage = nodeIds;
    try {
      const result = declare();
      this.stageNodes.set(id, nodeIds);
      return result;
    } finally {
      this.currentStage = undefined;
    }
  }

  getStageNodes(id: string): readonly string[] {
    return this.stageNodes.get(id) ?? [];
  }

  override addComputePass(node: Parameters<GPUCommandGraph<undefined>['addComputePass']>[0]): void {
    super.addComputePass(node);
    this.currentStage?.push(node.id);
  }

  override addCopyPass(node: Parameters<GPUCommandGraph<undefined>['addCopyPass']>[0]): void {
    super.addCopyPass(node);
    this.currentStage?.push(node.id);
  }

  override addRenderPass(node: Parameters<GPUCommandGraph<undefined>['addRenderPass']>[0]): void {
    super.addRenderPass(node);
    this.currentStage?.push(node.id);
  }
}

/** Run the recorded chain with caller-owned scene resources. Set readStages for small audit tiles. */
export async function runSentinelL2A(
  device: Device,
  inputs: SentinelL2AInputs,
  options: {signal?: AbortSignal; readStages?: boolean} = {}
) {
  const {signal} = options;
  signal?.throwIfAborted();
  const calibrations = validateSentinelL2AInputs(inputs);
  // The declaration below is synchronous. The window producer snapshots pixels as it is added.
  // Clone grid, dataset and record metadata before awaiting asynchronous pipeline compilation.
  const {dataset, grid} = structuredClone({dataset: inputs.dataset, grid: inputs.grid});
  const cellCount = grid.width * grid.height;
  const resources = new SpatialAnalysisResources(device, SENTINEL_L2A_ID);
  try {
    const recorder = new GPUComputationRecorder();
    const graph = resources.track(
      recorder.recordKernels(new SentinelL2AStageGraph(device, {id: SENTINEL_L2A_ID}))
    );
    const importBuffer = createGraphBufferImporter(graph);
    function output<ValueFormat extends Format>(
      id: string,
      format: ValueFormat,
      count = cellCount
    ) {
      const buffer = resources.createBuffer(id, count * Uint32Array.BYTES_PER_ELEMENT);
      return {
        view: importBuffer(buffer, format, count),
        read: () => {
          signal?.throwIfAborted();
          return readPackedBuffer(buffer, 0, format, count);
        }
      };
    }

    function readAcquisition(
      acquisition: SentinelL2AAcquisition,
      id: string,
      pixelBounds: GraphDataView<'uint32'>,
      acquisitionCalibrations: AcquisitionCalibrations
    ) {
      const raw = acquisition.assets.map(({name, raster}) => {
        const readId = `${id}-${name}-read`;
        const description = describeRasterWindow(raster, {alphaBand: null}, readId);
        validateRequirement(
          readId,
          description.bands[0].format === 'uint32',
          'raster samples must decode to unsigned integer values'
        );
        const values = output(`${readId}-values`, 'uint32', description.pixelCount);
        const validity = output(`${readId}-validity`, 'uint32', description.pixelCount);
        const complete = output(`${readId}-complete`, 'uint32', 1);
        // GPURasterWindow publishes complete=1 with its immutable upload on every submission.
        // A failed copy fails graph execution, and nodata is represented by per-cell validity.
        graph.addStage(readId, () =>
          addCogWindowToGraph(graph, readId, raster, {
            bands: [{values: values.view, validity: validity.view}],
            status: {complete: complete.view}
          })
        );
        return {
          name,
          values,
          validity,
          complete,
          grid: description.grid,
          band: {
            id: name,
            format: 'uint32',
            validity: validity.view,
            noDataValue: 0,
            storage: {kind: 'buffer', values: values.view}
          } satisfies GPURasterBufferBand<'uint32'>
        };
      });
      const classification = raw[4];
      const calibrated = raw.slice(0, 4).map((source, bandIndex) => {
        const coefficients = acquisitionCalibrations[bandIndex];
        const bandId = `${id}-${source.name}`;
        validateRequirement(
          bandId,
          coefficients !== undefined,
          'encoding is required for reflectance'
        );
        const {encoding, scale, offset} = coefficients;
        const count = source.values.view.length;
        const values = output(`${bandId}-reflectance`, 'float32', count);
        const validity = output(`${bandId}-reflectance-validity`, 'uint32', count);
        const invalidCount = output(`${bandId}-calibration-invalid-count`, 'uint32', 1);
        const calibration = new GPURasterBandCalibration({
          id: `${bandId}-calibration`,
          grid: source.grid,
          input: {
            ...source.band,
            scale: encoding.kind === 'asset-scale-offset' ? scale : undefined,
            offset: encoding.kind === 'asset-scale-offset' ? offset : undefined
          },
          encoding,
          output: {
            values: values.view,
            validity: validity.view,
            status: {invalidCount: invalidCount.view}
          }
        });
        graph.addStage(calibration.id, () => graph.add(calibration));

        const clearValidity = output(`${bandId}-clear-validity`, 'uint32', count);
        const validityId = `${bandId}-scl-validity`;
        graph.addStage(validityId, () =>
          addSentinelNativeValidity(
            graph,
            validityId,
            {
              validity: validity.view,
              width: source.grid.width,
              resolution: SENTINEL_L2A_BANDS[bandIndex].resolution
            },
            {
              values: classification.values.view,
              validity: classification.validity.view,
              width: classification.grid.width
            },
            clearValidity.view
          )
        );
        return {
          sourceGrid: source.grid,
          band: {...calibration.outputBand, validity: clearValidity.view},
          values,
          validity,
          clearValidity,
          invalidCount
        };
      });

      const aligned = SENTINEL_L2A_BANDS.map(({name}) => ({
        values:
          name === 'scl'
            ? output(`${id}-${name}-aligned`, 'uint32')
            : output(`${id}-${name}-aligned`, 'float32'),
        validity: output(`${id}-${name}-aligned-validity`, 'uint32'),
        invalidCount: output(`${id}-${name}-alignment-invalid-count`, 'uint32', 1)
      }));
      const alignmentId = `${id}-align`;
      graph.addStage(alignmentId, () =>
        graph.add(gpuRasterStackAlignmentRecipe, {
          id: alignmentId,
          destinationGrid: grid,
          pixelBounds,
          bands: [
            ...calibrated.map(({sourceGrid, band}) => ({
              sourceGrid,
              input: band,
              kind: 'continuous' as const,
              method: 'bilinear' as const
            })),
            {
              sourceGrid: classification.grid,
              input: classification.band,
              kind: 'categorical',
              method: 'nearest'
            }
          ],
          output: {
            bands: aligned.map(({values, validity, invalidCount}) => ({
              values: values.view,
              validity: validity.view,
              status: {invalidCount: invalidCount.view}
            }))
          }
        })
      );
      const alignment = graph.getContribution(alignmentId, gpuRasterStackAlignmentRecipe);
      const [red, nearInfrared, shortwaveInfrared2] = alignment.outputs.bands;
      const vegetation = output(`${id}-ndvi-values`, 'float32');
      const vegetationValidity = output(`${id}-ndvi-validity`, 'uint32');
      const burnRatio = output(`${id}-nbr-values`, 'float32');
      const burnRatioValidity = output(`${id}-nbr-validity`, 'uint32');

      graph.addStage(`${id}-ndvi`, () =>
        new GPURasterNDVI({
          id: `${id}-ndvi`,
          width: grid.width,
          height: grid.height,
          epsilon: 1e-6,
          red,
          nearInfrared,
          output: vegetation.view,
          outputValidity: vegetationValidity.view
        }).addToGraph(graph)
      );
      graph.addStage(`${id}-nbr`, () =>
        graph.add(
          new GPURasterNBR({
            id: `${id}-nbr`,
            width: grid.width,
            height: grid.height,
            epsilon: 1e-6,
            nearInfrared,
            shortwaveInfrared2,
            output: burnRatio.view,
            outputValidity: burnRatioValidity.view
          })
        )
      );

      return {
        vegetation,
        vegetationValidity,
        burnRatio,
        burnRatioValidity,
        raw,
        calibrated,
        aligned,
        record: {
          id,
          itemId: acquisition.itemId,
          itemHref: acquisition.itemHref,
          datetime: acquisition.datetime,
          processingBaseline: acquisition.processingBaseline,
          providerOffsetApplied: acquisition.providerOffsetApplied,
          assets: acquisition.assets.map(({name, href, window, raster}, bandIndex) => ({
            name,
            href,
            window,
            grid: raw[bandIndex].grid,
            calibration: acquisitionCalibrations[bandIndex],
            noData: raster.bands?.[0]?.noData ?? raster.noData,
            stages: {
              read: `${id}-${name}-read`,
              ...(name === 'scl'
                ? {}
                : {
                    calibration: `${id}-${name}-calibration`,
                    validity: `${id}-${name}-scl-validity`
                  })
            }
          })),
          stages: {
            alignment: `${id}-align`,
            vegetation: `${id}-ndvi`,
            burnRatio: `${id}-nbr`,
            slice: `${id}-pack-indices`
          }
        }
      };
    }

    const cohorts = inputs.cohorts.map(({acquisitions, pixelBounds}, cohortIndex) => {
      const id = `cohort-${cohortIndex}`;
      const bounds = importBuffer(
        resources.createBuffer(`${id}-bounds`, new Uint32Array(pixelBounds)),
        'uint32'
      );
      const observations = output(
        `${id}-observations`,
        'float32',
        cellCount * acquisitions.length * 2
      );
      const slices = acquisitions.map((acquisition, sliceIndex) => {
        const sliceId = `${id}-slice-${sliceIndex}`;
        const slice = readAcquisition(
          acquisition,
          sliceId,
          bounds,
          calibrations[cohortIndex][sliceIndex]
        );
        const packId = `${sliceId}-pack-indices`;
        graph.addStage(packId, () =>
          addSentinelIndexSlice(
            graph,
            packId,
            slice.vegetation.view,
            slice.burnRatio.view,
            observations.view,
            sliceIndex,
            acquisitions.length
          )
        );
        return slice;
      });
      const composite = output(`${id}-composite`, 'float32', cellCount * 2);
      const sliceIndex = output(`${id}-slice-index`, 'uint32');
      const status = output(`${id}-medoid-status`, 'uint32');
      graph.addStage(`${id}-medoid`, () =>
        graph.add(
          new GPURasterMedoidComposite({
            id: `${id}-medoid`,
            cellCount,
            sliceCount: acquisitions.length,
            bandCount: 2,
            values: observations.view,
            output: {composite: composite.view, sliceIndex: sliceIndex.view, status: status.view}
          })
        )
      );
      const vegetation = output(`${id}-composite-ndvi`, 'float32');
      const burnRatio = output(`${id}-composite-nbr`, 'float32');
      const validity = output(`${id}-composite-validity`, 'uint32');
      const planesId = `${id}-composite-planes`;
      graph.addStage(planesId, () =>
        addSentinelCompositePlanes(graph, planesId, composite.view, status.view, {
          vegetation: vegetation.view,
          burnRatio: burnRatio.view,
          validity: validity.view
        })
      );
      return {
        slices,
        pixelBounds,
        vegetation,
        burnRatio,
        validity,
        sliceIndex,
        status,
        record: {
          id,
          pixelBounds,
          acquisitions: slices.map(slice => slice.record),
          stages: {medoid: `${id}-medoid`, planes: `${id}-composite-planes`}
        }
      };
    });

    const vegetation = output('mosaic-ndvi', 'float32');
    const burnRatio = output('mosaic-nbr', 'float32');
    const validity = output('mosaic-validity', 'uint32');
    const sourceIndex = output('mosaic-source-index', 'uint32');
    const mosaicSettings = resources.createBuffer(
      'mosaic-parameters',
      getGPURasterMosaicParameterValues(grid, cohorts.length, {
        pixelBounds: cohorts.map(cohort => cohort.pixelBounds)
      })
    );
    graph.addStage('mosaic', () =>
      graph.add(
        new GPURasterMosaic({
          id: 'mosaic',
          grid,
          rule: {kind: 'first-valid'},
          parameters: importBuffer(mosaicSettings, 'float32'),
          sources: cohorts.map(cohort => ({
            mask: cohort.validity.view,
            bands: [
              {
                id: 'ndvi',
                format: 'float32',
                storage: {kind: 'buffer', values: cohort.vegetation.view}
              },
              {
                id: 'nbr',
                format: 'float32',
                storage: {kind: 'buffer', values: cohort.burnRatio.view}
              }
            ]
          })),
          output: {
            values: [vegetation.view, burnRatio.view],
            validity: validity.view,
            sourceIndex: sourceIndex.view
          }
        })
      )
    );

    const authored = structuredClone({
      grid,
      dataset,
      clearClasses: [4, 5, 6],
      coarseClassRule: 'all intersecting SCL cells must be clear',
      resampling: {reflectance: 'strict bilinear', classification: 'nearest'},
      composite: 'minimum sum of Euclidean distances in (NDVI, NBR), earliest slice on ties',
      mosaic: {stage: 'mosaic', rule: 'first-valid'},
      cohorts: cohorts.map(cohort => cohort.record)
    });
    const compiled = resources.track(await graph.compileAsync());
    signal?.throwIfAborted();
    const described = describeGPUCommandGraph(compiled, {recorder});
    const {id: graphId, nodes} = described.graph;
    const compiledNodeIds = new Set(nodes.map(node => node.id));
    const assigned = new Set<string>();
    function resolveStage(id: string) {
      const nodeIds = [...graph.getStageNodes(id)];
      validateRequirement(
        SENTINEL_L2A_ID,
        nodeIds.length > 0 &&
          nodeIds.every(nodeId => compiledNodeIds.has(nodeId) && !assigned.has(nodeId)),
        `stage ${id} must identify at least one distinct compiled node`
      );
      for (const nodeId of nodeIds) assigned.add(nodeId);
      return {id, graphId, nodeIds};
    }
    const provenance = {
      ...authored,
      mosaic: {rule: authored.mosaic.rule, stage: resolveStage(authored.mosaic.stage)},
      cohorts: authored.cohorts.map(cohort => ({
        ...cohort,
        stages: {
          medoid: resolveStage(cohort.stages.medoid),
          planes: resolveStage(cohort.stages.planes)
        },
        acquisitions: cohort.acquisitions.map(acquisition => ({
          ...acquisition,
          stages: {
            alignment: resolveStage(acquisition.stages.alignment),
            vegetation: resolveStage(acquisition.stages.vegetation),
            burnRatio: resolveStage(acquisition.stages.burnRatio),
            slice: resolveStage(acquisition.stages.slice)
          },
          assets: acquisition.assets.map(asset => ({
            ...asset,
            stages: {
              read: resolveStage(asset.stages.read),
              calibration: asset.stages.calibration
                ? resolveStage(asset.stages.calibration)
                : undefined,
              validity: asset.stages.validity ? resolveStage(asset.stages.validity) : undefined
            }
          }))
        }))
      }))
    };
    validateRequirement(
      SENTINEL_L2A_ID,
      assigned.size === nodes.length,
      'stages must cover every compiled node'
    );
    const record = createGPUComputationRecord({
      id: SENTINEL_L2A_ID,
      adapter: getGPUComputationAdapter(device, 'portable'),
      domains: ['raster-analysis'],
      graphs: [described],
      datasetVersion: dataset.version,
      parameters: {provenance: JSON.stringify(provenance)}
    });

    submitGraph(device, compiled);
    const mosaic = {
      vegetation: await vegetation.read(),
      burnRatio: await burnRatio.read(),
      validity: await validity.read(),
      sourceIndex: await sourceIndex.read()
    };
    const stages = options.readStages
      ? await mapSentinelReadbacks(cohorts, async cohort => ({
          acquisitions: await mapSentinelReadbacks(cohort.slices, async slice => ({
            raw: await mapSentinelReadbacks(slice.raw, async stage => ({
              values: await stage.values.read(),
              validity: await stage.validity.read(),
              complete: (await stage.complete.read())[0]
            })),
            calibrated: await mapSentinelReadbacks(slice.calibrated, async stage => ({
              values: await stage.values.read(),
              validity: await stage.validity.read(),
              clearValidity: await stage.clearValidity.read(),
              invalidCount: (await stage.invalidCount.read())[0]
            })),
            aligned: await mapSentinelReadbacks(slice.aligned, async stage => ({
              values: await stage.values.read(),
              validity: await stage.validity.read(),
              invalidCount: (await stage.invalidCount.read())[0]
            })),
            vegetation: await slice.vegetation.read(),
            vegetationValidity: await slice.vegetationValidity.read(),
            burnRatio: await slice.burnRatio.read(),
            burnRatioValidity: await slice.burnRatioValidity.read()
          })),
          vegetation: await cohort.vegetation.read(),
          burnRatio: await cohort.burnRatio.read(),
          validity: await cohort.validity.read(),
          sliceIndex: await cohort.sliceIndex.read(),
          status: await cohort.status.read()
        }))
      : undefined;
    signal?.throwIfAborted();
    return {record, provenance, stages, mosaic};
  } finally {
    resources.destroy();
  }
}

/** One optional audit read at a time so a rejected read leaves no sibling using the buffers. */
export async function mapSentinelReadbacks<Input, Output>(
  inputs: readonly Input[],
  read: (input: Input) => Promise<Output>
): Promise<Output[]> {
  const outputs: Output[] = [];
  for (const input of inputs) outputs.push(await read(input));
  return outputs;
}

export type SentinelL2AResult = Awaited<ReturnType<typeof runSentinelL2A>>;
