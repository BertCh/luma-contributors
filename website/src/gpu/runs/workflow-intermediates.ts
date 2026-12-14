// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import type {
  CompiledGPUCommandGraph,
  GPUCommandGraph,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {
  GPUComputationRecorder,
  GPUComputationGraph
} from '@luma-contributors/analysis/computation-record';
import {
  buildEmergingCaptureChain,
  createEmergingCaptureObservations,
  EMERGING_CAPTURE_COLUMNS,
  EMERGING_CAPTURE_ID,
  EMERGING_CAPTURE_PALETTE,
  EMERGING_CAPTURE_PARAMETERS,
  EMERGING_CAPTURE_ROWS,
  EMERGING_CAPTURE_STAGES,
  EMERGING_CAPTURE_TEMPLATE
} from './workflow-intermediate-emerging-hot-spots';

/** Version the capture configuration when its inputs, parameters or rendering change. */
export const WORKFLOW_CAPTURE_ID = 'drainage-grand-canyon-v2';
export const WORKFLOW_CAPTURE_COLUMNS = 96;
export const WORKFLOW_CAPTURE_ROWS = 60;
export const WORKFLOW_CAPTURE_PARAMETERS = {
  streamThreshold: 32,
  fillEpsilon: 0.02,
  maximumSteps: 512,
  fillDepressions: true
} as const;
export const WORKFLOW_CAPTURE_TEMPLATES = ['drainage-network', EMERGING_CAPTURE_TEMPLATE] as const;
export type WorkflowCaptureTemplate = (typeof WORKFLOW_CAPTURE_TEMPLATES)[number];

const DRAINAGE_CAPTURE_STAGES = [
  {id: 'accumulation', entryId: 'terrain-flow'},
  {id: 'stream-order', entryId: 'terrain-stream-order'},
  {id: 'catchments', entryId: 'terrain-watersheds'},
  {id: 'downstream-distance', entryId: 'terrain-flow-distance'},
  {id: 'stream-network', entryId: 'terrain-stream-network'},
  {id: 'catchment-summary', entryId: 'group-statistics'}
] as const;

export type WorkflowViewIdentity = {
  resourceId: string;
  format: string;
  length: number;
  byteOffset: number;
  byteStride: number;
  rowByteLength: number;
};
export type WorkflowSnapshot = {
  source: WorkflowViewIdentity;
  snapshot: WorkflowViewIdentity;
  copyNodeId: string;
  /** Exact bytes copied from the chain output, retained for independent verification. */
  bytes: number[];
  sha256: string;
};
export type WorkflowPicture = {
  runId: string;
  graphId: string;
  stageId: string;
  stepIndex: number;
  entryId?: string;
  inputRevision?: string;
  theme: 'dark' | 'light';
  path: string;
  sha256: string;
  /** Ordered snapshot resource identities actually passed to the renderer. */
  sources: WorkflowViewIdentity[];
  sourceHashes: string[];
};
export type WorkflowIntermediateRun = {
  runId: string;
  captureId: string;
  templateId: string;
  submissionCount: number;
  input: {source: string; columns: number; rows: number; cellSize: number; sha256: string};
  /** SHA-256 of the input payload, repeated on stages and pictures for revision-aware consumers. */
  inputRevision?: string;
  parameters: typeof WORKFLOW_CAPTURE_PARAMETERS | typeof EMERGING_CAPTURE_PARAMETERS;
  graph: GPUComputationGraph;
  stages: {
    id: string;
    stepIndex: number;
    entryId?: string;
    graphId?: string;
    inputRevision?: string;
    snapshots: WorkflowSnapshot[];
  }[];
  pictures: WorkflowPicture[];
  status: {stageId: string; name: string; value: number; source: WorkflowViewIdentity}[];
};
export type WorkflowPictureManifest = {
  schemaVersion: number;
  runs: (Pick<WorkflowIntermediateRun, 'runId' | 'templateId' | 'pictures' | 'inputRevision'> & {
    recordPath: string;
    recordSha256: string;
  })[];
};

export function identifyWorkflowView(view: GraphDataView): WorkflowViewIdentity {
  return {
    resourceId: view.buffer.id,
    format: view.format,
    length: view.length,
    byteOffset: view.byteOffset,
    byteStride: view.byteStride,
    rowByteLength: view.rowByteLength
  };
}

/** Build the real recipe once; every stage refers to the recipe's returned views by identity. */
export async function buildWorkflowIntermediateChain(
  graph: GPUCommandGraph<void>,
  elevation: GraphDataView<'float32'>,
  parameters: GraphDataView<'float32'>,
  cellSize: number
) {
  const [{addDrainageNetworkRecipe}, {makeGPURasterMetadata}, {GPUComputationRecorder}] =
    await Promise.all([
      import('@luma-contributors/analysis/gpu-spatial-analysis'),
      import('@luma-contributors/analysis/raster-analysis'),
      import('@luma-contributors/analysis/computation-record')
    ]);
  const recorder = new GPUComputationRecorder();
  recorder.recordKernels(graph);
  const grid = makeGPURasterMetadata({
    width: WORKFLOW_CAPTURE_COLUMNS,
    height: WORKFLOW_CAPTURE_ROWS,
    cellSize,
    origin: [0, WORKFLOW_CAPTURE_ROWS * cellSize]
  });
  const recipe = addDrainageNetworkRecipe(graph, {
    id: WORKFLOW_CAPTURE_ID,
    flow: {
      grid,
      elevation: {id: 'elevation', format: 'float32', storage: {kind: 'buffer', values: elevation}},
      parameters,
      fillDepressions: WORKFLOW_CAPTURE_PARAMETERS.fillDepressions
    },
    maximumSteps: WORKFLOW_CAPTURE_PARAMETERS.maximumSteps
  });
  const outputs = recipe.outputs;
  const stages = [
    {id: 'accumulation', entryId: 'terrain-flow', views: [outputs.accumulation]},
    {id: 'stream-order', entryId: 'terrain-stream-order', views: [outputs.streamOrder]},
    {id: 'catchments', entryId: 'terrain-watersheds', views: [outputs.catchments]},
    {
      id: 'downstream-distance',
      entryId: 'terrain-flow-distance',
      views: [outputs.distance.distance]
    },
    {
      id: 'stream-network',
      entryId: 'terrain-stream-network',
      views: [outputs.network.positions, outputs.network.vertexOffsets, outputs.network.reachCount]
    },
    {
      id: 'catchment-summary',
      entryId: 'group-statistics',
      views: [outputs.summary.meanDownstreamDistance, outputs.summary.count]
    }
  ];
  return {recorder, grid, recipe, stages};
}

/** Selection is scoped to a workflow and its step, never to an operation poster. */
export function findWorkflowStepPictures(
  manifest: WorkflowPictureManifest,
  templateId: string,
  stepIndex: number,
  entryId?: string
): WorkflowPicture[] {
  const run = manifest.runs.find(candidate => candidate.templateId === templateId);
  return (
    run?.pictures.filter(
      picture => picture.stepIndex === stepIndex && picture.entryId === entryId
    ) ?? []
  );
}

/** Storage-only recipe transients are copied as uint32 words, preserving float/vector bits. */
export async function addWorkflowSnapshotCopy(
  graph: GPUCommandGraph<void>,
  source: GraphDataView,
  snapshot: GraphDataView,
  recorder: GPUComputationRecorder
): Promise<string> {
  const [{GPUElementwise}, analysisModule] = await Promise.all([
    import('@luma.gl/graph/gpu-primitives'),
    import('@luma-contributors/analysis/analysis-core')
  ]);
  const analysis: typeof import('@luma-contributors/analysis/analysis-core') = analysisModule;
  const validation = {id: 'workflow-intermediates', contributor: 'workflow-intermediates'};
  analysis.validateSinglePackedView(source, [source.format], validation, 'source');
  analysis.validateSinglePackedView(snapshot, [snapshot.format], validation, 'snapshot');
  analysis.validateRequirement(
    validation.id,
    source.length > 0 && source.rowByteLength % 4 === 0,
    'source must contain at least one row of whole 32-bit words'
  );
  analysis.validateRequirement(
    validation.id,
    snapshot.length === source.length && snapshot.format === source.format,
    'snapshot must match source length and format'
  );
  analysis.validateGraphOutputsDisjointFromInputs(validation.id, {snapshot}, {source});
  const copyNodeId = `${snapshot.buffer.id}-copy`;
  const createWordView = (view: GraphDataView) =>
    graph.createDataView(view.buffer, {
      format: 'uint32',
      length: (view.length * view.rowByteLength) / 4,
      byteOffset: view.byteOffset
    });
  const copy = new GPUElementwise({
    id: copyNodeId,
    operation: 'copy',
    input: createWordView(source),
    output: createWordView(snapshot)
  });
  for (const node of copy.getCommandNodes(graph)) recorder.addNode(graph, node);
  return copyNodeId;
}

async function hashWorkflowBytes(bytes: Uint8Array): Promise<string> {
  const hash = await crypto.subtle.digest('SHA-256', Uint8Array.from(bytes).buffer);
  return Array.from(new Uint8Array(hash), value => value.toString(16).padStart(2, '0')).join('');
}

/** Submit the recipe encoder and release it if recording or finishing fails. */
export function submitWorkflowCapture(
  device: Pick<Device, 'createCommandEncoder' | 'submit'>,
  compiled: Pick<CompiledGPUCommandGraph<void>, 'encode'>
): void {
  const encoder = device.createCommandEncoder({id: 'workflow-intermediate-capture'});
  let commandBuffer: ReturnType<typeof encoder.finish>;
  try {
    compiled.encode(encoder, {parameters: undefined});
    commandBuffer = encoder.finish();
  } catch (error) {
    try {
      encoder.destroy();
    } catch {
      // Keep the recording failure if the encoder also fails to release.
    }
    throw error;
  }
  device.submit(commandBuffer);
}

/** Browser entry point. Both themes replay snapshots from one execution of the selected recipe. */
export async function captureWorkflowIntermediates(
  canvas: HTMLCanvasElement,
  templateId: WorkflowCaptureTemplate = 'drainage-network'
) {
  const {createGpuDevice} = await import('../device');
  const device = await createGpuDevice(canvas);
  if (!device || device.type !== 'webgpu') {
    device?.destroy();
    throw new Error('workflow-intermediates requires a WebGPU device');
  }
  const errors: string[] = [];
  const nativeDevice = (device as unknown as {handle: GPUDevice}).handle;
  const recordError = (event: Event) => {
    errors.push((event as GPUUncapturedErrorEvent).error.message);
  };
  nativeDevice.addEventListener('uncapturederror', recordError);
  try {
    const run = await captureWorkflowIntermediateRun(device, templateId);
    const images: {path: string; dataUrl: string}[] = [];
    for (const stage of run.stages) {
      for (const theme of ['dark', 'light'] as const) {
        const pixels = renderWorkflowStagePixels(stage, theme, run.input.cellSize);
        const pictureCanvas = document.createElement('canvas');
        pictureCanvas.width = pixels.width;
        pictureCanvas.height = pixels.height;
        const context = pictureCanvas.getContext('2d');
        if (!context) throw new Error('workflow-intermediates requires a 2D canvas');
        context.putImageData(new ImageData(pixels.data, pixels.width, pixels.height), 0, 0);
        const dataUrl = pictureCanvas.toDataURL('image/png');
        const bytes = new Uint8Array(await (await fetch(dataUrl)).arrayBuffer());
        const path = `workflow-intermediates/${run.runId}/${stage.id}-${theme}.png`;
        run.pictures.push({
          runId: run.runId,
          graphId: run.graph.id,
          stageId: stage.id,
          stepIndex: stage.stepIndex,
          ...(stage.entryId !== undefined && {entryId: stage.entryId}),
          ...(run.inputRevision && {inputRevision: run.inputRevision}),
          theme,
          path,
          sha256: await hashWorkflowBytes(bytes),
          sources: stage.snapshots.map(snapshot => snapshot.snapshot),
          sourceHashes: stage.snapshots.map(snapshot => snapshot.sha256)
        });
        images.push({path, dataUrl});
      }
    }
    await nativeDevice.queue.onSubmittedWorkDone();
    if (errors.length) throw new Error(`workflow-intermediates GPU errors: ${errors.join('\n')}`);
    return {run, images};
  } finally {
    nativeDevice.removeEventListener('uncapturederror', recordError);
    device.destroy();
  }
}

/**
 * Capture the selected recipe's packed outputs and status from one graph submission.
 * The caller retains the device. Every capture-owned buffer and the compiled graph are released.
 */
export async function captureWorkflowIntermediateRun(
  device: Device,
  templateId: WorkflowCaptureTemplate
): Promise<WorkflowIntermediateRun> {
  if (!WORKFLOW_CAPTURE_TEMPLATES.includes(templateId)) {
    throw new Error(
      `workflow-intermediates templateId must be one of ${WORKFLOW_CAPTURE_TEMPLATES.join(', ')}`
    );
  }
  const [kit, {GPUCommandGraph}, {describeGPUCommandGraph}] = await Promise.all([
    import('../demos/kit'),
    import('@luma.gl/graph/api'),
    import('@luma-contributors/analysis/computation-record')
  ]);
  const resources: Pick<Buffer, 'destroy'>[] = [];
  let compiled: Awaited<ReturnType<GPUCommandGraph['compileAsync']>> | undefined;
  try {
    const emerging = templateId === EMERGING_CAPTURE_TEMPLATE;
    const captureId = emerging ? EMERGING_CAPTURE_ID : WORKFLOW_CAPTURE_ID;
    const graph = new GPUCommandGraph<void>(device, {id: captureId});
    const {chain, input, parameters} = emerging
      ? await prepareEmergingCapture(graph, resources, kit)
      : await prepareDrainageCapture(graph, resources, kit);
    const inputRevision = emerging ? input.sha256 : undefined;
    const stages = [];
    for (const [stepIndex, stage] of chain.stages.entries()) {
      const copies = [];
      for (const [sourceIndex, source] of stage.views.entries()) {
        const snapshotId = `picture-${stage.id}-${sourceIndex}`;
        const byteLength = source.length * source.rowByteLength;
        const buffer = kit.createEmptyStorageBuffer(device, byteLength / 4);
        resources.push(buffer);
        const snapshot = kit.importBufferView(
          graph,
          snapshotId,
          buffer,
          source.format,
          source.length
        );
        const copyNodeId = await addWorkflowSnapshotCopy(graph, source, snapshot, chain.recorder);
        copies.push({source, snapshot, copyNodeId, buffer});
      }
      stages.push({...stage, stepIndex, copies});
    }
    const statusCopies = [];
    for (const stage of chain.recipe.status.stages) {
      for (const [name, source] of Object.entries(stage.status)) {
        if (!source) continue;
        const buffer = kit.createEmptyStorageBuffer(device, 1);
        resources.push(buffer);
        const snapshot = kit.importBufferView(
          graph,
          `status-${stage.stage}-${name}`,
          buffer,
          'uint32',
          1
        );
        await addWorkflowSnapshotCopy(graph, source, snapshot, chain.recorder);
        statusCopies.push({stageId: stage.stage, name, source, buffer});
      }
    }
    compiled = await graph.compileAsync();
    submitWorkflowCapture(device, compiled);
    const graphRecord = describeGPUCommandGraph(compiled, {recorder: chain.recorder}).graph;
    const recordedStages = [];
    for (const stage of stages) {
      const snapshots: WorkflowSnapshot[] = [];
      for (const copy of stage.copies) {
        const bytes = await copy.buffer.readAsync();
        snapshots.push({
          source: identifyWorkflowView(copy.source),
          snapshot: identifyWorkflowView(copy.snapshot),
          copyNodeId: copy.copyNodeId,
          bytes: Array.from(bytes),
          sha256: await hashWorkflowBytes(bytes)
        });
      }
      recordedStages.push({
        id: stage.id,
        ...(stage.entryId !== undefined && {entryId: stage.entryId}),
        stepIndex: stage.stepIndex,
        ...(inputRevision && {graphId: graphRecord.id, inputRevision}),
        snapshots
      });
    }
    const status = [];
    for (const copy of statusCopies) {
      const bytes = await copy.buffer.readAsync();
      const value = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength).getUint32(
        0,
        true
      );
      status.push({
        stageId: copy.stageId,
        name: copy.name,
        value,
        source: identifyWorkflowView(copy.source)
      });
      if (
        (copy.name === 'converged' && value !== 1) ||
        ((copy.name === 'overflow' || copy.name === 'uncertainCount') && value !== 0)
      ) {
        throw new Error(
          `workflow-intermediates ${copy.stageId}.${copy.name} = ${value}; capture requires converged, complete outputs`
        );
      }
    }
    return {
      runId: `${captureId}-${crypto.randomUUID()}`,
      captureId,
      templateId,
      submissionCount: 1,
      input,
      ...(inputRevision && {inputRevision}),
      parameters,
      graph: graphRecord,
      stages: recordedStages,
      status,
      pictures: []
    };
  } finally {
    compiled?.destroy();
    for (const resource of resources) resource.destroy();
  }
}

async function prepareDrainageCapture(
  graph: GPUCommandGraph<void>,
  resources: Pick<Buffer, 'destroy'>[],
  kit: typeof import('../demos/kit')
) {
  const [{sampleElevation}, {getGPUTerrainFlowParameterValues}] = await Promise.all([
    import('../data/elevation'),
    import('@luma-contributors/analysis/gpu-terrain')
  ]);
  const sampled = await sampleElevation(WORKFLOW_CAPTURE_COLUMNS, WORKFLOW_CAPTURE_ROWS);
  const elevationBuffer = kit.createStorageBuffer(graph.device, sampled.elevation);
  resources.push(elevationBuffer);
  const parameterBuffer = kit.createEmptyStorageBuffer(graph.device, 8);
  resources.push(parameterBuffer);
  const elevation = kit.importBufferView(
    graph,
    'elevation',
    elevationBuffer,
    'float32',
    sampled.elevation.length
  );
  const parameters = kit.importBufferView(graph, 'parameters', parameterBuffer, 'float32', 8);
  const chain = await buildWorkflowIntermediateChain(
    graph,
    elevation,
    parameters,
    sampled.cellSize
  );
  parameterBuffer.write(getGPUTerrainFlowParameterValues(WORKFLOW_CAPTURE_PARAMETERS, chain.grid));
  return {
    chain,
    input: {
      source:
        'Grand Canyon elevation fetched live from AWS Terrain Tiles (Mapzen / Tilezen); website/src/gpu/data/terrain-sources.md',
      columns: WORKFLOW_CAPTURE_COLUMNS,
      rows: WORKFLOW_CAPTURE_ROWS,
      cellSize: sampled.cellSize,
      sha256: await hashWorkflowBytes(
        new Uint8Array(
          sampled.elevation.buffer,
          sampled.elevation.byteOffset,
          sampled.elevation.byteLength
        )
      )
    },
    parameters: WORKFLOW_CAPTURE_PARAMETERS
  };
}

async function prepareEmergingCapture(
  graph: GPUCommandGraph<void>,
  resources: Pick<Buffer, 'destroy'>[],
  kit: typeof import('../demos/kit')
) {
  const [{GPUParameterBuffer}, dataframe, {GPU_EMERGING_HOT_SPOTS_PARAMETER_LENGTH}] =
    await Promise.all([
      import('@luma-contributors/analysis/analysis-core'),
      import('@luma-contributors/analysis/dataframe-analysis'),
      import('@luma-contributors/analysis/gpu-spatial-analysis')
    ]);
  const {positions, timestamps} = createEmergingCaptureObservations();
  const palette = Uint32Array.from(EMERGING_CAPTURE_PALETTE, ([red, green, blue]) =>
    dataframe.packGPUColor(red, green, blue)
  );
  const calendar = dataframe.getGPUCalendarBucketsParameterValues(
    EMERGING_CAPTURE_PARAMETERS.utcOffsetMinutes
  );
  const colorParameters = dataframe.getGPUColorScaleParameterValues({
    scale: 'ordinal',
    domainCount: 2,
    paletteCount: palette.length
  });
  const upload = <Format extends 'float32' | 'float32x2' | 'uint32' | 'uint32x2' | 'sint32'>(
    id: string,
    values: Float32Array | Uint32Array | Int32Array,
    format: Format,
    length: number
  ) => {
    const buffer = kit.createStorageBuffer(graph.device, values);
    resources.push(buffer);
    return kit.importBufferView(graph, id, buffer, format, length);
  };
  const parameters = new GPUParameterBuffer(graph.device, {
    id: 'emerging-parameters',
    format: 'float32',
    length: GPU_EMERGING_HOT_SPOTS_PARAMETER_LENGTH
  });
  resources.push(parameters);
  const chain = await buildEmergingCaptureChain(graph, {
    positions: upload('positions', positions, 'float32x2', positions.length / 2),
    timestamps: upload('timestamps', timestamps, 'uint32x2', timestamps.length / 2),
    calendarParameters: upload('calendar-parameters', calendar, 'sint32', calendar.length),
    colorParameters: upload('color-parameters', colorParameters, 'float32', colorParameters.length),
    palette: upload('category-palette', palette, 'uint32', palette.length),
    parameters
  });
  // Fixed layout: packed float32x2 positions followed by their packed Int64 UTC timestamps.
  const inputBytes = new Uint8Array(positions.byteLength + timestamps.byteLength);
  inputBytes.set(new Uint8Array(positions.buffer));
  inputBytes.set(new Uint8Array(timestamps.buffer), positions.byteLength);
  return {
    chain,
    input: {
      source:
        'Synthetic UTC observations, including one out-of-range month and one outside the lattice',
      columns: EMERGING_CAPTURE_COLUMNS,
      rows: EMERGING_CAPTURE_ROWS,
      cellSize: 1,
      sha256: await hashWorkflowBytes(inputBytes)
    },
    parameters: EMERGING_CAPTURE_PARAMETERS
  };
}

export type WorkflowStagePixels = {
  width: number;
  height: number;
  data: Uint8ClampedArray<ArrayBuffer>;
};

/**
 * Deterministic, lossless stage rendering. Both capture and Node replay consume these recorded
 * bytes; no browser fonts, external posters or platform-dependent canvas strokes participate.
 */
export function renderWorkflowStagePixels(
  stage: WorkflowIntermediateRun['stages'][number],
  theme: 'dark' | 'light',
  cellSize: number
): WorkflowStagePixels {
  const width = 640;
  const height = 360;
  const data = new Uint8ClampedArray(width * height * 4);
  const dark = theme === 'dark';
  const background = dark ? [12, 19, 35] : [246, 244, 239];
  const ink = dark ? [113, 216, 255] : [18, 103, 143];
  const low = dark ? [24, 45, 80] : [220, 232, 247];
  const high = dark ? [255, 211, 99] : [20, 81, 123];
  const categories = dark
    ? [
        [113, 216, 255],
        [255, 211, 99],
        [186, 137, 255],
        [105, 219, 151]
      ]
    : [
        [18, 103, 143],
        [163, 99, 0],
        [117, 60, 172],
        [16, 122, 68]
      ];
  const writePixel = (column: number, row: number, color: readonly number[]) => {
    const offset = 4 * (row * width + column);
    data.set([...color, 255], offset);
  };
  for (let row = 0; row < height; row++) {
    for (let column = 0; column < width; column++) writePixel(column, row, background);
  }
  const arrays = stage.snapshots.map(({bytes, snapshot}) => {
    if (bytes.length !== snapshot.length * snapshot.rowByteLength) {
      throw new Error(`${stage.id} snapshot ${snapshot.resourceId} byte length mismatch`);
    }
    const buffer = Uint8Array.from(bytes).buffer;
    return snapshot.format.startsWith('float32')
      ? new Float32Array(buffer)
      : new Uint32Array(buffer);
  });
  const values = arrays[0];
  const left = 20;
  const top = 20;
  const plotWidth = 600;
  const plotHeight = 300;
  if (EMERGING_CAPTURE_STAGES.some(candidate => candidate.id === stage.id)) {
    const sliceCount = EMERGING_CAPTURE_PARAMETERS.slices.count;
    const cellCount = EMERGING_CAPTURE_COLUMNS * EMERGING_CAPTURE_ROWS;
    const calendar = stage.id === 'space-time-calendar';
    const periods = stage.id === 'space-time-period-index';
    const cube = stage.id === 'space-time-cube';
    const packedColors = stage.id === 'emerging-hot-spots-color';
    const plotted = calendar ? arrays[1] : values;
    const columns = calendar || periods ? 12 : cube ? sliceCount : EMERGING_CAPTURE_COLUMNS;
    const rows =
      calendar || periods
        ? Math.ceil((plotted?.length ?? 0) / columns)
        : cube
          ? cellCount
          : EMERGING_CAPTURE_ROWS;
    if (
      !plotted?.length ||
      (calendar && plotted.length !== values.length) ||
      (!(calendar || periods) && plotted.length !== columns * rows)
    ) {
      throw new Error(`${stage.id} invalid word count`);
    }
    const maximum = cube ? Math.max(1, ...plotted) : calendar ? 12 : sliceCount - 1;
    const colors = Array.from(plotted, (value): readonly number[] => {
      if (packedColors) {
        if (value >>> 24 !== 255) throw new Error(`${stage.id} invalid rgba8 color ${value}`);
        return [value & 255, (value >>> 8) & 255, (value >>> 16) & 255];
      }
      if (stage.id === 'emerging-hot-spots') {
        const color = EMERGING_CAPTURE_PALETTE[value];
        if (!color) throw new Error(`${stage.id} invalid category ${value}`);
        return color;
      }
      if (periods && value === 0xfffffffe) return ink;
      const minimum = calendar ? 1 : 0;
      if (!Number.isInteger(value) || value < minimum || value > maximum) {
        throw new Error(`${stage.id} invalid plot value ${value}`);
      }
      const fraction = (value - minimum) / (maximum - minimum);
      return low.map((channel, index) => Math.round(channel + (high[index] - channel) * fraction));
    });
    for (let row = 0; row < plotHeight; row++) {
      for (let column = 0; column < plotWidth; column++) {
        const index =
          Math.floor((row * rows) / plotHeight) * columns +
          Math.floor((column * columns) / plotWidth);
        if (index < colors.length) writePixel(left + column, top + row, colors[index]);
      }
    }
  } else if (stage.id === 'stream-network') {
    const offsets = arrays[1];
    const reachCount = arrays[2][0];
    if (reachCount < 1 || reachCount >= offsets.length) {
      throw new Error(`stream-network invalid reachCount ${reachCount}`);
    }
    const getVertex = (vertex: number) => {
      const coordinateX =
        left + (plotWidth * values[2 * vertex]) / (WORKFLOW_CAPTURE_COLUMNS * cellSize);
      const coordinateY =
        top + plotHeight * (1 - values[2 * vertex + 1] / (WORKFLOW_CAPTURE_ROWS * cellSize));
      if (
        !Number.isFinite(coordinateX) ||
        !Number.isFinite(coordinateY) ||
        coordinateX < left ||
        coordinateX >= left + plotWidth ||
        coordinateY < top ||
        coordinateY >= top + plotHeight
      ) {
        throw new Error(`stream-network invalid vertex ${vertex}`);
      }
      return [Math.round(coordinateX), Math.round(coordinateY)];
    };
    for (let reach = 0; reach < reachCount; reach++) {
      if (offsets[reach] > offsets[reach + 1] || offsets[reach + 1] * 2 > values.length) {
        throw new Error(`stream-network invalid vertex range for reach ${reach}`);
      }
      for (let vertex = offsets[reach] + 1; vertex < offsets[reach + 1]; vertex++) {
        const start = getVertex(vertex - 1);
        const end = getVertex(vertex);
        const steps = Math.max(Math.abs(end[0] - start[0]), Math.abs(end[1] - start[1]), 1);
        for (let step = 0; step <= steps; step++) {
          const column = Math.round(start[0] + ((end[0] - start[0]) * step) / steps);
          const row = Math.round(start[1] + ((end[1] - start[1]) * step) / steps);
          writePixel(column, row, ink);
          writePixel(column, row + 1, ink);
          writePixel(column + 1, row, ink);
        }
      }
    }
  } else if (stage.id === 'catchment-summary') {
    const count = arrays[1][0];
    if (count < 1 || count > values.length)
      throw new Error(`catchment-summary invalid count ${count}`);
    let maximum = 1;
    for (let index = 0; index < count; index++) {
      if (!Number.isFinite(values[index]) || values[index] < 0)
        throw new Error(`catchment-summary invalid mean ${index}`);
      maximum = Math.max(maximum, values[index]);
    }
    for (let row = 0; row < plotHeight; row++) {
      for (let column = 0; column < plotWidth; column++) {
        const index = Math.floor((column * count) / plotWidth);
        if (row >= plotHeight * (1 - values[index] / maximum))
          writePixel(left + column, top + row, ink);
      }
    }
  } else {
    if (!['accumulation', 'stream-order', 'catchments', 'downstream-distance'].includes(stage.id)) {
      throw new Error(`Unknown workflow stage ${stage.id}`);
    }
    if (values.length !== WORKFLOW_CAPTURE_ROWS * WORKFLOW_CAPTURE_COLUMNS)
      throw new Error(`${stage.id} invalid cell count`);
    let maximum = 1;
    for (const value of values) {
      if (!Number.isFinite(value) || value < 0)
        throw new Error(`${stage.id} invalid cell value ${value}`);
      maximum = Math.max(maximum, value);
    }
    for (let row = 0; row < plotHeight; row++) {
      for (let column = 0; column < plotWidth; column++) {
        const index =
          Math.floor((row * WORKFLOW_CAPTURE_ROWS) / plotHeight) * WORKFLOW_CAPTURE_COLUMNS +
          Math.floor((column * WORKFLOW_CAPTURE_COLUMNS) / plotWidth);
        const value = values[index];
        const fraction =
          stage.id === 'accumulation' ? Math.log1p(value) / Math.log1p(maximum) : value / maximum;
        const color =
          stage.id === 'catchments'
            ? categories[value % categories.length]
            : low.map((channel, colorIndex) =>
                Math.round(channel + (high[colorIndex] - channel) * fraction)
              );
        writePixel(left + column, top + row, color);
      }
    }
  }
  let visible = 0;
  for (let offset = 0; offset < data.length; offset += 4) {
    if (
      Math.abs(data[offset] - background[0]) +
        Math.abs(data[offset + 1] - background[1]) +
        Math.abs(data[offset + 2] - background[2]) >
      24
    )
      visible++;
  }
  if (visible < plotWidth * plotHeight * 0.002)
    throw new Error(`${stage.id} blank ${theme} picture`);
  return {width, height, data};
}

/** Decode the published image separately before calling: declarations or image hashes cannot pass this check. */
export function verifyWorkflowStagePixels(
  stage: WorkflowIntermediateRun['stages'][number],
  theme: 'dark' | 'light',
  cellSize: number,
  decoded: {width: number; height: number; data: ArrayLike<number>}
): void {
  const expected = renderWorkflowStagePixels(stage, theme, cellSize);
  if (
    decoded.width !== expected.width ||
    decoded.height !== expected.height ||
    decoded.data.length !== expected.data.length
  ) {
    throw new Error(`${stage.id} ${theme} picture dimensions differ from snapshot replay`);
  }
  for (let offset = 0; offset < expected.data.length; offset++) {
    if (decoded.data[offset] !== expected.data[offset]) {
      const pixel = Math.floor(offset / 4);
      throw new Error(
        `${stage.id} ${theme} picture differs from snapshot replay at ${pixel % expected.width},${Math.floor(pixel / expected.width)} channel ${offset % 4}: expected ${expected.data[offset]}, received ${decoded.data[offset]}`
      );
    }
  }
}

/** Check a complete decoded capture before publishing any of its files. */
export async function verifyWorkflowPublication(
  templateId: WorkflowCaptureTemplate,
  run: WorkflowIntermediateRun,
  images: readonly {
    path: string;
    sha256: string;
    pixels: Parameters<typeof verifyWorkflowStagePixels>[3];
  }[]
): Promise<void> {
  const expectedStages =
    templateId === EMERGING_CAPTURE_TEMPLATE ? EMERGING_CAPTURE_STAGES : DRAINAGE_CAPTURE_STAGES;
  if (
    run.templateId !== templateId ||
    run.submissionCount !== 1 ||
    !/^[a-z0-9-]+$/.test(run.runId) ||
    (templateId === EMERGING_CAPTURE_TEMPLATE && !/^[a-f0-9]{64}$/.test(run.inputRevision ?? ''))
  ) {
    throw new Error(`${templateId} invalid capture identity or submission count`);
  }
  if (
    run.stages.length !== expectedStages.length ||
    expectedStages.some(({id, entryId}, stepIndex) => {
      const stage = run.stages[stepIndex];
      return stage.id !== id || stage.stepIndex !== stepIndex || stage.entryId !== entryId;
    })
  ) {
    const stageNames = expectedStages.map(stage => stage.id).join(', ');
    throw new Error(`${templateId} expected ordered stages: ${stageNames}`);
  }
  const pictureByPath = new Map(run.pictures.map(picture => [picture.path, picture]));
  const imageByPath = new Map(images.map(image => [image.path, image]));
  const expectedPictureCount = 2 * expectedStages.length;
  if (
    images.length !== expectedPictureCount ||
    run.pictures.length !== expectedPictureCount ||
    imageByPath.size !== expectedPictureCount ||
    pictureByPath.size !== expectedPictureCount
  ) {
    throw new Error(`${templateId} requires one dark and one light image per expected stage`);
  }
  for (const stage of run.stages) {
    const snapshotDigests: string[] = [];
    for (const snapshot of stage.snapshots) {
      const label = `${stage.id} snapshot ${snapshot.snapshot.resourceId}`;
      for (const byte of snapshot.bytes) {
        if (!Number.isInteger(byte) || byte < 0 || byte > 255) {
          throw new Error(`${label} contains an invalid byte`);
        }
      }
      const digest = await hashWorkflowBytes(Uint8Array.from(snapshot.bytes));
      if (digest !== snapshot.sha256) throw new Error(`${label} hash mismatch`);
      snapshotDigests.push(digest);
    }
    for (const theme of ['dark', 'light'] as const) {
      const path = `workflow-intermediates/${run.runId}/${stage.id}-${theme}.png`;
      const picture = pictureByPath.get(path);
      const image = imageByPath.get(path);
      if (
        !picture ||
        !image ||
        picture.runId !== run.runId ||
        picture.graphId !== run.graph.id ||
        picture.stageId !== stage.id ||
        picture.stepIndex !== stage.stepIndex ||
        picture.entryId !== stage.entryId ||
        picture.theme !== theme ||
        picture.inputRevision !== run.inputRevision ||
        (run.inputRevision &&
          (stage.inputRevision !== run.inputRevision ||
            stage.graphId !== run.graph.id ||
            run.input.sha256 !== run.inputRevision)) ||
        picture.sources.length !== stage.snapshots.length ||
        picture.sourceHashes.length !== stage.snapshots.length ||
        stage.snapshots.some(({snapshot}, index) => {
          const source = picture.sources[index];
          return (
            source.resourceId !== snapshot.resourceId ||
            source.format !== snapshot.format ||
            source.length !== snapshot.length ||
            source.byteOffset !== snapshot.byteOffset ||
            source.byteStride !== snapshot.byteStride ||
            source.rowByteLength !== snapshot.rowByteLength ||
            picture.sourceHashes[index] !== snapshotDigests[index]
          );
        })
      ) {
        throw new Error(`Invalid picture identity: ${path}`);
      }
      if (picture.sha256 !== image.sha256) throw new Error(`Picture hash mismatch: ${path}`);
      verifyWorkflowStagePixels(stage, theme, run.input.cellSize, image.pixels);
    }
  }
}
