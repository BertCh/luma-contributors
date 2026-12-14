// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateRasterStorageBindings} from './raster-grid/raster-storage-preflight';
import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUCommandGraphNodeProducer as GPUCommandNodeProducer
} from '@luma.gl/graph/api';
import {
  createNativeRasterMosaicSampler,
  createRasterWindowMosaicSampler,
  GPURasterReprojection,
  getGPURasterReprojectionParameterValues,
  GPU_RASTER_REPROJECTION_PARAMETER_LENGTH,
  RASTER_REPROJECTION_METHODS,
  validateReprojectionSourceAxes,
  type GPURasterReprojectionOutput,
  type GPURasterReprojectionProps
} from './gpu-raster-reprojection';
import {GPURaster, type GPURasterBand, type GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  getRasterBandViews,
  getRasterBufferBandNodes,
  getRasterLabelBandNodes,
  validateRasterLabelBand,
  validateRasterOption,
  getRasterReprojectionShader,
  snapshotRasterBand,
  snapshotRasterGrid,
  validateRasterGrid,
  validateRasterTextureBand,
  validateRasterBandBelongsToGraph,
  validateRasterParameters
} from './raster-band-utils';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateFiniteNumber,
  validateMaximumCount,
  validateRequirement,
  validateViewLength,
  getGraphOutputViews as getRasterPreflightOutputViews
} from '../analysis-core/kernels/gpu-contributor-utils';
import {
  validateRasterExpansionViews,
  validateRasterExpansionPorts,
  validateRasterExpansionBand,
  validateRasterExpansionGraph,
  requireRasterLength
} from './raster-expansion-utils';
import {createWGSLKernelNode} from '../analysis-core/kernels/wgsl-kernel-nodes';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../analysis-core/kernels/construction-snapshot';
import type {GPUCandidateStatusPort} from '../analysis-core/contracts/status';
import {getRasterResamplingFilter} from './raster-reprojection/raster-reprojection-filters';
import {
  MAXIMUM_REPROJECTION_WINDOW_DESTINATION_CELL_COUNT,
  READ_REPROJECTION_WINDOW_WGSL,
  REPROJECTION_WINDOW_COMMAND_NODE_ALLOWANCE
} from './raster-reprojection/raster-reprojection-window';

// Published GPURasterNeighborhood and GPURasterTextureToBuffer each emit one conversion pass.
// Keep the allowance explicit and test the actual graph against the construction estimate.
const BAND_CONVERSION_COMMAND_NODE_ALLOWANCE = 1;

function validateReprojectionTileBuffer(
  id: string,
  name: string,
  input: GPURasterBand,
  tileGrid: GPURasterMetadata
): void {
  if (input.storage.kind !== 'buffer') return;
  const cellCount = tileGrid.width * tileGrid.height;
  validateViewLength(id, `${name}.storage.values`, input.storage.values, cellCount);
  if (input.validity) validateViewLength(id, `${name}.validity`, input.validity, cellCount);
  if (input.scale !== undefined) validateFiniteNumber(id, `${name}.scale`, input.scale);
  if (input.offset !== undefined) validateFiniteNumber(id, `${name}.offset`, input.offset);
  if (input.noDataValue !== undefined) {
    if (input.format === 'float32') {
      if (!Number.isNaN(input.noDataValue)) {
        validateFiniteNumber(id, `${name}.noDataValue`, input.noDataValue);
      }
    } else {
      const minimum = input.format === 'sint32' ? -0x80000000 : 0;
      const maximum = input.format === 'sint32' ? 0x7fffffff : 0xffffffff;
      validateCapacity(id, `${name}.noDataValue`, input.noDataValue, minimum, maximum);
    }
  }
}

/** Borrowed tile on the sourceGrid lattice, with half-open bounds relative to its top left. */
export type GPURasterReprojectionSourceTile = {
  /** Includes any caller-supplied halo; storage is packed row-major over these bounds. */
  pixelBounds: readonly [number, number, number, number];
  input: GPURasterBand;
};

export type GPURasterTileReprojectionProps = Omit<
  GPURasterReprojectionProps,
  'input' | 'output'
> & {
  /** Ordered low to high priority. Later tiles overwrite earlier tiles, including nodata. */
  sources: readonly GPURasterReprojectionSourceTile[];
  /** Opt in to selecting a source window each submission. Must be 1 through the number of
   * sourceGrid cells. Sets the scratch capacity and requires output.status.candidateOverflow.
   */
  maximumSourceWindowCellCount?: number;
  output: GPURasterTileReprojectionOutput;
};

/** Caller-owned dense outputs of {@link GPURasterTileReprojection}. */
export type GPURasterTileReprojectionOutput = GPURasterReprojectionOutput & {
  /** Required with maximumSourceWindowCellCount. One uint32 row, set to 1 on capacity loss.
   * On overflow all samples are invalid. An empty source footprint sets candidateOverflow to 0.
   */
  status?: Required<Pick<GPUCandidateStatusPort, 'candidateOverflow'>>;
};

/**
 * Explicit GPU mosaic assembly followed by destination-driven reprojection. Source metadata is
 * one shared CRS, affine lattice and resolution; bounds are integer sourceGrid pixel coordinates.
 * Value and uint32 validity scratch arrays cover a dense window on the sourceGrid lattice.
 * Values are continuous calibrated float32 by default. With output.labels, every source must be
 * identity-calibrated uint32/sint32 matching that output, and method must be nearest; mosaic and
 * sampling preserve native label bits. The existing float32 values output can still round labels.
 * Missing tiles remain invalid. Taps can cross tile seams and halos; propagate requires all
 * nonzero-weight taps, renormalize uses only available valid taps. No edge clamping or implicit
 * tile fetching occurs. Supply the support needed by the filter when subdividing input coverage.
 * Cubic and Lanczos-3 require the magnitude of participating calibrated values to be at most 2^122.
 *
 * Sampling and projection retain GPURasterReprojection's float32 precision/domain contract.
 * By default scratch covers sourceGrid. Set maximumSourceWindowCellCount to derive a clipped
 * source window from all inverse-projected destination sample positions on every submission.
 * The window includes the filter halo. That mode uses up to 24 bytes of destination-sized planes
 * per destination cell (coordinate pair and four bounds candidates), plus reduction partials.
 * Source axes are limited to 2^24 cells in the automatic window route and for cubic or Lanczos-3.
 * The command-node budget is 32,768: 3 fixed nodes plus 2 per source tile, with up to 22 extra
 * nodes reserved for automatic selection. Sequential copies use no per-tile binding array.
 * Reexecuting a compiled graph rereads borrowed input buffers. Destroy after the compiled graph.
 * Source/destination dimensions, affines and CRS JSON values are captured at construction. Caller
 * metadata edits cannot change the validated tile footprint, scratch allocation or sampling grid; use a parameter
 * buffer for supported per-frame affine changes while keeping both shapes fixed.
 * Compile-time: view bindings and shapes, projection, method, noDataPolicy, tile bounds and order,
 * and maximumSourceWindowCellCount. Per-frame: source band contents and parameter view contents.
 */
export class GPURasterTileReprojection implements GPUCommandNodeProducer {
  readonly id: string;
  readonly props: GPURasterTileReprojectionProps;
  readonly estimatedCommandNodeCount: number;
  private readonly sourceTiles: readonly GPURasterReprojectionSourceTile[];
  private readonly constructionProps: GPURasterTileReprojectionProps;
  private reprojection?: GPURasterReprojection;

  constructor(inputProps: GPURasterTileReprojectionProps) {
    const captured = captureConstructionFields(inputProps, [
      'id',
      'sourceGrid',
      'destinationGrid',
      'sources',
      'inverseProjection',
      'method',
      'noDataPolicy',
      'parameters',
      'maximumSourceWindowCellCount',
      'output'
    ]);
    const sourceGrid = snapshotRasterGrid(captured.sourceGrid);
    const destinationGrid = snapshotRasterGrid(captured.destinationGrid);
    // Capture the lattice used by both tile-bound validation and the later mosaic/sampler.
    // In particular, do not leave affine arrays aliased to caller-owned metadata.
    const props = {
      ...captured,
      sourceGrid,
      destinationGrid,
      output: captureConstructionFields(captured.output, ['values', 'validity', 'labels', 'status'])
    };
    this.id = props.id ?? 'raster-tile-reprojection';
    const method = props.method ?? 'bilinear';
    validateRasterOption(this.id, 'method', method, RASTER_REPROJECTION_METHODS);
    validateRasterOption(this.id, 'noDataPolicy', props.noDataPolicy ?? 'propagate', [
      'propagate',
      'renormalize'
    ]);
    getRasterReprojectionShader(
      this.id,
      props.sourceGrid,
      props.destinationGrid,
      props.inverseProjection
    );
    const windowCapacity = props.maximumSourceWindowCellCount;
    const useWindow = windowCapacity !== undefined;
    const status = props.output.status;
    if (status !== undefined) {
      validateRequirement(
        this.id,
        status !== null && typeof status === 'object',
        'output.status must be an object containing candidateOverflow'
      );
      props.output = {
        ...props.output,
        status: captureWritableStatusFields(this.id, status, ['candidateOverflow'])
      };
    }
    validateRequirement(
      this.id,
      useWindow === (status !== undefined),
      'maximumSourceWindowCellCount and output.status.candidateOverflow must be supplied together'
    );
    const candidateOverflow = props.output.status?.candidateOverflow;
    this.estimatedCommandNodeCount =
      2 +
      BAND_CONVERSION_COMMAND_NODE_ALLOWANCE +
      (useWindow ? REPROJECTION_WINDOW_COMMAND_NODE_ALLOWANCE : 0) +
      props.sources.length * (1 + BAND_CONVERSION_COMMAND_NODE_ALLOWANCE);
    validateCommandNodeBudget(
      `${this.id} sources.length=${props.sources.length}`,
      this.estimatedCommandNodeCount
    );
    // Reject by length before reading any tile, then keep the validated routing plan private.
    // Clone metadata and bindings, retaining caller-owned GPU view identities and buffer contents.
    this.sourceTiles = Object.freeze(
      props.sources.map(source => {
        const captured = captureConstructionFields(source, ['pixelBounds', 'input']);
        return Object.freeze({
          pixelBounds: Object.freeze([...captured.pixelBounds]) as typeof source.pixelBounds,
          input: snapshotRasterBand(captured.input)
        });
      })
    );
    this.constructionProps = Object.freeze({
      ...props,
      output: Object.freeze(props.output),
      sources: this.sourceTiles
    });
    for (const [index, source] of this.sourceTiles.entries()) {
      validateRasterExpansionBand(this.id, `sources.${index}.input`, source.input);
    }
    validateRasterExpansionPorts(
      this.id,
      props,
      {
        parameters: ['float32'],
        'output.values': ['float32'],
        'output.validity': ['uint32'],
        'output.labels': ['uint32', 'sint32'],
        'output.status.candidateOverflow': ['uint32']
      },
      useWindow
        ? ['output.labels', 'parameters']
        : ['output.labels', 'parameters', 'output.status.candidateOverflow']
    );
    this.props = {
      ...this.constructionProps,
      output: {...this.constructionProps.output},
      // Public band metadata can be edited without changing the validated private bindings.
      sources: this.sourceTiles.map(source => ({...source, input: {...source.input}}))
    };
    const sourceCount = validateRasterGrid(this.id, props.sourceGrid);
    if (useWindow || getRasterResamplingFilter(method)) {
      validateReprojectionSourceAxes(this.id, props.sourceGrid);
    }
    if (useWindow) {
      validateCapacity(this.id, 'maximumSourceWindowCellCount', windowCapacity, 1, sourceCount);
      validateViewLength(this.id, 'output.status.candidateOverflow', candidateOverflow!, 1);
    }
    getGPURasterReprojectionParameterValues(props);
    if (props.parameters) {
      validateRasterParameters(this.id, props.parameters, GPU_RASTER_REPROJECTION_PARAMETER_LENGTH);
    }
    const denseOutputs = captureConstructionFields(props.output, ['values', 'validity', 'labels']);
    const destinationCount = validateRasterExpansionViews(
      this.id,
      props.destinationGrid,
      [
        ...this.sourceTiles.flatMap(source => getRasterBandViews(source.input)),
        ...(props.parameters ? [props.parameters] : [])
      ],
      [...Object.values(denseOutputs), candidateOverflow]
    );
    if (useWindow) {
      validateMaximumCount(
        this.id,
        'destinationGrid cell count with automatic source window',
        destinationCount,
        MAXIMUM_REPROJECTION_WINDOW_DESTINATION_CELL_COUNT
      );
    }
    for (const [name, view] of Object.entries(denseOutputs))
      requireRasterLength(view, destinationCount, this.id, `output.${name}`);
    if (props.output.labels)
      validateRequirement(
        this.id,
        props.method === 'nearest',
        `method must be nearest for output.labels (got ${props.method})`
      );
    for (const [sourceIndex, source] of this.sourceTiles.entries()) {
      const [left, top, right, bottom] = source.pixelBounds;
      // Tile coordinates must describe a nonempty, contained rectangle on the shared lattice.
      validateRequirement(
        this.id,
        source.pixelBounds.every(Number.isSafeInteger),
        'sources pixelBounds must be safe integers'
      );
      validateRequirement(
        this.id,
        left >= 0 && top >= 0 && right > left && bottom > top,
        'sources pixelBounds must be a nonempty [left, top, right, bottom] rectangle at or after the origin'
      );
      validateRequirement(
        this.id,
        right <= props.sourceGrid.width && bottom <= props.sourceGrid.height,
        'sources pixelBounds must lie inside sourceGrid'
      );
      const tileGrid = {...props.sourceGrid, width: right - left, height: bottom - top};
      const sourceName = `sources.${sourceIndex}.input`;
      validateReprojectionTileBuffer(this.id, sourceName, source.input, tileGrid);
      validateRasterTextureBand(this.id, source.input, tileGrid);
      if (props.output.labels) {
        validateRasterLabelBand(this.id, source.input, tileGrid);
        validateRequirement(
          this.id,
          props.output.labels.format === source.input.format,
          `output.labels.format must match every source input.format (got ${source.input.format})`
        );
      } else if (source.input.storage.kind === 'buffer') {
        // Apply the public raster contract to the actual tile before declaring graph resources.
        new GPURaster({id: `${this.id} ${sourceName}`, metadata: tileGrid, bands: [source.input]});
      }
    }
  }

  destroy(): void {
    this.reprojection?.destroy();
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const storageProps = this.constructionProps;
    const windowCapacity = storageProps.maximumSourceWindowCellCount;
    const destinationCount =
      storageProps.destinationGrid.width * storageProps.destinationGrid.height;
    const storageCellCount =
      windowCapacity ?? storageProps.sourceGrid.width * storageProps.sourceGrid.height;
    const windowScratchByteLengths: Record<string, number> =
      windowCapacity === undefined
        ? {}
        : {
            'window coordinates': destinationCount * 8,
            'window bounds candidates': destinationCount * 4,
            'tile canonical band planes':
              4 *
              Math.max(
                0,
                ...this.sourceTiles.map(
                  ({pixelBounds: [left, top, right, bottom]}) => (right - left) * (bottom - top)
                )
              )
          };
    validateRasterStorageBindings(
      graph,
      this.id,
      [
        ...this.sourceTiles.flatMap(source => getRasterBandViews(source.input)),
        storageProps.parameters,
        ...getRasterPreflightOutputViews(storageProps.output)
      ],
      {
        'mosaic and canonical band planes': storageCellCount * 4,
        ...windowScratchByteLengths,
        'affine parameters': GPU_RASTER_REPROJECTION_PARAMETER_LENGTH * 4,
        'projection parameters': storageProps.inverseProjection
          ? storageProps.inverseProjection.packParameters().byteLength
          : 0
      }
    );

    validateRequirement(
      this.id,
      !this.reprojection,
      'getCommandNodes can run once; construct a new contributor for another graph'
    );
    const props = storageProps;
    const {id} = this;
    // Check every tile before the clear pass or any mosaic allocation mutates the graph.
    for (const source of this.sourceTiles) {
      validateRasterBandBelongsToGraph(id, graph, source.input, []);
    }
    validateRasterExpansionGraph(id, graph, [
      ...this.sourceTiles.flatMap(source => getRasterBandViews(source.input)),
      props.parameters,
      ...getRasterPreflightOutputViews(props.output)
    ]);
    const count = storageCellCount;
    const window =
      windowCapacity === undefined
        ? undefined
        : {
            capacity: windowCapacity,
            bounds: createTransientView(graph, `${id}-window-bounds`, 'uint32', 4),
            coordinates: createTransientView(
              graph,
              `${id}-window-coordinates`,
              'float32',
              2 * destinationCount
            ),
            candidateOverflow: props.output.status!.candidateOverflow
          };
    const format = props.output.labels?.format ?? 'float32';
    const type: 'u32' | 'i32' | 'f32' =
      format === 'uint32' ? 'u32' : format === 'sint32' ? 'i32' : 'f32';
    const values = createTransientView(graph, `${id}-mosaic-values`, format, count);
    const validity = createTransientView(graph, `${id}-mosaic-validity`, 'uint32', count);
    const nodes: GPUCommandNode<Parameters>[] = [
      createWGSLKernelNode(graph, {
        id: `${id}-clear`,
        operation: 'GPURasterTileReprojection',
        invocationCount: count,
        bindings: [
          {name: 'values', view: values, type, access: 'read_write'},
          {name: 'validity', view: validity, type: 'u32', access: 'read_write'}
        ],
        body: 'values[valuesOffset+index]=0;validity[validityOffset+index]=0u;'
      })
    ];
    for (const [sourceIndex, source] of this.sourceTiles.entries()) {
      const [left, top, right, bottom] = source.pixelBounds;
      const width = right - left;
      const height = bottom - top;
      const tileGrid = {...props.sourceGrid, width, height};
      const band = props.output.labels
        ? getRasterLabelBandNodes(graph, `${id}-tile-${sourceIndex}`, source.input, tileGrid)
        : getRasterBufferBandNodes(
            graph,
            `${id}-tile-${sourceIndex}`,
            source.input,
            {
              ...props.sourceGrid,
              width,
              height
            },
            true
          );
      nodes.push(
        ...band.nodes,
        createWGSLKernelNode(graph, {
          id: `${id}-route-${sourceIndex}`,
          operation: 'GPURasterTileReprojection',
          invocationCount: window ? Math.min(window.capacity, width * height) : width * height,
          bindings: [
            {name: 'source', view: band.band.storage.values, type, access: 'read'},
            {name: 'sourceValidity', view: band.band.validity!, type: 'u32', access: 'read'},
            {name: 'values', view: values, type, access: 'read_write'},
            {name: 'validity', view: validity, type: 'u32', access: 'read_write'},
            ...(window
              ? [
                  {
                    name: 'rasterWindow',
                    view: window.bounds,
                    type: 'u32' as const,
                    access: 'read' as const
                  }
                ]
              : [])
          ],
          body: window
            ? /* wgsl */ `${READ_REPROJECTION_WINDOW_WGSL}
let lower = max(vec2u(${left}u, ${top}u), vec2u(windowLeft, windowTop));
let upper = min(vec2u(${right}u, ${bottom}u), vec2u(windowLeft + windowWidth, windowTop + windowHeight));
if (any(lower >= upper)) { return; }
let shape = upper - lower;
if (index >= shape.x * shape.y) { return; }
let cell = lower + vec2u(index % shape.x, index / shape.x);
let sourceIndex = (cell.y - ${top}u) * ${width}u + (cell.x - ${left}u);
let destinationIndex = (cell.y - windowTop) * windowWidth + (cell.x - windowLeft);
values[valuesOffset + destinationIndex] = source[sourceOffset + sourceIndex];
validity[validityOffset + destinationIndex] = sourceValidity[sourceValidityOffset + sourceIndex];`
            : `let destinationIndex=(index/${width}u+${top}u)*${props.sourceGrid.width}u+index%${width}u+${left}u;values[valuesOffset+destinationIndex]=source[sourceOffset+index];validity[validityOffset+destinationIndex]=sourceValidity[sourceValidityOffset+index];`
        })
      );
    }
    const samplerProps: GPURasterReprojectionProps = {
      ...props,
      id: `${id}-sample`,
      input: {
        id: `${id}-mosaic`,
        format,
        storage: {kind: 'buffer', values},
        validity
      } as GPURasterBand
    };
    this.reprojection = window
      ? createRasterWindowMosaicSampler(samplerProps, window)
      : props.output.labels
        ? createNativeRasterMosaicSampler(samplerProps)
        : new GPURasterReprojection(samplerProps);
    const samplerNodes = this.reprojection.getCommandNodes(graph);
    // The automatic sampler emits planning passes followed by its sampling pass. Insert the
    // ordered mosaic writes between them so the clear and all routes precede sampling.
    return window
      ? [...samplerNodes.slice(0, -1), ...nodes, samplerNodes[samplerNodes.length - 1]]
      : [...nodes, ...samplerNodes];
  }
}
