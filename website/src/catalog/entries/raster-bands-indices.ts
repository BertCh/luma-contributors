// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// Catalog group "raster-bands-indices": raster bands, spectral indices, algebra, reclassify, zonal
// statistics, patches, change detection and reprojection.

import type {CatalogEntry, OutputDoc, ParamDoc} from '../schema';

const IMPORT_PATH = '@luma-contributors/analysis/raster-analysis';
const SPATIAL_IMPORT_PATH = '@luma-contributors/analysis/gpu-spatial-analysis';

type ParameterBufferOptions = {
  format: 'float32' | 'uint32';
  /** Expression that creates the packed per-frame values, for example `getXParameterValues({})`. */
  values: string;
};

type ExampleOptions = {
  /** Symbols imported from the raster-analysis entry point. */
  symbols: string[];
  /** Lines between the graph preamble and the contributor. */
  setup?: string[];
  /** Per-frame parameter buffer; adds the buffer, the write and the `parameters` binding. */
  parameters?: ParameterBufferOptions;
  /** Contributor constructor symbol. */
  constructorSymbol: string;
  /** Property lines of the constructor argument. */
  props: string[];
  /** Replaces `graph.add(new X({...}))` for contributors that use `addToGraph`. */
  addToGraph?: boolean;
};

const GRID_LINE = 'const grid = makeGPURasterMetadata({width: 512, height: 512, cellSize: 30});';
const PIXEL_COUNT_LINE = 'const n = grid.width * grid.height;';
const BAND_LINE =
  "const band = (id: string) => makeGPURasterBand(view(id, 'float32', n), grid, {id, validity: view(`${id}-valid`, 'uint32', n)});";

/** Builds the shared graph, compile and encode example around one contributor. */
function makeExample(options: ExampleOptions): string {
  const {parameters} = options;
  const lines = [
    `import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';`,
    ...(parameters
      ? [`import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';`]
      : []),
    `import {${[...options.symbols].sort().join(', ')}} from '${IMPORT_PATH}';`,
    '',
    `const graph = new GPUCommandGraph(device, {id: 'demo'});`,
    `const view = <Format extends 'float32' | 'uint32' | 'float32x2'>(id: string, format: Format, length: number) => createTransientView(graph, id, format, length);`,
    ...(options.setup ?? []),
    ...(parameters
      ? [
          `const values = ${parameters.values};`,
          `const parameters = new GPUParameterBuffer(device, {id: 'p', format: '${parameters.format}', length: values.length});`
        ]
      : [])
  ];
  const props = [
    ...(parameters ? ['parameters: parameters.importToGraph(graph),'] : []),
    ...options.props
  ];
  if (options.addToGraph) {
    lines.push(
      `new ${options.constructorSymbol}({`,
      ...props.map(line => `  ${line}`),
      '}).addToGraph(graph);'
    );
  } else {
    lines.push(
      `graph.add(new ${options.constructorSymbol}({`,
      ...props.map(line => `  ${line}`),
      '}));'
    );
  }
  lines.push('const compiled = await graph.compileAsync();');
  if (parameters) {
    lines.push('parameters.write(values);');
  }
  lines.push('compiled.encode(device.commandEncoder, {parameters: undefined});');
  return lines.join('\n');
}

function makeParam(
  name: string,
  type: string,
  description: string,
  options: {required?: boolean; default?: string} = {}
): ParamDoc {
  return {name, type, description, ...options};
}

function makeOutput(name: string, type: string, description: string): OutputDoc {
  return {name, type, description};
}

const FLOAT = 'GraphDataView<"float32">';
const UINT = 'GraphDataView<"uint32">';

export const entries: CatalogEntry[] = [
  // Grids and bands ---------------------------------------------------------------------------
  {
    id: 'make-raster-grid',
    symbol: 'makeGPURasterMetadata',
    kind: 'function',
    importPath: IMPORT_PATH,
    title: 'Make raster grid',
    summary: 'Describes an axis-aligned raster grid: size, cell size, origin and row direction.',
    explanation:
      'Every raster operation takes its shape from this one `grid` object, so cell size and extent are never typed twice. Use `cellSize` in meters, EPSG:3857 meters or degrees to match your `cellSizeMode`.',
    dataTypes: {input: ['raster'], output: ['raster']},
    useCases: ['transform'],
    domains: ['remote-sensing', 'data-engineering'],
    params: [
      makeParam('width', 'number', 'Grid width in pixels.', {required: true}),
      makeParam('height', 'number', 'Grid height in pixels.', {required: true}),
      makeParam('cellSize', 'number | readonly [number, number]', 'Cell size in world units.', {
        default: '1'
      }),
      makeParam(
        'origin',
        'readonly [number, number]',
        'World [x, y] of the top-left pixel corner.',
        {default: '[0, 0]'}
      ),
      makeParam('rowDirection', '"south" | "north"', 'Direction rows advance in world y.', {
        default: '"south"'
      })
    ],
    outputs: [
      makeOutput(
        'affine',
        '[number, number, number, number, number, number]',
        'Pixel-to-world transform.'
      ),
      makeOutput(
        'GPURasterMetadata',
        'GPURasterMetadata',
        'Width, height, affine and pixel interpretation.'
      )
    ],
    example: [
      `import {makeGPURasterMetadata} from '${IMPORT_PATH}';`,
      '',
      'const grid = makeGPURasterMetadata({',
      '  width: 1024,',
      '  height: 1024,',
      '  cellSize: 30,',
      '  origin: [500000, 4650000]',
      '});',
      '// grid.affine === [30, 0, 500000, 0, -30, 4650000]',
      '// Pass `grid` to any raster operation.'
    ].join('\n'),
    preview: {kind: 'cells', seed: 11, caption: 'A grid is a size plus an affine.'},
    related: ['make-raster-band', 'raster-zonal-statistics', 'raster-reprojection'],
    reference: 'api/gpu-terrain/operators',
    maturity: 'stable'
  },
  {
    id: 'make-raster-band',
    symbol: 'makeGPURasterBand',
    kind: 'function',
    importPath: IMPORT_PATH,
    title: 'Make raster band',
    summary: 'Wraps one value per pixel as a band, with optional validity, nodata and calibration.',
    explanation:
      'Feeds the output of one operation into the next without a hand-written band literal. Calibration (`scale`, `offset`) and raw `noDataValue` travel with the band, so downstream operations read reflectance, not digital numbers.',
    dataTypes: {input: ['raster'], output: ['raster']},
    useCases: ['transform'],
    domains: ['remote-sensing', 'data-engineering'],
    params: [
      makeParam('values', 'GraphDataView<Format>', 'One value per grid pixel.', {required: true}),
      makeParam('grid', 'GPURasterMetadata', 'The grid the band lives on.', {required: true}),
      makeParam(
        'options.validity',
        'GraphDataView<"uint32">',
        'Per-pixel flags; zero rejects a sample.'
      ),
      makeParam('options.noDataValue', 'number', 'Raw nodata value, compared before calibration.'),
      makeParam('options.scale', 'number', 'Calibration multiplier.', {default: '1'}),
      makeParam('options.offset', 'number', 'Calibration offset.', {default: '0'})
    ],
    outputs: [
      makeOutput(
        'band',
        'GPURasterBufferBandWithDatum<Format>',
        'Buffer-backed band with optional vertical datum metadata.'
      )
    ],
    example: [
      `import {makeGPURasterBand, makeGPURasterMetadata} from '${IMPORT_PATH}';`,
      '',
      'const grid = makeGPURasterMetadata({width: 512, height: 512, cellSize: 30});',
      '// `reflectance` and `validity` are graph views with one row per pixel.',
      'const nearInfrared = makeGPURasterBand(reflectance, grid, {',
      `  id: 'nir',`,
      '  validity,',
      '  noDataValue: 0,',
      '  scale: 0.0000275, // Landsat Collection 2 surface reflectance',
      '  offset: -0.2',
      '});'
    ].join('\n'),
    preview: {
      kind: 'pipeline',
      seed: 12,
      caption: 'Values, validity and calibration travel together.'
    },
    related: ['make-raster-grid', 'normalized-difference-water-index', 'enhanced-vegetation-index'],
    reference: 'api/gpu-terrain/operators',
    maturity: 'stable'
  },
  {
    id: 'raster-window-planning',
    symbol: 'planRasterWindows',
    kind: 'function',
    importPath: IMPORT_PATH,
    title: 'Budgeted raster windows',
    summary: 'Plan disjoint raster cores and their input halos within a declared byte budget.',
    explanation:
      'Use the same plan to choose clipped source reads and publish only owned core cells. The host planner charges packed values, validity, scratch and readback across the requested slots. It returns bounds, translated grids and byte counts.',
    interpretation: {
      summary:
        'Use each window’s clipped bounds for the read and its owned core bounds for the output.',
      cautions: [
        {
          text: 'Grid axes, halo radii and the materialized input cell count must fit uint32. The budget and window count must fit JavaScript’s safe-integer range.'
        },
        {text: 'Use a finite, nonsingular affine that yields finite window origins.'},
        {
          text: 'The budget must cover the conservative reservation for at least a one-cell core in every requested slot. Include alignment, transfers and coexisting copies in the declared sizes.'
        },
        {
          text: 'The caller manages source caches, reads, allocations, scheduling and device binding limits.'
        }
      ]
    },
    dataTypes: {input: [], output: []},
    useCases: ['transform'],
    domains: ['remote-sensing', 'data-engineering'],
    params: [
      makeParam('grid', 'GPURasterMetadata', 'Affine grid of one raster level.', {required: true}),
      makeParam(
        'halo',
        'number | readonly [number, number]',
        'Full stencil radius in level pixels.',
        {
          default: '0'
        }
      ),
      makeParam('maximumByteLength', 'number', 'Total budget for shared bytes and all slots.', {
        required: true
      }),
      makeParam('concurrentSlots', 'number', 'Number of slots to reserve simultaneously.', {
        default: '1'
      }),
      makeParam('inputLayout', '"clipped" | "padded"', 'Allocate the clipped input or full halo.', {
        default: '"clipped"'
      }),
      makeParam(
        'input',
        'RasterWindowInputBandLayout',
        'Band byte widths, validity and optional IDs.',
        {required: true}
      ),
      makeParam(
        'scratch',
        'RasterWindowScratchLayout',
        'Fixed and per-cell temporary bytes per slot.'
      ),
      makeParam(
        'readback',
        'RasterWindowBandLayout',
        'Packed core staging layout with its validity.'
      )
    ],
    outputs: [
      makeOutput('grid', 'Readonly<GPURasterMetadata>', 'Snapshot of the level grid.'),
      makeOutput('inputLayout', '"clipped" | "padded"', 'Selected input allocation layout.'),
      makeOutput(
        'concurrentSlots / sharedByteLength',
        'number',
        'Reserved slot count and shared bytes.'
      ),
      makeOutput('coreWidth / coreHeight', 'number', 'Core dimensions before edge clipping.'),
      makeOutput(
        'windowColumns / windowRows / windowCount',
        'number',
        'Shape and size of the window lattice.'
      ),
      makeOutput(
        'reservedSlotByteLengths',
        'RasterWindowByteLengths',
        'Conservative per-slot byte breakdown.'
      ),
      makeOutput(
        'reservedByteLength',
        'number',
        'Combined reservation for all slots and shared bytes.'
      ),
      makeOutput(
        'getWindow',
        '(index: number) => RasterWindow',
        'Core, clipped and padded bounds, offsets, grids and exact declared bytes.'
      )
    ],
    example: [
      `import {makeGPURasterMetadata, planRasterWindows} from '${IMPORT_PATH}';`,
      '',
      'const band = {bandByteWidths: [4], validity: "shared"} as const;',
      'const plan = planRasterWindows({',
      '  grid: makeGPURasterMetadata({width: 7, height: 5}),',
      '  halo: [2, 1],',
      '  maximumByteLength: 1088,',
      '  concurrentSlots: 2,',
      '  input: {...band, bandIds: ["elevation"]},',
      '  output: band,',
      '  scratch: {bytesPerInputCell: 8},',
      '  readback: band',
      '});',
      'const {availablePixelBounds, corePixelBounds} = plan.getWindow(0);',
      '// Read availablePixelBounds and publish only corePixelBounds.'
    ].join('\n'),
    preview: {
      kind: 'cells',
      seed: 13,
      caption: 'Illustrative raster grid for core and halo planning.'
    },
    related: ['make-raster-grid', 'make-raster-band', 'tiled-inference'],
    reference: 'api/gpu-raster/operations',
    maturity: 'experimental'
  },
  {
    id: 'raster-band-calibration',
    symbol: 'GPURasterBandCalibration',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Raster band calibration',
    summary:
      'Converts a native raster band into surface reflectance and validity on its original grid.',
    explanation:
      'Choose raw Sentinel-2 L2A DN, explicit asset scale and offset, or decoded float32 reflectance. Native nodata is checked before calibration, so valid negative and zero reflectance survive. Packed views span one band within uint32 indexing and device limits, and asset arithmetic requires finite float32 intermediates.',
    dataTypes: {input: ['raster'], output: ['raster', 'table']},
    useCases: ['transform'],
    domains: ['remote-sensing', 'data-engineering'],
    params: [
      makeParam('grid', 'GPURasterMetadata', 'Original raster grid with an invertible affine.', {
        required: true
      }),
      makeParam(
        'input',
        'GPURasterBand',
        'Native buffer or sampled texture, with optional mask and nodata.',
        {required: true}
      ),
      makeParam(
        'encoding',
        'GPURasterBandCalibrationEncoding',
        'Raw SAFE DN with baseline, explicit asset coefficients, or decoded float32.',
        {required: true}
      ),
      makeParam(
        'output',
        'GPURasterBandCalibrationOutput',
        'Caller-owned values and flags, with optional invalid count.',
        {required: true}
      )
    ],
    outputs: [
      makeOutput('values', FLOAT, 'Dimensionless reflectance, or quiet NaN where invalid.'),
      makeOutput('validity', UINT, 'One for usable pixels and zero for missing pixels.'),
      makeOutput('status.invalidCount', UINT, 'Optional one-row count of missing pixels.')
    ],
    example: [
      `import {GPURasterBandCalibration, type GPURasterBandCalibrationProps} from '${IMPORT_PATH}';`,
      "import type {GPUCommandGraph} from '@luma.gl/graph/gpu-core';",
      '',
      'declare const graph: GPUCommandGraph;',
      "declare const bands: Pick<GPURasterBandCalibrationProps, 'grid' | 'input' | 'output'>;",
      '',
      'const calibration = new GPURasterBandCalibration({',
      '  ...bands,',
      "  encoding: {kind: 'sentinel-2-l2a-dn', processingBaseline: '04.00'}",
      '});',
      'graph.add(calibration);',
      'const reflectance = calibration.outputBand;'
    ].join('\n'),
    preview: {
      kind: 'raster',
      seed: 92,
      caption: 'Probe reflectance and nodata on a synthetic Sentinel-style band.'
    },
    related: ['make-raster-band', 'normalized-burn-ratio', 'raster-mosaic'],
    reference: 'api/gpu-raster/remote-sensing',
    maturity: 'experimental'
  },

  // Spectral indices --------------------------------------------------------------------------
  {
    id: 'normalized-difference-water-index',
    symbol: 'GPURasterNDWI',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Normalized difference water index',
    summary: 'NDWI water mask from calibrated bands, by McFeeters (green, NIR) or Gao (NIR, SWIR).',
    explanation:
      'Maps open water or canopy moisture. The `method` is required because the two published recipes use different bands.',
    dataTypes: {input: ['raster'], output: ['raster']},
    useCases: ['classify', 'detect-change'],
    domains: ['remote-sensing', 'hydrology'],
    params: [
      makeParam('method', '"gao" | "mcfeeters"', 'Band recipe; required.', {required: true}),
      makeParam('green', 'GPURasterBufferBand', 'Green band, for mcfeeters.'),
      makeParam('nearInfrared', 'GPURasterBufferBand', 'Near-infrared band.', {required: true}),
      makeParam('shortwaveInfrared', 'GPURasterBufferBand', 'SWIR band, for gao.'),
      makeParam('output', 'GraphDataView<"float32">', 'Index per pixel; NaN where invalid.', {
        required: true
      }),
      makeParam('outputValidity', 'GraphDataView<"uint32">', 'Flag per pixel; 1 where valid.', {
        required: true
      }),
      makeParam('width', 'number', 'Raster width in pixels.', {required: true}),
      makeParam('height', 'number', 'Raster height in pixels.', {required: true})
    ],
    outputs: [
      makeOutput(
        'output',
        'GraphDataView<"float32">',
        'Dimensionless ratio, unclamped by default.'
      ),
      makeOutput(
        'outputValidity',
        'GraphDataView<"uint32">',
        '1 where every source band was valid.'
      )
    ],
    example: makeExample({
      symbols: ['GPURasterNDWI', 'makeGPURasterBand', 'makeGPURasterMetadata'],
      setup: [GRID_LINE, PIXEL_COUNT_LINE, BAND_LINE],
      constructorSymbol: 'GPURasterNDWI',
      props: [
        `method: 'mcfeeters',`,
        'width: grid.width,',
        'height: grid.height,',
        `green: band('green'),`,
        `nearInfrared: band('nir'),`,
        `output: view('ndwi', 'float32', n),`,
        `outputValidity: view('ndwi-valid', 'uint32', n)`
      ]
    }),
    preview: {kind: 'raster', seed: 21, caption: 'Water reads high, land low.'},
    related: [
      'normalized-burn-ratio',
      'enhanced-vegetation-index',
      'soil-adjusted-vegetation-index'
    ],
    lensScenario: 'gpu-raster.raster-ndwi',
    reference: 'api/gpu-raster/spectral-indices',
    maturity: 'stable'
  },
  {
    id: 'normalized-burn-ratio',
    symbol: 'GPURasterNBR',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Normalized burn ratio',
    summary: 'NBR = (NIR - SWIR2) / (NIR + SWIR2), the standard burn-severity index.',
    explanation:
      'Best before and after a fire; subtract the two for burn severity. SWIR2 is the band near 2.2 micrometers.',
    dataTypes: {input: ['raster'], output: ['raster']},
    useCases: ['detect-change', 'classify'],
    domains: ['remote-sensing', 'ecology'],
    params: [
      makeParam('nearInfrared', 'GPURasterBufferBand', 'Near-infrared band.', {required: true}),
      makeParam('shortwaveInfrared2', 'GPURasterBufferBand', 'SWIR2 band near 2.2 um.', {
        required: true
      }),
      makeParam('width', 'number', 'Grid width in pixels.', {required: true}),
      makeParam('height', 'number', 'Grid height in pixels.', {required: true}),
      makeParam('output', 'GraphDataView<"float32">', 'Index per pixel; NaN where invalid.', {
        required: true
      }),
      makeParam('outputValidity', 'GraphDataView<"uint32">', 'Flag per pixel; 1 where valid.', {
        required: true
      }),
      makeParam('epsilon', 'number', 'Denominator magnitude must exceed this.', {default: '0'}),
      makeParam('clamp', 'readonly [number, number]', 'Clamp the index to [min, max].')
    ],
    outputs: [
      makeOutput(
        'output',
        'GraphDataView<"float32">',
        'Dimensionless ratio, unclamped by default.'
      ),
      makeOutput(
        'outputValidity',
        'GraphDataView<"uint32">',
        '1 where every source band was valid.'
      )
    ],
    example: makeExample({
      symbols: ['GPURasterNBR', 'makeGPURasterBand', 'makeGPURasterMetadata'],
      setup: [GRID_LINE, PIXEL_COUNT_LINE, BAND_LINE],
      constructorSymbol: 'GPURasterNBR',
      props: [
        'width: grid.width,',
        'height: grid.height,',
        `nearInfrared: band('nir'),`,
        `shortwaveInfrared2: band('swir2'),`,
        `output: view('nbr', 'float32', n),`,
        `outputValidity: view('nbr-valid', 'uint32', n)`
      ]
    }),
    preview: {kind: 'raster', seed: 22, caption: 'Burn scars drop below unburned land.'},
    related: ['normalized-difference-water-index', 'change-detection', 'enhanced-vegetation-index'],
    lensScenario: 'gpu-raster.raster-nbr',
    reference: 'api/gpu-raster/spectral-indices',
    maturity: 'stable'
  },
  {
    id: 'enhanced-vegetation-index',
    symbol: 'GPURasterEVI',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Enhanced vegetation index',
    summary:
      'EVI = 2.5 (NIR - red) / (NIR + 6 red - 7.5 blue + 1), vegetation vigor with less saturation.',
    explanation:
      'Best over dense canopy where NDVI saturates. The blue band corrects for atmosphere; supply calibrated reflectance fractions.',
    dataTypes: {input: ['raster'], output: ['raster']},
    useCases: ['measure', 'detect-change'],
    domains: ['remote-sensing', 'ecology'],
    params: [
      makeParam('nearInfrared', 'GPURasterBufferBand', 'Near-infrared band.', {required: true}),
      makeParam('red', 'GPURasterBufferBand', 'Red band.', {required: true}),
      makeParam('blue', 'GPURasterBufferBand', 'Blue band.', {required: true}),
      makeParam('width', 'number', 'Grid width in pixels.', {required: true}),
      makeParam('height', 'number', 'Grid height in pixels.', {required: true}),
      makeParam('output', 'GraphDataView<"float32">', 'Index per pixel; NaN where invalid.', {
        required: true
      }),
      makeParam('outputValidity', 'GraphDataView<"uint32">', 'Flag per pixel; 1 where valid.', {
        required: true
      }),
      makeParam('epsilon', 'number', 'Denominator magnitude must exceed this.', {default: '0'})
    ],
    outputs: [
      makeOutput('output', 'GraphDataView<"float32">', 'Index per pixel, typically in [-1, 1].'),
      makeOutput(
        'outputValidity',
        'GraphDataView<"uint32">',
        '1 where every source band was valid.'
      )
    ],
    example: makeExample({
      symbols: ['GPURasterEVI', 'makeGPURasterBand', 'makeGPURasterMetadata'],
      setup: [GRID_LINE, PIXEL_COUNT_LINE, BAND_LINE],
      constructorSymbol: 'GPURasterEVI',
      props: [
        'width: grid.width,',
        'height: grid.height,',
        `nearInfrared: band('nir'),`,
        `red: band('red'),`,
        `blue: band('blue'),`,
        `output: view('evi', 'float32', n),`,
        `outputValidity: view('evi-valid', 'uint32', n)`
      ]
    }),
    preview: {kind: 'raster', seed: 23, caption: 'Canopy vigor without saturation.'},
    related: [
      'soil-adjusted-vegetation-index',
      'normalized-difference-water-index',
      'temporal-composite'
    ],
    lensScenario: 'gpu-raster.raster-evi',
    reference: 'api/gpu-raster/spectral-indices',
    maturity: 'stable'
  },
  {
    id: 'soil-adjusted-vegetation-index',
    symbol: 'GPURasterSAVI',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Soil-adjusted vegetation index',
    summary:
      'SAVI = (1 + L)(NIR - red) / (NIR + red + L), vegetation with a soil-brightness correction.',
    explanation:
      'Best over sparse vegetation where bare soil biases NDVI. `soilAdjustment` is L in [0, 1]; zero gives NDVI.',
    dataTypes: {input: ['raster'], output: ['raster']},
    useCases: ['measure'],
    domains: ['remote-sensing', 'ecology'],
    params: [
      makeParam('nearInfrared', 'GPURasterBufferBand', 'Near-infrared band.', {required: true}),
      makeParam('red', 'GPURasterBufferBand', 'Red band.', {required: true}),
      makeParam('soilAdjustment', 'number', 'Soil brightness factor L in [0, 1].', {
        default: '0.5'
      }),
      makeParam('width', 'number', 'Grid width in pixels.', {required: true}),
      makeParam('height', 'number', 'Grid height in pixels.', {required: true}),
      makeParam('output', 'GraphDataView<"float32">', 'Index per pixel; NaN where invalid.', {
        required: true
      }),
      makeParam('outputValidity', 'GraphDataView<"uint32">', 'Flag per pixel; 1 where valid.', {
        required: true
      }),
      makeParam('epsilon', 'number', 'Denominator magnitude must exceed this.', {default: '0'})
    ],
    outputs: [
      makeOutput('output', 'GraphDataView<"float32">', 'Index per pixel.'),
      makeOutput(
        'outputValidity',
        'GraphDataView<"uint32">',
        '1 where every source band was valid.'
      )
    ],
    example: makeExample({
      symbols: ['GPURasterSAVI', 'makeGPURasterBand', 'makeGPURasterMetadata'],
      setup: [GRID_LINE, PIXEL_COUNT_LINE, BAND_LINE],
      constructorSymbol: 'GPURasterSAVI',
      props: [
        'width: grid.width,',
        'height: grid.height,',
        `nearInfrared: band('nir'),`,
        `red: band('red'),`,
        'soilAdjustment: 0.5,',
        `output: view('savi', 'float32', n),`,
        `outputValidity: view('savi-valid', 'uint32', n)`
      ]
    }),
    preview: {kind: 'raster', seed: 24, caption: 'Sparse cover, soil effect removed.'},
    related: [
      'enhanced-vegetation-index',
      'normalized-difference-water-index',
      'spectral-unmixing'
    ],
    lensScenario: 'gpu-raster.raster-savi',
    reference: 'api/gpu-raster/spectral-indices',
    maturity: 'stable'
  },
  {
    id: 'raster-quality-mask',
    symbol: 'GPURasterQualityMask',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Raster quality mask',
    summary: 'Decodes required and rejected QA bits into a raster keep mask and source validity.',
    explanation:
      'Keep present cells with every required bit set and every rejected bit clear. Apply the keep mask to a co-registered spectral band before computing an index. The source validity plane preserves the distinction between missing and rejected cells.',
    interpretation: {
      summary: 'The keep mask can serve as band validity or a row filter on the same grid.',
      cautions: [
        {
          text: 'Supply a native integer QA band with identity calibration and the required and rejected bit masks for your product.'
        },
        {
          text: 'The grid limit is 33,554,432 cells (128 MiB per packed plane). Device binding, alignment, capacity and dispatch limits also apply.'
        },
        {
          text: 'The texture route requires one sampled 2D mip and layer and two graph-owned scratch planes.'
        }
      ]
    },
    dataTypes: {input: ['raster'], output: ['raster', 'table']},
    useCases: ['classify', 'transform'],
    domains: ['remote-sensing'],
    params: [
      makeParam('grid', 'GPURasterMetadata', 'Grid dimensions and affine.', {required: true}),
      makeParam(
        'input',
        'GPURasterBand<"uint32" | "sint32">',
        'Raw integer buffer or texture band with optional validity and nodata.',
        {required: true}
      ),
      makeParam('parameters', UINT, 'Two disjoint uint32 masks for required and rejected bits.', {
        required: true
      }),
      makeParam('output', 'GPURasterQualityMaskOutput', 'Separate caller-owned destinations.', {
        required: true
      })
    ],
    outputs: [
      makeOutput('outputMask', UINT, '1 where the source cell is valid and passes both bit tests.'),
      makeOutput(
        'validity',
        UINT,
        '1 where the source cell is present and its word differs from nodata.'
      ),
      makeOutput('status.invalidInput', UINT, 'Optional one-row flag for overlapping masks.')
    ],
    example: [
      "import type {GPUCommandGraph} from '@luma.gl/graph/gpu-core';",
      "import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';",
      `import {GPURasterQualityMask, getGPURasterQualityMaskParameterValues, type GPURasterQualityMaskProps} from '${IMPORT_PATH}';`,
      '',
      'declare const graph: GPUCommandGraph;',
      "declare const ports: Pick<GPURasterQualityMaskProps, 'grid' | 'input' | 'output'>;",
      'const policy = getGPURasterQualityMaskParameterValues({requiredBits: 1, rejectedBits: 4});',
      "const parameters = new GPUParameterBuffer(graph.device, {id: 'qa-policy', format: 'uint32', length: policy.length});",
      'graph.add(new GPURasterQualityMask({...ports, parameters: parameters.importToGraph(graph)}));',
      'const compiled = await graph.compileAsync();',
      'parameters.write(policy);',
      'compiled.encode(graph.device.commandEncoder, {parameters: undefined});'
    ].join('\n'),
    preview: {
      kind: 'raster',
      caption: 'Change the required and rejected bits in synthetic QA words.'
    },
    related: [
      'normalized-difference-water-index',
      'enhanced-vegetation-index',
      'raster-mask-polygons'
    ],
    reference: 'api/gpu-raster/spectral-indices',
    maturity: 'experimental'
  },

  // Raster algebra ----------------------------------------------------------------------------
  {
    id: 'raster-arithmetic',
    symbol: 'GPURasterArithmetic',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Raster arithmetic',
    summary:
      'Per-cell calculator: add, divide, power, normalized difference and more, with optional clamp.',
    explanation:
      'Best for band math and unit conversion; chain operations for longer formulas. The operation is a per-frame parameter, so changing it never recompiles.',
    dataTypes: {input: ['raster'], output: ['raster']},
    useCases: ['transform', 'measure'],
    domains: ['remote-sensing', 'data-engineering'],
    params: [
      makeParam('a', FLOAT, 'First operand raster.', {required: true}),
      makeParam('b', FLOAT, 'Second operand; omit for unary operations or a constant.'),
      makeParam('cellCount', 'number', 'Cells per raster.', {required: true}),
      makeParam('noDataValue', 'number', 'Input value treated as nodata.'),
      makeParam('parameters', FLOAT, 'Packed operation, scales, offsets, clamp.', {required: true}),
      makeParam('output', 'GPURasterArithmeticOutput', 'Result raster.', {required: true})
    ],
    outputs: [makeOutput('values', FLOAT, 'Result per cell; NaN for nodata or domain errors.')],
    example: makeExample({
      symbols: ['getGPURasterArithmeticParameterValues', 'GPURasterArithmetic'],
      parameters: {
        format: 'float32',
        values: `getGPURasterArithmeticParameterValues({operation: 'normalizedDifference'})`
      },
      setup: ['const cellCount = 512 * 512;'],
      constructorSymbol: 'GPURasterArithmetic',
      props: [
        'cellCount,',
        `a: view('nir', 'float32', cellCount),`,
        `b: view('red', 'float32', cellCount),`,
        `output: {values: view('ndvi', 'float32', cellCount)}`
      ]
    }),
    preview: {kind: 'raster', seed: 31, caption: 'Two bands in, one derived band out.'},
    related: ['raster-conditional', 'cell-statistics', 'raster-reclassify'],
    lensScenario: 'gpu-raster.raster-arithmetic',
    reference: 'api/gpu-raster/operations-analysis',
    maturity: 'stable'
  },
  {
    id: 'cell-statistics',
    symbol: 'GPURasterCellStatistics',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Cell statistics',
    summary:
      'Per-cell minimum, maximum, range, sum, mean, standard deviation or majority across a raster stack.',
    explanation:
      'Collapses layers (dates, scenarios, ensemble members) into one raster. Request only the outputs you need.',
    dataTypes: {input: ['raster', 'time-series'], output: ['raster']},
    useCases: ['summarize'],
    domains: ['remote-sensing', 'spatial-statistics'],
    params: [
      makeParam('stack', FLOAT, 'Layers stacked layer-major, cellCount values each.', {
        required: true
      }),
      makeParam('layerCount', 'number', 'Number of layers.', {required: true}),
      makeParam('cellCount', 'number', 'Cells per layer.', {required: true}),
      makeParam('noDataValue', 'number', 'Input value treated as nodata.'),
      makeParam('parameters', FLOAT, 'Packed nodata policy and minimum valid count.', {
        required: true
      }),
      makeParam('output', 'GPURasterCellStatisticsOutput', 'Requested statistic rasters.', {
        required: true
      })
    ],
    outputs: [
      makeOutput('minimum', FLOAT, 'Per-cell minimum across layers.'),
      makeOutput('maximum', FLOAT, 'Per-cell maximum across layers.'),
      makeOutput('range', FLOAT, 'Per-cell maximum minus minimum.'),
      makeOutput(
        'sum / mean / standardDeviation',
        FLOAT,
        'Per-cell moments across layers (optional).'
      ),
      makeOutput('majority', FLOAT, 'Most frequent value across layers (optional).'),
      makeOutput('validCount', UINT, 'Accepted layers per cell.')
    ],
    example: makeExample({
      symbols: ['getGPURasterCellStatisticsParameterValues', 'GPURasterCellStatistics'],
      parameters: {
        format: 'float32',
        values: `getGPURasterCellStatisticsParameterValues({noDataPolicy: 'ignore'})`
      },
      setup: ['const cellCount = 512 * 512;', 'const layerCount = 12;'],
      constructorSymbol: 'GPURasterCellStatistics',
      props: [
        'cellCount,',
        'layerCount,',
        `stack: view('monthly', 'float32', cellCount * layerCount),`,
        `output: {`,
        `  mean: view('mean', 'float32', cellCount),`,
        `  standardDeviation: view('sd', 'float32', cellCount)`,
        '}'
      ]
    }),
    preview: {kind: 'raster', seed: 32, caption: 'Twelve layers collapse to one mean.'},
    related: ['raster-arithmetic', 'weighted-overlay', 'temporal-composite'],
    lensScenario: 'gpu-raster.raster-cell-statistics',
    reference: 'api/gpu-raster/operations-analysis',
    maturity: 'stable'
  },
  {
    id: 'raster-block-codec',
    symbol: 'GPURasterBlockCodec',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Raster block compression',
    summary:
      'Compresses a float32 raster band into 4 × 4 blocks and decodes it onto the original grid.',
    explanation:
      'Store one band in a compact GPU buffer for random access or full decoding. The encoder reports a maximum error for each block and preserves NoData.',
    dataTypes: {input: ['raster'], output: ['raster', 'table']},
    useCases: ['transform'],
    domains: ['data-engineering', 'remote-sensing'],
    params: [
      makeParam('mode', '"encode" | "decode"', 'Selects the input and output ports.', {
        required: true
      }),
      makeParam('grid', 'GPURasterBlockCodecGrid', 'Original width and height in both modes.', {
        required: true
      }),
      makeParam(
        'band',
        'GPURasterBand<"float32">',
        'Encode requires an identity-calibrated buffer band.'
      ),
      makeParam(
        'parameters',
        UINT,
        'One packed uint32 sentinel word, required for a finite encode noDataValue.'
      ),
      makeParam('compressed', UINT, 'Decode reads the words written by encode.'),
      makeParam(
        'output',
        'GPURasterBlockCodecOutput',
        'Caller-owned destinations for the selected mode.',
        {
          required: true
        }
      )
    ],
    outputs: [
      makeOutput('compressed', UINT, 'Encode writes four words per 4 × 4 block.'),
      makeOutput('maximumError', FLOAT, 'Encode writes a conservative absolute error per block.'),
      makeOutput(
        'status',
        'GPUApproximationStatusPort',
        'Encode optionally sets approximation to one.'
      ),
      makeOutput('values', FLOAT, 'Decode writes one sample per cell. NoData is NaN.'),
      makeOutput('validity', UINT, 'Decode writes zero for NoData and one otherwise.')
    ],
    example: `import {createTransientView} from '@luma.gl/graph/gpu-core';
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {GPURasterBlockCodec, getGPURasterBlockCodecLayout, getGPURasterBlockCodecParameterValues} from '${IMPORT_PATH}';

// Start with a command graph and an imported, identity-calibrated band.
const {cellCount, blockCount, compressedWordCount} = getGPURasterBlockCodecLayout(grid);
const compressed = createTransientView(graph, 'blocks', 'uint32', compressedWordCount);
const maximumError = createTransientView(graph, 'error', 'float32', blockCount);
const values = createTransientView(graph, 'decoded', 'float32', cellCount);
const validity = createTransientView(graph, 'decoded-validity', 'uint32', cellCount);
const packed = getGPURasterBlockCodecParameterValues({noDataValue: band.noDataValue});
const controls = new GPUParameterBuffer(device, {
  id: 'block-codec-sentinel', format: 'uint32', length: packed.length, values: packed
});
graph.add(new GPURasterBlockCodec({
  mode: 'encode', grid, band, parameters: controls.importToGraph(graph),
  output: {compressed, maximumError}
}));
graph.add(new GPURasterBlockCodec({
  mode: 'decode', grid, compressed, output: {values, validity}
}));
const compiled = await graph.compileAsync();
compiled.encode(device.commandEncoder, {parameters: undefined});
device.submit();`,
    preview: {kind: 'raster', caption: 'Swipe from the input band to the decoded 4 × 4 blocks.'},
    related: ['representation-error', 'fill-nodata'],
    reference: 'api/gpu-raster/operations',
    maturity: 'experimental'
  },
  {
    id: 'raster-block-compressed-statistics',
    symbol: 'GPURasterBlockCompressedStatistics',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Raster block compressed statistics',
    summary:
      'Summarizes zones or focal windows and samples points directly from compressed rasters.',
    explanation:
      'Reuse the words and error bounds from a raster block encode. Each result includes validity and a compression error bound. The preview shows focal means on synthetic data.',
    interpretation: {
      summary: 'Read a summary per zone or cell, or a bilinear value per query position.',
      cautions: [
        {
          text: 'Bounds assume the same footprints, weights and validity. Float32 and affine rounding add error.'
        },
        {
          text: 'Focal radius is at most 8 cells. Bilinear inverse-affine intermediates must fit within 2^127 over the footprint.'
        }
      ]
    },
    dataTypes: {input: ['raster', 'table', 'points'], output: ['raster', 'table']},
    useCases: ['summarize', 'measure'],
    domains: ['data-engineering', 'remote-sensing'],
    params: [
      makeParam('mode', '"zonal" | "focal" | "bilinear"', 'Selects the footprint and outputs.', {
        required: true
      }),
      makeParam(
        'grid',
        'GPURasterMetadata',
        'Original raster size, affine and pixel interpretation.',
        {
          required: true
        }
      ),
      makeParam('compressed', UINT, 'Packed block words from the codec encode.', {required: true}),
      makeParam('maximumError', FLOAT, 'Per-block bounds from the same encode.', {required: true}),
      makeParam('zoneOffsets', UINT, 'Zonal CSR offsets, one per zone plus a final boundary.'),
      makeParam('cellIndices', UINT, 'Zonal CSR memberships as row-major raster cell indices.'),
      makeParam('radius', 'number', 'Focal square radius from 0 to 8 cells.'),
      makeParam('positions', 'GraphDataView<"float32x2">', 'Bilinear planar query positions.')
    ],
    outputs: [
      makeOutput('minimum', FLOAT, 'Minimum decoded value in each zone or window.'),
      makeOutput('maximum', FLOAT, 'Maximum decoded value in each zone or window.'),
      makeOutput('mean', FLOAT, 'Arithmetic mean in each zone or window.'),
      makeOutput('validCount', UINT, 'Number of valid cells counted in each zone or window.'),
      makeOutput('values', FLOAT, 'One bilinear sample per position.'),
      makeOutput('maximumError', FLOAT, 'Largest codec error bound among contributing cells.'),
      makeOutput('validity', UINT, 'One for a defined result and zero otherwise.'),
      makeOutput('status', 'GPUApproximationStatusPort', 'Optional one-word approximation flag.')
    ],
    example: `import {createTransientView} from '@luma.gl/graph/gpu-core';
import {GPURasterBlockCompressedStatistics} from '${IMPORT_PATH}';

// Use the grid, compressed words and maximumError from GPURasterBlockCodec.
const cellCount = grid.width * grid.height;
const float = (id: string) => createTransientView(graph, id, 'float32', cellCount);
const word = (id: string) => createTransientView(graph, id, 'uint32', cellCount);
graph.add(new GPURasterBlockCompressedStatistics({
  mode: 'focal', grid, compressed, maximumError, radius: 3,
  output: {
    minimum: float('minimum'), maximum: float('maximum'), mean: float('mean'),
    validCount: word('valid-count'), validity: word('validity'), maximumError: float('result-error')
  }
}));`,
    preview: {kind: 'raster', caption: 'Move the window to inspect a focal mean and codec bound.'},
    related: ['raster-block-codec', 'raster-zonal-statistics', 'raster-sampling'],
    reference: 'api/gpu-raster/operations-analysis',
    maturity: 'experimental'
  },
  {
    id: 'raster-wavelet-transform',
    symbol: 'GPURasterWaveletTransform',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Raster wavelet transform',
    summary: 'Splits an integer raster into CDF 5/3 subbands and reconstructs a chosen resolution.',
    explanation:
      'Inspect a raster at several resolutions using its approximation and detail bands. The full-resolution inverse recovers the original samples when lifting fits signed 32-bit storage. Supply a dense, uncalibrated band without a validity mask or NoData sentinel.',
    dataTypes: {input: ['raster'], output: ['raster', 'table']},
    useCases: ['transform'],
    domains: ['data-engineering', 'remote-sensing'],
    params: [
      makeParam('grid', 'GPURasterMetadata', 'Original full-resolution grid in both directions.', {
        required: true
      }),
      makeParam('input', 'GPURasterBufferBand<"sint32">', 'Dense input samples or full atlas.', {
        required: true
      }),
      makeParam('direction', '"forward" | "inverse"', 'Selects decomposition or reconstruction.', {
        required: true
      }),
      makeParam('levelCount', 'number', 'Number of decomposition levels in the atlas.', {
        required: true
      }),
      makeParam('reconstructionLevel', 'number', 'Inverse level from zero through levelCount.', {
        default: '0'
      }),
      makeParam(
        'inputStatus',
        'GPURasterWaveletTransformOutput["status"]',
        'Optional completeness and overflow from the input producer.'
      ),
      makeParam('output', 'GPURasterWaveletTransformOutput', 'Caller-owned values and status.', {
        required: true
      })
    ],
    outputs: [
      makeOutput('values', 'GraphDataView<"sint32">', 'Full atlas or dense reconstructed samples.'),
      makeOutput(
        'status',
        '{complete: GPUStatusScalar; overflow: GPUStatusScalar}',
        'One-word completeness and overflow flags.'
      )
    ],
    example: [
      `import {GPURasterWaveletTransform, getGPURasterWaveletLayout, makeGPURasterBand} from '${IMPORT_PATH}';`,
      "import {createTransientView} from '@luma.gl/graph/gpu-core';",
      '',
      '// Start with graph, the original grid and an imported dense sint32 input band.',
      'const levelCount = 3;',
      'const {length, levels} = getGPURasterWaveletLayout(grid, levelCount);',
      'const allocate = (id: string, length: number) => ({',
      "  values: createTransientView(graph, id, 'sint32', length),",
      '  status: {',
      "    complete: createTransientView(graph, `${id}-complete`, 'uint32', 1),",
      "    overflow: createTransientView(graph, `${id}-overflow`, 'uint32', 1)",
      '  }',
      '});',
      "const atlas = allocate('atlas', length);",
      'graph.add(new GPURasterWaveletTransform({',
      "  id: 'decompose', direction: 'forward', grid, input, levelCount, output: atlas",
      '}));',
      'const reconstructionLevel = 1;',
      'const {width, height} = levels[reconstructionLevel];',
      "const output = allocate('reconstruction', width * height);",
      'graph.add(new GPURasterWaveletTransform({',
      "  id: 'reconstruct', direction: 'inverse', grid, levelCount, reconstructionLevel,",
      '  input: makeGPURasterBand(atlas.values, grid), inputStatus: atlas.status, output',
      '}));'
    ].join('\n'),
    preview: {
      kind: 'raster',
      caption: 'Swipe between the coefficient atlas and the reconstructed synthetic raster.'
    },
    related: ['raster-block-codec', 'extrema-pyramid'],
    reference: 'api/gpu-raster/operations-analysis',
    maturity: 'experimental'
  },
  {
    id: 'raster-temporal-wavelet-transform',
    symbol: 'GPURasterTemporalWaveletTransform',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Temporal raster wavelet transform',
    summary: 'Separates a raster sequence into integer CDF 5/3 approximation and detail frames.',
    explanation:
      'Supply dense, equally spaced sint32 frames on one grid after handling calibration and missing data. One temporal level uses symmetric endpoints and packs approximation before detail, with at most 4,294,967,295 words in the stack and each aligned value binding, subject to GPU storage and dispatch limits. The inverse restores frame order exactly when lifting fits signed 32-bit storage and any supplied status certifies completeness.',
    dataTypes: {
      input: ['raster', 'terrain', 'time-series'],
      output: ['raster', 'terrain', 'time-series', 'table']
    },
    useCases: ['transform'],
    domains: ['data-engineering', 'remote-sensing'],
    params: [
      makeParam('id', 'string', 'Graph node and transient ID prefix.', {
        default: 'raster-temporal-wavelet-transform'
      }),
      makeParam('grid', 'GPURasterMetadata', 'Common grid with a finite, invertible affine.', {
        required: true
      }),
      makeParam('frameCount', 'number', 'Positive frame count. Use the same count for inverse.', {
        required: true
      }),
      makeParam('direction', '"forward" | "inverse"', 'Selects decomposition or reconstruction.', {
        required: true
      }),
      makeParam('input', 'GraphDataView<"sint32">', 'Packed frame-major samples or coefficients.', {
        required: true
      }),
      makeParam(
        'inputStatus',
        'GPURasterTemporalWaveletTransformOutput["status"]',
        'Optional upstream completeness and overflow from the forward transform.'
      ),
      makeParam(
        'output',
        'GPURasterTemporalWaveletTransformOutput',
        'Caller-owned values and status.',
        {
          required: true
        }
      )
    ],
    outputs: [
      makeOutput(
        'values',
        'GraphDataView<"sint32">',
        'Full coefficient stack or reconstructed frames.'
      ),
      makeOutput(
        'status',
        '{complete: GPUStatusScalar; overflow: GPUStatusScalar}',
        'One-word completeness and overflow flags.'
      )
    ],
    example: [
      `import {GPURasterTemporalWaveletTransform} from '${IMPORT_PATH}';`,
      "import {createTransientView} from '@luma.gl/graph/gpu-core';",
      '',
      '// Start with graph, a common grid, frameCount and the imported packed sint32 input.',
      'const length = frameCount * grid.width * grid.height;',
      'const allocate = (id: string) => ({',
      "  values: createTransientView(graph, id, 'sint32', length),",
      '  status: {',
      "    complete: createTransientView(graph, `${id}-complete`, 'uint32', 1),",
      "    overflow: createTransientView(graph, `${id}-overflow`, 'uint32', 1)",
      '  }',
      '});',
      "const coefficients = allocate('coefficients');",
      'graph.add(new GPURasterTemporalWaveletTransform({',
      "  id: 'decompose-time', direction: 'forward', grid, frameCount, input, output: coefficients",
      '}));',
      "const output = allocate('reconstruction');",
      'graph.add(new GPURasterTemporalWaveletTransform({',
      "  id: 'reconstruct-time', direction: 'inverse', grid, frameCount, output,",
      '  input: coefficients.values, inputStatus: coefficients.status',
      '}));'
    ].join('\n'),
    preview: {
      kind: 'raster',
      caption: 'Probe the approximation, detail or reconstructed frames of a synthetic sequence.'
    },
    related: ['raster-wavelet-transform'],
    reference: 'api/gpu-raster/operations-analysis',
    maturity: 'experimental'
  },
  {
    id: 'analysis-aware-codec',
    symbol: 'GPUAnalysisAwareCodecSelection',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Analysis-aware raster compression',
    summary: 'Chooses the smallest raster codec payload within a downstream task error tolerance.',
    explanation:
      'Compare BC4-style blocks, caller-decoded candidates or a raw fallback on one raster. A caller adapter supplies up to 8,388,608 fixed, identically ordered statistic or class rows for each of up to 16 candidates. Results apply to the supplied raster and task.',
    dataTypes: {input: ['raster', 'terrain'], output: ['table']},
    useCases: ['transform', 'measure'],
    domains: ['data-engineering', 'remote-sensing'],
    params: [
      makeParam('grid', 'GPURasterMetadata', 'Shared source grid with an invertible affine.', {
        required: true
      }),
      makeParam(
        'band',
        'GPURasterBufferBand<"float32">',
        'Identity-calibrated packed band, one row per cell up to 8,388,608 cells.',
        {required: true}
      ),
      makeParam(
        'task',
        'GPUAnalysisAwareCodecTask',
        'GPU adapter with fixed result row identity.',
        {
          required: true
        }
      ),
      makeParam(
        'candidates',
        'readonly GPUAnalysisAwareCodecCandidate[]',
        'Ordered list of 1 to 16 codec candidates.',
        {required: true}
      ),
      makeParam('parameters', FLOAT, 'One packed float32 tolerance for downstream error.', {
        required: true
      }),
      makeParam(
        'output',
        'GPUAnalysisAwareCodecSelectionOutput',
        'Caller-owned report table, selected index and status.',
        {required: true}
      )
    ],
    outputs: [
      makeOutput(
        'table',
        'GPUAnalysisAwareCodecSelectionOutput["table"]',
        'Payload bytes, task error, compared rows, validity and verdict per candidate.'
      ),
      makeOutput('selectedCandidateIndex', UINT, 'Index of the winner or 0xffffffff.'),
      makeOutput(
        'status',
        'GPUAnalysisAwareCodecSelectionOutput["status"]',
        'Completeness, selection validity and lossy selection flag.'
      )
    ],
    example: `import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {getGPUAnalysisAwareCodecParameterValues, GPUAnalysisAwareCodecSelection} from '${IMPORT_PATH}';

// Start with a command graph, an imported band, a classification task and output views.
const settings = getGPUAnalysisAwareCodecParameterValues({tolerance: 0.02});
const controls = new GPUParameterBuffer(device, {
  id: 'codec-tolerance', format: 'float32', length: settings.length, values: settings
});
graph.add(new GPUAnalysisAwareCodecSelection({
  grid, band, task, candidates: [{kind: 'bc4'}, {kind: 'uncompressed'}],
  parameters: controls.importToGraph(graph), output
}));`,
    preview: {
      kind: 'histogram',
      caption: 'The smallest payload within the class disagreement tolerance wins.'
    },
    related: ['raster-block-codec', 'representation-error'],
    reference: 'api/gpu-raster/operations',
    maturity: 'experimental'
  },
  {
    id: 'raster-neural-field',
    symbol: 'GPURasterNeuralField',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Raster neural field',
    summary: 'Fits a small coordinate network to raster bands and reconstructs them on a new grid.',
    explanation:
      'Use Fourier features or SIREN to represent a planar raster with a compact model. The preview fits synthetic samples from illustrative weights. Supply fitted weights to reconstruct a real raster.',
    dataTypes: {input: ['raster'], output: ['raster', 'table']},
    useCases: ['model', 'transform'],
    domains: ['data-engineering', 'remote-sensing'],
    params: [
      makeParam('mode', '"fit" | "decode"', 'Selects training or reconstruction.', {
        required: true
      }),
      makeParam('model', 'GPURasterNeuralFieldModel', 'Band count, hidden widths and encoding.', {
        required: true
      }),
      makeParam('grid', 'GPURasterMetadata', 'Training or destination grid.', {required: true}),
      makeParam('gridParameters', FLOAT, 'Six floats mapping cells into the training frame.', {
        required: true
      }),
      makeParam(
        'bands',
        'readonly GPURasterBufferBand<"float32">[]',
        'Fit uses jointly valid samples.'
      ),
      makeParam('batchSize', 'number', 'Fit uses 1 to 4,096 rows per batch.'),
      makeParam('maximumIterations', 'number', 'Fit allows 1 to 512 Adam updates.'),
      makeParam('weights', FLOAT, 'Decode reads the fitted weights and biases.')
    ],
    moreRequired: ['denseControls'],
    outputs: [
      makeOutput('weights', FLOAT, 'Fit writes packed weights and biases.'),
      makeOutput('lossHistory', FLOAT, 'Fit writes one MSE per evaluated iterate.'),
      makeOutput('values', FLOAT, 'Decode writes bands interleaved within each cell.'),
      makeOutput(
        'status',
        'GPURasterNeuralFieldOutput["status"]',
        'Completeness, approximation and fit diagnostics.'
      )
    ],
    example: `import {createTransientView} from '@luma.gl/graph/gpu-core';
import {GPURasterNeuralField, getGPURasterNeuralFieldLayout} from '${IMPORT_PATH}';

// Import source bands and packed model, grid and fit parameters into the graph first.
const model = {bandCount: 1, hiddenWidths: [], encoding: {kind: 'fourier', frequencyCount: 12}} as const;
const {parameterCount} = getGPURasterNeuralFieldLayout(model);
const float = (id: string, length: number) => createTransientView(graph, id, 'float32', length);
const word = (id: string) => createTransientView(graph, id, 'uint32', 1);
const weights = float('fitted-weights', parameterCount);
const fitComplete = word('fit-complete');
graph.add(new GPURasterNeuralField({
  id: 'fit', mode: 'fit', grid, gridParameters, model, denseControls, frequencies,
  bands, initialWeights, adamParameters, minibatchParameters, batchSize: 64, maximumIterations: 48,
  output: {weights, lossHistory: float('loss', 49), status: {
    complete: fitComplete, approximation: word('fit-approximation'), converged: word('converged'),
    iterationCount: word('iterations'), iterationLimitReached: word('limit'), invalidCount: word('invalid')
  }}
}));
graph.add(new GPURasterNeuralField({
  id: 'decode', mode: 'decode', grid: destination, gridParameters: destinationParameters,
  model, denseControls, frequencies, weights, fitComplete,
  output: {values: float('predictions', destination.width * destination.height),
    status: {complete: word('decode-complete'), approximation: word('decode-approximation')}}
}));`,
    preview: {kind: 'raster', caption: 'Swipe between training samples and the fitted field.'},
    related: ['raster-block-codec', 'representation-error'],
    reference: 'api/gpu-raster/neural-field',
    maturity: 'experimental'
  },
  {
    id: 'raster-neural-tile-codec',
    symbol: 'GPURasterNeuralTileCodec',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Raster neural tile codec',
    summary: 'Compresses a raster band with int8 tile models and measures reconstruction error.',
    explanation:
      'Fit small coordinate networks to overlapping tiles, then decode on the source footprint at a chosen resolution. Compare the packed byte ratio with measured source-grid error. Temporal decoding blends two reconstructions at a time between the two slices.',
    dataTypes: {input: ['raster'], output: ['raster', 'table']},
    useCases: ['model', 'transform'],
    domains: ['data-engineering', 'remote-sensing'],
    params: [
      makeParam('mode', '"encode" | "decode"', 'Selects fitting or reconstruction.', {
        required: true
      }),
      makeParam('grid', 'GPURasterMetadata', 'Planar source grid and affine.', {required: true}),
      makeParam('model', 'GPURasterNeuralFieldModel', 'Single-band Fourier or SIREN model.', {
        required: true
      }),
      makeParam('tileSize', 'number', 'Core tile side in cells, from 2 to 64.', {required: true}),
      makeParam('haloSize', 'number', 'Halo width beyond the tile core in cells.', {default: '1'}),
      makeParam('maximumIterations', 'number', 'Encode allows up to 128 Adam updates per tile.'),
      makeParam(
        'warmStart',
        'GPURasterNeuralTileCodecEncodeProps["warmStart"]',
        'Encode can seed from an adjacent tile or a matching previous slice.'
      ),
      makeParam(
        'resolution',
        'Pick<GPURasterMetadata, "width" | "height">',
        'Decode dimensions on the source footprint.',
        {default: 'source dimensions'}
      )
    ],
    moreRequired: ['denseControls'],
    outputs: [
      makeOutput(
        'encoded',
        'GPURasterNeuralTileCodecEncodedSlice',
        'Encode writes models and a validity bitset.'
      ),
      makeOutput(
        'reconstruction',
        'GPURasterNeuralTileCodecRaster',
        'Encode reconstructs the quantized models on the source grid.'
      ),
      makeOutput(
        'error',
        'GPURepresentationErrorReportOutput',
        'Encode measures per-tile and global source-grid round-trip error.'
      ),
      makeOutput('values', FLOAT, 'Decode writes one calibrated value per output cell.'),
      makeOutput('validity', UINT, 'Decode writes one uint32 validity flag per cell.'),
      makeOutput(
        'status',
        'GPURasterNeuralTileCodecOutput["status"]',
        'Completeness, approximation and encode fit diagnostics.'
      )
    ],
    example: `import {createTransientView} from '@luma.gl/graph/gpu-core';
import {GPURasterNeuralTileCodec, getGPURasterNeuralTileCodecLayout} from '${IMPORT_PATH}';

// Start with a graph and imported source band, model data and packed settings.
const tileSize = 16;
const layout = getGPURasterNeuralTileCodecLayout(grid, model, tileSize);
const view = <Format extends 'float32' | 'uint32' | 'float32x4' | 'uint32x4'>(id: string, format: Format, length: number) =>
  createTransientView(graph, id, format, length);
const word = (id: string) => view(id, 'uint32', 1);
const table = (id: string, rows: number) => ({
  metrics: view(id + '-metrics', 'float32x4', rows),
  counts: view(id + '-counts', 'uint32x4', rows),
  diagnostics: view(id + '-diagnostics', 'uint32x4', rows)
});
const cells = grid.width * grid.height;
graph.add(new GPURasterNeuralTileCodec({
  mode: 'encode', grid, model, tileSize, denseControls, frequencies, band,
  initialWeights, minibatchParameters, adamParameters, errorParameters, maximumIterations: 16,
  output: {
    encoded: {models: view('models', 'uint32', layout.modelWordCount), validity: view('mask', 'uint32', layout.validityWordCount)},
    reconstruction: {values: view('values', 'float32', cells), validity: view('validity', 'uint32', cells)},
    error: {tiles: table('tiles', layout.tileCount), global: table('global', 1), status: {complete: word('error-complete'), validity: word('error-valid'), invalidCount: word('error-invalid')}},
    status: {complete: word('complete'), approximation: word('approximation'), iterationCount: word('iterations'), iterationLimitReached: word('limit'), converged: word('converged'), invalidCount: word('invalid')}
  }
}));`,
    preview: {
      kind: 'raster',
      caption: 'Swipe to compare a synthetic raster and a decode from illustrative weights.'
    },
    related: ['raster-neural-field', 'representation-error', 'raster-block-codec'],
    reference: 'api/gpu-raster/neural-field',
    maturity: 'experimental'
  },
  {
    id: 'representation-error',
    symbol: 'GPURepresentationErrorReport',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Raster reconstruction error',
    summary: 'Measures reconstruction error and NoData agreement against a co-registered raster.',
    explanation:
      'Compare a decoded or reconstructed band against its reference. Tile rows locate high error or missing pairs, and the global row weights every valid pair equally.',
    dataTypes: {input: ['raster'], output: ['table']},
    useCases: ['measure', 'summarize'],
    domains: ['remote-sensing', 'data-engineering'],
    params: [
      makeParam('grid', 'GPURasterMetadata', 'Shared grid for the co-registered bands.', {
        required: true
      }),
      makeParam('reference', 'GPURasterBand', 'Reference samples and optional validity mask.', {
        required: true
      }),
      makeParam('reconstructed', 'GPURasterBand', 'Reconstructed samples on the reference grid.', {
        required: true
      }),
      makeParam('tileSize', 'number', 'Square tile side in cells, from 1 to 64.', {required: true}),
      makeParam('parameters', FLOAT, 'Packed tolerance and dataRange in calibrated sample units.', {
        required: true
      }),
      makeParam('output', 'GPURepresentationErrorReportOutput', 'Caller-owned tables and status.', {
        required: true
      })
    ],
    outputs: [
      makeOutput(
        'tiles',
        'GPURepresentationErrorReportTable',
        'Metrics and counts per clipped tile.'
      ),
      makeOutput(
        'global',
        'GPURepresentationErrorReportTable',
        'Cell-weighted summary across the grid.'
      ),
      makeOutput(
        'status',
        'GPURepresentationErrorReportStatus',
        'One word each for validity, complete and invalidCount.'
      )
    ],
    example: `import {createTransientView} from '@luma.gl/graph/gpu-core';
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {GPURepresentationErrorReport, getGPURepresentationErrorReportParameterValues} from '${IMPORT_PATH}';

// Import the reference and reconstructed bands on the same grid first.
const tileSize = 16;
const tileCount = Math.ceil(grid.width / tileSize) * Math.ceil(grid.height / tileSize);
const packed = getGPURepresentationErrorReportParameterValues({dataRange: 20, tolerance: 2});
const controls = new GPUParameterBuffer(device, {id: 'error-settings', format: 'float32', length: packed.length, values: packed});
const table = (id: string, length: number) => ({
  metrics: createTransientView(graph, id + '-metrics', 'float32x4', length),
  counts: createTransientView(graph, id + '-counts', 'uint32x4', length),
  diagnostics: createTransientView(graph, id + '-diagnostics', 'uint32x4', length)
});
const tiles = table('tiles', tileCount);
const global = table('global', 1);
const statusWord = (id: string) => createTransientView(graph, id, 'uint32', 1);
graph.add(new GPURepresentationErrorReport({
  grid, reference, reconstructed, tileSize, parameters: controls.importToGraph(graph),
  output: {tiles, global,
    status: {validity: statusWord('validity'), complete: statusWord('complete'), invalidCount: statusWord('invalid-count')}}
}));
const compiled = await graph.compileAsync();
compiled.encode(device.commandEncoder, {parameters: undefined});
device.submit();`,
    preview: {
      kind: 'raster',
      caption: 'Brighter tiles have higher PSNR. Orange bars show tolerance exceedances.'
    },
    related: ['cell-statistics', 'raster-arithmetic'],
    reference: 'api/gpu-raster/representation-error',
    maturity: 'experimental'
  },
  {
    id: 'raster-conditional',
    symbol: 'GPURasterConditional',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Raster conditional',
    summary: 'Per-cell where(condition, a, b), like ArcGIS Con or numpy where.',
    explanation:
      'Masks, thresholds or patches one raster with another. The condition is a comparison against a threshold, or a ready-made `mask`.',
    dataTypes: {input: ['raster'], output: ['raster']},
    useCases: ['classify', 'transform'],
    domains: ['remote-sensing', 'data-engineering'],
    params: [
      makeParam('cellCount', 'number', 'Cells per raster.', {required: true}),
      makeParam('conditionValues', FLOAT, 'Values compared with the threshold.'),
      makeParam('mask', UINT, 'Precomputed condition flags; nonzero selects a.'),
      makeParam('a', FLOAT, 'Raster used where the condition holds.'),
      makeParam('b', FLOAT, 'Raster used elsewhere.'),
      makeParam('parameters', FLOAT, 'Packed comparison, thresholds and constants.', {
        required: true
      }),
      makeParam('output', 'GPURasterConditionalOutput', 'Result raster and optional mask.', {
        required: true
      })
    ],
    outputs: [
      makeOutput('values', FLOAT, 'Selected value per cell.'),
      makeOutput(
        'conditionResult',
        UINT,
        'Condition result per cell: 1 true, 0 false or no data (optional).'
      )
    ],
    example: makeExample({
      symbols: ['getGPURasterConditionalParameterValues', 'GPURasterConditional'],
      parameters: {
        format: 'float32',
        values: `getGPURasterConditionalParameterValues({comparison: '>', threshold: 0.4, constantA: 1, constantB: 0})`
      },
      setup: ['const cellCount = 512 * 512;'],
      constructorSymbol: 'GPURasterConditional',
      props: [
        'cellCount,',
        `conditionValues: view('ndvi', 'float32', cellCount),`,
        `output: {values: view('vegetated', 'float32', cellCount)}`
      ]
    }),
    preview: {
      kind: 'classification',
      seed: 33,
      caption: 'A threshold turns a surface into a mask.'
    },
    related: ['raster-arithmetic', 'raster-reclassify', 'weighted-overlay'],
    lensScenario: 'gpu-raster.raster-conditional',
    reference: 'api/gpu-raster/operations-analysis',
    maturity: 'stable'
  },
  {
    id: 'dirty-region-invalidation',
    symbol: 'GPUDirtyRegionInvalidation',
    kind: 'class',
    importPath: '@luma-contributors/analysis/analysis-core',
    title: 'Dirty-region invalidation',
    summary: 'Refreshes only the affected tiles after an edit to a raster.',
    explanation:
      'Each stage expands the edit by its declared influence radius and refreshes the intersecting tiles. Results match a full pass when caches are seeded, edits cover all changes, and deterministic kernels stay within their declared footprints. Stages share a grid and handle nodata and edges in caller-supplied WGSL.',
    dataTypes: {input: ['raster', 'terrain'], output: ['raster', 'terrain', 'table']},
    useCases: ['transform'],
    domains: ['data-engineering', 'remote-sensing'],
    params: [
      makeParam('width', 'number', 'Columns in the common raster grid.', {required: true}),
      makeParam('height', 'number', 'Rows in the common raster grid.', {required: true}),
      makeParam('parameters', UINT, 'Four half-open edit edges and the first affected stage.', {
        required: true
      }),
      makeParam('stages', 'readonly GPUDirtyRasterStage[]', 'Radii, WGSL and bindings.', {
        required: true
      }),
      makeParam('output', 'GPUDirtyRegionInvalidationOutput', 'Plan and edit status views.', {
        required: true
      })
    ],
    outputs: [
      makeOutput(
        'stages',
        'readonly GPUDirtyRegionStageOutput[]',
        'Bounds, tile mask and tile count per stage.'
      ),
      makeOutput('status.complete', UINT, 'One when the edit plan is well formed.'),
      makeOutput(
        'status.invalidCount',
        UINT,
        'One for reversed bounds or a stage index outside the chain.'
      )
    ],
    example: `import {GPUDirtyRegionInvalidation, GPUParameterBuffer,
  getGPUDirtyRegionInvalidationParameterValues} from '@luma-contributors/analysis/analysis-core';

const edit = new GPUParameterBuffer(device, {
  id: 'edit', format: 'uint32', length: 5,
  values: getGPUDirtyRegionInvalidationParameterValues([0, 0, width, height])
});
// stages bind imported persistent caches. output holds the planning views on graph.
graph.add(new GPUDirtyRegionInvalidation({
  width, height, stages, parameters: edit.importToGraph(graph), output
}));
const compiled = await graph.compileAsync();
compiled.encode(device.commandEncoder, {parameters: undefined});
device.submit();
// Write the smaller edit before the next encoding.
edit.write(getGPUDirtyRegionInvalidationParameterValues([6, 7, 10, 11]));`,
    preview: {
      kind: 'raster',
      seed: 33,
      caption: 'A moving raised patch refreshes part of a focal mean, slope and threshold chain.'
    },
    related: ['raster-conditional', 'rank-filter', 'slope-aspect-hillshade'],
    reference: 'api/analysis-core/dirty-region-invalidation',
    maturity: 'experimental'
  },
  {
    id: 'raster-reclassify',
    symbol: 'GPURasterReclassify',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Reclassify',
    summary: 'Maps raster values to classes through a per-frame break table.',
    explanation:
      'Bins continuous values into classes or to remap codes. The break table is a buffer, so editing breaks is a write, not a recompile.',
    dataTypes: {input: ['raster', 'table'], output: ['raster']},
    useCases: ['classify'],
    domains: ['remote-sensing', 'cartography'],
    params: [
      makeParam('values', FLOAT, 'Raster or column to classify.', {required: true}),
      makeParam('breaks', FLOAT, 'Ascending break values.', {required: true}),
      makeParam('classValues', FLOAT, 'Value written for each class.'),
      makeParam('mask', UINT, 'Optional input row filter; zero marks no-data.'),
      makeParam('noDataValue', 'number', 'Input value treated as nodata.'),
      makeParam('rowCount', 'number', 'Rows to classify; defaults to values.length.'),
      makeParam('parameters', FLOAT, 'Packed break count and interval closure.', {required: true}),
      makeParam('output', 'GPURasterReclassifyOutput', 'Requested class outputs.', {required: true})
    ],
    outputs: [
      makeOutput('classes', UINT, 'Class index per cell (optional).'),
      makeOutput('reclassified', FLOAT, 'Mapped class value per cell (optional).'),
      makeOutput('classCounts', UINT, 'Cells per class (optional).')
    ],
    example: makeExample({
      symbols: ['getGPURasterReclassifyParameterValues', 'GPURasterReclassify'],
      parameters: {
        format: 'float32',
        values: `getGPURasterReclassifyParameterValues({breakCount: 3, closed: 'right'})`
      },
      setup: [
        'const n = 512 * 512;',
        `// \`breaks\`: Float32 [0.1, 0.3, 0.6] uploaded as a graph view.`
      ],
      constructorSymbol: 'GPURasterReclassify',
      props: [
        `values: view('ndvi', 'float32', n),`,
        `breaks: view('breaks', 'float32', 3),`,
        'output: {',
        `  classes: view('classes', 'uint32', n),`,
        `  classCounts: view('counts', 'uint32', 4)`,
        '}'
      ]
    }),
    preview: {kind: 'classification', seed: 34, caption: 'Continuous values become four classes.'},
    related: ['raster-conditional', 'weighted-overlay', 'patch-metrics'],
    lensScenario: 'gpu-raster.raster-reclassify',
    reference: 'api/gpu-raster/operations-analysis',
    maturity: 'stable'
  },
  {
    id: 'weighted-overlay',
    symbol: 'GPUWeightedOverlay',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Weighted overlay',
    summary:
      'Suitability score from up to 16 rasters, each rescaled or remapped, then weighted and summed.',
    explanation:
      'Best for site selection and multi-criteria suitability. Per-layer weights, ranges and inversion are per-frame parameters, so sliders never recompile.',
    dataTypes: {input: ['raster'], output: ['raster']},
    useCases: ['model', 'classify'],
    domains: ['ecology', 'urban'],
    params: [
      makeParam('stack', FLOAT, 'Layers stacked layer-major.', {required: true}),
      makeParam('layerCount', 'number', 'Number of layers, at most 16.', {required: true}),
      makeParam('cellCount', 'number', 'Cells per layer.', {required: true}),
      makeParam('noDataValue', 'number', 'Input value treated as nodata.'),
      makeParam('parameters', FLOAT, 'Packed per-layer weights and ranges.', {required: true}),
      makeParam('remapBreaks', FLOAT, 'Break tables for table-mode layers.'),
      makeParam('remapValues', FLOAT, 'Score tables for table-mode layers.'),
      makeParam('output', 'GPUWeightedOverlayOutput', 'Score raster and optional range.', {
        required: true
      })
    ],
    outputs: [
      makeOutput('score', FLOAT, 'Weighted suitability per cell.'),
      makeOutput('validity', UINT, 'Validity flag per cell (optional).'),
      makeOutput('scoreRange', FLOAT, 'Minimum and maximum score (optional).')
    ],
    example: makeExample({
      symbols: ['getGPUWeightedOverlayParameterValues', 'GPUWeightedOverlay'],
      parameters: {
        format: 'float32',
        values: `getGPUWeightedOverlayParameterValues({layers: [{weight: 2, inputMinimum: 0, inputMaximum: 30, invert: true}, {weight: 1}], normalizeWeights: true})`
      },
      setup: ['const cellCount = 512 * 512;'],
      constructorSymbol: 'GPUWeightedOverlay',
      props: [
        'cellCount,',
        'layerCount: 2,',
        `stack: view('criteria', 'float32', cellCount * 2),`,
        `output: {score: view('score', 'float32', cellCount)}`
      ]
    }),
    preview: {kind: 'raster', seed: 35, caption: 'Weights blend criteria into one score.'},
    related: ['raster-reclassify', 'cell-statistics', 'walking-cost'],
    lensScenario: 'gpu-raster.weighted-overlay',
    reference: 'api/gpu-raster/operations-analysis',
    maturity: 'stable'
  },

  // Zonal and rasterization -------------------------------------------------------------------
  {
    id: 'polygon-rasterization',
    symbol: 'GPUPolygonRasterization',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Polygon rasterization',
    summary: 'Scan-converts polygons into a zone-ID raster, with an optional boundary-cell flag.',
    explanation:
      'Turns zones into a grid for zonal statistics or raster joins. Each cell takes the smallest feature row containing its center.',
    dataTypes: {input: ['polygons'], output: ['raster']},
    useCases: ['transform', 'relate'],
    domains: ['data-engineering', 'cartography'],
    params: [
      makeParam('grid', 'GPURasterMetadata', 'Output grid.', {required: true}),
      makeParam('positions', 'GraphDataView<"float32x2">', 'Packed planar vertices.', {
        required: true
      }),
      makeParam('featureOffsets', UINT, 'Feature to polygon offsets.', {required: true}),
      makeParam('polygonOffsets', UINT, 'Polygon to ring offsets.', {required: true}),
      makeParam('ringOffsets', UINT, 'Ring to vertex offsets.', {required: true}),
      makeParam('crossingCapacity', 'number', 'Maximum edge crossings held.', {required: true}),
      makeParam('parameters', FLOAT, 'Packed raster placement.', {required: true}),
      makeParam('output', 'GPUPolygonRasterizationOutput', 'Zones, boundary flags, status.', {
        required: true
      })
    ],
    outputs: [
      makeOutput('zones', UINT, 'Zone row per cell, or GPU_POLYGON_RASTERIZATION_NO_ZONE.'),
      makeOutput('boundary', UINT, 'Cells touched by a polygon edge (optional).'),
      makeOutput(
        'status',
        'GPUPolygonRasterizationStatus',
        'overflow flag and optional crossingCount.'
      )
    ],
    example: makeExample({
      symbols: [
        'getGPUPolygonRasterizationParameterValues',
        'GPUPolygonRasterization',
        'makeGPURasterMetadata'
      ],
      parameters: {format: 'float32', values: 'getGPUPolygonRasterizationParameterValues(grid)'},
      setup: [
        'const grid = makeGPURasterMetadata({width: 512, height: 512, cellSize: 30});',
        '// `polygons`: {positions, featureOffsets, polygonOffsets, ringOffsets} graph views.'
      ],
      constructorSymbol: 'GPUPolygonRasterization',
      props: [
        'grid,',
        '...polygons,',
        'crossingCapacity: 1 << 20,',
        'output: {',
        `  zones: view('zones', 'uint32', 512 * 512),`,
        `  status: {overflow: view('overflow', 'uint32', 1)}`,
        '}'
      ]
    }),
    preview: {kind: 'polygons', seed: 41, caption: 'Polygons become a grid of zone IDs.'},
    related: ['raster-zonal-statistics', 'raster-join', 'fractional-coverage'],
    lensScenario: 'gpu-raster.polygon-rasterization',
    reference: 'api/gpu-raster/operations-analysis',
    maturity: 'stable'
  },
  {
    id: 'polygon-attribute-burn',
    symbol: 'GPUPolygonAttributeBurn',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Polygon attribute burn',
    summary: 'Burns a polygon attribute into a georeferenced raster band with per-cell validity.',
    explanation:
      'Use cell-center coverage to transfer values such as building heights. Select the lowest feature row from a zone raster or the maximum eligible value across all covering polygons. Holes and uncovered cells stay invalid, and covered zero values remain valid.',
    interpretation: {
      summary:
        'Probe overlapping footprints to see the selected height and distinguish a valid zero from a cell without an eligible height.',
      cautions: [
        {
          text: 'Lowest feature row gathers only the zone winner. A masked or nonfinite winner leaves the cell invalid. An out-of-range zone or failed upstream completeness withholds the band.'
        },
        {
          text: 'Maximum uses a raster-local, axis-aligned grid with positive x and nonzero y steps and at most 2²³ cells per axis. The crossing budget is an integer from 2 through 2³¹, subject to device storage binding limits. Prepare antimeridian or pole-crossing polygons before using longitude/latitude.'
        },
        {
          text: 'Crossing overflow clears both planes in either policy. Invalid placement, nonfinite vertices or malformed offsets also withhold a maximum burn. A well-formed empty tile is complete with every cell invalid.'
        }
      ]
    },
    dataTypes: {input: ['polygons', 'raster', 'table'], output: ['raster']},
    useCases: ['transform', 'relate'],
    domains: ['data-engineering', 'cartography'],
    params: [
      makeParam('grid', 'GPURasterMetadata', 'Georeference and affine cell order.', {
        required: true
      }),
      makeParam(
        'attributes',
        FLOAT,
        'One feature attribute per row. Nonfinite values are missing.',
        {
          required: true
        }
      ),
      makeParam('mask', UINT, 'One keep flag per attribute row. Zero excludes the row.'),
      makeParam(
        'source',
        'GPUPolygonAttributeBurnSource',
        'Dense zone raster and status, or geometry, placement and crossing budget.',
        {required: true}
      ),
      makeParam(
        'output',
        'GPUPolygonAttributeBurnOutput',
        'Caller-owned planes and status. The planes are exposed through burn.band.',
        {required: true}
      )
    ],
    outputs: [
      makeOutput('values', FLOAT, 'One attribute per cell. Invalid cells store +0.'),
      makeOutput('validity', UINT, 'One for an eligible cell, including valid zero.'),
      makeOutput('status.complete', UINT, 'One when the band is complete.'),
      makeOutput('status.candidateOverflow', UINT, 'One when crossing capacity is insufficient.')
    ],
    example: [
      "import type {GPUCommandGraph} from '@luma.gl/graph/gpu-core';",
      "import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';",
      `import {GPUPolygonAttributeBurn, getGPUPolygonRasterizationParameterValues, type GPUPolygonAttributeBurnProps} from '${IMPORT_PATH}';`,
      '',
      'declare const graph: GPUCommandGraph;',
      "declare const ports: Pick<GPUPolygonAttributeBurnProps, 'grid' | 'attributes' | 'output'>;",
      "declare const polygons: Extract<GPUPolygonAttributeBurnProps['source'], {overlapPolicy: 'maximum'}>['polygons'];",
      'const packed = getGPUPolygonRasterizationParameterValues(ports.grid);',
      "const placement = new GPUParameterBuffer(graph.device, {id: 'placement', format: 'float32', length: packed.length});",
      'const burn = new GPUPolygonAttributeBurn({',
      '  ...ports,',
      "  source: {overlapPolicy: 'maximum', polygons, parameters: placement.importToGraph(graph), crossingCapacity: 1 << 20}",
      '});',
      'graph.add(burn);',
      '// Pass burn.band, burn.grid and burn.output.status.complete to the next stage.',
      'const compiled = await graph.compileAsync();',
      'placement.write(packed);',
      'compiled.encode(graph.device.commandEncoder, {parameters: undefined});'
    ].join('\n'),
    preview: {
      kind: 'polygons',
      seed: 41,
      caption: 'Probe synthetic building heights, including an overlap and a valid zero.'
    },
    related: ['polygon-rasterization', 'raster-join', 'fractional-coverage'],
    reference: 'api/gpu-raster/operations-analysis',
    maturity: 'experimental'
  },
  {
    id: 'signed-distance-field',
    symbol: 'GPUSignedDistanceField',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Polygon signed distance field',
    summary: 'Samples signed Euclidean distance to the nearest polygon edge on a raster grid.',
    explanation:
      'Measure proximity to polygon boundaries while keeping track of inside and outside. Distances are negative inside the even-odd fill, positive outside and zero on an edge. Set `maximumDistance` to clamp the magnitude.',
    dataTypes: {input: ['polygons'], output: ['raster']},
    useCases: ['measure', 'transform'],
    domains: ['cartography', 'ecology'],
    params: [
      makeParam('grid', 'RasterGridAffine', 'Affine grid, including width and pixel placement.', {
        required: true
      }),
      makeParam('positions', 'GraphDataView<"float32x2">', 'Packed planar ring vertices.', {
        required: true
      }),
      makeParam('ringOffsets', UINT, 'Ring offsets, starting at zero and ending at vertex count.', {
        required: true
      }),
      makeParam('parameters', FLOAT, 'Packed affine and optional maximumDistance.', {
        required: true
      }),
      makeParam(
        'output',
        'GPUSignedDistanceFieldOutput',
        'Separate distance, validity and status views.',
        {
          required: true
        }
      )
    ],
    outputs: [
      makeOutput('distances', FLOAT, 'Signed distance in grid units. Invalid cells contain NaN.'),
      makeOutput('validity', UINT, '1 for a usable distance, 0 for no-data.'),
      makeOutput('status.complete', UINT, '1 when the entire input was evaluated.')
    ],
    example: makeExample({
      symbols: [
        'getGPUSignedDistanceFieldParameterValues',
        'GPUSignedDistanceField',
        'makeGPURasterMetadata'
      ],
      setup: [GRID_LINE, '// `positions` and `ringOffsets` are packed polygon input views.'],
      parameters: {
        format: 'float32',
        values: 'getGPUSignedDistanceFieldParameterValues({maximumDistance: 120}, grid)'
      },
      constructorSymbol: 'GPUSignedDistanceField',
      props: [
        'grid, positions, ringOffsets,',
        'output: {',
        `  distances: view('distances', 'float32', grid.width * grid.height),`,
        `  validity: view('validity', 'uint32', grid.width * grid.height),`,
        `  status: {complete: view('complete', 'uint32', 1)}`,
        '}'
      ]
    }),
    preview: {
      kind: 'raster',
      caption: 'Signed distance around a shell, a hole and a separate part.'
    },
    related: ['polygon-rasterization', 'medial-axis'],
    reference: 'api/gpu-raster/operations-analysis',
    maturity: 'experimental'
  },
  {
    id: 'mesh-signed-distance-field',
    symbol: 'GPUMeshSignedDistanceField',
    kind: 'class',
    importPath: SPATIAL_IMPORT_PATH,
    title: 'Mesh signed distance field',
    summary: 'Samples signed Euclidean distance to an indexed triangle mesh on a dense 3D grid.',
    explanation:
      'Compare distance to the nearest triangle with the inside-outside classification from signed winding. An open or flipped face can change that classification, and the winding tolerance leaves ambiguous signs unresolved.',
    interpretation: {
      summary:
        'Negative distances indicate inside, positive distances indicate outside, and a certified surface hit is zero. Use validity to identify usable signed samples.',
      cautions: [
        {
          text: 'Use a shared local Cartesian frame with equal linear units across axes. Coordinates are limited to ±2⁴⁰ per component. Nonzero subnormal placement and uncertified zero distances produce no-data.'
        },
        {
          text: 'The grid allows 8,192 samples per axis and 65,536 total. The mesh allows 1,048,576 positions and 16,384 triangles.'
        },
        {
          text: 'Each traversal is capped at 16,777,216 sample/processed-triangle pairs. A short budget keeps available prefix magnitudes and winding and withholds signed samples.'
        },
        {
          text: 'The device needs eight storage bindings for publication, a 256-lane reduction with 3,072 bytes of workgroup storage, and the grid dispatch. The winding rule uses the supplied orientation and leaves topology unchecked.'
        }
      ]
    },
    dataTypes: {input: [], output: []},
    useCases: ['measure', 'transform'],
    domains: ['three-d'],
    params: [
      makeParam('grid', 'GPUMeshSignedDistanceFieldGrid', 'Dense grid and seven placement words.', {
        required: true
      }),
      makeParam(
        'positions',
        'GraphDataView<"float32x3">',
        'Packed local Cartesian mesh positions.',
        {
          required: true
        }
      ),
      makeParam('triangles', 'GraphDataView<"uint32x3">', 'Packed triangle vertex indices.', {
        required: true
      }),
      makeParam('maximumIterations', 'number', 'Visit 0–256 tiles of up to 64 triangles each.', {
        default: '256'
      }),
      makeParam('spatialContext', 'GPUSpatialContext', 'Optional local Cartesian frame metadata.'),
      makeParam(
        'output',
        'GPUMeshSignedDistanceFieldOutput',
        'Separate field and status buffers.',
        {
          required: true
        }
      )
    ],
    outputs: [
      makeOutput('distances', FLOAT, 'Signed distances in grid units, or NaN.'),
      makeOutput('unsignedDistances', FLOAT, 'Nearest processed magnitude in grid units, or NaN.'),
      makeOutput('windingNumber', FLOAT, 'Signed winding for the processed prefix.'),
      makeOutput('validity', UINT, '1 where the signed distance is usable.'),
      makeOutput(
        'status',
        'GPUMeshSignedDistanceFieldStatus',
        'Completeness, unresolved count, and triangle tile traversal status.'
      )
    ],
    example: [
      "import type {Device} from '@luma.gl/core';",
      "import type {GPUCommandGraph} from '@luma.gl/graph/gpu-core';",
      "import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';",
      `import {getGPUMeshSignedDistanceFieldParameterValues, GPUMeshSignedDistanceField, type GPUMeshSignedDistanceFieldProps} from '${SPATIAL_IMPORT_PATH}';`,
      '',
      'export function addMeshField(',
      '  device: Device,',
      '  graph: GPUCommandGraph,',
      '  positions: GPUMeshSignedDistanceFieldProps["positions"],',
      '  triangles: GPUMeshSignedDistanceFieldProps["triangles"],',
      '  output: GPUMeshSignedDistanceFieldProps["output"]',
      ') {',
      '  const values = getGPUMeshSignedDistanceFieldParameterValues({',
      '    origin: [-2, -2, -2], spacing: [0.25, 0.25, 0.25], windingTolerance: 0.125',
      '  });',
      "  const placement = new GPUParameterBuffer(device, {id: 'mesh-grid', format: 'float32', length: values.length});",
      '  placement.write(values);',
      '  // Provide 4,096 rows for each field and one row per status view.',
      "  const grid = {dimensions: [16, 16, 16], sampleLocation: 'cell-center', parameters: placement.importToGraph(graph)} as const;",
      '  graph.add(new GPUMeshSignedDistanceField({grid, positions, triangles, output}));',
      '  return placement;',
      '}'
    ].join('\n'),
    preview: {
      kind: 'raster',
      caption: 'A distance slice through a box with the lid removed.'
    },
    related: ['signed-distance-field', 'winding-number', 'volume-isosurface'],
    reference: 'api/gpu-raster/operations-analysis',
    maturity: 'experimental'
  },
  {
    id: 'weighted-voronoi',
    symbol: 'GPUWeightedVoronoiField',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Weighted Voronoi field',
    summary:
      'Assigns affine raster cells to weighted point seeds and counts the cells each seed wins.',
    explanation:
      'Compare additive, multiplicative or power scores in a planar frame. Exact mode uses shader precision, with additive norms below 2⁻¹²⁶ treated as zero. Approximate jump flooding can miss disconnected regions and seeds lost at shared anchors.',
    dataTypes: {input: ['points', 'raster', 'table'], output: ['raster', 'table']},
    useCases: ['relate', 'measure'],
    domains: ['cartography', 'urban'],
    params: [
      makeParam('grid', 'GPURasterMetadata', 'Affine raster grid with area or point pixels.', {
        required: true
      }),
      makeParam('parameters', FLOAT, 'Ten packed affine words for the selected mode.', {
        required: true
      }),
      makeParam('seedPositions', 'GraphDataView<"float32x2">', 'Packed planar seed coordinates.', {
        required: true
      }),
      makeParam('seedWeights', FLOAT, 'One weight per seed in the metric’s units.', {
        required: true
      }),
      makeParam(
        'metric',
        'GPUWeightedVoronoiFieldMetric',
        'Additive, multiplicative or power score.',
        {
          default: "'additive'"
        }
      ),
      makeParam('mode', 'GPUWeightedVoronoiFieldMode', 'Exact or approximate jump flooding.', {
        default: "'exact'"
      }),
      makeParam('mask', UINT, 'Optional raster mask. Zero excludes a cell.'),
      makeParam(
        'output',
        'GPUWeightedVoronoiFieldOutput',
        'Separate raster, count and status views.',
        {
          required: true
        }
      )
    ],
    outputs: [
      makeOutput('allocation', UINT, 'Winning seed row per cell, or 0xffffffff.'),
      makeOutput('distances', FLOAT, 'Winning weighted score per cell, or NaN.'),
      makeOutput('validity', UINT, '1 for a cell with an allocation, 0 otherwise.'),
      makeOutput('cellCount', UINT, 'Number of cells allocated to each seed.'),
      makeOutput('status.approximation', UINT, '1 for jump flooding, 0 for the exact route.')
    ],
    example: makeExample({
      symbols: [
        'getGPUWeightedVoronoiFieldParameterValues',
        'GPUWeightedVoronoiField',
        'makeGPURasterMetadata'
      ],
      setup: [GRID_LINE, PIXEL_COUNT_LINE, '// Supply packed seedPositions and seedWeights views.'],
      parameters: {
        format: 'float32',
        values: 'getGPUWeightedVoronoiFieldParameterValues({}, grid)'
      },
      constructorSymbol: 'GPUWeightedVoronoiField',
      props: [
        'grid, seedPositions, seedWeights,',
        "metric: 'multiplicative',",
        'output: {',
        `  allocation: view('allocation', 'uint32', n), distances: view('distances', 'float32', n),`,
        `  validity: view('validity', 'uint32', n), cellCount: view('cell-count', 'uint32', seedWeights.length),`,
        `  status: {approximation: view('approximation', 'uint32', 1)}`,
        '}'
      ]
    }),
    preview: {kind: 'raster', caption: 'Color shows the winning seed for each unmasked cell.'},
    related: ['distance-field', 'signed-distance-field'],
    reference: 'api/gpu-raster/operations-analysis',
    maturity: 'experimental'
  },
  {
    id: 'raster-zonal-statistics',
    symbol: 'GPURasterZonalStatistics',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Raster zonal statistics',
    summary:
      'Per-zone count, sum, mean, minimum and maximum of a raster band over a zone-ID raster.',
    explanation:
      'Summarizes imagery or surfaces by parcel, tract or watershed. Zones come from `GPUPolygonRasterization` or any dense ID raster.',
    dataTypes: {input: ['raster'], output: ['table']},
    useCases: ['summarize'],
    domains: ['remote-sensing', 'demographics', 'ecology'],
    params: [
      makeParam('grid', 'GPURasterMetadata', 'Grid shared by zones and values.', {required: true}),
      makeParam('zones', UINT, 'Dense zone ID per cell.', {required: true}),
      makeParam('values', 'GPURasterBand', 'Band to summarize.', {required: true}),
      makeParam('zoneCapacity', 'number', 'Number of zone rows in the output.', {required: true}),
      makeParam('ignoredZone', 'number', 'Zone ID to skip, such as the no-zone value.'),
      makeParam(
        'cellSizeMode',
        'GPURasterZonalStatisticsCellSizeMode',
        'Weigh cells by area for geographic grids.'
      ),
      makeParam(
        'sumOrder',
        'GPURasterZonalStatisticsSumOrder',
        'Summation order; sorted is reproducible.'
      ),
      makeParam('output', 'GPURasterZonalStatisticsOutput', 'Requested per-zone columns.', {
        required: true
      })
    ],
    outputs: [
      makeOutput('cellCount', UINT, 'Assigned cells per zone, including nodata.'),
      makeOutput('validCount', UINT, 'Accepted values per zone.'),
      makeOutput('sum', FLOAT, 'Per-zone sum.'),
      makeOutput('mean', FLOAT, 'Per-zone mean.'),
      makeOutput('minimum', FLOAT, 'Per-zone minimum.'),
      makeOutput('maximum', FLOAT, 'Per-zone maximum.'),
      makeOutput('status.overflow', UINT, '1 when a zone ID exceeded zoneCapacity.')
    ],
    example: makeExample({
      symbols: ['GPURasterZonalStatistics', 'makeGPURasterBand', 'makeGPURasterMetadata'],
      setup: [GRID_LINE, PIXEL_COUNT_LINE, '// `zones` comes from GPUPolygonRasterization.'],
      constructorSymbol: 'GPURasterZonalStatistics',
      props: [
        'grid,',
        'zones,',
        `values: makeGPURasterBand(view('ndvi', 'float32', n), grid),`,
        'zoneCapacity: 64,',
        'output: {',
        `  mean: view('means', 'float32', 64),`,
        `  cellCount: view('counts', 'uint32', 64)`,
        '}'
      ]
    }),
    preview: {kind: 'polygon-overlay', seed: 42, caption: 'Each zone gets one number.'},
    related: ['polygon-rasterization', 'fractional-zonal-statistics', 'raster-join'],
    lensScenario: 'gpu-raster.raster-zonal-statistics',
    reference: 'api/gpu-raster/operations-analysis',
    maturity: 'stable'
  },
  {
    id: 'raster-zonal-distribution',
    symbol: 'GPURasterZonalDistribution',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Raster zonal distribution',
    summary: 'Per-zone histograms, medians and most frequent values from whole raster cells.',
    explanation:
      'Compare distributions across dense zones on an aligned grid. Cells have equal weight and values are calibrated to float32. A subnormal even-sample median can flush to zero.',
    dataTypes: {input: ['raster'], output: ['table']},
    useCases: ['summarize'],
    domains: ['remote-sensing', 'ecology'],
    params: [
      makeParam('grid', 'GPURasterMetadata', 'Grid shared by zones and values.', {required: true}),
      makeParam('zones', UINT, 'Packed dense zone ID per cell.', {required: true}),
      makeParam(
        'values',
        'GPURasterBand',
        'Calibrated buffer or texture band with optional validity.',
        {
          required: true
        }
      ),
      makeParam('zoneCapacity', 'number', 'Number of dense zone rows.', {required: true}),
      makeParam(
        'histogramEdges',
        FLOAT,
        'Increasing bin edges. Only the final bin includes its right edge.'
      ),
      makeParam('parameters', UINT, 'One ignored zone ID.', {default: '0xffffffff'}),
      makeParam('producerOverflow', UINT, 'Optional one-word loss flag from the zone producer.'),
      makeParam(
        'output',
        'GPURasterZonalDistributionOutput',
        'Destinations for selected statistics.',
        {
          required: true
        }
      )
    ],
    outputs: [
      makeOutput(
        'histogram',
        UINT,
        'Zone-major counts. Invalid edges or input loss write 0xffffffff.'
      ),
      makeOutput('median', FLOAT, 'Middle value or midpoint. NaN when unavailable.'),
      makeOutput('majority', FLOAT, 'Most frequent value. The smallest wins a tie.'),
      makeOutput('validCount', UINT, 'Accepted cells per zone, even outside the histogram domain.'),
      makeOutput('validity', UINT, 'One per zone with accepted cells and no upstream loss.'),
      makeOutput(
        'status',
        'GPURasterZonalDistributionStatus',
        'One-row completeness, overflow, edge and input-loss flags.'
      )
    ],
    example: makeExample({
      symbols: ['GPURasterZonalDistribution', 'makeGPURasterBand', 'makeGPURasterMetadata'],
      setup: [
        GRID_LINE,
        PIXEL_COUNT_LINE,
        '// Fill zones, values and five increasing edges upstream.'
      ],
      constructorSymbol: 'GPURasterZonalDistribution',
      props: [
        `grid, zones: view('zones', 'uint32', n), zoneCapacity: 8,`,
        `values: makeGPURasterBand(view('values', 'float32', n), grid),`,
        `histogramEdges: view('edges', 'float32', 5),`,
        'output: {',
        `  histogram: view('counts', 'uint32', 32), median: view('median', 'float32', 8),`,
        `  majority: view('majority', 'float32', 8),`,
        `  status: {invalidInput: view('invalid-edges', 'uint32', 1)}`,
        '}'
      ]
    }),
    preview: {
      kind: 'histogram',
      caption: 'Four whole-cell counts per zone. Move to inspect a bin.'
    },
    related: ['raster-zonal-statistics', 'fractional-zonal-distribution', 'polygon-rasterization'],
    reference: 'api/gpu-raster/operations-analysis',
    maturity: 'experimental'
  },
  {
    id: 'raster-window-execution',
    symbol: 'RasterWindowExecution',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Windowed raster execution',
    summary: 'Folds statistics across planned raster cores in order while bounding active windows.',
    explanation:
      'Supply a byte-budgeted plan, a clipped-window decoder and a callback that returns certified core statistics. The host runner drains callbacks and releases their temporary resources before a run settles.',
    dataTypes: {input: ['raster'], output: ['table']},
    useCases: ['summarize'],
    domains: ['remote-sensing'],
    params: [
      makeParam('plan', 'RasterWindowPlan', 'One affine level with 1–64 reserved slots.', {
        required: true
      }),
      makeParam(
        'decodedBandCount',
        'number',
        'Bands returned by the decoder before selection, 1–256.',
        {required: true}
      ),
      makeParam(
        'format',
        'GPURasterScalarFormat',
        'Native statistic format: float32, sint32 or uint32.',
        {required: true}
      ),
      makeParam(
        'histogramEdges',
        'readonly number[]',
        'Strictly increasing literal edges for 1–256 bins.',
        {required: true}
      ),
      makeParam(
        'readWindow',
        'RasterWindowExecutionProps["readWindow"]',
        'Decode exactly the clipped available bounds.',
        {required: true}
      ),
      makeParam(
        'executeWindow',
        'RasterWindowExecutionProps["executeWindow"]',
        'Run and read back a certified owned-core partial.',
        {required: true}
      ),
      makeParam(
        'windowOptions',
        'RasterWindowExecutionProps["windowOptions"]',
        'Optional band and alpha selection.'
      ),
      makeParam(
        'output',
        'RasterWindowExecutionOutput',
        'Caller-owned statistics and completion flag.',
        {required: true}
      )
    ],
    outputs: [
      makeOutput('sum', 'Float64Array', 'Exact coefficients are combined and rounded once.'),
      makeOutput('minimum', 'Float64Array', 'Minimum valid sample. NaN for an empty result.'),
      makeOutput('maximum', 'Float64Array', 'Maximum valid sample. NaN for an empty result.'),
      makeOutput('validCount', 'Float64Array', 'Exact count of valid core cells.'),
      makeOutput('histogram', 'Float64Array', 'Exact counts using the shared edges.'),
      makeOutput(
        'status',
        'RasterWindowExecutionOutput["status"]',
        'complete is one after all output slots are written.'
      )
    ],
    interpretation: {
      summary:
        'Global counts cover each valid owned cell once, even where the input halos overlap.',
      cautions: [
        {
          text: 'Each clipped decode is limited to 16,000,000 cells and a 128 MiB upload snapshot, including values, validity and completion.'
        },
        {
          text: 'The source cell count must fit Number.MAX_SAFE_INTEGER. Counts are exact through that capacity.'
        },
        {
          text: 'Callbacks own decoding, GPU commands, readback and any virtual padding. Release resources through deferRelease after safe settlement.'
        },
        {text: 'A failed or cancelled run clears completion and preserves the previous statistics.'}
      ]
    },
    example: `import {
  RasterWindowExecution, planRasterWindowExecution, type RasterWindowExecutionProps
} from '@luma-contributors/analysis/raster-analysis';

async function summarize(
  planProps: Parameters<typeof planRasterWindowExecution>[0],
  callbacks: Pick<RasterWindowExecutionProps, 'readWindow' | 'executeWindow' | 'output'>,
  signal?: AbortSignal
) {
  const plan = planRasterWindowExecution(planProps, 1);
  await new RasterWindowExecution({
    ...callbacks, plan, decodedBandCount: 1, format: 'uint32',
    histogramEdges: [0, 8, 16, 24, 32]
  }).run(signal);
  return callbacks.output;
}`,
    preview: {
      kind: 'histogram',
      seed: 410,
      caption: 'The same core cells fold into one histogram.'
    },
    related: ['raster-window-reduction', 'raster-zonal-distribution'],
    reference: 'api/gpu-raster/operations-analysis',
    maturity: 'experimental'
  },
  {
    id: 'raster-window-reduction',
    symbol: 'GPURasterWindowReduction',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Raster core reduction',
    summary: 'Counts and summarizes valid samples in the owned core of a resident raster window.',
    explanation:
      'Supply one packed scalar band with resident and core bounds on the same pixel lattice. The graph publishes a histogram, count, extrema and exact mergeable sum words.',
    dataTypes: {input: ['raster'], output: ['table']},
    useCases: ['summarize'],
    domains: ['remote-sensing'],
    params: [
      makeParam(
        'band',
        'GPURasterBufferBand',
        'Packed float32, sint32 or uint32 samples and optional validity.',
        {required: true}
      ),
      makeParam(
        'availablePixelBounds',
        'GPURasterPixelBounds',
        'Half-open bounds of the actual resident storage.',
        {required: true}
      ),
      makeParam(
        'corePixelBounds',
        'GPURasterPixelBounds',
        'Half-open owned bounds contained in the resident storage.',
        {required: true}
      ),
      makeParam(
        'histogramEdges',
        'GraphDataView<GPURasterScalarFormat>',
        'Native-format replayable edges, one more than the histogram length.',
        {required: true}
      ),
      makeParam('inputComplete', UINT, 'Optional upstream certificate. One permits publication.'),
      makeParam(
        'output',
        'GPURasterWindowReductionOutput',
        'Caller-owned packed destinations and completion flag.',
        {required: true}
      )
    ],
    outputs: [
      makeOutput(
        'sum',
        'GraphDataView<"sint32" | "uint32">',
        '40 signed float sum digits or four unsigned integer byte totals.'
      ),
      makeOutput(
        'extent',
        'GraphDataView<GPURasterScalarFormat>',
        'Two native-format extrema. Read only when the valid count is positive.'
      ),
      makeOutput('histogram', UINT, 'One count per bin. The final upper edge is inclusive.'),
      makeOutput(
        'validCount',
        UINT,
        'Valid core count, including samples outside the histogram range.'
      ),
      makeOutput(
        'status',
        'GPURasterWindowReductionOutput["status"]',
        'complete clears for invalid edges or an incomplete upstream input.'
      )
    ],
    interpretation: {
      summary:
        'Bars show owned cells with valid raw samples. Histogram bins use native-format edges.',
      cautions: [
        {
          text: 'Zero-validity cells, native nodata and nonfinite floats are excluded. Consume results only when complete is one.'
        },
        {
          text: 'Supports 1–256 bins, at most 16,000,000 core cells and 4,294,967,295 resident cells. Device allocation, binding and dispatch limits also apply.'
        },
        {
          text: 'The preparation pass needs six storage bindings for floats and seven for integers. The command estimate is at most 31 nodes.'
        },
        {
          text: 'Writable ranges must be disjoint. Import each physical buffer with a writable view through one graph handle.'
        }
      ]
    },
    example: `import {GPURasterWindowReduction, type GPURasterWindowReductionProps}
  from '@luma-contributors/analysis/raster-analysis';
import type {GPUCommandGraph} from '@luma.gl/graph/gpu-core';

function addCoreStatistics(
  graph: GPUCommandGraph,
  props: Pick<GPURasterWindowReductionProps, 'band' | 'histogramEdges' | 'output'>
) {
  return graph.add(new GPURasterWindowReduction({
    ...props,
    availablePixelBounds: [0, 0, 12, 10],
    corePixelBounds: [1, 1, 11, 9]
  }));
}`,
    preview: {
      kind: 'histogram',
      seed: 411,
      caption: 'Move the two interior edges of a three-bin histogram.'
    },
    related: ['raster-window-execution', 'raster-zonal-distribution'],
    reference: 'api/gpu-raster/operations-analysis',
    maturity: 'experimental'
  },
  {
    id: 'raster-join',
    symbol: 'GPURasterJoin',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Raster join',
    summary: 'Approximate point-in-polygon counts and sums by looking points up in a zone raster.',
    explanation:
      'Aggregates millions of points into zones fast. Only points in boundary cells can differ from an exact join, and the output bounds that error.',
    dataTypes: {input: ['points', 'raster'], output: ['table']},
    useCases: ['relate', 'summarize'],
    domains: ['urban', 'data-engineering'],
    params: [
      makeParam('grid', 'GPURasterMetadata', 'Grid of the zone raster.', {required: true}),
      makeParam('points', 'GraphDataView<"float32x2">', 'Point positions.', {required: true}),
      makeParam('values', FLOAT, 'Per-point values to sum.'),
      makeParam('zones', UINT, 'Zone raster from GPUPolygonRasterization.', {required: true}),
      makeParam('boundary', UINT, 'Boundary-cell flags, to bound the error.'),
      makeParam('zoneCount', 'number', 'Number of zones.', {required: true}),
      makeParam('parameters', FLOAT, 'Packed raster placement.', {required: true}),
      makeParam('output', 'GPURasterJoinOutput', 'Requested counts, sums and bounds.', {
        required: true
      })
    ],
    outputs: [
      makeOutput('counts', UINT, 'Points per zone.'),
      makeOutput('sums', FLOAT, 'Value sums per zone (optional).'),
      makeOutput('boundaryCounts', UINT, 'Points per zone that fall in boundary cells.'),
      makeOutput('pointZones', UINT, 'Joined zone per point (optional).')
    ],
    example: makeExample({
      symbols: [
        'getGPUPolygonRasterizationParameterValues',
        'GPURasterJoin',
        'makeGPURasterMetadata'
      ],
      parameters: {format: 'float32', values: 'getGPUPolygonRasterizationParameterValues(grid)'},
      setup: [
        GRID_LINE,
        '// `points`, `zones`, `boundary`: graph views; zones from GPUPolygonRasterization.'
      ],
      constructorSymbol: 'GPURasterJoin',
      props: [
        'grid,',
        'points,',
        'zones,',
        'boundary,',
        'zoneCount: 64,',
        'output: {',
        `  counts: view('counts', 'uint32', 64),`,
        `  boundaryCounts: view('boundary-counts', 'uint32', 64)`,
        '}'
      ]
    }),
    preview: {kind: 'points', seed: 43, caption: 'Points land in zone cells and are counted.'},
    related: ['polygon-rasterization', 'raster-zonal-statistics', 'raster-sampling'],
    lensScenario: 'gpu-raster.raster-join',
    reference: 'api/gpu-raster/operations-analysis',
    maturity: 'stable'
  },
  {
    id: 'fractional-coverage',
    symbol: 'GPURasterFractionalCoverage',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Fractional coverage',
    summary:
      'Exact fraction of each pixel covered by each polygon, as compact (zone, cell, fraction) tuples.',
    explanation:
      'Best when zones are small relative to pixels and center sampling would misjudge coverage. Triangles are clipped exactly against pixels; the tuples feed the fractional statistics.',
    dataTypes: {input: ['polygons', 'raster'], output: ['table']},
    useCases: ['relate', 'measure'],
    domains: ['remote-sensing', 'cartography'],
    params: [
      makeParam('grid', 'GPURasterMetadata', 'Pixel grid.', {required: true}),
      makeParam(
        'zones',
        'GPUPolygonGeometryFields',
        'Polygon fields: positions and three offset views.',
        {required: true}
      ),
      makeParam(
        'parameters',
        'GraphDataView<"float32">',
        'Georeference from getGPURasterFractionalCoverageParameterValues.',
        {
          required: true
        }
      ),
      makeParam('output', '{zoneIds}', 'zoneIds, cellIds, fractions, status, zoneValidity.', {
        required: true
      })
    ],
    outputs: [
      makeOutput('zoneIds', UINT, 'Zone of each tuple.'),
      makeOutput('cellIds', UINT, 'Cell of each tuple.'),
      makeOutput('fractions', FLOAT, 'Covered fraction of the cell, in (0, 1].'),
      makeOutput('status', '{count, overflow}', 'count, requiredCount and overflow words.'),
      makeOutput('zoneValidity', UINT, '1 where the zone triangulated cleanly.')
    ],
    example: makeExample({
      symbols: ['GPURasterFractionalCoverage', 'makeGPURasterMetadata'],
      setup: [
        'const grid = makeGPURasterMetadata({width: 64, height: 64, cellSize: 10});',
        'const capacity = 1 << 16; // tuple capacity',
        '// `zones`: {positions, featureOffsets, polygonOffsets, ringOffsets} graph views.'
      ],
      constructorSymbol: 'GPURasterFractionalCoverage',
      props: [
        'grid,',
        'zones,',
        'parameters, // packed with getGPURasterFractionalCoverageParameterValues(grid)',
        'output: {',
        `  zoneIds: view('zone-ids', 'uint32', capacity),`,
        `  cellIds: view('cell-ids', 'uint32', capacity),`,
        `  fractions: view('fractions', 'float32', capacity),`,
        `  status: {count: view('count', 'uint32', 1), requiredCount: view('required', 'uint32', 1), overflow: view('overflow', 'uint32', 1)},`,
        `  zoneValidity: view('zone-valid', 'uint32', 8)`,
        '}'
      ]
    }),
    preview: {kind: 'polygon-overlay', seed: 44, caption: 'Edge pixels carry partial coverage.'},
    related: [
      'fractional-zonal-statistics',
      'fractional-zonal-distribution',
      'fractional-category-composition'
    ],
    lensScenario: 'gpu-raster.raster-fractional-coverage',
    reference: 'api/gpu-raster/expansion',
    maturity: 'stable'
  },
  {
    id: 'fractional-zonal-statistics',
    symbol: 'GPURasterFractionalZonalStatistics',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Fractional zonal statistics',
    summary:
      'Area-weighted zone totals and means that respect partial pixel coverage and missing data.',
    explanation:
      'Best after `GPURasterFractionalCoverage` for exact zonal numbers. `quantity` says whether pixel values are totals, intensities or densities.',
    dataTypes: {input: ['raster', 'table'], output: ['table']},
    useCases: ['summarize'],
    domains: ['remote-sensing', 'demographics'],
    params: [
      makeParam('grid', 'GPURasterMetadata', 'Pixel grid.', {required: true}),
      makeParam('input', 'GPURasterBufferBand', 'Band to aggregate.', {required: true}),
      makeParam('zoneCount', 'number', 'Number of zones.', {required: true}),
      makeParam(
        'coverage',
        'Record<string, GraphDataView>',
        'Output tuples of GPURasterFractionalCoverage.',
        {
          required: true
        }
      ),
      makeParam('quantity', '"extensive" | "intensive" | "density"', 'Meaning of pixel values.', {
        required: true
      }),
      makeParam('output', '{totals}', 'totals, mean, coveredArea, validArea, validity.', {
        required: true
      })
    ],
    outputs: [
      makeOutput('totals', FLOAT, 'Area-weighted total per zone.'),
      makeOutput('mean', FLOAT, 'Area-weighted mean per zone.'),
      makeOutput('coveredArea', FLOAT, 'Covered area per zone.'),
      makeOutput('validArea', FLOAT, 'Area with valid data per zone.'),
      makeOutput('validity', UINT, '1 where the zone has a usable result.')
    ],
    example: makeExample({
      symbols: ['GPURasterFractionalZonalStatistics', 'makeGPURasterBand'],
      setup: [
        '// `grid`, and `coverage` from GPURasterFractionalCoverage in this graph.',
        `const input = makeGPURasterBand(view('population', 'float32', grid.width * grid.height), grid);`
      ],
      constructorSymbol: 'GPURasterFractionalZonalStatistics',
      props: [
        'grid,',
        'input,',
        'zoneCount: 8,',
        'coverage,',
        `quantity: 'extensive',`,
        'output: {',
        `  totals: view('totals', 'float32', 8), mean: view('means', 'float32', 8),`,
        `  coveredArea: view('covered', 'float32', 8), validArea: view('valid-area', 'float32', 8),`,
        `  validity: view('validity', 'uint32', 8)`,
        '}'
      ]
    }),
    preview: {
      kind: 'polygon-overlay',
      seed: 45,
      caption: 'Partial pixels count by their covered area.'
    },
    related: ['fractional-coverage', 'raster-zonal-statistics', 'fractional-zonal-distribution'],
    lensScenario: 'gpu-raster.raster-fractional-zonal-statistics',
    reference: 'api/gpu-raster/expansion',
    maturity: 'stable'
  },
  {
    id: 'fractional-zonal-distribution',
    symbol: 'GPURasterFractionalZonalDistribution',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Fractional zonal distribution',
    summary: 'Coverage-weighted mean, variance, effective sample size and quantiles per zone.',
    explanation:
      'Best when you need the shape of values inside a zone, not just a mean. `probabilities` selects the quantiles; `observationWeights` adds per-pixel weights.',
    dataTypes: {input: ['raster', 'table'], output: ['table']},
    useCases: ['summarize', 'measure'],
    domains: ['remote-sensing', 'spatial-statistics'],
    params: [
      makeParam('grid', 'GPURasterMetadata', 'Pixel grid.', {required: true}),
      makeParam('input', 'GPURasterBufferBand', 'Calibrated band to summarize.', {required: true}),
      makeParam('zoneCount', 'number', 'Number of zones.', {required: true}),
      makeParam('coverage', '{zoneIds}', 'Output tuples of GPURasterFractionalCoverage.', {
        required: true
      }),
      makeParam('probabilities', FLOAT, 'Quantile probabilities in [0, 1].', {required: true}),
      makeParam('observationWeights', FLOAT, 'Optional per-pixel weights.'),
      makeParam('quantileMethod', '"exactextract" | "inverse-cdf"', 'Quantile definition.'),
      makeParam('output', 'GPURasterFractionalZonalDistributionOutput', 'Moments and quantiles.', {
        required: true
      })
    ],
    outputs: [
      makeOutput('mean', FLOAT, 'Weighted mean per zone.'),
      makeOutput('populationVariance', FLOAT, 'Weighted population variance per zone.'),
      makeOutput('sampleVariance', FLOAT, 'Weighted sample variance per zone.'),
      makeOutput('effectiveSampleSizes', FLOAT, 'Kish effective sample size.'),
      makeOutput('quantiles', FLOAT, 'Requested quantiles per zone.'),
      makeOutput('quantileValidity', FLOAT, 'Flag per requested quantile.'),
      {
        name: 'weightSum',
        type: 'GraphDataView<"float32">',
        description: 'Sum of fractional weights per zone.'
      },
      {
        name: 'squaredWeightSum, coveredArea, validArea, validity, status',
        type: 'mixed views',
        description: 'Further result fields; see the reference.'
      }
    ],
    example: makeExample({
      symbols: ['GPURasterFractionalZonalDistribution'],
      setup: [
        '// `grid`, `input` (a GPURasterBufferBand), `coverage`, `probabilities` (0.1, 0.5, 0.9),',
        '// and `output` (mean, sampleVariance, populationVariance, quantiles, ...) are created as in the other fractional ops.'
      ],
      constructorSymbol: 'GPURasterFractionalZonalDistribution',
      props: [
        'grid,',
        'input,',
        'zoneCount: 8,',
        'coverage,',
        'probabilities,',
        `quantileMethod: 'inverse-cdf',`,
        'output'
      ]
    }),
    preview: {kind: 'histogram', seed: 46, caption: 'Quantiles of values inside each zone.'},
    related: [
      'fractional-zonal-statistics',
      'fractional-category-composition',
      'fractional-coverage'
    ],
    lensScenario: 'gpu-raster.raster-fractional-zonal-distribution',
    reference: 'api/gpu-raster/fractional-zonal-distribution',
    maturity: 'stable'
  },
  {
    id: 'fractional-category-composition',
    symbol: 'GPURasterFractionalCategoricalStatistics',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Fractional category composition',
    summary:
      'Area and proportion of each land-cover class per zone, with majority and minority class.',
    explanation:
      'Answers "how much of this parcel is forest?" from a classified raster using fractional pixel coverage. A sorted dictionary supports sparse zone IDs, including numeric IDs assigned to string labels.',
    dataTypes: {input: ['raster', 'polygons'], output: ['table']},
    useCases: ['summarize'],
    domains: ['ecology', 'remote-sensing', 'urban'],
    params: [
      makeParam('grid', 'GPURasterMetadata', 'Pixel grid.', {required: true}),
      makeParam('input', 'GPURasterBufferBand<"uint32">', 'Classified raster of category codes.', {
        required: true
      }),
      makeParam('zoneCount', 'number', 'Number of zones.', {required: true}),
      makeParam('zoneDictionary', UINT, 'Packed sorted source IDs, one per zone.'),
      makeParam('categoryCapacity', 'number', 'Largest category code plus one.', {required: true}),
      makeParam('coverage', '{zoneIds}', 'Output tuples of GPURasterFractionalCoverage.', {
        required: true
      }),
      makeParam('output', '{coverageSums}', 'Class areas, proportions, majority, minority.', {
        required: true
      })
    ],
    outputs: [
      makeOutput('classAreas', FLOAT, 'Area per zone and class.'),
      makeOutput('proportions', FLOAT, 'Share of valid area per zone and class.'),
      makeOutput('majority', UINT, 'Most frequent class per zone.'),
      makeOutput('minority', UINT, 'Least frequent class per zone.'),
      makeOutput('coveredArea', FLOAT, 'Covered area per zone.'),
      makeOutput('validArea', FLOAT, 'Valid-data area per zone.'),
      makeOutput('missingArea', FLOAT, 'Missing-data area per zone.'),
      {
        name: 'coverageSums, validity, sourceZoneIds, denseZoneRows, status.invalidCount',
        type: 'mixed views',
        description: 'Coverage, validity and dictionary-mode mapping and error count.'
      }
    ],
    example: makeExample({
      symbols: ['GPURasterFractionalCategoricalStatistics'],
      setup: [
        '// `grid`, `landCover` (GPURasterBufferBand<"uint32">), `coverage` from',
        '// GPURasterFractionalCoverage, and the output views are created in this graph.'
      ],
      constructorSymbol: 'GPURasterFractionalCategoricalStatistics',
      props: [
        'grid,',
        'input: landCover,',
        'zoneCount: 8,',
        'categoryCapacity: 16,',
        'coverage,',
        'output'
      ]
    }),
    preview: {kind: 'histogram', seed: 47, caption: 'Class shares inside each zone.'},
    related: ['fractional-coverage', 'fractional-zonal-distribution', 'patch-metrics'],
    lensScenario: 'gpu-raster.raster-fractional-categorical-statistics',
    reference: 'api/gpu-raster/fractional-categorical-statistics',
    maturity: 'stable'
  },

  // Sampling and display ----------------------------------------------------------------------
  {
    id: 'raster-sampling',
    symbol: 'GPURasterSampling',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Raster sampling',
    summary: 'Extracts raster values at points with nearest, bilinear or bicubic interpolation.',
    explanation:
      'Attaches elevation, temperature or land cover to point features. Method and nodata policy are per-frame parameters.',
    dataTypes: {input: ['raster', 'points'], output: ['table']},
    useCases: ['interpolate', 'relate'],
    domains: ['remote-sensing', 'data-engineering'],
    params: [
      makeParam('grid', 'GPURasterMetadata', 'Grid of the raster.', {required: true}),
      makeParam('values', FLOAT, 'Raster values, row-major.', {required: true}),
      makeParam('positions', 'GraphDataView<"float32x2">', 'Sample positions in world units.', {
        required: true
      }),
      makeParam('mask', UINT, 'Optional input row filter; zero marks no-data.'),
      makeParam('noDataValue', 'number', 'Raster value treated as nodata.'),
      makeParam('pointCount', UINT, 'One-row count of points to sample.'),
      makeParam('parameters', FLOAT, 'Packed method, nodata policy and origin.', {required: true}),
      makeParam('output', 'GPURasterSamplingOutput', 'Sampled values.', {required: true})
    ],
    outputs: [
      makeOutput('values', FLOAT, 'One sampled value per point.'),
      makeOutput('validity', UINT, '1 where the sample was valid (optional).')
    ],
    example: makeExample({
      symbols: [
        'getGPURasterSamplingParameterValues',
        'GPURasterSampling',
        'makeGPURasterMetadata'
      ],
      parameters: {
        format: 'float32',
        values: `getGPURasterSamplingParameterValues({method: 'bilinear'}, grid)`
      },
      setup: [
        GRID_LINE,
        '// `elevation` and `positions` are graph views (one row per pixel and per point).'
      ],
      constructorSymbol: 'GPURasterSampling',
      props: [
        'grid,',
        'values: elevation,',
        'positions,',
        `output: {values: view('sampled', 'float32', positions.length)}`
      ]
    }),
    preview: {kind: 'points', seed: 51, caption: 'Points read the surface beneath them.'},
    related: ['raster-profile', 'raster-join', 'fill-nodata'],
    lensScenario: 'gpu-raster.raster-sampling',
    reference: 'api/gpu-raster/operations-analysis',
    maturity: 'stable'
  },
  {
    id: 'raster-profile',
    symbol: 'GPURasterProfile',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Raster profile',
    summary: 'Elevation profiles: samples a raster along polylines at a per-frame spacing.',
    explanation:
      'Best for cross sections, line-of-travel elevation and transect sampling. Spacing is a parameter, so zooming a profile is a buffer write.',
    dataTypes: {input: ['raster', 'lines'], output: ['table']},
    useCases: ['measure', 'interpolate'],
    domains: ['hydrology', 'transport', 'three-d'],
    params: [
      makeParam('grid', 'GPURasterMetadata', 'Grid of the raster.', {required: true}),
      makeParam('values', FLOAT, 'Raster values, row-major.', {required: true}),
      makeParam('positions', 'GraphDataView<"float32x2">', 'Polyline vertices.', {required: true}),
      makeParam('lineOffsets', UINT, 'Line to vertex offsets with a terminal entry.', {
        required: true
      }),
      makeParam('sampleCapacity', 'number', 'Maximum samples written.'),
      makeParam('mask', UINT, 'Optional input row filter; zero marks no-data.'),
      makeParam('parameters', FLOAT, 'Packed spacing, method and origin.', {required: true}),
      makeParam('output', 'GPURasterProfileOutput', 'Samples and overflow status.', {
        required: true
      })
    ],
    outputs: [
      makeOutput('sampleValues', FLOAT, 'Raster value at each sample.'),
      makeOutput('sampleDistances', FLOAT, 'Distance along the line (optional).'),
      makeOutput('samplePositions', 'GraphDataView<"float32x2">', 'Sample locations (optional).'),
      makeOutput('status', '{count, overflow}', 'Count and overflow words.')
    ],
    example: makeExample({
      symbols: ['getGPURasterProfileParameterValues', 'GPURasterProfile', 'makeGPURasterMetadata'],
      parameters: {
        format: 'float32',
        values: `getGPURasterProfileParameterValues({spacing: 30, method: 'bilinear'}, grid)`
      },
      setup: [GRID_LINE, '// `elevation`, `positions`, `lineOffsets` are graph views.'],
      constructorSymbol: 'GPURasterProfile',
      props: [
        'grid,',
        'values: elevation,',
        'positions,',
        'lineOffsets,',
        'sampleCapacity: 4096,',
        'output: {',
        `  sampleValues: view('profile', 'float32', 4096),`,
        `  status: {count: view('count', 'uint32', 1), overflow: view('overflow', 'uint32', 1)}`,
        '}'
      ]
    }),
    preview: {kind: 'lines', seed: 52, caption: 'Elevation along a path.'},
    related: ['raster-sampling', 'walking-cost', 'extrema-pyramid'],
    lensScenario: 'gpu-raster.raster-profile',
    reference: 'api/gpu-raster/operations-analysis',
    maturity: 'stable'
  },
  {
    id: 'contrast-stretch',
    symbol: 'GPURasterStretch',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Contrast stretch',
    summary:
      'Linear, percentile or histogram-equalized stretch with a colormap lookup and statistics.',
    explanation:
      'Makes imagery readable: pick a mode, a domain and a gamma, then get display values and colors. Statistics come from the GPU with integer atomics.',
    dataTypes: {input: ['raster'], output: ['raster']},
    useCases: ['classify'],
    domains: ['remote-sensing', 'cartography'],
    params: [
      makeParam('values', FLOAT, 'Raster to stretch.', {required: true}),
      makeParam('grid', 'GPURasterMetadata', 'Grid of the raster.', {required: true}),
      makeParam('mask', UINT, 'Optional input row filter; zero marks no-data.'),
      makeParam('regionMask', UINT, 'Limit statistics to masked cells.'),
      makeParam('palette', UINT, 'Packed colors for the colormap lookup.'),
      makeParam('binCount', 'number', 'Histogram bins.'),
      makeParam('parameters', FLOAT, 'Packed mode, domain, percentiles, gamma.', {required: true}),
      makeParam('output', 'GPURasterStretchOutput', 'Requested display outputs.', {required: true})
    ],
    outputs: [
      makeOutput('stretched', FLOAT, 'Stretched value in [0, 1] per cell (optional).'),
      makeOutput('colors', UINT, 'Packed color per cell from the palette (optional).'),
      makeOutput('histogram', UINT, 'Histogram counts.'),
      makeOutput('statistics', UINT, 'Summary row.')
    ],
    example: makeExample({
      symbols: ['getGPURasterStretchParameterValues', 'GPURasterStretch', 'makeGPURasterMetadata'],
      parameters: {
        format: 'float32',
        values: `getGPURasterStretchParameterValues({mode: 'percentile', percentiles: [2, 98], gamma: 1.2})`
      },
      setup: [
        GRID_LINE,
        PIXEL_COUNT_LINE,
        '// `reflectance` is a float32 graph view with one row per pixel.'
      ],
      constructorSymbol: 'GPURasterStretch',
      props: [
        'values: reflectance,',
        'grid,',
        `output: {stretched: view('stretched', 'float32', n), statistics: view('stats', 'float32', 8)}`
      ]
    }),
    preview: {kind: 'histogram', seed: 53, caption: 'Percentiles pull detail out of a dull band.'},
    related: ['raster-arithmetic', 'raster-reclassify', 'rank-filter'],
    lensScenario: 'gpu-raster.raster-stretch',
    reference: 'api/gpu-raster/operations-analysis',
    maturity: 'stable'
  },

  // Neighborhood and morphology ---------------------------------------------------------------
  {
    id: 'raster-diffusion',
    symbol: 'GPURasterDiffusion',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Raster diffusion',
    summary: 'Advances a raster field by diffusion with optional sources and sinks.',
    explanation:
      'Model how heat or concentration spreads on a square grid. Use explicit time steps within the stability limit or a bounded implicit solve. Choose zero-flux edges or pin them to a fixed value.',
    interpretation: {
      summary:
        'Read the evolved field from the state band and check convergence separately from Neumann mass balance.',
      cautions: [
        {
          text: 'Explicit FTCS caps the Courant number at 0.25 and needs seven storage-buffer bindings per shader stage, or eight with state validity and both optional bands. Implicit Jacobi caps the Courant number at 65,536 and needs eight bindings.'
        },
        {
          text: 'Each graph contribution supports up to 1,024 steps and 512 Jacobi updates per step within a 32,768-node budget. Packed indexing caps the grid at 1,073,741,823 cells, subject to device limits. Face weights need 16 bytes per cell in a single binding.'
        },
        {
          text: 'A positive face weight that rounds to zero after implicit diagonal scaling invalidates the step. An implicit step that exhausts its update budget can publish an iterate above tolerance.'
        }
      ]
    },
    dataTypes: {input: ['raster'], output: ['raster']},
    useCases: ['simulate', 'model'],
    domains: ['ecology', 'hydrology'],
    params: [
      makeParam('grid', 'GPURasterMetadata', 'Planar grid with axis-aligned square cells.', {
        required: true
      }),
      makeParam('state', 'GPURasterBufferBand<"float32">', 'Imported field updated in place.', {
        required: true
      }),
      makeParam('parameters', FLOAT, 'Packed timeStep, uniformDiffusivity and solver controls.', {
        required: true
      }),
      makeParam('maximumTimeStep', 'number', 'Upper bound on the live time increment.', {
        required: true
      }),
      makeParam('maximumDiffusivity', 'number', 'Upper bound on the live diffusivity.', {
        required: true
      }),
      makeParam('stepCount', 'number', 'Number of time steps per submission.', {required: true}),
      makeParam('method', 'GPURasterDiffusionMethod', 'Explicit FTCS or implicit backward Euler.', {
        default: 'explicit'
      }),
      makeParam('boundary', 'GPURasterDiffusionBoundary', 'Zero flux or fixed outer cells.', {
        default: 'neumann'
      })
    ],
    outputs: [
      makeOutput(
        'alternate',
        FLOAT,
        'Scratch state. Read the evolved field from state.storage.values.'
      ),
      makeOutput('massBalance', FLOAT, 'Optional Neumann masses and the balance error.'),
      makeOutput('status', 'GPURasterDiffusionStatus', 'Convergence and optional diagnostic views.')
    ],
    example: [
      "import {Buffer} from '@luma.gl/core';",
      "import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';",
      "import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';",
      `import {GPURasterDiffusion, getGPURasterDiffusionParameterValues, makeGPURasterBand, makeGPURasterMetadata} from '${IMPORT_PATH}';`,
      '',
      'const graph = new GPUCommandGraph(device);',
      'const grid = makeGPURasterMetadata({width: 49, height: 49});',
      'const initial = new Float32Array(grid.width * grid.height);',
      'initial[1200] = 1;',
      'const usage = Buffer.STORAGE | Buffer.COPY_DST | Buffer.COPY_SRC;',
      'const buffer = device.createBuffer({data: initial, usage});',
      "const handle = graph.importBuffer({id: 'state', byteLength: buffer.byteLength, usage}, buffer);",
      "const state = makeGPURasterBand(graph.createDataView(handle, {format: 'float32', length: initial.length}), grid);",
      'const values = getGPURasterDiffusionParameterValues({timeStep: 0.2, uniformDiffusivity: 1});',
      "const parameters = new GPUParameterBuffer(device, {id: 'controls', format: 'float32', length: values.length});",
      'graph.add(new GPURasterDiffusion({',
      '  grid, state, parameters: parameters.importToGraph(graph),',
      '  maximumTimeStep: 0.25, maximumDiffusivity: 1, stepCount: 20,',
      "  output: {alternate: createTransientView(graph, 'alternate', 'float32', initial.length),",
      "    status: {converged: createTransientView(graph, 'converged', 'uint32', 1)}}",
      '}));',
      'const compiled = await graph.compileAsync();',
      'parameters.write(values);',
      'compiled.encode(device.commandEncoder, {parameters: undefined});',
      'device.submit();'
    ].join('\n'),
    preview: {kind: 'raster', caption: 'A Gaussian pulse spreads over 20 time steps.'},
    related: ['rank-filter', 'signed-distance-field'],
    reference: 'api/gpu-raster/raster-diffusion',
    maturity: 'experimental'
  },
  {
    id: 'acoustic-wave',
    symbol: 'GPUAcousticWaveField',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Acoustic wave propagation',
    summary:
      'Simulates how pressure waves travel, reflect and attenuate across a sound-speed raster.',
    explanation:
      'Model sound in a planar, constant-density medium with variable wave speed and optional rigid walls. Widen the boundary sponge to reduce reflections. Sample pressure at receiver cells to follow arrivals over time.',
    dataTypes: {input: ['raster', 'points', 'time-series'], output: ['raster', 'time-series']},
    useCases: ['simulate', 'model'],
    domains: ['ecology', 'urban'],
    params: [
      makeParam('grid', 'GPURasterMetadata', 'Orthogonal planar reference raster.', {
        required: true
      }),
      makeParam(
        'soundSpeed',
        'GPURasterBufferBand<"float32">',
        'Calibrated propagation speed band.',
        {
          required: true
        }
      ),
      makeParam('timeStep', 'number', 'Fixed time increment in seconds, within the CFL limit.', {
        required: true
      }),
      makeParam('stepCount', 'number', 'Physical time steps requested per submission.', {
        required: true
      }),
      makeParam('maximumFrequency', 'number', 'Highest modeled frequency in Hz.', {required: true}),
      makeParam('parameters', FLOAT, 'Packed active grid metrics and spongeWidth in cells.', {
        required: true
      }),
      makeParam(
        'state',
        'GPUAcousticWaveFieldState',
        'Persistent face velocity and elapsed-step views.',
        {
          required: true
        }
      ),
      makeParam(
        'output',
        'GPUAcousticWaveFieldOutput',
        'Pressure, peak, validity and status views.',
        {
          required: true
        }
      )
    ],
    moreRequired: ['minimumSoundSpeed', 'maximumSoundSpeed'],
    outputs: [
      makeOutput('pressure', FLOAT, 'Persistent cell-center pressure, updated in place.'),
      makeOutput(
        'peakPressure',
        FLOAT,
        'Peak absolute pressure across accepted steps and the start state.'
      ),
      makeOutput('validity', UINT, 'One for open cells after initial validation succeeds.'),
      makeOutput(
        'receivers',
        'GPUAcousticWaveFieldOutput["receivers"]',
        'Optional step-major records of post-step pressure.'
      ),
      makeOutput(
        'status',
        'GPUAcousticWaveFieldStatus',
        'Committed step count and stopping diagnostics.'
      )
    ],
    example: [
      "import {Buffer} from '@luma.gl/core';",
      "import {GPUCommandGraph, createTransientView} from '@luma.gl/graph/gpu-core';",
      `import {GPUAcousticWaveField, getGPUAcousticWaveFieldParameterValues, makeGPURasterBand, makeGPURasterMetadata} from '${IMPORT_PATH}';`,
      'const graph = new GPUCommandGraph(device);',
      'const grid = makeGPURasterMetadata({width: 64, height: 48, cellSize: 1});',
      PIXEL_COUNT_LINE,
      "const importView = <Format extends 'float32' | 'float32x2' | 'uint32'>(id: string, format: Format, data: Float32Array | Uint32Array) => {",
      '  const usage = Buffer.STORAGE | Buffer.COPY_SRC | Buffer.COPY_DST;',
      '  const buffer = device.createBuffer({data, usage});',
      '  const handle = graph.importBuffer({id, usage, byteLength: data.byteLength}, buffer);',
      "  return graph.createDataView(handle, {format, length: data.length / (format === 'float32x2' ? 2 : 1)});",
      '};',
      'const settings = {timeStep: 0.5, minimumSoundSpeed: 1, maximumSoundSpeed: 1, maximumFrequency: 0.05};',
      'const initial = Float32Array.from({length: n}, (_, cell) =>',
      '  Math.exp(-((cell % grid.width - 20) ** 2 + (Math.floor(cell / grid.width) - 24) ** 2) / 128));',
      "const pressure = importView('pressure', 'float32', initial);",
      "const soundSpeed = makeGPURasterBand(importView('sound-speed', 'float32', new Float32Array(n).fill(1)), grid);",
      "const parameters = importView('parameters', 'float32', getGPUAcousticWaveFieldParameterValues(settings, grid, {spongeWidth: 6}));",
      "const statusView = (id: string) => createTransientView(graph, id, 'uint32', 1);",
      'graph.add(new GPUAcousticWaveField({...settings, grid, soundSpeed, parameters, stepCount: 40,',
      "  state: {particleVelocity: importView('velocity', 'float32x2', new Float32Array(2 * n)), elapsedStepCount: importView('elapsed', 'uint32', new Uint32Array(1))},",
      "  output: {pressure, peakPressure: createTransientView(graph, 'peak', 'float32', n), validity: createTransientView(graph, 'validity', 'uint32', n),",
      "    status: {stepCount: statusView('steps'), invalidCount: statusView('invalid'), complete: statusView('complete'), approximation: statusView('approximate'),",
      "      propagationLimitReached: statusView('propagation-limit'), cursorLimitReached: statusView('cursor-limit'), numericalFailure: statusView('numerical-failure')}}",
      '}));'
    ].join('\n'),
    preview: {
      kind: 'raster',
      caption: 'A pressure pulse crosses a boundary between two sound speeds.'
    },
    related: ['raster-diffusion', 'terrain-noise-propagation'],
    reference: 'api/gpu-raster/acoustic-wave-field',
    maturity: 'experimental'
  },
  {
    id: 'raster-spectral-poisson',
    symbol: 'GPURasterSpectralPoisson',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Spectral raster Poisson solve',
    summary: 'Solves Poisson and screened Poisson equations on a complete planar raster.',
    explanation:
      'Recover a steady potential from a raster of sources and sinks. Choose periodic wrapping, zero flux at the edges, or zero potential on the outer cell faces. Increasing `alpha` weakens the response to the same forcing.',
    dataTypes: {input: ['raster'], output: ['raster']},
    useCases: ['model', 'simulate'],
    domains: ['hydrology'],
    params: [
      makeParam('grid', 'GPURasterMetadata', 'Orthogonal planar grid with power-of-two axes.', {
        required: true
      }),
      makeParam('input', 'GPURasterBufferBand<"float32">', 'Complete packed forcing band.', {
        required: true
      }),
      makeParam('boundary', 'GPURasterSpectralPoissonBoundary', 'Periodic, Neumann or Dirichlet.', {
        required: true
      }),
      makeParam('parameters', FLOAT, 'Packed screening strength alpha.', {required: true}),
      makeParam(
        'output',
        'GPURasterSpectralPoissonOutput',
        'Caller-owned result and diagnostics.',
        {
          required: true
        }
      )
    ],
    outputs: [
      makeOutput('values', FLOAT, 'One solution value per cell, in input affine order.'),
      makeOutput('validity', UINT, 'One for every cell on success, otherwise zero.'),
      makeOutput('removedMean', `${FLOAT} | undefined`, 'Optional projected forcing mean.'),
      makeOutput(
        'status',
        'GPUInvalidStatusPort & GPUCompletenessStatusPort',
        'Optional invalid input count and completion views.'
      )
    ],
    example: [
      "import {Buffer} from '@luma.gl/core';",
      "import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';",
      "import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';",
      `import {GPURasterSpectralPoisson, getGPURasterSpectralPoissonParameterValues, makeGPURasterBand, makeGPURasterMetadata} from '${IMPORT_PATH}';`,
      '',
      'const graph = new GPUCommandGraph(device);',
      'const grid = makeGPURasterMetadata({width: 64, height: 32, cellSize: 1});',
      PIXEL_COUNT_LINE,
      'const forcing = new Float32Array(n);',
      'forcing[512] = 1; forcing[544] = -1;',
      'const usage = Buffer.STORAGE | Buffer.COPY_DST;',
      'const buffer = device.createBuffer({data: forcing, usage});',
      "const handle = graph.importBuffer({id: 'forcing', byteLength: buffer.byteLength, usage}, buffer);",
      "const input = makeGPURasterBand(graph.createDataView(handle, {format: 'float32', length: n}), grid);",
      'const packed = getGPURasterSpectralPoissonParameterValues({alpha: 0.25});',
      "const controls = new GPUParameterBuffer(device, {id: 'alpha', format: 'float32', length: packed.length, values: packed});",
      'graph.add(new GPURasterSpectralPoisson({',
      "  grid, input, boundary: 'neumann', parameters: controls.importToGraph(graph),",
      "  output: {values: createTransientView(graph, 'solution', 'float32', n),",
      "    validity: createTransientView(graph, 'validity', 'uint32', n)}",
      '}));',
      'const compiled = await graph.compileAsync();',
      'compiled.encode(device.commandEncoder, {parameters: undefined});',
      'device.submit();'
    ].join('\n'),
    preview: {
      kind: 'raster',
      caption: 'Screening weakens the response to the same synthetic forcing.'
    },
    related: ['raster-diffusion', 'reaction-diffusion'],
    reference: 'api/gpu-raster/spectral-poisson',
    maturity: 'experimental'
  },
  {
    id: 'raster-terrain-wind',
    symbol: 'GPURasterTerrainWind',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Terrain wind projection',
    summary: 'Adjusts depth-integrated wind flux over terrain on a periodic metric grid.',
    explanation:
      'Set a flat upper surface above the DEM and supply ambient horizontal wind. A spectral projection reduces the discrete divergence of the face fluxes. Use the signed discharges to drive conservative tracer transport.',
    interpretation: {
      summary:
        'Use the cell velocities for display and the face discharges for transport. Require complete status before using either.',
      cautions: [
        {
          text: 'Both axes wrap and must be powers of two from 2 to 2048, subject to device limits. Affine axes must be orthogonal and spaced 2^-20 to 2^20 ground metres apart. Use a local metre grid or a metric CRS.'
        },
        {
          text: 'Depth must be 2^-30 to 2^30 m. Raw elevation, scale, offset, upper surface elevation and each ambient velocity component have an absolute limit of 2^30. The solved potential is bounded by ±2^70 m³/s.'
        },
        {
          text: 'The periodic Poisson solve limits each FFT input to a spread of 174 binary exponent steps and the nonconstant divisor ratio to 2^22. The device must support eight storage buffers per shader stage.'
        },
        {
          text: 'Every cell’s rounded discharge residual per unit area must be within 1e-6 m/s plus 2^-16 times the larger local absolute face sum per unit area before and after projection. An incomplete frame clears validity and publishes NaN for depth, velocity and discharge.'
        }
      ]
    },
    dataTypes: {input: ['raster'], output: ['raster', 'table']},
    useCases: ['model', 'simulate'],
    domains: ['hydrology', 'ecology'],
    params: [
      makeParam('grid', 'GPURasterMetadata', 'Orthogonal metric raster with periodic axes.', {
        required: true
      }),
      makeParam('cellSizeMode', '"uniform"', 'Uniform metric spacing along each affine axis.', {
        default: 'uniform'
      }),
      makeParam(
        'elevation',
        'GPURasterBufferBand<"float32">',
        'Calibrated DEM with optional mask and raw no-data sentinel.',
        {required: true}
      ),
      makeParam(
        'velocity',
        'GraphDataView<"float32x2">',
        'Cell-centered ambient world x/y wind in m/s.',
        {required: true}
      ),
      makeParam('parameters', FLOAT, 'Packed upper surface elevation in metres in the DEM datum.', {
        required: true
      }),
      makeParam(
        'output',
        'GPURasterTerrainWindOutput',
        'Distinct caller-owned cell, face and status destinations.',
        {
          required: true
        }
      )
    ],
    outputs: [
      makeOutput('depth', FLOAT, 'Layer thickness in metres per cell.'),
      makeOutput(
        'velocity',
        'GraphDataView<"float32x2">',
        'Projected world x/y wind in m/s per cell.'
      ),
      makeOutput(
        'faceDischargeX',
        FLOAT,
        'Signed column-normal discharge in m³/s, (width + 1) × height.'
      ),
      makeOutput(
        'faceDischargeY',
        FLOAT,
        'Signed row-normal discharge in m³/s, width × (height + 1).'
      ),
      makeOutput('validity', UINT, 'One per cell on complete frames, otherwise zero.'),
      makeOutput(
        'status',
        'GPURasterTerrainWindStatus',
        'One uint32 word each for complete and invalidCount.'
      )
    ],
    example: [
      "import {Buffer} from '@luma.gl/core';",
      "import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';",
      "import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';",
      `import {GPURasterTerrainWind, getGPURasterTerrainWindParameterValues, makeGPURasterBand, makeGPURasterMetadata} from '${IMPORT_PATH}';`,
      'const graph = new GPUCommandGraph(device);',
      'const grid = makeGPURasterMetadata({width: 4, height: 2, cellSize: [2, 3]});',
      "const upload = <Format extends 'float32' | 'float32x2'>(id: string, format: Format, data: Float32Array) => {",
      '  const usage = Buffer.STORAGE | Buffer.COPY_DST;',
      '  const buffer = device.createBuffer({data, usage});',
      '  const handle = graph.importBuffer({id, byteLength: buffer.byteLength, usage}, buffer);',
      '  return graph.createDataView(handle, {format, length: grid.width * grid.height});',
      '};',
      "const elevation = makeGPURasterBand(upload('dem', 'float32', Float32Array.of(1, 2, 3, 2, 1, 1, 2, 1)), grid);",
      "const velocity = upload('wind', 'float32x2', Float32Array.of(2, 0, 2, 0, 2, 0, 2, 0, 2, 0, 2, 0, 2, 0, 2, 0));",
      'const values = getGPURasterTerrainWindParameterValues({upperSurfaceElevation: 6});',
      "const controls = new GPUParameterBuffer(device, {id: 'upper-surface', format: 'float32', length: values.length, values});",
      'graph.add(new GPURasterTerrainWind({grid, elevation, velocity, parameters: controls.importToGraph(graph), output: {',
      "  depth: createTransientView(graph, 'depth', 'float32', 8), velocity: createTransientView(graph, 'velocity', 'float32x2', 8),",
      "  faceDischargeX: createTransientView(graph, 'column-discharge', 'float32', 10),",
      "  faceDischargeY: createTransientView(graph, 'row-discharge', 'float32', 12),",
      "  validity: createTransientView(graph, 'validity', 'uint32', 8),",
      "  status: {complete: createTransientView(graph, 'complete', 'uint32', 1), invalidCount: createTransientView(graph, 'invalid', 'uint32', 1)}",
      '}}));',
      'const compiled = await graph.compileAsync();',
      'compiled.encode(device.commandEncoder, {parameters: undefined}); device.submit();'
    ].join('\n'),
    preview: {
      kind: 'raster',
      caption: 'Synthetic terrain and the projected eastward face discharge.'
    },
    related: ['raster-spectral-poisson', 'raster-tracer-transport'],
    reference: 'api/gpu-raster/terrain-wind',
    maturity: 'experimental'
  },
  {
    id: 'view-factor-radiosity',
    symbol: 'GPURadiositySolve',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'View-factor radiosity',
    summary: 'Computes diffuse light exchange between facets of a stepped elevation raster.',
    explanation:
      'Estimate how much light reaches other surfaces after reflecting off the ground and walls. `GPUViewFactorHits` samples the visibility of each facet. `GPURadiositySolve` reuses those factors with different emission and reflectance.',
    dataTypes: {input: ['spatial-weights', 'table'], output: ['table']},
    useCases: ['model', 'simulate'],
    domains: ['urban'],
    params: [
      makeParam(
        'hits',
        'GPURadiosityHits',
        'Sparse view factors with a completeness certificate.',
        {
          required: true
        }
      ),
      makeParam('emission', FLOAT, 'Emitted radiosity per facet.', {required: true}),
      makeParam('reflectance', FLOAT, 'Diffuse reflectance per facet in [0, 1).', {
        required: true
      }),
      makeParam('parameters', FLOAT, 'Packed absolute residual tolerance.', {required: true}),
      makeParam('maximumIterations', 'number', 'Maximum Jacobi updates, from 0 to 128.', {
        default: '64'
      }),
      makeParam('output', 'GPURadiositySolveOutput', 'Caller-owned result and status views.', {
        required: true
      })
    ],
    outputs: [
      makeOutput('radiosity', FLOAT, 'Outgoing diffuse radiosity per facet.'),
      makeOutput('validity', UINT, 'One per usable facet result, zero otherwise.'),
      makeOutput('residual', FLOAT, 'Absolute infinity norm at the returned iterate.'),
      makeOutput(
        'status',
        'GPURadiositySolveStatus',
        'Convergence, iteration limits and input diagnostics.'
      )
    ],
    example: [
      "import type {GPUCommandGraph} from '@luma.gl/graph/gpu-core';",
      "import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';",
      `import {GPUViewFactorHits, GPURadiositySolve, getGPUViewFactorHitsParameterValues, getGPURadiositySolveParameterValues, type GPUViewFactorHitsProps, type GPURadiositySolveProps} from '${IMPORT_PATH}';`,
      '',
      'function addRadiosity(graph: GPUCommandGraph,',
      "  sampling: Omit<GPUViewFactorHitsProps, 'parameters'>,",
      "  materials: Pick<GPURadiositySolveProps, 'emission' | 'reflectance' | 'output'>) {",
      '  const hitValues = getGPUViewFactorHitsParameterValues(sampling.grid, sampling.elevation);',
      '  const tolerance = getGPURadiositySolveParameterValues(0.001);',
      '  const samplingControls = new GPUParameterBuffer(graph.device, {',
      "    id: 'view-factor-settings', format: 'uint32', length: hitValues.length, values: hitValues",
      '  });',
      '  const solveControls = new GPUParameterBuffer(graph.device, {',
      "    id: 'radiosity-tolerance', format: 'float32', length: tolerance.length, values: tolerance",
      '  });',
      '  graph.add(new GPUViewFactorHits({...sampling, parameters: samplingControls.importToGraph(graph)}));',
      '  graph.add(new GPURadiositySolve({',
      '    ...materials, hits: sampling.output, parameters: solveControls.importToGraph(graph)',
      '  }));',
      '  return {samplingControls, solveControls};',
      '}'
    ].join('\n'),
    preview: {
      kind: 'raster',
      caption: 'Move an emitter and watch reflected light spread across a synthetic canyon.',
      seed: 196
    },
    related: ['raster-spectral-poisson', 'raster-diffusion'],
    reference: 'api/gpu-raster/view-factor-radiosity',
    maturity: 'experimental'
  },
  {
    id: 'reaction-diffusion',
    symbol: 'GPUReactionDiffusion',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Gray–Scott reaction–diffusion',
    summary: 'Simulates two reacting and diffusing concentrations on a planar raster.',
    explanation:
      'Explore how a small perturbation grows into spots or connected patterns. Feed and kill rates can be uniform or come from co-registered raster bands.',
    dataTypes: {input: ['raster'], output: ['raster']},
    useCases: ['simulate', 'model'],
    domains: ['ecology'],
    params: [
      makeParam('grid', 'GPURasterMetadata', 'Planar grid with orthogonal pixel axes.', {
        required: true
      }),
      makeParam('state', 'GraphDataView<"float32x2">', 'Packed U and V, updated in place.', {
        required: true
      }),
      makeParam('parameters', FLOAT, 'Packed time step, diffusivities, rates and axis metrics.', {
        required: true
      }),
      makeParam('maximumTimeStep', 'number', 'Upper bound on the live time increment.', {
        required: true
      }),
      makeParam('maximumDiffusivity', 'number', 'Upper bound on both live diffusivities.', {
        required: true
      }),
      makeParam('stepCount', 'number', 'Number of Euler time steps per submission.', {
        required: true
      }),
      makeParam('boundary', 'GPUReactionDiffusionBoundary', 'Closed edges or periodic wrapping.', {
        default: 'no-flux'
      }),
      makeParam(
        'rateRaster',
        '{feed: GPURasterBufferBand<"float32">; kill: GPURasterBufferBand<"float32">}',
        'Float32 bands that replace both scalar rates.'
      )
    ],
    moreRequired: ['output'],
    outputs: [
      makeOutput('alternate', 'GraphDataView<"float32x2">', 'Scratch. Read the result from state.'),
      makeOutput(
        'status',
        'GPUReactionDiffusionStatus',
        'Accepted steps, invalid cells and completion.'
      )
    ],
    example: [
      "import {Buffer} from '@luma.gl/core';",
      "import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';",
      "import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';",
      `import {GPUReactionDiffusion, createGPUReactionDiffusionInitialState, getGPUReactionDiffusionParameterValues, makeGPURasterMetadata} from '${IMPORT_PATH}';`,
      '',
      'const graph = new GPUCommandGraph(device);',
      'const grid = makeGPURasterMetadata({width: 72, height: 60});',
      'const initial = createGPUReactionDiffusionInitialState(72, 60, [{column: 34, row: 30, radius: 5}, {column: 39, row: 31, radius: 5}]);',
      'const usage = Buffer.STORAGE | Buffer.COPY_DST | Buffer.COPY_SRC;',
      'const buffer = device.createBuffer({data: initial, usage});',
      "const handle = graph.importBuffer({id: 'state', byteLength: buffer.byteLength, usage}, buffer);",
      "const state = graph.createDataView(handle, {format: 'float32x2', length: initial.length / 2});",
      'const values = getGPUReactionDiffusionParameterValues({timeStep: 1, diffusionU: 0.16, diffusionV: 0.08}, grid);',
      "const parameters = new GPUParameterBuffer(device, {id: 'controls', format: 'float32', length: values.length});",
      "const status = (id: string) => createTransientView(graph, id, 'uint32', 1);",
      'graph.add(new GPUReactionDiffusion({',
      '  grid, state, parameters: parameters.importToGraph(graph),',
      "  maximumTimeStep: 1, maximumDiffusivity: 0.16, boundary: 'periodic', stepCount: 300,",
      "  output: {alternate: createTransientView(graph, 'alternate', 'float32x2', state.length),",
      "    status: {iterationCount: status('steps'), invalidCount: status('invalid'), complete: status('complete')}}",
      '}));',
      'const compiled = await graph.compileAsync();',
      'parameters.write(values);',
      'compiled.encode(device.commandEncoder, {parameters: undefined});',
      'device.submit();'
    ].join('\n'),
    preview: {kind: 'raster', caption: 'Species V forms spots from two overlapping seed disks.'},
    related: ['raster-diffusion', 'rank-filter'],
    reference: 'api/gpu-raster/operations-analysis',
    maturity: 'experimental'
  },
  {
    id: 'ensemble-kalman-filter',
    symbol: 'GPUEnsembleKalmanFilter',
    kind: 'class',
    importPath: '@luma-contributors/analysis/analysis-core',
    title: 'Ensemble Kalman filter',
    summary: 'Updates a gridded forecast ensemble with sparse point observations.',
    explanation:
      'Use global stochastic EnKF with supplied perturbations or LETKF with an inclusive radius in grid cells. Inflation scales forecast covariance. The reference implementation supports up to 64 members and 128 observations on a unit-spaced, nonperiodic grid.',
    interpretation: {
      summary:
        'The analysis ensemble conditions the forecast members on the accepted observations.',
      cautions: [
        {text: 'Each point samples one cell with independent measurement error.'},
        {text: 'LETKF can publish a finite approximate analysis at the sweep limit.'},
        {text: 'Centered differences and intermediate increments must fit float32.'}
      ]
    },
    dataTypes: {input: ['raster', 'terrain', 'table'], output: ['raster', 'terrain', 'table']},
    useCases: ['model', 'interpolate'],
    domains: ['hydrology', 'ecology'],
    params: [
      makeParam(
        'method',
        'GPUEnsembleKalmanFilterMethod',
        'Global stochastic EnKF or local LETKF.',
        {
          required: true
        }
      ),
      makeParam('width', 'number', 'Number of columns in the simulation grid.', {required: true}),
      makeParam('height', 'number', 'Number of rows in the simulation grid.', {required: true}),
      makeParam('memberCount', 'number', 'Number of members per cell, from 2 to 64.', {
        required: true
      }),
      makeParam('background', FLOAT, 'Scalar forecast values packed by cell, then member.', {
        required: true
      }),
      makeParam(
        'observations',
        'GPUEnsembleKalmanFilterObservations',
        'Cell rows, measurements, error variances and optional mask.',
        {
          required: true
        }
      ),
      makeParam(
        'perturbations',
        FLOAT,
        'Stochastic only. One standard normal per observation and member.'
      ),
      makeParam('parameters', FLOAT, 'Packed inflation and LETKF radius.', {required: true})
    ],
    moreRequired: ['output'],
    outputs: [
      makeOutput('values', FLOAT, 'Analysis ensemble in the same layout as the forecast.'),
      makeOutput('validity', UINT, 'One validity flag per cell.'),
      makeOutput(
        'status',
        'GPUEnsembleKalmanFilterStatus',
        'Convergence, rejected observations and unresolved cells.'
      )
    ],
    example: `import {createTransientView, type GPUCommandGraph, type GraphDataView} from '@luma.gl/graph/gpu-core';
import {GPUEnsembleKalmanFilter, GPUParameterBuffer,
  getGPUEnsembleKalmanFilterParameterValues} from '@luma-contributors/analysis/analysis-core';

function addAnalysis(graph: GPUCommandGraph, background: GraphDataView<'float32'>,
  cellRows: GraphDataView<'uint32'>, observations: GraphDataView<'float32x2'>) {
  const controls = new GPUParameterBuffer(graph.device, {
    id: 'ensemble-kalman-parameters', format: 'float32', length: 2,
    values: getGPUEnsembleKalmanFilterParameterValues({inflation: 1.2, localizationRadius: 5})
  });
  const values = createTransientView(graph, 'analysis', 'float32', 24 * 16 * 4);
  const validity = createTransientView(graph, 'validity', 'uint32', 24 * 16);
  const status = (id: string) => createTransientView(graph, id, 'uint32', 1);
  graph.add(new GPUEnsembleKalmanFilter({
    method: 'letkf', width: 24, height: 16, memberCount: 4, background,
    observations: {cellRows, values: observations}, parameters: controls.importToGraph(graph),
    output: {values, validity, status: {
      approximation: status('approximation'), complete: status('complete'),
      converged: status('converged'), invalidCount: status('invalid-count'),
      iterationCount: status('iteration-count'), iterationLimitReached: status('iteration-limit'),
      unresolvedCount: status('unresolved-count')
    }}
  }));
  return {values, validity, controls};
}`,
    preview: {
      kind: 'raster',
      caption: 'Move a sensor to change the synthetic LETKF analysis mean.'
    },
    related: ['ensemble-scores', 'counter-random-stream', 'raster-diffusion'],
    reference: 'api/analysis-core/ensemble-kalman-filter',
    maturity: 'experimental'
  },
  {
    id: 'particle-filter-localization',
    symbol: 'GPUParticleFilterLocalization',
    kind: 'class',
    importPath: '@luma-contributors/analysis/analysis-core',
    title: 'Particle-filter localization',
    summary:
      'Updates a planar pose ensemble from odometry and one occupancy or landmark-range observation.',
    explanation:
      'Propagate up to 4,096 planar poses, normalize the observation-weighted masses and estimate the pose. When effective sample size falls below the caller threshold, one seeded offset drives systematic resampling.',
    interpretation: {
      summary:
        'The pose estimate and effective sample size describe the posterior before resampling.',
      cautions: [
        {
          text: 'Poses and the observation share one native planar frame, with lengths bounded by 2^24 native units.'
        },
        {
          text: 'The occupancy route accepts one packed probability band of up to 16,777,216 cells.'
        },
        {
          text: 'The range route accepts one landmark with standard deviation of at least 2^-16 native units.'
        },
        {
          text: 'Float32 underflow can drop tiny weights. The quantized CDF can change ancestor IDs near ties.'
        },
        {text: 'A near-zero circular resultant leaves the heading undefined.'}
      ]
    },
    dataTypes: {input: ['points', 'table', 'raster'], output: ['points', 'table']},
    useCases: ['model'],
    domains: ['urban'],
    params: [
      makeParam('particleCount', 'number', 'Number of prior poses, from 1 to 4,096.', {
        required: true
      }),
      makeParam('spatialContext', 'GPUSpatialContext', 'Shared native planar frame.'),
      makeParam(
        'poses',
        'GraphDataView<"float32x3">',
        'Prior [x, y, heading] rows. Heading is in radians.',
        {required: true}
      ),
      makeParam('weights', FLOAT, 'Prior masses, one per pose.', {required: true}),
      makeParam(
        'observation',
        'GPUParticleFilterLocalizationObservation',
        'One occupancy band and affine or one landmark-range observation row.',
        {required: true}
      ),
      makeParam('parameters', FLOAT, 'Seven words for motion, noise and the ESS threshold.', {
        required: true
      }),
      makeParam('randomKey', UINT, 'Three words for the Philox seed, scenario and step.', {
        required: true
      })
    ],
    moreRequired: ['output'],
    outputs: [
      makeOutput('poses', 'GraphDataView<"float32x3">', 'Next planar poses with wrapped headings.'),
      makeOutput('weights / posteriorWeights', FLOAT, 'Next-state and pre-resampling weights.'),
      makeOutput('ancestorIds', UINT, 'Source row IDs for the next state, or 0xffffffff.'),
      makeOutput('validity', UINT, 'One for a populated next-state slot.'),
      makeOutput(
        'estimate',
        'GraphDataView<"float32x3">',
        'Posterior mean position and circular mean heading.'
      ),
      makeOutput(
        'effectiveSampleSize',
        FLOAT,
        'Posterior effective sample size before resampling.'
      ),
      makeOutput('resampled', UINT, 'One when systematic resampling ran.'),
      makeOutput(
        'status',
        'GPUParticleFilterLocalizationStatus',
        'Completeness, rejection counts and quantized resampling flag.'
      )
    ],
    example: `import {createTransientView, type GPUCommandGraph, type GraphDataView} from '@luma.gl/graph/gpu-core';
import {GPUParticleFilterLocalization, GPUParameterBuffer,
  getGPUParticleFilterLocalizationParameterValues,
  getGPUParticleFilterLocalizationRandomKeyValues} from '@luma-contributors/analysis/analysis-core';
function addLocalization(graph: GPUCommandGraph, poses: GraphDataView<'float32x3'>,
  weights: GraphDataView<'float32'>, rangeRow: GraphDataView<'float32x4'>) {
  const particleCount = poses.length;
  const parameters = new GPUParameterBuffer(graph.device, {id: 'motion', format: 'float32',
    length: 7, values: getGPUParticleFilterLocalizationParameterValues({forward: 0.75})});
  const randomKey = new GPUParameterBuffer(graph.device, {id: 'random-key', format: 'uint32',
    length: 3, values: getGPUParticleFilterLocalizationRandomKeyValues({seed: 17, step: 1})});
  const view = <Format extends 'float32' | 'float32x3' | 'uint32'>(id: string, format: Format,
    length = particleCount) => createTransientView(graph, id, format, length);
  const status = (id: string) => view(id, 'uint32', 1);
  const output = {poses: view('next-poses', 'float32x3'), weights: view('next-weights', 'float32'),
    posteriorWeights: view('posterior', 'float32'), ancestorIds: view('ancestors', 'uint32'),
    validity: view('validity', 'uint32'), estimate: view('estimate', 'float32x3', 1),
    effectiveSampleSize: view('ess', 'float32', 1), resampled: status('resampled'),
    status: {approximation: status('approximation'), complete: status('complete'),
      invalidCount: status('invalid-count'), unresolvedCount: status('unresolved-count')}};
  graph.add(new GPUParticleFilterLocalization({particleCount, poses, weights, output,
    observation: {kind: 'range', values: rangeRow}, parameters: parameters.importToGraph(graph),
    randomKey: randomKey.importToGraph(graph)}));
  return {output, parameters, randomKey};
}`,
    preview: {
      kind: 'points',
      seed: 17,
      caption: 'Move a landmark to update synthetic pose particles.'
    },
    related: ['ensemble-kalman-filter', 'counter-random-stream'],
    reference: 'api/analysis-core/ensemble-kalman-filter',
    maturity: 'experimental'
  },
  {
    id: 'raster-cellular-automaton',
    symbol: 'GPURasterCellularAutomaton',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Raster cellular automaton',
    summary: 'Advances a raster of integer states using neighborhood transition rules.',
    explanation:
      'Set a rule from the sum of neighboring states or the count of one state. Transitions can be probabilistic, and each submission continues from the current raster and generation.',
    dataTypes: {input: ['raster'], output: ['raster', 'table']},
    useCases: ['simulate', 'model'],
    domains: ['ecology'],
    params: [
      makeParam('grid', 'GPURasterMetadata', 'Full raster grid in row-major order.', {
        required: true
      }),
      makeParam('state', 'GPURasterBufferBand<"uint32">', 'Integer state, updated in place.', {
        required: true
      }),
      makeParam('scratch', UINT, 'An equally sized second state plane.', {required: true}),
      makeParam('generation', UINT, 'One persistent word tracking completed steps.', {
        required: true
      }),
      makeParam(
        'parameters',
        UINT,
        'Packed stepCount, seed, boundary state and transition table.',
        {
          required: true
        }
      ),
      makeParam('stateCount', 'number', 'Number of states, from 1 to 16.', {required: true}),
      makeParam('boundaryMode', 'GPURasterCellularAutomatonBoundary', 'Fixed, wrap or clamp.', {
        default: 'fixed'
      }),
      makeParam('maximumSteps', 'number', 'Maximum time steps per submission, up to 128.', {
        default: '1'
      })
    ],
    moreRequired: ['output'],
    outputs: [
      makeOutput('changeCount', UINT, 'Total cell transitions across all completed steps.'),
      makeOutput(
        'status',
        'GPURasterCellularAutomatonStatus',
        'Executed steps, invalid active cells and completion.'
      )
    ],
    example: [
      "import {Buffer} from '@luma.gl/core';",
      "import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';",
      "import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';",
      `import {GPURasterCellularAutomaton, getGPURasterCellularAutomatonParameterValues, makeGPURasterMetadata} from '${IMPORT_PATH}';`,
      'const graph = new GPUCommandGraph(device);',
      'const grid = makeGPURasterMetadata({width: 7, height: 7});',
      'const initial = Uint32Array.from({length: 49}, (_, cell) => Number([9, 17, 22, 23, 24].includes(cell)));',
      'const stateView = (id: string, data: Uint32Array) => {',
      '  const usage = Buffer.STORAGE | Buffer.COPY_DST | Buffer.COPY_SRC;',
      '  const buffer = device.createBuffer({data, usage});',
      '  const handle = graph.importBuffer({id, byteLength: buffer.byteLength, usage}, buffer);',
      "  return graph.createDataView(handle, {format: 'uint32', length: data.length});",
      '};',
      'const transitions = [0, 1].map(state => Array.from({length: 9}, (_, count) =>',
      '  ({nextState: Number(count === 3 || (state === 1 && count === 2))})));',
      'const values = getGPURasterCellularAutomatonParameterValues({stateCount: 2, stepCount: 4, transitions});',
      "const controls = new GPUParameterBuffer(device, {id: 'rule', format: 'uint32', length: values.length});",
      "const scalar = (id: string) => createTransientView(graph, id, 'uint32', 1);",
      'graph.add(new GPURasterCellularAutomaton({grid, stateCount: 2, maximumSteps: 4,',
      "  state: {id: 'life', format: 'uint32', storage: {kind: 'buffer', values: stateView('life', initial)}},",
      "  scratch: stateView('scratch', new Uint32Array(49)), generation: stateView('generation', Uint32Array.of(0)),",
      "  parameters: controls.importToGraph(graph), output: {changeCount: scalar('changes'),",
      "    status: {iterationCount: scalar('steps'), invalidCount: scalar('invalid'), complete: scalar('complete')}}}));",
      'controls.write(values);',
      '(await graph.compileAsync()).encode(device.commandEncoder, {parameters: undefined}); device.submit();'
    ].join('\n'),
    preview: {kind: 'raster', caption: 'A three-state rule models how fire spreads through trees.'},
    related: ['reaction-diffusion', 'raster-fire-spread'],
    reference: 'api/gpu-raster/operations-analysis',
    maturity: 'experimental'
  },
  {
    id: 'raster-wave-function-collapse',
    symbol: 'GPUWaveFunctionCollapse',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Wave function collapse',
    summary: 'Generates a raster of tile IDs constrained by adjacency rules.',
    explanation:
      'Use directional rules and optional pinned cells to generate a tiling. The GPU propagates tile constraints in parallel and makes one seeded minimum-entropy observation at a time. A bounded run may leave unresolved cells or end in contradiction.',
    dataTypes: {input: ['raster'], output: ['raster', 'table']},
    useCases: ['simulate', 'model'],
    domains: ['urban'],
    params: [
      makeParam('grid', 'GPURasterMetadata', 'Raster grid whose affine defines cell order.', {
        required: true
      }),
      makeParam('tileCount', 'number', 'Number of equally weighted tiles, from 1 to 32.', {
        required: true
      }),
      makeParam('initialDomains', UINT, 'One allowed-tile mask per cell. Omit for full domains.'),
      makeParam('parameters', UINT, 'Packed seed and east and south adjacency masks.', {
        required: true
      }),
      makeParam('maximumIterations', 'number', 'Total sweep budget across all attempts.', {
        default: '128'
      }),
      makeParam('maximumRestarts', 'number', 'Additional attempts allowed after a contradiction.', {
        default: '0'
      }),
      makeParam('output', 'GPUWaveFunctionCollapseOutput', 'Caller-owned tile IDs and status.', {
        required: true
      })
    ],
    outputs: [
      makeOutput('tileIds', UINT, 'One zero-based tile ID per cell, or 0xffffffff if unresolved.'),
      makeOutput(
        'status',
        'GPUWaveFunctionCollapseStatus',
        'Completion, convergence, contradiction, sweep and restart status.'
      )
    ],
    example: makeExample({
      symbols: [
        'getGPUWaveFunctionCollapseParameterValues',
        'GPUWaveFunctionCollapse',
        'makeGPURasterMetadata'
      ],
      setup: [
        'const grid = makeGPURasterMetadata({width: 5, height: 5});',
        "const scalar = (id: string) => view(id, 'uint32', 1);"
      ],
      parameters: {
        format: 'uint32',
        values:
          'getGPUWaveFunctionCollapseParameterValues({tileCount: 2, seed: 7, east: [2, 1], south: [2, 1]})'
      },
      constructorSymbol: 'GPUWaveFunctionCollapse',
      props: [
        'grid, tileCount: 2, maximumIterations: 16,',
        "output: {tileIds: view('tiles', 'uint32', grid.width * grid.height), status: {",
        "  complete: scalar('complete'), converged: scalar('converged'),",
        "  contradiction: scalar('contradiction'), iterationCount: scalar('iteration-count'),",
        "  iterationLimitReached: scalar('iteration-limit'), restartCount: scalar('restart-count')",
        '}}'
      ]
    }),
    preview: {kind: 'raster', caption: 'A pinned tile constrains a synthetic checkerboard.'},
    related: ['raster-cellular-automaton', 'reaction-diffusion'],
    reference: 'api/gpu-raster/operations-analysis',
    maturity: 'experimental'
  },
  {
    id: 'neural-cellular-automaton',
    symbol: 'GPUNeuralCellularAutomaton',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Neural cellular automaton',
    summary: 'Evolves continuous raster state through a supplied neural neighborhood rule.',
    explanation:
      'A two-layer network turns local Sobel features into cell updates. This preview uses illustrative weights. Supply real model weights for real output.',
    dataTypes: {input: ['raster'], output: ['raster', 'table']},
    useCases: ['simulate', 'model'],
    domains: ['ecology'],
    params: [
      makeParam('grid', 'GPURasterMetadata', 'Simulation grid with a fixed pixel lattice.', {
        required: true
      }),
      makeParam(
        'state',
        FLOAT,
        'Persistent state in row, column and channel order, updated in place.',
        {
          required: true
        }
      ),
      makeParam('generation', UINT, 'Persistent one-word generation counter, updated in place.', {
        required: true
      }),
      makeParam('channelCount', 'number', 'State channels per cell, from 1 to 32.', {
        required: true
      }),
      makeParam('hiddenWidth', 'number', 'Width of the ReLU layer, from 1 to 256.', {
        default: '128'
      }),
      makeParam('maximumSteps', 'number', 'Time-step capacity per submission, from 1 to 64.', {
        default: '1'
      }),
      makeParam(
        'modelParameters',
        FLOAT,
        'Packed weights and biases from a model with this layout.',
        {
          required: true
        }
      ),
      makeParam(
        'parameters',
        UINT,
        'Packed stepCount, seed, updateProbability, aliveThreshold and alpha.',
        {
          required: true
        }
      )
    ],
    outputs: [
      makeOutput(
        'status',
        'GPUNeuralCellularAutomatonOutput["status"]',
        'One uint32 word each for committed iterationCount and complete.'
      )
    ],
    example: [
      "import {Buffer} from '@luma.gl/core';",
      "import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';",
      "import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';",
      `import {GPUNeuralCellularAutomaton, getGPUNeuralCellularAutomatonNetworkLayout, getGPUNeuralCellularAutomatonParameterValues, makeGPURasterMetadata} from '${IMPORT_PATH}';`,
      'const graph = new GPUCommandGraph(device);',
      'const grid = makeGPURasterMetadata({width: 9, height: 9});',
      "const layout = getGPUNeuralCellularAutomatonNetworkLayout(['alpha'], 2);",
      "const importValues = <Format extends 'float32' | 'uint32'>(id: string, format: Format, data: Float32Array | Uint32Array) => {",
      '  const usage = Buffer.STORAGE | Buffer.COPY_SRC | Buffer.COPY_DST;',
      '  const buffer = device.createBuffer({data, usage});',
      '  const handle = graph.importBuffer({id, byteLength: buffer.byteLength, usage}, buffer);',
      '  return graph.createDataView(handle, {format, length: data.length});',
      '};',
      'const state = new Float32Array(81); state[40] = 1;',
      'const model = new Float32Array(layout.parameterCount); // Replace with your model weights.',
      'model[layout.layers[1].biasOffset] = 0.2; // Illustrative growth rule.',
      'const packed = getGPUNeuralCellularAutomatonParameterValues(layout, {stepCount: 4});',
      "const controls = new GPUParameterBuffer(device, {id: 'controls', format: 'uint32', length: packed.length});",
      "const status = (id: string) => createTransientView(graph, id, 'uint32', 1);",
      'graph.add(new GPUNeuralCellularAutomaton({grid, channelCount: 1, hiddenWidth: 2, maximumSteps: 4,',
      "  state: importValues('state', 'float32', state), generation: importValues('generation', 'uint32', Uint32Array.of(0)),",
      "  modelParameters: importValues('model', 'float32', model), parameters: controls.importToGraph(graph),",
      "  output: {status: {iterationCount: status('steps'), complete: status('complete')}}}));",
      'controls.write(packed);',
      '(await graph.compileAsync()).encode(device.commandEncoder, {parameters: undefined}); device.submit();'
    ].join('\n'),
    preview: {
      kind: 'raster',
      seed: 47,
      caption: 'A single alpha seed grows under a neural update rule.'
    },
    related: ['raster-cellular-automaton', 'reaction-diffusion', 'raster-neural-field'],
    reference: 'api/gpu-raster/operations-analysis',
    maturity: 'experimental'
  },
  {
    id: 'physarum-network',
    symbol: 'GPUPhysarumNetwork',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Physarum transport network',
    summary: 'Simulates agents that deposit and reinforce a shared trail raster.',
    explanation:
      'Agents steer toward concentrations in the previous trail and an optional attractor raster. Explore how trails form around obstacles and fade as concentrations decay.',
    dataTypes: {input: ['raster', 'points'], output: ['raster', 'points', 'table']},
    useCases: ['simulate', 'model'],
    domains: ['ecology'],
    params: [
      makeParam('grid', 'GPURasterMetadata', 'Planar grid in native raster-cell order.', {
        required: true
      }),
      makeParam(
        'state',
        'GPUPhysarumNetworkState',
        'Positions, headings, trail and time counter.',
        {
          required: true
        }
      ),
      makeParam('maximumSteps', 'number', 'Time steps compiled per submission, from 0 to 64.', {
        required: true
      }),
      makeParam('parameters', FLOAT, 'Packed sensing, movement, deposition and decay settings.', {
        required: true
      }),
      makeParam('uint32Parameters', UINT, 'Packed stepCount and seed.', {required: true}),
      makeParam(
        'output',
        'GPUPhysarumNetworkOutput',
        'Caller-owned status and optional validity.',
        {
          required: true
        }
      ),
      makeParam('attractor', 'GPURasterBufferBand<"float32">', 'Aligned sensing bias raster.'),
      makeParam('mask', UINT, 'Zero excludes a cell from the trail domain.')
    ],
    outputs: [
      makeOutput('validity', UINT, 'Optional combined domain validity, one word per cell.'),
      makeOutput('status', 'GPUPhysarumNetworkStatus', 'Executed steps, budget and invalid agents.')
    ],
    example: [
      "import {Buffer} from '@luma.gl/core';",
      "import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';",
      `import {GPUPhysarumNetwork, getGPUPhysarumNetworkParameterValues, getGPUPhysarumNetworkUint32ParameterValues, makeGPURasterMetadata} from '${IMPORT_PATH}';`,
      'const graph = new GPUCommandGraph(device);',
      'const grid = makeGPURasterMetadata({width: 8, height: 8});',
      'const view = <Format extends "float32" | "float32x2" | "uint32">(',
      '  id: string, format: Format, data: Float32Array | Uint32Array, length = data.length) => {',
      '  const usage = Buffer.STORAGE | Buffer.COPY_DST | Buffer.COPY_SRC;',
      '  const buffer = device.createBuffer({data, usage});',
      '  const handle = graph.importBuffer({id, usage, byteLength: buffer.byteLength}, buffer);',
      '  return graph.createDataView(handle, {format, length});',
      '};',
      "const trail = view('trail', 'float32', new Float32Array(64));",
      "const status = (id: string) => createTransientView(graph, id, 'uint32', 1);",
      'graph.add(new GPUPhysarumNetwork({grid, maximumSteps: 8,',
      "  parameters: view('settings', 'float32', getGPUPhysarumNetworkParameterValues({decay: 0.08})),",
      "  uint32Parameters: view('request', 'uint32', getGPUPhysarumNetworkUint32ParameterValues({stepCount: 8})),",
      "  state: {positions: view('agents', 'float32x2', Float32Array.of(2.5, 3.5), 1),",
      "    headings: view('headings', 'float32', Float32Array.of(0)),",
      "    step: view('time', 'uint32', Uint32Array.of(0)),",
      "    trail: {id: 'trail', format: 'float32', storage: {kind: 'buffer', values: trail}}},",
      "  output: {status: {iterationCount: status('steps'), iterationLimitReached: status('limit'),",
      "    invalidCount: status('invalid'), converged: status('converged')}}}));",
      'const compiled = await graph.compileAsync();',
      'compiled.encode(device.commandEncoder, {parameters: undefined}); device.submit();'
    ].join('\n'),
    preview: {
      kind: 'raster',
      caption: 'Move an attractor and watch agents lay trails around a wall.'
    },
    related: ['reaction-diffusion', 'raster-cellular-automaton', 'raster-diffusion'],
    reference: 'api/gpu-raster/physarum-network',
    maturity: 'experimental'
  },
  {
    id: 'tensor-street-tracing',
    symbol: 'GPUTensorFieldStreetTracing',
    kind: 'class',
    importPath: '@luma-contributors/analysis/gpu-network',
    title: 'Tensor-field street tracing',
    summary:
      'Generates major and minor streets and a routable network from a designed tensor field.',
    explanation:
      'Blend grid, radial and terrain directions to generate street centerlines that avoid water and steep slopes. Conservative raster spacing can trim streets, and the spacing applies before endpoint snapping. Snap cells join nearby endpoints in the same cell, while near misses along line interiors remain disconnected.',
    dataTypes: {input: ['raster', 'terrain'], output: ['lines', 'network', 'raster', 'terrain']},
    useCases: ['transform', 'model'],
    domains: ['urban', 'cartography'],
    params: [
      makeParam('grid', 'GPURasterMetadata', 'Planar affine raster with area or point pixels.', {
        required: true
      }),
      makeParam('basis', FLOAT, 'Packed grid and radial design elements, eight words per row.'),
      makeParam(
        'elevation',
        'GPURasterBufferBand<"float32">',
        'Aligned heights. Raw magnitudes above 1.5e38 count as missing.'
      ),
      makeParam(
        'waterMask',
        'GPURasterBufferBand<"uint32">',
        'Nonzero or invalid cells block travel.'
      ),
      makeParam('parameters', FLOAT, 'Packed affine, integration and separation settings.', {
        required: true
      }),
      makeParam('snapTolerance', FLOAT, 'Endpoint snap cell size. Zero merges exact endpoints.', {
        required: true
      }),
      makeParam('maximumIterations', 'number', 'Maximum GPU pruning rounds, from 0 to 128.', {
        default: '32'
      }),
      makeParam(
        'output',
        'GPUTensorFieldStreetTracingOutput',
        'Caller-owned line, field and network views.',
        {required: true}
      )
    ],
    moreRequired: ['seed', 'seedColumns', 'seedRows', 'stepsPerDirection', 'intersectionCapacity'],
    outputs: [
      makeOutput('lines', 'GPUCompactOutput', 'Live line IDs encoded by seed and family.'),
      makeOutput('lineOffsets', UINT, 'One offset per line row plus the terminal offset.'),
      makeOutput(
        'positions',
        'GraphDataView<"float32x2">',
        'Packed local planar polyline vertices.'
      ),
      makeOutput('positionCount', UINT, 'Number of live polyline vertices.'),
      makeOutput(
        'eigenvectors',
        'GraphDataView<"float32x4">',
        'Optional major and minor directions at each cell center.'
      ),
      makeOutput(
        'network',
        'GPUTensorStreetNetworkOutput',
        'Noded pieces, endpoints, edge lengths and undirected CSR.'
      ),
      makeOutput(
        'status',
        'GPUTensorFieldStreetTracingStatus',
        'Validity, pruning progress and completion.'
      )
    ],
    example: [
      "import type {GPUCommandGraph, GraphDataView} from '@luma.gl/graph/gpu-core';",
      `import {GPUTensorFieldStreetTracing, getGPUTensorFieldStreetTracingParameterValues, getGPUTensorStreetBasisValues, type GPUTensorFieldStreetTracingOutput} from '@luma-contributors/analysis/gpu-network';`,
      "import {makeGPURasterMetadata} from '@luma-contributors/analysis/raster-analysis';",
      '',
      'declare const graph: GPUCommandGraph;',
      'declare const output: GPUTensorFieldStreetTracingOutput;',
      'declare function upload<Format extends "float32" | "uint32">(',
      '  id: string, format: Format, data: Float32Array | Uint32Array): GraphDataView<Format>;',
      '',
      'const grid = makeGPURasterMetadata({width: 8, height: 8, cellSize: 1});',
      'const settings = {stepLength: 0.375, separationDistance: 0.75};',
      'const elements = getGPUTensorStreetBasisValues([{kind: "grid", center: [4, 4], angle: 0}]);',
      'const tracer = new GPUTensorFieldStreetTracing({',
      '  grid, seedColumns: 2, seedRows: 2, stepsPerDirection: 8, intersectionCapacity: 64,',
      '  basis: upload("basis", "float32", elements),',
      '  parameters: upload("settings", "float32", getGPUTensorFieldStreetTracingParameterValues(settings, grid)),',
      '  seed: upload("seed", "uint32", Uint32Array.of(5)),',
      '  snapTolerance: upload("snap", "float32", Float32Array.of(0)), output',
      '});',
      'graph.add(tracer);',
      'const nodedTopology = tracer.outputTopology;'
    ].join('\n'),
    preview: {
      kind: 'network',
      caption: 'Change street spacing and step length on a synthetic grid and radial field.'
    },
    related: ['tensor-field-eigen', 'streamlines', 'network-noding'],
    reference: 'api/gpu-network/network-movement-coverage',
    maturity: 'experimental'
  },
  {
    id: 'rank-filter',
    symbol: 'GPURasterRankFilter',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Rank filter',
    summary:
      'Focal quantile of a raster: median, minimum, maximum or any percentile in a square window.',
    explanation:
      'Use it to remove speckle (median) or grow and shrink extremes. `quantile` picks the rank; `radius` sets the window.',
    dataTypes: {input: ['raster'], output: ['raster']},
    useCases: ['transform', 'summarize'],
    domains: ['remote-sensing', 'three-d'],
    params: [
      makeParam('grid', 'GPURasterMetadata', 'Grid of the raster.', {required: true}),
      makeParam('input', 'GPURasterBufferBand', 'Band to filter.', {required: true}),
      makeParam('radius', 'number', 'Window radius in pixels.', {required: true}),
      makeParam('quantile', 'number', 'Rank in [0, 1]; 0.5 is the median.'),
      makeParam('borderMode', '"clamp" | "nodata"', 'How window edges are treated.'),
      makeParam(
        'noDataPolicy',
        '"ignore" | "propagate"',
        'Skip or propagate nodata in the window.'
      ),
      makeParam('output', '{values}', 'values and validity views.', {required: true})
    ],
    outputs: [
      makeOutput('values', FLOAT, 'Filtered value per pixel.'),
      makeOutput('validity', UINT, '1 where the window had enough valid data.'),
      {
        name: 'changed',
        type: 'GraphDataView<"uint32"> | undefined',
        description: '1 where the filter changed the value.'
      }
    ],
    example: makeExample({
      symbols: ['GPURasterRankFilter', 'makeGPURasterBand', 'makeGPURasterMetadata'],
      setup: [GRID_LINE, PIXEL_COUNT_LINE, BAND_LINE],
      constructorSymbol: 'GPURasterRankFilter',
      props: [
        'grid,',
        `input: band('noisy'),`,
        'radius: 2,',
        'quantile: 0.5,',
        `output: {values: view('median', 'float32', n), validity: view('median-valid', 'uint32', n)}`
      ]
    }),
    preview: {kind: 'raster', seed: 61, caption: 'A median removes speckle and keeps edges.'},
    related: ['morphological-reconstruction', 'fill-nodata', 'glcm-texture'],
    lensScenario: 'gpu-raster.raster-rank-filter',
    reference: 'api/gpu-raster/expansion-lenses',
    maturity: 'stable'
  },
  {
    id: 'focal-correlation-regression',
    symbol: 'GPURasterFocalPairs',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Focal correlation and regression',
    summary: 'Moving-window covariance, correlation and simple regression between two rasters.',
    explanation:
      'Shows where two variables move together locally, such as vegetation versus rainfall. Slope, intercept and R-squared come from an OLS fit in each window.',
    dataTypes: {input: ['raster'], output: ['raster']},
    useCases: ['model', 'find-patterns'],
    domains: ['spatial-statistics', 'remote-sensing', 'ecology'],
    params: [
      makeParam('grid', 'GPURasterMetadata', 'Shared grid.', {required: true}),
      makeParam('predictor', 'GPURasterBand', 'Explanatory raster.', {required: true}),
      makeParam('response', 'GPURasterBand', 'Dependent raster.', {required: true}),
      makeParam('radius', 'number', 'Window radius in pixels.', {required: true}),
      makeParam('minimumCount', 'number', 'Valid pairs needed for a result.'),
      makeParam('borderMode', '"clamp" | "reflect" | "nodata"', 'How window edges are treated.', {
        default: "'nodata'"
      }),
      makeParam('covarianceNormalization', '"sample" | "population"', 'Covariance denominator.', {
        default: "'sample'"
      }),
      makeParam('output', 'GPURasterFocalPairsOutput', 'Requested metric rasters.', {
        required: true
      })
    ],
    outputs: [
      makeOutput('pairedCount', UINT, 'Valid pairs per window.'),
      makeOutput('status', UINT, 'Status word per window.'),
      makeOutput('covariance', FLOAT, 'Local covariance.'),
      makeOutput('correlation', FLOAT, 'Local Pearson r.'),
      makeOutput('slope', FLOAT, 'Local OLS slope.'),
      makeOutput('intercept', FLOAT, 'Local OLS intercept.'),
      makeOutput('rSquared', FLOAT, 'Local OLS R squared.')
    ],
    example: makeExample({
      symbols: ['GPURasterFocalPairs', 'makeGPURasterBand', 'makeGPURasterMetadata'],
      setup: [GRID_LINE, PIXEL_COUNT_LINE, BAND_LINE],
      constructorSymbol: 'GPURasterFocalPairs',
      props: [
        'grid,',
        `predictor: band('rainfall'),`,
        `response: band('ndvi'),`,
        'radius: 5,',
        'output: {',
        `  pairedCount: view('pairs', 'uint32', n), status: view('status', 'uint32', n),`,
        `  correlation: view('r', 'float32', n), slope: view('slope', 'float32', n)`,
        '}'
      ]
    }),
    preview: {kind: 'regression', seed: 62, caption: 'Local slope shows where the link is strong.'},
    related: ['rank-filter', 'raster-arithmetic', 'glcm-texture'],
    lensScenario: 'gpu-raster.raster-focal-pairs',
    reference: 'api/gpu-raster/focal-pairs',
    maturity: 'stable'
  },
  {
    id: 'glcm-texture',
    symbol: 'GPURasterTexture',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'GLCM texture',
    summary:
      'Local gray-level co-occurrence texture: contrast, homogeneity, energy, correlation, entropy.',
    explanation:
      'Separates surfaces that look alike in value but differ in pattern, such as orchards and forest. Values are quantized to `levels` bins, then paired at `offset` inside a `radius` window.',
    dataTypes: {input: ['raster'], output: ['raster']},
    useCases: ['find-patterns', 'classify'],
    domains: ['remote-sensing', 'ecology'],
    params: [
      makeParam('grid', 'GPURasterMetadata', 'Grid of the raster.', {required: true}),
      makeParam('values', FLOAT, 'Raster values to analyze.', {required: true}),
      makeParam('levels', 'number', 'Quantization bins, 2 to 32.', {required: true}),
      makeParam('range', 'readonly [number, number]', 'Value range mapped to the bins.', {
        required: true
      }),
      makeParam('radius', 'number', 'Square window radius, 1 to 8.', {required: true}),
      makeParam('offset', 'readonly [number, number]', 'Pair direction, components in [-8, 8].', {
        required: true
      }),
      makeParam('symmetric', 'boolean', 'Count each pair in both directions.'),
      makeParam('features', FLOAT, 'Seven floats per cell.', {required: true})
    ],
    moreRequired: ['pairCount'],
    outputs: [
      makeOutput(
        'features',
        FLOAT,
        'Contrast, dissimilarity, homogeneity, ASM, energy, correlation, entropy.'
      ),
      makeOutput('pairCount', UINT, 'Pairs counted per window.')
    ],
    example: makeExample({
      symbols: ['GPURasterTexture', 'makeGPURasterMetadata'],
      setup: [
        GRID_LINE,
        PIXEL_COUNT_LINE,
        '// `panchromatic` is a float32 graph view with one row per pixel.'
      ],
      constructorSymbol: 'GPURasterTexture',
      props: [
        'grid,',
        'values: panchromatic,',
        'levels: 16,',
        'range: [0, 1],',
        'radius: 3,',
        'offset: [1, 0],',
        `features: view('texture', 'float32', n * 7),`,
        `pairCount: view('pairs', 'uint32', n)`
      ]
    }),
    preview: {kind: 'raster', seed: 63, caption: 'Pattern, not brightness, separates the fields.'},
    related: ['rank-filter', 'focal-correlation-regression', 'spectral-unmixing'],
    lensScenario: 'gpu-raster.raster-texture',
    reference: 'api/gpu-raster/remote-sensing',
    maturity: 'stable'
  },
  {
    id: 'raster-structure-tensor',
    symbol: 'GPURasterStructureTensor',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Raster structure tensor',
    summary: 'Maps local gradient orientation, coherence and corner strength from one raster band.',
    explanation:
      'Use it to find aligned features and corners at a chosen Gaussian scale. World-space gradients respect the planar raster affine. Outer-product overflow invalidates affected windows and tiny Harris determinants round to zero.',
    dataTypes: {input: ['raster'], output: ['raster', 'table']},
    useCases: ['find-patterns', 'transform'],
    domains: ['remote-sensing'],
    params: [
      makeParam('input', 'GPURasterBand', 'Scalar buffer or texture band with optional validity.', {
        required: true
      }),
      makeParam('grid', 'GPURasterMetadata', 'Dimensions and planar affine of the input band.', {
        required: true
      }),
      makeParam('gradientOperator', '"sobel" | "central-difference"', 'Pixel derivative stencil.', {
        default: 'sobel'
      }),
      makeParam('integrationSigma', 'number', 'Gaussian standard deviation in pixels, 0 to 8.', {
        default: '1'
      }),
      makeParam('boundaryMode', '"nearest" | "reflect"', 'Clamp or reflect at raster boundaries.', {
        default: 'reflect'
      }),
      makeParam('cornerSuppressionRadius', 'number', 'Peak window radius in pixels, 0 to 8.', {
        default: '1'
      }),
      makeParam('cornerResponse', '"harris" | "shi-tomasi"', 'Response used to select peaks.', {
        default: 'harris'
      }),
      makeParam(
        'parameters',
        FLOAT,
        'Packed inverse-transpose affine, Harris k and peak threshold.',
        {
          required: true
        }
      )
    ],
    outputs: [
      makeOutput('tensor', 'GraphDataView<"float32x3">', 'Packed world-space [Axx, Axy, Ayy].'),
      makeOutput('eigenvalues', 'GraphDataView<"float32x2">', 'Largest and smallest eigenvalues.'),
      makeOutput('coherence', FLOAT, 'Eigenvalue gap divided by the trace.'),
      makeOutput('orientation', FLOAT, 'Principal gradient axis in world radians, modulo π.'),
      makeOutput('harrisResponse', FLOAT, 'Tensor determinant minus k times the squared trace.'),
      makeOutput('validity', UINT, 'One for a usable result, zero for invalid dense values.'),
      makeOutput(
        'corners',
        'GPURasterStructureTensorCornerOutput',
        'Optional peak IDs and bounded count status.'
      )
    ],
    example: [
      "import {Buffer} from '@luma.gl/core';",
      `import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';`,
      `import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';`,
      `import {getGPURasterStructureTensorParameterValues, GPURasterStructureTensor, makeGPURasterBand, makeGPURasterMetadata} from '${IMPORT_PATH}';`,
      `const graph = new GPUCommandGraph(device, {id: 'demo'});`,
      `const grid = makeGPURasterMetadata({width: 64, height: 64});`,
      `const samples = Float32Array.from({length: grid.width * grid.height}, (_, cell) => Math.sign(cell % 64 - 32) * Math.sign(Math.floor(cell / 64) - 32));`,
      `const view = <Format extends 'float32' | 'float32x2' | 'float32x3' | 'uint32'>(id: string, format: Format) => createTransientView(graph, id, format, samples.length);`,
      `const usage = Buffer.STORAGE | Buffer.COPY_DST;`,
      `const buffer = device.createBuffer({data: samples, usage});`,
      `const handle = graph.importBuffer({id: 'samples', byteLength: buffer.byteLength, usage}, buffer);`,
      `const input = makeGPURasterBand(graph.createDataView(handle, {format: 'float32', length: samples.length}), grid);`,
      `const values = getGPURasterStructureTensorParameterValues({harrisK: 0.05}, grid);`,
      `const parameters = new GPUParameterBuffer(device, {id: 'p', format: 'float32', length: values.length, values});`,
      `graph.add(new GPURasterStructureTensor({`,
      `  grid, input, parameters: parameters.importToGraph(graph),`,
      `  output: {`,
      `    tensor: view('tensor', 'float32x3'), eigenvalues: view('eigenvalues', 'float32x2'),`,
      `    coherence: view('coherence', 'float32'), orientation: view('orientation', 'float32'),`,
      `    harrisResponse: view('harris', 'float32'), validity: view('validity', 'uint32')`,
      `  }`,
      `}));`,
      `const compiled = await graph.compileAsync();`,
      `compiled.encode(device.commandEncoder, {parameters: undefined});`,
      `device.submit();`
    ].join('\n'),
    preview: {
      kind: 'raster',
      seed: 63,
      caption: 'Harris response at synthetic checkerboard junctions.'
    },
    related: ['glcm-texture', 'focal-correlation-regression', 'rank-filter'],
    reference: 'api/gpu-raster/remote-sensing',
    maturity: 'stable'
  },
  {
    id: 'raster-backscatter',
    symbol: 'GPURasterBackscatter',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Linear radar backscatter',
    summary:
      'Converts declared intensity or power decibels to linear radar power on the same grid.',
    explanation:
      'Supply 1–16,777,216 calibrated float32 cells with identity scale and offset. Negative intensity, nonfinite or masked samples and power dB above 385.318359375 become nodata on their respective paths, and tiny powers can underflow to zero. One dispatch uses at most six storage bindings, subject to device limits.',
    dataTypes: {input: ['raster', 'terrain'], output: ['raster', 'terrain', 'table']},
    useCases: ['transform'],
    domains: ['remote-sensing'],
    params: [
      makeParam(
        'grid',
        'GPURasterMetadata',
        'Caller-aligned grid with a finite invertible affine.',
        {required: true}
      ),
      makeParam(
        'input',
        'GPURasterBufferBand<"float32">',
        'Calibrated packed band with optional validity and nodata.',
        {required: true}
      ),
      makeParam(
        'encoding',
        'RadarBackscatterEncoding',
        'Intensity is linear power. Decibels are 10 log10(power).',
        {required: true}
      ),
      makeParam(
        'inputComplete',
        UINT,
        'An optional one-word certificate. Only one admits the frame.'
      )
    ],
    outputs: [
      makeOutput('values', FLOAT, 'Linear power in the same pixel order. Invalid cells are NaN.'),
      makeOutput('validity', UINT, 'One for a classified usable cell, zero for nodata.'),
      makeOutput(
        'status',
        'Required<GPUCompletenessStatusPort>',
        'One complete word certifies classification of the entire grid.'
      )
    ],
    example: makeExample({
      symbols: ['GPURasterBackscatter', 'makeGPURasterBand', 'makeGPURasterMetadata'],
      setup: [GRID_LINE, 'const cellCount = grid.width * grid.height;'],
      constructorSymbol: 'GPURasterBackscatter',
      props: [
        'grid, encoding: "decibels",',
        "input: makeGPURasterBand(view('calibrated-db', 'float32', cellCount), grid),",
        "output: {values: view('power', 'float32', cellCount),",
        "  validity: view('power-validity', 'uint32', cellCount),",
        "  status: {complete: view('complete', 'uint32', 1)}}"
      ]
    }),
    preview: {
      kind: 'raster',
      seed: 61,
      caption: 'Linear power from a masked synthetic radar band.'
    },
    related: ['lee-speckle-filter', 'tessera-radar-pack', 'galileo-radar-normalize'],
    reference: 'api/gpu-raster/remote-sensing',
    maturity: 'experimental'
  },
  {
    id: 'lee-speckle-filter',
    symbol: 'GPURasterLeeSpeckleFilter',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Lee speckle filter',
    summary:
      'Reduces radar speckle with a masked local Lee filter and caller-supplied noise variance.',
    explanation:
      'Apply plain Lee to 1–16,777,216 calibrated linear float32 cells with clipped or clamped borders and a radius from 0 to 8 pixels. Each dispatch uses up to seven storage bindings and two walks of at most 289 taps each. Invalid centers remain missing, and interior tiles need a halo equal to the radius.',
    dataTypes: {input: ['raster', 'terrain'], output: ['raster', 'terrain', 'table']},
    useCases: ['transform'],
    domains: ['remote-sensing'],
    params: [
      makeParam('grid', 'GPURasterMetadata', 'Source grid with a finite invertible affine.', {
        required: true
      }),
      makeParam(
        'input',
        'GPURasterBufferBand<"float32">',
        'Packed linear-power band with optional validity and nodata.',
        {required: true}
      ),
      makeParam('radius', 'number', 'Integer square-window radius from 0 to 8 pixels.', {
        required: true
      }),
      makeParam(
        'borderMode',
        'LeeSpeckleBorderMode',
        'Clip at the grid edge or repeat edge and corner pixels.',
        {default: 'nodata'}
      ),
      makeParam(
        'parameters',
        FLOAT,
        'One finite nonnegative relative noise variance, equal to 1/ENL.',
        {required: true}
      ),
      makeParam(
        'inputComplete',
        UINT,
        'An optional one-word certificate. Only one admits the frame.'
      )
    ],
    outputs: [
      makeOutput('values', FLOAT, 'Filtered power on the source grid. Invalid cells are NaN.'),
      makeOutput('validity', UINT, 'One for usable output, zero for nodata.'),
      makeOutput(
        'status',
        'Required<GPUCompletenessStatusPort>',
        'Complete is zero for a rejected certificate or variance word.'
      )
    ],
    example: makeExample({
      symbols: [
        'getGPURasterLeeSpeckleFilterParameterValues',
        'GPURasterLeeSpeckleFilter',
        'makeGPURasterBand',
        'makeGPURasterMetadata'
      ],
      setup: [GRID_LINE, 'const cellCount = grid.width * grid.height;'],
      parameters: {format: 'float32', values: 'getGPURasterLeeSpeckleFilterParameterValues(0.25)'},
      constructorSymbol: 'GPURasterLeeSpeckleFilter',
      props: [
        'grid, radius: 1,',
        "input: makeGPURasterBand(view('power', 'float32', cellCount), grid),",
        "output: {values: view('filtered', 'float32', cellCount),",
        "  validity: view('filtered-validity', 'uint32', cellCount),",
        "  status: {complete: view('complete', 'uint32', 1)}}"
      ]
    }),
    preview: {
      kind: 'raster',
      seed: 62,
      caption: 'Converted and filtered linear power on a synthetic radar tile.'
    },
    related: ['raster-backscatter', 'tessera-radar-pack', 'galileo-radar-normalize'],
    reference: 'api/gpu-raster/remote-sensing',
    maturity: 'experimental'
  },
  {
    id: 'tessera-radar-pack',
    symbol: 'GPUTesseraRadarPack',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'TESSERA radar packing',
    summary:
      'Packs aligned VV, VH and acquisition days into one TESSERA Nano Sentinel-1 orbit stream.',
    explanation:
      'Pack 1–64 pixels across 1–512 acquisitions in one orbit, with up to eight storage bindings per acquisition and device limits on every view. Linear RTC power converts to continuous scaled dB, and prepared values pass through. Masked samples and days outside 1–365 clear a slot, and the encoder accepts at most 512 acquisitions across both orbits.',
    dataTypes: {input: ['raster', 'time-series'], output: ['time-series']},
    useCases: ['transform'],
    domains: ['remote-sensing'],
    params: [
      makeParam('grid', 'GPURasterMetadata', 'Source grid of 1–64 aligned pixels.', {
        required: true
      }),
      makeParam(
        'encoding',
        '"linear-rtc" | "prepared"',
        'Convert linear RTC power to scaled dB or pass prepared values through.',
        {required: true}
      ),
      makeParam(
        'acquisitions',
        'readonly TesseraRadarAcquisition[]',
        'Co-registered calibrated VV and VH pairs from one orbit.',
        {required: true}
      ),
      makeParam('dayOfYear', UINT, 'One uint32 ordinal day per acquisition, with 1–365 usable.', {
        required: true
      })
    ],
    outputs: [
      makeOutput(
        'observations',
        FLOAT,
        'Packed [pixel, acquisition, (VV, VH, day)] with zeroed masked slots.'
      ),
      makeOutput('mask', UINT, 'One per usable pixel and acquisition, zero when a slot is masked.'),
      makeOutput(
        'status',
        'Required<GPUCompletenessStatusPort>',
        'One complete word certifies that every slot was packed.'
      )
    ],
    example: makeExample({
      symbols: ['GPUTesseraRadarPack', 'makeGPURasterBand', 'makeGPURasterMetadata'],
      setup: [
        'const grid = makeGPURasterMetadata({width: 4, height: 4});',
        'const cellCount = grid.width * grid.height;',
        "const band = (id: string) => makeGPURasterBand(view(id, 'float32', cellCount), grid);"
      ],
      constructorSymbol: 'GPUTesseraRadarPack',
      props: [
        'grid, encoding: "linear-rtc",',
        "acquisitions: [{verticalCopolarized: band('vv'), verticalCrossPolarized: band('vh')}],",
        "dayOfYear: view('ordinal-day', 'uint32', 1),",
        "output: {observations: view('observations', 'float32', 3 * cellCount),",
        "  mask: view('mask', 'uint32', cellCount), status: {complete: view('complete', 'uint32', 1)}}"
      ]
    }),
    preview: {
      kind: 'raster',
      seed: 64,
      caption: 'Packed VV and ordinal dates from a synthetic orbit.'
    },
    related: ['lee-speckle-filter', 'tessera-nano-encoder', 'galileo-radar-normalize'],
    reference: 'api/gpu-raster/remote-sensing',
    maturity: 'experimental'
  },
  {
    id: 'galileo-radar-normalize',
    symbol: 'GPUGalileoRadarNormalize',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Galileo radar normalization',
    summary: 'Maps one calibrated linear VV or VH band to normalized Galileo Sentinel-1 values.',
    explanation:
      'Pass 1–16,777,216 aligned float32 cells from one acquisition in the checkpoint radiometric reference. The normalization is unclamped, and zero or negative power is nodata. One dispatch needs up to six storage bindings, subject to device limits.',
    dataTypes: {input: ['raster', 'terrain'], output: ['raster', 'terrain', 'table']},
    useCases: ['transform'],
    domains: ['remote-sensing'],
    params: [
      makeParam('grid', 'GPURasterMetadata', 'Source grid with a finite invertible affine.', {
        required: true
      }),
      makeParam(
        'input',
        'GPURasterBufferBand<"float32">',
        'Calibrated linear-power band with optional validity and nodata.',
        {required: true}
      ),
      makeParam('polarization', '"VV" | "VH"', 'Selects the published pretraining statistics.', {
        required: true
      }),
      makeParam(
        'inputComplete',
        UINT,
        'An optional one-word certificate. Only one admits the frame.'
      )
    ],
    outputs: [
      makeOutput('values', FLOAT, 'Normalized S1 values, with values outside [0, 1] retained.'),
      makeOutput('validity', UINT, 'One for usable positive power, zero for nodata.'),
      makeOutput(
        'status',
        'Required<GPUCompletenessStatusPort>',
        'One complete word certifies classification of the entire grid.'
      )
    ],
    example: makeExample({
      symbols: ['GPUGalileoRadarNormalize', 'makeGPURasterBand', 'makeGPURasterMetadata'],
      setup: [GRID_LINE, 'const cellCount = grid.width * grid.height;'],
      constructorSymbol: 'GPUGalileoRadarNormalize',
      props: [
        'grid, polarization: "VV",',
        "input: makeGPURasterBand(view('vv-power', 'float32', cellCount), grid),",
        "output: {values: view('normalized-vv', 'float32', cellCount),",
        "  validity: view('normalized-validity', 'uint32', cellCount),",
        "  status: {complete: view('complete', 'uint32', 1)}}"
      ]
    }),
    preview: {
      kind: 'raster',
      seed: 65,
      caption: 'Galileo S1 values from a synthetic linear-power band.'
    },
    related: ['raster-backscatter', 'lee-speckle-filter', 'raster-galileo-encoder'],
    reference: 'api/gpu-raster/remote-sensing',
    maturity: 'experimental'
  },
  {
    id: 'morphological-reconstruction',
    symbol: 'GPURasterReconstruction',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Morphological reconstruction',
    summary: 'Geodesic dilation or erosion of a marker under a mask, run in bounded GPU rounds.',
    explanation:
      'Keeps only the features that touch your markers, or floods basins and fills pits. Dilation grows the marker up to the mask; erosion shrinks it down to the mask.',
    dataTypes: {input: ['raster'], output: ['raster']},
    useCases: ['transform'],
    domains: ['hydrology', 'remote-sensing'],
    params: [
      makeParam('grid', 'GPURasterMetadata', 'Shared grid.', {required: true}),
      makeParam('marker', FLOAT, 'Starting values that propagate.', {required: true}),
      makeParam('mask', FLOAT, 'Values that bound the propagation.', {required: true}),
      makeParam('method', '"dilation" | "erosion"', 'Growth direction.'),
      makeParam('connectivity', '4 | 8', 'Neighbor connectivity.'),
      makeParam('maximumIterations', 'number', 'Bounded number of rounds.'),
      makeParam('output', '{values}', 'values, validity and a converged status.', {required: true})
    ],
    outputs: [
      makeOutput('values', FLOAT, 'Reconstructed raster.'),
      makeOutput('validity', UINT, '1 where the result is valid.'),
      makeOutput('status.converged', UINT, '1 when a fixpoint was reached.')
    ],
    example: makeExample({
      symbols: ['GPURasterReconstruction', 'makeGPURasterMetadata'],
      setup: [GRID_LINE, '// `marker` and `mask` are float32 graph views, one row per pixel.'],
      constructorSymbol: 'GPURasterReconstruction',
      props: [
        'grid,',
        'marker,',
        'mask,',
        `method: 'dilation',`,
        'connectivity: 8,',
        'maximumIterations: 128,',
        `output: {values: view('values', 'float32', 512 * 512), validity: view('valid', 'uint32', 512 * 512),`,
        `  status: {converged: view('converged', 'uint32', 1)}}`
      ]
    }),
    preview: {kind: 'raster', seed: 64, caption: 'Markers grow until the mask stops them.'},
    related: ['fill-holes', 'watershed-segmentation', 'rank-filter'],
    lensScenario: 'gpu-raster.raster-reconstruction',
    reference: 'api/gpu-raster/expansion-lenses',
    maturity: 'stable'
  },
  {
    id: 'fill-holes',
    symbol: 'GPURasterFillHoles',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Fill holes',
    summary: 'Fills background regions of a binary mask that do not connect to the raster edge.',
    explanation:
      'Closes lakes inside land, gaps inside footprints or voids in classified patches. Background connectivity decides what counts as enclosed.',
    dataTypes: {input: ['raster'], output: ['raster']},
    useCases: ['transform'],
    domains: ['remote-sensing', 'cartography'],
    params: [
      makeParam('grid', 'GPURasterMetadata', 'Grid of the mask.', {required: true}),
      makeParam('input', UINT, 'Binary mask; nonzero is foreground.', {required: true}),
      makeParam('connectivity', '4 | 8', 'Background connectivity.'),
      makeParam('maximumIterations', 'number', 'Bounded number of rounds.'),
      makeParam('output', '{values}', 'values and a converged status.', {required: true})
    ],
    outputs: [
      makeOutput('values', UINT, 'Mask with enclosed holes filled.'),
      makeOutput('status.converged', UINT, '1 when the flood reached a fixpoint.')
    ],
    example: makeExample({
      symbols: ['GPURasterFillHoles', 'makeGPURasterMetadata'],
      setup: [GRID_LINE, '// `mask` is a uint32 graph view, one row per pixel.'],
      constructorSymbol: 'GPURasterFillHoles',
      props: [
        'grid,',
        'input: mask,',
        'connectivity: 4,',
        `output: {values: view('filled', 'uint32', 512 * 512), status: {converged: view('converged', 'uint32', 1)}}`
      ]
    }),
    preview: {kind: 'raster', seed: 65, caption: 'Enclosed holes fill; open water stays.'},
    related: ['morphological-reconstruction', 'sieve', 'skeleton'],
    lensScenario: 'gpu-raster.raster-fill-holes',
    reference: 'api/gpu-raster/expansion-lenses',
    maturity: 'stable'
  },
  {
    id: 'fill-nodata',
    symbol: 'GPURasterFillNoData',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Fill nodata',
    summary:
      'Fills nodata gaps by bounded nearest, inverse-distance or four-quadrant interpolation.',
    explanation:
      'Patches cloud gaps and sensor dropouts before analysis. `maximumDistance` bounds how far donors are searched, so unresolved cells stay honest.',
    dataTypes: {input: ['raster'], output: ['raster']},
    useCases: ['interpolate', 'transform'],
    domains: ['remote-sensing', 'hydrology'],
    params: [
      makeParam('grid', 'GPURasterMetadata', 'Grid of the raster.', {required: true}),
      makeParam('input', 'GPURasterBufferBand', 'Band with gaps.', {required: true}),
      makeParam('maximumDistance', 'number', 'Search radius in pixels.', {required: true}),
      makeParam(
        'method',
        '"nearest" | "inverse-distance" | "gdal-four-quadrant"',
        'Interpolation rule.'
      ),
      makeParam('output', 'GPURasterFillNoDataOutput', 'Filled raster and flags.', {required: true})
    ],
    outputs: [
      makeOutput('values', FLOAT, 'Raster with gaps filled where possible.'),
      makeOutput('validity', UINT, '1 where a value exists after filling.'),
      makeOutput('filled', UINT, '1 where a gap was filled.'),
      makeOutput(
        'status',
        'GPUInvalidStatusPort',
        'Named status: invalidCount, the cells still invalid after the fill.'
      )
    ],
    example: makeExample({
      symbols: ['GPURasterFillNoData', 'makeGPURasterBand', 'makeGPURasterMetadata'],
      setup: [GRID_LINE, PIXEL_COUNT_LINE, BAND_LINE],
      constructorSymbol: 'GPURasterFillNoData',
      props: [
        'grid,',
        `input: band('dem'),`,
        'maximumDistance: 16,',
        `method: 'inverse-distance',`,
        'output: {',
        `  values: view('filled', 'float32', n), validity: view('valid', 'uint32', n),`,
        `  filled: view('was-filled', 'uint32', n), status: {invalidCount: view('unresolved', 'uint32', 1)}`,
        '}'
      ]
    }),
    preview: {kind: 'interpolation', seed: 66, caption: 'Gaps close from their valid neighbors.'},
    related: ['rank-filter', 'raster-sampling', 'raster-reprojection'],
    lensScenario: 'gpu-raster.raster-fill-no-data',
    reference: 'api/gpu-raster/fill-nodata',
    maturity: 'stable'
  },

  {
    id: 'fill-provenance',
    symbol: 'GPURasterFillProvenance',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Fill provenance',
    summary:
      'Fills raster gaps and reports donor counts, nearest observed distance and uncertainty.',
    explanation:
      'Use it to inspect the support behind interpolated cells. The method and radius select donors in pixel coordinates, and the affine measures distance to the closest original observation in the supplied grid. Weighted spread describes donor values, and an optional variogram gives model semivariance.',
    interpretation: {
      summary: 'Use donor count and weighted spread together when comparing filled cells.',
      cautions: [
        {
          text: 'Use native planar coordinates and uniform cell sizing. The affine must keep displacements within the supported float32 precision and range.'
        },
        {
          text: 'Extreme weighted sums can overflow and leave cells unfilled. Nearest distance and model semivariance depend on the supplied grid extent.'
        }
      ]
    },
    dataTypes: {input: ['raster'], output: ['raster']},
    useCases: ['interpolate', 'summarize'],
    domains: ['remote-sensing', 'hydrology'],
    params: [
      makeParam('grid', 'GPURasterMetadata', 'Grid with a representable native planar affine.', {
        required: true
      }),
      makeParam('input', 'GPURasterBand', 'Buffer or texture band with optional validity.', {
        required: true
      }),
      makeParam('maximumDistance', 'number', 'Search radius in pixels, from 1 to 256.', {
        required: true
      }),
      makeParam(
        'method',
        '"nearest" | "inverse-distance" | "gdal-four-quadrant"',
        'Donor selection and weighting.',
        {default: "'inverse-distance'"}
      ),
      makeParam('affineParameters', FLOAT, 'Optional ten-word affine for replay.'),
      makeParam('variogramParameters', FLOAT, 'Four model words, paired with output.semivariance.'),
      makeParam(
        'output',
        'GPURasterFillProvenanceOutput',
        'Filled raster, diagnostics and status.',
        {
          required: true
        }
      )
    ],
    outputs: [
      makeOutput('values', FLOAT, 'Calibrated raster with gaps filled where possible.'),
      makeOutput('validity', UINT, 'One where a value exists after filling.'),
      makeOutput('filled', UINT, 'One where a gap was filled.'),
      makeOutput('provenance', UINT, 'Unfilled, observed or filled by the selected method.'),
      makeOutput('nearestObservedDistance', FLOAT, 'Closest original observation in affine units.'),
      makeOutput('sampleCount', UINT, 'Count of distinct original observations used in the fill.'),
      makeOutput('standardDeviation', FLOAT, 'Weighted population spread of donor values.'),
      makeOutput('status', 'GPUInvalidStatusPort', 'Optional count of cells left invalid.')
    ],
    example: makeExample({
      symbols: ['GPURasterFillProvenance', 'makeGPURasterBand', 'makeGPURasterMetadata'],
      setup: [GRID_LINE, PIXEL_COUNT_LINE, BAND_LINE],
      constructorSymbol: 'GPURasterFillProvenance',
      props: [
        'grid,',
        `input: band('dem'),`,
        'maximumDistance: 4,',
        `method: 'inverse-distance',`,
        'output: {',
        `  values: view('filled-values', 'float32', n), validity: view('validity', 'uint32', n),`,
        `  filled: view('filled', 'uint32', n), provenance: view('provenance', 'uint32', n),`,
        `  nearestObservedDistance: view('distance', 'float32', n),`,
        `  sampleCount: view('sample-count', 'uint32', n), standardDeviation: view('spread', 'float32', n),`,
        `  status: {invalidCount: view('invalid', 'uint32', 1)}`,
        '}'
      ]
    }),
    preview: {
      kind: 'cells',
      seed: 66,
      caption: 'Color marks filled cells in a synthetic gradient. Blank gaps remain unfilled.'
    },
    related: ['fill-nodata', 'raster-sampling'],
    reference: 'api/gpu-raster/fill-nodata',
    maturity: 'stable'
  },
  // Patches and shape -------------------------------------------------------------------------
  {
    id: 'volume-isosurface',
    symbol: 'GPUVolumeIsosurface',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Volume isosurface',
    summary: 'Extracts an indexed triangle mesh at a chosen level in a 3D scalar grid.',
    explanation:
      'Marching cubes shares grid-edge vertices and face decisions between adjacent cubes. Optional MC33 resolves supported disk and tunnel connections and clears completeness for unresolved cells. Missing samples can leave open edges.',
    dataTypes: {input: [], output: []},
    useCases: ['transform', 'classify'],
    domains: ['three-d'],
    params: [
      makeParam(
        'grid',
        'GPUVolumeIsosurfaceGrid',
        'Sample counts, first sample and axis spacing.',
        {
          required: true
        }
      ),
      makeParam('values', FLOAT, 'Packed scalar samples with x varying fastest.', {required: true}),
      makeParam('validity', UINT, 'Zero marks a missing sample.'),
      makeParam('isovalue', 'number', 'Scalar value of the extracted surface.', {default: '0'}),
      makeParam('parameters', FLOAT, 'Seven live words for origin, spacing and isovalue.'),
      makeParam(
        'topology',
        '"face-decider" | "mc33"',
        'MC33 allows up to 36 triangles and 12 private vertices per cell.',
        {default: '"face-decider"'}
      ),
      makeParam(
        'spatialContext',
        'GPUSpatialContext',
        'Local Cartesian context with native metric.'
      ),
      makeParam('output', 'GPUVolumeIsosurfaceOutput', 'Caller-owned mesh and status views.', {
        required: true
      })
    ],
    outputs: [
      makeOutput('positions', 'GraphDataView<"float32x3">', 'Packed vertex positions.'),
      makeOutput('normals', 'GraphDataView<"float32x3">', 'Unit normals toward increasing field.'),
      makeOutput('triangles', 'GraphDataView<"uint32x3">', 'Zero-based vertex triples.'),
      makeOutput('sourceCellRows', UINT, 'Source cube row for each triangle.'),
      makeOutput(
        'status',
        'GPUVolumeIsosurfaceStatus',
        'Live and required counts, overflow and completeness.'
      )
    ],
    example: [
      "import type {GPUCommandGraph, GraphDataView} from '@luma.gl/graph/gpu-core';",
      `import {GPUVolumeIsosurface, type GPUVolumeIsosurfaceOutput} from '${IMPORT_PATH}';`,
      '',
      'export function addIsosurface(',
      '  graph: GPUCommandGraph,',
      '  values: GraphDataView<"float32">,',
      '  output: GPUVolumeIsosurfaceOutput',
      '): void {',
      '  // Supply 9 × 9 × 9 samples and distinct one-row status views.',
      '  const grid = {nx: 9, ny: 9, nz: 9, origin: [-4, -4, -4], spacing: [1, 1, 1]} as const;',
      '  graph.add(new GPUVolumeIsosurface({grid, values, isovalue: 0, output}));',
      '  // After submission, use status.count and status.vertexCount for the live prefixes.',
      '}'
    ].join('\n'),
    preview: {
      kind: 'tessellation',
      caption: 'A torus extracted from a synthetic scalar volume.'
    },
    related: ['splat-to-mesh', 'terrain-contours'],
    reference: 'api/gpu-raster/operations-analysis',
    maturity: 'experimental'
  },
  {
    id: 'volume-gradient',
    symbol: 'GPUVolumeGradient',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Metric volume gradient',
    summary: 'Computes signed metric gradients and validity on a regular 3D scalar grid.',
    explanation:
      'Measure how a sampled field changes along each axis in native linear units. Centered differences use one-sided edge stencils or wrap, and required samples must be valid and finite.',
    interpretation: {
      summary:
        'Read one signed x, y and z derivative per voxel in x-fastest order. The complete word certifies that per-voxel validity was classified with usable spacing.',
      cautions: [
        {
          text: 'Use regular Cartesian grids with positive normal float32 spacing. Geographic CRSs such as EPSG:4979 are rejected even without an explicit frame unit.'
        },
        {
          text: 'Both original and padded volumes are limited to 8,388,608 samples. Each original axis is bounded by the device 3D texture limit. Device buffer, binding and dispatch limits also apply.'
        },
        {
          text: 'The padded route uses four scalar scratch bytes and sixteen gradient scratch bytes per padded sample. Publication uses up to seven storage bindings.'
        },
        {
          text: 'Stencil differences must fit in finite float32 before spacing is applied. Missing stencil samples and nonfinite derivatives produce three NaNs and validity zero.'
        }
      ]
    },
    dataTypes: {input: [], output: []},
    useCases: ['transform'],
    domains: ['three-d'],
    params: [
      makeParam(
        'grid',
        'GPUVolumeGradientGrid',
        'Dimensions and spacings of the shared volume grid.',
        {
          required: true
        }
      ),
      makeParam('values', FLOAT, 'Packed scalar samples with x varying fastest.', {required: true}),
      makeParam('validity', UINT, 'Nonzero marks a finite sample usable.'),
      makeParam('boundary', 'GPUVolumeGradientBoundary', 'One-sided or periodic edge stencils.', {
        required: true
      }),
      makeParam(
        'parameters',
        FLOAT,
        'Live `[spacingX, spacingY, spacingZ]` in native linear units.'
      ),
      makeParam('spatialContext', 'GPUSpatialContext', 'Planar frame with a native metric.'),
      makeParam(
        'output',
        'GPUVolumeGradientOutput',
        'Caller-owned gradient, validity and status.',
        {
          required: true
        }
      )
    ],
    outputs: [
      makeOutput('gradient', 'GraphDataView<"float32x3">', 'Signed derivatives in x, y, z order.'),
      makeOutput('validity', UINT, 'One for a usable gradient, zero for a missing gradient.'),
      makeOutput('status', 'GPUVolumeGradientStatus', 'One complete word for usable spacing.')
    ],
    example: [
      "import type {GPUCommandGraph, GraphDataView} from '@luma.gl/graph/gpu-core';",
      `import {GPUVolumeGradient, type GPUVolumeGradientOutput} from '${IMPORT_PATH}';`,
      '',
      'export function addVolumeGradient(',
      '  graph: GPUCommandGraph,',
      '  values: GraphDataView<"float32">,',
      '  output: GPUVolumeGradientOutput',
      '): void {',
      '  // Supply 120 x-fastest scalar samples and 120 rows per output band.',
      '  const grid = {dimensions: [5, 4, 6], spacing: [2, 3, 0.5]} as const;',
      '  graph.add(new GPUVolumeGradient({grid, values, boundary: "one-sided", output}));',
      '}'
    ].join('\n'),
    preview: {
      kind: 'raster',
      caption: 'Gradient magnitude through the middle of a synthetic quadratic volume.'
    },
    related: ['volume-isosurface', 'volume-voxelization'],
    reference: 'api/gpu-raster/operations-analysis',
    maturity: 'experimental'
  },
  {
    id: 'volume-voxelization',
    symbol: 'GPUVolumeVoxelization',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Volume voxelization',
    summary: 'Converts extruded polygons, triangle meshes or points to 3D occupancy and density.',
    explanation:
      'Fill a cubic voxel grid from local Cartesian geometry. Extrusions preserve courtyard holes, mesh surface mode includes touching cell faces, and point density counts points per cell. Solid fill uses ray parity and assumes a watertight mesh.',
    interpretation: {
      summary:
        'Read packed occupancy in voxel order. Density is a point count or a binary geometry mask.',
      cautions: [
        {
          text: 'Solid fill assumes a watertight mesh without duplicate faces. Open meshes can fill exterior cells. Use tile-local coordinates to preserve thin features in float32 normalization.'
        },
        {
          text: 'Translated or rescaled footprints can revisit every edge of the active feature at each boundary cell.'
        }
      ]
    },
    dataTypes: {input: [], output: []},
    useCases: ['transform'],
    domains: ['three-d'],
    params: [
      makeParam('grid', 'GPUVolumeVoxelizationGrid', 'Cell counts and live grid placement.', {
        required: true
      }),
      makeParam(
        'input',
        'GPUVolumeVoxelizationExtrudedPolygons | GPUVolumeVoxelizationTriangleMesh | GPUVolumeVoxelizationPointCloud',
        'Extruded polygons, indexed or unindexed triangles, or 3D points.',
        {required: true}
      ),
      makeParam('spatialContext', 'GPUSpatialContext', 'Local Cartesian context.'),
      makeParam('output', 'GPUVolumeVoxelizationOutput', 'Caller-owned volumes and status.', {
        required: true
      })
    ],
    outputs: [
      makeOutput('occupancy', UINT, 'Packed bits in voxel order, least significant bit first.'),
      makeOutput('density', UINT, 'One count per voxel for points, or 0 or 1 for other inputs.'),
      makeOutput(
        'status',
        'GPUVolumeVoxelizationStatus',
        'Invalid rows, candidate or crossing overflow, and completeness.'
      )
    ],
    example: [
      "import type {GPUCommandGraph, GraphDataView} from '@luma.gl/graph/gpu-core';",
      `import {GPUVolumeVoxelization, type GPUVolumeVoxelizationProps} from '${IMPORT_PATH}';`,
      '',
      'export function addVoxelization(',
      '  graph: GPUCommandGraph,',
      '  placement: GraphDataView<"float32">,',
      '  input: GPUVolumeVoxelizationProps["input"],',
      '  output: GPUVolumeVoxelizationProps["output"]',
      '): void {',
      '  // Pack origin and voxel size into placement. Supply 144 density rows and 5 occupancy words.',
      '  const grid = {dimensions: [6, 6, 4], parameters: placement} as const;',
      '  graph.add(new GPUVolumeVoxelization({grid, input, output}));',
      '}'
    ].join('\n'),
    preview: {
      kind: 'raster',
      caption: 'Occupied layer counts above two overlapping building footprints.'
    },
    related: ['volume-isosurface', 'polygon-rasterization', 'splat-to-voxel-grid'],
    reference: 'api/gpu-raster/operations-analysis',
    maturity: 'experimental'
  },
  {
    id: 'volume-occupancy-fusion',
    symbol: 'GPUVolumeOccupancyFusion',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Volume occupancy fusion',
    summary:
      'Fuses depth or range rays into a dense grid of free, occupied, and unobserved voxels.',
    explanation:
      'Supply unprojected ray origins and endpoints in local Cartesian coordinates. A surface return adds occupied evidence to its endpoint cell, and the other cells crossed for a positive length receive free evidence. Reuse the imported state buffers to retain evidence across submissions.',
    interpretation: {
      summary:
        'A zero validity word means unobserved. For observed cells, negative log odds means free and zero or positive means occupied. Horizontal slices of log odds and validity feed the frontier extractor directly.',
      cautions: [
        {
          text: 'Dense cubic grids support up to 8,192 cells per axis and 4,194,304 cells in total. Each submission supports up to 1,048,576 rays and 33,554,432 worst-case visits, computed as rayCount × (width + height + depth − 2). Device binding limits also apply.'
        },
        {
          text: 'Keep placement fixed in the local Cartesian context while accumulating. A submission applies saturation once per updated voxel, so grouping rays into submissions can change the result.'
        },
        {
          text: 'Settings round to 1/1024 log-odds units. Per-ray evidence magnitudes range from 1/1024 to 1 and the symmetric saturation bound ranges from 1/1024 to 32.'
        }
      ]
    },
    dataTypes: {input: [], output: []},
    useCases: ['transform'],
    domains: ['three-d'],
    params: [
      makeParam('grid', 'GPUVolumeVoxelizationGrid', 'Cell counts and live grid placement.', {
        required: true
      }),
      makeParam('origins', 'GraphDataView<"float32x3">', 'Packed local Cartesian ray origins.', {
        required: true
      }),
      makeParam(
        'endpoints',
        'GraphDataView<"float32x3">',
        'Packed surface returns or ray limits.',
        {
          required: true
        }
      ),
      makeParam('hits', UINT, 'Nonzero for a surface return. Omission marks all rays as hits.'),
      makeParam('mask', UINT, 'Zero skips a ray. Omission includes every ray.'),
      makeParam(
        'parameters',
        UINT,
        'Three live evidence words packed by getGPUVolumeOccupancyFusionParameterValues.',
        {required: true}
      ),
      makeParam('reset', 'boolean', 'Clear state before a submission with valid parameters.', {
        default: 'false'
      }),
      makeParam(
        'output',
        'GPUVolumeOccupancyFusionOutput',
        'Imported log odds and validity buffers with separate writable status views.',
        {required: true}
      )
    ],
    outputs: [
      makeOutput('logOdds', 'GraphDataView<"sint32">', 'X-fastest log odds in units of 1/1024.'),
      makeOutput('validity', UINT, 'One observed flag per voxel in the same order.'),
      makeOutput('status.invalidCount', UINT, 'Count of unmasked nonfinite or zero-length rays.'),
      makeOutput(
        'status.invalidParameters',
        UINT,
        'One if grid placement or settings are invalid.'
      ),
      makeOutput('status.complete', UINT, 'One if both diagnostics are zero for this submission.')
    ],
    example: [
      "import type {GPUCommandGraph} from '@luma.gl/graph/gpu-core';",
      `import {GPUVolumeOccupancyFusion, type GPUVolumeOccupancyFusionProps} from '${IMPORT_PATH}';`,
      '',
      'export function addOccupancyFrame(',
      '  graph: GPUCommandGraph,',
      '  props: GPUVolumeOccupancyFusionProps',
      '): void {',
      '  // Pack grid placement and evidence settings into separate views.',
      '  // Import zero-initialized state buffers and reuse them across frames.',
      '  graph.add(new GPUVolumeOccupancyFusion(props));',
      '}'
    ].join('\n'),
    preview: {
      kind: 'raster',
      caption: 'A horizontal slice of a synthetic scan through a gap between two wall sections.'
    },
    related: [
      'volume-voxelization',
      'raster-occupancy-frontiers',
      'splat-tsdf-fusion',
      'volume-isosurface'
    ],
    reference: 'api/gpu-raster/operations-analysis',
    maturity: 'experimental'
  },
  {
    id: 'semantic-voxel-fusion',
    symbol: 'GPUSemanticVoxelFusion',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Persistent semantic voxel fusion',
    summary: 'Combines class probabilities or embeddings from visible depth hits across frames.',
    explanation:
      'Unproject calibrated camera-z depth with a supplied pose and fuse each visible hit into its containing voxel. Pixel weights set observation confidence. The caller keeps the dense semantic state on the GPU between frames.',
    interpretation: {
      summary:
        'Read one weighted feature vector and its weight and validity per voxel. A first singleton copies its feature values exactly.',
      cautions: [
        {
          text: 'Supply first-visible depth in local Cartesian units and keep the voxel grid and feature order fixed between resets. Optional occupancy is read-only.'
        },
        {
          text: 'Image and grid axes are limited to 8,192, frames to 4,194,304 pixels and vectors to 1,024 components. Packed pixel features and dense accumulation each have a 32 MiB cap. Device limits also apply.'
        },
        {
          text: 'Use positive weights from 2⁻¹⁶ through 2¹⁶ and absolute feature values up to 2¹⁶. Zero weight excludes a pixel. The contributor declares at most 12 command nodes and eight bindings in its accumulation dispatch.'
        },
        {
          text: 'Frame sums quantize weighted features. Float32 state follows submission order. Detected loss, including positive weight rounded away, clears completeness and preserves usable results.'
        }
      ]
    },
    dataTypes: {input: ['raster'], output: []},
    useCases: ['summarize'],
    domains: ['three-d'],
    params: [
      makeParam('grid', 'GPUVolumeVoxelizationGrid', 'Dense cubic cells and packed placement.', {
        required: true
      }),
      makeParam(
        'imageGrid',
        "Pick<GPURasterMetadata, 'width' | 'height'>",
        'Dimensions of the aligned depth and feature rasters.',
        {required: true}
      ),
      makeParam(
        'splatCameraParameters',
        FLOAT,
        'Packed column-major splat camera with half-integer pixel centers.',
        {
          required: true
        }
      ),
      makeParam(
        'depth',
        'GPURasterBufferBand<"float32">',
        'First-visible calibrated camera-z depth.',
        {
          required: true
        }
      ),
      makeParam('values', FLOAT, 'Packed pixel-major features or probabilities.', {required: true}),
      makeParam('pixelWeights', FLOAT, 'Per-pixel confidence. Defaults to unit weights.'),
      makeParam('occupancy', UINT, 'Optional read-only packed occupancy on the same grid.'),
      makeParam('parameters', FLOAT, 'Packed reset setting for the current submission.')
    ],
    moreRequired: ['cameraKind', 'featureCount', 'output'],
    outputs: [
      makeOutput(
        'mean',
        FLOAT,
        'One contiguous vector per voxel. NaN components for unseen voxels.'
      ),
      makeOutput('weightSum', FLOAT, 'Accumulated observation confidence per voxel.'),
      makeOutput('validity', UINT, 'One for voxels with resident semantic evidence.'),
      makeOutput(
        'status',
        'GPUSemanticVoxelFusionStatus',
        'Invalid inputs, approximation and completeness.'
      )
    ],
    example: [
      "import type {GPUCommandGraph} from '@luma.gl/graph/gpu-core';",
      `import {GPUSemanticVoxelFusion, type GPUSemanticVoxelFusionProps} from '${IMPORT_PATH}';`,
      '',
      'export function addSemanticFusion(graph: GPUCommandGraph, props: GPUSemanticVoxelFusionProps) {',
      '  // Import persistent mean, weightSum and validity before creating the graph node.',
      '  // Submit with reset enabled first, then update the bound frame and disable reset.',
      '  graph.add(new GPUSemanticVoxelFusion(props));',
      '}'
    ].join('\n'),
    preview: {
      kind: 'raster',
      caption: 'Weighted class probability on a synthetic plane with a foreground occluder.'
    },
    related: ['volume-voxelization', 'splat-depth-to-point-cloud', 'splat-feature-lifting'],
    reference: 'api/gpu-raster/operations-analysis',
    maturity: 'experimental'
  },
  {
    id: 'empty-space-skip',
    symbol: 'GPUEmptySpaceSkipField',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Empty-space skip field',
    summary: 'Measures clearance from occupied cells in raster and voxel grids.',
    explanation:
      'Skip empty cells during first-hit segment queries. The field gives exact distances along each axis and can also measure clearance for a centered box. First hits are exact on the quantized grid, and uncertified volumes suppress traversal.',
    dataTypes: {input: ['raster'], output: ['raster']},
    useCases: ['index', 'measure'],
    domains: ['three-d', 'cartography'],
    params: [
      makeParam(
        'input',
        'GPUEmptySpaceSkipFieldProps["input"]',
        'Raster grid and occupancy band, or packed volume and completeness evidence.',
        {
          required: true
        }
      ),
      makeParam(
        'output',
        'GPUEmptySpaceSkipFieldOutput',
        'Separate directional, optional Chebyshev and completeness views.',
        {
          required: true
        }
      )
    ],
    outputs: [
      makeOutput(
        'directionalDistances',
        UINT,
        'Four raster or six voxel words per cell, with 0xffffffff for no blocker.'
      ),
      makeOutput(
        'chebyshevDistance',
        UINT,
        'Optional nearest occupied-cell distance in the Chebyshev metric.'
      ),
      makeOutput('status.complete', UINT, 'One when the field describes certified occupancy.')
    ],
    example: [
      "import type {GPUCommandGraph, GraphDataView} from '@luma.gl/graph/gpu-core';",
      `import {GPUEmptySpaceSkipField, type GPUEmptySpaceSkipFieldOutput} from '${IMPORT_PATH}';`,
      '',
      'export function addSkipField(',
      '  graph: GPUCommandGraph,',
      '  occupied: GraphDataView<"uint32">,',
      '  output: GPUEmptySpaceSkipFieldOutput',
      '): void {',
      '  graph.add(new GPUEmptySpaceSkipField({',
      '    input: {',
      '      kind: "raster",',
      '      grid: {width: 64, height: 28},',
      '      band: {id: "occupied", format: "uint32", storage: {kind: "buffer", values: occupied}}',
      '    },',
      '    output',
      '  }));',
      '}'
    ].join('\n'),
    preview: {
      kind: 'raster',
      caption: 'Clearance around synthetic obstacles with a movable first-hit ray.'
    },
    related: ['signed-distance-field', 'volume-isosurface'],
    reference: 'api/gpu-raster/operations-analysis',
    maturity: 'experimental'
  },
  {
    id: 'nested-empty-space-skip',
    symbol: 'GPUNestedEmptySpaceSkipTraversal',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Nested empty-space traversal',
    summary: 'Finds the first occupied cell on each ray through a hierarchy of aligned bricks.',
    explanation:
      'Trace segments quantized to 256 ticks per cell in a fixed, caller-owned Cartesian hierarchy. Rays skip certified empty bricks and descend through mixed bricks. Unknown occupancy stops certification, including holes in a partially resident brick.',
    interpretation: {
      summary: 'A complete row certifies either the first occupied cell or an in-grid miss.',
      cautions: [
        {text: 'Omit producer status. Encode unavailable occupancy as unknown before submission.'},
        {
          text: 'Axes are limited to 8,192 cells, with 4,194,304 total cells and at most 14 levels. Each endpoint component must be within ±4,194,304 ticks.'
        },
        {
          text: 'The brick table, atlas and batch are limited to 8,388,601 rows, 4,194,304 words and 1,048,576 rays, respectively, subject to device limits.'
        },
        {
          text: 'The visit budget ranges from zero to the sum of the grid extents. Check both per-ray flags before treating a missing cell index as a miss.'
        }
      ]
    },
    dataTypes: {input: [], output: ['table']},
    useCases: ['relate', 'measure'],
    domains: ['three-d', 'cartography'],
    params: [
      makeParam(
        'input',
        'GPUNestedEmptySpaceSkipTraversalInput',
        'Grid dimensions, brick table and optional dense atlas.',
        {required: true}
      ),
      makeParam(
        'spatialContext',
        'GPUSpatialContext',
        'Metric-free Cartesian lattice in native units.',
        {
          default: 'Cartesian discrete grid'
        }
      ),
      makeParam(
        'rayStarts',
        'GraphDataView<"sint32x3">',
        'Start rows in corner-based lattice ticks.',
        {
          required: true
        }
      ),
      makeParam(
        'rayEnds',
        'GraphDataView<"sint32x3">',
        'Exclusive end rows in the same units and order.',
        {
          required: true
        }
      ),
      makeParam('maximumIterations', 'number', 'Maximum terminal intervals per ray.', {
        default: 'width + height + depth'
      }),
      makeParam(
        'output',
        'GPUNestedEmptySpaceSkipTraversalOutput',
        'Packed hit rows on a buffer disjoint from the inputs.',
        {required: true}
      )
    ],
    outputs: [
      makeOutput(
        'hits',
        'GraphDataView<"uint32x4">',
        'One [cellIndex, iterationCount, complete, iterationLimitReached] row per ray.'
      )
    ],
    example: [
      "import type {GPUCommandGraph} from '@luma.gl/graph/gpu-core';",
      `import {GPUNestedEmptySpaceSkipTraversal, type GPUNestedEmptySpaceSkipTraversalProps} from '${IMPORT_PATH}';`,
      '',
      'export function addTraversal(',
      '  graph: GPUCommandGraph,',
      '  {input, rayStarts, rayEnds, output}: GPUNestedEmptySpaceSkipTraversalProps',
      '): void {',
      '  // Supply packed start and end rows at 256 ticks per cell.',
      '  graph.add(new GPUNestedEmptySpaceSkipTraversal({input, rayStarts, rayEnds, output}));',
      '}'
    ].join('\n'),
    preview: {
      kind: 'raster',
      caption: 'Aim across synthetic bricks to see first hits and unresolved rays.'
    },
    related: ['empty-space-skip', 'volume-voxelization'],
    reference: 'api/gpu-raster/operations-analysis',
    maturity: 'experimental'
  },
  {
    id: 'label-surface-nets',
    symbol: 'GPULabelSurfaceNets',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Label surface nets',
    summary: 'Extracts shared triangle interfaces between labels in a 3D categorical volume.',
    explanation:
      'Turn a segmented volume into one indexed mesh with a label pair on each triangle. Cell-constrained smoothing adjusts positions while preserving connectivity. Missing samples leave openings.',
    dataTypes: {input: [], output: []},
    useCases: ['transform', 'classify'],
    domains: ['three-d'],
    params: [
      makeParam(
        'grid',
        'GPULabelSurfaceNetsGrid',
        'Sample dimensions of the unit-spaced lattice.',
        {
          required: true
        }
      ),
      makeParam('labels', UINT, 'Packed labels, x fastest. The value 0xffffffff is missing.', {
        required: true
      }),
      makeParam('validity', UINT, 'Zero marks a missing sample.'),
      makeParam('maximumIterations', 'number', 'Maximum number of constrained smoothing sweeps.', {
        default: '0'
      }),
      makeParam(
        'spatialContext',
        'GPUSpatialContext',
        'Local planar context with a native metric.'
      ),
      makeParam('output', 'GPULabelSurfaceNetsOutput', 'Caller-owned mesh and status views.', {
        required: true
      })
    ],
    outputs: [
      makeOutput(
        'positions',
        'GraphDataView<"float32x3">',
        'Vertex positions in sample-index coordinates.'
      ),
      makeOutput(
        'triangles',
        'GraphDataView<"uint32x3">',
        'Vertex triples oriented from lower to higher label.'
      ),
      makeOutput('labelPairs', 'GraphDataView<"uint32x2">', 'Ascending label pair per triangle.'),
      makeOutput('sourceCellRows', UINT, 'Owning cell row per triangle, with x varying fastest.'),
      makeOutput(
        'status',
        'GPULabelSurfaceNetsStatus',
        'Stored and required counts, coverage and smoothing status.'
      )
    ],
    example: [
      "import type {GPUCommandGraph, GraphDataView} from '@luma.gl/graph/gpu-core';",
      `import {GPULabelSurfaceNets, type GPULabelSurfaceNetsOutput} from '${IMPORT_PATH}';`,
      '',
      'export function addLabelInterfaces(',
      '  graph: GPUCommandGraph,',
      '  labels: GraphDataView<"uint32">,',
      '  output: GPULabelSurfaceNetsOutput',
      '): void {',
      '  // Supply 9 × 7 × 9 labels and distinct one-row status views.',
      '  const grid = {nx: 9, ny: 7, nz: 9};',
      '  graph.add(new GPULabelSurfaceNets({grid, labels, maximumIterations: 4, output}));',
      '  // After submission, status.vertexCount and status.count give the stored prefixes.',
      '}'
    ].join('\n'),
    preview: {
      kind: 'tessellation',
      caption: 'Shared interfaces in a synthetic ball with two foreground labels.'
    },
    related: ['volume-isosurface', 'splat-to-mesh'],
    reference: 'api/gpu-raster/label-surface-nets',
    maturity: 'experimental'
  },
  {
    id: 'raster-connected-components',
    symbol: 'GPURasterConnectedComponents',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Raster connected components',
    summary: 'Labels connected groups of equal-class raster cells and measures each group.',
    explanation:
      'Choose edge or corner adjacency and optionally restrict the classes. An exhausted iteration budget yields partial groups, and table capacity can truncate rows. Extreme float32 sums can vary by backend, a non-finite sum yields a NaN mean, and nonzero value scales must pack as normal float32.',
    dataTypes: {input: ['raster'], output: ['raster', 'table']},
    useCases: ['classify', 'measure'],
    domains: ['ecology', 'remote-sensing'],
    params: [
      makeParam('grid', 'GPURasterMetadata', 'Affine grid in input cell order.', {required: true}),
      makeParam(
        'input',
        'GPURasterBufferBand<GPURasterComponentClassFormat>',
        'Packed integer class band, with optional validity and nodata.',
        {required: true}
      ),
      makeParam('connectivity', '4 | 8', 'Share edges only, or also corners.', {default: '4'}),
      makeParam(
        'labelMode',
        'GPURasterComponentLabelMode',
        'First cell index or zero-based rank.',
        {
          default: "'minimum-cell'"
        }
      ),
      makeParam(
        'foregroundClasses',
        'GraphDataView<GPURasterComponentClassFormat>',
        'Optional allowlist of up to 64 native class values.'
      ),
      makeParam('maximumIterations', 'number', 'Solver round budget from 1 to 1024.', {
        default: '32'
      }),
      makeParam(
        'valueBand',
        "GPURasterBufferBand<'float32'>",
        'Optional value band for count, sum and mean.'
      ),
      makeParam('parameters', UINT, 'Optional five-word nodata and value calibration settings.')
    ],
    outputs: [
      makeOutput('labels', UINT, 'Component label per cell, or 0xffffffff for excluded cells.'),
      makeOutput('validity', UINT, 'One for each eligible cell.'),
      makeOutput(
        'components',
        'GPURasterComponentTable',
        'First cells, classes, bounds, counts, optional statistics and status.'
      )
    ],
    example: [
      "import type {GPUCommandGraph} from '@luma.gl/graph/gpu-core';",
      "import type {GPURasterBufferBand, GPURasterMetadata} from '@luma.gl/graph/gpu-raster';",
      `import {GPURasterConnectedComponents, type GPURasterConnectedComponentsOutput} from '${IMPORT_PATH}';`,
      '',
      'declare const graph: GPUCommandGraph;',
      'declare const grid: GPURasterMetadata;',
      "declare const input: GPURasterBufferBand<'uint32'>;",
      'declare const output: GPURasterConnectedComponentsOutput;',
      '',
      "graph.add(new GPURasterConnectedComponents({grid, input, connectivity: 8, labelMode: 'dense', output}));",
      'const compiled = graph.compile();'
    ].join('\n'),
    preview: {
      kind: 'classification',
      seed: 19,
      caption: 'Compare edge and corner adjacency. Probe a component to see its size.'
    },
    related: ['patch-metrics', 'sieve', 'region-adjacency-graph'],
    reference: 'api/gpu-raster/raster-patches',
    maturity: 'experimental'
  },
  {
    id: 'raster-occupancy-frontiers',
    symbol: 'GPURasterOccupancyFrontiers',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Raster occupancy frontiers',
    summary: 'Labels regions of observed free cells bordering unknown space.',
    explanation:
      'Supply a 2D grid of categorical uint32 occupancy or sint32 log odds, including a horizontal slice from volume fusion. For log odds, negative means free, zero or positive means occupied, and zero validity marks unknown space. The frontier mask remains exact if the region table overflows or the solver exhausts its budget.',
    interpretation: {
      summary: 'Use the labels for region membership and the validity mask for frontier cells.',
      cautions: [
        {
          text: 'The grid limit is 1,073,741,823 cells, subject to device storage and dispatch limits. Table capacity ranges from zero through the cell count.'
        },
        {
          text: 'Overflow drops the largest representative IDs from the table. Solver exhaustion withholds the exact component count and can split regions.'
        }
      ]
    },
    dataTypes: {input: ['raster'], output: ['raster', 'table']},
    useCases: ['classify', 'measure'],
    domains: ['cartography', 'three-d'],
    params: [
      makeParam('grid', 'GPURasterMetadata', 'Affine grid in input cell order.', {required: true}),
      makeParam(
        'input',
        "GPURasterBufferBand<'uint32' | 'sint32'>",
        'Packed occupancy or log odds, with identity calibration and optional validity.',
        {required: true}
      ),
      makeParam('connectivity', '4 | 8', 'Use shared edges, or shared edges and corners.', {
        required: true
      }),
      makeParam('sourceIds', UINT, 'Optional source ID per cell.'),
      makeParam(
        'parameters',
        UINT,
        'Two packed words for native nodata in the uint32 route, updated per submission.'
      ),
      makeParam('maximumIterations', 'number', 'Solver round budget from 1 to 1024.', {
        default: '32'
      })
    ],
    outputs: [
      makeOutput('labels', UINT, 'Representative cell index, or 0xffffffff outside the frontier.'),
      makeOutput(
        'validity',
        UINT,
        'One for every frontier cell, including regions dropped from the table.'
      ),
      makeOutput(
        'frontiers',
        'GPURasterFrontierTable',
        'Representative cells, sizes, source IDs and scalar status views.'
      )
    ],
    example: [
      "import type {GPUCommandGraph} from '@luma.gl/graph/gpu-core';",
      "import type {GPURasterBufferBand, GPURasterMetadata} from '@luma.gl/graph/gpu-raster';",
      `import {GPURasterOccupancyFrontiers, type GPURasterOccupancyFrontiersOutput} from '${IMPORT_PATH}';`,
      '',
      'declare const graph: GPUCommandGraph;',
      'declare const grid: GPURasterMetadata;',
      "declare const input: GPURasterBufferBand<'uint32' | 'sint32'>;",
      'declare const output: GPURasterOccupancyFrontiersOutput;',
      '',
      'graph.add(new GPURasterOccupancyFrontiers({grid, input, connectivity: 8, output}));',
      'const compiled = graph.compile();'
    ].join('\n'),
    preview: {
      kind: 'classification',
      seed: 19,
      caption: 'Probe the colored frontiers. Change which cells count as unknown.'
    },
    related: ['raster-connected-components', 'patch-metrics'],
    reference: 'api/gpu-raster/raster-patches',
    maturity: 'experimental'
  },
  {
    id: 'contour-boxplot',
    symbol: 'GPUContourBoxplot',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Contour boxplot',
    summary:
      'Summarizes a raster ensemble with a median contour, uncertainty bands and per-member topology.',
    explanation:
      'Cut aligned scalar fields at a common isovalue and rank the regions by set band depth. The deepest region gives the median contour, and zero-depth members are flagged as outliers. Compare the central and non-outlier bands and the component and hole counts across members.',
    interpretation: {
      summary:
        'The band between two bounds is the area inside the upper region and outside the lower region.',
      cautions: [
        {text: 'Depth uses cells observed in every member and the caller’s epsilon.'},
        {text: 'The central band uses the deepest half of the retained members, rounded up.'},
        {
          text: 'Raster masks delimit the contours at cell edges. Solver exhaustion leaves some topology counts partial.'
        },
        {text: 'Nonzero band scales must pack as normal float32.'}
      ]
    },
    dataTypes: {input: ['raster'], output: ['raster', 'table']},
    useCases: ['measure', 'classify'],
    domains: ['remote-sensing', 'ecology'],
    params: [
      makeParam('grid', 'GPURasterMetadata', 'Shared affine grid with up to 65,536 cells.', {
        required: true
      }),
      makeParam(
        'members',
        "readonly GPURasterBufferBand<'float32'>[]",
        'Three to 16 packed bands in grid order, with optional validity.',
        {required: true}
      ),
      makeParam(
        'parameters',
        FLOAT,
        'Packed isovalue and epsilon. Zero epsilon requires exact containment.',
        {
          required: true
        }
      ),
      makeParam('maximumIterations', 'number', 'Topology round budget per solve, from 1 to 64.', {
        default: '16'
      })
    ],
    outputs: [
      makeOutput('depth', FLOAT, 'Accepted pair fraction for each member in input order.'),
      makeOutput('rank / outliers', UINT, 'Zero-based rank and zero-depth flag for each member.'),
      makeOutput('medianMember / median', UINT, 'Deepest member index and its binary region.'),
      makeOutput(
        'centralLower / centralUpper',
        UINT,
        'Intersection and union of the deepest half of the non-outliers.'
      ),
      makeOutput(
        'nonOutlierLower / nonOutlierUpper',
        UINT,
        'Intersection and union of all non-outlier regions.'
      ),
      makeOutput('validity', UINT, 'One per cell observed in all members with usable settings.'),
      makeOutput(
        'topology',
        "GPUContourBoxplotOutput['topology']",
        'Component count, hole count and exactness per member.'
      ),
      makeOutput(
        'status',
        'GPUContourBoxplotStatus',
        'Common cell count, completion, convergence and round diagnostics.'
      )
    ],
    example: [
      "import type {GraphDataView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';",
      "import type {GPURasterBufferBand, GPURasterMetadata} from '@luma.gl/graph/gpu-raster';",
      `import {GPUContourBoxplot, type GPUContourBoxplotOutput} from '${IMPORT_PATH}';`,
      '',
      'declare const graph: GPUCommandGraph;',
      'declare const grid: GPURasterMetadata;',
      "declare const members: readonly GPURasterBufferBand<'float32'>[];",
      "declare const parameters: GraphDataView<'float32'>; // packed isovalue and epsilon",
      'declare const output: GPUContourBoxplotOutput;',
      '',
      'graph.add(new GPUContourBoxplot({grid, members, parameters, output}));',
      'const compiled = graph.compile();'
    ].join('\n'),
    preview: {
      kind: 'contours',
      caption: 'Move the isovalue and epsilon across six synthetic raster members.'
    },
    related: ['raster-connected-components', 'isobands'],
    reference: 'api/gpu-raster/operations-analysis',
    maturity: 'experimental'
  },
  {
    id: 'raster-mask-polygons',
    symbol: 'GPURasterMaskPolygons',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Raster mask polygons',
    summary: 'Traces cell-edge polygons with holes from connected regions of equal raster class.',
    explanation:
      'Turn a land-cover or segmentation mask into polygon rings and class attributes. Use four-connectivity for shared edges or eight-connectivity to also join at corners. Each submission reports exact required counts and retains only whole polygons.',
    interpretation: {
      summary:
        'Each polygon represents one equal-class region. Its area uses the uniform cell area from the raster affine.',
      cautions: [
        {
          text: 'Rings may revisit a corner with eight-connectivity. Treat these contacts before using the output as simple-feature geometry.'
        },
        {
          text: 'Output is unsimplified. Affine placement must resolve cell edges in float32. Restoring a large local origin can fail if it collapses an edge in float64.'
        }
      ]
    },
    dataTypes: {input: ['raster'], output: ['polygons', 'table']},
    useCases: ['transform', 'classify'],
    domains: ['remote-sensing', 'cartography'],
    params: [
      makeParam('grid', 'GPURasterMetadata', 'Raster dimensions and affine.', {required: true}),
      makeParam(
        'input',
        'GPURasterBufferBand<"uint32">',
        'Packed raw classes with optional validity and identity calibration.',
        {required: true}
      ),
      makeParam('connectivity', '4 | 8', 'Join at shared edges, or at edges and corners.', {
        default: '4'
      }),
      makeParam('cellSizeMode', '"uniform"', 'Area uses a single affine cell area.', {
        default: '"uniform"'
      }),
      makeParam('parameters', FLOAT, 'Packed affine placement, cell area and raw nodata word.', {
        required: true
      }),
      makeParam(
        'output',
        'GPURasterMaskPolygonsOutput',
        'Caller-owned geometry and status views.',
        {
          required: true
        }
      )
    ],
    outputs: [
      makeOutput('positions', 'GraphDataView<"float32x2">', 'Interleaved XY of closed rings.'),
      makeOutput('ringOffsets', UINT, 'Offsets into positions, including the terminal offset.'),
      makeOutput('polygonOffsets', UINT, 'Offsets into rings, including the terminal offset.'),
      makeOutput('polygonClassValue', UINT, 'Raw class value per retained polygon.'),
      makeOutput('polygonArea', FLOAT, 'Net polygon area in square CRS units.'),
      makeOutput('sourceFeatureRows', UINT, 'First occupied row-major cell index per polygon.'),
      makeOutput(
        'status',
        'GPURasterMaskPolygonsStatus',
        'Written and required counts, overflow and completeness.'
      )
    ],
    example: [
      "import type {GPUCommandGraph} from '@luma.gl/graph/gpu-core';",
      "import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';",
      `import {GPURasterMaskPolygons, getGPURasterMaskPolygonsParameterValues, type GPURasterMaskPolygonsProps} from '${IMPORT_PATH}';`,
      '',
      'declare const graph: GPUCommandGraph;',
      "declare const ports: Pick<GPURasterMaskPolygonsProps, 'grid' | 'input' | 'output'>;",
      'const packed = getGPURasterMaskPolygonsParameterValues({noDataValue: 255}, ports.grid);',
      "const parameters = new GPUParameterBuffer(graph.device, {id: 'mask-parameters', format: 'float32', length: packed.length});",
      'graph.add(new GPURasterMaskPolygons({',
      '  ...ports, connectivity: 4, parameters: parameters.importToGraph(graph)',
      '}));',
      'const compiled = await graph.compileAsync();',
      'parameters.write(packed);',
      'compiled.encode(graph.device.commandEncoder, {parameters: undefined});'
    ].join('\n'),
    preview: {
      kind: 'polygons',
      caption: 'Trace a synthetic mask. Each highlighted cell marks one polygon.'
    },
    related: ['raster-connected-components', 'patch-metrics', 'isoband-rings'],
    reference: 'api/gpu-raster/operations-analysis',
    maturity: 'experimental'
  },
  {
    id: 'raster-to-points',
    symbol: 'GPURasterToPoints',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Raster cells to points',
    summary:
      'Compacts valid raster cells into points with calibrated values and original cell IDs.',
    explanation:
      'Convert a scalar band into a point list in the grid’s native frame. Rotation, shear and reflection follow the affine. The GPU retains the first eligible cells in raster row order when capacity is smaller than demand.',
    interpretation: {
      summary:
        'Bright dots are live output rows. Probe a source cell to see its original ID, the emitted value and the live count out of the required count.',
      cautions: [
        {
          text: 'Float32 XY can merge nearby centers at large coordinate magnitudes. Use a relative planar origin for small cells in a large grid CRS. Geographic horizontal axes require degrees. Placement uses the native frame without CRS transformation or longitude wrapping.'
        },
        {
          text: 'Grid axes are limited to 16,777,217 cells each, and total grid cells and point capacity are each capped at 1,073,741,824. Device buffer, binding and dispatch limits may be smaller. The packed axes must preserve a nonzero determinant and its sign, and each absolute placement term sum must fit 2^127.'
        },
        {
          text: 'Integer nodata is compared before float32 calibration, which can round large retained integer samples. A zero-length destination supports count-only operation. Scatter uses seven storage bindings and the count-only status path uses five.'
        }
      ]
    },
    dataTypes: {input: ['raster'], output: ['points', 'table']},
    useCases: ['transform'],
    domains: ['remote-sensing', 'cartography'],
    params: [
      makeParam('grid', 'GPURasterMetadata', 'Source dimensions, affine, registration and CRS.', {
        required: true
      }),
      makeParam(
        'values',
        'GPURasterBand',
        'Packed band or 32-bit scalar texture with Texture.SAMPLE.',
        {
          required: true
        }
      ),
      makeParam('spatialContext', 'GPUSpatialContext', 'Output frame and optional storage origin.'),
      makeParam('parameters', FLOAT, 'Six packed float32 affine placement words.', {
        required: true
      }),
      makeParam('output', 'GPURasterToPointsOutput', 'Equal-capacity columns and exact status.', {
        required: true
      })
    ],
    outputs: [
      makeOutput('positions', 'GraphDataView<"float32x2">', 'XY in the retained grid frame.'),
      makeOutput('values', FLOAT, 'Calibrated value of each retained cell.'),
      makeOutput('ids', UINT, 'Original zero-based, row-major raster cell ID.'),
      makeOutput('status.count', UINT, 'Live prefix length.'),
      makeOutput('status.requiredCount', UINT, 'Exact number of eligible cells.'),
      makeOutput('status.overflow', UINT, '1 when capacity omits eligible cells.')
    ],
    example: [
      "import type {GPUCommandGraph} from '@luma.gl/graph/gpu-core';",
      "import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';",
      `import {GPURasterToPoints, getGPURasterToPointsParameterValues, type GPURasterToPointsProps} from '${IMPORT_PATH}';`,
      '',
      'declare const graph: GPUCommandGraph;',
      "declare const ports: Pick<GPURasterToPointsProps, 'grid' | 'values' | 'output' | 'spatialContext'>;",
      'const packed = getGPURasterToPointsParameterValues(ports.grid, ports.spatialContext);',
      "const parameters = new GPUParameterBuffer(graph.device, {id: 'placement', format: 'float32', length: packed.length});",
      'const points = new GPURasterToPoints({...ports, parameters: parameters.importToGraph(graph)});',
      'graph.add(points);',
      'const compiled = await graph.compileAsync();',
      'parameters.write(packed);',
      'compiled.encode(graph.device.commandEncoder, {parameters: undefined});'
    ].join('\n'),
    preview: {
      kind: 'points',
      caption: 'Probe the points emitted from a synthetic raster with nodata holes.'
    },
    related: ['raster-sampling', 'raster-mask-polygons'],
    reference: 'api/gpu-raster/operations-analysis',
    maturity: 'experimental'
  },
  {
    id: 'raster-mask-polygon-simplification',
    symbol: 'GPURasterMaskPolygonSimplification',
    kind: 'class',
    importPath: SPATIAL_IMPORT_PATH,
    title: 'Raster mask polygon simplification',
    summary: 'Simplifies shared class boundaries in the live output of a raster mask polygonizer.',
    explanation:
      'Chain the simplifier after raster mask polygons in the same GPU graph. Both sides of a shared boundary use the same Douglas–Peucker vertex decisions. Each retained polygon keeps its closed rings, class, source cell row and cell-derived area.',
    interpretation: {
      summary:
        'The bright outlines show the simplified GPU rings over the original class cells. At zero tolerance the outlines follow the source rings.',
      cautions: [
        {
          text: 'Simplification is planar and tile-local. A positive tolerance requires nonzero packed XY magnitudes in [2^-16, 2^22]. Outside this window, after topology pair-list loss or when a shortcut fails topology checks, the source geometry is used.'
        },
        {
          text: 'Each port allows up to 1,310,720 position rows and 262,144 rings and polygons. The output keeps whole polygons under capacity pressure. Work and scratch are capacity-sized and depend on device allocation and binding limits, with eight storage bindings per shader stage required.'
        },
        {
          text: 'Topology repair uses four rounds and a final check. The default topology pair capacity is max(256, 4 × input position capacity). Original cell area may differ from simplified planar area.'
        }
      ]
    },
    dataTypes: {input: ['polygons', 'table'], output: ['polygons', 'table']},
    useCases: ['transform'],
    domains: ['remote-sensing', 'cartography'],
    params: [
      makeParam('input', 'GPURasterMaskPolygonsOutput', 'Polygonizer geometry and live status.', {
        required: true
      }),
      makeParam('parameters', FLOAT, 'Packed Douglas–Peucker tolerance in planar position units.', {
        required: true
      }),
      makeParam('spatialContext', 'GPUSpatialContext', 'Optional planar coordinate context.'),
      makeParam('simplifyBoundary', 'boolean', 'Allow simplification on unshared boundaries.', {
        default: 'false'
      }),
      makeParam('maximumIterations', 'number', 'Douglas–Peucker round budget from 1 to 1,024.', {
        default: '64'
      }),
      makeParam('topologyPairCapacity', 'number', 'Capacity of the topology candidate pair list.', {
        default: 'max(256, 4 * input.positions.length)'
      }),
      makeParam(
        'output',
        'GPURasterMaskPolygonSimplificationOutput',
        'Caller-owned geometry, attributes and status views.',
        {required: true}
      )
    ],
    outputs: [
      makeOutput('positions', 'GraphDataView<"float32x2">', 'Interleaved XY of closed rings.'),
      makeOutput('ringOffsets', UINT, 'Offsets into position rows, including the terminal offset.'),
      makeOutput('polygonOffsets', UINT, 'Offsets into ring rows, including the terminal offset.'),
      makeOutput('polygonClassValue', UINT, 'Original raster class per retained polygon.'),
      makeOutput('sourceFeatureRows', UINT, 'Original source cell row per retained polygon.'),
      makeOutput('sourcePolygonArea', FLOAT, 'Original class-cell area in square CRS units.'),
      makeOutput(
        'status',
        'GPURasterMaskPolygonSimplificationStatus',
        'Counts, completeness, topology overflow, approximation and line convergence.'
      )
    ],
    example: [
      "import type {GPUCommandGraph} from '@luma.gl/graph/gpu-core';",
      "import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';",
      "import {getGPULineSimplificationParameterValues} from '@luma-contributors/analysis/gpu-spatial-analysis';",
      `import {GPURasterMaskPolygonSimplification, type GPURasterMaskPolygonSimplificationOutput} from '${SPATIAL_IMPORT_PATH}';`,
      `import {GPURasterMaskPolygons, type GPURasterMaskPolygonsProps} from '${IMPORT_PATH}';`,
      '',
      'declare const graph: GPUCommandGraph;',
      'declare const polygonizer: GPURasterMaskPolygonsProps;',
      'declare const output: GPURasterMaskPolygonSimplificationOutput;',
      'const packed = getGPULineSimplificationParameterValues({tolerance: 0.8});',
      "const parameters = new GPUParameterBuffer(graph.device, {id: 'simplification-parameters', format: 'float32', length: packed.length});",
      'graph.add(new GPURasterMaskPolygons(polygonizer));',
      'graph.add(new GPURasterMaskPolygonSimplification({',
      '  input: polygonizer.output, parameters: parameters.importToGraph(graph), output',
      '}));',
      'const compiled = await graph.compileAsync();',
      'parameters.write(packed);',
      'compiled.encode(graph.device.commandEncoder, {parameters: undefined});'
    ].join('\n'),
    preview: {
      kind: 'polygons',
      caption: 'Move across the class mask to change the simplification tolerance.'
    },
    related: ['raster-mask-polygons'],
    reference: 'api/gpu-raster/operations-analysis',
    maturity: 'experimental'
  },
  {
    id: 'tile-seam-reconciliation',
    symbol: 'GPUTileSeamReconciliation',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Tile seam reconciliation',
    summary:
      'Joins eligible equal-class regions across tile seams and assigns minimum global cell IDs.',
    explanation:
      'Use disjoint tile cores with a common integer class format and choose whether localRegionKey includes class. Optional neighbour masks or matching watershed keys gate same-class border contacts. Snapshot-based rounds can need an extra round to confirm a deep chain and publish connected partial groups on exhaustion.',
    dataTypes: {input: ['raster'], output: ['raster']},
    useCases: ['classify'],
    domains: ['ecology', 'remote-sensing'],
    params: [
      makeParam('grid', 'GPURasterMetadata', 'Global affine grid in input cell order.', {
        required: true
      }),
      makeParam(
        'tiles',
        'readonly GPUTileSeamReconciliationTile[]',
        'Disjoint cores with labels, classes, optional certificates and seam evidence.',
        {required: true}
      ),
      makeParam('connectivity', '4 | 8', 'Share edges only, or also corners.', {default: '4'}),
      makeParam(
        'localRegionKey',
        "'label-and-class' | 'label'",
        'Group a tile region by label and class or by label alone.',
        {default: 'label-and-class'}
      ),
      makeParam('maximumIterations', 'number', 'Solver round budget from 1 to 1024.', {
        default: '32'
      })
    ],
    outputs: [
      makeOutput(
        'tiles',
        'readonly GPUTileSeamReconciliationTileOutput[]',
        'Per-core global minimum cell IDs and validity in input order.'
      ),
      makeOutput(
        'status',
        'GPUTileSeamReconciliationStatus',
        'Round count, convergence, exhaustion and input and output completeness.'
      )
    ],
    example: [
      "import type {GPUCommandGraph} from '@luma.gl/graph/gpu-core';",
      "import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';",
      `import {GPUTileSeamReconciliation, type GPUTileSeamReconciliationOutput, type GPUTileSeamReconciliationTile} from '${IMPORT_PATH}';`,
      '',
      'declare const graph: GPUCommandGraph;',
      'declare const grid: GPURasterMetadata;',
      'declare const tiles: readonly GPUTileSeamReconciliationTile[];',
      'declare const output: GPUTileSeamReconciliationOutput;',
      '',
      'graph.add(new GPUTileSeamReconciliation({grid, tiles, connectivity: 8, output}));',
      'const compiled = graph.compile();'
    ].join('\n'),
    preview: {
      kind: 'classification',
      caption: 'Compare corner joins and probe the global labels written across tile seams.'
    },
    related: ['raster-connected-components', 'watershed-segmentation', 'region-adjacency-graph'],
    reference: 'api/gpu-raster/raster-patches',
    maturity: 'experimental'
  },
  {
    id: 'watershed-seam-evidence',
    symbol: 'GPURasterWatershedSeamEvidence',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Watershed seam evidence',
    summary:
      'Maps resolved tile-local watershed labels to global marker keys for seam reconciliation.',
    explanation:
      'Supply one packed tile core and a sorted, unique table of positive local labels through 0xfffffffd. Each row applies to all occurrences of its label, and the caller supplies matching marker IDs across tiles. Zero is a valid key, 0xffffffff means no evidence, and a malformed table suppresses all keys and clears completeness.',
    dataTypes: {input: ['raster', 'table'], output: ['raster']},
    useCases: ['classify'],
    domains: ['ecology', 'remote-sensing'],
    params: [
      makeParam('labels', UINT, 'Packed row-major watershed labels for one halo-free tile core.', {
        required: true
      }),
      makeParam('inputComplete', 'GPUStatusScalar', 'One-word watershed convergence certificate.', {
        required: true
      }),
      makeParam(
        'markerLabels',
        UINT,
        'Strictly increasing local labels in [1, 0xfffffffd]. May be empty.',
        {
          required: true
        }
      ),
      makeParam('globalMarkerIds', UINT, 'One ID per table row. Use 0xffffffff for unknown IDs.', {
        required: true
      }),
      makeParam(
        'output',
        'GPURasterWatershedSeamEvidenceOutput',
        'Caller-owned key and validity planes plus one completion word.',
        {required: true}
      )
    ],
    outputs: [
      makeOutput('keys', UINT, 'One global key per cell, or 0xffffffff for missing evidence.'),
      makeOutput(
        'validity',
        UINT,
        'One per resolved local cell, including cells with unknown keys.'
      ),
      makeOutput(
        'status',
        '{complete: GPUStatusScalar}',
        'One for a converged watershed and well-formed table.'
      )
    ],
    example: [
      "import type {GPUCommandGraph, GraphDataView} from '@luma.gl/graph/gpu-core';",
      `import {GPURasterWatershedSeamEvidence, type GPURasterWatershedSeamEvidenceOutput, type GPURasterWatershedSegmentationProps} from '${IMPORT_PATH}';`,
      '',
      'declare const graph: GPUCommandGraph;',
      "declare const watershed: GPURasterWatershedSegmentationProps['output'];",
      "declare const markerLabels: GraphDataView<'uint32'>;",
      "declare const globalMarkerIds: GraphDataView<'uint32'>;",
      'declare const output: GPURasterWatershedSeamEvidenceOutput;',
      '',
      'graph.add(new GPURasterWatershedSeamEvidence({',
      '  labels: watershed.labels, inputComplete: watershed.status.converged,',
      '  markerLabels, globalMarkerIds, output',
      '}));',
      'const compiled = graph.compile();'
    ].join('\n'),
    interpretation: {
      summary: 'Matching keys can approve a join across an equal-class border contact.',
      cautions: [
        {text: 'The original labels and resolved validity still define tile-local membership.'},
        {text: 'WebGPU storage and dispatch limits bound tile and table sizes.'}
      ]
    },
    preview: {
      kind: 'classification',
      caption: 'Change the right tile’s marker IDs and probe the keys at the seam.'
    },
    related: ['tile-seam-reconciliation', 'watershed-segmentation'],
    reference: 'api/gpu-raster/raster-patches',
    maturity: 'experimental'
  },
  {
    id: 'patch-metrics',
    symbol: 'GPURasterPatchMetrics',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Patch metrics',
    summary:
      'Per-patch area, perimeter and bounding box of a labeled raster, for landscape metrics.',
    explanation:
      'Best after connected-component labeling to measure habitat patches, burn scars or lakes. Perimeter is an exact count of exposed pixel faces.',
    dataTypes: {input: ['raster'], output: ['table']},
    useCases: ['measure'],
    domains: ['ecology', 'remote-sensing'],
    params: [
      makeParam('grid', 'GPURasterMetadata', 'Grid of the label raster.', {required: true}),
      makeParam('labels', UINT, 'Patch label per pixel; 0 is background.', {required: true}),
      makeParam('mask', UINT, 'Per-pixel validity flags.'),
      makeParam('status', 'GPURasterPatchLabelsStatus', 'Status from the labeling step.'),
      makeParam('countRasterBorder', 'boolean', 'Count faces on the raster edge as perimeter.'),
      makeParam('output', 'GPURasterPatchMetricsOutput', 'Requested per-patch columns.', {
        required: true
      })
    ],
    outputs: [
      makeOutput('pixelCounts', UINT, 'Area in pixels per patch.'),
      makeOutput('areas', FLOAT, 'Area in CRS units squared (optional).'),
      makeOutput('perimeterFaceCounts', UINT, 'Exposed pixel faces per patch.'),
      makeOutput('perimeters', FLOAT, 'Perimeter in CRS units (optional).')
    ],
    example: makeExample({
      symbols: ['GPURasterPatchMetrics', 'makeGPURasterMetadata'],
      setup: [GRID_LINE, '// `labels` is a uint32 graph view from connected-component labeling.'],
      constructorSymbol: 'GPURasterPatchMetrics',
      props: [
        'grid,',
        'labels,',
        'output: {',
        `  pixelCounts: view('pixels', 'uint32', 1024),`,
        `  areas: view('areas', 'float32', 1024)`,
        '}'
      ]
    }),
    preview: {kind: 'raster', seed: 71, caption: 'Each patch gets area and perimeter.'},
    related: ['sieve', 'region-adjacency-graph', 'fractional-category-composition'],
    lensScenario: 'gpu-raster.raster-patch-metrics',
    reference: 'api/gpu-raster/raster-patches',
    maturity: 'stable'
  },
  {
    id: 'sieve',
    symbol: 'GPURasterSieve',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Sieve',
    summary: 'Removes or merges patches smaller than a pixel threshold, like gdal_sieve.',
    explanation:
      'Cleans speckle from a classification. `remove` zeroes small patches; `merge` gives them to their largest neighbor.',
    dataTypes: {input: ['raster'], output: ['raster']},
    useCases: ['transform', 'classify'],
    domains: ['remote-sensing', 'ecology', 'cartography'],
    params: [
      makeParam('grid', 'GPURasterMetadata', 'Grid of the label raster.', {required: true}),
      makeParam('labels', UINT, 'Patch label per pixel.', {required: true}),
      makeParam('patchCapacity', 'number', 'Maximum patch count.', {required: true}),
      makeParam('parameters', UINT, 'Packed minimum patch size.', {required: true}),
      makeParam('mode', 'GPURasterSieveMode', 'Remove or merge small patches.'),
      makeParam('connectivity', 'GPURasterSieveConnectivity', 'Patch connectivity, 4 or 8.'),
      makeParam('mask', UINT, 'Per-pixel validity flags.'),
      makeParam('output', 'GPURasterSieveOutput', 'Sieved labels and optional counts.', {
        required: true
      })
    ],
    outputs: [
      makeOutput('labels', UINT, 'Sieved labels; removed patches become 0.'),
      makeOutput('patchTargets', UINT, 'Final label of each patch (optional).'),
      makeOutput('sievedCount', UINT, 'Patches below the threshold (optional).')
    ],
    example: makeExample({
      symbols: ['getGPURasterSieveParameterValues', 'GPURasterSieve', 'makeGPURasterMetadata'],
      parameters: {
        format: 'uint32',
        values: 'getGPURasterSieveParameterValues({minimumPixels: 8})'
      },
      setup: [GRID_LINE, '// `labels` is a uint32 graph view of patch labels.'],
      constructorSymbol: 'GPURasterSieve',
      props: [
        'grid,',
        'labels,',
        'patchCapacity: 1024,',
        `mode: 'merge',`,
        'connectivity: 4,',
        `output: {labels: view('sieved', 'uint32', 512 * 512)}`
      ]
    }),
    preview: {
      kind: 'raster',
      seed: 72,
      caption: 'Small patches vanish into their neighbors.'
    },
    related: ['patch-metrics', 'fill-holes', 'raster-reclassify'],
    lensScenario: 'gpu-raster.raster-sieve',
    reference: 'api/gpu-raster/raster-patches',
    maturity: 'stable'
  },
  {
    id: 'instance-deduplication',
    symbol: 'GPUInstanceDeduplication',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Instance deduplication',
    summary:
      'Suppresses duplicate detection boxes or merges matching instance masks across raster tiles.',
    explanation:
      'Box mode handles up to 1,024 hard-NMS or 256 Soft-NMS detections, with serial selection and float32 rounding. Mask mode matches up to 256 instances on 16 tiles by overlap-window IoU, with 4,194,304 total tile cells and up to 32,640 retained pairs. Pair loss or exhaustion of the 64-round mask budget can leave a partial partition.',
    dataTypes: {input: ['raster', 'table'], output: ['table']},
    useCases: ['relate', 'classify'],
    domains: ['remote-sensing'],
    params: [
      makeParam('mode', "'boxes' | 'masks'", 'Choose box suppression or mask merging.', {
        required: true
      }),
      makeParam('boxes', "GraphDataView<'float32x4'>", 'Box mode: planar min and max coordinates.'),
      makeParam('scores', FLOAT, 'Box mode: one detection score per box.'),
      makeParam('classIds', UINT, 'Box mode: one class ID per box.'),
      makeParam('classAgnostic', 'boolean', 'Allow matches across classes.', {default: 'false'}),
      makeParam(
        'tiles',
        'readonly GPUInstanceDeduplicationMaskTile[]',
        'Mask mode: placed label bands.'
      ),
      makeParam('pairCapacity', 'number', 'Mask mode: maximum retained qualifying pairs.'),
      makeParam(
        'parameters',
        FLOAT,
        'Packed intersectionOverUnionThreshold, minimumScore and gaussianSigma.',
        {
          required: true
        }
      )
    ],
    outputs: [
      makeOutput('ids', UINT, 'Box mode: retained input rows in selection order.'),
      makeOutput('scores', FLOAT, 'Box mode: original or adjusted scores for the selected rows.'),
      makeOutput('globalIds', UINT, 'Mask mode: lowest global input row per component.'),
      makeOutput('mergedArea', UINT, 'Mask mode: distinct observed cells in each component.'),
      makeOutput(
        'status',
        'GPUInstanceDeduplicationOutput["status"]',
        'Mode-specific completeness and diagnostics.'
      )
    ],
    example: [
      "import type {GPUCommandGraph, GraphDataView} from '@luma.gl/graph/gpu-core';",
      "import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';",
      `import {GPUInstanceDeduplication, getGPUInstanceDeduplicationParameterValues, type GPUInstanceDeduplicationBoxOutput} from '${IMPORT_PATH}';`,
      '',
      'declare const graph: GPUCommandGraph;',
      "declare const boxes: GraphDataView<'float32x4'>;",
      "declare const scores: GraphDataView<'float32'>;",
      "declare const classIds: GraphDataView<'uint32'>;",
      'declare const output: GPUInstanceDeduplicationBoxOutput;',
      'const parameterBuffer = new GPUParameterBuffer(graph.device, {',
      "  id: 'dedup-parameters',",
      "  format: 'float32',",
      '  length: 3,',
      '  values: getGPUInstanceDeduplicationParameterValues({intersectionOverUnionThreshold: 0.4})',
      '});',
      'graph.add(new GPUInstanceDeduplication({',
      "  mode: 'boxes', boxes, scores, classIds,",
      '  parameters: parameterBuffer.importToGraph(graph), output',
      '}));'
    ].join('\n'),
    preview: {
      kind: 'polygons',
      seed: 13,
      caption: 'Scrub the IoU threshold to see which synthetic detections survive.'
    },
    related: ['image-segment-anything', 'region-adjacency-graph'],
    reference: 'api/gpu-raster/raster-patches',
    maturity: 'experimental'
  },
  {
    id: 'skeleton',
    symbol: 'GPURasterSkeleton',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Skeleton',
    summary: 'Thins a binary mask to a one-pixel centerline with Zhang-Suen thinning.',
    explanation:
      'Extracts road, river or crack centerlines from a mask. Iteration is bounded, and `status.converged` tells you whether it finished.',
    dataTypes: {input: ['raster'], output: ['raster']},
    useCases: ['transform', 'measure'],
    domains: ['hydrology', 'transport', 'cartography'],
    params: [
      makeParam('grid', 'GPURasterMetadata', 'Grid of the mask.', {required: true}),
      makeParam('input', UINT, 'Binary mask; nonzero is foreground.', {required: true}),
      makeParam('maximumIterations', 'number', 'Bounded number of thinning rounds.'),
      makeParam('output', '{skeleton}', 'skeleton and a converged status.', {required: true})
    ],
    outputs: [
      makeOutput('skeleton', UINT, 'One-pixel-wide centerline mask.'),
      makeOutput('status.converged', UINT, '1 when thinning reached a fixpoint.')
    ],
    example: makeExample({
      symbols: ['GPURasterSkeleton', 'makeGPURasterMetadata'],
      setup: [GRID_LINE, '// `mask` is a uint32 graph view, one row per pixel.'],
      constructorSymbol: 'GPURasterSkeleton',
      props: [
        'grid,',
        'input: mask,',
        'maximumIterations: 64,',
        `output: {skeleton: view('skeleton', 'uint32', 512 * 512), status: {converged: view('converged', 'uint32', 1)}}`
      ]
    }),
    preview: {kind: 'lines', seed: 73, caption: 'A thick shape thins to its spine.'},
    related: ['medial-axis', 'fill-holes', 'sieve'],
    lensScenario: 'gpu-raster.raster-skeleton',
    reference: 'api/gpu-raster/expansion-lenses',
    maturity: 'stable'
  },
  {
    id: 'road-extraction',
    symbol: 'addRoadExtractionRecipe',
    kind: 'recipe',
    importPath: IMPORT_PATH,
    title: 'Road extraction',
    summary:
      'Extracts road centerlines and a length-weighted routing network from a probability raster.',
    explanation:
      'High-confidence seeds grow through connected lower-confidence pixels. Closing fills small gaps before thinning, junction merging and spur pruning. Some two-pixel strokes and isolated 2 × 2 blocks can disappear during thinning.',
    dataTypes: {input: ['raster'], output: ['lines', 'network']},
    useCases: ['transform', 'route'],
    domains: ['remote-sensing', 'transport'],
    params: [
      makeParam('grid', 'GPURasterMetadata', 'Grid and authoritative affine.', {required: true}),
      makeParam('input', 'GPURasterBufferBand<"float32">', 'Road probabilities in [0, 1].', {
        required: true
      }),
      makeParam(
        'thresholds',
        FLOAT,
        'Two words: lowThreshold for growth, highThreshold for seeds.',
        {
          required: true
        }
      ),
      makeParam('parameters', FLOAT, 'Packed affine and minimumSpurLength.', {required: true}),
      makeParam('closingRadius', 'number', 'Gap-closing radius in pixels. Zero skips closing.', {
        default: '1'
      }),
      makeParam('maximumHysteresisIterations', 'number', 'Maximum reconstruction rounds.', {
        default: '64'
      }),
      makeParam('maximumThinningIterations', 'number', 'Maximum thinning rounds.', {default: '64'}),
      makeParam(
        'output',
        'GPURoadExtractionRecipeOutput',
        'Caller-owned geometry, CSR and status.',
        {
          required: true
        }
      )
    ],
    outputs: [
      makeOutput(
        'outputs',
        'GPURoadExtractionRecipeResult["outputs"]',
        'Skeleton, routing CSR, noding lines, stitchingMask values and validity, status.'
      ),
      makeOutput(
        'intermediates',
        'GPURoadExtractionRecipeResult["intermediates"]',
        'Hysteresis and closed masks.'
      ),
      makeOutput(
        'status',
        'GPURecipeStatusPort',
        'Per-stage completeness and convergence evidence.'
      ),
      makeOutput(
        'contributors',
        'readonly GPUCommandNodeProducer<never>[]',
        'Contributors in graph declaration order.'
      ),
      makeOutput(
        'estimatedCommandNodeCount',
        'number',
        'Upper bound on the expanded command graph.'
      )
    ],
    example: [
      "import type {GPUCommandGraph} from '@luma.gl/graph/gpu-core';",
      "import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';",
      `import {addRoadExtractionRecipe, getGPURoadExtractionThresholdValues, type GPURoadExtractionRecipeProps} from '${IMPORT_PATH}';`,
      '',
      'declare const graph: GPUCommandGraph;',
      'declare const device: GPUCommandGraph["device"];',
      'declare const props: Omit<GPURoadExtractionRecipeProps, "thresholds">;',
      'const values = getGPURoadExtractionThresholdValues({lowThreshold: 0.4, highThreshold: 0.75});',
      'const thresholds = new GPUParameterBuffer(device, {',
      '  id: "road-thresholds", format: "float32", length: values.length',
      '});',
      'thresholds.write(values);',
      'const {outputs} = addRoadExtractionRecipe(graph, {',
      '  ...props, thresholds: thresholds.importToGraph(graph)',
      '});',
      'const compiled = graph.compile();',
      '// Use outputs.routing for road costs or outputs.lines for planar noding.'
    ].join('\n'),
    preview: {
      kind: 'network',
      seed: 109,
      caption: 'Synthetic road probabilities and their extracted centerlines.'
    },
    related: [
      'road-endpoint-stitching',
      'skeleton',
      'morphological-reconstruction',
      'network-noding',
      'network-cost-matrix'
    ],
    reference: 'api/gpu-raster/expansion-lenses',
    maturity: 'experimental'
  },
  {
    id: 'road-tile-preparation',
    symbol: 'GPURoadTilePreparation',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Road probability tile preparation',
    summary: 'Extends road masks across tile seams before tracing the network.',
    explanation:
      'Follow eight-neighbour weak paths from strong seeds across side and corner seams. A two-pass square halo closes gaps within each supplied grade.',
    interpretation: {
      summary:
        'Probe the synthetic road mask to see which cells hysteresis reached or closing filled.',
      cautions: [
        {
          text: 'Up to 64 resident cores and 262,144 cells summed across padded windows, including holes and separate grades. The overview grid cell count fits uint32.'
        },
        {
          text: 'Cores must be disjoint within a grade. Supply grades explicitly. The preparation consumes probability bands supplied by the caller.'
        },
        {
          text: 'Closing radius is 0 to 8 pixels. Propagation is limited to 1 to 1,024 rounds per window and the aggregate graph command budget. WebGPU requires seven storage bindings per stage and 8 × 8 workgroups. Device binding and dispatch limits apply.'
        },
        {
          text: 'At the iteration limit, the masks retain reached cells with complete cleared. Invalid thresholds clear both masks while retaining observation validity.'
        }
      ]
    },
    dataTypes: {input: ['raster'], output: ['raster', 'table']},
    useCases: ['transform'],
    domains: ['remote-sensing', 'transport'],
    params: [
      makeParam(
        'grid',
        'Pick<GPURasterMetadata, "width" | "height">',
        'Shared overview grid extent.',
        {
          required: true
        }
      ),
      makeParam(
        'tiles',
        'readonly GPURoadTilePreparationTile[]',
        'Resident probability cores, half-open bounds and optional grades.',
        {required: true}
      ),
      makeParam('thresholds', FLOAT, 'Packed inclusive weak and strong thresholds in [0, 1].', {
        required: true
      }),
      makeParam('closingRadius', 'number', 'Square closing radius in pixels, from 0 to 8.', {
        default: '1'
      }),
      makeParam('maximumIterations', 'number', 'Propagation rounds per window, from 1 to 1,024.', {
        default: '64'
      }),
      makeParam(
        'output',
        'GPURoadTilePreparationOutput',
        'Caller-owned packed core masks and batch status words.',
        {required: true}
      )
    ],
    outputs: [
      makeOutput(
        'tiles',
        'readonly GPURoadTilePreparationMask[]',
        'Pre-closing mask, closed mask and observation validity per input core.'
      ),
      makeOutput(
        'status',
        'GPURoadTilePreparationOutput["status"]',
        'Threshold validity, completeness, convergence, rounds and limit flag.'
      )
    ],
    example: [
      "import type {GPUCommandGraph} from '@luma.gl/graph/gpu-core';",
      `import {GPURoadTilePreparation, type GPURoadTilePreparationProps} from '${IMPORT_PATH}';`,
      '',
      'declare const graph: GPUCommandGraph;',
      'declare const props: GPURoadTilePreparationProps;',
      'graph.add(new GPURoadTilePreparation(props));',
      '// Pass each core mask and batch status to addPreparedRoadExtractionRecipe.'
    ].join('\n'),
    preview: {
      kind: 'raster',
      caption: 'Probe a weak road chain and a two-cell gap crossing the same tile seam.'
    },
    related: ['road-extraction', 'road-endpoint-stitching', 'morphological-reconstruction'],
    reference: 'api/gpu-raster/expansion-lenses',
    maturity: 'experimental'
  },
  {
    id: 'road-endpoint-stitching',
    symbol: 'GPURoadEndpointStitching',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Road endpoint stitching',
    summary:
      'Joins extracted roads across tile borders and publishes a length-weighted routing network.',
    explanation:
      'Touching same-grade tiles can retrace their joined masks to reconstruct seam junctions. Explicit border attachments link tile-local nodes directly. Caller-supplied grades keep overlapping roads separate.',
    interpretation: {
      summary: 'The directed CSR contains live adjacency and length weights for routing.',
      cautions: [
        {
          text: 'Up to 64 tiles, 1,048,576 tile cells and 1,048,576 planned undirected edges or seam links. Each full retracing rectangle fits 262,144 cells including gaps. The global grid fits uint32. An optional localOrigin subtracts a common origin from positions. WebGPU requires eight storage bindings per stage, and shared command and device binding limits apply.'
        },
        {
          text: 'Prepare the probability cores together with GPURoadTilePreparation when weak roads or closing gaps cross a seam. Supply grades explicitly and apply travel restrictions separately. Thinning can erase small strokes. Costs exclude travel within contracted junctions.'
        },
        {
          text: 'Check complete before routing. Missing direct attachment maps, capacity loss or exhausted retracing budgets can yield partial output. Geographic and Web Mercator distances are approximate and require axis-aligned grids with ground-step components bounded by 2^126.'
        }
      ]
    },
    dataTypes: {input: ['raster', 'network'], output: ['network', 'table']},
    useCases: ['transform', 'route'],
    domains: ['remote-sensing', 'transport'],
    params: [
      makeParam('grid', 'GPURasterMetadata', 'Common lattice and global affine.', {required: true}),
      makeParam(
        'tiles',
        'readonly GPURoadEndpointStitchingTile[]',
        'Halo-free bounds, grade, network evidence and optional border attachment maps.',
        {required: true}
      ),
      makeParam('parameters', FLOAT, 'Packed global affine and minimumSpurLength.', {
        required: true
      }),
      makeParam(
        'cellSizeMode',
        'GPURasterCellSizeMode',
        'Affine units or approximate ground metres.',
        {
          default: 'uniform'
        }
      ),
      makeParam('spatialContext', 'GPUSpatialContext', 'Common frame and metric context.'),
      makeParam('maximumIterations', 'number', 'Pruning rounds per retraced component, 0 to 64.', {
        default: '8'
      }),
      makeParam(
        'maximumThinningIterations',
        'number',
        'Thinning rounds per retraced component, 1 to 1,024.',
        {default: '64'}
      ),
      makeParam(
        'output',
        'GPURoadEndpointStitchingOutput',
        'Caller-owned views sized by getGPURoadEndpointStitchingCapacity.',
        {required: true}
      )
    ],
    outputs: [
      makeOutput(
        'topology',
        'GPURoadEndpointStitchingOutput["topology"]',
        'Node positions and directed CSR with length weights.'
      ),
      makeOutput('nodes', 'GPURoadEndpointStitchingOutput["nodes"]', 'Live node count.'),
      makeOutput(
        'pieces',
        'GPURoadEndpointStitchingOutput["pieces"]',
        'Live undirected edge count.'
      ),
      makeOutput(
        'status',
        'GPURoadEndpointStitchingOutput["status"]',
        'Live arc count, completeness, overflow, convergence and approximation.'
      )
    ],
    example: [
      "import type {GPUCommandGraph} from '@luma.gl/graph/gpu-core';",
      "import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';",
      `import {GPURoadEndpointStitching, getGPURoadEndpointStitchingCapacity, getGPURasterSkeletonNetworkParameterValues, type GPURoadEndpointStitchingProps} from '${IMPORT_PATH}';`,
      '',
      'declare const graph: GPUCommandGraph;',
      'declare const props: Omit<GPURoadEndpointStitchingProps, "parameters" | "output">;',
      'declare function allocateOutput(capacity: ReturnType<typeof getGPURoadEndpointStitchingCapacity>): GPURoadEndpointStitchingProps["output"];',
      'const {grid, tiles, cellSizeMode, spatialContext, localOrigin} = props;',
      'const output = allocateOutput(getGPURoadEndpointStitchingCapacity(grid, tiles));',
      'const values = getGPURasterSkeletonNetworkParameterValues({grid, cellSizeMode, spatialContext, localOrigin});',
      'const parameters = new GPUParameterBuffer(graph.device, {id: "stitch-parameters", format: "float32", length: values.length});',
      'parameters.write(values);',
      'const stitching = new GPURoadEndpointStitching({...props, output, parameters: parameters.importToGraph(graph)});',
      'graph.add(stitching);',
      '// Use stitching.outputTopology in addRoadExtractionCostMatrix before compiling.'
    ].join('\n'),
    preview: {
      kind: 'network',
      seed: 109,
      caption: 'Probe the stitched routing nodes and their outgoing road lengths.'
    },
    related: [
      'road-extraction',
      'raster-skeleton-network',
      'tile-seam-reconciliation',
      'network-cost-matrix'
    ],
    reference: 'api/gpu-raster/expansion-lenses',
    maturity: 'experimental'
  },
  {
    id: 'raster-skeleton-network',
    symbol: 'GPURasterSkeletonNetwork',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Raster skeleton network',
    summary:
      'Turns a binary raster into a network of junctions, endpoints and traced edge polylines.',
    explanation:
      'Extract road or stream centerlines from a binary mask, and prune short terminal branches in bounded rounds. Isolated loops survive pruning. Edge lengths exclude travel within contracted junctions.',
    interpretation: {
      summary: 'Each edge follows cell centers between the attachments of its two network nodes.',
      cautions: [
        {
          text: 'Geographic and Web Mercator lengths are approximate and require axis-aligned grids. A ground-step component bound above 2^126 is refused.'
        },
        {
          text: 'Check completion before routing. An exhausted budget can leave a partial skeleton or partially pruned network.'
        }
      ]
    },
    dataTypes: {input: ['raster'], output: ['network', 'lines', 'table']},
    useCases: ['transform', 'measure'],
    domains: ['hydrology', 'transport', 'cartography'],
    params: [
      makeParam('grid', 'GPURasterMetadata', 'Shape and affine of the input mask.', {
        required: true
      }),
      makeParam(
        'input',
        'GPURasterBufferBand<"uint32">',
        'Nonzero valid cells form the foreground.',
        {required: true}
      ),
      makeParam('parameters', FLOAT, 'Packed affine and minimumSpurLength.', {required: true}),
      makeParam('uint32Parameters', UINT, 'One exact nodata word when input declares a sentinel.'),
      makeParam(
        'cellSizeMode',
        'GPURasterCellSizeMode',
        'Affine units or approximate WGS84 ground metres.',
        {default: 'uniform'}
      ),
      makeParam('maximumIterations', 'number', 'Pruning round budget, from 0 to 64.', {
        default: '8'
      }),
      makeParam('maximumThinningIterations', 'number', 'Thinning budget, from 1 to 1024.', {
        default: '64'
      }),
      makeParam(
        'output',
        'GPURasterSkeletonNetworkOutput',
        'Caller-owned node, edge and status views.',
        {required: true}
      )
    ],
    outputs: [
      makeOutput(
        'nodes',
        'GPURasterSkeletonNetworkOutput["nodes"]',
        'Node positions and count, requiredCount and overflow.'
      ),
      makeOutput(
        'edges',
        'GPURasterSkeletonNetworkOutput["edges"]',
        'Edge indices, packed polylines, lengths, attachments and capacity status.'
      ),
      makeOutput(
        'status',
        'GPURasterSkeletonNetworkStatus',
        'Completeness, convergence, pruning rounds and metric approximation.'
      )
    ],
    example: [
      "import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';",
      "import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';",
      "import {GPURasterSkeletonNetwork, getGPURasterSkeletonNetworkParameterValues} from '@luma-contributors/analysis/raster-analysis';",
      '',
      'const graph = new GPUCommandGraph(device);',
      '// Supply grid metadata, a mask without nodata, and output views in this graph.',
      'const values = getGPURasterSkeletonNetworkParameterValues({grid, minimumSpurLength: 3});',
      "const packed = new GPUParameterBuffer(device, {id: 'skeleton-parameters', format: 'float32', length: values.length});",
      'graph.add(new GPURasterSkeletonNetwork({',
      '  grid, input, parameters: packed.importToGraph(graph), maximumIterations: 8, output',
      '}));',
      'const compiled = await graph.compileAsync();',
      'packed.write(values);',
      'compiled.encode(device.commandEncoder, {parameters: undefined});'
    ].join('\n'),
    preview: {
      kind: 'network',
      seed: 73,
      caption: 'Probe an edge or prune short branches from the traced mask.'
    },
    related: ['skeleton', 'medial-axis', 'network-cost-matrix'],
    reference: 'api/gpu-raster/expansion',
    maturity: 'experimental'
  },
  {
    id: 'physarum-trail-network',
    symbol: 'addPhysarumTrailNetworkRecipe',
    kind: 'recipe',
    importPath: IMPORT_PATH,
    title: 'Physarum trail network',
    summary: 'Extracts a network and source-cell edge attachments from a deposited Physarum trail.',
    explanation:
      'Threshold valid trail concentrations, thin the mask and trace branches and loops. Read edge attachments in the original raster and check the aggregate certificate before using the full network.',
    interpretation: {
      summary: 'Each edge follows the trail between two source raster cells.',
      cautions: [
        {
          text: 'The grid limit is 262,144 cells, with up to 1,024 thinning and 64 pruning rounds. The recipe needs eight storage bindings per stage and inherits device, affine precision and command limits.'
        },
        {
          text: 'Thinning can erase isolated 2 × 2 blocks and some two-pixel strokes. Edge costs exclude travel inside contracted junctions.'
        },
        {
          text: 'Geographic and Web Mercator costs use approximate ground metres and need an axis-aligned affine. Zero-step replay requires a certificate for the retained snapshot.'
        }
      ]
    },
    dataTypes: {input: ['raster', 'terrain'], output: ['network', 'lines', 'table']},
    useCases: ['transform', 'measure'],
    domains: ['ecology'],
    params: [
      makeParam('grid', 'GPURasterMetadata', 'Source grid and authoritative affine.', {
        required: true
      }),
      makeParam('input', 'GPURasterBufferBand<"float32">', 'Raw trail and optional validity.', {
        required: true
      }),
      makeParam(
        'inputStatus',
        'GPUPhysarumTrailNetworkRecipeProps["inputStatus"]',
        'Step count, step-limit flag, invalid agents and optional snapshot certificate.',
        {required: true}
      ),
      makeParam(
        'threshold',
        FLOAT,
        'One finite cutoff. Valid cells strictly above it enter thinning.',
        {
          required: true
        }
      ),
      makeParam('parameters', 'GPUParameterBuffer<"float32">', '10 words seeded by the recipe.', {
        required: true
      }),
      makeParam('minimumSpurLength', 'number', 'Initial pruning threshold in edge length units.', {
        default: '0'
      }),
      makeParam('maximumThinningIterations', 'number', 'Thinning rounds from 1 to 1,024.', {
        default: '64'
      }),
      makeParam(
        'output',
        'GPURasterSkeletonNetworkOutput',
        'Caller-owned edges, nodes and status.',
        {
          required: true
        }
      )
    ],
    outputs: [
      makeOutput(
        'outputs',
        'GPURasterSkeletonNetworkOutput',
        'Geometry with source cells, counts and aggregate completeness.'
      ),
      makeOutput(
        'intermediates',
        'GPUPhysarumTrailNetworkRecipeResult["intermediates"]',
        'Guarded threshold mask and inherited validity.'
      ),
      makeOutput(
        'status',
        'GPURecipeStatusPort',
        'Named simulation, threshold and network evidence.'
      ),
      makeOutput(
        'contributors',
        'readonly GPUCommandNodeProducer<never>[]',
        'Recipe contributors in graph declaration order.'
      ),
      makeOutput(
        'estimatedCommandNodeCount',
        'number',
        'Upper bound on the expanded command graph.'
      )
    ],
    example: [
      "import type {GPUCommandGraph} from '@luma.gl/graph/gpu-core';",
      "import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';",
      `import {addPhysarumTrailNetworkRecipe, type GPUPhysarumTrailNetworkRecipeProps} from '${IMPORT_PATH}';`,
      '',
      'declare const graph: GPUCommandGraph;',
      'declare const props: Omit<GPUPhysarumTrailNetworkRecipeProps, "parameters">;',
      '// The trail producer has already been declared on this graph.',
      'const parameters = new GPUParameterBuffer(graph.device, {',
      '  id: "trail-affine", format: "float32", length: 10',
      '});',
      'const {outputs} = addPhysarumTrailNetworkRecipe(graph, {...props, parameters});',
      'const compiled = graph.compile();',
      '// Consume the live prefixes using outputs.nodes.status and outputs.edges.status.'
    ].join('\n'),
    preview: {
      kind: 'network',
      caption: 'A synthetic trail snapshot with a branching path and a closed loop.'
    },
    related: ['physarum-network', 'raster-skeleton-network', 'road-extraction'],
    reference: 'api/gpu-raster/expansion-lenses',
    maturity: 'experimental'
  },
  {
    id: 'medial-axis',
    symbol: 'GPURasterMedialAxis',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Medial axis',
    summary: 'Centers and Euclidean radii of the largest disks that fit inside a binary mask.',
    explanation:
      'Measures local width: river channels, corridors, road gaps. The radius at each axis pixel is the half-width in pixels.',
    dataTypes: {input: ['raster'], output: ['raster']},
    useCases: ['measure'],
    domains: ['hydrology', 'ecology', 'urban'],
    params: [
      makeParam('grid', 'GPURasterMetadata', 'Grid of the mask.', {required: true}),
      makeParam('input', UINT, 'Binary mask; nonzero is foreground.', {required: true}),
      makeParam('output', '{medialAxis}', 'Caller-owned medialAxis and radius views.', {
        required: true
      })
    ],
    outputs: [
      makeOutput('medialAxis', UINT, '1 at disk centers.'),
      makeOutput('radius', FLOAT, 'Disk radius in pixels at each center.')
    ],
    example: makeExample({
      symbols: ['GPURasterMedialAxis', 'makeGPURasterMetadata'],
      setup: [GRID_LINE, '// `mask` is a uint32 graph view.'],
      constructorSymbol: 'GPURasterMedialAxis',
      props: [
        'grid,',
        'input: mask,',
        'output: {',
        `  medialAxis: view('axis', 'uint32', 512 * 512),`,
        `  radius: view('radius', 'float32', 512 * 512)`,
        '}'
      ]
    }),
    preview: {kind: 'lines', seed: 74, caption: 'Axis pixels carry half-width.'},
    related: ['skeleton', 'fill-holes', 'patch-metrics'],
    lensScenario: 'gpu-raster.raster-medial-axis',
    reference: 'api/gpu-raster/expansion',
    maturity: 'stable'
  },
  {
    id: 'region-adjacency-graph',
    symbol: 'GPURasterRegionGraph',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Region adjacency graph',
    summary: 'Builds four-neighbor region adjacency and merges similar regions by mean difference.',
    explanation:
      'Turns over-segmented imagery into coherent objects. Fixed or adaptive thresholds merge neighbors in bounded rounds.',
    dataTypes: {input: ['raster'], output: ['network']},
    useCases: ['find-patterns', 'classify'],
    domains: ['remote-sensing', 'ecology'],
    params: [
      makeParam('grid', 'GPURasterMetadata', 'Grid of the label raster.', {required: true}),
      makeParam('labels', UINT, 'Region label per pixel.', {required: true}),
      makeParam('values', FLOAT, 'Pixel values to average per region.', {required: true}),
      makeParam('regionCount', 'number', 'Number of regions.', {required: true}),
      makeParam('mergeMode', '"fixed" | "adaptive"', 'Threshold rule for merging.'),
      makeParam('mergeThreshold', 'number', 'Mean-difference threshold.', {required: true}),
      makeParam('maximumIterations', 'number', 'Bounded merge rounds.', {required: true}),
      makeParam('output', '{adjacency}', 'adjacency, weights, mapping, status.', {required: true})
    ],
    outputs: [
      makeOutput('adjacency', UINT, 'Region pairs that touch.'),
      makeOutput('weights', FLOAT, 'Mean difference per adjacent pair.'),
      makeOutput('mapping', UINT, 'Final merged region for each region.'),
      makeOutput(
        'status',
        '{iterationLimitReached}',
        'iterationLimitReached: 1 when a further round would change the mapping.'
      )
    ],
    example: makeExample({
      symbols: ['GPURasterRegionGraph', 'makeGPURasterMetadata'],
      setup: [
        GRID_LINE,
        '// `labels` (uint32) and `values` (float32) are graph views; 256 regions.'
      ],
      constructorSymbol: 'GPURasterRegionGraph',
      props: [
        'grid,',
        'labels,',
        'values,',
        'regionCount: 256,',
        `mergeMode: 'adaptive',`,
        'mergeThreshold: 0.05,',
        'maximumIterations: 8,',
        `output: {adjacency: view('adjacency', 'uint32', 2048), weights: view('weights', 'float32', 1024), mapping: view('mapping', 'uint32', 256), status: view('status', 'uint32', 1)}`
      ]
    }),
    preview: {kind: 'network', seed: 75, caption: 'Regions are nodes; shared borders are edges.'},
    related: ['patch-metrics', 'watershed-segmentation', 'sieve'],
    lensScenario: 'gpu-raster.raster-region-graph',
    reference: 'api/gpu-raster/remote-sensing',
    maturity: 'stable'
  },
  {
    id: 'watershed-segmentation',
    symbol: 'GPURasterWatershedSegmentation',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Watershed segmentation',
    summary: 'Marker-controlled segmentation that floods a surface outward from seed labels.',
    explanation:
      'Splits touching objects such as crowns or cells. For up to 16,384 cells, choose FIFO or scikit-image 0.26.0 plateau ordering with explicit markers, zero compactness, watershed lines disabled, and matching masks and normal float32 elevations or zero. The rooted minimum-spanning forest supports larger rasters with its own plateau order.',
    dataTypes: {input: ['raster'], output: ['raster']},
    useCases: ['classify', 'find-patterns'],
    domains: ['hydrology', 'remote-sensing', 'ecology'],
    params: [
      makeParam('grid', 'GPURasterMetadata', 'Shared grid.', {required: true}),
      makeParam('input', 'GPURasterBand', 'Surface to flood, such as gradient or elevation.', {
        required: true
      }),
      makeParam('markers', UINT, 'Seed labels from 1 to 0xfffffffd. Zero means unmarked.', {
        required: true
      }),
      makeParam('connectivity', '4 | 8', 'Neighbor connectivity.', {default: '4'}),
      makeParam(
        'method',
        '"fifo" | "scikit-image" | "minimum-spanning-forest"',
        'Controls how competing markers claim plateau cells.',
        {default: '"fifo"'}
      ),
      makeParam('maximumSteps', 'number', 'Queue pops for FIFO or scikit-image flooding.', {
        default: 'Grid cell count'
      }),
      makeParam('maximumIterations', 'number', 'Forest contraction rounds, from 1 to 32.'),
      makeParam('output', '{labels, status}', 'Labels and convergence status.', {required: true})
    ],
    outputs: [
      makeOutput('labels', UINT, 'Segment label per pixel in the input grid order.'),
      makeOutput('status.converged', UINT, '1 when flooding or forest contraction finishes.'),
      makeOutput('status.iterationLimitReached', UINT, '1 when the work budget stops the run.')
    ],
    example: makeExample({
      symbols: ['GPURasterWatershedSegmentation', 'makeGPURasterBand', 'makeGPURasterMetadata'],
      setup: [
        'const grid = makeGPURasterMetadata({width: 128, height: 128, cellSize: 30});',
        PIXEL_COUNT_LINE,
        BAND_LINE,
        '// `markers` is a uint32 graph view of seed labels.'
      ],
      constructorSymbol: 'GPURasterWatershedSegmentation',
      props: [
        'grid,',
        `input: band('gradient'),`,
        'markers,',
        `method: 'scikit-image',`,
        'connectivity: 8,',
        `output: {labels: view('labels', 'uint32', n), status: {converged: view('converged', 'uint32', 1)}}`
      ]
    }),
    preview: {kind: 'flow-accumulation', seed: 76, caption: 'Seeds flood outward until they meet.'},
    related: ['morphological-reconstruction', 'region-adjacency-graph', 'walking-cost'],
    lensScenario: 'gpu-raster.raster-watershed-segmentation',
    reference: 'api/gpu-raster/expansion-lenses',
    maturity: 'stable'
  },
  {
    id: 'raster-object-classification',
    symbol: 'addRasterObjectClassificationRecipe',
    kind: 'recipe',
    importPath: IMPORT_PATH,
    title: 'Raster object classification',
    summary:
      'Classifies marker watershed segments from band means and shape, then traces equal-class regions as polygons.',
    explanation:
      'Supply 1–16 co-registered bands and a packed classification forest with one feature per band plus cell and exposed-face counts. Priority floods accept up to 16,384 cells, while the minimum-spanning-forest route uses its own plateau order and accepts up to 262,144 cells subject to device, aggregation and forest work limits.',
    interpretation: {
      summary:
        'The live run classifies sparse watershed segments and traces class regions with an illustrative tree.',
      cautions: [
        {text: 'Calibrated partial sums must remain finite in float32.'},
        {
          text: 'A band without valid support follows the missing route. A nonfinite mean with valid support suppresses the prediction.'
        },
        {
          text: 'Segment capacity is one to the grid cell count and retains the lowest IDs. Polygon capacities retain whole polygons.'
        }
      ]
    },
    dataTypes: {input: ['raster'], output: ['raster', 'polygons', 'table']},
    useCases: ['classify', 'transform'],
    domains: ['remote-sensing'],
    params: [
      makeParam('grid', 'GPURasterMetadata', 'Common raster dimensions and affine.', {
        required: true
      }),
      makeParam('input', 'GPURasterBand', 'Elevation band for the marker watershed.', {
        required: true
      }),
      makeParam('markers', UINT, 'One marker ID per cell. Eligible IDs span 1 to 0xfffffffd.', {
        required: true
      }),
      makeParam(
        'watershed',
        'GPURasterObjectClassificationRecipeProps["watershed"]',
        'Watershed method, connectivity and work budget.',
        {default: 'Four-neighbor scikit-image priority flood'}
      ),
      makeParam('bands', 'readonly GPURasterBand[]', 'Calibrated means in model feature order.', {
        required: true
      }),
      makeParam(
        'forest',
        'GPURasterObjectClassificationRecipeProps["forest"]',
        'Packed caller forest with one feature per band plus two shape features.',
        {required: true}
      ),
      makeParam(
        'polygonParameters',
        FLOAT,
        'Borrowed affine placement for replay, packed by the mask polygonizer.'
      ),
      makeParam(
        'localOrigin',
        'readonly [number, number]',
        'Fixed polygon origin. Supply this or polygonParameters.'
      )
    ],
    moreRequired: ['output'],
    outputs: [
      makeOutput(
        'outputs',
        'GPURasterObjectClassificationOutput',
        'Segment IDs, features, predictions, class raster and compact polygons.'
      ),
      makeOutput(
        'intermediates.segmentRows',
        UINT,
        'Feature row per cell. Cells without a row contain 0xffffffff.'
      ),
      makeOutput('status', 'GPURecipeStatusPort', 'Named status and completeness views.'),
      makeOutput(
        'contributors',
        'GPURasterObjectClassificationRecipeResult["contributors"]',
        'Contributors in declaration order.'
      ),
      makeOutput('estimatedCommandNodeCount', 'number', 'Upper bound on declared graph commands.')
    ],
    example: [
      "import type {GPUCommandGraph} from '@luma.gl/graph/gpu-core';",
      `import {addRasterObjectClassificationRecipe, type GPURasterObjectClassificationRecipeProps} from '${IMPORT_PATH}';`,
      '',
      'function classifyObjects(graph: GPUCommandGraph, props: GPURasterObjectClassificationRecipeProps) {',
      '  // Supply the common grid, elevation, markers, bands, packed forest and output views.',
      '  const {outputs, status} = addRasterObjectClassificationRecipe(graph, props);',
      '  return {classIds: outputs.classIds, polygons: outputs.polygons, status};',
      '}'
    ].join('\n'),
    preview: {
      kind: 'raster',
      caption: 'Probe watershed segments, tree predictions and class-region outlines.'
    },
    related: [
      'watershed-segmentation',
      'raster-zonal-statistics',
      'patch-metrics',
      'raster-mask-polygons'
    ],
    reference: 'api/gpu-raster/remote-sensing',
    maturity: 'experimental'
  },
  {
    id: 'raster-superpixels',
    symbol: 'GPURasterSuperpixels',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'SLIC superpixels',
    summary:
      'Clusters pixels by their image features and positions, with optional four-connected splitting.',
    explanation:
      'Supply 1–4 identity-calibrated float32 features in their intended distance units on one packed grid of up to 4,194,304 cells, with feature magnitudes at most 2^50 and device storage and dispatch limits. Compactness is zero or a positive float32 in [2^-58, 2^50] and weights pixel-index distance within an anchored 3-by-3 seed-tile search. Near ties can vary across backends, and connectivity exhaustion publishes the connected groups joined so far.',
    dataTypes: {input: ['raster', 'terrain'], output: ['table']},
    useCases: ['classify', 'find-patterns'],
    domains: ['remote-sensing'],
    params: [
      makeParam('grid', 'GPURasterMetadata', 'Source raster dimensions and affine.', {
        required: true
      }),
      makeParam(
        'bands',
        "readonly GPURasterBufferBand<'float32'>[]",
        'One to four packed, aligned features with optional per-band validity.',
        {required: true}
      ),
      makeParam('seedSpacing', 'number', 'Seed tile width and height in cells, from 1 to 32.', {
        required: true
      }),
      makeParam('parameters', FLOAT, 'Nine per-frame words for compactness and raw nodata.', {
        required: true
      }),
      makeParam(
        'connectivity',
        "4 | 'none'",
        'Split into four-connected groups or keep seed labels.',
        {
          default: '4'
        }
      ),
      makeParam('maximumIterations', 'number', 'Clustering rounds from 1 to 64.', {default: '10'}),
      makeParam(
        'maximumConnectivityIterations',
        'number',
        'Component rounds from 1 to 64 with four-connectivity.',
        {default: '32'}
      ),
      makeParam('output', 'GPURasterSuperpixelsOutput', 'Caller-owned raster and status views.', {
        required: true
      })
    ],
    outputs: [
      makeOutput(
        'labels',
        UINT,
        'Seed or minimum-cell component IDs. Missing cells use 0xffffffff.'
      ),
      makeOutput('validity', UINT, 'One for a usable labelled cell, including label zero.'),
      makeOutput(
        'status',
        'GPURasterSuperpixelsStatus',
        'Round count, convergence, exhaustion, completeness and approximation.'
      )
    ],
    example: makeExample({
      symbols: [
        'getGPURasterSuperpixelsParameterValues',
        'GPURasterSuperpixels',
        'makeGPURasterBand',
        'makeGPURasterMetadata'
      ],
      setup: [
        'const grid = makeGPURasterMetadata({width: 18, height: 18, cellSize: 1});',
        PIXEL_COUNT_LINE,
        BAND_LINE,
        "const status = (id: string) => view(id, 'uint32', 1);"
      ],
      parameters: {
        format: 'float32',
        values: 'getGPURasterSuperpixelsParameterValues({compactness: 0.25})'
      },
      constructorSymbol: 'GPURasterSuperpixels',
      props: [
        'grid,',
        "bands: [band('feature')],",
        'seedSpacing: 9,',
        "connectivity: 'none',",
        "output: {labels: view('labels', 'uint32', n), validity: view('validity', 'uint32', n), status: {iterationCount: status('rounds'), converged: status('converged'), iterationLimitReached: status('limit'), complete: status('complete'), approximation: status('approximation')}}"
      ]
    }),
    preview: {
      kind: 'classification',
      caption: 'Raise compactness to favor regular tiles over the stripe boundary.'
    },
    related: ['watershed-segmentation', 'raster-connected-components', 'region-adjacency-graph'],
    reference: 'api/gpu-raster/expansion',
    maturity: 'experimental'
  },
  {
    id: 'scalar-field-persistence',
    symbol: 'GPUScalarFieldPersistence',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Scalar-field persistence',
    summary:
      'Pairs raster minima or maxima with merge saddles and labels regions by their surviving births.',
    explanation:
      'Track when regions first appear and when they merge as a raster floods upward or downward. Raise the persistence cutoff to merge regions with shallow minima or low-prominence maxima.',
    dataTypes: {input: ['raster'], output: ['raster', 'table']},
    useCases: ['classify', 'summarize'],
    domains: ['hydrology', 'spatial-statistics'],
    params: [
      makeParam('grid', 'GPURasterMetadata', 'Grid of the scalar raster, up to 262,144 cells.', {
        required: true
      }),
      makeParam(
        'scalarField',
        'GPURasterBand',
        'Scalar samples, with optional validity and calibration.',
        {
          required: true
        }
      ),
      makeParam('connectivity', '4 | 8', 'Edge neighbors, or edges and diagonals.', {default: '4'}),
      makeParam(
        'filtration',
        "'sublevel' | 'superlevel'",
        'Visit low values or high values first.',
        {
          default: "'sublevel'"
        }
      ),
      makeParam('parameters', FLOAT, 'Packed float32 persistenceThreshold in calibrated units.', {
        required: true
      }),
      makeParam(
        'output',
        'GPUScalarFieldPersistenceOutput',
        'Caller-owned pairs, labels and status.',
        {
          required: true
        }
      )
    ],
    outputs: [
      makeOutput(
        'pairs',
        'GPUScalarFieldPersistencePairs',
        'Live birth and merge cells, values and count status.'
      ),
      makeOutput('labels', UINT, 'Surviving birth cell ID for each raster cell.')
    ],
    example: [
      "import type {GPUCommandGraph, GraphDataView} from '@luma.gl/graph/gpu-core';",
      "import type {GPURasterBand, GPURasterMetadata} from '@luma.gl/graph/gpu-raster';",
      `import {GPUScalarFieldPersistence, type GPUScalarFieldPersistenceOutput} from '${IMPORT_PATH}';`,
      '',
      'export function addPersistence(',
      '  graph: GPUCommandGraph,',
      '  grid: GPURasterMetadata,',
      '  scalarField: GPURasterBand,',
      '  parameters: GraphDataView<"float32">,',
      '  output: GPUScalarFieldPersistenceOutput',
      '): void {',
      '  // Write getGPUScalarFieldPersistenceParameterValues(0.1) into parameters before submission.',
      '  graph.add(new GPUScalarFieldPersistence({grid, scalarField, parameters, output}));',
      '}'
    ].join('\n'),
    preview: {
      kind: 'raster',
      caption: 'Raise the cutoff to merge regions across saddles.'
    },
    related: ['watershed-segmentation', 'region-adjacency-graph'],
    reference: 'api/gpu-raster/operations-analysis',
    maturity: 'experimental'
  },
  {
    id: 'segmentation-topology-cleanup',
    symbol: 'GPUSegmentationTopologyCleanup',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Segmentation topology cleanup',
    summary: 'Cleans segmentation islands, holes, class contacts and disconnected instances.',
    explanation:
      'Use a probability raster to remove low-persistence islands and fill short-lived holes with compatible neighboring labels. Named rules clear the lower-probability side of forbidden contacts, and each instance keeps its largest connected piece.',
    interpretation: {
      summary: 'Read the class and instance planes with validity and the completion flag.',
      cautions: [
        {text: 'The halo counts toward the 262,144-cell limit for a single raster.'},
        {text: 'Subnormal samples are missing. Subnormal thresholds invalidate the submission.'},
        {text: 'A hole can remain open at missing cells or when it lacks a compatible donor.'},
        {text: 'Solver exhaustion can publish a partial cleanup.'}
      ]
    },
    dataTypes: {input: ['raster'], output: ['raster', 'table']},
    useCases: ['classify', 'transform'],
    domains: ['remote-sensing', 'cartography'],
    params: [
      makeParam('grid', 'GPURasterMetadata', 'Input grid. With its halo, at most 262,144 cells.', {
        required: true
      }),
      makeParam(
        'probability',
        'GPURasterBufferBand<"float32">',
        'Identity-calibrated probabilities with optional validity and nodata.',
        {required: true}
      ),
      makeParam('classes', UINT, 'One class proposal per raster cell.', {required: true}),
      makeParam('instanceIds', UINT, 'One instance proposal per raster cell.', {required: true}),
      makeParam('instanceCount', 'number', 'Largest allowed instance ID, up to the cell count.', {
        required: true
      }),
      makeParam(
        'forbiddenAdjacencies',
        'readonly GPUSegmentationTopologyAdjacency[]',
        'Up to 32 unique named pairs of foreground classes.',
        {default: '[]'}
      ),
      makeParam('parameters', FLOAT, 'Packed probabilityThreshold and persistenceThreshold.', {
        required: true
      }),
      makeParam(
        'output',
        'GPUSegmentationTopologyCleanupOutput',
        'Caller-owned class, instance, validity and status views.',
        {required: true}
      )
    ],
    outputs: [
      makeOutput('classes', UINT, 'Cleaned class ID per cell. Zero denotes background.'),
      makeOutput('instanceIds', UINT, 'Retained instance ID per cell. Zero denotes background.'),
      makeOutput('validity', UINT, 'One for usable observations, including background.'),
      makeOutput(
        'status',
        'GPUSegmentationTopologyCleanupStatus',
        'Completion, convergence, iteration limit and count.'
      )
    ],
    example: [
      "import type {GPUCommandGraph} from '@luma.gl/graph/gpu-core';",
      "import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';",
      `import {GPUSegmentationTopologyCleanup, getGPUSegmentationTopologyCleanupParameterValues, type GPUSegmentationTopologyCleanupProps} from '${IMPORT_PATH}';`,
      '',
      'export function addCleanup(',
      '  graph: GPUCommandGraph,',
      '  props: Omit<GPUSegmentationTopologyCleanupProps, "parameters">',
      ') {',
      '  const values = getGPUSegmentationTopologyCleanupParameterValues(0.5, 0.1);',
      '  const parameters = new GPUParameterBuffer(graph.device, {',
      '    id: "cleanup-cutoffs", format: "float32", length: values.length, values',
      '  });',
      '  graph.add(new GPUSegmentationTopologyCleanup({',
      '    ...props, parameters: parameters.importToGraph(graph)',
      '  }));',
      '  return parameters;',
      '}'
    ].join('\n'),
    preview: {kind: 'raster', caption: 'Cleaned classes over a synthetic probability raster.'},
    related: ['scalar-field-persistence', 'watershed-segmentation', 'raster-connected-components'],
    reference: 'api/gpu-raster/operations-analysis',
    maturity: 'experimental'
  },
  {
    id: 'tiled-segmentation-topology-cleanup',
    symbol: 'GPUTiledSegmentationTopologyCleanup',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Tiled segmentation topology cleanup',
    summary:
      'Joins evidenced instances at tile seams and repairs connectivity and eligible holes on the global grid.',
    explanation:
      'Pass disjoint tile cores with local cleanup planes and status. Multiple cores require the same evidence mode on every tile. Same-class cells can join across a shared edge when the caller supplies a neighbour bit or matching watershed keys.',
    interpretation: {
      summary: 'Read global classes and instance IDs with validity and the completion flag.',
      cautions: [
        {text: 'A single tile copies its planes and status words exactly.'},
        {
          text: 'The grid is limited to 262,144 cells including its exterior halo, with at most 256 cores and 32 named forbidden class pairs.'
        },
        {
          text: 'Each adapter solve accepts 1 to 64 rounds. The layout and budget must fit 32,768 graph commands. Multi-tile runs need eight storage bindings and 256-thread workgroups.'
        },
        {
          text: 'Samples and thresholds use signed zero or normal float32 values in [0, 1]. Gaps and missing observations are barriers.'
        },
        {
          text: 'Prior local cleanup can change global persistence relative to cleanup of the original monolithic proposals.'
        },
        {text: 'Incomplete input certificates or exhausted solves can leave partial output.'}
      ]
    },
    dataTypes: {input: ['raster'], output: ['raster', 'table']},
    useCases: ['classify', 'transform'],
    domains: ['remote-sensing', 'cartography'],
    params: [
      makeParam('grid', 'GPURasterMetadata', 'Global affine grid in input row order.', {
        required: true
      }),
      makeParam(
        'probability',
        'GPURasterBufferBand<"float32">',
        'Packed identity-calibrated probabilities with optional validity and nodata.',
        {required: true}
      ),
      makeParam(
        'tiles',
        'readonly GPUTiledSegmentationTopologyCleanupTile[]',
        'Disjoint cores with cleanup outputs and evidence for multi-tile runs.',
        {required: true}
      ),
      makeParam('parameters', FLOAT, 'Packed probabilityThreshold and persistenceThreshold.', {
        required: true
      }),
      makeParam(
        'forbiddenAdjacencies',
        'readonly GPUSegmentationTopologyAdjacency[]',
        'Up to 32 unique named pairs of foreground classes.',
        {default: '[]'}
      ),
      makeParam('maximumIterations', 'number', 'Round budget from 1 to 64 for each solve.', {
        default: '32'
      }),
      makeParam(
        'output',
        'GPUTiledSegmentationTopologyCleanupOutput',
        'Caller-owned dense global class, instance, validity and status views.',
        {required: true}
      )
    ],
    outputs: [
      makeOutput('classes', UINT, 'Cleaned class per global cell. Zero denotes background.'),
      makeOutput('instanceIds', UINT, 'Global instance IDs. Hole fills inherit the donor ID.'),
      makeOutput('validity', UINT, 'One for usable cells, including background. Gaps are missing.'),
      makeOutput(
        'status',
        'GPUSegmentationTopologyCleanupStatus',
        'One-row views for iterationCount, converged, iterationLimitReached and complete.'
      )
    ],
    example: [
      "import type {GPUCommandGraph} from '@luma.gl/graph/gpu-core';",
      `import {GPUTiledSegmentationTopologyCleanup, type GPUTiledSegmentationTopologyCleanupProps} from '${IMPORT_PATH}';`,
      '',
      'declare const graph: GPUCommandGraph;',
      'declare const props: GPUTiledSegmentationTopologyCleanupProps;',
      '',
      'graph.add(new GPUTiledSegmentationTopologyCleanup(props));',
      'const compiled = graph.compile();'
    ].join('\n'),
    preview: {
      kind: 'classification',
      caption: 'Probe instance IDs across four tiles and adjust the cuts to reopen the hole.'
    },
    related: [
      'segmentation-topology-cleanup',
      'tile-seam-reconciliation',
      'watershed-segmentation'
    ],
    reference: 'api/gpu-raster/operations-analysis',
    maturity: 'experimental'
  },
  {
    id: 'extrema-pyramid',
    symbol: 'GPURasterExtremaPyramid',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Extrema pyramid',
    summary: 'Min/max mipmap of a raster band for fast range queries, peaks and culling.',
    explanation:
      'Answers "what is the highest cell in this region?" in a few lookups. Each level stores the exact minimum and maximum of a block, doubling in size per level.',
    dataTypes: {input: ['raster', 'terrain'], output: ['raster']},
    useCases: ['index', 'summarize'],
    domains: ['hydrology', 'three-d'],
    params: [
      makeParam('grid', 'GPURasterMetadata', 'Grid of the band.', {required: true}),
      makeParam('input', 'GPURasterBand', 'Band to summarize.', {required: true}),
      makeParam('firstBlockSize', 'number', 'Pixel block size of level 0.'),
      makeParam('levelCount', 'number', 'Number of pyramid levels.'),
      makeParam('footprint', 'GPURasterExtremaPyramidFootprint', 'Block footprint rule.'),
      makeParam('output', 'GPURasterExtremaPyramidViews', 'maximum, minimum or combined.', {
        required: true
      })
    ],
    outputs: [
      makeOutput('maximum', FLOAT, 'Block maxima for every level (optional).'),
      makeOutput('minimum', FLOAT, 'Block minima for every level (optional).'),
      makeOutput('combined', FLOAT, 'Interleaved min and max (optional).')
    ],
    example: makeExample({
      symbols: ['GPURasterExtremaPyramid', 'makeGPURasterBand', 'makeGPURasterMetadata'],
      setup: [
        GRID_LINE,
        PIXEL_COUNT_LINE,
        BAND_LINE,
        '// `maximum` and `minimum` are float32 views sized by the pyramid layout.'
      ],
      constructorSymbol: 'GPURasterExtremaPyramid',
      props: [
        'grid,',
        `input: band('dem'),`,
        'firstBlockSize: 4,',
        'levelCount: 5,',
        'output: {maximum, minimum}'
      ]
    }),
    preview: {kind: 'terrain', seed: 77, caption: 'Each level keeps block min and max.'},
    related: ['raster-profile', 'raster-sampling', 'rank-filter'],
    lensScenario: 'gpu-raster.raster-extrema-pyramid',
    reference: 'api/gpu-raster/operations-analysis',
    maturity: 'stable'
  },

  // Cost and movement -------------------------------------------------------------------------
  {
    id: 'walking-cost',
    symbol: 'GPURasterWalkingCost',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Walking cost',
    summary:
      'Least-cost travel over terrain with a slope-aware walking model and surface friction.',
    explanation:
      'Best for hiking time, emergency access and wildlife movement. The model is Tobler or a GRASS-style energy model; costs relax to a fixpoint from the source cells.',
    dataTypes: {input: ['terrain', 'raster'], output: ['raster']},
    useCases: ['route', 'simulate'],
    domains: ['hydrology', 'ecology', 'transport'],
    params: [
      makeParam('grid', 'GPURasterMetadata', 'Shared grid.', {required: true}),
      makeParam('elevation', 'GPURasterBufferBand', 'Elevation band.', {required: true}),
      makeParam('friction', 'GPURasterBufferBand', 'Surface friction band.', {required: true}),
      makeParam('sources', UINT, 'Source cell indices.', {required: true}),
      makeParam(
        'parameters',
        'GraphDataView<"float32">',
        'Friction weight, GRASS terms and georeference, packed by a helper.',
        {required: true}
      ),
      makeParam(
        'model',
        '{kind: "tobler"} | {kind: "grass", coefficients, downhillSlopeThreshold}',
        'Energy model.'
      ),
      makeParam('maximumIterations', 'number', 'Bounded relaxation rounds.'),
      makeParam('output', '{costs}', 'costs, validity and a converged status.', {required: true})
    ],
    outputs: [
      makeOutput('costs', FLOAT, 'Accumulated cost from the nearest source.'),
      makeOutput('validity', UINT, '1 where a cost was found.'),
      makeOutput('status.converged', UINT, '1 when relaxation reached a fixpoint.')
    ],
    example: makeExample({
      symbols: ['GPURasterWalkingCost', 'makeGPURasterBand', 'makeGPURasterMetadata'],
      setup: [
        GRID_LINE,
        PIXEL_COUNT_LINE,
        BAND_LINE,
        '// `sources` is a uint32 view of start cell indices.'
      ],
      constructorSymbol: 'GPURasterWalkingCost',
      props: [
        'grid,',
        `elevation: band('dem'),`,
        `friction: band('land-cover-friction'),`,
        'sources,',
        'parameters, // getGPURasterWalkingCostParameterValues({frictionWeight: 1}, grid)',
        `model: {kind: 'tobler'},`,
        'maximumIterations: 256,',
        `output: {costs: view('costs', 'float32', n), validity: view('valid', 'uint32', n), status: {converged: view('converged', 'uint32', 1)}}`
      ]
    }),
    preview: {kind: 'isochrones', seed: 81, caption: 'Slope bends the reach of a walker.'},
    related: ['raster-profile', 'weighted-overlay', 'watershed-segmentation'],
    lensScenario: 'gpu-raster.raster-walking-cost',
    reference: 'api/gpu-raster/expansion-lenses',
    maturity: 'stable'
  },

  // Reprojection and remote sensing -----------------------------------------------------------
  {
    id: 'raster-window',
    symbol: 'GPURasterWindow',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Decoded raster window',
    summary: 'Publishes decoded raster samples and validity as ordered, GPU-resident bands.',
    explanation:
      'Pass a decoded numeric loaders.gl window to publish its selected bands on the clipped grid. The adapter accepts mixed planar and homogeneous layouts, retains calibration and registration, and applies nodata, alpha and supplied masks.',
    interpretation: {
      summary:
        'Read per-band validity for usable samples and available bounds for coverage. `status.complete` certifies publication of the clipped window.',
      cautions: [
        {
          text: 'The input is limited to 16,000,000 cells and 256 bands. Staging is limited to 134,217,728 bytes, including validity and status, before device limits.'
        },
        {
          text: 'The clipped affine must yield finite world coordinates at all four extremal sample centers. Integer samples widen exactly and float64 rounds to float32.'
        }
      ]
    },
    dataTypes: {input: ['raster'], output: ['raster']},
    useCases: ['transform'],
    domains: ['remote-sensing', 'data-engineering'],
    params: [
      makeParam('raster', 'NumericRasterData', 'Decoded georeferenced numeric raster payload.', {
        required: true
      }),
      makeParam(
        'window',
        'RasterWindowOptions',
        'Band order, halo and core bounds, and alpha selection.',
        {default: '{}'}
      ),
      makeParam(
        'output',
        'GPURasterWindowOutput',
        'Exact-length value, validity and status views.',
        {
          required: true
        }
      )
    ],
    outputs: [
      makeOutput(
        'bands',
        'readonly GPURasterWindowBandOutput[]',
        'Packed values and validity views in selected order.'
      ),
      makeOutput('status.complete', UINT, 'One row. 1 means the clipped window was published.')
    ],
    example: [
      `import {Buffer} from '@luma.gl/core';`,
      `import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';`,
      `import {describeRasterWindow, GPURasterWindow} from '${IMPORT_PATH}';`,
      '',
      `const graph = new GPUCommandGraph(device);`,
      `const raster = await source.getRasterForRegion(region);`,
      `const window = {bands: [1, 0]};`,
      `const {bands, pixelCount} = describeRasterWindow(raster, window);`,
      `const usage = Buffer.STORAGE | Buffer.COPY_DST;`,
      `const resident = new GPURasterWindow({raster, window, output: {`,
      `  bands: bands.map(({id, format}) => ({`,
      `    values: createTransientView(graph, id, format, pixelCount, usage),`,
      `    validity: createTransientView(graph, id + '-valid', 'uint32', pixelCount, usage)`,
      `  })),`,
      `  status: {complete: createTransientView(graph, 'complete', 'uint32', 1, usage)}`,
      `}});`,
      `graph.add(resident);`,
      `const compiled = await graph.compileAsync();`,
      `compiled.encode(device.commandEncoder, {parameters: undefined});`
    ].join('\n'),
    preview: {kind: 'raster', seed: 97, caption: 'Masked samples in a decoded raster window.'},
    related: ['raster-reprojection', 'tile-mosaic-reprojection', 'raster-mosaic'],
    reference: 'api/gpu-raster/remote-sensing',
    maturity: 'stable'
  },
  {
    id: 'raster-reprojection',
    symbol: 'GPURasterReprojection',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Raster reprojection',
    summary: 'Resamples a band onto another grid, pulling each destination pixel from the source.',
    explanation:
      'Aligns rasters on a common grid or projection before combining them. Nearest with `output.labels` preserves identity-calibrated integer labels. Keys cubic and Lanczos-3 can overshoot and reject participating calibrated values above 2^122 in magnitude.',
    dataTypes: {input: ['raster'], output: ['raster']},
    useCases: ['transform'],
    domains: ['remote-sensing', 'cartography'],
    params: [
      makeParam('sourceGrid', 'GPURasterMetadata', 'Grid of the input band.', {required: true}),
      makeParam('destinationGrid', 'GPURasterMetadata', 'Grid to resample onto.', {required: true}),
      makeParam('input', 'GPURasterBand', 'Band to resample.', {required: true}),
      makeParam(
        'inverseProjection',
        'CompiledProjection',
        'Destination-to-source coordinate transform.'
      ),
      makeParam(
        'method',
        'GPURasterReprojectionMethod',
        'Nearest, bilinear, Keys cubic or Lanczos-3.',
        {
          default: '"bilinear"'
        }
      ),
      makeParam('noDataPolicy', '"propagate" | "renormalize"', 'How missing taps are handled.', {
        default: '"propagate"'
      }),
      makeParam('output', 'GPURasterReprojectionOutput', 'Destination grid outputs.', {
        required: true
      })
    ],
    outputs: [
      makeOutput('values', FLOAT, 'Resampled value per destination pixel.'),
      makeOutput('validity', UINT, '1 where interpolation produced a usable sample.'),
      makeOutput('labels', 'GraphDataView<"uint32" | "sint32">', 'Optional exact nearest labels.')
    ],
    example: makeExample({
      symbols: ['GPURasterReprojection', 'makeGPURasterBand', 'makeGPURasterMetadata'],
      setup: [
        'const sourceGrid = makeGPURasterMetadata({width: 512, height: 512, cellSize: 30});',
        'const destinationGrid = makeGPURasterMetadata({width: 600, height: 600, cellSize: 25});',
        `const input = makeGPURasterBand(view('src', 'float32', 512 * 512), sourceGrid);`
      ],
      constructorSymbol: 'GPURasterReprojection',
      props: [
        'sourceGrid,',
        'destinationGrid,',
        'input,',
        `method: 'cubic',`,
        `noDataPolicy: 'renormalize',`,
        `output: {values: view('dst', 'float32', 600 * 600), validity: view('dst-valid', 'uint32', 600 * 600)}`
      ]
    }),
    preview: {kind: 'raster', seed: 91, caption: 'Pixels pulled onto a new grid.'},
    related: ['tile-mosaic-reprojection', 'conservative-remapping', 'raster-registration'],
    lensScenario: 'gpu-raster.raster-reprojection',
    reference: 'api/gpu-raster/expansion',
    maturity: 'stable'
  },
  {
    id: 'rpc00b-forward',
    symbol: 'GPURPC00BForward',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'RPC00B ground-to-image transform',
    summary:
      'Projects normalized ground points to tile-relative line and sample for one RPC00B camera.',
    explanation:
      'Supply a decoded camera and normalized longitude, latitude and ellipsoidal height. One dispatch evaluates up to 11,184,789 rows, subject to device binding limits. Float32 accuracy depends on normalization, the tile origin and coefficient conditioning.',
    interpretation: {
      summary: 'Read line and sample relative to the image tile using the chosen pixel convention.',
      cautions: [
        {
          text: 'A zero validity flag writes NaN in both coordinates. The GPU rejects denominators within its roundoff bound even at zero requested tolerance.'
        },
        {
          text: 'Check image coverage and the camera calibration envelope before using the projected coordinates.'
        }
      ]
    },
    dataTypes: {input: ['points'], output: ['table']},
    useCases: ['transform'],
    domains: ['remote-sensing', 'cartography'],
    params: [
      makeParam(
        'positions',
        'GraphDataView<"float32x3">',
        'Packed normalized longitude, latitude and ellipsoidal height.',
        {
          required: true
        }
      ),
      makeParam(
        'spatialContext',
        'GPUSpatialContext',
        'Geographic context of the camera ground coordinates.'
      ),
      makeParam('parameters', FLOAT, '121 float32 words from getGPURPC00BParameterValues.', {
        required: true
      }),
      makeParam(
        'output',
        'GPURPC00BForwardOutput',
        'Caller-owned dense output views with one row per input.',
        {
          required: true
        }
      )
    ],
    outputs: [
      makeOutput(
        'lineSample',
        'GraphDataView<"float32x2">',
        'Tile-relative line and sample in pixels.'
      ),
      makeOutput('validity', UINT, '1 for a finite result with usable denominators, else 0.')
    ],
    example: [
      `import {Buffer} from '@luma.gl/core';`,
      `import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';`,
      `import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';`,
      `import {getGPURPC00BParameterValues, GPURPC00BForward} from '${IMPORT_PATH}';`,
      '',
      `const graph = new GPUCommandGraph(device, {id: 'rpc00b-demo'});`,
      `const coefficients = (term: number) => Array.from({length: 20}, (_, index) => Number(index === term));`,
      `const values = getGPURPC00BParameterValues({`,
      `  groundOffset: [-120, 35, 512], groundScale: [0.125, 0.25, 128],`,
      `  imageOffset: [40000.125, 40000.25], imageScale: [8, 8],`,
      `  lineNumerator: coefficients(2), lineDenominator: coefficients(0),`,
      `  sampleNumerator: coefficients(1), sampleDenominator: coefficients(0)`,
      `}, {imageOrigin: [40000, 40000]});`,
      `const camera = new GPUParameterBuffer(device, {id: 'camera', format: 'float32', length: values.length});`,
      `const ground = device.createBuffer({data: Float32Array.of(0, 0, 0), usage: Buffer.STORAGE});`,
      `const handle = graph.importBuffer({id: 'ground', byteLength: ground.byteLength, usage: ground.usage}, ground);`,
      `graph.add(new GPURPC00BForward({`,
      `  positions: graph.createDataView(handle, {format: 'float32x3', length: 1}),`,
      `  parameters: camera.importToGraph(graph),`,
      `  output: {lineSample: createTransientView(graph, 'image', 'float32x2', 1),`,
      `    validity: createTransientView(graph, 'validity', 'uint32', 1)}`,
      `}));`,
      `const compiled = await graph.compileAsync();`,
      `camera.write(values);`,
      `compiled.encode(device.commandEncoder, {parameters: undefined});`
    ].join('\n'),
    preview: {kind: 'points', caption: 'Synthetic pinhole near pixel 40,000.'},
    related: ['raster-reprojection'],
    reference: 'api/gpu-raster/expansion',
    maturity: 'experimental'
  },
  {
    id: 'raster-gcp-warp',
    symbol: 'GPURasterGCPWarp',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Raster ground-control-point warp',
    summary: 'Georeferences a raster band using paired image and ground control points.',
    explanation:
      'Fit one planar affine from at least three finite controls, then use its inverse to place the image on a ground grid. The destination affine can change between submissions.',
    interpretation: {
      summary: 'The host fit reports signed ground residuals and RMS over the supplied controls.',
      cautions: [
        {
          text: 'The image design must have rank 3 and the ground transform rank 2, with a relative tolerance of 1e-12 and a float64 solve-error floor for the fitted transform.'
        },
        {
          text: 'Nonzero image axis spans from the first control must be at least 2^-1022. Origin rounding must shift each source axis by less than half a pixel, and the packed inverse must remain nonsingular.'
        },
        {text: 'Destination axes allow up to 2^24 + 1 cells, subject to grid and device limits.'},
        {
          text: 'Cubic and Lanczos-3 allow up to 2^24 cells per source axis and reject participating calibrated magnitudes above 2^122. Renormalization rejects near-zero signed weight sums.'
        },
        {
          text: 'Check destination validity before reading values or optional native nearest labels.'
        }
      ]
    },
    dataTypes: {input: ['raster'], output: ['raster', 'table']},
    useCases: ['transform'],
    domains: ['remote-sensing', 'cartography'],
    params: [
      makeParam(
        'sourceGrid',
        'Pick<GPURasterMetadata, "width" | "height" | "pixelInterpretation">',
        'Source shape and pixel convention. Control points determine its affine.',
        {required: true}
      ),
      makeParam('destinationGrid', 'GPURasterMetadata', 'Grid in the controls’ ground frame.', {
        required: true
      }),
      makeParam(
        'controlPoints',
        'readonly RasterGroundControlPoint[]',
        'At least three paired image and ground positions.',
        {required: true}
      ),
      makeParam('input', 'GPURasterBand', 'One resident band with interpolation support.', {
        required: true
      }),
      makeParam(
        'method',
        'GPURasterReprojectionMethod',
        'Nearest, bilinear, Keys cubic or Lanczos-3.',
        {default: '"bilinear"'}
      ),
      makeParam('noDataPolicy', '"propagate" | "renormalize"', 'How missing taps are handled.', {
        default: '"propagate"'
      }),
      makeParam('parameters', FLOAT, 'Optional 20-word destination affine replay buffer.'),
      makeParam('output', 'GPURasterGCPWarpOutput', 'Caller-owned destination grid outputs.', {
        required: true
      })
    ],
    outputs: [
      makeOutput('values', FLOAT, 'Sampled value per destination cell. Invalid cells are NaN.'),
      makeOutput('validity', UINT, 'One on valid destination cells and zero elsewhere.'),
      makeOutput(
        'labels',
        'GraphDataView<"uint32" | "sint32">',
        'Optional exact integer nearest labels.'
      )
    ],
    example: makeExample({
      symbols: ['GPURasterGCPWarp', 'makeGPURasterBand', 'makeGPURasterMetadata'],
      setup: [
        'const sourceGrid = makeGPURasterMetadata({width: 5, height: 4});',
        'const destinationGrid = makeGPURasterMetadata({width: 3, height: 2, cellSize: 1.5, origin: [4.75, -4.5]});',
        'const controlPoints = [',
        '  {image: [0, 0], ground: [0, 0]}, {image: [4, 0], ground: [8, -4]},',
        '  {image: [0, 4], ground: [4, -8]}, {image: [4, 4], ground: [12, -12]}',
        '] as const;',
        `const input = makeGPURasterBand(view('src', 'float32', 20), sourceGrid);`
      ],
      constructorSymbol: 'GPURasterGCPWarp',
      props: [
        'sourceGrid, destinationGrid, controlPoints, input,',
        `output: {values: view('dst', 'float32', 6), validity: view('dst-valid', 'uint32', 6)}`
      ]
    }),
    preview: {
      kind: 'raster',
      seed: 91,
      caption: 'Pan a ground grid over a synthetic sheared image.'
    },
    related: ['raster-reprojection', 'raster-registration', 'conservative-remapping'],
    reference: 'api/gpu-raster/expansion',
    maturity: 'experimental'
  },
  {
    id: 'tile-mosaic-reprojection',
    symbol: 'GPURasterTileReprojection',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Tile mosaic reprojection',
    summary: 'Assembles resident tiles on the GPU and resamples them onto a destination grid.',
    explanation:
      'Assembles resident tiles on a shared source lattice. Automatic selection encloses projected filter support in one clipped rectangle. Keep filter support resident and check `candidateOverflow` for window capacity loss.',
    dataTypes: {input: ['raster'], output: ['raster']},
    useCases: ['transform'],
    domains: ['remote-sensing', 'cartography', 'data-engineering'],
    params: [
      makeParam('sourceGrid', 'GPURasterMetadata', 'Grid of the full mosaic.', {required: true}),
      makeParam('destinationGrid', 'GPURasterMetadata', 'Grid to resample onto.', {required: true}),
      makeParam(
        'sources',
        'readonly GPURasterReprojectionSourceTile[]',
        'Ordered resident tiles with source-grid pixel bounds and a band.',
        {required: true}
      ),
      makeParam(
        'inverseProjection',
        'CompiledProjection',
        'Destination-to-source coordinate transform.'
      ),
      makeParam(
        'method',
        'GPURasterReprojectionMethod',
        'Nearest, bilinear, Keys cubic or Lanczos-3.',
        {
          default: '"bilinear"'
        }
      ),
      makeParam('noDataPolicy', '"propagate" | "renormalize"', 'How missing taps are handled.', {
        default: '"propagate"'
      }),
      makeParam(
        'maximumSourceWindowCellCount',
        'number',
        'Opt into automatic source windows and cap their rectangular area in cells.'
      ),
      makeParam(
        'output',
        'GPURasterTileReprojectionOutput',
        'Destination grid outputs and status.',
        {
          required: true
        }
      )
    ],
    outputs: [
      makeOutput('values', FLOAT, 'Resampled value per destination pixel.'),
      makeOutput('validity', UINT, '1 where interpolation produced a usable sample.'),
      makeOutput('labels', 'GraphDataView<"uint32" | "sint32">', 'Optional exact nearest labels.'),
      makeOutput(
        'status.candidateOverflow',
        UINT,
        'One row, required in automatic mode. 1 means capacity loss.'
      )
    ],
    example: makeExample({
      symbols: ['GPURasterTileReprojection', 'makeGPURasterBand', 'makeGPURasterMetadata'],
      setup: [
        'const sourceGrid = makeGPURasterMetadata({width: 512, height: 512});',
        'const destinationGrid = makeGPURasterMetadata({width: 128, height: 128, origin: [64.25, -64.25]});',
        'const tileGrid = makeGPURasterMetadata({width: 256, height: 256});'
      ],
      constructorSymbol: 'GPURasterTileReprojection',
      props: [
        'sourceGrid,',
        'destinationGrid,',
        `sources: [{pixelBounds: [0, 0, 256, 256], input: makeGPURasterBand(view('tile', 'float32', 256 * 256), tileGrid)}],`,
        `method: 'lanczos-3',`,
        'maximumSourceWindowCellCount: 133 * 133,',
        `output: {values: view('mosaic', 'float32', 128 * 128), validity: view('mosaic-valid', 'uint32', 128 * 128),`,
        `  status: {candidateOverflow: view('window-overflow', 'uint32', 1)}}`
      ]
    }),
    preview: {kind: 'cells', seed: 92, caption: 'Resident tiles on a common source lattice.'},
    related: ['raster-reprojection', 'conservative-remapping', 'fill-nodata'],
    lensScenario: 'gpu-raster.raster-tile-reprojection',
    reference: 'api/gpu-raster/tile-reprojection',
    maturity: 'stable'
  },
  {
    id: 'raster-orthorectification',
    symbol: 'GPURasterOrthorectification',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'DEM-backed orthorectification',
    summary:
      'Resamples a sensor band onto a geographic grid using an RPC00B camera and terrain heights.',
    explanation:
      'Supply a caller-decoded RPC00B camera, a resident image band and a DEM in meters. The camera projects each destination cell using the bilinear DEM height and an optional signed geoid correction. Sample the image with nearest, bilinear or Keys cubic interpolation.',
    interpretation: {
      summary: 'Use values where validity is one. Invalid cells contain NaN and validity zero.',
      cautions: [
        {
          text: 'Use WGS84 longitude/latitude degrees on one continuous branch. Both ground grids can omit CRS metadata, or both must resolve to WGS84. An orthometric DEM needs a matching geoid lattice with N = ellipsoidal minus orthometric height.'
        },
        {
          text: 'Supply the image halo. Out-of-bounds or invalid nonzero taps invalidate the cell. Cubic rejects participating magnitudes above 2^122. Use local tiles for subpixel work.'
        },
        {
          text: 'Destination and geoid grids allow 11,184,789 cells each. Image and DEM grids allow 33,554,368 cells and axes up to 2^24. Device limits can be lower. The geoid path uses 52 scratch bytes per destination cell, plus any band conversion planes.'
        },
        {
          text: 'Occlusion correction, projected ground grids and automatic grid selection remain open. The staged GDAL comparisons use synthetic data.'
        }
      ]
    },
    dataTypes: {input: ['raster'], output: ['raster']},
    useCases: ['transform'],
    domains: ['remote-sensing', 'cartography'],
    params: [
      makeParam('input', 'GPURasterBand', 'Resident sensor image band.', {required: true}),
      makeParam(
        'elevation',
        'GPURasterBand & GPUVerticalDatumMetadata',
        'Resident elevation band in calibrated meters.',
        {required: true}
      ),
      makeParam('elevationGrid', 'GPURasterMetadata', 'DEM dimensions and WGS84 affine.', {
        required: true
      }),
      makeParam('elevationVerticalDatum', 'string', 'Ellipsoidal or the named orthometric datum.', {
        required: true
      }),
      makeParam(
        'geoid',
        'GPURasterOrthorectificationGeoid',
        'Matching lattice and signed undulations for orthometric heights.'
      ),
      makeParam('destinationGrid', 'GPURasterMetadata', 'WGS84 destination lattice.', {
        required: true
      }),
      makeParam('method', 'OrthorectificationMethod', 'Nearest, bilinear or Keys cubic.', {
        default: '"bilinear"'
      }),
      makeParam(
        'parameters',
        FLOAT,
        '149 float32 words for the camera, grids and point or area pixel convention.',
        {required: true}
      )
    ],
    moreRequired: ['imageWidth', 'imageHeight', 'output'],
    outputs: [
      makeOutput('values', FLOAT, 'Resampled calibrated image value or NaN.'),
      makeOutput('validity', UINT, 'One for each usable destination sample.')
    ],
    example: `import {getGPURasterOrthorectificationParameterValues, GPURasterOrthorectification, type GPURasterOrthorectificationProps, type RPC00BModel} from '${IMPORT_PATH}';
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';

// Caller-owned image, elevation, output views and WGS84 grids.
declare const model: RPC00BModel;
declare const raster: Pick<GPURasterOrthorectificationProps, 'input' | 'imageWidth' |
  'imageHeight' | 'elevation' | 'elevationGrid' | 'destinationGrid' | 'output'>;
const values = getGPURasterOrthorectificationParameterValues({
  model, elevationGrid: raster.elevationGrid, destinationGrid: raster.destinationGrid
});
const parameters = new GPUParameterBuffer(device, {
  id: 'rpc', format: 'float32', length: values.length
});
graph.add(new GPURasterOrthorectification({
  ...raster, elevationVerticalDatum: 'ellipsoidal', method: 'bilinear',
  parameters: parameters.importToGraph(graph)
}));
const compiled = await graph.compileAsync();
parameters.write(values);
compiled.encode(device.commandEncoder, {parameters: undefined});`,
    preview: {kind: 'raster', caption: 'Synthetic sensor image and its terrain-corrected grid.'},
    related: ['raster-reprojection', 'tile-mosaic-reprojection', 'datum-grid-transform'],
    reference: 'api/gpu-raster/remote-sensing',
    maturity: 'experimental'
  },
  {
    id: 'rpc-point-transform',
    symbol: 'CPURPCPixelToGeographicOperation',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Fixed-height RPC point transforms',
    summary: 'Locates image pixels on a fixed ellipsoidal-height surface with an RPC00B camera.',
    explanation:
      'Supply a decoded RPC00B camera and one height per pixel. The named CPU inverse reports the residual and stop reason for every row. Use `RPC00BTransform` for binary64 point queries in either direction.',
    interpretation: {
      summary: 'Use converged = 1 to accept an estimate. The residual is measured in image pixels.',
      cautions: [
        {
          text: 'Use tile-relative line/sample and ellipsoidal heights in meters. Inversion finds a local root on the camera longitude branch.'
        },
        {
          text: 'Each row allows 0–64 accepted Newton updates and up to eight trials per update. The 1,048,576-row cap allows 40 MiB of dense inverse output before executor copies.'
        },
        {
          text: 'Float32 graph coordinates can lose precision. Convergence requires a usable Jacobian at the rounded point and both the actual and stored residual to meet tolerance.'
        },
        {
          text: 'A valid candidate can remain after budget exhaustion or singularity. Use the caller’s calibration footprint and longitude branch when interpreting points.'
        }
      ]
    },
    dataTypes: {input: ['points', 'table'], output: ['points', 'table']},
    useCases: ['transform'],
    domains: ['remote-sensing'],
    params: [
      makeParam('model', 'RPC00BModel', 'Caller-decoded RPC00B camera.', {required: true}),
      makeParam(
        'imageOrigin',
        'RPC00BLineSample',
        'Full-image index of the tile’s first pixel center.',
        {default: '[0, 0]'}
      ),
      makeParam(
        'pixelInterpretation',
        "'point' | 'area'",
        'Point pixel centers or area pixel-corner coordinates.',
        {default: '"point"'}
      ),
      makeParam('lineSample', 'string', 'Named float32x2 tile-relative line/sample rows.', {
        required: true
      }),
      makeParam(
        'ellipsoidalHeights',
        'string',
        'Distinct named float32 ellipsoidal height rows in meters.',
        {required: true}
      ),
      makeParam(
        'denominatorTolerance',
        'number',
        'Relative denominator cancellation tolerance in [0, 1).',
        {default: '1e-6'}
      ),
      makeParam(
        'maximumIterations',
        'number',
        'Accepted updates per point, from zero through 64.',
        {default: '20'}
      ),
      makeParam(
        'maximumReprojectionResidual',
        'number',
        'Inclusive Euclidean pixel residual for convergence.',
        {default: '1e-6'}
      )
    ],
    moreRequired: ['pointCount'],
    outputs: [
      makeOutput('ground', 'float32x3', 'Longitude, latitude and height in input order.'),
      makeOutput(
        'reprojectionResidual',
        'float32',
        'Euclidean reprojection residual at the published point, in pixels.'
      ),
      makeOutput('validity', 'uint32', 'One when the published candidate and residual are finite.'),
      makeOutput(
        'status',
        'CPURPCPixelToGeographicOperationProps["output"]["status"]',
        'Five named uint32 diagnostic columns, one word per input row.'
      )
    ],
    example: `import {CPURPCPixelToGeographicOperation, type RPC00BModel} from '${IMPORT_PATH}';

// graph already declares lineSample (float32x2) and ellipsoidalHeights (float32).
declare const model: RPC00BModel;
graph.add(new CPURPCPixelToGeographicOperation({
  model, pointCount: 128, lineSample: 'lineSample', ellipsoidalHeights: 'ellipsoidalHeights',
  output: {
    ground: 'ground', reprojectionResidual: 'residual', validity: 'validity',
    status: {
      iterationCount: 'iterations', converged: 'converged',
      iterationLimitReached: 'limit', singularJacobian: 'singular', stalled: 'stalled'
    }
  }
}));`,
    preview: {
      kind: 'points',
      caption: 'Probe pixel residuals for an illustrative fixed-height camera.'
    },
    related: ['raster-reprojection', 'tile-mosaic-reprojection'],
    reference: 'api/gpu-raster/remote-sensing',
    maturity: 'partial'
  },
  {
    id: 'raster-mosaic',
    symbol: 'GPURasterMosaic',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Raster mosaic',
    summary: 'Composites aligned multiband scenes into one raster with a source index per pixel.',
    explanation:
      'Align scenes first with `GPURasterReprojection` or `GPURasterTileReprojection`. Use priority, quality, acquisition date or a per-band median, with optional edge feathering and direct-overlap radiometric balancing. Extreme float32 feather weights can drop contributions, and near-cancelling corrections can vary across GPUs.',
    dataTypes: {input: ['raster'], output: ['raster', 'table']},
    useCases: ['transform'],
    domains: ['remote-sensing', 'cartography'],
    params: [
      makeParam('grid', 'GPURasterMetadata', 'Shared affine grid of the source scenes.', {
        required: true
      }),
      makeParam(
        'sources',
        'readonly GPURasterMosaicSource[]',
        'Aligned bands in priority order, with optional clear masks and edge distances.',
        {required: true}
      ),
      makeParam(
        'rule',
        'GPURasterMosaicRule',
        'Priority, quality, closest date or per-band median.',
        {
          required: true
        }
      ),
      makeParam('parameters', FLOAT, 'Packed settings including featherWidth and pixelBounds.', {
        required: true
      }),
      makeParam(
        'balance',
        'boolean',
        'Fit gains and offsets to the reference in direct overlaps.',
        {
          default: 'false'
        }
      ),
      makeParam('output', 'GPURasterMosaicOutput', 'Caller-owned mosaic, seam map and fit views.', {
        required: true
      })
    ],
    outputs: [
      makeOutput('values', `readonly ${FLOAT}[]`, 'One continuous band per input band.'),
      makeOutput('validity', UINT, 'One where every output band is defined, zero where missing.'),
      makeOutput(
        'sourceIndex',
        UINT,
        'Crisp source index before blending, or 0xffffffff where missing.'
      ),
      makeOutput(
        'balance',
        'GPURasterMosaicBalanceOutput',
        'Optional gains, offsets, overlap counts, RMS residuals and fit status.'
      )
    ],
    example: makeExample({
      symbols: [
        'getGPURasterMosaicParameterValues',
        'GPURasterMosaic',
        'makeGPURasterBand',
        'makeGPURasterMetadata'
      ],
      setup: [GRID_LINE, PIXEL_COUNT_LINE, BAND_LINE],
      parameters: {
        format: 'float32',
        values:
          'getGPURasterMosaicParameterValues(grid, 2, {featherWidth: 12, pixelBounds: [[0, 0, 320, 512], [192, 0, 512, 512]]})'
      },
      constructorSymbol: 'GPURasterMosaic',
      props: [
        'grid,',
        "sources: [{bands: [band('west')]}, {bands: [band('east')]}],",
        "rule: {kind: 'first-valid'},",
        "output: {values: [view('mosaic', 'float32', n)], validity: view('validity', 'uint32', n), sourceIndex: view('seams', 'uint32', n)}"
      ]
    }),
    preview: {kind: 'raster', seed: 92, caption: 'Feather overlaps and probe the crisp seam map.'},
    related: ['raster-reprojection', 'tile-mosaic-reprojection', 'fill-nodata'],
    reference: 'api/gpu-raster/remote-sensing',
    maturity: 'experimental'
  },
  {
    id: 'raster-topographic-correction',
    symbol: 'GPURasterTopographicCorrection',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Topographic illumination correction',
    summary: 'Uses terrain slope and the sun angle to correct one reflectance band.',
    explanation:
      'Correct aligned reflectance for direct illumination with the cosine method or a caller-supplied signed C. Use degree slopes and geometric solar angles with a common north reference. Supply a cast-shadow mask separately.',
    interpretation: {
      summary:
        'Check pixel status before using corrected reflectance. Pass the contributor’s `correctedBand` to reuse its values and validity downstream.',
      cautions: [
        {
          text: 'The float32 minimum cosine defaults to 0.0001 and must be in [1e-6, 1). The shifted divisor magnitude must exceed the cutoff, and the corrected result must fit a safety margin below the float32 maximum when amplified. Near the cutoff, rounding can change a pixel’s classification.'
        },
        {
          text: 'Each dispatch uses at most eight storage bindings, and scratch takes one word per cell for direct float32 input or three with band conversion. The grid cell count fits uint32, subject to device binding, allocation and dispatch limits.'
        }
      ]
    },
    dataTypes: {input: ['raster'], output: ['raster']},
    useCases: ['transform'],
    domains: ['remote-sensing'],
    params: [
      makeParam('grid', 'GPURasterMetadata', 'Shared affine grid and row order.', {required: true}),
      makeParam(
        'input',
        'GPURasterBand',
        'One reflectance band with optional mask and calibration.',
        {
          required: true
        }
      ),
      makeParam(
        'terrain',
        '{slope, aspect, validity?}',
        'Degree slope and downslope aspect per cell, with optional terrain validity.',
        {required: true}
      ),
      makeParam(
        'sun',
        '{azimuth, altitude}',
        'Solar bearings and altitudes in degrees, both scene-wide or both grid-sized.',
        {required: true}
      ),
      makeParam('parameters', FLOAT, 'Two float32 words for cCoefficient and minimumCosine.', {
        required: true
      }),
      makeParam(
        'output',
        'GPURasterTopographicCorrectionOutput',
        'Four caller-owned raster views.',
        {
          required: true
        }
      )
    ],
    outputs: [
      makeOutput(
        'incidenceCosine',
        FLOAT,
        'Signed local incidence cosine, or NaN for invalid geometry.'
      ),
      makeOutput('values', FLOAT, 'Corrected reflectance, or NaN where correction is undefined.'),
      makeOutput('validity', UINT, 'One where correction is usable, zero otherwise.'),
      makeOutput(
        'status',
        UINT,
        'Bits for geometry, shadow, grazing, parameters, reflectance and correction.'
      )
    ],
    example: makeExample({
      symbols: [
        'getGPURasterTopographicCorrectionParameterValues',
        'GPURasterTopographicCorrection',
        'makeGPURasterBand',
        'makeGPURasterMetadata'
      ],
      setup: [GRID_LINE, PIXEL_COUNT_LINE, BAND_LINE],
      parameters: {
        format: 'float32',
        values: 'getGPURasterTopographicCorrectionParameterValues({cCoefficient: 0})'
      },
      constructorSymbol: 'GPURasterTopographicCorrection',
      props: [
        'grid,',
        "input: band('red'),",
        "terrain: {slope: view('slope', 'float32', n), aspect: view('aspect', 'float32', n)},",
        "sun: {azimuth: view('solar-azimuth', 'float32', 1), altitude: view('solar-altitude', 'float32', 1)},",
        "output: {incidenceCosine: view('incidence', 'float32', n), values: view('corrected', 'float32', n), validity: view('validity', 'uint32', n), status: view('status', 'uint32', n)}"
      ]
    }),
    preview: {
      kind: 'raster',
      seed: 92,
      caption: 'Move the sun over a synthetic ridge and compare corrected reflectance.'
    },
    related: ['soil-adjusted-vegetation-index', 'raster-mosaic'],
    reference: 'api/gpu-raster/remote-sensing',
    maturity: 'experimental'
  },
  {
    id: 'raster-stack-alignment',
    symbol: 'addRasterStackAlignmentRecipe',
    kind: 'recipe',
    importPath: IMPORT_PATH,
    title: 'Raster stack alignment',
    summary: 'Aligns continuous, categorical and total raster bands on one declared grid.',
    explanation:
      'Choose strict bilinear or average for measurements, mode or nearest for integer labels, and area overlap for totals. A per-submission window and destination zone rows set valid output support. Give separately uploaded bands distinct destination IDs when they share a source-local ID.',
    interpretation: {
      summary: 'The recipe keeps each band’s meaning while aligning its cells.',
      cautions: [
        {
          text: 'Bilinear needs every nonzero-weight tap. Cross-CRS bilinear and nearest need a caller-supplied inverse projection that preserves destination centers within half a pixel.'
        },
        {
          text: 'The stack accepts up to 128 bands and uint32-addressable grids with at most 2²⁴ cells per axis, or 2²³ for projected area grids. Device storage and dispatch limits apply.'
        },
        {
          text: 'Mode and overview average use aligned integer scales from 1 to 8 per axis. An average footprint’s sum of absolute calibrated samples must fit in float32.'
        },
        {
          text: 'Average and totals use explicit uniform coordinate-plane area. Conservative remapping needs same-CRS axis-aligned area grids with matching axis directions and at most 256 candidates per destination cell.'
        },
        {
          text: 'Clipping and window padding remove destination cells after remapping. Read each band’s validity before interpreting its values or retained total.'
        }
      ]
    },
    dataTypes: {input: ['raster', 'terrain'], output: ['raster', 'terrain', 'table']},
    useCases: ['transform'],
    domains: ['remote-sensing', 'cartography'],
    params: [
      makeParam('destinationGrid', 'GPURasterMetadata', 'Shared destination affine grid and CRS.', {
        required: true
      }),
      makeParam(
        'bands',
        'readonly GPURasterStackAlignmentBand[]',
        'Packed bands, their source grids, and the rule for each band kind.',
        {required: true}
      ),
      makeParam('pixelBounds', UINT, 'Four live uint32 edges for a half-open destination window.'),
      makeParam(
        'clip',
        'GPURasterStackAlignmentClip',
        'Destination zone rows and optional overflow.'
      ),
      makeParam(
        'output',
        'GPURasterStackAlignmentRecipeProps["output"]',
        'Caller-owned band values, validity and invalid counts.',
        {required: true}
      )
    ],
    outputs: [
      makeOutput(
        'outputs',
        'GPURasterStackAlignmentRecipeResult["outputs"]',
        'Destination grid and calibrated float32 or native integer bands with validity.'
      ),
      makeOutput(
        'status',
        'GPURecipeStatusPort',
        'Per-band invalid counts and borrowed clip overflow.'
      ),
      makeOutput(
        'intermediates',
        'GPURasterStackAlignmentRecipeResult["intermediates"]',
        'Graph-owned pre-clip coverage and row status for conservative bands.'
      ),
      makeOutput(
        'contributors',
        'GPURasterStackAlignmentRecipeResult["contributors"]',
        'Resampling and reduction contributors in declaration order.'
      ),
      makeOutput('estimatedCommandNodeCount', 'number', 'Upper bound on the recipe command count.'),
      makeOutput('destroy', '() => void', 'Releases recipe-owned buffers after graph disposal.')
    ],
    example: [
      "import type {GPUCommandGraph} from '@luma.gl/graph/gpu-core';",
      "import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';",
      `import {addRasterStackAlignmentRecipe, getGPURasterStackAlignmentPixelBounds, type GPURasterStackAlignmentRecipeProps} from '${IMPORT_PATH}';`,
      '',
      'declare const graph: GPUCommandGraph;',
      'declare const props: Omit<GPURasterStackAlignmentRecipeProps, "pixelBounds">;',
      'const grid = props.destinationGrid;',
      'const bounds = getGPURasterStackAlignmentPixelBounds(grid, [0, 0, grid.width, grid.height]);',
      'const window = new GPUParameterBuffer(graph.device, {',
      '  id: "window", format: "uint32", length: bounds.length, values: bounds',
      '});',
      'const recipe = addRasterStackAlignmentRecipe(graph, {',
      '  ...props, pixelBounds: window.importToGraph(graph)',
      '});',
      'const compiled = await graph.compileAsync();',
      '// Use recipe.outputs.grid and recipe.outputs.bands in the next raster stage.',
      '// Destroy compiled before calling recipe.destroy() and window.destroy().'
    ].join('\n'),
    preview: {
      kind: 'raster',
      seed: 92,
      caption: 'Resize one window across three aligned band kinds.'
    },
    related: ['raster-mosaic', 'raster-reprojection', 'conservative-remapping'],
    reference: 'api/gpu-raster/remote-sensing',
    maturity: 'experimental'
  },
  {
    id: 'raster-export-tiles',
    symbol: 'GPURasterExportTiles',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Raster export tiles',
    summary: 'Streams budgeted tiles of a result band and its GPU-built overviews to a writer.',
    explanation:
      'Read back one tile at a time with its affine, half-open pixel bounds and validity mask. Float overviews average valid source cells, and integer overviews use progressive mode or nearest. GeoTIFF and COG encoding and validation are external follow-up work.',
    interpretation: {
      summary: 'Each tile is a CPU snapshot. Tile order is row-major within each level.',
      cautions: [
        {
          text: 'One packed resident band, one active iterator and up to 32 additional levels. The input cell count and continuous footprint coverage must fit in uint32.'
        },
        {
          text: 'The budget covers owned tile storage, staging and one CPU snapshot. Source buffers and retained tiles use additional memory. Device binding and dispatch limits apply.'
        },
        {
          text: 'A continuous overview tile rejects usable calibrated magnitudes above 2^127 divided by its nominal footprint area in base pixels.'
        }
      ]
    },
    dataTypes: {input: ['raster'], output: ['raster']},
    useCases: ['transform'],
    domains: ['remote-sensing', 'cartography'],
    params: [
      makeParam('grid', 'GPURasterMetadata', 'Level-zero affine grid with optional CRS.', {
        required: true
      }),
      makeParam(
        'input',
        'GPURasterBufferBand',
        'One packed band with optional nodata and validity.',
        {
          required: true
        }
      ),
      makeParam('valuesBuffer', 'Buffer', 'Concrete values buffer with COPY_SRC usage.', {
        required: true
      }),
      makeParam(
        'validityBuffer',
        'Buffer',
        'Concrete COPY_SRC buffer when the band has a validity view.'
      ),
      makeParam(
        'maximumByteLength',
        'number',
        'Budget for owned tile buffers and one CPU snapshot.',
        {
          required: true
        }
      ),
      makeParam('maximumCoreWidth', 'number', 'Core width cap in level pixels.', {default: '256'}),
      makeParam(
        'maximumLevels',
        'number',
        'Additional levels, capped at 32 and stopping at 1 × 1.',
        {
          default: '0'
        }
      ),
      makeParam(
        'policy',
        'GPURasterOverviewCategoricalPolicy',
        'Integer mode or nearest. Omit for floats.',
        {
          default: "'mode' for integer bands"
        }
      )
    ],
    outputs: [
      makeOutput(
        'levels',
        'readonly GPURasterExportLevel[]',
        'Level dimensions, affine and selected tile layout.'
      ),
      makeOutput(
        'tiles',
        'AsyncIterable<GPURasterExportTile>',
        'Pixel bounds, affine, values and validity in level and tile order.'
      ),
      makeOutput(
        'reservedByteLength',
        'number',
        'Largest conservative per-tile reservation in bytes.'
      )
    ],
    example: `import {GPURasterExportTiles, type GPURasterExportTile, type GPURasterExportTilesProps} from '${IMPORT_PATH}';

async function streamTiles(
  props: GPURasterExportTilesProps,
  writeTile: (tile: GPURasterExportTile) => Promise<void>
) {
  // Submit the producer first and keep its COPY_SRC buffers alive.
  const exporter = new GPURasterExportTiles({...props, maximumLevels: 4});
  for await (const tile of exporter) {
    await writeTile(tile);
  }
}`,
    preview: {kind: 'raster', seed: 73, caption: 'Probe a tile of the exported overview.'},
    related: ['raster-mosaic', 'extrema-pyramid', 'tile-mosaic-reprojection'],
    reference: 'api/gpu-raster/remote-sensing',
    maturity: 'experimental'
  },
  {
    id: 'conservative-remapping',
    symbol: 'GPURasterConservativeRemapping',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Conservative remapping',
    summary: 'Regrids values by exact rectangle overlap, so totals are preserved.',
    explanation:
      'Moves counts, mass or area-weighted values between grids, such as population onto a coarser mesh. `normalization` chooses totals, density or covered-area mean; weights can be prepared once and reused.',
    dataTypes: {input: ['raster'], output: ['raster']},
    useCases: ['transform', 'summarize'],
    domains: ['remote-sensing', 'demographics'],
    params: [
      makeParam('source', 'GPURasterRectilinearGrid', 'Source width, height, origin, spacing.', {
        required: true
      }),
      makeParam('destination', 'GPURasterRectilinearGrid', 'Destination grid.', {required: true}),
      makeParam('values', FLOAT, 'Source values.', {required: true}),
      makeParam('mask', UINT, 'Per-cell validity flags.'),
      makeParam(
        'normalization',
        '"extensive" | "destination-area" | "covered-area"',
        'How overlap sums are scaled.',
        {required: true}
      ),
      makeParam('weightMode', '"prepare" | "reuse"', 'Build or reuse overlap weights.'),
      makeParam('preparedWeights', '{indices, areas}', 'Caller-owned weights to retain.'),
      makeParam('output', '{values}', 'values, coveredArea and status.', {required: true})
    ],
    outputs: [
      makeOutput('values', FLOAT, 'Remapped value per destination cell.'),
      makeOutput('coveredArea', FLOAT, 'Source area that overlapped each cell.'),
      makeOutput('status', UINT, '0 finite, 1 no overlap, 2 nonfinite.')
    ],
    example: makeExample({
      symbols: ['GPURasterConservativeRemapping'],
      setup: [
        'const source = {width: 256, height: 256, origin: [0, 0] as const, spacing: [1, 1] as const};',
        'const destination = {width: 64, height: 64, origin: [0, 0] as const, spacing: [4, 4] as const};'
      ],
      constructorSymbol: 'GPURasterConservativeRemapping',
      props: [
        'source,',
        'destination,',
        `values: view('population', 'float32', 256 * 256),`,
        `normalization: 'extensive',`,
        'output: {',
        `  values: view('regridded', 'float32', 64 * 64), coveredArea: view('covered', 'float32', 64 * 64),`,
        `  status: view('status', 'uint32', 64 * 64)`,
        '}'
      ]
    }),
    preview: {kind: 'cells', seed: 93, caption: 'Fine cells sum into coarse cells.'},
    related: ['raster-reprojection', 'fractional-zonal-statistics', 'tile-mosaic-reprojection'],
    lensScenario: 'gpu-raster.raster-conservative-remapping',
    reference: 'api/gpu-raster/remote-sensing',
    maturity: 'stable'
  },
  {
    id: 'curvilinear-conservative-remapping',
    symbol: 'GPURasterCurvilinearConservativeRemapping',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Curvilinear conservative remapping',
    summary: 'Remaps values from curvilinear cells to a rectilinear grid by overlap area.',
    explanation:
      'Use straight-sided Cartesian source cells with four cyclic corners in destination cell units. Choose full destination area, valid covered area or redistribution of source totals. Each destination is limited to 256 overlaps and 4,096 BVH visits.',
    dataTypes: {input: ['raster'], output: ['raster']},
    useCases: ['transform', 'summarize'],
    domains: ['remote-sensing'],
    params: [
      makeParam(
        'source',
        'GPURasterCurvilinearGrid',
        'Source shape and four cyclic corners per cell.',
        {
          required: true
        }
      ),
      makeParam(
        'destination',
        'GPURasterRectilinearGrid',
        'Destination shape, origin and spacing.',
        {
          required: true
        }
      ),
      makeParam('parameters', FLOAT, 'One word with the physical area of a destination cell.', {
        required: true
      }),
      makeParam('values', FLOAT, 'One scalar per source cell.', {required: true}),
      makeParam('mask', UINT, 'Nonzero marks a usable source value.'),
      makeParam(
        'normalization',
        '"extensive" | "destination-area" | "covered-area"',
        'Area denominator or redistribution of source totals.',
        {required: true}
      ),
      makeParam(
        'maximumCandidates',
        'number',
        'Positive overlaps and reserved slots per destination.',
        {
          default: '16'
        }
      ),
      makeParam('maximumNodeVisits', 'number', 'BVH visit budget per destination.', {
        default: '4096'
      })
    ],
    outputs: [
      makeOutput('values', FLOAT, 'Remapped scalar per destination cell.'),
      makeOutput('coveredArea', FLOAT, 'Valid overlapping area in squared destination units.'),
      makeOutput('status', UINT, '0 finite, 1 empty, 2 arithmetic, 3 budget, 4 invalid geometry.')
    ],
    example: [
      `import {Buffer} from '@luma.gl/core';`,
      `import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';`,
      `import {getGPURasterCurvilinearConservativeRemappingParameterValues, GPURasterCurvilinearConservativeRemapping} from '${IMPORT_PATH}';`,
      `const graph = new GPUCommandGraph(device, {id: 'remap'});`,
      `const upload = <Format extends 'float32' | 'float32x2'>(id: string, format: Format, data: Float32Array) => {`,
      `  const usage = Buffer.STORAGE | Buffer.COPY_DST;`,
      `  const buffer = device.createBuffer({data, usage});`,
      `  const handle = graph.importBuffer({id, byteLength: buffer.byteLength, usage}, buffer);`,
      `  return graph.createDataView(handle, {format, length: data.length / (format === 'float32x2' ? 2 : 1)});`,
      `};`,
      `const destination = {width: 2, height: 1, origin: [0, 0], spacing: [2, 3]} as const;`,
      `const corners = upload('corners', 'float32x2', Float32Array.of(0, 0, 1, 0, 1.5, 1, 0.5, 1));`,
      `graph.add(new GPURasterCurvilinearConservativeRemapping({`,
      `  source: {width: 1, height: 1, corners}, destination, normalization: 'covered-area',`,
      `  parameters: upload('cell-area', 'float32', getGPURasterCurvilinearConservativeRemappingParameterValues(destination)),`,
      `  values: upload('source-values', 'float32', Float32Array.of(4)),`,
      `  output: {`,
      `    values: createTransientView(graph, 'remapped', 'float32', 2),`,
      `    coveredArea: createTransientView(graph, 'area', 'float32', 2),`,
      `    status: createTransientView(graph, 'status', 'uint32', 2)`,
      `  }`,
      `}));`,
      `const compiled = await graph.compileAsync();`,
      `compiled.encode(device.commandEncoder, {parameters: undefined});`,
      `device.submit();`
    ].join('\n'),
    preview: {
      kind: 'cells',
      seed: 93,
      caption: 'Slanted source cells contribute to regular cells by area.'
    },
    related: ['conservative-remapping', 'raster-reprojection', 'fractional-zonal-statistics'],
    reference: 'api/gpu-raster/remote-sensing',
    maturity: 'experimental'
  },
  {
    id: 'raster-registration',
    symbol: 'GPURasterRegistration',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Raster registration',
    summary: 'Estimates the sub-pixel shift between two images by phase correlation.',
    explanation:
      'Use it to co-register scenes before change detection. A localized upsampled inverse DFT refines the correlation peak below one pixel.',
    dataTypes: {input: ['raster'], output: ['table']},
    useCases: ['detect-change', 'transform'],
    domains: ['remote-sensing'],
    params: [
      makeParam('grid', 'GPURasterMetadata', 'Shared grid.', {required: true}),
      makeParam('reference', FLOAT, 'Reference image.', {required: true}),
      makeParam('moving', FLOAT, 'Image to align.', {required: true}),
      makeParam('mode', '"periodic" | "masked-linear"', 'Correlation model; masked uses validity.'),
      makeParam('maximumShift', 'readonly [number, number]', 'Largest shift searched, in pixels.'),
      makeParam('upsampleFactor', 'number', 'Sub-pixel refinement factor.'),
      makeParam('minimumCorrelation', 'number', 'Reject peaks weaker than this.'),
      makeParam('output', '{shift}', 'shift, peak, status and optional overlap.', {required: true})
    ],
    outputs: [
      makeOutput(
        'shift',
        'GraphDataView<"float32x2">',
        'Shift of moving relative to reference, in pixels.'
      ),
      makeOutput('peak', FLOAT, 'Correlation strength at the peak.'),
      makeOutput('status', UINT, 'Status word; nonzero means no reliable shift.')
    ],
    example: makeExample({
      symbols: ['GPURasterRegistration', 'makeGPURasterMetadata'],
      setup: [GRID_LINE, '// `reference` and `moving` are float32 graph views, one row per pixel.'],
      constructorSymbol: 'GPURasterRegistration',
      props: [
        'grid,',
        'reference,',
        'moving,',
        'upsampleFactor: 20,',
        `output: {shift: view('shift', 'float32x2', 1), peak: view('peak', 'float32', 1), status: view('status', 'uint32', 1)}`
      ]
    }),
    preview: {kind: 'pipeline', seed: 94, caption: 'The correlation peak gives the offset.'},
    related: ['raster-reprojection', 'change-detection', 'raster-sampling'],
    lensScenario: 'gpu-raster.raster-registration',
    reference: 'api/gpu-raster/remote-sensing',
    maturity: 'stable'
  },
  {
    id: 'raster-dense-displacement',
    symbol: 'GPURasterDenseDisplacement',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Raster dense displacement',
    summary: 'Estimates per-pixel motion between two single-band rasters on the same grid.',
    explanation:
      'Pyramidal Lucas–Kanade estimates motion in pixel and affine coordinates from local brightness changes. Use confidence to find weakly textured cells, and check the warp budget status before interpreting the vectors.',
    interpretation: {
      summary:
        'Each vector points from a reference cell to its estimated location in the moving image. Confidence measures local texture strength.',
      cautions: [
        {
          text: 'Repeated patterns, brightness changes, occlusion and large motion can produce wrong vectors even when the update criterion is met.'
        },
        {
          text: 'Extreme differences between gradient magnitudes can erase confidence. Affine arithmetic overflow invalidates affected cells, and centered calibrated magnitudes above 2^127 invalidate multilevel frames.'
        }
      ]
    },
    dataTypes: {input: ['raster'], output: ['raster', 'table']},
    useCases: ['detect-change', 'transform'],
    domains: ['remote-sensing'],
    params: [
      makeParam('grid', 'GPURasterMetadata', 'Shared dimensions and invertible affine.', {
        required: true
      }),
      makeParam('reference', 'GPURasterBufferBand', 'Calibrated reference band.', {
        required: true
      }),
      makeParam(
        'moving',
        'GPURasterBufferBand',
        'Calibrated band sampled at the estimated motion.',
        {
          required: true
        }
      ),
      makeParam('radius', 'number', 'Base radius of the local window in pixels.', {default: '7'}),
      makeParam('gaussian', 'boolean', 'Use Gaussian weights in the local window.', {
        default: 'false'
      }),
      makeParam('maximumIterations', 'number', 'Warp budget per level, from 0 to 64.', {
        default: '10'
      }),
      makeParam('parameters', FLOAT, 'Replay tolerance and linear affine in five float32 words.'),
      makeParam(
        'output',
        'GPURasterDenseDisplacementOutput',
        'Caller-owned displacement, confidence, validity and status views.',
        {required: true}
      )
    ],
    outputs: [
      makeOutput(
        'pixelDisplacement',
        'GraphDataView<"float32x2">',
        'Row and column shifts in pixels.'
      ),
      makeOutput(
        'worldDisplacement',
        'GraphDataView<"float32x2">',
        'X and Y shifts in affine units.'
      ),
      makeOutput('confidence', FLOAT, 'Smaller eigenvalue of the local gradient normal matrix.'),
      makeOutput('validity', UINT, 'One when the raster cell has a valid estimated displacement.'),
      makeOutput(
        'status',
        'GPURasterDenseDisplacementOutput["status"]',
        'Executed warps, convergence and iteration budget exhaustion.'
      )
    ],
    example: [
      "import {createTransientView, type GPUCommandGraph} from '@luma.gl/graph/gpu-core';",
      `import {GPURasterDenseDisplacement, type GPURasterDenseDisplacementProps} from '${IMPORT_PATH}';`,
      '',
      'declare const graph: GPUCommandGraph;',
      "declare const inputs: Pick<GPURasterDenseDisplacementProps, 'grid' | 'reference' | 'moving'>;",
      'const {width, height} = inputs.grid;',
      'const cellCount = width * height;',
      "const view = <Format extends 'float32' | 'float32x2' | 'uint32'>(id: string, format: Format, length: number) => createTransientView(graph, id, format, length);",
      'graph.add(new GPURasterDenseDisplacement({',
      '  ...inputs, radius: 4, maximumIterations: 8,',
      '  output: {',
      "    pixelDisplacement: view('pixel-displacement', 'float32x2', cellCount),",
      "    worldDisplacement: view('world-displacement', 'float32x2', cellCount),",
      "    confidence: view('confidence', 'float32', cellCount), validity: view('validity', 'uint32', cellCount),",
      '    status: {',
      "      iterationCount: view('iteration-count', 'uint32', 1),",
      "      converged: view('converged', 'uint32', 1),",
      "      iterationLimitReached: view('iteration-limit-reached', 'uint32', 1)",
      '    }',
      '  }',
      '}));',
      'const compiled = await graph.compileAsync();',
      'compiled.encode(graph.device.commandEncoder, {parameters: undefined});'
    ].join('\n'),
    preview: {
      kind: 'raster',
      caption: 'Arrows show local motion. Color shows confidence.'
    },
    related: ['raster-registration', 'raster-similarity-registration', 'raster-optical-flow'],
    reference: 'api/gpu-raster/remote-sensing',
    maturity: 'stable'
  },
  {
    id: 'raster-similarity-registration',
    symbol: 'GPURasterSimilarityRegistration',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Raster similarity registration',
    summary:
      'Estimates raster rotation, scale and translation, then measures residual displacement on named tiles.',
    explanation:
      'Use phase correlation to align two bands on a shared power-of-two grid with sides from 32 to 512 and a moving-to-reference scale of 0.5–2. An optional Gaussian pyramid seeds the fit at coarse resolution and refines it at finer levels. Weak or ambiguous fits remain unresolved, and tile residuals can reflect radiometric or geometric disagreement.',
    dataTypes: {input: ['raster'], output: ['table']},
    useCases: ['detect-change', 'transform'],
    domains: ['remote-sensing'],
    params: [
      makeParam('grid', 'GPURasterMetadata', 'Shared grid and reference pixel-to-world affine.', {
        required: true
      }),
      makeParam(
        'reference',
        'GPURasterBufferBand<"float32">',
        'Reference band, with optional validity.',
        {
          required: true
        }
      ),
      makeParam(
        'moving',
        'GPURasterBufferBand<"float32">',
        'Band to align, with optional validity.',
        {
          required: true
        }
      ),
      makeParam(
        'tiles',
        'readonly GPURasterSimilarityRegistrationTile[]',
        'One to 16 named reference pixel windows.',
        {
          required: true
        }
      ),
      makeParam(
        'parameters',
        FLOAT,
        'Global and tile peak cutoffs, followed by minimum overlap fraction.',
        {
          default: '[0.12, 0.2, 0.5]'
        }
      ),
      makeParam(
        'maximumPyramidLevels',
        'number',
        'Use 2–5 levels for Gaussian refinement, subject to the shorter grid axis.',
        {default: '1'}
      ),
      makeParam(
        'output',
        'GPURasterSimilarityRegistrationOutput',
        'Caller-owned global, tile and status views.',
        {
          required: true
        }
      )
    ],
    outputs: [
      makeOutput(
        'transform',
        'GraphDataView<"float32x4">',
        'Scale, clockwise radians, and column and row shifts in pixels.'
      ),
      makeOutput('affine', FLOAT, 'Six moving pixel-to-world coefficients.'),
      makeOutput('confidence', FLOAT, 'Winning spatial phase peak.'),
      makeOutput('validity', UINT, 'One for a usable global estimate.'),
      makeOutput(
        'tiles',
        'GPURasterSimilarityRegistrationOutput["tiles"]',
        'Displacement, confidence, paired support, residual error and validity.'
      ),
      makeOutput(
        'status',
        'GPURasterSimilarityRegistrationOutput["status"]',
        'Gaussian mode also publishes converged and iterationLimitReached.'
      )
    ],
    example: [
      "import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';",
      `import {GPURasterSimilarityRegistration, makeGPURasterBand, makeGPURasterMetadata} from '${IMPORT_PATH}';`,
      '',
      "const graph = new GPUCommandGraph(device, {id: 'demo'});",
      'const grid = makeGPURasterMetadata({width: 128, height: 128});',
      "const view = <Format extends 'float32' | 'float32x2' | 'float32x4' | 'uint32'>(id: string, format: Format, length: number) => createTransientView(graph, id, format, length);",
      '// Import both populated float32 image views into this graph before adding the contributor.',
      'graph.add(new GPURasterSimilarityRegistration({',
      '  grid, reference: makeGPURasterBand(reference, grid), moving: makeGPURasterBand(moving, grid),',
      "  tiles: [{id: 'center', column: 48, row: 48, width: 32, height: 32}],",
      '  output: {',
      "    transform: view('transform', 'float32x4', 1), affine: view('affine', 'float32', 6),",
      "    confidence: view('confidence', 'float32', 1), validity: view('validity', 'uint32', 1),",
      '    tiles: {',
      "      displacement: view('displacement', 'float32x2', 1), confidence: view('tile-peak', 'float32', 1),",
      "      overlap: view('overlap', 'uint32', 1), residualError: view('error', 'float32', 1),",
      "      validity: view('tile-validity', 'uint32', 1)",
      '    },',
      "    status: {approximation: view('approximation', 'uint32', 1), unresolvedCount: view('unresolved', 'uint32', 1)}",
      '  }',
      '}));',
      'const compiled = await graph.compileAsync();',
      'compiled.encode(device.commandEncoder, {parameters: undefined});'
    ].join('\n'),
    preview: {
      kind: 'raster',
      seed: 94,
      caption: 'Color shows tile residual error after global alignment.'
    },
    related: ['raster-registration', 'raster-reprojection', 'change-detection'],
    reference: 'api/gpu-raster/remote-sensing',
    maturity: 'stable'
  },
  {
    id: 'raster-interferometric-coherence',
    symbol: 'GPURasterInterferometricCoherence',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Local interferometric coherence',
    summary: 'Maps local phase agreement and paired support for two co-registered complex images.',
    explanation:
      'Supply real and imaginary float32 buffer bands for each image on the same grid. Clipped square windows of radius 0–8 use the same paired-valid pixels for the cross product and both powers. Zero or subnormal-only power leaves coherence undefined.',
    interpretation: {
      summary:
        'Read coherence and phase where validity is one. Pair counts show the local support.',
      cautions: [
        {
          text: 'Fixed calibration can fuse operations near rounding boundaries. Packed calibration rounds multiplication and addition separately in float32. Phase near cancellation is sensitive to product rounding.'
        },
        {
          text: 'The contributor uses up to eight storage bindings and six commands. Device binding and dispatch limits apply. Packed calibration needs four scratch floats per cell addressable by uint32.'
        },
        {text: 'Goldstein filtering and real-pair qualification remain research.'}
      ]
    },
    dataTypes: {input: ['raster'], output: ['raster']},
    useCases: ['summarize'],
    domains: ['remote-sensing'],
    params: [
      makeParam('grid', 'GPURasterMetadata', 'Shared affine grid of the co-registered pair.', {
        required: true
      }),
      makeParam(
        'reference',
        'GPUInterferometricComplexBand',
        'Reference real and imaginary float32 bands, with optional masks and raw nodata.',
        {required: true}
      ),
      makeParam(
        'secondary',
        'GPUInterferometricComplexBand',
        'Secondary real and imaginary float32 bands, conjugated in the cross product.',
        {required: true}
      ),
      makeParam('radius', 'number', 'Integer window and tile halo radius in pixels, 0–8.', {
        required: true
      }),
      makeParam(
        'parameters',
        FLOAT,
        'Eight scale and offset words per frame. Omit fixed calibration when used.'
      ),
      makeParam(
        'output',
        'GPURasterInterferometricCoherenceOutput',
        'Disjoint caller-owned views with one row per source cell.',
        {required: true}
      )
    ],
    outputs: [
      makeOutput('magnitude', FLOAT, 'Coherence in [0, 1], or NaN for unusable power.'),
      makeOutput(
        'validCount',
        UINT,
        'Paired-valid samples, including finite zero and subnormal values.'
      ),
      makeOutput('validity', UINT, 'One when both images have usable power, otherwise zero.'),
      makeOutput('phase', FLOAT, 'Optional wrapped radians. Undefined phase is NaN.')
    ],
    example: `import {GPURasterInterferometricCoherence} from '${IMPORT_PATH}';

// All input bands and output views are bound to the caller's graph.
// If the secondary is rotated by +π/2, valid windows have phase −π/2.
graph.add(new GPURasterInterferometricCoherence({
  grid,
  radius: 1,
  reference: {real: referenceReal, imaginary: referenceImaginary},
  secondary: {real: secondaryReal, imaginary: secondaryImaginary},
  output: {magnitude, validCount, validity, phase}
}));
const compiled = await graph.compileAsync();
compiled.encode(device.commandEncoder, {parameters: undefined});
device.submit();`,
    preview: {
      kind: 'raster',
      seed: 97,
      caption: 'Coherence of a synthetic image pair. Probe for pair count and phase.'
    },
    related: ['raster-registration', 'raster-similarity-registration', 'raster-reprojection'],
    reference: 'api/gpu-raster/remote-sensing',
    maturity: 'experimental'
  },
  {
    id: 'spectral-unmixing',
    symbol: 'GPURasterSpectralUnmixing',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Spectral unmixing',
    summary:
      'Solves each pixel as a mix of endmember spectra, with optional non-negative or simplex limits.',
    explanation:
      'Estimates sub-pixel fractions of vegetation, soil and water. Up to 256 bands and 8 endmembers; the residual shows how well the mix fits.',
    dataTypes: {input: ['raster'], output: ['raster']},
    useCases: ['model', 'classify'],
    domains: ['remote-sensing', 'ecology'],
    params: [
      makeParam('cellCount', 'number', 'Pixels to unmix.', {required: true}),
      makeParam('bandCount', 'number', 'Bands per pixel.', {required: true}),
      makeParam('endmemberCount', 'number', 'Pure spectra.', {required: true}),
      makeParam('values', FLOAT, 'Pixel spectra, cell-major.', {required: true}),
      makeParam('endmembers', FLOAT, 'Endmember spectra.', {required: true}),
      makeParam(
        'constraint',
        '"unconstrained" | "nonnegative" | "simplex"',
        'Abundance constraint.'
      ),
      makeParam('mask', UINT, 'Per-pixel validity flags.'),
      makeParam('output', '{abundances}', 'abundances, residual, status, iterationCounts.', {
        required: true
      })
    ],
    outputs: [
      makeOutput('abundances', FLOAT, 'Fraction of each endmember per pixel.'),
      makeOutput('residual', FLOAT, 'Fit error per pixel.'),
      makeOutput('status', UINT, 'Solver status per cell.'),
      makeOutput('iterationCounts', UINT, 'Iterations used per cell.')
    ],
    example: makeExample({
      symbols: ['GPURasterSpectralUnmixing'],
      setup: ['const cellCount = 512 * 512;', 'const bandCount = 6;', 'const endmemberCount = 3;'],
      constructorSymbol: 'GPURasterSpectralUnmixing',
      props: [
        'cellCount,',
        'bandCount,',
        'endmemberCount,',
        `values: view('spectra', 'float32', cellCount * bandCount),`,
        `endmembers: view('endmembers', 'float32', endmemberCount * bandCount),`,
        `constraint: 'simplex',`,
        'output: {',
        `  abundances: view('abundances', 'float32', cellCount * endmemberCount), residual: view('residual', 'float32', cellCount),`,
        `  status: view('status', 'uint32', cellCount), iterationCounts: view('iterations', 'uint32', cellCount)`,
        '}'
      ]
    }),
    preview: {kind: 'raster', seed: 95, caption: 'Each pixel splits into endmember fractions.'},
    related: [
      'raster-endmember-discovery',
      'raster-spectral-isra',
      'raster-spectral-nmf',
      'soil-adjusted-vegetation-index',
      'glcm-texture',
      'temporal-composite'
    ],
    lensScenario: 'gpu-raster.raster-spectral-unmixing',
    reference: 'api/gpu-raster/remote-sensing',
    maturity: 'stable'
  },
  {
    id: 'raster-endmember-discovery',
    symbol: 'GPURasterEndmemberDiscovery',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Spectral endmember discovery',
    summary: 'Selects observed spectra that span a large simplex in a small candidate tile.',
    explanation:
      'A seeded local search uses all bands from up to 128 cells, with up to 32 bands and four endmembers. A large constant band can hide small spectral differences at float32 precision.',
    dataTypes: {input: ['raster'], output: ['table']},
    useCases: ['model', 'classify'],
    domains: ['remote-sensing'],
    params: [
      makeParam('cellCount', 'number', 'Candidate cells, from 2 to 128.', {required: true}),
      makeParam('bandCount', 'number', 'Bands per spectrum, from 1 to 32.', {required: true}),
      makeParam('endmemberCount', 'number', 'Requested observed signatures, from 2 to 4.', {
        required: true
      }),
      makeParam('values', FLOAT, 'Pixel-major spectra.', {required: true}),
      makeParam('mask', UINT, 'A zero band flag excludes the entire pixel.'),
      makeParam('parameters', UINT, 'Packed uint32 seed and relative stopping tolerance.', {
        required: true
      }),
      makeParam('maximumIterations', 'number', 'Best-swap rounds, from 0 to 32.', {default: '16'}),
      makeParam(
        'output',
        'GPURasterEndmemberDiscoveryOutput',
        'Signatures, source rows, validity and fit status.',
        {required: true}
      )
    ],
    outputs: [
      makeOutput('endmembers', FLOAT, 'Selected spectra in endmember-major order.'),
      makeOutput(
        'sourceCellRows',
        UINT,
        'Original cell row per signature, or 0xffffffff if invalid.'
      ),
      makeOutput('validity', UINT, 'One when the tile yielded a usable simplex.'),
      makeOutput(
        'status',
        'GPURasterEndmemberDiscoveryStatus',
        'Rounds, convergence, exhaustion, exclusions and approximation.'
      )
    ],
    example: makeExample({
      symbols: ['getGPUSpectralUnmixingParameterValues', 'GPURasterEndmemberDiscovery'],
      setup: [
        'const cellCount = 120, bandCount = 3, endmemberCount = 3;',
        `const flags = (id: string) => view(id, 'uint32', 1);`
      ],
      parameters: {format: 'uint32', values: 'getGPUSpectralUnmixingParameterValues({seed: 47})'},
      constructorSymbol: 'GPURasterEndmemberDiscovery',
      props: [
        'cellCount, bandCount, endmemberCount,',
        `values: view('spectra', 'float32', cellCount * bandCount), // supply pixel spectra`,
        'output: {',
        `  endmembers: view('endmembers', 'float32', endmemberCount * bandCount),`,
        `  sourceCellRows: view('rows', 'uint32', endmemberCount), validity: flags('validity'),`,
        `  status: {iterationCount: flags('rounds'), converged: flags('converged'),`,
        `    iterationLimitReached: flags('limit'), invalidCount: flags('invalid'), approximation: flags('approximation')}`,
        '}'
      ]
    }),
    preview: {
      kind: 'points',
      seed: 95,
      caption: 'Selected pixels form a simplex in spectral space.'
    },
    related: ['spectral-unmixing', 'raster-spectral-isra', 'raster-spectral-nmf'],
    reference: 'api/gpu-raster/remote-sensing',
    maturity: 'stable'
  },
  {
    id: 'raster-spectral-isra',
    symbol: 'GPURasterSpectralISRA',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Spectral unmixing with ISRA',
    summary: 'Fits nonnegative per-pixel abundances from supplied endmember spectra.',
    explanation:
      'Simultaneous multiplicative updates fit up to eight endmembers using up to 256 bands. Rank-deficient designs can have nonunique fits. A nonzero normalized residual component below 2^-63 invalidates that pixel.',
    dataTypes: {input: ['raster', 'table'], output: ['raster']},
    useCases: ['model', 'classify'],
    domains: ['remote-sensing'],
    params: [
      makeParam('cellCount', 'number', 'Pixels to fit, subject to device and indexing limits.', {
        required: true
      }),
      makeParam('bandCount', 'number', 'Bands per spectrum, from 1 to 256.', {required: true}),
      makeParam('endmemberCount', 'number', 'Supplied signatures, from 1 to 8.', {required: true}),
      makeParam('values', FLOAT, 'Pixel-major spectra.', {required: true}),
      makeParam('endmembers', FLOAT, 'Endmember-major reference signatures.', {required: true}),
      makeParam('parameters', UINT, 'Packed parameters. The solver reads the relative tolerance.', {
        required: true
      }),
      makeParam('maximumIterations', 'number', 'Updates per pixel, from 0 to 512.', {
        default: '128'
      }),
      makeParam(
        'output',
        'GPURasterSpectralISRAOutput',
        'Coefficients, residual, validity and stopping evidence.',
        {required: true}
      )
    ],
    outputs: [
      makeOutput('abundances', FLOAT, 'Pixel-major nonnegative coefficients.'),
      makeOutput('residual', FLOAT, 'Per-pixel sum of squared errors over usable bands.'),
      makeOutput('validity', UINT, 'One for a usable fit, zero for an invalid pixel.'),
      makeOutput('iterationCount', UINT, 'Completed coefficient updates per pixel.'),
      makeOutput('converged', UINT, 'Per-pixel projected-gradient stopping flag.'),
      makeOutput(
        'iterationLimitReached',
        UINT,
        'Per-pixel flag for a usable fit at its iteration limit.'
      )
    ],
    example: makeExample({
      symbols: ['getGPUSpectralUnmixingParameterValues', 'GPURasterSpectralISRA'],
      setup: [
        'const cellCount = 1024, bandCount = 3, endmemberCount = 2;',
        `const flags = (id: string) => view(id, 'uint32', cellCount);`
      ],
      parameters: {
        format: 'uint32',
        values: 'getGPUSpectralUnmixingParameterValues({tolerance: 1e-5})'
      },
      constructorSymbol: 'GPURasterSpectralISRA',
      props: [
        'cellCount, bandCount, endmemberCount,',
        `values: view('spectra', 'float32', cellCount * bandCount), // supply pixel spectra`,
        `endmembers: view('endmembers', 'float32', endmemberCount * bandCount), // supply reference spectra`,
        'output: {',
        `  abundances: view('abundances', 'float32', cellCount * endmemberCount),`,
        `  residual: view('residual', 'float32', cellCount), validity: flags('validity'),`,
        `  iterationCount: flags('iterations'), converged: flags('converged'), iterationLimitReached: flags('limit')`,
        '}'
      ]
    }),
    preview: {
      kind: 'raster',
      seed: 95,
      caption: 'Color shows fitted coefficients for two reference spectra.'
    },
    related: ['spectral-unmixing', 'raster-endmember-discovery', 'raster-spectral-nmf'],
    reference: 'api/gpu-raster/remote-sensing',
    maturity: 'stable'
  },
  {
    id: 'raster-spectral-nmf',
    symbol: 'GPURasterSpectralNMF',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Nonnegative spectral matrix factorization',
    summary: 'Learns nonnegative signatures and per-pixel abundances from a small spectral tile.',
    explanation:
      'Seeded Euclidean updates fit up to 128 cells, 32 bands and rank eight. Factor order and scale depend on the seed. The fit fails if factors or squared residual overflow in original units, including at initialization.',
    dataTypes: {input: ['raster'], output: ['raster', 'table']},
    useCases: ['model', 'classify'],
    domains: ['remote-sensing'],
    params: [
      makeParam('cellCount', 'number', 'Candidate cells, from 1 to 128.', {required: true}),
      makeParam('bandCount', 'number', 'Bands per spectrum, from 1 to 32.', {required: true}),
      makeParam('endmemberCount', 'number', 'Requested rank, from 1 to 8.', {required: true}),
      makeParam('values', FLOAT, 'Pixel-major spectra.', {required: true}),
      makeParam('mask', UINT, 'A zero band flag excludes the entire pixel.'),
      makeParam('parameters', UINT, 'Packed uint32 seed and relative stopping tolerance.', {
        required: true
      }),
      makeParam('maximumIterations', 'number', 'Alternating sweeps, from 0 to 128.', {
        default: '64'
      }),
      makeParam(
        'output',
        'GPURasterSpectralNMFOutput',
        'Both factors, tile residual, validity and fit status.',
        {required: true}
      )
    ],
    outputs: [
      makeOutput('abundances', FLOAT, 'Pixel-major nonnegative coefficients.'),
      makeOutput('endmembers', FLOAT, 'Learned spectra in endmember-major order.'),
      makeOutput('residual', FLOAT, 'Squared Frobenius error over all included cells.'),
      makeOutput('validity', UINT, 'One flag per pixel. Excluded rows have zero validity.'),
      makeOutput(
        'status',
        'GPURasterSpectralFitStatus',
        'Tile sweep count, convergence, exhaustion and excluded cells.'
      )
    ],
    example: makeExample({
      symbols: ['getGPUSpectralUnmixingParameterValues', 'GPURasterSpectralNMF'],
      setup: [
        'const cellCount = 120, bandCount = 3, endmemberCount = 2;',
        `const flags = (id: string) => view(id, 'uint32', 1);`
      ],
      parameters: {format: 'uint32', values: 'getGPUSpectralUnmixingParameterValues({seed: 47})'},
      constructorSymbol: 'GPURasterSpectralNMF',
      props: [
        'cellCount, bandCount, endmemberCount,',
        `values: view('spectra', 'float32', cellCount * bandCount), // supply pixel spectra`,
        'output: {',
        `  abundances: view('abundances', 'float32', cellCount * endmemberCount),`,
        `  endmembers: view('endmembers', 'float32', endmemberCount * bandCount),`,
        `  residual: view('residual', 'float32', 1), validity: view('validity', 'uint32', cellCount),`,
        `  status: {iterationCount: flags('sweeps'), converged: flags('converged'),`,
        `    iterationLimitReached: flags('limit'), invalidCount: flags('invalid')}`,
        '}'
      ]
    }),
    preview: {
      kind: 'raster',
      seed: 95,
      caption: 'Color shows the coefficients of two learned factors.'
    },
    related: ['spectral-unmixing', 'raster-endmember-discovery', 'raster-spectral-isra'],
    reference: 'api/gpu-raster/remote-sensing',
    maturity: 'stable'
  },
  {
    id: 'raster-spectral-classification',
    symbol: 'GPURasterSpectralClassification',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Classical spectral classification',
    summary: 'Fits mean spectra from labelled zones and classifies complete raster pixels.',
    explanation:
      'Compare Euclidean distance and spectral angle on one aligned scene of up to 1,048,576 cells, 16 bands and 32 classes, subject to GPU binding and dispatch limits. A missing band excludes the pixel, and spectral angle skips zero-length spectra. Subnormal components can flush to zero, and a Euclidean distance can overflow to infinity while its class remains valid.',
    interpretation: {
      summary:
        'Read the class ID with its validity and the distance in the selected method’s units.',
      cautions: [
        {
          text: 'Training and prediction use the same scene. Use separate evaluation labels and a mask to measure accuracy.'
        },
        {text: 'Equal computed scores select the smallest class ID. An absent class is skipped.'},
        {
          text: 'Spectral angle is measured in radians. Euclidean distance uses calibrated band units.'
        },
        {
          text: 'Packed spectra must fit one storage binding. Calibration uses 8 × 8 workgroups and training counts use 256 lanes. Classification needs seven storage bindings, or eight with an unresolved count.'
        }
      ]
    },
    dataTypes: {input: ['raster'], output: ['raster', 'table']},
    useCases: ['classify'],
    domains: ['remote-sensing'],
    params: [
      makeParam('grid', 'GPURasterMetadata', 'Aligned resident raster grid.', {required: true}),
      makeParam(
        'bands',
        'readonly GPURasterBand[]',
        'Ordered scalar bands with calibration and optional validity.',
        {
          required: true
        }
      ),
      makeParam(
        'zones',
        UINT,
        'Packed training IDs. IDs outside the dense class range mark unlabelled cells.',
        {
          required: true
        }
      ),
      makeParam('classCount', 'number', 'Dense class count from 1 to 32.', {required: true}),
      makeParam(
        'method',
        'GPURasterSpectralClassificationMethod',
        'Euclidean minimum distance or spectral angle.',
        {
          required: true
        }
      ),
      makeParam(
        'output',
        'GPURasterSpectralClassificationOutput',
        'Separate caller-owned output views.',
        {
          required: true
        }
      )
    ],
    outputs: [
      makeOutput('labels', UINT, 'Class ID per cell, or 0xffffffff when unclassified.'),
      makeOutput(
        'distance',
        FLOAT,
        'Euclidean distance or angle in radians. NaN when unclassified.'
      ),
      makeOutput('validity', UINT, 'One per classified cell and zero otherwise.'),
      makeOutput('mean', FLOAT, 'Class-major mean spectra, with NaNs for absent classes.'),
      makeOutput('classCounts', UINT, 'Complete training spectra per class.'),
      makeOutput(
        'status',
        'GPURasterSpectralClassificationStatus',
        'Optional scalar invalid and unresolved counts.'
      )
    ],
    example: [
      "import type {GPUCommandGraph} from '@luma.gl/graph/gpu-core';",
      `import {GPURasterSpectralClassification, type GPURasterSpectralClassificationProps} from '${IMPORT_PATH}';`,
      '',
      'declare const graph: GPUCommandGraph;',
      'declare const inputs: Pick<GPURasterSpectralClassificationProps,',
      "  'grid' | 'bands' | 'zones' | 'classCount'>;",
      "declare const output: GPURasterSpectralClassificationProps['output'];",
      '',
      "graph.add(new GPURasterSpectralClassification({...inputs, method: 'spectral-angle', output}));"
    ].join('\n'),
    preview: {
      kind: 'raster',
      seed: 96,
      caption: 'Synthetic spectra classified by distance or angle.'
    },
    related: ['spectral-unmixing', 'raster-endmember-discovery', 'raster-reclassify'],
    reference: 'api/gpu-raster/remote-sensing',
    maturity: 'experimental'
  },
  {
    id: 'raster-pansharpen',
    symbol: 'GPURasterPansharpen',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Raster pansharpening',
    summary:
      'Fuses panchromatic detail with multispectral bands and optionally measures spectral distortion.',
    explanation:
      'Resample two to four multispectral bands to the PAN grid, then choose Brovey, fast IHS, Gram–Schmidt mode 1 or high-pass injection. Against an aligned reference, measure RMSE, UIQI, spectral angle, ERGAS or four-band Q4. Brovey preserves spectra at zero or near-cancelled intensity and invalidates ratio overflow, while Gram–Schmidt can invalidate spectra when PAN variance is positive and a nonzero centered intensity sum of squares falls below the normal float32 range.',
    dataTypes: {input: ['raster'], output: ['raster', 'table']},
    useCases: ['transform', 'measure'],
    domains: ['remote-sensing'],
    params: [
      makeParam('grid', 'GPURasterMetadata', 'Common grid and affine of the panchromatic band.', {
        required: true
      }),
      makeParam('panchromatic', 'GPURasterBand', 'Calibrated PAN band with optional validity.', {
        required: true
      }),
      makeParam(
        'multispectral',
        'readonly GPURasterBand[]',
        'Two to four named bands already resampled to the PAN grid.',
        {required: true}
      ),
      makeParam(
        'reference',
        'readonly GPURasterBand[]',
        'Optional comparison bands in the same grid and band ID order.'
      ),
      makeParam('method', 'GPURasterPansharpenMethod', 'Brovey, fast IHS, Gram–Schmidt or HPF.', {
        required: true
      }),
      makeParam('boxFilterSize', 'number', 'Odd box side in pixels, from 1 to 17, for HPF.', {
        default: '3'
      }),
      makeParam('parameters', FLOAT, 'Six float32 words for weights, gain and resolution ratio.', {
        required: true
      }),
      makeParam(
        'output',
        'GPURasterPansharpenOutput',
        'Caller-owned fused bands, shared validity, counts and optional metrics.',
        {required: true}
      )
    ],
    outputs: [
      makeOutput(
        'bands',
        'readonly GraphDataView<"float32">[]',
        'Calibrated bands in input order.'
      ),
      makeOutput('validity', UINT, 'Shared validity for the fused spectrum at each cell.'),
      makeOutput('status', '{validCount: GPUStatusScalar}', 'Exact count of valid fused cells.'),
      makeOutput(
        'metrics',
        'GPURasterPansharpenMetricsOutput',
        'RMSE, UIQI, mean SAM in degrees, ERGAS, optional Q4 and support counts.'
      )
    ],
    example: [
      "import type {GPUCommandGraph} from '@luma.gl/graph/gpu-core';",
      "import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';",
      `import {GPURasterPansharpen, getGPURasterPansharpenParameterValues, type GPURasterPansharpenProps} from '${IMPORT_PATH}';`,
      '',
      'declare const graph: GPUCommandGraph;',
      "declare const inputs: Pick<GPURasterPansharpenProps, 'grid' | 'panchromatic' | 'multispectral' | 'output'>;",
      '// The multispectral bands have already been resampled to the PAN grid.',
      'const ids = inputs.multispectral.map(band => band.id);',
      'const packed = getGPURasterPansharpenParameterValues(ids, {injectionGain: 1});',
      "const settings = new GPUParameterBuffer(graph.device, {id: 'pansharpen-settings', format: 'float32', length: packed.length});",
      'graph.add(new GPURasterPansharpen({',
      '  ...inputs,',
      "  method: 'hpf',",
      '  boxFilterSize: 5,',
      '  parameters: settings.importToGraph(graph)',
      '}));',
      'const compiled = await graph.compileAsync();',
      'settings.write(packed);',
      'compiled.encode(graph.device.commandEncoder, {parameters: undefined});'
    ].join('\n'),
    preview: {
      kind: 'raster',
      caption: 'Swipe from resampled Sentinel-2 RGB to fusion with simulated PAN detail.'
    },
    related: ['raster-registration', 'raster-sampling', 'spectral-unmixing'],
    reference: 'api/gpu-raster/remote-sensing',
    maturity: 'experimental'
  },
  {
    id: 'raster-dark-object-correction',
    symbol: 'GPURasterDarkObjectCorrection',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Raster dark-object correction',
    summary: 'Removes one additive path reflectance estimate from a calibrated L1C band.',
    explanation:
      'Select dark pixels on the band grid. The GPU takes the smallest usable selected reflectance, floors it at zero and subtracts it from each usable pixel. The corrected band can feed a spectral index.',
    interpretation: {
      summary:
        'pathReflectance is the removed offset. Use the validity plane to interpret the corrected band on the original grid.',
      cautions: [
        {
          text: 'The darkest selected pixel is assumed to have zero clear reflectance and haze adds one offset to the whole window. Paired L2A qualification remains open.'
        },
        {
          text: 'Supply one packed float32 storage band with identity calibration, an invertible affine and an aligned uint32 mask. Device binding, view alignment, allocation and statistics dispatch limits apply. Scratch grows with cell count.'
        },
        {
          text: 'An empty usable selection invalidates the entire output. Missing input and out-of-range float32 residuals are invalid. In-range values can be negative or above one and are subject to rounding and subnormal flushing.'
        }
      ]
    },
    dataTypes: {input: ['raster'], output: ['raster', 'table']},
    useCases: ['transform'],
    domains: ['remote-sensing'],
    params: [
      makeParam('grid', 'GPURasterMetadata', 'Shared grid and affine of the band and mask.', {
        required: true
      }),
      makeParam(
        'input',
        'GPURasterBufferBand<"float32">',
        'Calibrated TOA reflectance with optional uint32 validity.',
        {required: true}
      ),
      makeParam('mask', UINT, 'Nonzero words select candidate dark pixels.', {required: true}),
      makeParam(
        'output',
        'GPURasterDarkObjectCorrectionOutput',
        'Separate caller-owned correction, validity, path and optional flag views.',
        {required: true}
      )
    ],
    outputs: [
      makeOutput('values', FLOAT, 'Corrected reflectance in source cell order.'),
      makeOutput('validity', UINT, 'One where the corrected reflectance is usable.'),
      makeOutput('pathReflectance', FLOAT, 'One nonnegative path estimate, or NaN if unavailable.'),
      makeOutput(
        'status.approximation',
        UINT,
        'Optional flag set to one when a path estimate is published.'
      )
    ],
    example: [
      "import type {GPUCommandGraph} from '@luma.gl/graph/gpu-core';",
      `import {GPURasterDarkObjectCorrection, type GPURasterDarkObjectCorrectionProps} from '${IMPORT_PATH}';`,
      '',
      'declare const graph: GPUCommandGraph;',
      '// The input is already calibrated TOA and the mask is on the same grid.',
      'declare const ports: GPURasterDarkObjectCorrectionProps;',
      'const correction = new GPURasterDarkObjectCorrection(ports);',
      'graph.add(correction);',
      '// Pass correction.outputBand to downstream spectral operations.',
      'const compiled = await graph.compileAsync();',
      'compiled.encode(graph.device.commandEncoder, {parameters: undefined});'
    ].join('\n'),
    preview: {
      kind: 'raster',
      caption: 'Swipe between hazy and corrected synthetic reflectance.'
    },
    related: ['normalized-burn-ratio', 'raster-quality-mask'],
    reference: 'api/gpu-raster/remote-sensing',
    maturity: 'experimental'
  },
  {
    id: 'raster-cloud-mask',
    symbol: 'GPURasterCloudMask',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Raster cloud mask',
    summary:
      'Classifies clear ground, thick cloud, thin cloud and cloud shadow in aligned optical rasters.',
    explanation:
      'Supply OmniCloudMask V2–V4 weights and aligned red, green and near-infrared bands. The GPU blends model logits across overlapping tiles and returns per-cell probabilities. The live scene uses deterministic illustrative weights.',
    interpretation: {
      summary:
        'The winning class labels each cell. The four probability planes give the model scores after softmax.',
      cautions: [
        {
          text: 'Tile normalization, global model context and the overlap taper can change class labels relative to full-scene or upstream mosaics.'
        },
        {
          text: 'Use 10–50 m imagery for V2 or 5–50 m for V3 and V4. Effective tile axes must be at least 32 pixels and fit device limits.'
        },
        {
          text: 'A convolution or covariance failure can exclude a tile. Read probabilities once complete is one.'
        }
      ]
    },
    dataTypes: {input: ['raster', 'terrain'], output: ['raster', 'terrain', 'table']},
    useCases: ['classify'],
    domains: ['remote-sensing'],
    params: [
      makeParam('grid', 'GPURasterMetadata', 'Shared raster dimensions and affine.', {
        required: true
      }),
      makeParam(
        'input',
        'GPURasterCloudMaskProps["input"]',
        'Red, green and near-infrared float32 bands.',
        {required: true}
      ),
      makeParam('modelVersion', 'RasterCloudMaskModelVersion', 'Use V2, V3 or V4 checkpoints.', {
        required: true
      }),
      makeParam(
        'weights',
        'readonly GPURasterCloudMaskWeights[]',
        'Packed shards for one encoder or the two-encoder ensemble.',
        {required: true}
      ),
      makeParam('tileWidth', 'number', 'Requested tile width in pixels, from 32 to 2,048.', {
        required: true
      }),
      makeParam('tileHeight', 'number', 'Requested tile height in pixels, from 32 to 2,048.', {
        required: true
      }),
      makeParam('halo', 'number', 'Overlap margin in pixels on each internal tile edge.', {
        required: true
      }),
      makeParam(
        'maximumTileBatchByteLength',
        'number',
        'Byte budget for reusable tile workspace and mosaic correction.',
        {required: true}
      )
    ],
    moreRequired: ['device', 'output'],
    outputs: [
      makeOutput('probabilities', FLOAT, 'Four channel-major probability planes.'),
      makeOutput('labels', UINT, 'Winning class index, or 0xffffffff for missing data.'),
      makeOutput('validity', UINT, 'One where a finite tile prediction contributes.'),
      makeOutput('weightSum', FLOAT, 'Accumulated weights of contributing tiles.'),
      makeOutput(
        'status',
        'GPURasterCloudMaskOutput["status"]',
        'Tile and batch counts, approximation and completion.'
      )
    ],
    example: [
      "import {createTransientView, type GPUCommandGraph} from '@luma.gl/graph/gpu-core';",
      `import {GPURasterCloudMask, type GPURasterCloudMaskProps} from '${IMPORT_PATH}';`,
      '',
      'declare const graph: GPUCommandGraph;',
      'declare const scene: Pick<GPURasterCloudMaskProps, "grid" | "input" | "modelVersion" | "weights">;',
      'const cellCount = scene.grid.width * scene.grid.height;',
      "const view = <Format extends 'float32' | 'uint32'>(id: string, format: Format, length: number) => createTransientView(graph, id, format, length);",
      "const status = (name: string) => view(name, 'uint32', 1);",
      'graph.add(new GPURasterCloudMask({',
      '  ...scene, device: graph.device, tileWidth: 32, tileHeight: 32, halo: 8,',
      '  maximumTileBatchByteLength: 8 * 1024 ** 2,',
      '  output: {',
      "    probabilities: view('probabilities', 'float32', 4 * cellCount),",
      "    labels: view('labels', 'uint32', cellCount),",
      "    validity: view('validity', 'uint32', cellCount),",
      "    weightSum: view('weight-sum', 'float32', cellCount),",
      '    status: {',
      "      complete: status('complete'), approximation: status('approximation'),",
      "      tileCount: status('tiles'), batchCount: status('batches'),",
      "      budgetLimitedBatchCount: status('extra-batches')",
      '    }',
      '  }',
      '}));',
      'const compiled = await graph.compileAsync();',
      'compiled.encode(graph.device.commandEncoder, {parameters: undefined});'
    ].join('\n'),
    preview: {
      kind: 'raster',
      caption: 'Synthetic imagery and cloud classes with illustrative weights.'
    },
    related: ['tiled-inference', 'raster-mosaic', 'raster-prediction-confidence'],
    reference: 'api/gpu-raster/remote-sensing',
    maturity: 'partial'
  },

  {
    id: 'raster-prediction-confidence',
    symbol: 'GPURasterPredictionConfidence',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Raster prediction confidence',
    summary:
      'Maps class confidence and ensemble disagreement and checks calibration against reference labels.',
    explanation:
      'Use aligned class probability or logit bands to find uncertain pixels. Add labels to build reliability bins and score calibration, or fit a bounded temperature for logits.',
    interpretation: {
      summary:
        'High entropy means the mean probabilities are spread across classes. BALD measures how much individual ensemble members disagree.',
      cautions: [
        {
          text: 'Use separate labels to evaluate a fitted temperature. Extreme logits and sparse labels can make the reported fit loss NaN.'
        }
      ]
    },
    dataTypes: {input: ['raster'], output: ['raster', 'table']},
    useCases: ['classify', 'model', 'summarize'],
    domains: ['remote-sensing'],
    params: [
      makeParam('grid', 'GPURasterMetadata', 'Shared raster dimensions and invertible affine.', {
        required: true
      }),
      makeParam(
        'input',
        'readonly (readonly GPURasterBand<"float32">[])[]',
        'Bands ordered by member, then by class.',
        {
          required: true
        }
      ),
      makeParam(
        'inputKind',
        '"probability" | "logit"',
        'Logit mode applies softmax to each member.',
        {
          default: '"probability"'
        }
      ),
      makeParam(
        'calibration',
        'GPURasterPredictionConfidenceCalibration',
        'Reference labels, bin count and optional logit temperature fit.'
      ),
      makeParam(
        'output',
        'GPURasterPredictionConfidenceOutput',
        'Distinct packed destinations for the selected outputs.',
        {
          required: true
        }
      )
    ],
    outputs: [
      makeOutput('argmaxClass', UINT, 'Winning zero-based class. Ties go to the lowest class.'),
      makeOutput('maximumProbability', FLOAT, 'Highest probability per cell.'),
      makeOutput('margin', FLOAT, 'Difference between the two highest probabilities.'),
      makeOutput(
        'normalizedEntropy',
        FLOAT,
        'Predictive entropy divided by the log of the class count.'
      ),
      makeOutput('validity', UINT, 'One for a valid prediction, zero for an invalid cell.'),
      makeOutput(
        'ensemble',
        'GPURasterPredictionConfidenceEnsembleOutput',
        'Mean probabilities, both entropies, BALD and variation ratio.'
      ),
      makeOutput(
        'calibration',
        'GPURasterPredictionConfidenceCalibrationOutput',
        'Reliability bins, ECE, MCE, Brier score and optional temperature fit.'
      )
    ],
    example: makeExample({
      symbols: ['GPURasterPredictionConfidence', 'makeGPURasterMetadata'],
      setup: [
        GRID_LINE,
        'const cellCount = grid.width * grid.height;',
        '// Supply two populated float32 logit bands on this grid.',
        'declare const input: ConstructorParameters<typeof GPURasterPredictionConfidence>[0]["input"];'
      ],
      constructorSymbol: 'GPURasterPredictionConfidence',
      props: [
        `grid, input, inputKind: 'logit',`,
        'output: {',
        `  argmaxClass: view('class', 'uint32', cellCount),`,
        `  maximumProbability: view('confidence', 'float32', cellCount),`,
        `  margin: view('margin', 'float32', cellCount),`,
        `  normalizedEntropy: view('entropy', 'float32', cellCount),`,
        `  validity: view('validity', 'uint32', cellCount)`,
        '}'
      ]
    }),
    preview: {
      kind: 'raster',
      seed: 96,
      caption: 'Predictive entropy and reliability for two synthetic models.'
    },
    related: ['ensemble-reliability', 'raster-embedding-knn-classifier', 'spectral-unmixing'],
    reference: 'api/gpu-raster/operations-analysis',
    maturity: 'experimental'
  },
  {
    id: 'raster-gaussian-exceedance',
    symbol: 'GPURasterGaussianExceedance',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Raster Gaussian exceedance',
    summary: 'Estimates the probability of strictly exceeding a threshold at each raster cell.',
    explanation:
      'Use aligned mean and variance bands, local kriging predictions or expected splat depth and variance. The live threshold is in the calibrated mean units.',
    interpretation: {
      summary:
        'With positive variance, a threshold at the mean gives a probability of one half. With zero variance, equality gives zero.',
      cautions: [
        {
          text: 'The Gaussian moment approximation can round near-one or far-tail probabilities to one or zero. Splat variance measures depth spread.'
        },
        {
          text: 'Missing values, nonfinite thresholds and negative or subnormal variances invalidate cells. Use up to 8,388,608 aligned cells within device limits.'
        }
      ]
    },
    dataTypes: {input: ['raster'], output: ['raster']},
    useCases: ['model'],
    domains: ['remote-sensing'],
    params: [
      makeParam('grid', 'GPURasterMetadata', 'Aligned dimensions and invertible affine.', {
        required: true
      }),
      makeParam('input', 'GPUVarianceProductInput', 'Packed bands, kriging or splat depth.', {
        required: true
      }),
      makeParam('parameters', FLOAT, 'One packed float32 threshold in calibrated mean units.', {
        required: true
      }),
      makeParam('output', 'GPURasterGaussianExceedanceOutput', 'Distinct writable destinations.', {
        required: true
      })
    ],
    outputs: [
      makeOutput('probability', FLOAT, 'Strict Gaussian exceedance probability or NaN.'),
      makeOutput('validity', UINT, 'One for a usable probability, zero for an invalid cell.'),
      makeOutput('status', 'GPUVarianceProductStatus', 'Approximation and whole-input loss flags.')
    ],
    example: makeExample({
      symbols: [
        'getGPURasterGaussianExceedanceParameterValues',
        'GPURasterGaussianExceedance',
        'makeGPURasterMetadata'
      ],
      setup: [
        GRID_LINE,
        'const cellCount = grid.width * grid.height;',
        '// Supply resident estimates with this grid order and compatible units.',
        'declare const input: ConstructorParameters<typeof GPURasterGaussianExceedance>[0]["input"];'
      ],
      parameters: {
        format: 'float32',
        values: 'getGPURasterGaussianExceedanceParameterValues(0)'
      },
      constructorSymbol: 'GPURasterGaussianExceedance',
      props: [
        'grid, input,',
        'output: {',
        "  probability: view('probability', 'float32', cellCount),",
        "  validity: view('validity', 'uint32', cellCount),",
        "  status: {approximation: view('approximation', 'uint32', 1),",
        "    inputIncomplete: view('input-incomplete', 'uint32', 1)}",
        '}'
      ]
    }),
    preview: {
      kind: 'raster',
      caption: 'Strict exceedance on a synthetic mean and variance grid.'
    },
    related: ['raster-change-significance', 'local-kriging', 'splat-depth-variance'],
    reference: 'api/gpu-raster/operations-analysis',
    maturity: 'experimental'
  },
  {
    id: 'raster-change-significance',
    symbol: 'GPURasterChangeSignificance',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Raster change significance',
    summary:
      'Maps signed change, change variance and two-sided Gaussian p-values for aligned epochs.',
    explanation:
      'Supply before and after estimates on one grid. Choose independence explicitly or provide a feasible same-cell covariance band in squared mean units.',
    interpretation: {
      summary:
        'A smaller p-value means less compatibility with zero change under the supplied Gaussian variance model. With zero change variance, equal means give one and unequal means give zero.',
      cautions: [
        {
          text: 'P-values are per-cell and unadjusted. Inference about a change in an estimated mean requires a variance model for the estimator.'
        },
        {
          text: 'Missing or incompatible values, negative or subnormal variances and difference variance rounded to the largest float32 value invalidate cells. Extreme tails can round to zero.'
        },
        {
          text: 'Use up to 8,388,608 aligned cells within device limits. Covariance is between epochs at the same cell.'
        }
      ]
    },
    dataTypes: {input: ['raster'], output: ['raster']},
    useCases: ['detect-change'],
    domains: ['remote-sensing'],
    params: [
      makeParam('grid', 'GPURasterMetadata', 'Aligned dimensions and invertible affine.', {
        required: true
      }),
      makeParam('before', 'GPUVarianceProductInput', 'Before mean and variance estimates.', {
        required: true
      }),
      makeParam('after', 'GPUVarianceProductInput', 'After mean and variance estimates.', {
        required: true
      }),
      makeParam(
        'dependence',
        'GPURasterChangeSignificanceDependence',
        'Explicit independence or same-cell covariance with optional calibration.',
        {required: true}
      ),
      makeParam('output', 'GPURasterChangeSignificanceOutput', 'Distinct writable destinations.', {
        required: true
      })
    ],
    outputs: [
      makeOutput('difference', FLOAT, 'Signed change, after minus before, or NaN.'),
      makeOutput('variance', FLOAT, 'Variance of the difference or NaN.'),
      makeOutput('pValue', FLOAT, 'Unadjusted two-sided Gaussian p-value or NaN.'),
      makeOutput('validity', UINT, 'One for usable outputs, zero for an invalid cell.'),
      makeOutput('status', 'GPUVarianceProductStatus', 'Approximation and whole-input loss flags.')
    ],
    example: makeExample({
      symbols: ['GPURasterChangeSignificance', 'makeGPURasterMetadata'],
      setup: [
        GRID_LINE,
        'const cellCount = grid.width * grid.height;',
        '// Supply resident before and after estimates on this grid.',
        'type Props = ConstructorParameters<typeof GPURasterChangeSignificance>[0];',
        'declare const before: Props["before"], after: Props["after"];'
      ],
      constructorSymbol: 'GPURasterChangeSignificance',
      props: [
        "grid, before, after, dependence: {kind: 'independent'},",
        'output: {',
        "  difference: view('difference', 'float32', cellCount),",
        "  variance: view('change-variance', 'float32', cellCount),",
        "  pValue: view('p-value', 'float32', cellCount),",
        "  validity: view('validity', 'uint32', cellCount),",
        "  status: {approximation: view('approximation', 'uint32', 1),",
        "    inputIncomplete: view('input-incomplete', 'uint32', 1)}",
        '}'
      ]
    }),
    preview: {
      kind: 'raster',
      caption: 'Two-sided p-values for two synthetic epochs with supplied covariance.'
    },
    related: ['raster-gaussian-exceedance', 'change-detection', 'splat-depth-variance'],
    reference: 'api/gpu-raster/operations-analysis',
    maturity: 'experimental'
  },
  // Time ----------------------------------------------------------------------------------------
  {
    id: 'change-detection',
    symbol: 'GPUChangeDetection',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Change detection',
    summary:
      'Per-cell change between dates: difference, log ratio, t-test, Theil-Sen slope and Mann-Kendall trend.',
    explanation:
      'Finds where a landscape changed and whether the change is significant. Request outputs for two-slice comparison, group tests or trends; multiband stacks give change magnitude and direction.',
    dataTypes: {input: ['raster', 'time-series'], output: ['raster']},
    useCases: ['detect-change'],
    domains: ['remote-sensing', 'ecology'],
    params: [
      makeParam('slices', FLOAT, 'Stack indexed (cell * sliceCount + slice) * bandCount + band.', {
        required: true
      }),
      makeParam('cellCount', 'number', 'Number of cells.', {required: true}),
      makeParam('sliceCount', 'number', 'Number of time slices.', {required: true}),
      makeParam('bandCount', 'number', 'Bands per slice; 2 to 16 gives magnitude.'),
      makeParam('mask', UINT, 'Per-cell mask; zero skips the cell.'),
      makeParam(
        'significanceSource',
        'GPUChangeDetectionSignificanceSource',
        'Test behind the significance class.'
      ),
      makeParam('parameters', FLOAT, 'Packed slices, epsilon, alpha, split.', {required: true}),
      makeParam('output', 'GPUChangeDetectionOutput', 'Requested change layers.', {required: true})
    ],
    outputs: [
      makeOutput('difference', FLOAT, 'After minus before.'),
      makeOutput('logRatio', FLOAT, 'Log ratio of after to before.'),
      makeOutput('percentChange', FLOAT, 'Percent change from before.'),
      makeOutput('tStatistic', FLOAT, 'Welch t statistic between groups.'),
      makeOutput('tPValue', FLOAT, 'Welch test p-value.'),
      makeOutput('senSlope', FLOAT, 'Sen slope per cell.'),
      makeOutput('mannKendallZ', FLOAT, 'Mann-Kendall z per cell.'),
      makeOutput('significance', UINT, '0 none, 1 significant increase, 2 decrease.')
    ],
    example: makeExample({
      symbols: ['getGPUChangeDetectionParameterValues', 'GPUChangeDetection'],
      parameters: {
        format: 'float32',
        values: 'getGPUChangeDetectionParameterValues({beforeSlice: 0, afterSlice: 5})'
      },
      setup: ['const cellCount = 512 * 512;', 'const sliceCount = 6;'],
      constructorSymbol: 'GPUChangeDetection',
      props: [
        'cellCount,',
        'sliceCount,',
        `slices: view('stack', 'float32', cellCount * sliceCount),`,
        'output: {',
        `  difference: view('difference', 'float32', cellCount),`,
        `  senSlope: view('slope', 'float32', cellCount)`,
        '}'
      ]
    }),
    preview: {kind: 'time-series', seed: 101, caption: 'Trend and significance per cell.'},
    related: ['normalized-burn-ratio', 'seasonal-break-detection', 'temporal-composite'],
    lensScenario: 'gpu-raster.change-detection',
    reference: 'api/gpu-raster/operations-analysis',
    maturity: 'stable'
  },
  {
    id: 'seasonal-break-detection',
    symbol: 'GPURasterSeasonalBreak',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Seasonal break detection',
    summary: 'Fits a trend plus seasonal harmonic per cell and finds at most one level shift.',
    explanation:
      'Use it to date disturbances such as clearing, fire or flooding in a long time series. A BIC gain test decides whether a break is real; `monitoring` can flag new observations.',
    dataTypes: {input: ['raster', 'time-series'], output: ['raster']},
    useCases: ['detect-change', 'model'],
    domains: ['remote-sensing', 'ecology'],
    params: [
      makeParam('cellCount', 'number', 'Number of cells.', {required: true}),
      makeParam('sliceCount', 'number', 'Observations per cell.', {required: true}),
      makeParam('values', FLOAT, 'Series per cell, cell-major.', {required: true}),
      makeParam('mask', UINT, 'Per-observation validity flags.'),
      makeParam('period', 'number', 'Seasonal period in slices.', {required: true}),
      makeParam('minimumSegmentLength', 'number', 'Fewest observations on each side.', {
        required: true
      }),
      makeParam('minimumBICGain', 'number', 'Required BIC improvement for a break.'),
      makeParam('seasonality', '"harmonic" | "dummy"', 'Seasonal model.')
    ],
    outputs: [
      makeOutput('breakIndex', UINT, 'Slice of the detected break per cell.'),
      makeOutput('improvement', FLOAT, 'BIC improvement from adding the break.'),
      makeOutput('coefficients', FLOAT, 'Fitted coefficients per cell.'),
      makeOutput('components', FLOAT, 'Model components per cell.'),
      makeOutput('status', UINT, '0 fit, 1 insufficient support, 2 rank failure.')
    ],
    example: makeExample({
      symbols: ['GPURasterSeasonalBreak'],
      setup: ['const cellCount = 256 * 256;', 'const sliceCount = 120; // monthly observations'],
      constructorSymbol: 'GPURasterSeasonalBreak',
      props: [
        'cellCount,',
        'sliceCount,',
        `values: view('series', 'float32', cellCount * sliceCount),`,
        'period: 12,',
        'minimumSegmentLength: 12,',
        'output // coefficients, components, breakIndex, improvement, status'
      ]
    }),
    preview: {kind: 'time-series', seed: 102, caption: 'A level shift against a seasonal cycle.'},
    related: ['change-detection', 'temporal-composite', 'enhanced-vegetation-index'],
    lensScenario: 'gpu-raster.raster-seasonal-break',
    reference: 'api/gpu-raster/remote-sensing',
    maturity: 'stable'
  },
  {
    id: 'temporal-composite',
    symbol: 'GPURasterTemporal',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Temporal composite',
    summary: 'Per-cell mean, median, minimum, maximum or Savitzky-Golay smoothing over time.',
    explanation:
      'Builds cloud-free composites or to smooth noisy index series. Composites write one row per cell; smoothing writes one per cell and slice.',
    dataTypes: {input: ['raster', 'time-series'], output: ['raster']},
    useCases: ['summarize', 'transform'],
    domains: ['remote-sensing', 'ecology'],
    params: [
      makeParam('cellCount', 'number', 'Number of cells.', {required: true}),
      makeParam('sliceCount', 'number', 'Observations per cell.', {required: true}),
      makeParam('values', FLOAT, 'Series per cell, cell-major.', {required: true}),
      makeParam('mask', UINT, 'Per-observation validity flags.'),
      makeParam(
        'operation',
        '"mean" | "median" | "minimum" | "maximum" | "savitzky-golay"',
        'Reduction or filter.',
        {required: true}
      ),
      makeParam('windowLength', 'number', 'Savitzky-Golay window, odd 3 to 15.'),
      makeParam('polynomialOrder', 'number', 'Savitzky-Golay polynomial order.'),
      makeParam('output', '{values}', 'values, validCount, chosenSlice, status.', {required: true})
    ],
    outputs: [
      makeOutput('values', FLOAT, 'Composite or smoothed values.'),
      makeOutput('validCount', UINT, 'Valid observations used.'),
      makeOutput('chosenSlice', UINT, 'Slice that supplied an extreme or median.'),
      makeOutput('status', UINT, 'Per-cell status word.')
    ],
    example: makeExample({
      symbols: ['GPURasterTemporal'],
      setup: ['const cellCount = 512 * 512;', 'const sliceCount = 8;'],
      constructorSymbol: 'GPURasterTemporal',
      props: [
        'cellCount,',
        'sliceCount,',
        `values: view('scenes', 'float32', cellCount * sliceCount),`,
        `mask: view('clear', 'uint32', cellCount * sliceCount),`,
        `operation: 'median',`,
        'output: {',
        `  values: view('composite', 'float32', cellCount), validCount: view('counts', 'uint32', cellCount),`,
        `  chosenSlice: view('chosen', 'uint32', cellCount), status: view('status', 'uint32', cellCount)`,
        '}'
      ]
    }),
    preview: {kind: 'time-series', seed: 103, caption: 'Many dates collapse to one clear view.'},
    related: ['cell-statistics', 'change-detection', 'seasonal-break-detection'],
    lensScenario: 'gpu-raster.raster-temporal',
    reference: 'api/gpu-raster/remote-sensing',
    maturity: 'stable'
  }
];
