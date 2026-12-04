// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// Catalog group "raster-embeddings-flow": per-pixel embedding rasters (AlphaEarth-style decoding,
// similarity search, change, clustering, classification, PCA, zone means, overviews) and the
// flow and tensor diagnostics (flow maps, Lyapunov exponents, topology, tensor eigenfields).

import type {CatalogEntry, OutputDoc, ParamDoc} from '../schema';

const IMPORT_PATH = '@luma-contributors/analysis/raster-analysis';
const EMBEDDINGS_REFERENCE = 'api/gpu-raster/raster-embeddings';
const LAGRANGIAN_REFERENCE = 'api/gpu-raster/flow-map-and-particle-diagnostics';

const FLOAT = 'GraphDataView<"float32">';
const UINT = 'GraphDataView<"uint32">';
const POINTS = 'GraphDataView<"float32x2">';

type ExampleOptions = {
  symbols: string[];
  setup?: string[];
  /** Expression for the packed per-frame float32 parameters. */
  parameters?: string;
  constructorSymbol: string;
  props: string[];
  addToGraph?: boolean;
};

function makeExample(options: ExampleOptions): string {
  const lines = [
    `import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';`,
    ...(options.parameters
      ? [`import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';`]
      : []),
    `import {${[...options.symbols].sort().join(', ')}} from '${IMPORT_PATH}';`,
    '',
    `const graph = new GPUCommandGraph(device, {id: 'demo'});`,
    `const view = <Format extends 'float32' | 'uint32' | 'float32x2'>(id: string, format: Format, length: number) => createTransientView(graph, id, format, length);`,
    ...(options.setup ?? []),
    ...(options.parameters
      ? [
          `const values = ${options.parameters};`,
          `const parameters = new GPUParameterBuffer(device, {id: 'p', format: 'float32', length: values.length});`
        ]
      : [])
  ];
  const props = [
    ...(options.parameters ? ['parameters: parameters.importToGraph(graph),'] : []),
    ...options.props
  ];
  const open = options.addToGraph
    ? `new ${options.constructorSymbol}({`
    : `graph.add(new ${options.constructorSymbol}({`;
  lines.push(
    open,
    ...props.map(line => `  ${line}`),
    options.addToGraph ? '}).addToGraph(graph);' : '}));'
  );
  lines.push('const compiled = await graph.compileAsync();');
  if (options.parameters) lines.push('parameters.write(values);');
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

const SHAPE_LINE = 'const pixelCount = 512 * 512; const dimensions = 64;';
const VECTORS_PROP = "vectors: view('vectors', 'float32', pixelCount * dimensions),";
const PIXEL_PARAMS = [
  makeParam('pixelCount', 'number', 'Pixels of the raster, row-major.', {required: true}),
  makeParam('dimensions', 'number', 'Vector length, 1 to 128.', {required: true}),
  makeParam('vectors', FLOAT, 'Decoded vectors, `pixel * dimensions + band`.', {required: true}),
  makeParam('mask', UINT, 'Per-pixel QA; zero excludes the pixel.')
];

export const entries: CatalogEntry[] = [
  // Embedding rasters ---------------------------------------------------------------------------
  {
    id: 'tessera-nano-encoder',
    symbol: 'GPUTesseraNanoEncoder',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'TESSERA Nano encoder',
    summary:
      'Encodes annual Sentinel-2 and Sentinel-1 observations as a 128-component vector per pixel.',
    explanation:
      'Encode co-registered optical and radar histories and pass the vectors to embedding analysis. The preview uses illustrative weights. Supply real weights for real output.',
    dataTypes: {input: ['time-series'], output: ['raster', 'table']},
    useCases: ['transform'],
    domains: ['remote-sensing'],
    params: [
      makeParam('pixelCount', 'number', 'Number of aligned pixels in the batch, 0 to 64.', {
        required: true
      }),
      makeParam(
        'sentinel2',
        'TesseraNanoSentinel2Stream',
        'Optical observations and an optional cloud mask.'
      ),
      makeParam(
        'sentinel1Ascending',
        'TesseraNanoObservationStream',
        'Ascending radar observations with an optional per-slot observation mask.'
      ),
      makeParam(
        'sentinel1Descending',
        'TesseraNanoObservationStream',
        'Descending radar observations with an optional per-slot observation mask.'
      ),
      makeParam(
        'standardize',
        'boolean',
        'Apply training statistics. Mask radar slots with valid zero bands.',
        {
          default: 'true'
        }
      ),
      makeParam('weights', FLOAT, 'Packed checkpoint weights supplied by the caller.', {
        required: true
      }),
      makeParam('weightLayout', 'TesseraNanoWeightLayout', 'Canonical tensor shapes and offsets.', {
        required: true
      }),
      makeParam(
        'output',
        'GPUTesseraNanoEncoderOutput',
        'Caller-owned vector and diagnostic views.',
        {
          required: true
        }
      )
    ],
    outputs: [
      makeOutput('vectors', FLOAT, '128 components per pixel, all NaN where invalid.'),
      makeOutput('validity', UINT, 'One for a valid pixel and zero for NoData.'),
      makeOutput(
        'status',
        '{invalidCount: GraphDataView<"uint32">}',
        'One row counting invalid pixels.'
      ),
      makeOutput(
        'quantized',
        '{words: GraphDataView<"uint32">; scales: GraphDataView<"float32">}',
        'Optional signed int8 words and per-pixel scales.'
      )
    ],
    example: `import {createTransientView} from '@luma.gl/graph/gpu-core';
import {GPUTesseraNanoEncoder, getTesseraNanoWeightLayout} from '${IMPORT_PATH}';

// Import packed optical, ascending radar and checkpoint weights into graph first.
const pixelCount = 16;
graph.add(new GPUTesseraNanoEncoder({
  pixelCount,
  sentinel2: {observationCount: 8, observations: optical},
  sentinel1Ascending: {observationCount: 4, observations: radar},
  weights,
  weightLayout: getTesseraNanoWeightLayout(),
  output: {
    vectors: createTransientView(graph, 'vectors', 'float32', pixelCount * 128),
    validity: createTransientView(graph, 'validity', 'uint32', pixelCount),
    status: {invalidCount: createTransientView(graph, 'invalid', 'uint32', 1)}
  }
}));`,
    preview: {
      kind: 'raster',
      seed: 106,
      caption: 'Component 1 of a 128-component embedding per pixel.'
    },
    related: ['raster-embedding-dequantize', 'raster-embedding-similarity'],
    reference: EMBEDDINGS_REFERENCE,
    maturity: 'experimental'
  },
  {
    id: 'raster-galileo-encoder',
    symbol: 'GPURasterGalileoEncoder',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Galileo raster encoder',
    summary: 'Encodes co-registered sensor histories into patch and optional pixel embeddings.',
    explanation:
      'Encode a normalized raster tile with caller-supplied Galileo Nano or Tiny weights. Each patch combines its visible sensor observations with tile-wide context. The preview uses synthetic observations and illustrative weights.',
    interpretation: {
      summary: 'The preview maps the first component of each patch embedding.',
      cautions: [
        {
          text: 'Illustrative weights demonstrate the pipeline. Use a pretrained checkpoint for analysis.'
        },
        {text: 'A patch is invalid if a float32 channel sum overflows before averaging.'},
        {
          text: 'Tile-wide attention is limited to 1,536 declared token slots, including masked slots.'
        }
      ]
    },
    dataTypes: {
      input: ['raster', 'terrain', 'time-series'],
      output: ['raster', 'terrain', 'table']
    },
    useCases: ['transform'],
    domains: ['remote-sensing'],
    params: [
      makeParam('model', 'GalileoEncoderModel', 'Nano has 128 components. Tiny has 192.', {
        required: true
      }),
      makeParam(
        'grid',
        'GPURasterMetadata',
        'Square co-registered tile, at most 256 px per axis.',
        {
          required: true
        }
      ),
      makeParam('patchSize', 'number', 'Patch edge, 1 to 8 px, dividing the tile width.', {
        required: true
      }),
      makeParam('timeCount', 'number', 'Number of acquisition slots, 1 to 24.', {required: true}),
      makeParam(
        'groups',
        'GPURasterGalileoEncoderProps["groups"]',
        'Normalized bands by model group.',
        {
          required: true
        }
      ),
      makeParam('months', UINT, 'Zero-based months, required for temporal groups.'),
      makeParam('parameters', FLOAT, 'Packed ground sample spacing in metres per pixel.', {
        required: true
      }),
      makeParam('weights', FLOAT, 'Caller-supplied weights packed for the model and patch size.', {
        required: true
      })
    ],
    moreRequired: ['output'],
    outputs: [
      makeOutput(
        'patches',
        'GalileoEncoderEmbeddingRaster',
        'Packed patch vectors and validity flags.'
      ),
      makeOutput(
        'pixels',
        'GalileoEncoderEmbeddingRaster',
        'Optional patch vectors and flags on the input pixel grid.'
      ),
      makeOutput(
        'status',
        '{complete: GraphDataView<"uint32">}',
        'One when all patches and visible attention queries completed.'
      )
    ],
    example: `import {createTransientView} from '@luma.gl/graph/gpu-core';
import {GPURasterGalileoEncoder} from '${IMPORT_PATH}';

// Import ndvi, months, parameters and packed weights into graph first.
const grid = {width: 16, height: 16, affine: [10, 0, 0, 0, -10, 160] as const,
  pixelInterpretation: 'area' as const};
graph.add(new GPURasterGalileoEncoder({
  grid, model: 'nano', patchSize: 8, timeCount: 2,
  groups: {NDVI: [{id: 'NDVI', format: 'float32', storage: {kind: 'buffer', values: ndvi}}]},
  months, parameters, weights,
  output: {
    patches: {
      vectors: createTransientView(graph, 'vectors', 'float32', 4 * 128),
      validity: createTransientView(graph, 'validity', 'uint32', 4)
    },
    status: {complete: createTransientView(graph, 'complete', 'uint32', 1)}
  }
}));`,
    preview: {
      kind: 'raster',
      seed: 112,
      caption: 'Galileo Nano component 1 from a synthetic tile and illustrative weights.'
    },
    related: ['tessera-nano-encoder', 'image-dense-features', 'raster-embedding-similarity'],
    reference: EMBEDDINGS_REFERENCE,
    maturity: 'experimental'
  },
  {
    id: 'prithvi-encoder',
    symbol: 'GPURasterPrithviEncoder',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Prithvi-EO-2.0 Tiny-TL encoder',
    summary: 'Encodes co-registered HLS acquisitions as one embedding vector per spatial patch.',
    explanation:
      'Supply one to four co-registered HLS acquisitions and caller-packed Tiny-TL weights, with optional date and location conditioning. Any missing sample, invalid metadata or numerical failure invalidates the tile. The preview uses illustrative weights.',
    dataTypes: {input: ['raster', 'time-series'], output: ['raster', 'table']},
    useCases: ['transform'],
    domains: ['remote-sensing'],
    params: [
      makeParam(
        'grid',
        'GPURasterMetadata',
        'Shared affine grid with axes 16–224 in multiples of 16.',
        {
          required: true
        }
      ),
      makeParam(
        'frames',
        'readonly PrithviRasterFrame[]',
        'One to four ordered acquisitions with six HLS bands each.',
        {
          required: true
        }
      ),
      makeParam(
        'weights',
        'readonly GraphDataView<"float32">[]',
        'Caller-packed Tiny-TL encoder weight shards.',
        {
          required: true
        }
      ),
      makeParam(
        'standardize',
        'boolean',
        'Apply Tiny-TL training statistics to HLS digital numbers.',
        {
          default: 'true'
        }
      ),
      makeParam(
        'temporalCoordinates',
        FLOAT,
        'Packed Gregorian year and one-based day-of-year pairs.'
      ),
      makeParam(
        'locationCoordinates',
        FLOAT,
        'Tile-centre latitude and longitude in WGS84 degrees.'
      ),
      makeParam(
        'spatialContext',
        'GPUSpatialContext',
        'Required WGS84 longitude-latitude context for supplied location.'
      ),
      makeParam(
        'output',
        'GPURasterPrithviEncoderOutput',
        'Caller-owned vectors, validity and complete views.',
        {
          required: true
        }
      )
    ],
    outputs: [
      makeOutput('vectors', FLOAT, 'Patch-major vectors with 192 channels per acquisition.'),
      makeOutput('validity', UINT, 'One uint32 per patch, zero for NoData.'),
      makeOutput(
        'status',
        '{complete: GraphDataView<"uint32">}',
        'One uint32 certifying that every patch vector is usable.'
      )
    ],
    example: `import {createTransientView} from '@luma.gl/graph/gpu-core';
import {GPURasterPrithviEncoder} from '${IMPORT_PATH}';

// Supply the shared grid, packed HLS frames and uploaded encoder weights.
const patchCount = (grid.width / 16) * (grid.height / 16);
graph.add(new GPURasterPrithviEncoder({
  grid,
  frames,
  weights,
  output: {
    vectors: createTransientView(graph, 'vectors', 'float32', patchCount * 192 * frames.length),
    validity: createTransientView(graph, 'validity', 'uint32', patchCount),
    status: {complete: createTransientView(graph, 'complete', 'uint32', 1)}
  }
}));`,
    preview: {
      kind: 'raster',
      caption: 'Channel 116 of the second synthetic HLS acquisition, illustrative weights.'
    },
    related: ['tessera-nano-encoder', 'raster-embedding-similarity'],
    reference: EMBEDDINGS_REFERENCE,
    maturity: 'experimental'
  },
  {
    id: 'fourier-neural-operator',
    symbol: 'GPUFourierNeuralOperator',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Fourier neural operator',
    summary:
      'Evaluates a physics surrogate with supplied weights on a complete periodic raster grid.',
    explanation:
      'Combine a pointwise skip with truncated Fourier modes to infer fields on a power-of-two grid. The preview uses illustrative weights. A missing cell or nonfinite intermediate invalidates the entire grid.',
    dataTypes: {input: ['raster'], output: ['raster', 'table']},
    useCases: ['model'],
    domains: ['spatial-statistics'],
    params: [
      makeParam('grid', 'GPURasterMetadata', 'Periodic raster with power-of-two axes.', {
        required: true
      }),
      makeParam('inputChannelCount', 'number', 'Input channels per cell, from 1 to 64.', {
        required: true
      }),
      makeParam('hiddenChannelCount', 'number', 'Hidden channels per cell, from 1 to 64.', {
        required: true
      }),
      makeParam('outputChannelCount', 'number', 'Prediction channels per cell, from 1 to 64.', {
        required: true
      }),
      makeParam(
        'layers',
        'readonly FourierNeuralOperatorLayerShape[]',
        'One to eight layers with modeCountX, modeCountY and activation.',
        {required: true}
      ),
      makeParam(
        'input',
        '{values, validity?}',
        'Packed input channels and optional cell validity.',
        {
          required: true
        }
      ),
      makeParam(
        'weights',
        'FourierNeuralOperatorWeights<GraphDataView<"float32">>',
        'Caller-supplied affine weights and complex spectral coefficients.',
        {required: true}
      ),
      makeParam('output', 'GPUFourierNeuralOperatorOutput', 'Caller-owned prediction and status.', {
        required: true
      })
    ],
    outputs: [
      makeOutput('values', FLOAT, 'Packed predictions in the input affine and row order.'),
      makeOutput('validity', UINT, 'One per cell after a complete inference, zero on failure.'),
      makeOutput('status', '{complete, approximation}', 'One uint32 view for each status flag.')
    ],
    example: [
      "import type {GPUCommandGraph} from '@luma.gl/graph/gpu-core';",
      `import {GPUFourierNeuralOperator, type GPUFourierNeuralOperatorProps} from '${IMPORT_PATH}';`,
      '',
      'declare const graph: GPUCommandGraph;',
      '// These views match a 64 × 32 field and the layer shape below.',
      'declare const views: Pick<GPUFourierNeuralOperatorProps, "input" | "weights" | "output">;',
      '',
      'graph.add(new GPUFourierNeuralOperator({',
      '  ...views,',
      '  grid: {width: 64, height: 32, affine: [1, 0, 0, 0, -1, 32], pixelInterpretation: "area"},',
      '  inputChannelCount: 1,',
      '  hiddenChannelCount: 1,',
      '  outputChannelCount: 1,',
      '  layers: [{modeCountX: 4, modeCountY: 3, activation: "identity"}]',
      '}));',
      'const compiled = await graph.compileAsync();',
      'compiled.encode(graph.device.commandEncoder, {parameters: undefined});'
    ].join('\n'),
    preview: {
      kind: 'raster',
      caption: 'Synthetic periodic field and prediction with illustrative weights.'
    },
    related: ['raster-spectral-poisson', 'raster-neural-field', 'tessera-nano-encoder'],
    reference: EMBEDDINGS_REFERENCE,
    maturity: 'experimental'
  },
  {
    id: 'raster-embedding-dequantize',
    symbol: 'GPURasterEmbeddingDequantize',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Dequantize embedding raster',
    summary:
      'Decodes AlphaEarth int8 embedding rasters to float vectors, with NoData pixels marked invalid.',
    explanation:
      'AlphaEarth bytes decode as `sign(q) * (q / 127.5)^2` and `-128` in any band is NoData, so reading or averaging the bytes directly is wrong. Run this first; every other embedding operation takes its float vectors.',
    dataTypes: {input: ['raster'], output: ['raster']},
    useCases: ['transform'],
    domains: ['remote-sensing', 'data-engineering'],
    params: [
      makeParam('pixelCount', 'number', 'Pixels of the raster, row-major.', {required: true}),
      makeParam('dimensions', 'number', 'Bands per pixel, 1 to 128.', {required: true}),
      makeParam('quantized', UINT, 'Signed bytes packed four per word, pixel-major.', {
        required: true
      }),
      makeParam(
        'normalize',
        'boolean',
        'Divide each vector by its length so dot products are cosines.',
        {
          default: 'false'
        }
      ),
      makeParam('output', 'GPURasterEmbeddingDequantizeOutput', 'Decoded vectors and validity.', {
        required: true
      })
    ],
    outputs: [
      makeOutput('vectors', FLOAT, 'Decoded vectors; NaN in every band of an invalid pixel.'),
      makeOutput('validity', UINT, '0 where any band is NoData, else 1.')
    ],
    example: makeExample({
      symbols: ['GPURasterEmbeddingDequantize'],
      setup: [SHAPE_LINE],
      constructorSymbol: 'GPURasterEmbeddingDequantize',
      props: [
        'pixelCount, dimensions, normalize: true,',
        "quantized: view('bytes', 'uint32', (pixelCount * dimensions) / 4),",
        "output: {vectors: view('vectors', 'float32', pixelCount * dimensions), validity: view('valid', 'uint32', pixelCount)}"
      ]
    }),
    preview: {kind: 'raster', seed: 81, caption: 'Signed bytes in, unit vectors out.'},
    related: ['raster-embedding-pyramid-level', 'raster-embedding-similarity'],
    reference: EMBEDDINGS_REFERENCE,
    maturity: 'experimental'
  },
  {
    id: 'raster-embedding-similarity',
    symbol: 'GPURasterEmbeddingSimilarity',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Embedding similarity map',
    summary:
      'Cosine or dot similarity of every pixel to up to 64 query vectors, with a match mask.',
    explanation:
      'Click a pixel or average a polygon (`GPURasterEmbeddingZoneMean`) to get a query, then map how alike every other pixel is. `matchThreshold` is per-frame, so the mask follows a slider without recompiling.',
    dataTypes: {input: ['raster'], output: ['raster']},
    useCases: ['index', 'find-patterns'],
    domains: ['remote-sensing'],
    params: [
      ...PIXEL_PARAMS,
      makeParam('queryCount', 'number', 'Query vectors, 1 to 64.', {required: true}),
      makeParam('queries', FLOAT, 'Query vectors, `query * dimensions + band`.', {required: true}),
      makeParam('metric', "'cosine' | 'dot'", 'Cosine divides by both lengths.', {
        default: "'cosine'"
      }),
      makeParam('parameters', FLOAT, 'Packed `matchThreshold`; needed with `matches`.')
    ],
    outputs: [
      makeOutput('similarity', FLOAT, 'Similarity to each query, `pixel * queryCount + query`.'),
      makeOutput('maximum', FLOAT, 'Best similarity over the queries; NaN for invalid pixels.'),
      makeOutput('bestQuery', UINT, 'Index of the most similar query.'),
      makeOutput('matches', UINT, '1 where `maximum >= matchThreshold`.')
    ],
    example: makeExample({
      symbols: ['getGPURasterEmbeddingSimilarityParameterValues', 'GPURasterEmbeddingSimilarity'],
      setup: [SHAPE_LINE],
      parameters: 'getGPURasterEmbeddingSimilarityParameterValues({matchThreshold: 0.9})',
      constructorSymbol: 'GPURasterEmbeddingSimilarity',
      props: [
        'pixelCount, dimensions, queryCount: 1,',
        VECTORS_PROP,
        "queries: view('query', 'float32', dimensions),",
        "output: {maximum: view('maximum', 'float32', pixelCount), matches: view('matches', 'uint32', pixelCount)}"
      ]
    }),
    preview: {kind: 'raster', seed: 82, caption: 'Places like the clicked pixel light up.'},
    related: [
      'raster-embedding-nearest-pixels',
      'raster-embedding-zone-mean',
      'raster-embedding-change'
    ],
    reference: EMBEDDINGS_REFERENCE,
    maturity: 'experimental'
  },
  {
    id: 'raster-embedding-nearest-pixels',
    symbol: 'GPURasterEmbeddingNearestPixels',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Nearest embedding pixels',
    summary:
      'The `resultCount` pixels most similar to each query vector, ranked by cosine similarity.',
    explanation:
      'Find places like this one as a ranked list instead of a heat map. It runs the exact `GPUSimilaritySearch` of luma.gl over the raster, so equal scores order by pixel index.',
    dataTypes: {input: ['raster'], output: ['table']},
    useCases: ['index', 'find-patterns'],
    domains: ['remote-sensing'],
    params: [
      ...PIXEL_PARAMS,
      makeParam('queryCount', 'number', 'Query vectors, 1 to 64.', {required: true}),
      makeParam('queries', FLOAT, 'Query vectors, `query * dimensions + band`.', {required: true}),
      makeParam('resultCount', 'number', 'Matches kept per query.', {required: true})
    ],
    outputs: [
      makeOutput(
        'pixelRows',
        UINT,
        'Source pixel row of each match, `query * resultCount + rank`.'
      ),
      makeOutput('scores', FLOAT, 'Cosine similarity of each match, best first.'),
      makeOutput('resultCounts', UINT, 'Matches found per query.')
    ],
    example: makeExample({
      symbols: ['GPURasterEmbeddingNearestPixels'],
      setup: [SHAPE_LINE, 'const resultCount = 100;'],
      constructorSymbol: 'GPURasterEmbeddingNearestPixels',
      props: [
        'pixelCount, dimensions, queryCount: 1, resultCount,',
        VECTORS_PROP,
        "queries: view('query', 'float32', dimensions),",
        'output: {',
        "  pixelRows: view('rows', 'uint32', resultCount),",
        "  scores: view('scores', 'float32', resultCount),",
        "  resultCounts: view('found', 'uint32', 1)",
        '}'
      ]
    }),
    preview: {kind: 'points', seed: 83, caption: 'The best matches for one pixel, anywhere.'},
    related: ['raster-embedding-similarity', 'raster-embedding-zone-mean'],
    reference: EMBEDDINGS_REFERENCE,
    maturity: 'experimental'
  },
  {
    id: 'raster-embedding-change',
    symbol: 'GPURasterEmbeddingChange',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Embedding change',
    summary:
      'Year-to-year change of an embedding raster: cosine similarity, angle, change length and a mask.',
    explanation:
      'Compare two years of embeddings pixel by pixel; a low similarity means the place changed. `similarityThreshold` is per-frame; pair the similarity with a false discovery rate mask for significant change only.',
    dataTypes: {input: ['raster'], output: ['raster']},
    useCases: ['detect-change'],
    domains: ['remote-sensing', 'ecology'],
    params: [
      makeParam('pixelCount', 'number', 'Pixels of each year, row-major.', {required: true}),
      makeParam('dimensions', 'number', 'Vector length, 1 to 128.', {required: true}),
      makeParam('before', FLOAT, 'Decoded vectors of the earlier year.', {required: true}),
      makeParam('after', FLOAT, 'Decoded vectors of the later year.', {required: true}),
      makeParam('beforeMask', UINT, 'QA of the earlier year; zero makes the pixel invalid.'),
      makeParam('afterMask', UINT, 'QA of the later year.'),
      makeParam('parameters', FLOAT, 'Packed `similarityThreshold`; needed with `changed`.')
    ],
    outputs: [
      makeOutput('similarity', FLOAT, 'Cosine similarity of the two years, -1 to 1.'),
      makeOutput('angle', FLOAT, 'Angle between the vectors in radians.'),
      makeOutput('magnitude', FLOAT, 'Length of the change vector `|after - before|`.'),
      makeOutput('changed', UINT, '1 where `similarity < similarityThreshold`.')
    ],
    example: makeExample({
      symbols: ['getGPURasterEmbeddingChangeParameterValues', 'GPURasterEmbeddingChange'],
      setup: [SHAPE_LINE],
      parameters: 'getGPURasterEmbeddingChangeParameterValues({similarityThreshold: 0.7})',
      constructorSymbol: 'GPURasterEmbeddingChange',
      props: [
        'pixelCount, dimensions,',
        "before: view('2023', 'float32', pixelCount * dimensions),",
        "after: view('2024', 'float32', pixelCount * dimensions),",
        "output: {similarity: view('similarity', 'float32', pixelCount), changed: view('changed', 'uint32', pixelCount)}"
      ]
    }),
    preview: {kind: 'raster', seed: 84, caption: 'Low similarity between years marks change.'},
    related: ['change-detection', 'raster-embedding-similarity'],
    reference: EMBEDDINGS_REFERENCE,
    maturity: 'experimental'
  },
  {
    id: 'raster-embedding-change-classifier',
    symbol: 'GPURasterEmbeddingChangeClassifier',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Embedding change classifier',
    summary: 'Maps changes between two embedding rasters as per-pixel scores and classes.',
    explanation:
      'Compare co-registered dates with supplied weights, a bounded nearest-centroid fit or a cosine-Otsu baseline. Supply zone IDs to summarize valid pixels by object.',
    dataTypes: {input: ['raster', 'table'], output: ['raster', 'table']},
    useCases: ['detect-change', 'classify'],
    domains: ['remote-sensing', 'ecology'],
    params: [
      makeParam('pixelCount', 'number', 'Pixels per date.', {required: true}),
      makeParam('dimensions', 'number', 'Vector length. Up to 256 learned or 1,024 cosine.', {
        required: true
      }),
      makeParam('before', FLOAT, 'Decoded pixel-major vectors of the earlier date.', {
        required: true
      }),
      makeParam('after', FLOAT, 'Decoded vectors on the same grid at the later date.', {
        required: true
      }),
      makeParam('beforeMask', UINT, 'Earlier date QA. Zero excludes the pixel.'),
      makeParam('afterMask', UINT, 'Later date QA. Zero excludes the pixel.'),
      makeParam(
        'model',
        'GPURasterEmbeddingChangeClassifierModel',
        'Weights, fit or cosine-Otsu.',
        {
          required: true
        }
      ),
      makeParam(
        'zones',
        '{zoneRaster: GraphDataView<"uint32">; zoneCount: number}',
        'Object IDs and count.'
      )
    ],
    outputs: [
      makeOutput('changeProbability', FLOAT, 'Softmax change probability or cosine dissimilarity.'),
      makeOutput('labels', UINT, 'Per-pixel class index. Invalid pixels receive 0xffffffff.'),
      makeOutput('validity', UINT, 'One for each valid classification.'),
      makeOutput('threshold', FLOAT, 'Optional one-word cosine-Otsu threshold.'),
      makeOutput('fittedParameters', FLOAT, 'Optional packed fitted linear head.'),
      makeOutput(
        'zones',
        '{mean: GraphDataView<"float32">; validCount: GraphDataView<"uint32">}',
        'Optional zone mean and valid-pixel count.'
      ),
      makeOutput(
        'status',
        '{complete: GraphDataView<"uint32">; approximation: GraphDataView<"uint32">}',
        'One-word completion and approximation flags.'
      )
    ],
    example: makeExample({
      symbols: ['GPURasterEmbeddingChangeClassifier'],
      setup: [
        'const pixelCount = 128 * 128;',
        'const dimensions = 64;',
        "const before = view('before', 'float32', pixelCount * dimensions);",
        "const after = view('after', 'float32', pixelCount * dimensions);"
      ],
      constructorSymbol: 'GPURasterEmbeddingChangeClassifier',
      props: [
        'pixelCount, dimensions, before, after,',
        "model: {kind: 'cosine-otsu'},",
        'output: {',
        "  changeProbability: view('score', 'float32', pixelCount),",
        "  labels: view('labels', 'uint32', pixelCount),",
        "  validity: view('validity', 'uint32', pixelCount),",
        "  threshold: view('threshold', 'float32', 1),",
        "  status: {complete: view('complete', 'uint32', 1), approximation: view('approximation', 'uint32', 1)}",
        '}'
      ]
    }),
    preview: {
      kind: 'raster',
      seed: 222,
      caption: 'Synthetic date pair with a deterministic illustrative linear head.'
    },
    related: [
      'raster-embedding-change',
      'raster-embedding-linear-probe',
      'raster-embedding-zone-mean'
    ],
    reference: EMBEDDINGS_REFERENCE,
    maturity: 'experimental'
  },
  {
    id: 'raster-embedding-trajectory',
    symbol: 'GPURasterEmbeddingTrajectory',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Raster embedding trajectory',
    summary: 'Measures cosine to a base year and the angular path of each pixel across years.',
    explanation:
      'Find pixels that turned abruptly or changed and returned to their starting direction. Use co-registered years and an embedding with finite components and nonzero norm for each usable pixel-year. A missing year invalidates the full path, while net angle uses only the base and last years.',
    dataTypes: {input: ['raster'], output: ['raster']},
    useCases: ['detect-change'],
    domains: ['remote-sensing', 'ecology'],
    params: [
      makeParam('pixelCount', 'number', 'Pixels per year in the shared raster order.', {
        required: true
      }),
      makeParam('yearCount', 'number', 'Chronological years, 1 to 64.', {required: true}),
      makeParam('dimensions', 'number', 'Components per pixel-year, 1 to 1,024.', {required: true}),
      makeParam('vectors', 'RasterEmbeddingView<"float32">', 'Packed pixel, year, then band.'),
      makeParam(
        'mask',
        'RasterEmbeddingView<"uint32">',
        'One flag per pixel-year. Zero excludes it.'
      ),
      makeParam(
        'annual',
        'GPURasterEmbeddingTrajectoryProps["annual"]',
        'Separate annual views with optional masks.'
      ),
      makeParam('parameters', UINT, 'One packed word for the zero-based `baseYearIndex`.', {
        required: true
      }),
      makeParam(
        'output',
        'GPURasterEmbeddingTrajectoryOutput',
        'Seven caller-owned output views.',
        {
          required: true
        }
      )
    ],
    outputs: [
      makeOutput(
        'similarity',
        'RasterEmbeddingView<"float32">',
        'Cosine to the base year per pixel-year.'
      ),
      makeOutput(
        'similarityValidity',
        'RasterEmbeddingView<"uint32">',
        'One for each usable base-year comparison.'
      ),
      makeOutput(
        'netAngle',
        'RasterEmbeddingView<"float32">',
        'Angle from base to last year in radians.'
      ),
      makeOutput(
        'largestStepYearIndex',
        'RasterEmbeddingView<"uint32">',
        'Earliest end-year index of the largest step. Missing is `0xffffffff`.'
      ),
      makeOutput(
        'largestStepAngle',
        'RasterEmbeddingView<"float32">',
        'Largest consecutive angle in radians.'
      ),
      makeOutput(
        'cumulativeAngle',
        'RasterEmbeddingView<"float32">',
        'Sum of consecutive angles in radians.'
      ),
      makeOutput(
        'validity',
        'RasterEmbeddingView<"uint32">',
        'One per pixel when all years are usable.'
      )
    ],
    example: [
      "import type {GPUCommandGraph, GraphDataView} from '@luma.gl/graph/gpu-core';",
      "import type {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';",
      `import {getGPURasterEmbeddingTrajectoryParameterValues, GPURasterEmbeddingTrajectory, type GPURasterEmbeddingTrajectoryOutput} from '${IMPORT_PATH}';`,
      '',
      'export function addTrajectory(',
      '  graph: GPUCommandGraph,',
      '  vectors: GraphDataView<"float32">,',
      '  parameters: GPUParameterBuffer<"uint32">,',
      '  output: GPURasterEmbeddingTrajectoryOutput',
      '): void {',
      '  // Stack for an aligned 32 × 32 raster, with 6 years and 64 bands.',
      '  const pixelCount = 32 * 32, yearCount = 6, dimensions = 64;',
      '  graph.add(new GPURasterEmbeddingTrajectory({',
      '    pixelCount, yearCount, dimensions, vectors, output,',
      '    parameters: parameters.importToGraph(graph)',
      '  }));',
      '  parameters.write(getGPURasterEmbeddingTrajectoryParameterValues(0, yearCount));',
      '}'
    ].join('\n'),
    preview: {kind: 'raster', caption: 'Net angle from the base to the last year.'},
    related: ['raster-embedding-change', 'raster-embedding-similarity', 'change-detection'],
    reference: EMBEDDINGS_REFERENCE,
    maturity: 'experimental'
  },
  {
    id: 'raster-embedding-kmeans',
    symbol: 'GPURasterEmbeddingKMeans',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Embedding k-means',
    summary:
      'Unsupervised k-means (Lloyd) clustering of the per-pixel vectors of an embedding raster.',
    explanation:
      'A quick land-cover map with no labels: pixels with similar vectors share a cluster. Seeding is deterministic (evenly spaced valid rows); normalize the vectors first to cluster by direction.',
    dataTypes: {input: ['raster'], output: ['raster']},
    useCases: ['classify', 'find-patterns'],
    domains: ['remote-sensing', 'ecology'],
    params: [
      ...PIXEL_PARAMS,
      makeParam('clusterCount', 'number', 'Number of clusters.', {required: true}),
      makeParam('maximumIterations', 'number', 'Lloyd iterations encoded in the graph, 1 to 64.', {
        default: '10'
      })
    ],
    outputs: [
      makeOutput('labels', UINT, 'Cluster of each pixel; `0xffffffff` for invalid pixels.'),
      makeOutput('centroids', FLOAT, 'Cluster centres, `cluster * dimensions + band`.'),
      makeOutput('counts', UINT, 'Pixels in each cluster.'),
      makeOutput('status', UINT, '`[iterationCount, changedLabels, converged]`.')
    ],
    example: makeExample({
      symbols: ['GPURasterEmbeddingKMeans'],
      setup: [SHAPE_LINE, 'const clusterCount = 8;'],
      constructorSymbol: 'GPURasterEmbeddingKMeans',
      props: [
        'pixelCount, dimensions, clusterCount, maximumIterations: 20,',
        VECTORS_PROP,
        'output: {',
        "  labels: view('labels', 'uint32', pixelCount),",
        "  centroids: view('centroids', 'float32', clusterCount * dimensions),",
        "  counts: view('counts', 'uint32', clusterCount)",
        '}'
      ]
    }),
    preview: {kind: 'classification', seed: 85, caption: 'Clusters found from the vectors alone.'},
    related: [
      'raster-embedding-knn-classifier',
      'raster-embedding-linear-probe',
      'k-means-clustering'
    ],
    reference: EMBEDDINGS_REFERENCE,
    maturity: 'experimental'
  },
  {
    id: 'raster-embedding-knn-classifier',
    symbol: 'GPURasterEmbeddingKNearestClassifier',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Embedding k-nearest classifier',
    summary:
      'Classifies every pixel by a vote of its nearest labelled vectors, like scikit-learn kNN.',
    explanation:
      'Label a few pixels per class and map the whole raster: each pixel takes the majority class of its `neighborCount` nearest labelled vectors. Cost grows with the labelled set times the pixels.',
    dataTypes: {input: ['raster', 'points'], output: ['raster']},
    useCases: ['classify'],
    domains: ['remote-sensing', 'ecology'],
    params: [
      makeParam('pixelCount', 'number', 'Pixels of the raster, row-major.', {required: true}),
      makeParam('vectors', FLOAT, 'Decoded vectors, `pixel * dimensions + band`.', {
        required: true
      }),
      makeParam('trainingVectors', FLOAT, 'Labelled vectors, `sample * dimensions + band`.', {
        required: true
      }),
      makeParam('trainingLabels', UINT, 'Class of each labelled vector.', {required: true}),
      makeParam('trainingCount', 'number', 'Labelled vectors, 1 to 4096.', {required: true}),
      makeParam('classCount', 'number', 'Classes, 1 to 32.', {required: true}),
      makeParam('neighborCount', 'number', 'Neighbours that vote, 1 to 16.', {required: true}),
      makeParam('metric', "'euclidean' | 'cosine'", 'Distance between vectors.', {
        default: "'euclidean'"
      })
    ],
    moreRequired: ['dimensions'],
    outputs: [
      makeOutput('labels', UINT, 'Predicted class per pixel; `0xffffffff` for invalid pixels.'),
      makeOutput('confidence', FLOAT, 'Vote share of the predicted class.'),
      makeOutput('probabilities', FLOAT, 'Vote share of every class, `pixel * classCount + class`.')
    ],
    example: makeExample({
      symbols: ['GPURasterEmbeddingKNearestClassifier'],
      setup: [SHAPE_LINE, 'const trainingCount = 300;'],
      constructorSymbol: 'GPURasterEmbeddingKNearestClassifier',
      props: [
        'pixelCount, dimensions, trainingCount, classCount: 5, neighborCount: 7,',
        VECTORS_PROP,
        "trainingVectors: view('samples', 'float32', trainingCount * dimensions),",
        "trainingLabels: view('sample-labels', 'uint32', trainingCount),",
        "output: {labels: view('labels', 'uint32', pixelCount), confidence: view('confidence', 'float32', pixelCount)}"
      ]
    }),
    preview: {
      kind: 'classification',
      seed: 86,
      caption: 'Each pixel votes among labelled neighbours.'
    },
    related: ['raster-embedding-linear-probe', 'raster-embedding-kmeans'],
    reference: EMBEDDINGS_REFERENCE,
    maturity: 'experimental'
  },
  {
    id: 'raster-embedding-few-shot-classifier',
    symbol: 'GPUEmbeddingFewShotClassifier',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Few-shot embedding classifier',
    summary:
      'Classifies an embedding raster from a few editable labels and suggests pixels to label next.',
    explanation:
      'Move a label to update class prototypes or a nearest-neighbour memory, then classify the raster again. Pixels with the smallest probability margins are suggested for review. Search is exhaustive and portable cosine ranking can flush subnormal components to zero.',
    interpretation: {
      summary:
        'The map correction lens shows class probabilities, confidence margins and ranked suggestions. Add, relabel or erase a label slot to update the classifier using the same resident embeddings.',
      cautions: [
        {
          text: 'The classifier supports up to 1,048,576 pixels, 1,024 embedding components, 32 classes, 1,024 label slots and 32 edits per batch, with a separate limit of 268,435,456 search component comparisons.'
        },
        {
          text: 'The editor reads the inspected raster columns back to the CPU, limits the preview to 384 pixels on its longest side and shows up to 12 suggestions.'
        },
        {
          text: 'Map edits require a cell centre that can be addressed reliably at float32 precision. Portable cosine ranking can flush subnormal components to zero.'
        }
      ]
    },
    dataTypes: {
      input: ['raster', 'terrain', 'points', 'table'],
      output: ['raster', 'terrain', 'table']
    },
    useCases: ['classify'],
    domains: ['remote-sensing', 'ecology'],
    params: [
      makeParam('grid', 'GPURasterMetadata', 'Dimensions and affine for world-coordinate labels.', {
        required: true
      }),
      makeParam('vectors', FLOAT, 'Packed decoded embeddings, with components varying fastest.', {
        required: true
      }),
      makeParam('positions', FLOAT, 'One world-coordinate pair per edit.', {required: true}),
      makeParam('edits', UINT, 'Slot and class pairs. Class `0xffffffff` removes a label.', {
        required: true
      }),
      makeParam(
        'parameters',
        UINT,
        'Packed temperature, edit count and reset for this submission.',
        {
          required: true
        }
      ),
      makeParam('state', 'GPUEmbeddingFewShotClassifierState', 'Imported label memory and sums.', {
        required: true
      }),
      makeParam(
        'method',
        "'prototype' | 'knn'",
        'Compare class means or individual label vectors.',
        {
          default: "'prototype'"
        }
      ),
      makeParam(
        'neighborCount',
        'number',
        'Required for kNN. At most 16 and at most label capacity.'
      )
    ],
    moreRequired: ['dimensions', 'classCount', 'labelCapacity', 'editCapacity'],
    outputs: [
      makeOutput('labels', UINT, 'Winning class per pixel, or `0xffffffff` when unavailable.'),
      makeOutput('probabilities', FLOAT, 'Normalized mass per pixel and class.'),
      makeOutput('margin', FLOAT, 'Gap between the two highest class probabilities.'),
      makeOutput('validity', UINT, 'One for usable classifications.'),
      makeOutput('prototypes', FLOAT, 'Raw class means, with NaN components for empty classes.'),
      makeOutput('classCounts', UINT, 'Number of occupied label slots per class.'),
      makeOutput(
        'suggestions',
        "GPUEmbeddingFewShotClassifierOutput['suggestions']",
        'Low-margin pixel indices and capacity status.'
      ),
      makeOutput(
        'status',
        'GPUEmbeddingFewShotClassifierStatus',
        'Rejected edits, edit overflow and completeness.'
      )
    ],
    example: [
      "import {Buffer} from '@luma.gl/core';",
      "import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';",
      "import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';",
      `import {GPUEmbeddingFewShotClassifier, getGPUEmbeddingFewShotClassifierParameterValues, getGPUEmbeddingFewShotClassifierStateWordCount} from '${IMPORT_PATH}';`,
      'const graph = new GPUCommandGraph(device);',
      "const view = <Format extends 'float32' | 'uint32'>(id: string, format: Format, data: Float32Array | Uint32Array) => {",
      '  const usage = Buffer.STORAGE | Buffer.COPY_DST | Buffer.COPY_SRC;',
      '  const buffer = device.createBuffer({data, usage});',
      '  return graph.createDataView(graph.importBuffer({id, byteLength: buffer.byteLength, usage}, buffer), {format, length: data.length});',
      '};',
      "const floats = (id: string, length: number) => view(id, 'float32', new Float32Array(length));",
      "const words = (id: string, length = 1) => view(id, 'uint32', new Uint32Array(length));",
      "const grid = {width: 3, height: 1, affine: [1, 0, 0, 0, -1, 1], pixelInterpretation: 'area'} as const;",
      'const values = getGPUEmbeddingFewShotClassifierParameterValues({editCount: 2, reset: true});',
      "const controls = new GPUParameterBuffer(device, {id: 'controls', format: 'uint32', length: values.length});",
      'graph.add(new GPUEmbeddingFewShotClassifier({grid, dimensions: 2, classCount: 2, labelCapacity: 2, editCapacity: 2,',
      "  vectors: view('vectors', 'float32', Float32Array.of(1, 0, 1, 1, 0, 1)),",
      "  positions: view('positions', 'float32', Float32Array.of(0.5, 0.5, 2.5, 0.5)), edits: view('edits', 'uint32', Uint32Array.of(0, 0, 1, 1)),",
      "  parameters: controls.importToGraph(graph), state: {words: words('state', getGPUEmbeddingFewShotClassifierStateWordCount(3, 2, 2, 2)), memoryVectors: floats('memory-vectors', 4), memoryClasses: words('memory-classes', 2)},",
      "  output: {labels: words('labels', 3), probabilities: floats('mass', 6), margin: floats('margin', 3), validity: words('validity', 3), prototypes: floats('means', 4), classCounts: words('class-counts', 2),",
      "    suggestions: {ids: words('suggestions', 1), status: {count: words('count'), requiredCount: words('required'), overflow: words('overflow')}},",
      "    status: {invalidCount: words('invalid'), candidateOverflow: words('edit-overflow'), complete: words('complete')}}}));",
      'const compiled = await graph.compileAsync();',
      'controls.write(values);',
      'compiled.encode(device.commandEncoder, {parameters: undefined}); device.submit();'
    ].join('\n'),
    preview: {
      kind: 'classification',
      seed: 86,
      caption: 'Move a label to classify synthetic embeddings and see suggested pixels.'
    },
    related: ['raster-embedding-knn-classifier', 'raster-embedding-linear-probe'],
    reference: EMBEDDINGS_REFERENCE,
    maturity: 'experimental'
  },
  {
    id: 'raster-embedding-linear-probe',
    symbol: 'GPURasterEmbeddingLinearProbe',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Embedding linear probe',
    summary:
      'Applies a host-trained logistic regression, `softmax(W x + b)`, to every pixel vector.',
    explanation:
      'Train a multinomial logistic regression off the GPU (scikit-learn `coef_` and `intercept_`) and map class probabilities over the whole raster. Weights are view contents, so a retrained model never recompiles.',
    dataTypes: {input: ['raster'], output: ['raster']},
    useCases: ['classify', 'model'],
    domains: ['remote-sensing', 'ecology'],
    params: [
      ...PIXEL_PARAMS,
      makeParam('classCount', 'number', 'Classes, 1 to 64.', {required: true}),
      makeParam('weights', FLOAT, 'Weights, `class * dimensions + band` (`coef_`).', {
        required: true
      }),
      makeParam('bias', FLOAT, 'One intercept per class (`intercept_`).', {required: true})
    ],
    outputs: [
      makeOutput('labels', UINT, 'Argmax class per pixel; `0xffffffff` for invalid pixels.'),
      makeOutput('confidence', FLOAT, 'Probability of the predicted class.'),
      makeOutput(
        'probabilities',
        FLOAT,
        'Probability of every class, `pixel * classCount + class`.'
      )
    ],
    example: makeExample({
      symbols: ['GPURasterEmbeddingLinearProbe'],
      setup: [SHAPE_LINE, 'const classCount = 4;'],
      constructorSymbol: 'GPURasterEmbeddingLinearProbe',
      props: [
        'pixelCount, dimensions, classCount,',
        VECTORS_PROP,
        "weights: view('coef', 'float32', classCount * dimensions),",
        "bias: view('intercept', 'float32', classCount),",
        "output: {labels: view('labels', 'uint32', pixelCount), confidence: view('confidence', 'float32', pixelCount)}"
      ]
    }),
    preview: {
      kind: 'classification',
      seed: 87,
      caption: 'Class probabilities from a trained probe.'
    },
    related: ['raster-embedding-knn-classifier', 'raster-embedding-kmeans'],
    reference: EMBEDDINGS_REFERENCE,
    maturity: 'experimental'
  },
  {
    id: 'raster-embedding-head',
    symbol: 'GPURasterEmbeddingHead',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Raster embedding head',
    summary:
      'Maps per-pixel embeddings to class probabilities, class labels or continuous raster bands.',
    explanation:
      'Apply a linear or ReLU head to aligned pixel vectors, or fit it on labelled cells with bounded GPU Adam. Linear classifiers require feature and coefficient magnitudes at most 2^56. The live run uses deterministic illustrative weights, while real predictions require trained weights.',
    dataTypes: {input: ['raster', 'table'], output: ['raster', 'table']},
    useCases: ['classify', 'model'],
    domains: ['remote-sensing', 'ecology'],
    params: [
      makeParam('mode', '"inference" | "fit"', 'Apply weights or fit them on labelled cells.', {
        required: true
      }),
      makeParam('grid', 'GPURasterMetadata', 'Grid dimensions, affine and optional CRS metadata.', {
        required: true
      }),
      makeParam('vectors', FLOAT, 'Packed float32 features in raster order.', {required: true}),
      makeParam('validity', UINT, 'One uint32 per cell; zero masks the vector.'),
      makeParam(
        'model',
        'GPURasterEmbeddingHeadModel',
        'Task, input width and optional ReLU widths.',
        {required: true}
      ),
      makeParam('weights', FLOAT, 'Inference only. Packed weights and biases.'),
      makeParam('pixelRows', UINT, 'Fit only. Raster index per labelled observation.'),
      makeParam('maximumIterations', 'number', 'Fit only. Maximum Adam updates, 0 to 64.')
    ],
    outputs: [
      makeOutput(
        'probabilities',
        `readonly ${FLOAT}[]`,
        'Inference: one probability band per class.'
      ),
      makeOutput('labels', UINT, 'Classification: argmax class, or `0xffffffff` for no data.'),
      makeOutput('values', `readonly ${FLOAT}[]`, 'Regression: one continuous band per channel.'),
      makeOutput('validity', UINT, 'Inference: shared validity across all prediction bands.'),
      makeOutput('weights', FLOAT, 'Fit: packed weights and biases.'),
      makeOutput('lossHistory', FLOAT, 'Fit: objective at index zero and after each update.'),
      makeOutput(
        'status',
        'GPURasterEmbeddingHeadOutput["status"]',
        'Complete flag and fit diagnostics.'
      )
    ],
    example: [
      "import type {GPUCommandGraph, GraphDataView} from '@luma.gl/graph/gpu-core';",
      "import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';",
      `import {GPURasterEmbeddingHead, type GPURasterEmbeddingHeadClassificationOutput} from '${IMPORT_PATH}';`,
      '',
      'declare const graph: GPUCommandGraph;',
      'declare const grid: GPURasterMetadata;',
      'declare const vectors: GraphDataView<"float32">; // two features per cell',
      'declare const weights: GraphDataView<"float32">; // four weights and two biases',
      'declare const output: GPURasterEmbeddingHeadClassificationOutput;',
      '',
      'graph.add(new GPURasterEmbeddingHead({',
      "  mode: 'inference', grid, vectors, weights, output,",
      "  model: {kind: 'classification', dimensions: 2, classCount: 2}",
      '}));'
    ].join('\n'),
    preview: {
      kind: 'classification',
      seed: 87,
      caption: 'Class labels from deterministic illustrative weights.'
    },
    related: [
      'raster-embedding-linear-probe',
      'raster-embedding-knn-classifier',
      'tessera-nano-encoder'
    ],
    reference: EMBEDDINGS_REFERENCE,
    maturity: 'experimental'
  },
  {
    id: 'raster-training-samples',
    symbol: 'GPURasterTrainingSamples',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Spatially blocked training samples',
    summary:
      'Samples labelled raster cells or block-contained patches with per-fold and per-class quotas.',
    explanation:
      'Supply aligned packed labels and features plus a dense block-to-fold lookup. Each patch stays within one block, and scarce groups may fall below quota. Limits are 1,048,576 cells, radius 7, 32 bands, 256 classes, 64 folds, 65,536 blocks and 16,777,216 output feature words, with seven storage bindings and a 256-thread workgroup of X size 256 required.',
    dataTypes: {input: ['raster', 'table'], output: ['table']},
    useCases: ['classify', 'model'],
    domains: ['remote-sensing', 'ecology'],
    params: [
      makeParam(
        'grid',
        'GPURasterMetadata',
        'Shared grid for labels, block IDs and every feature band.',
        {required: true}
      ),
      makeParam(
        'labelBand',
        'GPURasterBufferBand<"uint32">',
        'Dense center class IDs with optional validity.',
        {required: true}
      ),
      makeParam(
        'featureBands',
        'readonly GPURasterBufferBand<"float32">[]',
        'One to 32 packed feature bands with optional validity.',
        {required: true}
      ),
      makeParam('blockIds', UINT, 'Dense block lookup index per raster cell.', {required: true}),
      makeParam('blockFolds', UINT, 'One test fold per block, in block lookup order.', {
        required: true
      }),
      makeParam('patchRadius', 'number', 'Square radius in cells, from 0 to 7.', {default: '0'}),
      makeParam('parameters', UINT, 'Packed seed, scenario and samplesPerClass.', {required: true}),
      makeParam(
        'output',
        'GPURasterTrainingSamplesOutput',
        'Caller-owned table, eligibility counts and capacity status.',
        {required: true}
      )
    ],
    moreRequired: ['classCount', 'foldCount'],
    outputs: [
      makeOutput('ids', UINT, 'Original row-major raster cell IDs.'),
      makeOutput('labels', UINT, 'Zero-based class of the center cell.'),
      makeOutput('blockIds', UINT, 'Block lookup index per selected row.'),
      makeOutput('foldIds', UINT, 'Test fold per selected row.'),
      makeOutput('validity', UINT, 'One for selected rows and zero for padding.'),
      makeOutput('features', FLOAT, 'Packed sample rows with patch bands fastest.'),
      makeOutput(
        'classCounts',
        UINT,
        'Eligible centers per fold and class before quota and capacity.'
      ),
      makeOutput(
        'status',
        'GPURasterTrainingSamplesOutput["status"]',
        'Selected count, required count, overflow and completeness.'
      )
    ],
    example: [
      "import type {GPUCommandGraph, GraphDataView} from '@luma.gl/graph/gpu-core';",
      "import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';",
      `import {GPURasterTrainingSamples, getGPURasterTrainingSamplesParameterValues, type GPURasterTrainingSamplesProps} from '${IMPORT_PATH}';`,
      '',
      'declare const graph: GPUCommandGraph;',
      'declare const inputs: Omit<GPURasterTrainingSamplesProps, "blockFolds" | "parameters">;',
      'declare const blockFolds: GraphDataView<"uint32">; // one test fold per block',
      'const words = getGPURasterTrainingSamplesParameterValues({seed: 17, scenario: 0, samplesPerClass: 5});',
      "const settings = new GPUParameterBuffer(graph.device, {id: 'sampling', format: 'uint32', length: words.length});",
      'graph.add(new GPURasterTrainingSamples({...inputs, blockFolds, parameters: settings.importToGraph(graph)}));',
      'settings.write(words);'
    ].join('\n'),
    preview: {
      kind: 'classification',
      seed: 17,
      caption: 'GPU-selected centers on a synthetic three-block label raster.'
    },
    related: ['raster-training-fold', 'spatial-cross-validation', 'raster-embedding-head'],
    reference: 'api/gpu-raster/training-samples',
    maturity: 'experimental'
  },
  {
    id: 'raster-training-fold',
    symbol: 'GPURasterTrainingFold',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Raster training-fold preparation',
    summary:
      'Applies a block training mask to sampled rows and optionally writes feature-major forest bins.',
    explanation:
      'Supply the cross-validation training mask to preserve buffer exclusions. The adapter accepts up to 1,048,576 rows, 64 folds and 65,536 blocks, subject to device limits. Optional binning uses caller-fitted boundaries and supports 32 features, 2–32 numeric bins, 16,777,216 feature words and 67,108,864 boundary comparisons.',
    dataTypes: {input: ['table'], output: ['table']},
    useCases: ['classify', 'model'],
    domains: ['remote-sensing', 'ecology'],
    params: [
      makeParam(
        'samples',
        'GPURasterTrainingFoldProps["samples"]',
        'Row-aligned sample validity, block IDs and classes.',
        {required: true}
      ),
      makeParam('blockTraining', UINT, 'Training mask in holdout-fold and block lookup order.', {
        required: true
      }),
      makeParam('foldCount', 'number', 'Number of mask rows, from 2 to 64.', {required: true}),
      makeParam(
        'heldOutFold',
        UINT,
        'One replayable holdout index. Out of range excludes all rows.',
        {required: true}
      ),
      makeParam(
        'binning',
        'GPURasterTrainingFoldProps["binning"]',
        'Optional sample features, fold-fitted boundaries and bin count.'
      ),
      makeParam(
        'output',
        'GPURasterTrainingFoldOutput',
        'Row-aligned labels and validity, plus bins when requested.',
        {required: true}
      )
    ],
    outputs: [
      makeOutput('validity', UINT, 'One for an admitted row and zero otherwise.'),
      makeOutput('labels', UINT, 'Admitted class ID, or `0xffffffff` for an excluded row.'),
      makeOutput(
        'featureBins',
        UINT,
        'Optional feature-major numeric bin codes with a missing code.'
      )
    ],
    example: [
      "import type {GPUCommandGraph, GraphDataView} from '@luma.gl/graph/gpu-core';",
      `import {GPURasterTrainingFold, type GPURasterTrainingSamplesOutput, type GPURasterTrainingFoldOutput} from '${IMPORT_PATH}';`,
      '',
      'declare const graph: GPUCommandGraph;',
      'declare const samples: GPURasterTrainingSamplesOutput;',
      'declare const blockTraining: GraphDataView<"uint32">; // design.output.training',
      'declare const heldOutFold: GraphDataView<"uint32">;',
      'declare const output: GPURasterTrainingFoldOutput;',
      'graph.add(new GPURasterTrainingFold({samples, blockTraining, heldOutFold, foldCount: 3, output}));'
    ].join('\n'),
    preview: {
      kind: 'classification',
      seed: 17,
      caption: 'Admitted training rows under a supplied buffered holdout mask.'
    },
    related: ['raster-training-samples', 'spatial-cross-validation', 'raster-embedding-head'],
    reference: 'api/gpu-raster/training-samples',
    maturity: 'experimental'
  },
  {
    id: 'raster-embedding-covariance',
    symbol: 'GPURasterEmbeddingCovariance',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Embedding covariance',
    summary: 'Mean vector and sample covariance of the usable pixels, the GPU half of PCA.',
    explanation:
      'Two-pass, fixed-order sums make the result reproducible and stable even with a large mean. Feed the covariance to `getRasterEmbeddingPrincipalComponents` and project with `GPURasterEmbeddingProjection`.',
    dataTypes: {input: ['raster'], output: ['table']},
    useCases: ['summarize', 'measure'],
    domains: ['remote-sensing', 'data-engineering'],
    params: [
      ...PIXEL_PARAMS,
      makeParam('rangeCount', 'number', 'Pixel ranges reduced in parallel, 1 to 256.', {
        default: 'min(256, pixelCount)'
      })
    ],
    outputs: [
      makeOutput('mean', FLOAT, 'Mean vector, `dimensions` entries.'),
      makeOutput('covariance', FLOAT, 'Sample covariance, `dimensions x dimensions`, row-major.'),
      makeOutput('usableCount', UINT, 'Number of usable pixels.')
    ],
    example: makeExample({
      symbols: ['GPURasterEmbeddingCovariance'],
      setup: [SHAPE_LINE],
      constructorSymbol: 'GPURasterEmbeddingCovariance',
      props: [
        'pixelCount, dimensions,',
        VECTORS_PROP,
        "mask: view('valid', 'uint32', pixelCount),",
        "output: {mean: view('mean', 'float32', dimensions), covariance: view('covariance', 'float32', dimensions * dimensions)}"
      ]
    }),
    preview: {kind: 'histogram', seed: 88, caption: 'How the bands vary together inside a window.'},
    related: ['raster-embedding-projection'],
    reference: EMBEDDINGS_REFERENCE,
    maturity: 'experimental'
  },
  {
    id: 'raster-embedding-anomaly',
    symbol: 'GPURasterEmbeddingAnomaly',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Embedding anomaly distance',
    summary:
      'Scores each pixel by its distance from a Gaussian reference or the nearest labelled example.',
    explanation:
      'Use a mean and covariance with an optional diagonal ridge, or compare against labelled examples. Very ill-conditioned models can be sensitive to rounding. Subnormal values may flush to zero.',
    dataTypes: {input: ['raster', 'table'], output: ['raster', 'table']},
    useCases: ['measure', 'classify'],
    domains: ['remote-sensing'],
    params: [
      PIXEL_PARAMS[0],
      makeParam('dimensions', 'number', '1–128 for Mahalanobis, 1–1,024 for nearest-label.', {
        required: true
      }),
      makeParam(
        'vectors',
        'RasterEmbeddingView<"float32">',
        'Decoded vectors, `pixel * dimensions + band`.',
        {
          required: true
        }
      ),
      makeParam('mask', 'RasterEmbeddingView<"uint32">', 'Per-pixel QA; zero excludes the pixel.'),
      makeParam(
        'model',
        'GPURasterEmbeddingAnomalyModel',
        'Mean and covariance or up to 256 labelled example vectors.',
        {required: true}
      )
    ],
    outputs: [
      makeOutput(
        'distance',
        'RasterEmbeddingView<"float32">',
        'Unsquared distance per pixel, NaN for invalid pixels.'
      ),
      makeOutput(
        'validity',
        'RasterEmbeddingView<"uint32">',
        'One for usable distances, zero for invalid pixels.'
      ),
      makeOutput(
        'nearestLabelIndex',
        'RasterEmbeddingView<"uint32">',
        'Nearest label row, lowest on ties, or `0xffffffff` if missing.'
      ),
      makeOutput(
        'pValue',
        'RasterEmbeddingView<"float32">',
        'Optional chi-square tail for a Gaussian with known mean and covariance.'
      ),
      makeOutput(
        'status',
        'GPURasterEmbeddingAnomalyStatus',
        'Mahalanobis model validity and positive-definiteness diagnostics.'
      )
    ],
    example: makeExample({
      symbols: ['GPURasterEmbeddingAnomaly'],
      setup: [
        SHAPE_LINE,
        "const mean = view('mean', 'float32', dimensions);",
        "const covariance = view('covariance', 'float32', dimensions ** 2);",
        '// Populate vectors, mean and covariance in the graph before scoring.'
      ],
      constructorSymbol: 'GPURasterEmbeddingAnomaly',
      props: [
        'pixelCount, dimensions,',
        VECTORS_PROP,
        "model: {method: 'mahalanobis', mean, covariance},",
        "output: {distance: view('distance', 'float32', pixelCount),",
        "  validity: view('validity', 'uint32', pixelCount),",
        "  status: {validity: view('model-validity', 'uint32', 1),",
        "    notPositiveDefinite: view('not-positive-definite', 'uint32', 1)}}"
      ]
    }),
    preview: {
      kind: 'raster',
      seed: 96,
      caption: 'Distance from a reference window or the closest labelled example.'
    },
    related: ['raster-embedding-covariance', 'raster-embedding-knn-classifier'],
    reference: EMBEDDINGS_REFERENCE,
    maturity: 'experimental'
  },
  {
    id: 'raster-embedding-projection',
    symbol: 'GPURasterEmbeddingProjection',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Embedding projection',
    summary: 'Projects every vector on principal components and stretches the first three to RGB.',
    explanation:
      'The false-color view of an embedding: subtract the mean, project on the components, stretch. `getRasterEmbeddingStretchRanges(eigenvalues)` gives a two-sigma stretch, and the ranges are per-frame.',
    dataTypes: {input: ['raster'], output: ['raster']},
    useCases: ['transform', 'classify'],
    domains: ['remote-sensing', 'cartography'],
    params: [
      ...PIXEL_PARAMS,
      makeParam('componentCount', 'number', 'Components, 1 to 16; at least 3 for `rgb`.', {
        required: true
      }),
      makeParam('mean', FLOAT, 'Mean vector subtracted first.', {required: true}),
      makeParam('components', FLOAT, 'Unit components, `component * dimensions + band`.', {
        required: true
      }),
      makeParam('parameters', FLOAT, 'Packed stretch ranges; needed with `rgb`.')
    ],
    outputs: [
      makeOutput('projected', FLOAT, 'Scores, `pixel * componentCount + component`.'),
      makeOutput('rgb', FLOAT, 'First three scores stretched to 0 to 1, `pixel * 3 + channel`.')
    ],
    example: makeExample({
      symbols: [
        'getGPURasterEmbeddingProjectionParameterValues',
        'getRasterEmbeddingStretchRanges',
        'GPURasterEmbeddingProjection'
      ],
      setup: [
        SHAPE_LINE,
        'const {eigenvalues} = principalComponents; // getRasterEmbeddingPrincipalComponents'
      ],
      parameters:
        'getGPURasterEmbeddingProjectionParameterValues({stretchRanges: getRasterEmbeddingStretchRanges(eigenvalues)})',
      constructorSymbol: 'GPURasterEmbeddingProjection',
      props: [
        'pixelCount, dimensions, componentCount: 3,',
        VECTORS_PROP,
        "mean: view('mean', 'float32', dimensions),",
        "components: view('components', 'float32', 3 * dimensions),",
        "output: {rgb: view('rgb', 'float32', pixelCount * 3)}"
      ]
    }),
    preview: {kind: 'raster', seed: 89, caption: 'Principal components as a false-color image.'},
    related: ['raster-embedding-covariance', 'raster-embedding-kmeans'],
    reference: EMBEDDINGS_REFERENCE,
    maturity: 'experimental'
  },
  {
    id: 'raster-embedding-zone-mean',
    symbol: 'GPURasterEmbeddingZoneMean',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Embedding zone mean',
    summary: 'Mean embedding vector of every zone, from a zone raster or weighted coverage tuples.',
    explanation:
      'Summarize a polygon as one vector: a feature for a model or a query for similarity search. Fixed-point sums make it order-independent; `meanLengths` is low where a zone mixes unlike pixels.',
    dataTypes: {input: ['raster', 'polygons'], output: ['table']},
    useCases: ['summarize'],
    domains: ['remote-sensing', 'ecology'],
    params: [
      makeParam('pixelCount', 'number', 'Pixels of the raster, row-major.', {required: true}),
      makeParam('dimensions', 'number', 'Vector length, 1 to 128.', {required: true}),
      makeParam('zoneCount', 'number', 'Zones, 1 to 65536.', {required: true}),
      makeParam('vectors', FLOAT, 'Decoded vectors, `pixel * dimensions + band`.', {
        required: true
      }),
      makeParam('zoneRaster', UINT, 'Zone id per pixel; give this or `tuples`.'),
      makeParam('tuples', 'GPURasterEmbeddingZoneTuples', 'Weighted pixel-to-zone tuples.'),
      makeParam('normalize', 'boolean', 'Divide each mean by its length.', {default: 'true'}),
      makeParam('maximumComponentMagnitude', 'number', 'Largest absolute component.', {
        default: '1'
      })
    ],
    outputs: [
      makeOutput('means', FLOAT, 'Mean vector per zone, `zone * dimensions + band`.'),
      makeOutput('weights', FLOAT, 'Total coverage weight of the usable pixels per zone.'),
      makeOutput('meanLengths', FLOAT, 'Length of each mean before renormalization.')
    ],
    example: makeExample({
      symbols: ['GPURasterEmbeddingZoneMean'],
      setup: [SHAPE_LINE, 'const zoneCount = 120;'],
      constructorSymbol: 'GPURasterEmbeddingZoneMean',
      props: [
        'pixelCount, dimensions, zoneCount,',
        VECTORS_PROP,
        "zoneRaster: view('zones', 'uint32', pixelCount),",
        "output: {means: view('means', 'float32', zoneCount * dimensions), meanLengths: view('lengths', 'float32', zoneCount)}"
      ]
    }),
    preview: {kind: 'polygons', seed: 90, caption: 'One vector per zone; mixed zones are short.'},
    related: ['raster-embedding-similarity', 'fractional-coverage'],
    reference: EMBEDDINGS_REFERENCE,
    maturity: 'experimental'
  },
  {
    id: 'raster-embedding-pyramid-level',
    symbol: 'GPURasterEmbeddingPyramidLevel',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Embedding pyramid level',
    summary: 'One overview level of an embedding raster: renormalized mean of each footprint.',
    explanation:
      'Decode and sum original vectors, then normalize the displayed direction; meanLength measures coherence. Chain levels using aggregation sums and counts independently of vector validity: [east, west] retains count 2 and sum [0, 0] with direction validity 0. Each output supports at most 2^32 - 1 original pixels.',
    dataTypes: {input: ['raster'], output: ['raster']},
    useCases: ['transform', 'summarize'],
    domains: ['remote-sensing', 'data-engineering'],
    params: [
      makeParam('sourceWidth', 'number', 'Source width in pixels.', {required: true}),
      makeParam('sourceHeight', 'number', 'Source height in pixels.', {required: true}),
      makeParam('dimensions', 'number', 'Vector length, 1 to 128.', {required: true}),
      makeParam(
        'scale',
        'number | readonly [number, number]',
        'Source pixels per overview pixel, 1 to 16.',
        {
          required: true
        }
      ),
      makeParam(
        'vectors',
        FLOAT,
        'Decoded vectors; give exactly one of vectors, quantized, aggregation.'
      ),
      makeParam('quantized', UINT, 'Packed int8 AlphaEarth bytes, decoded in the kernel.'),
      makeParam(
        'aggregation',
        `{vectorSums: ${FLOAT}; validCount: ${UINT}}`,
        'Original sums/counts retain cancelling-child support; ignore direction validity.'
      ),
      makeParam('mask', UINT, 'Source QA; zero excludes the pixel.')
    ],
    outputs: [
      makeOutput(
        'vectors',
        FLOAT,
        'Unit-length overview vectors; NaN for empty or cancelling footprints.'
      ),
      makeOutput(
        'vectorSums',
        FLOAT,
        'Unnormalized vector sums; pair with validCount to chain levels.'
      ),
      makeOutput(
        'validity',
        UINT,
        '1 for nonempty support with a nonzero sum and usable direction; 0 if cancelled.'
      ),
      makeOutput(
        'validCount',
        UINT,
        'Valid original pixels, including support whose vectors cancel.'
      ),
      makeOutput('meanLength', FLOAT, 'Length of the mean before renormalization, 0 to 1.')
    ],
    example: makeExample({
      symbols: ['GPURasterEmbeddingPyramidLevel'],
      setup: ['const dimensions = 64; const overviewCount = 256 * 256;'],
      constructorSymbol: 'GPURasterEmbeddingPyramidLevel',
      props: [
        'sourceWidth: 512, sourceHeight: 512, dimensions, scale: 2,',
        "quantized: view('bytes', 'uint32', (512 * 512 * dimensions) / 4),",
        "output: {vectors: view('overview', 'float32', overviewCount * dimensions), meanLength: view('agreement', 'float32', overviewCount)}"
      ]
    }),
    preview: {kind: 'raster', seed: 91, caption: 'Coarser pixels average the vectors under them.'},
    related: ['raster-embedding-dequantize', 'extrema-pyramid'],
    reference: EMBEDDINGS_REFERENCE,
    maturity: 'experimental'
  },

  // Image geometry ------------------------------------------------------------------------------
  {
    id: 'monocular-depth',
    symbol: 'GPURasterMonocularDepth',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Depth Anything V2 monocular depth',
    summary: 'Estimates relative inverse depth at each pixel of a single RGB image.',
    explanation:
      'Larger predictions indicate nearer surfaces within the image. The preview uses illustrative weights. Supply real weights for real output.',
    dataTypes: {input: ['raster'], output: ['raster', 'table']},
    useCases: ['measure'],
    domains: ['remote-sensing'],
    params: [
      makeParam('device', 'Device', 'WebGPU device of the target graph.', {required: true}),
      makeParam('grid', 'Pick<GPURasterMetadata, "width" | "height">', 'Input pixel dimensions.', {
        required: true
      }),
      makeParam(
        'image',
        'GPURasterMonocularDepthImage',
        'Three planar float32 RGB bands in [0, 1].',
        {
          required: true
        }
      ),
      makeParam('weights', 'GPURasterMonocularDepthWeights', 'Packed checkpoint shards.', {
        required: true
      }),
      makeParam(
        'output',
        'GPURasterMonocularDepthOutput',
        'Depth, optional validity and completeness.',
        {
          required: true
        }
      ),
      makeParam('maximumInputSize', 'number', 'Per-axis input limit, a multiple of 14.', {
        default: '518'
      }),
      makeParam('model', 'MonocularDepthModel', 'Architecture matching the packed weights.', {
        default: 'MONOCULAR_DEPTH_SMALL_MODEL'
      })
    ],
    outputs: [
      makeOutput('depth', FLOAT, 'Nonnegative relative inverse depth per input pixel.'),
      makeOutput('validity', UINT, 'Optional validity per input pixel.'),
      makeOutput(
        'status',
        'Required<Pick<GPUCompletenessStatusPort, "complete">>',
        'One uint32 word. One means the complete image is valid.'
      )
    ],
    example: `import {createTransientView, type GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {GPURasterMonocularDepth, type GPURasterMonocularDepthImage, type GPURasterMonocularDepthWeights} from '${IMPORT_PATH}';

// Pass RGB bands and packed weight views already imported into this graph.
function addDepth(
  graph: GPUCommandGraph,
  grid: {width: number; height: number},
  image: GPURasterMonocularDepthImage,
  weights: GPURasterMonocularDepthWeights
) {
  const depth = createTransientView(graph, 'depth', 'float32', grid.width * grid.height);
  const complete = createTransientView(graph, 'complete', 'uint32', 1);
  graph.add(new GPURasterMonocularDepth({
    device: graph.device, grid, image, weights, output: {depth, status: {complete}}
  }));
  return {depth, complete};
}
`,
    preview: {
      kind: 'raster',
      seed: 109,
      caption: 'Relative inverse depth. Hover to sample a pixel.'
    },
    related: ['raster-optical-flow', 'raster-registration'],
    reference: 'api/gpu-raster/monocular-depth',
    maturity: 'experimental'
  },
  {
    id: 'image-multiview-depth',
    symbol: 'GPUImageMultiviewDepth',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Depth Anything 3 multiview depth',
    summary: 'Estimates relative depth and camera calibration jointly from RGB views of one scene.',
    explanation:
      'Supply up to eight patch-aligned RGB views and packed DA3 Small weights. Optional conditioning uses caller-frame rigid poses and zero-skew intrinsics. Depth and predicted translations share an arbitrary scale, and an invalid view clears the scene.',
    dataTypes: {input: ['raster'], output: ['raster', 'table']},
    useCases: ['measure'],
    domains: ['remote-sensing'],
    params: [
      makeParam('device', 'Device', 'WebGPU device of the target graph.', {required: true}),
      makeParam(
        'grid',
        'Pick<GPURasterMetadata, "width" | "height">',
        'Common grid, 14–518 pixels per axis in multiples of 14.',
        {required: true}
      ),
      makeParam('viewCount', 'number', 'Number of views in input order, from one through eight.', {
        required: true
      }),
      makeParam('image', 'GPUImageMultiviewDepthImage', 'Three view-major RGB bands in [0, 1].', {
        required: true
      }),
      makeParam('weights', 'GPUImageMultiviewDepthWeights', 'Packed DA3 Small weight shards.', {
        required: true
      }),
      makeParam(
        'cameraConditioning',
        'MultiviewDepthCameraConditioning',
        'Camera defaults on the processed grid, with explicit pose direction.'
      ),
      makeParam(
        'cameraPoseParameters',
        FLOAT,
        'Optional replayable packed poses for the enabled views.'
      ),
      makeParam(
        'output',
        'GPUImageMultiviewDepthOutput',
        'Depth, confidence, two camera matrices, optional validity and status.',
        {required: true}
      )
    ],
    outputs: [
      makeOutput('depth', FLOAT, 'Positive relative camera-space Z per input pixel.'),
      makeOutput('confidence', FLOAT, 'Model confidence per input pixel, 1 + exp(logit).'),
      makeOutput('validity', UINT, 'Optional pixel validity. A scene failure clears the mask.'),
      makeOutput('extrinsics', FLOAT, 'Row-major 3 × 4 OpenCV world-to-camera matrix per view.'),
      makeOutput('intrinsics', FLOAT, 'Row-major 3 × 3 calibration matrix in pixels per view.'),
      makeOutput(
        'status',
        'Required<Pick<GPUCompletenessStatusPort, "complete">>',
        'One uint32 word. One means the entire scene is usable.'
      )
    ],
    example: `import {createTransientView, type GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {GPUImageMultiviewDepth, type GPUImageMultiviewDepthImage, type GPUImageMultiviewDepthWeights} from '${IMPORT_PATH}';

// Pass packed RGB bands and weight shards already imported into this graph.
function addDepth(
  graph: GPUCommandGraph, grid: {width: number; height: number}, viewCount: number,
  image: GPUImageMultiviewDepthImage, weights: GPUImageMultiviewDepthWeights
) {
  const pixelCount = grid.width * grid.height * viewCount;
  const depth = createTransientView(graph, 'depth', 'float32', pixelCount);
  const confidence = createTransientView(graph, 'confidence', 'float32', pixelCount);
  const extrinsics = createTransientView(graph, 'extrinsics', 'float32', viewCount * 12);
  const intrinsics = createTransientView(graph, 'intrinsics', 'float32', viewCount * 9);
  const complete = createTransientView(graph, 'complete', 'uint32', 1);
  graph.add(new GPUImageMultiviewDepth({
    device: graph.device, grid, viewCount, image, weights,
    output: {depth, confidence, extrinsics, intrinsics, status: {complete}}
  }));
  return {depth, confidence, extrinsics, intrinsics, complete};
}
`,
    preview: {
      kind: 'raster',
      seed: 113,
      caption: 'Relative depth for stacked RGB views with illustrative weights.'
    },
    related: ['monocular-depth', 'image-geometry-estimate'],
    reference: 'api/gpu-raster/multiview-depth',
    maturity: 'experimental'
  },
  {
    id: 'two-view-triangulation',
    symbol: 'GPUTwoViewTriangulation',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Two-view triangulation',
    summary:
      'Reconstructs sparse 3D points from calibrated matches in the first caller-accepted pair.',
    explanation:
      'Supply calibrated pinhole cameras in a common local frame, with focal lengths in [2^-16, 2^24] pixels and undistorted coordinates, skew and principal points bounded in magnitude by 2^24 pixels. Signed depths, parallax and per-view pixel residuals qualify seeds that preserve source feature IDs and camera words. The largest scratch binding is 36 MiB, subject to device storage and dispatch limits.',
    dataTypes: {input: ['points', 'table'], output: ['points', 'table']},
    useCases: ['measure'],
    domains: ['remote-sensing'],
    params: [
      makeParam('cameraCount', 'number', 'At most 65,536 calibrated pinhole cameras.', {
        required: true
      }),
      makeParam('pairCount', 'number', 'At most 65,536 pairs in caller priority order.', {
        required: true
      }),
      makeParam('matchCount', 'number', 'At most 1,048,576 match rows.', {required: true}),
      makeParam('capacity', 'number', 'At most 1,048,576 compact seed rows.', {required: true}),
      makeParam(
        'pairs',
        'GraphDataView<"uint32x4">',
        'Camera rows, first match row and match count.',
        {
          required: true
        }
      ),
      makeParam(
        'observations',
        'GraphDataView<"float32x4">',
        'Undistorted left/right pixel coordinates, magnitude ≤ 2^24 px.',
        {
          required: true
        }
      ),
      makeParam(
        'parameters',
        FLOAT,
        'Two float32 words for minimum parallax and maximum per-view residual.',
        {
          required: true
        }
      ),
      makeParam(
        'output',
        'GPUTwoViewTriangulationOutput',
        'Diagnostics, selected camera pair, compact seed and status.',
        {
          required: true
        }
      )
    ],
    moreRequired: ['intrinsics', 'extrinsics', 'mask', 'featureIds'],
    outputs: [
      makeOutput(
        'points',
        'GraphDataView<"float32x4">',
        'Match-aligned XYZ midpoints with a zero padding word.'
      ),
      makeOutput('depths', POINTS, 'Signed left and right camera-space depths.'),
      makeOutput('parallax', FLOAT, 'Acute angle between the supporting lines, in radians.'),
      makeOutput(
        'reprojectionResiduals',
        POINTS,
        'Euclidean pixel residuals per view, from the stored float32 point.'
      ),
      makeOutput('validity', UINT, 'Seed eligibility before capacity clamping.'),
      makeOutput(
        'cameraPair',
        'GPUTwoViewTriangulationOutput["cameraPair"]',
        'Source pair and camera rows, plus original intrinsics and extrinsics.'
      ),
      makeOutput(
        'seed',
        'GPUTwoViewTriangulationOutput["seed"]',
        'Compact match rows, XYZ, feature IDs and bounded status.'
      )
    ],
    example: `import type {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {
  GPUTwoViewTriangulation,
  getGPUTwoViewTriangulationParameterValues,
  type GPUTwoViewTriangulationProps
} from '${IMPORT_PATH}';

function addTriangulation(
  graph: GPUCommandGraph,
  props: Omit<GPUTwoViewTriangulationProps, 'parameters'>
) {
  // Supply packed views, including intrinsics with focal lengths in [2^-16, 2^24] px.
  const values = getGPUTwoViewTriangulationParameterValues({
    minimumParallax: Math.PI / 180, maximumReprojectionResidual: 2
  });
  const controls = new GPUParameterBuffer(graph.device, {
    id: 'triangulation-thresholds', format: 'float32', length: values.length
  });
  controls.write(values);
  graph.add(new GPUTwoViewTriangulation({...props, parameters: controls.importToGraph(graph)}));
  return controls;
}
`,
    preview: {
      kind: 'points',
      seed: 115,
      caption: 'Synthetic stereo in X–Z. Bright dots show compacted seed points.'
    },
    related: ['image-multiview-depth', 'image-feature-match', 'image-geometry-estimate'],
    reference: 'api/gpu-raster/multiview-depth',
    maturity: 'experimental'
  },
  {
    id: 'image-plane-sweep-depth',
    symbol: 'GPUImagePlaneSweepDepth',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Calibrated plane-sweep stereo',
    summary: 'Estimates reference-view depth from calibrated, masked images.',
    explanation:
      'Sweep 2–64 fronto-parallel planes across 2–8 calibrated views, with at most 2048 pixels per axis and 2,097,152 pixel-plane hypotheses. Depth uses camera translation units, with distinct positive normal float32 planes and finite projected translation divided by minimumDepth. The sweep uses four commands, up to seven storage bindings per command and at most 16 MiB of score scratch.',
    dataTypes: {input: ['raster', 'terrain', 'table'], output: ['raster', 'terrain', 'table']},
    useCases: ['measure'],
    domains: ['remote-sensing'],
    params: [
      makeParam(
        'grid',
        'Pick<GPURasterMetadata, "width" | "height">',
        'Shared image grid with integer pixel centers, up to 2048 pixels on either axis.',
        {required: true}
      ),
      makeParam('viewCount', 'number', 'Two through eight views. View zero is the reference.', {
        required: true
      }),
      makeParam('planeCount', 'number', 'Two through 64 uniformly spaced depth planes.', {
        required: true
      }),
      makeParam(
        'minimumSupport',
        'number',
        'Minimum agreeing source views, from one through viewCount minus one.',
        {default: '2 when available, otherwise 1'}
      ),
      makeParam(
        'image',
        'GPURasterBufferBand<"float32">',
        'View-major luminance in [0, 1] with optional validity.',
        {required: true}
      ),
      makeParam(
        'parameters',
        FLOAT,
        'Packed minimumDepth, maximumDepth and maximumPhotometricError.',
        {required: true}
      ),
      makeParam(
        'prior',
        'GPURasterBufferBand<"float32">',
        'Same-scale reference depth and validity for exact score and support ties.'
      ),
      makeParam('spatialContext', 'GPUSpatialContext', 'Local Cartesian camera frame.', {
        default: 'planar/native'
      })
    ],
    moreRequired: ['device', 'intrinsics', 'extrinsics'],
    outputs: [
      makeOutput('depth', FLOAT, 'Positive reference-camera Z per pixel, or NaN.'),
      makeOutput(
        'selectedPlane',
        UINT,
        'Zero-based plane index, or 0xffffffff for unresolved pixels.'
      ),
      makeOutput('support', UINT, 'Number of source views supporting the selected plane.'),
      makeOutput(
        'ambiguity',
        FLOAT,
        'One minus the cost gap to the best eligible plane more than one index away.'
      ),
      makeOutput('validity', UINT, 'One where a plane has sufficient support.'),
      makeOutput(
        'status',
        'GPUImagePlaneSweepDepthStatus',
        'Scalar completeness and discretization flags.'
      )
    ],
    example: `import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {
  getGPUImagePlaneSweepDepthParameterValues,
  GPUImagePlaneSweepDepth,
  type GPUImagePlaneSweepDepthProps
} from '${IMPORT_PATH}';
import type {GPUCommandGraph} from '@luma.gl/graph/gpu-core';

function addPlaneSweep(
  graph: GPUCommandGraph,
  props: Omit<GPUImagePlaneSweepDepthProps, 'device' | 'parameters'>
) {
  const values = getGPUImagePlaneSweepDepthParameterValues({minimumDepth: 2, maximumDepth: 8});
  const settings = new GPUParameterBuffer(graph.device, {
    id: 'sweep-settings', format: 'float32', length: values.length, values
  });
  graph.add(new GPUImagePlaneSweepDepth({
    ...props, device: graph.device, parameters: settings.importToGraph(graph)
  }));
  return settings; // Destroy after the compiled graph is no longer in use.
}
`,
    preview: {
      kind: 'raster',
      seed: 127,
      caption: 'Depth on a synthetic tilted plane with one occluded source.'
    },
    related: ['image-multiview-depth', 'monocular-depth', 'image-feature-match'],
    reference: 'api/gpu-raster/plane-sweep-depth',
    maturity: 'experimental'
  },

  {
    id: 'image-segment-anything',
    symbol: 'GPUImageSegmentAnything',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'MobileSAM promptable segmentation',
    summary: 'Predicts image masks from positive or negative points and an optional box.',
    explanation:
      'Encode an RGB image once, then reuse its embedding to outline objects from prompts. The preview uses illustrative weights. Supply real weights for real output.',
    dataTypes: {input: ['raster', 'points'], output: ['raster', 'table']},
    useCases: ['model'],
    domains: ['remote-sensing'],
    params: [
      makeParam(
        'stage',
        "'encode' | 'decode'",
        'Encode RGB or decode masks from a saved embedding.',
        {
          required: true
        }
      ),
      makeParam('device', 'Device', 'WebGPU device of the target command graph.', {
        required: true
      }),
      makeParam(
        'grid',
        'Pick<GPURasterMetadata, "width" | "height">',
        'Original image dimensions.',
        {
          required: true
        }
      ),
      makeParam('weights', 'MobileSAMWeights', 'Packed views keyed by weight group name.', {
        required: true
      }),
      makeParam('configuration', 'MobileSAMConfiguration', 'Model and square canvas pixel size.', {
        default: 'MOBILE_SAM_CONFIGURATION'
      }),
      makeParam(
        'image',
        'MobileSAMImageBands',
        'Encode input. Three planar RGB bands in [0, 255].'
      ),
      makeParam(
        'points',
        'NonNullable<GPUImageSegmentAnythingDecodeProps["points"]>',
        'Decode prompt x,y pairs and labels. Label 0 excludes and label 1 includes.'
      ),
      makeParam('box', FLOAT, 'Optional decode prompt: left, top, right and bottom.')
    ],
    outputs: [
      makeOutput('embedding', FLOAT, 'Encode output, with interleaved channels per patch.'),
      makeOutput('lowResolutionLogits', FLOAT, 'Decode mask logits on the native square.'),
      makeOutput('maskLogits', FLOAT, 'Decode mask logits resampled to the original image grid.'),
      makeOutput('iou', FLOAT, 'One predicted intersection-over-union score per mask.'),
      makeOutput('promptEmbedding', FLOAT, 'Optional decoder input tokens.'),
      makeOutput(
        'status',
        'GPUImageSegmentAnythingOutput["status"]',
        'One uint32 completeness word.'
      )
    ],
    example: [
      "import {createTransientView, type GPUCommandGraph, type GraphDataView} from '@luma.gl/graph/gpu-core';",
      `import {getMobileSAMOutputSizes, GPUImageSegmentAnything, type GPUImageSegmentAnythingEncodeProps} from '${IMPORT_PATH}';`,
      '',
      'type Source = Pick<GPUImageSegmentAnythingEncodeProps, "grid" | "image" | "weights" | "configuration">;',
      'function addSegmentation(graph: GPUCommandGraph, source: Source, box: GraphDataView<"float32">) {',
      '  const {grid, weights, configuration} = source;',
      '  const sizes = getMobileSAMOutputSizes(grid, 0, true, false, configuration);',
      "  const floats = (id: string, length: number) => createTransientView(graph, id, 'float32', length);",
      "  const status = (id: string) => ({complete: createTransientView(graph, id, 'uint32', 1)});",
      "  const embedding = floats('embedding', sizes.embedding);",
      "  const inputStatus = status('encoder-complete');",
      '  graph.add(new GPUImageSegmentAnything({',
      "    ...source, device: graph.device, stage: 'encode',",
      '    output: {embedding, status: inputStatus}',
      '  }));',
      "  const maskLogits = floats('masks', sizes.maskLogits);",
      '  graph.add(new GPUImageSegmentAnything({',
      "    grid, weights, configuration, device: graph.device, stage: 'decode', embedding, inputStatus, box,",
      '    output: {maskLogits,',
      "      lowResolutionLogits: floats('native', sizes.lowResolutionLogits),",
      "      iou: floats('scores', sizes.iou), status: status('decoder-complete')}",
      '  }));',
      '  return maskLogits;',
      '}'
    ].join('\n'),
    preview: {kind: 'raster', caption: 'Move the point prompt to update the mask logits.'},
    related: ['monocular-depth', 'raster-embedding-linear-probe'],
    reference: 'api/gpu-raster/segment-anything',
    maturity: 'experimental'
  },
  {
    id: 'image-segment-anything-2',
    symbol: 'GPUImageSegmentAnything2',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'SAM 2.1 promptable image segmentation',
    summary: 'Predicts image masks from points, a box or a prior mask.',
    explanation:
      'Encode an RGB image once with caller-supplied Hiera-Tiny weights, then reuse its features for one or three masks. Image mode accepts one prompt set per decode. The preview uses synthetic features and illustrative weights.',
    dataTypes: {input: ['raster', 'points'], output: ['raster', 'table']},
    useCases: ['model'],
    domains: ['remote-sensing'],
    params: [
      makeParam('stage', "'encode' | 'decode'", 'Encode RGB or decode masks from saved features.', {
        required: true
      }),
      makeParam('device', 'Device', 'WebGPU device of the target command graph.', {
        required: true
      }),
      makeParam('grid', 'SAM2Grid', 'Original axes of 1–4,096 pixels, subject to device limits.', {
        required: true
      }),
      makeParam('weights', 'SAM2Weights', 'Packed checkpoint views keyed by weight group name.', {
        required: true
      }),
      makeParam(
        'image',
        'MobileSAMImageBands',
        'Three RGB bands in [0, 255] resampled to a fixed 1024 × 1024 canvas.'
      ),
      makeParam(
        'features',
        'GPUImageSegmentAnything2EncodeOutput',
        'Decode input. Embedding, two projected feature maps and completeness.'
      ),
      makeParam(
        'points',
        'NonNullable<GPUImageSegmentAnything2DecodeProps["points"]>',
        'Up to 64 x,y pairs. Labels 0 and 1 mean background and foreground.'
      ),
      makeParam('multimask', 'boolean', 'Decode three masks when true or one mask when false.', {
        default: 'true'
      })
    ],
    outputs: [
      makeOutput('embedding', FLOAT, 'Encode output, with interleaved channels per patch.'),
      makeOutput(
        'highResolutionFeatures',
        `readonly [${FLOAT}, ${FLOAT}]`,
        'Two projected skip feature maps.'
      ),
      makeOutput('maskLogits', FLOAT, 'Decode mask logits resized to the original image grid.'),
      makeOutput(
        'lowResolutionLogits',
        FLOAT,
        'Native 256 × 256 mask planes clamped to [-32, 32].'
      ),
      makeOutput('iou', FLOAT, 'One predicted intersection-over-union score per mask.'),
      makeOutput('objectScoreLogit', FLOAT, 'One raw object score logit for the prompt set.'),
      makeOutput(
        'status',
        'GPUImageSegmentAnything2Output["status"]',
        'One uint32 completeness word.'
      )
    ],
    example: [
      "import {createTransientView, type GPUCommandGraph} from '@luma.gl/graph/gpu-core';",
      `import {getSAM2OutputSizes, GPUImageSegmentAnything2, type GPUImageSegmentAnything2DecodeProps} from '${IMPORT_PATH}';`,
      '',
      'type Prompt = Pick<GPUImageSegmentAnything2DecodeProps, "grid" | "features" | "weights"> &',
      '  Required<Pick<GPUImageSegmentAnything2DecodeProps, "points">>;',
      'function addSingleMask(graph: GPUCommandGraph, input: Prompt) {',
      '  const sizes = getSAM2OutputSizes(input.grid, false);',
      "  const floats = (id: string, length: number) => createTransientView(graph, id, 'float32', length);",
      "  const maskLogits = floats('mask-logits', sizes.maskLogits);",
      "  const complete = createTransientView(graph, 'complete', 'uint32', 1);",
      '  graph.add(new GPUImageSegmentAnything2({',
      "    ...input, stage: 'decode', device: graph.device, multimask: false,",
      '    output: {',
      '      maskLogits,',
      "      lowResolutionLogits: floats('native-logits', sizes.lowResolutionLogits),",
      "      iou: floats('iou', sizes.iou),",
      "      objectScoreLogit: floats('object-score-logit', sizes.objectScoreLogit),",
      '      status: {complete}',
      '    }',
      '  }));',
      '  return {maskLogits, complete};',
      '}'
    ].join('\n'),
    preview: {
      kind: 'raster',
      caption: 'Point-prompt logits from synthetic features and illustrative weights.'
    },
    related: ['image-segment-anything', 'raster-embedding-linear-probe'],
    reference: 'api/gpu-raster/segment-anything-2',
    maturity: 'experimental'
  },
  {
    id: 'video-segment-anything-2',
    symbol: 'GPUVideoSegmentAnything2',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'SAM 2.1 promptable video segmentation',
    summary: 'Prompts one object and propagates its mask through consecutive frames.',
    explanation:
      'Start with points, a box or prior mask logits. Later frames use the same one-object GPU bank, which holds one to seven committed frames without eviction. The fixed 1024 × 1024 Hiera-Tiny model uses caller weights.',
    interpretation: {
      summary:
        'Check frame completeness before using the logits. A refused frame preserves the bank.',
      cautions: [
        {
          text: 'Prompt with up to 64 source-pixel points, a box in source-pixel edges or a prior 256 × 256 logit plane.'
        },
        {
          text: 'The preview uses synthetic frame features and illustrative weights. Trained-checkpoint parity and native-resolution memory and timing remain open.'
        }
      ]
    },
    dataTypes: {input: ['raster', 'points', 'table'], output: ['raster', 'table']},
    useCases: ['model'],
    domains: ['remote-sensing'],
    params: [
      makeParam(
        'stage',
        "'initialize' | 'track'",
        'Start a sequence with a prompt or advance by one frame.',
        {required: true}
      ),
      makeParam(
        'grid',
        'GPUVideoSegmentAnything2Props["grid"]',
        'Original frame axes of 1–4,096 pixels, subject to device limits.',
        {required: true}
      ),
      makeParam(
        'features',
        'GPUVideoSegmentAnything2Props["features"]',
        'Raw video-mode embedding, both decoder skip maps and the encoder certificate.',
        {required: true}
      ),
      makeParam(
        'weights',
        'GPUVideoSegmentAnything2Props["weights"]',
        'Caller-packed Hiera-Tiny weight groups for the selected stage.',
        {required: true}
      ),
      makeParam(
        'parameters',
        'GraphDataView<"uint32">',
        'Frame index, object ID and clip length. Zero means unknown length.',
        {required: true}
      ),
      makeParam('memory', FLOAT, 'Imported persistent spatial memory and object pointers.', {
        required: true
      }),
      makeParam(
        'memoryState',
        'GraphDataView<"uint32">',
        'Imported count, last frame index and object ID.',
        {
          required: true
        }
      ),
      makeParam(
        'memoryCapacity',
        'number',
        'One to seven committed frames, including the prompt.',
        {
          default: '7'
        }
      )
    ],
    moreRequired: ['device'],
    outputs: [
      makeOutput('maskLogits', FLOAT, 'Unclamped mask logits on the original frame grid.'),
      makeOutput('lowResolutionLogits', FLOAT, 'One unclamped 256 × 256 native logit plane.'),
      makeOutput('iou', FLOAT, 'One predicted intersection-over-union score.'),
      makeOutput('objectScoreLogit', FLOAT, 'A nonpositive score indicates occlusion.'),
      makeOutput(
        'status',
        'GPUVideoSegmentAnything2Output["status"]',
        'Completeness, bank overflow and encoder input incompleteness flags.'
      )
    ],
    example: [
      "import type {GPUCommandGraph} from '@luma.gl/graph/gpu-core';",
      `import {GPUVideoSegmentAnything2, type GPUVideoSegmentAnything2Props} from '${IMPORT_PATH}';`,
      '',
      'type Frame = Omit<GPUVideoSegmentAnything2Props, "device" | "stage" | "points" | "box" | "maskPrompt" | "inputMode" | "binaryMask">;',
      '',
      'export function addInitialization(graph: GPUCommandGraph, frame: Frame, maskPrompt: NonNullable<GPUVideoSegmentAnything2Props["maskPrompt"]>) {',
      "  graph.add(new GPUVideoSegmentAnything2({...frame, device: graph.device, stage: 'initialize', maskPrompt}));",
      '}',
      '',
      '// Submit initialization first. Import the same bank and header for the next frame.',
      'export function addTrackingFrame(graph: GPUCommandGraph, frame: Frame) {',
      "  graph.add(new GPUVideoSegmentAnything2({...frame, device: graph.device, stage: 'track'}));",
      '}'
    ].join('\n'),
    preview: {
      kind: 'raster',
      caption: 'Place a prior mask, then propagate it using synthetic frame features.'
    },
    related: ['image-segment-anything-2', 'video-segment-anything', 'raster-optical-flow'],
    reference: 'api/gpu-raster/segment-anything-2',
    maturity: 'experimental'
  },

  {
    id: 'video-segment-anything',
    symbol: 'GPUVideoSegmentAnything',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'EfficientTAM video segmentation',
    summary: 'Segments one prompted object and follows it through successive RGB video frames.',
    explanation:
      'Start with clicks, a box or a binary mask. Later frames use the same GPU memory bank to follow one object. The preview uses synthetic frames and illustrative weights.',
    dataTypes: {input: ['raster', 'points', 'table'], output: ['raster', 'table']},
    useCases: ['model'],
    domains: ['remote-sensing'],
    params: [
      makeParam('stage', "'initialize' | 'track'", 'Condition the anchor or track a later frame.', {
        required: true
      }),
      makeParam('grid', 'GPUVideoSegmentAnythingProps["grid"]', 'Input dimensions and affine.', {
        required: true
      }),
      makeParam(
        'image',
        'GPUVideoSegmentAnythingProps["image"]',
        'Three planar RGB bands in [0, 1].',
        {
          required: true
        }
      ),
      makeParam(
        'weights',
        'GPUVideoSegmentAnythingProps["weights"]',
        'Caller-packed EfficientTAM weights.',
        {
          required: true
        }
      ),
      makeParam('memory', FLOAT, 'Persistent spatial memory and object pointers.', {
        required: true
      }),
      makeParam(
        'memoryState',
        'GraphDataView<"uint32">',
        'Three persistent words for readiness, count and cursor.',
        {
          required: true
        }
      ),
      makeParam(
        'maskPrompt',
        'GraphDataView<"uint32">',
        'Binary model-canvas mask for initialization. Exclusive with clicks or box.'
      ),
      makeParam('configuration', 'EfficientTAMConfiguration', 'Model and square canvas size.', {
        default: 'EFFICIENT_TAM_CONFIGURATION'
      })
    ],
    moreRequired: ['device'],
    outputs: [
      makeOutput(
        'maskLogits',
        FLOAT,
        'Selected mask logits on the input grid. Positive values mark foreground.'
      ),
      makeOutput(
        'lowResolutionLogits',
        FLOAT,
        'Selected mask logits at one-quarter of the model canvas resolution.'
      ),
      makeOutput('iou', FLOAT, 'Predicted mask IoU. A binary mask prompt returns one.'),
      makeOutput('objectScoreLogit', FLOAT, 'A positive logit indicates object presence.'),
      makeOutput(
        'status',
        'GPUVideoSegmentAnythingOutput["status"]',
        'One uint32 completeness word for the frame and its bank update.'
      )
    ],
    example: [
      "import type {GPUCommandGraph} from '@luma.gl/graph/gpu-core';",
      `import {GPUVideoSegmentAnything, type GPUVideoSegmentAnythingProps} from '${IMPORT_PATH}';`,
      '',
      'type Frame = Omit<GPUVideoSegmentAnythingProps, "device" | "stage" | "points" | "box" | "maskPrompt">;',
      '',
      'function addAnchor(graph: GPUCommandGraph, frame: Frame, maskPrompt: NonNullable<GPUVideoSegmentAnythingProps["maskPrompt"]>) {',
      "  graph.add(new GPUVideoSegmentAnything({...frame, device: graph.device, stage: 'initialize', maskPrompt}));",
      '}',
      '',
      '// Submit the anchor first. Import the same physical memory and memoryState into the next graph.',
      'function addTrackingFrame(graph: GPUCommandGraph, frame: Frame) {',
      "  graph.add(new GPUVideoSegmentAnything({...frame, device: graph.device, stage: 'track'}));",
      '}'
    ].join('\n'),
    preview: {
      kind: 'raster',
      caption: 'Place an anchor mask, then track a synthetic frame with illustrative weights.'
    },
    related: ['image-segment-anything', 'raster-optical-flow'],
    reference: 'api/gpu-raster/segment-anything',
    maturity: 'experimental'
  },
  {
    id: 'prompt-extraction',
    symbol: 'addPromptExtractionRecipe',
    kind: 'recipe',
    importPath: IMPORT_PATH,
    title: 'Promptable raster extraction',
    summary: 'Turns clicks or a drawn box into a raster mask and closed foreground polygons.',
    explanation:
      'Encode an RGB raster once and reuse the embedding when planar clicks or the box change. The preview uses illustrative weights. For text-selected detection boxes and instance masks, use the TinyCLIP prompt extraction recipe.',
    dataTypes: {input: ['raster', 'points'], output: ['raster', 'polygons', 'table']},
    useCases: ['model', 'transform'],
    domains: ['remote-sensing'],
    params: [
      makeParam(
        'cache',
        'GPUPromptExtractionImageCache',
        'Persistent image embedding and its completeness word.',
        {required: true}
      ),
      makeParam('weights', 'MobileSAMWeights', 'Decoder groups from the matching checkpoint.', {
        required: true
      }),
      makeParam('parameters', UINT, 'Packed world prompts and logit threshold.', {
        required: true
      }),
      makeParam('pointCount', 'number', 'Up to 32 positive or negative clicks.', {default: '0'}),
      makeParam('hasBox', 'boolean', 'Whether the input contains one drawn box.', {
        default: 'false'
      }),
      makeParam('multimask', 'boolean', 'Choose the highest predicted IoU among three masks.', {
        default: 'false'
      }),
      makeParam(
        'spatialContext',
        'GPUSpatialContext',
        'Planar coordinate context used to pack the prompts.'
      ),
      makeParam(
        'output',
        'GPUPromptExtractionOutput',
        'Caller-owned mask, polygon and status views.',
        {
          required: true
        }
      )
    ],
    outputs: [
      makeOutput(
        'outputs',
        'GPUPromptExtractionRecipeResult["outputs"]',
        'Source-grid mask, closed polygons and the polygon position origin.'
      ),
      makeOutput(
        'contributors',
        'GPUPromptExtractionRecipeResult["contributors"]',
        'GPU contributors in declaration order.'
      ),
      makeOutput(
        'intermediates',
        'GPUPromptExtractionRecipeResult["intermediates"]',
        'Graph-owned mask logits and predicted IoU.'
      ),
      makeOutput(
        'status',
        'GPUPromptExtractionRecipeResult["status"]',
        'Prompt approximation and per-stage completeness and capacity status.'
      ),
      makeOutput(
        'estimatedCommandNodeCount',
        'number',
        'Upper bound of command nodes added by the decoder recipe.'
      )
    ],
    example: [
      "import {type GPUCommandGraph, type GraphDataView} from '@luma.gl/graph/gpu-core';",
      `import {addPromptExtractionRecipe, getGPUPromptExtractionParameterValues, type GPUPromptExtractionRecipeProps} from '${IMPORT_PATH}';`,
      '',
      'type Decoder = Pick<GPUPromptExtractionRecipeProps, "cache" | "weights" | "output">;',
      'function extract(',
      '  graph: GPUCommandGraph, decoder: Decoder,',
      "  uploadPrompt: (words: Uint32Array) => GraphDataView<'uint32'>,",
      '  click: readonly [number, number],',
      '  box: readonly [number, number, number, number]',
      ') {',
      '  const words = getGPUPromptExtractionParameterValues(decoder.cache.grid, {',
      '    points: [{coordinates: click, label: 1}], box, threshold: 0',
      '  });',
      '  return addPromptExtractionRecipe(graph, {',
      '    ...decoder, pointCount: 1, hasBox: true, parameters: uploadPrompt(words)',
      '  }).outputs;',
      '}'
    ].join('\n'),
    preview: {
      kind: 'raster',
      caption: 'Move the box and point. Synthetic RGB and illustrative weights.'
    },
    related: ['image-segment-anything', 'tinyclip-prompt-extraction'],
    reference: 'api/gpu-raster/segment-anything',
    maturity: 'experimental'
  },
  {
    id: 'instance-segmentation',
    symbol: 'addInstanceSegmentationRecipe',
    kind: 'recipe',
    importPath: IMPORT_PATH,
    title: 'Tiled instance segmentation',
    summary:
      'Turns point and box prompts across overlapping RGB tiles into scored instance polygons.',
    explanation:
      'Merge matching masks over observed tile overlap and trace each instance to its prompts. The preview uses illustrative MobileSAM weights. Supply a checkpoint for real imagery.',
    dataTypes: {input: ['raster', 'points', 'polygons'], output: ['raster', 'polygons', 'table']},
    useCases: ['model', 'transform'],
    domains: ['remote-sensing'],
    params: [
      makeParam('grid', 'GPURasterMetadata', 'Common area-pixel grid with a native XY affine.', {
        required: true
      }),
      makeParam(
        'tiles',
        'readonly GPUInstanceSegmentationTile[]',
        'Up to four placed RGB tiles with point or box prompts.',
        {
          required: true
        }
      ),
      makeParam('weights', 'MobileSAMWeights', 'Caller-supplied packed MobileSAM groups.', {
        required: true
      }),
      makeParam('parameters', FLOAT, 'Packed live mask logit and overlap IoU thresholds.', {
        required: true
      }),
      makeParam(
        'polygonParameters',
        "GPUParameterBuffer<'float32'>",
        'Separate placement buffer written at declaration.',
        {
          required: true
        }
      ),
      makeParam('pairCapacity', 'number', 'Retained cross-tile edges.', {
        default: 'Number of unordered prompt pairs'
      }),
      makeParam('maximumIterations', 'number', 'Budget of GPU-gated deduplication rounds.', {
        default: '16'
      }),
      makeParam(
        'localOrigin',
        'readonly [number, number]',
        'Native XY origin subtracted from stored polygon positions.',
        {
          default: '[0, 0]'
        }
      )
    ],
    moreRequired: ['output'],
    outputs: [
      makeOutput(
        'outputs',
        'GPUInstanceSegmentationOutput',
        'Caller-owned labels, scored polygons, prompt lineage and status.'
      ),
      makeOutput(
        'status',
        'GPURecipeStatusPort',
        'Named stage certificates, loss and convergence views.'
      ),
      makeOutput(
        'intermediates',
        '{tileLabels, deduplication}',
        'Tile labels and the pre-mosaic mask matching result.'
      ),
      makeOutput(
        'contributors',
        'GPUInstanceSegmentationRecipeResult["contributors"]',
        'Contributors in declaration order.'
      ),
      makeOutput(
        'grid / localOrigin',
        'GPURasterMetadata / readonly [number, number]',
        'Grid and native XY origin used to place vertices.'
      ),
      makeOutput(
        'promptTileOffsets / callerPromptCounts',
        'readonly number[]',
        'Tile ranges and explicit prompt counts for joining source rows.'
      ),
      makeOutput(
        'estimatedCommandNodeCount',
        'number',
        'Upper bound for the declared recipe command count.'
      )
    ],
    example: [
      "import type {GPUCommandGraph} from '@luma.gl/graph/gpu-core';",
      "import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';",
      `import {addInstanceSegmentationRecipe, getGPUInstanceSegmentationParameterValues, GPU_RASTER_MASK_POLYGONS_PARAMETER_LENGTH, type GPUInstanceSegmentationRecipeProps} from '${IMPORT_PATH}';`,
      '',
      'type Inputs = Omit<GPUInstanceSegmentationRecipeProps, "parameters" | "polygonParameters">;',
      'function addInstances(graph: GPUCommandGraph, inputs: Inputs) {',
      '  // inputs carries placed tiles, packed weights and caller-owned destinations.',
      '  const values = getGPUInstanceSegmentationParameterValues({',
      '    maskLogitThreshold: 0, intersectionOverUnionThreshold: 0.5',
      '  });',
      "  const thresholds = new GPUParameterBuffer(graph.device, {id: 'thresholds', format: 'float32', length: values.length, values});",
      '  const polygonParameters = new GPUParameterBuffer(graph.device, {',
      "    id: 'polygon-placement', format: 'float32',",
      '    length: GPU_RASTER_MASK_POLYGONS_PARAMETER_LENGTH',
      '  });',
      '  const result = addInstanceSegmentationRecipe(graph, {',
      "    ...inputs, parameters: thresholds.importToGraph(graph, 'thresholds'), polygonParameters",
      '  });',
      '  return {result, thresholds, polygonParameters};',
      '}'
    ].join('\n'),
    preview: {
      kind: 'raster',
      caption: 'Trace tiled instances to prompts. Uses illustrative MobileSAM weights.'
    },
    related: ['image-segment-anything'],
    reference: 'api/gpu-raster/segment-anything',
    maturity: 'experimental'
  },
  {
    id: 'tinyclip-encoder',
    symbol: 'GPUTinyCLIPEncoder',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'TinyCLIP text and image encoder',
    summary: 'Encodes a token sequence or RGB crop into a shared unit-vector space.',
    explanation:
      'Run one bounded ViT-family tower with caller-supplied float32 weights. The text route pools the end token and the image route pools its class token. The preview shows the two projected rows with illustrative weights.',
    interpretation: {
      summary:
        'The left bars show the projected text row and the right bars show the projected image row.',
      cautions: [
        {
          text: 'Text fits 77 positions and 49,408 vocabulary rows. Images fit 224 pixels per side and 196 patches of up to 32 pixels per side.'
        },
        {
          text: 'The tower supports up to 512 channels, 16 heads, 2,048 hidden channels, 12 blocks and 512 output components.'
        },
        {
          text: 'LayerNorm operands including residual sums stay within half the finite float32 maximum. Crop preparation, trained checkpoint parity and performance remain open.'
        }
      ]
    },
    dataTypes: {input: ['raster', 'terrain', 'table'], output: ['table']},
    useCases: ['model', 'transform'],
    domains: ['remote-sensing'],
    params: [
      makeParam(
        'tower',
        'TinyCLIPTextTower | TinyCLIPImageTower',
        'Text tokens and end position, or model-ready planar RGB pixels.',
        {required: true}
      ),
      makeParam('modelWidth', 'number', 'Model channels, 1–512.', {required: true}),
      makeParam('headCount', 'number', 'Attention heads, 1–16. Must divide modelWidth.', {
        required: true
      }),
      makeParam('hiddenWidth', 'number', 'Hidden feed-forward channels, 1–2,048.', {
        required: true
      }),
      makeParam('embeddingWidth', 'number', 'Common-space width, 1–512.', {required: true}),
      makeParam('parameters', FLOAT, 'One positive, replayable LayerNorm epsilon.', {
        required: true
      }),
      makeParam('blocks', 'readonly TinyCLIPBlockWeights[]', 'One to 12 transformer blocks.', {
        required: true
      }),
      makeParam(
        'projection',
        FLOAT,
        'Bias-free final matrix in modelWidth by embeddingWidth order.',
        {required: true}
      )
    ],
    moreRequired: ['positionEmbedding', 'outputNorm', 'output'],
    outputs: [
      makeOutput(
        'pooledEmbedding',
        FLOAT,
        'Projected pooled row. Diagnostic if execution is incomplete.'
      ),
      makeOutput('embedding', FLOAT, 'L2-normalized common-space row, or zeros on failure.'),
      makeOutput('status.complete', UINT, 'Certifies a finite, nonzero normalized embedding.')
    ],
    example: [
      "import type {GPUCommandGraph, GraphDataView} from '@luma.gl/graph/gpu-core';",
      "import {GPUTinyCLIPEncoder, type GPUTinyCLIPEncoderProps, type TinyCLIPTextTower, type TinyCLIPTokenizer} from '" +
        IMPORT_PATH +
        "';",
      '',
      'function addTextTower(',
      '  graph: GPUCommandGraph, tokenizer: TinyCLIPTokenizer, query: string,',
      '  props: Omit<GPUTinyCLIPEncoderProps, "tower">,',
      '  tower: Omit<TinyCLIPTextTower, "tokenIds" | "endTokenPosition">,',
      "  upload: (words: Uint32Array) => GraphDataView<'uint32'>",
      ') {',
      '  const tokens = tokenizer.tokenize(query);',
      '  graph.add(new GPUTinyCLIPEncoder({...props, tower: {...tower,',
      '    tokenIds: upload(tokens.tokenIds), endTokenPosition: upload(tokens.endTokenPosition)',
      '  }}));',
      '  return {output: props.output, truncated: tokens.truncated};',
      '}'
    ].join('\n'),
    preview: {
      kind: 'histogram',
      caption: 'Text on the left, RGB on the right. Illustrative TinyCLIP weights.'
    },
    related: ['tinyclip-detection-selection', 'tinyclip-prompt-extraction'],
    reference: 'api/gpu-raster/segment-anything',
    maturity: 'experimental'
  },
  {
    id: 'tinyclip-detection-selection',
    symbol: 'GPUTinyCLIPDetectionSelection',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'TinyCLIP detector selection',
    summary:
      'Scores detector crop embeddings against text and retains matching boxes and object IDs.',
    explanation:
      'Compare one text embedding with up to eight unit crop embeddings. Retain boxes in source row order using an inclusive cutoff on the rounded float32 scores. Supply original pixel boxes when detector query IDs are present.',
    interpretation: {
      summary: 'The outlined boxes are the compact prefix that passed the text similarity cutoff.',
      cautions: [
        {
          text: 'The selector supports widths of 1–512, a cutoff in [-1, 1] and zero to eight live rows.'
        },
        {
          text: 'An incomplete detector or invalid crop, query, cutoff or ID can leave partial results. Available matches remain usable, including when detector invalidCount is nonzero.'
        },
        {
          text: 'RF-DETR and D-FINE need the original row-aligned tile-pixel boxes before the affine envelope.'
        }
      ]
    },
    dataTypes: {input: ['table'], output: ['table']},
    useCases: ['index', 'model'],
    domains: ['remote-sensing'],
    params: [
      makeParam('embeddingWidth', 'number', 'Number of components in each unit vector, 1–512.', {
        required: true
      }),
      makeParam(
        'text',
        'Pick<GPUTinyCLIPEncoderOutput, "embedding" | "status">',
        'One text embedding with its completeness certificate.',
        {required: true}
      ),
      makeParam('imageEmbeddings', FLOAT, 'One packed crop vector per allocated detector row.', {
        required: true
      }),
      makeParam('imageComplete', UINT, 'One uint32 encoder certificate per crop.', {
        required: true
      }),
      makeParam(
        'detections',
        'GPUTinyCLIPDetections',
        'One to eight reserved detector boxes and optional live status.',
        {required: true}
      ),
      makeParam(
        'objectIds',
        UINT,
        'One caller identity per detector row. 0xffffffff means missing.',
        {required: true}
      ),
      makeParam('parameters', FLOAT, 'One replayable similarity cutoff in [-1, 1].', {
        required: true
      }),
      makeParam(
        'output',
        'GPUTinyCLIPDetectionSelectionOutput',
        'Dense scores and compact box, row, identity and status destinations.',
        {required: true}
      )
    ],
    outputs: [
      makeOutput(
        'scores',
        FLOAT,
        'Dense rounded similarity by detector row. Inactive or invalid rows are NaN.'
      ),
      makeOutput(
        'boxes',
        'GraphDataView<"float32x4">',
        'Selected tile-pixel boxes, in ascending source row order.'
      ),
      makeOutput('objectRows', UINT, 'Original detector row for each selected box.'),
      makeOutput('objectIds', UINT, 'Caller identity for each selected box.'),
      makeOutput(
        'status',
        'GPUTinyCLIPDetectionSelectionOutput["status"]',
        'Count, required count, overflow and completeness.'
      )
    ],
    example: [
      "import type {GPUCommandGraph, GraphDataView} from '@luma.gl/graph/gpu-core';",
      "import {GPUTinyCLIPDetectionSelection, getGPUTinyCLIPSelectionParameterValues, type GPUTinyCLIPDetectionSelectionProps} from '" +
        IMPORT_PATH +
        "';",
      '',
      'function addTextBoxSelection(',
      '  graph: GPUCommandGraph, props: Omit<GPUTinyCLIPDetectionSelectionProps, "parameters">,',
      "  upload: (words: Float32Array) => GraphDataView<'float32'>",
      ') {',
      '  const parameters = upload(getGPUTinyCLIPSelectionParameterValues(0.3));',
      '  const selection = new GPUTinyCLIPDetectionSelection({...props, parameters});',
      '  graph.add(selection);',
      '  return selection.output;',
      '}'
    ].join('\n'),
    preview: {
      kind: 'classification',
      caption: 'Outlined boxes meet the cutoff for the supplied text vector.'
    },
    related: ['tinyclip-encoder', 'tinyclip-prompt-extraction', 'image-object-detection'],
    reference: 'api/gpu-raster/segment-anything',
    maturity: 'experimental'
  },
  {
    id: 'tinyclip-prompt-extraction',
    symbol: 'addTinyCLIPPromptExtractionRecipe',
    kind: 'recipe',
    importPath: IMPORT_PATH,
    title: 'Text-grounded instance extraction',
    summary: 'Turns text-selected detector boxes into MobileSAM masks and instance polygons.',
    explanation:
      'Supply detector boxes and aligned text and crop embeddings on an area-pixel grid. The recipe retains the original object identities and passes the selected pixel boxes to MobileSAM. Tiles can still use explicit prompts.',
    interpretation: {
      summary:
        'The colored tiles show the masks produced for text-selected boxes in a synthetic scene.',
      cautions: [
        {
          text: 'Up to four tiles, eight total explicit prompt and detector slots, 262,144 grid cells and 64 deduplication rounds.'
        },
        {
          text: 'The recipe needs original tile-pixel boxes and caller-supplied weights. Released-model accuracy and open-vocabulary detection remain open.'
        }
      ]
    },
    dataTypes: {
      input: ['raster', 'terrain', 'points', 'table'],
      output: ['raster', 'terrain', 'polygons', 'table']
    },
    useCases: ['model', 'transform'],
    domains: ['remote-sensing'],
    params: [
      makeParam('grid', 'GPURasterMetadata', 'Common area-pixel grid and its native XY affine.', {
        required: true
      }),
      makeParam(
        'tiles',
        'GPUTinyCLIPPromptExtractionRecipeProps["tiles"]',
        'Up to four RGB tiles with explicit prompts and detector boxes.',
        {required: true}
      ),
      makeParam(
        'grounding',
        'GPUTinyCLIPPromptExtractionRecipeProps["grounding"]',
        'One selection binding or undefined for each tile.',
        {required: true}
      ),
      makeParam('weights', 'MobileSAMWeights', 'Caller-supplied packed MobileSAM groups.', {
        required: true
      }),
      makeParam('parameters', FLOAT, 'Packed mask logit and overlap IoU thresholds.', {
        required: true
      }),
      makeParam(
        'polygonParameters',
        "GPUParameterBuffer<'float32'>",
        'Separate buffer for affine placement parameters.',
        {required: true}
      ),
      makeParam('maximumIterations', 'number', 'GPU-gated deduplication rounds, 1–64.', {
        default: '16'
      }),
      makeParam(
        'output',
        'GPUInstanceSegmentationOutput',
        'Caller-owned labels, polygons, prompt lineage and status.',
        {required: true}
      )
    ],
    outputs: [
      makeOutput(
        'outputs',
        'GPUTinyCLIPPromptExtractionRecipeResult["outputs"]',
        'Labels, polygons, prompt lineage and per-tile selected object rows and IDs.'
      ),
      makeOutput(
        'promptTileOffsets / callerPromptCounts',
        'readonly number[]',
        'Tile offsets and explicit prompt counts for joining the selected rows.'
      ),
      makeOutput('status', 'GPURecipeStatusPort', 'Grounding and segmentation stage certificates.'),
      makeOutput(
        'grid',
        'Readonly<GPURasterMetadata>',
        'Common area-pixel grid and native XY affine.'
      ),
      makeOutput(
        'localOrigin',
        'readonly [number, number]',
        'Add this native XY origin to the stored polygon coordinates.'
      ),
      makeOutput(
        'contributors',
        'GPUTinyCLIPPromptExtractionRecipeResult["contributors"]',
        'Selection and segmentation contributors in declaration order.'
      ),
      makeOutput(
        'intermediates',
        'GPUTinyCLIPPromptExtractionRecipeResult["intermediates"]',
        'Graph-owned tile labels and deduplication evidence.'
      ),
      makeOutput(
        'estimatedCommandNodeCount',
        'number',
        'Upper bound on command nodes for selection and segmentation.'
      )
    ],
    example: [
      "import type {GPUCommandGraph} from '@luma.gl/graph/gpu-core';",
      "import {addTinyCLIPPromptExtractionRecipe, type GPUTinyCLIPPromptExtractionRecipeProps} from '" +
        IMPORT_PATH +
        "';",
      '',
      'function addGroundedInstances(graph: GPUCommandGraph, props: GPUTinyCLIPPromptExtractionRecipeProps) {',
      '  // Declare the TinyCLIP encoders before this recipe or import their results.',
      '  const result = addTinyCLIPPromptExtractionRecipe(graph, props);',
      '  return {selections: result.outputs.selections, lineage: result.outputs.lineage, status: result.status};',
      '}'
    ].join('\n'),
    preview: {
      kind: 'raster',
      caption: 'Text-selected masks with illustrative TinyCLIP and MobileSAM weights.'
    },
    related: ['tinyclip-encoder', 'tinyclip-detection-selection', 'instance-segmentation'],
    reference: 'api/gpu-raster/segment-anything',
    maturity: 'experimental'
  },

  {
    id: 'image-feature-match',
    symbol: 'GPUImageFeatureMatch',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'XFeat image feature matching',
    summary:
      'Finds sparse correspondences between two images and can fit an affine pixel transform.',
    explanation:
      'Use mutual cosine matches between ranked keypoints to register image pairs. The preview uses illustrative weights. Supply real weights for real output.',
    dataTypes: {input: ['raster'], output: ['points', 'table']},
    useCases: ['model', 'transform'],
    domains: ['remote-sensing'],
    params: [
      makeParam('first', 'GPUImageFeatureMatchImage', 'First grid and packed grayscale or RGB.', {
        required: true
      }),
      makeParam('second', 'GPUImageFeatureMatchImage', 'Second grid, sized independently.', {
        required: true
      }),
      makeParam(
        'weights',
        'GPUImageFeatureMatchWeights',
        'Caller-supplied weight shards and layout.',
        {
          required: true
        }
      ),
      makeParam(
        'parameters',
        FLOAT,
        'Packed detectionThreshold, cosineThreshold, inlierRadius and seed.',
        {
          required: true
        }
      ),
      makeParam('channels', 'XFeatChannels', 'Backbone widths matching the supplied weights.', {
        default: 'XFEAT_CHECKPOINT_CHANNELS'
      }),
      makeParam('keypointCount', 'number', 'Ranked feature capacity per image, 1 to 4096.', {
        default: '4096'
      }),
      makeParam(
        'maximumIterations',
        'number',
        'Affine RANSAC iteration budget, from 1 to 256. Supply with output.affine.'
      ),
      makeParam(
        'output',
        'GPUImageFeatureMatchOutput',
        'Caller-owned feature, match and optional affine views.',
        {
          required: true
        }
      )
    ],
    outputs: [
      makeOutput(
        'first',
        'GPUImageFeatureMatchKeypoints',
        'First-image pixel centers, scores and unit descriptors.'
      ),
      makeOutput(
        'second',
        'GPUImageFeatureMatchKeypoints',
        'Second-image pixel centers, scores and unit descriptors.'
      ),
      makeOutput(
        'matches',
        'GPUImageFeatureMatchPairs',
        'Mutual pairs with cosine scores and count and completeness status.'
      ),
      makeOutput(
        'affine',
        'GPUImageFeatureMatchAffine | undefined',
        'Optional six coefficients, consensus count, validity and budget status.'
      )
    ],
    example: [
      "import {createTransientView, type GPUCommandGraph} from '@luma.gl/graph/gpu-core';",
      "import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';",
      `import {GPUImageFeatureMatch, getGPUImageFeatureMatchParameterValues, XFEAT_DESCRIPTOR_DIMENSIONS, type GPUImageFeatureMatchProps} from '${IMPORT_PATH}';`,
      '',
      'type ImagesAndWeights = Pick<GPUImageFeatureMatchProps, "first" | "second" | "weights">;',
      'function addMatches(graph: GPUCommandGraph, source: ImagesAndWeights) {',
      '  const keypointCount = 64;',
      "  const view = <Format extends 'float32' | 'uint32'>(name: string, format: Format, rows: number) =>",
      '    createTransientView(graph, name, format, rows);',
      "  const countStatus = (name: string) => ({count: view(name + '-count', 'uint32', 1),",
      "    requiredCount: view(name + '-required', 'uint32', 1), overflow: view(name + '-overflow', 'uint32', 1)});",
      "  const features = (name: string) => ({coordinates: view(name + '-pixels', 'float32', 2 * keypointCount),",
      "    scores: view(name + '-scores', 'float32', keypointCount), validity: view(name + '-valid', 'uint32', keypointCount),",
      "    descriptors: view(name + '-descriptors', 'float32', XFEAT_DESCRIPTOR_DIMENSIONS * keypointCount),",
      '    status: countStatus(name)});',
      '  const values = getGPUImageFeatureMatchParameterValues({cosineThreshold: 0.9});',
      "  const parameters = new GPUParameterBuffer(graph.device, {id: 'p', format: 'float32', length: values.length});",
      '  parameters.write(values);',
      "  const matches = {leftRows: view('left', 'uint32', keypointCount), rightRows: view('right', 'uint32', keypointCount),",
      "    scores: view('cosine', 'float32', keypointCount), status: {...countStatus('matches'), complete: view('complete', 'uint32', 1)}};",
      '  graph.add(new GPUImageFeatureMatch({...source, keypointCount, parameters: parameters.importToGraph(graph),',
      "    output: {first: features('first'), second: features('second'), matches}}));",
      '  return {matches, parameters};',
      '}'
    ].join('\n'),
    preview: {
      kind: 'raster',
      caption: 'Adjust the thresholds to filter feature links between the two images.'
    },
    related: ['raster-registration', 'raster-optical-flow'],
    reference: 'api/gpu-raster/image-feature-match',
    maturity: 'experimental'
  },
  {
    id: 'image-feature-match-lightglue',
    symbol: 'GPUImageFeatureMatchLightGlue',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'LightGlue image feature matching',
    summary: 'Finds sparse correspondences between two images with ALIKED-n16 and LightGlue.',
    explanation:
      'Adaptive LightGlue matches ALIKED keypoints across native pixel grids. The preview uses illustrative weights. Supply real weights for real output.',
    dataTypes: {input: ['raster'], output: ['points', 'table']},
    useCases: ['model', 'transform'],
    domains: ['remote-sensing'],
    params: [
      makeParam('first', 'GPUImageFeatureMatchImage', 'First grid with grayscale or RGB bands.', {
        required: true
      }),
      makeParam('second', 'GPUImageFeatureMatchImage', 'Second grid with grayscale or RGB bands.', {
        required: true
      }),
      makeParam(
        'weights',
        'GPUImageFeatureMatchLightGlueWeights',
        'Caller-supplied packed model weights.',
        {
          required: true
        }
      ),
      makeParam('parameters', FLOAT, 'Packed detection, match, depth and width thresholds.', {
        required: true
      }),
      makeParam('keypointCount', 'number', 'Retained detection capacity per image.', {
        default: '1024'
      }),
      makeParam('maximumIterations', 'number', 'Transformer layer budget, from 1 to 9.', {
        default: '9'
      }),
      makeParam(
        'output',
        'GPUImageFeatureMatchLightGlueOutput',
        'Caller-owned feature and match views.',
        {
          required: true
        }
      )
    ],
    outputs: [
      makeOutput(
        'first',
        'GPUImageFeatureMatchLightGlueKeypoints',
        'First-image pixel centers, scores, unit descriptors and validity.'
      ),
      makeOutput(
        'second',
        'GPUImageFeatureMatchLightGlueKeypoints',
        'Second-image pixel centers, scores, unit descriptors and validity.'
      ),
      makeOutput(
        'matches',
        "GPUImageFeatureMatchLightGlueOutput['matches']",
        'Mutual pair indices, confidences, counts and layer status.'
      )
    ],
    example: [
      "import type {GPUCommandGraph} from '@luma.gl/graph/gpu-core';",
      "import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';",
      `import {GPUImageFeatureMatchLightGlue, getGPUImageFeatureMatchLightGlueParameterValues, type GPUImageFeatureMatchLightGlueProps} from '${IMPORT_PATH}';`,
      '',
      'function addMatches(graph: GPUCommandGraph, ports: Omit<GPUImageFeatureMatchLightGlueProps, "parameters">) {',
      '  const values = getGPUImageFeatureMatchLightGlueParameterValues({matchThreshold: 0.1});',
      "  const thresholds = new GPUParameterBuffer(graph.device, {id: 'lightglue-thresholds', format: 'float32', length: values.length});",
      '  thresholds.write(values);',
      '  graph.add(new GPUImageFeatureMatchLightGlue({...ports, parameters: thresholds.importToGraph(graph)}));',
      '  return {matches: ports.output.matches, thresholds};',
      '}'
    ].join('\n'),
    preview: {
      kind: 'raster',
      caption: 'Filter the detected keypoints and their mutual match links.',
      seed: 1106
    },
    related: ['image-feature-match', 'raster-registration', 'raster-optical-flow'],
    reference: 'api/gpu-raster/image-feature-match',
    maturity: 'experimental'
  },
  {
    id: 'depth-odometry',
    symbol: 'GPUDepthOdometry',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Depth-assisted frame odometry',
    summary: 'Fits a rigid camera pose from matched pixels and aligned depth in two frames.',
    explanation:
      'Use supplied match row IDs, camera intrinsics and paired axial depth in common units. Compose the relative transforms into a world-to-camera path and compare it with an optional known pose.',
    interpretation: {
      summary:
        'Read relative pose, path pose and optional known-pose drift with their own validity flags.',
      cautions: [
        {
          text: 'Each image axis, keypoint list and match capacity is capped at 4096. Each full-size depth band or mask needs a 64 MiB binding.'
        },
        {
          text: 'Each fit and the final support need at least four pairs, a normalized covariance determinant above 1e-5 / (2√2), and a mean Frobenius norm of at least 10⁻¹⁶ in squared depth units.'
        },
        {
          text: 'The fit withholds planar or poorly conditioned support. Outliers can defeat the single trim and refit.'
        },
        {
          text: 'Depth and lifted coordinates are bounded by 10⁸. Path translation components are bounded by 10¹² in depth units.'
        },
        {
          text: 'Path composition accepts proper rotations within a Gram-matrix tolerance of 0.001 and corrects them to float32 precision.'
        }
      ]
    },
    dataTypes: {input: ['raster', 'points', 'table'], output: ['table']},
    useCases: ['measure', 'transform'],
    domains: ['remote-sensing'],
    params: [
      makeParam('first', 'GPUDepthOdometryFrame', 'First grid, pixel coordinates and axial Z.', {
        required: true
      }),
      makeParam('second', 'GPUDepthOdometryFrame', 'Second grid, pixel coordinates and axial Z.', {
        required: true
      }),
      makeParam(
        'matches',
        'GPUDepthOdometryMatches',
        'Pair row IDs, live count and optional loss evidence.',
        {
          required: true
        }
      ),
      makeParam(
        'parameters',
        FLOAT,
        'Nine words for both cameras’ intrinsics and the 3D inlier radius.',
        {
          required: true
        }
      ),
      makeParam(
        'previousPose',
        'GPUDepthOdometryPose',
        'Path origin to first camera, with a validity flag.'
      ),
      makeParam(
        'knownPose',
        FLOAT,
        'Known path origin to second camera. Supply with drift output.'
      ),
      makeParam(
        'spatialContext',
        'GPUSpatialContext',
        'Local Euclidean camera coordinates with optional linear units.'
      ),
      makeParam(
        'output',
        'GPUDepthOdometryOutput',
        'Caller-owned pose, validity, inlier, drift and status views.',
        {
          required: true
        }
      )
    ],
    outputs: [
      makeOutput(
        'relativeTransform',
        FLOAT,
        'Row-major 3 × 4 transform mapping first-camera points into the second.'
      ),
      makeOutput('validity', UINT, 'One when the relative fit is usable.'),
      makeOutput('inlierCount', UINT, 'Final inlier count against the published relative fit.'),
      makeOutput('path', 'GPUDepthOdometryPose', 'Path origin to second camera, with validity.'),
      makeOutput(
        'drift',
        'GPUDepthOdometryOutput["drift"]',
        'Optional position and orientation errors in depth units and radians.'
      ),
      makeOutput(
        'status',
        'GPUDepthOdometryOutput["status"]',
        'Completeness, invalid count, input loss and approximation.'
      )
    ],
    example: [
      "import type {GPUCommandGraph} from '@luma.gl/graph/gpu-core';",
      "import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';",
      `import {GPUDepthOdometry, getGPUDepthOdometryParameterValues, type GPUDepthOdometryProps, type GPUDepthOdometryParameters} from '${IMPORT_PATH}';`,
      '',
      'function addOdometry(',
      '  graph: GPUCommandGraph,',
      '  inputs: Omit<GPUDepthOdometryProps, "parameters">,',
      '  camera: GPUDepthOdometryParameters',
      ') {',
      '  const values = getGPUDepthOdometryParameterValues(camera);',
      '  const parameters = new GPUParameterBuffer(graph.device, {',
      '    id: (inputs.id ?? "depth-odometry") + "-parameters",',
      '    format: "float32", length: values.length, values',
      '  });',
      '  graph.add(new GPUDepthOdometry({...inputs, parameters: parameters.importToGraph(graph)}));',
      '  return parameters;',
      '}'
    ].join('\n'),
    preview: {
      kind: 'affine-transform',
      caption: 'Synthetic camera pose in the image plane. Amber is known, blue is estimated.'
    },
    related: ['image-feature-match', 'pointcloud-icp'],
    reference: 'api/gpu-raster/depth-odometry',
    maturity: 'experimental'
  },
  {
    id: 'keyframe-selection',
    symbol: 'GPUKeyframeSelection',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Camera keyframe selection',
    summary: 'Selects keyframes from supplied camera poses and tracked pixel observations.',
    explanation:
      'Compare usable frames with the last keyframe by overlap, track survival and rotation-compensated angular parallax. Each clip uses fixed intrinsics and supports 1–64 frames, 1–256 tracks and up to 262,144 match rows. Quantized parallax can change decisions near the threshold.',
    interpretation: {
      summary:
        'Use the published frame IDs to index the original clip and the flags to read matches in source order.',
      cautions: [
        {
          text: 'Completeness requires a usable full clip, sufficient capacity and explicit upstream certificates.'
        }
      ]
    },
    dataTypes: {input: ['trajectories', 'table'], output: ['trajectories', 'table']},
    useCases: ['detect-change', 'measure'],
    domains: ['remote-sensing'],
    params: [
      makeParam(
        'frameCount',
        'number',
        '1–64 frames. maximumIterations is 0–frameCount and defaults to the full clip.',
        {required: true}
      ),
      makeParam('trackCount', 'number', 'Number of stable track rows, from 1 to 256.', {
        required: true
      }),
      makeParam('poses', FLOAT, 'Twelve row-major float32 words per rigid camera pose.', {
        required: true
      }),
      makeParam(
        'extrinsicDirection',
        '"world-to-camera" | "camera-to-world"',
        'Direction of the pose matrices.',
        {
          default: 'world-to-camera'
        }
      ),
      makeParam(
        'positions',
        FLOAT,
        'Track-major undistorted x, y observations in integer-centered pixels.',
        {
          required: true
        }
      ),
      makeParam('mask', UINT, 'One usable-observation flag per track and frame.', {required: true}),
      makeParam('parameters', FLOAT, 'Seven float32 calibration and selection settings.', {
        required: true
      }),
      makeParam(
        'matches',
        'GPUKeyframeSelectionMatches',
        'Owning frame per source match row, with optional upstream status.'
      )
    ],
    outputs: [
      makeOutput(
        'ids',
        UINT,
        'Chronological source frame rows. Capacity ranges from 1 to frameCount.'
      ),
      makeOutput('poses', FLOAT, 'The twelve original float32 pose words per published keyframe.'),
      makeOutput(
        'matches.validity',
        UINT,
        'One flag per source match row, set when its owning frame is published.'
      ),
      makeOutput(
        'status',
        'GPUKeyframeSelectionStatus',
        'Counts, budget, completeness and angular approximation.'
      )
    ],
    example: makeExample({
      symbols: [
        'getGPUKeyframeSelectionParameterValues',
        'GPUKeyframeSelection',
        'KEYFRAME_POSE_WORD_COUNT'
      ],
      setup: [
        'const frameCount = 8, trackCount = 5, capacity = 8;',
        'const scalar = (id: string) => view(id, "uint32", 1);',
        '// Populate the source pose, position and mask views before submitting.',
        "const poses = view('poses', 'float32', frameCount * KEYFRAME_POSE_WORD_COUNT);",
        "const positions = view('positions', 'float32', trackCount * frameCount * 2);",
        "const mask = view('mask', 'uint32', trackCount * frameCount);",
        "const status = {count: scalar('count'), requiredCount: scalar('required-count'), overflow: scalar('overflow'), invalidCount: scalar('invalid-count'), iterationCount: scalar('iterations'), iterationLimitReached: scalar('limit-reached'), complete: scalar('complete'), approximation: scalar('approximation')};"
      ],
      parameters:
        'getGPUKeyframeSelectionParameterValues({focalLengthX: 8, focalLengthY: 12, principalPointX: 20, principalPointY: 24, minimumOverlap: 0.45, minimumParallax: 0.1, minimumTrackSurvival: 0.75})',
      constructorSymbol: 'GPUKeyframeSelection',
      props: [
        'frameCount, trackCount, poses, positions, mask,',
        "output: {ids: view('ids', 'uint32', capacity), poses: view('retained-poses', 'float32', capacity * KEYFRAME_POSE_WORD_COUNT), status}"
      ]
    }),
    preview: {
      kind: 'trajectories',
      caption: 'Dots above show visible tracks. Bright dots below mark retained keyframes.'
    },
    related: ['image-feature-match', 'video-point-tracking'],
    reference: 'api/gpu-raster/image-feature-match',
    maturity: 'experimental'
  },
  {
    id: 'image-geometry-estimate',
    symbol: 'GPUImageGeometryEstimate',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'MoGe-2 metric image geometry',
    summary:
      'Estimates metric depth, 3D points, normals and camera field of view from one RGB image.',
    explanation:
      'Use the pixel-aligned geometry to lift an image into a local camera frame. The preview uses illustrative weights. Supply real weights for real output.',
    dataTypes: {input: ['raster'], output: ['raster', 'points', 'table']},
    useCases: ['measure', 'model'],
    domains: ['remote-sensing'],
    params: [
      makeParam('device', 'Device', 'WebGPU device of the target graph.', {required: true}),
      makeParam('grid', 'Pick<GPURasterMetadata, "width" | "height">', 'Original image size.', {
        required: true
      }),
      makeParam('image', 'GPUImageGeometryEstimateImage', 'Three planar RGB bands in [0, 1].', {
        required: true
      }),
      makeParam(
        'weights',
        'GPUImageGeometryEstimateProps["weights"]',
        'Packed checkpoint shards and their tensor layout.',
        {required: true}
      ),
      makeParam('output', 'GPUImageGeometryEstimateOutput', 'Caller-owned geometry and status.', {
        required: true
      }),
      makeParam('tokenBudget', 'number', 'Target encoder patch count, 1 to 3600.', {
        default: '1200'
      }),
      makeParam('maximumIterations', 'number', 'Camera refinement budget, 0 to 64.', {
        default: '28'
      }),
      makeParam('model', 'ImageGeometryModel', 'Architecture matching the supplied weights.', {
        default: 'IMAGE_GEOMETRY_SMALL_MODEL'
      })
    ],
    outputs: [
      makeOutput('pointMap', 'GraphDataView<"float32x3">', 'Metric camera-space XYZ per pixel.'),
      makeOutput('depth', FLOAT, 'Metric Z per pixel.'),
      makeOutput(
        'normals',
        'GraphDataView<"float32x3">',
        'Unit camera-space normal for each valid pixel, zero otherwise.'
      ),
      makeOutput(
        'validity',
        UINT,
        'One for each usable pixel whose learned normal has length at least 1e-12.'
      ),
      makeOutput('fieldOfView', POINTS, 'Horizontal and vertical camera angles in degrees.'),
      makeOutput(
        'cameraBoundary',
        UINT,
        'One when the camera search settles at a domain endpoint.'
      ),
      makeOutput('status', 'GPUImageGeometryEstimateStatus', 'Completeness and camera fit status.')
    ],
    example: [
      "import {createTransientView, type GPUCommandGraph} from '@luma.gl/graph/gpu-core';",
      `import {GPUImageGeometryEstimate, type GPUImageGeometryEstimateProps} from '${IMPORT_PATH}';`,
      '',
      '// Pass RGB bands and shards packed with getImageGeometryWeightLayout().',
      'type Source = Pick<GPUImageGeometryEstimateProps, "grid" | "image" | "weights">;',
      'function addImageGeometry(graph: GPUCommandGraph, source: Source) {',
      '  const pixels = source.grid.width * source.grid.height;',
      "  const view = <Format extends 'float32' | 'float32x2' | 'float32x3' | 'uint32'>(id: string, format: Format, length = 1) =>",
      '    createTransientView(graph, id, format, length);',
      "  const status = (id: string) => view(id, 'uint32');",
      '  const output = {',
      "    pointMap: view('xyz', 'float32x3', pixels), depth: view('depth', 'float32', pixels),",
      "    normals: view('normals', 'float32x3', pixels), validity: view('validity', 'uint32', pixels),",
      "    fieldOfView: view('fov', 'float32x2'), cameraBoundary: status('camera-boundary'),",
      "    status: {complete: status('complete'), approximation: status('approximation'),",
      "      converged: status('converged'), iterationCount: status('rounds'),",
      "      iterationLimitReached: status('iteration-limit')}",
      '  };',
      '  graph.add(new GPUImageGeometryEstimate({...source, device: graph.device, output}));',
      '  return output;',
      '}'
    ].join('\n'),
    preview: {kind: 'raster', seed: 127, caption: 'Estimated depth. Hover to probe a pixel.'},
    related: ['monocular-depth', 'image-feature-match'],
    reference: 'api/gpu-raster/image-geometry',
    maturity: 'experimental'
  },
  {
    id: 'image-height-surface',
    symbol: 'GPUImageHeightSurface',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Image height above ground',
    summary: 'Maps canopy or building height from a nadir prediction or posed oblique depth.',
    explanation:
      'Supply a height regression band for nadir imagery or project oblique depth onto a metre DEM in the camera datum. Relative inverse depth needs a positive fit from 2–32 supplied controls or optional discovery using caller-provided ground eligibility and confidence. Oblique output keeps cell maxima and leaves gaps without usable rays or terrain.',
    dataTypes: {input: ['raster', 'table'], output: ['raster', 'table']},
    useCases: ['transform'],
    domains: ['remote-sensing'],
    params: [
      makeParam('mode', '"nadir" | "oblique"', 'Nadir prediction or oblique depth.', {
        required: true
      }),
      makeParam('grid', 'GPURasterMetadata', 'Output grid shared by the DEM or nadir head.', {
        required: true
      }),
      makeParam(
        'prediction',
        'Extract<GPUImageHeightSurfaceProps, {mode: "nadir"}>["prediction"]',
        'Required in nadir mode. Georeferenced height-head scores.'
      ),
      makeParam(
        'terrain',
        'Extract<GPUImageHeightSurfaceProps, {mode: "oblique"}>["terrain"]',
        'Required in oblique mode. Bare-earth DEM in camera-datum metres.'
      ),
      makeParam(
        'depth',
        'Extract<GPUImageHeightSurfaceProps, {mode: "oblique"}>["depth"]',
        'Oblique camera depth or relative predictions shaped by imageGrid.'
      ),
      makeParam(
        'depthKind',
        '"metric-z" | "relative-inverse-z"',
        'Required in oblique mode. Defines the camera depth encoding.'
      ),
      makeParam('parameters', FLOAT, 'Required in oblique mode. Packed camera and inverse affine.'),
      makeParam(
        'groundControls',
        'GPUImageHeightSurfaceGroundControlProps',
        'Discover controls in 3–32 DEM tiles. Publishes tile pairs and unresolved count.'
      )
    ],
    outputs: [
      makeOutput('heights', FLOAT, 'Height in metres above ground, or NaN for nodata.'),
      makeOutput('validity', UINT, 'One per usable cell, including valid zero height.'),
      makeOutput(
        'status',
        'GPUImageHeightSurfaceOutput["status"]',
        'Frame completion and oblique approximation flags.'
      )
    ],
    example: [
      "import type {GPUCommandGraph} from '@luma.gl/graph/gpu-core';",
      `import {GPUImageHeightSurface, type GPUImageHeightSurfaceProps} from '${IMPORT_PATH}';`,
      '',
      'type Nadir = Extract<GPUImageHeightSurfaceProps, {mode: "nadir"}>;',
      'export function addNadirHeightSurface(',
      '  graph: GPUCommandGraph,',
      '  grid: Nadir["grid"],',
      '  prediction: Nadir["prediction"],',
      '  output: Nadir["output"]',
      ') {',
      '  graph.add(new GPUImageHeightSurface({mode: "nadir", grid, prediction, output}));',
      '}'
    ].join('\n'),
    preview: {
      kind: 'raster',
      seed: 117,
      caption: 'Nadir heights from synthetic features and illustrative regression weights.'
    },
    related: ['monocular-depth', 'image-geometry-estimate', 'raster-embedding-linear-probe'],
    reference: 'api/gpu-raster/image-geometry',
    maturity: 'experimental'
  },
  {
    id: 'raster-spatial-super-resolution',
    symbol: 'GPURasterSpatialSuperResolution',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Raster spatial super-resolution',
    summary: 'Refines a raster 3× with a bounded residual and preserves every source word.',
    explanation:
      'Refine one packed float32 band in physical units on an affine area or point grid. The fixed 3× bilinear baseline uses eight signed, zero-or-normal float32 gains in [-1, 1] and a nonnegative, zero-or-normal residual cap. Usable inserted cells are synthesized, and a co-registered fine band can supply an error report with 1–64 cells per tile side.',
    dataTypes: {input: ['raster', 'terrain'], output: ['raster', 'terrain', 'table']},
    useCases: ['transform'],
    domains: ['remote-sensing'],
    params: [
      makeParam(
        'grid',
        'GPURasterMetadata',
        'Area or point grid with finite nonzero input and refined determinants.',
        {required: true}
      ),
      makeParam(
        'source',
        'GPURasterSpatialSuperResolutionProps["source"]',
        'Packed band in physical units with optional validity and raw nodata.',
        {required: true}
      ),
      makeParam(
        'parameters',
        FLOAT,
        'Eight phase gains and an absolute correction cap in source units.',
        {required: true}
      ),
      makeParam(
        'reference',
        'GPURasterSpatialSuperResolutionProps["reference"]',
        'Fine-grid band and separate parameters and destinations for the error report.'
      )
    ],
    outputs: [
      makeOutput(
        'values',
        FLOAT,
        'At most 4,294,967,232 fine cells before device limits. Anchor words are exact.'
      ),
      makeOutput('validity', UINT, 'One for each usable fine cell.'),
      makeOutput(
        'synthesized',
        UINT,
        'One for usable inserted cells, including bilinear-only values.'
      ),
      makeOutput(
        'status',
        'GPURasterSpatialSuperResolutionOutput["status"]',
        'One-row completeness and approximation flags.'
      )
    ],
    example: [
      "import {createTransientView, type GPUCommandGraph} from '@luma.gl/graph/gpu-core';",
      "import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';",
      `import {GPURasterSpatialSuperResolution, getGPURasterSpatialSuperResolutionGrid, getGPURasterSpatialSuperResolutionParameterValues, type GPURasterSpatialSuperResolutionProps} from '${IMPORT_PATH}';`,
      '',
      'type Inputs = Pick<GPURasterSpatialSuperResolutionProps, "grid" | "source">;',
      'export function addRefinement(graph: GPUCommandGraph, inputs: Inputs) {',
      '  const grid = getGPURasterSpatialSuperResolutionGrid(inputs.grid);',
      '  const cells = grid.width * grid.height;',
      '  const flags = (id: string, length = 1) => createTransientView(graph, id, "uint32", length);',
      '  const words = getGPURasterSpatialSuperResolutionParameterValues({',
      '    coefficients: Array(8).fill(-0.5), maximumAbsoluteResidual: 0.5',
      '  });',
      "  const parameters = new GPUParameterBuffer(graph.device, {id: 'refinement', format: 'float32', length: words.length});",
      '  parameters.write(words);',
      '  const contributor = new GPURasterSpatialSuperResolution({',
      '    ...inputs, parameters: parameters.importToGraph(graph),',
      '    output: {',
      '      values: createTransientView(graph, "refined", "float32", cells),',
      '      validity: flags("validity", cells), synthesized: flags("synthesized", cells),',
      '      status: {complete: flags("complete"), approximation: flags("approximation")}',
      '    }',
      '  });',
      '  graph.add(contributor);',
      '  return {grid: contributor.outputGrid, band: contributor.outputBand, parameters};',
      '}'
    ].join('\n'),
    preview: {
      kind: 'raster',
      seed: 117,
      caption: 'Synthetic ramp with impulses. Move the pointer to adjust gains and the cap.'
    },
    related: ['raster-sampling', 'representation-error', 'raster-pansharpen'],
    reference: 'api/gpu-raster/image-geometry',
    maturity: 'experimental'
  },

  {
    id: 'image-dense-features',
    symbol: 'GPUImageDenseFeatures',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'DINOv3 dense image features',
    summary: 'Encodes an RGB image into patch embeddings and optional pixel embeddings.',
    explanation:
      'Use dense embeddings to compare or cluster image patches. The preview uses illustrative weights. Supply real weights for real output.',
    dataTypes: {input: ['raster'], output: ['raster', 'table']},
    useCases: ['model', 'classify'],
    domains: ['remote-sensing'],
    params: [
      makeParam('device', 'Device', 'WebGPU device of the target graph.', {required: true}),
      makeParam(
        'grid',
        'Pick<GPURasterMetadata, "width" | "height">',
        'Patch-divisible image size.',
        {
          required: true
        }
      ),
      makeParam('image', 'GPUImageDenseFeaturesImage', 'Three planar RGB bands in [0, 1].', {
        required: true
      }),
      makeParam(
        'weights',
        'GPUImageDenseFeaturesWeights',
        'Packed weight shards and tensor layout.',
        {
          required: true
        }
      ),
      makeParam('output', 'GPUImageDenseFeaturesOutput', 'Caller-owned features and status.', {
        required: true
      }),
      makeParam('maximumInputSize', 'number', 'Maximum width or height in pixels.', {
        default: '512'
      }),
      makeParam(
        'model',
        'ImageDenseFeaturesModel',
        'Topology, including patch size and block count.',
        {
          default: 'IMAGE_DENSE_FEATURES_SMALL_MODEL'
        }
      )
    ],
    outputs: [
      makeOutput('patchEmbeddings', FLOAT, 'Channel-contiguous embeddings in patch row order.'),
      makeOutput('patchValidity', UINT, 'Optional validity word per patch.'),
      makeOutput('pixelEmbeddings', FLOAT, 'Optional embeddings interpolated from patch centers.'),
      makeOutput('pixelValidity', UINT, 'Optional validity word per pixel.'),
      makeOutput('status.complete', UINT, 'One when all RGB and published features are valid.')
    ],
    example: [
      "import {createTransientView, type GPUCommandGraph} from '@luma.gl/graph/gpu-core';",
      `import {GPUImageDenseFeatures, IMAGE_DENSE_FEATURES_SMALL_MODEL, type GPUImageDenseFeaturesProps} from '${IMPORT_PATH}';`,
      '',
      '// Pass RGB bands and weights packed for the default model.',
      'type Source = Pick<GPUImageDenseFeaturesProps, "grid" | "image" | "weights">;',
      'function addDenseFeatures(graph: GPUCommandGraph, source: Source) {',
      '  const {patchSize, embeddingWidth} = IMAGE_DENSE_FEATURES_SMALL_MODEL;',
      '  const patchCount = (source.grid.width / patchSize) * (source.grid.height / patchSize);',
      '  const output = {',
      "    patchEmbeddings: createTransientView(graph, 'features', 'float32', patchCount * embeddingWidth),",
      "    patchValidity: createTransientView(graph, 'validity', 'uint32', patchCount),",
      "    status: {complete: createTransientView(graph, 'complete', 'uint32', 1)}",
      '  };',
      '  graph.add(new GPUImageDenseFeatures({...source, device: graph.device, output}));',
      '  return output;',
      '}'
    ].join('\n'),
    preview: {
      kind: 'raster',
      seed: 151,
      caption: 'First feature channel. Hover to inspect a patch.'
    },
    related: ['raster-embedding-projection', 'raster-embedding-similarity'],
    reference: 'api/gpu-raster/image-dense-features',
    maturity: 'experimental'
  },
  {
    id: 'image-object-detection',
    symbol: 'GPUImageObjectDetection',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'RF-DETR object detection',
    summary: 'Detects objects in one RGB raster tile and returns scored planar bounding boxes.',
    explanation:
      'Run Nano on a 384 × 384 tile or Small on a 512 × 512 tile with caller-supplied weights. The live preview uses illustrative weights on synthetic RGB. Real-checkpoint parity remains unverified.',
    interpretation: {
      summary: 'Hover over a box to read its checkpoint class column and score.',
      cautions: [
        {
          text: 'The model selects the top 300 query and class pairs before clipping and filtering.'
        },
        {text: 'Capacity can truncate the live rows. Check count, requiredCount and complete.'}
      ]
    },
    dataTypes: {input: ['raster'], output: ['table']},
    useCases: ['model', 'classify'],
    domains: ['remote-sensing'],
    params: [
      makeParam('device', 'Device', 'WebGPU device of the target graph.', {required: true}),
      makeParam('grid', 'GPURasterMetadata', 'Native-size planar tile with its pixel affine.', {
        required: true
      }),
      makeParam('image', 'GPUImageDenseFeaturesImage', 'Three RGB float32 bands in [0, 1].', {
        required: true
      }),
      makeParam('weights', 'GPUImageObjectDetectionProps["weights"]', 'Ordered float32 shards.', {
        required: true
      }),
      makeParam('parameters', FLOAT, 'Packed scoreThreshold and affine for the frame.', {
        required: true
      }),
      makeParam(
        'output',
        'GPUImageObjectDetectionOutput',
        'Detection views with 1–300 rows and status.',
        {required: true}
      ),
      makeParam('model', 'ImageObjectDetectionModel', 'The Nano or Small preset.', {
        default: "'nano'"
      }),
      makeParam('classCount', 'number', 'Checkpoint logit columns, from 1 to 256.', {
        default: '91'
      })
    ],
    outputs: [
      makeOutput('boxes', 'GraphDataView<"float32x4">', 'Clipped planar XYXY boxes.'),
      makeOutput('scores', FLOAT, 'Descending sigmoid scores, above scoreThreshold.'),
      makeOutput('classIds', UINT, 'Checkpoint logit column IDs.'),
      makeOutput('queryIds', UINT, 'Zero-based decoder query IDs.'),
      makeOutput(
        'status',
        '{count, requiredCount, overflow, complete, invalidCount}',
        'Live and required rows, capacity overflow, completeness and invalid queries.'
      )
    ],
    example: [
      "import {createTransientView, type GPUCommandGraph} from '@luma.gl/graph/gpu-core';",
      `import {GPUImageObjectDetection, type GPUImageObjectDetectionProps} from '${IMPORT_PATH}';`,
      '',
      'type Source = Omit<GPUImageObjectDetectionProps, "device" | "output">;',
      '// Supply planar RGB, packed checkpoint shards and the current frame parameters.',
      'function addDetections(graph: GPUCommandGraph, source: Source, outputCapacity = 300) {',
      "  const word = (id: string) => createTransientView(graph, id, 'uint32', 1);",
      '  const output = {',
      "    boxes: createTransientView(graph, 'boxes', 'float32x4', outputCapacity),",
      "    scores: createTransientView(graph, 'scores', 'float32', outputCapacity),",
      "    classIds: createTransientView(graph, 'classes', 'uint32', outputCapacity),",
      "    queryIds: createTransientView(graph, 'queries', 'uint32', outputCapacity),",
      '    status: {',
      "      count: word('count'), requiredCount: word('required-count'),",
      "      overflow: word('overflow'), complete: word('complete'), invalidCount: word('invalid-count')",
      '    }',
      '  };',
      '  graph.add(new GPUImageObjectDetection({...source, device: graph.device, output}));',
      '  return output;',
      '}'
    ].join('\n'),
    preview: {
      kind: 'raster',
      seed: 152,
      caption: 'Illustrative RF-DETR weights. Hover over a GPU detection box.'
    },
    related: ['image-dense-features', 'instance-deduplication'],
    reference: 'api/gpu-raster/image-dense-features',
    maturity: 'experimental'
  },
  {
    id: 'dfine-object-detection-head',
    symbol: 'GPUDFineObjectDetectionHead',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'D-FINE object detection head',
    summary: 'Refines D-FINE decoder outputs into ranked planar detection boxes.',
    explanation:
      'Supply three decoder outputs, normalized encoder references and float32 head weights for one 640 × 640 tile. Choose Nano (128 channels) or Small (256 channels) for 300 queries and 33 bins per side. The preview uses synthetic tensors and illustrative weights.',
    interpretation: {
      summary:
        'Hover over a colored detection box to read its class and score. Muted outlines show the input references.',
      cautions: [
        {text: 'The head selects the top 300 query and class pairs before clipping and filtering.'},
        {
          text: 'Use 1–256 classes (default 80) and 1–300 output rows. Check count, requiredCount and complete.'
        },
        {
          text: 'Each weight shard is capped at 4 MiB with 256-byte tensor starts. The largest scratch binding is at most 512 KiB. WebGPU device limits apply.'
        },
        {text: 'Released-checkpoint comparisons and performance measurements remain open.'}
      ]
    },
    dataTypes: {input: ['table'], output: ['table']},
    useCases: ['model', 'classify'],
    domains: ['remote-sensing'],
    params: [
      makeParam('device', 'Device', 'WebGPU device of the target graph.', {required: true}),
      makeParam('grid', 'GPURasterMetadata', '640 × 640 model tile with its planar pixel affine.', {
        required: true
      }),
      makeParam('model', 'DFineObjectDetectionHeadModel', 'Select Nano or Small explicitly.', {
        required: true
      }),
      makeParam(
        'decoderQueries',
        'readonly GraphDataView<"float32">[]',
        'Three packed decoder outputs in layer order.',
        {required: true}
      ),
      makeParam(
        'referenceBoxes',
        FLOAT,
        'Packed 300 × 4 normalized encoder references in query order.',
        {
          required: true
        }
      ),
      makeParam(
        'weights',
        'GPUDFineObjectDetectionHeadProps["weights"]',
        'Ordered weight shards from getDFineObjectDetectionHeadWeightLayout.',
        {required: true}
      ),
      makeParam('parameters', FLOAT, 'Packed scoreThreshold and pixel affine for the frame.', {
        required: true
      }),
      makeParam(
        'output',
        'GPUDFineObjectDetectionHeadOutput',
        'Detection views with 1–300 rows and status.',
        {
          required: true
        }
      )
    ],
    outputs: [
      makeOutput(
        'boxes',
        'GraphDataView<"float32x4">',
        'Clipped planar XYXY boxes in the native grid frame.'
      ),
      makeOutput('scores', FLOAT, 'Descending sigmoid scores above scoreThreshold.'),
      makeOutput('classIds', UINT, 'Zero-based class columns.'),
      makeOutput('queryIds', UINT, 'Zero-based decoder query IDs.'),
      makeOutput(
        'status',
        '{count, requiredCount, overflow, complete, invalidCount}',
        'Live and required rows, capacity overflow, completeness and invalid queries.'
      )
    ],
    example: [
      "import {createTransientView, type GPUCommandGraph} from '@luma.gl/graph/gpu-core';",
      `import {GPUDFineObjectDetectionHead, type GPUDFineObjectDetectionHeadProps} from '${IMPORT_PATH}';`,
      '',
      'type Source = Omit<GPUDFineObjectDetectionHeadProps, "device" | "output">;',
      '// Supply the model, tile grid, decoder outputs, references, weights and frame parameters.',
      'function addDetections(graph: GPUCommandGraph, source: Source, outputCapacity = 300) {',
      "  const word = (id: string) => createTransientView(graph, id, 'uint32', 1);",
      '  const output = {',
      "    boxes: createTransientView(graph, 'boxes', 'float32x4', outputCapacity),",
      "    scores: createTransientView(graph, 'scores', 'float32', outputCapacity),",
      "    classIds: createTransientView(graph, 'classes', 'uint32', outputCapacity),",
      "    queryIds: createTransientView(graph, 'queries', 'uint32', outputCapacity),",
      '    status: {',
      "      count: word('count'), requiredCount: word('required-count'),",
      "      overflow: word('overflow'), complete: word('complete'), invalidCount: word('invalid-count')",
      '    }',
      '  };',
      '  graph.add(new GPUDFineObjectDetectionHead({...source, device: graph.device, output}));',
      '  return output;',
      '}'
    ].join('\n'),
    preview: {
      kind: 'raster',
      seed: 156,
      caption: 'Illustrative D-FINE weights. Hover over a GPU detection box.'
    },
    related: ['image-object-detection', 'instance-deduplication'],
    reference: 'api/gpu-raster/image-dense-features',
    maturity: 'experimental'
  },

  {
    id: 'model-tensor',
    symbol: 'GPUModelTensorInput',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Raster model tensor I/O',
    summary:
      'Prepares georeferenced raster bands for dense models and restores predictions to the source grid.',
    explanation:
      'Select and normalize named bands into a padded tensor with a validity mask. Pass the model prediction to `GPUModelTensorOutput` to crop and resample it onto the source grid.',
    interpretation: {
      summary: 'Swipe between the red input band and a restored stride-two filter result.',
      cautions: [
        {
          text: 'The preview uses deterministic illustrative weights. Batch size is one, and float16 requires shader-f16.'
        },
        {
          text: 'Extreme float32 calibration or centering can overflow before normalization and invalidate a sample.'
        }
      ]
    },
    dataTypes: {input: ['raster'], output: ['table']},
    useCases: ['model', 'transform'],
    domains: ['remote-sensing'],
    params: [
      makeParam('device', 'Device', 'Device used for shader features and memory limits.', {
        required: true
      }),
      makeParam(
        'model',
        'GPUModelCapability',
        'Tensor schemas, weight format and memory estimate.',
        {
          required: true
        }
      ),
      makeParam(
        'sourceGrid',
        'GPURasterMetadata',
        'Source dimensions, CRS and authoritative affine.',
        {
          required: true
        }
      ),
      makeParam('bands', 'readonly GPURasterBand[]', 'Named raster bands on the source grid.', {
        required: true
      }),
      makeParam(
        'modelSize',
        'GPUModelTensorSize',
        'Unpadded model size. Defaults to source dimensions.'
      ),
      makeParam('method', "'nearest' | 'bilinear'", 'Half-pixel resampling method.', {
        default: "'bilinear'"
      }),
      makeParam('fillValue', 'number', 'Finite replacement in normalized units.', {default: '0'}),
      makeParam(
        'parameters',
        UINT,
        'Optional replayable normalization, calibration and nodata words.'
      )
    ],
    outputs: [
      makeOutput(
        'tensor',
        'GraphDataView<"float32"> | GraphDataView<"uint32">',
        'Contiguous float32 or packed binary16 in model layout.'
      ),
      makeOutput(
        'validity',
        UINT,
        'One per tensor cell when every band is valid and inside the tile.'
      ),
      makeOutput(
        'status',
        'Required<GPUCompletenessStatusPort>',
        'Completeness of the prepared tensor.'
      )
    ],
    example: [
      "import type {GPUCommandGraph} from '@luma.gl/graph/gpu-core';",
      `import {GPUModelTensorInput, GPUModelTensorOutput, type GPUModelTensorInputProps, type GPUModelTensorOutputProps} from '${IMPORT_PATH}';`,
      '',
      'declare const graph: GPUCommandGraph;',
      "declare const input: Omit<GPUModelTensorInputProps, 'device'>;",
      "declare const prediction: Pick<GPUModelTensorOutputProps, 'predictions' | 'predictionStatus' | 'output'>;",
      '',
      'const preparation = new GPUModelTensorInput({device: graph.device, ...input});',
      'graph.add(preparation);',
      '// Add the model producer here. It reads input.output.tensor and writes predictions.',
      'graph.add(new GPUModelTensorOutput({',
      '  device: graph.device,',
      '  model: input.model,',
      '  geometry: preparation.geometry,',
      '  inputValidity: input.output.validity,',
      '  ...prediction',
      '}));',
      'const compiled = await graph.compileAsync();',
      'compiled.encode(graph.device.commandEncoder, {parameters: undefined});'
    ].join('\n'),
    preview: {
      kind: 'raster',
      caption: 'Synthetic bands and restored output with deterministic illustrative weights.'
    },
    related: ['image-dense-features', 'raster-embedding-projection'],
    reference: 'api/gpu-raster/model-tensor',
    maturity: 'experimental'
  },
  {
    id: 'model-mask-decoder',
    symbol: 'GPUModelMaskDecoder',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Georeferenced model mask decoding',
    summary: 'Restore model logits onto the source grid and withhold low-confidence class labels.',
    explanation:
      'Resample logits before softmax, then read the top classes and probabilities on the source grid. Equal logits rank by class order. The confidence cutoff withholds the winning label while keeping the ranks available.',
    interpretation: {
      summary:
        'Slide across the mask to change the confidence cutoff and inspect the winning probability.',
      cautions: [
        {text: 'The preview uses synthetic logits. Muted pixels are unknown.'},
        {
          text: 'Use batch-one NCHW or NHWC logits with 1 to 32 classes and topK no larger than the class count. Packed float16 requires shader-f16.'
        },
        {
          text: 'For guaranteed finite bilinear float32 interpolation, keep logit magnitudes at or below 2^125. Larger values can yield unknown pixels. Nearest accepts the full finite float32 range.'
        },
        {
          text: 'Tensor axis, tile, packed-word and device limits apply. Two dispatches use at most eight storage bindings each and 4 bytes per source pixel per class in scratch.'
        },
        {
          text: 'An invalid cutoff word or an incomplete input marks the whole result incomplete. Individual unknown labels can occur in a complete result.'
        }
      ]
    },
    dataTypes: {input: ['table'], output: ['raster', 'terrain', 'table']},
    useCases: ['model', 'transform'],
    domains: ['remote-sensing'],
    params: [
      makeParam('device', 'Device', 'Device used for shader features and allocation limits.', {
        required: true
      }),
      makeParam(
        'model',
        'GPUModelCapability',
        'Logit schema, class order and prediction placement.',
        {required: true}
      ),
      makeParam(
        'geometry',
        "Pick<GPUModelTensorGeometry, 'sourceGrid' | 'modelSize'>",
        'Source raster and unpadded model size.',
        {required: true}
      ),
      makeParam(
        'predictions',
        `${FLOAT} | ${UINT}`,
        'Contiguous float32 or low-half-first packed binary16 logits.',
        {required: true}
      ),
      makeParam('inputValidity', UINT, 'One validity word per spatial cell of the input tensor.', {
        required: true
      }),
      makeParam('method', "'nearest' | 'bilinear'", 'Resampling method applied to the logits.', {
        default: "'bilinear'"
      }),
      makeParam('topK', 'number', 'Number of ranked classes retained per source pixel.', {
        default: '1'
      }),
      makeParam('parameters', FLOAT, 'Replayable inclusive confidence cutoff in [0, 1].', {
        default: '0'
      })
    ],
    outputs: [
      makeOutput('classIds', UINT, 'Winning class per source pixel or 0xffffffff for unknown.'),
      makeOutput(
        'validity',
        UINT,
        'One where a valid prediction meets the cutoff, zero otherwise.'
      ),
      makeOutput('topClassIds', UINT, 'Rank-major class indices, retained below the cutoff.'),
      makeOutput(
        'topProbabilities',
        FLOAT,
        'Rank-major probabilities normalized over all classes.'
      ),
      makeOutput(
        'status',
        'Required<GPUCompletenessStatusPort>',
        'One uint32 complete certificate.'
      )
    ],
    example: [
      "import type {GPUCommandGraph} from '@luma.gl/graph/gpu-core';",
      "import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';",
      `import {GPUModelMaskDecoder, getGPUModelMaskDecoderParameterValues, type GPUModelMaskDecoderProps} from '${IMPORT_PATH}';`,
      '',
      'declare const graph: GPUCommandGraph;',
      '// Supply at least two classes and allocate two rank planes per ranked output.',
      "declare const ports: Omit<GPUModelMaskDecoderProps, 'device' | 'parameters' | 'topK'>;",
      'const {device} = graph;',
      "const parameterBuffer = new GPUParameterBuffer(device, {id: 'mask-cutoff', format: 'float32', length: 1});",
      'const decoder = new GPUModelMaskDecoder({',
      '  ...ports, device, topK: 2, parameters: parameterBuffer.importToGraph(graph)',
      '});',
      'graph.add(decoder);',
      'const compiled = await graph.compileAsync();',
      'parameterBuffer.write(getGPUModelMaskDecoderParameterValues({confidenceThreshold: 0.6}));',
      'compiled.encode(device.commandEncoder, {parameters: undefined});',
      'const {classIdBand, geometry: {sourceGrid}} = decoder;'
    ].join('\n'),
    preview: {
      kind: 'raster',
      caption: 'Synthetic logits on a translated grid. Muted cells are unknown.'
    },
    related: ['model-tensor', 'raster-prediction-confidence'],
    reference: 'api/gpu-raster/model-tensor',
    maturity: 'experimental'
  },

  {
    id: 'tiled-inference',
    symbol: 'GPUTiledInference',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Tiled raster inference',
    summary: 'Runs a dense model on overlapping raster tiles and stitches a prediction mosaic.',
    explanation:
      'Process large rasters one window at a time with a tile batch byte budget. A local model with matching boundary behavior, consistent tile phase and sufficient halo preserves identical predictions where tiles agree. Models with global context can produce approximate mosaics.',
    interpretation: {
      summary: 'Read the stitched prediction and weight sum after the final checkpoint.',
      cautions: [
        {
          text: 'The byte budget covers tile slots and the mosaic correction. Inputs, outputs and model weights have separate device limits.'
        },
        {
          text: 'Large windows can require multiple graph partitions. Submit them in order to complete the mosaic.'
        }
      ]
    },
    dataTypes: {input: ['raster'], output: ['raster', 'table']},
    useCases: ['model'],
    domains: ['remote-sensing'],
    params: [
      makeParam('grid', 'GPURasterMetadata', 'Full source grid in affine row order.', {
        required: true
      }),
      makeParam(
        'input',
        'readonly GPUTiledInferenceInputBand[]',
        'Packed float32 bands over the planned input window.',
        {required: true}
      ),
      makeParam('tileWidth', 'number', 'Nominal tile width in cells.', {required: true}),
      makeParam('tileHeight', 'number', 'Nominal tile height in cells.', {required: true}),
      makeParam('halo', 'number', 'Context margin on each tile edge in cells.', {required: true}),
      makeParam('blend', 'GPUTiledInferenceBlend', 'Taper across the context-safe overlap.', {
        default: "'cosine'"
      }),
      makeParam(
        'maximumTileBatchByteLength',
        'number',
        'Byte budget for tile slots and mosaic rounding correction.',
        {required: true}
      ),
      makeParam('model', 'GPUTiledInferenceModel', 'Same-lattice dense model adapter.', {
        required: true
      })
    ],
    outputs: [
      makeOutput('values', FLOAT, 'Channel-major prediction mosaic on the requested window.'),
      makeOutput('weightSum', FLOAT, 'Total eligible prediction weight per cell.'),
      makeOutput('validity', UINT, 'One when a finite prediction contributed to the cell.'),
      makeOutput('labels', UINT, 'Optional argmax channel, or 0xffffffff for nodata.'),
      makeOutput(
        'status',
        'GPUTiledInferenceStatus',
        'Tile and batch counts, completion and approximation.'
      )
    ],
    example: [
      "import type {GPUCommandGraph} from '@luma.gl/graph/gpu-core';",
      `import {GPUTiledInference, planGPUTiledInference, type GPUTiledInferenceProps} from '${IMPORT_PATH}';`,
      '',
      'type Source = Pick<GPUTiledInferenceProps, "grid" | "outputBounds" | "model">;',
      'function planWindow({grid, outputBounds, model}: Source) {',
      '  return planGPUTiledInference({',
      '    grid, tileWidth: 64, tileHeight: 64, halo: 8,',
      '    receptiveFieldRadius: model.receptiveFieldRadius',
      '  }).getWindow(outputBounds);',
      '}',
      '',
      '// Bind input bands over planWindow(source).inputGrid',
      '// and allocate output views over planWindow(source).outputGrid.',
      'function addInference(graph: GPUCommandGraph, source: Source,',
      '  input: GPUTiledInferenceProps["input"], output: GPUTiledInferenceProps["output"]) {',
      '  const contributor = new GPUTiledInference({',
      '    ...source, input, output, tileWidth: 64, tileHeight: 64, halo: 8,',
      "    blend: 'cosine', maximumTileBatchByteLength: 64 * 1024 * 1024",
      '  });',
      '  if (contributor.graphPartitionCount > 1) throw new Error("Use ordered graph partitions");',
      '  graph.add(contributor);',
      '  return contributor;',
      '}'
    ].join('\n'),
    preview: {
      kind: 'raster',
      seed: 153,
      caption: 'Swipe from an illustrative convolution mosaic to its overlap weight sums.'
    },
    related: ['image-dense-features', 'tessera-nano-encoder'],
    reference: EMBEDDINGS_REFERENCE,
    maturity: 'experimental'
  },
  {
    id: 'image-skyline',
    symbol: 'GPUImageSkyline',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Image skyline detection',
    summary: 'Extracts a sky-to-foreground boundary and sky mask from an RGBA8 photograph.',
    explanation:
      'Use a photograph to trace where the sky meets the terrain. The detector fits sky colors from the image and searches for a continuous boundary. Swipe across the synthetic ridge to compare the sky mask with the input.',
    dataTypes: {input: ['raster'], output: ['raster', 'table']},
    useCases: ['classify'],
    domains: ['remote-sensing'],
    params: [
      makeParam('device', 'Device', 'WebGPU device of the target graph.', {required: true}),
      makeParam('grid', 'Pick<GPURasterMetadata, "width" | "height">', 'Photo dimensions.', {
        required: true
      }),
      makeParam('image', 'GPURasterBufferBand<"uint32">', 'Packed RGBA8, red in the low byte.', {
        required: true
      }),
      makeParam('parameters', FLOAT, 'Settings from getGPUImageSkylineParameterValues.', {
        required: true
      }),
      makeParam('maximumRowStep', 'number', 'Largest integer row change between columns.', {
        default: 'min(40, height)'
      }),
      makeParam('maximumIterations', 'number', 'Attempted solve budget per fit.', {default: '4'}),
      makeParam('output', 'GPUImageSkylineOutput', 'Caller-owned pixel and column views.', {
        required: true
      })
    ],
    outputs: [
      makeOutput('skylineRow', FLOAT, 'Subpixel row from the top per column, or NaN.'),
      makeOutput('confidence', FLOAT, 'Boundary confidence in [0, 1] per column.'),
      makeOutput('skyMask', UINT, 'One strictly above the integer boundary, zero elsewhere.'),
      makeOutput('skyProbability', FLOAT, 'Optional classifier probability per pixel.'),
      makeOutput('validity', UINT, 'Optional one for each column with a finite skyline row.'),
      makeOutput(
        'status',
        'GPUImageSkylineStatus',
        'Optional fit, validity and completeness words.'
      )
    ],
    example: `import {createTransientView, type GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {
  GPUImageSkyline, type GPUImageSkylineProps
} from '${IMPORT_PATH}';

type Source = Pick<GPUImageSkylineProps, 'grid' | 'image' | 'parameters'>;

// Import the packed photo and the parameter buffer into this graph first.
function addSkyline(graph: GPUCommandGraph, source: Source) {
  const {width, height} = source.grid;
  const output = {
    skylineRow: createTransientView(graph, 'skyline', 'float32', width),
    confidence: createTransientView(graph, 'confidence', 'float32', width),
    skyMask: createTransientView(graph, 'sky-mask', 'uint32', width * height)
  };
  graph.add(new GPUImageSkyline({...source, device: graph.device, output}));
  return output;
}`,
    preview: {
      kind: 'raster',
      seed: 2179,
      caption: 'Swipe to compare a synthetic ridge with the detected sky mask.'
    },
    related: ['image-sky-segmentation', 'image-geometry-estimate'],
    reference: 'api/gpu-raster/image-skyline',
    maturity: 'experimental'
  },
  {
    id: 'image-sky-segmentation',
    symbol: 'GPUImageSkySegmentation',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Image sky segmentation',
    summary:
      'Estimates sky probability and finds the first sky-to-ground crossing per image column.',
    explanation:
      'Use a photograph to estimate a visible skyline and refine the boundary against RGB edges. The preview uses illustrative weights. Supply real weights for real output.',
    dataTypes: {input: ['raster'], output: ['raster', 'table']},
    useCases: ['model', 'classify'],
    domains: ['remote-sensing'],
    params: [
      makeParam('device', 'Device', 'WebGPU device of the target graph.', {required: true}),
      makeParam('grid', 'Pick<GPURasterMetadata, "width" | "height">', 'Photo dimensions.', {
        required: true
      }),
      makeParam('image', 'GPURasterBufferBand<"uint32">', 'Packed RGBA8, red in the low byte.', {
        required: true
      }),
      makeParam(
        'weights',
        'ArrayBuffer | Uint8Array',
        'Caller-supplied Rigi safetensors checkpoint.',
        {
          required: true
        }
      ),
      makeParam(
        'modelSize',
        'Pick<GPURasterMetadata, "width" | "height">',
        'Inference and guide grid.',
        {
          default: '512 px long side, rounded to multiples of 32'
        }
      ),
      makeParam('radius', 'number', 'Guided-filter radius in model pixels.', {
        default: '3, clipped'
      }),
      makeParam(
        'epsilon',
        'number',
        'Guide regularization. A packed parameters view can replace it.',
        {
          default: '0.002'
        }
      ),
      makeParam(
        'output',
        'GPUImageSkySegmentationOutput',
        'Caller-owned pixel and skyline views.',
        {
          required: true
        }
      )
    ],
    outputs: [
      makeOutput('skyProbability', FLOAT, 'Refined sky probability per pixel. NaN when missing.'),
      makeOutput('rawSkyProbability', FLOAT, 'Optional unrefined probability on the photo grid.'),
      makeOutput('skyMask', UINT, 'One at valid pixels with probability at least 0.5.'),
      makeOutput('validity', UINT, 'One at each valid probability pixel.'),
      makeOutput(
        'skylineRow',
        FLOAT,
        'First falling crossing per column in pixels from the upper edge.'
      ),
      makeOutput('skylineValidity', UINT, 'One in each column with a falling crossing.'),
      makeOutput('status.complete', UINT, 'One when every refined probability pixel is valid.')
    ],
    example: `import {createTransientView, type GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {GPUImageSkySegmentation, type GPUImageSkySegmentationProps} from '${IMPORT_PATH}';

type Source = Pick<GPUImageSkySegmentationProps, 'grid' | 'image' | 'weights'>;

// Supply the imported RGBA8 image and the checkpoint bytes.
function addSkySegmentation(graph: GPUCommandGraph, source: Source) {
  const {width, height} = source.grid;
  const pixels = width * height;
  const output = {
    skyProbability: createTransientView(graph, 'sky', 'float32', pixels),
    skyMask: createTransientView(graph, 'sky-mask', 'uint32', pixels),
    validity: createTransientView(graph, 'validity', 'uint32', pixels),
    skylineRow: createTransientView(graph, 'skyline', 'float32', width),
    skylineValidity: createTransientView(graph, 'skyline-validity', 'uint32', width)
  };
  graph.add(new GPUImageSkySegmentation({...source, device: graph.device, output}));
  return output;
}`,
    preview: {
      kind: 'raster',
      seed: 2167,
      caption: 'Swipe between the input and refined sky probability.'
    },
    related: ['image-segment-anything', 'monocular-depth'],
    reference: 'api/gpu-raster/sky-segmentation',
    maturity: 'experimental'
  },
  {
    id: 'image-haze-fit',
    symbol: 'GPUImageHazeFit',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Depth-guided image dehazing',
    summary:
      'Estimates atmospheric haze from aligned RGB and range rasters and recovers linear RGB.',
    explanation:
      'Use an aligned range raster to separate atmospheric haze from terrain color. The fit estimates sky airlight and how quickly each color fades with distance. Swipe across the synthetic ridge to compare the hazy input with the recovery.',
    dataTypes: {input: ['raster'], output: ['raster', 'table']},
    useCases: ['transform', 'model'],
    domains: ['remote-sensing'],
    params: [
      makeParam('device', 'Device', 'WebGPU device of the target graph.', {required: true}),
      makeParam('grid', 'GPURasterMetadata', 'Common pixel grid and affine.', {required: true}),
      makeParam('image', 'GPUImageHazeFitProps["image"]', 'Three calibrated linear RGB bands.', {
        required: true
      }),
      makeParam(
        'range',
        'GPURasterBufferBand<"float32">',
        'Aligned range band. Zero denotes sky.',
        {
          required: true
        }
      ),
      makeParam(
        'parameters',
        FLOAT,
        'Packed settings including transmission and extinction bounds.',
        {
          required: true
        }
      ),
      makeParam('skyMask', UINT, 'Optional preference among eligible sky pixels.'),
      makeParam('maximumIterations', 'number', 'Budget of 1–32 robust fit rounds.', {default: '4'}),
      makeParam('output', 'GPUImageHazeFitOutput', 'Caller-owned image and model views.', {
        required: true
      })
    ],
    outputs: [
      makeOutput('airlight', FLOAT, 'Three fitted airlight values in RGB order.'),
      makeOutput('extinction', FLOAT, 'Three RGB extinction values in inverse range units.'),
      makeOutput(
        'dehazed',
        'GraphDataView<"float32x3">',
        'Unclipped recovered RGB in source pixel order.'
      ),
      makeOutput('validity', UINT, 'One word per pixel. Zero marks an unavailable recovery.'),
      makeOutput('darkRadiance', FLOAT, 'Optional three fitted dark radiances in RGB order.'),
      makeOutput('skySampleCount', UINT, 'Optional count of bright sky samples used for airlight.'),
      makeOutput('bandCount', UINT, 'Optional count of distance bands with usable dark tails.'),
      makeOutput(
        'status',
        'GPUImageHazeFitStatus',
        'Optional scalar fit progress and validity counters.'
      )
    ],
    example: `import {createTransientView, type GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {GPUImageHazeFit, type GPUImageHazeFitProps} from '${IMPORT_PATH}';

type Source = Pick<GPUImageHazeFitProps, 'grid' | 'image' | 'range' | 'parameters'>;

// Import the bands and the packed parameter buffer into this graph first.
function addHazeFit(graph: GPUCommandGraph, source: Source) {
  const pixelCount = source.grid.width * source.grid.height;
  const output = {
    airlight: createTransientView(graph, 'airlight', 'float32', 3),
    extinction: createTransientView(graph, 'extinction', 'float32', 3),
    dehazed: createTransientView(graph, 'dehazed', 'float32x3', pixelCount),
    validity: createTransientView(graph, 'validity', 'uint32', pixelCount)
  };
  graph.add(new GPUImageHazeFit({...source, device: graph.device, output}));
  return output;
}`,
    preview: {
      kind: 'raster',
      seed: 2173,
      caption: 'Swipe to compare a hazy synthetic ridge with recovered color.'
    },
    related: ['image-skyline', 'terrain-camera-range-image'],
    reference: 'api/gpu-raster/image-haze-fit',
    maturity: 'experimental'
  },

  // Flow diagnostics ----------------------------------------------------------------------------
  {
    id: 'raster-optical-flow',
    symbol: 'GPURasterOpticalFlow',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'RAFT Small optical flow',
    summary: 'Estimates per-pixel displacement between two co-registered images.',
    explanation:
      'Flow maps a pixel in the first image to its estimated position in the second image. The preview uses illustrative weights. Supply real weights for real output.',
    dataTypes: {input: ['raster'], output: ['raster', 'table']},
    useCases: ['detect-change', 'measure'],
    domains: ['remote-sensing'],
    params: [
      makeParam(
        'grid',
        'Pick<GPURasterMetadata, "width" | "height">',
        'Shared raster dimensions.',
        {
          required: true
        }
      ),
      makeParam(
        'first',
        'GPURasterOpticalFlowImage',
        'First image, as one grey or three RGB bands.',
        {
          required: true
        }
      ),
      makeParam('second', 'GPURasterOpticalFlowImage', 'Second image in the same pixel grid.', {
        required: true
      }),
      makeParam(
        'normalization',
        '"zero-to-one" | "minus-one-to-one"',
        'Declared sample domain for both images.',
        {required: true}
      ),
      makeParam(
        'weights',
        'GPURasterOpticalFlowWeights',
        'Packed model weights and tensor layout.',
        {
          required: true
        }
      ),
      makeParam('maximumIterations', 'number', 'Refinement budget, from 1 to 24.', {default: '12'}),
      makeParam(
        'output',
        'GPURasterOpticalFlowOutput',
        'Flow, optional validity, history and status.',
        {
          required: true
        }
      )
    ],
    outputs: [
      makeOutput(
        'flow',
        'GPURasterOpticalFlowComponents',
        'Horizontal and vertical displacement in input pixels.'
      ),
      makeOutput('validity', UINT, 'Optional per-pixel validity. Zero marks invalid flow.'),
      makeOutput(
        'perIteration',
        'GPURasterOpticalFlowComponents',
        'Optional full-resolution flow after each refinement.'
      ),
      makeOutput(
        'status',
        'GPUCompletenessStatusPort & GPUIterationStatusPort',
        'Optional one-word completeness and iteration diagnostics.'
      )
    ],
    example: makeExample({
      symbols: ['getRaftSmallWeightLayout', 'GPURasterOpticalFlow'],
      setup: [
        'const grid = {width: 128, height: 128};',
        'const pixelCount = grid.width * grid.height;',
        'const layout = getRaftSmallWeightLayout();',
        '// Populate image and weight views with calibrated samples and checkpoint tensors.',
        "const band = (id: string) => ({id, format: 'float32', storage: {kind: 'buffer', values: view(id, 'float32', pixelCount)}} as const);"
      ],
      constructorSymbol: 'GPURasterOpticalFlow',
      props: [
        'grid,',
        "first: [band('first')],",
        "second: [band('second')],",
        "normalization: 'zero-to-one',",
        "weights: {layout, values: view('weights', 'float32', layout.elementCount)},",
        'maximumIterations: 12,',
        "output: {flow: {u: view('u', 'float32', pixelCount), v: view('v', 'float32', pixelCount)}}"
      ]
    }),
    preview: {
      kind: 'raster',
      seed: 107,
      caption: 'Horizontal flow. Hover for both components in pixels.'
    },
    related: ['raster-registration', 'change-detection', 'vector-field-topology'],
    reference: 'api/gpu-raster/optical-flow',
    maturity: 'experimental'
  },
  {
    id: 'raster-scene-flow',
    symbol: 'GPURasterSceneFlow',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Depth-backed scene flow',
    summary:
      'Lifts forward optical flow and calibrated depth pairs to scene-frame XYZ displacement in metres.',
    explanation:
      'Supply axial depths, integer-centered intrinsics and world-to-camera extrinsics, with a source mask for known occlusions. Optional paired-depth visibility compares predicted and observed second-camera depths and reports per-pixel status. Inverse-depth sampling uses depths in [2⁻¹²⁶, 2¹²⁶] and marks unusable correspondences or rays outside the 2¹²⁴ float32 envelope as unknown.',
    dataTypes: {input: ['raster'], output: ['raster', 'table']},
    useCases: ['detect-change', 'measure'],
    domains: ['remote-sensing'],
    params: [
      makeParam(
        'grid',
        'Pick<GPURasterMetadata, "width" | "height">',
        'Up to 8192 pixels per axis and 8,388,608 total, subject to device limits.',
        {required: true}
      ),
      makeParam(
        'flow',
        'GPURasterOpticalFlowComponents',
        'Forward pixel displacement, right and down.',
        {required: true}
      ),
      makeParam('firstDepth', 'GPURasterBufferBand<"float32">', 'First camera-axis Z in metres.', {
        required: true
      }),
      makeParam(
        'secondDepth',
        'GPURasterBufferBand<"float32">',
        'Second camera-axis Z in metres.',
        {
          required: true
        }
      ),
      makeParam('mask', UINT, 'Source visibility and usable-flow mask. Zero excludes a pixel.'),
      makeParam(
        'inputComplete',
        'GPUStatusScalar',
        'Optional one-word certificate. Must equal one.'
      ),
      makeParam(
        'parameters',
        FLOAT,
        '34 words for mask-only flow or 35 for paired-depth visibility.',
        {required: true}
      ),
      makeParam(
        'output',
        'GPURasterSceneFlowOutput',
        'Disjoint displacement, validity, frame status and optional rowStatus.',
        {required: true}
      )
    ],
    outputs: [
      makeOutput(
        'displacement',
        'GraphDataView<"float32x3">',
        'Metric XYZ per source pixel. Three NaNs mark unknown motion.'
      ),
      makeOutput('validity', UINT, 'One for usable motion, including valid zero displacement.'),
      makeOutput(
        'status',
        'Required<GPUCompletenessStatusPort & GPUApproximationStatusPort>',
        'Frame acceptance and use of inverse-depth resampling.'
      )
    ],
    example: `import type {Device} from '@luma.gl/core';
import {createTransientView, type GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {
  getGPURasterSceneFlowParameterValues, GPURasterSceneFlow,
  type GPURasterSceneFlowParameters, type GPURasterSceneFlowProps
} from '@luma-contributors/analysis/raster-analysis';
export function addSceneFlow(
  device: Device, graph: GPUCommandGraph, settings: Omit<GPURasterSceneFlowParameters, 'visibilityDepthTolerance'>,
  inputs: Omit<GPURasterSceneFlowProps, 'parameters' | 'output' | 'predictedSecondDepth'>
) {
  const count = inputs.grid.width * inputs.grid.height;
  const values = getGPURasterSceneFlowParameterValues({...settings, visibilityDepthTolerance: undefined});
  const parameters = new GPUParameterBuffer(device, {id: 'calibration', format: 'float32', length: values.length, values});
  const output = {
    displacement: createTransientView(graph, 'displacement', 'float32x3', count),
    validity: createTransientView(graph, 'validity', 'uint32', count),
    status: {
      complete: createTransientView(graph, 'complete', 'uint32', 1),
      approximation: createTransientView(graph, 'approximation', 'uint32', 1)
    }
  };
  graph.add(new GPURasterSceneFlow({...inputs, parameters: parameters.importToGraph(graph), output}));
  return {output, parameters};
}`,
    preview: {
      kind: 'raster',
      seed: 269,
      caption: 'Adjust the depth limits for a synthetic moving foreground.'
    },
    related: ['raster-optical-flow', 'raster-registration'],
    reference: 'api/gpu-raster/optical-flow',
    maturity: 'experimental'
  },
  {
    id: 'raster-mask-warp',
    symbol: 'GPURasterMaskWarp',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Optical-flow mask propagation',
    summary: 'Propagates previous-frame instance IDs or probabilities into a target frame.',
    explanation:
      'Gather one band on a shared grid with supplied target-to-previous flow and visibility. Nearest preserves uint32 IDs. Bilinear requires float32 probabilities in [0, 1] and valid positive-weight taps.',
    interpretation: {
      summary: 'Read coverage separately to distinguish uncovered and occluded pixels.',
      cautions: [
        {
          text: 'Decoder label bands can use the reserved 0xffffffff no-data word. Subnormal flow can be treated as zero.'
        },
        {
          text: 'Nearest breaks half ties toward increasing index. Bilinear samples within the outer centers.'
        },
        {
          text: 'Each axis supports up to 8,388,608 pixels, with 16,777,216 pixels total. Each warp uses up to seven nodes and the kernel needs up to seven storage bindings. Device binding limits apply.'
        }
      ]
    },
    dataTypes: {input: ['raster'], output: ['raster', 'table']},
    useCases: ['detect-change'],
    domains: ['remote-sensing'],
    params: [
      makeParam(
        'grid',
        'Pick<GPURasterMetadata, "width" | "height">',
        'Common pixel grid. Each band uses exactly width × height packed rows.',
        {required: true}
      ),
      makeParam(
        'input',
        'GPURasterBufferBand<RasterMaskWarpFormat>',
        'Identity-calibrated IDs or probabilities with optional validity.',
        {required: true}
      ),
      makeParam(
        'flow',
        'GPURasterOpticalFlowComponents',
        'Two float32 buffers in pixels from target to previous frame.',
        {required: true}
      ),
      makeParam('visibility', UINT, 'Target mask. Zero marks occlusion before other checks.', {
        required: true
      }),
      makeParam(
        'sampling',
        'RasterMaskWarpSampling',
        'Nearest for IDs or probabilities, or bilinear for probabilities.',
        {required: true}
      ),
      makeParam('flowValidity', UINT, 'Optional target mask. Zero marks unusable flow.'),
      makeParam('inputComplete', UINT, 'Optional one-row source certificate. One allows sampling.'),
      makeParam('flowComplete', UINT, 'Optional one-row flow certificate. One allows sampling.')
    ],
    outputs: [
      makeOutput(
        'values',
        'GraphDataView<RasterMaskWarpFormat>',
        'Warped band in its source format. Missing samples are 0xffffffff or NaN.'
      ),
      makeOutput('validity', UINT, 'One for a covered pixel, including valid background.'),
      makeOutput('coverage', UINT, 'Zero uncovered, one covered, two occluded.'),
      makeOutput(
        'status',
        'GPURasterMaskWarpOutput["status"]',
        'Optional coverage certificate and count of uncovered or occluded pixels.'
      )
    ],
    example: makeExample({
      symbols: ['GPURasterMaskWarp'],
      setup: [
        'const grid = {width: 48, height: 32};',
        'const pixelCount = grid.width * grid.height;',
        "const instances = view('previous-instances', 'uint32', pixelCount);"
      ],
      constructorSymbol: 'GPURasterMaskWarp',
      props: [
        'grid,',
        "input: {id: 'instances', format: 'uint32', storage: {kind: 'buffer', values: instances}},",
        "flow: {u: view('flow-u', 'float32', pixelCount), v: view('flow-v', 'float32', pixelCount)},",
        "visibility: view('target-visibility', 'uint32', pixelCount),",
        "sampling: 'nearest',",
        'output: {',
        "  values: view('warped-instances', 'uint32', pixelCount),",
        "  validity: view('validity', 'uint32', pixelCount),",
        "  coverage: view('coverage', 'uint32', pixelCount),",
        "  status: {unresolvedCount: view('unresolved-count', 'uint32', 1)}",
        '}'
      ]
    }),
    preview: {
      kind: 'raster',
      seed: 107,
      caption: 'Move two synthetic instances. The pink occluder stays fixed.'
    },
    related: ['raster-optical-flow', 'video-segment-anything', 'video-point-tracking'],
    reference: 'api/gpu-raster/optical-flow',
    maturity: 'experimental'
  },
  {
    id: 'video-point-tracking',
    symbol: 'GPUVideoPointTracking',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'BootsTAPIR video point tracking',
    summary: 'Tracks queried points forward and backward through an RGB clip.',
    explanation:
      'Track points using caller-supplied weights. Square grids define PyTorch parity, and multi-grid averaging requires terminal magnitudes within `1e38`. The preview uses illustrative weights.',
    dataTypes: {input: ['raster', 'time-series', 'points'], output: ['trajectories', 'table']},
    useCases: ['detect-change', 'measure'],
    domains: ['remote-sensing'],
    params: [
      makeParam('grid', 'BootsTapirGrid', 'Source width and height, up to 4096 per axis.', {
        required: true
      }),
      makeParam('video', FLOAT, 'Packed RGB clip in [frame, y, x, channel] order, in [−1, 1].', {
        required: true
      }),
      makeParam('frameCount', 'number', 'Number of source frames, from 1 to 64.', {required: true}),
      makeParam('queries', FLOAT, 'Packed (frame, y, x) anchors in source raster coordinates.', {
        required: true
      }),
      makeParam('queryCount', 'number', 'Number of supplied anchors, from 1 to 256.', {
        required: true
      }),
      makeParam(
        'weights',
        'Readonly<Record<string, GraphDataView<"float32">>>',
        'Tensor views keyed by PyTorch state-dict name.',
        {required: true}
      ),
      makeParam(
        'refinementGrids',
        'readonly BootsTapirGrid[]',
        'One to three grids, 16–512 per axis in multiples of 16.',
        {default: '[initialGrid]'}
      ),
      makeParam('maximumIterations', 'number', 'Zero to four rounds per configured grid.', {
        default: 'four per grid'
      })
    ],
    moreRequired: ['device'],
    outputs: [
      makeOutput('positions', FLOAT, 'Packed x, y per query and frame, in source raster pixels.'),
      makeOutput('occlusion', FLOAT, 'Occlusion risk logit per query and frame.'),
      makeOutput('expectedDistance', FLOAT, 'Localization error risk logit per query and frame.'),
      makeOutput('validity', UINT, 'Zero for invalid rows, including any clip with invalid RGB.'),
      makeOutput('status', 'GPUVideoPointTrackingStatus', 'Completeness and iteration diagnostics.')
    ],
    example: makeExample({
      symbols: ['getBootsTapirWeightLayout', 'GPUVideoPointTracking'],
      setup: [
        'const grid = {width: 32, height: 32}, frameCount = 3, queryCount = 2;',
        'const rowCount = frameCount * queryCount;',
        '// Supply calibrated video samples, query anchors and checkpoint tensors.',
        "const video = view('video', 'float32', frameCount * grid.width * grid.height * 3);",
        "const queries = view('queries', 'float32', queryCount * 3);",
        "const weights = Object.fromEntries(Object.entries(getBootsTapirWeightLayout().tensors).map(([name, shape]) => [name, view(name, 'float32', shape.reduce((product, axis) => product * axis, 1))]));",
        "const status = {complete: view('complete', 'uint32', 1), iterationCount: view('rounds', 'uint32', 1), iterationLimitReached: view('limited', 'uint32', 1)};"
      ],
      constructorSymbol: 'GPUVideoPointTracking',
      props: [
        'device, grid, frameCount, queryCount, video, queries, weights,',
        'initialGrid: grid, maximumIterations: 4,',
        "output: {positions: view('positions', 'float32', 2 * rowCount),",
        "  occlusion: view('occlusion', 'float32', rowCount),",
        "  expectedDistance: view('expected-distance', 'float32', rowCount),",
        "  validity: view('validity', 'uint32', rowCount), status}"
      ]
    }),
    preview: {
      kind: 'trajectories',
      seed: 127,
      caption: 'Synthetic clip with illustrative weights. Point at a frame to set a query.'
    },
    related: ['raster-optical-flow', 'image-feature-match'],
    reference: 'api/gpu-raster/video-point-tracking',
    maturity: 'experimental'
  },
  {
    id: 'lagrangian-flow-map',
    symbol: 'GPULagrangianFlowMap',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Lagrangian flow map',
    summary: 'Carries every seed through a time-varying vector field and writes where it ends up.',
    explanation:
      'The input of FTLE, connectivity matrices and residence times. RK2 steps with bilinear sampling and linear time interpolation between two slices; a negative `timeStep` integrates backward.',
    dataTypes: {input: ['raster', 'points'], output: ['points']},
    useCases: ['simulate'],
    domains: ['hydrology', 'ecology'],
    params: [
      makeParam('seeds', POINTS, 'Seed positions in the field frame.', {required: true}),
      makeParam('velocitiesStart', POINTS, 'Field at `sliceStartTime`, row-major.', {
        required: true
      }),
      makeParam('velocitiesEnd', POINTS, 'Field at `sliceEndTime`, same layout.', {required: true}),
      makeParam('fieldWidth', 'number', 'Field width in cells.', {required: true}),
      makeParam('fieldHeight', 'number', 'Field height in cells.', {required: true}),
      makeParam('stepCount', 'number', 'RK2 steps per particle, 1 to 8192.', {required: true}),
      makeParam('parameters', FLOAT, 'Packed extent, start time, `timeStep`, slice times.', {
        required: true
      }),
      makeParam('regions', UINT, 'Region per field cell, for region classes and residence.')
    ],
    outputs: [
      makeOutput('positions', POINTS, 'Final position per seed; NaN once a particle is lost.'),
      makeOutput('regionClasses', UINT, 'Start then end region per seed (needs `regions`).'),
      makeOutput('residenceTimes', FLOAT, 'Time in the start region before the first exit.')
    ],
    example: makeExample({
      symbols: ['getGPULagrangianFlowMapParameterValues', 'GPULagrangianFlowMap'],
      setup: ['const seedCount = 256 * 256; const cellCount = 360 * 180;'],
      parameters:
        'getGPULagrangianFlowMapParameterValues({fieldPlacement: {origin: [0, 0], cellSize: [1, 1]}, startTime: 0, timeStep: -0.1, sliceStartTime: 0, sliceEndTime: 6})',
      constructorSymbol: 'GPULagrangianFlowMap',
      props: [
        'fieldWidth: 360, fieldHeight: 180, stepCount: 60,',
        "seeds: view('seeds', 'float32x2', seedCount),",
        "velocitiesStart: view('field-0', 'float32x2', cellCount),",
        "velocitiesEnd: view('field-6', 'float32x2', cellCount),",
        "output: {positions: view('ends', 'float32x2', seedCount)}"
      ]
    }),
    preview: {kind: 'trajectories', seed: 92, caption: 'Where each seed ends up after time T.'},
    related: ['lagrangian-finite-time-lyapunov-exponent', 'particle-advection', 'streamlines'],
    reference: LAGRANGIAN_REFERENCE,
    maturity: 'experimental'
  },
  {
    id: 'lagrangian-vortex-boundaries',
    symbol: 'GPULagrangianVortexBoundaries',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Lagrangian vortex boundaries',
    summary:
      'Measures vorticity deviation along particle paths and locates candidate vortex centres.',
    explanation:
      'Use LAVD to find where particles experience sustained rotation relative to the spatial mean. The live run integrates a synthetic pair of gyres and marks strict local peaks in LAVD. Closed vortex boundaries can be traced separately from the resulting raster.',
    dataTypes: {input: ['raster'], output: ['raster', 'table']},
    useCases: ['simulate'],
    domains: ['hydrology', 'ecology'],
    params: [
      makeParam('grid', 'GPURasterMetadata', 'Shared planar raster grid and affine.', {
        required: true
      }),
      makeParam(
        'slices',
        'readonly GPULagrangianVortexVelocitySlice[]',
        'Two to 256 regularly spaced snapshots with float32 u and v bands.',
        {required: true}
      ),
      makeParam('temporalContext', 'GPUTemporalContext', 'Regular float32-relative time axis.', {
        required: true
      }),
      makeParam('maximumIterations', 'number', 'Maximum midpoint advances per seed, 0 to 8,192.', {
        required: true
      }),
      makeParam(
        'parameters',
        FLOAT,
        'Packed affine, `duration`, `minimumLagrangianDeviation` and timing.',
        {required: true}
      ),
      makeParam(
        'cellSizeMode',
        'GPURasterCellSizeMode',
        'The planar estimator uses uniform scale.',
        {
          default: 'uniform'
        }
      ),
      makeParam(
        'output',
        'GPULagrangianVortexBoundariesOutput',
        'Raster, summary and centre views.',
        {
          required: true
        }
      )
    ],
    outputs: [
      makeOutput('lavd', FLOAT, 'Integrated absolute vorticity deviation per seed.'),
      makeOutput('ivd', FLOAT, 'Instantaneous deviation at the start of the window.'),
      makeOutput('validity', UINT, 'One when the LAVD result is usable.'),
      makeOutput('ivdValidity', UINT, 'One when the IVD result is usable.'),
      makeOutput('meanVorticity', FLOAT, 'Mean signed curl for each snapshot.'),
      makeOutput('status', 'GPULagrangianVortexStatus', 'Aggregate work and stopping status.'),
      makeOutput('centres', 'GPULagrangianVortexCentres', 'Optional compacted seed IDs and counts.')
    ],
    example: makeExample({
      symbols: ['getGPULagrangianVortexBoundariesParameterValues', 'GPULagrangianVortexBoundaries'],
      setup: [
        '// Provide imported velocity slices and their shared raster grid and temporal context.',
        'const cellCount = grid.width * grid.height;',
        "const statusWord = (id: string) => view(id, 'uint32', 1);"
      ],
      parameters:
        'getGPULagrangianVortexBoundariesParameterValues({startTime: 0, duration: 1, timeStep: 0.125}, grid, temporalContext, slices.length)',
      constructorSymbol: 'GPULagrangianVortexBoundaries',
      props: [
        'grid, slices, temporalContext, maximumIterations: 32,',
        'output: {',
        "  lavd: view('lavd', 'float32', cellCount), ivd: view('ivd', 'float32', cellCount),",
        "  validity: view('validity', 'uint32', cellCount), ivdValidity: view('ivd-validity', 'uint32', cellCount),",
        "  meanVorticity: view('mean-curl', 'float32', slices.length),",
        "  status: {approximation: statusWord('approximation'), converged: statusWord('converged'),",
        "    iterationCount: statusWord('iterations'), iterationLimitReached: statusWord('iteration-limit')}",
        '}'
      ]
    }),
    preview: {
      kind: 'raster',
      seed: 185,
      caption: 'Vorticity deviation and candidate centres in two gyres.'
    },
    related: [
      'lagrangian-flow-map',
      'lagrangian-finite-time-lyapunov-exponent',
      'vector-field-topology'
    ],
    reference: LAGRANGIAN_REFERENCE,
    maturity: 'experimental'
  },
  {
    id: 'residence-time',
    symbol: 'GPUResidenceTime',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Residence time',
    summary:
      'Measures first-exit time and cumulative exposure for particles released inside a raster mask.',
    explanation:
      'Use residence to measure how soon a particle leaves and exposure to count time inside after re-entry. The live run uses two synthetic current slices that reverse direction. Backward integration can identify the first source region reached.',
    dataTypes: {input: ['raster'], output: ['raster', 'table']},
    useCases: ['simulate'],
    domains: ['hydrology', 'ecology'],
    params: [
      makeParam('grid', 'GPURasterMetadata', 'Shared planar area grid and its affine.', {
        required: true
      }),
      makeParam(
        'temporalContext',
        'GPUTemporalContext',
        'Time unit and float32-relative encoding.',
        {
          required: true
        }
      ),
      makeParam(
        'mask',
        'GPURasterBufferBand<"uint32">',
        'Valid nonzero cells define the release region.',
        {
          required: true
        }
      ),
      makeParam(
        'velocitiesStart',
        'GPUResidenceTimeVelocitySlice',
        'First or steady world velocity field.',
        {
          required: true
        }
      ),
      makeParam(
        'velocitiesEnd',
        'GPUResidenceTimeVelocitySlice',
        'Second field for time interpolation.'
      ),
      makeParam(
        'sourceRegions',
        'GPURasterBufferBand<"uint32">',
        'Labels for backward source attribution.'
      ),
      makeParam('maximumIterations', 'number', 'Maximum RK4 advances per particle, 0 to 2,048.', {
        required: true
      }),
      makeParam('parameters', FLOAT, 'Packed timing, including `timeStep` and `timeHorizon`.', {
        required: true
      })
    ],
    outputs: [
      makeOutput('residenceTime', FLOAT, 'Time to first exit, or the measured inside prefix.'),
      makeOutput('exposureTime', FLOAT, 'Total time in the mask, including after re-entry.'),
      makeOutput('validity', UINT, 'One when the result is usable.'),
      makeOutput(
        'censored',
        UINT,
        'One when observation ends inside with no resolved exit or traversal limit.'
      ),
      makeOutput('status.iterationCount', UINT, 'Computed RK4 advances per release.'),
      makeOutput(
        'status.iterationLimitReached',
        UINT,
        'One when the RK4 budget ends a valid observation.'
      ),
      makeOutput('traversalLimitReached', UINT, 'One for a visit limit or unresolved crossing.'),
      makeOutput('originRegionId', UINT, 'Optional first backward source label, or 0xffffffff.')
    ],
    example: [
      "import {createTransientView} from '@luma.gl/graph/gpu-core';",
      "import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';",
      `import {GPUResidenceTime, getGPUResidenceTimeParameterValues} from '${IMPORT_PATH}';`,
      '',
      '// Use a graph with an imported mask band and two velocity slices on the same grid.',
      "const grid = {width: 72, height: 42, affine: [1, 0, 0, 0, -1, 42], pixelInterpretation: 'area'} as const;",
      'const count = grid.width * grid.height;',
      "const float = (id: string) => createTransientView(graph, id, 'float32', count);",
      "const uint = (id: string) => createTransientView(graph, id, 'uint32', count);",
      'const values = getGPUResidenceTimeParameterValues({timeStep: 0.25, timeHorizon: 4, sliceTimes: [0, 4]});',
      "const timing = new GPUParameterBuffer(device, {id: 'timing', format: 'float32', length: values.length});",
      'timing.write(values);',
      'graph.add(new GPUResidenceTime({',
      '  grid, mask, velocitiesStart, velocitiesEnd, maximumIterations: 32,',
      "  temporalContext: {epoch: 0n, unit: 'second', encoding: 'float32-relative', axis: {kind: 'irregular'}},",
      '  parameters: timing.importToGraph(graph),',
      '  output: {',
      "    residenceTime: float('residence'), exposureTime: float('exposure'),",
      "    validity: uint('validity'), censored: uint('censored'), traversalLimitReached: uint('traversal-limit'),",
      "    status: {iterationCount: uint('iterations'), iterationLimitReached: uint('iteration-limit')}",
      '  }',
      '}));'
    ].join('\n'),
    preview: {
      kind: 'raster',
      seed: 184,
      caption: 'Reversing current can carry particles out of the mask and back in.'
    },
    related: [
      'lagrangian-flow-map',
      'lagrangian-finite-time-lyapunov-exponent',
      'particle-advection'
    ],
    reference: LAGRANGIAN_REFERENCE,
    maturity: 'experimental'
  },
  {
    id: 'particle-footprint',
    symbol: 'GPUParticleFootprint',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Backward particle footprint',
    summary: 'Maps where particles released at receptor cells spent time along backward paths.',
    explanation:
      'Trace a steady or time-sliced planar flow backward from selected receptors. The reverse is exact for deterministic advection in continuous time, and this run approximates it with midpoint steps and bounded chord traversal. Missing velocity ends a path and the map shows how much time its resolved prefix contributed.',
    dataTypes: {input: ['raster'], output: ['raster', 'table']},
    useCases: ['simulate'],
    domains: ['hydrology', 'ecology'],
    params: [
      makeParam('grid', 'GPURasterMetadata', 'Shared planar raster grid and affine.', {
        required: true
      }),
      makeParam('temporalContext', 'GPUTemporalContext', 'Regular float32-relative time axis.', {
        required: true
      }),
      makeParam(
        'velocitySlices',
        'readonly GPUParticleFootprintVelocitySlice[]',
        'Paired float32 bands for one steady field or up to 64 regular slices.',
        {required: true}
      ),
      makeParam(
        'release',
        'GPUParticleFootprintRelease',
        'Receptor cell indices or a mask and particle count.',
        {
          required: true
        }
      ),
      makeParam('maximumSteps', 'number', 'Fixed backward steps per particle, from 0 to 8192.', {
        required: true
      }),
      makeParam(
        'parameters',
        FLOAT,
        'Packed time step, release time, slice spacing and inverse affine.',
        {
          required: true
        }
      )
    ],
    outputs: [
      makeOutput('dwellTime', FLOAT, 'Total particle-time in each cell, in temporal ticks.'),
      makeOutput('visitDensity', FLOAT, 'Supported release and landing counts per unit release.'),
      makeOutput('sensitivity', FLOAT, 'Dwell time per unit release.'),
      makeOutput(
        'firstArrivalTime',
        FLOAT,
        'Optional earliest entry time. NaN for untouched cells.'
      ),
      makeOutput(
        'status',
        'GPUParticleFootprintStatus',
        'Release, escape, invalid, step and traversal counts and flags.'
      )
    ],
    example: [
      "import {createTransientView} from '@luma.gl/graph/gpu-core';",
      "import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';",
      `import {GPUParticleFootprint, getGPUParticleFootprintParameterValues} from '${IMPORT_PATH}';`,
      '',
      '// Use a graph with imported velocity bands and uint32 receptor cell indices.',
      "const grid = {width: 72, height: 48, affine: [1, 0, 0, 0, -1, 48], pixelInterpretation: 'area'} as const;",
      "const temporalContext = {epoch: 0n, unit: 'second', encoding: 'float32-relative', axis: {kind: 'regular', step: 1}} as const;",
      'const cellCount = grid.width * grid.height;',
      "const raster = (id: string) => createTransientView(graph, id, 'float32', cellCount);",
      "const scalar = (id: string) => createTransientView(graph, id, 'uint32', 1);",
      'const words = getGPUParticleFootprintParameterValues({timeStep: 0.25, affine: grid.affine, sliceSpacing: 1});',
      "const timing = new GPUParameterBuffer(device, {id: 'timing', format: 'float32', length: words.length});",
      'timing.write(words);',
      'graph.add(new GPUParticleFootprint({',
      '  grid, temporalContext, velocitySlices: [{horizontal, vertical}], maximumSteps: 40,',
      "  release: {kind: 'cells', receptorCells}, parameters: timing.importToGraph(graph),",
      '  output: {',
      "    dwellTime: raster('dwell'), visitDensity: raster('visits'), sensitivity: raster('sensitivity'),",
      "    firstArrivalTime: raster('first-arrival'),",
      "    status: {particleCount: scalar('particles'), escapedCount: scalar('escaped'),",
      "      invalidCount: scalar('invalid'), stepCount: scalar('steps'), unresolvedCount: scalar('unresolved'),",
      "      complete: scalar('complete'), approximation: scalar('approximation')}",
      '  }',
      '}));'
    ].join('\n'),
    preview: {
      kind: 'raster',
      seed: 184,
      caption: 'Color shows backward dwell per release in a synthetic rotating current.'
    },
    related: ['residence-time', 'lagrangian-flow-map', 'particle-advection'],
    reference: LAGRANGIAN_REFERENCE,
    maturity: 'experimental'
  },
  {
    id: 'lagrangian-finite-time-lyapunov-exponent',
    symbol: 'GPUFiniteTimeLyapunovExponent',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Finite-time Lyapunov exponent',
    summary:
      'FTLE of a flow map on a seed grid: how fast neighbouring particles separate over time T.',
    explanation:
      'Ridges of the forward FTLE are repelling Lagrangian coherent structures; a backward flow map gives attracting ones. Feed it the final positions of a regular seed grid from `GPULagrangianFlowMap`.',
    dataTypes: {input: ['points'], output: ['raster']},
    useCases: ['find-patterns', 'simulate'],
    domains: ['hydrology', 'ecology'],
    params: [
      makeParam('positions', POINTS, 'Final positions of a row-major seed grid.', {required: true}),
      makeParam('seedWidth', 'number', 'Seed grid width, 2 to 65535.', {required: true}),
      makeParam('seedHeight', 'number', 'Seed grid height, 2 to 65535.', {required: true}),
      makeParam('parameters', FLOAT, 'Packed seed spacing and `integrationTime`.', {required: true})
    ],
    outputs: [makeOutput('ftle', FLOAT, 'FTLE per seed; NaN where a neighbour was lost.')],
    example: makeExample({
      symbols: ['getGPUFiniteTimeLyapunovExponentParameterValues', 'GPUFiniteTimeLyapunovExponent'],
      setup: [
        'const seedWidth = 256; const seedHeight = 256; const seedCount = seedWidth * seedHeight;'
      ],
      parameters:
        'getGPUFiniteTimeLyapunovExponentParameterValues({seedSpacingX: 0.25, seedSpacingY: 0.25, integrationTime: -6})',
      constructorSymbol: 'GPUFiniteTimeLyapunovExponent',
      props: [
        'seedWidth, seedHeight,',
        "positions: view('flow-map', 'float32x2', seedCount),",
        "output: {ftle: view('ftle', 'float32', seedCount)}"
      ]
    }),
    preview: {kind: 'raster', seed: 93, caption: 'Bright ridges split or gather the flow.'},
    related: ['lagrangian-flow-map', 'line-integral-convolution', 'streamlines'],
    reference: LAGRANGIAN_REFERENCE,
    maturity: 'experimental'
  },
  {
    id: 'variational-hyperbolic-lcs',
    symbol: 'GPUVariationalHyperbolicLCS',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Variational hyperbolic LCS',
    summary: 'Traces candidate hyperbolic material lines from a sampled planar flow map.',
    explanation:
      'Follow the smaller-stretch axis from eligible seeds on a planar flow map. Use a forward map for repelling candidates or a backward map for forward-attracting candidates. Optional ranking keeps distinct completed curves by weakest normal stretch squared, with ties ordered by seed row.',
    interpretation: {
      summary:
        'Teal cells pass the sampled eligibility tests, and lines connect accepted RK2 steps.',
      cautions: [
        {text: 'An empty region can reflect missing stencils or unresolved directions.'},
        {
          text: 'Extreme stretch ratios can lose the smaller eigenvalue on devices that flush subnormals.'
        }
      ]
    },
    dataTypes: {input: ['points', 'table'], output: ['raster', 'lines', 'table']},
    useCases: ['find-patterns', 'simulate'],
    domains: ['hydrology', 'ecology'],
    params: [
      makeParam('grid', 'GPURasterMetadata', 'Planar initial seed lattice and affine.', {
        required: true
      }),
      makeParam('positions', POINTS, 'Flow endpoints in grid order, one pair per cell.', {
        required: true
      }),
      makeParam('validity', UINT, 'Optional stencil mask for the flow endpoints.'),
      makeParam('seeds', POINTS, 'Start points to test and trace in the initial plane.', {
        required: true
      }),
      makeParam('maximumIterations', 'number', 'Accepted RK2 steps per seed and direction.', {
        default: '64'
      }),
      makeParam('parameters', FLOAT, 'Packed affine, step length and ridge thresholds.', {
        required: true
      }),
      makeParam(
        'ranking',
        'GPUVariationalHyperbolicLCSProps["ranking"]',
        'Optional ranking with its own outputs, planar tolerance and a 128-seed cap.'
      ),
      makeParam(
        'output',
        'GPUVariationalHyperbolicLCSOutput',
        'Caller-owned diagnostics, line and status views.',
        {
          required: true
        }
      )
    ],
    outputs: [
      makeOutput('eigenvalues', POINTS, 'Ordered Cauchy–Green eigenvalues for each cell.'),
      makeOutput(
        'eigenvectors',
        'GraphDataView<"float32x4">',
        'Two planar unit axes per cell, smaller-stretch axis first.'
      ),
      makeOutput('conditionMask', UINT, 'One where the sampled ridge and stretch conditions pass.'),
      makeOutput('validity', UINT, 'One where the condition is evaluable.'),
      makeOutput(
        'lines',
        'GPUVariationalHyperbolicLCSOutput["lines"]',
        'Packed candidate vertices, offsets and seed rows.'
      ),
      makeOutput(
        'status',
        'GPUVariationalHyperbolicLCSStatus',
        'Retained and required counts, convergence and settings validity.'
      )
    ],
    example: [
      "import type {Device} from '@luma.gl/core';",
      "import type {GPUCommandGraph} from '@luma.gl/graph/gpu-core';",
      "import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';",
      `import {GPUVariationalHyperbolicLCS, getGPUVariationalHyperbolicLCSParameterValues, type GPUVariationalHyperbolicLCSProps} from '${IMPORT_PATH}';`,
      '',
      'export function addCandidateTraces(device: Device, graph: GPUCommandGraph<undefined>,',
      "  ports: Pick<GPUVariationalHyperbolicLCSProps, 'grid' | 'positions' | 'seeds' | 'output'>,",
      '  stepLength: number) {',
      '  const packed = getGPUVariationalHyperbolicLCSParameterValues({stepLength}, ports.grid);',
      "  const controls = new GPUParameterBuffer(device, {id: 'lcs-parameters', format: 'float32', length: packed.length});",
      '  controls.write(packed);',
      '  graph.add(new GPUVariationalHyperbolicLCS({',
      '    grid: ports.grid, positions: ports.positions, seeds: ports.seeds,',
      '    parameters: controls.importToGraph(graph), output: ports.output',
      '  }));',
      '  return controls;',
      '}'
    ].join('\n'),
    preview: {
      kind: 'raster',
      caption: 'Synthetic flow map. Teal marks eligible cells and lines show traced candidates.'
    },
    related: [
      'lagrangian-flow-map',
      'lagrangian-finite-time-lyapunov-exponent',
      'lagrangian-vortex-boundaries'
    ],
    reference: LAGRANGIAN_REFERENCE,
    maturity: 'experimental'
  },
  {
    id: 'finite-size-lyapunov-exponent',
    symbol: 'GPUFiniteSizeLyapunovExponent',
    kind: 'class',
    importPath: '@luma-contributors/analysis/gpu-spatial-analysis',
    title: 'Finite-size Lyapunov exponent',
    summary:
      'Measures how quickly nearby particles reach a prescribed separation in a planar flow.',
    explanation:
      'Release four neighbours around each seed and measure the first time one reaches the target separation. A larger exponent means faster separation at the chosen scale. Use the terminal status to distinguish a short time budget from loss of field coverage.',
    dataTypes: {input: ['raster', 'points'], output: ['table']},
    useCases: ['find-patterns', 'simulate'],
    domains: ['hydrology', 'ecology'],
    params: [
      makeParam('seeds', POINTS, 'Seed positions in the local planar frame.', {required: true}),
      makeParam('velocitiesStart', POINTS, 'Packed row-major, cell-centred start velocities.', {
        required: true
      }),
      makeParam('velocitiesEnd', POINTS, 'Optional end velocities on the same grid.'),
      makeParam('fieldWidth', 'number', 'Velocity grid width, 1 to 65535.', {required: true}),
      makeParam('fieldHeight', 'number', 'Velocity grid height, 1 to 65535.', {required: true}),
      makeParam('maximumSteps', 'number', 'Nominal midpoint time steps, 1 to 2048.', {
        required: true
      }),
      makeParam('parameters', FLOAT, 'Packed field placement, separation settings and times.', {
        required: true
      }),
      makeParam(
        'output',
        'GPUFiniteSizeLyapunovExponentOutput',
        'Caller-owned views, one row per seed.',
        {
          required: true
        }
      )
    ],
    outputs: [
      makeOutput('fsle', FLOAT, 'Forward separation rate in inverse time units, or NaN.'),
      makeOutput('status', UINT, 'Terminal code per seed from GPU_FINITE_SIZE_LYAPUNOV_STATUS.')
    ],
    example: [
      "import {createTransientView} from '@luma.gl/graph/gpu-core';",
      "import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';",
      "import {GPUFiniteSizeLyapunovExponent, getGPUFiniteSizeLyapunovExponentParameterValues} from '@luma-contributors/analysis/gpu-spatial-analysis';",
      '',
      '// Use a graph with imported packed seeds and a 96 × 48 start velocity field.',
      'const settings = getGPUFiniteSizeLyapunovExponentParameterValues({',
      '  fieldPlacement: {origin: [0, 1], cellSize: [1 / 48, -1 / 48]},',
      '  initialSeparation: 0.015625, separationRatio: 1.25, timeBudget: 1.75',
      '});',
      "const parameters = new GPUParameterBuffer(device, {id: 'fsle-settings', format: 'float32', length: settings.length});",
      'parameters.write(settings);',
      'graph.add(new GPUFiniteSizeLyapunovExponent({',
      '  seeds, velocitiesStart, fieldWidth: 96, fieldHeight: 48, maximumSteps: 96,',
      '  parameters: parameters.importToGraph(graph),',
      '  output: {',
      "    fsle: createTransientView(graph, 'fsle', 'float32', seeds.length),",
      "    status: createTransientView(graph, 'fsle-status', 'uint32', seeds.length)",
      '  }',
      '}));'
    ].join('\n'),
    preview: {
      kind: 'raster',
      seed: 185,
      caption: 'Bright regions separate faster in a steady double gyre.'
    },
    related: ['lagrangian-finite-time-lyapunov-exponent', 'lagrangian-flow-map', 'residence-time'],
    reference: 'api/gpu-spatial-analysis/finite-size-lyapunov',
    maturity: 'experimental'
  },
  {
    id: 'vector-field-topology',
    symbol: 'GPUVectorFieldTopology',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Vector field topology',
    summary:
      'Maps instantaneous rotation and strain and classifies critical points in a velocity raster.',
    explanation:
      'Use a single velocity snapshot to locate vortex cores and saddles. The GPU computes gradients in the world basis and classifies isolated zeros of the bilinear velocity field. Read the status to check for ambiguous cells or a truncated point list.',
    dataTypes: {input: ['raster'], output: ['raster', 'points', 'table']},
    useCases: ['find-patterns', 'measure'],
    domains: ['hydrology', 'cartography'],
    params: [
      makeParam('grid', 'GPURasterMetadata', 'Grid dimensions, affine and pixel interpretation.', {
        required: true
      }),
      makeParam('u', 'GPURasterBand', 'Packed float32 x or eastward velocity band.', {
        required: true
      }),
      makeParam('v', 'GPURasterBand', 'Packed float32 y or northward velocity band.', {
        required: true
      }),
      makeParam('parameters', FLOAT, 'Ten packed float32 words for affine and tolerance.', {
        required: true
      }),
      makeParam(
        'cellSizeMode',
        'GPURasterCellSizeMode',
        'Uniform, geographic or Web Mercator ground spacing.',
        {default: "'uniform'"}
      ),
      makeParam(
        'spatialContext',
        'GPUSpatialContext',
        'Coordinate model required for geographic spacing.'
      ),
      makeParam(
        'output',
        'GPUVectorFieldTopologyOutput',
        'Caller-owned raster and compact point views.',
        {required: true}
      )
    ],
    outputs: [
      makeOutput(
        'diagnostics',
        'GraphDataView<"float32x4">',
        'Vorticity, divergence, Okubo–Weiss and Q per sample.'
      ),
      makeOutput('swirlingStrength', FLOAT, 'Imaginary eigenvalue magnitude per sample.'),
      makeOutput('validity', UINT, '1 for each usable diagnostic stencil.'),
      makeOutput(
        'criticalPoints',
        'GPUVectorFieldCriticalPoints',
        'Compact cell IDs, world positions, classes and status.'
      )
    ],
    example: `import {GPUCommandGraph, createTransientView} from '@luma.gl/graph/gpu-core';
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {GPUVectorFieldTopology, getGPUVectorFieldTopologyParameterValues} from '${IMPORT_PATH}';

const graph = new GPUCommandGraph(device, {id: 'topology'});
// Supply grid and packed u and v bands imported into graph.
const sampleCount = grid.width * grid.height;
const packed = getGPUVectorFieldTopologyParameterValues({}, grid);
const parameters = new GPUParameterBuffer(device, {id: 'controls', format: 'float32', length: packed.length});
const unresolvedCount = new GPUParameterBuffer(device, {id: 'unresolved', format: 'uint32', length: 1});
const view = <Format extends 'float32' | 'float32x2' | 'float32x4' | 'uint32'>(id: string, format: Format, length: number) => createTransientView(graph, id, format, length);
const word = (id: string) => view(id, 'uint32', 1);
graph.add(new GPUVectorFieldTopology({grid, u, v, parameters: parameters.importToGraph(graph), output: {
  diagnostics: view('diagnostics', 'float32x4', sampleCount),
  swirlingStrength: view('swirl', 'float32', sampleCount), validity: view('validity', 'uint32', sampleCount),
  criticalPoints: {
    ids: view('ids', 'uint32', 128), positions: view('positions', 'float32x2', 128), classes: view('classes', 'uint32', 128),
    status: {count: word('count'), requiredCount: word('required'), overflow: word('overflow'),
      unresolvedCount: unresolvedCount.importToGraph(graph), complete: word('complete')}
  }
}}));
const compiled = await graph.compileAsync();
parameters.write(packed);
compiled.encode(device.commandEncoder, {parameters: undefined});`,
    preview: {
      kind: 'raster',
      seed: 94,
      caption: 'Move a synthetic vortex and inspect its swirling strength and core.'
    },
    related: [
      'lagrangian-flow-map',
      'lagrangian-finite-time-lyapunov-exponent',
      'streamlines',
      'tensor-field-eigen'
    ],
    reference: LAGRANGIAN_REFERENCE,
    maturity: 'experimental'
  },
  {
    id: 'tensor-field-eigen',
    symbol: 'GPUTensorFieldEigen',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Tensor field eigendecomposition',
    summary:
      'Finds principal directions, signed eigenvalues and anisotropy in symmetric tensor fields.',
    explanation:
      'Use packed 2D or 3D tensors to inspect covariance or strain. With two gradient bands, the GPU averages their outer products in a local window. The demo draws ellipses from the resulting directions and semiaxes.',
    dataTypes: {input: ['raster', 'table'], output: ['table']},
    useCases: ['find-patterns', 'measure'],
    domains: ['cartography', 'remote-sensing'],
    params: [
      makeParam('dimension', '2 | 3', 'Tensor dimension. Gradient bands use 2.', {required: true}),
      makeParam('tensorCount', 'number', 'Number of rows on the packed tensor route.'),
      makeParam('tensors', FLOAT, 'Packed upper triangles on the tensor route.'),
      makeParam(
        'gradient',
        'GPUTensorFieldEigenRasterGradient',
        'Grid and gradient bands. Smoothing radius defaults to 0 cells.'
      ),
      makeParam('maximumIterations', 'number', 'Local Jacobi sweep budget from 0 to 10.', {
        default: '10'
      }),
      makeParam('parameters', FLOAT, 'One packed convergence tolerance, default 1e-6.', {
        required: true
      }),
      makeParam('mask', UINT, 'Nonzero keeps an output row.'),
      makeParam(
        'output',
        'GPUTensorFieldEigenOutput',
        'Caller-owned views for six result fields.',
        {required: true}
      )
    ],
    outputs: [
      makeOutput('eigenvalues', FLOAT, 'Signed values in descending order.'),
      makeOutput('eigenvectors', FLOAT, 'Right-handed unit basis in contiguous columns.'),
      makeOutput('axes', FLOAT, 'Semiaxes from the square root of each absolute eigenvalue.'),
      makeOutput(
        'anisotropy',
        'GraphDataView<"float32x4">',
        'Fractional anisotropy and three Westin shape coefficients.'
      ),
      makeOutput(
        'superquadric',
        'GraphDataView<"float32x4">',
        'Shape tuple (alpha, beta, betaPrime, poleAxis) in the eigenbasis.'
      ),
      makeOutput('validity', UINT, 'Per-row validity, convergence, limit and iteration count bits.')
    ],
    example: `import {GPUCommandGraph, createTransientView} from '@luma.gl/graph/gpu-core';
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {GPUTensorFieldEigen, getGPUTensorFieldEigenParameterValues} from '${IMPORT_PATH}';

const graph = new GPUCommandGraph(device, {id: 'tensor-field'});
// Import two co-registered gradient bands (column and row) into graph.
const cellCount = grid.width * grid.height;
const parameters = new GPUParameterBuffer(device, {id: 'tolerance', format: 'float32', length: 1});
const view = <Format extends 'float32' | 'float32x4' | 'uint32'>(id: string, format: Format, length: number) => createTransientView(graph, id, format, length);
graph.add(new GPUTensorFieldEigen({
  dimension: 2, gradient: {grid, column, row, smoothingRadius: 2},
  parameters: parameters.importToGraph(graph),
  output: {
    eigenvalues: view('eigenvalues', 'float32', 2 * cellCount),
    eigenvectors: view('eigenvectors', 'float32', 4 * cellCount),
    axes: view('axes', 'float32', 2 * cellCount),
    anisotropy: view('anisotropy', 'float32x4', cellCount),
    superquadric: view('superquadric', 'float32x4', cellCount),
    validity: view('validity', 'uint32', cellCount)
  }
}));
const compiled = await graph.compileAsync();
parameters.write(getGPUTensorFieldEigenParameterValues());
compiled.encode(device.commandEncoder, {parameters: undefined});`,
    preview: {
      kind: 'raster',
      seed: 95,
      caption: 'Ellipses show principal directions and semiaxes of local structure tensors.'
    },
    related: ['vector-field-topology', 'line-integral-convolution'],
    reference: LAGRANGIAN_REFERENCE,
    maturity: 'experimental'
  }
];
