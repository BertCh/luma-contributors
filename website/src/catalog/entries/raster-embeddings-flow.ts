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
