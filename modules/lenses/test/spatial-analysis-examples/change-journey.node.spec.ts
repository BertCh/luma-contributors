// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUCommandGraph, createTransientView} from '@luma.gl/graph/gpu-core';
import {build} from 'esbuild';
import {expect, it, vi} from 'vitest';
import demoSource from '../../../../examples/deck/spatial-analysis-showcase/src/scenes/change-journey/change-journey-demo.ts?raw';
import {
  loadChangeJourneyWindows,
  planChangeJourney,
  type ChangeJourneyInput
} from '../../../../examples/deck/spatial-analysis-showcase/src/scenes/change-journey/change-journey-input';
import {
  GPURasterBFASTMonitor,
  type GPURasterBFASTMonitorProps
} from '../../../analysis/src/raster-analysis/raster-time-series/gpu-raster-bfast-monitor';
import {
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../../analysis/test/utils/gpu-contributor-test-utils';
import reference from './change-journey-reference.json';
import {COG_FIXTURE_URL, getCogFixtureResponse} from './cog-window-reference';

// The shared packed fixture's four 15-bit samples, with a Rasterio-authored UTM affine.
const PACKED_AREA_TIFF =
  'SUkqAAgAAAAPAAABAwABAAAABAAAAAEBAwABAAAAAQAAAAIBAwABAAAADwAAAAMBAwABAAAAAQAAAAYB' +
  'AwABAAAAAQAAABEBBAABAAAAaAEAABUBAwABAAAAAQAAABYBAwABAAAAAQAAABcBBAABAAAACAAAABwB' +
  'AwABAAAAAQAAAFMBAwABAAAAAQAAAA6DDAADAAAAwgAAAIKEDAAGAAAA2gAAAK+HAwAgAAAACgEAALGH' +
  'AgAeAAAASgEAAAAAAAAAAAAAAAAAQAAAAAAAAAhAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA' +
  'AAAAAAAAgIQeQQAAAAAAwJJAAAAAAAAAAAABAAEAAAAHAAAEAAABAAEAAQQAAAEAAQACBLGHFgAAAAEI' +
  'sYcHABYABggAAAEAjiMADAAAAQBifwQMAAABACkjV0dTIDg0IC8gVVRNIHpvbmUgMTBOfFdHUyA4NHwA' +
  'AArA5//wAHA=';
const PACKED_POINT_TIFF =
  'SUkqAAgAAAAPAAABAwABAAAABAAAAAEBAwABAAAAAQAAAAIBAwABAAAADwAAAAMBAwABAAAAAQAAAAYB' +
  'AwABAAAAAQAAABEBBAABAAAAaAEAABUBAwABAAAAAQAAABYBAwABAAAAAQAAABcBBAABAAAACAAAABwB' +
  'AwABAAAAAQAAAFMBAwABAAAAAQAAAA6DDAADAAAAwgAAAIKEDAAGAAAA2gAAAK+HAwAgAAAACgEAALGH' +
  'AgAeAAAASgEAAAAAAAAAAAAAAAAAQAAAAAAAAAhAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA' +
  'AAAAAAAAhIQeQQAAAAAAupJAAAAAAAAAAAABAAEAAAAHAAAEAAABAAEAAQQAAAEAAgACBLGHFgAAAAEI' +
  'sYcHABYABggAAAEAjiMADAAAAQBifwQMAAABACkjV0dTIDg0IC8gVVRNIHpvbmUgMTBOfFdHUyA4NHwA' +
  'AArA5//wAHA=';

/** Bridge the browser FileReader calls made by the TIFF decoder to Node's Blob reads. */
class BlobFileReader {
  onload?: (event: {target: {result: ArrayBuffer}}) => void;
  onerror?: (error: unknown) => void;

  readAsArrayBuffer(blob: Blob): void {
    void blob.arrayBuffer().then(
      result => this.onload?.({target: {result}}),
      error => this.onerror?.(error)
    );
  }
}

function makePlan(): ChangeJourneyInput {
  return {
    grid: {
      width: 2,
      height: 1,
      affine: [10, 0, 500000, 0, -20, 4200000],
      pixelInterpretation: 'area',
      coordinateReferenceSystem: {authority: 'EPSG:32610'}
    },
    periods: [1000, 2000, 3000].map(timeMilliseconds => ({
      timeMilliseconds,
      acquisitions: [
        {
          datasetId: 'synthetic',
          source: 'https://example.test/monitoring.tif',
          window: [0, 0, 2, 1],
          band: 0,
          timeMilliseconds
        }
      ]
    })),
    zones: {datasetId: 'zones', ids: ['unit'], rows: Uint32Array.of(0, 0xffffffff)},
    historySliceCount: 2,
    criticalValue: 2
  };
}

it('snapshots geometry, periods and administrative assignment before an asynchronous read', () => {
  const input = makePlan();
  const plan = planChangeJourney(input);
  input.grid.width = 9;
  input.periods[0].acquisitions[0].timeMilliseconds = -2;
  input.zones.rows[0] = 11;
  expect(plan.grid.width).toBe(2);
  expect(plan.periods[0].acquisitions[0].timeMilliseconds).toBe(1000);
  expect(Array.from(plan.zones.rows)).toEqual([0, 0xffffffff]);
  expect(plan.cellArea).toBe(200);
  expect(plan.polygonCapacity).toBe(2);
});

it('keeps neighboring tiles at the same acquisition time in caller order', () => {
  const input = makePlan();
  const [west] = input.periods[0].acquisitions;
  input.periods[0].acquisitions = [
    {...west, datasetId: 'west'},
    {...west, datasetId: 'east'}
  ];
  expect(
    planChangeJourney(input).periods[0].acquisitions.map(({datasetId, timeMilliseconds}) => [
      datasetId,
      timeMilliseconds
    ])
  ).toEqual([
    ['west', 1000],
    ['east', 1000]
  ]);
});

it('lets the story checker bundle the demo without a TIFF loader', async () => {
  const result = await build({
    stdin: {contents: demoSource, loader: 'ts', sourcefile: 'change-journey-demo.ts'},
    bundle: true,
    format: 'cjs',
    platform: 'node',
    write: false,
    logLevel: 'silent',
    plugins: [
      {
        name: 'stub-demo-input',
        setup(builder) {
          builder.onResolve({filter: /^\.\/change-journey-input$/}, args => ({
            path: args.path,
            external: true
          }));
        }
      }
    ]
  });
  expect(result.outputFiles[0].text).toContain('change-journey-west.tif?no-inline');
  expect(result.outputFiles[0].text).toContain('change-journey-east.tif?no-inline');
});

function loadFixtureWindows(
  source: string | Blob,
  window: ChangeJourneyInput['periods'][number]['acquisitions'][number]['window'] = [1, 0, 4, 1]
) {
  const input = makePlan();
  for (const {
    acquisitions: [acquisition]
  } of input.periods) {
    acquisition.source = source;
    acquisition.window = window;
  }
  return loadChangeJourneyWindows(planChangeJourney(input));
}

it('uses the shared packed fallback for the journey range URL and Blob', async () => {
  const bytes = Uint8Array.from(atob(PACKED_AREA_TIFF), character => character.charCodeAt(0));
  const fetch = vi.fn((_url: string, request?: RequestInit) => {
    expect(request?.redirect).toBe('error');
    const interval = /^bytes=(\d+)-(\d+)$/.exec(new Headers(request?.headers).get('Range') ?? '');
    expect(interval).not.toBeNull();
    const start = Number(interval![1]);
    const end = Math.min(Number(interval![2]), bytes.length - 1);
    return start > end
      ? new Response(null, {status: 416, headers: {'Content-Range': `bytes */${bytes.length}`}})
      : new Response(bytes.slice(start, end + 1), {
          status: 206,
          headers: {'Content-Range': `bytes ${start}-${end}/${bytes.length}`}
        });
  });
  vi.stubGlobal('fetch', fetch);
  vi.stubGlobal('FileReader', BlobFileReader);
  try {
    for (const source of [COG_FIXTURE_URL, new Blob([bytes])]) {
      const periods = await loadFixtureWindows(source);
      expect(periods).toHaveLength(3);
      for (const [raster] of periods) {
        expect(raster).toMatchObject({width: 3, height: 1, transform: [2, 0, 500002, 0, -3, 1200]});
        expect(Array.isArray(raster.data)).toBe(true);
        expect(raster.data).toHaveLength(1);
        expect(raster.data[0]).toEqual(Uint16Array.of(12345, 32766, 7));
      }
      await expect(loadFixtureWindows(source, [1, 0, 5, 1])).rejects.toThrow(
        'acquisitions.window must stay within the native grid'
      );
    }
    expect(fetch).toHaveBeenCalled();
  } finally {
    vi.unstubAllGlobals();
  }
});

it('uses the shared redirect and byte-range policy for a native tiled URL', async () => {
  const fetch = vi.fn((_url: string, request?: RequestInit) => {
    expect(request?.redirect).toBe('error');
    return getCogFixtureResponse(request, 'sparseTiles');
  });
  vi.stubGlobal('fetch', fetch);
  try {
    const periods = await loadFixtureWindows(COG_FIXTURE_URL, [4, 0, 6, 1]);
    for (const [raster] of periods) expect(raster.data).toEqual([Uint8Array.of(14, 15)]);
    expect(fetch).toHaveBeenCalled();
  } finally {
    vi.unstubAllGlobals();
  }
});

it('checks the original metadata even when it comes from the packed-pixel path', async () => {
  const pointBytes = Uint8Array.from(atob(PACKED_POINT_TIFF), character => character.charCodeAt(0));
  vi.stubGlobal('FileReader', BlobFileReader);
  vi.stubGlobal('fetch', (_url: string, request?: RequestInit) =>
    getCogFixtureResponse(request, 'packed')
  );
  try {
    await expect(loadFixtureWindows(new Blob([pointBytes]))).rejects.toThrow(
      'georeferenced native area grid'
    );
    await expect(loadFixtureWindows(COG_FIXTURE_URL)).rejects.toThrow(
      'georeferenced native area grid'
    );
  } finally {
    vi.unstubAllGlobals();
  }
});

it('emits the constant-history and finite-crossing guards only when BFAST opts in', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const view = <Format extends 'float32' | 'uint32' | 'uint32x2'>(
      name: string,
      format: Format,
      length: number
    ) => createTransientView(graph, name, format, length);
    const props = {
      cellCount: 1,
      sliceCount: 10,
      historySliceCount: 9,
      harmonicCount: 0,
      includeTrend: false,
      values: view('values', 'float32', 10),
      parameters: view('parameters', 'float32', 3),
      dateAxis: {
        acquisitionTimes: view('times', 'uint32x2', 10),
        temporalContext: {
          unit: 'second',
          epoch: 0n,
          encoding: 'int64-words',
          axis: {kind: 'irregular'}
        }
      },
      output: {
        coefficients: view('coefficients', 'float32', 1),
        scores: view('scores', 'float32', 2),
        cellSummary: view('summary', 'uint32', 3)
      }
    } satisfies GPURasterBFASTMonitorProps;
    const source = (monitor: GPURasterBFASTMonitor) =>
      getParsedKernelSources(monitor.getCommandNodes(graph)).configurations[0].source;
    const defaults = source(new GPURasterBFASTMonitor(props));
    expect(defaults).toBe(source(new GPURasterBFASTMonitor({...props, strictMonitoring: false})));
    expect(defaults).not.toContain('constantHistory');
    expect(defaults).not.toContain('if (finite(processValue))');
    const strict = source(new GPURasterBFASTMonitor({...props, strictMonitoring: true}));
    expect(strict).toContain('if (!constantHistory) { fit = leastSquares(design, response); }');
    expect(strict).toContain('if (finite(processValue))');
    expect(
      () => new GPURasterBFASTMonitor({...props, strictMonitoring: 1 as unknown as boolean})
    ).toThrow('strictMonitoring must be a boolean when supplied');
  } finally {
    device.destroy();
  }
});

const invalidPlans: [string, (input: ChangeJourneyInput) => void, RegExp][] = [
  [
    'invalid width',
    input => {
      input.grid.width = 0;
    },
    /^change-journey grid.width.*\[1, 65536\]/
  ],
  [
    'invalid height',
    input => {
      input.grid.height = 0;
    },
    /^change-journey grid.height.*\[1, 65536\]/
  ],
  [
    'large grid',
    input => {
      input.grid.height = 65536;
    },
    /^change-journey grid cell count.*\[1, 65536\]/
  ],
  [
    'point grid',
    input => {
      input.grid.pixelInterpretation = 'point';
    },
    /^change-journey grid must have.*area/
  ],
  [
    'singular grid',
    input => {
      input.grid.affine = [10, 0, 0, 0, 0, 0];
    },
    /^change-journey grid.affine.*cell area/
  ],
  [
    'missing CRS',
    input => {
      delete input.grid.coordinateReferenceSystem;
    },
    /^change-journey grid.coordinateReferenceSystem.authority/
  ],
  [
    'too few periods',
    input => {
      input.periods = input.periods.slice(0, 2);
    },
    /^change-journey periods.length.*\[3, 32\]/
  ],
  [
    'short history',
    input => {
      input.historySliceCount = 1;
    },
    /^change-journey historySliceCount.*\[2, 2\]/
  ],
  [
    'no monitoring',
    input => {
      input.historySliceCount = 3;
    },
    /^change-journey historySliceCount.*\[2, 2\]/
  ],
  [
    'invalid bandwidth',
    input => {
      input.bandwidth = 0;
    },
    /^change-journey bandwidth.*\(0, 1\]/
  ],
  [
    'invalid threshold',
    input => {
      input.criticalValue = Infinity;
    },
    /^change-journey criticalValue.*finite/
  ],
  [
    'invalid geometry capacity',
    input => {
      input.polygonCapacity = 3;
    },
    /^change-journey polygonCapacity.*\[1, 2\]/
  ],
  [
    'missing zones',
    input => {
      input.zones.ids = [];
    },
    /^change-journey zones.ids.length.*\[1, 65536\]/
  ],
  [
    'repeated zone identity',
    input => {
      input.zones.ids = ['same', 'same'];
    },
    /^change-journey zones.*unique/
  ],
  [
    'sparse zone identities',
    input => {
      input.zones.ids = new Array<string>(1);
    },
    /^change-journey zones.*nonempty IDs/
  ],
  [
    'unknown zone',
    input => {
      input.zones.rows[0] = 1;
    },
    /^change-journey zones.rows.*supplied zone row/
  ],
  [
    'unordered dates',
    input => {
      input.periods[1].timeMilliseconds = 1000;
    },
    /^change-journey periods.*strictly increasing/
  ],
  [
    'empty composite',
    input => {
      input.periods[1].acquisitions = [];
    },
    /^change-journey periods\[1\].acquisitions.length.*\[1, 8\]/
  ],
  [
    'missing dataset identity',
    input => {
      input.periods[0].acquisitions[0].datasetId = '';
    },
    /^change-journey acquisitions.datasetId.*nonempty/
  ],
  [
    'missing source',
    input => {
      input.periods[0].acquisitions[0].source = '';
    },
    /^change-journey acquisitions.source.*URL or a Blob/
  ],
  [
    'invalid band',
    input => {
      input.periods[0].acquisitions[0].band = -1;
    },
    /^change-journey acquisitions.band.*\[0, 4294967295\]/
  ],
  [
    'empty window',
    input => {
      input.periods[0].acquisitions[0].window = [1, 1, 1, 2];
    },
    /^change-journey acquisitions.window.*65536 cells/
  ],
  [
    'observation at the prior period end',
    input => {
      input.periods[1].acquisitions[0].timeMilliseconds = 1000;
    },
    /^change-journey acquisitions.timeMilliseconds.*prior period end/
  ],
  [
    'descending observations in one period',
    input => {
      const [acquisition] = input.periods[1].acquisitions;
      input.periods[1].acquisitions = [acquisition, {...acquisition, timeMilliseconds: 1900}];
    },
    /^change-journey acquisitions.timeMilliseconds.*nondecreasing order/
  ],
  [
    'future observation',
    input => {
      input.periods[0].acquisitions[0].timeMilliseconds = 1001;
    },
    /^change-journey acquisitions.timeMilliseconds.*this period end/
  ],
  [
    'too many observations',
    input => {
      input.periods = Array.from({length: 9}, (_, period) => ({
        timeMilliseconds: 8 * period + 7,
        acquisitions: Array.from({length: 8}, (_, acquisition) => ({
          ...input.periods[0].acquisitions[0],
          timeMilliseconds: 8 * period + acquisition
        }))
      }));
    },
    /^change-journey acquisition count.*\[3, 64\]/
  ]
];

it.each(invalidPlans)('refuses %s', (_name, invalidate, message) => {
  const input = makePlan();
  invalidate(input);
  expect(() => planChangeJourney(input)).toThrow(message);
});

it('pins independent answers for missing support, first crossings, diagonal objects and area', () => {
  expect(reference.aligned[4][1].slice(0, 5)).toEqual([null, 11, 11, null, 11]);
  expect(reference.composites[3]).toEqual([8, 10, 12, 10, 9, 10, 10]);
  expect(reference.composites[14]).toEqual([8, 10, 12, 10, 10, null, 30]);
  expect(reference.cellSummary[4]).toEqual([0xffffffff, 1, 1]);
  expect(reference.cellSummary[5]).toEqual([0xffffffff, 0, 3]);
  expect(reference.cellSummary[14]).toEqual([6, 0, 4]);
  expect(reference.cellSummary[21]).toEqual([5, 0, 4]);
  expect(reference.process[14][1]).toBeNull();
  expect(reference.process[14][2]).toBeCloseTo(20 / (Math.sqrt(8 / 3) * 2), 12);
  expect(reference.monitoredValidity[23]).toBe(0);
  expect(reference.labels[14]).toBe(2);
  expect(reference.labels[21]).toBe(22);
  expect(reference.objects.map(object => object.area)).toEqual([600, 100]);
  expect(reference.zones.map(zone => zone.changedArea)).toEqual([300, 400, 0, 0]);
});
