// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {spawnSync} from 'node:child_process';
import {mkdirSync, mkdtempSync, readFileSync, rmSync, symlinkSync, writeFileSync} from 'node:fs';
import {isBuiltin} from 'node:module';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {fileURLToPath} from 'node:url';
import {build, type BuildOptions} from 'esbuild';
import {expect, test} from 'vitest';

test('bundles the GeoTIFF auto decoder with the consumer peer and opens the compressed preview', async () => {
  const consumer = mkdtempSync(join(tmpdir(), 'react-geotiff-consumer-'));
  try {
    const source = fileURLToPath(new URL('../src/workspace/import-raster.ts', import.meta.url));
    const sample = fileURLToPath(
      new URL(
        '../../../examples/deck/spatial-analysis-showcase/src/scenes/change-journey/change-journey-west.tif',
        import.meta.url
      )
    );
    const output = join(consumer, 'preview.cjs');
    const options: BuildOptions = {
      bundle: true,
      platform: 'node',
      outfile: output,
      logLevel: 'silent',
      stdin: {
        contents: `import {readFileSync} from 'node:fs';
          import {importRaster} from ${JSON.stringify(source)};
          const bytes = Uint8Array.from(readFileSync(process.argv[2]));
          importRaster(bytes.buffer).then(preview => console.log(JSON.stringify(preview)));`,
        resolveDir: consumer
      },
      plugins: [
        {
          name: 'resolve-consumer-geotiff-peer',
          setup(builder) {
            builder.onResolve({filter: /^geotiff$/}, ({kind, pluginData}) => {
              if (pluginData === consumer) return;
              // Resolve the compatibility peer from the consumer, even when the adapter comes
              // from this checkout and could otherwise see its hoisted development dependency.
              return builder.resolve('geotiff', {kind, resolveDir: consumer, pluginData: consumer});
            });
          }
        }
      ]
    };
    await expect(build(options)).rejects.toThrow(/Could not resolve "geotiff"/);

    const peer = fileURLToPath(new URL('../../../node_modules/geotiff', import.meta.url));
    const {version} = JSON.parse(readFileSync(join(peer, 'package.json'), 'utf8'));
    expect(version).toBe('2.1.3');
    writeFileSync(
      join(consumer, 'package.json'),
      JSON.stringify({dependencies: {geotiff: version}})
    );
    mkdirSync(join(consumer, 'node_modules'));
    symlinkSync(peer, join(consumer, 'node_modules/geotiff'), 'dir');
    const {metafile} = await build({...options, metafile: true});
    const outputs = Object.values(metafile.outputs);
    expect(outputs.flatMap(({imports}) => imports).every(({path}) => isBuiltin(path))).toBe(true);

    const result = spawnSync(process.execPath, [output, sample], {
      cwd: consumer,
      encoding: 'utf8',
      timeout: 10000
    });
    expect(result.status, result.stderr).toBe(0);
    const preview = JSON.parse(result.stdout);
    expect(preview.features).toHaveLength(24);
    expect(Object.keys(preview.features[0].properties)).toHaveLength(7);
    expect(preview.details).toContain('EPSG:32610');
    expect(preview.details).toContain('EPSG:4326');
    expect(preview.confirmation).toBe('Use the resampled grid for analysis');
  } finally {
    rmSync(consumer, {recursive: true, force: true});
  }
}, 15000);
