// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// Run named controls without a package build. Each stdout line is a measured result.
import {build} from 'esbuild';
import {fileURLToPath} from 'node:url';
const root = fileURLToPath(new URL('../../', import.meta.url));
const bundle = await build({
  stdin: {
    contents: `
export * from './modules/analysis/test/gpu-raster/vertical-slice-waves/plunging-fixture';
export * from './scripts/experiments/vertical-slice-diagnostics';
export * from './scripts/experiments/vertical-slice-qualification';
`,
    resolveDir: root
  },
  bundle: true,
  format: 'esm',
  write: false
});
const {
  runPlungingWave,
  measureIncident,
  measureRunup,
  measureFroude,
  measureExterior,
  measureBedRest,
  checkExteriorGauge,
  measureImpact,
  measureWedge,
  measureRecompression,
  measurePeriodic,
  measureBoundary,
  measureBeachRest,
  measureOutfall,
  measureShoreEnvelope
} = await import(
  `data:text/javascript;base64,${Buffer.from(bundle.outputFiles[0].contents).toString('base64')}`
);

const acousticStep = (cellSize, soundSpeed) => (0.4 * cellSize) / (soundSpeed + 6);
const commonStep = acousticStep(0.1, 140);
const beachCases = {
  nodalHistory: [0.1, {soundSpeed: 32, volumeHistory: 'retain'}],
  legacy10: [0.1, {soundSpeed: 32}],
  legacy5: [0.05, {soundSpeed: 32}],
  'legacy2.5': [0.025, {soundSpeed: 32}],
  short32: [0.1, {soundSpeed: 32, timeStep: acousticStep(0.1, 70)}],
  legacy9: [0.1, {soundSpeed: 32, particlesPerAxis: 3}],
  contact5: [0.05, {soundSpeed: 32, bedContact: 'interpolated'}],
  'contact5-half': [
    0.05,
    {soundSpeed: 32, timeStep: acousticStep(0.05, 32) / 2, bedContact: 'interpolated'}
  ],
  contact10: [0.1, {soundSpeed: 32, bedContact: 'interpolated'}],
  'contact2.5': [0.025, {soundSpeed: 32, bedContact: 'interpolated'}],
  'legacy-shift': [0.1, {soundSpeed: 32, floorOffset: 0.05}],
  reference: [0.1, {soundSpeed: 70}],
  soft: [0.1, {soundSpeed: 35, timeStep: commonStep}],
  middle: [0.1, {soundSpeed: 70, timeStep: commonStep}],
  stiff: [0.1, {soundSpeed: 140, timeStep: commonStep}],
  ppc9: [0.1, {soundSpeed: 70, particlesPerAxis: 3}],
  ppc16: [0.1, {soundSpeed: 70, particlesPerAxis: 4}],
  'half-step': [0.1, {soundSpeed: 70, timeStep: acousticStep(0.1, 70) / 2}],
  flip: [0.1, {soundSpeed: 70, flipFraction: 0.95}],
  interpolated: [0.1, {soundSpeed: 70, bedContact: 'interpolated'}],
  shifted: [0.1, {soundSpeed: 70, floorOffset: 0.05}]
};
const cases = process.argv.slice(2);
const caseNames = [
  ...Object.keys(beachCases),
  ...['10', '5', '2.5'].map(spacing => 'exterior' + spacing),
  ...['10', '5'].flatMap(spacing =>
    [
      'flat',
      'toe',
      'flat-face',
      'toe-face',
      'toe-face-contact',
      'rest-flat',
      'rest-slope',
      'rest-interpolated'
    ].map(prefix => prefix + spacing)
  ),
  ...['nodal', 'interpolated'].flatMap(contact =>
    ['pulse', 'rest'].map(wave => 'runup-' + contact + '-' + wave)
  ),
  'scale',
  'scale-contact',
  'gauge-check',
  ...['retain', 'reset'].flatMap(mode =>
    ['10', '5', '2.5'].flatMap(grid =>
      [6, 10].map(bound => 'break-' + mode + '-' + grid + '-' + bound)
    )
  ),
  ...['retain', 'reset'].flatMap(mode =>
    ['10', '5', '2.5'].map(grid => 'wedge-' + mode + '-' + grid)
  ),
  ...['flat', 'no-pressure', 'half-step', 'dense', 'shifted'].map(control => 'wedge-' + control),
  'compression-retain',
  'compression-reset',
  'swash-retain-pulse',
  'swash-retain-rest',
  'swash-reset-pulse',
  'swash-reset-rest',
  ...['interpolated', 'nodal'].flatMap(contact =>
    ['reset', 'retain'].flatMap(history =>
      ['10', '5'].map(spacing => 'beach-rest-' + contact + '-' + history + '-' + spacing)
    )
  ),
  'periodic',
  'periodic-characteristic',
  'boundary-velocity',
  'boundary-characteristic',
  'scale-retained',
  'shore-envelope-10',
  'shore-envelope-5',
  'shore-envelope-2.5',
  'impact-half-step',
  'impact-headroom',
  'outfall',
  'impact5',
  'impact10'
];
if (!cases.length || cases.includes('--list')) {
  console.log(
    'Run node scripts/experiments/vertical-slice-controls.mjs <case> [...]. Available cases:'
  );
  console.log(caseNames.join(' '));
  process.exit(0);
}
for (const name of cases) {
  const started = performance.now();
  try {
    if (!caseNames.includes(name)) throw new Error('Unknown control: ' + name);
    let result;
    if (/^(flat|toe)(-face)?(-contact)?(10|5)$/.test(name))
      result = measureIncident(
        name.endsWith('10') ? 0.1 : 0.05,
        name.startsWith('toe'),
        name.includes('-face'),
        name.includes('-contact') ? 'interpolated' : 'nodal'
      );
    else if (/^runup-(nodal|interpolated)-(pulse|rest)$/.test(name))
      result = measureRunup(name.split('-')[1], name.endsWith('-pulse'));
    else if (/^rest-(flat|slope|interpolated)(10|5)$/.test(name))
      result = measureBedRest(
        name.endsWith('10') ? 0.1 : 0.05,
        name.includes('interpolated') ? 'interpolated' : 'nodal',
        !name.includes('flat')
      );
    else if (name.startsWith('beach-rest-')) {
      const [contact, history, spacing] = name.slice(11).split('-');
      result = measureBeachRest(Number(spacing) / 100, contact, history);
    } else if (name === 'periodic' || name === 'periodic-characteristic')
      result = measurePeriodic(name === 'periodic' ? 'velocity' : 'characteristic');
    else if (name.startsWith('boundary-')) result = measureBoundary(name.slice(9));
    else if (name.startsWith('break-')) {
      const [, mode, grid, bound] = name.split('-');
      result = measureImpact(Number(grid) / 100, mode, Number(bound));
    } else if (name.startsWith('wedge-')) {
      const parts = name.slice(6);
      const [mode, grid] = parts.match(/^(retain|reset)-/) ? parts.split('-') : [parts, undefined];
      result = measureWedge(
        Number(grid ?? 10) / 100,
        mode === 'dense' ? 4 : 2,
        mode === 'reset' ? 'reset' : 'retain',
        grid ? 'normal' : mode
      );
    } else if (name.startsWith('compression-')) result = measureRecompression(name.split('-')[1]);
    else if (name.startsWith('swash-'))
      result = measureRunup('interpolated', name.endsWith('pulse'), name.split('-')[1]);
    else if (name.startsWith('shore-envelope-'))
      result = measureShoreEnvelope(Number(name.slice(15)) / 100);
    else if (name === 'scale-retained') result = measureFroude(true, true);
    else if (name === 'impact-headroom') result = measureImpact(0.1, 'retain', 10, 6, 1, 3);
    else if (name === 'impact-half-step') result = measureImpact(0.05, 'retain', 10, 6, 0.5);
    else if (name === 'outfall') result = measureOutfall();
    else if (name.startsWith('impact')) result = measureImpact(name === 'impact5' ? 0.05 : 0.1);
    else if (name === 'gauge-check') result = checkExteriorGauge();
    else if (name === 'scale' || name === 'scale-contact')
      result = measureFroude(name === 'scale-contact');
    else {
      const exterior = name.startsWith('exterior') || name.startsWith('contact');
      const [cellSize, control] = beachCases[exterior ? name.replace('exterior', 'legacy') : name];
      const faceSamples = [];
      const onSample = exterior
        ? (model, props, crestX) => {
            if (model.time < 3 || crestX < 15) return;
            faceSamples.push({time: model.time, ...measureExterior(model, props, crestX)});
          }
        : undefined;
      result = runPlungingWave(cellSize, undefined, 0.45, {
        ...control,
        recordFailure: true,
        onSample,
        windowWidth: name.endsWith('2.5') && exterior ? 28 : 31,
        windowHeight: name.endsWith('2.5') && exterior ? 1.65 : 2,
        sampleSeconds: 1 / 95,
        endTime: 6
      });
      if (exterior) {
        const atTangent = faceSamples.find(
          frame => frame.time === result.firstMarkerReversal?.time
        );
        const first = faceSamples.find(frame => frame.peakReach >= cellSize);
        const index = faceSamples.findIndex(
          (frame, index) =>
            frame.peakReach > 0 &&
            faceSamples[index + 1]?.peakReach > 0 &&
            faceSamples[index + 2]?.peakReach > 0
        );
        result.exterior = {
          atTangent,
          incipient: faceSamples[index],
          first,
          last: faceSamples.at(-1)
        };
      }
    }
    if (result.failure) process.exitCode = 1;
    console.log(JSON.stringify({name, seconds: (performance.now() - started) / 1000, result}));
  } catch (error) {
    console.log(
      JSON.stringify({name, seconds: (performance.now() - started) / 1000, error: String(error)})
    );
    process.exitCode = 1;
  }
}
