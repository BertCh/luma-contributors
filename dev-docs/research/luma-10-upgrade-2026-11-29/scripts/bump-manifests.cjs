// Moves every workspace manifest to luma.gl 10.0.0, math.gl 5.0.5, loaders.gl 5.0.3 and deck.gl 10.0.0-alpha.3.
const fs = require('fs');
const path = require('path');
const repo = process.argv[2];
const LUMA = '10.0.0', MATH = '5.0.5', LOADERS = '5.0.3', DECK = '10.0.0-alpha.3', DECK_COMMUNITY = '10.0.0-alpha.4';
const manifests = ['package.json', 'modules/analysis/package.json', 'modules/lenses/package.json', 'modules/kepler/package.json', 'examples/deck/kepler-compute/package.json', 'examples/deck/spatial-analysis-explorer/package.json', 'examples/deck/spatial-analysis-showcase/package.json', 'examples/splat/analysis-lab/package.json', 'website/package.json'];
const sortKeys = object => Object.fromEntries(Object.entries(object).sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0)));
for (const relative of manifests) {
  const file = path.join(repo, relative);
  const text = fs.readFileSync(file, 'utf8');
  const manifest = JSON.parse(text);
  const isPackage = relative.startsWith('modules/');
  const usesGeometry = relative === 'package.json' || relative.includes('kepler-compute');
  for (const section of ['dependencies', 'devDependencies', 'peerDependencies']) {
    const dependencies = manifest[section];
    if (!dependencies) continue;
    for (const name of Object.keys(dependencies)) {
      const value = dependencies[name];
      if (/^@luma\.gl\//.test(name)) dependencies[name] = section === 'peerDependencies' ? `~${LUMA}` : LUMA;
      else if (name === '@math.gl/arrow') delete dependencies[name];
      else if (name === '@math.gl/web-mercator') delete dependencies[name];
      else if (/^@math\.gl\//.test(name)) dependencies[name] = isPackage ? `^${MATH}` : MATH;
      else if (/^@loaders\.gl\//.test(name) && /^5\.0\.0-beta/.test(value)) dependencies[name] = LOADERS;
      else if (/^@deck\.gl\//.test(name) && value === '10.0.0-alpha.1') dependencies[name] = DECK;
      else if (name === '@deck.gl/core' && value.includes('10.0.0-alpha.1')) dependencies[name] = DECK;
      else if (/^@deck\.gl-community\//.test(name) && value === '10.0.0-alpha.1') dependencies[name] = DECK_COMMUNITY;
    }
    if (section !== 'peerDependencies' && usesGeometry && (section === 'devDependencies') === (relative === 'package.json') && dependencies['@math.gl/core']) dependencies['@math.gl/geometry'] = MATH;
    manifest[section] = sortKeys(dependencies);
  }
  if (manifest.resolutions) {
    const resolutions = manifest.resolutions;
    for (const name of Object.keys(resolutions)) {
      if (/^@luma\.gl\//.test(name)) resolutions[name] = LUMA;
      else if (/^@math\.gl\/.*beta/.test(name)) delete resolutions[name];
      else if (name.includes('10.0.0-alpha.1')) delete resolutions[name];
    }
  }
  const output = JSON.stringify(manifest, null, 2) + '\n';
  if (output !== text) { fs.writeFileSync(file, output); console.log('updated', relative); }
}
