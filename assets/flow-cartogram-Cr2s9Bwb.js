import{a as e,i as t,n,r,t as i}from"./gpu-fft2d-CUYMhBAd.js";import{A as a,C as o,D as s,N as c,_ as l,d as u,j as d,v as f,w as p,x as m}from"./gpu-contributor-utils-OuVhDNj4.js";import{i as h,l as g}from"./raster-band-utils-CSuUYOxG.js";import{b as _,s as v}from"./spatial-context-DmS4L1rK.js";import{c as y,d as b,n as x}from"./construction-snapshot-DoJVhTks.js";import{a as S}from"./graph-chunk-dispatch-DLy3DHz3.js";import{n as C}from"./raster-grid-metadata-DO6MhI3g.js";import{t as ee}from"./spatial-output-validation-j0DABPkV.js";import{t as w}from"./gpu-reduction-3lRYdrui.js";import{rt as te}from"./dist-DkmyNt-b.js";import{t as T}from"./gpu-segmented-reduction-CKOHljCl.js";import{d as E,o as ne,s as D,t as re,u as ie}from"./wgsl-kernel-nodes-fscJqtt3.js";import{n as O,t as k}from"./exact-orientation-wgsl-Dp1z44NC.js";import{i as ae}from"./polygon-rasterization-parameters-CjfCVhIk.js";import{n as oe,t as se}from"./flow-cartogram-area-error-DECyXqsm.js";import{r as A}from"./analysis-validation-error-CvcPbFHS.js";import{g as j,p as ce,r as le}from"./wgsl-common-BKrfDSni.js";import{t as M}from"./gpu-polygon-rasterization-DFOO54oP.js";import{r as N,t as P}from"./gpu-raster-fractional-coverage-rWczGVMv.js";import{n as ue}from"./segment-bvh-DZr3zTR3.js";import{t as F}from"./segment-intersection-wgsl-BcBeg4Lu.js";import{n as de}from"./define-run-CmSjKmXo.js";import{a as fe}from"./pointer-overlay-BrluZLp7.js";import{ap as pe}from"./entry-preview-BpX85BBF.js";import{t as me}from"./kernel-C81WZCjN.js";var I=r,he=n/2,L=1/1024,R=Math.fround(1e-12),z=999999995904,B=2**20;function V(e,t){for(let n of[`width`,`height`])a(e,`grid.${n}`,t[n],I,he);let[n,r,i,o,s,c]=t.affine;A(e,t.pixelInterpretation===`area`||t.pixelInterpretation===`point`,`grid.pixelInterpretation must be area or point`),A(e,t.affine.length===6&&r===0&&o===0,`grid.affine must contain six axis-aligned coefficients with both shears zero`),m(e,`grid.affine column step`,n,R,z),m(e,`grid.affine absolute row step`,Math.abs(s),R,z);let l=Math.max(n,Math.abs(s))/Math.min(n,Math.abs(s));m(e,`grid.affine cell aspect ratio`,l,1,16);let u=t.pixelInterpretation===`point`?-.5:0;for(let[t,r,a]of[[`column`,i,n],[`row`,c,s]])m(e,`grid.affine ${t} corner origin in cells`,r/a+u,-B,B)}function ge(e,t={},n=new Float32Array(8)){let r=`getGPUFlowCartogramParameterValues`;V(r,e),g(r,n,8);let{areaErrorTolerance:i=.05,minimumDensity:a=.05,smoothing:o=0,maximumTimeStep:s=.125}=t;m(r,`areaErrorTolerance`,i,0,.5),m(r,`minimumDensity`,a,L,1),m(r,`smoothing`,o,0,1),m(r,`maximumTimeStep`,s,1/256,1/4);let[c,,l,,u,d]=e.affine,f=e.pixelInterpretation===`point`?-.5:0;return n.set([l+f*c,d+f*u,c,u,i,a,o,s]),n}function _e(e,t,n,r){let{positions:i,ringOffsets:a,polygonOffsets:o,featureOffsets:s}=n,c=a.length-1,l=o.length-1,u=(n,r)=>b(e,`${t}-${n}`,`float32`,r),d=u(`edge-areas`,i.length),f=u(`ring-areas`,c),p=u(`shell-and-hole-areas`,c),m=u(`polygon-areas`,l),h=E,g=(n,r,i,a)=>new T({id:`${t}-${n}`,input:r,segmentOffsets:i,output:a,operation:`sum`}).getCommandNodes(e);return[D(e,{id:`${t}-edge-cross`,operation:`GPUFlowCartogram`,invocationCount:i.length,bindings:[h(`vertices`,i),h(`rings`,a),h(`edgeAreas`,d,`read_write`)],declarations:`
${O}
${k}
${ae(`findRing`,`rings`,c)}
fn getPosition(vertex: u32) -> vec2f {
  let offset = verticesOffset + 2u * vertex;
  return vec2f(vertices[offset], vertices[offset + 1u]);
}`,body:`let ring = findRing(index);
var area = 0.0;
if (ring < ${c}u) {
  let first = rings[ringsOffset + ring];
  let last = rings[ringsOffset + ring + 1u];
  let next = select(index + 1u, first, index + 1u == last);
  let origin = getPosition(first);
  if (index != first && next != first) {
    let start = getPosition(index);
    let finish = getPosition(next);
    let relativeStart = start - origin;
    let relativeFinish = finish - origin;
    let positive = relativeStart.x * relativeFinish.y;
    let negative = relativeStart.y * relativeFinish.x;
    let determinant = positive - negative;
    let bound = 3.0e-7 * (abs(positive) + abs(negative));
    if (abs(determinant) > bound) {
      area = 0.5 * determinant;
    } else if ((relativeStart.x != 0.0 && relativeFinish.y != 0.0) ||
               (relativeStart.y != 0.0 && relativeFinish.x != 0.0)) {
      // Preserve the low bits of both products, including cancellation after translation.
      area = 0.5 * orientExactDeterminant(origin, start, finish);
    }
  }
}
edgeAreas[edgeAreasOffset + index] = area;`}),...g(`ring-area`,d,a,f),D(e,{id:`${t}-ring-roles`,operation:`GPUFlowCartogram`,invocationCount:c,bindings:[h(`ringAreas`,f),h(`polygons`,o),h(`signedRings`,p,`read_write`)],declarations:ae(`findPolygon`,`polygons`,l),body:`let polygon = findPolygon(index);
var area = 0.0;
if (polygon < ${l}u) {
  let magnitude = abs(ringAreas[ringAreasOffset + index]);
  area = select(-magnitude, magnitude, index == polygons[polygonsOffset + polygon]);
}
signedRings[signedRingsOffset + index] = area;`}),...g(`polygon-area`,p,o,m),...g(`feature-area`,m,s,r)]}var ve=`
const MINIMUM_POSITIVE_VALUE: f32 = 1e-12;
const MAXIMUM_VALUE: f32 = 1e12;
`,ye=`
fn gridStep() -> vec2f {
  return vec2f(parameters[parametersOffset + 2u], parameters[parametersOffset + 3u]);
}
`,be=`
${ye}
fn gridOrigin() -> vec2f {
  return vec2f(parameters[parametersOffset], parameters[parametersOffset + 1u]);
}

fn toLocalPosition(position: vec2f) -> vec2f {
  let domain = vec2f(f32(WIDTH), f32(HEIGHT));
  return clamp((position - gridOrigin()) / gridStep(), vec2f(0.0), domain);
}
`,xe=`
${ce}
${be}
fn flowParametersValid() -> bool {
  let origin = gridOrigin();
  let step = gridStep();
  let cellSize = abs(step);
  let smallestSide = min(cellSize.x, cellSize.y);
  let largestSide = max(cellSize.x, cellSize.y);
  let areaTolerance = parameters[parametersOffset + 4u];
  let densityFloor = parameters[parametersOffset + 5u];
  let smoothing = parameters[parametersOffset + 6u];
  let maximumTimeStep = parameters[parametersOffset + 7u];
  return isFiniteValue(origin.x) && isFiniteValue(origin.y) &&
    isFiniteValue(step.x) && isFiniteValue(step.y) && step.x > 0.0 &&
    smallestSide >= ${ie(R)} &&
    largestSide <= ${ie(z)} &&
    largestSide <= 16.0 * smallestSide &&
    all(abs(origin) <= ${B}.0 * cellSize) &&
    isFiniteValue(areaTolerance) && isFiniteValue(densityFloor) &&
    isFiniteValue(smoothing) && isFiniteValue(maximumTimeStep) &&
    areaTolerance >= 0.0 && areaTolerance <= 0.5 &&
    densityFloor >= ${L} && densityFloor <= 1.0 &&
    smoothing >= 0.0 && smoothing <= 1.0 &&
    maximumTimeStep >= 0.00390625 && maximumTimeStep <= 0.25;
}
`,Se=`
fn invalidOffset(start: u32, finish: u32, index: u32, count: u32, maximum: u32, minimumSpan: u32) -> bool {
  if (index == count) { return start != maximum; }
  return (index == 0u && start != 0u) || finish > maximum ||
    finish < start || finish - start < minimumSpan;
}
`,Ce=`
var valid = false;
var position = vec2f(0.0);
if (flowParametersValid()) {
  let original = vec2f(positions[positionsOffset + 2u * index], positions[positionsOffset + 2u * index + 1u]);
  let start = gridOrigin();
  let end = start + gridStep() * vec2f(f32(WIDTH), f32(HEIGHT));
  valid = isFiniteValue(original.x) && isFiniteValue(original.y) &&
    all(original >= min(start, end)) && all(original <= max(start, end));
  if (valid) { position = toLocalPosition(original); }
}
if (index <= FEATURE_COUNT) {
  let start = featureOffsets[featureOffsetsOffset + index];
  let finish = featureOffsets[featureOffsetsOffset + min(index + 1u, FEATURE_COUNT)];
  valid = !invalidOffset(start, finish, index, FEATURE_COUNT, POLYGON_COUNT, 1u) && valid;
}
if (index <= POLYGON_COUNT) {
  let start = polygonOffsets[polygonOffsetsOffset + index];
  let finish = polygonOffsets[polygonOffsetsOffset + min(index + 1u, POLYGON_COUNT)];
  valid = !invalidOffset(start, finish, index, POLYGON_COUNT, RING_COUNT, 1u) && valid;
}
if (index <= RING_COUNT) {
  let start = ringOffsets[ringOffsetsOffset + index];
  let finish = ringOffsets[ringOffsetsOffset + min(index + 1u, RING_COUNT)];
  valid = !invalidOffset(start, finish, index, RING_COUNT, VERTEX_COUNT, 3u) && valid;
}
points[pointsOffset + 2u * index] = position.x;
points[pointsOffset + 2u * index + 1u] = position.y;
geometryFlags[geometryFlagsOffset + index] = u32(!valid);
`,we=`
fn loadDensity(column: i32, row: i32) -> f32 {
  let cell = u32(clamp(row, 0, i32(HEIGHT) - 1)) * WIDTH +
    u32(clamp(column, 0, i32(WIDTH) - 1));
  let densityFloor = parameters[parametersOffset + 5u];
  return max(density[densityOffset + cell], densityFloor);
}

fn horizontalBlur(column: i32, row: i32) -> f32 {
  return 0.25 * loadDensity(column - 1, row) + 0.5 * loadDensity(column, row) +
    0.25 * loadDensity(column + 1, row);
}
`,Te=`
fn signedFrequency(bin: u32, side: u32) -> f32 {
  return f32(select(i32(bin), i32(bin) - i32(side), bin > side / 2u));
}
fn differenceSymbol(bin: u32, side: u32) -> vec2f {
  let angle = 6.283185307179586 * signedFrequency(bin, side) / f32(side);
  let halfSine = sin(0.5 * angle);
  // Real and imaginary parts of exp(-i*k)-1. Suppress the rounded sine of pi at Nyquist.
  return vec2f(-2.0 * halfSine * halfSine, select(-sin(angle), 0.0, bin == side / 2u));
}
fn multiplyComplex(first: vec2f, second: vec2f) -> vec2f {
  return vec2f(first.x * second.x - first.y * second.y, first.x * second.y + first.y * second.x);
}
`,Ee=`
var packedFlux = vec2f(0.0);
if (index != 0u && flowParametersValid()) {
  let step = abs(gridStep());
  let relativeStep = min(step.x, step.y) / step;
  let axisWeight = relativeStep * relativeStep;
  let column = index % FFT_WIDTH;
  let row = index / FFT_WIDTH;
  let differenceX = differenceSymbol(column, FFT_WIDTH);
  let differenceY = differenceSymbol(row, FFT_HEIGHT);
  // Positive Laplacian eigenvalue. A backward gradient followed by a forward
  // divergence gives the exact finite-volume density departure on this lattice.
  let eigenvalue = -2.0 * dot(axisWeight, vec2f(differenceX.x, differenceY.x));
  let potential = vec2f(spectrum[spectrumOffset + 2u * index], spectrum[spectrumOffset + 2u * index + 1u]) / eigenvalue;
  let fluxX = axisWeight.x * multiplyComplex(differenceX, potential);
  let fluxY = axisWeight.y * multiplyComplex(differenceY, potential);
  // The real and imaginary fields become the two face fluxes after one inverse FFT.
  packedFlux = fluxX + vec2f(-fluxY.y, fluxY.x);
}
fluxSpectrum[fluxSpectrumOffset + 2u * index] = packedFlux.x;
fluxSpectrum[fluxSpectrumOffset + 2u * index + 1u] = packedFlux.y;
`,De=`
// The scalar density is cell centered. X flux lives at (column, row + 0.5),
// Y flux at (column + 0.5, row). Reflected ghosts supply zero normal flux at both walls.
fn getDensity(column: u32, row: u32) -> f32 {
  return rho[rhoOffset + min(row, HEIGHT - 1u) * WIDTH + min(column, WIDTH - 1u)];
}
fn getFluxX(column: u32, row: u32) -> f32 {
  if (column == 0u || column >= WIDTH) { return 0.0; }
  return flux[fluxOffset + 2u * (min(row, HEIGHT - 1u) * FFT_WIDTH + column)];
}
fn getFluxY(column: u32, row: u32) -> f32 {
  if (row == 0u || row >= HEIGHT) { return 0.0; }
  return flux[fluxOffset + 2u * (row * FFT_WIDTH + min(column, WIDTH - 1u)) + 1u];
}
`,Oe=`
fn interpolate(first: f32, second: f32, third: f32, fourth: f32, fractions: vec2f) -> f32 {
  return mix(mix(first, second, fractions.x), mix(third, fourth, fractions.x), fractions.y);
}
fn sampleFlow(position: vec2f, time: f32) -> vec2f {
  let cellPosition = clamp(position - vec2f(0.5), vec2f(0.0), vec2f(f32(WIDTH - 1u), f32(HEIGHT - 1u)));
  let cell = vec2u(cellPosition);
  let face = vec2u(position);
  let cellFraction = cellPosition - vec2f(cell);
  let faceFraction = position - vec2f(face);
  let density = interpolate(
    getDensity(cell.x, cell.y), getDensity(cell.x + 1u, cell.y),
    getDensity(cell.x, cell.y + 1u), getDensity(cell.x + 1u, cell.y + 1u), cellFraction);
  let fluxX = interpolate(
    getFluxX(face.x, cell.y), getFluxX(face.x + 1u, cell.y),
    getFluxX(face.x, cell.y + 1u), getFluxX(face.x + 1u, cell.y + 1u),
    vec2f(faceFraction.x, cellFraction.y));
  let fluxY = interpolate(
    getFluxY(cell.x, face.y), getFluxY(cell.x + 1u, face.y),
    getFluxY(cell.x, face.y + 1u), getFluxY(cell.x + 1u, face.y + 1u),
    vec2f(cellFraction.x, faceFraction.y));
  let mean = state[stateOffset + 4u];
  return vec2f(fluxX, fluxY) / mix(density, mean, time);
}
`,ke=`
const POSITION_TOLERANCE: f32 = 0.002;
const DISPLACEMENT_BOUND: f32 = 0.5;
const BOUNDARY_TOLERANCE: f32 = 0.00001;

fn getInfinityNorm(value: vec2f) -> f32 {
  return max(abs(value.x), abs(value.y));
}

fn takeMidpoint(position: vec2f, time: f32, step: f32, domain: vec2f) -> vec2f {
  let midpoint = clamp(position + (0.5 * step) * sampleFlow(position, time), vec2f(0.0), domain);
  return position + step * sampleFlow(midpoint, time + 0.5 * step);
}
`,Ae=`
let coordinates = 2u * index;
let position = vec2f(points[pointsOffset + coordinates], points[pointsOffset + coordinates + 1u]);
let domain = vec2f(f32(WIDTH), f32(HEIGHT));
let time = state[stateOffset];
let step = state[stateOffset + 1u] - time;
let halfStep = 0.5 * step;
let coarse = takeMidpoint(position, time, step, domain);
let firstHalf = takeMidpoint(position, time, halfStep, domain);
let refined = takeMidpoint(clamp(firstHalf, vec2f(0.0), domain), time + halfStep, halfStep, domain);
let bounded = clamp(refined, vec2f(0.0), domain);
let boundaryError = max(
  getInfinityNorm(firstHalf - clamp(firstHalf, vec2f(0.0), domain)),
  getInfinityNorm(refined - bounded)
);
let error = max(
  max(getInfinityNorm(refined - coarse) / POSITION_TOLERANCE,
      getInfinityNorm(refined - position) / DISPLACEMENT_BOUND),
  boundaryError / BOUNDARY_TOLERANCE
);
stepErrors[stepErrorsOffset + index] = error;
proposal[proposalOffset + coordinates] = bounded.x;
proposal[proposalOffset + coordinates + 1u] = bounded.y;
`;function je(e,t){let{id:n,grid:r,geometry:i,crossingCapacity:a,areas:o,weights:s,totals:c,density:l,rasterOverflow:u,unresolvedCount:d}=t,f=b(e,`${n}-raster-extent`,`float32`,4),p=b(e,`${n}-zones`,`uint32`,l.length),m=b(e,`${n}-represented`,`uint32`,s.length),h=b(e,`${n}-unresolved-features`,`uint32`,s.length),g=new M({id:`${n}-rasterize`,grid:{width:r.width,height:r.height,affine:[1,0,0,0,1,0],pixelInterpretation:`area`},parameters:f,...i,crossingCapacity:a,output:{zones:p,status:{overflow:u}}});return[D(e,{id:`${n}-raster-extent`,operation:`GPUFlowCartogram`,invocationCount:1,bindings:[E(`extent`,f,`read_write`)],body:`extent[extentOffset] = 0.0;
extent[extentOffset + 1u] = 0.0;
extent[extentOffset + 2u] = 1.0;
extent[extentOffset + 3u] = 1.0;`}),...g.getCommandNodes(e),re(e,{id:`${n}-reset-represented`,operation:`GPUFlowCartogram`,view:m,type:`u32`,value:`0u`}),D(e,{id:`${n}-polygon-density`,operation:`GPUFlowCartogram`,invocationCount:l.length,bindings:[E(`zones`,p),E(`areas`,o),E(`weights`,s),E(`totals`,c),E(`density`,l,`read_write`),E(`represented`,m,`atomic`)],body:`let feature = zones[zonesOffset + index];
let totalArea = totals[totalsOffset + 2u];
let totalWeight = totals[totalsOffset + 1u];
var value = 1.0;
if (feature < ${s.length}u && totalArea > 0.0 && totalWeight > 0.0) {
  let area = areas[areasOffset + feature];
  let weight = weights[weightsOffset + feature];
  if (area > 0.0 && weight > 0.0) {
    value = (weight / totalWeight) / (area / totalArea);
    atomicOr(&represented[representedOffset + feature], 1u);
  }
}
density[densityOffset + index] = value;`}),D(e,{id:`${n}-check-represented`,operation:`GPUFlowCartogram`,invocationCount:s.length,bindings:[E(`represented`,m),E(`weights`,s),E(`unresolved`,h,`read_write`),E(`rasterOverflow`,u)],body:`let missing = represented[representedOffset + index] == 0u && weights[weightsOffset + index] > 0.0;
unresolved[unresolvedOffset + index] = u32(missing && rasterOverflow[rasterOverflowOffset] == 0u);`}),...new w({id:`${n}-count-unresolved`,operation:`sum`,input:h,output:d}).getCommandNodes(e)]}function Me(e,t){let{id:n,grid:r,band:i,density:a,rasterOverflow:o,densityInvalid:s}=t,c=h(e,`${n}-canonical`,i,r,!0),l=c.band.validity,u=b(e,`${n}-usable-density`,`float32`,a.length),d=b(e,`${n}-rejected-density`,`uint32`,a.length),f=b(e,`${n}-density-sum`,`float32`,1),p=b(e,`${n}-density-count`,`uint32`,1),m=b(e,`${n}-density-rejected-count`,`uint32`,1);return[...c.nodes,D(e,{id:`${n}-usable-density`,operation:`GPUFlowCartogram`,invocationCount:a.length,bindings:[E(`bandValues`,c.band.storage.values),E(`bandValidity`,l),E(`usable`,u,`read_write`),E(`rejected`,d,`read_write`)],declarations:`${ve}\n${ce}`,body:`let value = bandValues[bandValuesOffset + index];
let present = bandValidity[bandValidityOffset + index] != 0u;
let usableValue = isFiniteValue(value) &&
  (value == 0.0 || (value >= MINIMUM_POSITIVE_VALUE && value <= MAXIMUM_VALUE));
usable[usableOffset + index] = select(0.0, value, present && usableValue);
rejected[rejectedOffset + index] = u32(present && !usableValue);`}),...new w({id:`${n}-sum-density`,input:u,output:f,operation:`sum`}).getCommandNodes(e),...new w({id:`${n}-count-density`,input:l,output:p,operation:`sum`}).getCommandNodes(e),...new w({id:`${n}-count-rejected-density`,input:d,output:m,operation:`sum`}).getCommandNodes(e),D(e,{id:`${n}-normalize-density`,operation:`GPUFlowCartogram`,invocationCount:a.length,bindings:[E(`usable`,u),E(`bandValidity`,l),E(`sampleSum`,f),E(`sampleCount`,p),E(`rejectedCount`,m),E(`density`,a,`read_write`),E(`densityInvalid`,s,`read_write`)],body:`let sum = sampleSum[sampleSumOffset];
let count = sampleCount[sampleCountOffset];
let valid = sum > 0.0 && count > 0u && rejectedCount[rejectedCountOffset] == 0u;
var value = 1.0;
if (valid && bandValidity[bandValidityOffset + index] != 0u) {
  value = usable[usableOffset + index] / (sum / f32(count));
}
density[densityOffset + index] = value;
if (index == 0u) { densityInvalid[densityInvalidOffset] = u32(!valid); }`}),re(e,{id:`${n}-no-raster-overflow`,operation:`GPUFlowCartogram`,view:o,type:`u32`,value:`0u`})]}function Ne(e,t){let{id:n,width:r,height:i,geometry:a,areas:o,weights:s,totals:c,density:l,rasterOverflow:u,unresolvedCount:d}=t,f=r*i,p=s.length,m=p*f,h=(t,r,i)=>b(e,`${n}-fractional-${t}`,r,i),g={width:r,height:i,affine:[1,0,0,0,1,0],pixelInterpretation:`area`},_=N(g),v=h(`placement`,`float32`,_.length),y=h(`features`,`uint32`,m),x=h(`cells`,`uint32`,m),S=h(`fractions`,`float32`,m),C=h(`zone-validity`,`uint32`,p),ee=h(`count`,`uint32`,1),te=h(`required-count`,`uint32`,1),T=h(`dense-cells`,`float32`,m),ne=h(`supports`,`uint32x2`,p),O=h(`unresolved`,`uint32`,p),k=E,ae=new P({id:`${n}-fractional-coverage`,grid:g,zones:a,parameters:v,searchStructure:`brute-force`,output:{zoneIds:y,cellIds:x,fractions:S,zoneValidity:C,status:{count:ee,requiredCount:te,overflow:u}}});return[D(e,{id:`${n}-fractional-placement`,operation:`GPUFlowCartogram`,invocationCount:1,bindings:[k(`placement`,v,`read_write`)],body:Array.from(_,(e,t)=>`placement[placementOffset + ${t}u] = ${ie(e)};`).join(`
`)}),...ae.getCommandNodes(e),re(e,{id:`${n}-fractional-clear`,operation:`GPUFlowCartogram`,view:T,type:`f32`,value:`0.0`}),D(e,{id:`${n}-fractional-scatter`,operation:`GPUFlowCartogram`,invocationCount:m,bindings:[k(`zoneIds`,y),k(`cellIds`,x),k(`fractions`,S),k(`count`,ee),k(`covered`,T,`read_write`)],body:`if (index < count[countOffset]) {
  let feature = zoneIds[zoneIdsOffset + index];
  let cell = cellIds[cellIdsOffset + index];
  covered[coveredOffset + feature * ${f}u + cell] = max(0.0, fractions[fractionsOffset + index]);
}`}),D(e,{id:`${n}-fractional-mix`,operation:`GPUFlowCartogram`,invocationCount:f,bindings:[k(`covered`,T),k(`areas`,o),k(`weights`,s),k(`totals`,c),k(`density`,l,`read_write`)],body:`var mixture = 1.0;
let totalArea = totals[totalsOffset + 2u];
let totalWeight = totals[totalsOffset + 1u];
if (totalArea > 0.0 && totalWeight > 0.0) {
  for (var feature = 0u; feature < 8u; feature++) {
    if (feature >= ${p}u) { break; }
    let area = areas[areasOffset + feature];
    let weight = weights[weightsOffset + feature];
    let fraction = covered[coveredOffset + feature * ${f}u + index];
    if (area > 0.0 && weight > 0.0 && fraction > 0.0) {
      mixture += fraction * ((weight / totalWeight) / (area / totalArea) - 1.0);
    }
  }
}
density[densityOffset + index] = mixture;`}),D(e,{id:`${n}-fractional-support`,operation:`GPUFlowCartogram`,invocationCount:p,bindings:[k(`covered`,T),k(`supports`,ne,`read_write`)],body:`var supportedCells = 0u;
var lastCell = 0u;
for (var cell = 0u; cell < 16u; cell++) {
  if (cell >= ${f}u) { break; }
  if (covered[coveredOffset + index * ${f}u + cell] > 0.0) {
    supportedCells += 1u;
    lastCell = cell;
  }
}
supports[supportsOffset + 2u * index] = supportedCells;
supports[supportsOffset + 2u * index + 1u] = lastCell;`}),D(e,{id:`${n}-fractional-unresolved`,operation:`GPUFlowCartogram`,invocationCount:p,bindings:[k(`supports`,ne),k(`weights`,s),k(`zoneValidity`,C),k(`rasterOverflow`,u),k(`unresolved`,O,`read_write`)],body:`let cells = supports[supportsOffset + 2u * index];
let lastCell = supports[supportsOffset + 2u * index + 1u];
var missing = cells == 0u || zoneValidity[zoneValidityOffset + index] == 0u;
// Two features with the same sole sample have no independently resolvable raster signal.
if (cells == 1u) {
  for (var other = 0u; other < 8u; other++) {
    if (other >= ${p}u) { break; }
    if (other != index && weights[weightsOffset + other] > 0.0 &&
        supports[supportsOffset + 2u * other] == 1u &&
        supports[supportsOffset + 2u * other + 1u] == lastCell) {
      missing = true;
    }
  }
}
unresolved[unresolvedOffset + index] = u32(rasterOverflow[rasterOverflowOffset] == 0u &&
  weights[weightsOffset + index] > 0.0 && missing);`}),...new w({id:`${n}-fractional-count-unresolved`,input:O,output:d,operation:`sum`}).getCommandNodes(e)]}var Pe=256;function H(e){let t=e.resources?.[0];return t&&`buffer`in t&&`length`in t.buffer?t.buffer.length:void 0}function Fe(e){if(e.id.endsWith(`-finalize`)||e.id.endsWith(`-clear`))return[2,2];if(/-level-\d+$/.test(e.id)){let t=H(e);if(t!==void 0)return[t,256]}}function Ie(e,t,n,r,i,a){let o=[],s=n.map((e,n)=>{if(A(t,e.type===`compute`&&e.condition?.source!==`cpu`,`${e.id} corrections need GPU compute stages`),e.condition?.source===`gpu`)return[2,2];if(e.id.startsWith(`${t}-forward-`)||e.id.startsWith(`${t}-inverse-`))return o.push(n),[2,2];let r=e.workload?.maximumWorkgroupCount;if(r!==void 0)return[2*r,2];let a=Fe(e);if(a)return a;if(/-radix-digit-\d+-(histogram|scatter)$/.test(e.id)||e.id.endsWith(`-copy-pair`)){let n=H(e);return A(t,n!==void 0,`missing packed sort length for ${e.id}`),[n,Pe]}return e.id.endsWith(`-bitonic-local`)||/-compaction-normalize-\d+$/.test(e.id)?[2,2]:(A(t,e.id.startsWith(`${t}-rasterize-sort`),`missing dispatch geometry for ${e.id}`),[i,Pe])}),c=ne(e,{id:`${t}-gate`,operation:`GPUFlowCartogram`,shapes:s}),l=o.map(e=>a.map((t,n)=>`dispatch[dispatchOffset + ${3*e+n}u] = ${t}u;`).join(`
`)).join(`
`);return[D(e,{id:`${t}-arm-correction`,operation:`GPUFlowCartogram`,invocationCount:1,bindings:[E(`correctionState`,r),c.binding],body:`if (correctionState[correctionStateOffset] != 0u) {
  ${c.armWGSL}
  ${l}
} else {
  ${c.disarmWGSL}
}`}),...n.flatMap((n,i)=>{A(t,n.type===`compute`,`corrections need compute stages`);let{condition:a,extraResources:o}=c.getGate(i),s={...n,condition:a,resources:[...n.resources??[],...o]};if(n.condition?.source!==`gpu`)return[s];let l=n.condition,u=e.createDataView(l.buffer,{format:`uint32`,byteOffset:l.byteOffset??0,length:3}),d=e.createDataView(c.view.buffer,{format:`uint32`,byteOffset:c.view.byteOffset+i*12,length:3});return[D(e,{id:`${t}-mask-inner-dispatch-${i}`,operation:`GPUFlowCartogram`,invocationCount:1,bindings:[E(`correctionState`,r),E(`inner`,u),E(`masked`,d,`read_write`)],body:`if (correctionState[correctionStateOffset] != 0u) {
  masked[maskedOffset] = inner[innerOffset];
  masked[maskedOffset + 1u] = inner[innerOffset + 1u];
  masked[maskedOffset + 2u] = inner[innerOffset + 2u];
} else {
  masked[maskedOffset] = 0u;
}`}),s]})]}function Le(e,t,n,r,i,a){let o=n.length,s=b(e,`${t}-minima`,`float32x2`,o),c=b(e,`${t}-maxima`,`float32x2`,o),l=b(e,`${t}-evidence`,`uint32`,o),d=b(e,`${t}-maximum-evidence`,`uint32`,1),f=E,p=[f(`positions`,n),f(`rings`,r)],m=`
${ae(`findRing`,`rings`,r.length-1)}
fn getPosition(vertex: u32) -> vec2f {
  let row = positionsOffset + 2u * vertex;
  return vec2f(positions[row], positions[row + 1u]);
}
fn nextVertex(vertex: u32, ring: u32) -> u32 {
  return select(vertex + 1u, rings[ringsOffset + ring], vertex + 1u == rings[ringsOffset + ring + 1u]);
}
fn finitePoint(point: vec2f) -> bool {
  return isFiniteBits(point.x) && isFiniteBits(point.y);
}
`,h=`GPUFlowCartogram`,{bvh:g,nodes:_}=ue(e,{id:t,operation:h,minima:s,maxima:c,leafCapacity:u(o),spatialSort:o>=1024});return[D(e,{id:`${t}-edge-bounds`,operation:h,invocationCount:o,bindings:[...p,f(`minima`,s,`read_write`),f(`maxima`,c,`read_write`)],declarations:`${F}\n${m}`,body:`var lower = vec2f(ORIENT_FLOAT_MAXIMUM);
var upper = -lower;
let ring = findRing(index);
if (ring != SEGMENT_NONE) {
  let start = getPosition(index);
  let finish = getPosition(nextVertex(index, ring));
  if (finitePoint(start) && finitePoint(finish) && any(start != finish)) {
    lower = min(start, finish);
    upper = max(start, finish);
  }
}
let row = 2u * index;
minima[minimaOffset + row] = lower.x;
minima[minimaOffset + row + 1u] = lower.y;
maxima[maximaOffset + row] = upper.x;
maxima[maximaOffset + row + 1u] = upper.y;`}),..._,D(e,{id:`${t}-check-crossings`,operation:h,invocationCount:o,bindings:[...p,f(`nodeMinima`,g.nodeMinima),f(`nodeMaxima`,g.nodeMaxima),f(`leafIds`,g.leafIds),f(`evidence`,l,`read_write`)],declarations:`
${F}
${m}
${j}
const INTERNAL_NODE_COUNT: u32 = ${g.internalNodeCount}u;
const VERTEX_COUNT: u32 = ${o}u;`,body:`evidence[evidenceOffset + index] = 0u;
let ring = findRing(index);
if (ring == SEGMENT_NONE) { return; }
let start = getPosition(index);
let finish = getPosition(nextVertex(index, ring));
if (!(finitePoint(start) && finitePoint(finish))) {
  evidence[evidenceOffset + index] = 1u;
  return;
}
if (all(start == finish)) { return; }
let lower = min(start, finish);
let upper = max(start, finish);
var uncertain = false;
var node = 0u;
// Stackless depth-first traversal of the published complete binary tree.
loop {
  if (nodeOverlaps(node, lower, upper)) {
    if (node < INTERNAL_NODE_COUNT) {
      node = node * 2u + 1u;
      continue;
    }
    let other = leafIds[leafIdsOffset + node - INTERNAL_NODE_COUNT];
    if (other > index && other < VERTEX_COUNT) {
      let otherRing = findRing(other);
      let otherStart = getPosition(other);
      let otherFinish = getPosition(nextVertex(other, otherRing));
      // Edges that meet at a shared endpoint cannot cross in both interiors.
      if (any(otherStart != otherFinish) && any(start != otherStart) && any(start != otherFinish) &&
          any(finish != otherStart) && any(finish != otherFinish)) {
        let hit = classifySegments(start, finish, otherStart, otherFinish, false);
        if (hit.kind == KIND_PROPER) {
          evidence[evidenceOffset + index] = 2u;
          return;
        }
        uncertain = uncertain || hit.kind == KIND_UNCERTAIN;
      }
    }
  }
  while (node != 0u && (node & 1u) == 0u) { node = (node - 1u) / 2u; }
  if (node == 0u) { break; }
  node += 1u;
}
evidence[evidenceOffset + index] = u32(uncertain);`}),...new w({id:`${t}-maximum-evidence`,input:l,output:d,operation:`max`}).getCommandNodes(e),D(e,{id:`${t}-publish-evidence`,operation:h,invocationCount:1,bindings:[f(`maximumEvidence`,d),f(`overflow`,g.overflow),f(`failure`,a,`read_write`),f(`crossingDetected`,i,`read_write`)],body:`let result = maximumEvidence[maximumEvidenceOffset];
failure[failureOffset] = u32(result != 0u || overflow[overflowOffset] != 0u);
crossingDetected[crossingDetectedOffset] = u32(result == 2u);`})]}var Re=1e-6;function ze(t,n){let{id:r,props:a,maximumIterations:o,maximumCorrections:s,crossingCapacity:c,edgeSubdivisionCount:l}=n,{grid:u,parameters:d,values:f,positions:p,output:m}=a,{width:h,height:g}=u,_=h*g,v=h*2,y=g*2,x=v*y,S=p.length,C=a.featureOffsets.length-1,ee=a.polygonOffsets.length-1,T=a.ringOffsets.length-1,O=m.positions.length,k=O+_,j=(e,n,i)=>b(t,`${r}-${e}`,n,i),M=(e,n)=>D(t,{...n,id:`${r}-${e}`,operation:`GPUFlowCartogram`}),N=E,P=(e,n,i,a=`sum`)=>new w({id:`${r}-${e}`,input:n,output:i,operation:a}).getCommandNodes(t),ue=(e,n)=>t.createDataView(e.buffer,{format:`float32`,length:1,byteOffset:e.byteOffset+4*n}),F=j(`trajectory-positions`,`float32x2`,k),de=t.createDataView(F.buffer,{format:`float32x2`,length:O}),fe=j(`initial-edge-samples`,`float32x2`,O),pe=j(`geometry-flags`,`uint32`,S),me=j(`geometry-invalid`,`uint32`,1),I={positions:j(`source-local-positions`,`float32x2`,S),featureOffsets:j(`safe-feature-offsets`,`uint32`,C+1),polygonOffsets:j(`safe-polygon-offsets`,`uint32`,ee+1),ringOffsets:j(`safe-ring-offsets`,`uint32`,T+1)},he={...I,positions:de,ringOffsets:m.ringOffsets},L=j(`areas`,`float32`,C),R=j(`usable-weights`,`float32`,C),z=j(`feature-flags`,`uint32`,C),B=j(`feature-invalid`,`uint32`,1),V=j(`area-and-weight-totals`,`float32`,3),ge=j(`exact-original-area-total`,`uint32`,10),Pe=j(`exact-target-weight-total`,`uint32`,10),H=j(`raw-density`,`float32`,_),ze=a.densityRaster?j(`density-invalid`,`uint32`,1):void 0,U=j(`density-diagnostics`,`uint32`,2),Be=t.createDataView(U.buffer,{format:`uint32`,length:1}),Ve=t.createDataView(U.buffer,{format:`uint32`,length:1,byteOffset:4}),W=j(`correction-state`,`uint32`,2),G=j(`prepared-density`,`float32`,_),He=j(`reflected-density`,`float32x2`,x),Ue=j(`density-spectrum`,`float32x2`,x),K=j(`spatial-flux`,`float32x2`,x),We=j(`density-extrema`,`float32`,2),Ge=j(`step-proposal`,`float32x2`,k),Ke=j(`step-errors`,`float32`,k),qe=j(`step-error`,`float32`,1),Je=P(`adaptive-maximum-error`,Ke,qe,`max`),q=j(`integration-state`,`float32`,6),J=ne(t,{id:`${r}-dispatch`,operation:`GPUFlowCartogram`,shapes:[[k],...Je.map(e=>{let t=Fe(e);return A(r,t!==void 0,`missing dispatch geometry for ${e.id}`),t})]}),Y=Math.ceil(o/2),X=[`even`,`odd`].map(e=>b(t,`${r}-${e}-controllers`,`uint32`,3*Math.max(Y,1),te.STORAGE|te.INDIRECT)),Z=j(`area-errors`,`float32`,C),Ye=j(`maximum-error`,`float32`,1),Q=`const WIDTH: u32 = ${h}u;
const HEIGHT: u32 = ${g}u;
const FFT_WIDTH: u32 = ${v}u;
const FFT_HEIGHT: u32 = ${y}u;`,Xe=`${Q}
const VERTEX_COUNT: u32 = ${S}u;
const FEATURE_COUNT: u32 = ${C}u;
const POLYGON_COUNT: u32 = ${ee}u;
const RING_COUNT: u32 = ${T}u;
const MOVED_VERTEX_COUNT: u32 = ${O}u;
const EDGE_SUBDIVISION_COUNT: u32 = ${l}u;`,$=[M(`initialize-geometry`,{invocationCount:S,bindings:[N(`positions`,p),N(`parameters`,d),N(`featureOffsets`,a.featureOffsets),N(`polygonOffsets`,a.polygonOffsets),N(`ringOffsets`,a.ringOffsets),N(`geometryFlags`,pe,`read_write`),N(`points`,I.positions,`read_write`)],declarations:`${Xe}\n${xe}\n${Se}`,body:Ce}),...P(`check-geometry`,pe,me),M(`safe-offsets`,{invocationCount:T+1,bindings:[N(`geometryInvalid`,me),N(`featureOffsets`,a.featureOffsets),N(`polygonOffsets`,a.polygonOffsets),N(`ringOffsets`,a.ringOffsets),N(`safeFeatures`,I.featureOffsets,`read_write`),N(`safePolygons`,I.polygonOffsets,`read_write`),N(`safeRings`,I.ringOffsets,`read_write`),N(`movedRings`,m.ringOffsets,`read_write`)],declarations:Xe,body:`let valid = geometryInvalid[geometryInvalidOffset] == 0u;
if (index <= FEATURE_COUNT) {
  safeFeatures[safeFeaturesOffset + index] = select(0u, featureOffsets[featureOffsetsOffset + index], valid);
}
if (index <= POLYGON_COUNT) {
  safePolygons[safePolygonsOffset + index] = select(0u, polygonOffsets[polygonOffsetsOffset + index], valid);
}
let firstVertex = select(0u, ringOffsets[ringOffsetsOffset + index], valid);
safeRings[safeRingsOffset + index] = firstVertex;
movedRings[movedRingsOffset + index] = firstVertex * EDGE_SUBDIVISION_COUNT;`}),M(`subdivide-edges`,{invocationCount:k,bindings:[N(`source`,p),N(`rings`,I.ringOffsets),N(`parameters`,d),N(`initialSamples`,fe,`read_write`),N(`points`,F,`read_write`)],declarations:`${Xe}
${be}
${ae(`findRing`,`rings`,T)}
fn sourcePosition(row: u32) -> vec2f {
  let word = sourceOffset + row * 2u;
  return vec2f(source[word], source[word + 1u]);
}`,body:`var local = vec2f(0.0);
if (index < MOVED_VERTEX_COUNT) {
  var world = vec2f(0.0);
  let edge = index / EDGE_SUBDIVISION_COUNT;
  let step = index % EDGE_SUBDIVISION_COUNT;
  let ring = findRing(edge);
  if (ring < RING_COUNT) {
    world = sourcePosition(edge);
    if (step != 0u) {
      let next = select(edge + 1u, rings[ringsOffset + ring], edge + 1u == rings[ringsOffset + ring + 1u]);
      let finish = sourcePosition(next);
      // Evaluate both orientations of a shared segment in the same arithmetic order.
      let forward = world.x < finish.x || (world.x == finish.x && world.y <= finish.y);
      let first = select(finish, world, forward);
      let last = select(world, finish, forward);
      let fraction = f32(select(EDGE_SUBDIVISION_COUNT - step, step, forward)) / f32(EDGE_SUBDIVISION_COUNT);
      world = first + fraction * (last - first);
    }
    local = toLocalPosition(world);
  }
  initialSamples[initialSamplesOffset + 2u * index] = world.x;
  initialSamples[initialSamplesOffset + 2u * index + 1u] = world.y;
} else {
  let cell = index - MOVED_VERTEX_COUNT;
  local = vec2f(f32(cell % WIDTH) + 0.5, f32(cell / WIDTH) + 0.5);
}
points[pointsOffset + 2u * index] = local.x;
points[pointsOffset + 2u * index + 1u] = local.y;`}),..._e(t,`${r}-original-geometry`,{...I,positions:p},L),...oe(t,`${r}-sum-original-world-areas`,L,ge),M(`validate-features`,{invocationCount:C,bindings:[N(`values`,f),N(`parameters`,d),N(`weights`,R,`read_write`),N(`areas`,L,`read_write`),N(`featureFlags`,z,`read_write`)],declarations:`${ye}\n${ce}\n${ve}`,body:`let value = values[valuesOffset + index];
let cellArea = abs(gridStep().x * gridStep().y);
let area = areas[areasOffset + index] / max(cellArea, 1e-24);
let usable = isFiniteValue(value) && value >= MINIMUM_POSITIVE_VALUE && value <= MAXIMUM_VALUE &&
  isFiniteValue(area) && area >= ${Re} && area <= 2.0 * ${_}.0;
weights[weightsOffset + index] = select(0.0, value, usable);
areas[areasOffset + index] = select(0.0, area, usable);
featureFlags[featureFlagsOffset + index] = u32(!usable);`}),...P(`check-features`,z,B),...P(`sum-weights`,R,ue(V,1)),...oe(t,`${r}-sum-target-weights`,R,Pe)];$.push(re(t,{id:`${r}-reset-density-diagnostics`,operation:`GPUFlowCartogram`,view:U,type:`u32`,value:`0u`}),M(`reset-integration`,{invocationCount:1,bindings:[N(`state`,q,`read_write`),N(`correction`,W,`read_write`)],body:`state[stateOffset + 2u] = 0.0;
correction[correctionOffset] = 1u;
correction[correctionOffset + 1u] = 0u;`}));let Ze=e(v,y).workgroupCount,Qe=a.crossingCapacity===void 0&&_<=16&&C<=8,$e=o>0?s:0;for(let e=0;e<=$e;e++){let n=e===0?``:`correction-${e}-`,s=e===0?r:`${r}-correction-${e}`,l=e===0?I:he,f=Qe&&l.positions.length<=128,p=(e,t)=>M(`${n}${e}`,t),b=[...e===0?[]:[p(`prepare-correction-geometry`,{invocationCount:O,bindings:[N(`parameters`,d),N(`moved`,m.positions),N(`points`,F,`read_write`)],declarations:`${Q}\n${be}`,body:`let position = vec2f(moved[movedOffset + 2u * index], moved[movedOffset + 2u * index + 1u]);
let local = toLocalPosition(position);
points[pointsOffset + 2u * index] = local.x;
points[pointsOffset + 2u * index + 1u] = local.y;`})],...P(`${n}sum-current-areas`,L,ue(V,2)),...a.densityRaster&&ze?Me(t,{id:s,grid:u,band:a.densityRaster,density:H,rasterOverflow:Be,densityInvalid:ze}):f?Ne(t,{id:s,width:h,height:g,geometry:l,areas:L,weights:R,totals:V,density:H,rasterOverflow:Be,unresolvedCount:Ve}):je(t,{id:s,grid:u,geometry:l,areas:L,weights:R,totals:V,crossingCapacity:c,density:H,rasterOverflow:Be,unresolvedCount:Ve}),p(`prepare-density`,{invocationCount:_,bindings:[N(`parameters`,d),N(`density`,H),N(`rho`,G,`read_write`)],declarations:`${Q}\n${xe}\n${we}`,body:`var result = 1.0;
if (flowParametersValid()) {
  let column = i32(index % WIDTH);
  let row = i32(index / WIDTH);
  // Reserve progressively more raster detail for residual corrections.
  let smoothing = parameters[parametersOffset + 6u] * ${ie(2**-e)};
  result = loadDensity(column, row);
  if (smoothing > 0.0) {
    let blurred = 0.25 * horizontalBlur(column, row - 1) + 0.5 * horizontalBlur(column, row) +
      0.25 * horizontalBlur(column, row + 1);
    result = mix(result, blurred, smoothing);
  }
}
rho[rhoOffset + index] = result;`}),p(`even-extension`,{invocationCount:x,bindings:[N(`rho`,G),N(`extended`,He,`read_write`)],declarations:Q,body:`let column = index % FFT_WIDTH;
let row = index / FFT_WIDTH;
let sourceColumn = min(column, FFT_WIDTH - 1u - column);
let sourceRow = min(row, FFT_HEIGHT - 1u - row);
extended[extendedOffset + 2u * index] = rho[rhoOffset + sourceRow * WIDTH + sourceColumn];
extended[extendedOffset + 2u * index + 1u] = 0.0;`}),...new i({id:`${s}-forward`,width:v,height:y,input:He,output:Ue}).getCommandNodes(t),p(`flux-spectrum`,{invocationCount:x,bindings:[N(`parameters`,d),N(`spectrum`,Ue),N(`fluxSpectrum`,He,`read_write`)],declarations:`${Q}\n${xe}\n${Te}`,body:Ee}),...new i({id:`${s}-inverse`,width:v,height:y,direction:`inverse`,input:He,output:K}).getCommandNodes(t),...P(`${n}minimum-density`,G,ue(We,0),`min`),...P(`${n}maximum-density`,G,ue(We,1),`max`),p(`begin-flow`,{invocationCount:1,bindings:[N(`parameters`,d),N(`geometryInvalid`,me),N(`featureInvalid`,B),N(`sourceDiagnostics`,ze??U),N(`spectrum`,Ue),N(`metrics`,We),N(`state`,q,`read_write`),J.binding],declarations:`${Q}\n${xe}`,body:`let mean = spectrum[spectrumOffset] / ${x}.0;
let valid = flowParametersValid() && geometryInvalid[geometryInvalidOffset] == 0u &&
  featureInvalid[featureInvalidOffset] == 0u && sourceDiagnostics[sourceDiagnosticsOffset] == 0u &&
  isFiniteValue(mean) && mean > 0.0 && metrics[metricsOffset] > 0.0;
let resolved = ${ze?`true`:`sourceDiagnostics[sourceDiagnosticsOffset + 1u] == 0u`};
let stationary = metrics[metricsOffset] == metrics[metricsOffset + 1u];
let time = select(0.0, 1.0, stationary && valid && resolved);
state[stateOffset] = time;
state[stateOffset + 1u] = time;
state[stateOffset + 3u] = select(0.0, 1.0, valid);
state[stateOffset + 4u] = mean;
state[stateOffset + 5u] = 0.0;
if (valid && resolved && !stationary) {
  state[stateOffset + 1u] = parameters[parametersOffset + 7u];
  ${J.armWGSL}
} else {
  ${J.disarmWGSL}
}`})];$.push(...e===0?b:Ie(t,s,b,W,c,Ze)),o!==0&&$.push(p(`initialize-controllers`,{invocationCount:Y,bindings:[N(`state`,q),N(`correction`,W),N(`even`,X[0],`read_write`),N(`odd`,X[1],`read_write`)],body:`let row = 3u * index;
let shouldRun = correction[correctionOffset] != 0u && state[stateOffset + 1u] > state[stateOffset];
even[evenOffset + row] = u32(index == 0u && shouldRun);
even[evenOffset + row + 1u] = 1u;
even[evenOffset + row + 2u] = 1u;
odd[oddOffset + row] = 0u;
odd[oddOffset + row + 1u] = 1u;
odd[oddOffset + row + 2u] = 1u;`}));for(let e=0;e<o;e++){let t=X[e%2],n=X[(e+1)%2];$.push(p(`advect-${e}`,{invocationCount:k,bindings:[N(`rho`,G),N(`flux`,K),N(`state`,q),N(`points`,F),N(`proposal`,Ge,`read_write`),N(`stepErrors`,Ke,`read_write`)],declarations:`${Q}\n${De}\n${Oe}\n${ke}`,body:Ae,...J.getGate(0)}),...Je.map((t,n)=>{A(r,t.type===`compute`,`adaptive reduction needs compute stages`);let{condition:i,extraResources:a}=J.getGate(n+1);return{...t,id:`${s}-attempt-${e}-reduce-${n}`,condition:i,resources:[...t.resources??[],...a]}}),p(`commit-${e}`,{invocationCount:k,bindings:[N(`stepError`,qe),N(`proposal`,Ge),N(`points`,F,`read_write`)],body:`if (stepError[stepErrorOffset] <= 1.0) {
  points[pointsOffset + 2u * index] = proposal[proposalOffset + 2u * index];
  points[pointsOffset + 2u * index + 1u] = proposal[proposalOffset + 2u * index + 1u];
}`,...J.getGate(0)}),p(`advance-time-${e}`,{invocationCount:1,bindings:[N(`parameters`,d),N(`stepError`,qe),N(`state`,q,`read_write`),N(`nextController`,n,`read_write`),J.binding],condition:{id:`${s}-controller-${e}`,source:`gpu`,mode:`indirect`,buffer:t.buffer,byteOffset:t.byteOffset+12*Math.floor(e/2)},extraResources:[{buffer:t,usage:`indirect`}],body:`let previousTime = state[stateOffset];
let proposedTime = state[stateOffset + 1u];
let error = stepError[stepErrorOffset];
let accepted = error <= 1.0;
let time = select(previousTime, proposedTime, accepted);
state[stateOffset] = time;
state[stateOffset + 2u] += 1.0;
let nextAttempt = u32(state[stateOffset + 5u]) + 1u;
state[stateOffset + 5u] = f32(nextAttempt);
// The displacement constraint can scale linearly with step size. Rejected steps
// shrink at least by half. Accepted midpoint defects use a cubic step-size model.
let growth = clamp(0.85 * pow(max(error, 1e-6), -1.0 / 3.0), 0.5, 2.0);
let contraction = clamp(0.8 / max(error, 1.0), 0.1, 0.5);
let step = (proposedTime - previousTime) * select(contraction, growth, accepted);
let next = min(1.0, time + min(step, parameters[parametersOffset + 7u]));
state[stateOffset + 1u] = next;
if (next > time && nextAttempt < ${o}u) {
  nextController[nextControllerOffset + 3u * (nextAttempt >> 1u)] = 1u;
} else {
  ${J.disarmWGSL}
}`}))}let S=[p(`publish-geometry`,{invocationCount:k,bindings:[N(`positions`,fe),N(`parameters`,d),N(`points`,F),N(`state`,q),N(`moved`,m.positions,`read_write`),N(`displacement`,m.displacement,`read_write`)],declarations:`${Xe}\n${be}\n${le}`,body:`let valid = state[stateOffset + 3u] != 0.0;
let point = vec2f(points[pointsOffset + 2u * index], points[pointsOffset + 2u * index + 1u]);
var result = vec2f(getNaN());
if (index < MOVED_VERTEX_COUNT) {
  if (valid) {
    let original = vec2f(positions[positionsOffset + 2u * index], positions[positionsOffset + 2u * index + 1u]);
    let initial = toLocalPosition(original);
    result = original + (point - initial) * gridStep();
  }
  moved[movedOffset + 2u * index] = result.x;
  moved[movedOffset + 2u * index + 1u] = result.y;
} else {
  let cell = index - MOVED_VERTEX_COUNT;
  if (valid) {
    let center = vec2f(f32(cell % WIDTH) + 0.5, f32(cell / WIDTH) + 0.5);
    result = (point - center) * gridStep();
  }
  displacement[displacementOffset + 2u * cell] = result.x;
  displacement[displacementOffset + 2u * cell + 1u] = result.y;
}`}),..._e(t,`${s}-moved-geometry`,{...he,positions:m.positions},L),p(`area-errors`,{invocationCount:C,bindings:[N(`areas`,L,`read_write`),N(`parameters`,d),N(`weights`,R),N(`originalAreaTotal`,ge),N(`targetWeightTotal`,Pe),N(`state`,q),N(`areaErrors`,Z,`read_write`),N(`sourceRows`,m.sourceFeatureRows,`read_write`)],declarations:`${ye}\n${ce}\n${se}`,body:`sourceRows[sourceRowsOffset + index] = index;
var error = 0.0;
if (state[stateOffset + 3u] != 0.0) {
  let cellArea = abs(gridStep().x * gridStep().y);
  let area = areas[areasOffset + index];
  areas[areasOffset + index] = area / max(cellArea, 1e-24);
  if (isFiniteValue(area)) {
    error = flowRelativeAreaError(max(area, 0.0), weights[weightsOffset + index]);
  } else {
    error = 1.0;
  }
}
areaErrors[areaErrorsOffset + index] = error;`}),...P(`${n}maximum-area-error`,Z,Ye,`max`)];$.push(...e===0?S:Ie(t,`${s}-result`,S,W,c,Ze)),$.push(p(`finish-flow`,{invocationCount:1,bindings:[N(`state`,q,`read_write`),N(`correction`,W,`read_write`),N(`unresolvedCount`,Ve),N(`maximumError`,Ye),N(`parameters`,d),J.binding],body:`if (correction[correctionOffset] == 0u) { return; }
let valid = state[stateOffset + 3u] != 0.0;
let completeFlow = state[stateOffset] == 1.0;
let aboveTolerance = maximumError[maximumErrorOffset] > parameters[parametersOffset + 4u];
let resolved = unresolvedCount[unresolvedCountOffset] == 0u;
let needsCorrection = valid && resolved && completeFlow && aboveTolerance && ${!a.densityRaster};
let continueFlow = needsCorrection && ${e<$e};
correction[correctionOffset] = u32(continueFlow);
correction[correctionOffset + 1u] = u32(valid && resolved && (!completeFlow || (needsCorrection && !continueFlow)));
state[stateOffset + 1u] = state[stateOffset];
${J.disarmWGSL}`}))}let et=j(`topology-failure`,`uint32`,1);return $.push(...Le(t,`${r}-topology`,m.positions,m.ringOffsets,m.status.crossingDetected,et),M(`publish-result-status`,{invocationCount:1,bindings:[N(`parameters`,d),N(`state`,q),N(`maximumError`,Ye),N(`topologyFailure`,et),N(`errorOut`,m.maxAreaError,`read_write`),N(`validityOut`,m.status.validity,`read_write`),N(`convergedOut`,m.status.converged,`read_write`)],declarations:le,body:`let valid = state[stateOffset + 3u] != 0.0;
let finished = state[stateOffset] == 1.0;
let error = maximumError[maximumErrorOffset];
let withinTolerance = error <= parameters[parametersOffset + 4u];
errorOut[errorOutOffset] = select(getNaN(), error, valid);
validityOut[validityOutOffset] = u32(valid);
convergedOut[convergedOutOffset] = u32(valid && finished && withinTolerance &&
  topologyFailure[topologyFailureOffset] == 0u);`}),M(`publish-flow-evidence`,{invocationCount:1,bindings:[N(`state`,q),N(`densityDiagnostics`,U),N(`correction`,W),N(`iterationOut`,m.status.iterationCount,`read_write`),N(`unresolvedOut`,m.status.unresolvedCount,`read_write`),N(`approximationOut`,m.status.approximation,`read_write`),N(`overflowOut`,m.status.candidateOverflow,`read_write`),N(`limitOut`,m.status.iterationLimitReached,`read_write`)],body:`approximationOut[approximationOutOffset] = u32(state[stateOffset + 3u] != 0.0);
overflowOut[overflowOutOffset] = densityDiagnostics[densityDiagnosticsOffset];
unresolvedOut[unresolvedOutOffset] = densityDiagnostics[densityDiagnosticsOffset + 1u];
iterationOut[iterationOutOffset] = u32(state[stateOffset + 2u]);
limitOut[limitOutOffset] = correction[correctionOffset + 1u];`})),$}var U=512,Be=5,Ve=7,W=2**20,G=2**20,He=512,Ue=160,K=[`validity`,`iterationCount`,`converged`,`iterationLimitReached`,`candidateOverflow`,`approximation`,`unresolvedCount`,`crossingDetected`],We={count:!0,requiredCount:!0,overflow:!0,complete:!0,uncertainCount:!0,invalidCount:!0,vertexCount:!0,requiredVertexCount:!0,ringCount:!0,requiredRingCount:!0,antimeridianUncertainCount:!0,poleUncertainCount:!0};function Ge(e,t){for(let n of Object.getOwnPropertyNames(t))A(e,K.some(e=>e===n),`output.status.${n} must be a supported flow status field`);for(let n of Object.keys(We))A(e,!(n in t),`output.status.${n} must be a supported flow status field`);return x(t,K)}function Ke(e,t){let n=t??4;return a(e,`edgeSubdivisionCount`,n,1,4),n}function qe(e){let t=x(e,[`id`,`spatialContext`,`grid`,`parameters`,`positions`,`featureOffsets`,`polygonOffsets`,`ringOffsets`,`values`,`densityRaster`,`crossingCapacity`,`maximumIterations`,`maximumCorrections`,`edgeSubdivisionCount`,`output`]),n=x(t.output,[`positions`,`ringOffsets`,`displacement`,`sourceFeatureRows`,`maxAreaError`,`status`]),r=t.densityRaster?x(t.densityRaster,[`id`,`format`,`validity`,`scale`,`offset`,`noDataValue`,`storage`]):void 0,i=t.id??`flow-cartogram`;return r&&A(i,r.format===`float32`&&r.storage.kind===`buffer`,`densityRaster must be a float32 buffer band`),Object.freeze({...t,grid:C(t.grid),spatialContext:t.spatialContext?y(t.spatialContext):void 0,output:Object.freeze({...n,status:Ge(i,n.status)}),densityRaster:r?Object.freeze({...r,storage:x(r.storage,[`kind`,`values`])}):void 0})}function Je(e){return{positions:e.positions,featureOffsets:e.featureOffsets,polygonOffsets:e.polygonOffsets,ringOffsets:e.ringOffsets,values:e.values,parameters:e.parameters,"densityRaster.storage.values":e.densityRaster?.storage.values,"densityRaster.validity":e.densityRaster?.validity}}function q(e){return{"output.positions":e.positions,"output.ringOffsets":e.ringOffsets,"output.displacement":e.displacement,"output.sourceFeatureRows":e.sourceFeatureRows,"output.maxAreaError":e.maxAreaError,...Object.fromEntries(K.map(t=>[`output.status.${t}`,e.status[t]]))}}var J=class{id;spatialContext;props;maximumIterations;crossingCapacity;maximumCorrections;edgeSubdivisionCount;estimatedCommandNodeCount;constructor(t){let n=qe(t);this.props=n,this.id=n.id??`flow-cartogram`;let{id:r}=this;this.spatialContext=_(r,n.spatialContext,v),V(r,n.grid);let{width:i,height:a}=n.grid,o=n.positions.length;this.edgeSubdivisionCount=Ke(r,n.edgeSubdivisionCount),d(n.positions,[`float32x2`],`${r} positions`),l(r,`positions rows`,o,3,W);for(let[e,t,i]of[[`ringOffsets`,n.ringOffsets,Math.floor(o/3)+1],[`polygonOffsets`,n.polygonOffsets,n.ringOffsets.length],[`featureOffsets`,n.featureOffsets,n.polygonOffsets.length]])d(t,[`uint32`],`${r} ${e}`),l(r,`${e} rows`,t.length,2,i);this.maximumIterations=n.maximumIterations??96,l(r,`maximumIterations`,this.maximumIterations,0,U),A(r,!n.densityRaster||n.crossingCapacity===void 0,`crossingCapacity must be omitted when densityRaster is supplied`),A(r,!n.densityRaster||n.maximumCorrections===void 0||n.maximumCorrections===0,`maximumCorrections must be 0 or omitted when densityRaster is supplied`),this.maximumCorrections=n.densityRaster?0:n.maximumCorrections??Be,l(r,`maximumCorrections`,this.maximumCorrections,0,Be),this.crossingCapacity=n.densityRaster?0:n.crossingCapacity??Math.min(o*this.edgeSubdivisionCount*a,G),n.densityRaster||l(r,`crossingCapacity`,this.crossingCapacity,2,G);let s=n.featureOffsets.length-1,u=i*a;for(let[e,t,i,a]of[[`values`,n.values,`float32`,s],[`parameters`,n.parameters,`float32`,8],[`output.positions`,n.output.positions,`float32x2`,o*this.edgeSubdivisionCount],[`output.ringOffsets`,n.output.ringOffsets,`uint32`,n.ringOffsets.length],[`output.displacement`,n.output.displacement,`float32x2`,u],[`output.sourceFeatureRows`,n.output.sourceFeatureRows,`uint32`,s],[`output.maxAreaError`,n.output.maxAreaError,`float32`,1]])A(r,!!t,`${e} must supply a packed ${i} view`),d(t,[i],`${r} ${e}`),c(r,e,t,a);for(let e of K){let t=n.output.status[e];A(r,t?.length===1,`output.status.${e} must contain one uint32 row`),d(t,[`uint32`],`${r} output.status.${e}`)}let h=n.densityRaster;if(h){A(r,!!h.id,`densityRaster.id must be a nonempty band name`);for(let[e,t,n]of[[`storage.values`,h.storage.values,`float32`],[`validity`,h.validity,`uint32`]])(t||e===`storage.values`)&&(A(r,t?.length===u,`densityRaster.${e} must contain exactly ${u} rows`),d(t,[n],`${r} densityRaster.${e}`));for(let[e,t]of[[`scale`,h.scale],[`offset`,h.offset]])t!==void 0&&m(r,`densityRaster.${e}`,t,-(2**127),2**127);let e=h.noDataValue;A(r,e===void 0||typeof e==`number`&&(Number.isNaN(e)||Number.isFinite(Math.fround(e))),`densityRaster.noDataValue must round to a finite float32 value or be NaN`)}let g=q(n.output);p(r,g,Je(n));let{status:y,maxAreaError:b}=n.output;ee(r,g,[[n.output.positions,n.output.displacement],[b,y.validity,y.converged],[y.approximation,y.candidateOverflow,y.unresolvedCount,y.iterationCount,y.iterationLimitReached]]),this.estimatedCommandNodeCount=672+(this.maximumCorrections+1)*(2*e(i*2,a*2).dispatchCountPerEncode+Ue+(n.densityRaster?0:He)+Ve*this.maximumIterations),f(r,this.estimatedCommandNodeCount)}getCommandNodes(e){let{id:n,props:r,crossingCapacity:i}=this,{width:a,height:c}=r.grid,l={...Je(r),...q(r.output)};s(n,e,Object.values(l)),S(e,n,l);let d=t(e.device,{width:a*2,height:c*2});A(n,d.supported,`grid.width and grid.height must fit reflected GPUFFT2D device limits: ${d.reason}`);let f=r.output.positions.length;for(let[t,r]of[[`reflected FFT plane`,a*c*4*8],[`vertex and displacement scratch`,(f+a*c)*8],[`topology BVH bounds`,(2*u(f)-1)*8],[`raster crossing plane`,i*4]])o(e.device,n,t,r,`reduce the grid, geometry or crossingCapacity`);return ze(e,this)}},Y=16,X=8,Z=6,Ye=24,Q=4,Xe=de({parameters:pe,caption:`Two regions deform toward a 3:1 area ratio. Faint outlines show the input.`,createInputs({world:e}){let t=Math.min(e.width/Y,e.height/X)*.92,n=(e.width-Y*t)/2,r=(e.height-X*t)/2,i={width:Y,height:X,affine:[t,0,n,0,t,r],pixelInterpretation:`area`},a=[],o=[],s=[],c=[];for(let[e,i]of[2,8].entries()){let l=a.length/2,u=i+Z,d=(i,u)=>{let d=a.length/2;a.push(n+i*t,r+u*t);let f=l+(d-l+1)%Ye;o.push(d,f);for(let t=0;t<Q;t++){let n=d*Q+t;s.push(n,t+1<Q?n+1:f*Q),c.push(e)}};for(let e=0;e<Z;e++)d(i+e,1);for(let e=0;e<Z;e++)d(u,1+e);for(let e=0;e<Z;e++)d(u-e,7);for(let e=0;e<Z;e++)d(i,7-e)}let l=[];for(let e=0;e<X;e+=2)for(let i=0;i<Y;i+=2)l.push(n+(i+.5)*t,r+(e+.5)*t);return{grid:i,positions:Float32Array.from(a),edges:Uint32Array.from(o),movedEdges:Uint32Array.from(s),movedRegions:Uint32Array.from(c),centers:Float32Array.from(l)}},build(e,t){let n=e.upload(`source-positions`,`float32x2`,t.positions),r=e.upload(`edges`,`uint32x2`,t.edges),i=e.upload(`moved-edges`,`uint32x2`,t.movedEdges),a=e.upload(`moved-regions`,`uint32`,t.movedRegions),o=e.upload(`target-weights`,`float32`,Float32Array.of(3,1)),s=e.upload(`feature-offsets`,`uint32`,Uint32Array.of(0,1,2)),c=e.upload(`polygon-offsets`,`uint32`,Uint32Array.of(0,1,2)),l=e.upload(`ring-offsets`,`uint32`,Uint32Array.of(0,Ye,n.length)),u=e.allocate(`flow-controls`,`float32`,8),d=e.allocate(`moved-positions`,`float32x2`,n.length*Q),f=e.allocate(`moved-ring-offsets`,`uint32`,l.length),p=e.allocate(`displacement`,`float32x2`,128),m=e.allocate(`source-rows`,`uint32`,o.length),h=e.allocate(`max-area-error`,`float32`,1),g=t=>e.allocate(t,`uint32`,1).view;e.graph.add(new J({grid:t.grid,parameters:u.view,positions:n.view,featureOffsets:s.view,polygonOffsets:c.view,ringOffsets:l.view,values:o.view,maximumIterations:24,maximumCorrections:1,edgeSubdivisionCount:Q,output:{positions:d.view,ringOffsets:f.view,displacement:p.view,sourceFeatureRows:m.view,maxAreaError:h.view,status:{validity:g(`validity`),iterationCount:g(`iteration-count`),converged:g(`converged`),iterationLimitReached:g(`iteration-limit-reached`),candidateOverflow:g(`candidate-overflow`),approximation:g(`approximation`),unresolvedCount:g(`unresolved-count`),crossingDetected:g(`crossing-detected`)}}}));let _=e.upload(`centers`,`float32x2`,t.centers),v=e.allocate(`flow-vectors`,`float32x4`,_.length);return me(e,{id:`draw-cartogram-displacement`,invocationCount:_.length,bindings:[{name:`centers`,buffer:_,access:`read`},{name:`displacement`,buffer:p,access:`read`},{name:`vectors`,buffer:v,access:`read_write`}],body:`
  let column = 2u * (index % ${Y/2}u);
  let row = 2u * (index / ${Y/2}u);
  let center = centers[centersOffset + index];
  let motion = displacement[displacementOffset + row * ${Y}u + column];
  vectors[vectorsOffset + index] = vec4f(center, center + motion);`}),{outputs:{positions:n,edges:r,movedEdges:i,movedRegions:a,moved:d,vectors:v},update:({smoothing:e,minimumDensity:n})=>u.write(ge(t.grid,{smoothing:e,minimumDensity:n}))}},interaction:fe(pe,{kind:`pad`,hint:`tune the flow`,x:`smoothing`,y:`minimumDensity`,decorate:(e,t)=>({glyphs:[{shape:`crosshair`,at:[t.x,t.y]}]})}),draw:({outputs:e})=>[{layer:`segments`,nodes:e.positions,edges:e.edges,context:!0,radius:1.5},{layer:`lines`,segments:e.vectors,alpha:.55,radius:1},{layer:`segments`,nodes:e.moved,edges:e.movedEdges,values:e.movedRegions,ramp:`categorical`,radius:2.5}]});export{Xe as default};