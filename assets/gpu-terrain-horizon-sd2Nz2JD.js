import{s as e,u as t}from"./wgsl-kernel-nodes-fscJqtt3.js";import{c as n,i as r,l as i,n as a,o,r as s,s as c,t as l,u}from"./terrain-illumination-utils-l4UnRWaP.js";import{r as d}from"./analysis-validation-error-CvcPbFHS.js";import{_ as f,d as p,f as m,i as h,l as g,m as _,p as v,r as y,v as b}from"./raster-band-utils-CSuUYOxG.js";import{a as x,f as S,n as C,r as w,u as T}from"./raster-grid-004g_EJ0.js";import{d as E,n as D}from"./construction-snapshot-DoJVhTks.js";import{D as O,_ as k,i as ee,x as A}from"./gpu-contributor-utils-OuVhDNj4.js";import{r as j}from"./terrain-binding-preflight-BtK0W7sy.js";import{a as M}from"./raster-grid-metadata-DO6MhI3g.js";import{t as N}from"./common-BvC4CAOY.js";import{t as te}from"./gpu-raster-buffer-to-texture-C6NRWGHC.js";import{a as P}from"./terrain-geomorphometry-utils-BhOWldiC.js";function F(e){let{sector:n,directionCount:r,mode:i}=e,a=e.horizonFormat??`float32`;if(i===`nadir`){if(e.horizon||e.sineSum||e.angleSum||e.anisotropicSum)throw Error(`Terrain horizon nadir output only accumulates nadirSum`)}else if(e.nadirSum)throw Error(`Terrain horizon zenith output cannot write nadirSum`);let o=[],s=[],c=``,u=e.sectorWGSL?`(${e.sectorWGSL})`:`${n}u`,d=(t,r)=>e.sectorWGSL?`${t} = select(${t} + ${r}, ${r}, ${u} == 0u);`:`${t} ${n===0?`=`:`+=`} ${r};`;if(e.horizon&&(a===`unorm16`?(o.push({name:`horizon`,view:e.horizon,type:`u32`,access:`read_write`}),c+=`fn encodeHorizonUnorm16(angle: f32) -> u32 {
  if (!isFiniteValue(angle)) { return 0u; }
  return 1u + u32(floor(clamp(angle, -90.0, 90.0) * ${t(l)} + 32767.0 + 0.5));
}
`,s.push(`let element = pixel * ${r}u + ${u};
  let wordIndex = horizonOffset + (element >> 1u);
  let shift = (element & 1u) * 16u;
  horizon[wordIndex] = (horizon[wordIndex] & ~(0xffffu << shift)) |
    (encodeHorizonUnorm16(horizonAngle) << shift);`)):(o.push({name:`horizon`,view:e.horizon,type:`f32`,access:`read_write`}),s.push(`horizon[horizonOffset + pixel * ${r}u + ${u}] = horizonAngle;`))),e.sineSum&&(o.push({name:`sineSum`,view:e.sineSum,type:`f32`,access:`read_write`}),s.push(d(`sineSum[sineSumOffset + pixel]`,`sin(max(horizonAngle, 0.0) * DEGREES_TO_RADIANS)`))),e.angleSum&&(o.push({name:`angleSum`,view:e.angleSum,type:`f32`,access:`read_write`}),s.push(d(`angleSum[angleSumOffset + pixel]`,`horizonAngle`))),e.anisotropicSum&&(o.push({name:`anisotropicSum`,view:e.anisotropicSum,type:`f32`,access:`read_write`}),c+=I(r),s.push(d(`anisotropicSum[anisotropicSumOffset + pixel]`,`getAnisotropicWeight(${u}) *
    sin(max(horizonAngle, 0.0) * DEGREES_TO_RADIANS)`))),e.nadirSum&&(o.push({name:`nadirSum`,view:e.nadirSum,type:`f32`,access:`read_write`}),s.push(d(`nadirSum[nadirSumOffset + pixel]`,`horizonAngle`))),o.length===0)throw Error(`Terrain horizon sector output requires at least one output`);let f=o.length+(e.reservedBindingCount??3),p=e.maximumBindingCount??8;if(f>p)throw Error(`Terrain horizon sector output needs ${f} storage bindings, more than the limit of ${p}`);return{bindings:o,declarations:c,wgsl:`{\n  ${s.join(`
  `)}\n  }`}}function I(e){return`fn getAnisotropicWeight(sector: u32) -> f32 {
  let mainDirection = settings[settingsOffset + 8u];
  let level = settings[settingsOffset + 9u];
  let minimumWeight = settings[settingsOffset + 10u];
  // Compass sector d is RVT direction (n - d) mod n; RVT angles run counterclockwise from north.
  let rvtDirection = f32((${e}u - sector) % ${e}u) * ${t(360/e)};
  let cosine = cos((rvtDirection - mainDirection) * 0.5 * DEGREES_TO_RADIANS);
  var power = 1.0;
  if (level > 0.0) {
    // pow is undefined for a zero or negative base; odd integer levels keep the sign like RVT.
    power = select(0.0, pow(abs(cosine), level), abs(cosine) > 0.0);
    if (cosine < 0.0 && fract(level * 0.5) != 0.0) { power = -power; }
  }
  return (1.0 - minimumWeight) * power + minimumWeight;
}
`}var L=65536,R=`
fn getTerrainSweepGroundStep(groundCell: vec2<f32>, xMajor: bool, slopeFixed: i32) -> f32 {
  let slope = f32(slopeFixed) / ${L}.0;
  return length(select(vec2<f32>(slope, 1.0), vec2<f32>(1.0, slope), xMajor) * groundCell);
}

fn getTerrainSweepReferenceCurvature(curvature: f32, referenceStep: f32) -> f32 {
  return curvature * referenceStep * referenceStep;
}

fn getTerrainSweepRankRise(elevation: f32, centerElevation: f32, zFactor: f32,
                           referenceCurvature: f32, majorSteps: f32) -> f32 {
  return zFactor * (elevation - centerElevation) -
    referenceCurvature * (majorSteps * majorSteps);
}

// Compare in major-step units. Both searches keep the nearer candidate on ties.
fn isTerrainSweepTangentGreater(candidateRise: f32, candidateSteps: f32,
                                bestRise: f32, bestSteps: f32) -> bool {
  return candidateRise * bestSteps > bestRise * candidateSteps;
}

// Re-evaluate only the selected sample using the observer's metric step length.
fn getTerrainSweepHorizonAngle(elevation: f32, centerElevation: f32, zFactor: f32,
                               curvature: f32, groundDistance: f32) -> f32 {
  let rise = zFactor * (elevation - centerElevation) -
    curvature * groundDistance * groundDistance;
  return atan(rise / groundDistance) * RADIANS_TO_DEGREES;
}
`,z=32767,B={cellSizeIndex:0,northEdgeIndex:4},ne=64,re=2**24-1;function V(e,t,n){let r=t.sweepReferenceCellSize,i=t.sweepSourceGrid;d(e,r!==void 0&&i!==void 0,`sweepReferenceCellSize and sweepSourceGrid are required for sweep settings`),d(e,r.length===2,`sweepReferenceCellSize must contain exactly two positive finite ground cell sizes`);for(let[t,n]of r.entries())A(e,`sweepReferenceCellSize[${t}]`,n,Number.MIN_VALUE);let a=t.sweepOrigin??[0,0];d(e,a.length===2&&a.every(Number.isSafeInteger),`sweepOrigin must contain two safe integer source overview pixel coordinates`),k(e,`sweepSourceGrid.height`,i.height,1,re),k(e,`sweepSourceGrid.width`,i.width,1,2**53-1),d(e,a[0]>=0&&a[1]>=0&&a[0]+n.width<=i.width&&a[1]+n.height<=i.height,`sweepOrigin and window dimensions must lie inside sweepSourceGrid`);let o=w(i);return A(e,`sweepSourceGrid.cellSizeX`,o.cellSize[0],Number.MIN_VALUE),A(e,`sweepSourceGrid.cellSizeY`,o.cellSize[1],Number.MIN_VALUE),A(e,`sweepSourceGrid.northEdge`,o.northEdge),A(e,`sweepSourceGrid.southEdge`,o.southEdge),Float32Array.from([...r,a[0]%L,a[1]%L,...o.cellSize,o.northEdge,o.southEdge,i.height,a[1],0,0])}function H(e,t){return t===void 0?x(e,B):`${x(e,{cellSizeIndex:t,northEdgeIndex:t+2}).replaceAll(`getGroundCellSize`,`getSourceGroundCellSize`).replaceAll(`f32(HEIGHT)`,`settings[settingsOffset + ${t+4}u]`)}
fn getGroundCellSize(row: u32) -> vec2<f32> {
  return getSourceGroundCellSize(row + u32(settings[settingsOffset + ${t+5}u]));
}`}function ie(e,t,n=0){let r=((n%L*e+32768)%L+L)%L;return Math.floor((e*t+r)/L)}function U(e,t,n,r=[0,0]){let[i,a]=e;if(!Number.isFinite(i)||!Number.isFinite(a)||i===0&&a===0)throw Error(`Terrain sweep direction must be finite and non-zero`);if(!Number.isSafeInteger(t)||!Number.isSafeInteger(n)||t<1||n<1||t>32767||n>32767)throw Error(`Terrain sweep extents must be integers in [1, ${z}]`);let o=Math.abs(i)>=Math.abs(a),s=o?i:a,c=Math.round((o?a:i)/s*L)+0,l=o?t:n,u=o?n:t,d=ie(c,l-1,r[+!o]);return{xMajor:o,slopeFixed:c,travelSign:s>0?1:-1,firstLine:-Math.max(0,d)+0,lineCount:u+Math.abs(d),stepPixelLength:Math.fround(Math.hypot(1,c/L))}}var W=64,G=7;function ae(t,n){let r=n.directions.length,i=new Uint32Array(r*G),a=new Float32Array(1),o=new Int32Array(1),s=e=>(a[0]=e,new Uint32Array(a.buffer)[0]),c=e=>(o[0]=e,new Uint32Array(o.buffer)[0]);for(let[e,t]of n.directions.entries()){let r=U(t,n.width,n.height);i.set([+!!r.xMajor,c(r.slopeFixed),c(r.travelSign),s(r.stepPixelLength),s(t[0]),s(t[1]),e],e*G)}let l=E(t,`${n.id}-sweep-sector-records`,`uint32`,Math.max(r,1)*W);return{writeNode:e(t,{id:`${n.id}-sweep-sectors`,operation:`GPUTerrainHorizon`,variant:`sweep-sector-table`,bindings:[{name:`records`,view:l,type:`u32`,access:`read_write`}],invocationCount:i.length,declarations:`const SECTOR_WORDS = array<u32, ${i.length}>(${Array.from(i,e=>`${e}u`).join(`, `)});`,body:`let sector = index / ${G}u;
  let word = index % ${G}u;
  records[recordsOffset + sector * ${W}u + word] = SECTOR_WORDS[index];`}),getRecord:e=>t.createDataView(l.buffer,{format:`uint32`,length:G,byteOffset:l.byteOffset+e*W*4})}}var K=`sectorRecord[sectorRecordOffset + 6u]`;function q(n,r){let{width:i,height:a,geometry:o}=r,s=o.kind===`table`?4:5;if(r.outputBindings.length>s)throw Error(`${r.id} sweep supports at most ${s} output bindings`);if(!Number.isFinite(r.maximumRadius)||r.maximumRadius<=0)throw Error(`${r.id} sweep maximumRadius must be positive`);let c=o.kind===`baked`?U(o.direction,i,a):void 0;if(i>32767||a>32767)throw Error(`${r.id} sweep extents must not exceed ${z}`);let l=r.cellSizeMode===`uniform`?`0u`:`HEIGHT / 2u`,u=o.kind===`settings`?o.index:0,d=o.kind===`settings`?o.groundDirectionIndex:0,f=`${o.kind===`table`?`var xMajor = sectorRecord[sectorRecordOffset] != 0u;
  var slopeFixed = bitcast<i32>(sectorRecord[sectorRecordOffset + 1u]);
  var travelSign = bitcast<i32>(sectorRecord[sectorRecordOffset + 2u]);
  var stepPixelLength = bitcast<f32>(sectorRecord[sectorRecordOffset + 3u]);
  let groundDirection = vec2<f32>(
    bitcast<f32>(sectorRecord[sectorRecordOffset + 4u]),
    bitcast<f32>(sectorRecord[sectorRecordOffset + 5u])
  );`:c?`var xMajor = ${c.xMajor?`true`:`false`};
  var slopeFixed: i32 = ${c.slopeFixed};
  var travelSign: i32 = ${c.travelSign};
  var stepPixelLength: f32 = ${t(c.stepPixelLength)};
  let groundDirection = GROUND_DIRECTION;`:`var xMajor = settings[settingsOffset + ${u}u] != 0.0;
  var slopeFixed = i32(settings[settingsOffset + ${u+1}u]);
  var travelSign = select(-1, 1, settings[settingsOffset + ${u+2}u] > 0.0);
  var stepPixelLength = settings[settingsOffset + ${u+3}u];
  ${o.kind===`settings`&&o.rowDirection===`north`?`var`:`let`} groundDirection = vec2<f32>(
    settings[settingsOffset + ${d}u],
    settings[settingsOffset + ${d+1}u]
  );${o.kind===`settings`&&o.rowDirection===`north`?`
  // The packed line assumes south-advancing rows; mirror it for north-advancing rows. Negating the
  // row component negates the slope, and the travel sign of y-major lines.
  groundDirection.y = -groundDirection.y;
  slopeFixed = -slopeFixed;
  if (!xMajor) { travelSign = -travelSign; }`:``}`}
  // The direction is a ground azimuth; on anisotropic cells the line follows the pixel direction
  // of the reference row instead (CPU twin: getTerrainSweepGroundLineGeometry).
  let referenceCell = ${r.referenceCellSizeIndex===void 0?`getGroundCellSize(${l})`:`vec2<f32>(settings[settingsOffset + ${r.referenceCellSizeIndex}u], settings[settingsOffset + ${r.referenceCellSizeIndex+1}u])`};
  if (referenceCell.x != referenceCell.y && all(referenceCell > vec2<f32>(0.0)) &&
      isFiniteValue(referenceCell.x + referenceCell.y) && any(groundDirection != vec2<f32>(0.0))) {
    let pixelDirection = groundDirection / referenceCell;
    xMajor = abs(pixelDirection.x) >= abs(pixelDirection.y);
    let majorComponent = select(pixelDirection.y, pixelDirection.x, xMajor);
    let minorComponent = select(pixelDirection.x, pixelDirection.y, xMajor);
    slopeFixed = i32(round((minorComponent / majorComponent) * ${L}.0));
    travelSign = select(-1, 1, majorComponent > 0.0);
    stepPixelLength = length(vec2<f32>(1.0, f32(slopeFixed) / ${L}.0));
  }`,p=[{name:`elevationValues`,view:r.elevationValues,type:`f32`,access:`read`},{name:`settings`,view:r.settings,type:`f32`,access:`read`},{name:`hull`,view:r.hull,type:`u32`,access:`read_write`},...o.kind===`table`?[{name:`sectorRecord`,view:o.record,type:`u32`,access:`read`}]:[],...r.outputBindings];return e(n,{id:r.id,operation:`GPUTerrainHorizon`,variant:`sweep-${r.cellSizeMode}`,bindings:p,workgroupSize:ne,invocationCount:i+a,declarations:`${oe(r)}
${o.kind===`baked`?`const GROUND_DIRECTION: vec2<f32> = vec2<f32>(${t(o.direction[0])}, ${t(o.direction[1])});`:``}`,body:`${f}
  let majorExtent = select(HEIGHT, WIDTH, xMajor);
  let minorExtent = select(WIDTH, HEIGHT, xMajor);
  let origin = ${r.originIndex===void 0?`0u`:`u32(settings[settingsOffset + ${r.originIndex}u + select(1u, 0u, xMajor)])`};
  // Unsigned arithmetic retains the exact low 16 product bits for either slope sign.
  sweepPhase = i32((bitcast<u32>(slopeFixed) * origin + 32768u) & 65535u);
  let lastOffset = getFixedOffset(slopeFixed, i32(majorExtent) - 1);
  let lineCount = i32(minorExtent) + abs(lastOffset);
  if (i32(index) >= lineCount) {
    return;
  }
  sweepXMajor = xMajor;
  sweepSlopeFixed = slopeFixed;
  sweepTravel = travelSign;
  sweepMajorExtent = i32(majorExtent);
  sweepMinorExtent = i32(minorExtent);
  sweepLine = i32(index) - max(0, lastOffset);
  sweepZ = f32(${r.zFactorSign}) * settings[settingsOffset + 2u];
  let curvature = settings[settingsOffset + 3u];
  sweepMaximumDistance = settings[settingsOffset + 6u];
  sweepStepPixelLength = stepPixelLength;
  let referenceStep = getTerrainSweepGroundStep(referenceCell, xMajor, slopeFixed);
  sweepCurvature = getTerrainSweepReferenceCurvature(curvature, referenceStep);
  var previous = NONE;
  for (var stepIndex = 0; stepIndex < sweepMajorExtent; stepIndex++) {
    let major = select(stepIndex, sweepMajorExtent - 1 - stepIndex, travelSign > 0);
    let minor = sweepLine + getFixedOffset(slopeFixed, major);
    if (minor < 0 || minor >= sweepMinorExtent) {
      continue;
    }
    let pixel = select(u32(major) * WIDTH + u32(minor), u32(minor) * WIDTH + u32(major), xMajor);
    let next = previous;
    previous = pixel;
    var firstAhead = NONE;
    if (next != NONE) {
      firstAhead = select(hull[hullOffset + next], next, isValidPixel(next));
    }
    var horizonAngle = getQuietNaN(pixel);
    if (!isValidPixel(pixel)) {
      hull[hullOffset + pixel] = firstAhead;
    } else {
      sweepElevation = elevationValues[elevationValuesOffset + pixel];
      sweepMajor = major;
      var tangent = firstAhead;
      if (tangent != NONE) {
        var chain = hull[hullOffset + tangent];
        while (chain != NONE && isGrowing(chain, tangent)) {
          tangent = chain;
          chain = hull[hullOffset + chain];
        }
      }
      hull[hullOffset + pixel] = tangent;
      let pixelStep = getStepLength(pixel / WIDTH, xMajor, slopeFixed);
      if (pixelStep > 0.0 && isFiniteValue(pixelStep)) {
        sweepPixelStep = pixelStep;
        var best = NONE;
        if (firstAhead != NONE && isInsideWindow(firstAhead)) {
          if (isInsideWindow(tangent)) {
            best = tangent;
          } else {
            best = queryWindow(firstAhead);
          }
        }
        if (best == NONE) {
          horizonAngle = 0.0;
        } else {
          let groundDistance = getDistanceIndex(best) * pixelStep;
          horizonAngle = getTerrainSweepHorizonAngle(elevationValues[elevationValuesOffset + best],
            sweepElevation, sweepZ, curvature, groundDistance);
        }
      }
    }
    {
      ${r.outputWGSL}
    }
  }`})}function oe(e){return`const WIDTH: u32 = ${e.width}u;
const HEIGHT: u32 = ${e.height}u;
const NONE: u32 = 0xffffffffu;
const MAXIMUM_RADIUS: f32 = ${t(e.maximumRadius)};
${a}
${R}
${H(e.cellSizeMode,e.sourceGridIndex)}
var<private> sweepXMajor: bool;
var<private> sweepSlopeFixed: i32;
var<private> sweepTravel: i32;
var<private> sweepMajorExtent: i32;
var<private> sweepMinorExtent: i32;
var<private> sweepLine: i32;
var<private> sweepZ: f32;
var<private> sweepCurvature: f32;
var<private> sweepMaximumDistance: f32;
var<private> sweepStepPixelLength: f32;
var<private> sweepPixelStep: f32;
var<private> sweepElevation: f32;
var<private> sweepMajor: i32;
var<private> sweepPhase: i32;
fn getFixedOffset(slopeFixed: i32, major: i32) -> i32 {
  return (slopeFixed * major + sweepPhase) >> 16u;
}
// Ground length of one major step on the pixel row, using the row's cell size.
fn getStepLength(row: u32, xMajor: bool, slopeFixed: i32) -> f32 {
  return getTerrainSweepGroundStep(getGroundCellSize(row), xMajor, slopeFixed);
}
// Canonical elevation is NaN exactly where a pixel is invalid.
fn isValidPixel(pixel: u32) -> bool {
  return isFiniteValue(elevationValues[elevationValuesOffset + pixel]);
}
fn getMajorIndex(pixel: u32) -> i32 {
  return i32(select(pixel / WIDTH, pixel % WIDTH, sweepXMajor));
}
fn getDistanceIndex(pixel: u32) -> f32 {
  return f32(abs(getMajorIndex(pixel) - sweepMajor));
}
// Hull-metric rise for the sample at distance index kf (curvature uses the reference step).
fn getRise(pixel: u32, kf: f32) -> f32 {
  return getTerrainSweepRankRise(elevationValues[elevationValuesOffset + pixel],
    sweepElevation, sweepZ, sweepCurvature, kf);
}
// True when sample r has a strictly larger tangent than sample c (cross-multiplied, exact ties).
fn isGrowing(r: u32, c: u32) -> bool {
  let kr = getDistanceIndex(r);
  let kc = getDistanceIndex(c);
  return isTerrainSweepTangentGreater(getRise(r, kr), kr, getRise(c, kc), kc);
}
fn isInsideWindow(pixel: u32) -> bool {
  let kf = getDistanceIndex(pixel);
  return kf * sweepStepPixelLength <= MAXIMUM_RADIUS &&
    (sweepMaximumDistance <= 0.0 || kf * sweepPixelStep <= sweepMaximumDistance);
}
// First valid pixel strictly after c on the line, NONE at the end.
fn getValidAfter(c: u32) -> u32 {
  let major = getMajorIndex(c) + sweepTravel;
  if (major < 0 || major >= sweepMajorExtent) { return NONE; }
  let minor = sweepLine + getFixedOffset(sweepSlopeFixed, major);
  if (minor < 0 || minor >= sweepMinorExtent) { return NONE; }
  let pixel = select(u32(major) * WIDTH + u32(minor), u32(minor) * WIDTH + u32(major), sweepXMajor);
  return select(hull[hullOffset + pixel], pixel, isValidPixel(pixel));
}
// Exact maximum over the in-window samples at or after start (start is valid and inside).
fn queryWindow(start: u32) -> u32 {
  var best = NONE;
  var t = start;
  loop {
    if (t == NONE || !isInsideWindow(t)) { break; }
    var c = t;
    var r = hull[hullOffset + c];
    while (r != NONE && isInsideWindow(r) && isGrowing(r, c)) {
      c = r;
      r = hull[hullOffset + r];
    }
    if (best == NONE) {
      best = c;
    } else if (isGrowing(c, best)) {
      best = c;
    }
    if (r == NONE || isInsideWindow(r)) { break; }
    t = getValidAfter(c);
  }
  return best;
}
${e.outputDeclarations??``}`}function se(e,t,n){_(`getGPUTerrainHorizonParameterValues`,t),e.sweepSourceGrid&&_(`getGPUTerrainHorizonParameterValues sweepSourceGrid`,e.sweepSourceGrid);let r=e.sweepReferenceCellSize!==void 0||e.sweepOrigin!==void 0||e.sweepSourceGrid!==void 0;d(`getGPUTerrainHorizonParameterValues`,!r||e.sweepReferenceCellSize!==void 0&&e.sweepSourceGrid!==void 0,`sweepReferenceCellSize and sweepSourceGrid are required for sweep settings`);let a=e.rvtDirectionDegrees!==void 0||e.anisotropyLevel!==void 0||e.anisotropyMinimumWeight!==void 0,o=r||a||n!==void 0&&n.length>=12,s=n??new Float32Array(r?24:o?12:8);i(`getGPUTerrainHorizonParameterValues`,t),g(`getGPUTerrainHorizonParameterValues`,s,r?24:a?12:8);let c=e.rvtDirectionDegrees??315,l=e.anisotropyLevel??4,u=e.anisotropyMinimumWeight??.4;if(o){if(d(`getGPUTerrainHorizonParameterValues`,Number.isFinite(Math.fround(c)),`rvtDirectionDegrees (anisotropy azimuth) must remain finite after float32 conversion; received ${c}, encoded ${Math.fround(c)}`),!Number.isSafeInteger(l)||l<0)throw Error(`Terrain horizon anisotropy level must be a non-negative integer`);if(!Number.isFinite(u)||u<0||u>1)throw Error(`Terrain horizon anisotropy minimum weight must be in [0, 1]`)}return s.set([0,0,e.zFactor??1,e.curvatureCoefficient??0,0,0,e.maximumDistance??0,0]),S(s,t,B),o&&s.set([c,l,u,0],8),e.sweepReferenceCellSize&&s.set(V(`getGPUTerrainHorizonParameterValues`,e,t),12),s}var ce=2**53-1-1;function le(e,t=1,n=e){J(`Terrain horizon`,e,t),d(`Terrain horizon`,Number.isFinite(n)&&n>=1,`maximumSampleDistance must be finite and >= 1`);let r=Math.min(e,n),i=[];for(let e=1;e<=r;)i.push(e),e=Math.max(e+1,e*t);return e<=n&&i[i.length-1]<e&&i.push(e),Float32Array.from(i)}function J(e,t,n){k(e,`maximumRadius`,t,1,2**53-1),d(e,Number.isFinite(n)&&n>=1,`stepGrowth must be finite and >= 1`)}function Y(e,t,n=`south`){let r=2*Math.PI*e/t,i=n===`south`?-1:1,a=e=>Math.abs(e)<1e-9?0:Math.fround(e);return[a(Math.sin(r)),a(i*Math.cos(r))]}var ue=[`id`,`grid`,`elevation`,`parameters`,`output`,`directionCount`,`maximumRadius`,`stepGrowth`,`algorithm`,`parameterLayout`,`maximumStepsPerDispatch`,`cellSizeMode`,`rowDirection`,`horizonFormat`],de=class{id;props;directionCount;stepDistances;horizonFormat;algorithm;parameterLayout;maximumRadius;rowDirection;constructor(e){let t=D(e,ue);this.id=t.id??`terrain-horizon`,this.props=t;let{id:n}=this,{output:r}=t,i=M(n,t.grid),a=t.directionCount??16;if(!Number.isSafeInteger(a)||a<4||a>64)throw Error(`${n} directionCount must be an integer in [4, 64]`);if(this.directionCount=a,J(n,t.maximumRadius,t.stepGrowth??1),this.maximumRadius=t.maximumRadius,this.parameterLayout=t.parameterLayout??`standard`,d(n,this.parameterLayout===`standard`||this.parameterLayout===`sweep`,`parameterLayout must be standard or sweep`),(t.algorithm??`march`)===`march`&&k(n,`maximumRadius`,this.maximumRadius,1,ce),!r.horizon&&!r.skyViewFactor&&!r.irradianceSkyViewFactor&&!r.positiveOpenness&&!r.negativeOpenness&&!r.anisotropicSkyViewFactor&&!r.validity&&!r.skyViewFactorTexture)throw Error(`${n} requires at least one output`);if(o(n,t.horizonFormat??`float32`),this.horizonFormat=t.horizonFormat??`float32`,this.algorithm=t.algorithm??`march`,this.algorithm!==`march`&&this.algorithm!==`sweep`)throw Error(`${n} algorithm must be march or sweep`);if(this.algorithm===`sweep`){if((t.stepGrowth??1)!==1)throw Error(`${n} stepGrowth applies to the march algorithm only`);if(t.grid.width>32767||t.grid.height>32767)throw Error(`${n} sweep supports extents up to ${z}`)}if(this.stepDistances=this.algorithm===`march`?le(t.maximumRadius,t.stepGrowth??1,Math.max(1,Math.ceil(Math.hypot(t.grid.width-1,t.grid.height-1)))):new Float32Array,t.maximumStepsPerDispatch!==void 0&&!(Number.isFinite(t.maximumStepsPerDispatch)&&t.maximumStepsPerDispatch>0))throw Error(`${n} maximumStepsPerDispatch must be positive`);c(n,`output.horizon`,r.horizon,this.horizonFormat,i,a),u(n,`output.skyViewFactor`,r.skyViewFactor,`float32`,i),u(n,`output.irradianceSkyViewFactor`,r.irradianceSkyViewFactor,`float32`,i),u(n,`output.positiveOpenness`,r.positiveOpenness,`float32`,i),u(n,`output.negativeOpenness`,r.negativeOpenness,`float32`,i),u(n,`output.anisotropicSkyViewFactor`,r.anisotropicSkyViewFactor,`float32`,i),u(n,`output.validity`,r.validity,`uint32`,i),b(n,t.parameters,this.parameterLayout===`sweep`?24:r.anisotropicSkyViewFactor?12:8),f(n,`output.skyViewFactorTexture`,r.skyViewFactorTexture,[`r32float`,`rgba32float`],t.grid),T(n,t.cellSizeMode??`uniform`),v(n,t.grid,t.cellSizeMode),_(n,t.grid),this.rowDirection=P(n,t.grid,t.rowDirection),m(n,[r.horizon,r.skyViewFactor,r.irradianceSkyViewFactor,r.positiveOpenness,r.negativeOpenness,r.anisotropicSkyViewFactor,r.validity],[...y(t.elevation),t.parameters])}getHaloStage(){return d(this.id,(this.props.cellSizeMode??`uniform`)===`uniform`||this.parameterLayout===`sweep`,`latitude-dependent halo needs parameterLayout sweep with a shared sweepSourceGrid`),this.algorithm===`march`?{requiredHalo:this.maximumRadius+1}:(d(this.id,this.parameterLayout===`sweep`,`algorithm sweep needs parameterLayout sweep for a seamless halo bound`),{requiredHalo:this.maximumRadius})}getCommandNodes(i){j(i,this.id,this.props,{"canonical and hull planes":4*this.props.grid.width*this.props.grid.height,"horizon map":!this.props.output.horizon&&this.props.output.irradianceSkyViewFactor?4*this.props.grid.width*this.props.grid.height*this.directionCount:0,"sector table":this.algorithm===`sweep`||this.horizonFormat===`unorm16`&&this.directionCount%2==1?256*this.directionCount:256*Math.ceil(this.directionCount/Math.max(1,Math.min(this.directionCount,Math.floor((this.props.maximumStepsPerDispatch??$)/(this.props.grid.width*this.props.grid.height*this.stepDistances.length)))))});let{id:o,props:c,directionCount:l}=this,{output:u}=c,{width:d,height:f}=c.grid;p(o,i,c.elevation,[u.skyViewFactorTexture]),O(o,i,[c.parameters,u.horizon,u.skyViewFactor,u.irradianceSkyViewFactor,u.positiveOpenness,u.negativeOpenness,u.anisotropicSkyViewFactor,u.validity]);let m=d*f,g=u.horizon?this.horizonFormat:`float32`,_=u.horizon??(u.irradianceSkyViewFactor?E(i,`${o}-horizon-map`,`float32`,r(`float32`,m,l)):void 0);_&&n(o,`horizon`,r(g,m,l)*4,i.device.limits.maxStorageBufferBindingSize);let v=h(i,o,c.elevation,c.grid,!0),y=[...v.nodes],b=v.band.storage.values,x=v.band.validity,S=u.skyViewFactor??(u.skyViewFactorTexture?E(i,`${o}-sky-view-factor`,`float32`,m):void 0),C=!!(S||u.positiveOpenness),w=C?E(i,`${o}-sine-sum`,`float32`,m):void 0,T=C?E(i,`${o}-angle-sum`,`float32`,m):void 0,D=u.anisotropicSkyViewFactor?E(i,`${o}-anisotropic-sum`,`float32`,m):void 0,k=u.negativeOpenness?E(i,`${o}-nadir-sum`,`float32`,m):void 0,A=this.rowDirection,M=c.cellSizeMode??`uniform`,N=this.algorithm===`march`?Array.from(this.stepDistances,t).join(`, `):``,P=this.algorithm===`sweep`?E(i,`${o}-sweep-hull`,`uint32`,m):void 0,F=!P&&(this.horizonFormat!==`unorm16`||l%2!=1);F&&y.push(...pe(i,{id:o,width:d,height:f,directionCount:l,rowDirection:A,distances:N,stepCount:this.stepDistances.length,sourceGridIndex:this.parameterLayout===`sweep`?16:void 0,maximumStepsPerDispatch:c.maximumStepsPerDispatch??$,cellSizeMode:M,elevationValues:b,settings:c.parameters,horizonFormat:g,horizon:_,sineSum:w,angleSum:T,anisotropicSum:D,nadirSum:k}));let L=!F&&!P?Z(i,{id:o,directionCount:l,sectorsPerRange:1}):void 0;L&&y.push(L.writeNode);let R=P?ae(i,{id:o,width:d,height:f,directions:Array.from({length:l},(e,t)=>Y(t,l,A))}):void 0;R&&y.push(R.writeNode);for(let e=0;!F&&e<l;e++)P?y.push(...fe(i,{id:`${o}-horizon-${e}`,width:d,height:f,sectorRecord:R.getRecord(e),directionCount:l,maximumRadius:this.maximumRadius,originIndex:this.parameterLayout===`sweep`?14:void 0,sourceGridIndex:this.parameterLayout===`sweep`?16:void 0,referenceCellSizeIndex:this.parameterLayout===`sweep`?12:void 0,cellSizeMode:M,elevationValues:b,settings:c.parameters,hull:P,horizonFormat:g,horizon:_,sineSum:w,angleSum:T,anisotropicSum:D,nadirSum:k})):y.push(me(i,{id:`${o}-horizon-${e}`,width:d,height:f,sectorRange:L.getRange(e),directionCount:l,rowDirection:A,distances:N,stepCount:this.stepDistances.length,sourceGridIndex:this.parameterLayout===`sweep`?16:void 0,cellSizeMode:M,elevationValues:b,settings:c.parameters,horizonFormat:g,horizon:_,sineSum:w,angleSum:T,anisotropicSum:D,nadirSum:k}));if(S||u.positiveOpenness||u.validity){let t=[{name:`elevationValidity`,view:x,type:`u32`,access:`read`}];w&&T&&t.push({name:`sineSum`,view:w,type:`f32`,access:`read`},{name:`angleSum`,view:T,type:`f32`,access:`read`}),S&&t.push({name:`skyView`,view:S,type:`f32`,access:`read_write`}),u.positiveOpenness&&t.push({name:`openness`,view:u.positiveOpenness,type:`f32`,access:`read_write`}),u.validity&&t.push({name:`validityValues`,view:u.validity,type:`u32`,access:`read_write`}),y.push(e(i,{id:`${o}-sky-view`,operation:`GPUTerrainHorizon`,variant:`sky-view`,bindings:t,invocationCount:m,declarations:`const DIRECTION_COUNT: f32 = ${l}.0;
${a}`,body:`let isValid = elevationValidity[elevationValidityOffset + index] != 0u${w?` &&
    isFiniteValue(angleSum[angleSumOffset + index])`:``};
  let invalidValue = getQuietNaN(index);
  ${S?`skyView[skyViewOffset + index] = select(invalidValue,
    1.0 - sineSum[sineSumOffset + index] / DIRECTION_COUNT, isValid);`:``}
  ${u.positiveOpenness?`openness[opennessOffset + index] = select(invalidValue,
    90.0 - angleSum[angleSumOffset + index] / DIRECTION_COUNT, isValid);`:``}
  ${u.validity?`validityValues[validityValuesOffset + index] = select(0u, 1u, isValid);`:``}`}))}if(u.irradianceSkyViewFactor&&_&&y.push(e(i,{id:`${o}-irradiance-sky-view`,operation:`GPUTerrainHorizon`,variant:`irradiance-sky-view-${g}`,bindings:[{name:`elevationValidity`,view:x,type:`u32`,access:`read`},{name:`horizon`,view:_,type:g===`unorm16`?`u32`:`f32`,access:`read`},{name:`irradianceSkyView`,view:u.irradianceSkyViewFactor,type:`f32`,access:`read_write`}],invocationCount:m,declarations:`const DIRECTION_COUNT: u32 = ${l}u;
${a}
${s(g,`horizon`)}`,body:`var sineSquaredSum = 0.0;
  for (var sector = 0u; sector < DIRECTION_COUNT; sector++) {
    let sine = sin(max(readHorizonAngle(index * DIRECTION_COUNT + sector), 0.0) * DEGREES_TO_RADIANS);
    sineSquaredSum += sine * sine;
  }
  let isValid = elevationValidity[elevationValidityOffset + index] != 0u &&
    isFiniteValue(sineSquaredSum);
  irradianceSkyView[irradianceSkyViewOffset + index] = select(getQuietNaN(index),
    1.0 - sineSquaredSum / f32(DIRECTION_COUNT), isValid);`})),D&&u.anisotropicSkyViewFactor||k&&u.negativeOpenness){let t=[{name:`elevationValidity`,view:x,type:`u32`,access:`read`}],n=`elevationValidity[elevationValidityOffset + index] != 0u`,r=``;D&&u.anisotropicSkyViewFactor&&(t.push({name:`settings`,view:c.parameters,type:`f32`,access:`read`},{name:`anisotropicSum`,view:D,type:`f32`,access:`read`},{name:`anisotropicSkyView`,view:u.anisotropicSkyViewFactor,type:`f32`,access:`read_write`}),n+=` &&
    isFiniteValue(anisotropicSum[anisotropicSumOffset + index])`,r+=`var weightSum = 0.0;
  for (var sector = 0u; sector < DIRECTION_COUNT_U32; sector++) {
    weightSum += getAnisotropicWeight(sector);
  }
  anisotropicSkyView[anisotropicSkyViewOffset + index] = select(invalidValue,
    1.0 - anisotropicSum[anisotropicSumOffset + index] / weightSum, isValid);
  `),k&&u.negativeOpenness&&(t.push({name:`nadirSum`,view:k,type:`f32`,access:`read`},{name:`negativeOpennessValues`,view:u.negativeOpenness,type:`f32`,access:`read_write`}),n+=` &&
    isFiniteValue(nadirSum[nadirSumOffset + index])`,r+=`negativeOpennessValues[negativeOpennessValuesOffset + index] = select(invalidValue,
    90.0 - nadirSum[nadirSumOffset + index] / DIRECTION_COUNT, isValid);
  `),y.push(e(i,{id:`${o}-extended`,operation:`GPUTerrainHorizon`,variant:`extended`,bindings:t,invocationCount:m,declarations:`const DIRECTION_COUNT: f32 = ${l}.0;
const DIRECTION_COUNT_U32: u32 = ${l}u;
${a}
${D?I(l):``}`,body:`let isValid = ${n};
  let invalidValue = getQuietNaN(index);
  ${r}`}))}if(u.skyViewFactorTexture&&S){let e=u.skyViewFactorTexture;y.push(...ee(i,()=>new te({id:`${o}-sky-view-texture`,input:{id:`${o}-sky-view-band`,format:`float32`,storage:{kind:`buffer`,values:S}},output:e,channel:0}).addToGraph(i)))}return y}};function fe(e,t){let n={width:t.width,height:t.height,geometry:{kind:`table`,record:t.sectorRecord},maximumRadius:t.maximumRadius,originIndex:t.originIndex,sourceGridIndex:t.sourceGridIndex,referenceCellSizeIndex:t.referenceCellSizeIndex,cellSizeMode:t.cellSizeMode,elevationValues:t.elevationValues,settings:t.settings,hull:t.hull},r=[];if(t.horizon||t.sineSum||t.angleSum||t.anisotropicSum){let i=F({sector:0,sectorWGSL:K,directionCount:t.directionCount,horizonFormat:t.horizonFormat,horizon:t.horizon,sineSum:t.sineSum,angleSum:t.angleSum,anisotropicSum:t.anisotropicSum,mode:`zenith`,reservedBindingCount:4});r.push(q(e,{...n,id:t.id,zFactorSign:1,outputBindings:i.bindings,outputDeclarations:i.declarations,outputWGSL:i.wgsl}))}if(t.nadirSum){let i=F({sector:0,sectorWGSL:K,directionCount:t.directionCount,nadirSum:t.nadirSum,mode:`nadir`,reservedBindingCount:4});r.push(q(e,{...n,id:`${t.id}-nadir`,zFactorSign:-1,outputBindings:i.bindings,outputDeclarations:i.declarations,outputWGSL:i.wgsl}))}return r}var X=64;function Z(t,n){let{directionCount:r,sectorsPerRange:i}=n,a=Math.ceil(r/i),o=E(t,`${n.id}-sector-range-words`,`uint32`,a*X);return{rangeCount:a,writeNode:e(t,{id:`${n.id}-sector-ranges`,operation:`GPUTerrainHorizon`,variant:`sector-ranges`,bindings:[{name:`ranges`,view:o,type:`u32`,access:`read_write`}],invocationCount:a,body:`let first = index * ${i}u;
  ranges[rangesOffset + index * ${X}u] = first;
  ranges[rangesOffset + index * ${X}u + 1u] = min(${r}u, first + ${i}u);`}),getRange:e=>t.createDataView(o.buffer,{format:`uint32`,length:2,byteOffset:o.byteOffset+e*X*4})}}var Q=`// Canonical elevation is NaN exactly where a pixel is invalid, so the march kernels need no
// validity binding (its slot holds the sector range word).
fn isValidPixel(column: u32, row: u32) -> bool {
  return isFiniteValue(elevationValues[elevationValuesOffset + row * WIDTH + column]);
}
fn getElevation(column: u32, row: u32) -> f32 {
  return elevationValues[elevationValuesOffset + row * WIDTH + column];
}
// A cardinal unit direction is already an exact pixel step. Normalizing it on an anisotropic
// grid can introduce a nonzero interpolation fraction at an integer step.
fn getHorizonPixelDirection(groundDirection: vec2<f32>, groundCell: vec2<f32>) -> vec2<f32> {
  if (groundDirection.x == 0.0 || groundDirection.y == 0.0) { return groundDirection; }
  return getPixelDirection(groundDirection, groundCell);
}

// Sample only positive-weight columns and return the relative elevation and its validity.
fn sampleHorizonRow(firstColumn: u32, nextColumn: u32, row: u32, fraction: f32, origin: f32) -> vec2<f32> {
  if (fraction == 0.0 || fraction == 1.0) {
    let value = getElevation(select(firstColumn, nextColumn, fraction == 1.0), row);
    if (!isFiniteValue(value)) { return vec2<f32>(0.0, 0.0); }
    return vec2<f32>(value - origin, 1.0);
  }
  let first = getElevation(firstColumn, row);
  let next = getElevation(nextColumn, row);
  if (!isFiniteValue(first) || !isFiniteValue(next)) { return vec2<f32>(0.0, 0.0); }
  return vec2<f32>(mix(first - origin, next - origin, fraction), 1.0);
}

// Interpolate origin-relative elevations to keep rounding at the scale of the local relief.
// A NaN at a zero-weight corner cannot invalidate the sample or enter its arithmetic.
fn sampleElevation(base: vec2<u32>, fraction: vec2<f32>, origin: f32) -> vec2<f32> {
  let next = min(base + vec2<u32>(1u), vec2<u32>(WIDTH - 1u, HEIGHT - 1u));
  if (fraction.y == 0.0 || fraction.y == 1.0) {
    let row = select(base.y, next.y, fraction.y == 1.0);
    return sampleHorizonRow(base.x, next.x, row, fraction.x, origin);
  }
  let top = sampleHorizonRow(base.x, next.x, base.y, fraction.x, origin);
  let bottom = sampleHorizonRow(base.x, next.x, next.y, fraction.x, origin);
  if (top.y == 0.0 || bottom.y == 0.0) { return vec2<f32>(0.0, 0.0); }
  return vec2<f32>(mix(top.x, bottom.x, fraction.y), 1.0);
}`,$=2**30;function pe(n,r){let{directionCount:i}=r,o=r.horizon||r.sineSum||r.angleSum||r.anisotropicSum?F({sector:0,sectorWGSL:`sector`,directionCount:i,horizonFormat:r.horizonFormat,horizon:r.horizon,sineSum:r.sineSum,angleSum:r.angleSum,anisotropicSum:r.anisotropicSum,mode:`zenith`,reservedBindingCount:3+ +!!r.nadirSum}):void 0,s=r.nadirSum?F({sector:0,sectorWGSL:`sector`,directionCount:i,nadirSum:r.nadirSum,mode:`nadir`,reservedBindingCount:3+(o?.bindings.length??0)}):void 0,c=[{name:`elevationValues`,view:r.elevationValues,type:`f32`,access:`read`},{name:`settings`,view:r.settings,type:`f32`,access:`read`},...o?.bindings??[],...s?.bindings??[]],l=!!s,u=r.width*r.height,d=N(Math.floor(r.maximumStepsPerDispatch/(u*r.stepCount)),1,i),f=Array.from({length:i},(e,n)=>{let[a,o]=Y(n,i,r.rowDirection);return`vec2<f32>(${t(a)}, ${t(o)})`}).join(`, `),p=r.horizonFormat,m=[];r.horizon&&m.push(p===`unorm16`?`// Both sectors of a word belong to this pixel (even sector count), so no other thread shares it.
      let element = pixel * DIRECTION_COUNT + sector;
      let wordIndex = horizonOffset + (element >> 1u);
      let shift = (element & 1u) * 16u;
      horizon[wordIndex] = (horizon[wordIndex] & ~(0xffffu << shift)) |
        (encodeHorizonUnorm16(horizonAngle) << shift);`:`horizon[horizonOffset + pixel * DIRECTION_COUNT + sector] = horizonAngle;`),(r.sineSum||r.anisotropicSum)&&m.push(`let sineTerm = sin(max(horizonAngle, 0.0) * DEGREES_TO_RADIANS);`,...r.sineSum?[`sineAccumulator = select(sineAccumulator + sineTerm, sineTerm, sector == 0u);`]:[],...r.anisotropicSum?[`let anisotropicTerm = getAnisotropicWeight(sector) * sineTerm;`,`anisotropicAccumulator = select(anisotropicAccumulator + anisotropicTerm, anisotropicTerm, sector == 0u);`]:[]),r.angleSum&&m.push(`angleAccumulator = select(angleAccumulator + horizonAngle, horizonAngle, sector == 0u);`);let h=[r.sineSum?`var sineAccumulator = select(0.0, sineSum[sineSumOffset + pixel], firstSector > 0u);`:``,r.angleSum?`var angleAccumulator = select(0.0, angleSum[angleSumOffset + pixel], firstSector > 0u);`:``,r.anisotropicSum?`var anisotropicAccumulator = select(0.0, anisotropicSum[anisotropicSumOffset + pixel], firstSector > 0u);`:``,r.nadirSum?`var nadirAccumulator = select(0.0, nadirSum[nadirSumOffset + pixel], firstSector > 0u);`:``].join(`
  `),g=[r.sineSum?`sineSum[sineSumOffset + pixel] = sineAccumulator;`:``,r.angleSum?`angleSum[angleSumOffset + pixel] = angleAccumulator;`:``,r.anisotropicSum?`anisotropicSum[anisotropicSumOffset + pixel] = anisotropicAccumulator;`:``,r.nadirSum?`nadirSum[nadirSumOffset + pixel] = nadirAccumulator;`:``].join(`
  `),_=Z(n,{id:r.id,directionCount:i,sectorsPerRange:d}),v=[_.writeNode];for(let t=0;t<_.rangeCount;t++)v.push(e(n,{id:`${r.id}-horizon-march-${t}`,operation:`GPUTerrainHorizon`,variant:`march-fused-${r.cellSizeMode}${l?`-nadir`:``}`,bindings:[...c,{name:`sectorRange`,view:_.getRange(t),type:`u32`,access:`read`}],invocationCount:u,declarations:`const WIDTH: u32 = ${r.width}u;
const HEIGHT: u32 = ${r.height}u;
const DIRECTION_COUNT: u32 = ${i}u;
const DIRECTIONS: array<vec2<f32>, ${i}> = array<vec2<f32>, ${i}>(${f});
const STEP_COUNT: u32 = ${r.stepCount}u;
const STEP_DISTANCES: array<f32, ${r.stepCount}> = array<f32, ${r.stepCount}>(${r.distances});
${a}
${o?.declarations??``}
${H(r.cellSizeMode,r.sourceGridIndex)}
${Q}
${C}`,body:`let pixel = index;
  let firstSector = sectorRange[sectorRangeOffset];
  let endSector = sectorRange[sectorRangeOffset + 1u];
  let column = index % WIDTH;
  let row = index / WIDTH;
  let zFactor = settings[settingsOffset + 2u];
  let curvature = settings[settingsOffset + 3u];
  let maximumDistance = settings[settingsOffset + 6u];
  let groundCell = getGroundCellSize(row);
  let centerValid = isValidPixel(column, row);
  let centerElevation = select(0.0, getElevation(column, row), centerValid);
  let limit = vec2<i32>(i32(WIDTH - 1u), i32(HEIGHT - 1u));
  let center = vec2<i32>(i32(column), i32(row));
  ${h}
  for (var sector = firstSector; sector < endSector; sector++) {
    // DIRECTIONS are ground azimuths; the pixel step follows them on anisotropic cells. The ray
    // keeps this row's cell size (see GPUTerrainHorizonAlgorithm for the along-ray error).
    let direction = getHorizonPixelDirection(DIRECTIONS[sector], groundCell);
    let groundStep = length(direction * groundCell);
    var horizonAngle = getQuietNaN(index);
    var nadirAngle = getQuietNaN(index);
    if (centerValid && groundStep > 0.0 && isFiniteValue(groundStep)) {
      var hasSample = false;
      var maximumTangent = 0.0;
      var maximumNadirTangent = 0.0;
      for (var stepIndex = 0u; stepIndex < STEP_COUNT; stepIndex++) {
        let stepDistance = STEP_DISTANCES[stepIndex];
        let displacement = direction * stepDistance;
        let integerDisplacement = floor(displacement);
        let fraction = displacement - integerDisplacement;
        let base = center + vec2<i32>(integerDisplacement);
        if (any(base < vec2<i32>(0)) || any(base > limit) ||
            (base.x == limit.x && fraction.x > 0.0) ||
            (base.y == limit.y && fraction.y > 0.0)) { break; }
        let groundDistance = stepDistance * groundStep;
        if (maximumDistance > 0.0 && groundDistance > maximumDistance) { break; }
        let elevationSample = sampleElevation(vec2<u32>(base), fraction, centerElevation);
        if (elevationSample.y == 0.0) { continue; }
        let rise = zFactor * elevationSample.x -
          curvature * groundDistance * groundDistance;
        let tangent = rise / groundDistance;
        if (!hasSample || tangent > maximumTangent) { maximumTangent = tangent; }
        ${l?`// Inverted terrain: the elevation difference flips sign, the curvature drop does not.
        let nadirRise = -zFactor * elevationSample.x -
          curvature * groundDistance * groundDistance;
        let nadirTangent = nadirRise / groundDistance;
        if (!hasSample || nadirTangent > maximumNadirTangent) { maximumNadirTangent = nadirTangent; }`:``}
        hasSample = true;
      }
      horizonAngle = select(0.0, atan(maximumTangent) * RADIANS_TO_DEGREES, hasSample);
      ${l?`nadirAngle = select(0.0, atan(maximumNadirTangent) * RADIANS_TO_DEGREES, hasSample);`:``}
    }
    ${m.join(`
    `)}
    ${l?`nadirAccumulator = select(nadirAccumulator + nadirAngle, nadirAngle, sector == 0u);`:``}
  }
  ${g}`}));return v}function me(n,r){let i=[{name:`elevationValues`,view:r.elevationValues,type:`f32`,access:`read`},{name:`settings`,view:r.settings,type:`f32`,access:`read`},{name:`sectorRange`,view:r.sectorRange,type:`u32`,access:`read`}],o=r.horizon||r.sineSum||r.angleSum||r.anisotropicSum?F({sector:0,sectorWGSL:`sector`,directionCount:r.directionCount,horizonFormat:r.horizonFormat,horizon:r.horizon,sineSum:r.sineSum,angleSum:r.angleSum,anisotropicSum:r.anisotropicSum,mode:`zenith`,reservedBindingCount:3+ +!!r.nadirSum}):void 0,s=r.nadirSum?F({sector:0,sectorWGSL:`sector`,directionCount:r.directionCount,nadirSum:r.nadirSum,mode:`nadir`,reservedBindingCount:3+(o?.bindings.length??0)}):void 0;i.push(...o?.bindings??[],...s?.bindings??[]);let c=!!s,l=Array.from({length:r.directionCount},(e,n)=>{let[i,a]=Y(n,r.directionCount,r.rowDirection);return`vec2<f32>(${t(i)}, ${t(a)})`}).join(`, `);return e(n,{id:r.id,operation:`GPUTerrainHorizon`,variant:`march-${r.cellSizeMode}${c?`-nadir`:``}`,bindings:i,invocationCount:r.width*r.height,declarations:`const WIDTH: u32 = ${r.width}u;
const HEIGHT: u32 = ${r.height}u;
const DIRECTION_COUNT: u32 = ${r.directionCount}u;
const DIRECTIONS: array<vec2<f32>, ${r.directionCount}> = array<vec2<f32>, ${r.directionCount}>(${l});
const STEP_COUNT: u32 = ${r.stepCount}u;
const STEP_DISTANCES: array<f32, ${r.stepCount}> = array<f32, ${r.stepCount}>(${r.distances});
${a}
${o?.declarations??``}
${H(r.cellSizeMode,r.sourceGridIndex)}
${Q}
${C}`,body:`let pixel = index;
  let sector = sectorRange[sectorRangeOffset];
  let column = index % WIDTH;
  let row = index / WIDTH;
  let zFactor = settings[settingsOffset + 2u];
  let curvature = settings[settingsOffset + 3u];
  let maximumDistance = settings[settingsOffset + 6u];
  let groundCell = getGroundCellSize(row);
  let direction = getHorizonPixelDirection(DIRECTIONS[sector], groundCell);
  let groundStep = length(direction * groundCell);
  var horizonAngle = getQuietNaN(index);
  var nadirAngle = getQuietNaN(index);
  if (isValidPixel(column, row) && groundStep > 0.0 && isFiniteValue(groundStep)) {
    let center = vec2<i32>(i32(column), i32(row));
    let centerElevation = getElevation(column, row);
    let limit = vec2<i32>(i32(WIDTH - 1u), i32(HEIGHT - 1u));
    var hasSample = false;
    var maximumTangent = 0.0;
    var maximumNadirTangent = 0.0;
    for (var stepIndex = 0u; stepIndex < STEP_COUNT; stepIndex++) {
      let stepDistance = STEP_DISTANCES[stepIndex];
      let displacement = direction * stepDistance;
      let integerDisplacement = floor(displacement);
      let fraction = displacement - integerDisplacement;
      let base = center + vec2<i32>(integerDisplacement);
      if (any(base < vec2<i32>(0)) || any(base > limit) ||
          (base.x == limit.x && fraction.x > 0.0) ||
          (base.y == limit.y && fraction.y > 0.0)) { break; }
      let groundDistance = stepDistance * groundStep;
      if (maximumDistance > 0.0 && groundDistance > maximumDistance) { break; }
      let elevationSample = sampleElevation(vec2<u32>(base), fraction, centerElevation);
      if (elevationSample.y == 0.0) { continue; }
      let rise = zFactor * elevationSample.x -
        curvature * groundDistance * groundDistance;
      let tangent = rise / groundDistance;
      if (!hasSample || tangent > maximumTangent) { maximumTangent = tangent; }
      ${c?`// Inverted terrain: the elevation difference flips sign, the curvature drop does not.
      let nadirRise = -zFactor * elevationSample.x -
        curvature * groundDistance * groundDistance;
      let nadirTangent = nadirRise / groundDistance;
      if (!hasSample || nadirTangent > maximumNadirTangent) { maximumNadirTangent = nadirTangent; }`:``}
      hasSample = true;
    }
    horizonAngle = select(0.0, atan(maximumTangent) * RADIANS_TO_DEGREES, hasSample);
    ${c?`nadirAngle = select(0.0, atan(maximumNadirTangent) * RADIANS_TO_DEGREES, hasSample);`:``}
  }
  ${o?.wgsl??``}
  ${s?`{\n  let horizonAngle = nadirAngle;\n  ${s.wgsl}\n  }`:``}`})}export{R as a,U as c,z as i,V as l,se as n,L as o,B as r,q as s,de as t};