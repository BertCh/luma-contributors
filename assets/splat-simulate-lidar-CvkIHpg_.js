import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{N as t,_ as n,j as r,v as i,w as a,x as o}from"./gpu-contributor-utils-OuVhDNj4.js";import"./splat-limits-CvlJG0xx.js";import{a as s,i as c,o as l,t as u}from"./splat-ray-walk-nodes-ImH_tsHt.js";import{t as d}from"./gpu-reduction-3lRYdrui.js";import{b as f}from"./spatial-context-DmS4L1rK.js";import{c as p,n as m}from"./construction-snapshot-DoJVhTks.js";import{a as h}from"./graph-chunk-dispatch-DLy3DHz3.js";import{n as g,t as _}from"./philox-random-CF1QEW4n.js";import{r as v}from"./splat-scene-BBLMb_cA.js";import{n as y}from"./define-run-CmSjKmXo.js";import{r as b}from"./text-fVlFSh6m.js";import{n as x,r as S}from"./display-DupAEhRQ.js";import{l as C,o as w,r as T}from"./graph-k_NDdRny.js";import{c as E,i as D,o as O}from"./scene-B2czsKer.js";import{n as k,t as A}from"./gpu-splat-ray-grid-BQuqnt1M.js";import{On as ee}from"./entry-preview-BpX85BBF.js";var j=`gpu-splat-simulate-lidar`,M=1e-4,N=Math.PI/180,P=4294967295,F=2**-126,I={patternFirst:16,patternSecond:17,azimuthStart:18,azimuthSpan:19,minimumRange:20,maximumRange:21,minimumAlpha:22,firstSurfaceOpacity:23,lastMinimumWeight:24,layerGap:25,layerMinimumWeight:26,rangeFalloff:27,referenceRange:28,rangeNoise:29,dropout:30,seedLow:31,seedHigh:32};function L(e){return R(j,e)}function R(t,r){e(t,r?.pattern===`spinning`||r?.pattern===`raster`||r?.pattern===`directions`,`pattern must be 'spinning', 'raster' or 'directions'`);let i;if(r.pattern===`directions`)e(t,r.directions!=null,`directions must be given`),i=r.directions.length;else{let e=r.pattern===`spinning`?{channelCount:r.channelCount,azimuthStepCount:r.azimuthStepCount}:{width:r.width,height:r.height};for(let[r,i]of Object.entries(e))n(t,r,i,1,u,`GPU_SPLAT_MAXIMUM_RAY_COUNT`);i=r.pattern===`spinning`?r.channelCount*r.azimuthStepCount:r.width*r.height}return n(t,`ray count`,i,0,u,`GPU_SPLAT_MAXIMUM_RAY_COUNT`),i}function z(e){return new Float32Array(B(e))}function B(t){let r=j;e(r,t!=null,`settings must be given`);let i=t.sensorToSceneMatrix;e(r,i?.length===16,`sensorToSceneMatrix must contain 16 numbers`);let a=Array.from(i);for(let[e,t]of a.entries())o(r,`sensorToSceneMatrix[${e}]`,t);let s=a.map(Math.fround),c=[0,4,8].every((e,t,n)=>n.slice(t).every(t=>{let n=s[e]*s[t]+s[e+1]*s[t+1]+s[e+2]*s[t+2];return Math.abs(n-Number(e===t))<=M})),l=s[0]*(s[5]*s[10]-s[6]*s[9])+s[1]*(s[6]*s[8]-s[4]*s[10])+s[2]*(s[4]*s[9]-s[5]*s[8]);if(e(r,c&&l>0&&s[3]===0&&s[7]===0&&s[11]===0&&s[15]===1,`sensorToSceneMatrix must be a rigid transform with a proper rotation and last row [0, 0, 0, 1]`),t.pattern===`spinning`){let{minimumElevationDegrees:n,maximumElevationDegrees:i,azimuthStartDegrees:s,azimuthEndDegrees:c}=t;o(r,`minimumElevationDegrees`,n,-90,90),o(r,`maximumElevationDegrees`,i,-90,90),e(r,n<=i,`minimumElevationDegrees must be at most maximumElevationDegrees`),o(r,`azimuthStartDegrees`,s),o(r,`azimuthEndDegrees`,c);let l=c-s;e(r,l<=360&&Math.fround(l*N)>=F,`azimuthEndDegrees minus azimuthStartDegrees must span (0, 360] degrees with a normal float32 radian encoding`),a.push(n*N,i*N,s%360*N,l*N)}else if(t.pattern===`raster`){for(let n of[`horizontalFieldOfViewDegrees`,`verticalFieldOfViewDegrees`]){let i=t[n];o(r,n,i,0,180);let s=Math.tan(i/2*N);e(r,i>0&&i<180&&Math.fround(s)>=F,`${n} must be in (0, 180) with a normal float32 half-angle tangent`),a.push(s)}a.push(0,0)}else e(r,t.pattern===`directions`,`pattern must be 'spinning', 'raster' or 'directions'`),a.push(0,0,0,0);let u=t.minimumRange??0,d=t.maximumRange??34028234663852886e22;o(r,`minimumRange`,u,0),o(r,`maximumRange`,d,0),e(r,u<=d,`minimumRange must be at most maximumRange`);let f=t.minimumAlpha??.00392156862745098,p=t.firstSurfaceOpacity??.5,m=t.lastReturnMinimumWeight??.00392156862745098,h=t.layerGap??.25,g=t.layerMinimumWeight??.00392156862745098,_=t.referenceRange??1,v=t.rangeNoiseStandardDeviation??0,y=t.dropoutProbability??0;for(let[e,t]of Object.entries({minimumAlpha:f,firstSurfaceOpacity:p,lastReturnMinimumWeight:m,layerMinimumWeight:g,dropoutProbability:y}))o(r,e,t,0,1);o(r,`layerGap`,h,0),o(r,`referenceRange`,_,F),o(r,`rangeNoiseStandardDeviation`,v,0),e(r,t.rangeFalloff===void 0||typeof t.rangeFalloff==`boolean`,`rangeFalloff must be a boolean`);let b=t.seed??0;return n(r,`seed`,b,0,P),a.push(u,d,f,p,m,h,g,Number(t.rangeFalloff??!1),_,v,y,b&65535,b>>>16),a}var V=e=>`readParameters(${e}u)`,H=`
const LIDAR_HALF_PI = 1.5707963267948966f;
const LIDAR_CARDINAL_COSINE_SINE = array<vec2f, 4>(
  vec2f(1.0, 0.0), vec2f(0.0, 1.0), vec2f(-1.0, 0.0), vec2f(0.0, -1.0)
);

// Preserve the packed radian layout while recovering exact quarter turns from
// their rounded representations before beam interpolation.
fn getLidarQuarterTurns(radians: f32) -> f32 {
  let magnitude = abs(radians);
  if (magnitude == LIDAR_HALF_PI) { return sign(radians); }
  if (magnitude == 3.141592653589793) { return 2.0 * sign(radians); }
  if (magnitude == 4.71238898038469) { return 3.0 * sign(radians); }
  if (magnitude == 6.283185307179586) { return 4.0 * sign(radians); }
  return radians * 0.6366197723675814;
}

fn getLidarCosineSine(quarterTurns: f32) -> vec2f {
  let quadrant = round(quarterTurns);
  let axis = LIDAR_CARDINAL_COSINE_SINE[u32(i32(quadrant) + 8) & 3u];
  let remainder = quarterTurns - quadrant;
  if (remainder == 0.0) { return axis; }
  let radians = remainder * LIDAR_HALF_PI;
  let cosine = cos(radians);
  let sine = sin(radians);
  return vec2f(axis.x * cosine - axis.y * sine, axis.y * cosine + axis.x * sine);
}

fn isLidarRotation(forward: vec3f, left: vec3f, up: vec3f) -> bool {
  if (!isRayVectorFinite(forward) || !isRayVectorFinite(left) || !isRayVectorFinite(up) ||
      max(max(getRayLargestComponent(forward), getRayLargestComponent(left)),
        getRayLargestComponent(up)) > 2.0) { return false; }
  let tolerance = ${M};
  let lengths = vec3f(dot(forward, forward), dot(left, left), dot(up, up));
  let crossTerms = vec3f(dot(forward, left), dot(forward, up), dot(left, up));
  return all(abs(lengths - vec3f(1.0)) <= vec3f(tolerance)) &&
    all(abs(crossTerms) <= vec3f(tolerance)) && dot(cross(forward, left), up) > 0.0;
}

fn isLidarProbability(value: f32) -> bool {
  return isSplatFinite(value) && value >= 0.0 && value <= 1.0;
}

// Squared distance falloff with mantissas kept in a normal range. At zero range the
// proxy has no physical meaning and is zero. Values beyond float32 saturate.
fn getLidarIntensity(base: f32, range: f32, reference: f32) -> f32 {
  if (base < 0x1p-126f || range < 0x1p-126f) { return 0.0; }
  let amplitude = frexp(base);
  let distance = frexp(range);
  let normalization = frexp(reference);
  let ratio = normalization.fract / distance.fract;
  let scaled = frexp(amplitude.fract * ratio * ratio);
  let exponent = amplitude.exp + 2 * (normalization.exp - distance.exp) + scaled.exp;
  if (exponent > 128) { return RAY_FAR; }
  if (exponent < -125) { return 0.0; }
  return ldexp(scaled.fract, exponent);
}

fn isLidarRange(range: f32, minimum: f32, maximum: f32) -> bool {
  return isSplatFinite(range) && range >= minimum && range <= maximum;
}

// Match Raycast's axial-sphere guard. Keep the ordinary FMA position unless the
// rounded distance displaced the point outside its selected sphere's axial support.
fn getLidarAxialPositionCorrection(peak: vec2f, axis: u32, origin: vec3f,
                                  axialDirection: f32, row: u32, supportSigma: f32) -> f32 {
  if (axis >= 3u || peak.y == 0.0) { return 0.0; }
  let scale = readRaySceneScales(row);
  let centre = readRayScenePositions(row);
  let roundedCoordinate = fma(peak.x, axialDirection, origin[axis]);
  return select(0.0, peak.y, all(scale == vec3f(scale.x)) &&
    abs(roundedCoordinate - centre[axis]) > supportSigma * scale.x);
}
`;function U(e,t){let n=V(I.patternFirst),r=V(I.patternSecond),i=V(I.azimuthStart),a=V(I.azimuthSpan),o;o=e.pattern===`spinning`?`
let elevationMinimum = ${n};
let elevationMaximum = ${r};
let azimuthStart = ${i};
let azimuthSpan = ${a};
invalidRay = invalidRay || !isSplatFinite(elevationMinimum) || !isSplatFinite(elevationMaximum) ||
  !isSplatFinite(azimuthStart) || !isSplatFinite(azimuthSpan) ||
  elevationMinimum < -1.5707963267948966 || elevationMaximum > 1.5707963267948966 ||
  elevationMinimum > elevationMaximum || abs(azimuthStart) > 6.283185307179586 ||
  azimuthSpan < 0x1p-126f || azimuthSpan > 6.283185307179586;
if (!invalidRay) {
  let channel = index % ${e.channelCount}u;
  let step = index / ${e.channelCount}u;
  let minimumTurn = getLidarQuarterTurns(elevationMinimum);
  let maximumTurn = getLidarQuarterTurns(elevationMaximum);
  let elevation = select(
    fma(f32(channel) / f32(${Math.max(1,e.channelCount-1)}u), maximumTurn - minimumTurn, minimumTurn),
    maximumTurn, channel == ${e.channelCount-1}u && channel != 0u
  );
  let azimuth = fma(f32(step) / f32(${e.azimuthStepCount}u),
    getLidarQuarterTurns(azimuthSpan), getLidarQuarterTurns(azimuthStart));
  let elevationAxes = getLidarCosineSine(elevation);
  let azimuthAxes = getLidarCosineSine(azimuth);
  sensorDirection = vec3f(elevationAxes.x * azimuthAxes, elevationAxes.y);
}
`:e.pattern===`raster`?`
let halfHorizontal = ${n};
let halfVertical = ${r};
invalidRay = invalidRay || !isSplatFinite(halfHorizontal) || !isSplatFinite(halfVertical) ||
  halfHorizontal < 0x1p-126f || halfVertical < 0x1p-126f;
if (!invalidRay) {
  let column = index % ${e.width}u;
  let row = index / ${e.width}u;
  let left = 1.0 - (2.0 * (f32(column) + 0.5)) / f32(${e.width}u);
  let up = 1.0 - (2.0 * (f32(row) + 0.5)) / f32(${e.height}u);
  sensorDirection = vec3f(1.0, left * halfHorizontal, up * halfVertical);
}
`:`sensorDirection = readDirections(index);`;let s=e.pattern===`directions`?`getRayDirectionRatios(sensorDirection, vec3f(0.0)).vector`:`getSplatUnitVector(sensorDirection)`;return`
let sensorForward = vec3f(${V(0)}, ${V(1)}, ${V(2)});
let sensorLeft = vec3f(${V(4)}, ${V(5)}, ${V(6)});
let sensorUp = vec3f(${V(8)}, ${V(9)}, ${V(10)});
origin = vec3f(${V(12)}, ${V(13)}, ${V(14)});
tMin = ${V(I.minimumRange)};
tMax = ${V(I.maximumRange)};
let lidarFirstSurfaceOpacity = ${V(I.firstSurfaceOpacity)};
let lidarLastMinimumWeight = ${V(I.lastMinimumWeight)};
let lidarLayerGap = ${V(I.layerGap)};
let lidarLayerMinimumWeight = ${V(I.layerMinimumWeight)};
let lidarFalloff = ${V(I.rangeFalloff)};
let lidarReferenceRange = ${V(I.referenceRange)};
let homogeneous = bitcast<vec4u>(vec4f(${V(3)}, ${V(7)}, ${V(11)}, ${V(15)})) &
  vec4u(0x7fffffffu, 0x7fffffffu, 0x7fffffffu, 0xffffffffu);
invalidRay = !isLidarRotation(sensorForward, sensorLeft, sensorUp) ||
  any(homogeneous != vec4u(0u, 0u, 0u, 0x3f800000u)) ||
  tMin < 0.0 || !isLidarProbability(${V(I.minimumAlpha)}) ||
  !isLidarProbability(lidarFirstSurfaceOpacity) || !isLidarProbability(lidarLastMinimumWeight) ||
  !isLidarProbability(lidarLayerMinimumWeight) || !isSplatFinite(lidarLayerGap) || lidarLayerGap < 0.0 ||
  !isSplatFinite(lidarFalloff) || (lidarFalloff != 0.0 && lidarFalloff != 1.0) ||
  !isSplatFinite(lidarReferenceRange) || lidarReferenceRange < 0x1p-126f;
${t?`
let lidarNoiseSpread = ${V(I.rangeNoise)};
let lidarDropout = ${V(I.dropout)};
let lidarSeedLow = ${V(I.seedLow)};
let lidarSeedHigh = ${V(I.seedHigh)};
invalidRay = invalidRay || !isSplatFinite(lidarNoiseSpread) || lidarNoiseSpread < 0.0 ||
  !isLidarProbability(lidarDropout) || !isSplatFinite(lidarSeedLow) || !isSplatFinite(lidarSeedHigh) ||
  lidarSeedLow < 0.0 || lidarSeedLow > 65535.0 || lidarSeedLow != floor(lidarSeedLow) ||
  lidarSeedHigh < 0.0 || lidarSeedHigh > 65535.0 || lidarSeedHigh != floor(lidarSeedHigh);
`:``}
var sensorDirection = vec3f(0.0);
var lidarPointGateDirectionLoss = false;
${o}
if (!invalidRay && isRayVectorFinite(sensorDirection) && !isRayDirectionZero(sensorDirection)) {
  direction = mat3x3f(sensorForward, sensorLeft, sensorUp) * ${s};
  ${e.pattern===`directions`?``:`
  // Pre-pose normalization can change an oblique beam's component ratios.
  let nonzeroAxes = u32(sensorDirection.x != 0.0) + u32(sensorDirection.y != 0.0) +
    u32(sensorDirection.z != 0.0);
  lidarPointGateDirectionLoss = tMin == tMax && isSplatFinite(tMin) && nonzeroAxes > 1u;`}
} else {
  invalidRay = true;
}
`}function W(e,t){let n=!!(e.lastRanges||e.lastPositions||e.lastSourceRows),r=t!==void 0,i=r?`lidarNoiseSpread == 0.0`:`true`,a=`getLidarAxialPositionCorrection(responsePeak, exactAxis, origin, axialDirection, row, supportSigma)`;return{declarations:H+(r?g:``),initialize:`
var firstFound = false;
var firstRange = 0.0;
var firstPositionCorrection = 0.0;
var firstIntensity = 0.0;
${e.sourceRows?`var firstSourceRow = 0xffffffffu;`:``}
var layerCount = 0u;
var previousLayerPeak = vec2f(0.0);
${n?`var lastFound = false; var lastRange = 0.0;`:``}
${e.lastPositions?`var lastPositionCorrection = 0.0;`:``}
${e.lastSourceRows?`var lastSourceRow = 0xffffffffu;`:``}
truncated = truncated || (!invalidRay && lidarPointGateDirectionLoss);
`,visit:`
if (!firstFound && weight > 0.0 &&
    rayReachesOpacity(transparencyAfterResponse, lidarFirstSurfaceOpacity)) {
  firstFound = true;
  firstRange = t;
  if (${i}) { firstPositionCorrection = ${a}; }
  ${e.sourceRows?`firstSourceRow = row;`:``}
  let normal = getSplatShortestAxis(readRaySceneScales(row), readRaySceneRotations(row));
  let base = readRaySceneOpacity(row) * min(1.0, abs(dot(direction, normal)));
  firstIntensity = base;
  if (lidarFalloff == 1.0) { firstIntensity = getLidarIntensity(base, t, lidarReferenceRange); }
}
if (!rayLess(preciseWeight, vec2f(lidarLayerMinimumWeight, 0.0))) {
  let startsLayer = layerCount == 0u || t - previousLayerPeak.x > lidarLayerGap;
  if (layerCount > 0u && layerCount < 255u) {
    let preciseGap = rayAdd(responsePeak, -previousLayerPeak);
    let preciseStartsLayer = rayLess(vec2f(lidarLayerGap, 0.0), preciseGap);
    truncated = truncated || (startsLayer != preciseStartsLayer);
  }
  if (startsLayer) {
    layerCount = min(layerCount + 1u, 255u);
  }
  previousLayerPeak = responsePeak;
}
${n?`
if (!rayLess(preciseWeight, vec2f(lidarLastMinimumWeight, 0.0))) {
  lastFound = true;
  lastRange = t;
  ${e.lastPositions?`if (${i}) { lastPositionCorrection = ${a}; }`:``}
  ${e.lastSourceRows?`lastSourceRow = row;`:``}
}`:``}
`,finish:`
var lidarMissingBits = 0x7fc00000u;
let lidarMissing = bitcast<f32>(lidarMissingBits);
var lidarDropped = false;
${r?`
if (!invalidRay && (lidarDropout > 0.0 || lidarNoiseSpread > 0.0)) {
  let seed = u32(lidarSeedLow) | (u32(lidarSeedHigh) << 16u);
  let words = philox4x32(vec4u(index, 0u, 0u, 0u), vec2u(seed, ${t}u));
  lidarDropped = philoxUnitFloat(words.z) < lidarDropout;
  if (!lidarDropped && lidarNoiseSpread > 0.0) {
    let radius = sqrt(-2.0 * log(philoxOpenUnitFloat(words.x)));
    let angle = 6.283185307179586 * philoxOpenUnitFloat(words.y);
    firstRange = fma(radius * cos(angle), lidarNoiseSpread, firstRange);
    ${n?`lastRange = fma(radius * sin(angle), lidarNoiseSpread, lastRange);`:``}
  }
}
`:``}
var firstPosition = fma(vec3f(firstRange), direction, origin);
if (firstPositionCorrection != 0.0) {
  firstPosition[exactAxis] = fma(firstPositionCorrection, axialDirection, firstPosition[exactAxis]);
}
let lidarValid = !invalidRay && !lidarDropped && firstFound &&
  isLidarRange(firstRange, tMin, tMax) && isRayVectorFinite(firstPosition);
writeValidity(index, u32(lidarValid));
writeRanges(index, select(lidarMissing, firstRange, lidarValid));
writePositions(index, select(vec3f(lidarMissing), firstPosition, lidarValid));
writeIntensities(index, select(lidarMissing, firstIntensity, lidarValid));
writeReturnCounts(index, select(layerCount, 0u, invalidRay || lidarDropped));
${e.sourceRows?`writeSourceRows(index, select(0xffffffffu, firstSourceRow, lidarValid));`:``}
${n?`
var lastPosition = fma(vec3f(lastRange), direction, origin);
${e.lastPositions?`
if (lastPositionCorrection != 0.0) {
  lastPosition[exactAxis] = fma(lastPositionCorrection, axialDirection, lastPosition[exactAxis]);
}`:``}
let hasLast = !invalidRay && !lidarDropped && lastFound &&
  isLidarRange(lastRange, tMin, tMax) && isRayVectorFinite(lastPosition);
${e.lastRanges?`writeLastRanges(index, select(lidarMissing, lastRange, hasLast));`:``}
${e.lastPositions?`writeLastPositions(index, select(vec3f(lidarMissing), lastPosition, hasLast));`:``}
${e.lastSourceRows?`writeLastSourceRows(index, select(0xffffffffu, lastSourceRow, hasLast));`:``}
`:``}
`}}var G=8,K=[`firstReturnCount`,`candidateOverflow`],q={ranges:`float32`,positions:`float32x3`,intensities:`float32`,returnCounts:`uint32`,validity:`uint32`,sourceRows:`uint32`,lastRanges:`float32`,lastPositions:`float32x3`,lastSourceRows:`uint32`},J=class{id;spatialContext;estimatedCommandNodeCount;plan;firstReturnCount;firstReturnCountReduction;constructor(n){let o=m(n,[`id`,`spatialContext`,`scene`,`rayGrid`,`pattern`,`channelCount`,`azimuthStepCount`,`width`,`height`,`directions`,`parameters`,`noise`,`maximumRayCells`,`maximumCellSplats`,`maximumCellResponses`,`output`]),{parameters:c}=o,l=o.id??`gpu-splat-simulate-lidar`;this.id=l,this.spatialContext=p(f(l,o.spatialContext,{coordinateSpaces:[`planar`],metrics:[`native`]}));let u=o,h=R(l,u);u.pattern===`directions`&&r(u.directions,[`float32x3`],`${l} directions`),e(l,c!=null,`parameters must be given`),r(c,[`float32`],`${l} parameters`),t(l,`parameters`,c,33),e(l,o.noise===void 0||typeof o.noise==`boolean`,`noise must be a boolean`);let g=o.noise??!1;e(l,o.output!=null,`output must be given`);let y=m(o.output,[`ranges`,`positions`,`intensities`,`returnCounts`,`validity`,`sourceRows`,`lastRanges`,`lastPositions`,`lastSourceRows`,`status`]);v(l,y.status,K);let b=m(y.status,K);for(let n of K){let i=b[n];e(l,i!=null,`output.status.${n} must be given`),r(i,[`uint32`],`${l} output.status.${n}`),t(l,`output.status.${n}`,i,1)}let x={ranges:y.ranges,positions:y.positions,intensities:y.intensities,returnCounts:y.returnCounts,validity:y.validity,...y.sourceRows===void 0?{}:{sourceRows:y.sourceRows},...y.lastRanges===void 0?{}:{lastRanges:y.lastRanges},...y.lastPositions===void 0?{}:{lastPositions:y.lastPositions},...y.lastSourceRows===void 0?{}:{lastSourceRows:y.lastSourceRows}};for(let[n,i]of Object.entries(x))e(l,i!=null,`output.${n} must be given`),r(i,[q[n]],`${l} output.${n}`),t(l,`output.${n}`,i,h);let S=g?_.splatSimulateLiDAR.id:void 0;this.plan=s({id:l,operation:`GPUSplatSimulateLiDAR`,scene:o.scene,rayGrid:o.rayGrid,dispatch:{kind:`generated`,rayCount:h,generate:U(u,g)},walk:`ordered`,parameters:c,minimumAlpha:{parameterIndex:I.minimumAlpha},includeZeroAlphaResponses:!0,inputs:u.pattern===`directions`?{directions:u.directions}:void 0,outputs:x,candidateOverflow:b.candidateOverflow,maximumRayCells:o.maximumRayCells,maximumCellSplats:o.maximumCellSplats,maximumCellResponses:o.maximumCellResponses,...W(y,S)});let{scene:C,rayGrid:w,inputs:T}=this.plan;a(l,{"output.status.firstReturnCount":b.firstReturnCount},{...Object.fromEntries(Object.entries(C).map(([e,t])=>[`scene.${e}`,t])),...T,parameters:c,cellOffsets:w.cellOffsets,sceneRows:w.sceneRows,gridParameters:w.parameters,...Object.fromEntries(Object.entries(w.status).map(([e,t])=>[`rayGrid.status.${e}`,t])),...x,"output.status.candidateOverflow":b.candidateOverflow}),this.firstReturnCount=b.firstReturnCount,this.firstReturnCountReduction=new d({id:`${l}-valid-return-count`,input:y.validity,output:b.firstReturnCount,operation:`sum`}),this.estimatedCommandNodeCount=this.plan.estimatedCommandNodeCount+(h===0?1:G),i(l,this.estimatedCommandNodeCount)}getCommandNodes(e){return h(e,this.id,{"output.status.firstReturnCount":this.firstReturnCount}),[...c(e,this.plan),...this.firstReturnCountReduction.getCommandNodes(e)]}},Y=26,X=88,te=32,ne=16,Z=[50,150,400],Q=[{label:`<${Z[0]} m`,swatch:3},{label:`${Z[0]}–<${Z[1]} m`,swatch:0},{label:`${Z[1]}–<${Z[2]} m`,swatch:1},{label:`${Z[2]} m+`,swatch:6}];function re(e,t){let n=e.extent.halfNorth*t,r={...e,extent:{...e.extent,halfEast:n}},i=w(r,96),a=2*n/i.width;return{map:r,grid:i,elevations:Float32Array.from({length:i.width*i.height},(t,n)=>e.getGroundElevation(i.westEdge+(n%i.width+.5)*a,i.northEdge-(Math.floor(n/i.width)+.5)*i.cellSize)),huts:Float32Array.from(e.huts.flatMap(e=>E(r,...e)))}}function ie(e,t,{extent:{halfEast:n,halfNorth:r,bottom:i,top:a}}){let o=t.positions.length;k(o);let s=Math.max(420,n+X),c=r+X,u=[-s,-c,i-te],d=[Math.ceil(2*s/Y),Math.ceil(2*c/Y),Math.ceil((a-i+64)/Y)],[f,p,m]=d,h=e.allocate(`ray-cell-offsets`,`uint32`,f*p*m+1),g=e.allocate(`ray-scene-rows`,`uint32`,o*ne),_=e.upload(`ray-grid-settings`,`float32`,l({origin:u,cellSize:Y})),v=T(e,`ray-grid`,[`count`,`requiredCount`,`overflow`,`candidateOverflow`,`unresolvedCount`,`complete`]),y=new A({scene:t,dimensions:d,maximumRowCells:64,parameters:_.view,output:{cellOffsets:h.view,sceneRows:g.view,status:v.views}}),b=0,x={id:`lidar-first-submission`,source:`cpu`,evaluate:()=>b===1};return e.graph.add(y.getCommandNodes(e.graph).map(e=>({...e,condition:x}))),{port:y.port,beginFrame(){b++}}}function ae(e,t,n){let r=e.allocate(`return-range-bands`,`uint32`,t.length);return x(e,{id:`lidar-range-colors`,count:t.length,bindings:{ranges:{buffer:t,type:`f32`,access:`read`},validity:{buffer:n,type:`u32`,access:`read`},bands:{buffer:r,type:`u32`,access:`read_write`}},body:`if (validity[validityOffset + index] == 0u) {
      bands[bandsOffset + index] = 0xffffffffu;
      return;
    }
    let distanceAlongBeam = ranges[rangesOffset + index];
    bands[bandsOffset + index] = ${Z.map(e=>`u32(distanceAlongBeam >= ${e}.0)`).join(` + `)};`}),r}var $={pattern:`spinning`,channelCount:16,azimuthStepCount:240},oe=12,se=1e3,ce=b({entries:Q}),le=y({parameters:ee,caption:`First returns by range on a synthetic mountain survey. Purple marks returns at 400 m or more. The crosshair marks the scanner 12 m above ground, and neutral dots mark the three huts.`,createInputs:({aspect:e})=>{let t=D(e),n=re(t,e);return{data:t,scanner:[Math.max(-220,20-n.map.extent.halfEast),-275],...n}},build(e,t){let{scene:n}=C(e,t.data),r=ie(e,n,t.data),i=L($),a=e.allocate(`first-ranges`,`float32`,i),o=e.allocate(`first-positions`,`float32x3`,i),s=e.allocate(`first-validity`,`uint32`,i),c=T(e,`scan`,[`firstReturnCount`,`candidateOverflow`]),l=e.allocate(`scan-settings`,`float32`,33);e.graph.add(new J({...$,scene:n,rayGrid:r.port,parameters:l.view,maximumRayCells:128,maximumCellSplats:320,maximumCellResponses:96,output:{ranges:a.view,positions:o.view,intensities:e.allocate(`first-intensities`,`float32`,i).view,returnCounts:e.allocate(`return-layers`,`uint32`,i).view,validity:s.view,status:c.views}}));let u=S(e,`first-returns`,t.map,o,s),d=ae(e,a,s);return{outputs:{terrain:e.upload(`terrain-context`,`float32`,t.elevations),huts:e.upload(`hut-context`,`float32x2`,t.huts),points:u.positions,rangeBands:d,beamCount:i,...c.buffers},update:e=>{let[n,i]=t.scanner,a=t.data.getGroundElevation(n,i)+oe;l.write(z({pattern:$.pattern,sensorToSceneMatrix:[1,0,0,0,0,1,0,0,0,0,1,0,n,i,a,1],minimumElevationDegrees:-24,maximumElevationDegrees:e.maximumElevationDegrees,azimuthStartDegrees:0,azimuthEndDegrees:360,minimumRange:e.minimumRange,maximumRange:se,firstSurfaceOpacity:e.firstSurfaceOpacity})),r.beginFrame()}}},interaction:{kind:`place`,hint:`move the scanner`,rest({inputs:e,world:t}){let[n,r]=E(e.map,...e.scanner);return[n/t.width,1-r/t.height]},resolve(e,{inputs:t,outputs:n,peek:r}){let[i,a]=O(t.map,e.x,e.y).map(Math.round),o=i!==t.scanner[0]||a!==t.scanner[1];t.scanner=[i,a];let s=r(n.firstReturnCount)?.[0],c=r(n.candidateOverflow)?.[0],l=c===void 0?`(loss ?) `:c?`(loss) `:``;return{rerun:o,glyphs:[{shape:`crosshair`,at:E(t.map,i,a),size:7}],readout:`${l}firstReturnCount ${s??`…`}/${n.beamCount} · ${i} m east, ${a} m north`}}},draw:({inputs:e,outputs:t,theme:n})=>[{layer:`raster`,context:!0,values:t.terrain,columns:e.grid.width,rows:e.grid.height,range:[0,500],hillshade:.7,elevation:.1},{layer:`dots`,context:!0,positions:t.huts,color:[...n.ink,.75],radius:4.5},{layer:`dots`,positions:t.points,values:t.rangeBands,range:[0,Q.length-1],categories:Q.map(({swatch:e})=>n.categories[e]),radius:2.9},{layer:`text`,...ce}]});export{le as default};