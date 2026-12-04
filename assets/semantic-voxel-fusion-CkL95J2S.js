import{b as e,d as t,s as n,u as r}from"./wgsl-kernel-nodes-fscJqtt3.js";import{r as i}from"./analysis-validation-error-CvcPbFHS.js";import{_ as a,d as o,g as s,n as c,t as l,u}from"./voxelization-kernels-TXSgzFnu.js";import{b as d}from"./spatial-context-DmS4L1rK.js";import{n as f,r as p}from"./construction-snapshot-DoJVhTks.js";import{i as m,l as h,r as g,s as _}from"./fixed-point-accumulator-UHrsJ1AF.js";import{a as v,i as y}from"./graph-chunk-dispatch-DLy3DHz3.js";import{C as b,D as x,N as S,O as C,P as w,_ as T,j as E,v as D,w as O}from"./gpu-contributor-utils-OuVhDNj4.js";import{o as k}from"./splat-limits-CvlJG0xx.js";import{t as A}from"./multiplication-rounding-error-wgsl-P721A62W.js";import{p as j}from"./wgsl-common-BKrfDSni.js";import{t as M}from"./gpu-splat-depth-to-point-cloud-B9otjT2J.js";import{l as N,t as P}from"./splat-camera-BetDbJH-.js";import{n as F}from"./define-run-CmSjKmXo.js";import{a as I}from"./pointer-overlay-BrluZLp7.js";import{cc as L}from"./entry-preview-BpX85BBF.js";var R=`semantic-voxel-fusion`,ee=1024,te=2**22,ne=33554432,z=2**-16,B=2**16,V=2**16;function H(e={}){let t=e.reset;return i(R,t===void 0||typeof t==`boolean`,`reset must be a boolean`),new Float32Array([+!!t])}function U(e,r,i,o){let{id:s,grid:d,occupancy:f,pointQuery:p,output:m,featureCount:h}=r;if(!p||p.positions.length===0)return[];let g=p.positions.length,_=`GPUSemanticVoxelFusion`;return[n(e,{id:`${s}-sample-points`,operation:_,invocationCount:g,bindings:[t(`parameters`,d.parameters),t(`scratch`,i),t(`positions`,p.positions),...f?[t(`occupancy`,f)]:[],{...t(`mean`,m.mean),type:`u32`},t(`voxelValidity`,m.validity),{...t(`attributes`,p.output.attributes,`read_write`),type:`u32`},t(`pointValidity`,p.output.validity,`read_write`)],constants:{...u(d),FEATURE_COUNT:h},declarations:`
${c}
${l}
${a}
override FEATURE_COUNT: u32;
const INVALID_VOXEL = 0xffffffffu;
fn getSupportedPointVoxel(pointRow: u32) -> u32 {
  if (scratch[scratchOffset + ${o}u] == 0u) { return INVALID_VOXEL; }
  let positionWord = positionsOffset + pointRow * 3u;
  let position = vec3f(positions[positionWord], positions[positionWord + 1u],
    positions[positionWord + 2u]);
  if (!isFinitePosition(position)) { return INVALID_VOXEL; }
  let origin = getOrigin();
  let size = getVoxelSize();
  let coordinates = vec3i(
    getPointVoxelAxis(position.x, origin.x, size, WIDTH),
    getPointVoxelAxis(position.y, origin.y, size, HEIGHT),
    getPointVoxelAxis(position.z, origin.z, size, DEPTH)
  );
  if (any(coordinates < vec3i(0))) { return INVALID_VOXEL; }
  let voxel = getVolumeIndex(vec3u(coordinates));
  ${f?`if ((occupancy[occupancyOffset + voxel / 32u] & (1u << (voxel % 32u))) == 0u) { return INVALID_VOXEL; }`:``}
  if (voxelValidity[voxelValidityOffset + voxel] == 0u) { return INVALID_VOXEL; }
  return voxel;
}`,body:`
let voxel = getSupportedPointVoxel(index);
let supported = voxel != INVALID_VOXEL;
let attributeBase = attributesOffset + index * FEATURE_COUNT;
for (var feature = 0u; feature < FEATURE_COUNT; feature++) {
  var valueWord = 0x7fc00000u;
  if (supported) { valueWord = mean[meanOffset + voxel * FEATURE_COUNT + feature]; }
  attributes[attributeBase + feature] = valueWord;
}
pointValidity[pointValidityOffset + index] = u32(supported);`}),n(e,{id:`${s}-publish-point-source-ids`,operation:_,invocationCount:g,bindings:[t(`sourceIds`,p.sourceIds),t(`pointSourceIds`,p.output.sourceIds,`read_write`)],body:`pointSourceIds[pointSourceIdsOffset + index] = sourceIds[sourceIdsOffset + index];`})]}var W=`GPUSemanticVoxelFusion`,G=6,K=0,q=1,J=2,re=3,Y=4,ie=5,ae=`0x7fc00000u`,oe=3,se=r(V),ce=r(z),le=r(B);function ue(e,t){let n=G+e*oe;return{firstSumCell:n/3,wordCount:n+e*(t+1)*3}}var de=`
override FEATURE_COUNT: u32;
override FIRST_SUM_CELL: u32;
override WEIGHT_UNIT: i32;
override FEATURE_UNIT: i32;
fn getMetadataWord(voxel: u32) -> u32 {
  return scratchOffset + ${G}u + voxel * ${oe}u;
}
fn getWeightCell(voxel: u32) -> u32 {
  return FIRST_SUM_CELL + voxel * (FEATURE_COUNT + 1u);
}
`,fe=`
fn readCameraVector(word: u32) -> vec3f {
  return vec3f(camera[cameraOffset + word], camera[cameraOffset + word + 1u],
    camera[cameraOffset + word + 2u]);
}
fn isPositiveNormal(value: f32) -> bool {
  let word = bitcast<u32>(value);
  return word >= 0x00800000u && word < 0x7f800000u;
}
fn hasValidCamera() -> bool {
  let first = readCameraVector(0u);
  let second = readCameraVector(4u);
  let third = readCameraVector(8u);
  let translation = readCameraVector(12u);
  if (!isFinitePosition(first) || !isFinitePosition(second) ||
      !isFinitePosition(third) || !isFinitePosition(translation)) { return false; }
  if (any(abs(first) > vec3f(1.001)) || any(abs(second) > vec3f(1.001)) ||
      any(abs(third) > vec3f(1.001))) { return false; }
  let tolerance = 0.0001;
  let diagonal = vec3f(dot(first, first), dot(second, second), dot(third, third));
  let offDiagonal = vec3f(dot(first, second), dot(first, third), dot(second, third));
  let bottom = vec4f(camera[cameraOffset + 3u], camera[cameraOffset + 7u],
    camera[cameraOffset + 11u], camera[cameraOffset + 15u]);
  let bottomWords = bitcast<vec4u>(bottom);
  let nearDepth = camera[cameraOffset + ${N.near}u];
  let farDepth = camera[cameraOffset + ${N.far}u];
  return all(abs(diagonal - vec3f(1.0)) <= vec3f(tolerance)) &&
    all(abs(offDiagonal) <= vec3f(tolerance)) &&
    determinant(mat3x3f(first, second, third)) > 0.0 &&
    all((bottomWords.xyz & vec3u(0x7fffffffu)) == vec3u(0u)) &&
    bottomWords.w == 0x3f800000u &&
    isPositiveNormal(camera[cameraOffset + ${N.scaleX}u]) &&
    isPositiveNormal(camera[cameraOffset + ${N.scaleY}u]) &&
    isFiniteValue(camera[cameraOffset + ${N.principalPointX}u]) &&
    isFiniteValue(camera[cameraOffset + ${N.principalPointY}u]) &&
    isFiniteValue(nearDepth) && isFiniteValue(farDepth) && nearDepth < farDepth;
}
`;function pe(r,i){let{id:o,grid:s,cameraKind:d,splatCameraParameters:f,depthValues:p,depthValidity:h,width:v,height:y,featureCount:b,cellCount:x,pixelCount:S,output:C,mask:w,pixelWeights:T,inputComplete:E,occupancy:D,occupancyComplete:O,parameters:k}=i,P=`${o}-internal`,F=(t,n)=>e(r,`${P}-${t}`,`uint32`,n),I=F(`scratch`,i.scratch.wordCount),L=F(`prepared-validity`,S),R=F(`positions`,S*3),ee=r.createDataView(R.buffer,{format:`float32x3`,length:S}),te=F(`point-validity`,S),ne=F(`depth-invalid-count`,1),z=new M({id:`${P}-depth`,spatialContext:i.spatialContext,cameraKind:d,cameraParameters:f,width:v,height:y,depth:p,depthKind:`z`,validity:L,output:{positions:ee,validity:te,status:{invalidDepthCount:ne}}}),B={FEATURE_COUNT:b,FIRST_SUM_CELL:i.scratch.firstSumCell,WEIGHT_UNIT:i.weightUnit,FEATURE_UNIT:i.featureUnit},V=T?`pixelWeights[pixelWeightsOffset + pixel]`:`1.0`,H=T?[t(`pixelWeights`,T)]:[],G={...t(`pixelValues`,i.values),type:`u32`},oe={...t(`mean`,C.mean,`read_write`),type:`u32`};return[m(r,{id:`${o}-clear-scratch`,operation:W,words:I}),n(r,{id:`${o}-prepare-frame`,operation:W,invocationCount:1,bindings:[t(`parameters`,s.parameters),t(`camera`,f),...k?[t(`settings`,k)]:[],...E?[t(`inputComplete`,E)]:[],...O?[t(`occupancyComplete`,O)]:[],t(`scratch`,I,`read_write`)],declarations:`${c}\n${fe}`,body:`
let resetWord = ${k?`bitcast<u32>(settings[settingsOffset])`:`0u`};
let upstreamLoss = ${E?`inputComplete[inputCompleteOffset] != 1u`:`false`} ||
  ${O?`occupancyComplete[occupancyCompleteOffset] != 1u`:`false`};
let validGrid = isFinitePosition(getOrigin()) && isPositiveNormal(getVoxelSize());
var nadirBottomWord = ${ae};
var validCamera = hasValidCamera()${d===`perspective`?` && isPositiveNormal(camera[cameraOffset + ${N.near}u])`:``};
${d===`orthographic`?`let nadirFlag = bitcast<u32>(camera[cameraOffset + ${N.hasNadirBottomElevation}u]);
if (nadirFlag != 0u) {
  let bottomElevation = camera[cameraOffset + ${N.nadirBottomElevation}u];
  let topElevation = camera[cameraOffset + 14u];
  let nearDepth = camera[cameraOffset + ${N.near}u];
  let farDepth = camera[cameraOffset + ${N.far}u];
  validCamera = validCamera && nadirFlag == 0x3f800000u &&
    (bitcast<u32>(camera[cameraOffset + 2u]) & 0x7fffffffu) == 0u &&
    (bitcast<u32>(camera[cameraOffset + 6u]) & 0x7fffffffu) == 0u &&
    camera[cameraOffset + 10u] == -1.0 && nearDepth == 0.0 &&
    isFiniteValue(bottomElevation) && bottomElevation < topElevation &&
    farDepth == topElevation - bottomElevation;
  nadirBottomWord = bitcast<u32>(bottomElevation);
}`:``}
scratch[scratchOffset + ${K}u] =
  u32(!upstreamLoss && validGrid && validCamera && (resetWord == 0u || resetWord == 0x3f800000u));
scratch[scratchOffset + ${q}u] = u32(resetWord == 0x3f800000u);
scratch[scratchOffset + ${re}u] = u32(upstreamLoss);
scratch[scratchOffset + ${ie}u] = nadirBottomWord;`}),n(r,{id:`${o}-prepare-pixels`,operation:W,invocationCount:S,bindings:[t(`depthValues`,p),t(`camera`,f),...h?[t(`depthValidity`,h)]:[],...w?[t(`mask`,w)]:[],...H,t(`preparedValidity`,L,`read_write`),t(`scratch`,I,`atomic`)],declarations:j,body:`
preparedValidity[preparedValidityOffset + index] = 0u;
if (atomicLoad(&scratch[scratchOffset + ${K}u]) == 0u) { return; }
${h?`if (depthValidity[depthValidityOffset + index] == 0u) { return; }`:``}
${w?`if (mask[maskOffset + index] == 0u) { return; }`:``}
${T?`if ((bitcast<u32>(pixelWeights[pixelWeightsOffset + index]) & 0x7fffffffu) == 0u) { return; }`:``}
let measured = depthValues[depthValuesOffset + index];
if (!isFiniteValue(measured)${d===`perspective`?` || bitcast<u32>(measured) == 0u || bitcast<u32>(measured) >= 0x80000000u`:``}) {
  atomicAdd(&scratch[scratchOffset + ${J}u], 1u);
  return;
}
let nearDepth = camera[cameraOffset + ${N.near}u];
let farDepth = camera[cameraOffset + ${N.far}u];
preparedValidity[preparedValidityOffset + index] = u32(measured >= nearDepth && measured <= farDepth);`}),...z.getCommandNodes(r),n(r,{id:`${o}-accumulate`,operation:W,invocationCount:S,bindings:[t(`parameters`,s.parameters),t(`positions`,ee),t(`preparedValidity`,L),t(`pointValidity`,te),...D?[t(`occupancy`,D)]:[],G,...H,t(`scratch`,I,`atomic`)],constants:{...B,...u(s)},declarations:`
${c}
${l}
${a}
${de}
${g}
${A}
${_(`scratch`)}
fn countInvalidPixel() {
  atomicAdd(&scratch[scratchOffset + ${J}u], 1u);
}`,body:`
let pixel = index;
if (preparedValidity[preparedValidityOffset + pixel] == 0u) { return; }
if (pointValidity[pointValidityOffset + pixel] == 0u) {
  countInvalidPixel();
  return;
}
let positionWord = positionsOffset + pixel * 3u;
let elevation = positions[positionWord + 2u];
${d===`orthographic`?`let nadirBottomWord = atomicLoad(&scratch[scratchOffset + ${ie}u]);
if (nadirBottomWord != ${ae} &&
    compareVoxelCoordinates(elevation, bitcast<f32>(nadirBottomWord)) < 0) { return; }`:``}
let origin = getOrigin();
let size = getVoxelSize();
let coordinates = vec3i(
  getPointVoxelAxis(positions[positionWord], origin.x, size, WIDTH),
  getPointVoxelAxis(positions[positionWord + 1u], origin.y, size, HEIGHT),
  getPointVoxelAxis(elevation, origin.z, size, DEPTH)
);
if (any(coordinates < vec3i(0))) { return; }
let voxel = getVolumeIndex(vec3u(coordinates));
${D?`if ((occupancy[occupancyOffset + voxel / 32u] & (1u << (voxel % 32u))) == 0u) { return; }`:``}
let weight = ${V};
if (!isFiniteValue(weight) || weight < ${ce} || weight > ${le}) {
  countInvalidPixel();
  return;
}
let featureBase = pixelValuesOffset + pixel * FEATURE_COUNT;
let maximumFeatureBits = bitcast<u32>(f32(${se}));
for (var feature = 0u; feature < FEATURE_COUNT; feature++) {
  if ((pixelValues[featureBase + feature] & 0x7fffffffu) > maximumFeatureBits) {
    countInvalidPixel();
    return;
  }
}
let metadata = getMetadataWord(voxel);
let weightCell = getWeightCell(voxel);
atomicAdd(&scratch[metadata], 1u);
atomicMax(&scratch[metadata + 1u], pixel);
addFixedPointToScratch(weightCell, quantizeFixedPoint(weight, WEIGHT_UNIT));
var lostTerm = false;
for (var feature = 0u; feature < FEATURE_COUNT; feature++) {
  let valueBits = pixelValues[featureBase + feature];
  let value = bitcast<f32>(valueBits);
  let product = weight * value;
  let residual = getMultiplicationRoundingError(weight, value, product);
  let quantized = quantizeFixedPoint(product, FEATURE_UNIT);
  let quantizedResidual = quantizeFixedPoint(residual, FEATURE_UNIT);
  let productBits = bitcast<u32>(product);
  let decodedBits = bitcast<u32>(getFixedPointFloat(quantized, FEATURE_UNIT));
  lostTerm = lostTerm ||
    ((valueBits & 0x7fffffffu) != 0u &&
      ((decodedBits & 0x7fffffffu) == 0u || decodedBits != productBits)) ||
    getFixedPointFloat(quantizedResidual, FEATURE_UNIT) != residual;
  // Combine in integer units so a floating-point sum cannot round away the residual again.
  addFixedPointToScratch(weightCell + 1u + feature, addFixedPoint(quantized, quantizedResidual));
}
if (lostTerm) { atomicOr(&scratch[metadata + 2u], 1u); }`}),n(r,{id:`${o}-integrate`,operation:W,invocationCount:x,bindings:[t(`scratch`,I,`atomic`),G,...H,oe,t(`weightSum`,C.weightSum,`read_write`),t(`validity`,C.validity,`read_write`)],constants:B,declarations:`
${de}
${g}
fn readSum(cell: u32, unitExponent: i32) -> f32 {
  let word = scratchOffset + cell * 3u;
  return getFixedPointFloat(vec3u(atomicLoad(&scratch[word]),
    atomicLoad(&scratch[word + 1u]), atomicLoad(&scratch[word + 2u])), unitExponent);
}`,body:`
if (atomicLoad(&scratch[scratchOffset + ${K}u]) == 0u) { return; }
let reset = atomicLoad(&scratch[scratchOffset + ${q}u]) != 0u;
let metadata = getMetadataWord(index);
let observationCount = atomicLoad(&scratch[metadata]);
let meanBase = meanOffset + index * FEATURE_COUNT;
let weightWord = weightSumOffset + index;
let validityWord = validityOffset + index;
if (observationCount == 0u) {
  if (reset) {
    for (var feature = 0u; feature < FEATURE_COUNT; feature++) {
      mean[meanBase + feature] = 0x7fc00000u;
    }
    weightSum[weightWord] = 0.0;
    validity[validityWord] = 0u;
  }
  return;
}

let pixel = atomicLoad(&scratch[metadata + 1u]);
let weightCell = getWeightCell(index);
var frameWeight = ${V};
if (observationCount > 1u) {
  frameWeight = readSum(weightCell, WEIGHT_UNIT);
  if (atomicLoad(&scratch[metadata + 2u]) != 0u) {
    atomicOr(&scratch[scratchOffset + ${Y}u], 1u);
  }
}
var previousWeight = 0.0;
if (!reset) { previousWeight = weightSum[weightWord]; }
let totalWeight = previousWeight + frameWeight;
if (bitcast<u32>(totalWeight) == bitcast<u32>(previousWeight)) {
  atomicOr(&scratch[scratchOffset + ${Y}u], 1u);
}
for (var feature = 0u; feature < FEATURE_COUNT; feature++) {
  var frameBits = pixelValues[pixelValuesOffset + pixel * FEATURE_COUNT + feature];
  if (observationCount > 1u) {
    let numerator = readSum(weightCell + 1u + feature, FEATURE_UNIT);
    frameBits = bitcast<u32>(clamp(numerator / frameWeight, -${se}, ${se}));
  }
  let destination = meanBase + feature;
  if (previousWeight == 0.0) {
    mean[destination] = frameBits;
  } else if (mean[destination] != frameBits) {
    let previousValue = bitcast<f32>(mean[destination]);
    let frameValue = bitcast<f32>(frameBits);
    let blended = fma(previousValue, previousWeight / totalWeight,
      frameValue * (frameWeight / totalWeight));
    mean[destination] = bitcast<u32>(clamp(blended,
      min(previousValue, frameValue), max(previousValue, frameValue)));
  }
}
weightSum[weightWord] = totalWeight;
validity[validityWord] = 1u;`}),n(r,{id:`${o}-publish-status`,operation:W,invocationCount:1,bindings:[t(`scratch`,I),t(`invalidCount`,C.status.invalidCount,`read_write`),t(`inputIncomplete`,C.status.inputIncomplete,`read_write`),t(`approximation`,C.status.approximation,`read_write`),t(`complete`,C.status.complete,`read_write`)],body:`
let invalid = scratch[scratchOffset + ${J}u];
let lostPrecision = scratch[scratchOffset + ${Y}u];
invalidCount[invalidCountOffset] = invalid;
inputIncomplete[inputIncompleteOffset] = scratch[scratchOffset + ${re}u];
approximation[approximationOffset] = lostPrecision;
complete[completeOffset] = u32(scratch[scratchOffset + ${K}u] == 1u &&
  invalid == 0u && lostPrecision == 0u);`}),...U(r,i,I,K)]}function me(e,t,n){i(e,typeof t==`object`&&!!t,`pointQuery must be an object`);let r=f(t,[`positions`,`sourceIds`,`output`]);i(e,r.output!=null&&typeof r.output==`object`,`pointQuery.output must be an object`);let a=f(r.output,[`attributes`,`sourceIds`,`validity`]),o={id:e,contributor:`GPUSemanticVoxelFusion`};E(r.positions,[`float32x3`],o,`pointQuery.positions`);let s=r.positions.length,c=s*n;for(let[t,n]of[[`pointQuery.positions byte length`,s*12],[`pointQuery.output.attributes byte length`,c*4]])C(e,t,n,ne,`GPU_SEMANTIC_VOXEL_FUSION_MAXIMUM_BINDING_BYTES`);let l=[[`pointQuery.sourceIds`,r.sourceIds,`uint32`,s],[`pointQuery.output.attributes`,a.attributes,`float32`,c],[`pointQuery.output.sourceIds`,a.sourceIds,`uint32`,s],[`pointQuery.output.validity`,a.validity,`uint32`,s]];for(let[t,n,r,i]of l)E(n,[r],o,t),S(e,t,n,i);return{...r,output:a}}var he=[`invalidCount`,`inputIncomplete`,`approximation`,`complete`],ge=class{id;spatialContext;cellCount;estimatedCommandNodeCount;plan;views;emptyQueryViews;constructor(e){let t=f(e,[`id`,`spatialContext`,`grid`,`imageGrid`,`cameraKind`,`splatCameraParameters`,`depth`,`featureCount`,`values`,`mask`,`pixelWeights`,`inputComplete`,`occupancy`,`occupancyComplete`,`parameters`,`pointQuery`,`output`]),n=t.id??`semantic-voxel-fusion`;this.id=n,this.spatialContext=d(n,t.spatialContext,{coordinateSpaces:[`planar`],metrics:[`native`]}),i(n,this.spatialContext.frame?.unit?.degreesPerUnit===void 0,`spatialContext.frame units must be linear`),i(n,t.grid!=null&&typeof t.grid==`object`,`grid must be given as an object`);let r=f(t.grid,[`dimensions`,`parameters`]),{dimensions:a}=r;i(n,a?.length===3,`grid.dimensions must have exactly 3 axes`);let s=[a[0],a[1],a[2]];for(let[e,t]of s.entries())T(n,`grid.dimensions[${e}]`,t,1,o,`GPU_VOLUME_VOXELIZATION_MAXIMUM_AXIS_CELLS`);let c=s[0]*s[1]*s[2];this.cellCount=c,i(n,t.imageGrid!=null&&typeof t.imageGrid==`object`,`imageGrid must be given as an object`);let{width:l,height:u}=f(t.imageGrid,[`width`,`height`]);T(n,`imageGrid.width`,l,1,k),T(n,`imageGrid.height`,u,1,k);let m=l*u;C(n,`imageGrid.width * imageGrid.height`,m,te,`GPU_SEMANTIC_VOXEL_FUSION_MAXIMUM_PIXEL_COUNT`);let{featureCount:g}=t;T(n,`featureCount`,g,1,ee,`GPU_SEMANTIC_VOXEL_FUSION_MAXIMUM_FEATURE_COUNT`),i(n,t.cameraKind===`perspective`||t.cameraKind===`orthographic`,`cameraKind must be 'perspective' or 'orthographic'`);let _=ue(c,g);for(let[e,t]of[[`values byte length`,m*g*4],[`grid.dimensions accumulation byte length`,_.wordCount*4]])C(n,e,t,ne,`GPU_SEMANTIC_VOXEL_FUSION_MAXIMUM_BINDING_BYTES`);i(n,t.depth!=null&&typeof t.depth==`object`,`depth must be given as an object`);let v=f(t.depth,[`format`,`storage`,`validity`,`scale`,`offset`,`noDataValue`]);i(n,v.format===`float32`,`depth.format must be 'float32'`),i(n,v.storage!=null&&typeof v.storage==`object`,`depth.storage.kind must be 'buffer'`);let b=f(v.storage,[`kind`,`values`]);i(n,b.kind===`buffer`,`depth.storage.kind must be 'buffer'`);let x=b.values;i(n,v.scale===void 0||v.scale===1,`depth.scale must be omitted or 1`),i(n,v.offset===void 0||v.offset===0,`depth.offset must be omitted or 0`),i(n,v.noDataValue===void 0,`depth.noDataValue must be encoded in depth.validity`),i(n,t.occupancyComplete===void 0||t.occupancy!==void 0,`occupancyComplete requires occupancy`),i(n,t.output!=null&&typeof t.output==`object`,`output must be given as an object`);let A=f(t.output,[`mean`,`weightSum`,`validity`,`status`]);i(n,A.status!=null&&typeof A.status==`object`,`output.status must be given as an object`);let j=p(n,A.status,he),M={...A,status:j},N=[[`grid.parameters`,r.parameters,`float32`,4],[`splatCameraParameters`,t.splatCameraParameters,`float32`,24],[`depth.storage.values`,x,`float32`,m],[`values`,t.values,`float32`,m*g]],P=[[`depth.validity`,v.validity,`uint32`,m],[`mask`,t.mask,`uint32`,m],[`pixelWeights`,t.pixelWeights,`float32`,m],[`inputComplete`,t.inputComplete,`uint32`,1],[`occupancy`,t.occupancy,`uint32`,Math.ceil(c/32)],[`occupancyComplete`,t.occupancyComplete,`uint32`,1],[`parameters`,t.parameters,`float32`,1]],F=[[`output.mean`,M.mean,`float32`,c*g],[`output.weightSum`,M.weightSum,`float32`,c],[`output.validity`,M.validity,`uint32`,c]],I=he.map(e=>[`output.status.${e}`,j[e],`uint32`,1]),L=[...N,...P.filter(([,e])=>e!==void 0)];for(let[e,t,r,a]of[...L,...F,...I])i(n,t!=null,`${e} must be one packed ${r} view`),E(t,[r],{id:n,contributor:`GPUSemanticVoxelFusion`},e),S(n,e,t,a);for(let[e,t]of F)i(n,!t.buffer.transient,`${e} must use an imported nontransient buffer for replay`);let R=t.pointQuery===void 0?void 0:me(n,t.pointQuery,g),z=(R?.positions.length??0)>0,H=R&&{"pointQuery.positions":R.positions,"pointQuery.sourceIds":R.sourceIds},U=R?{"pointQuery.output.attributes":R.output.attributes,"pointQuery.output.validity":R.output.validity}:{},W={...U,...R&&{"pointQuery.output.sourceIds":R.output.sourceIds}},G={...Object.fromEntries(L.map(([e,t])=>[e,t])),...z&&H},K=Object.fromEntries(F.map(([e,t])=>[e,t])),q=Object.fromEntries(I.map(([e,t])=>[e,t])),J={...K,...q,...z&&W};z&&(y(n,U,{strictAlignedBindings:!0}),w(n,U,{"output.mean":M.mean,"output.validity":M.validity})),O(n,J,G),y(n,J,{separateDispatches:!0}),y(n,K,{strictAlignedBindings:!0}),y(n,q,{strictAlignedBindings:!0}),this.views={...G,...J},this.emptyQueryViews=R&&!z?[R.positions,R.sourceIds,R.output.attributes,R.output.sourceIds,R.output.validity]:[],this.plan={id:n,spatialContext:this.spatialContext,grid:{dimensions:s,parameters:r.parameters},width:l,height:u,featureCount:g,cameraKind:t.cameraKind,splatCameraParameters:t.splatCameraParameters,depthValues:x,depthValidity:v.validity,values:t.values,pixelWeights:t.pixelWeights,mask:t.mask,inputComplete:t.inputComplete,occupancy:t.occupancy,occupancyComplete:t.occupancyComplete,parameters:t.parameters,pointQuery:R,output:M,pixelCount:m,cellCount:c,scratch:_,weightUnit:h(B,m),featureUnit:h(B*V,m)},this.estimatedCommandNodeCount=12+(z?2:0),D(n,this.estimatedCommandNodeCount)}getCommandNodes(e){x(this.id,e,this.emptyQueryViews),v(e,this.id,this.views);let{pixelCount:t,scratch:n}=this.plan;for(let[r,i]of[[`fusion scratch`,n.wordCount*4],[`unprojected point scratch`,t*12],[`pixel validity scratch`,t*4]])b(e.device,this.id,r,i,`reduce dimensions or featureCount`),C(this.id,`${r} byte length`,i,e.device.limits.maxBufferSize,`maxBufferSize`);let r=6+Number(this.plan.occupancy!==void 0)+Number(this.plan.pixelWeights!==void 0);return C(this.id,`accumulation storage bindings`,r,e.device.limits.maxStorageBuffersPerShaderStage,`maxStorageBuffersPerShaderStage`),this.plan.pointQuery&&this.plan.pointQuery.positions.length>0&&C(this.id,`pointQuery storage bindings`,7+Number(this.plan.occupancy!==void 0),e.device.limits.maxStorageBuffersPerShaderStage,`maxStorageBuffersPerShaderStage`),pe(e,this.plan)}},_e=[32,24,2],[X,Z,ve]=_e,Q=X*Z,ye=Q*ve,$=2;function be(e){return P({kind:`orthographic`,viewMatrix:[1,0,0,0,0,1,0,0,0,0,1,0,e,0,0,1],principalPoint:[0,0],pixelSize:[1,1],near:0,far:3})}var xe=F({parameters:L,caption:`Shift the second camera along x and change its weight. The synthetic foreground patch leaves earlier evidence on the rear plane intact.`,createInputs(){let e=new Float32Array(Q),t=new Float32Array(Q*$),n=new Float32Array(Q*$),r=new Float32Array(Q).fill(1.5),i=r.slice();for(let r=0;r<Q;r++){let a=r%X+.5,o=Math.floor(r/X)+.5,s=Math.abs(a-15)/13+Math.abs(o-12)/10<1?.9:.2,c=(a-19)**2/121+(o-12)**2/81<1?.1:.8;e[r]=s,t.set([s,1-s],r*$),n.set([c,1-c],r*$),(a-18)**2/25+(o-12)**2/36<1&&(i[r]=.5)}return{firstClass:e,firstFeatures:t,secondFeatures:n,firstDepth:r,secondDepth:i}},build(e,t){let r=e.upload(`placement`,`float32`,s({origin:[0,0,0],voxelSize:1})),i=e.allocate(`mean`,`float32`,ye*$),a=e.allocate(`weight-sum`,`float32`,ye),o=e.allocate(`validity`,`uint32`,ye),c=e.upload(`second-camera`,`float32`,be(0)),l=e.allocate(`second-weights`,`float32`,Q),u=new Float32Array(Q);for(let[n,s,u,d]of[[`first`,!0,t.firstDepth,t.firstFeatures],[`second`,!1,t.secondDepth,t.secondFeatures]]){let t=t=>e.allocate(`${n}-${t}`,`uint32`,1).view;e.graph.add(new ge({id:n,grid:{dimensions:_e,parameters:r.view},imageGrid:{width:X,height:Z},cameraKind:`orthographic`,splatCameraParameters:s?e.upload(`first-camera`,`float32`,be(0)).view:c.view,depth:{id:`${n}-camera-z`,format:`float32`,storage:{kind:`buffer`,values:e.upload(`${n}-depth`,`float32`,u).view}},featureCount:$,values:e.upload(`${n}-features`,`float32`,d).view,pixelWeights:s?void 0:l.view,parameters:e.upload(`${n}-settings`,`float32`,H({reset:s})).view,output:{mean:i.view,weightSum:a.view,validity:o.view,status:{invalidCount:t(`invalid`),inputIncomplete:t(`input-incomplete`),approximation:t(`approximation`),complete:t(`complete`)}}}))}let d=e.allocate(`rear-probability`,`float32`,Q);return e.graph.add({getCommandNodes:e=>[n(e,{id:`display-rear-probability`,operation:`SemanticVoxelFusionDisplay`,invocationCount:Q,bindings:[{name:`mean`,view:i.view,type:`f32`,access:`read`},{name:`rearProbability`,view:d.view,type:`f32`,access:`read_write`}],body:`
let voxel = ${Q}u + index;
rearProbability[rearProbabilityOffset + index] = mean[meanOffset + ${$}u * voxel];`})]}),{outputs:{firstClass:e.upload(`first-class`,`float32`,t.firstClass),rearProbability:d},update(e){c.write(be(e.cameraParameters)),l.write(u.fill(e.pixelWeights))}}},interaction:I(L,{kind:`pad`,hint:`shift and weigh`,x:`cameraParameters`,y:`pixelWeights`,decorate:(e,t)=>({glyphs:[{shape:`crosshair`,at:[t.x,t.y]}],readout:`pose x ${e.cameraParameters} m · weight ${e.pixelWeights}`})}),draw:({outputs:e})=>[{layer:`raster`,context:!0,values:e.firstClass,columns:X,rows:Z,range:[0,1]},{layer:`raster`,values:e.rearProbability,columns:X,rows:Z,ramp:`diverging`,range:[0,1]}]});export{xe as default};