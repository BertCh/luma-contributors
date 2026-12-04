import{C as e,N as t,_ as n,j as r,v as i,w as a,x as o}from"./gpu-contributor-utils-OuVhDNj4.js";import{rt as s}from"./dist-DkmyNt-b.js";import{d as c,g as l,n as u,r as d}from"./construction-snapshot-DoJVhTks.js";import{b as f}from"./spatial-context-DmS4L1rK.js";import{r as p}from"./analysis-validation-error-CvcPbFHS.js";import{i as m}from"./graph-chunk-dispatch-DLy3DHz3.js";import{t as h}from"./gpu-reduction-3lRYdrui.js";import{c as g,d as _,o as v,s as y,u as b}from"./wgsl-kernel-nodes-fscJqtt3.js";import{l as x,p as S}from"./wgsl-common-BKrfDSni.js";import{n as C}from"./define-run-CmSjKmXo.js";import{a as w}from"./pointer-overlay-BrluZLp7.js";import{ps as T}from"./entry-preview-BpX85BBF.js";var E=262144,D=1e9,O=Math.fround(1e-6),k=1e9,A=Math.fround(Math.PI);function j(e,t=`keyframe-selection`){let{focalLengthX:n,focalLengthY:r,principalPointX:i,principalPointY:a,minimumOverlap:s,minimumParallax:c,minimumTrackSurvival:l}=e;return o(t,`focalLengthX`,n,O,k),o(t,`focalLengthY`,r,O,k),o(t,`principalPointX`,i,-1e9,D),o(t,`principalPointY`,a,-1e9,D),o(t,`minimumOverlap`,s,0,1),o(t,`minimumParallax`,c,0,A),o(t,`minimumTrackSurvival`,l,0,1),new Float32Array([n,r,i,a,s,c,l])}var M={MINIMUM_FOCAL_LENGTH:O,MAXIMUM_FOCAL_LENGTH:k,MAXIMUM_PARALLAX:A},N=`
const REFERENCE_ROW: u32 = 0u;
const REQUIRED_COUNT: u32 = 1u;
const INVALID_COUNT: u32 = 2u;
const ITERATION_COUNT: u32 = 3u;
const INPUT_COMPLETE: u32 = 4u;
const MATCH_COUNT: u32 = 5u;
const PARAMETERS_VALID: u32 = 6u;
const APPROXIMATION: u32 = 7u;
const MISSING_ROW: u32 = 0xffffffffu;
`,P=`
const FOCAL_LENGTH_X: u32 = 0u;
const FOCAL_LENGTH_Y: u32 = 1u;
const PRINCIPAL_POINT_X: u32 = 2u;
const PRINCIPAL_POINT_Y: u32 = 3u;
const MINIMUM_OVERLAP: u32 = 4u;
const MINIMUM_PARALLAX: u32 = 5u;
const MINIMUM_TRACK_SURVIVAL: u32 = 6u;
`,F=`
const POSE_WORD_COUNT: u32 = 12u;
`,I=`
${F}
override CAMERA_TO_WORLD: u32;
fn readPoseWord(frameRow: u32, word: u32) -> f32 {
  return bitcast<f32>(poses[posesOffset + frameRow * POSE_WORD_COUNT + word]);
}
fn readRotationRow(frameRow: u32, row: u32) -> vec3<f32> {
  let firstWord = row * 4u;
  return vec3<f32>(readPoseWord(frameRow, firstWord),
                   readPoseWord(frameRow, firstWord + 1u),
                   readPoseWord(frameRow, firstWord + 2u));
}
fn readTranslation(frameRow: u32) -> vec3<f32> {
  return vec3<f32>(readPoseWord(frameRow, 3u),
                   readPoseWord(frameRow, 7u),
                   readPoseWord(frameRow, 11u));
}
fn readCameraToWorld(frameRow: u32) -> mat3x3f {
  let first = readRotationRow(frameRow, 0u);
  let second = readRotationRow(frameRow, 1u);
  let third = readRotationRow(frameRow, 2u);
  if (CAMERA_TO_WORLD != 0u) { return transpose(mat3x3f(first, second, third)); }
  let firstColumn = cross(second, third);
  return mat3x3f(firstColumn, cross(third, first), cross(first, second)) *
    (1.0 / dot(first, firstColumn));
}
fn readCameraCenter(frameRow: u32) -> vec3f {
  let translation = readTranslation(frameRow);
  if (CAMERA_TO_WORLD != 0u) { return translation; }
  return -(readCameraToWorld(frameRow) * translation);
}
`,L=`
const BEARING_WORD_COUNT: u32 = 4u;
`,R=`
// A sum of at most 256 observations cannot carry into the next nine-bit field.
const CURRENT_COUNT_SHIFT: u32 = 9u;
const SHARED_COUNT_SHIFT: u32 = 18u;
const COUNT_MASK: u32 = 511u;
// 256 * pi * 2^20 fits in uint32. Integer reduction is independent of lane order.
const PARALLAX_SCALE: f32 = 1048576.0;
`,z=`
${N}
${P}
${S}
fn parameterInRange(word: u32, minimum: f32, maximum: f32) -> bool {
  let value = bitcast<f32>(parameterWords[parameterWordsOffset + word]);
  return isFiniteValue(value) && value >= minimum && value <= maximum;
}
fn unitIntervalParameter(word: u32) -> bool {
  let bits = parameterWords[parameterWordsOffset + word];
  return bits <= 0x3f800000u || bits == 0x80000000u;
}
`;function B(e,t,n,r,i){let{MINIMUM_FOCAL_LENGTH:a,MAXIMUM_FOCAL_LENGTH:o,MAXIMUM_PARALLAX:s}=M,c=b(a),l=b(o),u=b(D),d=b(s);return`
let suppliedMatchCount = ${t?`sourceMatchCount[sourceMatchCountOffset]`:`${i}u`};
let inputComplete = ${[e?`observationComplete[observationCompleteOffset] == 1u`:`false`,n?`matchComplete[matchCompleteOffset] == 1u`:String(i===0),r?`matchOverflow[matchOverflowOffset] == 0u`:`true`].join(` && `)} && suppliedMatchCount <= ${i}u;
let parametersValid =
  parameterInRange(FOCAL_LENGTH_X, ${c}, ${l}) &&
  parameterInRange(FOCAL_LENGTH_Y, ${c}, ${l}) &&
  parameterInRange(PRINCIPAL_POINT_X, -${u}, ${u}) &&
  parameterInRange(PRINCIPAL_POINT_Y, -${u}, ${u}) &&
  unitIntervalParameter(MINIMUM_OVERLAP) &&
  parameterInRange(MINIMUM_PARALLAX, 0.0, ${d}) &&
  unitIntervalParameter(MINIMUM_TRACK_SURVIVAL);
state[stateOffset + REFERENCE_ROW] = MISSING_ROW;
state[stateOffset + REQUIRED_COUNT] = 0u;
state[stateOffset + INVALID_COUNT] = 0u;
state[stateOffset + ITERATION_COUNT] = 0u;
state[stateOffset + INPUT_COMPLETE] = u32(inputComplete);
state[stateOffset + MATCH_COUNT] = min(suppliedMatchCount, ${i}u);
state[stateOffset + PARAMETERS_VALID] = u32(parametersValid);
state[stateOffset + APPROXIMATION] = 0u;
`}var V=`
${N}
${I}
${S}
fn isFiniteVector(position: vec3<f32>) -> bool {
  return isFiniteValue(position.x) && isFiniteValue(position.y) && isFiniteValue(position.z);
}
fn isRigidPose(frameRow: u32) -> bool {
  let first = readRotationRow(frameRow, 0u);
  let second = readRotationRow(frameRow, 1u);
  let third = readRotationRow(frameRow, 2u);
  if (!(isFiniteVector(first) && isFiniteVector(second) && isFiniteVector(third) &&
        isFiniteVector(readTranslation(frameRow)))) {
    return false;
  }
  if (any(abs(first) > vec3<f32>(2.0)) || any(abs(second) > vec3<f32>(2.0)) ||
      any(abs(third) > vec3<f32>(2.0))) {
    return false;
  }
  const tolerance: f32 = 0.001;
  return abs(dot(first, first) - 1.0) <= tolerance &&
         abs(dot(second, second) - 1.0) <= tolerance &&
         abs(dot(third, third) - 1.0) <= tolerance &&
         abs(dot(first, second)) <= tolerance && abs(dot(first, third)) <= tolerance &&
         abs(dot(second, third)) <= tolerance &&
         abs(dot(cross(first, second), third) - 1.0) <= tolerance &&
         isFiniteVector(readCameraCenter(frameRow));
}
`,ee=`
frameRanks[frameRanksOffset + index] = MISSING_ROW;
poseValidity[poseValidityOffset + index] = u32(isRigidPose(index));
`,te=`
${N}
${P}
${I}
${L}
${S}
override FRAME_COUNT: u32;
override BUDGET: u32;
const MAXIMUM_PIXEL: f32 = ${b(D)};
`,ne=`
let frameRow = index % BUDGET;
let trackRow = index / BUDGET;
let observation = trackRow * FRAME_COUNT + frameRow;
let bearingBase = bearingsOffset + index * BEARING_WORD_COUNT;
bearings[bearingBase + 3u] = 0.0;
if (state[stateOffset + PARAMETERS_VALID] == 0u || poseValidity[poseValidityOffset + frameRow] == 0u ||
    mask[maskOffset + observation] == 0u) {
  return;
}
let positionOffset = positionsOffset + 2u * observation;
let column = positions[positionOffset];
let row = positions[positionOffset + 1u];
if (!isFiniteValue(column) || !isFiniteValue(row) ||
    abs(column) > MAXIMUM_PIXEL || abs(row) > MAXIMUM_PIXEL) {
  return;
}
let horizontal = (column - parameters[parametersOffset + PRINCIPAL_POINT_X]) /
                 parameters[parametersOffset + FOCAL_LENGTH_X];
let vertical = (row - parameters[parametersOffset + PRINCIPAL_POINT_Y]) /
               parameters[parametersOffset + FOCAL_LENGTH_Y];
// The scale cancels during normalization and avoids an overflowing squared length.
let cameraRay = vec3<f32>(horizontal, vertical, 1.0) / max(1.0, max(abs(horizontal), abs(vertical)));
let worldRay = normalize(readCameraToWorld(frameRow) * cameraRay);
bearings[bearingBase] = worldRay.x;
bearings[bearingBase + 1u] = worldRay.y;
bearings[bearingBase + 2u] = worldRay.z;
bearings[bearingBase + 3u] = 1.0;
`,re=`
${N}
${I}
${R}
${L}
${x}
override BUDGET: u32;
override FRAME_ROW: u32;
fn readBearing(firstWord: u32) -> vec3<f32> {
  return vec3<f32>(bearings[firstWord], bearings[firstWord + 1u], bearings[firstWord + 2u]);
}
`,ie=`
let referenceRow = state[stateOffset + REFERENCE_ROW];
let trackBase = bearingsOffset + index * BUDGET * BEARING_WORD_COUNT;
let currentBase = trackBase + FRAME_ROW * BEARING_WORD_COUNT;
let currentUsable = bearings[currentBase + 3u] != 0.0;
var referenceUsable = false;
var angle = 0u;
if (referenceRow != MISSING_ROW) {
  let referenceBase = trackBase + referenceRow * BEARING_WORD_COUNT;
  referenceUsable = bearings[referenceBase + 3u] != 0.0;
  if (currentUsable && referenceUsable &&
      any(readCameraCenter(FRAME_ROW) != readCameraCenter(referenceRow))) {
    let first = readBearing(referenceBase);
    let second = readBearing(currentBase);
    if (any(first != second)) {
      let radians = guardedAtan2(length(cross(first, second)), clamp(dot(first, second), -1.0, 1.0));
      angle = u32(round(radians * PARALLAX_SCALE));
    }
  }
}
trackCounts[trackCountsOffset + index] = u32(referenceUsable) |
  (u32(currentUsable) << CURRENT_COUNT_SHIFT) |
  (u32(currentUsable && referenceUsable) << SHARED_COUNT_SHIFT);
trackAngles[trackAnglesOffset + index] = angle;
`,ae=`
${N}
${P}
${R}
${I}
override FRAME_ROW: u32;
// Compare the ratio to the exact binary value recorded in the parameter buffer.
fn isTrackRatioBelow(numerator: u32, denominator: u32, thresholdBits: u32) -> bool {
  let magnitude = thresholdBits & 0x7fffffffu;
  if (numerator == 0u) {
    return magnitude != 0u;
  }
  let exponent = magnitude >> 23u;
  // Both sets use the same track slots, so the union cannot exceed 256.
  // Smaller thresholds cannot exceed the least positive ratio 1/256.
  const minimumExponent: u32 = ${127-Math.log2(256)}u;
  if (exponent < minimumExponent) {
    return false;
  }
  let shift = 150u - exponent;
  let significand = 0x800000u | (magnitude & 0x7fffffu);
  // A 24-bit significand times at most 256 fits in u32. If the scaled numerator
  // would exceed u32 it cannot be below that product.
  return numerator <= (0xffffffffu >> shift) && (numerator << shift) < denominator * significand;
}
`,oe=`
if (state[stateOffset + PARAMETERS_VALID] == 0u) {
  return;
}
state[stateOffset + ITERATION_COUNT] += 1u;
let countBits = summedCounts[summedCountsOffset];
let currentCount = (countBits >> CURRENT_COUNT_SHIFT) & COUNT_MASK;
if (currentCount == 0u) {
  state[stateOffset + INVALID_COUNT] += 1u;
  return;
}
let referenceRow = state[stateOffset + REFERENCE_ROW];
if (referenceRow != MISSING_ROW) {
  let referenceCount = countBits & COUNT_MASK;
  let sharedCount = countBits >> SHARED_COUNT_SHIFT;
  let unionCount = referenceCount + currentCount - sharedCount;
  let parallax = f32(summedAngles[summedAnglesOffset]) /
                 (PARALLAX_SCALE * f32(max(1u, sharedCount)));
  if (sharedCount > 0u && any(readCameraCenter(FRAME_ROW) != readCameraCenter(referenceRow))) {
    state[stateOffset + APPROXIMATION] = 1u;
  }
  let parallaxThreshold = bitcast<f32>(parameterWords[parameterWordsOffset + MINIMUM_PARALLAX]);
  let moved = parallax > 0.0 && parallax >= parallaxThreshold;
  let lostOverlap = isTrackRatioBelow(
    sharedCount, unionCount, parameterWords[parameterWordsOffset + MINIMUM_OVERLAP]);
  let lostTracks = isTrackRatioBelow(
    sharedCount, referenceCount, parameterWords[parameterWordsOffset + MINIMUM_TRACK_SURVIVAL]);
  if (!(moved || lostOverlap || lostTracks)) {
    return;
  }
}
frameRanks[frameRanksOffset + FRAME_ROW] = state[stateOffset + REQUIRED_COUNT];
state[stateOffset + REFERENCE_ROW] = FRAME_ROW;
state[stateOffset + REQUIRED_COUNT] += 1u;
`,se=`
${F}
override CAPACITY: u32;
`,ce=`
let frameRow = index / POSE_WORD_COUNT;
let poseWord = index % POSE_WORD_COUNT;
let rank = frameRanks[frameRanksOffset + frameRow];
if (rank < CAPACITY) {
  retainedPoses[retainedPosesOffset + rank * POSE_WORD_COUNT + poseWord] = poses[posesOffset + index];
  if (poseWord == 0u) {
    retainedIds[retainedIdsOffset + rank] = frameRow;
  }
}
`,le=`
${N}
override FRAME_COUNT: u32;
override CAPACITY: u32;
`,ue=`
var retained = false;
if (index < state[stateOffset + MATCH_COUNT]) {
  let frameRow = matchFrameRows[matchFrameRowsOffset + index];
  if (frameRow < FRAME_COUNT) {
    retained = frameRanks[frameRanksOffset + frameRow] < CAPACITY;
  }
}
matchValidity[matchValidityOffset + index] = u32(retained);
`,de=`
${N}
override CAPACITY: u32;
`,fe=`
let selectedCount = state[stateOffset + REQUIRED_COUNT];
count[countOffset] = min(selectedCount, CAPACITY);
requiredCount[requiredCountOffset] = selectedCount;
overflow[overflowOffset] = u32(selectedCount > CAPACITY);
invalidCount[invalidCountOffset] = state[stateOffset + INVALID_COUNT];
`,pe=`
${N}
override FRAME_COUNT: u32;
override BUDGET: u32;
override CAPACITY: u32;
`,me=`
let executed = state[stateOffset + ITERATION_COUNT];
let usableParameters = state[stateOffset + PARAMETERS_VALID] != 0u;
let exhausted = usableParameters && BUDGET < FRAME_COUNT;
let certified = usableParameters && !exhausted && state[stateOffset + INPUT_COMPLETE] == 1u &&
  state[stateOffset + INVALID_COUNT] == 0u && state[stateOffset + REQUIRED_COUNT] <= CAPACITY;
iterationCount[iterationCountOffset] = executed;
iterationLimitReached[iterationLimitReachedOffset] = u32(exhausted);
complete[completeOffset] = u32(certified);
approximation[approximationOffset] = state[stateOffset + APPROXIMATION];
`,H=_,U=`GPUKeyframeSelection`,W=256,G=W*3*4;function K(t,n){let{id:r,frameCount:i,trackCount:a,maximumIterations:o,capacity:s,matches:l,parameters:u,poses:d,extrinsicDirection:f,positions:m,mask:_,observationComplete:b,output:x}=n;p(r,t===n.graph,`input and output views must belong to the target graph`);let S=o*a,C=S*4,w=l?.status?.count,T=l?.status?.complete,E=l?.status?.overflow,D=l?.frameRows.length??0,{limits:O}=t.device,k=2+[b,w,T,E].filter(Boolean).length,A=o>0?7:Math.max(5,k);p(r,O.maxStorageBuffersPerShaderStage>=A,`device.maxStorageBuffersPerShaderStage must be at least ${A} for this route`);let j=Math.max(i*12,S,D),M=g(j),N=o>0?W:M;p(r,O.maxComputeWorkgroupSizeX>=N,`device.maxComputeWorkgroupSizeX must be at least ${N} for this route`),p(r,O.maxComputeInvocationsPerWorkgroup>=N,`device.maxComputeInvocationsPerWorkgroup must be at least ${N} for this route`),p(r,o===0||O.maxComputeWorkgroupStorageSize>=G,`device.maxComputeWorkgroupStorageSize must be at least ${G} bytes for track reductions`);let P=Math.ceil(j/M);p(r,P<=O.maxComputeWorkgroupsPerDimension**3,`device.maxComputeWorkgroupsPerDimension must accommodate ${P} workgroups across three axes`),e(t.device,r,`input and output storage bindings`,n.largestBindingByteLength,`use smaller views`),e(t.device,r,`keyframe scratch storage bindings`,4*Math.max(C,i,8),`reduce trackCount or maximumIterations`);let F=t.createDataView(u.buffer,{format:`uint32`,length:u.length,byteOffset:u.byteOffset}),I=t.createDataView(d.buffer,{format:`uint32`,length:d.length,byteOffset:d.byteOffset}),L=t.createDataView(x.poses.buffer,{format:`uint32`,length:x.poses.length,byteOffset:x.poses.byteOffset}),R=Number(f===`camera-to-world`),K=[];function q(e,n){K.push(y(t,{id:`${r}-${e}`,operation:U,...n}))}let J=(e,n,i)=>c(t,`${r}-${e}`,n,i),Y=J(`state`,`uint32`,8),X=J(`frame-ranks`,`uint32`,i),Z=J(`pose-validity`,`uint32`,i),Q=o>0&&v(t,{id:`${r}-dispatch`,operation:U,shapes:[[a],[S]]});if(q(`initialize`,{invocationCount:1,bindings:[H(`state`,Y,`read_write`),H(`parameterWords`,F),...b?[H(`observationComplete`,b)]:[],...w?[H(`sourceMatchCount`,w)]:[],...T?[H(`matchComplete`,T)]:[],...E?[H(`matchOverflow`,E)]:[],...Q?[Q.binding]:[]],declarations:z,body:B(!!b,!!w,!!T,!!E,D)+(Q?`${Q.armWGSL}\nif (!parametersValid) { ${Q.disarmWGSL} }`:``)}),q(`initialize-frames`,{invocationCount:i,bindings:[H(`poses`,I),H(`frameRanks`,X,`read_write`),H(`poseValidity`,Z,`read_write`)],constants:{CAMERA_TO_WORLD:R},declarations:V,body:ee}),Q){let e=Q.getGate(0),n=J(`bearings`,`float32`,C),s=J(`track-counts`,`uint32`,a),c=J(`track-angles`,`uint32`,a),l=J(`summed-counts`,`uint32`,1),d=J(`summed-angles`,`uint32`,1);q(`prepare-bearings`,{invocationCount:S,bindings:[H(`state`,Y),H(`poseValidity`,Z),H(`poses`,I),H(`positions`,m),H(`mask`,_),H(`parameters`,u),H(`bearings`,n,`read_write`)],constants:{FRAME_COUNT:i,BUDGET:o,CAMERA_TO_WORLD:R},declarations:te,body:ne,...Q.getGate(1)});for(let i=0;i<o;i++){q(`compare-${i}`,{invocationCount:a,bindings:[H(`state`,Y),H(`poses`,I),H(`bearings`,n),H(`trackCounts`,s,`read_write`),H(`trackAngles`,c,`read_write`)],constants:{BUDGET:o,FRAME_ROW:i,CAMERA_TO_WORLD:R},declarations:re,body:ie,...e});let u=[...new h({id:`${r}-reduce-counts-${i}`,input:s,output:l,operation:`sum`}).getCommandNodes(t),...new h({id:`${r}-reduce-angles-${i}`,input:c,output:d,operation:`sum`}).getCommandNodes(t)];for(let t of u)p(r,t.type===`compute`,`track reductions must declare compute nodes`),K.push({...t,condition:e.condition,resources:[...t.resources??[],...e.extraResources]});q(`select-${i}`,{invocationCount:1,bindings:[H(`state`,Y,`read_write`),H(`frameRanks`,X,`read_write`),H(`summedCounts`,l),H(`summedAngles`,d),H(`parameterWords`,F),H(`poses`,I)],constants:{FRAME_ROW:i,CAMERA_TO_WORLD:R},declarations:ae,body:oe,...e})}}q(`publish-keyframes`,{invocationCount:i*12,bindings:[H(`frameRanks`,X),H(`poses`,I),H(`retainedIds`,x.ids,`read_write`),H(`retainedPoses`,L,`read_write`)],constants:{CAPACITY:s},declarations:se,body:ce}),l&&q(`publish-matches`,{invocationCount:l.frameRows.length,bindings:[H(`state`,Y),H(`frameRanks`,X),H(`matchFrameRows`,l.frameRows),H(`matchValidity`,l.validity,`read_write`)],constants:{FRAME_COUNT:i,CAPACITY:s},declarations:le,body:ue});let{status:$}=x;return q(`publish-count`,{invocationCount:1,bindings:[H(`state`,Y),H(`count`,$.count,`read_write`),H(`requiredCount`,$.requiredCount,`read_write`),H(`overflow`,$.overflow,`read_write`),H(`invalidCount`,$.invalidCount,`read_write`)],constants:{CAPACITY:s},declarations:de,body:fe}),q(`publish-completeness`,{invocationCount:1,bindings:[H(`state`,Y),H(`iterationCount`,$.iterationCount,`read_write`),H(`iterationLimitReached`,$.iterationLimitReached,`read_write`),H(`complete`,$.complete,`read_write`),H(`approximation`,$.approximation,`read_write`)],constants:{FRAME_COUNT:i,BUDGET:o,CAPACITY:s},declarations:pe,body:me}),K}var q=[`count`,`requiredCount`,`overflow`,`invalidCount`,`iterationCount`,`iterationLimitReached`,`complete`,`approximation`],J=class{id;estimatedCommandNodeCount;plan;constructor(e){this.plan=Y(e),this.id=this.plan.id,this.estimatedCommandNodeCount=this.plan.estimatedCommandNodeCount}getCommandNodes(e){return K(e,this.plan)}};function Y(e){let o=u(e,[`id`,`frameCount`,`trackCount`,`maximumIterations`,`spatialContext`,`poses`,`extrinsicDirection`,`positions`,`mask`,`observationStatus`,`matches`,`parameters`,`output`]),{id:c=`keyframe-selection`,frameCount:h,trackCount:g,poses:_,positions:v,mask:y,parameters:b}=o,{extrinsicDirection:x=`world-to-camera`}=o;p(c,x===`world-to-camera`||x===`camera-to-world`,`extrinsicDirection must be world-to-camera or camera-to-world`),n(c,`frameCount`,h,1,64),n(c,`trackCount`,g,1,256);let S=o.maximumIterations??h;n(c,`maximumIterations`,S,0,h);let C=f(`${c} spatialContext`,o.spatialContext??{coordinateSpace:`planar`,metric:`none`},{coordinateSpaces:[`planar`],metrics:[`none`]});p(c,C.frame===void 0&&C.datum===void 0,`spatialContext must describe camera pixels without a frame or datum`);let w={},T={};function D(e,n,i,a,o){r(i,[a],`${c} ${n}`,c),t(c,n,i,o),p(c,(i.buffer.usage&s.STORAGE)!==0,`${n} buffer usage must include Buffer.STORAGE`),e[n]=i}D(w,`parameters`,b,`float32`,7);let O=b.buffer.graph;D(w,`poses`,_,`float32`,h*12),D(w,`positions`,v,`float32`,g*h*2),D(w,`mask`,y,`uint32`,g*h);let k=o.observationStatus&&u(o.observationStatus,[`complete`]).complete;k!==void 0&&D(w,`observationStatus.complete`,k,`uint32`,1),p(c,!!o.output,`output must supply ids, poses and status`);let A=u(o.output,[`ids`,`poses`,`matches`,`status`]),j=A.ids?.length;n(c,`output.ids length`,j,1,h),D(T,`output.ids`,A.ids,`uint32`,j),D(T,`output.poses`,A.poses,`float32`,j*12),p(c,!!A.status,`output.status must supply ${q.join(`, `)}`);let M=d(c,A.status,q);for(let e of q)D(T,`output.status.${e}`,M[e],`uint32`,1);p(c,!!o.matches==!!A.matches,`matches and output.matches must be supplied together`);let N;if(o.matches&&A.matches){let e=u(o.matches,[`frameRows`,`status`]),t=e.status&&u(e.status,[`count`,`complete`,`overflow`]),r=e.frameRows?.length;n(c,`matches.frameRows length`,r,1,E),D(w,`matches.frameRows`,e.frameRows,`uint32`,r);for(let e of[`count`,`complete`,`overflow`]){let n=t?.[e];n!==void 0&&D(w,`matches.status.${e}`,n,`uint32`,1)}let{validity:i}=u(A.matches,[`validity`]);D(T,`output.matches.validity`,i,`uint32`,r),N={frameRows:e.frameRows,status:t,validity:i}}a(c,T,w),m(c,T,{strictAlignedBindings:!0});let P=0;for(let[e,t]of[...Object.entries(w),...Object.entries(T)])p(c,t.buffer.graph===O,`${e} must belong to the parameters graph`),P=Math.max(P,(t.length+l(t))*4);let F=5+Number(S>0)+Number(!!N)+S*8;return i(c,F),{id:c,graph:O,frameCount:h,trackCount:g,maximumIterations:S,parameters:b,poses:_,extrinsicDirection:x,positions:v,mask:y,observationComplete:k,matches:N,capacity:j,largestBindingByteLength:P,estimatedCommandNodeCount:F,output:{ids:A.ids,poses:A.poses,status:M}}}var X={focalLengthX:8,focalLengthY:12,principalPointX:20,principalPointY:24},Z=.11,Q=.78,$=C({parameters:T,createInputs({world:e}){let t=[[0,0],[3,1],[-3,2],[1,-3],[2,3]],n=[4,4,4,4,2,2,5,5],r=[!1,!1,!0,!0,!1,!1,!1,!0],i=n.length,a=t.length,o=Q/(i-1),s=t=>e.width*(Z+o*t),c=Float32Array.from(n.flatMap((e,t)=>{let n=Number(t>=3);return r[t]?[0,1,0,0,-1,0,0,n,0,0,1,0]:[1,0,0,-n,0,1,0,0,0,0,1,0]})),l=[],u=new Uint32Array(i*a);return{frameCount:i,trackCount:a,poses:c,mask:u,positions:Float32Array.from(t.flatMap(([e,t],a)=>n.flatMap((n,o)=>{if(a>=n)return[NaN,NaN];u[a*i+o]=1,l.push(s(o),.54+.075*a);let c=e-Number(o>=3),d=r[o]?t:c,f=r[o]?-c:t;return[X.principalPointX+X.focalLengthX*d/4,X.principalPointY+X.focalLengthY*f/4]}))),trackDots:Float32Array.from(l),frameDots:Float32Array.from(n.flatMap((e,t)=>[s(t),.39])),frameRows:Uint32Array.from(n,(e,t)=>t),frameSpacing:o}},build(e,t){let{frameCount:n,trackCount:r}=t,i=t=>e.allocate(t,`uint32`,1).view,a=e.allocate(`thresholds`,`float32`,7),o=e.upload(`input-complete`,`uint32`,Uint32Array.of(1)),s=e.allocate(`frame-validity`,`uint32`,n);return e.graph.add(new J({frameCount:n,trackCount:r,poses:e.upload(`poses`,`float32`,t.poses).view,positions:e.upload(`observations`,`float32`,t.positions).view,mask:e.upload(`observation-mask`,`uint32`,t.mask).view,parameters:a.view,observationStatus:{complete:o.view},matches:{frameRows:e.upload(`match-frame-rows`,`uint32`,t.frameRows).view,status:{complete:o.view}},output:{ids:e.allocate(`keyframe-ids`,`uint32`,n).view,poses:e.allocate(`keyframe-poses`,`float32`,n*12).view,matches:{validity:s.view},status:{count:i(`count`),requiredCount:i(`required-count`),overflow:i(`overflow`),invalidCount:i(`invalid-count`),iterationCount:i(`iteration-count`),iterationLimitReached:i(`iteration-limit-reached`),complete:i(`complete`),approximation:i(`approximation`)}}})),{outputs:{frames:e.upload(`frame-timeline`,`float32x2`,t.frameDots),tracks:e.upload(`track-timeline`,`float32x2`,t.trackDots),retained:s},update:e=>a.write(j({...X,minimumOverlap:e.minimumOverlap,minimumParallax:e.minimumParallax,minimumTrackSurvival:e.minimumTrackSurvival}))}},interaction:w(T,{kind:`pad`,hint:`adjust selection thresholds`,x:`minimumParallax`,y:`minimumTrackSurvival`,decorate:(e,t)=>({glyphs:[{shape:`crosshair`,at:[t.x,t.y]}]})}),draw:({inputs:e,outputs:t,theme:n})=>[{layer:`dots`,context:!0,positions:t.tracks,radius:3.4},{layer:`dots`,context:!0,positions:t.frames,radius:4.5},{layer:`chart`,kind:`bars`,values:t.retained,range:[0,1],rectangle:[Z-e.frameSpacing/2,.16,.89+e.frameSpacing/2,.34],color:[...n.categories[0],1]}],caption:`Each column is a frame. Dots show visible tracks and bars mark retained keyframes.`});export{$ as default};