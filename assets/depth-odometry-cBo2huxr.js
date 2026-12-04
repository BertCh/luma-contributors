import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{C as t,N as n,P as r,_ as i,j as a,v as o,w as s,x as c}from"./gpu-contributor-utils-OuVhDNj4.js";import{b as l}from"./spatial-context-DmS4L1rK.js";import{d as u,n as d,r as f}from"./construction-snapshot-DoJVhTks.js";import{a as p,i as m}from"./graph-chunk-dispatch-DLy3DHz3.js";import{d as h,s as g}from"./wgsl-kernel-nodes-fscJqtt3.js";import{n as _,t as v}from"./horn-rotation-wgsl-BwprmZuP.js";import{n as y}from"./symmetric-eigen-wgsl-BFMWUdez.js";import{l as b,p as x,r as S}from"./wgsl-common-BKrfDSni.js";import{n as C}from"./define-run-CmSjKmXo.js";import{a as w}from"./pointer-overlay-BrluZLp7.js";import{js as T}from"./entry-preview-BpX85BBF.js";var E=`depth-odometry`,D=4096,O=4096,k=1e8,A=1e-4,j=1e-6,M=1e-5/(2*Math.SQRT2),ee=1e-16,N=.001;function P(e){let t=new Float32Array(9);for(let[n,r]of[`first`,`second`].entries())for(let[i,a]of[`focalLengthX`,`focalLengthY`,`principalPointX`,`principalPointY`].entries()){let o=e[r]?.[a];c(E,`${r}.${a}`,o,i<2?Math.fround(A):-1e8,k),t[4*n+i]=o}let n=e.inlierRadius??.05;return c(E,`inlierRadius`,n,Math.fround(j),k),t[8]=n,t}var F=0xe8d4a51000,I=x+`
fn finiteVector(value: vec3f) -> bool {
  return isFiniteValue(value.x) && isFiniteValue(value.y) && isFiniteValue(value.z);
}
`,L=`
struct MatchMoment {
  count: f32,
  firstMean: vec3f,
  secondMean: vec3f,
  crossCovariance: mat3x3f,
}
`;function R(e){return L+`
fn readMoment(row: u32) -> MatchMoment {
  let base = ${e}Offset + row * 16u;
  return MatchMoment(
    ${e}[base],
    vec3f(${e}[base + 1u], ${e}[base + 2u], ${e}[base + 3u]),
    vec3f(${e}[base + 4u], ${e}[base + 5u], ${e}[base + 6u]),
    mat3x3f(
      vec3f(${e}[base + 7u], ${e}[base + 8u], ${e}[base + 9u]),
      vec3f(${e}[base + 10u], ${e}[base + 11u], ${e}[base + 12u]),
      vec3f(${e}[base + 13u], ${e}[base + 14u], ${e}[base + 15u])
    )
  );
}
`}var z=`
fn writeMoment(row: u32, moment: MatchMoment) {
  let base = momentOutputOffset + row * 16u;
  momentOutput[base] = moment.count;
  for (var axis = 0u; axis < 3u; axis++) {
    momentOutput[base + 1u + axis] = moment.firstMean[axis];
    momentOutput[base + 4u + axis] = moment.secondMean[axis];
    for (var component = 0u; component < 3u; component++) {
      momentOutput[base + 7u + 3u * axis + component] = moment.crossCovariance[axis][component];
    }
  }
}
`,B=I;function V(e,t,n,r,i){return`
let base = liftedOffset + index * 4u;
lifted[base + 3u] = 0.0;
if (index >= matchHeader[matchHeaderOffset]) { return; }
let pointRow = pointRows[pointRowsOffset + index];
if (pointRow >= ${n}u) { return; }
let coordinateBase = coordinatesOffset + pointRow * 2u;
let pixel = vec2f(coordinates[coordinateBase], coordinates[coordinateBase + 1u]);
if (!isFiniteValue(pixel.x) || !isFiniteValue(pixel.y)) { return; }
let lowerPixel = floor(pixel);
let nearest = lowerPixel + select(vec2f(0.0), vec2f(1.0), pixel - lowerPixel >= vec2f(0.5));
if (any(nearest < vec2f(0.0)) || any(nearest >= vec2f(${e}.0, ${t}.0))) { return; }
let depthIndex = u32(nearest.y) * ${e}u + u32(nearest.x);
${i?`if (depthMask[depthMaskOffset + depthIndex] == 0u) { return; }`:``}
let depth = depthValues[depthValuesOffset + depthIndex];
if (!isFiniteValue(depth) || depth <= 0.0 || depth > ${k}.0) { return; }
let cameraBase = parametersOffset + ${r}u;
let focalLength = vec2f(parameters[cameraBase], parameters[cameraBase + 1u]);
let principalPoint = vec2f(parameters[cameraBase + 2u], parameters[cameraBase + 3u]);
if (!finiteVector(vec3f(focalLength, principalPoint.x)) || !isFiniteValue(principalPoint.y) ||
    any(focalLength < vec2f(${A})) ||
    any(focalLength > vec2f(${k}.0)) ||
    any(abs(principalPoint) > vec2f(${k}.0))) { return; }
let point = vec3f(((pixel - principalPoint) / focalLength) * depth, depth);
if (!finiteVector(point) || any(abs(point) > vec3f(${k}.0))) { return; }
lifted[base] = point.x;
lifted[base + 1u] = point.y;
lifted[base + 2u] = point.z;
lifted[base + 3u] = 1.0;
`}var H=`
struct CameraPose {
  rotation: mat3x3f,
  translation: vec3f,
}
`,U=`
fn isRigid(pose: CameraPose) -> bool {
  if (!finiteVector(pose.translation) || any(abs(pose.translation) > vec3f(${F}.0))) {
    return false;
  }
  let rotation = pose.rotation;
  if (!finiteVector(rotation[0]) || !finiteVector(rotation[1]) || !finiteVector(rotation[2]) ||
      any(abs(rotation[0]) > vec3f(2.0)) || any(abs(rotation[1]) > vec3f(2.0)) ||
      any(abs(rotation[2]) > vec3f(2.0))) { return false; }
  let gram = transpose(rotation) * rotation;
  let tolerance = vec3f(${N});
  return all(abs(gram[0] - vec3f(1.0, 0.0, 0.0)) <= tolerance) &&
    all(abs(gram[1] - vec3f(0.0, 1.0, 0.0)) <= tolerance) &&
    all(abs(gram[2] - vec3f(0.0, 0.0, 1.0)) <= tolerance) &&
    determinant(rotation) > 0.0;
}
`,W=`
fn refineRotation(rotation: mat3x3f) -> mat3x3f {
  let tripleIdentity = mat3x3f(vec3f(3.0, 0.0, 0.0), vec3f(0.0, 3.0, 0.0), vec3f(0.0, 0.0, 3.0));
  return 0.5 * rotation * (tripleIdentity - transpose(rotation) * rotation);
}

fn projectRotation(rotation: mat3x3f) -> mat3x3f {
  // Two polar refinements reduce the accepted Gram error to float32 roundoff.
  return refineRotation(refineRotation(rotation));
}
`;function G(e,t){let n=e=>`${t}[base + ${e}u]`;return`
fn ${e}() -> CameraPose {
  let base = ${t}Offset;
  return CameraPose(
    mat3x3f(
      vec3f(${n(0)}, ${n(4)}, ${n(8)}),
      vec3f(${n(1)}, ${n(5)}, ${n(9)}),
      vec3f(${n(2)}, ${n(6)}, ${n(10)})
    ),
    vec3f(${n(3)}, ${n(7)}, ${n(11)})
  );
}
`}function K(e,t){return`
fn ${e}(pose: CameraPose, usable: bool) {
  for (var row = 0u; row < 3u; row++) {
    let base = ${t}Offset + 4u * row;
    for (var column = 0u; column < 3u; column++) {
      ${t}[base + column] = select(getNaN(), pose.rotation[column][row], usable);
    }
    ${t}[base + 3u] = select(getNaN(), pose.translation[row], usable);
  }
}
`}function te(e){return L+z+(e?H+I+G(`readFit`,`fit`):``)}function ne(e){return`
var moment: MatchMoment;
let firstBase = firstLiftedOffset + 4u * index;
let secondBase = secondLiftedOffset + 4u * index;
if (firstLifted[firstBase + 3u] == 1.0 && secondLifted[secondBase + 3u] == 1.0) {
  let firstPoint = vec3f(firstLifted[firstBase], firstLifted[firstBase + 1u], firstLifted[firstBase + 2u]);
  let secondPoint = vec3f(secondLifted[secondBase], secondLifted[secondBase + 1u], secondLifted[secondBase + 2u]);
  ${e?`
  var accepted = false;
  let radius = parameters[parametersOffset + 8u];
  if (fit[fitOffset + 12u] == 1.0 && isFiniteValue(radius) &&
      radius >= ${j} && radius <= ${k}.0) {
    let pose = readFit();
    let residual = pose.rotation * firstPoint + pose.translation - secondPoint;
    accepted = dot(residual, residual) <= radius * radius;
  }
  `:`let accepted = true;`}
  if (accepted) {
    moment.count = 1.0;
    moment.firstMean = firstPoint;
    moment.secondMean = secondPoint;
  }
}
writeMoment(index, moment);
`}function re(e){return`
let left = readMoment(index * 2u);
var merged = left;
if (index * 2u + 1u < ${e}u) {
  let right = readMoment(index * 2u + 1u);
  if (left.count == 0.0) {
    merged = right;
  } else if (right.count > 0.0) {
    let total = left.count + right.count;
    let fraction = right.count / total;
    let firstDelta = right.firstMean - left.firstMean;
    let secondDelta = right.secondMean - left.secondMean;
    // Parallel-axis cross term. Column j is source delta times second-camera delta j.
    let crossTerm = mat3x3f(firstDelta * secondDelta.x, firstDelta * secondDelta.y, firstDelta * secondDelta.z);
    merged = MatchMoment(
      total,
      left.firstMean + fraction * firstDelta,
      left.secondMean + fraction * secondDelta,
      left.crossCovariance + right.crossCovariance + (left.count * fraction) * crossTerm
    );
  }
}
writeMoment(index, merged);
`}var q=`
fn normalizedCovariance(covariance: mat3x3f, count: f32) -> mat3x3f {
  // Scale only for safe evaluation of the norm. This factor cancels in the normalized result.
  let magnitudes = max(abs(covariance[0]), max(abs(covariance[1]), abs(covariance[2])));
  let scale = max(magnitudes.x, max(magnitudes.y, magnitudes.z));
  // The Frobenius norm is at most three times the largest entry magnitude.
  let minimumNorm = count * ${ee};
  if (!(scale >= minimumNorm / 3.0) || !isFiniteValue(scale)) { return mat3x3f(); }
  let scaled = mat3x3f(covariance[0] / scale, covariance[1] / scale, covariance[2] / scale);
  let norm = sqrt(dot(scaled[0], scaled[0]) + dot(scaled[1], scaled[1]) + dot(scaled[2], scaled[2]));
  if (!(scale * norm >= minimumNorm)) { return mat3x3f(); }
  return scaled * (1.0 / norm);
}

fn hasVolume(covariance: mat3x3f) -> bool {
  let volume = determinant(covariance);
  return isFiniteValue(volume) && abs(volume) > ${M};
}
`,ie=I+S+H+U+q+y(4)+R(`momentInput`)+K(`writeFit`,`fit`),ae=`
let moment = readMoment(0u);
fit[fitOffset + 12u] = 0.0;
fit[fitOffset + 13u] = moment.count;
if (moment.count < 4.0) { return; }
let covariance = normalizedCovariance(moment.crossCovariance, moment.count);
if (!hasVolume(covariance)) { return; }
${v}
if (decomposition.status != 0u) { return; }
let largest = decomposition.values[3];
let runnerUp = decomposition.values[2];
if (!(largest - runnerUp > abs(largest) * 1e-6)) { return; }
${_}
let pose = CameraPose(deltaRotation, moment.secondMean - deltaRotation * moment.firstMean);
if (!isRigid(pose)) { return; }
writeFit(pose, true);
fit[fitOffset + 12u] = 1.0;
`,oe=I+S+H+q+R(`momentInput`)+G(`readFit`,`fit`)+K(`writeRelative`,`relativeTransform`),se=`
let moment = readMoment(0u);
let usable = fit[fitOffset + 12u] == 1.0 && moment.count >= 4.0 &&
  hasVolume(normalizedCovariance(moment.crossCovariance, moment.count));
var pose: CameraPose;
if (usable) { pose = readFit(); }
writeRelative(pose, usable);
relativeValidity[relativeValidityOffset] = u32(usable);
inlierCount[inlierCountOffset] = select(0u, u32(moment.count), usable);
`;function ce(e){return I+S+H+U+W+G(`readRelative`,`relativeTransform`)+K(`writePath`,`pathTransform`)+(e?G(`readPrevious`,`previousTransform`):``)}function le(e,t){return`
var usable = relativeValidity[relativeValidityOffset] != 0u;
var result: CameraPose;
if (usable) {
  let relative = readRelative();
  ${e?`
  usable = previousValidity[previousValidityOffset] != 0u;
  if (usable) {
    let previous = readPrevious();
    usable = isRigid(previous);
    if (usable) {
      let previousRotation = projectRotation(previous.rotation);
      result = CameraPose(
        relative.rotation * previousRotation,
        relative.rotation * previous.translation + relative.translation
      );
    }
  }
  `:`result = relative;`}
  if (usable) {
    result.rotation = projectRotation(result.rotation);
    usable = isRigid(result);
  }
}
writePath(result, usable);
pathValidity[pathValidityOffset] = u32(usable);
${t?``:`complete[completeOffset] = u32(usable);`}
`}var ue=I+S+H+U+W+b+G(`readPath`,`pathTransform`)+G(`readKnown`,`knownTransform`),de=`
var usable = pathValidity[pathValidityOffset] != 0u;
var distance = getNaN();
var angle = getNaN();
if (usable) {
  let known = readKnown();
  usable = isRigid(known);
  if (usable) {
    let estimated = readPath();
    let knownRotation = projectRotation(known.rotation);
    let estimatedCenter = -(transpose(estimated.rotation) * estimated.translation);
    let knownCenter = -(transpose(knownRotation) * known.translation);
    distance = length(estimatedCenter - knownCenter);
    let difference = transpose(knownRotation) * estimated.rotation;
    let cosine = clamp(0.5 * (difference[0][0] + difference[1][1] + difference[2][2] - 1.0), -1.0, 1.0);
    let sine = clamp(0.5 * length(vec3f(
      difference[1][2] - difference[2][1],
      difference[2][0] - difference[0][2],
      difference[0][1] - difference[1][0]
    )), 0.0, 1.0);
    angle = guardedAtan2(sine, cosine);
  }
}
driftValues[driftValuesOffset] = distance;
driftValues[driftValuesOffset + 1u] = angle;
driftValidity[driftValidityOffset] = u32(usable);
complete[completeOffset] = u32(usable);
`,J=h;function fe(e,t){let{id:n,first:r,second:i,leftRows:a,rightRows:o,matchEvidence:s,previousPose:c,knownPose:l,parameters:d,levelRows:f,output:p}=t,m=[];function h(t,r){m.push(g(e,{...r,id:`${n}-${t}`,operation:`GPUDepthOdometry`}))}let _=f[0],v=u(e,`${n}-match-header`,`uint32`,2),y=u(e,`${n}-first-lifted`,`float32`,_*4),b=u(e,`${n}-second-lifted`,`float32`,_*4),x=f.map((t,r)=>u(e,`${n}-moment-level-${r}`,`float32`,t*16)),S=x[x.length-1],C=u(e,`${n}-initial-fit`,`float32`,14),w=u(e,`${n}-refined-fit`,`float32`,14),T=[[`requiredCount`,s.requiredCount,`requiredCount[requiredCountOffset] != suppliedCount`],[`overflow`,s.overflow,`overflow[overflowOffset] != 0u`],[`complete`,s.complete,`complete[completeOffset] == 0u`],[`candidateOverflow`,s.candidateOverflow,`candidateOverflow[candidateOverflowOffset] != 0u`]],E=[J(`matchCount`,s.count)],D=[`suppliedCount > ${_}u`];for(let[e,t,n]of T)t!==void 0&&(E.push(J(e,t)),D.push(n));h(`check-match-count`,{bindings:[...E,J(`matchHeader`,v,`read_write`)],invocationCount:1,body:`
let suppliedCount = matchCount[matchCountOffset];
let incomplete = ${D.join(` || `)};
matchHeader[matchHeaderOffset] = select(suppliedCount, 0u, incomplete);
matchHeader[matchHeaderOffset + 1u] = select(0u, 1u, incomplete);
`});for(let[e,t,n,s,c]of[[`first`,r,a,y,0],[`second`,i,o,b,4]])h(`lift-${e}`,{bindings:[J(`matchHeader`,v),J(`pointRows`,n),J(`coordinates`,t.coordinates),J(`depthValues`,t.values),...t.validity?[J(`depthMask`,t.validity)]:[],J(`parameters`,d),J(`lifted`,s,`read_write`)],invocationCount:_,declarations:B,body:V(t.width,t.height,t.pointCount,c,!!t.validity)});function O(e,t){h(`${e}-leaves`,{bindings:[J(`firstLifted`,y),J(`secondLifted`,b),...t?[J(`fit`,t),J(`parameters`,d)]:[],J(`momentOutput`,x[0],`read_write`)],invocationCount:_,declarations:te(!!t),body:ne(!!t)});for(let t=1;t<x.length;t++)h(`${e}-merge-${t}`,{bindings:[J(`momentInput`,x[t-1]),J(`momentOutput`,x[t],`read_write`)],invocationCount:f[t],declarations:R(`momentInput`)+z,body:re(f[t-1])})}function k(e,t){h(`${e}-fit`,{bindings:[J(`momentInput`,S),J(`fit`,t,`read_write`)],invocationCount:1,declarations:ie,body:ae})}return O(`initial`),k(`initial`,C),O(`refinement`,C),k(`refinement`,w),O(`final-support`,w),h(`publish-relative`,{bindings:[J(`momentInput`,S),J(`fit`,w),J(`relativeTransform`,p.relativeTransform,`read_write`),J(`relativeValidity`,p.validity,`read_write`),J(`inlierCount`,p.inlierCount,`read_write`)],invocationCount:1,declarations:oe,body:se}),h(`publish-path`,{bindings:[J(`relativeTransform`,p.relativeTransform),J(`relativeValidity`,p.validity),...c?[J(`previousTransform`,c.transform),J(`previousValidity`,c.validity)]:[],J(`pathTransform`,p.path.transform,`read_write`),J(`pathValidity`,p.path.validity,`read_write`),...p.drift?[]:[J(`complete`,p.status.complete,`read_write`)]],invocationCount:1,declarations:ce(!!c),body:le(!!c,!!p.drift)}),l&&p.drift&&h(`publish-drift`,{bindings:[J(`pathTransform`,p.path.transform),J(`pathValidity`,p.path.validity),J(`knownTransform`,l),J(`driftValues`,p.drift.values,`read_write`),J(`driftValidity`,p.drift.validity,`read_write`),J(`complete`,p.status.complete,`read_write`)],invocationCount:1,declarations:ue,body:de}),h(`publish-diagnostics`,{bindings:[J(`matchHeader`,v),J(`initialFit`,C),J(`relativeValidity`,p.validity),J(`invalidCount`,p.status.invalidCount,`read_write`),J(`inputIncomplete`,p.status.inputIncomplete,`read_write`),J(`approximation`,p.status.approximation,`read_write`)],invocationCount:1,body:`
invalidCount[invalidCountOffset] = matchHeader[matchHeaderOffset] - u32(initialFit[initialFitOffset + 13u]);
inputIncomplete[inputIncompleteOffset] = matchHeader[matchHeaderOffset + 1u];
approximation[approximationOffset] = relativeValidity[relativeValidityOffset];
`}),m}var pe=class{id;estimatedCommandNodeCount;plan;constructor(e){this.plan=ge(e),this.id=this.plan.id,this.estimatedCommandNodeCount=this.plan.estimatedCommandNodeCount}getCommandNodes(n){let{id:r,inputs:i,outputs:a,levelRows:o}=this.plan;return e(r,n.device.type===`webgpu`,`graph.device must support WebGPU`),p(n,r,{...i,...a}),t(n.device,r,`match moment scratch`,o[0]*16*Float32Array.BYTES_PER_ELEMENT,`reduce matches capacity`),fe(n,this.plan)}},Y=[`count`,`requiredCount`,`overflow`,`complete`,`candidateOverflow`],X=[`complete`,`invalidCount`,`inputIncomplete`,`approximation`];function Z(e,t,r,i,o){return n(e,t,r,o),a(r,[i],{id:e,contributor:`GPUDepthOdometry`},t),r}function me(t,n,r){e(t,!!r,`${n} must supply grid, coordinates and depth`);let{grid:a,coordinates:o,depth:s}=d(r,[`grid`,`coordinates`,`depth`]);e(t,!!a,`${n}.grid must supply width and height`);let{width:c,height:l}=d(a,[`width`,`height`]);i(t,`${n}.grid.width`,c,1,O),i(t,`${n}.grid.height`,l,1,O);let u=(o?.length??0)/2;i(t,`${n}.coordinates point count (two words per point)`,u,1,D),Z(t,`${n}.coordinates`,o,`float32`,u*2),e(t,!!s,`${n}.depth must be a float32 buffer band`);let{format:f,storage:p,validity:m,scale:h,offset:g,noDataValue:_}=d(s,[`format`,`storage`,`validity`,`scale`,`offset`,`noDataValue`]);e(t,f===`float32`&&p?.kind===`buffer`,`${n}.depth must be a float32 buffer band`),e(t,(h===void 0||h===1)&&(g===void 0||g===0),`${n}.depth.scale and offset must be identity (1 and 0)`),e(t,_===void 0,`${n}.depth.noDataValue must be undefined and missing depth must use validity`);let v=Z(t,`${n}.depth.storage.values`,p.values,`float32`,c*l);return m!==void 0&&Z(t,`${n}.depth.validity`,m,`uint32`,c*l),{width:c,height:l,pointCount:u,coordinates:o,values:v,validity:m}}function he(t,n,r){e(t,!!r,`${n} must supply transform and validity`);let{transform:i,validity:a}=d(r,[`transform`,`validity`]);return Z(t,`${n}.transform`,i,`float32`,12),Z(t,`${n}.validity`,a,`uint32`,1),{transform:i,validity:a}}function ge(t){let{id:n=E,first:a,second:c,matches:u,parameters:p,previousPose:h,knownPose:g,spatialContext:_,output:v}=d(t,[`id`,`first`,`second`,`matches`,`parameters`,`previousPose`,`knownPose`,`spatialContext`,`output`]),y=l(`${n} spatialContext`,_,{coordinateSpaces:[`planar`],metrics:[`native`]});e(n,!y.frame&&!y.datum,`spatialContext must describe a local camera with no projected frame or datum`);let b=me(n,`first`,a),x=me(n,`second`,c);e(n,!!u,`matches must supply leftRows, rightRows and status.count`);let{leftRows:S,rightRows:C,status:w}=d(u,[`leftRows`,`rightRows`,`status`]),T=S?.length??0;i(n,`matches.leftRows length`,T,1,D),Z(n,`matches.leftRows`,S,`uint32`,T),Z(n,`matches.rightRows`,C,`uint32`,T),e(n,!!w,`matches.status must supply count`);let O=d(w,Y);Z(n,`matches.status.count`,O.count,`uint32`,1);for(let e of Y.slice(1)){let t=O[e];t!==void 0&&Z(n,`matches.status.${e}`,t,`uint32`,1)}Z(n,`parameters`,p,`float32`,9);let k=h===void 0?void 0:he(n,`previousPose`,h);e(n,!!v,`output must supply relativeTransform, validity, inlierCount, path and status`);let{relativeTransform:A,validity:j,inlierCount:M,path:ee,drift:N,status:P}=d(v,[`relativeTransform`,`validity`,`inlierCount`,`path`,`drift`,`status`]);Z(n,`output.relativeTransform`,A,`float32`,12),Z(n,`output.validity`,j,`uint32`,1),Z(n,`output.inlierCount`,M,`uint32`,1);let F=he(n,`output.path`,ee);e(n,!!P,`output.status must supply complete, invalidCount, inputIncomplete and approximation`);let I=f(n,P,X);for(let e of X)Z(n,`output.status.${e}`,I[e],`uint32`,1);e(n,N!==void 0==(g!==void 0),`knownPose and output.drift must be supplied together`);let L;g!==void 0&&N!==void 0&&(e(n,!!N,`output.drift must supply values and validity`),L=d(N,[`values`,`validity`]),Z(n,`knownPose`,g,`float32`,12),Z(n,`output.drift.values`,L.values,`float32`,2),Z(n,`output.drift.validity`,L.validity,`uint32`,1));let R={"first.coordinates":b.coordinates,"first.depth.values":b.values,"first.depth.validity":b.validity,"second.coordinates":x.coordinates,"second.depth.values":x.values,"second.depth.validity":x.validity,"matches.leftRows":S,"matches.rightRows":C,"matches.status.count":O.count,"matches.status.requiredCount":O.requiredCount,"matches.status.overflow":O.overflow,"matches.status.complete":O.complete,"matches.status.candidateOverflow":O.candidateOverflow,parameters:p,"previousPose.transform":k?.transform,"previousPose.validity":k?.validity,knownPose:g},z={"output.path.transform":F.transform,"output.path.validity":F.validity},B={"output.drift.values":L?.values,"output.drift.validity":L?.validity},V={"output.status.invalidCount":I.invalidCount,"output.status.inputIncomplete":I.inputIncomplete,"output.status.approximation":I.approximation},H={"output.status.complete":I.complete},U={"output.relativeTransform":A,"output.validity":j,"output.inlierCount":M,...z,...B,...V,...H};s(n,U,R),m(n,U,{separateDispatches:!0}),m(n,{"output.relativeTransform":A,"output.validity":j,"output.inlierCount":M}),m(n,V);let W=L?z:{...z,...H};if(m(n,W),r(n,W,{"output.relativeTransform":A,"output.validity":j}),L){let e={...B,...H};m(n,e),r(n,e,z)}r(n,V,{"output.validity":j});let G=[T];for(;G[G.length-1]>1;)G.push(Math.ceil(G[G.length-1]/2));let K=8+3*G.length+Number(!!L);return o(n,K),{id:n,first:b,second:x,leftRows:S,rightRows:C,matchEvidence:O,parameters:p,previousPose:k,knownPose:g,inputs:R,outputs:U,levelRows:G,estimatedCommandNodeCount:K,output:{relativeTransform:A,validity:j,inlierCount:M,path:F,drift:L,status:I}}}var Q={width:64,height:60},_e={focalLengthX:32,focalLengthY:40,principalPointX:31.25,principalPointY:30.25},ve={focalLengthX:44,focalLengthY:36,principalPointX:30.75,principalPointY:32.25},ye=[0,-1,0,.5,1,0,0,-.25,0,0,1,.5],be=[1,0,0,0,0,1,0,0,0,0,1,0];function xe(e,t){let n=new Float32Array(2*e.length),r=new Float32Array(Q.width*Q.height),i=new Uint32Array(r.length);return e.forEach(([e,a,o],s)=>{n[2*s]=t.principalPointX+t.focalLengthX*e/o,n[2*s+1]=t.principalPointY+t.focalLengthY*a/o;let c=Math.round(n[2*s+1])*Q.width+Math.round(n[2*s]);r[c]=o,i[c]=1}),{coordinates:n,depth:r,validity:i}}function Se(e){let t=[];for(let e of[-1,1])for(let n of[-.75,.75])for(let r of[4,6])t.push([e,n,r]);t.push([0,0,5],[0,0,5],[0,1.75,7]);let n=t.map(([e,t,n],r)=>[.5-t+(r===8?.24:+(r===9)),e-.25,n+.5]),r=xe(t,_e),i=xe(n.reverse(),ve),a=t.length,o=Math.round(r.coordinates[2*(a-1)]),s=Math.round(r.coordinates[2*(a-1)+1]);return r.validity[s*Q.width+o]=0,{first:r,second:i,count:a,world:e}}function $(e,t,n){let r=.48*Math.min(t.width,t.height),i=(n,i)=>[.35*t.width+r*(e[0]*(n-e[3])+e[4]*(i-e[7])-e[8]*e[11]),.65*t.height-r*(e[1]*(n-e[3])+e[5]*(i-e[7])-e[9]*e[11])],a=i(0,0),o=i(-n,-n),s=i(n,-n),c=i(0,n);return Float32Array.of(...o,...s,...s,...c,...c,...o,...a,...i(n,0))}var Ce=C({parameters:T,createInputs:({world:e})=>Se(e),build(e,t){let n=t=>e.allocate(t,`uint32`,1).view,r=n=>({grid:Q,coordinates:e.upload(`${n}-coordinates`,`float32`,t[n].coordinates).view,depth:{id:`${n}-depth`,format:`float32`,storage:{kind:`buffer`,values:e.upload(`${n}-depth`,`float32`,t[n].depth).view},validity:e.upload(`${n}-depth-mask`,`uint32`,t[n].validity).view}}),i=e.allocate(`parameters`,`float32`,9),a=e.allocate(`path`,`float32`,12),o=e.allocate(`path-validity`,`uint32`,1),s=e.allocate(`inlier-count`,`uint32`,1),c=e.allocate(`drift`,`float32`,2),l=Uint32Array.from({length:t.count},(e,t)=>t),u=Uint32Array.from(l,e=>t.count-1-e);return e.graph.add(new pe({first:r(`first`),second:r(`second`),matches:{leftRows:e.upload(`left-rows`,`uint32`,l).view,rightRows:e.upload(`right-rows`,`uint32`,u).view,status:{count:e.upload(`match-count`,`uint32`,Uint32Array.of(t.count)).view}},parameters:i.view,knownPose:e.upload(`known-pose`,`float32`,Float32Array.from(ye)).view,output:{relativeTransform:e.allocate(`relative-transform`,`float32`,12).view,validity:n(`relative-validity`),inlierCount:s.view,path:{transform:a.view,validity:o.view},drift:{values:c.view,validity:n(`drift-validity`)},status:{complete:n(`complete`),invalidCount:n(`invalid-count`),inputIncomplete:n(`input-incomplete`),approximation:n(`approximation`)}}})),{outputs:{origin:e.upload(`origin-outline`,`float32x4`,$(be,t.world,.14)),known:e.upload(`known-outline`,`float32x4`,$(ye,t.world,.32)),path:a,pathValidity:o,inlierCount:s,drift:c},update:e=>i.write(P({first:_e,second:{...ve,focalLengthX:e[`second.focalLengthX`]},inlierRadius:e.inlierRadius}))}},async afterRun({inputs:e,outputs:t,read:n,upload:r}){let[i,a]=await Promise.all([n(t.path),n(t.pathValidity)]);return new Uint32Array(a.buffer,a.byteOffset,1)[0]===0?null:r(`estimated-outline`,`float32x4`,$(new Float32Array(i.buffer,i.byteOffset,12),e.world,.23))},interaction:w(T,{kind:`pad`,hint:`adjust fit and calibration`,x:`inlierRadius`,y:`second.focalLengthX`,decorate:({inlierRadius:e},t,{outputs:n,peek:r})=>{let i=r(n.inlierCount)?.[0],a=r(n.drift)?.[0];return{glyphs:[{shape:`crosshair`,at:[t.x,t.y]}],readout:a!==void 0&&Number.isFinite(a)?`${i??`–`} inliers · drift ${a.toFixed(2)} m`:`inlierRadius ${e.toFixed(2)} m${i===0?` · no fit`:``}`}}}),draw:({outputs:e,extra:t,theme:n})=>[{layer:`lines`,segments:e.origin,context:!0},{layer:`lines`,segments:e.known,color:[...n.categories[1],1],context:!0},...t?[{layer:`lines`,segments:t,radius:4,color:[...n.categories[0],1]}]:[],{layer:`chart`,kind:`bars`,values:e.inlierCount,range:[0,11],rectangle:[.16,.11,.84,.27],color:[...n.categories[0],1]}],caption:`Estimated and reference camera outlines. The bar shows the number of inlier matches.`});export{Ce as default};