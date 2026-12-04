import{b as e,d as t,s as n}from"./wgsl-kernel-nodes-fscJqtt3.js";import{t as r}from"./matrix3-BajAmyyp.js";import{C as i,N as a,O as o,_ as s,j as c,w as l,x as u}from"./gpu-contributor-utils-OuVhDNj4.js";import{n as d,t as f}from"./splat-camera-BetDbJH-.js";import{b as p}from"./spatial-context-DmS4L1rK.js";import{n as m,r as h}from"./construction-snapshot-DoJVhTks.js";import{a as g,i as _}from"./graph-chunk-dispatch-DLy3DHz3.js";import{p as v,r as y}from"./wgsl-common-BKrfDSni.js";import{r as b}from"./analysis-validation-error-CvcPbFHS.js";import{n as x}from"./define-run-CmSjKmXo.js";import{a as S}from"./pointer-overlay-BrluZLp7.js";import{Io as C}from"./entry-preview-BpX85BBF.js";var w=`raster-scene-flow`,T=8192,E=2**23,D=2**-126,O=2**126,k=2**124,A=34028234663852886e22,j={firstCamera:0,secondCamera:15,focalLength:0,principalPoint:2,right:4,down:7,forward:10,near:13,far:14,originDifference:30,maximumDepthDifference:33,visibilityDepthTolerance:34};function M({firstCamera:e,secondCamera:t,maximumDepthDifference:n=A,visibilityDepthTolerance:r}){let i=w;if(u(i,`maximumDepthDifference`,n,0,A),r!==void 0){u(i,`visibilityDepthTolerance`,r,0,A);let e=Math.fround(r);b(i,e===0||e>=D,`visibilityDepthTolerance must encode as zero or a normal float32 of at least ${D} metres`)}let a=new Float32Array(r===void 0?34:35),o=N(a,`firstCamera`,e),s=N(a,`secondCamera`,t);for(let e=0;e<3;e++){let t=s[e]-o[e];u(i,`camera origin difference[${e}]`,t),a[j.originDifference+e]=t}return a[j.maximumDepthDifference]=n,r!==void 0&&(a[j.visibilityDepthTolerance]=r),a}function N(e,t,n){let i=w,a=n!=null&&`intrinsics`in n,o=a?d(n.intrinsics,n.extrinsics,n,`${i} ${t}`):n;b(i,o?.kind===`perspective`,`${t}.kind must be 'perspective'`);let s=f(o,`${i} ${t}`),[c,l]=o.focalLength;u(i,`${t}.focalLength[0]`,c,D),u(i,`${t}.focalLength[1]`,l,D),u(i,`${t}.near`,o.near,D),u(i,`${t}.far`,o.far,D,O);let p=o.viewMatrix,m=[0,0,0];new r().fromMatrix4(p).invert().transform([-p[12],-p[13],-p[14]],m);let h=j,g=h[t];e.set(o.focalLength,g+h.focalLength);let _=a?[n.intrinsics[2],n.intrinsics[5]]:[o.principalPoint[0]-.5,o.principalPoint[1]-.5];return e.set(_,g+h.principalPoint),e.set([s[0],s[4],s[8]],g+h.right),e.set([s[1],s[5],s[9]],g+h.down),e.set([s[2],s[6],s[10]],g+h.forward),e[g+h.near]=o.near,e[g+h.far]=o.far,m}function P(e,t){b(e,t!=null,`grid must declare width and height`);let{width:n,height:r}=t;s(e,`grid.width`,n,1,T),s(e,`grid.height`,r,1,T);let i=n*r;return s(e,`grid pixel count`,i,1,E),{width:n,height:r,pixelCount:i}}var F=Object.freeze({unobserved:0,valid:1,occluded:2,outsideImage:3});function I(e,t,n){b(e,!t||n,`output.rowStatus is required with predictedSecondDepth`),b(e,!n||t,`predictedSecondDepth is required with output.rowStatus`)}var L=j,R=-1,z=-2;function B(e=!1){let t=`parameters[parametersOffset + word]`;return`
const FIRST_CAMERA = ${L.firstCamera}u;
const SECOND_CAMERA = ${L.secondCamera}u;
const FOCAL_LENGTH = ${L.focalLength}u;
const PRINCIPAL_POINT = ${L.principalPoint}u;
const NEAR_DEPTH = ${L.near}u;
const FAR_DEPTH = ${L.far}u;
const ORIGIN_DIFFERENCE = ${L.originDifference}u;
const MAXIMUM_DEPTH_DIFFERENCE = ${L.maximumDepthDifference}u;

fn parameterWord(word: u32) -> f32 {
  return ${e?`bitcast<f32>(${t})`:t};
}

fn parameterPair(word: u32) -> vec2f {
  return vec2f(parameterWord(word), parameterWord(word + 1u));
}

fn parameterTriple(word: u32) -> vec3f {
  return vec3f(parameterPair(word), parameterWord(word + 2u));
}

fn finiteTriple(value: vec3f) -> bool {
  return isFiniteValue(value.x) && isFiniteValue(value.y) && isFiniteValue(value.z);
}

fn sceneBasis(camera: u32) -> mat3x3f {
  return mat3x3f(
    parameterTriple(camera + ${L.right}u),
    parameterTriple(camera + ${L.down}u),
    parameterTriple(camera + ${L.forward}u)
  );
}
`}function V(e){return`
${v}
${B(e)}

fn validCamera(camera: u32) -> bool {
  let focal = parameterPair(camera + FOCAL_LENGTH);
  let principal = parameterPair(camera + PRINCIPAL_POINT);
  let nearDepth = parameterWord(camera + NEAR_DEPTH);
  let farDepth = parameterWord(camera + FAR_DEPTH);
  if (!isFiniteValue(focal.x) || !isFiniteValue(focal.y) ||
      any(focal < vec2f(${D})) ||
      !isFiniteValue(principal.x) || !isFiniteValue(principal.y) ||
      !isFiniteValue(nearDepth) || !isFiniteValue(farDepth) ||
      nearDepth < ${D} || farDepth > ${O} ||
      nearDepth >= farDepth) {
    return false;
  }
  let basis = sceneBasis(camera);
  let right = basis[0];
  let down = basis[1];
  let forward = basis[2];
  if (!finiteTriple(right) || !finiteTriple(down) || !finiteTriple(forward)) { return false; }
  let lengths = vec3f(dot(right, right), dot(down, down), dot(forward, forward));
  let crossTerms = vec3f(dot(right, down), dot(right, forward), dot(down, forward));
  let handedness = dot(cross(right, down), forward);
  // The host packer produces a basis within a few float32 epsilons of a proper rotation.
  let tolerance = vec3f(0.0001);
  return all(abs(lengths - vec3f(1.0)) <= tolerance) &&
    all(abs(crossTerms) <= tolerance) && handedness > 0.0;
}
`}function H(e,t){return`
let originDifference = parameterTriple(ORIGIN_DIFFERENCE);
let maximumDifference = parameterWord(MAXIMUM_DEPTH_DIFFERENCE);
${t?`
// Read the tolerance as a storage word so the shader can reject subnormals without float math.
let toleranceWord = parameters[parametersOffset + ${L.visibilityDepthTolerance}u];
let validVisibilityTolerance = (toleranceWord & 0x7fffffffu) == 0u ||
  (toleranceWord >= 0x00800000u && toleranceWord <= 0x7f7fffffu);
`:``}
let permitted = ${e?`inputComplete[inputCompleteOffset] == 1u`:`true`} &&
  validCamera(FIRST_CAMERA) && validCamera(SECOND_CAMERA) &&
  finiteTriple(originDifference) && isFiniteValue(maximumDifference) && maximumDifference >= 0.0${t?` && validVisibilityTolerance`:``};
let accepted = select(0u, 1u, permitted);
complete[completeOffset] = accepted;
approximation[approximationOffset] = accepted;
`}var U=`
fn validDepth(depth: f32, camera: u32) -> bool {
  return isFiniteValue(depth) && depth >= parameterWord(camera + NEAR_DEPTH) &&
    depth <= parameterWord(camera + FAR_DEPTH);
}
`;function W(e,t){return`
${v}
${B()}
${U}
const WIDTH = ${e}u;
const HEIGHT = ${t}u;

struct SceneFlowLocation {
  anchor: vec2u,
  remainder: vec2f,
  usable: bool,
  outsideImage: bool,
}

fn sourceLocation(pixel: u32) -> vec2u {
  return vec2u(pixel % WIDTH, pixel / WIDTH);
}

fn destinationLocation(pixel: u32, source: vec2u) -> SceneFlowLocation {
  let flow = vec2f(horizontal[horizontalOffset + pixel], vertical[verticalOffset + pixel]);
  if (!isFiniteValue(flow.x) || !isFiniteValue(flow.y)) {
    return SceneFlowLocation(source, vec2f(0.0), false, false);
  }
  let remaining = vec2u(WIDTH - 1u, HEIGHT - 1u) - source;
  if (any(flow < -vec2f(source)) || any(flow > vec2f(remaining))) {
    return SceneFlowLocation(source, vec2f(0.0), false, true);
  }
  // Truncation toward zero keeps even a tiny negative remainder separate from the anchor.
  let whole = vec2i(flow);
  return SceneFlowLocation(vec2u(vec2i(source) + whole), flow - vec2f(whole), true, false);
}
`}function ee(e,t,n,r,i){return{declarations:`
${W(e,t)}

fn readSecondDepth(column: u32, row: u32) -> f32 {
  let pixel = row * WIDTH + column;
  ${r?`if (secondDepthValidity[secondDepthValidityOffset + pixel] == 0u) { return 0.0; }`:``}
  let depth = secondDepthValues[secondDepthValuesOffset + pixel];
  return select(0.0, depth, validDepth(depth, SECOND_CAMERA));
}

fn gatherDepth(location: SceneFlowLocation) -> f32 {
  let anchor = location.anchor;
  let fraction = abs(location.remainder);
  // A nonzero remainder points to a neighbour within bounds by the earlier flow check.
  let neighbour = vec2u(vec2i(anchor) + vec2i(sign(location.remainder)));
  let anchorDepth = readSecondDepth(anchor.x, anchor.y);
  var columnDepth = anchorDepth;
  if (fraction.x > 0.0) { columnDepth = readSecondDepth(neighbour.x, anchor.y); }
  var rowDepth = anchorDepth;
  var diagonalDepth = columnDepth;
  if (fraction.y > 0.0) {
    rowDepth = readSecondDepth(anchor.x, neighbour.y);
    diagonalDepth = rowDepth;
    if (fraction.x > 0.0) { diagonalDepth = readSecondDepth(neighbour.x, neighbour.y); }
  }
  let nearest = min(min(anchorDepth, columnDepth), min(rowDepth, diagonalDepth));
  let farthest = max(max(anchorDepth, columnDepth), max(rowDepth, diagonalDepth));
  if (nearest == 0.0 || farthest - nearest > parameterWord(MAXIMUM_DEPTH_DIFFERENCE)) {
    return 0.0;
  }
  // Exact-centre and flat-depth matches retain the original depth without a reciprocal round trip.
  if (nearest == farthest) { return nearest; }
  // Twice inverse Z gives headroom against a subnormal weighted term at the far limit.
  let anchorRowInverse = mix(2.0 / anchorDepth, 2.0 / columnDepth, fraction.x);
  let neighbourRowInverse = mix(2.0 / rowDepth, 2.0 / diagonalDepth, fraction.x);
  let inverse = mix(anchorRowInverse, neighbourRowInverse, fraction.y);
  if (!isFiniteValue(inverse) || inverse <= 0.0) { return 0.0; }
  return clamp(2.0 / inverse, nearest, farthest);
}
`,body:`
var depth = 0.0;
if (complete[completeOffset] == 1u${n?` && mask[maskOffset + index] != 0u`:``}) {
  let location = destinationLocation(index, sourceLocation(index));
  if (location.usable) { depth = gatherDepth(location); }
  ${i?`else if (location.outsideImage) { depth = ${R}.0; }`:``}
}
matchedDepth[matchedDepthOffset + index] = depth;
`}}function te(e,t){return{declarations:`
${v}
${B()}
${U}

fn classifyDepth(pixel: u32, observedDepth: f32) -> f32 {
  // The gather pass has already applied the frame certificate, mask, bounds and tap validity.
  if (observedDepth <= 0.0) { return observedDepth; }
  ${e?`if (firstDepthValidity[firstDepthValidityOffset + pixel] == 0u) { return 0.0; }`:``}
  ${t?`if (predictedSecondDepthValidity[predictedSecondDepthValidityOffset + pixel] == 0u) { return 0.0; }`:``}
  let sourceDepth = firstDepthValues[firstDepthValuesOffset + pixel];
  let predictedDepth = predictedSecondDepthValues[predictedSecondDepthValuesOffset + pixel];
  if (!validDepth(sourceDepth, FIRST_CAMERA) || !validDepth(predictedDepth, SECOND_CAMERA)) {
    return 0.0;
  }
  let tolerance = parameterWord(${L.visibilityDepthTolerance}u);
  let predictedWord = bitcast<u32>(predictedDepth);
  let observedWord = bitcast<u32>(observedDepth);
  // Positive depth words preserve order. At zero tolerance they also preserve a subnormal gap.
  var exceedsTolerance = predictedWord != observedWord;
  if (tolerance > 0.0) {
    let higherDepth = max(predictedDepth, observedDepth);
    let lowerDepth = min(predictedDepth, observedDepth);
    let largerAddend = max(lowerDepth, tolerance);
    let smallerAddend = min(lowerDepth, tolerance);
    if (higherDepth <= largerAddend) { return observedDepth; }
    // Compare higherDepth with lowerDepth + tolerance. Above twice the larger addend it
    // must exceed the sum. Otherwise subtraction of the larger addend is exact for a
    // normal residual (Sterbenz's lemma). A subnormal residual is below either addend.
    exceedsTolerance = higherDepth > 2.0 * largerAddend ||
      higherDepth - largerAddend > smallerAddend;
  }
  if (!exceedsTolerance) { return observedDepth; }
  return select(0.0, ${z}.0, predictedWord > observedWord);
}
`,body:`
let word = matchedDepthOffset + index;
matchedDepth[word] = classifyDepth(index, matchedDepth[word]);
`}}function ne(e,t,n,r){return{declarations:`
${y}
${W(e,t)}

const MAXIMUM_RAY_COMPONENT = ${k}f;

struct SceneFlowRayPoint {
  anchorPoint: vec3f,
  fractionalPoint: vec3f,
  usable: bool,
}

fn sceneRayPoint(camera: u32, anchor: vec2u, remainder: vec2f, depth: f32) -> SceneFlowRayPoint {
  let principal = parameterPair(camera + PRINCIPAL_POINT);
  let focal = parameterPair(camera + FOCAL_LENGTH);
  let maximum = vec2f(MAXIMUM_RAY_COMPONENT);
  let invalid = SceneFlowRayPoint(vec3f(0.0), vec3f(0.0), false);
  if (depth > MAXIMUM_RAY_COMPONENT || any(abs(principal) > maximum)) { return invalid; }

  let anchorOffset = vec2f(anchor) - principal;
  // Bound both terms and their sum before evaluating the quotient and depth product.
  let largestOffset = max(max(abs(anchorOffset), abs(remainder)), abs(anchorOffset + remainder));
  if (any(largestOffset > maximum * min(focal, vec2f(1.0)))) { return invalid; }
  let largestLateral = largestOffset / focal;
  if (any(largestLateral > maximum / max(depth, 1.0))) { return invalid; }

  let basis = sceneBasis(camera);
  let anchorLateral = anchorOffset / focal;
  let fractionalLateral = remainder / focal;
  return SceneFlowRayPoint(
    basis * vec3f(anchorLateral * depth, depth),
    basis * vec3f(fractionalLateral * depth, 0.0),
    true
  );
}
`,body:`
let destinationDepth = matchedDepth[matchedDepthOffset + index];
var result = vec3f(getNaN());
var usable = 0u;
if (destinationDepth > 0.0${n?` && firstDepthValidity[firstDepthValidityOffset + index] != 0u`:``}) {
  let sourceDepth = firstDepthValues[firstDepthValuesOffset + index];
  if (validDepth(sourceDepth, FIRST_CAMERA)) {
    let source = sourceLocation(index);
    let location = destinationLocation(index, source);
    if (location.usable) {
      let firstPoint = sceneRayPoint(FIRST_CAMERA, source, vec2f(0.0), sourceDepth);
      let secondPoint = sceneRayPoint(SECOND_CAMERA, location.anchor, location.remainder, destinationDepth);
      if (firstPoint.usable && secondPoint.usable) {
        let anchorDifference = (secondPoint.anchorPoint - firstPoint.anchorPoint) +
          parameterTriple(ORIGIN_DIFFERENCE);
        // A small fractional ray can survive in the displacement even if it rounds away
        // when added to either endpoint.
        let difference = anchorDifference + secondPoint.fractionalPoint;
        if (finiteTriple(difference)) {
          result = difference;
          usable = 1u;
        }
      }
    }
  }
}
let word = displacementOffset + 3u * index;
displacement[word] = result.x;
displacement[word + 1u] = result.y;
displacement[word + 2u] = result.z;
validity[validityOffset + index] = usable;
${r?`
var classification = ${F.unobserved}u;
if (usable == 1u) {
  classification = ${F.valid}u;
} else if (destinationDepth == ${z}.0) {
  classification = ${F.occluded}u;
} else if (destinationDepth == ${R}.0) {
  classification = ${F.outsideImage}u;
}
rowStatus[rowStatusOffset + index] = classification;
`:``}
`}}var G=`GPURasterSceneFlow`;function re(r,a){let{id:s,width:c,height:l,pixelCount:u,flow:d,firstDepth:f,secondDepth:p,predictedSecondDepth:m,mask:h,inputComplete:_,parameters:v,output:y,namedViews:b}=a;g(r,s,b);let x=u*Float32Array.BYTES_PER_ELEMENT;i(r.device,s,`matchedDepth scratch`,x,`reduce the shared image dimensions`),o(s,`matchedDepth scratch byteLength`,x,r.device.limits.maxBufferSize,`maxBufferSize`);let S=m!==void 0,C=Math.max(6+Number(h!==void 0)+Number(p.validity!==void 0),7+Number(S||f.validity!==void 0));o(s,`kernel storage binding count`,C,r.device.limits.maxStorageBuffersPerShaderStage,`maxStorageBuffersPerShaderStage`);let w=e(r,`${s}-internal-matched-depth`,`float32`,u),T=t(`parameters`,v),E=[t(`horizontal`,d.u),t(`vertical`,d.v)],D=t(`firstDepthValues`,f.values),O=f.validity?[t(`firstDepthValidity`,f.validity)]:[],k=n(r,{id:`${s}-prepare`,operation:G,invocationCount:1,bindings:[S?{...T,type:`u32`}:T,..._?[t(`inputComplete`,_)]:[],t(`complete`,y.status.complete,`read_write`),t(`approximation`,y.status.approximation,`read_write`)],declarations:V(S),body:H(_!==void 0,S)}),A=n(r,{id:`${s}-gather`,operation:G,invocationCount:u,bindings:[...E,T,t(`secondDepthValues`,p.values),...p.validity?[t(`secondDepthValidity`,p.validity)]:[],...h?[t(`mask`,h)]:[],t(`complete`,y.status.complete),t(`matchedDepth`,w,`read_write`)],...ee(c,l,h!==void 0,p.validity!==void 0,S)}),j=m?n(r,{id:`${s}-visibility`,operation:G,invocationCount:u,bindings:[T,D,...O,t(`predictedSecondDepthValues`,m.values),...m.validity?[t(`predictedSecondDepthValidity`,m.validity)]:[],t(`matchedDepth`,w,`read_write`)],...te(f.validity!==void 0,m.validity!==void 0)}):void 0,M=n(r,{id:`${s}-lift`,operation:G,invocationCount:u,bindings:[...E,T,D,...S?[]:O,t(`matchedDepth`,w),t(`displacement`,y.displacement,`read_write`),t(`validity`,y.validity,`read_write`),...y.rowStatus?[t(`rowStatus`,y.rowStatus,`read_write`)]:[]],...ne(c,l,!S&&f.validity!==void 0,S)});return j?[k,A,j,M]:[k,A,M]}var ie=class{id;plan;commandNodes=new WeakMap;constructor(e){this.plan=ae(e),this.id=this.plan.id}getCommandNodes(e){let t=this.commandNodes.get(e);if(t)return t;let n=re(e,this.plan);return this.commandNodes.set(e,n),n}},K=[`complete`,`approximation`];function ae(e){let t=m(e,[`id`,`grid`,`flow`,`firstDepth`,`secondDepth`,`predictedSecondDepth`,`mask`,`inputComplete`,`parameters`,`spatialContext`,`output`]),n=t.id??`raster-scene-flow`,{width:r,height:i,pixelCount:a}=P(n,t.grid),o=p(`${n} spatialContext`,t.spatialContext??{coordinateSpace:`planar`,metric:`native`,units:`meters`},{coordinateSpaces:[`planar`],metrics:[`native`],units:[`meters`]});b(n,o.units===`meters`,`spatialContext.units must be 'meters'`),b(n,t.flow!=null,`flow must supply packed float32 u and v views`);let s=m(t.flow,[`u`,`v`]);J(n,`flow.u`,s.u,`float32`,a),J(n,`flow.v`,s.v,`float32`,a);let c=q(n,`firstDepth`,t.firstDepth,a),u=q(n,`secondDepth`,t.secondDepth,a),d=t.predictedSecondDepth===void 0?void 0:q(n,`predictedSecondDepth`,t.predictedSecondDepth,a),{mask:f,inputComplete:g,parameters:v}=t;f!==void 0&&J(n,`mask`,f,`uint32`,a),g!==void 0&&J(n,`inputComplete`,g,`uint32`,1),J(n,`parameters`,v,`float32`,d===void 0?34:35),b(n,t.output!=null,`output must supply displacement, validity and status`);let y=m(t.output,[`displacement`,`validity`,`rowStatus`,`status`]);b(n,y.status!=null,`output.status must supply complete and approximation`);let x=h(n,y.status,K),{displacement:S,validity:C,rowStatus:w}=y,T={displacement:S,validity:C,rowStatus:w,status:x};J(n,`output.displacement`,T.displacement,`float32x3`,a),J(n,`output.validity`,T.validity,`uint32`,a),I(n,d!==void 0,w!==void 0),w!==void 0&&J(n,`output.rowStatus`,w,`uint32`,a);for(let e of K)J(n,`output.status.${e}`,x[e],`uint32`,1);let E={"flow.u":s.u,"flow.v":s.v,"firstDepth.storage.values":c.values,"firstDepth.validity":c.validity,"secondDepth.storage.values":u.values,"secondDepth.validity":u.validity,"predictedSecondDepth.storage.values":d?.values,"predictedSecondDepth.validity":d?.validity,mask:f,inputComplete:g,parameters:v},D={"output.displacement":T.displacement,"output.validity":T.validity,"output.rowStatus":w,"output.status.complete":x.complete,"output.status.approximation":x.approximation};return _(n,D,{strictAlignedBindings:!0}),l(n,D,E),{id:n,width:r,height:i,pixelCount:a,flow:s,firstDepth:c,secondDepth:u,predictedSecondDepth:d,mask:f,inputComplete:g,parameters:v,output:T,namedViews:{...E,...D}}}function q(e,t,n,r){b(e,typeof n==`object`&&!!n,`${t} must be a packed float32 buffer band`);let{format:i,storage:a,validity:o,scale:s,offset:c,noDataValue:l}=m(n,[`format`,`storage`,`validity`,`scale`,`offset`,`noDataValue`]);b(e,i===`float32`&&a?.kind===`buffer`,`${t} must be a packed float32 buffer band`),b(e,(s??1)===1&&(c??0)===0,`${t}.scale and offset must be identity (1 and 0) for metric camera depth`),b(e,l===void 0||Number.isNaN(l),`${t}.noDataValue must be NaN or omitted. Supply a validity view for other nodata values`);let{values:u}=m(a,[`values`]);return J(e,`${t}.storage.values`,u,`float32`,r),o!==void 0&&J(e,`${t}.validity`,o,`uint32`,r),{values:u,validity:o}}function J(e,t,n,r,i){c(n,[r],{id:e,contributor:w},t),a(e,t,n,i)}var Y={width:64,height:36},X={columns:Y.width,rows:Y.height},Z=Y.width*Y.height,Q={intrinsics:[36,0,(Y.width-1)/2,0,36,(Y.height-1)/2,0,0,1],extrinsics:[1,0,0,0,0,1,0,0,0,0,1,0],near:.5,far:10};function $(e){return{id:e.id,format:`float32`,storage:{kind:`buffer`,values:e.view}}}var oe=x({parameters:C,caption:`Motion magnitude from synthetic depth and flow. Purple marks unknown pixels.`,createInputs(){let e=new Float32Array(Z).fill(8),t=e.slice(),n=new Float32Array(Z),r=new Float32Array(Z),i=new Uint32Array(Z).fill(1);for(let r=8;r<28;r++){let a=(1+Math.floor((r-8)/4))*.25;for(let o=15;o<46;o++){let s=r*Y.width+o;o<39?(e[s]=2,n[s]=6.5):i[s]=0,o>=21&&(t[s]=3.5+o%2*a)}}return{firstDepth:e,secondDepth:t,horizontal:n,vertical:r,mask:i}},build(e,r){let i=e.upload(`first-depth`,`float32`,r.firstDepth),a=e.allocate(`calibration`,`float32`,34),o=e.allocate(`displacement`,`float32x3`,Z),s=e.allocate(`validity`,`uint32`,Z);e.graph.add(new ie({grid:Y,firstDepth:$(i),secondDepth:$(e.upload(`second-depth`,`float32`,r.secondDepth)),flow:{u:e.upload(`flow-horizontal`,`float32`,r.horizontal).view,v:e.upload(`flow-vertical`,`float32`,r.vertical).view},mask:e.upload(`visibility`,`uint32`,r.mask).view,parameters:a.view,output:{displacement:o.view,validity:s.view,status:{complete:e.allocate(`complete`,`uint32`,1).view,approximation:e.allocate(`approximation`,`uint32`,1).view}}}));let c=e.allocate(`colors`,`float32x4`,Z);return e.graph.add(n(e.graph,{id:`scene-flow-colors`,operation:`SceneFlowDisplay`,invocationCount:Z,bindings:[t(`displacement`,o.view),t(`validity`,s.view),t(`colors`,c.view,`read_write`)],body:`
var shade = vec3f(0.26, 0.09, 0.40);
if (validity[validityOffset + index] != 0u) {
  let word = displacementOffset + index * 3u;
  let motion = vec3f(displacement[word], displacement[word + 1u], displacement[word + 2u]);
  let magnitude = length(motion);
  shade = vec3f(0.045, 0.082, 0.13);
  if (magnitude > 0.0) {
    shade = mix(vec3f(0.38, 0.12, 0.013), vec3f(0.98, 0.50, 0.065), min(magnitude / 4.0, 1.0));
  }
}
let destination = colorsOffset + index * 4u;
colors[destination] = shade.r;
colors[destination + 1u] = shade.g;
colors[destination + 2u] = shade.b;
colors[destination + 3u] = 1.0;`})),{outputs:{firstDepth:i,colors:c},update(e){a.write(M({firstCamera:Q,secondCamera:{...Q,far:e[`secondCamera.far`]},maximumDepthDifference:e.maximumDepthDifference}))}}},interaction:S(C,{kind:`pad`,hint:`adjust depth limits`,x:`maximumDepthDifference`,y:`secondCamera.far`,decorate:(e,t)=>({glyphs:[{shape:`dot`,at:[t.x,t.y]}],readout:`Spread ${e.maximumDepthDifference} m · far ${e[`secondCamera.far`]} m`})}),draw:({outputs:e})=>[{layer:`raster`,context:!0,values:e.firstDepth,...X,range:[2,8]},{layer:`image`,colors:e.colors,...X}]});export{oe as default};