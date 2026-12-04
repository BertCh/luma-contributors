import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{b as t}from"./spatial-context-DmS4L1rK.js";import{c as n,d as r,n as i}from"./construction-snapshot-DoJVhTks.js";import{a,i as o,s}from"./graph-chunk-dispatch-DLy3DHz3.js";import{C as c,D as l,N as u,O as d,_ as f,j as p,v as m,w as h,x as g}from"./gpu-contributor-utils-OuVhDNj4.js";import{t as _}from"./gpu-reduction-3lRYdrui.js";import{d as v,s as y,t as b}from"./wgsl-kernel-nodes-fscJqtt3.js";import{i as x,r as S}from"./splat-scene-BBLMb_cA.js";import{t as ee,u as C}from"./splat-frame-port-TZgT9z1c.js";import{s as w,t as te}from"./splat-camera-BetDbJH-.js";import{r as ne}from"./splat-voxel-grid-BAR_1WPC.js";import{n as T}from"./define-run-CmSjKmXo.js";import{M as E,N as D,V as O}from"./pointer-overlay-BrluZLp7.js";import{c as k,r as A}from"./text-fVlFSh6m.js";import{c as j,n as M,t as N}from"./display-DupAEhRQ.js";import{c as P,i as F,l as re,n as I,r as L,s as R}from"./graph-k_NDdRny.js";import{i as ie}from"./scene-B2czsKer.js";import{t as z}from"./gpu-splat-depth-DBPZ9Z_d.js";import{gn as B}from"./entry-preview-BpX85BBF.js";var V=2**-126,H=`GPUSplatTSDFFusion`,U=12,W=30,G=24,K=G+1,q=K+1,ae=q+3,J=W,oe=J+3,Y=oe+1,se=Y+1,ce=`
fn readFusionVector(word: u32) -> vec3f {
  let offset = parametersOffset + word;
  return vec3f(parameters[offset], parameters[offset + 1u], parameters[offset + 2u]);
}

fn readFusionRotation() -> mat3x3f {
  return mat3x3f(readFusionVector(0u), readFusionVector(4u), readFusionVector(8u));
}`,le=`
fn isPositiveNormalFusionSetting(offset: u32) -> bool {
  let word = bitcast<u32>(settings[settingsOffset + offset]);
  return word >= 0x00800000u && word < 0x7f800000u;
}
fn hasValidFusionSettings(origin: vec3f) -> bool {
  let originWords = bitcast<vec3u>(origin) & vec3u(0x7fffffffu);
  return all(originWords < vec3u(0x7f800000u)) &&
    isPositiveNormalFusionSetting(${G-24}u) &&
    isPositiveNormalFusionSetting(${K-24}u) &&
    isPositiveNormalFusionSetting(${ae-24}u);
}`,ue=`2.0`,de=`
fn isExactFusionCentre(origin: f32, coordinate: f32, cellSize: f32, centre: f32) -> bool {
  if (!isSplatFinite(centre)) { return false; }
  let base = getFrameProduct(origin, 1.0);
  let step = getFrameProduct(coordinate, cellSize);
  let negativeCentre = getFrameProduct(centre, -1.0);
  let exponent = max(base.exponent, max(step.exponent, negativeCentre.exponent));
  // Each term has at most 48 significant bits. This alignment preserves all of them.
  if ((base.words.x != 0u && exponent - base.exponent > 73) ||
      exponent - step.exponent > 73 ||
      (negativeCentre.words.x != 0u && exponent - negativeCentre.exponent > 73)) { return false; }
  let residual = sumFrameTerms(base, step, negativeCentre, FRAME_DYADIC_ZERO, FRAME_DYADIC_ZERO);
  return residual.words.x == 0u;
}`;function fe(e,t){let{id:n,width:i,height:a,cellCount:o,dimensions:c,depth:l,validity:u,pixelWeights:d,observationStatus:f,precisionCounts:p,output:m}=t,{distances:h,weights:g,status:S}=m,{parameters:ee,nodes:w}=s(e,`${n}-camera`,t.cameraSource),{parameters:te,nodes:ne}=s(e,`${n}-parameters`,t.parameters??t.initialValues),T=r(e,`${n}-prepared-parameters`,`float32`,se),E=f.map(({view:e},t)=>v(`upstreamStatus${t}`,e)),D=E.flatMap(({name:e},t)=>f[t].capacityLoss?[`${e}[${e}Offset] != 0u`]:[]),O=E.flatMap(({name:e},t)=>f[t].capacityLoss?[]:[`${e}[${e}Offset] == 0u`]);if(w.push(...ne,y(e,{id:`${n}-observation-status`,operation:H,invocationCount:1,bindings:[...E,v(`candidateOverflow`,S.candidateOverflow,`read_write`),v(`preparedParameters`,T,`read_write`)],body:`
let capacityLoss = ${D.join(` || `)||`false`};
candidateOverflow[candidateOverflowOffset] = select(0u, 1u, capacityLoss);
preparedParameters[preparedParametersOffset + ${Y}u] =
  select(0.0, 1.0, ${[`capacityLoss`,...O].join(` || `)});`})),p.length||S.precisionCullCount){let t=p.map((e,t)=>v(`upstreamPrecisionCount${t}`,e)),r=t.map(({name:e})=>`total += min(${e}[${e}Offset], 0xffffffffu - total);`);w.push(y(e,{id:`${n}-projection-precision`,operation:H,invocationCount:1,bindings:[...t,v(`preparedParameters`,T,`read_write`),...S.precisionCullCount?[v(`precisionCullCount`,S.precisionCullCount,`read_write`)]:[]],body:[`var total = 0u;`,...r,`if (total != 0u) { preparedParameters[preparedParametersOffset + ${Y}u] = 1.0; }`,S.precisionCullCount?`precisionCullCount[precisionCullCountOffset] = total;`:``].join(`
`)}))}w.push(y(e,{id:`${n}-prepare-parameters`,operation:H,invocationCount:W+1,bindings:[v(`parameters`,ee),v(`settings`,te),v(`preparedParameters`,T,`read_write`),v(`invalidParameters`,S.invalidParameters,`read_write`)],declarations:`${C}
${ce}
${t.parameters?le:``}`,body:`
if (index < 24u) {
  preparedParameters[preparedParametersOffset + index] = parameters[parametersOffset + index];
  return;
}
if (index < ${W}u) {
  let word = index - 24u;
  preparedParameters[preparedParametersOffset + index] = settings[settingsOffset + word];
  return;
}
let originIndex = settingsOffset + ${q-24}u;
let origin = vec3f(settings[originIndex], settings[originIndex + 1u], settings[originIndex + 2u]);
let invalid = ${t.parameters?`!hasValidFusionSettings(origin)`:`false`};
invalidParameters[invalidParametersOffset] = select(0u, 1u, invalid);
if (invalid) {
  preparedParameters[preparedParametersOffset + ${Y}u] += ${ue};
  return;
}
let rotation = readFusionRotation();
let rotatedOrigin = rotation * origin;
let cameraOrigin = getSplatCameraSpacePoint(origin, rotation, readFusionVector(${U}u));
preparedParameters[preparedParametersOffset + ${J}u] = cameraOrigin.x;
preparedParameters[preparedParametersOffset + ${J+1}u] = cameraOrigin.y;
preparedParameters[preparedParametersOffset + ${J+2}u] = cameraOrigin.z;
preparedParameters[preparedParametersOffset + ${oe}u] = rotatedOrigin.z;`}));let k=r(e,`${n}-updated`,`uint32`,o),A=r(e,`${n}-invalid`,`uint32`,o);if(t.reset)for(let[r,i,a]of[[`distances`,h,`1.0`],[`weights`,g,`0.0`]]){let s=`${n}-reset-${r}`;w.push(t.parameters?y(e,{id:s,operation:H,invocationCount:o,bindings:[v(`parameters`,T),v(`fillTarget`,i,`read_write`)],body:`
if (parameters[parametersOffset + ${Y}u] < ${ue}) {
  fillTarget[fillTargetOffset + index] = ${a};
}`}):b(e,{id:s,operation:H,view:i,type:`f32`,value:a}))}let[j,M]=c;return w.push(y(e,{id:`${n}-integrate`,operation:H,invocationCount:o,bindings:[v(`depth`,l),v(`validity`,u),v(`parameters`,T),...d?[v(`pixelWeights`,d)]:[],v(`distances`,h,`read_write`),v(`weights`,g,`read_write`),v(`updated`,k,`read_write`),v(`invalid`,A,`read_write`)],constants:{RASTER_WIDTH:i,RASTER_HEIGHT:a,VOXEL_COLUMNS:j,VOXEL_ROWS:M},declarations:`
${x}
${C}
const TSDF_MINIMUM_NORMAL: f32 = 0x1p-126;
override RASTER_WIDTH: u32;
override RASTER_HEIGHT: u32;
override VOXEL_COLUMNS: u32;
override VOXEL_ROWS: u32;

${ce}
${t.cameraKind===`perspective`?de:``}
`,body:`
updated[updatedOffset + index] = 0u;
invalid[invalidOffset + index] = 0u;
if (parameters[parametersOffset + ${Y}u] != 0.0) { return; }

let planeIndex = index / VOXEL_COLUMNS;
let voxel = vec3u(index % VOXEL_COLUMNS, planeIndex % VOXEL_ROWS, planeIndex / VOXEL_ROWS);
let cellSize = parameters[parametersOffset + ${ae}u];
let voxelCoordinate = vec3f(voxel) + vec3f(0.5);
let voxelOffset = voxelCoordinate * cellSize;
let cameraOrigin = readFusionVector(${J}u);
let rotation = readFusionRotation();
let cameraOffset = rotation * voxelOffset;
var cameraCentre = cameraOrigin + cameraOffset;
${t.cameraKind===`perspective`?`var recoveredCentre = false;
// Re-evaluate only a split transform that canceled to zero at the camera plane.
// Require an exactly representable scene centre so a fine-grid offset cannot be lost.
if (cameraCentre.z == 0.0 && cameraOrigin.z != 0.0 && cameraOrigin.z == -cameraOffset.z) {
  let origin = readFusionVector(${q}u);
  let sceneCentre = origin + voxelOffset;
  if (isExactFusionCentre(origin.x, voxelCoordinate.x, cellSize, sceneCentre.x) &&
      isExactFusionCentre(origin.y, voxelCoordinate.y, cellSize, sceneCentre.y) &&
      isExactFusionCentre(origin.z, voxelCoordinate.z, cellSize, sceneCentre.z)) {
    cameraCentre = getSplatCameraSpacePoint(sceneCentre, rotation, readFusionVector(${U}u));
    recoveredCentre = true;
  }
}`:``}
if (!isSplatFinite(cameraCentre.x) || !isSplatFinite(cameraCentre.y) || !isSplatFinite(cameraCentre.z)) {
  return;
}
let pixelScale = vec2f(parameters[parametersOffset + 16u], parameters[parametersOffset + 17u]);
let principal = vec2f(parameters[parametersOffset + 18u], parameters[parametersOffset + 19u]);
${t.cameraKind===`perspective`?`if (cameraCentre.z < TSDF_MINIMUM_NORMAL) { return; }
let pixel = vec2f(
  getSplatPerspectivePixelCoordinate(cameraCentre.x, pixelScale.x, cameraCentre.z),
  getSplatPerspectivePixelCoordinate(cameraCentre.y, pixelScale.y, cameraCentre.z)
) + principal;`:`let pixel = fma(cameraCentre.xy, pixelScale, principal);`}
if (!isSplatFinite(pixel.x) || !isSplatFinite(pixel.y)
    || any(pixel < vec2f(0.0)) || any(pixel >= vec2f(f32(RASTER_WIDTH), f32(RASTER_HEIGHT)))) {
  return;
}
let coordinates = vec2u(floor(pixel));
let pixelIndex = coordinates.x + RASTER_WIDTH * coordinates.y;
if (validity[validityOffset + pixelIndex] == 0u) { return; }
let measured = depth[depthOffset + pixelIndex];
if (!isSplatFinite(measured)) {
  invalid[invalidOffset + index] = 1u;
  return;
}
${t.cameraKind===`perspective`?`if (measured <= 0.0) { return; }`:``}

let truncation = parameters[parametersOffset + ${G}u];
let maximumWeight = parameters[parametersOffset + ${K}u];
let observationWeight = ${d?`pixelWeights[pixelWeightsOffset + pixelIndex]`:`1.0`};
if (!isSplatFinite(truncation) || truncation < TSDF_MINIMUM_NORMAL
    || !isSplatFinite(maximumWeight) || maximumWeight < TSDF_MINIMUM_NORMAL
    || !isSplatFinite(observationWeight) || observationWeight < TSDF_MINIMUM_NORMAL) {
  return;
}
// Cancel the largest matching depth terms before subtracting the small voxel displacement.
// The alternate pairings also handle a large translation canceled by the grid origin.
let translationDepth = parameters[parametersOffset + 14u];
let rotatedOriginDepth = parameters[parametersOffset + ${oe}u];
let translatedResidual = measured - translationDepth;
let rotatedResidual = measured - rotatedOriginDepth;
var originResidual = measured - cameraOrigin.z;
// Reordering the subtraction is useful only when it preserves the shared compensated origin.
if (cameraOrigin.z == rotatedOriginDepth + translationDepth) {
  if (abs(translatedResidual) < abs(cameraOrigin.z) && abs(translatedResidual) <= abs(rotatedResidual)) {
    originResidual = translatedResidual - rotatedOriginDepth;
  } else if (abs(rotatedResidual) < abs(cameraOrigin.z)) {
    originResidual = rotatedResidual - translationDepth;
  }
}
var difference = originResidual - cameraOffset.z;
${t.cameraKind===`perspective`?`if (recoveredCentre) { difference = measured - cameraCentre.z; }`:``}
if (!isSplatFinite(difference)) { difference = measured - cameraCentre.z; }
var sample = 1.0;
if (isSplatFinite(difference)) {
  if (difference < -truncation) { return; }
  if (difference < truncation) {
    sample = clamp(getScaledQuotient(difference, truncation, 1.0, 0), -1.0, 1.0);
  }
} else if (measured < cameraCentre.z) {
  return;
}

let distanceIndex = distancesOffset + index;
let weightIndex = weightsOffset + index;
let previousWeight = weights[weightIndex];
if (!isSplatFinite(previousWeight) || previousWeight < 0.0) { return; }
var nextDistance = sample;
var nextWeight = min(observationWeight, maximumWeight);
if (previousWeight >= TSDF_MINIMUM_NORMAL) {
  let previousDistance = distances[distanceIndex];
  if (!isSplatFinite(previousDistance) || abs(previousDistance) > 1.0) { return; }
  // Scale both weights by the same power of two so their sum and its reciprocal are normal.
  let exponent = frexp(max(previousWeight, observationWeight)).exp;
  let oldScaled = ldexp(previousWeight, -exponent);
  let newScaled = ldexp(observationWeight, -exponent);
  let scaledTotal = oldScaled + newScaled;
  nextDistance = clamp((oldScaled * previousDistance + newScaled * sample) / scaledTotal, -1.0, 1.0);
  // At exponent 128, a scaled sum of 1 or more rounds outside finite float32.
  nextWeight = maximumWeight;
  if (exponent < 128 || scaledTotal < 1.0) {
    nextWeight = min(previousWeight + observationWeight, maximumWeight);
  }
}
distances[distanceIndex] = nextDistance;
weights[weightIndex] = nextWeight;
updated[updatedOffset + index] = 1u;
`}),...new _({id:`${n}-count`,input:k,output:S.count,operation:`sum`}).getCommandNodes(e),...new _({id:`${n}-nonfinite-depth-count`,input:A,output:S.nonfiniteDepthCount,operation:`sum`}).getCommandNodes(e),y(e,{id:`${n}-complete`,operation:H,invocationCount:1,bindings:[v(`parameters`,T),v(`nonfiniteDepthCount`,S.nonfiniteDepthCount),v(`complete`,S.complete,`read_write`)],body:`
complete[completeOffset] = select(0u, 1u,
  parameters[parametersOffset + ${Y}u] == 0.0 &&
  nonfiniteDepthCount[nonfiniteDepthCountOffset] == 0u);`})),w}var X=`gpu-splat-tsdf-fusion`,pe=[`count`,`nonfiniteDepthCount`,`candidateOverflow`,`invalidParameters`,`precisionCullCount`,`complete`],me=[`overflow`,`candidateOverflow`,`complete`],he=[...me,`precisionCullCount`],ge=6;function _e(e,t){return ne(X,t),ve(X,e,t)}function ve(e,{truncation:t,maximumWeight:n},r){return g(e,`truncation`,t,V),g(e,`maximumWeight`,n,V),new Float32Array([t,n,...r.origin,r.cellSize])}var ye=class{id;spatialContext;estimatedCommandNodeCount;configuration;bindingViews;statusViews;constructor(r){let a=i(r,[`id`,`depthRaster`,`width`,`height`,`grid`,`camera`,`cameraKind`,`cameraParameters`,`truncation`,`maximumWeight`,`parameters`,`depth`,`validity`,`depthKind`,`depthStatus`,`pixelWeights`,`weightStatus`,`spatialContext`,`reset`,`output`]),{id:s=X,pixelWeights:c,weightStatus:l,parameters:d,reset:f}=a;e(s,a.depthRaster===void 0||a.depthStatus===void 0,`depthStatus cannot be supplied with depthRaster; use depthRaster.status`),this.id=s,this.spatialContext=n(t(s,a.spatialContext,{coordinateSpaces:[`planar`],metrics:[`native`]}));let g=a.depthRaster===void 0?{...a,status:a.depthStatus}:i(a.depthRaster,[`width`,`height`,`depth`,`validity`,`depthKind`,`cameraKind`,`cameraParameters`,`status`]),{width:_,height:v,depth:y,validity:b,depthKind:x,cameraParameters:C}=g;w(s,_,v),e(s,x===`z`,`depthKind must be 'z' for TSDF fusion`);let T=a.camera?.kind??g.cameraKind;e(s,T===`perspective`||T===`orthographic`,a.camera?`camera.kind must be 'perspective' or 'orthographic'`:`cameraKind must be 'perspective' or 'orthographic'`);let E=a.camera&&te(a.camera,s);E?e(s,C===void 0,`supply either camera or cameraParameters`):(e(s,C!=null,`cameraParameters must be given`),p(C,[`float32`],`${s} cameraParameters`),u(s,`cameraParameters`,C,24));let D=E??C;e(s,D!=null,`camera or cameraParameters must be given`),e(s,!l||c!==void 0,`weightStatus requires pixelWeights`);let O=a.depthRaster===void 0?`depthStatus`:`depthRaster.status`,k=ee(s),A=k(O,g.status,he),j=k(`weightStatus`,l,he);e(s,a.depthRaster===void 0&&g.status===void 0||A.precisionCullCount!==void 0,`${O}.precisionCullCount must be given`),e(s,l===void 0||j.precisionCullCount!==void 0,`weightStatus.precisionCullCount must be given`);let M=[[O,A],[`weightStatus`,j]],N=M.flatMap(([e,t])=>me.flatMap(n=>{let r=t[n];return r===void 0?[]:[{path:`${e}.${n}`,view:r,capacityLoss:n!==`complete`}]})),P=M.flatMap(([e,{precisionCullCount:t}])=>t?[{path:`${e}.precisionCullCount`,view:t}]:[]),F=[...new Set(P.map(({view:e})=>e))],re=Object.fromEntries(M.flatMap(([e,t])=>Object.entries(t).map(([t,n])=>[`${e}.${t}`,n])));e(s,a.depthRaster===void 0||A.candidateOverflow!==void 0,`depthRaster.status.candidateOverflow must be given`),e(s,a.grid!=null,`grid must be given`);let I=i(a.grid,[`origin`,`cellSize`,`dimensions`]),L={...I,origin:I.origin&&[...I.origin],dimensions:I.dimensions&&[...I.dimensions]},R=ne(s,L),ie=ve(s,a,L);e(s,f===void 0||typeof f==`boolean`,`reset must be a boolean`),e(s,a.output!=null,`output must be given`);let{distances:z,weights:B,status:V}=i(a.output,[`distances`,`weights`,`status`]);S(s,V,pe);let H=i(V,pe),U={depth:y,validity:b,pixelWeights:c,parameters:d,cameraParameters:C},W=Object.fromEntries([...N,...P].map(({path:e,view:t})=>[e,t])),G=Object.fromEntries(pe.map(e=>[`output.status.${e}`,H[e]])),K={"output.distances":z,"output.weights":B,...G},q=_*v;for(let[e,t,n,r]of[[`depth`,y,`float32`,q],[`validity`,b,`uint32`,q],[`output.distances`,z,`float32`,R],[`output.weights`,B,`float32`,R],...c===void 0?[]:[[`pixelWeights`,c,`float32`,q]],...d===void 0?[]:[[`parameters`,d,`float32`,ge]]])p(t,[n],`${s} ${e}`),u(s,e,t,r);for(let[t,n]of Object.entries(G))(t!==`output.status.precisionCullCount`||n!==void 0)&&(e(s,n!=null,`${t} must be given`),p(n,[`uint32`],`${s} ${t}`),u(s,t,n,1));h(s,K,{...U,...re}),o(s,K,{separateDispatches:!0}),o(s,{"output.distances":z,"output.weights":B}),o(s,{"output.status.nonfiniteDepthCount":H.nonfiniteDepthCount,"output.status.complete":H.complete}),this.bindingViews={...U,...W,...K},this.statusViews=Object.values(re),this.configuration={...U,id:s,width:_,height:v,dimensions:L.dimensions,cameraKind:T,cameraSource:D,observationStatus:N,precisionCounts:F,reset:f,cellCount:R,initialValues:ie,output:{distances:z,weights:B,status:H}};let ae=Math.max(1,Math.ceil(Math.log2(R)/8))+1;this.estimatedCommandNodeCount=4+2*ae+(f?2:0)+ +!d+ +!!E+Number(F.length>0||H.precisionCullCount!==void 0),m(s,this.estimatedCommandNodeCount)}getCommandNodes(e){let{id:t,configuration:n}=this;l(t,e,this.statusViews),a(e,t,this.bindingViews),d(t,`integration storage binding count`,n.pixelWeights?8:7,e.device.limits.maxStorageBuffersPerShaderStage,`device maxStorageBuffersPerShaderStage`);for(let[r,i]of[[`voxel flag scratch`,n.cellCount*Uint32Array.BYTES_PER_ELEMENT],[`prepared parameter scratch`,se*Float32Array.BYTES_PER_ELEMENT],...n.cameraSource instanceof Float32Array?[[`camera parameter scratch`,n.cameraSource.byteLength]]:[],...n.parameters?[]:[[`parameter scratch`,n.initialValues.byteLength]]])f(t,`${r} allocation byteLength`,i,1,e.device.limits.maxBufferSize),c(e.device,t,r,i,`reduce grid.dimensions`);return fe(e,n)}};function be(e,t,n,r,i){let a=I(e,{id:`${t}-frame`,scene:n,cameraKind:`perspective`,pairsPerRow:4,...r});a.writeCamera(i);let o=r.width*r.height,s=e.allocate(`${t}-depth`,`float32`,o),c=e.allocate(`${t}-validity`,`uint32`,o),l=L(e,t,[`candidateOverflow`,`precisionCullCount`]),u=new z({id:t,frame:a.port,output:{firstSurface:{depth:s.view,validity:c.view},status:l.views}});return e.graph.add(u),u.port.firstSurface}function xe(e,t,n,r,i){let[a,o,s]=t.dimensions,c=e.allocate(`tsdf-masked-field`,`float32`,r.length);return M(e,{id:`tsdf-mask-unobserved`,count:c.length,bindings:{distances:{buffer:r,type:`f32`,access:`read`},weights:{buffer:i,type:`f32`,access:`read`},maskedField:{buffer:c,type:`f32`,access:`read_write`}},body:`
maskedField[maskedFieldOffset + index] = select(
  ${N}, distances[distancesOffset + index], weights[weightsOffset + index] > 0.0
);`}),{sections:Array.from({length:o},(t,r)=>{let i=`tsdf-section-${r}`,l=e.allocate(i,`float32`,n*s);return M(e,{id:`${i}-display`,count:l.length,bindings:{maskedField:{buffer:c,type:`f32`,access:`read`},section:{buffer:l,type:`f32`,access:`read_write`}},body:`
let column = index % ${n}u;
var value = ${N};
if (column < ${a}u) {
  let elevationRow = ${s-1}u - index / ${n}u;
  let voxel = column + ${a}u * (${r}u + ${o}u * elevationRow);
  value = maskedField[maskedFieldOffset + voxel];
}
section[sectionOffset + index] = value;`}),l}),maskedField:c}}var Se=[{bearing:205,elevation:48},{bearing:55,elevation:57},{bearing:320,elevation:66}],Z=16,Ce=-64,we=42,Te=21,Ee=10,Q=.75,$={left:.72,bottom:.28,top:.72};function De(e){let{bottom:t,top:n}=$;return t+(n-t)*e/20}var Oe=T({parameters:B,caption:`Three cameras measure the synthetic mountain. Positive distances face the cameras,
    zero is near the inferred surface, and blank voxels are unobserved. Use the right track
    to change northing and point at the slice to read its normalized signed distances.`,createInputs({aspect:e,world:t}){let n=ie(e),r=F(e,64),i=P(n)*Math.max(1,e/2),a=Se.map(e=>R(n,r,{...e,distance:i})),o=F(e,we),s=Math.max(1,Math.round(o.width*$.left)),c=s/o.width,l=(c+1)/2,u=n.summit[0]-s*Z/2;return{data:n,size:r,cameras:a,grid:{origin:[u,n.summit[1]-168,Ce],dimensions:[s,Te,o.height],cellSize:Z},section:o,sectionIndex:D(Array.from({length:Te},(e,t)=>[0,De(t)]).flat()),sectionEnd:c,trackX:l,referenceProbe:[Math.max(.5,(n.summit[0]-264-u)/Z)/o.width*t.width,280/(o.height*Z)*t.height],sliceIndex:Ee}},build(e,{data:t,size:n,cameras:r,grid:i,section:a},o){let{scene:s}=re(e,t),c=i.dimensions.reduce((e,t)=>e*t,1),l=e.allocate(`tsdf-distances`,`float32`,c),u=e.allocate(`tsdf-weights`,`float32`,c),d=e.allocate(`tsdf-settings`,`float32`,ge),f=r.map((t,r)=>{let a=`tsdf-view-${r}`,c=be(e,`${a}-depth`,s,n,t),f=L(e,a,[`count`,`nonfiniteDepthCount`,`candidateOverflow`,`precisionCullCount`,`invalidParameters`,`complete`]);return e.graph.add(new ye({id:a,depthRaster:c,grid:i,truncation:o.truncation,maximumWeight:o.maximumWeight,parameters:d.view,reset:r===0,output:{distances:l.view,weights:u.view,status:f.views}})),f.buffers});return{outputs:{...xe(e,i,a.width,l,u),observations:f},update:({truncation:e,maximumWeight:t})=>d.write(_e({truncation:e,maximumWeight:t},i))}},interaction:{kind:`drag`,hint:`move the slice`,rest:({inputs:e})=>[e.sectionEnd,.5],resolve(e,{inputs:t,outputs:n,world:r,peek:i}){let a=e.unitX>=t.sectionEnd,o=a?E(t.sectionIndex,0,1-e.unitY,t.sliceIndex):t.sliceIndex;t.sliceIndex=o;let s=t.grid.origin[1]+(o+.5)*t.grid.cellSize,{section:c}=t,[l,u]=a?t.referenceProbe:[e.x,e.y],d=j(c,r,l,u),f=O(c.width,c.height,[0,0,r.width,r.height],d.column,d.row),p=r.width*t.trackX,[m,h,g]=t.grid.dimensions,_=g-1-d.row,v=Math.min(d.column,m-1)+m*(o+h*_),y=i(n.maskedField)?.[v],b=n.observations.map(e=>({capacityLoss:i(e.candidateOverflow)?.[0],precisionCullCount:i(e.precisionCullCount)?.[0],invalidParameters:i(e.invalidParameters)?.[0],nonfiniteDepthCount:i(e.nonfiniteDepthCount)?.[0],complete:i(e.complete)?.[0]})),x=[b.some(e=>e.capacityLoss)&&`raster capacity loss`,b.some(e=>e.precisionCullCount)&&`projection precision loss`,b.some(e=>e.invalidParameters)&&`invalid fusion settings`,b.some(e=>e.nonfiniteDepthCount)&&`nonfinite depth`,b.some(e=>e.complete===0&&!e.capacityLoss&&!e.precisionCullCount&&!e.invalidParameters&&!e.nonfiniteDepthCount)&&`incomplete observation`].filter(Boolean),S=y===void 0?`…`:Number.isFinite(y)?y.toFixed(2):`blank`;return{focus:o,glyphs:[{shape:`crosshair`,at:f},{shape:`line`,from:[p,r.height*$.bottom],to:[p,r.height*$.top]},{shape:`dot`,at:[p,r.height*De(o)]}],readout:[`N ${s} m · TSDF ${S}`,...x].join(` · `)}}},draw:({inputs:e,outputs:t,interaction:n,theme:r})=>{let i=typeof n.focus==`number`?n.focus:Ee,[a,o,s]=r.background,c=([e,t,n])=>[a+Q*(e-a),o+Q*(t-o),s+Q*(n-s)];return[{layer:`raster`,values:t.sections[i],columns:e.section.width,rows:e.section.height,ramp:`diverging`,range:[-1,1],alpha:Q,smoothing:!0},{layer:`text`,...k(A({corner:`top-left`,title:`TSDF`,entries:[{label:`+1`,swatch:c(r.diverging[5])},{label:`0`,swatch:c(r.diverging[2])},{label:`−1`,swatch:c(r.diverging[0])},{label:`blank`,swatch:[a,o,s]}]}),{labels:[{text:`N`,space:`canvas`,at:[e.trackX,.2],role:`title`}]})}]}});export{Oe as default};