import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{b as t}from"./spatial-context-DmS4L1rK.js";import{c as n,n as r}from"./construction-snapshot-DoJVhTks.js";import{a as i,i as a}from"./graph-chunk-dispatch-DLy3DHz3.js";import{D as o,M as s,N as c,_ as l,j as u,v as d,w as f,x as p}from"./gpu-contributor-utils-OuVhDNj4.js";import{o as m,t as h}from"./splat-ray-walk-nodes-ImH_tsHt.js";import{i as g,n as _,r as v,t as y}from"./depth-camera-limits-kf2_IxWm.js";import{n as b,t as x}from"./philox-random-CF1QEW4n.js";import{l as S,p as C,r as w}from"./wgsl-common-BKrfDSni.js";import{s as T,u as E}from"./wgsl-kernel-nodes-fscJqtt3.js";import{i as D}from"./splat-scene-BBLMb_cA.js";import{t as O}from"./gpu-splat-ray-grid-BQuqnt1M.js";import{t as k}from"./gpu-splat-raycast-CeKXCCPE.js";import{n as A}from"./define-run-CmSjKmXo.js";import{a as j}from"./pointer-overlay-BrluZLp7.js";import{r as M}from"./graph-k_NDdRny.js";import{er as N}from"./entry-preview-BpX85BBF.js";var P=`splat-depth-camera`,F={seed:0,minimumRange:1,maximumRange:2,rangeSigmaIntercept:3,rangeSigmaSlope:4,rangeResolution:5,incidenceDropout:6};function I(t={}){let{seed:n=0,minimumRange:r=_,maximumRange:i=y,rangeSigmaIntercept:a=0,rangeSigmaSlope:o=0,rangeResolution:s=0,incidenceDropout:c=0}=t,u=P;l(u,`seed`,n,0),p(u,`minimumRange`,r,_,y),p(u,`maximumRange`,i,_,y),e(u,Math.fround(i)>Math.fround(r),`maximumRange must exceed minimumRange in float32`),p(u,`rangeSigmaIntercept`,a,0,y),p(u,`rangeSigmaSlope`,o,0,1),p(u,`rangeResolution`,s,0,y),e(u,s===0||Math.fround(s)>=v,`rangeResolution must be zero or at least ${v}`),p(u,`incidenceDropout`,c,0,1);let d=F,f=new Float32Array(7);f[d.minimumRange]=r,f[d.maximumRange]=i,f[d.rangeSigmaIntercept]=a,f[d.rangeSigmaSlope]=o,f[d.rangeResolution]=s,f[d.incidenceDropout]=c;let m=new Uint32Array(f.buffer);return m[d.seed]=n,m}var L=`GPUSplatDepthCamera`,ee=x.splatSimulateLiDAR.id,R=3,z=`
const MINIMUM_RANGE: f32 = ${E(_)};
const MAXIMUM_RANGE: f32 = ${E(y)};
const MINIMUM_RANGE_RESOLUTION: f32 = ${E(v)};

struct CameraSettings {
  minimumRange: f32,
  maximumRange: f32,
  sigmaIntercept: f32,
  sigmaSlope: f32,
  resolution: f32,
  dropout: f32,
}

fn readCameraParameter(wordIndex: u32) -> f32 {
  return bitcast<f32>(parameters[parametersOffset + wordIndex]);
}

fn readCameraSettings() -> CameraSettings {
  return CameraSettings(
    readCameraParameter(${F.minimumRange}u), readCameraParameter(${F.maximumRange}u),
    readCameraParameter(${F.rangeSigmaIntercept}u), readCameraParameter(${F.rangeSigmaSlope}u),
    readCameraParameter(${F.rangeResolution}u), readCameraParameter(${F.incidenceDropout}u)
  );
}

fn areCameraSettingsUsable(camera: CameraSettings) -> bool {
  let limits = vec2f(camera.minimumRange, camera.maximumRange);
  let noise = vec4f(camera.sigmaIntercept, camera.sigmaSlope, camera.resolution, camera.dropout);
  let limitExponents = bitcast<vec2u>(limits) & vec2u(0x7f800000u);
  let noiseWords = bitcast<vec4u>(noise);
  let noiseExponents = noiseWords & vec4u(0x7f800000u);
  // Read the encoding as well as the numeric value so a nonzero subnormal resolution cannot
  // be accepted as "disabled" on devices that flush subnormal arithmetic.
  let resolutionBits = bitcast<u32>(camera.resolution) & 0x7fffffffu;
  return all(limitExponents != vec2u(0x7f800000u)) &&
    all(noiseExponents != vec4u(0x7f800000u)) && all(noiseWords <= vec4u(0x80000000u)) &&
    camera.minimumRange >= MINIMUM_RANGE && camera.maximumRange <= MAXIMUM_RANGE &&
    camera.maximumRange > camera.minimumRange &&
    camera.sigmaIntercept >= 0.0 && camera.sigmaIntercept <= MAXIMUM_RANGE &&
    camera.sigmaSlope >= 0.0 && camera.sigmaSlope <= 1.0 &&
    (resolutionBits == 0u || camera.resolution >= MINIMUM_RANGE_RESOLUTION) &&
    camera.resolution <= MAXIMUM_RANGE &&
    camera.dropout >= 0.0 && camera.dropout <= 1.0;
}
`,B=`
${D}

fn normalizeCameraDirection(words: vec3u) -> vec3f {
  let magnitudes = words & vec3u(0x7fffffffu);
  let largest = max(max(magnitudes.x, magnitudes.y), magnitudes.z);
  if (largest == 0u || largest >= 0x7f800000u) {
    return vec3f(0.0);
  }
  return getSplatUnitVector(bitcast<vec3f>(words));
}
`,V=`
${z}
${w}
${S}
${C}
${b}
${B}

struct CameraReturn {
  range: f32,
  angle: f32,
  validity: u32,
}

${g}

fn getMeasuredCameraRange(pixel: u32, camera: CameraSettings, cleanRange: f32, incidenceCosine: f32) -> f32 {
  var measured = cleanRange;
  let sigma = camera.sigmaIntercept + camera.sigmaSlope * cleanRange;
  if (sigma > 0.0 || camera.dropout > 0.0) {
    let seed = parameters[parametersOffset + ${F.seed}u];
    let words = philox4x32(vec4u(pixel, 0u, ${R}u, 0u), vec2u(seed, ${ee}u));
    if (philoxUnitFloat(words.z) < camera.dropout * (1.0 - incidenceCosine)) {
      return getNaN();
    }
    if (sigma > 0.0) {
      let radius = sqrt(-2.0 * log(philoxOpenUnitFloat(words.x)));
      let phaseFraction = philoxOpenUnitFloat(words.y);
      // Cosine is symmetric. Fold to the interval with the WGSL accuracy guarantee.
      let phase = 6.283185307179586 * min(phaseFraction, 1.0 - phaseFraction);
      measured = fma(radius * cos(phase), sigma, cleanRange);
    }
  }
  if (camera.resolution > 0.0 && isFiniteValue(measured)) {
    measured = quantiseSensorDepth(measured, camera.resolution);
  }
  return measured;
}

fn measureCameraPixel(pixel: u32) -> CameraReturn {
  let missing = CameraReturn(getNaN(), getNaN(), 0u);
  let camera = readCameraSettings();
  if (!areCameraSettingsUsable(camera) || rowStatus[rowStatusOffset + pixel] != 0u) {
    return missing;
  }
  let cleanRange = hitDistances[hitDistancesOffset + pixel];
  if (!isFiniteValue(cleanRange) || cleanRange < camera.minimumRange || cleanRange > camera.maximumRange) {
    return missing;
  }
  let directionStart = directionsOffset + pixel * 3u;
  let normalStart = hitNormalsOffset + pixel * 3u;
  let unitRay = normalizeCameraDirection(vec3u(
    directions[directionStart], directions[directionStart + 1u], directions[directionStart + 2u]
  ));
  let normal = normalizeCameraDirection(vec3u(
    hitNormals[normalStart], hitNormals[normalStart + 1u], hitNormals[normalStart + 2u]
  ));
  if (all(unitRay == vec3f(0.0)) || all(normal == vec3f(0.0))) {
    return missing;
  }
  let incidenceCosine = clamp(abs(dot(normal, unitRay)), 0.0, 1.0);
  let measured = getMeasuredCameraRange(pixel, camera, cleanRange, incidenceCosine);
  if (!isFiniteValue(measured) || measured < camera.minimumRange || measured > camera.maximumRange) {
    return missing;
  }
  let angle = guardedAtan2(length(cross(normal, unitRay)), incidenceCosine);
  return CameraReturn(measured, angle, 1u);
}
`;function H(e,t,{directions:n,raycast:r,parameters:i,output:a}){return T(e,{id:`${t}-measure`,operation:L,variant:`measure`,invocationCount:n.length,bindings:[{name:`directions`,view:n,type:`u32`,access:`read`},{name:`hitDistances`,view:r.hitDistances,type:`f32`,access:`read`},{name:`hitNormals`,view:r.hitNormals,type:`u32`,access:`read`},{name:`rowStatus`,view:r.rowStatus,type:`u32`,access:`read`},{name:`parameters`,view:i,type:`u32`,access:`read`},{name:`rangeOutput`,view:a.range,type:`f32`,access:`read_write`},{name:`angleOutput`,view:a.incidenceAngle,type:`f32`,access:`read_write`},{name:`validity`,view:a.validity,type:`u32`,access:`read_write`}],declarations:V,body:`
  let measured = measureCameraPixel(index);
  rangeOutput[rangeOutputOffset + index] = measured.range;
  angleOutput[angleOutputOffset + index] = measured.angle;
  validity[validityOffset + index] = measured.validity;
`})}function U(e,t,{raycast:n,parameters:r,output:i}){return T(e,{id:`${t}-status`,operation:L,variant:`status`,invocationCount:1,bindings:[{name:`parameters`,view:r,type:`u32`,access:`read`},{name:`incomingLoss`,view:n.status.candidateOverflow,type:`u32`,access:`read`},{name:`candidateOverflow`,view:i.status.candidateOverflow,type:`u32`,access:`read_write`},{name:`complete`,view:i.status.complete,type:`u32`,access:`read_write`}],declarations:z,body:`
  let lost = incomingLoss[incomingLossOffset] != 0u;
  candidateOverflow[candidateOverflowOffset] = u32(lost);
  complete[completeOffset] = u32(!lost && areCameraSettingsUsable(readCameraSettings()));
`})}function W(e,t,n,r,i,a){return T(e,{id:`${t}-axial-depth`,operation:L,variant:`axial-depth`,invocationCount:n.length,bindings:[{name:`directions`,view:n,type:`u32`,access:`read`},{name:`cameraForward`,view:r,type:`u32`,access:`read`},{name:`range`,view:i,type:`f32`,access:`read`},{name:`axialDepth`,view:a,type:`f32`,access:`read_write`}],declarations:`${w}${C}${B}`,body:`
let base = directionsOffset + index * 3u;
let unitRay = normalizeCameraDirection(vec3u(directions[base], directions[base + 1u], directions[base + 2u]));
let unitForward = normalizeCameraDirection(vec3u(cameraForward[cameraForwardOffset],
  cameraForward[cameraForwardOffset + 1u], cameraForward[cameraForwardOffset + 2u]));
let cosine = min(dot(unitRay, unitForward), 1.0);
let measured = range[rangeOffset + index];
var depth = getNaN();
if (isFiniteValue(measured) && cosine > 0.0) {
  let projected = measured * cosine;
  if (projected > 0.0) { depth = projected; }
}
axialDepth[axialDepthOffset + index] = depth;`})}var G=[`hitDistances`,`hitNormals`,`rowStatus`],K=[`range`,`incidenceAngle`,`validity`,`axialDepth`],q=[`candidateOverflow`,`complete`],J=class{id;spatialContext;estimatedCommandNodeCount;plan;views;constructor(i){let{id:o=P,spatialContext:p,directions:m,cameraForward:g,raycast:_,parameters:v,output:y}=r(i,[`id`,`spatialContext`,`directions`,`cameraForward`,`raycast`,`parameters`,`output`]);this.id=o,this.spatialContext=n(t(`${o} spatialContext`,p,{coordinateSpaces:[`planar`],metrics:[`native`],measure:`distance`})),e(o,typeof _==`object`&&!!_,`raycast must contain hit and status views`),e(o,typeof y==`object`&&!!y,`output must contain measurement and status views`);let{status:b,...x}=r(_,[...G,`status`]),{status:S,...C}=r(y,[...K,`status`]);e(o,typeof b==`object`&&!!b,`raycast.status must contain a one-row uint32 candidateOverflow view`),s(o,b,[`candidateOverflow`],e=>`raycast.status.${String(e)} must be candidateOverflow`);let w=r(b,[`candidateOverflow`]);e(o,typeof S==`object`&&!!S,`output.status must contain two named one-row uint32 views`),s(o,S,q,e=>`output.status.${String(e)} must be one of ${q.join(`, `)}`);let T=r(S,q);u(m,[`float32x3`],`${o} directions`,o);let E=m.length;l(o,`directions rows`,E,0,h),u(v,[`uint32`],`${o} parameters`,o),c(o,`parameters`,v,7);let{axialDepth:D}=C;e(o,g!==void 0==(D!==void 0),`cameraForward and output.axialDepth must be supplied together`),g!==void 0&&(u(g,[`float32x3`],`${o} cameraForward`,o),c(o,`cameraForward`,g,1));let O={"raycast.hitDistances":{view:x.hitDistances,format:`float32`},"raycast.hitNormals":{view:x.hitNormals,format:`float32x3`},"raycast.rowStatus":{view:x.rowStatus,format:`uint32`},"output.range":{view:C.range,format:`float32`},...D===void 0?{}:{"output.axialDepth":{view:D,format:`float32`}},"output.incidenceAngle":{view:C.incidenceAngle,format:`float32`},"output.validity":{view:C.validity,format:`uint32`}};for(let[e,{view:t,format:n}]of Object.entries(O))u(t,[n],`${o} ${e}`,o),c(o,e,t,E);let k={"raycast.status.candidateOverflow":w.candidateOverflow},A={"output.status.candidateOverflow":T.candidateOverflow,"output.status.complete":T.complete};for(let[e,t]of Object.entries({...k,...A}))u(t,[`uint32`],`${o} ${e}`,o),c(o,e,t,1);let j={directions:m,...g?{cameraForward:g}:{},parameters:v,"raycast.hitDistances":x.hitDistances,"raycast.hitNormals":x.hitNormals,"raycast.rowStatus":x.rowStatus,...k},M={"output.range":C.range,"output.incidenceAngle":C.incidenceAngle,"output.validity":C.validity},N={...M,...D?{"output.axialDepth":D}:{},...A};f(o,N,j),E>0&&(a(o,M,{strictAlignedBindings:!0}),D&&e(o,D.buffer!==C.range.buffer,`output.axialDepth must use a different buffer from output.range`)),a(o,A,{strictAlignedBindings:!0}),a(o,N,{separateDispatches:!0}),this.plan={directions:m,cameraForward:g,parameters:v,raycast:{...x,status:w},output:{...C,status:T}},this.views={...j,...N},this.estimatedCommandNodeCount=E>0?2+Number(D!==void 0):1,d(o,this.estimatedCommandNodeCount)}getCommandNodes(e){let{id:t,plan:n}=this;o(t,e,Object.values(this.views)),i(e,t,n.directions.length>0?this.views:{parameters:n.parameters,"raycast.status.candidateOverflow":n.raycast.status.candidateOverflow,"output.status.candidateOverflow":n.output.status.candidateOverflow,"output.status.complete":n.output.status.complete});let r=[];return n.directions.length>0&&(r.push(H(e,t,n)),n.cameraForward&&n.output.axialDepth&&r.push(W(e,t,n.directions,n.cameraForward,n.output.range,n.output.axialDepth))),r.push(U(e,t,n)),r}},Y=80,X=56,Z=4480,Q=[20,12,12],te=Q.reduce((e,t)=>e*t,1),$=32,ne=A({parameters:N,caption:`Two overlapping synthetic splat planes in metres. Left shows clean raycast range. Right shows measured axial depth after clipping and seeded range noise.`,createInputs({seed:e}){let t=[],n=[],r=[];for(let[e,i,a,o,s]of[[2.5,0,4,4.4,3.35],[.5,.35,8,2.55,1.7]])for(let c=-s;c<=s;c+=.5)for(let l=-o;l<=o;l+=.5)(l/o)**2+(c/s)**2>1||(t.push(e+l,i+c,a),n.push(.42,.42,.05),r.push(1,0,0,0));let i=new Float32Array(Z*3),a=new Float32Array(Z*3);for(let e=0;e<X;e++)for(let t=0;t<Y;t++){let n=(e*Y+t)*3;i.set([12*((t+.5)/Y-.5),9*(.5-(e+.5)/X),12],n),a.set([.375,0,-1],n)}return{seed:e,origins:i,directions:a,positions:Float32Array.from(t),scales:Float32Array.from(n),rotations:Float32Array.from(r),opacities:new Float32Array(t.length/3).fill(.9)}},build(e,t){let n={positions:e.upload(`splat-positions`,`float32x3`,t.positions).view,scales:e.upload(`splat-scales`,`float32x3`,t.scales).view,rotations:e.upload(`splat-rotations`,`float32x4`,t.rotations).view,opacities:e.upload(`splat-opacities`,`float32`,t.opacities).view},r=e.upload(`grid-settings`,`float32`,m({origin:[-9,-6,-1],cellSize:1,supportSigma:3})),i=M(e,`grid`,[`count`,`requiredCount`,`overflow`,`candidateOverflow`]),a=new O({scene:n,dimensions:Q,parameters:r.view,maximumRowCells:$,output:{cellOffsets:e.allocate(`cell-offsets`,`uint32`,te+1).view,sceneRows:e.allocate(`scene-rows`,`uint32`,t.opacities.length*$).view,status:i.views}});e.graph.add(a);let o=e.upload(`ray-origins`,`float32x3`,t.origins),s=e.upload(`ray-directions`,`float32x3`,t.directions),c=e.allocate(`clean-range`,`float32`,Z),l={hitDistances:c.view,hitNormals:e.allocate(`hit-normals`,`float32x3`,Z).view,rowStatus:e.allocate(`ray-status`,`uint32`,Z).view,status:M(e,`raycast`,[`candidateOverflow`]).views};e.graph.add(new k({scene:n,rayGrid:a.port,origins:o.view,directions:s.view,hitMode:`first-surface`,tMax:14,maximumRayCells:32,maximumCellSplats:128,maximumCellResponses:64,output:l}));let u=e.upload(`camera-settings`,`uint32`,I()),d=e.allocate(`measured-range`,`float32`,Z),f=e.allocate(`axial-depth`,`float32`,Z),p=e.upload(`camera-forward`,`float32x3`,Float32Array.of(0,0,-1));return e.graph.add(new J({directions:s.view,raycast:l,parameters:u.view,cameraForward:p.view,output:{range:d.view,axialDepth:f.view,incidenceAngle:e.allocate(`incidence-angle`,`float32`,Z).view,validity:e.allocate(`measurement-validity`,`uint32`,Z).view,status:M(e,`camera`,[`candidateOverflow`,`complete`]).views}})),{outputs:{hitDistances:c,axialDepth:f},update:({maximumRange:e,rangeSigmaIntercept:n})=>{u.write(I({seed:t.seed,maximumRange:e,rangeSigmaIntercept:n}))}}},interaction:j(N,{kind:`pad`,hint:`tune the sensor`,x:`maximumRange`,y:`rangeSigmaIntercept`,decorate:({maximumRange:e,rangeSigmaIntercept:t},n)=>({glyphs:[{shape:`crosshair`,at:[n.x,n.y],size:5}],readout:`${e.toFixed(1)} m max · σ ${t.toFixed(2)} m`})}),draw({outputs:e}){let t={layer:`raster`,columns:Y,rows:X,range:[3,10]};return[{...t,values:e.hitDistances,panel:[.025,.16,.49,.84],context:!0},{...t,values:e.axialDepth,panel:[.51,.16,.975,.84]}]}});export{ne as default};