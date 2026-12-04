import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{n as t,t as n}from"./gpu-splat-depth-DBPZ9Z_d.js";import{C as r,D as i,F as a,N as o,_ as s,j as c,v as l,w as u,x as d}from"./gpu-contributor-utils-OuVhDNj4.js";import{b as f}from"./spatial-context-DmS4L1rK.js";import{d as p,n as m}from"./construction-snapshot-DoJVhTks.js";import{l as h,s as g}from"./splat-camera-BetDbJH-.js";import{a as _,c as v,i as y,o as b,u as x}from"./splat-frame-port-TZgT9z1c.js";import{i as S,s as C}from"./splat-limits-CvlJG0xx.js";import{t as w}from"./compensated-sum-wgsl-BN0GHFR_.js";import{a as T,s as E}from"./graph-chunk-dispatch-DLy3DHz3.js";import{n as D}from"./uint64-wgsl-j3I60ZlC.js";import{d as O,s as k}from"./wgsl-kernel-nodes-fscJqtt3.js";import{t as A}from"./gpu-splat-shape-statistics-numerics-C43e4R9A.js";import{n as j,r as ee}from"./splat-composite-nodes-fbUvS-qP.js";import{i as M,n as N,r as te,t as P}from"./splat-scene-BBLMb_cA.js";import{n as F}from"./define-run-CmSjKmXo.js";import{c as ne,s as re}from"./display-DupAEhRQ.js";import{a as ie,l as ae,n as oe,o as se,r as I}from"./graph-k_NDdRny.js";import{i as ce}from"./scene-B2czsKer.js";import{Wn as le}from"./entry-preview-BpX85BBF.js";var L=`GPUSplatNormals`,R=`
const MINIMUM_NORMAL_FLOAT: f32 = 0x1p-126f;
fn readViewRotation() -> mat3x3f {
  return mat3x3f(
    vec3f(camera[cameraOffset], camera[cameraOffset + 1u], camera[cameraOffset + 2u]),
    vec3f(camera[cameraOffset + 4u], camera[cameraOffset + 5u], camera[cameraOffset + 6u]),
    vec3f(camera[cameraOffset + 8u], camera[cameraOffset + 9u], camera[cameraOffset + 10u])
  );
}
fn isFiniteVector(value: vec3f) -> bool {
  return isSplatFinite(value.x) && isSplatFinite(value.y) && isSplatFinite(value.z);
}
fn getLargestMagnitude(value: vec3f) -> f32 {
  let magnitude = abs(value);
  return max(magnitude.x, max(magnitude.y, magnitude.z));
}
fn getScaledDirection(direction: vec3f) -> vec3f {
  return direction / max(getLargestMagnitude(direction), MINIMUM_NORMAL_FLOAT);
}
fn faceCamera(normal: vec3f, direction: vec3f) -> vec3f {
  return select(normal, -normal, dot(normal, getScaledDirection(direction)) > 0.0);
}
`,z=`
fn getScaledLength(word: u32, commonExponent: i32) -> f32 {
  let exponent = word >> 23u;
  let significand = (word & 0x007fffffu) | select(0u, 0x00800000u, exponent != 0u);
  return ldexp(f32(significand), i32(max(exponent, 1u)) - commonExponent - 23);
}
fn isNormalEligible(scale: vec3f, maximumSphericity: f32) -> bool {
  let words = bitcast<vec3u>(scale);
  let shortest = min(words.x, min(words.y, words.z));
  let longest = max(words.x, max(words.y, words.z));
  if (shortest == 0u || longest >= 0x7f800000u || maximumSphericity <= 0.0) { return false; }
  if (maximumSphericity >= 1.0) { return true; }
  // Compare lengths at a common exponent so a subnormal longest scale keeps its ratio.
  let commonExponent = i32(max(longest >> 23u, 1u));
  return getScaledLength(shortest, commonExponent) <= maximumSphericity * getScaledLength(longest, commonExponent);
}
`;function B(e,t,n,r,i){let{frame:a,scene:o,space:s}=n,c=a.cameraKind===`perspective`;return k(e,{id:`${t}-orient-rows`,operation:L,invocationCount:a.rowCount,bindings:[O(`scales`,o.scales),O(`rotations`,o.rotations),...c?[O(`positions`,o.positions)]:[],O(`camera`,a.cameraParameters),O(`parameters`,i),O(`rowNormals`,r,`read_write`)],declarations:[M,R,z,...c?[x,A.replace(D,``)]:[A]].join(`
`),body:`
      let scaleAddress = scalesOffset + 3u * index;
      let scale = vec3f(scales[scaleAddress], scales[scaleAddress + 1u], scales[scaleAddress + 2u]);
      var normal = vec3f(0.0);
      if (isNormalEligible(scale, parameters[parametersOffset + 2u])) {
        let rotationAddress = rotationsOffset + 4u * index;
        let rotation = vec4f(rotations[rotationAddress], rotations[rotationAddress + 1u],
          rotations[rotationAddress + 2u], rotations[rotationAddress + 3u]);
        let viewRotation = readViewRotation();
        let cameraNormal = viewRotation * getSplatShortestAxis(scale, rotation);
        ${c?`
        let positionAddress = positionsOffset + 3u * index;
        let centre = vec3f(positions[positionAddress], positions[positionAddress + 1u],
          positions[positionAddress + 2u]);
        let translation = vec3f(camera[cameraOffset + 12u], camera[cameraOffset + 13u],
          camera[cameraOffset + 14u]);
        let direction = getSplatCameraSpacePoint(centre, viewRotation, translation);`:`let direction = vec3f(0.0, 0.0, 1.0);`}
        if (isFiniteVector(direction) && isFiniteVector(cameraNormal)) {
          let scaledDirection = getScaledDirection(direction);
          let facing = dot(cameraNormal, scaledDirection);
          var flip = facing > 0.0;
          // Give the exact predicate the two original points, before their difference rounds.
          if (abs(facing) <= 1e-6) {
            ${c?`
            let eye = getSplatCameraSpacePoint(-translation, transpose(viewRotation), vec3f(0.0));
            if (isFiniteVector(eye)) {
              flip = isSplatShapeExactlyFacingAway(scale, rotation, centre, eye);
            }`:`
            let forward = transpose(viewRotation) * direction;
            flip = isSplatShapeExactlyFacingAway(scale, rotation, forward, vec3f(0.0));`}
          }
          let oriented = select(cameraNormal, -cameraNormal, flip);
          normal = ${s===`scene`?`transpose(viewRotation) * oriented`:`oriented`};
        }
      }
      let address = rowNormalsOffset + 3u * index;
      rowNormals[address] = normal.x;
      rowNormals[address + 1u] = normal.y;
      rowNormals[address + 2u] = normal.z;
    `})}function V(e,t,n,a){let{scene:o,frame:s,maximumTileSplats:c,output:l}=n,{normals:u,validity:d,status:{candidateOverflow:f}}=l,m=s.rowCount>0&&s.sceneRows.length>0;i(t,e,Object.values(o)),T(e,t,{"output.normals":u,"output.validity":d,"output.status.candidateOverflow":f,"frame.status.overflow":s.status.overflow,"frame.status.precisionCullCount":s.status.precisionCullCount,parameters:n.parameters,...m?{"frame.records":s.records,"frame.tileOffsets":s.tileOffsets,"frame.sceneRows":s.sceneRows,"frame.cameraParameters":s.cameraParameters,"scene.positions":s.cameraKind===`perspective`?o.positions:void 0,"scene.scales":o.scales,"scene.rotations":o.rotations}:{}}),m&&r(e.device,t,`oriented row normals`,s.rowCount*12,`use a smaller frame`);let{parameters:h,nodes:g}=E(e,`${t}-settings`,n.parameters??a),_=m?p(e,`${t}-row-normals`,`float32x3`,s.rowCount):void 0,v=ee({id:t,operation:L,frame:s,parameters:h,maximumTileSplats:c,includePreciseCompositing:!0,inputs:_?{rowNormals:_}:void 0,outputs:{normals:u,validity:d},candidateOverflow:f,declarations:w,initialize:`var blendX = vec2f(0.0);
      var blendY = vec2f(0.0);
      var blendZ = vec2f(0.0);`,visit:`let weightedNormal = weight * readRowNormals(row);
      addCompensated(&blendX, weightedNormal.x);
      addCompensated(&blendY, weightedNormal.y);
      addCompensated(&blendZ, weightedNormal.z);`,finish:`
      let blendedNormal = vec3f(getCompensated(blendX), getCompensated(blendY), getCompensated(blendZ));
      let squaredLength = dot(blendedNormal, blendedNormal);
      var normal = vec3f(0.0);
      var valid = 0u;
      if (hasPositiveWeight && splatReachesOpacity(remainingTransparency, readParameters(1u), roundingMask)
          && squaredLength > 1e-12 && isSplatFinite(squaredLength)) {
        normal = blendedNormal * inverseSqrt(squaredLength);
        valid = 1u;
      }
      writeNormals(index, normal);
      writeValidity(index, valid);
    `});return[...g,..._?[B(e,t,n,_,h)]:[],...j(e,v)]}function H(e,t,n){return`
struct DepthSample {
  point: vec3f,
  usable: bool,
}
const MAXIMUM_DEPTH_FLOAT: f32 = 0x1.fffffep127f;

fn isWithinDepthCutoff(depth: f32, centreDepth: f32, threshold: f32) -> bool {
  if (threshold < 0.0) { return true; }
  // Compare in depth units. When the difference could overflow, halve both depths
  // with a common binary scale to preserve inclusive cutoff ties.
  let largestDepth = max(abs(centreDepth), abs(depth));
  let multiplier = select(1.0, 0.5, largestDepth > MAXIMUM_DEPTH_FLOAT * 0.5);
  let scaledCentre = centreDepth * multiplier;
  let change = abs(depth * multiplier - scaledCentre);
  if (threshold > 1.0 &&
      abs(scaledCentre) > getScaledQuotient(MAXIMUM_DEPTH_FLOAT, threshold, 1.0, 0)) {
    return true;
  }
  return change <= threshold * abs(scaledCentre);
}

fn unprojectAxis(displacement: f32, depth: f32, scale: f32) -> f32 {
  let scaleWord = bitcast<u32>(scale);
  if (scaleWord < 0x00800000u) {
    // A positive subnormal camera scale is an integer multiple of 2^-149.
    let depthParts = frexp(depth);
    return getScaledQuotient(displacement * depthParts.fract, f32(scaleWord), 1.0, depthParts.exp + 149);
  }
  return ${n?`getSplatPerspectivePixelCoordinate(displacement, depth, scale)`:`getScaledQuotient(displacement, scale, 1.0, 0)`};
}
fn sampleDepth(pixel: vec2i, centreDepth: f32, threshold: f32, scale: vec2f) -> DepthSample {
  let missing = DepthSample(vec3f(0.0), false);
  if (any(pixel < vec2i(0)) || any(pixel >= vec2i(${e}, ${t}))) { return missing; }
  let pixelIndex = u32(pixel.y) * ${e}u + u32(pixel.x);
  let depth = depths[depthsOffset + pixelIndex];
  if (inputValidity[inputValidityOffset + pixelIndex] == 0u || !isSplatFinite(depth)
      ${n?`|| !(depth > 0.0)`:``}) { return missing; }
  if (!isWithinDepthCutoff(depth, centreDepth, threshold)) { return missing; }
  ${n?`
  let principalPoint = vec2f(camera[cameraOffset + ${h.principalPointX}u], camera[cameraOffset + ${h.principalPointY}u]);
  let displacement = vec2f(pixel) + vec2f(0.5) - principalPoint;
  if (!isSplatFinite(displacement.x) || !isSplatFinite(displacement.y)) { return missing; }
  let point = vec3f(
    unprojectAxis(displacement.x, depth, scale.x),
    unprojectAxis(displacement.y, depth, scale.y),
    depth
  );
  return DepthSample(point, isFiniteVector(point));`:`return DepthSample(vec3f(0.0, 0.0, depth), true);`}
}

fn getDepthNormal(pixel: vec2i, threshold: f32) -> vec3f {
  let scale = vec2f(camera[cameraOffset + ${h.scaleX}u], camera[cameraOffset + ${h.scaleY}u]);
  let words = bitcast<vec2u>(scale);
  if (any(words == vec2u(0u)) || any(words >= vec2u(0x7f800000u))) { return vec3f(0.0); }
  let centre = sampleDepth(pixel, 0.0, -1.0, scale);
  if (!centre.usable) { return vec3f(0.0); }
  let left = sampleDepth(pixel + vec2i(-1, 0), centre.point.z, threshold, scale);
  let right = sampleDepth(pixel + vec2i(1, 0), centre.point.z, threshold, scale);
  let up = sampleDepth(pixel + vec2i(0, -1), centre.point.z, threshold, scale);
  let down = sampleDepth(pixel + vec2i(0, 1), centre.point.z, threshold, scale);
  if (!(left.usable || right.usable) || !(up.usable || down.usable)) { return vec3f(0.0); }
  ${n?`
  let across = select(centre.point, right.point, right.usable) - select(centre.point, left.point, left.usable);
  let downward = select(centre.point, down.point, down.usable) - select(centre.point, up.point, up.usable);`:`
  // Orthographic tangents depend on the pixel spans only. The principal point
  // cancels before unprojection, even when two absolute positions round alike.
  let acrossSpan = select(1.0, 2.0, left.usable && right.usable);
  let downSpan = select(1.0, 2.0, up.usable && down.usable);
  let across = vec3f(unprojectAxis(acrossSpan, 1.0, scale.x), 0.0,
    select(centre.point.z, right.point.z, right.usable) - select(centre.point.z, left.point.z, left.usable));
  let downward = vec3f(0.0, unprojectAxis(downSpan, 1.0, scale.y),
    select(centre.point.z, down.point.z, down.usable) - select(centre.point.z, up.point.z, up.usable));`}
  let acrossScale = getLargestMagnitude(across);
  let downScale = getLargestMagnitude(downward);
  if (!isFiniteVector(across) || !isFiniteVector(downward)
      || acrossScale < MINIMUM_NORMAL_FLOAT || downScale < MINIMUM_NORMAL_FLOAT) { return vec3f(0.0); }
  let product = cross(across / acrossScale, downward / downScale);
  let squaredLength = dot(product, product);
  if (!(squaredLength >= MINIMUM_NORMAL_FLOAT)) { return vec3f(0.0); }
  let direction = ${n?`centre.point`:`vec3f(0.0, 0.0, 1.0)`};
  return faceCamera(product * inverseSqrt(squaredLength), direction);
}
`}function U(e,t,n,r){let{width:a,height:o,cameraKind:s,cameraParameters:c,depth:l,validity:u,parameters:d,depthLoss:f,depthStatusViews:p,output:{normals:m,validity:h,status:g}}=n,_=g?.candidateOverflow,v=f.length>1;i(t,e,Object.values(p)),T(e,t,{cameraParameters:c,depth:l,validity:u,parameters:d,...Object.fromEntries(f.map(({path:e,view:t})=>[e,t])),"output.normals":m,"output.validity":h,"output.status.candidateOverflow":_});let{parameters:y,nodes:b}=E(e,`${t}-settings`,d??r),S=f.map(({view:e},t)=>O(`depthStatus${t}`,e)),C=_?[...S,O(`candidateOverflow`,_,`read_write`)]:[],w=S.map(({name:e},t)=>`${e}[${e}Offset] ${f[t].lossWhenZero?`==`:`!=`} 0u`),D=_?`candidateOverflow[candidateOverflowOffset] = ${w.length?`select(0u, 1u, ${w.join(` || `)})`:`0u`};`:``,A=v?[k(e,{id:`${t}-depth-status`,operation:L,invocationCount:1,bindings:C,body:D})]:[],j=k(e,{id:`${t}-depth`,operation:L,invocationCount:a*o,bindings:[O(`camera`,c),O(`depths`,l),O(`inputValidity`,u),O(`parameters`,y),O(`normals`,m,`read_write`),O(`validity`,h,`read_write`),...v?[]:C],declarations:[M,R,x,H(a,o,s===`perspective`)].join(`
`),body:`
      ${!v&&D?`if (index == 0u) { ${D} }`:``}
      let pixel = vec2i(i32(index % ${a}u), i32(index / ${a}u));
      let cameraNormal = getDepthNormal(pixel, parameters[parametersOffset + 3u]);
      var normal = vec3f(0.0);
      var valid = 0u;
      if (any(cameraNormal != vec3f(0.0))) {
        let rotated = ${n.space===`scene`?`transpose(readViewRotation()) * cameraNormal`:`cameraNormal`};
        let squaredLength = dot(rotated, rotated);
        if (isSplatFinite(squaredLength) && squaredLength >= MINIMUM_NORMAL_FLOAT) {
          normal = rotated * inverseSqrt(squaredLength);
          valid = 1u;
        }
      }
      let address = normalsOffset + 3u * index;
      normals[address] = normal.x;
      normals[address + 1u] = normal.y;
      normals[address + 2u] = normal.z;
      validity[validityOffset + index] = valid;
    `});return[...b,...A,j]}var W=`gpu-splat-normals`,G=[`candidateOverflow`],K=[`overflow`,`candidateOverflow`,`complete`,`precisionCullCount`],q=[`width`,`height`,`depth`,`depthKind`,`validity`,`cameraKind`,`cameraParameters`];function J(e={},t=W){let{minimumAlpha:n=S,minimumOpacity:r=S,maximumSphericity:i=1,discontinuityThreshold:a}=e;return d(t,`minimumAlpha`,n,0,1),d(t,`minimumOpacity`,r,0,1),d(t,`maximumSphericity`,i,0,1),a!==void 0&&d(t,`discontinuityThreshold`,a,0),new Float32Array([n,r,i,a??-1])}function Y(e,t,n,r,i){c(n,[r],`${e} ${t}`),o(e,t,n,i)}function X(t,n,r,i){let o={"output.normals":n.normals,"output.validity":n.validity,"output.status.candidateOverflow":n.status?.candidateOverflow};u(t,o,i),Y(t,`output.normals`,n.normals,`float32x3`,r),Y(t,`output.validity`,n.validity,`uint32`,r),n.status&&Y(t,`output.status.candidateOverflow`,n.status.candidateOverflow,`uint32`,1);let s=new Map;for(let[n,r]of Object.entries(o)){if(!r)continue;let i=r.buffer.defaultBuffer?a(r.buffer.defaultBuffer):r.buffer,o=s.get(i);e(t,o===void 0,`${n} must use a different buffer from ${o}`),s.set(i,n)}}function Z(t,n){e(t,n!=null,`frame must be given`);let r=m(n,[`cameraKind`,`width`,`height`,`tileSize`,`rowCount`,`cameraParameters`,`records`,`tileOffsets`,`sceneRows`,`status`]),i={...r,status:y(t,r.status)},{frame:a}=v(t,i);return e(t,i.cameraKind!==`slice`,`frame.cameraKind must be perspective or orthographic`),a}function ue(t,n){e(t,n!=null,`output must be given`);let r=m(n,[`normals`,`validity`,`status`]);return r.status===void 0?r:(te(t,r.status,G),{...r,status:m(r.status,G)})}var Q=class{id;estimatedCommandNodeCount;spatialContext;props;literals;constructor(t){let n=m(t,[`id`,`method`,`space`,`spatialContext`,`parameters`,`output`]),r=n.id??W;this.id=r,e(r,n.method===`covariance`||n.method===`depth`,`method must be covariance or depth`),e(r,n.space===`camera`||n.space===`scene`,`space must be camera or scene`),this.spatialContext=f(r,n.spatialContext,{coordinateSpaces:[`planar`],metrics:[`native`],measure:`distance`}),n.parameters!==void 0&&Y(r,`parameters`,n.parameters,`float32`,4);let i={id:r,space:n.space,spatialContext:this.spatialContext,parameters:n.parameters},a=ue(r,n.output);if(n.method===`covariance`){let n=m(t,[`frame`,`scene`,`maximumTileSplats`,`minimumAlpha`,`minimumOpacity`,`maximumSphericity`]),c=Z(r,n.frame);e(r,n.scene!=null,`scene must be given`);let l=P(n.scene);o(r,`scene.positions`,l.positions,c.rowCount),N(r,l);let u=n.maximumTileSplats??4096;s(r,`maximumTileSplats`,u,1,C,`GPU_SPLAT_MAXIMUM_TILE_SPLATS`),e(r,a.status!==void 0,`output.status.candidateOverflow must be given`),X(r,a,c.width*c.height,{"scene.positions":l.positions,"scene.scales":l.scales,"scene.rotations":l.rotations,"scene.opacities":l.opacities,"scene.mask":l.mask,"scene.colors":l.colors,"scene.semanticIds":l.semanticIds,"frame.records":c.records,"frame.tileOffsets":c.tileOffsets,"frame.sceneRows":c.sceneRows,"frame.cameraParameters":c.cameraParameters,...Object.fromEntries(Object.entries(c.status).map(([e,t])=>[`frame.status.${e}`,t])),parameters:i.parameters});let d=c.rowCount>0&&c.sceneRows.length>0;this.estimatedCommandNodeCount=2+Number(i.parameters===void 0)+Number(d)+Number(d&&c.sceneRows.length>u),this.props={...n,...i,method:`covariance`,frame:c,scene:l,maximumTileSplats:u,output:{...a,status:a.status}},this.literals=J(i.parameters?{}:n,r)}else{let n=m(t,[`depthRaster`,...q,`depthStatus`,`discontinuityThreshold`]),{depthRaster:o}=n;o!==void 0&&(e(r,typeof o==`object`&&!!o,`depthRaster must be an object`),e(r,n.depthStatus===void 0&&q.every(e=>n[e]===void 0),`supply either depthRaster or raw depth views and metadata`));let s=o&&m(o,[...q,`status`]),{width:c,height:l,depth:u,depthKind:d,validity:f,cameraKind:p,cameraParameters:h}=s??n;g(r,c,l),e(r,d===`z`,`depthKind must be 'z' for depth normals`),e(r,p===`perspective`||p===`orthographic`,`cameraKind must be perspective or orthographic`),Y(r,`cameraParameters`,h,`float32`,24),Y(r,`depth`,u,`float32`,c*l),Y(r,`validity`,f,`uint32`,c*l);let v=s?`depthRaster.status`:`depthStatus`,y=_(r,v,s?s.status:n.depthStatus,K);s&&b(r,v,y);let x=K.flatMap(e=>{let t=y[e];return t===void 0?[]:[{path:`${v}.${e}`,view:t,lossWhenZero:e===`complete`}]});e(r,x.length===0||a.status!==void 0,`output.status.candidateOverflow is required with ${v}`);let S=Object.fromEntries(Object.entries(y).map(([e,t])=>[`${v}.${e}`,t]));X(r,a,c*l,{depth:u,validity:f,cameraParameters:h,...S,parameters:i.parameters}),this.props={...i,method:`depth`,width:c,height:l,depth:u,validity:f,cameraKind:p,cameraParameters:h,depthLoss:x,depthStatusViews:S,output:a},this.estimatedCommandNodeCount=1+Number(i.parameters===void 0)+Number(x.length>1),this.literals=J(i.parameters?{}:n,r)}l(r,this.estimatedCommandNodeCount)}getCommandNodes(e){let{props:t,id:n,literals:r}=this;return t.method===`covariance`?V(e,n,t,r):U(e,n,t,r)}},$=180/Math.PI,de=F({parameters:le,caption:`Synthetic survey. RGB encodes east, north and up. Probe slope and downslope aspect.`,createInputs:({aspect:e,world:t})=>{let n=ce(e);return{data:n,world:t,grid:se(n)}},build(e,{data:r,grid:i},a){let{scene:o}=ae(e,r),{width:s,height:c}=i,l=oe(e,{id:`frame`,scene:o,cameraKind:`orthographic`,pairsPerRow:8,width:s,height:c});l.writeCamera(ie(r,i));let u=s*c,d=e.allocate(`normals`,`float32x3`,u),f=e.allocate(`normal-validity`,`uint32`,u),p=I(e,`normals`,[`candidateOverflow`]),m={normals:d.view,validity:f.view,status:p.views},h={normals:d,...p.buffers};if(a.method===1){let r=e.allocate(`expected-depth`,`float32`,u),i=e.allocate(`depth-validity`,`uint32`,u),a=I(e,`depth`,[`candidateOverflow`]),o=e.upload(`depth-settings`,`float32`,t()),s=new n({frame:l.port,parameters:o.view,output:{expected:{depth:r.view,validity:i.view},status:a.views}});return e.graph.add(s),e.graph.add(new Q({method:`depth`,space:`scene`,depthRaster:s.port.expected,output:m})),{outputs:h,update:e=>o.write(t({minimumOpacity:e.minimumOpacity}))}}let g=e.upload(`normal-settings`,`float32`,J());return e.graph.add(new Q({method:`covariance`,space:`scene`,frame:l.port,scene:o,parameters:g.view,output:m})),{outputs:h,update:e=>g.write(J({minimumOpacity:e.minimumOpacity}))}},rebuildOn:[`method`],buildCache:2,interaction:{kind:`probe`,hint:`probe surface slope`,rest:[.5,.5],resolve(e,{inputs:t,outputs:n,peek:r}){let{grid:i,world:a}=t,{column:o,row:s,index:c}=ne(i,a,e.x,e.y),l=re(i,a,o,s),u=r(n.normals),d=r(n.candidateOverflow)?.[0]?` (overflow)`:``,f=[{shape:`crosshair`,at:l,size:6}];if(!u)return{glyphs:f,readout:`normal …${d}`};let p=u[c*3],m=u[c*3+1],h=u[c*3+2],g=Math.hypot(p,m);if(g===0&&h===0)return{glyphs:f,readout:`normal unavailable${d}`};let _=h<0?-1:1,v=Math.round(Math.atan2(g,Math.abs(h))*$),y=Math.round(Math.atan2(_*p,_*m)*$);return{glyphs:f,readout:`slope ${v}°${d} · aspect ${g<1e-6?`flat`:`${(y+360)%360}°`}`}}},draw:({inputs:e,outputs:t})=>[{layer:`image`,colors:t.normals,encoding:`normal`,columns:e.grid.width,rows:e.grid.height}]});export{de as default};