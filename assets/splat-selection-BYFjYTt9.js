import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{d as t,n}from"./construction-snapshot-DoJVhTks.js";import{t as r}from"./gpu-reduction-3lRYdrui.js";import{b as i}from"./spatial-context-DmS4L1rK.js";import{C as a,D as o,N as s,_ as c,j as l,v as u,w as d,x as f}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as p}from"./graph-chunk-dispatch-DLy3DHz3.js";import{s as m,t as h}from"./wgsl-kernel-nodes-fscJqtt3.js";import{i as g,n as _,r as v,t as y}from"./gpu-splat-transform-validity-BHWUPHmM.js";import{i as b,n as x,r as S,t as C}from"./splat-scene-BBLMb_cA.js";import{n as w}from"./define-run-CmSjKmXo.js";import{r as T}from"./text-fVlFSh6m.js";import{r as E}from"./display-DupAEhRQ.js";import{l as D,r as O}from"./graph-k_NDdRny.js";import{c as k,i as A,n as j,o as M,r as N,s as P,t as F}from"./scene-B2czsKer.js";import{Nn as I}from"./entry-preview-BpX85BBF.js";var L=`gpu-splat-selection`,R=[`keptCount`,`invalidCount`],z=20,B=19,V=18;function H(t,n){if(e(t,n!=null,`criteria must be given`),n.classes){let{mode:r,capacity:i}=n.classes;e(t,r===`include`||r===`exclude`,`criteria.classes.mode must be 'include' or 'exclude'`),c(t,`criteria.classes.capacity`,i,0,32,`GPU_SPLAT_SELECTION_MAXIMUM_CLASSES`)}}function U(t,n,r){e(L,n?.length===r,`${t} must have ${r} components`);for(let e=0;e<r;e++)f(L,`${t}[${e}]`,n[e])}function W(t,n,r){U(t,n,2),e(L,n[0]>=0&&n[0]<=n[1]&&(!r||n[1]<=1),`${t} must be an ordered inclusive interval ${r?`in [0, 1]`:`of nonnegative scales`}`)}function G(t,n){H(L,t);let r=new Uint32Array(52),i=new Float32Array(r.buffer);if(t.box){let t=n.box;e(L,t!=null,`box must be given when criteria.box is enabled`),U(`box.center`,t.center,3),U(`box.halfSizes`,t.halfSizes,3),e(L,t.halfSizes.every(e=>e>=0),`box.halfSizes must be nonnegative`),i.set(t.center,0),i.set(t.halfSizes,3),i.set(v(L,`box.rotation`,t.rotation),6)}if(t.sphere){let t=n.sphere;e(L,t!=null,`sphere must be given when criteria.sphere is enabled`),U(`sphere.center`,t.center,3),f(L,`sphere.radius`,t.radius),e(L,t.radius>=0,`sphere.radius must be nonnegative`),i.set(t.center,10),i[13]=t.radius}if(t.opacityRange){let t=n.opacityRange;e(L,t!=null,`opacityRange must be given when criteria.opacityRange is enabled`),W(`opacityRange`,t,!0),i.set(t,14)}if(t.largestScaleRange){let t=n.largestScaleRange;e(L,t!=null,`largestScaleRange must be given when criteria.largestScaleRange is enabled`),W(`largestScaleRange`,t,!1),i.set(t,16)}let a=n.supportSigma??3;if(f(L,`supportSigma`,a),e(L,a>=0,`supportSigma must be nonnegative`),i[V]=a,t.classes){let e=n.classIds??[];c(L,`classIds.length`,e.length,0,t.classes.capacity,`criteria.classes.capacity`);for(let t=0;t<e.length;t++)c(L,`classIds[${t}]`,e[t],0);r[B]=e.length,r.set(e,z)}return r}var K=class{id;estimatedCommandNodeCount;props;constructor(t){let r=n(t,[`id`,`scene`,`criteria`,`regionMode`,`parameters`,`spatialContext`,`output`]),a=r.id??L;this.id=a,e(a,r.criteria!=null,`criteria must be given`);let o=n(r.criteria,[`box`,`sphere`,`opacityRange`,`largestScaleRange`,`classes`]),f=Object.freeze({...o,classes:o.classes?n(o.classes,[`mode`,`capacity`]):void 0});H(a,f);let p=r.regionMode??`centers`;e(a,p===`centers`||p===`extent`,`regionMode must be 'centers' or 'extent'`),e(a,r.scene!=null,`scene must be given`);let m=C(r.scene),h=x(a,m,{semanticIds:!!f.classes});c(a,`scene.positions.length`,h,0,y,`GPU_SPLAT_TRANSFORM_MAXIMUM_ROWS`),l(r.parameters,[`uint32`],`${a} parameters`),s(a,`parameters`,r.parameters,52),e(a,r.output!=null,`output must be given`);let _=n(r.output,[`mask`,`status`]);S(a,_.status,R);let v=n(_.status,R),b={"output.mask":_.mask,"output.status.keptCount":v.keptCount,"output.status.invalidCount":v.invalidCount};for(let[e,t]of Object.entries(b))l(t,[`uint32`],`${a} ${e}`),s(a,e,t,e===`output.mask`?h:1),d(a,{[e]:t},Object.fromEntries(Object.entries(b).filter(([t])=>t!==e)));d(a,b,{...Object.fromEntries(Object.entries(m).map(([e,t])=>[`scene.${e}`,t])),parameters:r.parameters}),this.props=Object.freeze({...r,scene:m,criteria:f,regionMode:p,spatialContext:i(a,r.spatialContext,{coordinateSpaces:[`planar`],metrics:[`native`]}),output:Object.freeze({..._,status:v})}),this.estimatedCommandNodeCount=h===0?2:2+2*g(h),u(a,this.estimatedCommandNodeCount)}getCommandNodes(e){let{scene:n,criteria:i,parameters:s,output:c}=this.props,l=this.props.regionMode===`extent`,u=n.positions.length,{keptCount:d,invalidCount:f}=c.status,g=`GPUSplatSelection`,v={"output.status.keptCount":d,"output.status.invalidCount":f};if(o(this.id,e,[...Object.values(n),s,c.mask,d,f]),u===0)return p(e,this.id,v),Object.entries(v).map(([t,n])=>h(e,{id:`${this.id}-clear-${t}`,operation:g,view:n,type:`u32`,value:`0u`}));let y=!!(i.box||i.sphere),x=!(!i.sphere||l),S=!!(i.largestScaleRange||l&&y),C=y||S||i.opacityRange||i.classes,w=i.classes?n.semanticIds:void 0;p(e,this.id,{...v,"scene.positions":n.positions,"scene.scales":n.scales,"scene.rotations":n.rotations,"scene.opacities":n.opacities,"scene.mask":n.mask,"scene.semanticIds":w,parameters:C?s:void 0,"output.mask":c.mask}),a(e.device,this.id,`invalid row flags`,u*4,`reduce scene.positions.length`);let T=t(e,`${this.id}-invalid-rows`,`uint32`,u),E=`let sphereDelta = getSelectionDisplacement(position, readParameterVector(10u));
let sphereRadius = readParameter(13u) * sphereDelta.w;
let sphereSupport = getSelectionSupport(supportSigma, supportScale, sphereDelta.w);
if (!isWithinSelectionRadius(sphereDelta.xyz, sphereRadius, sphereSupport)) { return; }`,D=l?E:`// Subtraction can flush a nonzero subnormal displacement. Read the stored words.
if ((parameters[parametersOffset + 13u] & 0x7fffffffu) == 0u) {
  let sphereCenterWords = vec3u(parameters[parametersOffset + 10u], parameters[parametersOffset + 11u], parameters[parametersOffset + 12u]);
  let zero = vec3u(0u);
  let magnitudeMask = vec3u(0x7fffffffu);
  let canonicalPosition = select(positionWords, zero, (positionWords & magnitudeMask) == zero);
  let canonicalCenter = select(sphereCenterWords, zero, (sphereCenterWords & magnitudeMask) == zero);
  if (!all(canonicalPosition == canonicalCenter)) { return; }
} else {
${E}
}`;return[_(e,this.id,g,n,T),m(e,{id:`${this.id}-select`,operation:g,invocationCount:u,bindings:[{name:`invalidRows`,view:T,type:`u32`,access:`read`},{name:`outputMask`,view:c.mask,type:`u32`,access:`read_write`},...C?[{name:`parameters`,view:s,type:`u32`,access:`read`}]:[],...y?[{name:`positions`,view:n.positions,type:x?`u32`:`f32`,access:`read`}]:[],...S?[{name:`scales`,view:n.scales,type:`f32`,access:`read`}]:[],...i.opacityRange?[{name:`opacities`,view:n.opacities,type:`f32`,access:`read`}]:[],...n.mask?[{name:`sceneMask`,view:n.mask,type:`u32`,access:`read`}]:[],...w?[{name:`semanticIds`,view:w,type:`u32`,access:`read`}]:[]],declarations:C?`${b}
fn readParameter(word: u32) -> f32 {
  return bitcast<f32>(parameters[parametersOffset + word]);
}
fn readParameterVector(word: u32) -> vec3f {
  return vec3f(readParameter(word), readParameter(word + 1u), readParameter(word + 2u));
}
fn getSelectionDisplacement(position: vec3f, center: vec3f) -> vec4f {
  let delta = position - center;
  // Leave room for the rotation, norm and radius addition at the upper end of float32.
  if (any(abs(delta) > vec3f(0x1p125))
      || !isSplatFinite(delta.x) || !isSplatFinite(delta.y) || !isSplatFinite(delta.z)) {
    return vec4f(position * 0.25 - center * 0.25, 0.25);
  }
  return vec4f(delta, 1.0);
}
fn getSelectionBoxDisplacement(delta: vec3f, rotation: vec4f) -> vec3f {
  let axes = getSplatRotationMatrix(rotation);
  let magnitudes = abs(rotation.yzw);
  let activeAxes = u32(magnitudes.x > 0.0) + u32(magnitudes.y > 0.0) + u32(magnitudes.z > 0.0);
  if (activeAxes == 1u && abs(rotation.x) == max(max(magnitudes.x, magnitudes.y), magnitudes.z)) {
    // Compare exact axis-aligned box faces directly in scene coordinates. Even with an
    // exact zero diagonal, a rounded off-diagonal can move a point across a face.
    return vec3f(dot(sign(axes[0]), delta), dot(sign(axes[1]), delta), dot(sign(axes[2]), delta));
  }
  return transpose(axes) * delta;
}
fn isWithinSelectionRadius(delta: vec3f, radius: f32, support: f32) -> bool {
  let lengths = abs(delta);
  let planarMaximum = max(lengths.x, lengths.y);
  let major = max(planarMaximum, lengths.z);
  let minor = vec2f(min(lengths.x, lengths.y), min(planarMaximum, lengths.z));
  if (major == 0.0 || !isSplatFinite(support)) { return true; }
  let baseRadius = max(radius, support);
  let padding = min(radius, support);
  if (major == baseRadius && padding == 0.0) { return all(minor == vec2f(0.0)); }

  // Square only after rescaling all lengths by the same power of two. Compare the
  // minor-axis squares against the factored difference (base + padding)^2 - major^2.
  // Keeping padding separate preserves a small support at a large region boundary.
  let shift = clamp(-frexp(max(major, baseRadius)).exp, -126, 126);
  let wide = ldexp(major, shift);
  let base = ldexp(baseRadius, shift);
  let extra = ldexp(padding, shift);
  let sides = ldexp(minor, vec2i(shift));
  let sideSquares = dot(sides, sides);
  let gap = ldexp(baseRadius - major, shift);
  if (major > baseRadius) {
    return sideSquares <= (extra + gap) * (base + wide + extra);
  }
  return sideSquares - gap * (base + wide) <= extra * (2.0 * base + extra);
}
fn getSelectionSupport(sigma: f32, scale: f32, factor: f32) -> f32 {
  // Scale the larger operand first so a small scale or sigma does not underflow prematurely.
  return (max(sigma, scale) * factor) * min(sigma, scale);
}`:``,body:`outputMask[outputMaskOffset + index] = 0u;
if (invalidRows[invalidRowsOffset + index] != 0u${n.mask?` || sceneMask[sceneMaskOffset + index] == 0u`:``}) { return; }
${S?`let scaleIndex = scalesOffset + 3u * index;
let largestScale = max(max(scales[scaleIndex], scales[scaleIndex + 1u]), scales[scaleIndex + 2u]);
${i.largestScaleRange?`if (largestScale < readParameter(16u) || largestScale > readParameter(17u)) { return; }`:``}`:``}
${i.opacityRange?`let opacity = opacities[opacitiesOffset + index];
if (opacity < readParameter(14u) || opacity > readParameter(15u)) { return; }`:``}
${i.box||i.sphere?`let positionIndex = positionsOffset + 3u * index;
${i.sphere&&!l?`let positionWords = vec3u(positions[positionIndex], positions[positionIndex + 1u], positions[positionIndex + 2u]);
let position = bitcast<vec3f>(positionWords);`:`let position = vec3f(positions[positionIndex], positions[positionIndex + 1u], positions[positionIndex + 2u]);`}
${l?`let supportSigma = readParameter(${V}u);
let supportScale = largestScale;`:`let supportSigma = 0.0; let supportScale = 0.0;`}
${i.box?`let boxDelta = getSelectionDisplacement(position, readParameterVector(0u));
let boxRotation = vec4f(readParameter(6u), readParameter(7u), readParameter(8u), readParameter(9u));
let boxExcess = abs(getSelectionBoxDisplacement(boxDelta.xyz, boxRotation)) - readParameterVector(3u) * boxDelta.w;
let boxSupport = getSelectionSupport(supportSigma, supportScale, boxDelta.w);
if (!isWithinSelectionRadius(max(boxExcess, vec3f(0.0)), 0.0, boxSupport)) { return; }`:``}
${i.sphere?D:``}
`:``}
${i.classes?`let semanticId = semanticIds[semanticIdsOffset + index];
let classCount = min(parameters[parametersOffset + ${B}u], ${i.classes.capacity}u);
var classMatches = false;
for (var classIndex = 0u; classIndex < classCount; classIndex++) {
  if (semanticId == parameters[parametersOffset + ${z}u + classIndex]) {
    classMatches = true;
    break;
  }
}
if (classMatches != bool(${Number(i.classes.mode===`include`)}u)) { return; }`:``}
outputMask[outputMaskOffset + index] = 1u;`}),...new r({id:`${this.id}-kept-count`,input:c.mask,output:d,operation:`sum`}).getCommandNodes(e),...new r({id:`${this.id}-invalid-count`,input:T,output:f,operation:`sum`}).getCommandNodes(e)]}},q={box:!0,opacityRange:!0},J=j.map((e,t)=>t===F.snow?[.56,.72,.82]:e),Y=T({title:`Source land cover`,entries:N.map((e,t)=>({label:e,swatch:J[t]}))}),X=w({parameters:I,caption:`Move the full-height box on the synthetic survey. opacityRange sets the opacity floor.`,createInputs:({aspect:e})=>({data:A(e),center:[0,0]}),build(e,{data:t,center:n}){let r=D(e,t),i=e.allocate(`selection`,`uint32`,52),a=e.allocate(`keep-mask`,`uint32`,t.count),o=O(e,`selection`,[`keptCount`,`invalidCount`]);e.graph.add(new K({scene:r.scene,criteria:q,parameters:i.view,output:{mask:a.view,status:o.views}}));let s=E(e,`original`,t,r.positions),c=E(e,`selected`,t,r.positions,a),{bottom:l,top:u}=t.extent;return{outputs:{original:s,selected:c,classes:r.semanticIds,...o.buffers},update:e=>i.write(G(q,{box:{center:[n[0],n[1],(u+l)/2],halfSizes:[e.halfSizes,e.halfSizes,(u-l)/2],rotation:[1,0,0,0]},opacityRange:[e.opacityRange,1]}))}},interaction:{kind:`window`,hint:`move the box`,rest:({inputs:e,toUnit:t})=>t(k(e.data,0,0)),resolve(e,{inputs:{data:t,center:n},outputs:r,values:i,peek:a}){let[o,s]=M(t,e.x,e.y).map(Math.round),c=n[0]!==o||n[1]!==s;n[0]=o,n[1]=s;let l=k(t,o,s),{halfSizes:u,opacityRange:d}=i,f=u/P(t),p=a(r.keptCount)?.[0],m=a(r.invalidCount)?.[0],h=m?` (${m} invalid)`:``,g=`keptCount ${p??`…`}${h} · halfSizes ${u} m E/N`;return{rerun:c,glyphs:[{shape:`box`,minimum:[l[0]-f,l[1]-f],maximum:[l[0]+f,l[1]+f]},{shape:`crosshair`,at:l,size:5}],readout:`${g} · opacityRange [${d}, 1]`}}},draw:({outputs:e})=>[{layer:`dots`,context:!0,positions:e.original.positions,values:e.original.elevations,range:[-120,420],alpha:.65,radius:1.65},{layer:`dots`,positions:e.selected.positions,values:e.classes,categories:J,range:[0,N.length-1],radius:2.7},{layer:`text`,...Y}]});export{X as default};