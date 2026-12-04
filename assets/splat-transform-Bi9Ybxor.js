import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{d as t,n}from"./construction-snapshot-DoJVhTks.js";import{t as r}from"./gpu-reduction-3lRYdrui.js";import{b as i}from"./spatial-context-DmS4L1rK.js";import{C as a,D as o,N as s,_ as c,j as l,v as u,w as d,x as f}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as p}from"./graph-chunk-dispatch-DLy3DHz3.js";import{s as m,t as h}from"./wgsl-kernel-nodes-fscJqtt3.js";import{a as g,i as _,n as v,r as y,t as b}from"./gpu-splat-transform-validity-BHWUPHmM.js";import{a as x,i as S,n as C,r as w,t as T}from"./splat-scene-BBLMb_cA.js";import{n as E}from"./define-run-CmSjKmXo.js";import{d as D,i as O,o as k,s as A}from"./pointer-overlay-BrluZLp7.js";import{r as j}from"./text-fVlFSh6m.js";import{n as M,r as N}from"./display-DupAEhRQ.js";import{l as P,r as F}from"./graph-k_NDdRny.js";import{c as I,i as L,o as R,t as z}from"./scene-B2czsKer.js";import{vn as B}from"./entry-preview-BpX85BBF.js";var V=`gpu-splat-transform`,H=[`invalidCount`];function U(t){let n=t.rotation;e(V,n?.length===4,`rotation must have four finite quaternion components`);let r=[n[0],n[1],n[2],n[3]],i=g(V,`rotation`,r),a=x(r),o=[0,4,8].some(e=>Math.abs(a[e])<=2**-12)?y(V,`rotation`,r):i;f(V,`scale`,t.scale),e(V,Math.fround(t.scale)>0,`scale must be positive in float32`),e(V,t.translation?.length===3,`translation must have three components`);for(let[e,n]of t.translation.entries())f(V,`translation[${e}]`,n);return new Float32Array([...o,t.scale,...t.translation])}var W=class{id;estimatedCommandNodeCount;props;constructor(t){let r=n(t,[`id`,`scene`,`parameters`,`spatialContext`,`output`]),a=r.id??V;this.id=a,e(a,r.scene!=null,`scene must be given`);let o=T(r.scene),f=C(a,o);c(a,`scene.positions.length`,f,0,b,`GPU_SPLAT_TRANSFORM_MAXIMUM_ROWS`),l(r.parameters,[`float32`],`${a} parameters`),s(a,`parameters`,r.parameters,8),e(a,r.output!=null,`output must be given`);let p=n(r.output,[`positions`,`scales`,`rotations`,`status`]);w(a,p.status,H);let m=n(p.status,H),h={"output.positions":p.positions,"output.scales":p.scales,"output.rotations":p.rotations,"output.status.invalidCount":m.invalidCount};l(p.positions,[`float32x3`],`${a} output.positions`),l(p.scales,[`float32x3`],`${a} output.scales`),l(p.rotations,[`float32x4`],`${a} output.rotations`),l(m.invalidCount,[`uint32`],`${a} output.status.invalidCount`),s(a,`output.positions`,p.positions,f),s(a,`output.scales`,p.scales,f),s(a,`output.rotations`,p.rotations,f),s(a,`output.status.invalidCount`,m.invalidCount,1),d(a,h,{...Object.fromEntries(Object.entries(o).map(([e,t])=>[`scene.${e}`,t])),parameters:r.parameters});for(let[e,t]of Object.entries(h))d(a,{[e]:t},Object.fromEntries(Object.entries(h).filter(([t])=>t!==e)));this.props=Object.freeze({...r,scene:o,spatialContext:i(a,r.spatialContext,{coordinateSpaces:[`planar`],metrics:[`native`]}),output:Object.freeze({...p,status:m})}),this.estimatedCommandNodeCount=f===0?1:2+_(f),u(a,this.estimatedCommandNodeCount)}getCommandNodes(e){let{scene:n,parameters:i,output:s}=this.props,c=n.positions.length,l=s.status.invalidCount,u=`GPUSplatTransform`;if(o(this.id,e,[...Object.values(n),i,s.positions,s.scales,s.rotations,l]),c===0)return p(e,this.id,{"output.status.invalidCount":l}),[h(e,{id:`${this.id}-clear-invalid`,operation:u,view:l,type:`u32`,value:`0u`})];p(e,this.id,{"scene.positions":n.positions,"scene.scales":n.scales,"scene.rotations":n.rotations,"scene.opacities":n.opacities,"scene.mask":n.mask,parameters:i,"output.positions":s.positions,"output.scales":s.scales,"output.rotations":s.rotations,"output.status.invalidCount":l}),a(e.device,this.id,`row flags`,c*4,`reduce scene.positions.length`);let d=t(e,`${this.id}-invalid-rows`,`uint32`,c),f=t(e,`${this.id}-eligible-rows`,`uint32`,c);return[v(e,this.id,u,n,d,f),m(e,{id:`${this.id}-apply`,operation:u,invocationCount:c,bindings:[{name:`positions`,view:n.positions,type:`u32`,access:`read`},{name:`scales`,view:n.scales,type:`u32`,access:`read`},{name:`rotations`,view:n.rotations,type:`u32`,access:`read`},{name:`parameters`,view:i,type:`f32`,access:`read`},{name:`eligibleRows`,view:f,type:`u32`,access:`read`},{name:`outputPositions`,view:s.positions,type:`u32`,access:`read_write`},{name:`outputScales`,view:s.scales,type:`u32`,access:`read_write`},{name:`outputRotations`,view:s.rotations,type:`u32`,access:`read_write`}],declarations:S,body:`let positionIndex = positionsOffset + 3u * index;
let scaleIndex = scalesOffset + 3u * index;
let rotationIndex = rotationsOffset + 4u * index;
var position = vec3u(positions[positionIndex], positions[positionIndex + 1u], positions[positionIndex + 2u]);
var scale = vec3u(scales[scaleIndex], scales[scaleIndex + 1u], scales[scaleIndex + 2u]);
var rotation = vec4u(rotations[rotationIndex], rotations[rotationIndex + 1u], rotations[rotationIndex + 2u], rotations[rotationIndex + 3u]);
if (eligibleRows[eligibleRowsOffset + index] != 0u) {
  let rotationWords = vec4f(parameters[parametersOffset], parameters[parametersOffset + 1u], parameters[parametersOffset + 2u], parameters[parametersOffset + 3u]);
  let frameRotation = getSplatUnitQuaternion(rotationWords);
  let multiplier = parameters[parametersOffset + 4u];
  let translation = vec3f(parameters[parametersOffset + 5u], parameters[parametersOffset + 6u], parameters[parametersOffset + 7u]);
  // Keep the established second normalization for the base matrix. Only the shared
  // diagonal correction uses the original packed component ratios.
  let axes = correctSplatRotationDiagonal(rotationWords,
    getSplatRotationFromUnitQuaternion(getSplatUnitQuaternion(frameRotation)));
  let sourcePosition = bitcast<vec3f>(position);
  var rotatedPosition: vec3f;
  if (multiplier < 1.0) {
    // Scale first so a representable shrinking transform can rotate near-limit coordinates.
    rotatedPosition = axes * (sourcePosition * multiplier);
  } else {
    rotatedPosition = (axes * sourcePosition) * multiplier;
  }
  position = bitcast<vec3u>(rotatedPosition + translation);
  scale = bitcast<vec3u>(multiplier * bitcast<vec3f>(scale));
  // The shared normalizer decodes significands before arithmetic to preserve subnormals.
  let source = getSplatUnitQuaternion(bitcast<vec4f>(rotation));
  let product = getSplatUnitQuaternion(vec4f(
    frameRotation.x * source.x - dot(frameRotation.yzw, source.yzw),
    frameRotation.x * source.yzw + source.x * frameRotation.yzw + cross(frameRotation.yzw, source.yzw)
  ));
  let negative = product.x < 0.0
    || (product.x == 0.0 && (product.y < 0.0
      || (product.y == 0.0 && (product.z < 0.0 || (product.z == 0.0 && product.w < 0.0)))));
  let canonical = select(product, -product, negative);
  rotation = bitcast<vec4u>(select(canonical, vec4f(0.0), canonical == vec4f(0.0)));
}
let targetPositionIndex = outputPositionsOffset + 3u * index;
let targetScaleIndex = outputScalesOffset + 3u * index;
let targetRotationIndex = outputRotationsOffset + 4u * index;
outputPositions[targetPositionIndex] = position.x;
outputPositions[targetPositionIndex + 1u] = position.y;
outputPositions[targetPositionIndex + 2u] = position.z;
outputScales[targetScaleIndex] = scale.x;
outputScales[targetScaleIndex + 1u] = scale.y;
outputScales[targetScaleIndex + 2u] = scale.z;
outputRotations[targetRotationIndex] = rotation.x;
outputRotations[targetRotationIndex + 1u] = rotation.y;
outputRotations[targetRotationIndex + 2u] = rotation.z;
outputRotations[targetRotationIndex + 3u] = rotation.w;`}),...new r({id:`${this.id}-invalid-count`,input:d,output:l,operation:`sum`}).getCommandNodes(e)]}};function G(e){let t=[{landCover:z.building,location:e.huts[0]},{landCover:z.forest,location:e.forests[3]},{landCover:z.mast,location:e.summit}];return Uint32Array.from(t,({landCover:t,location:[n,r]})=>{let i=-1,a=1/0;for(let o=0;o<e.count;o++){if(e.semanticIds[o]!==t)continue;let s=(e.positions[o*3]-n)**2+(e.positions[o*3+1]-r)**2;s<a&&(i=o,a=s)}if(i<0)throw Error(`Splat transform landmark class ${t} is missing`);return i})}function K(e,t,n,r){let i=e.upload(`landmark-rows`,`uint32`,t),a=e.allocate(`landmark-links`,`float32x4`,t.length),o=e.allocate(`landmark-starts`,`float32x2`,t.length),s=e.allocate(`landmark-ends`,`float32x2`,t.length);return M(e,{id:`link-landmarks`,count:t.length,bindings:{landmarkRows:{buffer:i,type:`u32`,access:`read`},original:{buffer:n,type:`f32`,access:`read`},transformed:{buffer:r,type:`f32`,access:`read`},links:{buffer:a,type:`f32`,access:`read_write`},starts:{buffer:o,type:`f32`,access:`read_write`},ends:{buffer:s,type:`f32`,access:`read_write`}},body:`let pointWord = 2u * landmarkRows[landmarkRowsOffset + index];
let linkWord = linksOffset + 4u * index;
let startEast = original[originalOffset + pointWord];
let startNorth = original[originalOffset + pointWord + 1u];
let endEast = transformed[transformedOffset + pointWord];
let endNorth = transformed[transformedOffset + pointWord + 1u];
links[linkWord] = startEast;
links[linkWord + 1u] = startNorth;
links[linkWord + 2u] = endEast;
links[linkWord + 3u] = endNorth;
starts[startsOffset + 2u * index] = startEast;
starts[startsOffset + 2u * index + 1u] = startNorth;
ends[endsOffset + 2u * index] = endEast;
ends[endsOffset + 2u * index + 1u] = endNorth;`}),{links:a,starts:o,ends:s}}var q=A(B,`rotation`),J=A(B,`scale`),Y=O(B,{hint:`turn the scene`,anchor:({inputs:e})=>I(e,0,0),angle:`rotation`,convention:`math`}),X=E({parameters:B,caption:`Lines pair synthetic mountain landmarks. Dot color shows transformed elevation in metres.`,createInputs:({aspect:e})=>L(e),build(e,t){let n=P(e,t),r=e.allocate(`similarity`,`float32`,8),i=e.allocate(`transformed-centres`,`float32x3`,t.count),a=e.allocate(`transformed-scales`,`float32x3`,t.count),o=e.allocate(`transformed-rotations`,`float32x4`,t.count),s=F(e,`transform`,[`invalidCount`]);e.graph.add(new W({scene:n.scene,parameters:r.view,output:{positions:i.view,scales:a.view,rotations:o.view,status:s.views}}));let c=N(e,`original`,t,n.positions),l=N(e,`transformed`,t,i);return{outputs:{original:c,transformed:l,landmarks:K(e,G(t),c.positions,l.positions),...s.buffers},update:e=>{let t=e.rotation*Math.PI/360;r.write(U({rotation:[Math.cos(t),0,0,Math.sin(t)],scale:e.scale,translation:[e.translation,0,0]}))}}},interaction:{...Y,rest({inputs:e,toUnit:t}){let{min:n,max:r,default:i}=J,a=Math.hypot(e.extent.halfEast,e.extent.halfNorth)*(i-n)/(r-n),o=q.default*Math.PI/180;return t(I(e,a*Math.cos(o),a*Math.sin(o)))},resolve(e,t){let n=Y.resolve(e,t),{inputs:r}=t,{min:i,max:a}=J,o=Math.hypot(r.extent.halfEast,r.extent.halfNorth),[s,c]=R(r,e.x,e.y),l=k(Math.hypot(s,c)/o,0,1),u=D(J,i+l*(a-i)),d=n.values?.rotation??t.values.rotation,f=t.peek(t.outputs.invalidCount)?.[0],p=f?` (${f} invalid)`:``;return{...n,values:{...n.values,scale:u},readout:`rotation ${d}°${p} · scale ${u.toFixed(2)}×`}}},draw:({outputs:e,theme:t})=>[{layer:`dots`,context:!0,positions:e.original.positions,values:e.original.elevations,range:[-120,430],alpha:.65,radius:1.5},{layer:`dots`,positions:e.transformed.positions,values:e.transformed.elevations,range:[-180,320],radius:2.4},{layer:`lines`,segments:e.landmarks.links,color:[...t.ink,.65],radius:1},{layer:`dots`,positions:e.landmarks.starts,color:[...t.ink,1],radius:4.5},{layer:`dots`,positions:e.landmarks.ends,color:[...t.categories[3],1],radius:5.5},{layer:`text`,...j({entries:[{label:`Source landmark`,swatch:t.ink},{label:`Moved landmark`,swatch:t.categories[3]}]})}]});export{X as default};