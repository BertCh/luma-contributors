import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{s as t}from"./wgsl-kernel-nodes-fscJqtt3.js";import{i as n}from"./splat-scene-BBLMb_cA.js";var r=8388608;function i(e){return 1+Math.max(1,Math.ceil(Math.log2(e)/8))}function a(t,n,r){e(t,r?.length===4&&r.every(Number.isFinite),`${n} must have four finite quaternion components`);let i=Math.max(...r.map(Math.abs));return e(t,i>0,`${n} must have nonzero quaternion length`),i}function o(e,t,n){let r=a(e,t,n),i=n.map(e=>e/r),o=Math.hypot(...i);return i.map(e=>e/o)}function s(e,t,n){let r=a(e,t,n),i=2**Math.min(1023,Math.max(-1022,Math.floor(Math.log2(r))));return n.map(e=>e/i)}function c(e,r,i,a,o,s){return t(e,{id:`${r}-classify`,operation:i,variant:`scene-validity`,invocationCount:a.positions.length,bindings:[{name:`positions`,view:a.positions,type:`f32`,access:`read`},{name:`scales`,view:a.scales,type:`f32`,access:`read`},{name:`rotations`,view:a.rotations,type:`f32`,access:`read`},{name:`opacities`,view:a.opacities,type:`f32`,access:`read`},{name:`invalidRows`,view:o,type:`u32`,access:`read_write`},...s?[{name:`eligibleRows`,view:s,type:`u32`,access:`read_write`}]:[],...a.mask?[{name:`sceneMask`,view:a.mask,type:`u32`,access:`read`}]:[]],declarations:n,body:`${a.mask?`if (sceneMask[sceneMaskOffset + index] == 0u) {
  invalidRows[invalidRowsOffset + index] = 0u;
  ${s?`eligibleRows[eligibleRowsOffset + index] = 0u;`:``}
  return;
}
`:``}let positionIndex = positionsOffset + 3u * index;
let scaleIndex = scalesOffset + 3u * index;
let rotationIndex = rotationsOffset + 4u * index;
let position = vec3f(positions[positionIndex], positions[positionIndex + 1u], positions[positionIndex + 2u]);
let scale = vec3f(scales[scaleIndex], scales[scaleIndex + 1u], scales[scaleIndex + 2u]);
let rotation = vec4f(rotations[rotationIndex], rotations[rotationIndex + 1u], rotations[rotationIndex + 2u], rotations[rotationIndex + 3u]);
let valid = isSplatRowValid(position, scale, rotation, opacities[opacitiesOffset + index]);
invalidRows[invalidRowsOffset + index] = select(1u, 0u, valid);
${s?`eligibleRows[eligibleRowsOffset + index] = u32(valid);`:``}`})}export{o as a,i,c as n,s as r,r as t};