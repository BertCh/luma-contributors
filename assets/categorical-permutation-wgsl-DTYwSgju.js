import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{s as t}from"./wgsl-kernel-nodes-fscJqtt3.js";import{d as n}from"./construction-snapshot-DoJVhTks.js";import{D as r,N as i,_ as a,j as o,l as s,w as c}from"./gpu-contributor-utils-OuVhDNj4.js";import{i as l}from"./graph-chunk-dispatch-DLy3DHz3.js";import{n as u,t as d}from"./philox-random-CF1QEW4n.js";import{c as f}from"./spatial-weights-PUAK1p6Y.js";import{t as p}from"./spatial-statistics-bindings-Du05cp3H.js";import{r as m}from"./gpu-chunked-spatial-weights-CffV9fvY.js";import{r as h}from"./categorical-association-contract-BSVbIuOS.js";var g=`GPULocalCategoryConfiguration`,_=`GPUColocationQuotientInference`;function v(e=0,t=0){return a(`categorical-inference`,`seed`,e,0,4294967295),a(`categorical-inference`,`scenario`,t,0,4294967295),Uint32Array.of(e,t)}function y(e){let{weights:t,categories:n,parameters:r}=e;return[n,r,...s(t)]}function b(t,n,r){e(t,!(`chunks`in n.weights),`weights must be a single packed CSR`);let s=f(t,n.weights);return h(t,n.weights),a(t,`weights row count`,s,1,r),a(t,`categoryCount`,n.categoryCount,1,8),a(t,`permutationCount`,n.permutationCount,1,255),o(n.categories,[`uint32`],`${t} categories`),i(t,`categories`,n.categories,s),o(n.parameters,[`uint32`],`${t} parameters`),i(t,`parameters`,n.parameters,2),s}function x(e,t,n){for(let[t,[r,a,s]]of Object.entries(n))r&&(o(r,[a],`${e} ${t}`),i(e,t,r,s));let r=Object.fromEntries(Object.entries(n).map(([e,[t]])=>[e,t]));l(e,r,{separateDispatches:!0}),c(e,r,y(t))}function S(e,t,n,i,a){p(e,t,n,a),r(t,e,[...y(n),...i])}function C(e,r,i,a,o){let{loss:s,complete:c}=m(a,r),l=[...s.map(e=>({view:e,comparison:`!=`})),...c.map(e=>({view:e,comparison:`==`}))],u=n(e,`${r}-input-state`,`uint32`,1);return{inputState:u,node:t(e,{id:`${r}-inspect-csr`,operation:i,variant:`inspect-csr`,invocationCount:1,bindings:[{name:`inputState`,view:u,type:`u32`,access:`read_write`},{name:`offsets`,view:a.offsets,type:`u32`,access:`read`},{name:`neighbors`,view:a.neighbors,type:`u32`,access:`read`},...l.map(({view:e},t)=>({name:`loss${t}`,view:e,type:`u32`,access:`read`}))],body:`const rows = ${o}u;
  var incomplete = offsets[offsetsOffset] != 0u
    ${l.map(({comparison:e},t)=>`|| loss${t}[loss${t}Offset] ${e} 0u`).join(` `)};
  if (!incomplete) {
    for (var row = 0u; row < rows; row++) {
      let first = offsets[offsetsOffset + row];
      let last = offsets[offsetsOffset + row + 1u];
      if (first > last || last > ${a.neighbors.length}u || last - first > rows) {
        incomplete = true;
        break;
      }
      var previous = 0xffffffffu;
      for (var slot = first; slot < last; slot++) {
        let neighbor = neighbors[neighborsOffset + slot];
        if (neighbor >= rows || (previous != 0xffffffffu && neighbor <= previous)) {
          incomplete = true;
          break;
        }
        previous = neighbor;
      }
    }
  }
  inputState[inputStateOffset] = select(0u, 1u, incomplete);`})}}function w(e,t){return`
const ROWS: u32 = ${e}u;
const CATEGORIES: u32 = ${t}u;
const MISSING: u32 = 0xffffffffu;
${u}

// The key words are the caller's CounterRandomStream seed and scenario. Three disjoint
// high cell ranges distinguish global, fixed-focal, and local-composition draws.
fn randomBelow(length: u32, cell: u32, replicate: u32, remaining: u32) -> u32 {
  let key = vec2<u32>(parameters[parametersOffset], parameters[parametersOffset + 1u]);
  let threshold = (0u - length) % length;
  var attempt = 0u;
  loop {
    let draw = (attempt << 6u) | (remaining - 1u);
    let word = philox4x32(vec4<u32>(cell, replicate, draw, ${d.counterRandomStream.id}u), key).x;
    let product = philoxMulHiLo(word, length);
    if (product.y >= threshold) { return product.x; }
    attempt++;
  }
  return 0u;
}
fn shuffleCategories(
  labels: ptr<function, array<u32, ${e}>>,
  count: u32,
  cell: u32,
  replicate: u32
) {
  for (var remaining = count; remaining > 1u; remaining--) {
    let chosen = randomBelow(remaining, cell, replicate, remaining);
    let last = remaining - 1u;
    let original = (*labels)[last];
    (*labels)[last] = (*labels)[chosen];
    (*labels)[chosen] = original;
  }
}`}export{x as a,v as c,b as i,C as n,_ as o,S as r,g as s,w as t};