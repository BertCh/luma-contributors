import{c as e}from"./dist-DkmyNt-b.js";import{t}from"./assemble-compute-kernel-_4y0peFs.js";import{i as n}from"./gpu-dispatch-utils-Bq7ZJYzD.js";import{c as r,l as i,u as a}from"./model-tR2_a-vx.js";import{C as o}from"./wgsl-kernel-nodes-fscJqtt3.js";import{_ as s,f as c,g as l,h as u,m as d,y as f}from"./construction-snapshot-DoJVhTks.js";var p=[`float32x2`,`uint32x4`],m=4294967295,h=Math.floor(m/256)+1,g={name:o.name,source:o.source};function _(e){let{type:t,gpu:n,gpuType:r,gpuBackend:i,fallback:a}=e.info;return t!==`webgpu`||n===`apple`||n===`software`||r===`cpu`||a||i===`metal`?`integer`:i===`d3d12`||i===`d3d11`||i===`vulkan`||v()===`non-apple`?`classic`:`integer`}function v(){let e=globalThis.navigator,t=`${e?.userAgentData?.platform??``} ${e?.platform??``} ${e?.userAgent??``}`;return/mac|darwin|iphone|ipad|ipod|\bios\b/i.test(t)?`apple`:/win|linux|android|cros|x11/i.test(t)?`non-apple`:`unknown`}function y(e){switch(e.toLowerCase()){case`nvidia`:return{LUMA_FP64_INTEGER_ARITHMETIC:!1,LUMA_FP64_CODE_ELIMINATION_WORKAROUND:!0};case`amd`:return{LUMA_FP64_INTEGER_ARITHMETIC:!1};case`intel`:return{LUMA_FP64_INTEGER_ARITHMETIC:!1,LUMA_FP64_CODE_ELIMINATION_WORKAROUND:!0,LUMA_FP64_HIGH_BITS_OVERFLOW_WORKAROUND:!0};default:return{LUMA_FP64_INTEGER_ARITHMETIC:!1,LUMA_FP64_CODE_ELIMINATION_WORKAROUND:!0}}}function b(e){return Array.isArray(e.data)}function x(e){return b(e)?e.data:[e]}function S(e,t,n){for(let r of x(e)){if(f(r,t,n),r.byteOffset%r.rowByteLength!==0)throw Error(`${n} must be naturally aligned to its row format`);if(r.format!==e.format)throw Error(`${n} chunks must use the declared vector format`)}}function C(e,t,n){if(b(e)!==b(t))throw Error(`${n} must use the same view kind`);if(b(e)&&b(t))s(e,t,n);else if(e.length!==t.length)throw Error(`${n} must contain the same number of rows`)}function w(e,t,n){let r=x(e).map(e=>e.buffer);for(let e of t)if(x(e).some(e=>r.includes(e.buffer)))throw Error(`${n} output must use separate buffers from its inputs`)}function T(e,t,n){let r=t.flatMap(([e,t])=>x(t).map(t=>[e,t])),i=[];for(let[t,a]of n){let n=x(a);for(let a of n){for(let[n,i]of r)if(E(a,i))throw Error(`${e} output ${t} and ${n} must not overlap`);for(let[n,r]of i)if(E(a,r))throw Error(`${e} output ${t} and output ${n} must not overlap`)}i.push(...n.map(e=>[t,e]))}}function E(e,t){if(c(e,t))return!0;let n=D(e),r=D(t);if(e.buffer!==t.buffer&&n!==void 0&&n===r)return!0;if(e.buffer!==t.buffer)return!1;let i=u(e),a=u(t),o=i.offset+i.size,s=a.offset+a.size;return i.offset<s&&a.offset<o}function D(e){let t=e.buffer.defaultBuffer;return t instanceof i?t.buffer:t}function O(e,t,n){if(t.some(t=>x(t).some(t=>t.buffer.graph!==e)))throw Error(`${n} views must belong to the target graph`)}function k(e,t){let n=l(t);return t.format===`float32x2`?{declaration:`const ${e.toUpperCase()}_OFFSET: u32 = ${n}u;\n@group(0) @binding(auto) var<storage, read> ${e}: array<vec2f>;`,read:t=>`${e}[${e.toUpperCase()}_OFFSET / 2u + (${t})]`,precise:!1}:{declaration:`const ${e.toUpperCase()}_OFFSET: u32 = ${n}u;\n@group(0) @binding(auto) var<storage, read> ${e}: array<u32>;`,read:t=>{let n=`${e.toUpperCase()}_OFFSET + (${t}) * 4u`;return`makeRawPoint(${e}[${n}], ${e}[${n} + 1u], ${e}[${n} + 2u], ${e}[${n} + 3u])`},precise:!0}}var A=`
struct RawPoint { x: vec2u, y: vec2u }

fn makeRawPoint(xLow: u32, xHigh: u32, yLow: u32, yHigh: u32) -> RawPoint {
  // Browser Float64Array words are low/high; fp64 helpers consume high/low.
  return RawPoint(
    vec2u(xHigh, xLow),
    vec2u(yHigh, yLow)
  );
}

fn rawScalarIsFinite(value: vec2u) -> bool {
  return ((value.x >> 20u) & 0x7ffu) != 0x7ffu;
}

fn rawPointIsFinite(point: RawPoint) -> bool {
  return rawScalarIsFinite(point.x) && rawScalarIsFinite(point.y);
}

fn rawPointToF32(point: RawPoint) -> vec2f {
  let zero = vec2u(0u, 0u);
  return vec2f(
    sub_fp64u32_to_f32(point.x, zero),
    sub_fp64u32_to_f32(point.y, zero)
  );
}
`,j=`
fn geospatial_nan_fp64(seed: f32) -> vec2f {
  return vec2f(fp64_nan(seed), 0.0);
}

fn geospatial_max_abs_fp64(first: vec2f, second: vec2f) -> f32 {
  let normalizedFirst = normalize_fp64(first);
  let normalizedSecond = normalize_fp64(second);
  return max(abs(normalizedFirst.x), abs(normalizedSecond.x));
}

fn geospatial_div_fp64_f32(value: vec2f, divisor: f32) -> vec2f {
  return normalize_fp64(vec2f(value.x / divisor, value.y / divisor));
}

fn geospatial_mul_fp64_f32(value: vec2f, multiplier: f32) -> vec2f {
  return normalize_fp64(vec2f(value.x * multiplier, value.y * multiplier));
}

fn geospatial_abs_fp64(value: vec2f) -> vec2f {
  let normalized = normalize_fp64(value);
  return select(sub_fp64(vec2f(0.0, 0.0), normalized), normalized, sign_fp64(normalized) >= 0);
}

fn geospatial_hypot_fp64(x: vec2f, y: vec2f) -> vec2f {
  let normalizedX = normalize_fp64(x);
  let normalizedY = normalize_fp64(y);
  if (!is_finite_fp64(normalizedX) || !is_finite_fp64(normalizedY)) {
    return geospatial_nan_fp64(normalizedX.x + normalizedY.x);
  }
  let scaleValue = geospatial_max_abs_fp64(normalizedX, normalizedY);
  if (scaleValue == 0.0) {
    return vec2f(0.0, 0.0);
  }
  let scaleExponent = frexp(scaleValue).exp;
  let scaledX = fp64_scale_fp64(normalizedX, -scaleExponent);
  let scaledY = fp64_scale_fp64(normalizedY, -scaleExponent);
  let scaledLength = sqrt_fp64(
    sum_fp64(mul_fp64(scaledX, scaledX), mul_fp64(scaledY, scaledY))
  );
  return fp64_scale_fp64(scaledLength, scaleExponent);
}
`;function M(e,t){if(!Number.isSafeInteger(e)||e<0||e>m)throw Error(`geospatial element count must be a non-negative uint32`);let n=Math.floor(t);if(!Number.isSafeInteger(n)||n<1)throw Error(`maxComputeWorkgroupsPerDimension must be a positive integer`);let r=Math.max(1,Math.ceil(e/256)),i=Math.min(r,n),a=Math.min(Math.ceil(r/i),n),o=Math.ceil(r/i/a);if(o>n)throw Error(`geospatial operation requires ${r} workgroups, exceeding the 3D dispatch limit of ${n} per dimension`);return{x:i,y:a,z:o}}function N(e){return`let workgroupIndex = (workgroupId.z * ${e.y}u + workgroupId.y) * ${e.x}u + workgroupId.x;
  if (workgroupIndex >= ${h}u) { return; }
  let index = workgroupIndex * 256u + localId.x;`}function P(r,i){if(!i.precise&&i.fp64Profile!==void 0)throw Error(`geospatial fp64 profiles require precise arithmetic`);if(i.fp64Profile!==void 0&&i.fp64Profile!==`full`&&i.fp64Arithmetic!==void 0&&i.fp64Arithmetic!==`integer`)throw Error(`geospatial fp64Profile '${i.fp64Profile}' requires fp64Arithmetic 'integer', not '${i.fp64Arithmetic}'`);r.addComputePass({id:i.id,...i.operation?{workload:{operation:i.operation}}:{},resources:i.resources,compile:({device:r})=>{let s=i.precise&&(i.fp64Arithmetic===`classic`||i.fp64Arithmetic===`platform`&&_(r)===`classic`),c=i.precise?[s?o:g]:[],l=i.fp64Profile??`full`,u=i.precise?{...s?y(r.info.gpu):{LUMA_FP64_INTEGER_ARITHMETIC:!0},...l===`full`?{}:{LUMA_FP64_PREDICATE_ONLY:!0},...l===`predicate-f32`?{LUMA_FP64_F32_INPUT_ONLY:!0}:{}}:{},f=s?I(i.source):i.source,p=new a,m=new n(r,t(r,{id:i.id,source:f,modules:c,defines:u,shaderAssembler:p,shaderLayout:{bindings:[...Object.keys(i.bindings).map((e,t)=>({name:e,type:`storage`,group:0,location:t})),...s?[F(r,p,f,c,u)]:[]]}})),h=s?new e(r,{fp64arithmetic:o}):null,v=h?{[o.name]:h.getManagedUniformBuffer(o.name)}:{};return h?.setUniforms({fp64arithmetic:o.defaultUniforms}),{encode:({computePass:e,getBuffer:t})=>{let n={};for(let[e,r]of Object.entries(i.bindings))n[e]=d(r,t);let r={...v,...n};m.dispatch(e,{bindings:r,x:i.dispatchLayout.x,y:i.dispatchLayout.y,z:i.dispatchLayout.z})},destroy:()=>{m.destroy(),h?.destroy()}}}})}function F(e,t,n,i,a){let s=t.assembleWGSLShader({platformInfo:r(e),source:n,modules:i,defines:a,shaderStage:`compute`,scanVertexAttributes:!1}).source,c=RegExp(`@group\\((\\d+)\\)\\s*@binding\\((\\d+)\\)\\s*var<uniform>\\s*${o.name}\\b`).exec(s);if(!c)throw Error(`classic fp64 arithmetic requires the fp64arithmetic uniform binding`);return{name:o.name,type:`uniform`,group:Number(c[1]),location:Number(c[2])}}function I(e){let t=e.replace(/\/\/[^\n]*|\/\*[\s\S]*?\*\//g,e=>e.replace(/[^\n]/g,` `)),n=[...t.matchAll(/@compute\b[^;{]*?\bfn\s+[A-Za-z_][A-Za-z0-9_]*\s*\(/g)];if(n.length!==1)throw Error(`expected one compute entry point, found ${n.length}`);let r=n[0].index+n[0][0].length;for(let e=1;e>0&&r<t.length;r++)t[r]===`(`?e++:t[r]===`)`&&e--;let i=t.indexOf(`{`,r);if(i<0)throw Error(`compute entry point has no body`);return`${e.slice(0,i+1)}
  _ = ${o.name}.ONE;${e.slice(i+1)}`}export{w as _,P as a,M as c,k as d,x as f,S as g,C as h,A as i,N as l,T as m,p as n,O as o,b as p,j as r,y as s,g as t,_ as u};