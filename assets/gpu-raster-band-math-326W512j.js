import{i as e}from"./gpu-dispatch-utils-Bq7ZJYzD.js";import{g as t,m as n}from"./construction-snapshot-DoJVhTks.js";import{f as r,h as i,i as a,n as o,o as s,r as c,s as l,u}from"./raster-utils-D69jkzq-.js";var d=class{id;width;height;left;right;operation;output;outputValidity;epsilon;clamp;constructor(e){if(this.id=e.id??`gpu-raster-band-math`,this.width=e.width,this.height=e.height,this.left=e.left,this.right=e.right,this.operation=e.operation,this.output=e.output,this.outputValidity=e.outputValidity,this.epsilon=e.epsilon??0,this.clamp=e.clamp,!Number.isSafeInteger(this.width)||this.width<=0||!Number.isSafeInteger(this.height)||this.height<=0)throw Error(`${this.id} dimensions must be positive integers`);let t=this.width*this.height;if(!Number.isSafeInteger(t)||t>4294967295)throw Error(`${this.id} pixel count must fit in uint32`);if(!f(this.operation))throw Error(`${this.id} operation is not supported`);if(!Number.isFinite(this.epsilon)||this.epsilon<0)throw Error(`${this.id} epsilon must be finite and non-negative`);if(a(this.epsilon),this.clamp){if(this.clamp.length!==2||!Number.isFinite(this.clamp[0])||!Number.isFinite(this.clamp[1])||this.clamp[0]>this.clamp[1])throw Error(`${this.id} clamp must contain an ordered finite range`);a(this.clamp[0]),a(this.clamp[1])}if(this.left.storage.kind!==`buffer`||this.right.storage.kind!==`buffer`)throw Error(`${this.id} requires buffer-backed input bands`);let n=u(this.left,this,`${this.id} left`);if(u(this.right,this,`${this.id} right`)!==n||(r(this.output,`float32`,t,`${this.id} output`),i(this.outputValidity,t,`${this.id} output validity`),this.output.buffer.graph!==n||this.outputValidity.buffer.graph!==n))throw Error(`${this.id} resources must belong to the same graph`);let o=[this.left.storage.values.buffer,this.right.storage.values.buffer,...this.left.validity?[this.left.validity.buffer]:[],...this.right.validity?[this.right.validity.buffer]:[]];if(this.output.buffer===this.outputValidity.buffer||o.includes(this.output.buffer)||o.includes(this.outputValidity.buffer))throw Error(`${this.id} inputs and outputs must use separate buffers`);for(let e of[this.left,this.right])a(e.scale??1),a(e.offset??0)}addToGraph(t){let r=[this.left.storage.values,this.right.storage.values,...this.left.validity?[this.left.validity]:[],...this.right.validity?[this.right.validity]:[]];for(let e of[...r,this.output,this.outputValidity]){if(e.buffer.graph!==t)throw Error(`${this.id} resources must belong to the target graph`);o(t.device,e,`${this.id} ${e.buffer.id}`)}let[i,a]=c(t.device,this.width,this.height,this.id),s=[{buffer:this.left.storage.values,usage:`storage-read`},{buffer:this.right.storage.values,usage:`storage-read`},{buffer:this.output,usage:`storage-write`},{buffer:this.outputValidity,usage:`storage-write`}];this.left.validity&&s.push({buffer:this.left.validity,usage:`storage-read`}),this.right.validity&&s.push({buffer:this.right.validity,usage:`storage-read`}),t.addComputePass({id:this.id,resources:s,compile:({device:t})=>{let r=[{name:`leftValues`,type:`read-only-storage`,group:0,location:0},{name:`rightValues`,type:`read-only-storage`,group:0,location:1},{name:`outputValues`,type:`storage`,group:0,location:2},{name:`outputValidity`,type:`storage`,group:0,location:3}];this.left.validity&&r.push({name:`leftValidity`,type:`read-only-storage`,group:0,location:4}),this.right.validity&&r.push({name:`rightValidity`,type:`read-only-storage`,group:0,location:this.left.validity?5:4});let o=new e(t,{id:this.id,source:this.getShaderSource(),shaderLayout:{bindings:r}});return{encode:({computePass:e,getBuffer:t})=>{let r={leftValues:n(this.left.storage.values,t),rightValues:n(this.right.storage.values,t),outputValues:n(this.output,t),outputValidity:n(this.outputValidity,t)};this.left.validity&&(r.leftValidity=n(this.left.validity,t)),this.right.validity&&(r.rightValidity=n(this.right.validity,t));let s=r;o.dispatch(e,{bindings:s,x:i,y:a})},destroy:()=>o.destroy()}}})}getShaderSource(){let e=this.left.validity?`@group(0) @binding(4) var<storage, read> leftValidity: array<u32>;\nconst LEFT_VALIDITY_OFFSET: u32 = ${t(this.left.validity)}u;`:``,n=this.right.validity?`@group(0) @binding(${this.left.validity?5:4}) var<storage, read> rightValidity: array<u32>;\nconst RIGHT_VALIDITY_OFFSET: u32 = ${t(this.right.validity)}u;`:``,r=[`isFiniteValue(leftSample)`,`isFiniteValue(rightSample)`,...p(this.left,`left`),...p(this.right,`right`)],i=this.operation===`divide`?`\n  let denominator = rightSample;\n  if (!isFiniteValue(denominator) || abs(denominator) <= ${a(this.epsilon)}) {\n    validSample = false;\n  }`:this.operation===`normalized-difference`?`
  let leftDominant = abs(leftSample) >= abs(rightSample);
  let dominantSample = select(rightSample, leftSample, leftDominant);
  let secondarySample = select(leftSample, rightSample, leftDominant);
  let safeDominantSample = select(1.0, dominantSample, dominantSample != 0.0);
  let sampleRatio = secondarySample / safeDominantSample;
  let scaledDenominator = 1.0 + sampleRatio;
  let denominator = leftSample + rightSample;
  if (!isFiniteValue(denominator) || abs(denominator) <= ${a(this.epsilon)}) {
    validSample = false;
  }`:``,o=m(this.operation),s=this.clamp?`clamp(result, ${a(this.clamp[0])}, ${a(this.clamp[1])})`:`result`;return`
const WIDTH: u32 = ${this.width}u;
const HEIGHT: u32 = ${this.height}u;
const LEFT_OFFSET: u32 = ${t(this.left.storage.values)}u;
const RIGHT_OFFSET: u32 = ${t(this.right.storage.values)}u;
const OUTPUT_OFFSET: u32 = ${t(this.output)}u;
const OUTPUT_VALIDITY_OFFSET: u32 = ${t(this.outputValidity)}u;
@group(0) @binding(0) var<storage, read> leftValues: array<${l(this.left.format)}>;
@group(0) @binding(1) var<storage, read> rightValues: array<${l(this.right.format)}>;
@group(0) @binding(2) var<storage, read_write> outputValues: array<f32>;
@group(0) @binding(3) var<storage, read_write> outputValidity: array<u32>;
${e}
${n}

fn isFiniteValue(value: f32) -> bool {
  return value == value && abs(value) <= bitcast<f32>(0x7f7fffffu);
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) globalId: vec3<u32>) {
  if (globalId.x >= WIDTH || globalId.y >= HEIGHT) { return; }
  let pixelIndex = globalId.y * WIDTH + globalId.x;
  let leftRawSample = leftValues[LEFT_OFFSET + pixelIndex];
  let rightRawSample = rightValues[RIGHT_OFFSET + pixelIndex];
  let leftSample = f32(leftRawSample) * ${a(this.left.scale??1)} + ${a(this.left.offset??0)};
  let rightSample = f32(rightRawSample) * ${a(this.right.scale??1)} + ${a(this.right.offset??0)};
  var validSample = ${r.join(` && `)};${i}
  var outputSample = bitcast<f32>(0x7fc00000u | (pixelIndex & 0u));
  if (validSample) {
    let result = ${o};
    if (isFiniteValue(result)) {
      outputSample = ${s};
    } else {
      validSample = false;
    }
  }
  outputValues[OUTPUT_OFFSET + pixelIndex] = outputSample;
  outputValidity[OUTPUT_VALIDITY_OFFSET + pixelIndex] = select(0u, 1u, validSample);
}`}};function f(e){return e===`add`||e===`subtract`||e===`multiply`||e===`divide`||e===`normalized-difference`}function p(e,t){let n=[];if(e.validity){let e=t===`left`?`LEFT_VALIDITY_OFFSET`:`RIGHT_VALIDITY_OFFSET`;n.push(`${t}Validity[${e} + pixelIndex] != 0u`)}return e.format===`float32`&&n.push(`isFiniteValue(${t}RawSample)`),e.noDataValue!==void 0&&!Number.isNaN(e.noDataValue)&&n.push(`${t}RawSample != ${s(e.noDataValue,e.format)}`),n}function m(e){switch(e){case`add`:return`leftSample + rightSample`;case`subtract`:return`leftSample - rightSample`;case`multiply`:return`leftSample * rightSample`;case`divide`:return`leftSample / denominator`;case`normalized-difference`:return`select((sampleRatio - 1.0) / scaledDenominator, (1.0 - sampleRatio) / scaledDenominator, leftDominant)`}}export{d as t};