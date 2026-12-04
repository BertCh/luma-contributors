import{i as e}from"./gpu-dispatch-utils-Bq7ZJYzD.js";import{d as t,g as n,m as r}from"./construction-snapshot-DoJVhTks.js";import{f as i,h as a,i as o,n as s,o as c,r as l,s as u,u as d}from"./raster-utils-D69jkzq-.js";var f=class{id;width;height;input;output;outputValidity;mode;operation;radius;requiredHalo;structuringElement;borderMode;borderValue;noDataPolicy;constructor(e){if(this.id=e.id??`gpu-raster-morphology`,this.width=e.width,this.height=e.height,this.input=e.input,this.output=e.output,this.outputValidity=e.outputValidity,this.mode=e.mode??`grayscale`,this.operation=e.operation,this.radius=e.radius,this.requiredHalo=e.radius,this.structuringElement=e.structuringElement??`square`,this.borderMode=e.borderMode??`clamp`,this.borderValue=e.borderValue??0,this.noDataPolicy=e.noDataPolicy??`propagate`,!Number.isSafeInteger(this.width)||this.width<=0||!Number.isSafeInteger(this.height)||this.height<=0)throw Error(`${this.id} dimensions must be positive integers`);let t=this.width*this.height;if(!Number.isSafeInteger(t)||t>4294967295)throw Error(`${this.id} pixel count must fit in uint32`);if(this.mode!==`binary`&&this.mode!==`grayscale`)throw Error(`${this.id} morphology mode must be binary or grayscale`);if(this.operation!==`dilate`&&this.operation!==`erode`)throw Error(`${this.id} morphology operation must be dilate or erode`);if(!Number.isSafeInteger(this.radius)||this.radius<0||this.radius>8)throw Error(`${this.id} morphology radius must be an integer from zero through eight`);if(this.structuringElement!==`square`&&this.structuringElement!==`cross`)throw Error(`${this.id} structuring element must be square or cross`);if(![`clamp`,`reflect`,`constant`,`nodata`].includes(this.borderMode))throw Error(`${this.id} border mode must be clamp, reflect, constant, or nodata`);if(!Number.isFinite(this.borderValue))throw Error(`${this.id} constant border value must be finite`);if(o(this.borderValue),this.noDataPolicy!==`propagate`&&this.noDataPolicy!==`ignore`)throw Error(`${this.id} nodata policy must be propagate or ignore`);if(this.input.storage.kind!==`buffer`)throw Error(`${this.id} requires a buffer-backed input band`);let n=d(this.input,this,`${this.id} input`),r=this.mode===`binary`?`uint32`:`float32`;if(this.mode===`binary`&&this.input.format!==`uint32`)throw Error(`${this.id} binary morphology requires uint32 input flags`);if(this.mode===`binary`&&(this.input.scale!==void 0&&this.input.scale!==1||this.input.offset!==void 0&&this.input.offset!==0))throw Error(`${this.id} binary morphology requires identity input calibration`);if(i(this.output,r,t,`${this.id} output`),a(this.outputValidity,t,`${this.id} output validity`),this.output.buffer.graph!==n||this.outputValidity.buffer.graph!==n)throw Error(`${this.id} resources must belong to the same graph`);let s=[this.input.storage.values.buffer,...this.input.validity?[this.input.validity.buffer]:[]];if(this.output.buffer===this.outputValidity.buffer||s.includes(this.output.buffer)||s.includes(this.outputValidity.buffer))throw Error(`${this.id} morphology inputs and outputs must use separate buffers`);o(this.input.scale??1),o(this.input.offset??0)}addToGraph(t){let n=b(t,this),i=[{buffer:this.input.storage.values,usage:`storage-read`},{buffer:this.output,usage:`storage-write`},{buffer:this.outputValidity,usage:`storage-write`}];this.input.validity&&i.push({buffer:this.input.validity,usage:`storage-read`}),t.addComputePass({id:this.id,resources:i,compile:({device:t})=>{let i=[{name:`sourceValues`,type:`read-only-storage`,group:0,location:0},{name:`outputValues`,type:`storage`,group:0,location:1},{name:`outputValidity`,type:`storage`,group:0,location:2}];this.input.validity&&i.push({name:`sourceValidity`,type:`read-only-storage`,group:0,location:3});let a=new e(t,{id:this.id,source:this.getShaderSource(),shaderLayout:{bindings:i}});return{encode:({computePass:e,getBuffer:t})=>{let i={sourceValues:r(this.input.storage.values,t),outputValues:r(this.output,t),outputValidity:r(this.outputValidity,t)};this.input.validity&&(i.sourceValidity=r(this.input.validity,t));let o=i;a.dispatch(e,{bindings:o,x:n[0],y:n[1]})},destroy:()=>a.destroy()}}})}getShaderSource(){let e=8+this.radius*2,t=e*e,r=this.mode===`binary`?`u32`:`f32`,i=this.input.validity?`@group(0) @binding(3) var<storage, read> sourceValidity: array<u32>;\nconst SOURCE_VALIDITY_OFFSET: u32 = ${n(this.input.validity)}u;`:``,a=[`isFiniteValue(sample)`];this.input.format===`float32`&&a.push(`isFiniteValue(rawSample)`),this.input.validity&&a.push(`sourceValidity[SOURCE_VALIDITY_OFFSET + sourceIndex] != 0u`),this.input.noDataValue!==void 0&&!Number.isNaN(this.input.noDataValue)&&a.push(`rawSample != ${c(this.input.noDataValue,this.input.format)}`);let s=this.mode===`binary`?`select(0.0, 1.0, rawSample != 0u)`:`f32(rawSample) * ${o(this.input.scale??1)} + ${o(this.input.offset??0)}`,l=this.mode===`binary`?this.borderValue===0?0:1:this.borderValue,d=x(this.borderMode,l),f=this.structuringElement===`cross`?`abs(i32(kernelColumn) - RADIUS) + abs(i32(kernelRow) - RADIUS) <= RADIUS`:`true`,p=this.operation===`dilate`?`-3.402823466e+38`:`3.402823466e+38`,m=this.operation===`dilate`?`max(extreme, sample)`:`min(extreme, sample)`,h=this.noDataPolicy===`propagate`?`neighborhoodIsValid = false;`:``,g=this.mode===`binary`?`select(0u, select(0u, 1u, extreme != 0.0), neighborhoodIsValid)`:`select(invalidValue, extreme, neighborhoodIsValid)`,_=this.mode===`grayscale`?`let invalidValue = bitcast<f32>(0x7fc00000u | (pixelIndex & 0u));`:``;return`
const WIDTH: u32 = ${this.width}u;
const HEIGHT: u32 = ${this.height}u;
const RADIUS: i32 = ${this.radius}i;
const TILE_WIDTH: u32 = ${e}u;
const TILE_PIXEL_COUNT: u32 = ${t}u;
const SOURCE_OFFSET: u32 = ${n(this.input.storage.values)}u;
const OUTPUT_OFFSET: u32 = ${n(this.output)}u;
const OUTPUT_VALIDITY_OFFSET: u32 = ${n(this.outputValidity)}u;
@group(0) @binding(0) var<storage, read> sourceValues: array<${u(this.input.format)}>;
@group(0) @binding(1) var<storage, read_write> outputValues: array<${r}>;
@group(0) @binding(2) var<storage, read_write> outputValidity: array<u32>;
${i}
var<workgroup> neighborhoodValues: array<f32, ${t}>;
var<workgroup> neighborhoodValidity: array<u32, ${t}>;

fn isFiniteValue(value: f32) -> bool {
  return value == value && abs(value) <= 3.402823466e+38;
}

fn reflectCoordinate(value: i32, length: i32) -> i32 {
  if (length <= 1i) { return 0i; }
  let period = (length - 1i) * 2i;
  let reflected = ((value % period) + period) % period;
  return select(reflected, period - reflected, reflected >= length);
}

@compute @workgroup_size(8, 8)
fn main(
  @builtin(global_invocation_id) globalId: vec3<u32>,
  @builtin(local_invocation_id) localId: vec3<u32>,
  @builtin(workgroup_id) workgroupId: vec3<u32>
) {
  let localIndex = localId.y * 8u + localId.x;
  let workgroupOrigin = vec2<i32>(
    i32(workgroupId.x * 8u),
    i32(workgroupId.y * 8u)
  );
  for (
    var tileIndex = localIndex;
    tileIndex < TILE_PIXEL_COUNT;
    tileIndex += 64u
  ) {
    var sourceColumn = workgroupOrigin.x + i32(tileIndex % TILE_WIDTH) - RADIUS;
    var sourceRow = workgroupOrigin.y + i32(tileIndex / TILE_WIDTH) - RADIUS;
    var sample = ${o(l)};
    var validSample = false;
    var sampleSource = true;
    if (
      sourceColumn < 0i || sourceColumn >= i32(WIDTH) ||
      sourceRow < 0i || sourceRow >= i32(HEIGHT)
    ) {
      ${d}
    }
    if (sampleSource) {
      let sourceIndex = u32(sourceRow) * WIDTH + u32(sourceColumn);
      let rawSample = sourceValues[SOURCE_OFFSET + sourceIndex];
      sample = ${s};
      validSample = ${a.join(` && `)};
    }
    neighborhoodValues[tileIndex] = sample;
    neighborhoodValidity[tileIndex] = select(0u, 1u, validSample);
  }
  workgroupBarrier();

  if (globalId.x >= WIDTH || globalId.y >= HEIGHT) { return; }
  let pixelIndex = globalId.y * WIDTH + globalId.x;
  let centerIndex = (localId.y + u32(RADIUS)) * TILE_WIDTH + localId.x + u32(RADIUS);
  var neighborhoodIsValid = neighborhoodValidity[centerIndex] != 0u;
  var extreme = ${p};
  var participatingSamples = 0u;
  for (var kernelRow = 0u; kernelRow < ${this.radius*2+1}u; kernelRow++) {
    for (var kernelColumn = 0u; kernelColumn < ${this.radius*2+1}u; kernelColumn++) {
      if (${f}) {
        let tileIndex = (localId.y + kernelRow) * TILE_WIDTH + localId.x + kernelColumn;
        if (neighborhoodValidity[tileIndex] != 0u) {
          let sample = neighborhoodValues[tileIndex];
          extreme = ${m};
          participatingSamples += 1u;
        } else {
          ${h}
        }
      }
    }
  }
  neighborhoodIsValid = neighborhoodIsValid && participatingSamples != 0u && isFiniteValue(extreme);
  ${_}
  outputValues[OUTPUT_OFFSET + pixelIndex] = ${g};
  outputValidity[OUTPUT_VALIDITY_OFFSET + pixelIndex] = select(0u, 1u, neighborhoodIsValid);
}`}},p=class extends f{constructor(e){let t=e.id??`gpu-raster-dilation`;super(_(e,`dilate`,t))}},m=class extends f{constructor(e){let t=e.id??`gpu-raster-erosion`;super(_(e,`erode`,t))}},h=class{id;width;height;input;output;outputValidity;mode;radius;requiredHalo;structuringElement;borderMode;borderValue;noDataPolicy;props;firstOperation;secondOperation;constructor(e,t,n,r){let i=new f(_(e,t,e.id??r));this.props=v(e,i),this.id=i.id,this.width=i.width,this.height=i.height,this.input=this.props.input,this.output=i.output,this.outputValidity=i.outputValidity,this.mode=i.mode,this.radius=i.radius,this.requiredHalo=i.radius*2,this.structuringElement=i.structuringElement,this.borderMode=i.borderMode,this.borderValue=i.borderValue,this.noDataPolicy=i.noDataPolicy,this.firstOperation=t,this.secondOperation=n}addToGraph(e){if(this.radius===0){new f(_(this.props,this.firstOperation,this.id)).addToGraph(e);return}if(b(e,this),e.device.limits.maxStorageBuffersPerShaderStage<4)throw Error(`${this.id} morphology pair exceeds the device storage binding count`);let n=this.width*this.height,r=t(e,`${this.id}-intermediate-validity`,`uint32`,n);if(s(e.device,r,`${this.id} intermediate validity`),this.props.mode===`binary`){let i=t(e,`${this.id}-intermediate-values`,`uint32`,n);s(e.device,i,`${this.id} intermediate`),new f({...this.props,id:`${this.id}-${this.firstOperation}`,output:i,outputValidity:r,operation:this.firstOperation}).addToGraph(e),new f({...this.props,id:`${this.id}-${this.secondOperation}`,input:{id:`${this.id}-intermediate`,format:`uint32`,storage:{kind:`buffer`,values:i},validity:r},operation:this.secondOperation}).addToGraph(e);return}let i=t(e,`${this.id}-intermediate-values`,`float32`,n);s(e.device,i,`${this.id} intermediate`),new f({...this.props,id:`${this.id}-${this.firstOperation}`,output:i,outputValidity:r,operation:this.firstOperation}).addToGraph(e),new f({...this.props,id:`${this.id}-${this.secondOperation}`,input:{id:`${this.id}-intermediate`,format:`float32`,storage:{kind:`buffer`,values:i},validity:r},operation:this.secondOperation}).addToGraph(e)}},g=class extends h{constructor(e){super(e,`dilate`,`erode`,`gpu-raster-closing`)}};function _(e,t,n){return e.mode,{...e,id:n,operation:t}}function v(e,t){let n={id:t.id,width:t.width,height:t.height,radius:t.radius,structuringElement:t.structuringElement,borderMode:t.borderMode,borderValue:t.borderValue,noDataPolicy:t.noDataPolicy,outputValidity:t.outputValidity};return e.mode===`binary`?{...n,mode:`binary`,input:y(e.input),output:e.output}:{...n,mode:`grayscale`,input:y(e.input),output:e.output}}function y(e){switch(e.format){case`float32`:return{...e,storage:{...e.storage}};case`uint32`:return{...e,storage:{...e.storage}};case`sint32`:return{...e,storage:{...e.storage}}}}function b(e,t){let n=[t.input.storage.values,t.output,t.outputValidity,...t.input.validity?[t.input.validity]:[]];for(let r of n){if(r.buffer.graph!==e)throw Error(`${t.id} resources must belong to the target graph`);s(e.device,r,`${t.id} ${r.buffer.id}`)}let r=l(e.device,t.width,t.height,t.id),i=8+t.radius*2;if(i*i*Float32Array.BYTES_PER_ELEMENT*2>e.device.limits.maxComputeWorkgroupStorageSize)throw Error(`${t.id} morphology exceeds the device workgroup storage limit`);if(n.length>e.device.limits.maxStorageBuffersPerShaderStage)throw Error(`${t.id} morphology exceeds the device storage binding count`);return r}function x(e,t){switch(e){case`clamp`:return`sourceColumn = clamp(sourceColumn, 0i, i32(WIDTH) - 1i);
      sourceRow = clamp(sourceRow, 0i, i32(HEIGHT) - 1i);`;case`reflect`:return`sourceColumn = reflectCoordinate(sourceColumn, i32(WIDTH));
      sourceRow = reflectCoordinate(sourceRow, i32(HEIGHT));`;case`constant`:return`sample = ${o(t)};\n      validSample = true;\n      sampleSource = false;`;case`nodata`:return`sampleSource = false;`}}export{p as n,m as r,g as t};