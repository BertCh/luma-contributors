import{i as e}from"./gpu-dispatch-utils-Bq7ZJYzD.js";import{g as t,m as n}from"./construction-snapshot-DoJVhTks.js";import{d as r,f as i,h as a,i as o,n as s,o as c,r as l,s as u,u as d}from"./raster-utils-D69jkzq-.js";var f=8;function p(e,t,n={}){return g(e,t,n,`Raster overview`).metadata}var m=class{id;sourceMetadata;metadata;sourceWidth;sourceHeight;width;height;horizontalScale;verticalScale;sourcePixelOrigin;input;inputSum;inputValidCount;maximumInputValidCount;output;outputValidity;sum;validCount;constructor(e){this.id=e.id??`gpu-raster-overview`;let t=g(e.metadata,e.scale,e,this.id);if(this.sourceMetadata=t.sourceMetadata,this.metadata=t.metadata,this.sourceWidth=t.sourceWidth,this.sourceHeight=t.sourceHeight,this.width=t.width,this.height=t.height,this.horizontalScale=t.horizontalScale,this.verticalScale=t.verticalScale,this.sourcePixelOrigin=t.sourcePixelOrigin,this.input=e.input,this.inputSum=e.inputSum,this.inputValidCount=e.inputValidCount,this.output=e.output,this.outputValidity=e.outputValidity,this.sum=e.sum,this.validCount=e.validCount,this.input.storage.kind!==`buffer`||this.input.format!==`float32`)throw Error(`${this.id} requires a packed float32 source band`);let n=!!(this.inputSum||this.inputValidCount);if(!!this.inputSum!=!!this.inputValidCount)throw Error(`${this.id} weighted inputs require both source sums and valid counts`);if(n&&e.maximumInputValidCount===void 0)throw Error(`${this.id} weighted inputs require an explicit maximum valid-count bound`);if(this.maximumInputValidCount=e.maximumInputValidCount??1,!Number.isSafeInteger(this.maximumInputValidCount)||this.maximumInputValidCount<=0||!n&&this.maximumInputValidCount!==1)throw Error(`${this.id} maximum input valid count must be an exact positive bound`);let r=this.horizontalScale*this.verticalScale*this.maximumInputValidCount;if(!Number.isSafeInteger(r)||r>4294967295)throw Error(`${this.id} weighted valid counts could overflow uint32`);let s=d(this.input,e.metadata,`${this.id} input`),c=this.sourceWidth*this.sourceHeight,l=this.width*this.height,u=[this.input.storage.values,...this.input.validity?[this.input.validity]:[]];this.inputSum&&this.inputValidCount&&(i(this.inputSum,`float32`,c,`${this.id} input sum`),a(this.inputValidCount,c,`${this.id} input valid count`),u.push(this.inputSum,this.inputValidCount)),i(this.output,`float32`,l,`${this.id} output`),a(this.outputValidity,l,`${this.id} output validity`),i(this.sum,`float32`,l,`${this.id} sum`),a(this.validCount,l,`${this.id} valid count`),_(s,u,[this.output,this.outputValidity,this.sum,this.validCount],this.id),o(this.input.scale??1),o(this.input.offset??0)}addToGraph(e){let t=[{name:`sourceValues`,view:this.input.storage.values,readonly:!0},{name:`outputValues`,view:this.output,readonly:!1},{name:`outputValidity`,view:this.outputValidity,readonly:!1},{name:`outputSums`,view:this.sum,readonly:!1},{name:`outputValidCounts`,view:this.validCount,readonly:!1}];this.input.validity&&t.push({name:`sourceValidity`,view:this.input.validity,readonly:!0}),this.inputSum&&this.inputValidCount&&(t.push({name:`sourceSums`,view:this.inputSum,readonly:!0}),t.push({name:`sourceValidCounts`,view:this.inputValidCount,readonly:!0})),v(e,this.id,this.width,this.height,t,e=>this.getShaderSource(e))}getShaderSource(e){let n=this.input.validity?`@group(0) @binding(${e.get(`sourceValidity`)}) var<storage, read> sourceValidity: array<u32>;
const SOURCE_VALIDITY_OFFSET: u32 = ${t(this.input.validity)}u;`:``,r=this.inputSum&&this.inputValidCount?`@group(0) @binding(${e.get(`sourceSums`)}) var<storage, read> sourceSums: array<f32>;
@group(0) @binding(${e.get(`sourceValidCounts`)}) var<storage, read> sourceValidCounts: array<u32>;
const SOURCE_SUM_OFFSET: u32 = ${t(this.inputSum)}u;
const SOURCE_COUNT_OFFSET: u32 = ${t(this.inputValidCount)}u;`:``,i=this.input.noDataValue!==void 0&&!Number.isNaN(this.input.noDataValue)?` && rawSample != ${c(this.input.noDataValue,`float32`)}`:``,a=this.input.validity?` && sourceValidity[SOURCE_VALIDITY_OFFSET + sourceIndex] != 0u`:``,s=this.inputSum&&this.inputValidCount?`let sourceCount = sourceValidCounts[SOURCE_COUNT_OFFSET + sourceIndex];
          let sourceSum = sourceSums[SOURCE_SUM_OFFSET + sourceIndex];
          if (sourceCount > MAXIMUM_INPUT_COUNT) {
            coverageOverflowed = true;
          } else if (sourceCount != 0u && isFiniteValue(sourceSum)) {
            accumulatedSum += sourceSum;
            accumulatedCount += sourceCount;
          }`:`let calibratedSample = rawSample * ${o(this.input.scale??1)} + ${o(this.input.offset??0)};
          if (isFiniteValue(calibratedSample)) {
            accumulatedSum += calibratedSample;
            accumulatedCount += 1u;
          }`;return`
const SOURCE_WIDTH: u32 = ${this.sourceWidth}u;
const SOURCE_HEIGHT: u32 = ${this.sourceHeight}u;
const WIDTH: u32 = ${this.width}u;
const HEIGHT: u32 = ${this.height}u;
const SCALE_X: u32 = ${this.horizontalScale}u;
const SCALE_Y: u32 = ${this.verticalScale}u;
const MAXIMUM_INPUT_COUNT: u32 = ${this.maximumInputValidCount}u;
const SOURCE_OFFSET: u32 = ${t(this.input.storage.values)}u;
const OUTPUT_OFFSET: u32 = ${t(this.output)}u;
const OUTPUT_VALIDITY_OFFSET: u32 = ${t(this.outputValidity)}u;
const OUTPUT_SUM_OFFSET: u32 = ${t(this.sum)}u;
const OUTPUT_COUNT_OFFSET: u32 = ${t(this.validCount)}u;
@group(0) @binding(${e.get(`sourceValues`)}) var<storage, read> sourceValues: array<f32>;
@group(0) @binding(${e.get(`outputValues`)}) var<storage, read_write> outputValues: array<f32>;
@group(0) @binding(${e.get(`outputValidity`)}) var<storage, read_write> outputValidity: array<u32>;
@group(0) @binding(${e.get(`outputSums`)}) var<storage, read_write> outputSums: array<f32>;
@group(0) @binding(${e.get(`outputValidCounts`)}) var<storage, read_write> outputValidCounts: array<u32>;
${n}
${r}

fn isFiniteValue(value: f32) -> bool {
  return value == value && abs(value) <= 3.402823466e+38;
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) globalId: vec3<u32>) {
  if (globalId.x >= WIDTH || globalId.y >= HEIGHT) { return; }
  let minimumColumn = globalId.x * SCALE_X;
  let minimumRow = globalId.y * SCALE_Y;
  let maximumColumn = min(minimumColumn + SCALE_X, SOURCE_WIDTH);
  let maximumRow = min(minimumRow + SCALE_Y, SOURCE_HEIGHT);
  var accumulatedSum = 0.0;
  var accumulatedCount = 0u;
  var coverageOverflowed = false;
  for (var row = minimumRow; row < maximumRow; row++) {
    for (var column = minimumColumn; column < maximumColumn; column++) {
      let sourceIndex = row * SOURCE_WIDTH + column;
      let rawSample = sourceValues[SOURCE_OFFSET + sourceIndex];
      if (isFiniteValue(rawSample)${i}${a}) {
        ${s}
      }
    }
  }
  let outputIndex = globalId.y * WIDTH + globalId.x;
  let mean = accumulatedSum / f32(max(accumulatedCount, 1u));
  let outputIsValid =
    accumulatedCount != 0u && !coverageOverflowed &&
    isFiniteValue(accumulatedSum) && isFiniteValue(mean);
  let invalidValue = bitcast<f32>(0x7fc00000u | (outputIndex & 0u));
  outputValues[OUTPUT_OFFSET + outputIndex] = select(invalidValue, mean, outputIsValid);
  outputValidity[OUTPUT_VALIDITY_OFFSET + outputIndex] = select(0u, 1u, outputIsValid);
  outputSums[OUTPUT_SUM_OFFSET + outputIndex] = select(0.0, accumulatedSum, outputIsValid);
  outputValidCounts[OUTPUT_COUNT_OFFSET + outputIndex] = select(0u, accumulatedCount, outputIsValid);
}`}},h=class{id;sourceMetadata;metadata;sourceWidth;sourceHeight;width;height;horizontalScale;verticalScale;sourcePixelOrigin;input;policy;output;outputValidity;validCount;constructor(e){this.id=e.id??`gpu-raster-categorical-overview`;let t=g(e.metadata,e.scale,e,this.id);if(this.sourceMetadata=t.sourceMetadata,this.metadata=t.metadata,this.sourceWidth=t.sourceWidth,this.sourceHeight=t.sourceHeight,this.width=t.width,this.height=t.height,this.horizontalScale=t.horizontalScale,this.verticalScale=t.verticalScale,this.sourcePixelOrigin=t.sourcePixelOrigin,this.input=e.input,this.policy=e.policy,this.output=e.output,this.outputValidity=e.outputValidity,this.validCount=e.validCount,this.input.storage.kind!==`buffer`||this.input.format!==`uint32`&&this.input.format!==`sint32`)throw Error(`${this.id} requires exact uint32 or sint32 categorical samples`);if(this.policy!==`nearest`&&this.policy!==`mode`)throw Error(`${this.id} category policy must be nearest or mode`);let n=d(this.input,e.metadata,`${this.id} input`),r=this.width*this.height;i(this.output,this.input.format,r,`${this.id} output`),a(this.outputValidity,r,`${this.id} output validity`);let o=[this.input.storage.values,...this.input.validity?[this.input.validity]:[]],s=[this.output,this.outputValidity];this.validCount&&(a(this.validCount,r,`${this.id} valid count`),s.push(this.validCount)),_(n,o,s,this.id)}addToGraph(e){let t=[{name:`sourceValues`,view:this.input.storage.values,readonly:!0},{name:`outputValues`,view:this.output,readonly:!1},{name:`outputValidity`,view:this.outputValidity,readonly:!1}];this.input.validity&&t.push({name:`sourceValidity`,view:this.input.validity,readonly:!0}),this.validCount&&t.push({name:`outputValidCounts`,view:this.validCount,readonly:!1}),v(e,this.id,this.width,this.height,t,e=>this.getShaderSource(e))}getShaderSource(e){let n=u(this.input.format),r=this.input.validity?`@group(0) @binding(${e.get(`sourceValidity`)}) var<storage, read> sourceValidity: array<u32>;
const SOURCE_VALIDITY_OFFSET: u32 = ${t(this.input.validity)}u;`:``,i=this.validCount?`@group(0) @binding(${e.get(`outputValidCounts`)}) var<storage, read_write> outputValidCounts: array<u32>;
const OUTPUT_COUNT_OFFSET: u32 = ${t(this.validCount)}u;`:``,a=this.input.noDataValue===void 0?``:` && value != ${c(this.input.noDataValue,this.input.format)}`,o=this.input.validity?` && sourceValidity[SOURCE_VALIDITY_OFFSET + index] != 0u`:``,s=this.input.format===`uint32`?`0u`:`0i`,l=this.policy===`nearest`?`let nearestColumn = minimumColumn + (maximumColumn - minimumColumn - 1u) / 2u;
  let nearestRow = minimumRow + (maximumRow - minimumRow - 1u) / 2u;
  let nearestIndex = nearestRow * SOURCE_WIDTH + nearestColumn;
  selectedValue = sourceValues[SOURCE_OFFSET + nearestIndex];
  selectedIsValid = isValidCategory(nearestIndex, selectedValue);`:`var highestFrequency = 0u;
  for (var candidateRow = minimumRow; candidateRow < maximumRow; candidateRow++) {
    for (var candidateColumn = minimumColumn; candidateColumn < maximumColumn; candidateColumn++) {
      let candidateIndex = candidateRow * SOURCE_WIDTH + candidateColumn;
      let candidate = sourceValues[SOURCE_OFFSET + candidateIndex];
      if (!isValidCategory(candidateIndex, candidate)) { continue; }
      var frequency = 0u;
      for (var comparisonRow = minimumRow; comparisonRow < maximumRow; comparisonRow++) {
        for (
          var comparisonColumn = minimumColumn;
          comparisonColumn < maximumColumn;
          comparisonColumn++
        ) {
          let comparisonIndex = comparisonRow * SOURCE_WIDTH + comparisonColumn;
          let comparison = sourceValues[SOURCE_OFFSET + comparisonIndex];
          if (isValidCategory(comparisonIndex, comparison) && comparison == candidate) {
            frequency++;
          }
        }
      }
      if (
        frequency > highestFrequency ||
        (frequency == highestFrequency && (!selectedIsValid || candidate < selectedValue))
      ) {
        highestFrequency = frequency;
        selectedValue = candidate;
        selectedIsValid = true;
      }
    }
  }`,d=this.validCount?`outputValidCounts[OUTPUT_COUNT_OFFSET + outputIndex] = coverageCount;`:``;return`
const SOURCE_WIDTH: u32 = ${this.sourceWidth}u;
const SOURCE_HEIGHT: u32 = ${this.sourceHeight}u;
const WIDTH: u32 = ${this.width}u;
const HEIGHT: u32 = ${this.height}u;
const SCALE_X: u32 = ${this.horizontalScale}u;
const SCALE_Y: u32 = ${this.verticalScale}u;
const SOURCE_OFFSET: u32 = ${t(this.input.storage.values)}u;
const OUTPUT_OFFSET: u32 = ${t(this.output)}u;
const OUTPUT_VALIDITY_OFFSET: u32 = ${t(this.outputValidity)}u;
@group(0) @binding(${e.get(`sourceValues`)}) var<storage, read> sourceValues: array<${n}>;
@group(0) @binding(${e.get(`outputValues`)}) var<storage, read_write> outputValues: array<${n}>;
@group(0) @binding(${e.get(`outputValidity`)}) var<storage, read_write> outputValidity: array<u32>;
${r}
${i}

fn isValidCategory(index: u32, value: ${n}) -> bool {
  return true${a}${o};
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) globalId: vec3<u32>) {
  if (globalId.x >= WIDTH || globalId.y >= HEIGHT) { return; }
  let minimumColumn = globalId.x * SCALE_X;
  let minimumRow = globalId.y * SCALE_Y;
  let maximumColumn = min(minimumColumn + SCALE_X, SOURCE_WIDTH);
  let maximumRow = min(minimumRow + SCALE_Y, SOURCE_HEIGHT);
  var coverageCount = 0u;
  for (var row = minimumRow; row < maximumRow; row++) {
    for (var column = minimumColumn; column < maximumColumn; column++) {
      let sourceIndex = row * SOURCE_WIDTH + column;
      let sample = sourceValues[SOURCE_OFFSET + sourceIndex];
      if (isValidCategory(sourceIndex, sample)) { coverageCount++; }
    }
  }
  var selectedValue = ${s};
  var selectedIsValid = false;
  ${l}
  let outputIndex = globalId.y * WIDTH + globalId.x;
  outputValues[OUTPUT_OFFSET + outputIndex] = select(${s}, selectedValue, selectedIsValid);
  outputValidity[OUTPUT_VALIDITY_OFFSET + outputIndex] = select(0u, 1u, selectedIsValid);
  ${d}
}`}};function g(e,t,n,i){r(e,`${i} source`);let a=typeof t==`number`?[t,t]:t;if(!Array.isArray(a)||a.length!==2||!a.every(e=>Number.isSafeInteger(e)&&e>=1&&e<=f))throw Error(`${i} overview scale must contain integers from one through eight`);let o=e.level??0,s=e.levelZeroOrigin;if(n.sourcePixelOrigin===void 0&&o>0&&s&&(s[0]!==0||s[1]!==0))throw Error(`${i} nonzero overview tile origins require explicit current-level source coordinates`);let c=n.sourcePixelOrigin??(o===0&&s?s:[0,0]);if(!Array.isArray(c)||c.length!==2||!c.every(e=>Number.isSafeInteger(e)&&e>=0))throw Error(`${i} source pixel origin must contain non-negative safe integers`);if(c[0]%a[0]!==0||c[1]%a[1]!==0)throw Error(`${i} source pixel origin must align to the generated overview grid`);let l=n.level??o+1;if(!Number.isSafeInteger(l)||l<=o)throw Error(`${i} target overview level must exceed its source level`);let u=Math.ceil(e.width/a[0]),d=Math.ceil(e.height/a[1]),[p,m,h,g,_,v]=e.affine,y=e.pixelInterpretation===`point`?(a[0]-1)/2:0,b=e.pixelInterpretation===`point`?(a[1]-1)/2:0,x=Object.freeze({width:u,height:d,affine:Object.freeze([p*a[0],m*a[1],h+p*y+m*b,g*a[0],_*a[1],v+g*y+_*b]),pixelInterpretation:e.pixelInterpretation,...e.coordinateReferenceSystem?{coordinateReferenceSystem:e.coordinateReferenceSystem}:{},...e.levelZeroOrigin?{levelZeroOrigin:Object.freeze([...e.levelZeroOrigin])}:{},level:l});return r(x,`${i} target`),{sourceMetadata:e,metadata:x,sourceWidth:e.width,sourceHeight:e.height,width:u,height:d,horizontalScale:a[0],verticalScale:a[1],sourcePixelOrigin:Object.freeze([...c])}}function _(e,t,n,r){let i=t.map(e=>e.buffer);for(let[a,o]of n.entries()){if(o.buffer.graph!==e||t.some(t=>t.buffer.graph!==e))throw Error(`${r} resources must belong to the same graph`);if(i.includes(o.buffer)||n.slice(a+1).some(e=>e.buffer===o.buffer))throw Error(`${r} inputs and outputs must use separate buffers`)}}function v(t,r,i,a,o,c){if(o.length>t.device.limits.maxStorageBuffersPerShaderStage)throw Error(`${r} exceeds the device storage binding count`);let u=[],d=[],f=new Map;for(let[e,n]of o.entries()){if(n.view.buffer.graph!==t)throw Error(`${r} resources must belong to the target graph`);s(t.device,n.view,`${r} ${n.view.buffer.id}`),u.push({buffer:n.view,usage:n.readonly?`storage-read`:`storage-write`}),d.push({name:n.name,type:n.readonly?`read-only-storage`:`storage`,group:0,location:e}),f.set(n.name,e)}let p=l(t.device,i,a,r);t.addComputePass({id:r,resources:u,compile:({device:t})=>{let i=new e(t,{id:r,source:c(f),shaderLayout:{bindings:d}});return{encode:({computePass:e,getBuffer:t})=>{let r={};for(let e of o)r[e.name]=n(e.view,t);let a=r;i.dispatch(e,{bindings:a,x:p[0],y:p[1]})},destroy:()=>i.destroy()}}})}export{m as n,p as r,h as t};