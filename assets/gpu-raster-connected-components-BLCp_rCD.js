import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{t}from"./gpu-raster-DyQ7IG51.js";import{D as n,I as r,N as i,O as a,P as o,_ as s,i as c,j as l,v as u,w as d,x as f,y as p}from"./gpu-contributor-utils-OuVhDNj4.js";import{d as m,g as h,m as g,n as _,r as v}from"./construction-snapshot-DoJVhTks.js";import{i as y}from"./graph-chunk-dispatch-DLy3DHz3.js";import{c as b,i as x}from"./raster-band-utils-CSuUYOxG.js";import{t as S}from"./weak-component-forest-DgpVziQK.js";import{i as C}from"./gpu-dispatch-utils-Bq7ZJYzD.js";import{t as w}from"./gpu-scan-DYqXBYCv.js";import{f as T,h as E,n as D,r as O}from"./raster-utils-D69jkzq-.js";import{n as k,r as A,t as j}from"./raster-component-forest-D3t3vqRS.js";import{m as M,s as N,t as P}from"./wgsl-kernel-nodes-fscJqtt3.js";import{a as ee,n as te}from"./raster-grid-metadata-DO6MhI3g.js";import{o as ne,r as re}from"./sorted-segment-sums-CXGMYNg_.js";import{p as ie,r as ae}from"./wgsl-common-BKrfDSni.js";import{t as oe}from"./gpu-raster-patch-metrics-Cc3y2r-5.js";import{a as se,i as ce}from"./patch-labels-BHuV5y_K.js";import{r as le}from"./raster-storage-preflight-7PdhsIKy.js";var F=class{id;width;height;input;inputValidity;converged;output;outputValidity;componentCount;overflow;requiredComponentCount;capacity;constructor(e){if(this.id=e.id??`gpu-raster-dense-components`,this.width=e.width,this.height=e.height,this.input=e.input,this.inputValidity=e.inputValidity,this.converged=e.converged,this.output=e.output,this.outputValidity=e.outputValidity,this.componentCount=e.componentCount,this.overflow=e.overflow,this.requiredComponentCount=e.requiredComponentCount,!Number.isSafeInteger(this.width)||this.width<=0||!Number.isSafeInteger(this.height)||this.height<=0)throw Error(`${this.id} dimensions must be positive safe integers`);let t=this.width*this.height;if(!Number.isSafeInteger(t)||t>4294967295)throw Error(`${this.id} pixel count and dense component identifiers must fit in uint32`);if(this.capacity=e.capacity??t,!Number.isSafeInteger(this.capacity)||this.capacity<0||this.capacity>t)throw Error(`${this.id} component capacity must be an integer from zero through pixel count`);T(this.input,`uint32`,t,`${this.id} sparse labels`),E(this.inputValidity,t,`${this.id} sparse validity`),E(this.converged,1,`${this.id} convergence state`),T(this.output,`uint32`,t,`${this.id} dense labels`),E(this.outputValidity,t,`${this.id} dense validity`),E(this.componentCount,1,`${this.id} component count`),E(this.overflow,1,`${this.id} component overflow`),this.requiredComponentCount&&E(this.requiredComponentCount,1,`${this.id} required component count`);let n=this.getBorrowedViews(),r=this.input.buffer.graph;for(let[e,t]of n.entries()){if(t.buffer.graph!==r)throw Error(`${this.id} dense component inputs and outputs must belong to the same graph`);if(n.slice(e+1).some(e=>e.buffer===t.buffer))throw Error(`${this.id} dense component inputs and outputs must use separate buffers`)}}addToGraph(e){if(e.device.type!==`webgpu`)throw Error(`${this.id} dense component relabeling requires a WebGPU device`);for(let t of this.getBorrowedViews()){if(t.buffer.graph!==e)throw Error(`${this.id} resources must belong to the target graph`);D(e.device,t,`${this.id} ${t.buffer.id}`)}if(e.device.limits.maxComputeInvocationsPerWorkgroup<256||e.device.limits.maxComputeWorkgroupSizeX<256)throw Error(`${this.id} representative scan exceeds device workgroup limits`);let t=O(e.device,this.width,this.height,this.id),n=this.width*this.height,r=m(e,`${this.id}-root-flags`,`uint32`,n),i=m(e,`${this.id}-root-offsets`,`uint32`,n);D(e.device,r,`${this.id} representative flags`),D(e.device,i,`${this.id} representative offsets`),this.addMarkPass(e,r,t),e.add(new w({id:`${this.id}-scan`,input:r,output:i,mode:`exclusive`})),this.addScatterPass(e,r,i,t),this.addPublicationPass(e,r,i)}addMarkPass(e,t,n){I(e,`${this.id}-mark-roots`,[{name:`sparseLabels`,view:this.input,usage:`storage-read`},{name:`sparseValidity`,view:this.inputValidity,usage:`storage-read`},{name:`convergenceValues`,view:this.converged,usage:`storage-read`},{name:`rootFlags`,view:t,usage:`storage-write`}],e=>`
const WIDTH: u32 = ${this.width}u;
const HEIGHT: u32 = ${this.height}u;
const INPUT_OFFSET: u32 = ${h(this.input)}u;
const VALIDITY_OFFSET: u32 = ${h(this.inputValidity)}u;
const CONVERGENCE_OFFSET: u32 = ${h(this.converged)}u;
const ROOT_OFFSET: u32 = ${h(t)}u;
@group(0) @binding(${e.get(`sparseLabels`)}) var<storage, read> sparseLabels: array<u32>;
@group(0) @binding(${e.get(`sparseValidity`)}) var<storage, read> sparseValidity: array<u32>;
@group(0) @binding(${e.get(`convergenceValues`)}) var<storage, read> convergenceValues: array<u32>;
@group(0) @binding(${e.get(`rootFlags`)}) var<storage, read_write> rootFlags: array<u32>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) globalId: vec3<u32>) {
  if (globalId.x >= WIDTH || globalId.y >= HEIGHT) { return; }
  let pixelIndex = globalId.y * WIDTH + globalId.x;
  let isRepresentative = convergenceValues[CONVERGENCE_OFFSET] != 0u &&
    sparseValidity[VALIDITY_OFFSET + pixelIndex] != 0u &&
    sparseLabels[INPUT_OFFSET + pixelIndex] == pixelIndex + 1u;
  rootFlags[ROOT_OFFSET + pixelIndex] = select(0u, 1u, isRepresentative);
}`,n)}addScatterPass(e,t,n,r){I(e,`${this.id}-scatter`,[{name:`sparseLabels`,view:this.input,usage:`storage-read`},{name:`sparseValidity`,view:this.inputValidity,usage:`storage-read`},{name:`convergenceValues`,view:this.converged,usage:`storage-read`},{name:`rootFlags`,view:t,usage:`storage-read`},{name:`rootOffsets`,view:n,usage:`storage-read`},{name:`denseLabels`,view:this.output,usage:`storage-write`},{name:`denseValidity`,view:this.outputValidity,usage:`storage-write`}],e=>`
const WIDTH: u32 = ${this.width}u;
const HEIGHT: u32 = ${this.height}u;
const PIXEL_COUNT: u32 = ${this.width*this.height}u;
const CAPACITY: u32 = ${this.capacity}u;
const INPUT_OFFSET: u32 = ${h(this.input)}u;
const INPUT_VALIDITY_OFFSET: u32 = ${h(this.inputValidity)}u;
const CONVERGENCE_OFFSET: u32 = ${h(this.converged)}u;
const ROOT_OFFSET: u32 = ${h(t)}u;
const SCAN_OFFSET: u32 = ${h(n)}u;
const OUTPUT_OFFSET: u32 = ${h(this.output)}u;
const OUTPUT_VALIDITY_OFFSET: u32 = ${h(this.outputValidity)}u;
@group(0) @binding(${e.get(`sparseLabels`)}) var<storage, read> sparseLabels: array<u32>;
@group(0) @binding(${e.get(`sparseValidity`)}) var<storage, read> sparseValidity: array<u32>;
@group(0) @binding(${e.get(`convergenceValues`)}) var<storage, read> convergenceValues: array<u32>;
@group(0) @binding(${e.get(`rootFlags`)}) var<storage, read> rootFlags: array<u32>;
@group(0) @binding(${e.get(`rootOffsets`)}) var<storage, read> rootOffsets: array<u32>;
@group(0) @binding(${e.get(`denseLabels`)}) var<storage, read_write> denseLabels: array<u32>;
@group(0) @binding(${e.get(`denseValidity`)}) var<storage, read_write> denseValidity: array<u32>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) globalId: vec3<u32>) {
  if (globalId.x >= WIDTH || globalId.y >= HEIGHT) { return; }
  let pixelIndex = globalId.y * WIDTH + globalId.x;
  let sparseLabel = sparseLabels[INPUT_OFFSET + pixelIndex];
  var observationIsValid = convergenceValues[CONVERGENCE_OFFSET] != 0u &&
    sparseValidity[INPUT_VALIDITY_OFFSET + pixelIndex] != 0u;
  var denseLabel = 0u;
  if (observationIsValid && sparseLabel != 0u) {
    if (sparseLabel <= PIXEL_COUNT) {
      let rootIndex = sparseLabel - 1u;
      if (rootFlags[ROOT_OFFSET + rootIndex] != 0u) {
        denseLabel = rootOffsets[SCAN_OFFSET + rootIndex] + 1u;
        observationIsValid = denseLabel <= CAPACITY;
      } else {
        observationIsValid = false;
      }
    } else {
      observationIsValid = false;
    }
  }
  denseLabels[OUTPUT_OFFSET + pixelIndex] = select(0u, denseLabel, observationIsValid);
  denseValidity[OUTPUT_VALIDITY_OFFSET + pixelIndex] = select(0u, 1u, observationIsValid);
}`,r)}addPublicationPass(e,t,n){let r=[{name:`rootFlags`,view:t,usage:`storage-read`},{name:`rootOffsets`,view:n,usage:`storage-read`},{name:`convergenceValues`,view:this.converged,usage:`storage-read`},{name:`componentCounts`,view:this.componentCount,usage:`storage-write`},{name:`overflowValues`,view:this.overflow,usage:`storage-write`}];this.requiredComponentCount&&r.push({name:`requiredComponentCounts`,view:this.requiredComponentCount,usage:`storage-write`}),I(e,`${this.id}-publish`,r,e=>{let r=this.requiredComponentCount,i=r?`@group(0) @binding(${e.get(`requiredComponentCounts`)}) var<storage, read_write> requiredComponentCounts: array<u32>;
const REQUIRED_OFFSET: u32 = ${h(r)}u;`:``,a=r?`requiredComponentCounts[REQUIRED_OFFSET] = exactCount;`:``;return`
const LAST_INDEX: u32 = ${this.width*this.height-1}u;
const CAPACITY: u32 = ${this.capacity}u;
const ROOT_OFFSET: u32 = ${h(t)}u;
const SCAN_OFFSET: u32 = ${h(n)}u;
const CONVERGENCE_OFFSET: u32 = ${h(this.converged)}u;
const COUNT_OFFSET: u32 = ${h(this.componentCount)}u;
const OVERFLOW_OFFSET: u32 = ${h(this.overflow)}u;
@group(0) @binding(${e.get(`rootFlags`)}) var<storage, read> rootFlags: array<u32>;
@group(0) @binding(${e.get(`rootOffsets`)}) var<storage, read> rootOffsets: array<u32>;
@group(0) @binding(${e.get(`convergenceValues`)}) var<storage, read> convergenceValues: array<u32>;
@group(0) @binding(${e.get(`componentCounts`)}) var<storage, read_write> componentCounts: array<u32>;
@group(0) @binding(${e.get(`overflowValues`)}) var<storage, read_write> overflowValues: array<u32>;
${i}

@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) globalId: vec3<u32>) {
  if (globalId.x != 0u || globalId.y != 0u) { return; }
  let totalRoots = rootOffsets[SCAN_OFFSET + LAST_INDEX] + rootFlags[ROOT_OFFSET + LAST_INDEX];
  let exactCount = select(0u, totalRoots, convergenceValues[CONVERGENCE_OFFSET] != 0u);
  componentCounts[COUNT_OFFSET] = min(exactCount, CAPACITY);
  overflowValues[OVERFLOW_OFFSET] = select(0u, 1u, exactCount > CAPACITY);
  ${a}
}`},[1,1])}getBorrowedViews(){return[this.input,this.inputValidity,this.converged,this.output,this.outputValidity,this.componentCount,this.overflow,...this.requiredComponentCount?[this.requiredComponentCount]:[]]}};function I(e,t,n,r,i){if(n.length>e.device.limits.maxStorageBuffersPerShaderStage)throw Error(`${t} exceeds the device storage binding count`);let a=[],o=[],s=new Map;for(let[r,i]of n.entries()){if(i.view.buffer.graph!==e)throw Error(`${t} resources must belong to the target graph`);D(e.device,i.view,`${t} ${i.view.buffer.id}`),a.push({buffer:i.view,usage:i.usage}),o.push({name:i.name,type:i.usage===`storage-read`?`read-only-storage`:`storage`,group:0,location:r}),s.set(i.name,r)}e.addComputePass({id:t,resources:a,compile:({device:e})=>{let a=new C(e,{id:t,source:r(s),shaderLayout:{bindings:o}});return{encode:({computePass:e,getBuffer:t})=>{let r={};for(let e of n)r[e.name]=g(e.view,t);let o=r;a.dispatch(e,{bindings:o,x:i[0],y:i[1]})},destroy:()=>a.destroy()}}})}var L=4294967295,R=2**-126;function z(t,n,r){f(t,n,r),e(t,r===0||Math.abs(Math.fround(r))>=R,`${n} must be zero or a normal float32 value after packing`)}var B=1073741823,V=64;function H(e,t,n,r){return 10+4*t+S(e)+V+(n?12:0)+(n&&r?272:0)}function U(e,t,n,r,i,a,o,s,c,l){let{width:u,height:d}=r,f=o.ids.length,{cellCount:p,minimumColumn:m,minimumRow:h,maximumColumn:g,maximumRow:_}=o;return[...new oe({id:`${t}-patch-metrics`,grid:r,labels:c,output:{pixelCounts:p,minColumns:m,minRows:h,maxColumns:g,maxRows:_}}).getCommandNodes(e),N(e,{id:`${t}-identity`,operation:n,variant:`component-identity`,bindings:[{name:`parents`,view:s,type:`u32`,access:`read`},{name:`patchLabels`,view:c,type:`u32`,access:`read`},{name:`classBand`,view:i,type:`u32`,access:`read`},{name:`classValues`,view:o.classValues,type:`u32`,access:`read_write`},{name:`firstCells`,view:o.ids,type:`u32`,access:`read_write`}],invocationCount:s.length,body:`let label = patchLabels[patchLabelsOffset + index];
  if (parents[parentsOffset + index] == index && label != 0u && label <= ${f}u) {
    let componentRow = label - 1u;
    firstCells[firstCellsOffset + componentRow] = index;
    classValues[classValuesOffset + componentRow] = classBand[classBandOffset + index];
  }`}),N(e,{id:`${t}-raster-edge`,operation:n,variant:`raster-edge`,bindings:[{name:`cellCount`,view:p,type:`u32`,access:`read`},{name:`minimumColumn`,view:m,type:`u32`,access:`read`},{name:`minimumRow`,view:h,type:`u32`,access:`read`},{name:`maximumColumn`,view:g,type:`u32`,access:`read`},{name:`maximumRow`,view:_,type:`u32`,access:`read`},{name:`touchesRasterEdge`,view:o.touchesRasterEdge,type:`u32`,access:`read_write`}],invocationCount:f,body:`let touchesEdge = minimumColumn[minimumColumnOffset + index] == 0u ||
    minimumRow[minimumRowOffset + index] == 0u ||
    maximumColumn[maximumColumnOffset + index] == ${u-1}u ||
    maximumRow[maximumRowOffset + index] == ${d-1}u;
  touchesRasterEdge[touchesRasterEdgeOffset + index] = u32(cellCount[cellCountOffset + index] > 0u && touchesEdge);`}),...a&&o.values?ue(e,t,n,r,a,o.values,c,l):[]]}function ue(e,t,n,r,i,a,o,s){let c=o.length,l=a.sum.length,{band:u,nodes:d}=s?{band:i,nodes:[]}:x(e,`${t}-value-band`,i,r,!0),f=u.validity?`sampleValidity[sampleValidityOffset + index] != 0u`:`true`,p=s?`let rawValue = valueSamples[valueSamplesOffset + index];
  let flags = parameters[parametersOffset + 0u];
  let noDataValue = bitcast<f32>(parameters[parametersOffset + 2u]);
  let scale = bitcast<f32>(parameters[parametersOffset + 3u]);
  let offset = bitcast<f32>(parameters[parametersOffset + 4u]);
  let value = rawValue * scale + offset;
  let observed = ${f} && isFiniteValue(rawValue) && isFiniteValue(value) &&
    ((flags & 2u) == 0u || rawValue != noDataValue);`:`let value = valueSamples[valueSamplesOffset + index];
  let observed = ${f} && isFiniteValue(value);`,h=m(e,`${t}-contributions`,`float32`,c),g=m(e,`${t}-value-flags`,`uint32`,c),_=m(e,`${t}-value-segment-keys`,`uint32`,c);return[...d,N(e,{id:`${t}-value-contributions`,operation:n,variant:`value-contributions`,bindings:[{name:`patchLabels`,view:o,type:`u32`,access:`read`},{name:`valueSamples`,view:u.storage.values,type:`f32`,access:`read`},...u.validity?[{name:`sampleValidity`,view:u.validity,type:`u32`,access:`read`}]:[],...s?[{name:`parameters`,view:s,type:`u32`,access:`read`}]:[],{name:`contributions`,view:h,type:`f32`,access:`read_write`},{name:`valueFlags`,view:g,type:`u32`,access:`read_write`},{name:`segmentKeys`,view:_,type:`u32`,access:`read_write`}],invocationCount:c,declarations:ie,body:`let label = patchLabels[patchLabelsOffset + index];
  ${p}
  valueFlags[valueFlagsOffset + index] = u32(observed);
  segmentKeys[segmentKeysOffset + index] = select(label - 1u, ${l}u, label == 0u);
  contributions[contributionsOffset + index] = select(0.0, value, observed);`}),P(e,{id:`${t}-value-count-clear`,operation:n,view:a.validCount,type:`u32`,value:`0u`}),N(e,{id:`${t}-value-counts`,operation:n,variant:`value-counts`,bindings:[{name:`keys`,view:o,type:`u32`,access:`read`},{name:`valueFlags`,view:g,type:`u32`,access:`read`},{name:`validCount`,view:a.validCount,type:`atomic<u32>`,access:`read_write`}],invocationCount:se(r.width,r.height),declarations:`const WIDTH: u32 = ${r.width}u;`,body:ce(r.width,{declareRunState:`var runValidCount = 0u;`,onRunStart:`runValidCount = 0u;`,onPixel:`runValidCount += valueFlags[valueFlagsOffset + rowBase + column];`,onRun:`if (runKey <= ${l}u && runValidCount > 0u) {
          atomicAdd(&validCount[validCountOffset + runKey - 1u], runValidCount);
        }`})}),...ne(e,{id:`${t}-value-sums`,operation:n,segmentCount:l,segmentKeys:_,sumContributions:h,sums:a.sum}),N(e,{id:`${t}-value-means`,operation:n,variant:`value-means`,bindings:[{name:`validCount`,view:a.validCount,type:`u32`,access:`read`},{name:`componentSum`,view:a.sum,type:`u32`,access:`read`},{name:`mean`,view:a.mean,type:`f32`,access:`read_write`}],invocationCount:l,declarations:ae,body:`let population = validCount[validCountOffset + index];
  let sumBits = componentSum[componentSumOffset + index];
  // A non-finite reduction makes the mean unavailable, even if it would fit in float32.
  if (population == 0u || (sumBits & 0x7f800000u) == 0x7f800000u) {
    mean[meanOffset + index] = getNaN();
  } else {
    mean[meanOffset + index] = bitcast<f32>(sumBits) / f32(population);
  }`})]}var W=`${j}u`;function de(e,t,n,r,i,a,o){let{grid:s,input:l,output:u}=r,{status:d}=u.components,f=m(e,`${t}-vertex-mask`,`uint32`,i),p=m(e,`${t}-parents`,`uint32`,i),h=m(e,`${t}-forest-ready`,`uint32`,1),g=m(e,`${t}-sparse-labels`,`uint32`,i),_=m(e,`${t}-patch-labels`,`uint32`,i),v=m(e,`${t}-dense-overflow`,`uint32`,1),y=`${t}-dense`,b=Math.ceil(s.width/8)*Math.ceil(s.height/8);return[...A(e,t,n,r,d,f,p,h,o),N(e,{id:`${t}-sparse-labels`,operation:n,variant:`sparse-label-adapter`,bindings:[G(`parents`,p),K(`sparseLabels`,g)],invocationCount:i,body:`let parent = parents[parentsOffset + index];
  sparseLabels[sparseLabelsOffset + index] = select(parent + 1u, 0u, parent == ${W});`}),...c(e,()=>new F({id:y,width:s.width,height:s.height,input:g,inputValidity:f,converged:h,output:_,outputValidity:u.validity,componentCount:d.requiredCount,overflow:v}).addToGraph(e)).map(e=>{let t=e.id.slice(y.length+1);if(t!==`mark-roots`&&t!==`scatter`&&t!==`publish`)return e;let r=t===`publish`;return{...e,workload:{operation:n,variant:`dense-${t}`,commandCount:1,maximumWorkgroupCount:r?1:b,maximumInvocationCount:r?1:b*64}}}),N(e,{id:`${t}-labels`,operation:n,variant:r.labelMode===`dense`?`dense-labels`:`minimum-cell-labels`,bindings:[r.labelMode===`dense`?G(`patchLabels`,_):G(`parents`,p),K(`labels`,u.labels)],invocationCount:i,body:r.labelMode===`dense`?`let label = patchLabels[patchLabelsOffset + index];
  labels[labelsOffset + index] = select(label - 1u, ${W}, label == 0u);`:`labels[labelsOffset + index] = parents[parentsOffset + index];`}),N(e,{id:`${t}-status`,operation:n,variant:`component-status`,bindings:[G(`requiredCount`,d.requiredCount),G(`converged`,d.converged),K(`count`,d.count),K(`componentCount`,d.componentCount),K(`overflow`,d.overflow),K(`complete`,d.complete),K(`iterationLimitReached`,d.iterationLimitReached)],invocationCount:1,body:`let population = requiredCount[requiredCountOffset];
  let finished = converged[convergedOffset] != 0u;
  let truncated = population > ${a}u;
  count[countOffset] = min(population, ${a}u);
  componentCount[componentCountOffset] = select(${L}u, population, finished);
  overflow[overflowOffset] = u32(truncated);
  complete[completeOffset] = u32(finished && !truncated);
  iterationLimitReached[iterationLimitReachedOffset] = u32(!finished);`}),...a>0?U(e,t,n,s,l.storage.values,r.valueBand,u.components,p,_,r.parameters):[]]}function G(e,t){return{name:e,view:t,type:`u32`,access:`read`}}function K(e,t){return{name:e,view:t,type:`u32`,access:`read_write`}}function q(t,r,i,o,s,c=0){let{width:l,height:u}=i,d=l*u,f=Uint32Array.BYTES_PER_ELEMENT;n(r,t,s),le(t,r,s.filter(e=>e&&e.length>0),{"raster cell plane":d*f,"component adjacency offsets":(d+1)*f,"component adjacency neighbors":d*(o===8?4:2)*f,"iteration dispatch gate":24,"value segment offsets":c>0?(c+1)*f:0});let{limits:p}=t.device;e(r,t.device.type===`webgpu`,`device must support WebGPU`),e(r,p.maxComputeWorkgroupSizeX>=256&&p.maxComputeInvocationsPerWorkgroup>=256&&p.maxComputeWorkgroupSizeY>=8,`device must support a 256-thread linear and an 8 × 8 raster workgroup`),a(r,`storage bindings per shader stage`,7,p.maxStorageBuffersPerShaderStage);let m=8*p.maxComputeWorkgroupsPerDimension;a(r,`grid width`,l,m),a(r,`grid height`,u,m);let{layout:h}=M(t,{id:r,operation:`${r} grid cell count`,bindings:[],invocationCount:d,workgroupSize:256});if(c>0){let[e,n]=re(c);M(t,{id:r,operation:`${r} output.components capacity`,bindings:[],invocationCount:e,workgroupSize:n})}return h.x*h.y*h.z}var J=`GPURasterConnectedComponents`,Y=[`ids`,`classValues`,`cellCount`,`minimumColumn`,`minimumRow`,`maximumColumn`,`maximumRow`,`touchesRasterEdge`],X=[`validCount`,`sum`,`mean`],Z=[`count`,`requiredCount`,`overflow`,`componentCount`,`iterationCount`,`converged`,`iterationLimitReached`,`complete`],fe=class{id;estimatedCommandNodeCount;props;cellCount;capacity;inputs;outputs;constructor(n){let r=_(n,[`id`,`grid`,`input`,`foregroundClasses`,`connectivity`,`labelMode`,`maximumIterations`,`valueBand`,`parameters`,`output`]),o=r.id??`raster-connected-components`;this.id=o;let c=r.connectivity??4,m=r.labelMode??`minimum-cell`,h=r.maximumIterations??32,g=te(r.grid),v=Q(o,`input`,r.input),b=r.valueBand&&Q(o,`valueBand`,r.valueBand),x=me(o,r.output);this.cellCount=ee(o,g),a(o,`grid cell count`,this.cellCount,B),e(o,c===4||c===8,`connectivity must be 4 or 8`),e(o,m===`minimum-cell`||m===`dense`,`labelMode must be 'minimum-cell' or 'dense'`),s(o,`maximumIterations`,h,1,k),e(o,v.format===`uint32`||v.format===`sint32`,`input.format must be uint32 or sint32`),e(o,(v.scale??1)===1&&(v.offset??0)===0,`input.scale and input.offset must be identity (1 and 0)`),new t({id:`${o} input`,metadata:g,bands:[v]});let{foregroundClasses:S}=r;S&&(l(S,[v.format],`${o} foregroundClasses`),s(o,`foregroundClasses length`,S.length,0,64));let{components:C}=x;e(o,!!b==!!C.values,`valueBand and output.components.values must be supplied together`),b&&(e(o,b.format===`float32`,`valueBand.format must be float32`),b.scale!==void 0&&z(o,`valueBand.scale`,b.scale),b.offset!==void 0&&f(o,`valueBand.offset`,b.offset),new t({id:`${o} valueBand`,metadata:g,bands:[b]}));let{parameters:w}=r;w!==void 0&&(l(w,[`uint32`],`${o} parameters`),i(o,`parameters`,w,5)),p(o,C,`output.components`);let T=C.ids.length;s(o,`output.components capacity`,T,0,this.cellCount),this.capacity=T;let{values:E,status:D,...O}=C;for(let e of Y){let t=O[e],n=`output.components.${e}`;l(t,[e===`classValues`?v.format:`uint32`],`${o} ${n}`),i(o,n,t,T)}if(E)for(let e of X){let t=E[e],n=`output.components.values.${e}`;l(t,[e===`validCount`?`uint32`:`float32`],`${o} ${n}`),i(o,n,t,T)}for(let e of Z){let t=D[e],n=`output.components.status.${e}`;l(t,[`uint32`],`${o} ${n}`),i(o,n,t,1)}for(let[e,t]of Object.entries({labels:x.labels,validity:x.validity}))l(t,[`uint32`],`${o} output.${e}`),i(o,`output.${e}`,t,this.cellCount);this.inputs={"input.storage.values":v.storage.values,"input.validity":v.validity,foregroundClasses:S,parameters:w,"valueBand.storage.values":b?.storage.values,"valueBand.validity":b?.validity},this.outputs={"output.labels":x.labels,"output.validity":x.validity,...$(`output.components`,O),...$(`output.components.values`,E??{}),...$(`output.components.status`,D)},d(o,this.outputs,this.inputs),y(o,this.outputs,{separateDispatches:!0}),pe(o,x),this.estimatedCommandNodeCount=H(this.cellCount,h,T>0,b!==void 0),u(o,this.estimatedCommandNodeCount),this.props={id:o,grid:g,input:v,valueBand:b,parameters:w,foregroundClasses:S,connectivity:c,labelMode:m,maximumIterations:h,output:x}}getCommandNodes(e){let{id:t,props:n,cellCount:r,capacity:i}=this,a=[...Object.values(this.inputs),...Object.values(this.outputs)];return de(e,t,J,n,r,i,q(e,t,n.grid,n.connectivity??4,a,n.valueBand?i:0))}};function pe(t,n){let{components:i,validity:a}=n,{status:s}=i,{requiredCount:c,converged:l,iterationCount:u,...d}=s,f=`output.components.status`;e(t,r(a)!==r(c),`output.validity must use a separate buffer from output.components.status.requiredCount`);let p=$(f,d),m=$(f,{converged:l});if(y(t,p,{strictAlignedBindings:!0}),o(t,p,{...m,[`${f}.requiredCount`]:c}),o(t,$(f,{iterationCount:u}),m),i.ids.length===0)return;let{ids:h,classValues:g,cellCount:_,minimumColumn:v,minimumRow:b,maximumColumn:x,maximumRow:S,touchesRasterEdge:C,values:w}=i,T=`output.components`,E=$(T,{minimumColumn:v,minimumRow:b}),D={...E,...$(T,{maximumColumn:x,maximumRow:S})},O=$(T,{cellCount:_});if(y(t,$(T,{ids:h,classValues:g}),{strictAlignedBindings:!0}),y(t,D,{strictAlignedBindings:!0}),o(t,E,O),o(t,$(T,{touchesRasterEdge:C}),{...O,...D}),w){let e=`output.components.values`,{mean:n,sum:r,validCount:i}=w;o(t,$(e,{mean:n}),$(e,{sum:r,validCount:i}))}}function Q(t,n,r){e(t,r!=null,`${n} must be a buffer-backed raster band`);let i=b(r);return e(t,i.storage.kind===`buffer`,`${n}.storage.kind must be buffer`),i}function me(t,n){e(t,n!=null,`output must contain labels, validity and components`);let r=_(n,[`labels`,`validity`,`components`]);e(t,r.components!=null,`output.components must contain table columns and status`);let i=_(r.components,[...Y,`values`,`status`]);e(t,i.status!=null,`output.components.status must contain one-row uint32 views`);let a=v(t,i.status,Z,`output.components.status`),o=i.values&&_(i.values,X);return{...r,components:{...i,status:a,values:o}}}function $(e,t){return Object.fromEntries(Object.entries(t).map(([t,n])=>[`${e}.${t}`,n]))}export{z as a,H as i,q as n,B as r,fe as t};