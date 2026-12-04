import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{n as t,r as n}from"./construction-snapshot-DoJVhTks.js";import{D as r,N as i,O as a,P as o,j as s,v as c,w as l,x as u}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as d,n as f}from"./raster-grid-metadata-DO6MhI3g.js";import{t as p}from"./gpu-raster-DyQ7IG51.js";import{i as m}from"./graph-chunk-dispatch-DLy3DHz3.js";import{d as h,m as g,s as _}from"./wgsl-kernel-nodes-fscJqtt3.js";import{c as v}from"./raster-band-utils-CSuUYOxG.js";import{r as y}from"./raster-storage-preflight-7PdhsIKy.js";import{t as b}from"./gpu-representation-error-report-BLaGGh1F.js";import{f as x}from"./wgsl-common-BKrfDSni.js";import{t as S}from"./raster-band-CkYV6eRc.js";import{t as C}from"./gpu-raster-grid-Czdi1kaA.js";import{n as w}from"./define-run-CmSjKmXo.js";import{a as T}from"./pointer-overlay-BrluZLp7.js";import{Fo as E}from"./entry-preview-BpX85BBF.js";var D=`gpu-raster-spatial-super-resolution`,O=4294967232,k=34028234663852886e22,A=2**-126;function j({coefficients:t,maximumAbsoluteResidual:n}){let r=D;e(r,t?.length===8,`coefficients must contain exactly 8 phase gains`);let i=new Float32Array(9);for(let n=0;n<8;n++){let a=t[n];u(r,`coefficients[${n}]`,a,-1,1);let o=Math.fround(a);e(r,o===0||Math.abs(o)>=A,`coefficients[${n}] must encode as zero or have magnitude at least 2^-126`),i[n]=o}return u(r,`maximumAbsoluteResidual`,n,0,k),e(r,n===0||n>=A,`maximumAbsoluteResidual must be zero or at least the smallest normal float32 (2^-126)`),i[8]=n,i}function M(e){return N(D,e).outputGrid}function N(n,r){e(n,r!=null,`grid must supply raster metadata`);let i=t(r,[`width`,`height`,`affine`,`pixelInterpretation`,`coordinateReferenceSystem`]);e(n,Array.isArray(i.affine),`grid.affine must contain six finite values`);let o=f(i),s=d(n,o);e(n,o.pixelInterpretation===`area`||o.pixelInterpretation===`point`,`grid.pixelInterpretation must be 'area' or 'point'`);let c=o.pixelInterpretation===`point`,l=Number(c),u=(o.width-l)*3+l,p=(o.height-l)*3+l,m=u*p;a(n,`refined grid cell count`,m,O,`MAXIMUM_REFINED_CELL_COUNT`);let[h,g,_,v,y,b]=o.affine,x=Object.freeze([h/3,g/3,_,v/3,y/3,b]),S=h*y-g*v,C=x[0]*x[4]-x[1]*x[3];return e(n,Number.isFinite(S)&&S!==0&&Number.isFinite(C)&&C!==0,`grid.affine must have finite nonzero determinants before and after refinement`),{sourceGrid:o,sourceCellCount:s,outputGrid:Object.freeze({...o,width:u,height:p,affine:x}),outputCellCount:m}}var P=8,F=`
// Validate encoded gains before the GPU can flush a subnormal to zero.
let magnitudeMask = vec4u(0x7fffffffu);
let firstMagnitudes = vec4u(parameters[parametersOffset], parameters[parametersOffset + 1u],
  parameters[parametersOffset + 2u], parameters[parametersOffset + 3u]) & magnitudeMask;
let lastMagnitudes = vec4u(parameters[parametersOffset + 4u], parameters[parametersOffset + 5u],
  parameters[parametersOffset + 6u], parameters[parametersOffset + 7u]) & magnitudeMask;
let minimumNormalGain = vec4u(0x00800000u);
let maximumGain = vec4u(0x3f800000u);
let gainsUsable = all(firstMagnitudes <= maximumGain) && all(lastMagnitudes <= maximumGain) &&
  all(select(firstMagnitudes, minimumNormalGain, firstMagnitudes == vec4u(0u)) >= minimumNormalGain) &&
  all(select(lastMagnitudes, minimumNormalGain, lastMagnitudes == vec4u(0u)) >= minimumNormalGain);
let limitWord = parameters[parametersOffset + ${P}u];
let usable = gainsUsable && ((limitWord & 0x7fffffffu) == 0u ||
  (limitWord >= 0x00800000u && limitWord <= 0x7f7fffffu));
complete[completeOffset] = u32(usable);
approximation[approximationOffset] = u32(usable && HAS_INSERTED_CELLS != 0u);
`;function I(e,t){return`
override SOURCE_WIDTH: u32;
override SOURCE_HEIGHT: u32;
override OUTPUT_WIDTH: u32;
override PHASE_SHIFT: u32;
const REFINEMENT_FACTOR = 3u;
const MISSING_WORD = 0x7fc00000u;
const MAXIMUM_FLOAT = 0x1.fffffep127f;

struct AxisSupport {
  nearest: u32,
  phase: u32,
  lower: u32,
  upper: u32,
  fraction: f32,
}

fn getAxisSupport(coordinate: u32, extent: u32) -> AxisSupport {
  let shifted = coordinate + PHASE_SHIFT;
  let nearest = shifted / REFINEMENT_FACTOR;
  let phase = shifted % REFINEMENT_FACTOR;
  // At the clamped edge or at an exact source center, only one index has positive weight.
  if (phase == 0u && nearest > 0u) {
    return AxisSupport(nearest, phase, nearest - 1u, nearest, 2.0 / 3.0);
  }
  if (phase == 2u && nearest + 1u < extent) {
    return AxisSupport(nearest, phase, nearest, nearest + 1u, 1.0 / 3.0);
  }
  return AxisSupport(nearest, phase, nearest, nearest, 0.0);
}

${x}

fn isSourceWordUsable(sourceIndex: u32, word: u32) -> bool {
  return isFiniteValueBits(word)
    ${e?`&& sourceValidity[sourceValidityOffset + sourceIndex] != 0u`:``}
    ${t===void 0?``:t===0?`&& (word & 0x7fffffffu) != 0u`:`&& word != ${t}u`};
}

fn loadSourceWord(sourceIndex: u32) -> u32 {
  let word = sourceValues[sourceValuesOffset + sourceIndex];
  return select(MISSING_WORD, word, isSourceWordUsable(sourceIndex, word));
}

fn interpolate(first: f32, second: f32, fraction: f32) -> f32 {
  // Use the difference form for like signs (including equal values). With opposite signs,
  // scale each value before adding so the difference of two finite extremes cannot overflow.
  if (((bitcast<u32>(first) ^ bitcast<u32>(second)) & 0x80000000u) != 0u) {
    return first * (1.0 - fraction) + second * fraction;
  }
  return first + (second - first) * fraction;
}

fn interpolateWords(firstWord: u32, secondWord: u32, fraction: f32) -> u32 {
  if (!isFiniteValueBits(firstWord) || !isFiniteValueBits(secondWord)) { return MISSING_WORD; }
  return bitcast<u32>(interpolate(bitcast<f32>(firstWord), bitcast<f32>(secondWord), fraction));
}

fn interpolateRow(columns: AxisSupport, row: u32) -> u32 {
  let rowStart = row * SOURCE_WIDTH;
  let firstWord = loadSourceWord(rowStart + columns.lower);
  if (columns.lower == columns.upper) { return firstWord; }
  return interpolateWords(firstWord, loadSourceWord(rowStart + columns.upper), columns.fraction);
}

fn getAxisResidual(center: f32, beforeIndex: u32, afterIndex: u32) -> f32 {
  let beforeWord = loadSourceWord(beforeIndex);
  let afterWord = loadSourceWord(afterIndex);
  if (beforeWord == MISSING_WORD || afterWord == MISSING_WORD) { return 0.0; }
  let scaledCenter = center * 0.25;
  let beforeDifference = bitcast<f32>(beforeWord) * 0.25 - scaledCenter;
  let afterDifference = bitcast<f32>(afterWord) * 0.25 - scaledCenter;
  return beforeDifference + afterDifference;
}

fn addResidual(base: f32, residual: f32) -> f32 {
  // Adding rounded headroom back to the base can overflow. Return the endpoint directly.
  if (base > 0.0 && residual >= MAXIMUM_FLOAT - base) {
    return MAXIMUM_FLOAT;
  }
  if (base < 0.0 && residual <= -MAXIMUM_FLOAT - base) {
    return -MAXIMUM_FLOAT;
  }
  return base + residual;
}

fn writeInsertedCell(index: u32, word: u32) {
  let usable = isFiniteValueBits(word);
  values[valuesOffset + index] = select(MISSING_WORD, word, usable);
  validity[validityOffset + index] = u32(usable);
  synthesized[synthesizedOffset + index] = u32(usable);
}
`}var L=`
let columns = getAxisSupport(index % OUTPUT_WIDTH, SOURCE_WIDTH);
let rows = getAxisSupport(index / OUTPUT_WIDTH, SOURCE_HEIGHT);
let sourceIndex = rows.nearest * SOURCE_WIDTH + columns.nearest;
if (columns.phase == 1u && rows.phase == 1u) {
  // Preserve every anchor word. Keep its validity independent from the raw payload.
  let word = sourceValues[sourceValuesOffset + sourceIndex];
  values[valuesOffset + index] = word;
  validity[validityOffset + index] = u32(isSourceWordUsable(sourceIndex, word));
  synthesized[synthesizedOffset + index] = 0u;
  return;
}
if (complete[completeOffset] != 1u) {
  writeInsertedCell(index, MISSING_WORD);
  return;
}

var baseWord = interpolateRow(columns, rows.lower);
if (rows.lower != rows.upper) {
  baseWord = interpolateWords(baseWord, interpolateRow(columns, rows.upper), rows.fraction);
}
if (!isFiniteValueBits(baseWord)) {
  writeInsertedCell(index, MISSING_WORD);
  return;
}
let phase = rows.phase * REFINEMENT_FACTOR + columns.phase;
let coefficient = bitcast<f32>(parameters[parametersOffset + phase - u32(phase > 4u)]);
let maximumResidual = bitcast<f32>(parameters[parametersOffset + ${P}u]);
if (coefficient == 0.0 || maximumResidual == 0.0) {
  writeInsertedCell(index, baseWord);
  return;
}
let center = bitcast<f32>(loadSourceWord(sourceIndex));
var horizontal = 0.0;
var vertical = 0.0;
if (columns.nearest > 0u && columns.nearest + 1u < SOURCE_WIDTH) {
  horizontal = getAxisResidual(center, sourceIndex - 1u, sourceIndex + 1u);
}
if (rows.nearest > 0u && rows.nearest + 1u < SOURCE_HEIGHT) {
  vertical = getAxisResidual(center, sourceIndex - SOURCE_WIDTH, sourceIndex + SOURCE_WIDTH);
}
let residual = clamp(coefficient * (horizontal * 0.5 + vertical * 0.5),
  -maximumResidual, maximumResidual);
let value = addResidual(bitcast<f32>(baseWord), residual);
writeInsertedCell(index, bitcast<u32>(value));
`,R=class{id;outputGrid;outputBand;estimatedCommandNodeCount;sourceGrid;source;output;parameters;noDataWord;report;commandNodes=new WeakMap;constructor(r){let i=t(r,[`id`,`grid`,`source`,`parameters`,`output`,`reference`]),a=i.id??`gpu-raster-spatial-super-resolution`;this.id=a;let{sourceGrid:s,sourceCellCount:u,outputGrid:d,outputCellCount:f}=N(a,i.grid);this.sourceGrid=s,this.outputGrid=d,this.source=B(a,i.source,u);let{noDataValue:h}=this.source;if(h!==void 0&&!Number.isNaN(h)){let e=Math.fround(h);this.noDataWord=e===0?0:new Uint32Array(Float32Array.of(e).buffer)[0]}this.parameters=i.parameters,z(a,`parameters`,this.parameters,`float32`,9),e(a,i.output!=null,`output must supply values, validity, synthesized and status`);let g=t(i.output,[`values`,`validity`,`synthesized`,`status`]);e(a,g.status!=null,`output.status must supply complete and approximation`);let _=n(a,g.status,[`complete`,`approximation`]);this.output={...g,status:_},z(a,`output.values`,g.values,`float32`,f),z(a,`output.validity`,g.validity,`uint32`,f),z(a,`output.synthesized`,g.synthesized,`uint32`,f),z(a,`output.status.complete`,_.complete,`uint32`,1),z(a,`output.status.approximation`,_.approximation,`uint32`,1),this.outputBand=Object.freeze({id:this.source.id,format:`float32`,storage:Object.freeze({kind:`buffer`,values:g.values}),validity:g.validity});let v={"source.storage.values":this.source.storage.values,"source.validity":this.source.validity,parameters:this.parameters},y={"output.values":g.values,"output.validity":g.validity,"output.synthesized":g.synthesized},x={...y,"output.status.complete":_.complete,"output.status.approximation":_.approximation};if(l(a,x,v),m(a,x),o(a,y,{"output.status.complete":_.complete}),i.reference!==void 0){let t=V(a,i.reference),n=t.output,r={...v,"reference.band.storage.values":t.band.storage.kind===`buffer`?t.band.storage.values:void 0,"reference.band.validity":t.band.validity,"reference.parameters":t.parameters},o={"reference.output.tiles.metrics":n.tiles.metrics,"reference.output.tiles.counts":n.tiles.counts,"reference.output.tiles.diagnostics":n.tiles.diagnostics,"reference.output.global.metrics":n.global.metrics,"reference.output.global.counts":n.global.counts,"reference.output.global.diagnostics":n.global.diagnostics,"reference.output.status.validity":n.status.validity,"reference.output.status.complete":n.status.complete,"reference.output.status.invalidCount":n.status.invalidCount};l(a,{...x,...o},r),m(a,{...x,...o}),this.report=new b({id:`${a} reference`,grid:d,reconstructed:this.outputBand,reference:t.band,parameters:t.parameters,tileSize:t.tileSize,output:n});let s=new p({id:`${a} output`,metadata:d,bands:[this.outputBand]}),c=new p({id:`${a} reference`,metadata:t.grid,bands:[t.band]});e(a,s.isCompatibleWith(c),`reference.grid dimensions, pixel interpretation, affine and CRS must match the refined grid`)}this.estimatedCommandNodeCount=2+(this.report?.estimatedCommandNodeCount??0),c(a,this.estimatedCommandNodeCount)}getCommandNodes(e){let t=this.commandNodes.get(e);if(t)return t;let{id:n,sourceGrid:i,outputGrid:a,source:o,output:s,parameters:c}=this,l=a.width*a.height,u=[o.storage.values,o.validity,c,s.values,s.validity,s.synthesized,s.status.complete,s.status.approximation];r(n,e,u),y(e,n,u);let d={name:`parameters`,view:c,type:`u32`,access:`read`},f={id:`${n}-prepare`,operation:n,invocationCount:1,bindings:[d,h(`complete`,s.status.complete,`read_write`),h(`approximation`,s.status.approximation,`read_write`)],declarations:`override HAS_INSERTED_CELLS: u32;`,constants:{HAS_INSERTED_CELLS:Number(l>i.width*i.height)},body:F},p={id:`${n}-publish`,operation:n,invocationCount:l,bindings:[{name:`sourceValues`,view:o.storage.values,type:`u32`,access:`read`},...o.validity?[h(`sourceValidity`,o.validity)]:[],d,h(`complete`,s.status.complete),{name:`values`,view:s.values,type:`u32`,access:`read_write`},h(`validity`,s.validity,`read_write`),h(`synthesized`,s.synthesized,`read_write`)],declarations:I(o.validity!==void 0,this.noDataWord),constants:{SOURCE_WIDTH:i.width,SOURCE_HEIGHT:i.height,OUTPUT_WIDTH:a.width,PHASE_SHIFT:Number(i.pixelInterpretation===`point`)},body:L};g(e,f),g(e,p);let m=this.report?.getCommandNodes(e)??[],v=[_(e,f),_(e,p),...m];return this.commandNodes.set(e,v),v}};function z(e,t,n,r,a){s(n,[r],`${e} ${t}`),i(e,t,n,a)}function B(n,r,i){e(n,r!=null,`source must supply a packed float32 buffer raster band`);let a=t(r,[`id`,`format`,`storage`,`validity`,`noDataValue`,`scale`,`offset`]);e(n,a.format===`float32`&&a.storage!=null,`source must supply a packed float32 buffer raster band`);let o=t(a.storage,[`kind`,`values`]);return e(n,o.kind===`buffer`,`source.storage.kind must be buffer`),e(n,typeof a.id==`string`&&a.id.length>0,`source.id must be nonempty`),z(n,`source.storage.values`,o.values,`float32`,i),a.validity!==void 0&&z(n,`source.validity`,a.validity,`uint32`,i),e(n,a.scale===void 0||a.scale===1,`source.scale must be 1 for samples in physical units`),e(n,a.offset===void 0||a.offset===0,`source.offset must be 0 for samples in physical units`),a.noDataValue!==void 0&&!Number.isNaN(a.noDataValue)&&u(n,`source.noDataValue`,a.noDataValue),{...a,storage:o}}function V(r,i){e(r,i!=null,`reference must supply grid, band and report ports`);let a=t(i,[`grid`,`band`,`tileSize`,`parameters`,`output`]);e(r,a.grid!=null,`reference.grid must supply raster metadata`);let o=t(a.grid,[`width`,`height`,`affine`,`pixelInterpretation`,`coordinateReferenceSystem`]);e(r,Array.isArray(o.affine),`reference.grid.affine must contain six finite values`);let s=f(o);e(r,a.band!=null,`reference.band must supply raster storage`);let c=t(a.band,[`id`,`format`,`storage`,`validity`,`noDataValue`,`scale`,`offset`]);e(r,c.storage!=null,`reference.band must supply raster storage`);let l=v(c);e(r,a.output!=null,`reference.output must supply tiles, global and status`);let{tiles:u,global:d,status:p}=t(a.output,[`tiles`,`global`,`status`]);e(r,u!=null&&d!=null&&p!=null,`reference.output must supply tiles, global and status`);let m={tiles:t(u,[`metrics`,`counts`,`diagnostics`]),global:t(d,[`metrics`,`counts`,`diagnostics`]),status:n(r,p,[`validity`,`complete`,`invalidCount`],`reference.output.status`)};return{...a,grid:s,band:l,output:m}}var H=21,U=13,W=[-.5,-1,-.5,-1,-1,-.5,-1,-.5],G=w({parameters:E,caption:`Refines a synthetic ramp with impulses. Inserted samples are synthesized.`,createInputs(){let e=C({width:H,height:U,origin:[0,U]});return{grid:e,samples:Float32Array.from({length:273},(e,t)=>{let n=t%H,r=Math.floor(t/H),i=n%4==2&&r%4==2?3+.06*n:0;return .6+.018*n+.022*r+i}),refinedGrid:M(e)}},build(e,{grid:t,samples:n,refinedGrid:r}){let i=e.upload(`source`,`float32`,n),a=e.allocate(`parameters`,`float32`,9),o=r.width*r.height,s=e.allocate(`refined`,`float32`,o);return e.graph.add(new R({grid:t,source:S(i.view,t),parameters:a.view,output:{values:s.view,validity:e.allocate(`validity`,`uint32`,o).view,synthesized:e.allocate(`synthesized`,`uint32`,o).view,status:{complete:e.allocate(`complete`,`uint32`,1).view,approximation:e.allocate(`approximation`,`uint32`,1).view}}})),{outputs:{source:i,refined:s},update:e=>a.write(j({coefficients:W.map(t=>t*e.coefficients),maximumAbsoluteResidual:e.maximumAbsoluteResidual}))}},interaction:T(E,{kind:`pad`,hint:`adjust the residual`,x:`coefficients`,y:`maximumAbsoluteResidual`,decorate:(e,t)=>({glyphs:[{shape:`crosshair`,at:[t.x,t.y]}],readout:`Gain ×${e.coefficients.toFixed(2)} · cap ${e.maximumAbsoluteResidual.toFixed(2)}`})}),draw:({inputs:e,outputs:t})=>[{layer:`raster`,values:t.source,columns:H,rows:U,range:[0,5.2],context:!0},{layer:`raster`,values:t.refined,columns:e.refinedGrid.width,rows:e.refinedGrid.height,range:[0,5.2]}]});export{G as default};