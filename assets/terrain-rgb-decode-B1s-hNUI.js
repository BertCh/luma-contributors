import{r as e}from"./terrain-binding-preflight-BtK0W7sy.js";import{s as t,u as n}from"./wgsl-kernel-nodes-fscJqtt3.js";import{D as r,j as i}from"./gpu-contributor-utils-OuVhDNj4.js";import{f as a}from"./raster-band-utils-CSuUYOxG.js";import{a as o}from"./raster-grid-metadata-DO6MhI3g.js";import{n as s}from"./define-run-CmSjKmXo.js";import{p as c}from"./inputs-whB07slW.js";import{i as l,m as u,s as d}from"./terrain-CcCFv0Z5.js";import{O as f}from"./entry-preview-BpX85BBF.js";var p=[-11e3,9e3],m=-12e3,h=`bitcast<f32>(0x7fc00000u | (pixelIndex & 0u))`,g=class{id;props;validRange;constructor(e){this.id=e.id??`terrain-rgb-decode`,this.props=e;let{id:t}=this,{output:n}=e,r=o(t,e.grid);if(e.encoding!==`terrarium`&&e.encoding!==`mapbox`)throw Error(`${t} encoding must be 'terrarium' or 'mapbox'`);let{texture:s,buffer:c}=e.input;if(!!s==!!c)throw Error(`${t} input requires exactly one of texture or buffer`);if(s){if(s.format!==`rgba8unorm`)throw Error(`${t} input texture must be rgba8unorm`);if(s.dimension!==`2d`||s.mipLevelCount!==1||s.arrayLayerCount!==1||s.width!==e.grid.width||s.height!==e.grid.height)throw Error(`${t} input texture must be one 2D mip with the grid extent`);if(e.validity)throw Error(`${t} validity requires a buffer input`)}if(c&&(i(c,[`uint32`],`${t} input buffer`),c.length!==r))throw Error(`${t} input buffer must contain one packed RGBA8 word per pixel`);if(e.validity&&(i(e.validity,[`uint32`],`${t} validity`),e.validity.length!==r))throw Error(`${t} validity must contain one value per pixel`);if(i(n.values,[`float32`],`${t} output.values`),i(n.validity,[`uint32`],`${t} output.validity`),n.values.length!==r||n.validity.length!==r)throw Error(`${t} outputs must contain one value per pixel`);if(e.noDataRGB&&(e.noDataRGB.length!==3||!e.noDataRGB.every(e=>Number.isInteger(e)&&e>=0&&e<=255)))throw Error(`${t} noDataRGB must be three integer bytes`);this.validRange=e.validRange??p;let[l,u]=this.validRange;if(Number.isNaN(l)||Number.isNaN(u)||l>u)throw Error(`${t} validRange must be [minimum, maximum] with minimum <= maximum`);a(t,[n.values,n.validity],[c,e.validity])}getCommandNodes(n){e(n,this.id,this.props);let{id:i,props:a}=this,{output:o}=a;if(r(i,n,[a.input.buffer,a.validity,o.values,o.validity]),a.grid.width*a.grid.height*4>n.device.limits.maxStorageBufferBindingSize)throw Error(`${i} output exceeds the device storage binding limit`);if(a.input.texture){if(a.input.texture.texture.graph!==n)throw Error(`${i} views must belong to the target graph`);return[this.getTextureNode(n,a.input.texture)]}let s=[{name:`inputWords`,view:a.input.buffer,type:`u32`,access:`read`},...a.validity?[{name:`inputValidity`,view:a.validity,type:`u32`,access:`read`}]:[],{name:`outputValues`,view:o.values,type:`f32`,access:`read_write`},{name:`outputValidity`,view:o.validity,type:`u32`,access:`read_write`}];return[t(n,{id:`${i}-decode`,operation:`GPUTerrainRGBDecode`,variant:`${a.encoding}-buffer`,bindings:s,invocationCount:a.grid.width*a.grid.height,declarations:this.getDecodeDeclarations(),body:`let pixelIndex = index;
  let word = inputWords[inputWordsOffset + pixelIndex];
  let red = word & 0xffu;
  let green = (word >> 8u) & 0xffu;
  let blue = (word >> 16u) & 0xffu;
  let alpha = word >> 24u;
  var isValid = isEncodedPixelValid(red, green, blue, alpha);
  ${a.validity?`isValid = isValid && inputValidity[inputValidityOffset + pixelIndex] != 0u;`:``}
  ${this.getDecodeStatements()}`})]}getDecodeDeclarations(){let{props:e,validRange:t}=this,[r,i]=t,a=e.noDataRGB,o=[Number.isFinite(r)?`height >= ${n(r)}`:``,Number.isFinite(i)?`height <= ${n(i)}`:``].filter(Boolean),s=e.encoding===`terrarium`?`f32(code) * 0.00390625 - 32768.0`:`f32(i32(code) - 100000) * ${n(.1)}`;return`const WIDTH: u32 = ${e.grid.width}u;
const HEIGHT: u32 = ${e.grid.height}u;
fn isEncodedPixelValid(red: u32, green: u32, blue: u32, alpha: u32) -> bool {
  ${e.alphaNoData===!1?``:`if (alpha == 0u) { return false; }`}
  ${a?`if (red == ${a[0]}u && green == ${a[1]}u && blue == ${a[2]}u) { return false; }`:``}
  return true;
}
// Integer code N = R * 65536 + G * 256 + B < 2^24, then exactly one float operation sequence.
fn decodeHeight(red: u32, green: u32, blue: u32) -> f32 {
  let code = (red << 16u) | (green << 8u) | blue;
  return ${s};
}
fn isHeightInRange(height: f32) -> bool {
  return ${o.join(` && `)||`true`};
}
fn applySeaClamp(height: f32) -> f32 {
  ${e.clampBathymetry?`if (height < 0.0 && height > ${n(m)}) { return 0.0; }`:``}
  return height;
}`}getDecodeStatements(){return`let height = decodeHeight(red, green, blue);
  isValid = isValid && isHeightInRange(height);
  outputValidity[outputValidityOffset + pixelIndex] = select(0u, 1u, isValid);
  outputValues[outputValuesOffset + pixelIndex] =
    select(${h}, applySeaClamp(height), isValid);`}getTextureNode(e,n){let{id:r,props:i}=this,{output:a}=i;return t(e,{id:`${r}-decode`,operation:`GPUTerrainRGBDecode`,variant:`${i.encoding}-texture`,bindings:[{name:`outputValues`,view:a.values,type:`f32`,access:`read_write`},{name:`outputValidity`,view:a.validity,type:`u32`,access:`read_write`}],textures:[{name:`sourceTexture`,texture:n,sampleType:`float`}],invocationCount:i.grid.width*i.grid.height,declarations:this.getDecodeDeclarations(),body:`let pixelIndex = index;
  let texelCoordinate = vec2<i32>(i32(pixelIndex % WIDTH), i32(pixelIndex / WIDTH));
  // Exact for unorm8: the load is within half a code of k / 255.
  let texel = clamp(textureLoad(sourceTexture, texelCoordinate, 0), vec4<f32>(0.0), vec4<f32>(1.0));
  let bytes = vec4<u32>(round(texel * 255.0));
  let red = bytes.x;
  let green = bytes.y;
  let blue = bytes.z;
  var isValid = isEncodedPixelValid(red, green, blue, bytes.w);
  ${this.getDecodeStatements()}`})}};function _(e,t,n){let r,i,a;if(t===`terrarium`){let t=e+32768;r=Math.floor(t/256),i=Math.floor(t)%256,a=Math.floor((t-Math.floor(t))*256)}else{let t=Math.round((e+1e4)*10);r=Math.floor(t/65536),i=Math.floor(t/256)%256,a=t%256}return(r|i<<8|a<<16|n<<24)>>>0}var v=s({parameters:f,rebuildOn:[`alphaNoData`,`validMaximum`],caption:`An RGBA elevation tile in; heights in meters, with missing data marked, out.`,createInputs:async e=>{let{random:t}=e,n=await l(e.world,c(e,65536,180)),r=Math.max(1,n.rows/48),i=Array.from({length:4},()=>{let e=Math.round((4+Math.floor(t()*6))*r),i=Math.round((3+Math.floor(t()*5))*r);return{column:Math.floor(t()*(n.columns-e)),row:Math.floor(t()*(n.rows-i)),width:e,height:i}}),a=e=>{let t=e%n.columns,r=Math.floor(e/n.columns);return i.some(e=>t>=e.column&&t<e.column+e.width&&r>=e.row&&r<e.row+e.height)};return{...n,isHole:a}},build(e,t,n){let r=`terrarium`,i=Uint32Array.from(t.elevation,(e,n)=>t.isHole(n)?_(0,r,0):_(e,r,255)),a=e.upload(`tile`,`uint32`,i),o=e.upload(`stored-red`,`float32`,Float32Array.from(i,e=>e&255)),s=e.allocate(`decoded`,`float32`,i.length),c=e.allocate(`output-validity`,`uint32`,i.length);return e.graph.add(new g({grid:u(t),encoding:r,input:{buffer:a.view},alphaNoData:n.alphaNoData===1,validRange:[-11e3,n.validMaximum],output:{values:s.view,validity:c.view}})),{outputs:{storedRed:o,decoded:s}}},interaction:{kind:`swipe`,hint:`swipe tile and meters`,rest:[.5,.5],resolve:(e,{values:t})=>({curtain:e.x,glyphs:[{shape:`curtain`,x:e.x}],readout:`RGBA tile | metres up to ${t.validMaximum} m`})},draw:({inputs:e,outputs:t,interaction:n,world:r})=>{let i=n.curtain??r.width/2;return[d(e,t.storedRed,{range:[128,138],clip:{side:`left`,x:i}}),d(e,t.decoded,{range:[650,2300],hillshade:.5,elevation:60,clip:{side:`right`,x:i}})]}});export{v as default};