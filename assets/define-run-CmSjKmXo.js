import{i as e,r as t}from"./analysis-validation-error-CvcPbFHS.js";import{d as n}from"./parameters-CuJ8ejtu.js";import{A as r,C as i,D as a,E as o,O as s,S as c,W as l,_ as u,b as d,f,g as p,h as m,j as h,k as g,m as _,n as ee,p as te,r as v,t as y,v as ne,w as re,x as ie}from"./pointer-overlay-BrluZLp7.js";import{rt as b}from"./dist-DkmyNt-b.js";import{t as x}from"./preload-helper-Ehsq8Wa4.js";var S=class{buffer;ring;state=`reserved`;copiedByteOffset=0;copiedByteLength;cancelled=!1;constructor(e,t){this.ring=e,this.buffer=t,this.copiedByteLength=t.byteLength}copyFrom(e,t,n={}){this.assertReserved();let r=n.sourceOffset??0,i=n.destinationOffset??0,a=n.byteLength??t.byteLength-r;C(t,this.buffer,r,i,a),e.copyBufferToBuffer({sourceBuffer:t,sourceOffset:r,destinationBuffer:this.buffer,destinationOffset:i,size:a}),this.copiedByteOffset=i,this.copiedByteLength=a,this.state=`encoded`}markEncoded(e={}){this.assertReserved();let t=e.byteOffset??0,n=e.byteLength??this.buffer.byteLength-t;w(this.buffer.byteLength,t,n,`readback`),this.copiedByteOffset=t,this.copiedByteLength=n,this.state=`encoded`}async read(){if(this.state!==`encoded`)throw Error(`GPU readback ticket must be encoded before reading`);this.state=`reading`;try{let e=await this.buffer.readAsync(this.copiedByteOffset,this.copiedByteLength);if(this.cancelled)throw Error(`GPU readback ticket was cancelled`);return e}finally{this.release()}}cancel(){if(this.state===`reserved`)this.cancelled=!0,this.release();else if(this.state===`reading`)this.cancelled=!0;else if(this.state===`encoded`)throw Error(`Start reading an encoded GPU readback ticket before cancelling it`)}assertReserved(){if(this.state!==`reserved`)throw Error(`GPU readback ticket has already been used`)}release(){this.state!==`released`&&(this.state=`released`,this.ring.release(this.buffer))}},ae=class{byteLength;slotCount;buffers;availableBuffers;waiters=[];destroyed=!1;constructor(e,t){let n=t.slotCount??3;if(w(2**53-1,0,t.byteLength,`ring`),!Number.isSafeInteger(n)||n<=0)throw Error(`GPUReadbackRing slotCount must be a positive integer`);this.byteLength=t.byteLength,this.slotCount=n;let r=t.id??`gpu-readback-ring`;this.buffers=Array.from({length:n},(n,i)=>e.createBuffer({id:`${r}-slot-${i}`,byteLength:t.byteLength,usage:b.COPY_DST|b.MAP_READ})),this.availableBuffers=[...this.buffers],e.lost.then(()=>this.destroy())}get availableSlotCount(){return this.availableBuffers.length}tryAcquire(){if(this.destroyed)return null;let e=this.availableBuffers.shift();return e?new S(this,e):null}acquire(){let e=this.tryAcquire();return e?Promise.resolve(e):this.destroyed?Promise.reject(Error(`GPUReadbackRing has been destroyed`)):new Promise((e,t)=>this.waiters.push({resolve:e,reject:t}))}destroy(){if(!this.destroyed){this.destroyed=!0;for(let e of this.waiters.splice(0))e.reject(Error(`GPUReadbackRing has been destroyed`));for(let e of this.availableBuffers.splice(0))e.destroy()}}release(e){if(this.destroyed){e.destroy();return}let t=this.waiters.shift();t?t.resolve(new S(this,e)):this.availableBuffers.push(e)}};function C(e,t,n,r,i){if(e.device!==t.device)throw Error(`GPU readback source and staging buffers must belong to the same device`);w(e.byteLength,n,i,`source`),w(t.byteLength,r,i,`destination`)}function w(e,t,n,r){if(!Number.isSafeInteger(t)||!Number.isSafeInteger(n)||t<0||n<=0||t%4!=0||n%4!=0||t+n>e)throw Error(`${r} byte range must be positive, four-byte aligned, and in bounds`)}function T(e,t){let n=e.kind===`row`?``:`@group(0) @binding(${t+1}) var<storage, read> selectionWords: array<u32>;`,r=e.kind===`mask`?`selectionWords[row] != 0u`:`${e.kind===`row`?`row`:`selectionWords[row]`} == selection.selectedId`;return`
struct RunSelection {
  color: vec4f,
  otherColor: vec4f,
  selectedId: u32
};
@group(0) @binding(${t}) var<uniform> selection: RunSelection;
${n}
fn isHighlighted(row: u32) -> bool {
  ${e.kind===`row`?``:`if (row >= arrayLength(&selectionWords)) { return false; }`}
  return ${e.kind===`mask`?r:`selection.selectedId != 0xffffffffu && ${r}`};
}
`}var oe=class extends f{selectionBuffer;selectionValues;selectionWords;constructor(e,t,n,r,i,a){let o=a&&e.createBuffer({byteLength:48,usage:b.UNIFORM|b.COPY_DST});try{super(e,t,n,{...r,...o?{selection:o}:{},...a&&a.kind!==`row`?{selectionWords:a.buffer}:{}},i)}catch(e){throw o?.destroy(),e}this.selectionBuffer=o,this.selectionValues=new Float32Array(12),this.selectionWords=new Uint32Array(this.selectionValues.buffer)}setHighlight(e,t,n){this.selectionBuffer&&(this.selectionValues.set(t,0),this.selectionValues.set(n??[0,0,0,0],4),this.selectionWords[8]=e!==void 0&&Number.isInteger(e)&&e>=0&&e<4294967295?e:4294967295,this.selectionBuffer.write(this.selectionValues))}destroy(){super.destroy(),this.selectionBuffer?.destroy()}},se=class extends oe{columns;rows;constructor(e,t,n,r){super(e,`run-raster-highlight`,`
${p}
${T(r,1)}
struct VertexOutput {
  @builtin(position) position: vec4f,
  @location(0) uv: vec2f
};

@vertex
fn vertexMain(@builtin(vertex_index) vertexIndex: u32) -> VertexOutput {
  let corners = array<vec2f, 6>(
    vec2f(0.0, 0.0), vec2f(1.0, 0.0), vec2f(0.0, 1.0),
    vec2f(0.0, 1.0), vec2f(1.0, 0.0), vec2f(1.0, 1.0)
  );
  let corner = corners[vertexIndex];
  return VertexOutput(vec4f((corner * 2.0 - 1.0) * look.scale, 0.0, 1.0),
    vec2f(corner.x, 1.0 - corner.y));
}

@fragment
fn fragmentMain(input: VertexOutput) -> @location(0) vec4f {
  let cell = vec2u(clamp(floor(input.uv * look.grid), vec2f(0.0), look.grid - 1.0));
  let row = cell.y * u32(look.grid.x) + cell.x;
  let color = select(selection.otherColor, selection.color, isHighlighted(row));
  return vec4f(color.rgb, color.a * look.alpha);
}
`,{},1,r),this.columns=t,this.rows=n}writeGrid(e){e[12]=this.columns,e[13]=this.rows}},ce=e=>`
${p}
@group(0) @binding(1) var<storage, read> positions: array<vec2f>;
@group(0) @binding(2) var<storage, read> indices: array<u32>;
@group(0) @binding(3) var<storage, read> owners: array<u32>;
${a(e,4)}

struct VertexOutput {
  @builtin(position) position: vec4f,
  @location(0) @interpolate(flat) value: f32
};

@vertex
fn vertexMain(@builtin(vertex_index) vertexIndex: u32) -> VertexOutput {
  let point = positions[indices[vertexIndex]];
  var output: VertexOutput;
  output.position = vec4f(worldToClip(point), 0.0, 1.0);
  output.value = readValue(owners[vertexIndex / 3u]);
  return output;
}

@fragment
fn fragmentMain(input: VertexOutput) -> @location(0) vec4f {
  var color = colorize(input.value);
  if (look.mode < -0.5 || color.a == 0.0) {
    color = look.light;
  }
  return vec4f(color.rgb, color.a * look.alpha);
}
`,le=class extends f{constructor(e,t,n,r,i,a,o){super(e,`run-mesh`,ce(o),{positions:t,indices:n,owners:r,values:i},1),this.model.setVertexCount(Math.max(a,1)*3)}get usesSolid(){return!0}},E=(e,t,n,r)=>`
${p}
${n?`
@group(0) @binding(1) var<storage, read> segments: array<vec4f>;
@group(0) @binding(2) var<storage, read> counts: array<u32>;
`:`
@group(0) @binding(1) var<storage, read> nodes: array<vec2f>;
@group(0) @binding(2) var<storage, read> edges: array<vec2u>;
`}
${t===`solid`?``:a(e,3)}
${r?T(r,4):``}

struct VertexOutput {
  @builtin(position) position: vec4f,
  @location(0) ${t===`segment`?`@interpolate(flat)`:``} value: f32,
  @location(1) across: f32,
  ${r?`@location(2) @interpolate(flat) selected: u32,`:``}
};

@vertex
fn vertexMain(
  @builtin(vertex_index) vertexIndex: u32,
  @builtin(instance_index) instanceIndex: u32
) -> VertexOutput {
  var output: VertexOutput;
  ${n?`
  if (instanceIndex >= counts[0]) {
    output.position = vec4f(2.0, 2.0, 0.0, 1.0);
    return output;
  }
  let segment = segments[instanceIndex];
  let start = worldToClip(segment.xy);
  let end = worldToClip(segment.zw);
  `:`
  let edge = edges[instanceIndex];
  let start = worldToClip(nodes[edge.x]);
  let end = worldToClip(nodes[edge.y]);
  `}
  var along = array<f32, 6>(0.0, 1.0, 0.0, 0.0, 1.0, 1.0);
  var side = array<f32, 6>(-1.0, -1.0, 1.0, 1.0, -1.0, 1.0);
  let halfSize = look.size * 0.5;
  let startPixels = start * halfSize;
  let endPixels = end * halfSize;
  let direction = normalize(endPixels - startPixels + vec2f(1.0e-6, 0.0));
  let normal = vec2f(-direction.y, direction.x);
  let pixels = mix(startPixels, endPixels, along[vertexIndex]) + normal * side[vertexIndex] * look.radius;
  output.position = vec4f(pixels / halfSize, 0.0, 1.0);
  ${t===`segment`?`output.value = readValue(instanceIndex);`:t===`node`?`
  let startValue = readValue(edge.x);
  let endValue = readValue(edge.y);
  if (look.mode > 1.5) {
    output.value = select(endValue, startValue, isValid(startValue));
  } else {
    output.value = select(max(startValue, endValue), mix(startValue, endValue, along[vertexIndex]), isValid(startValue) && isValid(endValue));
  }
  `:``}
  ${r?`output.selected = select(0u, 1u, isHighlighted(instanceIndex));`:``}
  output.across = side[vertexIndex];
  return output;
}

@fragment
fn fragmentMain(input: VertexOutput) -> @location(0) vec4f {
  let feather = 1.0 - smoothstep(0.6, 1.0, abs(input.across));
  ${r?`
  if (input.selected != 0u || selection.otherColor.a != 0.0) {
    let color = select(selection.otherColor, selection.color, input.selected != 0u);
    return vec4f(color.rgb, color.a * feather * look.alpha);
  }
  `:``}
  ${t===`solid`?`
  return vec4f(look.light.rgb, look.light.a * feather * look.alpha);
  `:`
  var color = colorize(input.value);
  if (look.mode < -0.5 || color.a == 0.0) {
    return vec4f(look.light.rgb, look.light.a * look.alpha ${n?`* feather`:``});
  }
  return vec4f(color.rgb, color.a * feather * look.alpha);
  `}
}
`,ue=class extends oe{constructor(e,t,n,r,i,a,o=!1,s){super(e,`run-edges`,E(a,o?`segment`:`node`,!1,s),{nodes:t,edges:n,values:r},i,s)}get usesSolid(){return!0}},de=class extends oe{constructor(e,t,n,r,i,a,o){super(e,`run-valued-lines`,E(a,i?`segment`:`solid`,!0,o),i?{segments:t,counts:n,values:i}:{segments:t,counts:n},r,o)}get usesSolid(){return!0}},fe=`
// plot[0]: rectangle in world units (x0, y0, x1, y1); plot[1]: x range (min, max) for scatter.
@group(0) @binding(2) var<uniform> plot: array<vec4f, 2>;

fn plotPoint(x: f32, normalizedY: f32) -> vec2f {
  let world = vec2f(mix(plot[0].x, plot[0].z, x), mix(plot[0].y, plot[0].w, normalizedY));
  return worldToClip(world);
}

fn normalizeValue(value: f32) -> f32 {
  var span = look.range.y - look.range.x;
  if (abs(span) < 1.0e-12) {
    span = 1.0e-12;
  }
  return clamp((value - look.range.x) / span, 0.0, 1.0);
}
`,D=e=>`
${p}
${a(e,1)}
${fe}

struct VertexOutput {
  @builtin(position) position: vec4f,
  @location(0) value: f32
};

@vertex
fn vertexMain(
  @builtin(vertex_index) vertexIndex: u32,
  @builtin(instance_index) instanceIndex: u32
) -> VertexOutput {
  var corners = array<vec2f, 6>(
    vec2f(0.0, 0.0), vec2f(1.0, 0.0), vec2f(0.0, 1.0),
    vec2f(0.0, 1.0), vec2f(1.0, 0.0), vec2f(1.0, 1.0)
  );
  let corner = corners[vertexIndex];
  let count = f32(arrayLength(&values));
  let value = readValue(instanceIndex);
  let height = select(0.0, normalizeValue(value), isValid(value));
  let x = (f32(instanceIndex) + 0.1 + corner.x * 0.8) / count;
  var output: VertexOutput;
  output.position = vec4f(plotPoint(x, corner.y * height), 0.0, 1.0);
  output.value = value;
  return output;
}

@fragment
fn fragmentMain(input: VertexOutput) -> @location(0) vec4f {
  var color = colorize(input.value);
  if (look.mode < -0.5 || color.a == 0.0) {
    color = look.light;
  }
  return vec4f(color.rgb, color.a * look.alpha);
}
`,pe=e=>`
${p}
${a(e,1)}
${fe}

struct VertexOutput {
  @builtin(position) position: vec4f,
  @location(0) across: f32
};

@vertex
fn vertexMain(
  @builtin(vertex_index) vertexIndex: u32,
  @builtin(instance_index) instanceIndex: u32
) -> VertexOutput {
  let count = f32(arrayLength(&values));
  let first = readValue(instanceIndex);
  let second = readValue(instanceIndex + 1u);
  let start = plotPoint((f32(instanceIndex) + 0.5) / count, normalizeValue(first));
  let end = plotPoint((f32(instanceIndex) + 1.5) / count, normalizeValue(second));
  var along = array<f32, 6>(0.0, 1.0, 0.0, 0.0, 1.0, 1.0);
  var side = array<f32, 6>(-1.0, -1.0, 1.0, 1.0, -1.0, 1.0);
  let halfSize = look.size * 0.5;
  let startPixels = start * halfSize;
  let endPixels = end * halfSize;
  let direction = normalize(endPixels - startPixels + vec2f(1.0e-6, 0.0));
  let normal = vec2f(-direction.y, direction.x);
  let pixels = mix(startPixels, endPixels, along[vertexIndex]) + normal * side[vertexIndex] * look.radius;
  var output: VertexOutput;
  output.position = vec4f(pixels / halfSize, 0.0, 1.0);
  output.across = side[vertexIndex];
  return output;
}

@fragment
fn fragmentMain(input: VertexOutput) -> @location(0) vec4f {
  let feather = 1.0 - smoothstep(0.6, 1.0, abs(input.across));
  return vec4f(look.light.rgb, look.light.a * feather * look.alpha);
}
`,me=e=>`
${p}
${a(e,1)}
${fe}
@group(0) @binding(3) var<storage, read> xValues: array<f32>;

struct VertexOutput {
  @builtin(position) position: vec4f,
  @location(0) local: vec2f
};

@vertex
fn vertexMain(
  @builtin(vertex_index) vertexIndex: u32,
  @builtin(instance_index) instanceIndex: u32
) -> VertexOutput {
  var corners = array<vec2f, 6>(
    vec2f(-1.0, -1.0), vec2f(1.0, -1.0), vec2f(-1.0, 1.0),
    vec2f(-1.0, 1.0), vec2f(1.0, -1.0), vec2f(1.0, 1.0)
  );
  let corner = corners[vertexIndex];
  let sampleX = xValues[instanceIndex];
  let sampleY = readValue(instanceIndex);
  var output: VertexOutput;
  if ((bitcast<u32>(sampleX) & 0x7f800000u) == 0x7f800000u ||
      (bitcast<u32>(sampleY) & 0x7f800000u) == 0x7f800000u) {
    output.position = vec4f(2.0, 2.0, 0.0, 1.0);
    output.local = vec2f(0.0);
    return output;
  }
  var spanX = plot[1].y - plot[1].x;
  if (abs(spanX) < 1.0e-12) {
    spanX = 1.0e-12;
  }
  let x = clamp((sampleX - plot[1].x) / spanX, 0.0, 1.0);
  let center = plotPoint(x, normalizeValue(sampleY));
  output.position = vec4f(center + corner * look.radius * 2.0 / look.size, 0.0, 1.0);
  output.local = corner;
  return output;
}

@fragment
fn fragmentMain(input: VertexOutput) -> @location(0) vec4f {
  let distance = length(input.local);
  if (distance > 1.0) {
    discard;
  }
  let edge = 1.0 - smoothstep(1.0 - 2.0 / max(look.radius, 1.0), 1.0, distance);
  return vec4f(look.light.rgb, look.light.a * edge * look.alpha);
}
`,he=class extends f{plotBuffer;plotValues=new Float32Array(8);constructor(e,t,n,r,i,a){let o=e.createBuffer({byteLength:32,usage:b.UNIFORM|b.COPY_DST}),s=t===`bars`?D(a):t===`line`?pe(a):me(a);super(e,`run-chart-${t}`,s,t===`scatter`?{values:n,plot:o,xValues:r}:{values:n,plot:o},t===`line`?Math.max(i-1,0):i),this.plotBuffer=o}get usesSolid(){return!0}setPlot(e,t){this.plotValues.set(e,0),this.plotValues.set(t,4),this.plotBuffer.write(this.plotValues)}destroy(){super.destroy(),this.plotBuffer.destroy()}},ge=(e,t)=>`
${p}
@group(0) @binding(1) var<storage, read> colors: array<f32>;

struct VertexOutput {
  @builtin(position) position: vec4f,
  @location(0) uv: vec2f
};

@vertex
fn vertexMain(@builtin(vertex_index) vertexIndex: u32) -> VertexOutput {
  var corners = array<vec2f, 6>(
    vec2f(0.0, 0.0), vec2f(1.0, 0.0), vec2f(0.0, 1.0),
    vec2f(0.0, 1.0), vec2f(1.0, 0.0), vec2f(1.0, 1.0)
  );
  let corner = corners[vertexIndex];
  var output: VertexOutput;
  output.position = vec4f((corner * 2.0 - 1.0) * look.scale, 0.0, 1.0);
  output.uv = vec2f(corner.x, 1.0 - corner.y);
  return output;
}

fn cellColor(column: i32, row: i32) -> vec4f {
  let columns = i32(look.grid.x);
  let rows = i32(look.grid.y);
  let offset = u32(clamp(row, 0, rows - 1) * columns + clamp(column, 0, columns - 1)) * ${e}u;
  let cell = vec4f(colors[offset], colors[offset + 1u], colors[offset + 2u], ${e===4?`colors[offset + 3u]`:`1.0`});
  // Nonfinite cells are no data.
  return select(vec4f(0.0), cell, all(abs(cell) < vec4f(1.0e20)));
}

@fragment
fn fragmentMain(input: VertexOutput) -> @location(0) vec4f {
  let cell = input.uv * look.grid;
  var color = cellColor(i32(floor(cell.x)), i32(floor(cell.y)));
  if (look.smoothing > 0.5) {
    let shifted = cell - vec2f(0.5);
    let base = vec2i(floor(shifted));
    let fraction = shifted - floor(shifted);
    color = mix(
      mix(cellColor(base.x, base.y), cellColor(base.x + 1, base.y), fraction.x),
      mix(cellColor(base.x, base.y + 1), cellColor(base.x + 1, base.y + 1), fraction.x),
      fraction.y
    );
  }
  ${t===`normal`?`
  let size = length(color.xyz);
  if (size < 1.0e-6) {
    return vec4f(look.background.rgb, 0.0);
  }
  return vec4f(color.xyz / size * 0.5 + 0.5, look.alpha);`:`
  let opacity = clamp(color.a, 0.0, 1.0);
  if (opacity <= 0.0) {
    return vec4f(look.background.rgb, 0.0);
  }
  // Un-premultiply, encode for display, and let the blend lay it over the background.
  let encoded = pow(clamp(color.rgb / opacity, vec3f(0.0), vec3f(1.0)), vec3f(1.0 / 2.2));
  return vec4f(encoded, opacity * look.alpha);`}
}
`,_e=class extends f{columns;rows;constructor(e,t,n,r,i,a){super(e,`run-image`,ge(i,a),{colors:t},1),this.columns=n,this.rows=r}writeGrid(e){e[12]=this.columns,e[13]=this.rows}};function ve(e){let[n,r,i,a]=e;t(`run-panel`,n>=0&&r>=0&&i<=1&&a<=1&&n<i&&r<a,`panel must have increasing bounds in [0, 1]`)}function ye(e,t){let[n,r,i,a]=e,[o,s]=t.origin??[0,0];return[o+n*t.worldWidth,s+r*t.worldHeight,o+i*t.worldWidth,s+a*t.worldHeight]}function be(e,t,n,r){let[i,a,o,c]=e,[l,u]=s(t);return[(.5+(i-.5)*l)*n,(.5+(.5-c)*u)*r,(o-i)*l*n,(c-a)*u*r]}async function xe(e,t,n,r){let i=[...e],a=await Promise.all(i.map(async([e,n])=>{try{let r=await t(e),i=r.byteLength/4;return new(n.format.startsWith(`uint32`)?Uint32Array:n.format.startsWith(`sint32`)?Int32Array:Float32Array)(r.buffer,r.byteOffset,i)}catch{return null}}));return r()?(i.forEach(([,e],t)=>{e.data=a[t],e.revision=n}),!0):!1}var Se=class{device;revision;ring;directMappings=new WeakMap;destroyed=!1;constructor(e){this.device=e}restart(){this.invalidate(`run-readback execution was superseded`)}settle(){this.destroyed||(this.restart(),this.revision={reads:new WeakMap,pending:new Set,queued:[]})}capture(e={}){let t=this.revision,n=e.cache??!0;return async({buffer:e},r=0,i=e.byteLength-r)=>{if(this.destroyed)throw Error(`run-readback has been disposed`);if(!t||this.revision!==t)throw Error(`run-readback requires the current settled execution`);if(!Number.isSafeInteger(r)||r<0||r%4!=0||!Number.isSafeInteger(i)||i<0||i%4!=0||i>e.byteLength-r)throw Error(`run-readback byteOffset and byteLength must be word-aligned and within the buffer`);if(e.destroyed)throw Error(`run-readback source buffer has been destroyed`);if(e.device!==this.device)throw Error(`run-readback source buffer must belong to the run device`);if((e.usage&(b.MAP_READ|b.COPY_SRC))===0)throw Error(`run-readback source buffer must have MAP_READ or COPY_SRC usage`);if(i===0)return new Uint8Array;let a;if(n){let n=t.reads.get(e);n||(n=new Map,t.reads.set(e,n));let o=`${r}:${i}`,s=n;a=s.get(o)??this.enqueue(t,e,r,i,()=>{s.delete(o)}),s.set(o,a)}else a=this.enqueue(t,e,r,i);let o=await a;if(this.revision!==t)throw Error(`run-readback execution was superseded`);return n?o.slice():o}}destroy(){this.destroyed=!0,this.invalidate(`run-readback has been disposed`),this.ring?.destroy(),this.ring=void 0}invalidate(e){let t=this.revision;if(this.revision=void 0,t){for(let n of t.pending)n.fail(Error(e));t.queued.length=0}}enqueue(e,t,n,r,i){return new Promise((a,o)=>{let s={buffer:t,sourceOffset:n,byteLength:r,destinationOffset:0,complete:t=>{e.pending.delete(s)&&a(t)},fail:t=>{e.pending.delete(s)&&(i?.(),o(t))}};e.pending.add(s),e.queued.length===0&&queueMicrotask(()=>this.flush(e)),e.queued.push(s)})}flush(e){if(this.revision!==e)return;let t=this.device.limits.maxBufferSize,n=e.queued.splice(0),r=new Map,i=[],a=0;for(let e of n)if(e.buffer.destroyed)e.fail(Error(`run-readback source buffer has been destroyed`));else if(e.buffer.usage&b.MAP_READ){let t=r.get(e.buffer);t?t.push(e):r.set(e.buffer,[e])}else e.byteLength>t?this.readIndividually(e):(a+e.byteLength>t&&(this.readBatch(i,a),i=[],a=0),e.destinationOffset=a,i.push(e),a+=e.byteLength);i.length&&this.readBatch(i,a);for(let[t,n]of r)this.mapSource(e,t,n)}mapSource(e,t,n){let r=async()=>{if(this.revision===e)try{let e=t.byteLength,r=0;for(let t of n)e=Math.min(e,t.sourceOffset),r=Math.max(r,t.sourceOffset+t.byteLength);let i=await t.readAsync(e,r-e);for(let t of n){let n=t.sourceOffset-e;t.complete(i.slice(n,n+t.byteLength))}}catch(e){for(let t of n)t.fail(e)}},i=this.directMappings.get(t),a=i?i.then(r):r();this.directMappings.set(t,a),a.then(()=>{this.directMappings.get(t)===a&&this.directMappings.delete(t)})}async readIndividually(e){try{e.complete(await e.buffer.readAsync(e.sourceOffset,e.byteLength))}catch(t){e.fail(t)}}async readBatch(e,t){try{(!this.ring||this.ring.byteLength<t)&&(this.ring?.destroy(),this.ring=void 0,this.ring=new ae(this.device,{id:`run-readbacks`,byteLength:t,slotCount:2}));let n=this.ring.tryAcquire();if(!n){await Promise.all(e.map(e=>this.readIndividually(e)));return}let r=!1,i=!1;try{let a=this.device.createCommandEncoder({id:`run-readbacks-copy`});try{for(let t of e)a.copyBufferToBuffer({sourceBuffer:t.buffer,sourceOffset:t.sourceOffset,destinationBuffer:n.buffer,destinationOffset:t.destinationOffset,size:t.byteLength});let i=a.finish();n.markEncoded({byteLength:t}),r=!0,this.device.submit(i)}finally{a.destroy()}i=!0;let o=await n.read();for(let t of e){let e=t.destinationOffset;t.complete(o.slice(e,e+t.byteLength))}}finally{if(r&&!i){let e=n.read();n.cancel(),await e.catch(()=>void 0)}else n.cancel()}}catch(t){for(let n of e)n.fail(t)}}},Ce=null,O=null;function we(){return Ce}function Te(){return O??=x(async()=>{let{FONT_PIXELS:e}=await import(`./font-pixels-BiY0CLDt.js`);return{FONT_PIXELS:e}},[]).then(({FONT_PIXELS:e})=>{let t=atob(e.data),n=new Uint8Array(Math.ceil(t.length/4)*4);for(let e=0;e<t.length;e++)n[e]=t.charCodeAt(e);return Ce=new Uint32Array(n.buffer),Ce}),O}var k={em:24,spread:6,width:512,height:180,ascent:.75,descent:.25,capHeight:.694,xHeight:.444,glyphs:[[32,459,156,13,13,-.2708,.2708,.25],[33,375,38,16,30,-.1667,.9688,.319],[34,107,156,21,19,-.2396,.9688,.5],[35,238,0,31,35,-.2187,.9688,.833],[36,368,0,23,33,-.2292,1.0208,.5],[37,391,0,31,33,-.2187,1.0208,.833],[38,478,0,29,31,-.2292,.9896,.758],[39,128,156,16,19,-.1875,.9688,.278],[40,32,0,20,37,-.1979,1.0208,.389],[41,52,0,20,37,-.2187,1.0208,.389],[42,337,129,22,24,-.2083,1.0208,.5],[43,260,99,30,29,-.2187,.8542,.778],[44,144,156,16,19,-.1875,.375,.278],[45,324,156,20,15,-.2604,.5313,.333],[46,270,156,16,16,-.1875,.375,.278],[47,72,0,23,37,-.2187,1.0208,.5],[48,0,38,24,31,-.2396,.9583,.5],[49,391,38,22,30,-.1979,.9583,.5],[50,413,38,23,30,-.2292,.9479,.5],[51,24,38,23,31,-.2292,.9583,.5],[52,290,99,24,29,-.25,.9271,.5],[53,436,38,24,30,-.2396,.9271,.5],[54,460,38,23,30,-.2292,.9479,.5],[55,483,38,23,30,-.2292,.9271,.5],[56,47,38,23,31,-.2292,.9583,.5],[57,0,69,23,30,-.2292,.9479,.5],[58,359,129,16,24,-.1875,.7188,.278],[59,439,99,16,27,-.1875,.7188,.278],[60,455,99,28,27,-.1979,.8125,.778],[61,160,156,30,19,-.2187,.6458,.778],[62,483,99,28,27,-.1979,.8125,.778],[63,23,69,22,30,-.2187,.9792,.472],[64,70,38,27,31,-.2187,.9792,.667],[65,45,69,28,30,-.25,.9688,.667],[66,73,69,26,30,-.1875,.9688,.667],[67,97,38,26,31,-.2187,.9792,.639],[68,99,69,27,30,-.1875,.9688,.722],[69,126,69,25,30,-.1875,.9688,.597],[70,151,69,24,30,-.1875,.9688,.569],[71,123,38,27,31,-.2187,.9792,.667],[72,175,69,26,30,-.1875,.9688,.708],[73,201,69,16,30,-.1875,.9688,.278],[74,150,38,22,31,-.2292,.9688,.472],[75,217,69,27,30,-.1875,.9688,.694],[76,244,69,23,30,-.1875,.9688,.542],[77,267,69,30,30,-.1875,.9688,.875],[78,297,69,26,30,-.1875,.9688,.708],[79,172,38,29,31,-.2187,.9896,.736],[80,323,69,25,30,-.1875,.9688,.639],[81,339,0,29,34,-.2187,.9896,.736],[82,348,69,26,30,-.1875,.9688,.646],[83,201,38,24,31,-.2292,.9896,.556],[84,374,69,28,30,-.2396,.9688,.681],[85,225,38,26,31,-.1875,.9688,.688],[86,402,69,29,30,-.2604,.9688,.667],[87,431,69,36,30,-.2604,.9688,.944],[88,467,69,29,30,-.2604,.9688,.667],[89,0,99,29,30,-.2708,.9688,.667],[90,29,99,26,30,-.2187,.9688,.611],[91,95,0,18,37,-.1771,1.0208,.289],[92,113,0,23,37,-.2187,1.0208,.5],[93,136,0,18,37,-.25,1.0208,.289],[94,190,156,22,18,-.1979,.9688,.5],[95,344,156,25,15,-.2708,.2396,.5],[97,136,129,23,25,-.2396,.7396,.481],[98,251,38,23,31,-.1979,.9688,.517],[99,159,129,23,25,-.2396,.7396,.444],[100,55,99,23,30,-.2396,.9688,.517],[101,182,129,23,25,-.25,.7396,.444],[102,78,99,21,30,-.25,.9792,.306],[103,314,99,25,29,-.25,.7292,.5],[104,99,99,22,30,-.1979,.9688,.517],[105,121,99,16,30,-.2083,.9583,.239],[106,269,0,20,35,-.3333,.9583,.267],[107,137,99,23,30,-.1979,.9688,.489],[108,160,99,16,30,-.1979,.9688,.239],[109,375,129,29,24,-.1979,.7292,.794],[110,404,129,22,24,-.1979,.7292,.517],[111,205,129,24,25,-.25,.7396,.5],[112,339,99,23,29,-.1979,.7292,.517],[113,362,99,23,29,-.2396,.7292,.517],[114,426,129,20,24,-.1979,.7292,.342],[115,229,129,22,25,-.25,.7396,.383],[116,0,129,21,27,-.2604,.8438,.361],[117,446,129,22,24,-.1979,.7188,.517],[118,468,129,24,24,-.2604,.7188,.461],[119,0,156,29,24,-.2604,.7188,.683],[120,29,156,25,24,-.2708,.7188,.461],[121,385,99,24,29,-.2604,.7188,.461],[122,54,156,23,24,-.25,.7188,.435],[123,154,0,22,37,-.2083,1.0208,.5],[124,176,0,15,37,-.1562,1.0208,.278],[125,191,0,22,37,-.2083,1.0208,.5],[126,231,156,22,17,-.1979,.6042,.5],[176,212,156,19,18,-.1979,.9688,.383],[8211,369,156,25,15,-.2708,.5833,.5],[8212,394,156,37,15,-.2708,.5833,1],[8722,431,156,28,14,-.1875,.5417,.778],[215,251,129,25,25,-.125,.7708,.778],[177,409,99,30,29,-.2187,.9375,.778],[8901,253,156,17,17,-.1979,.5938,.278],[8230,286,156,38,16,-.1979,.3958,1.172],[956,274,38,26,31,-.2083,.75,.5562],[8242,21,129,19,26,-.25,.8333,.275],[8804,422,0,28,32,-.1979,.9167,.778],[8805,450,0,28,32,-.1979,.9167,.778],[8594,40,129,35,26,-.2187,.7917,1],[8592,75,129,35,26,-.2187,.7917,1],[8593,289,0,25,35,-.2604,.9792,.5],[8595,314,0,25,35,-.2604,.9688,.5],[916,176,99,31,30,-.2292,.9688,.833],[931,207,99,28,30,-.2187,.9688,.722],[963,110,129,26,26,-.2292,.7708,.5562],[961,300,38,25,31,-.2292,.7604,.5562],[955,325,38,25,31,-.25,1.0104,.5],[945,276,129,26,25,-.2292,.7604,.6108],[946,213,0,25,37,-.2187,1.0104,.5562],[952,350,38,25,31,-.2292,.9792,.5562],[967,235,99,25,30,-.2604,.7604,.5],[8730,0,0,32,38,-.2083,1.0729,.833],[8734,302,129,35,25,-.2187,.7188,1],[8776,77,156,30,24,-.2187,.7604,.778]],kerning:[],license:{name:`Gridlight Label Atlas`,copyright:`Copyright (c) 2009-2010 Design Science, Inc.
Copyright (c) 2014-2018 Khan Academy`,reservedFontNames:[`KaTeX_SansSerif`,`KaTeX_Main`],source:[{file:`KaTeX_SansSerif-Regular.ttf`,version:`Version 1.1; ttfautohint (v1.8.3)`,sha256:`f36ea897e19f4a2e571d1e900e4e3710e438deb05a842486045ba0a3e616a4ad`},{file:`KaTeX_Main-Regular.ttf`,version:`Version 1.1; ttfautohint (v1.8.3)`,sha256:`d0332f52868370fd83ae7fa46470f90c8f2eab2fcf12bc4f88080b340c95a830`}],package:`katex@0.16.47`,rasterizer:`Chromium 151.0.7922.34 (playwright)`,text:`SIL OPEN FONT LICENSE

Version 1.1 - 26 February 2007

PREAMBLE

The goals of the Open Font License (OFL) are to stimulate worldwide development of collaborative font projects, to support the font creation efforts of academic and linguistic communities, and to provide a free and open framework in which fonts may be shared and improved in partnership with others.

The OFL allows the licensed fonts to be used, studied, modified and redistributed freely as long as they are not sold by themselves. The fonts, including any derivative works, can be bundled, embedded, redistributed and/or sold with any software provided that any reserved names are not used by derivative works. The fonts and derivatives, however, cannot be released under any other type of license. The requirement for fonts to remain under this license does not apply to any document created using the fonts or their derivatives.

DEFINITIONS

"Font Software" refers to the set of files released by the Copyright Holder(s) under this license and clearly marked as such. This may include source files, build scripts and documentation.

"Reserved Font Name" refers to any names specified as such after the copyright statement(s).

"Original Version" refers to the collection of Font Software components as distributed by the Copyright Holder(s).

"Modified Version" refers to any derivative made by adding to, deleting, or substituting — in part or in whole — any of the components of the Original Version, by changing formats or by porting the Font Software to a new environment.

"Author" refers to any designer, engineer, programmer, technical writer or other person who contributed to the Font Software.

PERMISSION & CONDITIONS

Permission is hereby granted, free of charge, to any person obtaining a copy of the Font Software, to use, study, copy, merge, embed, modify, redistribute, and sell modified and unmodified copies of the Font Software, subject to the following conditions:

1) Neither the Font Software nor any of its individual components, in Original or Modified Versions, may be sold by itself.

2) Original or Modified Versions of the Font Software may be bundled, redistributed and/or sold with any software, provided that each copy contains the above copyright notice and this license. These can be included either as stand-alone text files, human-readable headers or in the appropriate machine-readable metadata fields within text or binary files as long as those fields can be easily viewed by the user.

3) No Modified Version of the Font Software may use the Reserved Font Name(s) unless explicit written permission is granted by the corresponding Copyright Holder. This restriction only applies to the primary font name as presented to the users.

4) The name(s) of the Copyright Holder(s) or the Author(s) of the Font Software shall not be used to promote, endorse or advertise any Modified Version, except to acknowledge the contribution(s) of the Copyright Holder(s) and the Author(s) or with their explicit written permission.

5) The Font Software, modified or unmodified, in part or in whole, must be distributed entirely under this license, and must not be distributed under any other license. The requirement for fonts to remain under this license does not apply to any document created using the Font Software.

TERMINATION

This license becomes null and void if any of the above conditions are not met.

DISCLAIMER

THE FONT SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO ANY WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT OF COPYRIGHT, PATENT, TRADEMARK, OR OTHER RIGHT. IN NO EVENT SHALL THE COPYRIGHT HOLDER BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, INCLUDING ANY GENERAL, SPECIAL, INDIRECT, INCIDENTAL, OR CONSEQUENTIAL DAMAGES, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF THE USE OR INABILITY TO USE THE FONT SOFTWARE OR FROM OTHER DEALINGS IN THE FONT SOFTWARE.`}},Ee={tick:{size:9.5,tone:`muted`,weight:.12,priority:0},label:{size:10,tone:`ink`,weight:.15,priority:1},title:{size:10.5,tone:`ink`,weight:.4,priority:3},value:{size:10,tone:`ink`,weight:.35,priority:2}};function De(e,t){return e/Math.max(t,1)*Math.min(1.45,Math.max(.85,(t/265)**.45))}var A=new Map;for(let e of k.glyphs)A.set(e[0],{atlasX:e[1],atlasY:e[2],atlasWidth:e[3],atlasHeight:e[4],quadLeft:e[5],quadTop:e[6],advance:e[7]});var Oe=new Map;for(let[e,t,n]of k.kerning)Oe.set(e*65536+t,n);var j={"·":`⋅`,µ:`μ`,"`":`′`,"³":`^3`,"’":`'`,"≠":`!=`," ":` `,"\xA0":` `},M=`?`.codePointAt(0),N=178,P=50;function F(e){let t=[],n=0;for(let r of e){let e=j[r];for(let i of e??r){let e=i.codePointAt(0);e===N&&!A.has(e)?t.push({code:P,characterIndex:n,scale:.7,rise:.25}):t.push({code:A.has(e)?e:M,characterIndex:n,scale:1,rise:0})}n++}return t}function I(e,t){return e.scale!==1||t.scale!==1?0:Oe.get(e.code*65536+t.code)??0}function L(e){return ke(F(e))}function ke(e){let t=0;return e.forEach((n,r)=>{t+=A.get(n.code).advance*n.scale,r+1<e.length&&(t+=I(n,e[r+1]))}),t}function Ae(e=`label`){let t=Ee[e].size;return je(t)+.4*t}function je(e){return Math.round(k.capHeight*e*1.25)}function R(e,t=`label`){return L(e)*Ee[t].size}var z=0,Me=1,B=class{values=new Float32Array(1280);count=0;push(e,t,n,r,i,a,o){if((this.count+1)*20>this.values.length){let e=new Float32Array(this.values.length*2);e.set(this.values),this.values=e}let s=this.count*20;this.values.set([e[0],e[1],0,0,...t,...n,r,i,a,0,...o],s),this.count++}};function V(e,t,n){return n===`canvas`?[t[0]*e.width,t[1]*e.height]:e.toPixel(t[0],t[1])}function Ne(e){switch(e){case`left`:return[0,.5];case`right`:return[1,.5];case`top`:return[.5,0];case`bottom`:return[.5,1];case`top-left`:return[0,0];case`top-right`:return[1,0];case`bottom-left`:return[0,1];case`bottom-right`:return[1,1];default:return[.5,.5]}}function Pe(e,t,n){let r=Math.cos(n),i=Math.sin(n);return[e*r+t*i,-e*i+t*r]}function H(e,t,n){return e.left<t.right+n&&t.left<e.right+n&&e.top<t.bottom+n&&t.top<e.bottom+n}function U(e,t,n,r,i,a){if(!e.text&&e.swatch===void 0)return null;let o=Ee[e.role??`label`],s=(e.tone??o.tone)===`muted`?i.muted:i.ink,c=o.size*r,l=F(e.text),u=k.capHeight*c,d=.22*c,f=e.swatch===void 0?0:je(c),p=e.swatch===void 0||!e.text?0:.4*c,m=ke(l)*c,h=f+p+m,g=Math.max(u+d,f),_=(e.angle??0)*Math.PI/180,[ee,te]=Ne(e.anchor??`center`),v=-ee*h,y=-te*g,ne=y+(g-u-d)/2+u,[re,ie]=V(n,e.at,e.space);if(!Number.isFinite(re)||!Number.isFinite(ie))return null;let b=e.offset??[0,0],x=[re+b[0]*r,ie-b[1]*r],S=[Pe(v,y,_),Pe(v+h,y,_),Pe(v,y+g,_),Pe(v+h,y+g,_)],ae=()=>({left:x[0]+Math.min(...S.map(e=>e[0])),right:x[0]+Math.max(...S.map(e=>e[0])),top:x[1]+Math.min(...S.map(e=>e[1])),bottom:x[1]+Math.max(...S.map(e=>e[1]))}),C=1.5*r,w=ae(),T=w.left<C?C-w.left:w.right>n.width-C?n.width-C-w.right:0,oe=w.top<C?C-w.top:w.bottom>n.height-C?n.height-C-w.bottom:0;if(Math.abs(T)>w.right-w.left||Math.abs(oe)>w.bottom-w.top||(x=[Math.round(x[0]+T),Math.round(x[1]+oe)],w=ae(),w.right-w.left>n.width||w.bottom-w.top>n.height))return null;let se=[s[0],s[1],s[2],a],ce=o.weight;return{label:e,index:t,priority:e.priority??o.priority,pivot:x,box:w,emit:t=>{let n=v;if(e.swatch!==void 0){let r=typeof e.swatch==`number`?i.categories[(e.swatch%i.categories.length+i.categories.length)%i.categories.length]:e.swatch,o=Math.round(y+(g-f)/2);t.push(x,[Math.round(n),o,f,f],[0,0,0,0],_,Me,0,[r[0],r[1],r[2],a]),n+=f+p}let r=Math.round(ne),o=c/k.em;l.forEach((i,s)=>{let{code:u,scale:d,rise:f,characterIndex:p}=i,m=A.get(u),h=c*d;if(u!==32){let i=e.glyphColors?.[p];t.push(x,[n+m.quadLeft*h,r-f*c-m.quadTop*h,m.atlasWidth*(o*d),m.atlasHeight*(o*d)],[m.atlasX,m.atlasY,m.atlasWidth,m.atlasHeight],_,z,ce,i?[...i,a]:se)}n+=m.advance*h,s+1<l.length&&(n+=I(i,l[s+1])*c)})}}}function Fe(e,t,n,r,i,a){let o=(e,t)=>t?[e[0]+t[0]*n,e[1]-t[1]*n]:e,s=o(V(t,e.from,e.space),e.fromOffset),c=o(V(t,e.to,e.space),e.toOffset);if(![...s,...c].every(Number.isFinite))return;let l=e.tone??`muted`,u=l===`ink`?r.ink:l===`background`?r.background:r.muted,d=Math.max(1,Math.round((e.width??1)*n)),f=c[0]-s[0],p=c[1]-s[1],m=Math.hypot(f,p);if(m<.5)return;let h=e=>d%2==1?Math.floor(e)+.5:Math.round(e),g=Math.abs(p)<1e-6,_=[Math.abs(f)<1e-6?h(s[0]):s[0],g?h(s[1]):s[1]],ee=Math.atan2(-p,f),te=[u[0],u[1],u[2],i*(e.opacity??1)],v=e.dash?e.dash*n:0,y=v>0?v*2:m;for(let e=0;e<m;e+=y){let t=Math.min(v>0?v:m,m-e);a.push(_,[e,-d/2,t,d],[0,0,0,0],ee,Me,0,te)}}function W(e,t,n,r,i=1){let a=new B;for(let o of e.rules??[])Fe(o,t,n,r,i,a);let o=[],s=[];(e.labels??[]).forEach((e,a)=>{let c=U(e,a,t,n,r,i);c?o.push(c):s.push(e.text)});let c=2*n,l=new Map;for(let e of o){let t=e.label.group;if(!t)continue;let n=l.get(t)??[];n.push(e),l.set(t,n)}let u=new Set;for(let e of l.values())for(let t=1;t<=e.length;t++){let n=e.filter((e,n)=>n%t===0);if(n.every((e,t)=>n.slice(t+1).every(t=>!H(e.box,t.box,c)))){for(let t of e)n.includes(t)||u.add(t);break}}let d=o.filter(e=>!u.has(e)||(s.push(e.label.text),!1)).sort((e,t)=>t.priority-e.priority||e.index-t.index),f=[],p=[];for(let e of d)f.some(t=>H(t,e.box,c))?s.push(e.label.text):(f.push(e.box),p.push(e.label.text),e.emit(a));let m=a.count,h=new Float32Array(m*2*20);h.set(a.values.subarray(0,m*20),0),h.set(a.values.subarray(0,m*20),m*20);for(let e=0;e<m*2;e++)h[e*20+15]=e<m?1:2;return{instances:h,instanceCount:m*2,placed:p,dropped:s}}var Ie=1.4,Le=.82,G=.72,Re=12,K=`
struct TextUniforms {
  // Canvas size in pixels.
  canvas: vec2f,
  // Atlas size in texels.
  atlas: vec2f,
  // Distance field reach in texels, halo width in pixels, halo strength, layer opacity.
  spread: f32,
  halo: f32,
  haloStrength: f32,
  alpha: f32,
  background: vec4f
};

struct TextInstance {
  // Pivot in canvas pixels (y down).
  pivot: vec4f,
  // Quad in the label's frame relative to the pivot: x, y (y down), width, height in pixels.
  box: vec4f,
  // Glyph cell in the atlas: x, y, width, height in texels.
  cell: vec4f,
  // Angle (radians, counter-clockwise on screen), kind (0 glyph, 1 rectangle), weight (pixels),
  // pass (1 halo, 2 ink).
  style: vec4f,
  color: vec4f
};

// DemoLayer always binds its look buffer at binding 0. Text never reads it (it has TextUniforms);
// the declaration only keeps the binding in the shader layout.
@group(0) @binding(0) var<uniform> look: vec4f;
@group(0) @binding(1) var<storage, read> instances: array<TextInstance>;
@group(0) @binding(2) var<storage, read> atlas: array<u32>;
@group(0) @binding(3) var<uniform> textUniforms: TextUniforms;

struct VertexOutput {
  @builtin(position) position: vec4f,
  @location(0) local: vec2f,
  @location(1) @interpolate(flat) instance: u32
};

@vertex
fn vertexMain(
  @builtin(vertex_index) vertexIndex: u32,
  @builtin(instance_index) instanceIndex: u32
) -> VertexOutput {
  var corners = array<vec2f, 6>(
    vec2f(0.0, 0.0), vec2f(1.0, 0.0), vec2f(0.0, 1.0),
    vec2f(0.0, 1.0), vec2f(1.0, 0.0), vec2f(1.0, 1.0)
  );
  let item = instances[instanceIndex];
  // Rectangles grow by the halo; glyph cells already hold the field's padding.
  let margin = select(0.0, textUniforms.halo + 1.0, item.style.y > 0.5);
  let local = corners[vertexIndex] * (item.box.zw + 2.0 * margin) - margin;
  let frame = item.box.xy + local;
  let cosine = cos(item.style.x);
  let sine = sin(item.style.x);
  let pixel = item.pivot.xy + vec2f(frame.x * cosine + frame.y * sine, -frame.x * sine + frame.y * cosine);
  var output: VertexOutput;
  output.position = vec4f(pixel.x / textUniforms.canvas.x * 2.0 - 1.0, 1.0 - pixel.y / textUniforms.canvas.y * 2.0, 0.0, 1.0);
  output.local = local;
  output.instance = instanceIndex;
  return output;
}

fn readTexel(x: i32, y: i32) -> f32 {
  let index = u32(y) * u32(textUniforms.atlas.x) + u32(x);
  let word = atlas[index >> 2u];
  return f32((word >> ((index & 3u) * 8u)) & 255u) / 255.0;
}

/** Bilinear sample of the field inside one glyph cell; texel centers are at half texels. */
fn sampleField(cell: vec4f, texel: vec2f) -> f32 {
  let position = clamp(texel - 0.5, vec2f(0.0), cell.zw - 1.0);
  let base = floor(position);
  let fraction = position - base;
  let x0 = i32(cell.x + base.x);
  let y0 = i32(cell.y + base.y);
  let x1 = min(x0 + 1, i32(cell.x + cell.z) - 1);
  let y1 = min(y0 + 1, i32(cell.y + cell.w) - 1);
  let top = mix(readTexel(x0, y0), readTexel(x1, y0), fraction.x);
  let bottom = mix(readTexel(x0, y1), readTexel(x1, y1), fraction.x);
  return mix(top, bottom, fraction.y);
}

@fragment
fn fragmentMain(input: VertexOutput) -> @location(0) vec4f {
  let item = instances[input.instance];
  var distance: f32;
  var halo = textUniforms.halo;
  if (item.style.y < 0.5) {
    let pixelsPerTexel = item.box.z / max(item.cell.z, 1.0);
    var field: f32;
    if (pixelsPerTexel < 0.75) {
      // Small text (device pixel ratio 1): one pixel covers more than a texel. Four taps over the
      // pixel average the field, so thin stems do not alias.
      field = 0.25 * (
        sampleField(item.cell, (input.local + vec2f(-0.25, -0.25)) / pixelsPerTexel) +
        sampleField(item.cell, (input.local + vec2f(0.25, -0.25)) / pixelsPerTexel) +
        sampleField(item.cell, (input.local + vec2f(-0.25, 0.25)) / pixelsPerTexel) +
        sampleField(item.cell, (input.local + vec2f(0.25, 0.25)) / pixelsPerTexel)
      );
    } else {
      field = sampleField(item.cell, input.local / pixelsPerTexel);
    }
    // Signed distance to the outline in screen pixels, positive inside, thickened by the weight.
    distance = (field - 0.5) * 2.0 * textUniforms.spread * pixelsPerTexel + item.style.z;
    // The field reaches only so far: keep the halo inside it.
    halo = min(halo, textUniforms.spread * pixelsPerTexel - 1.0);
  } else {
    let size = item.box.zw;
    let inside = min(min(input.local.x, size.x - input.local.x), min(input.local.y, size.y - input.local.y));
    distance = inside + 0.5 * min(min(size.x, size.y), 1.0) - 0.5;
  }
  // Halo pass (style.w 1): the background color around the outline. Ink pass (2): the glyph.
  if (item.style.w < 1.5) {
    let haloAlpha = clamp(distance + halo + 0.5, 0.0, 1.0) * textUniforms.haloStrength * item.color.a;
    if (haloAlpha < 0.002) {
      discard;
    }
    return vec4f(textUniforms.background.rgb, haloAlpha * textUniforms.alpha);
  }
  let inkAlpha = clamp(distance + 0.5, 0.0, 1.0) * item.color.a;
  if (inkAlpha < 0.002) {
    discard;
  }
  return vec4f(item.color.rgb, inkAlpha * textUniforms.alpha);
}
`,q=new WeakMap;function ze(e,t){let n=q.get(e);if(n)return n.users++,n.buffer;let r=re(e,t);return q.set(e,{buffer:r,users:1}),r}function Be(e){let t=q.get(e);t&&(t.users--,t.users<=0&&(t.buffer.destroy(),q.delete(e)))}function Ve(e,t,n){return[e[0]+(t[0]-e[0])*n,e[1]+(t[1]-e[1])*n,e[2]+(t[2]-e[2])*n]}function He(e){return{ink:e.ink,muted:Ve(e.ink,e.background,.33),background:[e.background[0],e.background[1],e.background[2]],categories:e.categories}}var Ue=class extends f{instanceBuffer;uniformBuffer;uniformValues=new Float32Array(Re);placeholder;capacity;text={};options={};layoutKey=``;layout=null;fontLoad=null;isDestroyed=!1;get pendingFontLoad(){return this.fontLoad}constructor(e,t){let n=i(e,5120),r=e.createBuffer({byteLength:48,usage:b.UNIFORM|b.COPY_DST}),a=we(),o=i(e,1);super(e,`run-text`,K,{instances:n,atlas:a?ze(e,a):o,textUniforms:r},0),this.instanceBuffer=n,this.uniformBuffer=r,this.placeholder=o,this.capacity=256,a||(this.fontLoad=Te().then(n=>{this.isDestroyed||(this.model.setBindings({atlas:ze(e,n)}),this.fontLoad=null,t?.())}))}setText(e,t={}){this.text=e,this.options=t}getLayout(){return this.layout}update(e,t,n={}){let r=this.options.displayWidth??e.width/(globalThis.devicePixelRatio||1),a=De(e.width,r),o=(this.options.alpha??1)*(this.options.context?G:1);this.uniformValues.set([e.width,e.height,k.width,k.height,k.spread,Ie*a,Le,1,...t.background],0),this.uniformBuffer.write(this.uniformValues);let s=JSON.stringify([this.text,e.width,e.height,e.worldWidth,e.worldHeight,e.origin,e.longitudeScale,r,o,t.ink,t.background,t.categories]);if(s===this.layoutKey)return;this.layoutKey=s;let c=W(this.text,{width:e.width,height:e.height,toPixel:(t,n)=>v(e,t,n)},a,He(t),o);this.layout=c,c.instanceCount>this.capacity&&(this.instanceBuffer.destroy(),this.capacity=Math.max(c.instanceCount,this.capacity*2),this.instanceBuffer=i(this.device,this.capacity*20),this.model.setBindings({instances:this.instanceBuffer})),c.instanceCount>0&&this.instanceBuffer.write(c.instances.subarray(0,c.instanceCount*20)),this.model.setInstanceCount(c.instanceCount)}draw(e){!this.fontLoad&&this.layout&&this.layout.instanceCount!==0&&super.draw(e)}destroy(){this.isDestroyed=!0,super.destroy(),this.instanceBuffer.destroy(),this.uniformBuffer.destroy(),this.placeholder.destroy(),this.fontLoad||Be(this.device)}},J={float32:{components:1,create:e=>new Float32Array(e)},uint32:{components:1,create:e=>new Uint32Array(e)},sint32:{components:1,create:e=>new Int32Array(e)},float32x2:{components:2,create:e=>new Float32Array(e)},float32x3:{components:3,create:e=>new Float32Array(e)},float32x4:{components:4,create:e=>new Float32Array(e)},uint32x2:{components:2,create:e=>new Uint32Array(e)},uint32x3:{components:3,create:e=>new Uint32Array(e)},uint32x4:{components:4,create:e=>new Uint32Array(e)}},We=class{buffers=[];resources=[];consumableResourceCount=0;createBuilder(e,t){let n=(e,n,i,a)=>(this.buffers.push(i),{id:e,format:n,length:a,buffer:i,view:r(t,e,i,n,a),write:e=>i.write(e)});return{device:e,graph:t,upload:(t,r,i)=>n(t,r,re(e,i),i.length/J[r].components),allocate:(t,r,a)=>n(t,r,i(e,Math.max(a,1)*J[r].components),a),own:(e,t)=>(this.resources.push(e),t?.reusable||this.consumableResourceCount++,e)}}destroy(){for(let e of this.resources)e.destroy();this.resources.length=0,this.consumableResourceCount=0;for(let e of this.buffers)e.destroy();this.buffers.length=0}};function Ge(e){return new Promise(t=>{if(e?.aborted){t();return}let n=()=>{e?.removeEventListener(`abort`,r),t()},r=()=>{cancelAnimationFrame(i),n()},i=requestAnimationFrame(n);e?.addEventListener(`abort`,r,{once:!0})})}async function Ke(e,t=Ge,n){let r=n===void 0?1/0:performance.now()+n,i=e(),a=()=>i.length?{status:`pending`,pendingWork:i}:{status:`settled`};if(n===void 0){for(let n=0;n<400&&i.length;n++)await t(),i=e();return a()}if(i.length===0)return a();let o=new AbortController,s,c=new Promise(e=>{s=setTimeout(()=>{e(a()),o.abort()},Math.max(0,r-performance.now()))});try{return await Promise.race([c,(async()=>{for(;i.length&&performance.now()<r&&(await t(o.signal),!(o.signal.aborted||performance.now()>=r));){let t=e();if(performance.now()>=r)break;i=t}return a()})()])}finally{clearTimeout(s)}}var qe={sequential:0,diverging:1,categorical:2,cyclic:3,grey:0},Je=[.04,.2,.4,.6,.8,.98].map(e=>[e,e,e]),Ye=[.07,.14,.95,.88],Y=0x56bc75e2d63100000,Xe=4294967295;function X(e){return e.format===`uint32`?`uint32`:`float32`}function Ze(e,t,n){let r=Math.min(n,e.byteLength/4),i=t===`uint32`?new Uint32Array(e.buffer,e.byteOffset,r):new Float32Array(e.buffer,e.byteOffset,r),a=1/0,o=-1/0;for(let e of i)(t===`uint32`?e!==Xe:Number.isFinite(e)&&Math.abs(e)<Y)&&(e<a&&(a=e),e>o&&(o=e));return a<=o?[a,o]:null}function Qe(e,n){if(!e)return;let r=e.mask??e.ids;return r?(t(`run-highlight`,r.format===`uint32`&&r.length>=n,`${e.mask?`mask`:`ids`} must be uint32 with at least ${n} rows`),{kind:e.mask?`mask`:`ids`,buffer:r.buffer}):{kind:`row`}}function $e(e,n,r,i){n&&(t(e,!i,`segmentValues may only be supplied when values is absent`),t(e,(n.format===`float32`||n.format===`uint32`)&&n.length>=r,`segmentValues must be float32 or uint32 with at least ${r} rows`))}var et=45,tt=140;function nt(t){let r=t.parameters??[];return Object.assign(async a=>{let{device:s}=a;c(s);let f=o(a.theme),p=n(r,a.parameters),b=a.width/a.height,x={width:b,height:1},S={worldWidth:x.width,worldHeight:x.height,width:a.width,height:a.height};if(t.geographicWindow){let[e,n,r,i]=t.geographicWindow;S.origin=[e,n],S.worldWidth=r-e,S.worldHeight=i-n,S.longitudeScale=Math.cos((i+n)*Math.PI/360)}let ae=t.createInputs({seed:a.seed,random:h(a.seed),world:x,aspect:b,pixelRows:a.height,reportInputProgress:a.reportInputProgress,reportInputNote:a.reportInputNote});ae instanceof Promise&&a.reportStartupStage?.(`inputs`);let C=await ae,w=async()=>{let e=new We,n;try{return{runner:await m.create(s,`run-operation`,r=>{n=t.build(e.createBuilder(s,r),C,p)}),buffers:e,result:n}}catch(t){throw e.destroy(),t}},T=new Set(t.rebuildOn??[]),ce=()=>r.filter(e=>!E.result.update||T.has(e.id)).map(e=>p[e.id]).join(`,`);a.reportStartupStage?.(`build`);let E=await w(),fe=ce(),D=new Map,pe=e=>{e.runner.destroy(),e.buffers.destroy()},me=(e,n)=>{let r=t.buildCache??0;if(r<=0||D.has(e)||n.buffers.consumableResourceCount>0)pe(n);else for(D.set(e,n);D.size>r;){let[e,t]=D.entries().next().value;D.delete(e),pe(t)}},ge=new Map,Ce=()=>{for(let e of ge.values()){e.layer.destroy();for(let t of e.owned)t.destroy()}ge.clear()},O=new Map,we=O,k=null,Ee=()=>k??=i(s,4),De=[],A=!1,Oe=0,j=0,M=!1,N=!0,P=!1,F=new Se(s),I=3,L=null,ke=!1,Ae=0,je=[],R=t.interaction,z={rest:[.5,.5],target:null,effective:[.5,.5],isGliding:!1,lastTime:0,result:{},pointer:null},Me=null,B=!1,V=a.pointerState?.initial?.stickyPicks,Ne,Pe={},H,U=null,Fe=0,W=!0,Ie=0,Le=new Set,G=new Map,Re=0,K=null,q=!1,ze=!1,Be=(e,t)=>{let n=e.buffer,r=t?.byteOffset??0,i=t?.byteLength??n.byteLength,a=`${r}:${i}:${e.format}`,o=G.get(n);o||(o=new Map,G.set(n,o));let s=o.get(a);return s||(s={buffer:n,byteOffset:r,byteLength:i,format:e.format,data:null,revision:-1},o.set(a,s),ze=!0),s.revision===j?s.data:null},Ve=()=>(ze=!1,G.size===0||M?Promise.resolve():K?(q=!0,K):(K=(async()=>{try{do{q=!1;let e=Re,t=j,n=F.capture();await xe([...G.values()].flatMap(e=>Array.from(e.values(),e=>[e,e])),e=>n(e,e.byteOffset,e.byteLength),t,()=>!M&&e===Re&&t===j)&&(Z({isPeekRefresh:!0,applyValues:W}),I=Math.max(I,2),$.request())}while(q&&!M&&G.size>0)}finally{K=null}})().catch(()=>void 0),K)),He=()=>({inputs:C,outputs:E.result.outputs,values:p,world:x,pixelSize:ee(S).pixelSize,toUnit:e=>{let[t,n]=v(S,e[0],e[1]);return[t/S.width,n/S.height]},peek:Be,extra:bt,build:Ae}),J=new y(s),Y=!1,Xe=e=>{let t=e.spotlight===void 0?R?.kind===`probe`?`auto`:null:e.spotlight;J.set(e.glyphs??[],S,t),a.reducedMotion&&J.setSpotlightOn(Y)},nt=e=>{Object.assign(p,e);let t=!!E.result.update;Object.keys(e).some(e=>!t||T.has(e))&&r.length>0&&(P=!0),N=!0,$.request()},it=e=>{if(!e)return null;let t={},n=!1;for(let[r,i]of Object.entries(e))Number.isFinite(i)&&p[r]!==i&&(t[r]=i,n=!0);return n?t:null},at=()=>{clearTimeout(H);let e=it(U??void 0);U=null,e&&(nt(e),a.reportParameters?.(e))},Z=(e={})=>{if(!R||M||(P||L)&&!e.isAfterRebuild)return;let[t,n]=z.effective,[r,i]=g(S,[t*S.width,n*S.height]),o={x:r,y:i,unitX:t,unitY:n},s=()=>R.resolve(o,He()),c=B&&a.pointerState?l(s,V):{result:s(),choices:[]},u=c.result??{};z.pointer=o,z.result=u,B&&(Ne=c.choices.length?c.choices:V,a.pointerState?.save({position:z.effective,isProbing:Y,stickyPicks:Ne}));for(let e of Object.keys(u.values??{}))Le.add(e);for(let e of Object.keys(u.settle??{}))Le.add(e);if(e.applyValues!==!1){let t=it(u.values);if(t&&e.isPeekRefresh&&++Ie>3&&(t=null),t){let e=P;nt(t),P&&!e&&Fe++,a.reportParameters?.(t)}clearTimeout(H),it(u.settle)?(U={...u.settle},H=setTimeout(at,tt)):U=null}u.rerun&&!e.isPeekRefresh&&!e.isSubmissionRefresh&&(N=!0);let d=e.applyValues===!1&&Object.entries({...u.values,...u.settle}).some(([e,t])=>Number.isFinite(t)&&p[e]!==t);Xe(d?{}:u);let f=d?null:u.readout??null;f!==Me&&(Me=f,a.reportReadout?.(Me)),I=Math.max(I,2),ze&&!N&&Ve()},ot=(e=!1)=>{if(!R)return;J.setSpotlightOn(Y),z.isGliding=!1;let t=z.target;t&&(t[0]!==z.effective[0]||t[1]!==z.effective[1])&&(z.effective=[t[0],t[1]],Z()),e&&U&&at()},st=e=>{let t=Math.min(100,Math.max(0,e-z.lastTime));z.lastTime=e;let n=z.target;if(!R||(J.fadeSpotlight(Y,t)&&(I=Math.max(I,1)),!n))return;let[r,i]=z.effective,a=n[0]-r,o=n[1]-i;if(a!==0||o!==0){if(!z.isGliding||Math.hypot(a,o)<.004)z.isGliding=!1,z.effective=[n[0],n[1]];else{let e=1-Math.exp(-t/et);z.effective=[r+a*e,i+o*e]}Z()}},ct=(e,t,n,r)=>{if(e.range&&e.range!==`auto`)return[e.range[0],e.range[1]];if(!t)return[0,1];let{buffer:i}=t,a=X(t),o=r?.capacity??Math.floor(i.byteLength/4),s=r?.count,c=we.get(n);c&&c.buffer===i&&c.format===a&&c.capacity===o&&c.count===s||(c={index:n,buffer:i,format:a,capacity:o,count:s,range:null},_t=!0),O.set(n,c);let l=c.range??[0,1];if(e.ramp===`diverging`){let e=Math.max(Math.abs(l[0]),Math.abs(l[1]),1e-9);return[-e,e]}return l},lt=(e,t,n,r=n,i)=>{let a=!!t.context,o=t,s=n?X(n):`float32`,c=o.ramp??(s===`uint32`?`categorical`:`sequential`),l=o.color??[...a?f.muted:f.ink,a?.55:.85],u=[0,1,2,3,4,5].map(e=>{let t=e/5;return[f.background[0]+(f.muted[0]-f.background[0])*t,f.background[1]+(f.muted[1]-f.background[1])*t,f.background[2]+(f.muted[2]-f.background[2])*t]}),d=!!n;return{mode:d&&!o.color?qe[c]:-1,range:ct(o,r,e,i),alpha:t.alpha??(a?.9:1),solid:l,ramp:a&&d?u:c===`diverging`?f.diverging:c===`grey`?Je:void 0,categories:a&&d?[f.muted]:o.categories,logarithmic:o.logarithmic,bands:o.bands,fade:o.fade}},ut=(e,t)=>{if(e&&typeof e!=`number`)return{buffer:e.buffer,owned:[]};let n=re(s,Uint32Array.of(e??t));return{buffer:n,owned:[n]}},dt=(e,t)=>{let n=rt(e),r=[e.layer,...n],i=ge.get(t),a;if(i&&i.signature.length===r.length&&i.signature.every((e,t)=>e===r[t]))a=i.layer;else{if(i){ge.delete(t),i.layer.destroy();for(let e of i.owned)e.destroy()}let n=ft(e);a=n.layer,ge.set(t,{signature:r,layer:n.layer,owned:n.owned})}if(`highlight`in e&&e.highlight&&a instanceof oe){let{id:t,color:n,otherColor:r}=e.highlight;a.setHighlight(t,n,r)}return{...pt(e,a,t),clip:e.clip,rasterPanel:e.layer===`raster`||e.layer===`image`?e.panel:void 0}},ft=e=>{switch(`panel`in e&&e.panel&&ve(e.panel),e.layer){case`raster`:{let t=Qe(e.highlight,e.columns*e.rows);return{layer:t?new se(s,e.columns,e.rows,t):new ne(s,e.values.buffer,e.columns,e.rows,X(e.values)),owned:[]}}case`image`:if(e.colors.format!==`float32x4`&&e.colors.format!==`float32x3`)throw Error(`image layer: colors must be float32x4 or float32x3`);return{layer:new _e(s,e.colors.buffer,e.columns,e.rows,e.colors.format===`float32x4`?4:3,e.encoding??`premultiplied`),owned:[]};case`dots`:return{layer:new te(s,e.positions.buffer,e.values?.buffer??Ee(),e.count??e.positions.length,e.values?X(e.values):`float32`),owned:[]};case`segments`:{let{segmentValues:t}=e;$e(`run-edges`,t,e.edges.length,e.values);let n=t??e.values;return{layer:new ue(s,e.nodes.buffer,e.edges.buffer,n?.buffer??Ee(),e.edges.length,n?X(n):`float32`,!!t,Qe(e.highlight,e.edges.length)),owned:[]}}case`lines`:{let t=e.segments.length,n=e.segmentValues;$e(`run-lines`,n,t);let r=Qe(e.highlight,t),i=ut(e.count,t);try{return{layer:n||r?new de(s,e.segments.buffer,i.buffer,t,n?.buffer,n?X(n):`float32`,r):new d(s,e.segments.buffer,i.buffer,t),owned:i.owned}}catch(e){for(let e of i.owned)e.destroy();throw e}}case`paths`:{let t=ut(e.count,e.ids.length);return{layer:new u(s,e.nodes.buffer,e.ids.buffer,t.buffer,Math.max(e.ids.length-1,1)),owned:t.owned}}case`triangles`:{let t=e.triangles.format===`uint32x3`?e.triangles.length:Math.floor(e.triangles.length/3),n=ut(e.count,t);return{layer:new ie(s,e.positions.buffer,e.triangles.buffer,n.buffer,t),owned:n.owned}}case`polygons`:return{layer:new le(s,e.positions.buffer,e.indices.buffer,e.owners.buffer,e.values.buffer,e.triangleCount,X(e.values)),owned:[]};case`chart`:{let t=e.values.length;return{layer:new he(s,e.kind,e.values.buffer,e.xValues?.buffer??Ee(),t,X(e.values)),owned:[]}}case`text`:return{layer:new Ue(s,()=>{I=3,$.request()}),owned:[]}}},pt=(e,t,n)=>{switch(e.layer){case`raster`:{if(e.highlight)return{layer:t,look:{alpha:e.alpha??(e.context?.9:1)}};let r=lt(n,e,e.values);return{layer:t,look:{...r,mode:e.color?-1:r.mode,smoothing:e.smoothing,hillshade:e.hillshade,elevation:e.elevation}}}case`image`:return{layer:t,look:{alpha:e.alpha??(e.context?.45:1),smoothing:e.smoothing}};case`dots`:return{layer:t,look:{...lt(n,e,e.values),radius:e.radius??2.4,hillshade:.5,sizeByValue:e.sizeByValue}};case`segments`:return{layer:t,look:{...lt(n,e,e.segmentValues??e.values,void 0,e.segmentValues?{capacity:e.edges.length}:void 0),radius:e.radius??1.4}};case`lines`:case`paths`:case`triangles`:{let r=e.layer===`lines`?e.segmentValues:void 0,i=e.layer===`lines`&&r?{capacity:e.segments.length,count:typeof e.count==`number`?e.count>>>0:e.count?.buffer}:void 0,a=lt(n,e,r,void 0,i);return{layer:t,look:{...a,radius:e.radius??1.2,solid:r?a.solid:e.color??[...e.context?f.muted:f.ink,e.context?.6:.9]}}}case`polygons`:return{layer:t,look:lt(n,e,e.values)};case`chart`:{let r=t,i=e.rectangle??Ye;return r.setPlot(e.panel?ye(e.panel,S):[i[0]*x.width,i[1]*x.height,i[2]*x.width,i[3]*x.height],e.xRange??[0,1]),{layer:t,look:{...lt(n,e,e.kind===`bars`?e.values:void 0,e.values),radius:e.radius??(e.kind===`scatter`?3:1.6)}}}case`text`:return t.setText(e,{displayWidth:a.displayWidth,context:e.context,alpha:e.alpha}),{layer:t,look:{}}}},mt=async()=>{let e=F.capture({cache:!1}),t=new Map,n=(n,r)=>{let i=t.get(n);i||(i=new Map,t.set(n,i));let a=i.get(r)??e({buffer:n},0,r*4);return i.set(r,a),a};return Promise.all([...O.values()].map(async e=>{let{buffer:t,capacity:r,count:i,format:a}=e,o=typeof i==`number`?Math.min(r,i):r;try{let[r,s]=await Promise.all([n(t,o),typeof i==`object`?n(i,1):void 0]);return{request:e,range:Ze(r,a,s?new DataView(s.buffer,s.byteOffset,s.byteLength).getUint32(0,!0):o)}}catch{return null}}))},ht=null,gt=!1,_t=!1,vt=()=>{if(ht)return gt=!0,ht;let e=(async()=>{try{do gt=!1,await yt();while(gt&&!M)}finally{ht=null}})();return ht=e,e},yt=async()=>{let e=j,t=await mt();if(M||e!==j)return;let n=!1;for(let e of t){if(!e||O.get(e.request.index)!==e.request)continue;let{request:t,range:r}=e;(t.range?.[0]!==r?.[0]||t.range?.[1]!==r?.[1])&&(n=!0),t.range=r}n&&(I=3,$.request())},bt,xt,St=null,Ct=0,wt=null,Q,Tt=()=>typeof t.draw==`function`?t.draw({inputs:C,outputs:E.result.outputs,values:p,theme:f,world:x,extra:bt,extraIsCurrent:xt===j,interaction:z.result,pointer:z.pointer}):t.draw,Et=()=>{De=[],je=[],we=O,O=new Map,Tt().forEach((e,t)=>{(!A||e.context)&&(je.push(e.layer),De.push(dt(e,t)))});let e={width:S.width,height:S.height,worldWidth:S.width,worldHeight:S.height};for(let t of De)t.layer.update(t.rasterPanel?e:S,f,t.look);let t=J.getLayers(S,f),n=s.beginRenderPass({clearColor:[...f.background]}),[r,i]=s.getDefaultCanvasContext().getDrawingBufferSize(),a=!1;for(let e of De){if(e.clip&&Number.isFinite(e.clip.x)){let t=Math.min(r,Math.max(0,Math.round(v(S,e.clip.x,0)[0]/S.width*r))),o=e.clip.side===`left`?0:t,s=e.clip.side===`left`?t:r-t;if(s<=0)continue;n.setParameters({scissorRect:[o,0,s,i]}),a=!0}else a&&=(n.setParameters({scissorRect:[0,0,r,i]}),!1);e.rasterPanel&&n.setParameters({viewport:be(e.rasterPanel,S,r,i)}),e.layer.draw(n),e.rasterPanel&&n.setParameters({viewport:[0,0,r,i]})}a&&n.setParameters({scissorRect:[0,0,r,i]});for(let e of t)e.draw(n);n.end(),s.submit(),_t&&(_t=!1,vt())},Dt={},Ot=()=>{F.restart(),E.result.update?.(p),E.runner.run(),j++,Q=void 0,Dt={...p},F.settle(),R?.resolveOnSubmit&&z.pointer&&Z({applyValues:!1,isSubmissionRefresh:!0})},kt=async n=>{let r=t.afterRun;if(!r)return;let i=++Ct,a=j,o=new We,c;try{let t=o.createBuilder(s,new e(s,{id:`run-after`}));c=await r({device:s,compiled:n.runner.compiled,inputs:C,outputs:n.result.outputs,values:{...Dt},read:F.capture(),upload:t.upload,allocate:t.allocate})}catch(e){if(o.destroy(),M||i!==Ct||a!==j)return;Q={revision:a,error:e};return}M||i!==Ct||a!==j?o.destroy():(Q=void 0,St?.destroy(),St=o,bt=c,xt=a,R?.resolveAfterRun&&z.pointer&&Z({applyValues:!1,isSubmissionRefresh:!0}),_t=!0,I=3,$.request())},At=null,jt=()=>{if(!t.afterRun||M)return Promise.resolve();if(wt)return At=E,wt;let e=(async()=>{let e=E;try{for(;e&&!M;){if(At=null,await kt(e),M)return;e=At&&At===E?At:null}}finally{At=null,wt=null}if(Q?.revision===j)throw Q.error})();return wt=e,e},Mt=()=>{L??=(async()=>{P=!1;let e=ce(),t=D.get(e);t&&D.delete(e);let n=t??await w();M?pe(n):(Ce(),F.restart(),O.clear(),we.clear(),G.clear(),Re++,Ae++,Ct++,At=null,me(fe,E),E=n,fe=e,t||Oe++,N=!0,ke=!0,R&&!P&&Z({applyValues:W,isAfterRebuild:!0}),I=3)})().catch(e=>{M||console.error(`Could not rebuild operation`,e)}).finally(()=>{L=null,M||(P?Mt():$.request())})},Nt=()=>{M||(P&&Mt(),ke&&L||(N&&!L?(N=!1,ke=!1,Ot(),I=3,Et(),vt(),Ve(),jt().catch(e=>console.error(e))):Et()))},$=new _(Nt),Pt=()=>{if(!M){M=!0,F.destroy(),$.cancel(),clearTimeout(H),Ce(),J.destroy(),k?.destroy(),St?.destroy(),pe(E);for(let e of D.values())pe(e);D.clear()}};try{if(Ot(),N=!1,a.reportStartupStage?.(`afterRun`),await jt(),R){let e=He();a.pointerState&&(e.values=n(r));let t=typeof R.rest==`function`?R.rest(e):R.rest??[.5,.5];z.rest=[t[0],t[1]],z.effective=[t[0],t[1]];let i=a.pointerState?.initial,o=i===void 0&&r.every(e=>p[e.id]===e.default);W=o,Z({applyValues:o}),Pe={...z.result.values,...z.result.settle},i?.position&&(z.effective=[...i.position],B=!0,Y=i.isProbing,W=Y,Z({applyValues:W}),J.setSpotlightOn(Y)),N&&(N=!1,Ot(),await jt()),a.reportStartupStage?.(`peek readback`),await Ve(),N&&(N=!1,Ot(),a.reportStartupStage?.(`afterRun`),await jt(),a.reportStartupStage?.(`peek readback`),await Ve())}Tt().some(e=>e.layer===`text`)&&(a.reportStartupStage?.(`font atlas`),await Te()),a.reportStartupStage?.(`range readback`),Et(),await vt()}catch(e){throw Pt(),e}return{scrubParameter:r.find(e=>e.cardScrub)??r.find(e=>E.result.update&&!T.has(e.id)&&!e.options),gesture:R?{kind:R.kind,hint:R.hint,rest:[z.rest[0],z.rest[1]]}:void 0,render(e){st(e),(I>0||N||P)&&(I=Math.max(I-1,0),$.flush())},resize(e,t){S.width=e,S.height=t,I=3,R&&Z({applyValues:!1}),$.request()},setParameters(e){if(R){if(z.target=null,Y=!1,B&&z.pointer){let{unitX:e,unitY:t}=z.pointer;a.pointerState?.save({position:[e,t],isProbing:Y,stickyPicks:Ne})}W=!1,Ie=0,clearTimeout(H),U=null}nt(e),R&&Z({applyValues:!1})},setPointer:R?e=>{if(!e)return;V=void 0,!z.target&&!a.reducedMotion&&(z.isGliding=!0);let t=!W||!Y;B=!0,Y=!0,W=!0,Ie=0,z.target=[Math.min(1,Math.max(0,e[0]/S.width)),Math.min(1,Math.max(0,e[1]/S.height))],t&&z.target[0]===z.effective[0]&&z.target[1]===z.effective[1]&&(z.isGliding=!1,Z()),a.reducedMotion?ot():I=Math.max(I,1),$.request()}:void 0,resetPointer:R?()=>{z.target=null,z.isGliding=!1,z.effective=[z.rest[0],z.rest[1]],Y=!1,B=!1,V=void 0,Ne=void 0,a.pointerState?.save(void 0),W=!0,Ie=0,clearTimeout(H),U=null,J.setSpotlightOn(!1),Z(),$.request()}:void 0,destroy:Pt,debug:{setInputsOnly(e){A=e,I=3,$.request()},async settle(e){if(M)return{status:`destroyed`};$.cancel(),ot(!0);let t=()=>{U&&!L&&at(),Nt()};t();let n=!0,r=e!==void 0,i=!1,a=await Ke(()=>{if(M)return[];let e=[];return(L||P)&&e.push(`rebuild`),N&&e.push(`run`),wt&&e.push(`afterRun`),K&&e.push(`peek readback`),U&&e.push(`pointer settlement`),De.some(({layer:e})=>e instanceof Ue&&e.pendingFontLoad)&&e.push(`font atlas`),e.length===0&&n&&(n=!1,O.size>0&&!ht&&vt()),ht&&O.size>0&&e.push(`range readback`),i&&e.length>0&&(r=!0),i=r&&e.length===0,i&&(r=!1,e.push(`presentation frame`)),e},async e=>{await Ge(e),e?.aborted||M||i||t()},e);if(e===void 0&&!M&&a.status===`settled`&&await Ge(),M)return{status:`destroyed`};if(Q?.revision===j)throw Q.error;return a},getRunCount:()=>j,getRebuildCount:()=>Oe,getLayerKinds:()=>je,getReadout:()=>Me,getRestValues:()=>Pe,getPointerRebuildCount:()=>Fe,getPointerParameterIds:()=>[...Le]}}},{parameters:r,caption:t.caption})}function rt(e){switch(e.layer){case`raster`:return[e.values,e.columns,e.rows,...it(e.panel),...at(e.highlight)];case`image`:return[e.colors,e.columns,e.rows,e.encoding,...it(e.panel)];case`dots`:return[e.positions,e.values,e.count];case`segments`:return[e.nodes,e.edges,e.values,e.segmentValues,...at(e.highlight)];case`lines`:return[e.segments,e.count,e.segmentValues,...at(e.highlight)];case`paths`:return[e.nodes,e.ids,e.count];case`triangles`:return[e.positions,e.triangles,e.count];case`polygons`:return[e.positions,e.indices,e.owners,e.values,e.triangleCount];case`chart`:return[e.kind,e.values,e.xValues,...it(e.panel)];case`text`:return[]}}function it(e){return e??[]}function at(e){return e?[!0,e.mask,e.ids]:[!1]}export{ye as a,R as i,nt as n,ae as o,Ae as r,We as t};