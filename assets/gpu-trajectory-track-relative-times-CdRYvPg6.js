import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{n as t,r as n}from"./trajectory-binding-validation-wnXxmVgH.js";import{a as r}from"./trajectory-common-pdQAJP1C.js";import{u as i}from"./trajectory-metrics-kernels-BoQp61qN.js";import{C as a,D as o,N as s,j as c,w as l}from"./gpu-contributor-utils-OuVhDNj4.js";import{s as u}from"./wgsl-kernel-nodes-fscJqtt3.js";import{t as d}from"./time-words-C7J95AWO.js";var f=`GPUTrajectoryTrackRelativeTimes`,p=class{id;props;constructor(t){this.id=t.id??`trajectory-track-relative-times`,this.props=t;let i=this.id;c(t.timestamps,[`uint32x2`],`${i} timestamps`),c(t.trackOffsets,[`uint32`],`${i} trackOffsets`),c(t.output,[`float32`],`${i} output`),s(i,`output`,t.output,t.timestamps.length),e(i,t.trackOffsets.length>=1,`trackOffsets must contain at least one terminal row`),r(i,t.timestamps,t.temporalContext),n(this.id,this.props.output),l(i,[t.output],[t.timestamps,t.trackOffsets])}getCommandNodes(e){let{id:n,props:r}=this,{timestamps:s,trackOffsets:c,output:l}=r;o(n,e,[s,c,l]);let p=s.length;return a(e.device,n,`timestamps`,p*8,`split the tracks over several graphs`),t(e,this.id,this.props),[u(e,{id:`${n}-convert`,operation:f,invocationCount:p,bindings:[{name:`timestamps`,view:s,type:`u32`,access:`read`},{name:`trackOffsets`,view:c,type:`u32`,access:`read`},{name:`relative`,view:l,type:`f32`,access:`read_write`}],declarations:`${d}
${i(c.length-1)}
fn timeWords(row: u32) -> vec2<u32> {
  return vec2<u32>(timestamps[timestampsOffset + 2u * row], timestamps[timestampsOffset + 2u * row + 1u]);
}`,body:`let track = findTrack(index);
  if (track == NO_TRACK) {
    return;
  }
  // The found start is <= index; offsets past rowCount cannot own a dispatched row.
  let first = trackOffsets[trackOffsetsOffset + track];
  relative[relativeOffset + index] = timeWordsDifferenceToF32(timeWords(index), timeWords(first));`})]}};export{p as t};