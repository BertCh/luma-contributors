import{n as e,r as t}from"./philox-random-CF1QEW4n.js";function n(e,t){let n=e&65535,r=e>>>16,i=t&65535,a=t>>>16,o=n*i,s=n*a,c=r*i,l=r*a,u=(o>>>16)+(s&65535)+(c&65535);return l+(s>>>16)+(c>>>16)+(u>>>16)>>>0}var r=class{key;words;block=0;lane=4;buffer=[0,0,0,0];constructor(e,t,n,r){this.key=[e[0]>>>0,e[1]>>>0],this.words=[t>>>0,n>>>0,r>>>0]}nextUint32(){return this.lane===4&&(this.buffer=t([this.block,...this.words],this.key),this.block=this.block+1>>>0,this.lane=0),this.buffer[this.lane++]}nextBelow(e){let t=e>>>0,r=this.nextUint32(),i=Math.imul(r,t)>>>0;if(i<t){let e=(4294967296-t)%t;for(;i<e;)r=this.nextUint32(),i=Math.imul(r,t)>>>0}return n(r,t)}},i=`
${e}

fn getPhiloxMultiplyHigh(a: u32, b: u32) -> u32 {
  return philoxMulHiLo(a, b).x;
}

fn getPhilox4x32(counter: vec4<u32>, key: vec2<u32>) -> vec4<u32> {
  return philox4x32(counter, key);
}

struct PhiloxStream {
  key: vec2<u32>,
  words: vec3<u32>,
  block: u32,
  lane: u32,
  buffer: vec4<u32>
}

fn createPhiloxStream(key: vec2<u32>, a: u32, b: u32, c: u32) -> PhiloxStream {
  var stream: PhiloxStream;
  stream.key = key;
  stream.words = vec3<u32>(a, b, c);
  stream.block = 0u;
  stream.lane = 4u;
  stream.buffer = vec4<u32>(0u);
  return stream;
}

fn nextPhiloxUint32(stream: ptr<function, PhiloxStream>) -> u32 {
  if ((*stream).lane == 4u) {
    (*stream).buffer = getPhilox4x32(
      vec4<u32>((*stream).block, (*stream).words.x, (*stream).words.y, (*stream).words.z),
      (*stream).key
    );
    (*stream).block = (*stream).block + 1u;
    (*stream).lane = 0u;
  }
  let word = (*stream).buffer[(*stream).lane];
  (*stream).lane = (*stream).lane + 1u;
  return word;
}

fn nextPhiloxBelow(stream: ptr<function, PhiloxStream>, bound: u32) -> u32 {
  var value = nextPhiloxUint32(stream);
  var low = value * bound;
  if (low < bound) {
    let threshold = (0u - bound) % bound;
    while (low < threshold) {
      value = nextPhiloxUint32(stream);
      low = value * bound;
    }
  }
  return getPhiloxMultiplyHigh(value, bound);
}
`;export{r as n,i as t};