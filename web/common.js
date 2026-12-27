'use strict';

function decode(text) {
  if (Uint8Array.fromBase64) return Uint8Array.fromBase64(text);
  // Limit peak memory on older browsers with large snapshots.
  const data = new Uint8Array(Math.ceil(text.length * .75));
  let p = 0;
  for (let i = 0; i < text.length; i += 262144) {
    const chunk = atob(text.slice(i, i + 262144));
    for (let j = 0; j < chunk.length; j++) data[p++] = chunk.charCodeAt(j);
  }
  return data.subarray(0, p);
}

// Inverse of publish.armor. A final short group is padded with digit 84.
// The typed array discards any bytes beyond the original length.
function unarmor(text) {
  const values = new Uint8Array(128);
  for (let i=0; i<85; i++) values[i+33] = i;
  values[118] = 60 - 33; // 'v' stands for '<'
  values[119] = 38 - 33; // 'w' stands for '&'
  values[120] = 34 - 33; // 'x' stands for '"'
  const out = new Uint8Array(Math.floor(text.length * 4/5));
  const s = text + 'uuuu';
  for (let i=0, j=0; i<text.length; i+=5) {
    const n = values[s.charCodeAt(i)] * 52200625 + values[s.charCodeAt(i+1)] * 614125 +
      values[s.charCodeAt(i+2)] * 7225 + values[s.charCodeAt(i+3)] * 85 + values[s.charCodeAt(i+4)];
    out[j++] = n >>> 24;
    out[j++] = n >>> 16;
    out[j++] = n >>> 8;
    out[j++] = n;
  }
  return out;
}

const utf8 = new TextDecoder('utf-8', {fatal:true});
let nativeGzip = typeof DecompressionStream === 'function' && typeof ReadableStream === 'function';

async function unzip(bytes) {
  if (nativeGzip) {
    // WebKit can fail to read Blob.stream() inside a worker on a local file.
    // Send the bytes through a stream directly, without a Blob or a URL.
    try {
      const input = new ReadableStream({start(c) { c.enqueue(bytes); c.close(); }});
      const output = input.pipeThrough(new DecompressionStream('gzip'));
      return new Uint8Array(await new Response(output).arrayBuffer());
    } catch (_) {
      nativeGzip = false;
    }
  }
  return inflate.gunzipSync(bytes);
}

// Older WebViews may reject Unicode property escapes while parsing a script.
// In that case still match the common combining marks produced by NFD.
let diacritics;
try { diacritics = new RegExp('\\p{Diacritic}', 'gu'); }
catch (_) { diacritics = /[\u0300-\u036f]/g; }

function normalized(s) {
  return /[^\x00-\x7f]/.test(s)
    ? s.toLowerCase().normalize('NFD').replace(diacritics, '') : s.toLowerCase();
}

function fold(text) {
  return normalized(text).replace(/\s+/g, ' ').trim();
}

function termsOf(value) {
  return [...new Set(fold(value).split(' ').filter(Boolean))];
}
