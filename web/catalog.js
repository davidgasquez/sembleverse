// Some file viewers and enterprise settings prohibit blob workers. Keep input
// responsive when indexing on the page by yielding between small batches.
let wake, lastPaint = 0;
function afterPaint() {
  return new Promise(resolve => {
    // Hidden tabs can stop delivering animation frames.
    const timer = setTimeout(finish, 80);
    const frame = requestAnimationFrame(finish);
    function finish() {
      cancelAnimationFrame(frame);
      clearTimeout(timer);
      lastPaint = performance.now();
      resolve();
    }
  });
}

function yieldToPage() {
  if (!document.hidden && performance.now() - lastPaint > 12) return afterPaint();
  if (window.scheduler && window.scheduler.yield) return window.scheduler.yield();
  // A chain of timers is clamped in some browsers. A posted message gives
  // rendering and input a turn without adding a fixed delay to every block.
  if (typeof MessageChannel === 'function') {
    if (!wake) {
      const channel = new MessageChannel();
      const queue = [];
      channel.port1.onmessage = () => queue.shift()();
      wake = resolve => { queue.push(resolve); channel.port2.postMessage(0); };
    }
    return new Promise(wake);
  }
  return new Promise(resolve => setTimeout(resolve, 0));
}

// Each attribute is complete as soon as the parser inserts the element.
// Release processed blocks while the rest of the file is still arriving.
function incomingBlocks(count) {
  const send = [];
  const blocks = Array.from({length:count}, (_,i) => new Promise(resolve => { send[i] = resolve; }));
  const tags = document.getElementsByClassName('records');
  let next = 0;
  const observer = typeof MutationObserver === 'function' && new MutationObserver(collect);
  function collect() {
    const done = document.readyState !== 'loading';
    while (next < count && tags.length) {
      const tag = tags[0];
      tag.remove();
      send[next](tag.getAttribute('value'));
      send[next++] = null;
    }
    if (done || next === count) {
      if (observer) observer.disconnect();
      while (next < count) send[next++](null);
    }
  }
  if (document.readyState === 'loading') {
    if (observer) observer.observe(document.body, {childList:true});
    document.addEventListener('DOMContentLoaded', collect, {once:true});
  }
  collect();
  return blocks;
}

class SearchPartition {
  constructor(url, store, start, end, step) {
    this.store = store;
    this.start = start;
    this.end = end;
    this.step = step;
    if (url) {
      try { this.worker = new Worker(url); }
      catch (_) { /* Restricted file origin. Use the same code locally. */ }
    }
    if (!this.worker) this.local = new TextIndex(store.kinds);
  }

  // At most one request is outstanding per worker. A worker can also fail
  // asynchronously, including after the browser has accepted its blob URL.
  request(data) {
    return new Promise((resolve, reject) => {
      const w = this.worker;
      if (this.failed) return reject(new Error('Worker unavailable'));
      const timer = setTimeout(() => reject(new Error('Worker timeout')), 15000);
      w.onmessage = ({data}) => {
        clearTimeout(timer);
        w.onmessage = null;
        if (data.error) reject(new Error(data.error));
        else resolve(data);
      };
      w.onerror = w.onmessageerror = e => {
        e.preventDefault();
        // A worker can exit between requests. Do not wait for a timeout
        // on the next keystroke if we already know it cannot answer.
        this.failed = true;
        clearTimeout(timer);
        reject(new Error('Worker unavailable'));
      };
      try { w.postMessage(data); }
      catch (err) { clearTimeout(timer); reject(err); }
    });
  }

  async recover(stop) {
    this.worker.terminate();
    this.worker = null;
    this.local = new TextIndex(this.store.kinds);
    // Previously transferred blocks are still usable, even if a worker fails
    // halfway through startup or disappears after the first query.
    for (let i = this.start; i < stop; i += this.step) {
      this.local.add(this.store.blocks[i].bytes);
      await yieldToPage();
    }
  }

  async load(blocks) {
    const store = this.store;
    // Let the browser finish parsing before using the same thread for
    // inflation. Otherwise the stream of ready blocks can delay first paint.
    if (!this.worker && document.readyState === 'loading') {
      await new Promise(resolve => document.addEventListener('DOMContentLoaded', resolve, {once:true}));
    }
    for (let i = this.start; i < this.end; i += this.step) {
      const text = await blocks[i];
      blocks[i] = null;
      if (!text) throw Error('Incomplete link index');
      let block;
      if (this.worker) {
        try {
          block = await this.request({block:text, init:i === this.start ? store.kinds : null});
        } catch (_) {
          await this.recover(i);
        }
      }
      if (!this.worker) {
        await yieldToPage();
        block = this.local.add(await unzip(unarmor(text)));
      }
      store.keep(i, block);
    }
  }

  async search(query) {
    if (this.worker) {
      try { return (await this.request({query})).scores; }
      catch (_) { await this.recover(this.end); }
    }
    return this.local.search(query, yieldToPage);
  }
}

class LinkStore {
  constructor(scene, onProgress) {
    this.length = scene.count;
    this.indexed = 0;
    this.onProgress = onProgress;
    this.kinds = scene.kinds;
    this.stride = scene.blockSize;
    this.blocks = [];
    this.cache = new Array(1024);
    this.ids = new Int32Array(1024).fill(-1);
    this.types = new Uint32Array(this.length);
    this.saves = new Float64Array(this.length);
    this.connections = new Float64Array(this.length);
    this.partitions = [];
  }

  keep(i, {bytes, offsets, types, saves, connections}) {
    const from = i * this.stride;
    if (offsets.length - 1 !== Math.min(this.stride, this.length - from)) {
      throw new Error('Incomplete link data');
    }
    this.blocks[i] = {bytes,offsets};
    this.saves.set(saves, from);
    this.connections.set(connections, from);
    this.types.set(types, from);
    this.indexed += types.length;
    if (this.onProgress) this.onProgress(this.indexed);
  }

  // Avoid cloning and retaining tens of thousands of complete JS objects.
  // Cache a bounded number of decoded rows for map labels and navigation.
  get(i) {
    const slot = i % this.cache.length;
    if (this.ids[slot] !== i) {
      const {bytes,offsets} = this.blocks[Math.floor(i/this.stride)];
      const j = i % this.stride;
      this.cache[slot] = JSON.parse(utf8.decode(bytes.subarray(offsets[j], offsets[j+1] - 2)));
      this.ids[slot] = i;
    }
    return this.cache[slot];
  }

  async open() {
    const total = Math.ceil(this.length/this.stride);
    const blocks = incomingBlocks(total);
    let url;
    if (typeof Worker === 'function') {
      try { url = URL.createObjectURL(new Blob([$('engine').textContent], {type:'text/javascript'})); }
      catch (_) { /* Blob URLs are optional. */ }
    }
    const cores = navigator.hardwareConcurrency || 4;
    const limit = navigator.deviceMemory <= 2 ? 1 : Math.max(1, cores - 1);
    // Speed up the initial scan on larger machines. Keep a smaller pool
    // on phones and leave at least one core available for rendering.
    const cap = cores >= 12 && !(navigator.deviceMemory <= 4) ? 6 : 4;
    const count = url ? Math.min(cap, limit, Math.ceil(this.length/10000)) : 1;
    try {
      // Interleave input blocks so all workers can begin immediately.
      for (let i = 0; i < count; i++) {
        const part = new SearchPartition(url, this, i, total, count);
        this.partitions.push(part);
        if (!i && !part.worker) { part.step = 1; break; }
      }
      await Promise.all(this.partitions.map(p => p.load(blocks)));
    } finally {
      if (url) URL.revokeObjectURL(url);
    }
    return this;
  }

  async search(query) {
    const chunks = await Promise.all(this.partitions.map(p => p.search(query)));
    const scores = new Float32Array(this.length);
    for (let i = 0; i < chunks.length; i++) {
      const chunk = chunks[i];
      let offset = i * this.stride;
      for (let j = 0; j < chunk.length; j += this.stride) {
        scores.set(chunk.subarray(j, j + this.stride), offset);
        offset += chunks.length * this.stride;
      }
    }
    return scores;
  }
}
