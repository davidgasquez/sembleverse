// Colors are indexed by root ID, so a topic keeps its color through zooms,
// sidebar sorting, filtering, and changes of projection.
const palette = [
  '#769CFF', '#FFAF55', '#39D8CC', '#FF707D', '#F6D560', '#C18AFF', '#C1E967',
  '#50C5FF', '#F08DC7', '#FF895F', '#59DCA1', '#E4BA93', '#86E2ED', '#9E97FF',
];

function topicColor(id) {
  return palette[id % palette.length];
}

function context2D(canvas, options) {
  try { return canvas.getContext('2d', options); }
  catch (_) { return null; }
}

// On a continuous projection a topic's arithmetic mean can fall in empty
// space or in another community. Anchor its callout on an actual link in
// the densest 3 × 3 neighborhood of that topic. Cache it across projections.
function representative(m, node, bins) {
  const cell = i => ((m.x[i] >> 10) + 33)*66 + (m.y[i] >> 10) + 33;
  bins.fill(0);
  for (const i of node.members) bins[cell(i)]++;
  let winner, peak = 0, distance = Infinity;
  for (const i of node.members) {
    const c = cell(i);
    const n = bins[c-67]+bins[c-66]+bins[c-65]+bins[c-1]+bins[c]+bins[c+1]+bins[c+65]+bins[c+66]+bins[c+67];
    if (n < peak) continue;
    const d = (m.x[i]-node.x)**2 + (m.y[i]-node.y)**2;
    if (n > peak || d < distance) {
      winner = i;
      peak = n;
      distance = d;
    }
  }
  return winner;
}

function pointRenderer(canvas) {
  // Use 2D on older graphics stacks. Some early WebGL 2 compositors without
  // offscreen support crash on presentation before firing contextlost.
  if (typeof OffscreenCanvas !== 'function') return canvasRenderer(canvas);
  const gl = canvas.getContext('webgl2', {
    alpha:true, antialias:false, depth:false, failIfMajorPerformanceCaveat:true
  });
  if (!gl) return canvasRenderer(canvas);

  const shader = (type, source) => {
    const s = gl.createShader(type);
    gl.shaderSource(s, source);
    gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(s));
    return s;
  };
  const program = gl.createProgram();
  gl.attachShader(program, shader(gl.VERTEX_SHADER, `#version 300 es
    layout(location=0) in vec2 coord;
    layout(location=1) in vec3 rgb;
    layout(location=2) in float weight;
    layout(location=3) in float visible;
    uniform vec4 view;
    uniform float diameter;
    out vec4 tint;
    void main() {
      gl_Position = vec4((coord-view.xy)*view.zw, 0., 1.);
      gl_PointSize = diameter * (.86 + weight*.43);
      vec3 color = mix(rgb, vec3(1.), weight * weight * .44);
      if (visible < .1) color *= .50;
      tint = vec4(color, visible*(.45+weight*.54));
    }`));
  gl.attachShader(program, shader(gl.FRAGMENT_SHADER, `#version 300 es
    precision mediump float;
    in vec4 tint;
    out vec4 fragColor;
    void main() {
      float r = length(gl_PointCoord-.5)*2.;
      float a = 1.-smoothstep(.22,.51,r) + .16*(1.-smoothstep(.30,1.,r));
      fragColor = vec4(tint.rgb, min(1., a * tint.a));
    }`));
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(program));
  gl.useProgram(program);
  gl.enable(gl.BLEND);
  gl.blendFuncSeparate(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
  const view = gl.getUniformLocation(program, 'view');
  const diameter = gl.getUniformLocation(program, 'diameter');
  const points = gl.createBuffer();
  const opacity = gl.createBuffer();
  const elements = gl.createBuffer();
  let activeIds;
  const position = (i, n, stride, offset, type = gl.FLOAT) => {
    gl.enableVertexAttribArray(i);
    gl.vertexAttribPointer(i, n, type, type === gl.UNSIGNED_BYTE, stride, offset);
  };
  gl.bindBuffer(gl.ARRAY_BUFFER, points);
  position(0, 2, 8, 0, gl.SHORT);
  position(1, 3, 8, 4, gl.UNSIGNED_BYTE);
  position(2, 1, 8, 7, gl.UNSIGNED_BYTE);
  gl.bindBuffer(gl.ARRAY_BUFFER, opacity);
  position(3, 1, 1, 0, gl.UNSIGNED_BYTE);
  return {
    kind:'webgl',
    load(m) {
      const buf = new Uint8Array(m.count * 8);
      const xy = new Int16Array(buf.buffer);
      for (let i = 0; i < m.count; i++) {
        xy[i*4] = m.x[i];
        xy[i*4 + 1] = m.y[i];
        const rgb = m.rgb[i];
        buf[i*8 + 4] = rgb >> 16;
        buf[i*8 + 5] = rgb >> 8;
        buf[i*8 + 6] = rgb;
        buf[i*8 + 7] = Math.round(m.weight[i]*255);
      }
      activeIds = null;
      gl.bindBuffer(gl.ARRAY_BUFFER, points);
      gl.bufferData(gl.ARRAY_BUFFER, buf, gl.STATIC_DRAW);
    },
    opacity(mask) {
      gl.bindBuffer(gl.ARRAY_BUFFER, opacity);
      gl.bufferData(gl.ARRAY_BUFFER, mask, gl.DYNAMIC_DRAW);
    },
    draw(m) {
      gl.viewport(0, 0, canvas.width, canvas.height);
      gl.clear(gl.COLOR_BUFFER_BIT);
      gl.uniform4f(view, m.cx, m.cy, 2 * m.scale / m.w, -2 * m.scale / m.h);
      gl.uniform1f(diameter, m.diameter * m.dpr * 2.45);
      const ids = m.inView();
      if (ids === m.all) {
        gl.drawArrays(gl.POINTS, 0, m.count);
      } else {
        if (ids !== activeIds) {
          gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, elements);
          gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, ids, gl.DYNAMIC_DRAW);
          activeIds = ids;
        }
        gl.drawElements(gl.POINTS, ids.length, gl.UNSIGNED_INT, 0);
      }
    },
  };
}

// When GPU drawing is unavailable, rasterize dense views into one ImageData
// buffer. A path with tens of thousands of arcs can take several frames to
// tessellate. A precomputed, subpixel dot kernel gives the same soft edge as
// the shader, independent of how each engine handles large Canvas paths.
function canvasRenderer(canvas) {
  const g = context2D(canvas, {alpha:false});
  if (!g) return {kind:'labels', load() {}, opacity() {}, draw() {}};
  const pad = 12;
  let image, pixels, tints, kernels, lastSize;
  let overview, refineTimer, refine = false;
  const little = new Uint8Array(new Uint32Array([1]).buffer)[0] === 1;
  const background = little ? 0xff100b09 : 0x090b10ff;

  function invalidate() {
    overview = null;
    clearTimeout(refineTimer);
    refine = false;
  }

  function makeKernel(size, stride) {
    const smooth = (a,b,x) => {
      const t = Math.max(0, Math.min(1, (x-a)/(b-a)));
      return t*t*(3-2*t);
    };
    const tables = [];
    // Five brightness levels, with four subpixel positions on each axis.
    for (let k = 0; k < 80; k++) {
      const weight = (k>>4) / 4;
      const r = Math.min(pad-1, size * 1.225 * (.86 + weight*.43));
      const d = Math.ceil(r);
      const alpha = (.45 + weight*.54);
      const kernel = [];
      for (let y = -d; y <= d; y++) {
        for (let x = -d; x <= d; x++) {
          const dist = Math.hypot(x+.375-(k&3)/4, y+.375-((k>>2)&3)/4) / r;
          const a = 1 - smooth(.22,.51,dist) + .16*(1-smooth(.3,1,dist));
          const opacity = Math.round(Math.min(1,a*alpha)*256);
          if (opacity > 1) kernel.push(y*stride + x, opacity);
        }
      }
      tables.push(new Int32Array(kernel));
    }
    return tables;
  }

  return {
    kind:'canvas',
    load(m) {
      invalidate();
      tints = new Uint32Array(m.count);
      for (let i=0; i<m.count; i++) {
        const c = m.rgb[i], w = m.weight[i]**2 * .44;
        const tint = channel => Math.round(channel + (255-channel)*w);
        const r = tint(c >> 16), green = tint((c >> 8)&255), b = tint(c&255);
        tints[i] = little ? r | green<<8 | b<<16 : b<<8 | green<<16 | r<<24;
      }
    },
    opacity:invalidate,
    draw(m) {
      const w = canvas.width, h = canvas.height;
      const scale = m.scale * m.dotDpr, size = m.diameter * m.dotDpr;
      const dx = w/2 - m.cx*scale, dy = h/2 - m.cy*scale;
      const start = performance.now();
      clearTimeout(refineTimer);
      if (overview && (w !== overview.width || h !== overview.height)) invalidate();
      // On slower CPUs a full overview can exceed the frame budget. Reuse
      // the complete point layer during motion, then sharpen once at rest.
      // Labels, picking, highlights and the camera always use live coordinates.
      if (overview && !refine && m.zoom <= 2.2) {
        const ratio = scale / overview.scale;
        g.fillStyle = '#090b10';
        g.fillRect(0,0,w,h);
        g.drawImage(overview, dx-w*ratio/2, dy-h*ratio/2, w*ratio, h*ratio);
        if (ratio !== 1 || m.cx || m.cy) {
          refineTimer = setTimeout(() => { refine = true; m.schedule(); }, 95);
        }
        return;
      }
      refine = false;
      const ids = m.inView();
      // Sparse, zoomed-in views are faster as regular antialiased circles.
      if (ids.length < 2600 || size > 7) {
        g.globalAlpha = 1;
        g.fillStyle = '#090b10';
        g.fillRect(0,0,w,h);
        for (let j = 0; j < ids.length; j++) {
          const i = ids[j];
          const x = m.x[i]*scale + dx, y = m.y[i]*scale + dy;
          const r = size*(.41 + m.weight[i]*.21);
          if (x < -r || x > w+r || y < -r || y > h+r) continue;
          g.globalAlpha = (.45 + m.weight[i]*.54) * m.mask[i] / 255;
          g.fillStyle = m.colors[i];
          g.beginPath();
          g.arc(x, y, r, 0, Math.PI*2);
          g.fill();
        }
        g.globalAlpha = 1;
        return;
      }

      const stride = w + pad*2;
      if (!image || image.width !== stride || image.height !== h + pad*2) {
        image = g.createImageData(stride,h+pad*2);
        pixels = new Uint32Array(image.data.buffer);
        lastSize = 0;
      }
      const step = Math.max(.85, Math.round(size*8)/8);
      if (lastSize !== step) {
        kernels = makeKernel(step,stride);
        lastSize = step;
      }
      pixels.fill(background);
      const opaque = little ? 0xff000000 : 255;
      const rb = 0xff00ff, ga = 0xff00ff00;
      for (let j = 0; j < ids.length; j++) {
        const i = ids[j], x = m.x[i]*scale + dx, y = m.y[i]*scale + dy;
        if (x < 0 || x >= w || y < 0 || y >= h) continue;
        const base = ((y|0)+pad)*stride + (x|0)+pad;
        const kernel = kernels[(Math.round(m.weight[i]*4)<<4) + ((y*4&3)<<2) + (x*4&3)];
        const c = tints[i], mask = m.mask[i]+1;
        const c1 = c&rb, c2 = (c>>>8)&rb;
        for (let k = 0; k < kernel.length; k += 2) {
          const p = base + kernel[k], a = (kernel[k+1]*mask)>>8;
          const d = pixels[p], b = 256-a;
          pixels[p] = opaque | (((c1*a+(d&rb)*b)>>>8)&rb) |
            ((c2*a+((d>>>8)&rb)*b)&ga);
        }
      }
      g.putImageData(image,-pad,-pad);
      if (!overview && m.zoom === 1 && !m.cx && !m.cy && performance.now()-start > 12) {
        const copy = document.createElement('canvas');
        copy.width = w;
        copy.height = h;
        const buffer = context2D(copy, {alpha:false});
        if (buffer) {
          buffer.putImageData(image,-pad,-pad);
          copy.scale = scale;
          overview = copy;
        }
      }
    },
  };
}

class LinkMap {
  constructor(scene, actions) {
    this.actions = actions;
    this.canvas = $('stars');
    this.layer = $('overlay');
    this.g = context2D(this.layer);
    this.slowFrames = 0;
    try {
      this.renderer = actions.canvasOnly ? canvasRenderer(this.canvas) : pointRenderer(this.canvas);
    } catch (_) {
      // A shader can fail even after getContext succeeds. A canvas that has
      // already been bound to WebGL cannot be rebound to a 2D context.
      this.useCanvas();
    }
    if (this.renderer.kind === 'webgl') {
      this.canvas.addEventListener('webglcontextlost', e => {
        e.preventDefault();
        if (e.target === this.canvas) this.useCanvas();
      });
    }
    document.body.dataset.renderer = this.renderer.kind;
    this.count = scene.count;
    this.nodes = scene.nodes;
    this.depth = this.nodes[this.nodes.length - 1].level;
    // Read the byte planes explicitly, independent of host byte order.
    const planes = decode(scene.points);
    if (planes.length !== this.count*12) throw Error('Incomplete map coordinates');
    this.geo = new Int16Array(this.count * 6);
    for (let j = 0; j < 6; j++) {
      const lo = j*2*this.count, hi = lo + this.count;
      for (let i=0; i<this.count; i++) this.geo[6*i+j] = planes[lo+i] | (planes[hi+i]<<8);
    }
    this.nodes.forEach(node => {
      node.children = [];
      node.members = new Uint32Array(node.count);
      node.length = 0;
      node.root = node.parent === -1 ? node.id : this.nodes[node.parent].root;
      if (node.parent >= 0) this.nodes[node.parent].children.push(node);
      node.color = topicColor(node.root);
      node.hits = node.count;
      node.rgb = parseInt(node.color.slice(1),16);
    });
    this.levels = Array.from({length: this.depth + 1}, (_, depth) =>
      this.nodes.filter(n => n.level === depth).sort((a, b) => b.count - a.count));
    // Keep the index key on the map and in the list, even after filtering.
    this.levels[0].forEach((n, i) => { n.number = i + 1; });
    this.leaf = new Uint16Array(this.count);
    this.weight = new Float32Array(this.count);
    this.colors = [];
    this.rgb = new Uint32Array(this.count);
    this.priority = new Uint8Array(this.count);
    for (const n of this.levels[this.depth]) {
      for (const i of n.examples) this.priority[i] = 1;
    }
    this.all = new Uint32Array(this.count);
    this.visible = this.unfiltered = new Uint8Array(this.count).fill(1);
    this.mask = new Uint8Array(this.count);
    this.x = new Int16Array(this.count);
    this.y = new Int16Array(this.count);
    for (let i = 0; i < this.count; i++) {
      this.all[i] = i;
      const id = this.geo[6*i + 4] & 65535;
      this.leaf[i] = id;
      this.weight[i] = Math.min(1, this.geo[6*i+5] / 180 + ((i*997) % 739)/2200);
      this.colors.push(this.nodes[id].color);
      this.rgb[i] = this.nodes[id].rgb;
      for (let j = id; j !== -1; j = this.nodes[j].parent) {
        const node = this.nodes[j];
        node.members[node.length++] = i;
      }
    }
    this.names = new Map();
    this.labelWidths = new Map();
    this.leaders = [];
    this.fontFamily = getComputedStyle($('mapNames')).fontFamily;
    this.cellStart = new Uint32Array(65537);
    this.order = new Uint32Array(this.count);
    this.viewIds = new Uint32Array(this.count);
    this.showNames = true;
    this.topic = this.selected = this.hover = this.highlight = -1;
    this.related = [];
    this.zoom = 1;
    this.cx = this.cy = 0;
    this.anim = this.frame = 0;
    this.motionPreference = matchMedia('(prefers-reduced-motion: reduce)');
    this.project(0);
    this.events();
    this.resize();
    if (typeof ResizeObserver === 'function') {
      this.observer = new ResizeObserver(() => this.resize());
      this.observer.observe($('stage'));
    } else {
      window.addEventListener('resize', () => this.resize());
    }
  }

  useCanvas() {
    const next = this.canvas.cloneNode(false);
    this.canvas.replaceWith(next);
    this.canvas = next;
    this.renderer = canvasRenderer(next);
    document.body.dataset.renderer = this.renderer.kind;
    if (this.w) {
      this.renderer.load(this);
      this.resize();
    }
  }

  project(layout) {
    this.layout = layout;
    this.rotated = this.portrait && layout === 0;
    // Counting sort by a 256 × 256 grid. Any vertical run of cells is one
    // contiguous range. Both picking and deep zoom use the same compact index.
    const bins = this.cellStart;
    bins.fill(0);
    this.viewport = null;
    for (let i = 0; i < this.count; i++) {
      const x = this.geo[6*i + 2*layout];
      const y = this.geo[6*i + 2*layout + 1];
      this.x[i] = this.rotated ? -y : x;
      this.y[i] = this.rotated ? x : y;
      const key = ((this.x[i] >> 8) + 128)*256 + (this.y[i] >> 8) + 128;
      this.viewIds[i] = key;
      bins[key+1]++;
    }
    for (let j = 1; j < bins.length; j++) bins[j] += bins[j-1];
    const next = bins.slice();
    for (let i = 0; i < this.count; i++) this.order[next[this.viewIds[i]]++] = i;
    for (const n of this.nodes) {
      n.box = this.bounds(n.members);
      n.x = n.box.meanX;
      n.y = n.box.meanY;
    }
    if (layout && this.levels[0].length <= 24) {
      const bins = new Uint32Array(66*66);
      for (const n of this.levels[0]) {
        if (n.peak === undefined) n.peak = representative(this, n, bins);
      }
    }
    this.whole = this.bounds(null);
    this.renderer.load(this);
    this.refreshMask();
    if (this.w) {
      this.resize();
      this.fit(false);
    }
  }

  bounds(members) {
    let l = Infinity, t = Infinity, r = -Infinity, b = -Infinity, sumX = 0, sumY = 0;
    const length = members ? members.length : this.count;
    for (let j = 0; j < length; j++) {
      const i = members ? members[j] : j;
      sumX += this.x[i]; sumY += this.y[i];
      l = Math.min(l, this.x[i]); r = Math.max(r, this.x[i]);
      t = Math.min(t, this.y[i]); b = Math.max(b, this.y[i]);
    }
    return {x:(l+r)/2, y:(t+b)/2, w:r-l, h:b-t, meanX:sumX/length, meanY:sumY/length};
  }

  get portrait() {
    return this.canvas.clientWidth < this.canvas.clientHeight * .85;
  }

  resize() {
    if (!this.layout && this.rotated !== this.portrait) {
      // Rotate the user's current location with the atlas when the screen
      // turns or the sidebar changes the shape of the map.
      const {cx, cy, zoom} = this;
      this.project(this.layout);
      this.move(this.rotated ? -cy : cy, this.rotated ? cx : -cx, zoom, false);
      return;
    }
    this.w = Math.max(1, this.canvas.clientWidth);
    this.h = Math.max(1, this.canvas.clientHeight);
    // Cap backing buffers on high-DPI phones and large external displays.
    this.dpr = Math.min(2.5, window.devicePixelRatio || 1,
      Math.sqrt(5500000 / (this.w*this.h)), 8192 / Math.max(this.w, this.h));
    // Spend the full resolution on labels and selection rings. CPU work
    // for the point cloud grows quadratically with device pixel ratio.
    this.dotDpr = this.renderer.kind === 'webgl' ? this.dpr :
      Math.min(this.dpr, 1.65, Math.sqrt(1800000 / (this.w*this.h)));
    for (const c of [this.canvas, this.layer]) {
      const ratio = c === this.canvas ? this.dotDpr : this.dpr;
      const width = Math.max(1, Math.round(this.w * ratio));
      const height = Math.max(1, Math.round(this.h * ratio));
      if (c.width !== width) c.width = width;
      if (c.height !== height) c.height = height;
    }
    if (this.g) this.g.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    this.base = this.fitScale(this.whole, false);
    this.schedule();
  }

  fitScale(box, inner) {
    const padX = Math.min(this.w * .13, inner ? 108 : this.w < 640 ? 32 : 86);
    const padY = Math.min(this.h * .32, inner ? 172 : 138);
    return Math.max(.0001, Math.min(
      (this.w - padX) / Math.max(1, box.w), (this.h - padY) / Math.max(1, box.h),
    ));
  }

  setState(topic, selected, related, visible, matches) {
    const dirty = this.visible !== visible || this.highlight >= 0 ||
      (visible !== this.unfiltered && (this.selected !== selected || this.related !== related));
    this.matches = matches;
    this.topic = topic;
    this.selected = selected;
    this.related = related;
    this.visible = visible;
    if (this.highlight >= 0) this.highlightLabel(-1);
    this.highlight = -1;
    this.setHover(-1);
    if (dirty) this.refreshMask();
    else this.schedule();
  }

  refreshMask() {
    const alpha = this.highlight < 0 ? 255 : 61;
    if (this.visible === this.unfiltered) this.mask.fill(alpha);
    else for (let i = 0; i < this.count; i++) this.mask[i] = this.visible[i] ? alpha : 32;
    if (this.highlight >= 0) {
      for (const i of this.nodes[this.highlight].members) if (this.visible[i]) this.mask[i] = 255;
    }
    if (this.selected >= 0) {
      for (const i of this.related) this.mask[i] = 255;
      this.mask[this.selected] = 255;
    }
    this.renderer.opacity(this.mask);
    this.schedule();
  }

  emphasize(id) {
    if (id === this.highlight) return;
    this.highlightLabel(id);
    this.highlight = id;
    this.refreshMask();
  }

  highlightLabel(id) {
    const old = this.names.get('g' + this.highlight), next = this.names.get('g' + id);
    if (old) old.classList.remove('is-linked');
    if (next) next.classList.add('is-linked');
    $('mapNames').classList.toggle('highlighting', id >= 0);
    this.actions.highlight(id);
  }

  get scale() { return this.base * this.zoom; }
  get diameter() {
    const density = Math.max(.8, Math.min(1.3, Math.sqrt(this.w * this.h / 660000)));
    const sparse = Math.min(2.6, Math.pow(96000 / this.count, .24));
    return Math.min(11, (this.layout ? .98 : 1.22) * density * sparse * Math.pow(this.zoom, .5));
  }
  sx(i) { return this.w / 2 + (this.x[i] - this.cx) * this.scale; }
  sy(i) { return this.h / 2 + (this.y[i] - this.cy) * this.scale; }

  fit(animate = true) {
    if (this.selected >= 0) return this.locate(this.selected, animate);
    if (this.matches && this.matches.length) return this.fitLinks(this.matches, animate);
    const box = this.topic < 0 ? this.whole : this.nodes[this.topic].box;
    const level = this.topic < 0 ? 1 : this.fitScale(box, true) / this.base;
    this.move(box.x, box.y, level, animate);
  }

  locate(i, animate = true) {
    const node = this.nodes[this.leaf[i]];
    const z = Math.max(2.5, Math.min(13, .78 * this.fitScale(node.box, true) / this.base));
    this.move(this.x[i], this.y[i], z, animate);
  }

  fitRelated() {
    if (this.selected < 0) return;
    this.fitLinks([this.selected, ...this.related]);
  }

  fitLinks(ids, animate = true) {
    if (ids.length === 1) return this.locate(ids[0], animate);
    const box = this.bounds(ids);
    // Keep the bottom row of dots clear of the mobile drawer handle.
    const offset = narrow.matches ? Math.min(28, this.h*.06) : 0;
    const scale = Math.min(this.fitScale(box,true), (this.h-2*offset-Math.min(this.h*.40,166))/Math.max(1,box.h));
    const zoom = Math.max(.42, Math.min(45,scale/this.base));
    this.move(box.x,box.y + offset/(this.base*zoom),zoom,animate);
  }

  move(x, y, z, animate = true) {
    cancelAnimationFrame(this.anim);
    this.setHover(-1);
    z = Math.min(100, Math.max(.42, z));
    const a = this.cx, b = this.cy, c = this.zoom;
    const start = performance.now();
    const instant = !animate || this.motionPreference.matches || this.byKey;
    const tick = time => {
      const t = instant ? 1 : Math.max(0, Math.min(1, (time-start)/240));
      const k = 1 - (1-t)**3;
      this.cx = a + k*(x-a);
      this.cy = b + k*(y-b);
      this.zoom = c * (z/c)**k;
      this.schedule();
      if (t < 1) this.anim = requestAnimationFrame(tick);
    };
    tick(start);
  }

  zoomAt(factor, x = this.w/2, y = this.h/2) {
    cancelAnimationFrame(this.anim);
    this.setHover(-1);
    const prev = this.scale;
    this.zoom = Math.max(.42, Math.min(100, this.zoom * factor));
    this.cx += (x - this.w/2) * (1/prev - 1/this.scale);
    this.cy += (y - this.h/2) * (1/prev - 1/this.scale);
    this.constrain();
    this.schedule();
  }

  constrain() {
    this.cx = Math.max(-this.whole.w*.53, Math.min(this.whole.w*.53, this.cx));
    this.cy = Math.max(-this.whole.h*.53, Math.min(this.whole.h*.53, this.cy));
  }

  // Overfetch a small margin so a short pan reuses the same GPU index buffer.
  inView() {
    if (this.zoom < 2.2 || this.count < 1500) return this.all;
    const rx = (this.w/2 + 20) / this.scale;
    const ry = (this.h/2 + 20) / this.scale;
    const l = this.cx-rx, r = this.cx+rx, t = this.cy-ry, b = this.cy+ry;
    const v = this.viewport;
    if (v && v.l <= l && v.r >= r && v.t <= t && v.b >= b && v.scale*1.6 >= this.scale) {
      return v.ids;
    }
    const left = Math.max(0, ((l - rx*.25)>>8) + 128);
    const right = Math.min(255, ((r + rx*.25)>>8) + 128);
    const top = Math.max(0, ((t - ry*.25)>>8) + 128);
    const bottom = Math.min(255, ((b + ry*.25)>>8) + 128);
    let count = 0;
    for (let col = left*256; col <= right*256; col += 256) {
      const start = this.cellStart[col+top], end = this.cellStart[col+bottom+1];
      this.viewIds.set(this.order.subarray(start, end), count);
      count += end - start;
    }
    this.viewport = {l:(left-128)*256, r:(right-127)*256,
      t:(top-128)*256, b:(bottom-127)*256,
      scale:this.scale, ids:this.viewIds.subarray(0,count)};
    return this.viewport.ids;
  }

  pick(px, py, tolerance) {
    const x = this.cx + (px-this.w/2)/this.scale, y = this.cy + (py-this.h/2)/this.scale;
    const r = (tolerance + this.diameter/2)/this.scale;
    let best = -1, distance = r*r;
    const left = Math.max(0, ((x-r)>>8)+128), right = Math.min(255, ((x+r)>>8)+128);
    const top = Math.max(0, ((y-r)>>8)+128), bottom = Math.min(255, ((y+r)>>8)+128);
    for (let col = left*256; col <= right*256; col += 256) {
      const end = this.cellStart[col+bottom+1];
      for (let j = this.cellStart[col+top]; j < end; j++) {
        const i = this.order[j];
        if (!this.visible[i] && this.mask[i] !== 255) continue;
        const d = (this.x[i] - x)**2 + (this.y[i] - y)**2;
        if (d < distance) { best = i; distance = d; }
      }
    }
    return best;
  }

  pointLabels(top, bottom) {
    // At most one candidate per screen cell. Score only visible dots, keeping
    // representative links and popular entries ahead of crowded neighbors.
    const cols = Math.ceil(this.w/105);
    const best = new Int32Array(cols * Math.ceil(this.h/44)).fill(-1);
    const ids = this.inView();
    for (let j = 0; j < ids.length; j++) {
      const i = ids[j];
      if (!this.visible[i]) continue;
      const x = this.sx(i), y = this.sy(i);
      if (x < 0 || y < top-12 || x >= this.w || y > bottom+12) continue;
      const cell = Math.floor(y/44)*cols + Math.floor(x/105);
      const old = best[cell];
      if (old < 0 || this.priority[i] + this.weight[i] > this.priority[old] + this.weight[old]) {
        best[cell] = i;
      }
    }
    return best.filter(i => i >= 0).sort((a,b) =>
      this.priority[b] - this.priority[a] || this.weight[b] - this.weight[a]);
  }

  setHover(i) {
    if (this.hover === i) return;
    this.hover = i;
    this.canvas.style.cursor = i < 0 ? 'grab' : 'pointer';
    this.actions.hover(i, this);
    this.drawOverlay();
  }

  schedule() {
    if (!this.frame) this.frame = requestAnimationFrame(() => {
      this.frame = 0;
      // A software GL implementation can block the main thread for an
      // entire frame per draw call. Use actual draw cost, not the user agent
      // or display refresh rate. Keep all points and the current camera.
      if (this.slowFrames >= 2 && this.renderer.kind === 'webgl') this.useCanvas();
      const before = performance.now();
      this.renderer.draw(this);
      // Allow 6 ms for the full overview. At 60 Hz that leaves about 10 ms
      // for input, label placement, painting and compositing. A blocking
      // 1× draw only gets slower as the dots grow during a zoom.
      this.slowFrames = this.renderer.kind === 'webgl' && this.zoom < 2.2 &&
        performance.now() - before > 6 ? this.slowFrames + 1 : 0;
      // Check slow initialization once more before the first gesture. Shader
      // compilation alone can make one frame expensive on a fast GPU.
      if (this.slowFrames) this.schedule();
      this.drawNames();
      this.drawOverlay();
      const status = Math.round(this.zoom*100) + '%';
      if ($('zoom').textContent !== status) $('zoom').textContent = status;
    });
  }

  drawOverlay() {
    const g = this.g;
    if (!g) return;
    const active = this.leaders.length || this.hover >= 0 || this.selected >= 0 ||
      (this.matches && this.matches.length > 0 && this.matches.length <= 500);
    if (!active && !this.overlayActive) return;
    this.overlayActive = active;
    g.clearRect(0, 0, this.w, this.h);
    const ring = (i, r, color) => {
      const x = this.sx(i), y = this.sy(i);
      g.beginPath(); g.arc(x,y,r,0,Math.PI*2);
      g.strokeStyle = '#090b11'; g.lineWidth = 4; g.stroke();
      g.strokeStyle = color; g.lineWidth = 1.7; g.stroke();
      g.beginPath(); g.arc(x,y,r*.54,0,Math.PI*2);
      g.fillStyle = this.colors[i]; g.fill();
    };
    for (const a of this.leaders) {
      const active = a.point ? this.hover === a.index : this.highlight === a.id;
      g.beginPath();
      g.moveTo(a.x, a.y);
      if (a.compact) {
        g.lineTo(a.track,a.y);
        g.lineTo(a.track,a.turn);
      } else g.lineTo(a.x + (a.toX-a.x)*.18, a.y);
      g.lineTo(a.toX, a.toY);
      g.strokeStyle = '#090b10';
      g.lineWidth = 2.8;
      g.stroke();
      g.globalAlpha = active ? 1 : a.point ? .65 : this.highlight < 0 ? .8 : .25;
      g.strokeStyle = a.color;
      g.lineWidth = active ? 2 : 1;
      g.stroke();
      g.globalAlpha = 1;
      if (!a.point && this.layout) ring(a.index, active ? 6.5 : 4, a.color);
    }
    if (this.matches && this.matches.length <= 500 && this.selected < 0) {
      for (const i of this.matches) {
        const x = this.sx(i), y = this.sy(i);
        if (x<0 || y<0 || x>this.w || y>this.h) continue;
        g.beginPath();
        g.arc(x, y, Math.max(2.4, this.diameter*.7), 0, Math.PI*2);
        g.fillStyle = this.colors[i];
        g.fill();
      }
    }
    if (this.selected >= 0) {
      const x = this.sx(this.selected), y = this.sy(this.selected);
      for (const other of this.related) {
        g.beginPath(); g.moveTo(x,y); g.lineTo(this.sx(other), this.sy(other));
        g.strokeStyle = 'rgba(242,246,255,.55)'; g.lineWidth = 1; g.stroke();
        ring(other, 4.5, this.colors[other]);
      }
      ring(this.selected, 9.5, '#fff');
    }
    if (this.hover >= 0) ring(this.hover, 6 + this.diameter/3, '#fff');
  }

  packAtlas(items, top, bottom) {
    // Sweep down the map in anchor order. Tall phone screens usually have
    // enough vertical room to keep all titles centered over their dots.
    const spacing = narrow.matches ? 35 : 40;
    const inset = this.w < 360 ? 5 : 8;
    const limit = this.w - 2*inset;
    items.sort((a,b) => a.toY-b.toY);
    for (const a of items) {
      a.w = Math.min(limit, this.measure('g'+a.id,this.nodes[a.id].label,true,false));
      a.x = Math.min(this.w-inset-a.w/2,Math.max(inset+a.w/2,a.toX));
      a.y = a.toY;
    }
    const minY = top+16, maxY = bottom-16;
    for (let k=0; k<16; k++) {
      let moved = false;
      for (let i=0; i<items.length; i++) {
        const a = items[i];
        for (let j=i+1; j<items.length; j++) {
          const b = items[j];
          const dy = spacing + a.y-b.y;
          if (dy < .2) continue;
          const dx = (a.w+b.w)/2 + 5 - Math.abs(a.x-b.x);
          if (dx < .2) continue;
          if (dx < dy * 1.65 && a.w+b.w+5 <= limit) {
            const l = a.x < b.x ? a : b, r = l === a ? b : a;
            const room = this.w-inset-r.x-r.w/2;
            const left = Math.min(Math.max(dx/2,dx-room),l.x-l.w/2-inset);
            l.x -= left;
            r.x += dx-left;
          } else {
            const shift = Math.min(Math.max(dy/2,b.y+dy-maxY),a.y-minY);
            a.y -= shift;
            b.y = Math.min(maxY,b.y+dy-shift);
          }
          moved = true;
        }
      }
      if (!moved) break;
    }
    if (items.some((a,i) => Math.abs(a.y-a.toY)>61 || items.slice(i+1).some(b =>
        Math.abs(b.y-a.y) < spacing-3 && Math.abs(a.x-b.x) < (a.w+b.w)/2+3))) return;
    return new Map(items.map(a => [a.id,a]));
  }

  measure(key, label, base, point) {
    const mobile = narrow.matches;
    const widthKey = (mobile ? 's' : 'l') + key;
    let measured = this.labelWidths.get(widthKey);
    if (!measured) {
      measured = Math.ceil((this.g ? this.g.measureText(label).width : label.length*8) +
        (base ? (mobile ? 36 : 47) : point ? 20 : 32));
      if (this.labelWidths.size > 4096) this.labelWidths.clear();
      this.labelWidths.set(widthKey, measured);
    }
    return measured;
  }

  // Place callouts in vertical order to keep the middle of the projection
  // legible. Merge colliding runs and center each one on its anchors.
  overviewLabels(top, bottom) {
    const nodes = this.levels[0];
    const compact = this.w < 780;
    if (!this.g || (!compact && !this.layout) || this.visible !== this.unfiltered || this.zoom > 1.32 ||
        nodes.length > 24 || this.topic >= 0 || this.selected >= 0) return null;
    const entries = nodes.filter(n => n.hits).map(n => ({
      id:n.id, color:n.color, index:n.peak,
      toX:this.layout ? this.sx(n.peak) : this.w/2 + (n.x-this.cx)*this.scale,
      toY:this.layout ? this.sy(n.peak) : this.h/2 + (n.y-this.cy)*this.scale,
    })).sort((a,b) => a.toX-b.toX);
    if (!entries.length || entries.some(e => e.toX<32 || e.toX>this.w-32 ||
        e.toY<top-12 || e.toY>bottom+12)) return null;
    if (!this.layout) {
      // Keep centered labels close to their original clusters. On a
      // phone, resolve small vertical conflicts before resorting to columns.
      const bounds = this.packAtlas(entries.map(e => ({...e})),top,bottom);
      if (bounds) return bounds;
    }
    const half = Math.ceil(entries.length/2);
    const step = Math.min(compact ? 39 : 49, (bottom-top-32)/Math.max(1,half-1));
    // On a very short screen interleave two columns of keys at the edges.
    // That keeps all subjects reachable without covering the projection.
    const stagger = step < 32;
    if (step < 15.5 || (stagger && this.w < 410)) return null;
    const keysOnly = step < 36 || this.w < 340 || (compact && this.layout && (this.w < 370 || bottom-top < 450));
    const margin = keysOnly ? 12 : Math.min(this.w*.22, Math.max(23, this.w/2 - this.whole.w*this.scale*.36 - 208));
    const positions = new Map();
    for (const [side, column] of [entries.slice(0, half),entries.slice(half)].entries()) {
      column.sort((a,b) => a.toY-b.toY);
      const runs = [];
      for (let i=0; i<column.length; i++) {
        const run = {sum:column[i].toY - step*i, count:1};
        while (runs.length) {
          const last = runs[runs.length-1];
          if (last.sum/last.count <= run.sum/run.count) break;
          runs.pop();
          run.sum += last.sum;
          run.count += last.count;
        }
        runs.push(run);
      }
      let i = 0;
      for (const run of runs) {
        const start = Math.max(top+16, Math.min(run.sum/run.count,bottom-16 - (column.length-1)*step));
        for (let j=0; j<run.count; j++,i++) {
          const e = column[i];
          e.y = start + i*step;
          e.left = !side;
          e.edge = !side ? margin : this.w-margin;
          if (keysOnly) {
            e.keysOnly = true;
            if (stagger && i%2) e.edge += (side?-1:1)*44;
          }
          else if (compact && this.layout) {
            e.compact = true;
            const rank = Math.min(i,column.length-1-i);
            const isTop = i < column.length/2;
            e.y = isTop ? top+18+rank*step : bottom-18-rank*step;
            e.edge = !side ? 7 : this.w-7;
            e.track = this.w/2 + (side?1:-1) * (3+rank*5);
            e.turn = isTop ? top+34+(Math.ceil(column.length/2)-1)*step :
              bottom-34-(Math.floor(column.length/2)-1)*step;
          }
          positions.set(e.id,e);
        }
      }
    }
    if (compact) {
      for (const e of entries) {
        e.paired = this.layout || entries.some(o => o.left !== e.left && Math.abs(e.y - o.y) < 38);
      }
    }
    return positions;
  }

  drawNames() {
    const live = new Set(), occupied = [];
    this.leaders.length = 0;
    const mobile = narrow.matches;
    const top = mobile ? 65 : 70;
    const bottom = this.h - (mobile ? ($('sheet').hidden ? 64 : 117) : 70);
    const z = this.zoom * Math.max(.55, Math.min(1.25, this.w / 970, this.h / 690));
    const focused = this.topic < 0 ? -1 : this.nodes[this.topic].level;
    let depth = z < 1.88 ? 0 : z < 4.9 ? 1 : 2;
    if (focused >= 0 && this.zoom > 1.15) depth = Math.max(depth, focused + 1);
    const level = Math.min(depth, this.depth);
    const showPoints = z >= 12 || focused === this.depth;
    if (this.g) this.g.font = (mobile ? '600 11.5px' : !level ? '600 14px' : '550 12px') +
        ' ' + this.fontFamily;
    const callouts = this.showNames && !level && !showPoints && this.overviewLabels(top,bottom);
    const max = showPoints
      ? Math.min(36, Math.max(6, Math.floor(this.w*this.h/51000)))
      : Math.min(60, Math.max(14, Math.floor(this.w*this.h/21500)));
    const place = (id, x, y, label, color, point) => {
      if (live.size >= max || x < -5 || y < top-12 || x > this.w+5 || y > bottom+12) return;
      const key = (point ? 'p' : 'g') + id;
      if (live.has(key)) return;
      const base = !point && !level;
      const primary = point && this.selected === id;
      const limit = Math.min(this.w-20, primary ? 280 : point ? 224 : base && !mobile ? 320 : 246);
      const leader = !point && callouts && callouts.get(id);
      const measured = this.measure(key,label,base,point);
      const maxWidth = leader && leader.keysOnly ? 32 :
        leader && leader.paired ? Math.min(limit,this.w/2-(leader.compact ? 27 : 10)) :
        leader && this.layout ? Math.min(242,limit) : limit;
      const width = Math.min(maxWidth, primary ? measured + 12 : measured);
      const height = base ? (mobile ? 27 : 31) : primary ? 31 : 28;
      const anchor = x;
      x = Math.min(this.w-width/2-7, Math.max(width/2+7, x));
      let found;
      const pad = point && this.selected < 0 ? 13 : 4;
      if (leader && !this.layout && !leader.keysOnly) {
        if (leader.w) x = leader.x;
        else if (leader.paired) {
          x = leader.left ? Math.min(x,this.w/2-4-width/2) : Math.max(x,this.w/2+4+width/2);
        }
        found = {x:x-width/2, y:leader.y-height/2, w:width, h:height};
      } else if (leader) {
        const start = leader.left ? leader.edge : leader.edge-width;
        leader.x = leader.left ? start+width+1 : start-1;
        found = {x:start, y:leader.y-height/2, w:width, h:height};
        this.leaders.push(leader);
      } else {
        const left = x-width/2, center = y-height/2;
        const maxShift = base ? Math.min(54,this.w*.13) : 0;
        const check = (sx,sy) => {
          if (sy < top-5 || sy+height > bottom+5) return;
          const p = {x:sx, y:sy, w:width, h:height};
          if (occupied.some(q => q.x+q.w+pad > p.x && q.x < p.x+p.w+pad &&
              q.y+q.h+pad > p.y && q.y < p.y+p.h+pad)) return;
          return p;
        };
        // Top-level labels can slide sideways a little on phone screens.
        // Prefer a small shift to stacking or dropping an entire subject.
        const offsets = primary ? [-34,34,-52,52,-73,73] :
          point ? [-28,28] : base ? [0,-15,15,-26,26,-37,37,-49,49] : [0,-19,19];
        for (const dy of offsets) {
          found = check(left,center+dy);
          if (!found && maxShift) {
            for (const dx of [-maxShift/2,maxShift/2,-maxShift,maxShift]) {
              found = check(Math.max(6,Math.min(this.w-6-width,left+dx)),center+dy);
              if (found) break;
            }
          }
          if (found) break;
        }
        // Nearby links can share almost the same coordinates. Spread their
        // labels to either side and draw a short guide to each real dot.
        if (!found && point && this.selected >= 0 && this.g && (!mobile || primary)) {
          const right = anchor+45, left = anchor-width-45;
          const options = anchor < this.sx(this.selected) ? [left,right] : [right,left];
          for (const dy of [0,-44,44,-88,88,-132,132]) {
            for (const edge of options) {
              if (edge < 7 || edge+width > this.w-7) continue;
              found = check(edge,center+dy);
              if (found) {
                this.leaders.push({point:true, index:id, color, x:edge===left ? edge+width : edge,
                  y:y+dy, toX:anchor, toY:y});
                break;
              }
            }
            if (found) break;
          }
        }
      }
      if (!found) return;
      occupied.push(found);
      live.add(key);
      let el = this.names.get(key);
      if (!el) {
        el = document.createElement('button');
        el.className = 'map-label' + (point ? ' point-label' : base ? ' primary-label' : '');
        el.title = label;
        el.setAttribute('aria-label', label);
        const title = document.createElement('span');
        title.textContent = label;
        if (base) el.append(indexChip(this.nodes[id].number, color));
        el.append(title);
        el.onclick = () => point ? this.actions.point(id, this.selected >= 0) : this.actions.topic(id);
        el.onpointerenter = e => {
          if (e.pointerType === 'mouse') point ? this.setHover(id) : this.emphasize(id);
        };
        el.onpointerleave = () => point ? this.setHover(-1) : this.emphasize(-1);
        el.onfocus = () => point ? this.setHover(id) : this.emphasize(id);
        el.onblur = el.onpointerleave;
        if (!point && this.highlight === id) el.classList.add('is-linked');
        el.style.setProperty('--color', color);
        $('mapNames').append(el);
        this.names.set(key, el);
      }
      if (base) el.classList.toggle('key-only',!!(leader && leader.keysOnly));
      if (point && el.classList.contains('selected-label') !== primary) {
        el.classList.toggle('selected-label',primary);
        if (primary) el.setAttribute('aria-current','true');
        else el.removeAttribute('aria-current');
      }
      if (el.style.maxWidth !== maxWidth + 'px') el.style.maxWidth = maxWidth + 'px';
      el.style.transform = 'translate(' + Math.round(found.x+width/2) + 'px,' +
        Math.round(found.y+height/2) + 'px) translate(-50%,-50%)';
    };

    if (this.showNames) {
      const shortList = this.matches && this.matches.length <= 60;
      if (this.selected >= 0) {
        // Never put a label on top of a target that the user can click.
        for (const id of [this.selected,...this.related]) {
          const r = id === this.selected ? 10 : 5;
          occupied.push({x:this.sx(id)-r, y:this.sy(id)-r, w:2*r, h:2*r});
        }
        for (const id of [this.selected,...this.related]) {
          const label = this.actions.title(id);
          if (label) place(id, this.sx(id), this.sy(id), label, this.colors[id], true);
        }
      } else if (shortList) {
        for (const i of this.matches) {
          const label = this.actions.title(i);
          if (label) place(i, this.sx(i), this.sy(i), label, this.colors[i], true);
        }
      } else if (showPoints) {
        for (const i of this.pointLabels(top, bottom)) {
          const label = this.actions.title(i);
          if (label) place(i, this.sx(i), this.sy(i), label, this.colors[i], true);
          if (live.size >= max) break;
        }
      } else {
        const threshold = this.matches ? Math.ceil(this.matches.length*.025) : 1;
        const nodes = this.matches ? this.levels[level].slice().sort((a,b) => b.hits - a.hits) : this.levels[level];
        for (const n of nodes) {
          const caption = n.parent >= 0 && n.children.length === 1 ? n.children[0].label : n.label;
          if (n.hits >= threshold) place(n.id, this.w/2 + (n.x-this.cx)*this.scale,
            this.h/2 + (n.y-this.cy)*this.scale, caption, n.color, false);
        }
      }
    }
    for (const [key, el] of this.names) {
      if (!live.has(key)) {
        el.remove();
        this.names.delete(key);
        if (key === 'g' + this.highlight) this.emphasize(-1);
      }
    }
  }

  events() {
    // Listen on the stable stage. A gesture can begin on a label and end on
    // the map, and a graphics context can be lost part way through a drag.
    const stage = $('stage'), pointers = new Map();
    let start, dragged, label, hoverFrame, hoverPoint;
    const pos = e => {
      const box = stage.getBoundingClientRect();
      return {x:e.clientX-box.left, y:e.clientY-box.top};
    };
    const gesture = () => {
      const [a,b] = pointers.values();
      return b ? {x:(a.x+b.x)/2, y:(a.y+b.y)/2, d:Math.hypot(a.x-b.x,a.y-b.y)} : a;
    };
    const clearHover = () => {
      cancelAnimationFrame(hoverFrame);
      hoverFrame = 0;
      this.setHover(-1);
    };
    stage.addEventListener('wheel', e => {
      e.preventDefault();
      clearHover();
      const p = pos(e);
      const delta = e.deltaY*(e.deltaMode ? 22 : 1);
      this.zoomAt(Math.exp(-Math.max(-160, Math.min(160, delta))*(e.ctrlKey ? .009 : .0022)), p.x,p.y);
    }, {passive:false});

    const down = e => {
      if (e.button !== 0 || (e.target !== this.canvas && !e.target.closest('.map-label'))) return;
      cancelAnimationFrame(this.anim);
      clearHover();
      start = pos(e);
      label = e.target.closest('.map-label');
      pointers.set(e.pointerId, start);
      dragged = pointers.size > 1;
      if (dragged) this.emphasize(-1);
      if (!label && window.PointerEvent && stage.setPointerCapture) stage.setPointerCapture(e.pointerId);
      this.canvas.style.cursor = 'grabbing';
    };
    const move = e => {
      if (!pointers.has(e.pointerId)) {
        if (e.pointerType === 'touch' || pointers.size || e.target !== this.canvas) return;
        hoverPoint = pos(e);
        if (!hoverFrame) hoverFrame = requestAnimationFrame(() => {
          hoverFrame = 0;
          this.setHover(this.pick(hoverPoint.x, hoverPoint.y, 5));
        });
        return;
      }
      const p = pos(e);
      const prev = gesture();
      pointers.set(e.pointerId,p);
      if (!dragged && Math.hypot(p.x-start.x,p.y-start.y) <= 4) return;
      if (label) {
        this.emphasize(-1);
        if (window.PointerEvent && stage.setPointerCapture) {
          for (const id of pointers.keys()) stage.setPointerCapture(id);
        }
        label = null;
      }
      dragged = true;
      const next = gesture();
      if (prev.d && next.d) this.zoomAt(next.d/prev.d, prev.x, prev.y);
      this.cx -= (next.x-prev.x)/this.scale;
      this.cy -= (next.y-prev.y)/this.scale;
      this.constrain();
      this.schedule();
    };
    const up = e => {
      if (e.type === 'lostpointercapture' && e.target !== stage) return;
      if (!pointers.delete(e.pointerId)) return;
      this.canvas.style.cursor = pointers.size ? 'grabbing' : 'grab';
      if (dragged || label || e.type === 'pointercancel' || e.type === 'lostpointercapture') return;
      const p = pos(e);
      const i = this.pick(p.x,p.y,e.pointerType === 'touch' ? 12 : 5);
      if (i !== -1) this.actions.point(i);
      else this.actions.blank();
    };
    if (window.PointerEvent) {
      stage.addEventListener('pointerdown',down);
      stage.addEventListener('pointermove',move);
      stage.addEventListener('pointerup',up);
      stage.addEventListener('pointercancel',up);
      stage.addEventListener('lostpointercapture',up);
      stage.addEventListener('pointerout',e => { if (e.target === this.canvas) clearHover(); });
    } else {
      stage.addEventListener('mousedown',down);
      window.addEventListener('mousemove',move);
      window.addEventListener('mouseup',up);
      stage.addEventListener('mouseleave',clearHover);
      // Older touch engines dispatch mouse clicks for taps. Native label
      // clicks are retained, but a pinch must never result in a selection.
      for (const type of ['touchstart','touchmove','touchend','touchcancel']) {
        stage.addEventListener(type, e => {
          for (let i=0; i<e.changedTouches.length; i++) {
            const touch = e.changedTouches[i];
            if (touch.target !== this.canvas && !touch.target.closest('.map-label')) continue;
            const point = {target:touch.target, button:0, pointerId:touch.identifier,
              pointerType:'touch', clientX:touch.clientX, clientY:touch.clientY};
            if (type === 'touchstart') down(point);
            else if (type === 'touchmove') move(point);
            else up({...point, type:type === 'touchcancel' ? 'pointercancel' : 'pointerup'});
            if ((!label || dragged) && e.cancelable) e.preventDefault();
          }
        }, {passive:false});
      }
    }
    window.addEventListener('blur', () => {
      pointers.clear();
      this.canvas.style.cursor = 'grab';
      clearHover();
    });
  }
}
