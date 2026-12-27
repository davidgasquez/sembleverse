const $ = id => document.getElementById(id);
const fmt = n => n.toLocaleString('en-US');
const narrow = matchMedia('(max-width: 760px)');
let canvasOnly = new URLSearchParams(location.hash.slice(1)).get('canvas') === '1';
const paths = {
  atlas: 'M12 3 2 8l10 5 10-5-10-5ZM2 12l10 5 10-5M2 16l10 5 10-5',
  layers: 'M3 4h7v7H3zM14 4h7v7h-7zM3 15h7v6H3zM14 15h7v6h-7z',
  plot: 'M5 6h.1M7 15h.1M4 19h.1M12 10h.1M16 5h.1M19 11h.1M15 17h.1M20 20h.1M4 11h.1',
  type: 'M2 19 8 5l6 14m-9.6-5h7.2M21 19v-7m0 1a3.7 3.7 0 1 0 0 5',
  shuffle: 'M3 6h2.5c5.5 0 7.5 12 13 12H21M18 15l3 3-3 3M3 18h2.5c2 0 3.2-1.6 4.5-3.5M14 9.5C15.3 7.6 16.5 6 18.5 6H21M18 3l3 3-3 3',
  help: 'M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0ZM9 9a3 3 0 1 1 4.5 2.6C12.2 12.4 12 13 12 14m0 3v.15',
  search: 'M18 10.5a7.5 7.5 0 1 1-15 0 7.5 7.5 0 0 1 15 0Zm-2.2 5.3L21 21',
  x: 'M6 6l12 12M6 18 18 6',
  plus: 'M5 12h14M12 5v14', minus: 'M5 12h14',
  fit: 'M4 9V4h5m6 0h5v5M4 15v5h5m6 0h5v-5',
  list: 'M4 6h16M4 12h16M4 18h16',
  bookmark: 'M7 3h10a2 2 0 0 1 2 2v16l-7-4-7 4V5a2 2 0 0 1 2-2Z',
  filter: 'M3 7h3m4 0h11M3 17h11m4 0h3M10 7a2 2 0 1 1-4 0 2 2 0 0 1 4 0Zm8 10a2 2 0 1 1-4 0 2 2 0 0 1 4 0Z',
  down: 'm6 9 6 6 6-6', right: 'm9 6 6 6-6 6', up: 'm6 15 6-6 6 6',
  back: 'M20 12H4m7-7-7 7 7 7', external: 'M14 4h6v6m0-6L10 14M10 5H5a1 1 0 0 0-1 1v13a1 1 0 0 0 1 1h13a1 1 0 0 0 1-1v-5',
  panel: 'M4 4h16a1 1 0 0 1 1 1v14a1 1 0 0 1-1 1H4a1 1 0 0 1-1-1V5a1 1 0 0 1 1-1ZM9 4v16',
  copy: 'M9 9h12v12H9zM15 6V3H3v12h3',
  download: 'M12 3v12m-5-5 5 5 5-5M4 16v4h16v-4',
  check: 'M4 12l5 5L20 6',
  globe: 'M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0ZM2 12h20M12 2c6 5 6 15 0 20C6 17 6 7 12 2Z',
};

function icon(name) {
  const ns = 'http://www.w3.org/2000/svg';
  const svg = document.createElementNS(ns, 'svg');
  svg.setAttribute('viewBox', '0 0 24 24');
  svg.setAttribute('aria-hidden', 'true');
  svg.setAttribute('class', 'glyph ' + name);
  const path = document.createElementNS(ns, 'path');
  path.setAttribute('d', paths[name]);
  svg.append(path);
  return svg;
}

function replaceContent(target, ...children) {
  target.textContent = '';
  target.append(...children);
}

function el(tag, cls, text) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text !== undefined) node.textContent = text;
  return node;
}

function button(cls, text, click, glyph) {
  const b = el('button', cls, text);
  if (glyph) b.prepend(icon(glyph));
  b.onclick = click;
  return b;
}

function dot(color) {
  const span = el('span', 'dot');
  span.style.setProperty('--color', color);
  return span;
}

function indexChip(number, color) {
  const chip = el('span', 'index', String(number).padStart(2, '0'));
  chip.setAttribute('aria-hidden', 'true');
  chip.style.setProperty('--color', color);
  return chip;
}

function pressed(id, value) { $(id).setAttribute('aria-pressed', String(value)); }

function safeURL(raw) {
  if (!/^https?:\/\//i.test(raw) || /[\u0000-\u0020\u007f]/.test(raw)) return null;
  try {
    const url = new URL(raw);
    if (url.hostname && !url.username && !url.password) return url.href;
  } catch (_) { /* malformed export row */ }
  return null;
}

let scene, map, rows;
let searching = false;
let topic = -1, selected = -1, savedOnly = false, query = '', kind = '';
let token = 0, pending = false, results = [], eligible = [];
let near = false, discoveries = [], sites = false;
let timer, progressTimer, toastTimer, keyboard = -1, submitQuery = -1;
const saved = new Set();
// A route describes what to display. Short-lived view positions also
// preserve the reader's place in a long list without bloating shareable URLs.
const trail = [], positions = new Map();
const localChanges = new Set();
const pageSize = 35;
let shown = pageSize, nextPosition = 0, pendingPosition;
const content = $('content');
const input = $('query');
const titleOf = i => rows ? (rows.get(i)[8] || rows.get(i)[0]) : '';
const sourceOf = i => {
  const [title, url, host] = rows.get(i);
  if (!url && !host) return 'Unavailable in the public map';
  if (!host) return 'Unrecognized address';
  return rows.get(i)[8] ? host + ' · ' + title : host;
};
const nodeOf = i => map.nodes[map.leaf[i]];
const titleCase = text => text[0].toUpperCase() + text.slice(1);
const viewName = () => scene.projection === 'localmap' ? 'LocalMAP' : 'PaCMAP';

function notice(text) {
  clearTimeout(toastTimer);
  $('notice').textContent = text;
  $('notice').hidden = false;
  toastTimer = setTimeout(() => { $('notice').hidden = true; }, 2450);
}

function showSidebar(open) {
  const wide = !open && !narrow.matches;
  if (document.body.classList.contains('wide') === wide) return;
  document.body.classList.toggle('wide', wide);
  if (!map.observer) map.resize();
}

function fitDrawer() {
  const view = window.visualViewport;
  if (narrow.matches && view && view.scale === 1) {
    document.body.style.setProperty('--sheet-height', Math.round(view.height) + 'px');
  } else document.body.style.removeProperty('--sheet-height');
}

function showDrawer(open) {
  document.body.classList.toggle('open', open);
  $('fold').setAttribute('aria-expanded', String(open));
  $('fold').setAttribute('aria-label', open ? 'Show map' : 'Show list');
  replaceContent($('fold'), icon(open ? 'atlas' : 'list'), open ? 'Map' : 'List');
  if (open) fitDrawer();
  else input.blur();
}

function remember(trigger) {
  const pos = {
    key:++nextPosition, hash:location.hash, shown, scroll:content.scrollTop,
    caption:selected >= 0 ? 'Previous link' : savedOnly ? 'Saved links' :
      query ? 'Search results' : topic >= 0 ? map.nodes[topic].label : 'All topics',
    x:map.cx, y:map.cy, zoom:map.zoom, layout:map.layout, rotated:map.rotated,
    open:document.body.classList.contains('open'), trigger,
  };
  // Only an opaque ID goes in the browser's history. A reload or a
  // separately opened link reconstructs the view from the fragment.
  try {
    history.replaceState({key:pos.key, from:(history.state || {}).from}, '', location.href);
    positions.set(pos.key, {pos, parents:trail.slice()});
    if (positions.size > 64) positions.delete(positions.keys().next().value);
  } catch (_) { /* The in-page Back control works without the History API. */ }
  trail.push(pos);
  if (trail.length > 32) trail.shift();
  shown = pageSize;
}

function restorePosition(pos) {
  if (pos.layout === map.layout) {
    let {x,y} = pos;
    if (pos.rotated !== map.rotated) [x,y] = map.rotated ? [-y,x] : [y,-x];
    map.move(x,y,pos.zoom,false);
  }
  if (pos.trigger && map.byKey) {
    const opener = content.querySelector(pos.trigger);
    if (opener && (!narrow.matches || pos.open)) opener.focus({preventScroll:true});
    else $('stage').focus({preventScroll:true});
  }
  content.scrollTop = pos.scroll;
}

function focusHeading() {
  if (!map.byKey) return;
  const heading = content.querySelector('h2');
  if (heading) {
    heading.tabIndex = -1;
    heading.focus({preventScroll:true});
  } else (content.querySelector('.row, .more') || $('topics')).focus({preventScroll:true});
}

function setRoute(replace = false) {
  const p = new URLSearchParams();
  if (canvasOnly) p.set('canvas', '1');
  if (map.layout) p.set('view', scene.projection);
  if (topic >= 0) p.set('topic', topic);
  if (selected >= 0) p.set('link', scene.linkIds ? scene.linkIds[selected] : selected);
  if (selected >= 0 && sites) p.set('sites', '1');
  if (kind) p.set('type', kind);
  if (query) p.set('q', query);
  if (near && query) p.set('near', '1');
  if (savedOnly) p.set('saved', '1');
  const params = p.toString();
  const hash = params ? '#' + params : '';
  if (hash !== location.hash) {
    const url = location.href.split('#')[0] + hash;
    try {
      const previous = trail[trail.length-1];
      const from = previous && previous.hash === location.hash ? previous.key :
        replace && previous ? (history.state || {}).from : undefined;
      history[replace ? 'replaceState' : 'pushState']({from}, '', url);
    } catch (_) {
      // Some local file origins disallow the History API.
      try {
        if (replace) location.replace(url + (hash ? '' : '#'));
        else location.hash = hash;
        // This change was already rendered here. Replaying it would throw
        // away the camera, keyboard focus and the previous list position.
        localChanges.add(location.href);
      } catch (_) { /* Navigation is still usable in a sandboxed frame. */ }
    }
  }
}

// Skip a redundant menu when a branch contains just one leaf with the same links.
function browseTopic(id) {
  const n = map.nodes[id];
  return n && n.parent >= 0 && n.children.length === 1 ? n.children[0].id : id;
}

function parentTopic(id) {
  const parent = map.nodes[id].parent;
  return browseTopic(parent) === id ? map.nodes[parent].parent : parent;
}

function fromRoute(event) {
  if (event && localChanges.delete(event.newURL)) return;
  const state = history.state || {};
  const here = positions.get(state.key), previous = positions.get(state.from);
  if (!here && !previous && trail.length && trail[trail.length-1].hash === location.hash) {
    return openRoute(location.hash,trail.pop());
  }
  trail.length = 0;
  if (here) trail.push(...here.parents);
  else if (previous) trail.push(...previous.parents, previous.pos);
  openRoute(location.hash,here && here.pos);
}

function openRoute(hash, pos, keepLayout = false) {
  const p = new URLSearchParams(hash.slice(1));
  const lastQuery = query;
  canvasOnly = p.get('canvas') === '1';
  if (canvasOnly && map.renderer.kind === 'webgl') map.useCanvas();
  const read = (key, max) => {
    const val = p.get(key);
    return val !== null && /^\d+$/.test(val) && +val < max ? +val : -1;
  };
  topic = browseTopic(read('topic', map.nodes.length));
  if (scene.linkIds && p.has('link')) {
    const key = p.get('link');
    selected = scene.linkIds.indexOf(/^\d+$/.test(key) ? Number(key) : key);
    if (selected < 0) notice('This link is no longer in the map.');
  } else selected = read('link', map.count);
  sites = selected >= 0 && p.has('sites');
  savedOnly = p.has('saved');
  kind = p.get('type') || '';
  $('kind').value = kind;
  kind = $('kind').value;
  input.value = p.get('q') || '';
  query = input.value.trim();
  near = !!query && p.has('near');
  const mode = Number(p.get('view') === scene.projection);
  if (!keepLayout && map.layout !== mode) map.project(mode);
  shown = pos ? pos.shown : pageSize;
  if (!query) cancelSearch();
  else if (query !== lastQuery || pending) requestSearch();
  showDrawer(narrow.matches && (pos ? pos.open : (selected >= 0 || !!query || savedOnly)));
  render(!pos || pos.layout !== map.layout);
  if (pos && pending) pendingPosition = pos;
  else if (pos) restorePosition(pos);
  else if (rows) focusHeading();
}

function goTopic(id, trigger) {
  if (id >= 0 && (id !== topic || selected >= 0) && trigger !== false) {
    remember(trigger || '[data-topic="' + id + '"]');
  } else { trail.length = 0; shown = pageSize; }
  showSidebar(true);
  topic = browseTopic(id);
  selected = -1;
  savedOnly = false;
  input.value = query = '';
  cancelSearch();
  render(true);
  setRoute();
  showDrawer(false);
  if (!narrow.matches) focusHeading();
  else if (map.byKey) $('stage').focus();
}

function pick(i, follow = false) {
  if (selected === i) {
    showSidebar(true);
    if (narrow.matches) showDrawer(true);
    focusHeading();
    return;
  }
  if (selected < 0 || (follow && selected !== i)) remember('[data-link="' + i + '"]');
  if (!follow) sites = false;
  showSidebar(true);
  selected = i;
  input.blur();
  render(true);
  setRoute();
  if (narrow.matches) showDrawer(true);
  focusHeading();
}

function back() {
  if (trail.length && (selected >= 0 || topic >= 0)) {
    const pos = trail.pop();
    if (positions.has(pos.key) && (history.state || {}).from === pos.key) {
      history.back();
    } else {
      openRoute(pos.hash,pos,true);
      setRoute();
    }
  } else if (selected >= 0) {
    selected = -1;
    sites = false;
    render(true);
    setRoute();
  } else if (query) {
    input.value = '';
    inputChanged();
    input.blur();
  } else if (savedOnly) goTopic(-1);
  else if (topic >= 0) {
    goTopic(parentTopic(topic),false);
  } else if (kind) {
    kind = $('kind').value = '';
    render(true);
    setRoute();
  } else if (narrow.matches) showDrawer(false);
  else map.fit();
}

function saveControl(i, quick) {
  const b = button(quick ? 'icon quick-save' : 'save', '', () => toggleSaved(i, b));
  b.dataset.save = i;
  paintSave(b, i);
  return b;
}

function paintSave(b, i) {
  const on = saved.has(i);
  const quick = b.classList.contains('quick-save');
  replaceContent(b, icon('bookmark'));
  if (!quick) b.append(on ? 'Saved' : 'Save');
  b.title = on ? 'Remove from saved' : 'Save for this tab';
  b.setAttribute('aria-label', quick ? b.title + ' · ' + titleOf(i) : b.title);
  b.setAttribute('aria-pressed', String(on));
}

function toggleSaved(i, target) {
  const remove = saved.has(i);
  if (remove) saved.delete(i);
  else saved.add(i);
  $('savedCount').textContent = saved.size;
  if (savedOnly && selected < 0 && remove) {
    // When the row disappears, keep keyboard focus on the next bookmark.
    const index = eligible.indexOf(i), top = content.scrollTop;
    const focused = document.activeElement === target;
    render();
    content.scrollTop = top;
    if (focused) {
      const buttons = content.querySelectorAll('.quick-save');
      (buttons[Math.min(index, buttons.length-1)] || content.querySelector('.more') || $('saved')).focus();
    }
  } else {
    for (const b of content.querySelectorAll('[data-save="' + i + '"]')) paintSave(b,i);
  }
  notice(remove ? 'Removed from saved' : 'Saved for this tab');
}

function tooltip(i, m) {
  const tip = $('hover');
  const old = content.querySelector('.link-row.is-linked');
  if (old) old.classList.remove('is-linked');
  const current = i < 0 ? null : content.querySelector('[data-link="' + i + '"]');
  if (current) current.classList.add('is-linked');
  if (i < 0 || !rows || narrow.matches || m.sx(i)<0 || m.sx(i)>m.w || m.sy(i)<0 || m.sy(i)>m.h) {
    tip.hidden = true;
    return;
  }
  const line = el('div', 'tip-meta');
  line.append(dot(m.colors[i]), el('span', '', nodeOf(i).label));
  replaceContent(tip, line, el('strong', '', titleOf(i)), el('small', '', sourceOf(i)));
  tip.hidden = false;
  let x = m.sx(i) + 15, y = m.sy(i) + 17;
  const w = tip.offsetWidth, h = tip.offsetHeight;
  if (x + w + 12 > m.w) x -= w + 32;
  if (y + h + 12 > m.h) y -= h + 34;
  x = Math.max(12, Math.min(m.w-w-12, x));
  y = Math.max(12, Math.min(m.h-h-12, y));
  tip.style.transform = 'translate(' + Math.round(x) + 'px,' + Math.round(y) + 'px)';
}

function subsection(title, count) {
  const row = el('div', 'subhead', title);
  if (count !== undefined) row.append(el('span', '', fmt(count)));
  content.append(row);
  return row;
}

function topicRow(n) {
  const row = button('row topic-row', '', () => goTopic(n.id));
  const target = map.nodes[browseTopic(n.id)];
  const title = target.label;
  const name = el('span', 'row-title', title);
  if (query && !near) highlightMatch(name,termsOf(query).slice(0,12));
  row.style.setProperty('--color', n.color);
  row.dataset.topic = n.id;
  row.title = title + ' · ' + fmt(n.hits) + ' links';
  const preview = target.children.filter(c => c.hits).sort((a,b) => b.hits - a.hits)
    .slice(0, 3).map(c => map.nodes[browseTopic(c.id)].label).join(' · ');
  if (preview) {
    row.title += '\n' + preview;
    row.setAttribute('aria-description', preview);
  }
  row.append(n.number ? indexChip(n.number, n.color) : dot(n.color),
    name, el('span','total',fmt(n.hits)), icon('right'));
  row.onpointerenter = e => { if (e.pointerType === 'mouse') map.emphasize(n.id); };
  row.onpointerleave = () => map.emphasize(-1);
  row.onfocus = () => map.emphasize(n.id);
  row.onblur = () => map.emphasize(-1);
  return row;
}

function highlightRow(id) {
  const old = content.querySelector('.topic-row.is-linked');
  if (old) old.classList.remove('is-linked');
  const preview = $('preview');
  const visible = id >= 0 && !narrow.matches;
  $('status').classList.toggle('show-preview', visible);
  preview.hidden = !visible;
  if (id < 0) return;
  const row = content.querySelector('[data-topic="' + id + '"]');
  if (row) row.classList.add('is-linked');
  if (visible) {
    const n = map.nodes[browseTopic(id)];
    const total = query ? n.count : n.hits;
    const children = n.children.filter(c => query || c.hits).sort((a,b) => b.count-a.count);
    const names = children.length ? children.map(c => map.nodes[browseTopic(c.id)].label) : n.terms;
    const title = el('strong','',n.label + ' · ' + fmt(total) + (total === 1 ? ' link' : ' links'));
    title.prepend(dot(n.color));
    replaceContent(preview,title,el('span','',names.slice(0,3).join(' · ')));
  }
}

// Highlight literal matches using text nodes. The query never becomes
// HTML or a regular expression. Keep original capitalization and accents.
function highlightMatch(target, words) {
  const text = target.textContent, folded = normalized(text);
  if (folded.length !== text.length) return false;
  const ranges = [];
  for (const word of words) {
    const short = word.length <= 2 && /^[a-z0-9]+$/.test(word);
    let at = -1;
    while ((at = folded.indexOf(word,at+1)) >= 0) {
      const end = at + word.length;
      if (short && (/[a-z0-9]/.test(folded.charAt(at-1)) || /[a-z0-9]/.test(folded.charAt(end)))) continue;
      ranges.push([at,end]);
      break;
    }
  }
  if (!ranges.length) return false;
  target.textContent = '';
  let offset = 0;
  for (const [at,end] of ranges.sort((a,b) => a[0]-b[0] || b[1]-a[1])) {
    if (at < offset) continue;
    target.append(text.slice(offset,at),el('mark','',text.slice(at,end)));
    offset = end;
  }
  target.append(text.slice(offset));
  return true;
}

function linkRow(i, related = false) {
  const title = titleOf(i), saves = rows.saves[i];
  const item = el('div','result-row');
  const line = button('row link-row', '', () => pick(i,related));
  line.dataset.link = i;
  const info = el('span', 'row-main');
  const meta = el('span', 'link-meta');
  const host = el('span', 'host', sourceOf(i));
  const heading = el('span', 'link-title', title);
  meta.append(host);
  if (saves > 1) meta.append(el('span', 'saves', fmt(saves) + ' saves'));
  info.append(heading);
  if (query && !near && !related) {
    const words = termsOf(query).slice(0,12);
    const inTitle = highlightMatch(heading,words), inHost = highlightMatch(host,words);
    if (!inTitle && !inHost) {
      const description = rows.get(i)[3];
      const folded = normalized(description);
      const at = words.map(w => folded.indexOf(w)).find(k => k >= 0);
      if (at !== undefined) {
        // Start on a word when possible and keep the hit on the first two lines.
        const left = Math.max(0,at-28), right = Math.min(description.length,at+76);
        const space = description.indexOf(' ',left);
        const start = left && space >= left && space < at ? space+1 : left;
        const endSpace = description.lastIndexOf(' ',right);
        const end = right < description.length && endSpace > at+42 ? endSpace : right;
        const excerpt = el('span','excerpt',(start ? '…' : '')+description.slice(start,end)+
          (end < description.length ? '…' : ''));
        if (highlightMatch(excerpt,words)) info.append(excerpt);
      }
    }
  }
  info.append(meta);
  line.append(dot(map.colors[i]), info);
  line.title = title;
  item.onpointerenter = e => { if (e.pointerType === 'mouse') map.setHover(i); };
  item.onpointerleave = () => map.setHover(-1);
  line.onfocus = () => map.setHover(i);
  line.onblur = () => map.setHover(-1);
  item.append(line);
  if (rows.get(i)[1]) item.append(saveControl(i,true));
  return item;
}

function appendLinks(ids, start = 0) {
  const end = Math.min(start ? start+pageSize : shown, ids.length);
  for (let i = start; i < end; i++) content.append(linkRow(ids[i]));
  if (end < ids.length) {
    const more = button('more', 'Show more links', () => {
      more.remove();
      shown = end + pageSize;
      appendLinks(ids, end);
      if (map.byKey) content.querySelector('[data-link="' + ids[end] + '"]').focus();
    });
    more.append(icon('down'));
    content.append(more);
  }
}

function empty(title, hint, action) {
  const div = el('div', 'empty');
  div.append(icon(savedOnly ? 'bookmark' : 'search'), el('h3', '', title), el('p', '', hint));
  if (action) div.append(action);
  content.append(div);
}

function returnButton(label) {
  const b = button('return', '', back, 'back');
  b.append(el('span', '', label));
  return b;
}

function switchList(labels, active, onChange) {
  const mode = el('div', 'search-modes');
  for (const [pos, label] of labels.entries()) {
    const b = button('', label, () => {
      if (active === !!pos) return;
      onChange(!!pos);
      if (map.byKey) content.querySelector('.search-modes [aria-pressed=true]').focus({preventScroll:true});
    });
    b.setAttribute('aria-pressed',String(active === !!pos));
    mode.append(b);
  }
  content.append(mode);
}

function otherSites(i) {
  const seen = new Set(['', rows.get(i)[2]]);
  return rows.get(i)[7].filter(j => {
    const host = rows.get(j)[2];
    if (seen.has(host)) return false;
    seen.add(host);
    return true;
  });
}

// Show the ancestry even when the reader came directly from a search or URL.
// The Back button still retraces their actual path through the map.
function topicPath(n) {
  const path = el('div', 'topic-path');
  path.setAttribute('role','group');
  path.setAttribute('aria-label','Topic path');
  const chain = [];
  for (let id = n.id; id >= 0; id = parentTopic(id)) chain.push(map.nodes[id]);
  for (const node of chain.reverse()) {
    const part = button('tag', '', () => goTopic(node.id,'.tag[data-branch="' + node.id + '"]'));
    part.dataset.branch = node.id;
    part.title = 'Explore ' + node.label;
    if (node.number) part.append(indexChip(node.number,node.color));
    part.append(el('span','',node.label));
    if (node !== n) part.append(icon('right'));
    path.append(part);
  }
  return path;
}

function detail(i, related, varied) {
  const [title, url, host, desc, type, saves, connections, , preview, showPath] = rows.get(i);
  const n = nodeOf(i);
  const from = trail.length ? trail[trail.length-1].caption : savedOnly ? 'Saved links' :
    query ? 'Search results' : topic < 0 ? 'All topics' : map.nodes[topic].label;
  content.append(returnButton(from));
  const section = el('article', 'detail');
  const domain = el('div','domain');
  domain.append(icon('globe'), el('span', '', showPath || !host ? sourceOf(i) : host));
  section.append(topicPath(n), el('h2','', showPath ? preview : title), domain);
  const actions = el('div', 'link-actions');
  const target = safeURL(url);
  const open = el(target ? 'a' : 'span', 'open-link', target ? 'Open link' : 'Invalid address');
  if (target) {
    open.href = target;
    open.rel = 'noopener noreferrer';
    open.target = '_blank';
    open.append(icon('external'));
  } else open.title = url;
  if (url) {
    actions.append(open, saveControl(i,false));
    section.append(actions);
  }
  if (desc && fold(desc) !== fold(title)) section.append(el('p', 'description', desc));
  const details = [type && titleCase(type), fmt(saves) + (saves === 1 ? ' save' : ' saves'),
    fmt(connections) + (connections === 1 ? ' connection' : ' connections')].filter(Boolean);
  section.append(el('div', 'metadata', details.join('  ·  ')));
  content.append(section);
  const heading = subsection('Related links');
  if (related.length) {
    const fit = button('text-action', 'Show on map', () => {
      showDrawer(false);
      map.fitRelated();
      if (map.byKey) $('stage').focus();
    }, 'fit');
    fit.title = 'Fit this link and the related links below';
    heading.append(fit);
  }
  if (varied) {
    switchList(['Closest', 'Other sites'], sites, value => {
      const top = content.scrollTop;
      sites = value;
      render();
      content.scrollTop = top;
      setRoute(true);
    });
    if (sites) content.append(el('p','related-note','One per other domain among the closest ' +
      Math.min(24, rows.length-1) + ' links.'));
  }
  for (const id of related) content.append(linkRow(id, true));
}

function topicList() {
  if (topic === -1) {
    const home = button('row all-topics', '', () => goTopic(-1));
    home.append(el('span', 'row-title','All topics'), el('span','total',fmt(eligible.length)));
    content.append(home);
    for (const node of map.levels[0]) if (node.hits) content.append(topicRow(node));
    return;
  }
  const n = map.nodes[topic];
  const parent = (map.nodes[parentTopic(n.id)] || {}).label || 'All topics';
  content.append(returnButton(trail.length ? trail[trail.length-1].caption : parent));
  const section = el('div','branch');
  const h = el('div','branch-heading');
  h.append(n.number ? indexChip(n.number,n.color) : dot(n.color),el('h2','',n.label));
  section.append(h,el('div', 'metadata', fmt(n.hits) + (n.hits === 1 ? ' link' : ' links')));
  if (n.missing_text) {
    const coverage = fmt(n.missing_text) + ' of ' + fmt(n.count) + ' links ' +
      (n.missing_text === 1 ? 'has' : 'have') + ' no title or description.';
    section.append(el('p','metadata',coverage +
      (n.address_label ? ' This heading comes from URL patterns.' : '')));
  }
  content.append(section);
  const children = n.children.filter(c => c.hits).sort((a,b) => b.hits - a.hits);
  if (children.length) {
    subsection('Subtopics', children.length);
    for (const child of children) content.append(topicRow(child));
  }
  if (rows && eligible.length) {
    // Let readers start with a descriptive title before falling back to
    // short URL fragments in communities with sparse metadata.
    const examples = !children.length && eligible.length > 10 ?
      n.examples.filter(i => map.visible[i]).sort((a,b) =>
        Number(!!rows.get(a)[9] || titleOf(a).length < 10) -
        Number(!!rows.get(b)[9] || titleOf(b).length < 10)).slice(0, 3) : [];
    if (examples.length) {
      subsection('Representative links');
      appendLinks(examples);
    }
    const sorted = eligible.filter(i => !examples.includes(i)).sort((a,b) =>
      rows.saves[b] - rows.saves[a] || rows.connections[b] - rows.connections[a] || (a - b));
    subsection(examples.length ? 'More by popularity' : 'Popular links', sorted.length);
    appendLinks(sorted);
  } else if (!eligible.length) {
    empty('No links of this type', 'Try another link type or clear the filter.',
      button('more','Clear filter',() => { $('kind').value = ''; changeKind(); }));
  }
}

function savedURLs() {
  const urls = eligible.map(i => rows.get(i)[1]).filter(safeURL);
  if (!urls.length) notice('No valid web addresses in this list');
  return urls.join('\n');
}

async function copySaved() {
  const urls = savedURLs();
  if (!urls) return;
  try {
    await navigator.clipboard.writeText(urls);
    notice('Links copied');
  } catch (_) {
    if (!savedOnly || selected >= 0) return;
    let field = content.querySelector('.urls');
    if (!field) {
      field = el('textarea', 'urls');
      field.setAttribute('aria-label','Saved links to copy');
      field.readOnly = true;
      content.prepend(field);
    }
    field.value = urls;
    field.focus();
    field.select();
    notice('Select and copy these links');
  }
}

function downloadSaved() {
  const urls = savedURLs();
  if (!urls) return;
  const link = document.createElement('a');
  let file;
  try {
    file = URL.createObjectURL(new Blob([urls+'\n'], {type:'text/plain;charset=utf-8'}));
    link.href = file;
    link.download = 'sembleverse-links.txt';
    document.body.append(link);
    link.click();
  } catch (_) {
    notice('Download unavailable. Use Copy links.');
  } finally {
    link.remove();
    if (file) setTimeout(() => URL.revokeObjectURL(file), 30000);
  }
}

function resultList() {
  if (pending) {
    if (query) content.append(el('p', 'progress', 'Searching…'));
    return;
  }
  if (query && !savedOnly && (discoveries.length || near)) {
    switchList(['Matches', 'Related'], near, value => {
      near = value;
      shown = pageSize;
      render(true);
      setRoute();
    });
    if (near) {
      content.append(el('p','related-note','Neighbors of the top matches, excluding links that contain all your search words.'));
    }
  }
  if (query && !near && !savedOnly) {
    const terms = termsOf(query), phrase = fold(query);
    const found = map.nodes.filter(n => browseTopic(n.id) === n.id).map(n => {
      const label = n.searchLabel || (n.searchLabel = fold(n.label));
      const all = n.searchText || (n.searchText = label + ' ' + fold(n.terms.join(' ')));
      const match = terms.every(t => all.includes(t));
      const score = label === phrase ? 4 : label.startsWith(phrase) ? 3 :
        terms.every(t => label.includes(t)) ? 2 : match ? 1 : 0;
      return {n, score};
    }).filter(e => e.score >= (eligible.length ? 2 : 1)).sort((a,b) => b.score-a.score || b.n.count-a.n.count).slice(0,5);
    if (found.length) {
      subsection('Topics');
      for (const {n} of found) {
        const b = topicRow({...n, hits:n.count});
        content.append(b);
      }
    }
  } else if (savedOnly) {
    const info = el('div','saved-info');
    if (eligible.length) {
      info.append(button('text-action', 'Copy links', copySaved, 'copy'));
      if (typeof URL.createObjectURL === 'function' && 'download' in document.createElement('a')) {
        info.append(button('text-action', 'Download .txt', downloadSaved, 'download'));
      }
      content.append(info,el('p','related-note','Saved in this tab until you reload. ' +
        (kind || query ? 'Only the links shown below will be exported.' : 'Download or copy these links to keep them.')));
    }
  }
  if (eligible.length) {
    const heading = subsection(savedOnly ? 'Saved links' : 'Links', eligible.length);
    const fit = button('text-action','Show on map',() => {
      showDrawer(false);
      map.fit();
      if (map.byKey) $('stage').focus();
    },'fit');
    fit.title = 'Fit all ' + fmt(eligible.length) + ' matches';
    heading.append(fit);
    appendLinks(eligible);
  } else if (savedOnly && !saved.size) {
    empty('No saved links yet', 'Use the bookmark next to any link to keep it in this tab until you reload.',
      button('more','Browse topics',() => $('topics').click()));
  } else {
    if (kind) {
      empty('No links of this type', 'Try the same search across all link types.',
        button('more','Clear filter',() => { $('kind').value = ''; changeKind(); }));
    } else {
      empty('No matching links', 'Try a different title, topic or domain.',
        button('more','Clear search',() => $('clear').click()));
    }
  }
}

// Compute visibility only when the query, focus or filter changes, never during a frame.
function filterData() {
  if (!query && !savedOnly && !kind && topic < 0) {
    for (const n of map.nodes) n.hits = n.count;
    eligible = map.all;
    return map.unfiltered;
  }
  const type = kind && rows ? rows.kinds.indexOf(kind) : -1;
  const mask = new Uint8Array(map.count);
  const candidates = query ? (near ? discoveries : results) : savedOnly ? [...saved].reverse() :
    topic >= 0 ? map.nodes[topic].members : null;
  eligible = [];
  for (const n of map.nodes) n.hits = 0;
  const size = candidates ? candidates.length : map.count;
  for (let j = 0; j < size; j++) {
    const i = candidates ? candidates[j] : j;
    if (type >= 0 && rows.types[i] !== type) continue;
    if (savedOnly && !saved.has(i)) continue;
    mask[i] = 1;
    eligible.push(i);
    map.nodes[map.leaf[i]].hits++;
  }
  for (let i = map.nodes.length-1; i >= 0; i--) {
    const n = map.nodes[i];
    if (n.parent >= 0) map.nodes[n.parent].hits += n.hits;
  }
  return mask;
}

function render(fit = false) {
  clearTimeout(progressTimer);
  $('searchProgress').hidden = true;
  content.removeAttribute('inert');
  content.removeAttribute('aria-busy');
  const visible = filterData();
  const closest = selected >= 0 && rows ? rows.get(selected)[7].slice(0,8) : [];
  const others = closest.length ? otherSites(selected) : [];
  const varied = others.length > 0 &&
    (others.length !== closest.length || others.some((id,j) => id !== closest[j]));
  if (rows && !varied) sites = false;
  const related = sites ? others : closest;
  map.setState(topic, selected, related, visible, query || savedOnly ? eligible : null);
  if (fit) map.fit();
  map.setHover(-1);
  pressed('atlas', !map.layout);
  pressed('projection', map.layout === 1);
  pressed('topics', !savedOnly);
  pressed('saved', savedOnly);
  $('kind').classList.toggle('filtered', !!kind);
  input.placeholder = savedOnly ? 'Search saved links' : 'Search links and topics';
  $('queryLabel').textContent = input.placeholder;
  $('random').disabled = !rows || !eligible.length;
  $('clear').hidden = !input.value;
  $('shortcut').hidden = !!input.value;
  replaceContent(content);
  keyboard = -1;
  $('rowStatus').textContent = '';
  content.classList.toggle('overview', selected === -1 && topic === -1 && !query && !savedOnly);
  if (selected >= 0 && !rows) content.append(el('p', 'progress', 'Loading link…'));
  else if (selected >= 0) detail(selected, related, varied);
  else if (query || savedOnly) resultList();
  else topicList();
  content.scrollTop = 0;
  const text = fmt(eligible.length) + (eligible.length === 1 ? ' link' : ' links');
  const extra = selected >= 0 ? related.length + ' related' :
    !pending && topic === -1 && !savedOnly && !query && !kind ? map.levels[0].length + ' topics' : '';
  $('count').textContent = selected >= 0 ? '1 link' : pending ? 'Searching…' : text;
  if (extra) $('count').append(el('span','count-separator',' · '),el('span','count-extra',extra));
  $('hint').textContent = selected >= 0 ? 'Lines connect related links' :
    matchMedia('(pointer: coarse)').matches ? 'Drag to pan · Pinch to zoom' : 'Drag to pan · Scroll to zoom';
  const sheet = $('sheet');
  sheet.hidden = selected < 0 && !query && !savedOnly && topic < 0 && !kind;
  const caption = selected >= 0 ? titleOf(selected) || 'Loading link…' : topic >= 0 ? map.nodes[topic].label :
    savedOnly ? 'Saved links' : query ? 'Search results' : titleCase(kind || 'All');
  replaceContent(sheet, el('span', 'row-title', caption), icon('up'));
  if (selected < 0) sheet.insertBefore(el('span', 'total', text), sheet.lastChild);
}

function cancelSearch() {
  clearTimeout(timer);
  clearTimeout(progressTimer);
  token++;
  pendingPosition = null;
  $('searchProgress').hidden = true;
  pending = false;
  results = [];
  discoveries = [];
}

// Keep only the newest query while the worker is busy. Older replies never
// replace the current search, even if a reader clears the field or navigates.
async function runSearch() {
  if (searching || !rows) return;
  searching = true;
  try {
    while (pending) {
      const current = token;
      const relevance = await rows.search(query);
      if (current !== token) continue;
      pending = false;
      results = [];
      for (let i=0; i<relevance.length; i++) if (relevance[i]) results.push(i);
      results.sort((a,b) => relevance[b] - relevance[a]);
      discoveries = discover(results);
      render();
      if (pendingPosition) {
        restorePosition(pendingPosition);
        pendingPosition = null;
      }
      if (submitQuery === current && document.activeElement === input) {
        const first = content.querySelector('button.row');
        if (first) { first.click(); input.blur(); }
      }
    }
  } catch (e) {
    pending = false;
    fail(e);
  } finally {
    searching = false;
  }
}

function requestSearch() {
  cancelSearch();
  pending = true;
  if (rows) timer = setTimeout(runSearch, 20);
}

function inputChanged() {
  const wasSearching = !!query && selected === -1;
  near = false;
  shown = pageSize;
  query = input.value.trim();
  topic = selected = -1;
  trail.length = 0;
  if (query) {
    requestSearch();
    if (!wasSearching) map.move(map.whole.x, map.whole.y, 1);
    // Keep the last frame in place while the search catches up. Replacing
    // every dot and row twice per keypress produces a distracting flash.
    content.setAttribute('aria-busy','true');
    content.setAttribute('inert','');
    $('random').disabled = true;
    $('clear').hidden = false;
    $('shortcut').hidden = true;
    progressTimer = setTimeout(() => {
      if (!pending) return;
      const message = rows ? 'Searching…' : 'Preparing search…';
      $('count').textContent = $('progressLabel').textContent = message;
      $('indexProgress').hidden = !!rows;
      $('searchProgress').hidden = false;
    }, 180);
  } else {
    cancelSearch();
    render(!wasSearching);
  }
  setRoute(true);
}

function changeKind() {
  kind = $('kind').value;
  shown = pageSize;
  selected = -1;
  trail.length = 0;
  render(true);
  setRoute();
}

// Expand the strongest literal matches through the precomputed cosine graph.
// Repeated votes count. A result never appears in both lists.
function discover(hits) {
  const matched = new Uint8Array(map.count);
  for (const i of hits) matched[i] = 1;
  const votes = new Map();
  for (let rank = 0; rank < Math.min(hits.length, 100); rank++) {
    const neighbors = rows.get(hits[rank])[7];
    for (let j = 0; j < Math.min(8,neighbors.length); j++) {
      const id = neighbors[j];
      if (matched[id]) continue;
      const weight = 1 / ((1 + rank * .065) * Math.sqrt(1 + j));
      votes.set(id, (votes.get(id) || 0) + weight);
    }
  }
  return [...votes.keys()].sort((a,b) => votes.get(b) - votes.get(a));
}

async function loadRecords() {
  try {
    const meter = $('indexProgress');
    meter.max = scene.count;
    meter.value = 0;
    rows = await new LinkStore(scene, count => { meter.value = count; }).open();
    $('kind').disabled = false;
    // Keep the current pan, projection, search and drawer intact. A reader
    // can interact with the map while the index is still being built.
    render();
    document.body.dataset.ready = 'true';
    document.body.dataset.indexed = 'true';
    if (pending) runSearch();
  } catch (err) {
    fail(err);
  }
}

function bindings() {
  // Keyboard navigation should not have to wait for the camera to settle.
  const pointer = () => { map.byKey = false; };
  window.addEventListener('keydown', () => { map.byKey = true; }, true);
  for (const type of ['pointerdown','mousedown','touchstart','wheel']) {
    window.addEventListener(type, pointer, {capture:true, passive:true});
  }
  $('skip').onclick = () => { showDrawer(false); $('stage').focus(); };
  $('brand').onclick = () => {
    kind = $('kind').value = '';
    goTopic(-1);
  };
  const dialog = $('about');
  const nativeDialog = typeof dialog.showModal === 'function' && typeof dialog.close === 'function';
  $('info').onclick = () => {
    if (nativeDialog) return dialog.showModal();
    dialog.classList.add('fallback');
    dialog.setAttribute('open', '');
    $('close').focus();
  };
  $('close').onclick = () => {
    if (nativeDialog) return dialog.close();
    dialog.removeAttribute('open');
    $('info').focus();
  };
  dialog.onclick = e => {
    if (e.target === dialog && (e.offsetX < 0 || e.offsetY < 0 ||
        e.offsetX > dialog.offsetWidth || e.offsetY > dialog.offsetHeight)) $('close').click();
  };
  if (window.visualViewport) window.visualViewport.addEventListener('resize', fitDrawer);
  $('collapse').onclick = () => { showSidebar(false); if (map.byKey) $('reveal').focus(); };
  $('reveal').onclick = () => { showSidebar(true); if (map.byKey) $('collapse').focus(); };
  $('fold').onclick = () => showDrawer(!document.body.classList.contains('open'));
  $('sheet').onclick = () => { showDrawer(true); focusHeading(); };
  $('topics').onclick = () => { goTopic(-1); if (narrow.matches) showDrawer(true); };
  $('saved').onclick = () => {
    savedOnly = true;
    shown = pageSize;
    selected = topic = -1;
    trail.length = 0;
    input.value = query = '';
    cancelSearch();
    render(true);
    setRoute();
    if (narrow.matches) showDrawer(true);
  };
  $('kind').onchange = changeKind;
  $('clear').onclick = () => { input.value = ''; inputChanged(); input.focus(); };
  input.onfocus = () => { if (narrow.matches) showDrawer(true); };
  input.onblur = () => {
    const current = content.querySelector('.row.key');
    if (current) {
      current.classList.remove('key');
      if (current.onblur) current.onblur();
    }
    keyboard = -1;
    $('rowStatus').textContent = '';
  };
  let composing = false;
  input.addEventListener('compositionstart', () => { composing = true; });
  input.oninput = e => {
    if (!composing && !e.isComposing && input.value.trim() !== query) inputChanged();
  };
  input.addEventListener('compositionend', () => {
    composing = false;
    if (input.value.trim() !== query) inputChanged();
  });
  input.onkeydown = e => {
    if (composing || e.isComposing || e.keyCode === 229) return;
    if (pending && ['ArrowDown','ArrowUp','Enter'].includes(e.key)) {
      e.preventDefault();
      if (e.key === 'Enter') submitQuery = token;
      return;
    }
    if (e.key === 'Escape') {
      e.stopPropagation();
      e.preventDefault();
      if (input.value) { input.value = ''; inputChanged(); }
      else { input.blur(); showDrawer(false); }
    } else if (['ArrowDown','ArrowUp','Enter'].includes(e.key)) {
      const buttons = [...content.querySelectorAll('button.row')];
      if (!buttons.length) return;
      e.preventDefault();
      if (e.key === 'Enter') { buttons[Math.max(keyboard,0)].click(); input.blur(); return; }
      if (buttons[keyboard]) {
        buttons[keyboard].classList.remove('key');
        if (buttons[keyboard].onblur) buttons[keyboard].onblur();
      }
      keyboard = Math.min(buttons.length - 1, Math.max(0, keyboard + (e.key === 'ArrowDown' ? 1 : -1)));
      buttons[keyboard].classList.add('key');
      buttons[keyboard].scrollIntoView({block:'nearest'});
      if (buttons[keyboard].onfocus) buttons[keyboard].onfocus();
      const current = buttons[keyboard].querySelector('.row-title, .link-title');
      $('rowStatus').textContent = (keyboard+1) + ' of ' + buttons.length + '. ' + current.textContent;
    }
  };
  $('labels').onclick = () => {
    map.showNames = !map.showNames;
    map.schedule();
    pressed('labels',map.showNames);
  };
  $('random').onclick = () => {
    let i = Math.floor(Math.random()*eligible.length);
    if (eligible[i] === selected) i = (i+1) % eligible.length;
    if (eligible.length) pick(eligible[i], true);
  };
  for (const [i,id] of ['atlas','projection'].entries()) {
    $(id).onclick = () => {
      if (map.layout === i) { map.fit(); return; }
      map.project(i);
      pressed('atlas',i === 0);
      pressed('projection',i === 1);
      setRoute();
    };
  }
  $('in').onclick = () => map.zoomAt(1.45);
  $('out').onclick = () => map.zoomAt(1/1.45);
  $('fit').onclick = () => map.fit();
  $('zoom').onclick = () => map.move(map.whole.x, map.whole.y, 1);
  window.addEventListener('keydown', e => {
    if (dialog.hasAttribute('open')) {
      if (!nativeDialog && e.key === 'Escape') $('close').click();
      if (!nativeDialog && e.key === 'Tab') { e.preventDefault(); $('close').focus(); }
      return;
    }
    if (e.ctrlKey || e.metaKey || e.altKey ||
        ['INPUT','TEXTAREA','SELECT'].includes(document.activeElement.tagName)) return;
    if (e.key === '/') { e.preventDefault(); showSidebar(true); input.focus(); input.select(); }
    else if (e.key.toLowerCase() === 'b') {
      if (narrow.matches) $('fold').click();
      else $(document.body.classList.contains('wide') ? 'reveal' : 'collapse').click();
    }
    else if (e.key.startsWith('Arrow') && !document.body.classList.contains('open') &&
        (e.target === document.body || $('stage').contains(e.target))) {
      e.preventDefault();
      const step = (e.shiftKey ? 180 : 60)/map.scale;
      const dx = (e.key === 'ArrowRight') - (e.key === 'ArrowLeft');
      const dy = (e.key === 'ArrowDown') - (e.key === 'ArrowUp');
      map.move(map.cx+dx*step, map.cy+dy*step, map.zoom, false);
      map.constrain();
    }
    else if (e.key === 'Escape') back();
    else if (e.key === '0') map.fit();
    else if (e.key === '+' || e.key === '=') map.zoomAt(1.45);
    else if (e.key === '-') map.zoomAt(1/1.45);
    else if (e.key.toLowerCase() === 'r') $('random').click();
    else if (e.key.toLowerCase() === 'l') $('labels').click();
    else if (e.key === '?') $('info').click();
  });
  window.addEventListener('hashchange', fromRoute);
  const layoutChanged = () => { showSidebar(true); showDrawer(false); fitDrawer(); };
  if (narrow.addEventListener) narrow.addEventListener('change', layoutChanged);
  else narrow.addListener(layoutChanged);
}

function fail(err) {
  console.error(err);
  $('loading').textContent = 'Could not load the complete atlas. ' + err.message;
  $('loading').hidden = false;
}

async function start() {
  for (const e of document.querySelectorAll('[data-icon]')) e.prepend(icon(e.dataset.icon));
  scene = JSON.parse(utf8.decode(await unzip(decode($('scene').textContent))));
  $('scene').remove();
  // Restore the original public link numbers. New addresses have string IDs.
  if (scene.linkIds) scene.linkIds.forEach((key, i, ids) => {
    if (typeof key === 'number') ids[i] += i;
  });
  replaceContent($('projection'), icon('plot'), viewName());
  replaceContent($('projectionName'), icon('plot'), viewName());
  map = new LinkMap(scene, {canvasOnly,topic:goTopic,point:pick,title:titleOf,hover:tooltip,
    highlight:highlightRow,
    blank:() => { if (selected >= 0) back(); }});
  delete scene.points;
  $('aboutText').textContent = fmt(map.count) + ' links  ·  ' +
    map.levels.map(a => a.length).join(' → ') + ' topics across ' +
    (map.depth+1) + (map.depth ? ' levels' : ' level');
  $('buildInfo').textContent = 'Local models · ' + ({
    fast:'Blink multilingual + Blink English', compact:'Blink multilingual + Blink English + EmbeddingGemma 256', hybrid:'Blink multilingual + Blink English + EmbeddingGemma',
    gemma:'EmbeddingGemma', qwen3:'Qwen3 Embedding 0.6B', 'jina-nano':'Jina v5 nano', 'jina-small':'Jina v5 small', blink:'Blink multilingual', 'blink-en':'Blink English', granite:'Granite multilingual',
  })[scene.model] + '. ' + (scene.guided ? 'Broad topics use an editable catalog. ' : '') +
    (scene.labels === 'qwen' ? 'Qwen and extracted terms supply the labels.' : 'Labels come from recurring terms.') +
    ' Topic names and recommendations can be inaccurate.';
  for (const k of scene.kinds) $('kind').append(new Option(titleCase(k), k));
  input.disabled = false;
  bindings();
  if (location.hash) fromRoute();
  else render(false);
  $('loading').hidden = true;
  document.body.dataset.map = 'true';
  loadRecords();
}

start().catch(fail);
