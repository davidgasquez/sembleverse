// The same index runs in a worker or in short slices on the page. Store the
// three searchable fields only. Link details live in a single UTF-8 byte pool.
function matchWord(word) {
  // Match short abbreviations like AI as words, not substrings of "said".
  if (word.length <= 2 && /^[a-z0-9]+$/.test(word)) {
    const match = new RegExp('(?:^|[^a-z0-9])' + word + '(?:[^a-z0-9]|$)');
    return s => match.test(s);
  }
  return s => s.includes(word);
}

class TextIndex {
  constructor(kinds) {
    this.kinds = new Map(kinds.map((kind, i) => [kind, i]));
    this.titles = [];
    this.hosts = [];
    this.bodies = [];
    this.bonus = [];
  }

  add(bytes) {
    const parsed = JSON.parse(utf8.decode(bytes));
    const n = parsed.length;
    const offsets = new Uint32Array(n + 1);
    const types = new Uint32Array(n);
    const saves = new Float64Array(n);
    const connections = new Float64Array(n);
    // Each block is [row,\nrow,\n...row]. JSON escapes newlines within strings.
    offsets[0] = 1;
    for (let i = 0; i < n; i++) {
      if (i + 1 < n) {
        offsets[i + 1] = bytes.indexOf(10, offsets[i]) + 1;
        if (!offsets[i + 1]) throw Error('Invalid link separator');
      }
      const row = parsed[i];
      this.titles.push(normalized(row[0]));
      this.hosts.push(normalized(row[2]));
      this.bodies.push(normalized(row[3] + ' ' + row[1]));
      this.bonus.push(Math.min(7, Math.log2(1 + row[5] + row[6])));
      types[i] = this.kinds.get(row[4] || 'other');
      saves[i] = row[5];
      connections[i] = row[6];
    }
    offsets[n] = bytes.length + 1;
    return {bytes, offsets, types, saves, connections};
  }

  async search(query, pause) {
    const matches = termsOf(query).map(matchWord);
    const phrase = fold(query);
    const scores = new Float32Array(this.titles.length);
    if (!matches.length) return scores;
    let since = performance.now();
    for (let i = 0; i < scores.length; i++) {
      if (pause && !(i % 1024) && performance.now() - since >= 5) {
        await pause();
        since = performance.now();
      }
      const title = this.titles[i], host = this.hosts[i];
      let score = this.bonus[i];
      for (const match of matches) {
        if (match(title)) score += 12;
        else if (match(host)) score += 8;
        else if (match(this.bodies[i])) score += 1;
        else { score = 0; break; }
      }
      if (!score) continue;
      if (title === phrase || host === phrase) score += 24;
      else if (title.startsWith(phrase)) score += 8;
      else if (title.includes(phrase)) score += 4;
      scores[i] = score;
    }
    return scores;
  }
}

if (typeof document === 'undefined') {
  let index;
  self.onmessage = async ({data}) => {
    try {
      if (data.init) index = new TextIndex(data.init);
      const result = data.block
        ? index.add(await unzip(unarmor(data.block)))
        : {scores:await index.search(data.query)};
      self.postMessage(result, Object.values(result).map(x => x.buffer));
    } catch (e) {
      self.postMessage({error:e.message});
    }
  };
}
