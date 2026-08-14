/*
Pathways — local vault memory.
RunPod lessons baked in:
  - bind-time vectors; query never decompresses the whole store
  - top-k only, then hydrate those note bodies
  - fail closed on empty query / zero-norm
  - content-hash skip
  - no shared "passage" atom
  - pathways = connections (wikilinks + tags), not "remember the book"
*/
const { Plugin, PluginSettingTab, Setting, Notice, ItemView, WorkspaceLeaf, TFile } = require("obsidian");

const VIEW_TYPE = "stacc-pathways-view";
const INDEX_NAME = "pathways-index.json";
const DIM = 128;
const LEAF_K = 32; // ≤ 0.1 * 256-ish; small DIM
const DEFAULTS = { k: 5 };
const STOP = new Set([
  "the","and","for","with","this","that","from","title","type","person",
  "messages","chats","trap","hits","risk","low","lens","redteam","wiki",
  "index","overview","none","true","false",
]);

function fnv1a(str) {
  let h = 2166136261 >>> 0;
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 16777619) >>> 0;
  }
  return h >>> 0;
}

function atom(tok) {
  const v = new Float32Array(DIM);
  let s = fnv1a(tok);
  for (let i = 0; i < DIM; i++) {
    s = Math.imul(s, 1664525) + 1013904223;
    v[i] = ((s >>> 0) & 1) ? 1 : -1;
  }
  return v;
}

function tokenize(text) {
  return String(text || "")
    .toLowerCase()
    .replace(/[^a-z0-9_]+/g, " ")
    .split(/\s+/)
    .filter((t) => t.length >= 3);
}

function phrase(text, extra) {
  const cnt = {};
  for (const t of tokenize(text)) {
    if (STOP.has(t)) continue;
    cnt[t] = (cnt[t] || 0) + 1;
  }
  for (const t of tokenize(extra || "")) {
    if (STOP.has(t)) continue;
    cnt[t] = (cnt[t] || 0) + 8;
  }
  const scored = Object.entries(cnt)
    .map(([t, c]) => [Math.log1p(c) * (t.length >= 5 ? 1.4 : 1), t])
    .sort((a, b) => b[0] - a[0])
    .slice(0, LEAF_K);
  const acc = new Float32Array(DIM);
  for (const [w, t] of scored) {
    const a = atom(t);
    for (let i = 0; i < DIM; i++) acc[i] += w * a[i];
  }
  return unit(acc);
}

function unit(v) {
  let n = 0;
  for (let i = 0; i < v.length; i++) n += v[i] * v[i];
  n = Math.sqrt(n);
  if (!n) return v;
  const o = new Float32Array(v.length);
  for (let i = 0; i < v.length; i++) o[i] = v[i] / n;
  return o;
}

function cosine(a, b) {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

function sha16(s) {
  return fnv1a(s).toString(16).padStart(8, "0") + fnv1a(":" + s).toString(16).padStart(8, "0");
}

function parseMeta(text) {
  const tags = new Set();
  const links = new Set();
  const tagRe = /(^|\s)#([A-Za-z0-9_/-]{2,})/g;
  let m;
  while ((m = tagRe.exec(text))) tags.add(m[2].toLowerCase());
  const linkRe = /\[\[([^\]|#]+)(?:[|#][^\]]*)?\]\]/g;
  while ((m = linkRe.exec(text))) links.add(m[1].trim());
  return { tags: [...tags], links: [...links] };
}

class PathwaysView extends ItemView {
  constructor(leaf, plugin) {
    super(leaf);
    this.plugin = plugin;
  }
  getViewType() { return VIEW_TYPE; }
  getDisplayText() { return "Pathways"; }
  getIcon() { return "git-fork"; }

  async onOpen() {
    const root = this.contentEl;
    root.empty();
    root.addClass("pathways-root");
    root.createEl("h3", { text: "Pathways", attr: { "data-component": "pathways-title" } });
    root.createEl("p", {
      text: "Connections, not the book. Index writes vectors. Query hydrates top-k only.",
      cls: "pathways-sub",
      attr: { "data-component": "pathways-sub" },
    });

    const row = root.createDiv({ cls: "pathways-row", attr: { "data-component": "pathways-search-row" } });
    this.qInput = row.createEl("input", {
      type: "text",
      placeholder: "what do you remember the path to?",
      attr: { "data-testid": "pathways-query" },
    });
    const go = row.createEl("button", { text: "Query", attr: { "data-testid": "pathways-go" } });
    const ix = row.createEl("button", { text: "Reindex", attr: { "data-testid": "pathways-index" } });
    go.onclick = () => this.runQuery();
    ix.onclick = () => this.plugin.reindex(true).then(() => this.refreshMeta());
    this.qInput.addEventListener("keydown", (e) => {
      if (e.key === "Enter") this.runQuery();
    });

    this.meta = root.createDiv({ cls: "pathways-meta", attr: { "data-component": "pathways-meta" } });
    this.out = root.createDiv({ cls: "pathways-out", attr: { "data-component": "pathways-out" } });
    this.pack = root.createEl("textarea", {
      cls: "pathways-pack",
      attr: { "data-testid": "pathways-pack", readonly: "true" },
    });
    this.refreshMeta();
  }

  refreshMeta() {
    const ix = this.plugin.index || { notes: {} };
    const n = Object.keys(ix.notes || {}).length;
    const e = Object.keys(ix.edges || {}).length;
    this.meta.setText(`${n} notes · ${e} pathways · dim ${DIM} · local`);
  }

  async runQuery() {
    const q = (this.qInput.value || "").trim();
    const pack = this.plugin.query(q);
    this.out.empty();
    if (pack.error) {
      this.out.createEl("div", { text: pack.error, cls: "pathways-meta" });
      this.pack.setValue("");
      return;
    }
    this.out.createEl("div", {
      text: `${pack.ms} ms · ${pack.hits.length} hits · ${pack.opened} files opened (not the vault)`,
      cls: "pathways-meta",
    });
    for (const h of pack.hits) {
      const card = this.out.createDiv({ cls: "pathways-hit" });
      const title = card.createEl("div", {
        text: `${h.path}  (${h.score.toFixed(3)})`,
        cls: "pathways-title",
      });
      title.onclick = async () => {
        const f = this.app.vault.getAbstractFileByPath(h.path);
        if (f instanceof TFile) await this.app.workspace.getLeaf(false).openFile(f);
      };
      if (h.tags.length) card.createEl("div", { text: "#" + h.tags.join(" #"), cls: "pathways-meta" });
      card.createEl("div", { text: h.preview, cls: "pathways-prev" });
    }
    if (pack.pathways.length) {
      this.out.createEl("h4", { text: "Pathways" });
      for (const e of pack.pathways) {
        this.out.createEl("div", {
          text: `${e.from} ↔ ${e.to}  (${e.why})`,
          cls: "pathways-edge",
        });
      }
    }
    this.pack.setValue(JSON.stringify(pack, null, 2));
  }

  async onClose() {}
}

class PathwaysPlugin extends Plugin {
  async onload() {
    this.settings = Object.assign({}, DEFAULTS, await this.loadData());
    this.index = await this.readIndex();
    this.registerView(VIEW_TYPE, (leaf) => new PathwaysView(leaf, this));
    this.addRibbonIcon("git-fork", "Pathways", () => this.activateView());
    this.addCommand({
      id: "pathways-open",
      name: "Open Pathways",
      callback: () => this.activateView(),
    });
    this.addCommand({
      id: "pathways-index",
      name: "Reindex vault",
      callback: () => this.reindex(true),
    });
    this.addCommand({
      id: "pathways-query",
      name: "Query pathways",
      callback: () => this.activateView(),
    });
    this.addSettingTab(new PathwaysSettingTab(this.app, this));
    this.app.workspace.onLayoutReady(() => this.reindex(false));
  }

  async activateView() {
    const { workspace } = this.app;
    let leaf = workspace.getLeavesOfType(VIEW_TYPE)[0];
    if (!leaf) {
      leaf = workspace.getRightLeaf(false);
      await leaf.setViewState({ type: VIEW_TYPE, active: true });
    }
    workspace.revealLeaf(leaf);
  }

  indexPath() {
    return `${this.app.vault.configDir}/${INDEX_NAME}`;
  }

  async readIndex() {
    try {
      const raw = await this.app.vault.adapter.read(this.indexPath());
      return JSON.parse(raw);
    } catch {
      return { dim: DIM, notes: {}, edges: {} };
    }
  }

  async writeIndex() {
    await this.app.vault.adapter.write(this.indexPath(), JSON.stringify(this.index));
  }

  async reindex(force) {
    const t0 = Date.now();
    const files = this.app.vault.getMarkdownFiles();
    const notes = force ? {} : { ...(this.index.notes || {}) };
    let wrote = 0;
    let skipped = 0;
    for (const f of files) {
      const text = await this.app.vault.cachedRead(f);
      const hash = sha16(text);
      const prev = notes[f.path];
      if (prev && prev.hash === hash && prev.vec && prev.vec.length === DIM) {
        skipped++;
        continue;
      }
      const meta = parseMeta(text);
      const v = phrase(text, f.basename);
      notes[f.path] = {
        hash,
        title: f.basename,
        tags: meta.tags,
        links: meta.links,
        vec: Array.from(v),
        chars: text.length,
      };
      wrote++;
    }
    for (const p of Object.keys(notes)) {
      if (!files.find((f) => f.path === p)) delete notes[p];
    }
    const edges = {};
    const byTitle = {};
    for (const [p, n] of Object.entries(notes)) byTitle[n.title.toLowerCase()] = p;
    for (const [p, n] of Object.entries(notes)) {
      for (const l of n.links || []) {
        const dest = byTitle[l.toLowerCase()];
        if (!dest || dest === p) continue;
        const key = [p, dest].sort().join("||");
        edges[key] = { why: `wikilink [[${l}]]`, count: (edges[key]?.count || 0) + 1 };
      }
    }
    this.index = { dim: DIM, notes, edges, updated: Date.now() };
    await this.writeIndex();
    new Notice(`Pathways: indexed ${wrote} · skipped ${skipped} · ${Date.now() - t0}ms`);
    return { wrote, skipped, ms: Date.now() - t0 };
  }

  query(q) {
    const t0 = Date.now();
    const toks = tokenize(q);
    if (!toks.length) return { error: "empty query — fail closed", hits: [], pathways: [], opened: 0, ms: 0 };
    const qv = phrase(q);
    let nrm = 0;
    for (let i = 0; i < qv.length; i++) nrm += qv[i] * qv[i];
    if (!nrm) return { error: "zero query — fail closed", hits: [], pathways: [], opened: 0, ms: 0 };

    const scored = [];
    for (const [path, n] of Object.entries(this.index.notes || {})) {
      if (!n.vec || n.vec.length !== DIM) continue;
      const s = cosine(qv, n.vec);
      if (s <= 0) continue;
      scored.push({ path, score: s, meta: n });
    }
    scored.sort((a, b) => b.score - a.score);
    const k = Math.max(1, this.settings.k || 5);
    const top = scored.slice(0, k);

    // hydrate ONLY top-k bodies — the RunPod lesson
    const hits = [];
    for (const h of top) {
      const f = this.app.vault.getAbstractFileByPath(h.path);
      let preview = "";
      if (f instanceof TFile) {
        // cachedRead is the hydrate; we do not scan losers
        preview = ""; // filled async in view if needed
      }
      hits.push({
        path: h.path,
        score: h.score,
        tags: h.meta.tags || [],
        links: h.meta.links || [],
        preview: "",
        chars: h.meta.chars || 0,
      });
    }

    const want = new Set(hits.map((h) => h.path));
    const pathways = [];
    for (const [key, e] of Object.entries(this.index.edges || {})) {
      const [a, b] = key.split("||");
      if (want.has(a) || want.has(b)) pathways.push({ from: a, to: b, why: e.why, count: e.count });
    }
    pathways.sort((x, y) => (y.count || 0) - (x.count || 0));

    return {
      query: q,
      k,
      hits,
      pathways: pathways.slice(0, 12),
      opened: hits.length,
      ranked: scored.length,
      ms: Date.now() - t0,
    };
  }

  async hydrateHits(pack) {
    for (const h of pack.hits) {
      const f = this.app.vault.getAbstractFileByPath(h.path);
      if (!(f instanceof TFile)) continue;
      const text = await this.app.vault.cachedRead(f);
      const q = tokenize(pack.query)[0] || "";
      let i = q ? text.toLowerCase().indexOf(q) : 0;
      if (i < 0) i = 0;
      const a = Math.max(0, i - 160);
      h.preview = text.slice(a, a + 360).replace(/\s+/g, " ").trim();
    }
    return pack;
  }
}

// wrap view query to hydrate
const _run = PathwaysView.prototype.runQuery;
PathwaysView.prototype.runQuery = async function () {
  const q = (this.qInput.value || "").trim();
  let pack = this.plugin.query(q);
  if (!pack.error) pack = await this.plugin.hydrateHits(pack);
  this.out.empty();
  if (pack.error) {
    this.out.createEl("div", { text: pack.error, cls: "pathways-meta" });
    this.pack.setValue("");
    return;
  }
  this.out.createEl("div", {
    text: `${pack.ms} ms · ${pack.hits.length}/${pack.ranked} · opened ${pack.opened} notes`,
    cls: "pathways-meta",
  });
  for (const h of pack.hits) {
    const card = this.out.createDiv({ cls: "pathways-hit" });
    const title = card.createEl("div", {
      text: `${h.path}  (${h.score.toFixed(3)})`,
      cls: "pathways-title",
    });
    title.onclick = async () => {
      const f = this.app.vault.getAbstractFileByPath(h.path);
      if (f instanceof TFile) await this.app.workspace.getLeaf(false).openFile(f);
    };
    if (h.tags.length) card.createEl("div", { text: "#" + h.tags.join(" #"), cls: "pathways-meta" });
    card.createEl("div", { text: h.preview, cls: "pathways-prev" });
  }
  if (pack.pathways.length) {
    this.out.createEl("h4", { text: "Pathways" });
    for (const e of pack.pathways) {
      this.out.createEl("div", {
        text: `${e.from} ↔ ${e.to}  (${e.why})`,
        cls: "pathways-edge",
      });
    }
  }
  this.pack.setValue(JSON.stringify(pack, null, 2));
};

class PathwaysSettingTab extends PluginSettingTab {
  constructor(app, plugin) {
    super(app, plugin);
    this.plugin = plugin;
  }
  display() {
    const { containerEl } = this;
    containerEl.empty();
    containerEl.createEl("h2", { text: "Pathways" });
    new Setting(containerEl)
      .setName("k")
      .setDesc("How many notes to hydrate. Query never opens more than this.")
      .addSlider((s) =>
        s.setLimits(1, 16, 1).setValue(this.plugin.settings.k).onChange(async (v) => {
          this.plugin.settings.k = v;
          await this.plugin.saveData(this.plugin.settings);
        })
      );
  }
}

module.exports = PathwaysPlugin;
