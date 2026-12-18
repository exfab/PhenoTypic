/*
 * Measurements reference: search, filters, sorting, hash state and a detail
 * drawer for the three column tables (Measurement outputs, Quality control,
 * Metadata).
 *
 * The page is a plain Sphinx list-table, complete without JavaScript
 * (`table.pht-coltable.pht-coltable-{outputs|quality-control|metadata}`). This
 * script enhances that DOM and joins each body row to the page's
 * `<script type="application/json" class="pht-coltable-data">` block by the
 * header text in the row's first-cell <code>. The markup contract lives in
 * docs/superpowers/plans/2026-12-14-measurements-reference-tables/plan.md.
 *
 * The drawer never renders JSON as markup. Descriptions, notes and links are
 * clones of nodes Sphinx already rendered on the page; the JSON's prose fields
 * (`summary`, `facts`, parameter `desc`, `placeholders`) are HTML the generator
 * escaped, so they are inserted as such. Everything else goes in as text.
 *
 * On a page without `table.pht-coltable` the script returns at once.
 */
(function () {
  "use strict";

  var TABLE_TITLES = {
    outputs: "Measurement outputs",
    "quality-control": "Quality control",
    metadata: "Metadata",
  };
  var TABLE_DOCS = {
    outputs: "outputs",
    "quality-control": "quality_control",
    metadata: "metadata",
  };
  // Controls per page (spec section 8.2). The values come from the data.
  var CONTROLS = {
    outputs: { selects: ["op", "unit"], chips: ["stage", "tier"],
      placeholder: "Search columns, e.g. area, circularity, lag" },
    "quality-control": { selects: ["op"], chips: ["stage"],
      placeholder: "Search checks, e.g. edge, saturation, flag" },
    metadata: { selects: ["rembi"], chips: ["group"],
      placeholder: "Search metadata, e.g. strain, media, time" },
  };
  // Header text -> role, for the columns after Column and Description.
  var ROLES = {
    unit: "unit", operation: "op", "derived from": "from", tier: "tier",
    stage: "stage", group: "group", "written by": "writtenby",
    "rembi module": "rembi",
  };
  var NO_HIGHLIGHT = "script,style,.math,mjx-container,.MathJax,.pht-copy,.pht-extra";

  // ---------------------------------------------------------------- helpers

  function h(tag, attrs) {
    var el = document.createElement(tag);
    if (attrs) {
      Object.keys(attrs).forEach(function (k) {
        var v = attrs[k];
        if (v === null || v === undefined || v === false) return;
        if (k === "text") el.textContent = v;
        else if (k === "html") el.innerHTML = v;
        else if (k === "className") el.className = v;
        else el.setAttribute(k, v === true ? "" : String(v));
      });
    }
    for (var i = 2; i < arguments.length; i++) {
      var c = arguments[i];
      if (c === null || c === undefined || c === false) continue;
      if (Array.isArray(c)) c.forEach(function (x) { if (x) el.appendChild(x); });
      else el.appendChild(typeof c === "string" ? document.createTextNode(c) : c);
    }
    return el;
  }

  function text(node) {
    return (node ? node.textContent : "").replace(/\s+/g, " ").trim();
  }

  function asArray(v) {
    return Array.isArray(v) ? v : [];
  }

  function uniq(values) {
    var seen = new Set();
    var out = [];
    values.forEach(function (v) {
      if (v === "" || v === null || v === undefined || seen.has(v)) return;
      seen.add(v);
      out.push(v);
    });
    return out;
  }

  function compareText(a, b) {
    return String(a).localeCompare(String(b), undefined, { numeric: true, sensitivity: "base" });
  }

  function camelWords(s) {
    return String(s).replace(/([a-z0-9])([A-Z])/g, "$1 $2");
  }

  function capitalise(s) {
    s = String(s || "");
    return s.charAt(0).toUpperCase() + s.slice(1);
  }

  function decode(s) {
    try {
      return decodeURIComponent(s);
    } catch (e) {
      return null;
    }
  }

  // A sibling page of the measurements reference (outputs.html, ...).
  function siblingHref(table, hash) {
    var doc = TABLE_DOCS[table] || table;
    var dirStyle = /\/$/.test(window.location.pathname);
    return (dirStyle ? "../" + doc + "/" : doc + ".html") + (hash || "");
  }

  // Remove <mark> highlighting from a subtree, restoring its text nodes.
  function unmark(root) {
    var marks = root.querySelectorAll("mark.pht-hl");
    if (!marks.length) return;
    var parents = new Set();
    marks.forEach(function (m) {
      parents.add(m.parentNode);
      m.replaceWith(document.createTextNode(m.textContent));
    });
    parents.forEach(function (p) { if (p) p.normalize(); });
  }

  // Wrap every case-insensitive occurrence of `q` in a text node of `root`.
  function highlight(root, q) {
    if (!q) return;
    var walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT, {
      acceptNode: function (n) {
        var p = n.parentElement;
        if (!p || p.closest(NO_HIGHLIGHT)) return NodeFilter.FILTER_REJECT;
        return n.nodeValue.toLowerCase().indexOf(q) >= 0
          ? NodeFilter.FILTER_ACCEPT : NodeFilter.FILTER_SKIP;
      },
    });
    var nodes = [];
    while (walker.nextNode()) nodes.push(walker.currentNode);
    nodes.forEach(function (n) {
      var s = n.nodeValue;
      var lower = s.toLowerCase();
      var frag = document.createDocumentFragment();
      var at = 0;
      var i = lower.indexOf(q);
      while (i >= 0) {
        if (i > at) frag.appendChild(document.createTextNode(s.slice(at, i)));
        frag.appendChild(h("mark", { className: "pht-hl", text: s.slice(i, i + q.length) }));
        at = i + q.length;
        i = lower.indexOf(q, at);
      }
      if (at < s.length) frag.appendChild(document.createTextNode(s.slice(at)));
      n.replaceWith(frag);
    });
  }

  // Line-break opportunities in a header: after "_" and "-", before "<", and
  // at a lower-to-upper camel-case boundary. Long pattern headers then wrap
  // at word joints instead of forcing a wide Column cell.
  function breakAfter(full, i) {
    var c = full.charAt(i);
    var next = full.charAt(i + 1);
    if (!next) return false;
    return c === "_" || c === "-" || next === "<" || (/[a-z0-9>]/.test(c) && /[A-Z]/.test(next));
  }

  function appendBreakable(parent, full, start, end) {
    var buf = "";
    for (var i = start; i < end; i++) {
      buf += full.charAt(i);
      if (breakAfter(full, i)) {
        parent.appendChild(document.createTextNode(buf));
        parent.appendChild(document.createElement("wbr"));
        buf = "";
      }
    }
    if (buf) parent.appendChild(document.createTextNode(buf));
  }

  // Rewrite a header <code>: break opportunities, plus <mark> on every match
  // of `q` (which may span a break). Its textContent stays the header.
  function renderHeader(code, header, q) {
    code.textContent = "";
    var lower = header.toLowerCase();
    var at = 0;
    var i = q ? lower.indexOf(q) : -1;
    while (i >= 0) {
      appendBreakable(code, header, at, i);
      var m = h("mark", { className: "pht-hl" });
      appendBreakable(m, header, i, i + q.length);
      code.appendChild(m);
      at = i + q.length;
      i = lower.indexOf(q, at);
    }
    appendBreakable(code, header, at, header.length);
  }

  // A deep clone safe to put elsewhere on the page: no duplicate ids, no
  // search marks, no copy buttons.
  function cloneClean(node) {
    var c = node.cloneNode(true);
    if (c.nodeType !== 1) return c;
    unmark(c);
    c.querySelectorAll(".pht-copy").forEach(function (b) { b.remove(); });
    if (c.hasAttribute("id")) c.removeAttribute("id");
    c.querySelectorAll("[id]").forEach(function (e) { e.removeAttribute("id"); });
    return c;
  }

  // ------------------------------------------------------------------- init

  function readData() {
    var block = document.querySelector("script.pht-coltable-data");
    if (!block) return null;
    try {
      var data = JSON.parse(block.textContent);
      if (!data || typeof data !== "object") return null;
      data.columns = data.columns && typeof data.columns === "object" ? data.columns : {};
      data.operations = data.operations && typeof data.operations === "object" ? data.operations : {};
      return data;
    } catch (e) {
      if (window.console) console.warn("measurements-table: unreadable column data", e);
      return null;
    }
  }

  function tableKey(table, data) {
    if (data.table && CONTROLS[data.table]) return data.table;
    var keys = Object.keys(CONTROLS);
    for (var i = 0; i < keys.length; i++) {
      if (table.classList.contains("pht-coltable-" + keys[i])) return keys[i];
    }
    return data.table || "";
  }

  function enhance(table, data) {
    var key = tableKey(table, data);
    var conf = CONTROLS[key] || { selects: [], chips: [], placeholder: "Search columns" };
    var title = TABLE_TITLES[key] || "columns";
    var tbody = table.tBodies[0];
    var headRow = table.tHead && table.tHead.rows[0];
    if (!tbody || !headRow) return;

    var ths = Array.prototype.slice.call(headRow.cells);
    var roles = ths.map(function (th, i) {
      if (i === 0) return "column";
      if (i === 1) return "desc";
      return ROLES[text(th).toLowerCase()] || "col" + i;
    });
    var labels = ths.map(text);

    // Links to operation API pages, gathered before the cells are rewritten.
    var opLinks = new Map();
    var rows = [];
    var byHeader = new Map();
    var byTr = new Map();

    Array.prototype.slice.call(tbody.rows).forEach(function (tr) {
      var cells = Array.prototype.slice.call(tr.cells);
      if (!cells.length) return;
      var code = cells[0].querySelector("code");
      var header = text(code || cells[0]);
      if (!header) return;
      var json = Object.prototype.hasOwnProperty.call(data.columns, header) ? data.columns[header] : {};
      var r = {
        tr: tr, header: header, json: json, cells: {}, code: code,
        label: json.label || "", ops: asArray(json.operations).slice(),
        stage: json.stage || "", group: json.group || "", rembi: json.rembi || "",
        family: json.family || "", schema: json.schema || "",
        categories: asArray(json.categories), tags: [], sort: {},
      };
      cells.forEach(function (td, i) {
        var role = roles[i] || "col" + i;
        r.cells[role] = td;
        td.setAttribute("data-label", labels[i] || "");
        td.classList.add("pht-cell-" + role);
      });

      // Description: wrap everything but the extra container, for clamping.
      var desc = r.cells.desc;
      if (desc) {
        var clip = h("div", { className: "pht-clip" });
        Array.prototype.slice.call(desc.childNodes).forEach(function (n) {
          if (n.nodeType === 1 && n.classList.contains("pht-extra")) return;
          clip.appendChild(n);
        });
        desc.insertBefore(clip, desc.firstChild);
        r.clip = clip;
        r.descText = text(clip);
      } else {
        r.descText = "";
      }

      // Operation: links become buttons that open the operation view.
      var opCell = r.cells.op;
      if (opCell) {
        opCell.querySelectorAll("a").forEach(function (a) {
          var name = text(a);
          if (r.ops.indexOf(name) >= 0 && !opLinks.has(name)) opLinks.set(name, a.cloneNode(true));
        });
        var rest = text(opCell);
        r.ops.forEach(function (name) { rest = rest.split(name).join(""); });
        if (r.ops.length && !rest.replace(/[,;·\s]/g, "")) {
          opCell.textContent = "";
          opCell.appendChild(h("p", null, r.ops.map(function (name) {
            return h("button", { type: "button", className: "pht-tag pht-op", "data-op": name, text: name });
          })));
        }
      }

      // Derived from: a link to the outputs page filtered to that family.
      var fromCell = r.cells.from;
      if (fromCell && json.derives_from) {
        var shown = text(fromCell) || json.derives_from;
        fromCell.textContent = "";
        fromCell.appendChild(h("p", null, h("a", {
          className: "pht-family",
          href: siblingHref("outputs", "#family=" + encodeURIComponent(json.derives_from)),
          text: shown,
        })));
      }

      // Tier chips: "Tier N" from the resolved tier, plus the kind when it is
      // not a plain primary measurement (Derived, Quality, Identity).
      if (json.tier !== null && json.tier !== undefined && json.tier !== "") r.tags.push("Tier " + json.tier);
      if (json.kind && json.kind !== "primary") r.tags.push(capitalise(json.kind));
      r.unit = text(r.cells.unit);

      // Copy button.
      cells[0].classList.add("pht-colname");
      (cells[0].querySelector("p") || cells[0]).appendChild(h("button", {
        type: "button", className: "pht-copy", "data-copy": header,
        "aria-label": "Copy " + header, text: "Copy",
      }));

      tr.id = "col-" + encodeURIComponent(header);
      tr.tabIndex = 0;
      tr.classList.add("pht-row");
      r.index = rows.length;
      roles.forEach(function (role) {
        if (role === "column") r.sort[role] = header;
        else if (role === "op") r.sort[role] = r.ops.join(" ") || text(r.cells.op);
        else r.sort[role] = role === "desc" ? r.descText : text(r.cells[role]);
      });
      r.search = (header + " " + r.label + " " + r.descText).toLowerCase();
      rows.push(r);
      byHeader.set(header, r);
      byTr.set(tr, r);
    });

    table.classList.add("pht-enhanced");
    var emptyRow = h("tr", { className: "pht-empty", hidden: true },
      h("td", { colspan: ths.length, text: "No column matches. Try fewer filters." }));
    tbody.appendChild(emptyRow);

    // ------------------------------------------------------------ state

    var state = { q: "", selects: {}, chips: {}, hash: null, sort: null };

    // Every distinct value of a row field, a string or an array of strings.
    function valuesOf(field) {
      return uniq([].concat.apply([], rows.map(function (r) { return r[field]; })));
    }

    // A select on a one-value field; its options are sorted.
    function selectOn(field, label, all) {
      return { label: label, all: all,
        values: function () { return valuesOf(field).sort(compareText); },
        test: function (r, v) { return r[field] === v; } };
    }

    // Chips on a one-value field; they keep row order.
    function chipsOn(field, label) {
      return { label: label,
        values: function () { return valuesOf(field); },
        test: function (r, set) { return set.has(r[field]); } };
    }

    var FILTERS = {
      op: { label: "Operation", all: "All operations",
        values: function () { return valuesOf("ops").sort(compareText); },
        test: function (r, v) { return r.ops.indexOf(v) >= 0; } },
      unit: selectOn("unit", "Unit", "All units"),
      rembi: selectOn("rembi", "REMBI module", "All REMBI modules"),
      stage: chipsOn("stage", "Stage"),
      group: chipsOn("group", "Group"),
      tier: { label: "Tier",
        values: function () {
          var all = valuesOf("tags");
          var tiers = all.filter(function (t) { return /^Tier /.test(t); }).sort(compareText);
          return tiers.concat(all.filter(function (t) { return !/^Tier /.test(t); }));
        },
        test: function (r, set) { return r.tags.some(function (t) { return set.has(t); }); } },
    };

    // --------------------------------------------------------- controls

    var search = h("input", {
      type: "search", className: "pht-search", placeholder: conf.placeholder,
      "aria-label": "Search " + title.toLowerCase(), autocomplete: "off", spellcheck: "false",
    });
    var tools = h("div", { className: "pht-tools" }, search);
    var selects = {};
    conf.selects.forEach(function (name) {
      var f = FILTERS[name];
      var values = f.values();
      if (!values.length) return;
      var sel = h("select", { className: "pht-select", "data-filter": name, "aria-label": f.label },
        h("option", { value: "", text: f.all }),
        values.map(function (v) { return h("option", { value: v, text: v }); }));
      selects[name] = sel;
      tools.appendChild(sel);
    });
    var chipGroups = h("div", { className: "pht-chip-groups" });
    var chipButtons = [];
    conf.chips.forEach(function (name) {
      var f = FILTERS[name];
      var values = f.values();
      if (!values.length) return;
      state.chips[name] = new Set();
      var group = h("div", { className: "pht-chips", role: "group", "aria-label": f.label, "data-filter": name },
        h("span", { className: "pht-chips-label", text: f.label }));
      values.forEach(function (v) {
        var b = h("button", { type: "button", className: "pht-chip", "aria-pressed": "false", "data-filter": name, "data-value": v, text: v });
        chipButtons.push(b);
        group.appendChild(b);
      });
      chipGroups.appendChild(group);
    });
    var countText = h("span", { className: "pht-count", role: "status", "aria-live": "polite" });
    var clear = h("button", { type: "button", className: "pht-clear", text: "Clear filters" });
    var controls = h("div", { className: "pht-controls" }, tools, chipGroups,
      h("div", { className: "pht-countline" }, countText, clear));
    var anchor = table.closest(".pst-scrollable-table-container") || table;
    anchor.parentNode.insertBefore(controls, anchor);

    // Sortable headers.
    ths.forEach(function (th, i) {
      th.setAttribute("aria-sort", "none");
      th.setAttribute("data-sort", roles[i]);
      // Sphinx wraps header text in a <p>; a button takes phrasing content only.
      var src = th.children.length === 1 && th.firstElementChild.tagName === "P" ? th.firstElementChild : th;
      var btn = h("button", { type: "button", className: "pht-sort" });
      while (src.firstChild) btn.appendChild(src.firstChild);
      th.textContent = "";
      th.appendChild(btn);
    });

    // ----------------------------------------------------------- render

    function matches(r) {
      if (state.q && r.search.indexOf(state.q) < 0) return false;
      var ok = Object.keys(state.selects).every(function (name) {
        var v = state.selects[name];
        return !v || FILTERS[name].test(r, v);
      });
      if (!ok) return false;
      ok = Object.keys(state.chips).every(function (name) {
        var set = state.chips[name];
        return !set.size || FILTERS[name].test(r, set);
      });
      if (!ok) return false;
      if (state.hash) return state.hash.test(r);
      return true;
    }

    function ordered() {
      if (!state.sort) return rows.slice();
      var role = state.sort.role;
      var dir = state.sort.dir;
      return rows.slice().sort(function (a, b) {
        var x = a.sort[role] || "";
        var y = b.sort[role] || "";
        if (!x !== !y) return x ? -1 : 1; // empty cells last, either way
        return (compareText(x, y) * dir) || compareText(a.header, b.header);
      });
    }

    function render() {
      var shown = 0;
      var frag = document.createDocumentFragment();
      ordered().forEach(function (r) {
        var ok = matches(r);
        r.tr.hidden = !ok;
        if (ok) shown++;
        if (r.code) renderHeader(r.code, r.header, ok ? state.q : "");
        if (r.clip) unmark(r.clip);
        if (ok && state.q && r.clip) highlight(r.clip, state.q);
        frag.appendChild(r.tr);
      });
      frag.appendChild(emptyRow);
      tbody.appendChild(frag);
      emptyRow.hidden = shown > 0;
      countText.textContent = shown + " of " + rows.length + " columns" +
        (state.hash ? " · " + state.hash.kind + ": " + state.hash.display : "");
      ths.forEach(function (th, i) {
        var on = state.sort && state.sort.role === roles[i];
        th.setAttribute("aria-sort", on ? (state.sort.dir > 0 ? "ascending" : "descending") : "none");
      });
    }

    function resetFilters() {
      state.q = "";
      search.value = "";
      Object.keys(selects).forEach(function (n) { selects[n].value = ""; state.selects[n] = ""; });
      Object.keys(state.chips).forEach(function (n) { state.chips[n].clear(); });
      chipButtons.forEach(function (b) { b.setAttribute("aria-pressed", "false"); });
    }

    function clearAll() {
      resetFilters();
      state.sort = null;
      if (state.hash) {
        state.hash = null;
        var hash = window.location.hash;
        if (/^#(category|family)=/.test(hash) && window.history && window.history.replaceState) {
          window.history.replaceState(null, "", window.location.pathname + window.location.search);
        }
      }
      render();
    }

    search.addEventListener("input", function () {
      state.q = search.value.trim().toLowerCase();
      render();
    });
    Object.keys(selects).forEach(function (name) {
      selects[name].addEventListener("change", function () {
        state.selects[name] = selects[name].value;
        render();
      });
    });
    chipGroups.addEventListener("click", function (e) {
      var b = e.target.closest(".pht-chip");
      if (!b) return;
      var set = state.chips[b.getAttribute("data-filter")];
      var v = b.getAttribute("data-value");
      if (set.has(v)) set.delete(v); else set.add(v);
      b.setAttribute("aria-pressed", String(set.has(v)));
      render();
    });
    clear.addEventListener("click", clearAll);
    headRow.addEventListener("click", function (e) {
      var th = e.target.closest("th");
      if (!th) return;
      var role = th.getAttribute("data-sort");
      state.sort = { role: role, dir: state.sort && state.sort.role === role ? -state.sort.dir : 1 };
      render();
    });

    // ----------------------------------------------------------- drawer

    var drawerKind = h("p", { className: "pht-drawer-kind" });
    var drawerTitle = h("h2", { className: "pht-drawer-title", id: "pht-drawer-title" });
    var closeBtn = h("button", { type: "button", className: "pht-drawer-close", "aria-label": "Close details", text: "×" });
    var drawerBody = h("div", { className: "pht-drawer-body" });
    var drawer = h("aside", {
      id: "pht-drawer", role: "dialog", "aria-modal": "false",
      "aria-labelledby": "pht-drawer-title", tabindex: "-1",
    }, h("div", { className: "pht-drawer-top" }, h("div", null, drawerKind, drawerTitle), closeBtn), drawerBody);
    document.body.appendChild(drawer);

    var returnFocus = null;
    var selected = null;

    function schemaLink(schema) {
      if (!schema) return null;
      var target = "phenotypic.schema." + schema;
      var links = document.querySelectorAll("a[href]");
      for (var i = 0; i < links.length; i++) {
        var a = links[i];
        if (drawer.contains(a)) continue;
        var href = a.getAttribute("href");
        if (href.slice(-target.length - 1) === "#" + target) return cloneClean(a);
      }
      return null;
    }

    function codeOr(link, fallback) {
      return link || h("code", { text: fallback });
    }

    function facts(pairs) {
      var dl = h("dl", { className: "pht-facts" });
      pairs.forEach(function (p) {
        if (!p || p[1] === null || p[1] === undefined || p[1] === "") return;
        dl.appendChild(h("dt", { text: p[0] }));
        var dd = h("dd");
        if (typeof p[1] === "string") dd.textContent = p[1];
        else if (Array.isArray(p[1])) {
          p[1].forEach(function (n, i) {
            if (i) dd.appendChild(document.createTextNode(", "));
            dd.appendChild(n);
          });
        } else dd.appendChild(p[1]);
        dl.appendChild(dd);
      });
      return dl;
    }

    function paramTable(op) {
      var params = asArray(op.params);
      if (!params.length) return h("p", { className: "pht-muted", text: "No parameters." });
      return h("div", { className: "pht-ptab-wrap" }, h("table", { className: "pht-ptab" },
        h("thead", null, h("tr", null,
          h("th", { scope: "col", text: "Parameter" }),
          h("th", { scope: "col", text: "Default" }),
          h("th", { scope: "col", text: "Meaning" }))),
        h("tbody", null, params.map(function (p) {
          return h("tr", null,
            h("td", null, h("code", { text: p.name || "" }),
              p.type ? h("span", { className: "pht-ptype", text: p.type }) : null),
            h("td", null, p.required ? h("span", { className: "pht-muted", text: "required" })
              : h("code", { text: p.default === undefined ? "" : String(p.default) })),
            h("td", { html: p.desc || "" }));
        }))));
    }

    function apiLink(name) {
      return opLinks.has(name) ? cloneClean(opLinks.get(name)) : null;
    }

    function typesetMath(root) {
      var mj = window.MathJax;
      if (mj && typeof mj.typesetPromise === "function" && root.querySelector(".math") &&
          !root.querySelector("mjx-container")) {
        mj.typesetPromise([root]).catch(function () {});
      }
    }

    function openDrawer(kind, titleText, nodes, focusAfter) {
      drawerKind.textContent = kind;
      drawerTitle.textContent = titleText;
      drawerBody.textContent = "";
      nodes.forEach(function (n) { if (n) drawerBody.appendChild(n); });
      if (!drawer.classList.contains("open")) {
        var active = document.activeElement;
        returnFocus = focusAfter || (active && active !== document.body ? active : null);
      }
      drawer.classList.add("open");
      drawer.scrollTop = 0;
      drawer.focus();
      typesetMath(drawerBody);
    }

    function select(r) {
      if (selected) selected.tr.classList.remove("pht-selected");
      selected = r;
      if (r) r.tr.classList.add("pht-selected");
    }

    function closeDrawer() {
      if (!drawer.classList.contains("open")) return;
      drawer.classList.remove("open");
      var row = selected;
      select(null);
      var target = returnFocus || (row && row.tr);
      returnFocus = null;
      if (target && document.contains(target) && typeof target.focus === "function") target.focus();
    }

    function descriptionClone(r) {
      var box = h("div", { className: "pht-drawer-desc" });
      if (r.clip) Array.prototype.slice.call(r.clip.childNodes).forEach(function (n) { box.appendChild(cloneClean(n)); });
      if (r.cells.desc) r.cells.desc.querySelectorAll(":scope > .pht-extra").forEach(function (x) { box.appendChild(cloneClean(x)); });
      return box;
    }

    function changeNote(noteId) {
      if (!noteId) return null;
      var el = document.getElementById(noteId) ||
        document.getElementById("pht-note-" + String(noteId).toLowerCase());
      if (!el) return null;
      if (!el.classList.contains("pht-note")) {
        el = el.closest(".pht-note") || el.querySelector(".pht-note") ||
          (el.nextElementSibling && el.nextElementSibling.classList.contains("pht-note") ? el.nextElementSibling : null);
      }
      return el ? cloneClean(el) : null;
    }

    function categoryLinks(cats) {
      return cats.map(function (c) {
        return h("a", { className: "pht-lnk", href: siblingHref("outputs", "#category=" + encodeURIComponent(c)), text: camelWords(c) });
      });
    }

    function placeholderList(header, placeholders) {
      var keys = placeholders && typeof placeholders === "object" ? Object.keys(placeholders) : [];
      if (!keys.length && !/<[^<>]+>/.test(header)) return null;
      var dl = h("dl", { className: "pht-facts" });
      keys.forEach(function (k) {
        var token = /^<.*>$/.test(k) ? k : "<" + k + ">";
        dl.appendChild(h("dt", null, h("code", { text: token })));
        dl.appendChild(h("dd", { html: placeholders[k] }));
      });
      return [h("h3", { text: "Placeholders" }),
        keys.length ? dl : h("p", { className: "pht-muted", text: "Not defined." })];
    }

    function writtenBy(r) {
      if (!r.ops.length) {
        var wording = text(r.cells.op);
        return [h("h3", { text: "Written by" }),
          h("p", { text: wording ? "No single operation: " + wording.charAt(0).toLowerCase() + wording.slice(1) + "." : "No single operation." })];
      }
      var out = [];
      r.ops.forEach(function (name) {
        var op = data.operations[name] || {};
        out.push(h("h3", null, "Written by ",
          h("button", { type: "button", className: "pht-lnk pht-op", "data-op": name, text: name })));
        if (op.summary) out.push(h("div", { className: "pht-summary", html: op.summary }));
        var link = apiLink(name);
        if (link) out.push(h("p", { className: "pht-api" }, "API reference: ", link));
        if (op.params) {
          out.push(h("details", { className: "pht-params" },
            h("summary", { text: "Parameters (" + asArray(op.params).length + ")" }), paramTable(op)));
        }
      });
      return out;
    }

    function showColumn(r, focusAfter) {
      select(r);
      var j = r.json;
      var isMeta = key === "metadata";
      var nodes = [descriptionClone(r)];
      var schema = j.schema ? codeOr(schemaLink(j.schema), "phenotypic.schema." + j.schema) : null;
      if (isMeta) {
        nodes.push(facts([
          ["Measurement", j.label],
          ["Schema", schema],
          ["Group", j.group || text(r.cells.group)],
          ["Written by", j.written_by || text(r.cells.writtenby)],
          ["REMBI module", j.rembi || text(r.cells.rembi) || "—"],
        ]));
      } else {
        var badge = r.cells.tier && (r.cells.tier.querySelector("p > *") || r.cells.tier.firstElementChild);
        var tier = badge ? cloneClean(badge) : (r.tags.join(", ") || null);
        var derived = r.cells.from && r.cells.from.querySelector("a") ? cloneClean(r.cells.from.querySelector("a")) : null;
        nodes.push(facts([
          ["Measurement", j.label],
          ["Schema", schema],
          ["Table", (TABLE_TITLES[key] || key) + (r.stage ? " · " + r.stage : "")],
          ["Unit", r.unit],
          ["Tier", tier],
          ["Derivation", j.derivation],
          ["Derived from", derived],
          ["Categories", r.categories.length ? categoryLinks(r.categories) : null],
        ]));
        var ph = placeholderList(r.header, j.placeholders);
        if (ph) nodes = nodes.concat(ph);
        var note = changeNote(j.note_id);
        if (note) nodes.push(h("h3", { text: "Change note" }), note);
        nodes = nodes.concat(writtenBy(r));
      }
      openDrawer(isMeta ? "Metadata column" : "Column", r.header, nodes, focusAfter || r.tr);
    }

    function showOperation(name) {
      var op = data.operations[name];
      if (!op) return;
      select(null);
      var link = apiLink(name);
      var pairs = [["Group", op.group_caption || op.group || ""], ["API reference", link]];
      var dl = facts(pairs);
      asArray(op.facts).forEach(function (f) {
        if (!Array.isArray(f) || f.length < 2) return;
        dl.appendChild(h("dt", { text: f[0] }));
        dl.appendChild(h("dd", { html: f[1] }));
      });
      var cols = asArray(op.columns);
      if (!cols.length) cols = rows.filter(function (r) { return r.ops.indexOf(name) >= 0; }).map(function (r) { return r.header; });
      var list = h("ul", { className: "pht-cols" }, cols.map(function (c) {
        return h("li", null, byHeader.has(c)
          ? h("button", { type: "button", className: "pht-lnk", "data-col": c }, h("code", { text: c }))
          : h("code", { text: c }));
      }));
      openDrawer("Operation", name, [
        op.summary ? h("div", { className: "pht-summary", html: op.summary }) : null,
        dl,
        h("h3", { text: "Parameters" }), paramTable(op),
        h("h3", { text: "Columns it writes (" + cols.length + ")" }), list,
      ]);
    }

    closeBtn.addEventListener("click", closeDrawer);
    document.addEventListener("keydown", function (e) {
      if (e.key === "Escape" && drawer.classList.contains("open")) {
        e.preventDefault();
        closeDrawer();
      }
    });

    function copyHeader(btn) {
      var value = btn.getAttribute("data-copy");
      var done = function (label) {
        btn.textContent = label;
        window.setTimeout(function () { btn.textContent = "Copy"; }, 1400);
      };
      var clip = navigator.clipboard;
      if (clip && typeof clip.writeText === "function") {
        clip.writeText(value).then(function () { done("Copied"); }, function () { done("Select it"); });
      } else {
        done("Select it");
      }
    }

    document.addEventListener("click", function (e) {
      var t = e.target;
      if (!t || !t.closest) return;
      var copy = t.closest(".pht-copy");
      if (copy) { e.stopPropagation(); copyHeader(copy); return; }
      var op = t.closest("[data-op]");
      if (op && (table.contains(op) || drawer.contains(op))) { showOperation(op.getAttribute("data-op")); return; }
      var col = t.closest("[data-col]");
      if (col && drawer.contains(col)) {
        var target = byHeader.get(col.getAttribute("data-col"));
        if (target) showColumn(target);
        return;
      }
      var tr = t.closest("tr.pht-row");
      if (tr && tbody.contains(tr) && !t.closest("a,button,input,select,summary,label")) {
        var sel = window.getSelection && window.getSelection();
        if (sel && String(sel).length && tr.contains(sel.anchorNode)) return;
        showColumn(byTr.get(tr));
      }
    });
    tbody.addEventListener("keydown", function (e) {
      if ((e.key === "Enter" || e.key === " ") && e.target.classList && e.target.classList.contains("pht-row")) {
        e.preventDefault();
        var r = byTr.get(e.target);
        if (r) showColumn(r);
      }
    });

    // ------------------------------------------------------------- hash

    function familyOf(token) {
      var hit = rows.filter(function (r) { return r.schema === token && r.family; })[0];
      if (hit) return hit.family;
      var lower = String(token).toLowerCase();
      hit = rows.filter(function (r) { return r.family && r.family.toLowerCase() === lower; })[0];
      return hit ? hit.family : null;
    }

    function categoryOf(label) {
      var norm = function (s) { return String(s).toLowerCase().replace(/[^a-z0-9]/g, ""); };
      var all = valuesOf("categories");
      if (all.indexOf(label) >= 0) return label;
      var n = norm(label);
      return all.filter(function (c) { return norm(c) === n; })[0] || null;
    }

    function filterByHash(kind, display, test) {
      // Following a link on this page should show the same rows as arriving
      // from another page. The source filters may hide every destination row.
      resetFilters();
      state.hash = { kind: kind, display: display, test: test };
      render();
      closeDrawer();
    }

    function applyHash() {
      var raw = window.location.hash.replace(/^#/, "");
      var category = /^category=(.*)$/.exec(raw);
      var cat = category && categoryOf(decode(category[1]) || "");
      if (cat) {
        filterByHash("category", camelWords(cat), function (row) { return row.categories.indexOf(cat) >= 0; });
        return;
      }
      var family = /^family=(.*)$/.exec(raw);
      var fam = family && familyOf(decode(family[1]) || "");
      if (fam) {
        filterByHash("family", fam, function (row) { return row.family === fam; });
        return;
      }

      if (state.hash) {
        state.hash = null;
        render();
      }
      if (raw.indexOf("col-") === 0) {
        var enc = raw.slice(4);
        var header = decode(enc);
        var r = (header !== null && byHeader.get(header)) || byHeader.get(enc);
        if (r) {
          if (r.tr.hidden) clearAll();
          if (typeof r.tr.scrollIntoView === "function") r.tr.scrollIntoView({ block: "center" });
          showColumn(r);
          return;
        }
      }
      closeDrawer();
    }

    render();
    applyHash();
    window.addEventListener("hashchange", applyHash);
  }

  function init() {
    var table = document.querySelector("table.pht-coltable");
    if (!table) return;
    var data = readData() || { table: "", columns: {}, operations: {} };
    enhance(table, data);
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();
})();
