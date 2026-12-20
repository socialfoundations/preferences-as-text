/*! PaperFigs: the paper's figures rebuilt in the browser from aggregate data (SVG, no dependencies).
 *  API: see lib/README.md. Data: window.PAPERFIGS_DATA (data/paperfigs-data.js, packed by scripts/tools/build_site_data.py). */
(function (W) {
  'use strict';
  var NS = 'http://www.w3.org/2000/svg', DOC = W.document, uid = 0, all = [];
  var mm = function (q) { return W.matchMedia ? W.matchMedia(q) : { matches: false, addEventListener: function () {} }; };
  // build: one global scale for every timed build-up (view, now, replays); 1.3 = about 30% slower than the base pacing
  var CFG = { theme: 'light', build: 1.3 };
  var RM = mm('(prefers-reduced-motion: reduce)'), CS = mm('(prefers-color-scheme: dark)');

  /* ---------- tiny DOM helpers ---------- */
  function S(tag, a, p) {
    var e = DOC.createElementNS(NS, tag);
    if (a) for (var k in a) if (a[k] != null && a[k] !== false) e.setAttribute(k, a[k]);
    if (p) p.appendChild(e);
    return e;
  }
  function H(tag, cls, p, txt) {
    var e = DOC.createElement(tag);
    if (cls) e.className = cls;
    if (txt != null) e.textContent = txt;
    if (p) p.appendChild(e);
    return e;
  }
  function T(p, x, y, str, o) { // svg text
    o = o || {};
    var t = S('text', { x: r2(x), y: r2(y), 'font-size': r2(o.fs), 'font-weight': o.bold ? 700 : null,
      'text-anchor': o.anchor, 'dominant-baseline': o.base, fill: o.fill, 'class': o.cls,
      transform: o.rot ? 'rotate(' + r2(o.rot) + ' ' + r2(x) + ' ' + r2(y) + ')' : null, opacity: o.op }, p);
    t.textContent = str;
    return t;
  }
  function clamp(v, a, b) { return v < a ? a : v > b ? b : v; }
  function r2(v) { return v == null ? v : Math.round(v * 100) / 100; }
  function esc(s) { return String(s).replace(/[&<>"]/g, function (c) { return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]; }); }
  function pts(a) { return a.map(function (p) { return r2(p[0]) + ',' + r2(p[1]); }).join(' '); }
  var EASE = {
    io: function (t) { return t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2; },
    out: function (t) { return 1 - Math.pow(1 - t, 3); },
    back: function (t) { var c = 2.2; return 1 + (c + 1) * Math.pow(t - 1, 3) + c * Math.pow(t - 1, 2); },
    lin: function (t) { return t; }
  };

  /* ---------- numbers ---------- */
  function fmtN(n) { // the paper's _format_n, plus compact values below 1K
    if (n >= 1e6) { var v = n / 1e6; return (v < 10 ? v.toFixed(1) : (v < 100 && v % 1 > 0.05 ? v.toFixed(1) : Math.round(v))) + 'M'; }
    if (n >= 1e3) { v = n / 1e3; return (v < 10 ? v.toFixed(1) : Math.round(v)) + 'K'; }
    return String(Math.round(n));
  }
  function fmtInt(n) { return n == null ? '–' : Math.round(n).toString().replace(/\B(?=(\d{3})+(?!\d))/g, ','); }
  function fmtV(v, d) { return v == null ? '–' : (+v).toFixed(d == null ? 3 : d); }
  function tickFmt(arr) { // matplotlib ScalarFormatter-like: shared decimals
    var allInt = arr.every(function (v) { return Math.abs(v - Math.round(v)) < 1e-9; });
    if (allInt && arr.some(function (v) { return Math.abs(v) >= 2; })) return arr.map(function (v) { return String(Math.round(v)); });
    for (var d = 1; d < 5; d++) if (arr.every(function (v) { return Math.abs(+v.toFixed(d) - v) < 1e-9; })) break;
    return arr.map(function (v) { return v.toFixed(d); });
  }

  /* ---------- colours (paper's in light; lifted lightness in dark) ---------- */
  function hex2rgb(h) { h = h.replace('#', ''); return [0, 2, 4].map(function (i) { return parseInt(h.substr(i, 2), 16) / 255; }); }
  function rgb2hex(c) { return '#' + c.map(function (v) { return ('0' + Math.round(clamp(v, 0, 1) * 255).toString(16)).slice(-2); }).join(''); }
  function lift(hex) { // dark-mode mapping: HSL lightness L -> 0.40 + 0.55 L, hue and saturation kept
    var c = hex2rgb(hex), mx = Math.max.apply(0, c), mn = Math.min.apply(0, c), l = (mx + mn) / 2, s = 0, h = 0, d = mx - mn;
    if (d) {
      s = l > 0.5 ? d / (2 - mx - mn) : d / (mx + mn);
      h = mx === c[0] ? (c[1] - c[2]) / d + (c[1] < c[2] ? 6 : 0) : mx === c[1] ? (c[2] - c[0]) / d + 2 : (c[0] - c[1]) / d + 4;
      h /= 6;
    }
    l = 0.40 + 0.55 * l;
    var q = l < 0.5 ? l * (1 + s) : l + s - l * s, p = 2 * l - q;
    function f(t) { t = (t + 1) % 1; return t < 1 / 6 ? p + (q - p) * 6 * t : t < 0.5 ? q : t < 2 / 3 ? p + (q - p) * (2 / 3 - t) * 6 : p; }
    return rgb2hex(s ? [f(h + 1 / 3), f(h), f(h - 1 / 3)] : [l, l, l]);
  }

  /* ---------- text measurement ---------- */
  var mctx;
  function tw(str, px, bold, fam) {
    mctx = mctx || DOC.createElement('canvas').getContext('2d');
    mctx.font = (bold ? '700 ' : '400 ') + px + 'px ' + fam;
    return mctx.measureText(str).width;
  }

  /* ---------- scales ---------- */
  function scale(log, dom, r0, r1) {
    var a = log ? Math.log10(dom[0]) : dom[0], b = log ? Math.log10(dom[1]) : dom[1];
    var f = function (v) { return r0 + ((log ? Math.log10(v) : v) - a) / (b - a) * (r1 - r0); };
    f.inv = function (p) { var v = a + (p - r0) / (r1 - r0) * (b - a); return log ? Math.pow(10, v) : v; };
    return f;
  }
  function logMinors(lim) {
    var out = [];
    for (var e = Math.floor(Math.log10(lim[0])); e <= Math.ceil(Math.log10(lim[1])); e++)
      for (var m = 2; m < 10; m++) { var v = m * Math.pow(10, e); if (v > lim[0] && v < lim[1]) out.push(v); }
    return out;
  }

  /* ---------- star marker (matplotlib '*': unit_regular_star(5, 0.381966), size = outer diameter) ---------- */
  function starPath(cx, cy, d) {
    var R = d / 2, out = [];
    for (var i = 0; i < 10; i++) {
      var th = Math.PI / 2 + i * Math.PI / 5, r = i % 2 ? R * 0.381966 : R;
      out.push(r2(cx + r * Math.cos(th)) + ',' + r2(cy - r * Math.sin(th)));
    }
    return 'M' + out.join('L') + 'Z';
  }

  /* ---------- tooltip (shared) ---------- */
  var tipEl;
  function tip() { if (!tipEl) { tipEl = H('div', 'pf-tip', DOC.body); tipEl.setAttribute('role', 'status'); } return tipEl; }
  function tipHTML(o) {
    var s = (o.title ? '<div class="pf-th">' + (o.color ? '<i style="background:' + o.color + '"></i>' : '') + esc(o.title) + '</div>' : '') + '<table>';
    (o.rows || []).forEach(function (r) { if (r && r[1] != null && r[1] !== '') s += '<tr><td>' + esc(r[0]) + '</td><td>' + r[1] + '</td></tr>'; });
    s += '</table>';
    if (o.note) s += '<div class="pf-note">' + esc(o.note) + '</div>';
    return s;
  }
  function showTip(html, x, y, dark, below) { // above y, or else under `below`
    var t = tip();
    t.innerHTML = html;
    t.classList.toggle('pf-dark', !!dark);
    t.classList.add('pf-on');
    var w = t.offsetWidth, h = t.offsetHeight, vw = DOC.documentElement.clientWidth, vh = DOC.documentElement.clientHeight;
    var L = x + 14, Tp = y - h - 12;
    if (L + w > vw - 8) L = x - w - 14;
    if (L < 8) L = clamp(x - w / 2, 8, Math.max(8, vw - w - 8));
    if (Tp < 8) Tp = below != null ? below + 8 : y + 16;
    if (Tp + h > vh - 8) Tp = Math.max(8, vh - h - 8);
    t.style.left = Math.round(L) + 'px';
    t.style.top = Math.round(Tp) + 'px';
  }
  function hideTip() { if (tipEl) tipEl.classList.remove('pf-on'); }

  /* ---------- generic legend (matplotlib-like, column-major, wraps to fit) ---------- */
  // entries: [{label, draw(g, x, yMid, len)}]; o: {fs, maxW, ncol?, frame, hl (handlelength em), hp, cs, ctx}
  function legend(g, entries, o) {
    var C = o.ctx, fs = o.fs, hl = (o.hl || 2) * fs, hp = (o.hp || 0.8) * fs, cs = (o.cs || 2) * fs, bp = (o.bp == null ? 0.4 : o.bp) * fs;
    var ws = entries.map(function (e) { return hl + hp + tw(e.label, fs, false, C.fam); });
    var n = entries.length, best = null;
    for (var nc = Math.min(o.ncol || n, n); nc >= 1; nc--) {
      var nr = Math.ceil(n / nc), colW = [], tot = 0;
      for (var c = 0; c < nc; c++) {
        var m = 0;
        for (var r = 0; r < nr; r++) { var i = c * nr + r; if (i < n) m = Math.max(m, ws[i]); }
        colW.push(m); tot += m;
      }
      tot += (nc - 1) * cs + 2 * bp + (o.frame === false ? 0 : 2 * 0.3 * fs);
      best = { nc: nc, nr: nr, colW: colW, w: tot };
      if (tot <= o.maxW) break;
    }
    var rowH = fs * 1.25, ls = (o.ls == null ? 0.5 : o.ls) * fs, h = best.nr * rowH + (best.nr - 1) * ls + 2 * bp + 0.3 * fs;
    var lg = S('g', null, g);
    if (o.frame !== false) S('rect', { x: 0, y: 0, width: r2(best.w), height: r2(h), rx: r2(0.2 * fs), 'class': 'pf-frame',
      'stroke-width': r2(C.lw(1.5 * 0.67)), style: 'fill:var(--pf-bg);fill-opacity:.92' }, lg);
    var x = bp + (o.frame === false ? 0 : 0.3 * fs);
    for (c = 0; c < best.nc; c++) {
      for (r = 0; r < best.nr; r++) {
        i = c * best.nr + r;
        if (i >= n) continue;
        var ym = bp + 0.15 * fs + r * (rowH + ls) + rowH / 2;
        entries[i].draw(lg, x, ym, hl);
        T(lg, x + hl + hp, ym, entries[i].label, { fs: fs, base: 'central', cls: 'pf-ink' });
        (lg.items = lg.items || [])[i] = { x: x, y: ym - rowH / 2, w: ws[i], h: rowH };
      }
      x += best.colW[c] + cs;
    }
    lg.w = best.w; lg.h = h; lg.nc = best.nc;
    return lg;
  }

  /* ---------- axes: frame, grid, ticks, labels (seaborn whitegrid / talk) ---------- */
  // o: {b:{x,y,w,h}, X, Y, xlim, ylim, xlog, xticks, xlabels, bold, yticks, ylabels(bool), gx:{major,minor}, gy:'dash'|'solid'|null, title}
  function axes(C, g, o) {
    var b = o.b, G = S('g', null, g);
    S('rect', { x: b.x, y: b.y, width: b.w, height: b.h, 'class': 'pf-bgfill' }, G);
    var gx = o.gx || {};
    if (gx.minor && o.xlog) logMinors(o.xlim).forEach(function (v) {
      var x = o.X(v); S('line', { x1: r2(x), x2: r2(x), y1: b.y, y2: b.y + b.h, stroke: C.dark ? '#34373c' : '#d9d9d9', 'stroke-width': r2(C.lw(0.3, 0.4)), 'stroke-opacity': C.dark ? 0.5 : 0.4 }, G);
    });
    if (gx.major) o.xticks.forEach(function (v) {
      var x = o.X(v); if (x < b.x - 0.5 || x > b.x + b.w + 0.5) return;
      S('line', { x1: r2(x), x2: r2(x), y1: b.y, y2: b.y + b.h, stroke: C.dark ? '#4a4d52' : '#cccccc', 'stroke-width': r2(C.lw(gx.major === 'nb' ? 1 : 0.5, 0.5)), 'stroke-opacity': gx.major === 'nb' ? 0.7 : 0.6, 'stroke-dasharray': gx.dash ? r2(C.lw(0.8 * 3.7)) + ' ' + r2(C.lw(0.8 * 1.6)) : null }, G);
    });
    if (o.gy) o.yticks.forEach(function (v) {
      var y = o.Y(v); if (y < b.y + 0.5 || y > b.y + b.h - 0.5) return;
      S('line', { x1: b.x, x2: b.x + b.w, y1: r2(y), y2: r2(y), stroke: C.dark ? '#4a4d52' : '#cccccc', 'stroke-width': r2(C.lw(o.gyOp === 0.7 ? 1 : 0.8, 0.5)), 'stroke-opacity': o.gyOp || 0.4, 'stroke-dasharray': o.gy === 'dash' ? r2(C.lw(0.8 * 3.7)) + ' ' + r2(C.lw(0.8 * 1.6)) : null }, G);
    });
    var pad = o.pad != null ? o.pad : C.pt(12.5), fs = o.tfs || C.fs(16.5);
    if (o.xticks && o.xlabels !== false) {
      var labs = o.xtl && o.xtl.length === o.xticks.length ? o.xtl : o.xticks.map(fmtN), lastR = -1e9, minGap = fs * 0.5;
      o.xticks.forEach(function (v, i) {
        var x = o.X(v); if (x < b.x - 1 || x > b.x + b.w + 1) return;
        var bold = o.bold != null && Math.abs(v - o.bold) < 1e-6 * v, w = tw(labs[i], fs, bold, C.fam);
        if ((x - w / 2 < lastR + minGap || (o.xlabMax && x + w / 2 > o.xlabMax) || (o.xlabMin && x - w / 2 < o.xlabMin)) && !bold) return; // thin out when crowded (bold tick wins)
        T(G, x, b.y + b.h + pad + fs * 0.76, labs[i], { fs: fs, anchor: 'middle', bold: bold, cls: 'pf-ink' });
        lastR = x + w / 2;
      });
    }
    if (o.yticks && o.ylabels !== false) {
      var yl = o.ytl && o.ytl.length === o.yticks.length && o.ytl.some(Boolean) ? o.ytl : tickFmt(o.yticks);
      o.yticks.forEach(function (v, i) {
        var y = o.Y(v); if (y < b.y - 1 || y > b.y + b.h + 1) return;
        T(G, b.x - pad, y, yl[i], { fs: fs, anchor: 'end', base: 'central', cls: 'pf-ink' });
      });
    }
    if (o.title) T(G, b.x + b.w / 2, b.y - C.pt(6) - (o.titleFs || C.fs(18)) * 0.24, o.title, { fs: o.titleFs || C.fs(18), bold: o.titleBold !== false, anchor: 'middle', cls: 'pf-ink' });
    G.frame = function (parent) { S('rect', { x: b.x, y: b.y, width: b.w, height: b.h, 'class': 'pf-frame', 'stroke-width': r2(C.lw(1.875)) }, parent || G); };
    return G;
  }
  function ytickW(C, yticks, ytl, tfs, pad) { var fs = tfs || C.fs(16.5); return Math.max.apply(0, [0].concat((ytl && ytl.length === yticks.length && ytl.some(Boolean) ? ytl : tickFmt(yticks)).map(function (s) { return tw(s, fs, false, C.fam); }))) + (pad != null ? pad : C.pt(12.5)); }

  /* ---------- line-plot drawing helpers ---------- */
  function dashes(C, lw, kind) { // matplotlib scaled dash patterns: '--' (3.7,1.6), ':' (1,1.65)
    return kind === ':' ? r2(lw * 1) + ' ' + r2(lw * 1.65) : r2(lw * 3.7) + ' ' + r2(lw * 1.6);
  }
  function line(C, g, xy, o) {
    var lw = C.lw(o.lw);
    return S('polyline', { points: pts(xy), fill: 'none', stroke: o.c, 'stroke-width': r2(lw), 'stroke-opacity': o.a,
      'stroke-linejoin': 'round', 'stroke-linecap': o.dash ? 'butt' : 'round', 'stroke-dasharray': o.dash ? dashes(C, lw, o.dash) : null,
      'clip-path': o.clip }, g);
  }
  function dots(C, g, xy, o) { // scatter: s in pt^2, white edge
    var G = S('g', null, g), rr = C.pt(Math.sqrt(o.s)) / 2;
    xy.forEach(function (p) {
      S('circle', { cx: r2(p[0]), cy: r2(p[1]), r: r2(rr), fill: o.c, 'fill-opacity': o.a, stroke: C.edge, 'stroke-opacity': o.ea == null ? 1 : o.ea, 'stroke-width': r2(C.lw(o.ew || 0.5)) }, G);
    });
    return G;
  }
  function star(C, g, x, y, o) {
    return S('path', { d: starPath(x, y, C.pt(Math.sqrt(o.s))), fill: o.c, 'fill-opacity': o.a, stroke: C.edge, 'stroke-width': r2(C.lw(o.ew || 1.6)), 'stroke-linejoin': 'miter' }, g);
  }
  function band(C, g, pts_, o) { // polygon from upper and lower arrays
    return S('path', { d: 'M' + pts_.map(function (p) { return r2(p[0]) + ',' + r2(p[1]); }).join('L') + 'Z', fill: o.c, 'fill-opacity': o.a, stroke: 'none', 'clip-path': o.clip }, g);
  }
  function whisker(C, g, x, y0, y1, o) {
    var G = S('g', { stroke: o.c, 'stroke-width': r2(C.lw(o.lw || 1.5)), 'stroke-opacity': o.a == null ? 1 : o.a }, g), cw = o.cap == null ? C.pt(4) : o.cap;
    S('line', { x1: r2(x), x2: r2(x), y1: r2(y0), y2: r2(y1) }, G);
    if (cw) { S('line', { x1: r2(x - cw), x2: r2(x + cw), y1: r2(y0), y2: r2(y0) }, G); S('line', { x1: r2(x - cw), x2: r2(x + cw), y1: r2(y1), y2: r2(y1) }, G); }
    return G;
  }
  // place a small label near (x,y) avoiding the polylines in obs (arrays of [x,y] px); returns [x, y, anchor]
  function placeLabel(C, x, y, w, h, obs, box, prefer) {
    var d = C.pt(9), cands = prefer || ['ne', 'se', 'nw', 'sw', 'n', 's', 'e', 'w'], best = null;
    var off = { ne: [d * 0.6, -d], se: [d * 0.6, d + h * 0.8], nw: [-d * 0.6 - w, -d], sw: [-d * 0.6 - w, d + h * 0.8], n: [-w / 2, -d * 1.3], s: [-w / 2, d * 1.3 + h * 0.8], e: [d * 1.3, h * 0.35], w: [-d * 1.3 - w, h * 0.35] };
    cands.forEach(function (k, idx) {
      var o = off[k], lx = x + o[0], by = y + o[1], top = by - h * 0.8, sc = idx * 0.2;
      if (lx < box.x + 2 || lx + w > box.x + box.w - 2 || top < box.y + 2 || by > box.y + box.h - 2) sc += 50;
      obs.forEach(function (pl) {
        for (var i = 0; i < pl.length; i++) {
          var p = pl[i], q = pl[i + 1] || p;
          for (var t = 0; t <= 1; t += 0.25) {
            var px = p[0] + (q[0] - p[0]) * t, py = p[1] + (q[1] - p[1]) * t;
            if (px > lx - 3 && px < lx + w + 3 && py > top - 3 && py < by + 3) sc += 1;
          }
        }
      });
      if (!best || sc < best.sc) best = { sc: sc, x: lx, y: by };
    });
    return [best.x, best.y];
  }

  /* ---------- the figure instance ---------- */
  function Fig(el, id, opts) {
    var self = this;
    this.el = el; this.id = id; this.o = opts = opts || {};
    this.R = RENDER[id];
    this.data = opts.data || (W.PAPERFIGS_DATA || {})[(this.R && this.R.dataId) || id];
    if (this.R && this.R.mini) { // compact figures: no caption, data link or Replay unless asked for
      if (opts.caption === undefined) opts.caption = false;
      if (opts.dataLink === undefined) opts.dataLink = null;
      if (opts.replay === undefined) opts.replay = false;
    }
    if (!this.R) throw new Error('PaperFigs: unknown figure "' + id + '"');
    if (!this.data) { el.setAttribute('data-paperfig-error', 'no data'); throw new Error('PaperFigs: no data for "' + id + '"'); }
    this.n = ++uid;
    this.state = { metric: opts.metric || this.data.default_metric || null, layout: opts.layout || null, sel: {}, hl: null };
    if (opts.select) this._sel(opts.select);
    // build DOM (replaces any no-JS fallback image inside el)
    var hostCap = el.querySelector('figcaption');
    el.innerHTML = '';
    var root = this.root = H('div', 'pf pf-' + id, el);
    // Drop the panel padding before the first measurement so the diagram
    // starts at its final width, without a second layout on the next frame.
    if (id === 'fig2' && opts.ground === 'none') root.classList.add('pf-ground-none');
    this.bar = H('div', 'pf-bar', root);
    this.stage = H('div', 'pf-stage', root);
    this.stage.tabIndex = 0;
    this.stage.setAttribute('role', 'group');
    this.stage.setAttribute('aria-label', (this.data.paper_ref || '') + ': ' + (this.data.title || '') + '. Use arrow keys to read values, Enter to select.');
    if (this.R.mini) {
      var linked = opts.href !== null && opts.href !== '';
      this.stage.setAttribute('role', linked ? 'link' : 'img');
      this.stage.setAttribute('aria-label', (this.data.paper_ref || '') + ' at a glance: ' + (this.data.title || '') + (linked ? '. Press Enter to open the full figure.' : '.'));
    }
    var foot = H('div', 'pf-foot', root);
    if (this.data.__dev) H('span', 'pf-badge', foot, 'DEV DATA');
    if (opts.caption !== false) {
      if (hostCap) foot.appendChild(hostCap);
      else if (typeof opts.caption === 'string') H('span', 'pf-cap', foot).innerHTML = opts.caption;
      else if (this.data.caption) H('span', 'pf-cap', foot, (/^(Fig\.|Table) ?\d/.test(this.data.paper_ref || '') ? this.data.paper_ref + '. ' : '') + cleanTex(this.data.caption));
    }
    var link = opts.dataLink === undefined ? 'data/' + id + '.json' : opts.dataLink;
    if (link) { var a = H('a', 'pf-data', foot, 'Data (JSON)'); a.href = link; a.target = '_blank'; a.rel = 'noopener'; }
    this.foot = foot;
    // "view" (default; "scroll"/"inview" are aliases): timed build once the figure is in view; "scrub": scroll-linked
    var mode = opts.animate || 'view';
    if (mode === 'inview' || mode === 'scroll') mode = 'view';
    if ((mode === 'view' || mode === 'scrub') && (RM.matches || !W.IntersectionObserver)) mode = 'none';
    if (mode === 'now' && RM.matches) mode = 'none';
    this.mode = mode;
    if ((mode === 'now' || mode === 'view') && opts.replay !== false && opts.controls !== false) {
      var rb = this.rb = H('button', 'pf-replay', foot);
      this._rbShow(false);                                  // invisible (space kept) until the build has finished
      rb.type = 'button';
      rb.innerHTML = '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M13.5 8A5.5 5.5 0 1 1 8 2.5c1.7 0 3.2.8 4.2 2" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"/><path d="M12.8 1.2v3.6H9.2" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></svg>Replay';
      rb.setAttribute('aria-label', 'Replay the build-up animation');
      rb.onclick = function () { self.replay(); };
    }
    this._footVis = function () { foot.style.display = opts.footer !== false && [].some.call(foot.children, function (c) { return !c.hidden; }) ? '' : 'none'; };
    this._footVis();
    this.P = 0; this.steps = (typeof this.R.steps === 'function' ? this.R.steps(this) : this.R.steps) || 1; this.w = 0;
    this._controls();
    // interactions
    var st = this.stage;
    this._on(st, 'pointermove', function (e) { if (e.pointerType !== 'touch') self._hover(e, false); });
    this._on(st, 'pointerleave', function () { self._unhover(); });
    this._on(st, 'click', function (e) { self._hover(e, true); });
    this._on(st, 'keydown', function (e) { self._key(e); });
    this._on(st, 'blur', function () { self._unhover(); });
    // resize
    if (W.ResizeObserver) { this.ro = new ResizeObserver(function () { self._queue(); }); this.ro.observe(this.stage); }
    else this._on(W, 'resize', function () { self._queue(); });
    all.push(this);
    // build-up: "scroll" (default) maps the figure's position in the viewport to the build state
    this.P = mode === 'none' ? this.steps : 0;
    this.draw();
    if (mode === 'now') this.play();
    else if (mode === 'view') watch(this);
    else if (mode === 'scrub') track(this);
  }
  var FP = Fig.prototype;
  FP.col = function (h) { return h && this.dark() ? lift(h) : h; };
  FP._on = function (t, ev, fn) { t.addEventListener(ev, fn); (this._ls = this._ls || []).push([t, ev, fn]); };
  FP._queue = function () {
    var self = this;
    if (this._q) return;
    this._q = W.requestAnimationFrame(function () { self._q = 0; var w = self.stage.clientWidth; if (Math.abs(w - self.w) >= 1) self.draw(); });
  };
  FP.dark = function () {
    var n = this.el.closest('[data-theme]'), t = n && n.getAttribute('data-theme');
    if (t === 'dark') return true;
    if (t === 'light') return false;
    // no data-theme: light, unless prefers-color-scheme is opted into (PaperFigs.config({theme:"auto"}) or data-pf-theme="auto")
    var a = this.el.closest('[data-pf-theme]'), pa = a && a.getAttribute('data-pf-theme');
    return (pa ? pa === 'auto' : CFG.theme === 'auto') && CS.matches;
  };
  FP._sel = function (s) {
    if (!s) return;
    var st = this.state;
    if (s.metric) st.metric = s.metric;
    if (s.layout) st.layout = s.layout;
    if ('highlight' in s) st.hl = s.highlight;
    if (s.view) st.view = s.view;
    if (s.panel != null || s.dataset != null) st.sel[s.panel || '*'] = s.dataset || 'avg';
  };
  FP.select = function (s) { this._sel(s); this.state.pv = null; this._pvk = null; this._finish(); this._controls(); this.draw(); this._emit(); return this; };
  FP.setMetric = function (m) { this.state.metric = m; this._finish(); this._controls(); this.draw(); this._emit(); return this; };
  FP.setLayout = function (l) { this.state.layout = l; this._finish(); this._controls(); this.draw(); this._emit(); return this; };
  // a selection made while the figure is building (or before it started) jumps to the final state
  FP._finish = function () {
    if ((this.mode !== 'view' && this.mode !== 'now') || this.P >= this.steps) return;
    if (this.raf) W.cancelAnimationFrame(this.raf);
    this.raf = 0; this.P = this.steps; this._done();
  };
  FP._reset = function () {
    if (this.raf) W.cancelAnimationFrame(this.raf);
    this.raf = 0; this.apply(0); this._unhover();
    this._rbShow(false);
  };
  FP._done = function () { this._rbShow(true); };
  FP._rbShow = function (on) {
    var rb = this.rb; if (!rb) return;
    rb.style.visibility = on ? '' : 'hidden'; rb.tabIndex = on ? 0 : -1;
    if (on) rb.removeAttribute('aria-hidden'); else rb.setAttribute('aria-hidden', 'true');
  };
  // an interaction during (or before) the build shows the final state at once
  FP._finishNow = function () {
    if ((this.mode === 'view' || this.mode === 'now') && this.P < this.steps) { this._finish(); this.apply(this.steps); }
  };
  FP._emit = function () {
    if (this.o.onSelect) { var s = this.state; this.o.onSelect({ id: this.id, metric: s.metric, layout: s.layout, selected: JSON.parse(JSON.stringify(s.sel)), highlight: s.hl }); }
  };
  FP.destroy = function () {
    if (this.ro) this.ro.disconnect();
    untrack(this); unwatch(this);
    if (this.raf) W.cancelAnimationFrame(this.raf);
    (this._ls || []).forEach(function (l) { l[0].removeEventListener(l[1], l[2]); });
    hideTip();
    if (this.root.parentNode) this.root.parentNode.removeChild(this.root);
    all.splice(all.indexOf(this), 1);
  };

  /* controls: toolbar (tabs, toggles, replay) + per-panel chip overlays (by renderer) */
  FP._controls = function () {
    var self = this, bar = this.bar;
    bar.innerHTML = '';
    if (this.o.controls === false) return;
    var C = this.R.controls ? this.R.controls(this) : {};
    (C.groups || []).forEach(function (gr) { self._group(bar, gr); });
    if (this.R.hint) { var hn = H('span', 'pf-uihint', bar, this.R.hint(this, COARSE.matches)); hn.setAttribute('aria-hidden', 'true'); }
  };
  // hover preview: a temporary selection shown while a line/bar/legend entry is hovered (pins stay in state)
  FP._preview = function (pv) {
    var k = pv ? JSON.stringify(pv) : null;
    if (k === (this._pvk || null)) return false;
    this._pvk = k; this.state.pv = pv || null;
    if (pv) this._finish();
    this.draw();
    return true;
  };
  FP._clear = function () { // back to the default view (Average / All / no highlight)
    this.state.sel = {}; this.state.hl = null; this.state.pv = null; this._pvk = null;
    this._finish(); this._controls(); this.draw(); this._emit();
  };
  // gr: {label, items:[{label, value, on, color, box}], onpick(value)}
  FP._group = function (parent, gr, cls) {
    var g = H('div', cls || 'pf-group', parent);
    g.setAttribute('role', 'group');
    if (gr.aria || gr.label) g.setAttribute('aria-label', gr.aria || gr.label);
    if (gr.label) H('span', 'pf-group-lab', g, gr.label);
    gr.items.forEach(function (it) {
      var b = H('button', gr.tab ? 'pf-tab' : 'pf-chip', g);
      b.type = 'button';
      b.setAttribute('aria-pressed', it.on ? 'true' : 'false');
      if (it.color) { var sw = H('span', 'pf-sw' + (it.box ? ' pf-sw-box' : ''), b); sw.style[it.box ? 'background' : 'color'] = it.color; if (it.thick) sw.style.borderTopWidth = '4px'; }
      b.appendChild(DOC.createTextNode(it.label));
      if (it.title) b.title = it.title;
      b.onclick = function () { gr.onpick(it.value); };
    });
    return g;
  };

  /* drawing context */
  FP.draw = function () {
    var self = this, w = this.stage.clientWidth || this.el.clientWidth || 600;
    this.w = w;
    var dark = this.dark(), fam = W.getComputedStyle(this.root).fontFamily;
    this.root.classList.toggle('pf-dark', dark);
    if (this._dk != null && this._dk !== dark) this._controls();
    this._dk = dark;
    var C = this.C = {
      W: w, dark: dark, fam: fam, id: 'pf' + this.n,
      col: function (h) { return h && dark ? lift(h) : h; },
      fa: function (a) { return dark ? Math.min(1, a * 1.35) : a; },
      edge: 'var(--pf-bg)'
    };
    this.anims = []; this.targets = []; this.hov = null;
    this.stage.innerHTML = '';
    var svg = this.svg = S('svg', { xmlns: NS, role: 'img', 'aria-label': (this.data.paper_ref || '') + ' ' + (this.data.title || '') }, this.stage);
    this.defs = S('defs', null, svg);
    // the renderer sets C.s (px per pt) through C.setScale and returns {h}
    C.setScale = function (s, minFs) {
      C.s = s;
      C.pt = function (v) { return v * s; };
      C.lw = function (v, mn) { return Math.max(v * s, mn == null ? 0.6 : mn); };
      C.fs = function (v) { return Math.max(v * s, minFs || 10); };
    };
    C.setScale(1);
    var out = this.R.draw(this, C, svg) || {};
    if (out.html) { this.stage.removeChild(svg); this.stage.style.height = ''; this.hover = null; this.apply(this.P); if (this.mode === 'scrub') this._scroll(); return; }
    svg.setAttribute('width', out.w || w);
    svg.setAttribute('height', Math.ceil(out.h));
    svg.setAttribute('viewBox', out.viewBox || '0 0 ' + w + ' ' + Math.ceil(out.h));
    this.stage.style.height = out.w ? '' : Math.ceil(out.h) + 'px';
    this.hover = S('g', { 'pointer-events': 'none' }, svg);
    this.apply(this.P);
    if (this.mode === 'scrub') this._scroll();
    if (this._kidx != null && this.targets[this._kidx]) this._showTarget(this.targets[this._kidx], false);
  };

  /* ---------- build-up engine ---------- */
  // register an animated element: step s (1..steps), kind fade|reveal|pop|grow, t0..t1 sub-range of the step
  FP.anim = function (el, s, kind, o) {
    o = o || {};
    var a = { el: el, s: s, k: kind, t0: o.t0 || 0, t1: o.t1 == null ? 1 : o.t1, o: o };
    if (kind === 'reveal') {
      var id = this.C.id + 'c' + this.anims.length, cp = S('clipPath', { id: id }, this.defs);
      a.rect = S('rect', { x: r2(o.x0), y: -2000, width: 0, height: 6000 }, cp);
      a.url = 'url(#' + id + ')';
    }
    this.anims.push(a);
    return el;
  };
  var KIND = {
    fade: function (a, t) { a.el.style.opacity = t >= 1 ? '' : EASE.out(t); },
    reveal: function (a, t) {
      if (t >= 1) { a.el.removeAttribute('clip-path'); return; }
      a.rect.setAttribute('width', r2(Math.max(0, (a.o.x1 - a.o.x0) * EASE.io(t))));
      a.el.setAttribute('clip-path', a.url);
    },
    pop: function (a, t) {
      if (t >= 1) { a.el.removeAttribute('transform'); a.el.style.opacity = ''; return; }
      var s = t <= 0 ? 0.001 : EASE.back(t), cx = a.o.cx, cy = a.o.cy;
      a.el.setAttribute('transform', 'translate(' + r2(cx) + ' ' + r2(cy) + ') scale(' + s.toFixed(3) + ') translate(' + r2(-cx) + ' ' + r2(-cy) + ')');
      a.el.style.opacity = t <= 0 ? 0 : 1;
    },
    draw: function (a, t) { // stroked paths draw in along their length
      var el = a.el;
      if (t >= 1) { el.style.strokeDasharray = ''; el.style.strokeDashoffset = ''; el.style.opacity = ''; return; }
      if (a.len == null) { try { a.len = el.getTotalLength(); } catch (e) { a.len = 0; } }
      if (!a.len) { el.style.opacity = t <= 0 ? 0 : ''; return; }
      el.style.strokeDasharray = a.len + ' ' + a.len;
      el.style.strokeDashoffset = a.len * (1 - EASE.io(t));
      el.style.opacity = t <= 0 ? 0 : '';
    },
    move: function (a, t) { // a piece travels from (dx, dy) to its place (ladder dots)
      if (t >= 1) { a.el.removeAttribute('transform'); a.el.style.opacity = ''; return; }
      var e = EASE.io(Math.max(0, t));
      a.el.setAttribute('transform', 'translate(' + r2(a.o.dx * (1 - e)) + ' ' + r2(a.o.dy * (1 - e)) + ')');
      a.el.style.opacity = t <= 0 ? 0 : Math.min(1, t * 4);
    },
    grow: function (a, t) { // bars: scale in y from the baseline
      var s = t <= 0 ? 0.0001 : EASE.out(t), by = a.o.base;
      if (t >= 1) { a.el.removeAttribute('transform'); a.el.style.opacity = ''; return; }
      a.el.setAttribute('transform', 'translate(0 ' + r2(by) + ') scale(1 ' + s.toFixed(4) + ') translate(0 ' + r2(-by) + ')');
      a.el.style.opacity = t <= 0 ? 0 : 1;
    }
  };
  FP.apply = function (P) {
    this.P = P;
    this.anims.forEach(function (a) {
      var q = clamp(P - (a.s - 1), 0, 1), t = clamp((q - a.t0) / ((a.t1 - a.t0) || 1), 0, 1);
      a.t = t;
      if (a.rect) a.front = t >= 1 ? 1e9 : a.o.x0 + (a.o.x1 - a.o.x0) * EASE.io(t);
      KIND[a.k](a, t);
    });
    this.root.setAttribute('data-step', Math.round(P * 100) / 100);
    if (this.R.applied) this.R.applied(this, P);
  };
  FP.play = function (to, opts) {
    var self = this, D = this.R.dur || [], target = to == null ? this.steps : to, back = target < this.P, last = null;
    if (this.raf) W.cancelAnimationFrame(this.raf);
    var fast = (opts && opts.fast) || 1, sum = 0, n = this.steps;
    for (var i = 0; i < n; i++) sum += D[i] || 800;
    var qk = opts && opts.quick ? Math.min(1500, 400 * n) / sum : 0, qd = opts && opts.quick && this.R.quick, sc = (opts && opts.scale) || 1;
    var bf = this.o.buildFactor > 0 ? +this.o.buildFactor : (this.R.buildFactor || 1);   // per-figure factor on top of CFG.build
    function tick(ts) {
      var dt = last == null ? 0 : Math.min(ts - last, 64); last = ts;
      var P = self.P, k = clamp(Math.floor(back ? P - 1e-9 : P), 0, self.steps - 1);
      var d = (qd ? qd[k] : qk ? clamp((D[k] || 800) * qk, 250, 450) : (D[k] || 800) / fast) * sc * CFG.build * bf;
      P = back ? Math.max(target, P - dt / 350) : Math.min(target, P + dt / d);
      self.apply(P);
      if (P !== target) self.raf = W.requestAnimationFrame(tick);
      else { self.raf = 0; if (P >= self.steps) self._done(); }
    }
    this.raf = W.requestAnimationFrame(tick);
  };
  FP.step = function (k, opts) {
    k = clamp(+k || 0, 0, this.steps);
    if (this.mode === 'scrub' || this.mode === 'view') { untrack(this); unwatch(this); this.mode = 'manual'; }
    var instant = (opts && opts.instant) || RM.matches || k % 1 !== 0;
    if (instant) { if (this.raf) W.cancelAnimationFrame(this.raf); this.raf = 0; this.apply(k); }
    else this.play(k, { fast: Math.max(1, Math.abs(k - this.P)) > 1 ? 1.6 : 1 });
    return this;
  };
  FP.replay = function (ro) {
    if (this.mode === 'scrub') { this._scroll(); return this; }
    if (RM.matches) { this.apply(this.steps); return this; }
    this._rbShow(false);
    this.apply(0); this.play(null, { quick: this.mode === 'view', scale: (ro && ro.scale) || this.R.replayScale || 1.8 });   // a Replay takes ~3.5 s
    return this;
  };

  /* ---------- timed build on view (default) ---------- */
  // plays (about 1.5 s) once 40% of the plot is visible or its top has passed 75% of the viewport height;
  // resets silently to step 0 when the plot leaves the viewport below (the reader scrolled back up above it),
  // and plays again when it comes back; stays built when the reader scrolls on past it.
  var VW = { io: null };
  function watch(f) {
    if (!VW.io) {
      var th = []; for (var i = 0; i <= 20; i++) th.push(i / 20);
      VW.io = new IntersectionObserver(function (es) {
        es.forEach(function (en) {
          var f = en.target.__pf3, vh = W.innerHeight || DOC.documentElement.clientHeight;
          if (!f) return;
          if (!en.isIntersecting) {
            if (en.boundingClientRect.top > 0 && (f.P > 0 || f.raf)) f._reset();   // left below: un-build
            return;
          }
          if (f.P > 0 || f.raf) return;
          // Measure the vertical fraction of the figure in view.
          var r = en.boundingClientRect, vis = (Math.min(r.bottom, vh) - Math.max(r.top, 0)) / Math.max(1, r.height);
          if (vis >= 0.4 || r.top <= 0.75 * vh) f.play(null, { quick: true });
        });
      }, { threshold: th });
    }
    f.stage.__pf3 = f; f._watched = true;
    VW.io.observe(f.stage);
  }
  function unwatch(f) { if (VW.io && f._watched) { VW.io.unobserve(f.stage); f._watched = false; } }

  /* ---------- scroll-linked build ("scrub", opt-in) ---------- */
  // progress 0 when the plot's top is at 90% of the viewport height; 1 when its top reaches 40%, or earlier
  // for tall plots: complete when the plot's bottom reaches 96% of the viewport (never needs extra scrolling).
  // If the page cannot scroll that far, the end point moves to where the plot can actually get to.
  FP._scroll = function () {
    if (this.mode !== 'scrub') return;
    var r = this.stage.getBoundingClientRect();
    if (!r.width && !r.height) return;                  // hidden (e.g. closed <details>): keep the state
    var de = DOC.documentElement, se = DOC.scrollingElement || de, vh = W.innerHeight || de.clientHeight;
    var top0 = vh * 0.9, top1 = Math.min(vh * 0.4, vh * 0.96 - r.height);
    var reach = r.top - Math.max(0, se.scrollHeight - vh - (W.pageYOffset || se.scrollTop || 0));
    if (reach > top1) top1 = reach;
    if (top0 < top1 + vh * 0.15) top0 = top1 + vh * 0.15;
    var P = clamp((top0 - r.top) / (top0 - top1), 0, 1) * this.steps;
    if (Math.abs(P - this.P) > 1e-4) this.apply(P);
  };
  var SC = { near: [], io: null, q: 0 };
  function onScroll() {
    if (SC.q) return;
    SC.q = W.requestAnimationFrame(function () { SC.q = 0; SC.near.forEach(function (f) { f._scroll(); }); });
  }
  function track(f) {
    if (!SC.io) {
      SC.io = new IntersectionObserver(function (es) {
        es.forEach(function (en) {
          var f = en.target.__pf2, i; if (!f) return;
          f._scroll();                                     // also on leaving: settle at 0 or 1 after a fast fling
          i = SC.near.indexOf(f);
          if (en.isIntersecting && i < 0) SC.near.push(f);
          else if (!en.isIntersecting && i >= 0) SC.near.splice(i, 1);
        });
      }, { rootMargin: '30% 0px 30% 0px' });
      W.addEventListener('scroll', onScroll, { passive: true, capture: true });
      W.addEventListener('resize', onScroll, { passive: true });
    }
    f.stage.__pf2 = f;
    SC.io.observe(f.stage);
    f._scroll();
  }
  function untrack(f) {
    if (SC.io && f.stage) SC.io.unobserve(f.stage);
    var i = SC.near.indexOf(f); if (i >= 0) SC.near.splice(i, 1);
  }

  /* ---------- hover / click / keyboard over targets ---------- */
  // target: {x,y} point | {hx0,hx1,y} horizontal line | {rx0,rx1,ry0,ry1} rect; plus tip(), sel (selection object), fx(g) overlay
  FP.addTarget = function (t) { if (!('a' in t)) t.a = this.anims[this.anims.length - 1]; this.targets.push(t); return t; };
  function shown(t) { // only what is drawn at the current build state can be hovered
    var a = t.a;
    if (!a || a.t >= 1) return true;
    if (!(a.t > 0)) return false;
    if (a.rect) return t.x != null && t.rx0 == null ? t.x <= a.front + 2 : t.hx0 != null ? a.front > t.hx0 + 8 : true;
    return a.t > 0.05;
  }
  FP._near = function (px, py) {
    var best = null, bd = 1e9, R = Math.max(14, this.C.pt(16));
    this.targets.forEach(function (t) {
      var d;
      if (!shown(t)) return;
      if (t.rx0 != null) d = (px >= t.rx0 && px <= t.rx1 && py >= t.ry0 - 4 && py <= t.ry1) ? 0 : 1e9;
      else if (t.hx0 != null) d = (px >= t.hx0 && px <= t.hx1) ? Math.abs(py - t.y) + 5 : 1e9;
      else if (t.curve) { d = 1e9; for (var i = 0; i < t.curve.length - 1; i++) { var a = t.curve[i], b = t.curve[i + 1]; d = Math.min(d, segD(px, py, a, b) + 3); } }
      else d = Math.hypot(px - t.x, py - t.y);
      d += (t.pri || 0);
      if (d < bd) { bd = d; best = t; }
    });
    return bd <= R ? best : null;
  };
  function segD(px, py, a, b) {
    var dx = b[0] - a[0], dy = b[1] - a[1], l = dx * dx + dy * dy, t = l ? clamp(((px - a[0]) * dx + (py - a[1]) * dy) / l, 0, 1) : 0;
    return Math.hypot(px - a[0] - t * dx, py - a[1] - t * dy);
  }
  FP._pt = function (e) { var r = this.svg.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
  FP._hover = function (e, click) {
    if (this.raf) this._finishNow();   // interacting mid-build: show it all
    if (this.R.hover) return this.R.hover(this, e, click);
    var p = this._pt(e), t = this._near(p[0], p[1]);
    if (click) {
      if (this.R.click) this.R.click(this, t, p);
      else if (t && t.sel) this.select(t.sel);
      t = this._near(p[0], p[1]);
      if (t && (t.curve || t.follow)) t = Object.assign({}, t, { cx: p[0], mx: p[0] });
      if (t && (e.pointerType === 'touch' || e.pointerType === 'pen' || !e.pointerType)) this._showTarget(t, e); else if (!t) this._unhover();
      return;
    }
    if (this.R.preview && this._preview(t ? (t.pv || t.sel || null) : null)) t = this._near(p[0], p[1]);
    if (t && (t.curve || t.follow)) t = Object.assign({}, t, { cx: p[0], mx: p[0] });
    if (t) this._showTarget(t, e); else this._unhover();
  };
  FP._showTarget = function (t, e) {
    var h = this.hover;
    while (h.firstChild) h.removeChild(h.firstChild);
    if (t.fx) t.fx(h, t);
    var r = this.svg.getBoundingClientRect(), x = e && e.clientX != null ? e.clientX : r.left + (t.x != null ? t.x : t.cx != null ? t.cx : ((t.hx0 || t.rx0) + (t.hx1 || t.rx1)) / 2);
    var y = e && e.clientY != null ? e.clientY : r.top + (t.y != null ? t.y : t.ry0);
    if (e && t.x != null && !t.follow) { x = r.left + t.x; y = r.top + t.y; }
    showTip(t.tip(t), x, y, this.C.dark, t.below && r.top + t.below);
    this.hov = t;
  };
  FP._unhover = function () { if (this.R.unhover) return this.R.unhover(this); if (this.R.preview && this.state.pv) this._preview(null); var h = this.hover; if (h && h.firstChild) while (h.firstChild) h.removeChild(h.firstChild); hideTip(); this.hov = null; };
  FP._key = function (e) {
    if (this.R.key) return this.R.key(this, e);
    if (this.R.series) return this._seriesKey(e);
    var n = this.targets.length, k = e.key;
    if (!n || !this.targets.some(shown)) return;
    if (k === 'ArrowRight' || k === 'ArrowDown' || k === 'ArrowLeft' || k === 'ArrowUp') {
      e.preventDefault();
      var d = (k === 'ArrowRight' || k === 'ArrowDown') ? 1 : -1;
      this._kidx = this._kidx == null ? (d > 0 ? 0 : n - 1) : (this._kidx + d + n) % n;
      while (!shown(this.targets[this._kidx])) this._kidx = (this._kidx + d + n) % n;
      this._showTarget(this.targets[this._kidx], null);
    } else if (k === 'Enter' || k === ' ') {
      var t = this.targets[this._kidx];
      if (t && t.sel) { e.preventDefault(); var i = this._kidx; this.select(t.sel); this._kidx = i; if (this.targets[i]) this._showTarget(this.targets[i], null); }
    } else if (k === 'Escape') { this._kidx = null; this._unhover(); }
  };

  // keyboard for figures with selectable series: arrows step through the series (preview), Enter pins, Esc clears
  FP._seriesKey = function (e) {
    var L = this.R.series(this), k = e.key, n = L.length;
    if (!n) return;
    if (k === 'ArrowRight' || k === 'ArrowDown' || k === 'ArrowLeft' || k === 'ArrowUp') {
      e.preventDefault();
      var d = (k === 'ArrowRight' || k === 'ArrowDown') ? 1 : -1;
      this._sidx = this._sidx == null ? (d > 0 ? 0 : n - 1) : (this._sidx + d + n) % n;
      var it = L[this._sidx], key = JSON.stringify(it.pv);
      this._preview(it.pv);
      var ts = this.targets.filter(function (t) { return JSON.stringify(t.pv || t.sel) === key && shown(t); });
      var t = ts.filter(function (t) { return t.x != null; }).pop() || ts[0];
      if (t) this._showTarget(t, null);
    } else if ((k === 'Enter' || k === ' ') && this._sidx != null) {
      e.preventDefault(); this.select(L[this._sidx].pin || L[this._sidx].pv);
    } else if (k === 'Escape') { this._sidx = null; hideTip(); this._clear(); }
  };
  var COARSE = mm('(pointer: coarse)');

  function ciNote() { return ''; }
  function ciStr(lo, hi, d) { return lo == null || hi == null ? null : fmtV(lo, d) + ' – ' + fmtV(hi, d); }
  function cfgStr(c) {
    if (!c) return null;
    var m = { factors: 'factors', regularization: 'reg', alpha: 'α', iterations: 'iters' }, s = [];
    for (var k in c) if (c[k] != null) s.push((m[k] || k) + ' ' + c[k]);
    return s.join(' · ');
  }
  // linear interpolation of a [x,y] curve in log10 x
  function interpLog(curve, x) {
    for (var i = 0; i < curve.length - 1; i++) {
      var a = curve[i], b = curve[i + 1];
      if (x >= a[0] && x <= b[0]) { var t = (Math.log10(x) - Math.log10(a[0])) / (Math.log10(b[0]) - Math.log10(a[0])); return a[1] + t * (b[1] - a[1]); }
    }
    return null;
  }
  function shortName(d) { return (d.short || d.label || d.key).replace(/^(AZ|GR)\s+/, ''); }
  function xy(p) { return Array.isArray(p) ? p : [p.x, p.y]; }

  /* =====================================================================
   * Fig. 1: CF scaling hero (2 panels, log x)
   * ===================================================================== */
  var RENDER = {};
  RENDER.fig1 = {
    steps: 4, dur: [700, 1100, 1000, 700],
    metric: function (F) { var m = F.data.metrics; return m[F.state.metric] ? F.state.metric : (F.data.default_metric || 'ndcg10'); },
    controls: function (F) {
      var ms = Object.keys(F.data.metrics), cur = this.metric(F), gs = [];
      if (ms.length > 1) gs.push({ label: 'Metric', tab: true, items: ms.map(function (m) { return { label: F.data.metrics[m].label || m, value: m, on: m === cur }; }), onpick: function (v) { F.setMetric(v); } });
      return { groups: gs };
    },
    draw: function (F, C, svg) {
      var D = F.data, M = D.metrics[this.metric(F)], panels = M.panels, W_ = C.W, narrow = W_ < 560;
      var cols = narrow ? 1 : panels.length;
      // scale: the paper canvas is 15.3in (1101.6pt) wide for 2 panels; stacked uses a 7in-wide design
      C.setScale(clamp(W_ / (narrow ? 480 : 965), 0.3, 1.1), narrow ? 10.5 : 10);
      var fsT = C.fs(16.5), fsL = C.fs(18), pad = C.pt(12.5);
      var ytw = panels.map(function (P) { return ytickW(C, P.yticks); });
      var left = fsL * 1.25 + C.pt(4) + ytw[0] + C.pt(4), right = C.pt(narrow ? 12 : 10);
      var gap = narrow ? 0 : Math.max.apply(0, ytw.slice(1)) + 0.045 * W_;
      var pw = (W_ - left - right - (cols - 1) * gap) / cols, ph = narrow ? pw / 1.55 : pw / 2.227;
      var chipsH = [];
      var titleH = C.fs(18) * 1.2 + C.pt(6), xlabH = pad + fsT * 1.05 + C.pt(4) + fsL * 1.2;
      var boxes = [], y = 0;
      panels.forEach(function (P, i) {
        var c = i % cols;
        if (c === 0 && i > 0) y += ph + xlabH + C.pt(narrow ? 14 : 0);
        var top = y + (Math.max.apply(0, cols === 1 ? [chipsH[i] || 0] : chipsH.concat([0]))) + titleH;
        boxes.push({ x: left + c * (pw + gap), y: top, w: pw, h: ph });
        if (c === cols - 1 || i === panels.length - 1) y = top;
      });
      var root = S('g', null, svg), self = this;
      var bottom = boxes[boxes.length - 1].y + ph + xlabH;
      panels.forEach(function (P, i) { self.panel(F, C, root, P, boxes[i], i === 0 || narrow ? M.y_label : null, D.x.label, i); });
      if (this.legend === false) return { h: bottom + 4 };   // direct labels instead (fig1tt)
      // legend (grey handles, as in the paper)
      var lfs = C.fs(16.5), g = '#808080', edge = C.edge;
      var ents = [
        { label: 'Interactions (mean)', draw: function (p, x, y, l) { S('line', { x1: x, x2: x + l, y1: y, y2: y, stroke: g, 'stroke-width': C.lw(3.0) }, p); } },
        { label: 'Interactions (per-dataset)', draw: function (p, x, y, l) { S('line', { x1: x, x2: x + l, y1: y, y2: y, stroke: g, 'stroke-opacity': 0.55, 'stroke-width': C.lw(1.4) }, p); } },
        { label: 'Text (mean)', draw: function (p, x, y, l) { var w = C.lw(2.4); S('line', { x1: x, x2: x + l, y1: y, y2: y, stroke: g, 'stroke-width': w, 'stroke-dasharray': dashes(C, w) }, p); } },
        { label: 'Text (per-dataset)', draw: function (p, x, y, l) { var w = C.lw(1.0); S('line', { x1: x, x2: x + l, y1: y, y2: y, stroke: g, 'stroke-opacity': 0.55, 'stroke-width': w, 'stroke-dasharray': dashes(C, w) }, p); } },
        { label: 'Crossover', draw: function (p, x, y, l) { S('path', { d: starPath(x + l / 2, y, C.pt(14)), fill: g, stroke: edge, 'stroke-width': C.lw(0.8) }, p); } }
      ];
      var lg = legend(root, ents, { ctx: C, fs: lfs, maxW: W_ - 4, hl: 1.3, hp: 0.35, cs: 0.7 });
      var ly = bottom + C.pt(narrow ? 10 : 8);
      lg.setAttribute('transform', 'translate(' + r2(Math.max(2, (narrow ? W_ : (boxes[0].x + boxes[boxes.length - 1].x + pw)) / (narrow ? 2 : 2) - lg.w / 2 + (narrow ? 0 : 0))) + ' ' + r2(ly) + ')');
      if (!narrow) lg.setAttribute('transform', 'translate(' + r2(clamp((boxes[0].x - left * 0.35 + boxes[boxes.length - 1].x + pw) / 2 - lg.w / 2, 2, W_ - lg.w - 2)) + ' ' + r2(ly) + ')');
      return { h: ly + lg.h + 3 };
    },
    panel: function (F, C, root, P, b, ylab, xlab, pi) {
      var D = F.data, X = scale(true, P.xlim, b.x, b.x + b.w), Y = scale(false, P.ylim, b.y + b.h, b.y);
      var pv = F.state.pv, focus = pv && pv.panel === P.domain && pv.dataset ? pv.dataset : (F.state.sel[P.domain] || F.state.sel['*'] || 'avg'), isAvg = focus === 'avg';
      var fc = C.col(P.color), ax = axes(C, root, { b: b, X: X, Y: Y, xlim: P.xlim, ylim: P.ylim, xlog: true, xticks: P.xticks, xtl: P.xtick_labels, bold: P.bold_tick, yticks: P.yticks, gx: { major: 1, minor: 1 }, title: P.domain });
      var fsL = C.fs(18), fsT = C.fs(16.5), pad = C.pt(12.5);
      // x label (shrinks to fit narrow panels)
      var xfs = fsL; while (tw(xlab, xfs, false, C.fam) > b.w + C.pt(40) && xfs > 9) xfs -= 0.5;
      T(ax, b.x + b.w / 2, b.y + b.h + pad + fsT * 1.05 + C.pt(4) + xfs * 0.9, xlab, { fs: xfs, anchor: 'middle', cls: 'pf-ink' });
      if (ylab) { var yx = b.x - ytickW(C, P.yticks) - C.pt(4) - fsL * 0.25; T(ax, yx, b.y + b.h / 2, ylab, { fs: fsL, anchor: 'middle', rot: -90, cls: 'pf-ink' }); }
      ax.frame();
      var clipId = C.id + 'p' + pi; S('rect', { x: b.x, y: b.y, width: b.w, height: b.h }, S('clipPath', { id: clipId }, F.defs));
      var clip = 'url(#' + clipId + ')', ci = ciNote(D), x0r = b.x - 4, metricLab = (D.metrics[this.metric(F)] || {}).label || 'value';
      var gBack = S('g', null, root), gMean = S('g', null, root), gFront = S('g', null, root), gLab = S('g', null, root);
      var obstacles = [];
      // per-dataset layers
      P.datasets.forEach(function (d, di) {
        var sel = focus === d.key, dim = !isAvg && !sel, c = C.col(d.color), g = sel ? gFront : gBack;
        var k = dim ? 0.3 : 1, cf = d.cf.map(function (p) { return [X(p.x), Y(p.y)]; });
        obstacles.push(cf);
        // text line (+ CI band when selected)
        var ty = Y(d.text.y), gt = S('g', null, g);
        if (sel && d.text.lo != null) S('rect', { x: b.x, width: b.w, y: r2(Y(d.text.hi)), height: r2(Y(d.text.lo) - Y(d.text.hi)), fill: c, 'fill-opacity': 0.13 }, gt);
        line(C, gt, [[b.x, ty], [b.x + b.w, ty]], { c: c, lw: sel ? 1.8 : 1.0, a: C.fa(sel ? 0.95 : 0.42) * k, dash: '--' });
        F.anim(gt, 1, 'reveal', { x0: x0r, x1: b.x + b.w + 4, t0: 0.1 + di * 0.08, t1: 0.75 + di * 0.08 });
        F.addTarget({ hx0: b.x, hx1: b.x + b.w, y: ty, pri: sel ? -4 : dim ? 6 : 2, sel: { panel: P.domain, dataset: d.key },
          fx: function (h) { if (d.text.lo != null) S('rect', { x: b.x, width: b.w, y: r2(Y(d.text.hi)), height: r2(Math.max(1, Y(d.text.lo) - Y(d.text.hi))), fill: c, 'fill-opacity': 0.2 }, h); line(C, h, [[b.x, ty], [b.x + b.w, ty]], { c: c, lw: 2, a: 1, dash: '--' }); },
          tip: function () { return tipHTML({ title: d.label + ' · Text (zero-shot ' + (d.text.model || 'LLM') + ')', color: c, rows: [[metricLab, '<b>' + fmtV(d.text.y) + '</b>'], ['95% CI', ciStr(d.text.lo, d.text.hi) && ciStr(d.text.lo, d.text.hi) + ''], ['test users', d.text.n_users != null ? fmtInt(d.text.n_users) : null]], note: 'Zero-shot: no training interactions.' }); } });
        // CF curve: band, line, extrapolation, markers
        var gc = S('g', null, g), lastPt = d.cf[d.cf.length - 1], cr = d.crossover;
        if (sel && d.cf[0].lo != null) band(C, gc, d.cf.map(function (p) { return [X(p.x), Y(p.hi)]; }).concat(d.cf.slice().reverse().map(function (p) { return [X(p.x), Y(p.lo)]; })), { c: c, a: 0.18, clip: clip });
        line(C, gc, cf, { c: c, lw: sel ? 2.6 : 1.4, a: C.fa(sel ? 0.95 : 0.40) * k, clip: clip });
        if (cr && cr.kind === 'extrapolated') {
          var ef = cr.extrap_from || [lastPt.x, lastPt.y];
          line(C, gc, [[X(ef[0]), Y(ef[1])], [X(cr.x), Y(cr.y)]], { c: c, lw: sel ? 2.0 : 1.2, a: (sel ? 0.85 : 0.45) * k, dash: '--', clip: clip });
        }
        dots(C, gc, cf, { s: sel ? 40 : 22, c: c, a: C.fa(sel ? 1 : 0.55) * k, ew: sel ? 0.9 : 0.5 });
        F.anim(gc, 2, 'reveal', { x0: x0r, x1: X(cr ? Math.max(cr.x, lastPt.x) : lastPt.x) + 12, t0: di * 0.12, t1: 0.7 + di * 0.12 });
        // the whole line (with its extrapolation) is a generous hover/tap target: dataset name and its crossover
        F.addTarget({ curve: cr && cr.kind === 'extrapolated' ? cf.concat([[X(cr.x), Y(cr.y)]]) : cf, pri: sel ? -3 : 1, sel: { panel: P.domain, dataset: d.key }, tip: function () {
          return tipHTML({ title: d.label, color: c, rows: [['crossover', cr ? '<b>≈ ' + fmtN(cr.x) + '</b> interactions' + (cr.kind === 'extrapolated' ? ' (extrapolated)' : '') : '–'], ['Text (' + (d.text.model || 'LLM') + ')', fmtV(d.text.y)]] });
        } });
        d.cf.forEach(function (p, pi_) {
          F.addTarget({ x: X(p.x), y: Y(p.y), pri: sel ? -6 : dim ? 4 : 0, sel: { panel: P.domain, dataset: d.key },
            fx: function (h) {
              if (p.lo != null) whisker(C, h, X(p.x), Y(p.lo), Y(p.hi), { c: c, lw: 1.6, cap: C.pt(4) });
              S('circle', { cx: X(p.x), cy: Y(p.y), r: C.pt(5), fill: c, stroke: C.edge, 'stroke-width': C.lw(1.2) }, h);
            },
            tip: function () {
              return tipHTML({ title: d.label + ' · Interactions (CF)', color: c, rows: [
                ['train interactions', '<b>' + fmtInt(p.x) + '</b> (' + fmtN(p.x) + ')'], [metricLab, '<b>' + fmtV(p.y) + '</b>'],
                ['95% CI', ciStr(p.lo, p.hi) && ciStr(p.lo, p.hi) + ''],
                ['test users', p.n_users != null ? fmtInt(p.n_users) : null], ['train users', p.train_users != null ? fmtInt(p.train_users) : null],
                ['CF config', cfgStr(p.config)]], note: 'Best of the CF tuning trials by validation NDCG@10, reported on test.' });
            } });
        });
        // crossover star (+ label when selected)
        if (cr) {
          var sx = X(cr.x), sy = Y(cr.y), gs = S('g', null, sel ? gLab : g);
          star(C, gs, sx, sy, { s: sel ? 300 : 90, c: c, a: C.fa(sel ? 1 : 0.55) * k, ew: sel ? 1.4 : 0.6 });
          F.anim(gs, 4, 'pop', { cx: sx, cy: sy, t0: 0.05 + di * 0.08, t1: 0.55 + di * 0.08 });
          if (sel) self_label(C, F, gLab, sx, sy, '≈ ' + fmtN(cr.x) + (cr.kind === 'extrapolated' ? ' (extrap.)' : ''), c, obstacles, b);
          F.addTarget({ x: sx, y: sy, pri: sel ? -8 : -1, sel: { panel: P.domain, dataset: d.key }, tip: function () {
            return tipHTML({ title: d.label + ' · crossover', color: c, rows: [['CF matches Text at', '<b>≈ ' + fmtInt(cr.x) + '</b> interactions (' + fmtN(cr.x) + ')'], [metricLab, fmtV(cr.y)], ['kind', cr.kind === 'extrapolated' ? 'extrapolated past the last CF point (' + fmtN((cr.extrap_from || [lastPt.x])[0]) + ')' : 'interpolated between CF points (log x)']] });
          } });
        }
      });
      // domain mean: text line + label, CF curve + label, big star
      var km = isAvg ? 1 : 0.25, mt = P.mean.text, my = Y(mt.y), gm = S('g', null, gMean);
      line(C, gm, [[b.x, my], [b.x + b.w, my]], { c: fc, lw: 2.4, a: 0.85 * km, dash: '--' });
      F.anim(gm, 1, 'reveal', { x0: x0r, x1: b.x + b.w + 4, t0: 0, t1: 0.7 });
      var tl = T(gMean, b.x + 0.012 * b.w, my - C.fs(12) * 0.22, 'Text (zero-shot LLM)', { fs: C.fs(12), bold: 1, fill: fc, op: isAvg ? 1 : 0.3 });
      F.anim(tl, 1, 'fade', { t0: 0.55, t1: 1 });
      F.addTarget({ hx0: b.x, hx1: b.x + b.w, y: my, pri: isAvg ? 1 : 8, sel: { panel: P.domain, dataset: 'avg' },
        fx: function (h) { if (mt.lo != null) S('rect', { x: b.x, width: b.w, y: r2(Y(mt.hi)), height: r2(Math.max(1, Y(mt.lo) - Y(mt.hi))), fill: fc, 'fill-opacity': 0.16 }, h); },
        tip: function () { return tipHTML({ title: P.domain + ' average · Text (zero-shot LLM)', color: fc, rows: [[metricLab, '<b>' + fmtV(mt.y) + '</b>'], ['95% CI', ciStr(mt.lo, mt.hi) && ciStr(mt.lo, mt.hi) + ''], ['datasets', P.datasets.map(function (d) { return esc(d.short || d.label); }).join(', ')]], note: 'Mean of the ' + P.datasets.length + ' datasets’ zero-shot GPT-5 scores.' }); } });
      var mc = P.mean.cf.map(function (p) { var q = xy(p); return [X(q[0]), Y(q[1])]; }), gmc = S('g', null, gMean), mcr = P.mean.crossover;
      line(C, gmc, mc, { c: fc, lw: 3.6, a: 0.95 * km, clip: clip });
      if (mcr && mcr.kind === 'extrapolated') { var mef = mcr.extrap_from || xy(P.mean.cf[P.mean.cf.length - 1]); line(C, gmc, [[X(mef[0]), Y(mef[1])], [X(mcr.x), Y(mcr.y)]], { c: fc, lw: 3.0, a: 0.85 * km, dash: '--', clip: clip }); }
      F.anim(gmc, 3, 'reveal', { x0: x0r, x1: X(mcr ? Math.max(mcr.x, xy(P.mean.cf[P.mean.cf.length - 1])[0]) : xy(P.mean.cf[P.mean.cf.length - 1])[0]) + 6, t0: 0, t1: 0.85 });
      obstacles.push(mc);
      F.addTarget({ curve: mc, pri: isAvg ? 2 : 9, sel: { panel: P.domain, dataset: 'avg' }, tip: function (t) {
        var xv = X.inv(t.cx), mcv = P.mean.cf.map(xy), x1 = mcv[mcv.length - 1][0]; xv = clamp(xv, mcv[0][0], x1);
        return tipHTML({ title: P.domain + ' average · Interactions (CF)', color: fc, rows: [['train interactions', '≈ ' + fmtN(xv)], [metricLab, '<b>' + fmtV(interpLog(mcv, xv)) + '</b>']], note: 'Mean of the ' + P.datasets.length + ' CF curves, interpolated in log x over the range all cover.' });
      } });
      // "Interactions (CF)" direct label along the curve (paper: frac 0.64 Amazon, 0.5 Goodreads; 9pt above)
      var frac = /amazon/i.test(P.domain) ? 0.64 : 0.5, lx = P.mean.cf.map(function (p) { return Math.log10(xy(p)[0]); }), tgt = lx[0] + frac * (lx[lx.length - 1] - lx[0]), ii = 1;
      while (ii < lx.length - 2 && lx[ii] < tgt) ii++;
      var a0 = mc[ii - 1], a1 = mc[ii + 1], ang = Math.atan2(-(a1[1] - a0[1]), a1[0] - a0[0]), dd = C.pt(9);
      var cl = T(gLab, mc[ii][0] - dd * Math.sin(ang), mc[ii][1] - dd * Math.cos(ang), 'Interactions (CF)', { fs: C.fs(12), bold: 1, fill: fc, anchor: 'middle', base: 'central', rot: -ang * 180 / Math.PI, op: isAvg ? 1 : 0.3 });
      F.anim(cl, 3, 'fade', { t0: 0.7, t1: 1 });
      if (mcr) {
        var bx = X(mcr.x), by = Y(mcr.y), gsm = S('g', null, isAvg ? gLab : gMean);
        star(C, gsm, bx, by, { s: 420, c: fc, a: isAvg ? 1 : 0.3, ew: 1.6 });
        F.anim(gsm, 4, 'pop', { cx: bx, cy: by, t0: 0.3, t1: 0.85 });
        if (isAvg) self_label(C, F, gLab, bx, by, '≈ ' + fmtN(mcr.x), fc, obstacles, b);
        F.addTarget({ x: bx, y: by, pri: isAvg ? -8 : 2, sel: { panel: P.domain, dataset: 'avg' }, tip: function () {
          return tipHTML({ title: P.domain + ' average · crossover', color: fc, rows: [['CF matches Text at', '<b>≈ ' + fmtInt(mcr.x) + '</b> interactions (' + fmtN(mcr.x) + ')'], [metricLab, fmtV(mcr.y)], ['kind', mcr.kind === 'extrapolated' ? 'extrapolated past the mean curve’s end' : 'interpolated (log x)']] });
        } });
      }
      // keep the selected dataset's label on top
      root.appendChild(gLab);
    },
    preview: true,
    hint: function (F, coarse) { return (coarse ? 'Tap' : 'Hover') + ' a line for its dataset'; },
    series: function (F) {
      var out = [];
      F.data.metrics[this.metric(F)].panels.forEach(function (P) {
        out.push({ pv: { panel: P.domain, dataset: 'avg' } });
        P.datasets.forEach(function (d) { out.push({ pv: { panel: P.domain, dataset: d.key } }); });
      });
      return out;
    },
    click: function (F, t) {
      if (t && t.sel) {
        var cur = F.state.sel[t.sel.panel] || 'avg';
        F.select({ panel: t.sel.panel, dataset: cur === t.sel.dataset ? 'avg' : t.sel.dataset });
      } else if (Object.keys(F.state.sel).some(function (k) { return F.state.sel[k] !== 'avg'; })) F._clear();
    }
  };
  function self_label(C, F, g, x, y, str, c, obs, b, stp) {
    var fs = C.fs(12.5), w = tw(str, fs, true, C.fam), p = placeLabel(C, x, y, w, fs, obs, b);
    var gt = S('g', null, g);
    T(gt, p[0], p[1], str, { fs: fs, bold: 1, fill: c, cls: 'pf-halo' }).setAttribute('style', 'paint-order:stroke;stroke:var(--pf-bg);stroke-width:' + r2(Math.max(2, fs * 0.22)) + 'px;stroke-linejoin:round');
    F.anim(gt, stp || 4, 'fade', { t0: 0.6, t1: 1 });
  }

  /* =====================================================================
   * shared: horizontal unit layout (panels with gaps in panel-width units)
   * ===================================================================== */
  // units: [{gap (pw multiples before it), ytw (px of tick labels if shown and not first)}]; returns xs and pw
  function rowLayout(avail, units) {
    var fixed = 0, mult = units.length;
    units.forEach(function (u, i) { if (i) { mult += u.gap || 0; fixed += u.ytw || 0; } });
    var pw = (avail - fixed) / mult, x = 0, xs = [];
    units.forEach(function (u, i) { if (i) x += (u.gap || 0) * pw + (u.ytw || 0); xs.push(x); x += pw; });
    return { pw: pw, xs: xs };
  }
  function cleanTex(s) {
    return String(s || '').replace(/\\ding\{72\}/g, '★').replace(/\\textbf\{([^}]*)\}/g, '$1').replace(/\\emph\{([^}]*)\}|\\textit\{([^}]*)\}/g, '$1$2')
      .replace(/~?\\ref\{[^}]*\}/g, ' (appendix)').replace(/\\&/g, '&').replace(/\$([^$]*)\$/g, '$1').replace(/\\,|\{,\}/g, ',')
      .replace(/--/g, '–').replace(/\\%/g, '%').replace(/\\[a-zA-Z]+\s*/g, '').replace(/[{}]/g, '').replace(/\s+/g, ' ').trim();
  }
  function ylab2(C, g, x, yc, lines, fs) { // multi-line rotated y label, centred at yc
    lines.forEach(function (s, i) { T(g, x + i * fs * 1.2, yc, s, { fs: fs, anchor: 'middle', rot: -90, cls: 'pf-ink' }); });
  }
  function selOf(F) { var pv = F.state.pv; return pv && pv.dataset ? pv.dataset : (F.state.sel['*'] || 'all'); }
  function patchH(C, col, edge) { return function (p, x, y, l) { var fsH = l / 2 * 0.7; S('rect', { x: x, y: y - fsH / 2, width: l, height: fsH, fill: col, stroke: edge || '#4c4c4c', 'stroke-width': C.lw(0.8, 0.5) }, p); }; }

  /* =====================================================================
   * Fig. 4 and multi-LLM: win-rate grids (4 metric panels, log x, parity)
   * ===================================================================== */
  // Both comparisons use the same domain colours for the curves. The background
  // identifies which representation wins for more than half of users.
  function winRateStyle(F, C) {
    var tags = F.data.id === 'fig4tt', colors = TT.cols(C);
    var ink = C.dark ? { i: '#7fd0cb', c: '#ffbf52', t: '#f0908d' } : { i: '#196e6a', c: '#996000', t: '#a34236' };
    return {
      opponent: tags ? 'Text + Tags' : 'Text',
      upper: colors.i, lower: tags ? TT.grad(F, C.id + 'tagBand', colors) : colors.t,
      interactions: ink.i, baseline: tags ? TT.grad(F, C.id + 'tagLabel', ink) : ink.t
    };
  }

  function winRateLabel(root, middle, size, style) {
    var label = S('g', { transform: 'translate(3 ' + r2(middle) + ') rotate(-90)' }, root);
    function row(y, prefix, name, color) {
      var text = T(label, 0, y, prefix, { fs: size, anchor: 'middle', cls: 'pf-ink' });
      S('tspan', { fill: color, 'font-weight': 700 }, text).textContent = name;
    }
    row(size * 0.95, 'Win rate of ', 'Interactions', style.interactions);
    row(size * 2.15, 'vs. ', style.opponent, style.baseline);
  }

  // Match the paper's two-column key, with independent scope, detail and label controls.
  function winLegend(F, C, b, mode) {
    var key = H('div', 'pf-win-key', F.stage);
    key.setAttribute('role', 'group');
    key.setAttribute('aria-label', 'Win rate legend');
    var size = Math.min(16, b.w / 14.6);
    Object.assign(key.style, { left: b.x + 'px', top: b.y + 2 + 'px', width: b.w + 'px', fontSize: size + 'px' });
    key.onpointermove = function (e) { e.stopPropagation(); hideTip(); };
    key.onkeydown = function (e) {
      e.stopPropagation();
      if (e.key === 'Escape') { F._clear(); F.stage.focus({ preventScroll: true }); }
    };
    function entry(label, field, domain) {
      var btn = H('button', '', key), value = domain ? domain.domain : true;
      btn.type = 'button';
      btn.setAttribute('aria-pressed', mode[field] === value);
      var icon = H('span', field, btn, field === 'crossovers' ? '★' : '');
      icon.setAttribute('aria-hidden', 'true');
      if (domain) icon.style.color = C.col(domain.color);
      btn.appendChild(DOC.createTextNode(label));
      btn.onclick = function (e) {
        e.stopPropagation();
        var next = Object.assign({}, mode), i = Array.prototype.indexOf.call(key.children, btn);
        if (next[field] === value) delete next[field]; else next[field] = value;
        F._sidx = null;
        hideTip();
        F.select({ highlight: Object.keys(next).length ? next : null, dataset: 'all' });
        F.stage.querySelectorAll('.pf-win-key button')[i].focus({ preventScroll: true });
      };
    }
    F.data.panels[0].domains.forEach(function (d) { entry(d.domain, 'domain', d); });
    entry('per-dataset', 'datasets');
    entry('Crossover', 'crossovers');
    F.anim(key, 1, 'fade', { t0: 0.3 });
  }

  // Keep the labels in the same left-to-right order as the stars, even when two nearly coincide.
  function labelCrossings(F, C, g, b, py, marks, allBelow, first) {
    var layer = S('g', { 'class': 'pf-cross-labels', 'pointer-events': 'none' }, g);
    var fs = Math.min(14, b.w / 16);
    var keyHeight = first ? Math.min(16, b.w / 14.6) * 3.04 + 3 : 0;
    var y = b.y + Math.max(keyHeight + fs * 1.12, b.h * 0.24);
    if (!marks.length) {
      var message = allBelow ? b.style.opponent + ' unbeaten' :
        F.state.hl.datasets ? 'No crossover' : 'No mean crossover';
      T(layer, b.x + b.w / 2, y, message, { fs: fs, anchor: 'middle', bold: 1, cls: 'pf-ink' });
    } else {
      marks.sort(function (a, b) { return a.x - b.x; });
      var right = b.x + b.w - 3;
      for (var i = marks.length - 1; i >= 0; i--) {
        var m = marks[i], width = tw(m.label, fs, true, C.fam);
        m.tx = Math.min(m.x, right - width / 2);
        right = m.tx - width / 2 - fs * 0.5;
      }
      marks.forEach(function (m) {
        var tag = T(layer, m.tx, y, m.label, { fs: fs, bold: 1, fill: m.color, anchor: 'middle' });
        TT.halo(tag, 2.5);
        S('line', { x1: m.tx, y1: y + 3, x2: m.x, y2: py - 5, stroke: m.color, 'stroke-opacity': 0.8 }, layer);
      });
    }
    F.anim(layer, 4, 'fade', { t0: 0.5 });
  }

  function winrate(multi) {
    return {
      steps: multi ? 3 : 4, dur: multi ? [600, 1600, 700] : [600, 1300, 1000, 700],
      metric: function (F) { var ps = F.data.panels, m = F.state.metric; return ps.some(function (p) { return p.metric === m; }) ? m : (ps.some(function (p) { return p.metric === 'ndcg10'; }) ? 'ndcg10' : ps[0].metric); },
      controls: function (F) {
        var D = F.data, gs = [], me = this.metric(F);
        gs.push({ label: 'Metric', tab: true, k: 'metric', items: D.panels.map(function (p) { return { label: p.label || p.title, value: p.metric, on: p.metric === me }; }), onpick: function (v) { F.setMetric(v); } });
        return { groups: gs };
      },
      draw: function (F, C, svg) {
        var D = F.data, W_ = C.W, narrow = W_ < (multi ? 560 : 750), me = this.metric(F), self = this;
        var tabs = F.bar.querySelector('.pf-group'); if (tabs) tabs.style.display = narrow ? '' : 'none';
        var panels = narrow ? D.panels.filter(function (p) { return p.metric === me; }) : D.panels;
        if (self.compare) {
          panels = panels.map(self.compare);
          svg.setAttribute('aria-label', D.caption);
        }
        C.setScale(clamp(W_ / (narrow ? 430 : multi ? 1190 : 1060), 0.3, 1.1), 10);
        var fsL = C.fs(18), fsT = C.fs(16.5), pad = C.pt(12.5), P0 = panels[0];
        var ylines = (D.y_label || 'Test win-rate (Interactions vs. Text)').replace(/\s*\(/, '\n(').split('\n');
        var style = multi ? null : winRateStyle(F, C);
        var ticks = multi ? P0.yticks : [0, 0.25, 0.5, 0.75, 1];
        var labels = multi ? P0.ytick_labels : ticks.map(function (v) { return v * 100 + '%'; });
        var left = ylines.length * fsL * 1.2 + C.pt(4) + ytickW(C, ticks, labels) + (multi ? 2 : 5), right = C.pt(8);
        var units = panels.map(function () { return { gap: 0.12 }; }), L = rowLayout(W_ - left - right, units), PL = panels[panels.length - 1];
        // room for the last tick label when it sits near the right edge (as the paper's "10M")
        var lt = PL.xticks.filter(function (v) { return v <= PL.xlim[1]; }).pop(), ltl = PL.xtick_labels ? PL.xtick_labels[PL.xticks.indexOf(lt)] : fmtN(lt);
        var over = tw(ltl, fsT, false, C.fam) / 2 - L.pw * (Math.log10(PL.xlim[1]) - Math.log10(lt)) / (Math.log10(PL.xlim[1]) - Math.log10(PL.xlim[0]));
        if (over > right) { right = over + 2; L = rowLayout(W_ - left - right, units); }
        var pw = L.pw, ph = pw / (narrow ? 1.05 : multi ? 1.25 : 1.315);
        if (!multi && narrow) ph = Math.min(ph, 310);
        var top = C.fs(18) * 1.2 + C.pt(6) + 2, root = S('g', null, svg);
        panels.forEach(function (P, i) {
          self.panel(F, C, root, P, {
            x: left + L.xs[i], y: top, w: pw, h: ph, last: i === panels.length - 1,
            style: style, ticks: multi ? P.yticks : ticks, labels: multi ? P.ytick_labels : labels
          }, i === 0);
        });
        if (multi) ylab2(C, root, fsL * 0.85, top + ph / 2, ylines, fsL);
        else winRateLabel(root, top + ph / 2, fsL * 0.94, style);
        var xl = (D.x && D.x.label) || 'Train user-item interactions (log-scale)', xfs = fsL;
        while (tw(xl, xfs, false, C.fam) > W_ - 8 && xfs > 9) xfs -= 0.5;
        var yb = top + ph + pad + fsT * 1.05 + C.pt(narrow ? 6 : 2) + xfs * 0.85;
        T(root, narrow ? left + pw / 2 : W_ / 2 + left / 2 - right / 2, yb, xl, { fs: xfs, anchor: 'middle', cls: 'pf-ink' });
        if (F._lgOut) {
          var lg = legend(root, F._lgOut, { ctx: C, fs: C.fs(11), maxW: W_ - 4, frame: false, hl: 1.4, hp: 0.4, cs: 1, ls: 0.3, bp: 0.2 });
          lg.setAttribute('transform', 'translate(' + r2(Math.max(2, (W_ - lg.w) / 2)) + ' ' + r2(yb + xfs * 0.4) + ')');
          F.anim(lg, 1, 'fade', { t0: 0.3 }); F._lgOut = null;
          return { h: yb + xfs * 0.4 + lg.h + 4 };
        }
        return { h: yb + xfs * 0.35 + 4 };
      },
      panel: function (F, C, root, P, b, first) {
        var D = F.data, X = scale(true, P.xlim, b.x, b.x + b.w), Y = scale(false, P.ylim, b.y + b.h, b.y), cur = selOf(F), ci = ciNote(D);
        var ax = axes(C, root, { b: b, X: X, Y: Y, xlim: P.xlim, ylim: P.ylim, xlog: true, xticks: P.xticks, xtl: P.xtick_labels, bold: P.bold_tick, yticks: b.ticks, ytl: b.labels, ylabels: first, gx: { major: 1, minor: 1 }, title: P.title || P.label, xlabMax: b.last ? C.W - 1 : b.x + b.w * 1.06 - 1, xlabMin: first ? null : b.x - b.w * 0.06 + 1 });
        var clipId = C.id + 'w' + P.metric; S('rect', { x: b.x, y: b.y, width: b.w, height: b.h }, S('clipPath', { id: clipId }, F.defs));
        var clip = 'url(#' + clipId + ')', par = P.parity == null ? 0.5 : P.parity, py = Y(par), mlab = P.label || P.title;
        if (b.style) {
          var bands = S('g', { 'pointer-events': 'none', 'fill-opacity': C.dark ? 0.17 : 0.12 }, root);
          S('rect', { x: b.x, y: b.y, width: b.w, height: py - b.y, fill: b.style.upper }, bands);
          S('rect', { x: b.x, y: py, width: b.w, height: b.y + b.h - py, fill: b.style.lower }, bands);
          F.anim(bands, 1, 'fade', { t1: 0.5 });
        }
        ax.frame(root);
        var gp = S('g', null, root);
        line(C, gp, [[b.x, py], [b.x + b.w, py]], { c: C.dark ? '#9a9a9a' : (D.parity_color || '#696969'), lw: 2.4, a: 0.9, dash: ':' });
        F.anim(gp, 1, 'reveal', { x0: b.x - 4, x1: b.x + b.w + 4, t0: 0, t1: 0.9 });
        var gB = S('g', null, root), gM = S('g', null, root), gF = S('g', null, root), gL = S('g', null, root);
        var groups = D.panels[0].series ? P.series.map(function (s) { return { key: s.llm, label: s.label, color: s.color, mean: null, datasets: [s], multi: 1 }; })
          : P.domains.map(function (d) { return { key: d.domain, label: d.domain, color: d.color, mean: d.mean, datasets: d.datasets }; });
        var mode = multi ? {} : (F.state.hl || {}), crossings = mode.crossovers, individual = mode.datasets;
        var allBelow = crossings && groups.every(function (g) {
          return g.datasets.every(function (s) { return s.points.every(function (p) { return p.y < par; }); });
        });
        if (mode.domain) groups = groups.filter(function (g) { return g.key === mode.domain; });
        var obs = [], marks = [];
        function crossing(x, cr, c) {
          marks.push({ x: x, color: c, label: (cr.kind === 'extrapolated' ? 'Est. ' : '') + fmtN(cr.x) });
        }
        function endpoint(x, y, c) {
          var dot = S('circle', { 'class': 'pf-endpoint', cx: x, cy: y, r: C.pt(4), fill: C.edge, stroke: c, 'stroke-width': C.lw(1.7) }, gL);
          F.anim(dot, 4, 'fade');
        }
        groups.forEach(function (G, gi) {
          var gdim = cur !== 'all' && cur !== G.key && !G.datasets.some(function (s) { return (s.key || s.llm) === cur; });
          G.datasets.forEach(function (s, si) {
            var key = s.key || s.llm, sel = cur === key, dim = (cur !== 'all' && !sel && cur !== G.key) || gdim, c = C.col(s.color);
            var k = dim ? (G.multi ? 0.2 : 0.3) : 1, xy_ = s.points.map(function (p) { return [X(p.x), Y(p.y)]; }), g = S('g', null, sel ? gF : gB), cr = s.crossover, lp = s.points[s.points.length - 1];
            obs.push(xy_);
            if (crossings && cr && cr.kind === 'extrapolated') cr = null;
            var thick = G.multi || sel || individual;
            if (crossings && !individual && !sel) k *= 0.45;
            if (crossings && individual && !cr && !allBelow) endpoint(X(lp.x), Y(lp.y), c);
            line(C, g, xy_, { c: c, lw: sel ? (G.multi ? 3.2 : 2.6) : G.multi ? 2.6 : thick ? 2 : 1.4, a: C.fa(thick ? 0.95 : 0.40) * k, clip: clip });
            if (cr && cr.kind === 'extrapolated' && (G.multi || sel)) line(C, g, [[X(lp.x), Y(lp.y)], [X(cr.x), Y(cr.y)]], { c: c, lw: G.multi ? 2.0 : 1.2, a: (G.multi ? 0.7 : 0.45) * k, dash: '--', clip: clip });
            if (sel) s.points.forEach(function (p) { if (p.lo != null) whisker(C, g, X(p.x), Y(p.lo), Y(p.hi), { c: c, lw: 1.3, cap: C.pt(3), a: 0.9 }); });
            dots(C, g, xy_, { s: G.multi ? 60 : sel ? 40 : 22, c: c, a: C.fa(thick ? 1 : 0.55) * k, ew: G.multi ? 1.2 : sel ? 0.9 : 0.5 });
            F.anim(g, 2, 'reveal', { x0: b.x - 6, x1: X(cr ? Math.max(cr.x, lp.x) : lp.x) + 14, t0: (G.multi ? gi : si) * 0.1, t1: 0.65 + (G.multi ? gi : si) * 0.07 });
            F.addTarget({ curve: xy_, pri: sel ? -3 : 1, sel: { dataset: key }, tip: function () {
              return tipHTML({ title: (s.short || s.label) + ' · ' + mlab, color: c, rows: [['crossover', cr ? '<b>≈ ' + fmtN(cr.x) + '</b> interactions' + (cr.kind === 'extrapolated' ? ' (extrapolated)' : '') : 'not reached']] });
            } });
            s.points.forEach(function (p) {
              F.addTarget({ x: X(p.x), y: Y(p.y), pri: sel ? -6 : dim ? 5 : G.multi ? -1 : 1, sel: { dataset: key },
                fx: function (h) { if (p.lo != null) whisker(C, h, X(p.x), Y(p.lo), Y(p.hi), { c: c, lw: 1.6, cap: C.pt(4) }); S('circle', { cx: X(p.x), cy: Y(p.y), r: C.pt(5), fill: c, stroke: C.edge, 'stroke-width': C.lw(1.2) }, h); },
                tip: function () {
                  return tipHTML({ title: (s.short || s.label) + ' · ' + mlab, color: c, rows: [['train interactions', '<b>' + fmtInt(p.x) + '</b> (' + fmtN(p.x) + ')'],
                    ['win-rate', '<b>' + fmtV(p.y) + '</b> (CF beats ' + (b.style ? b.style.opponent : 'Text') + ' for ' + Math.round(p.y * 100) + '% of users)'],
                    ['95% CI', ciStr(p.lo, p.hi) && ciStr(p.lo, p.hi) + ''], ['test users', p.n_users != null ? fmtInt(p.n_users) : null],
                    ['ties', p.ties != null ? fmtInt(p.ties) + ' (count ½)' : null], ['train users', p.train_users != null ? fmtInt(p.train_users) : null], ['CF config', cfgStr(p.config)]],
                    note: G.multi ? 'Text model: ' + s.label : null });
                } });
            });
            if ((crossings ? individual : !individual || sel) && cr && cr.drawn !== false && cr.x >= P.xlim[0] && cr.x <= P.xlim[1]) {
              var prominent = sel || crossings || G.multi || D.id === 'fig4tt';
              var sx = X(cr.x), sy = Y(cr.y), gs = S('g', null, prominent ? gL : gB);
              star(C, gs, sx, sy, { s: G.multi ? 380 : prominent ? 300 : 110, c: c, a: C.fa(prominent ? 1 : 0.45) * k, ew: prominent ? 1.4 : 0.6 });
              F.anim(gs, multi ? 3 : 4, 'pop', { cx: sx, cy: sy, t0: 0.05 + (G.multi ? gi : si) * 0.08, t1: 0.5 + (G.multi ? gi : si) * 0.08 });
              if (crossings) crossing(sx, cr, C.col(G.color));
              else if (sel) self_label(C, F, gL, sx, sy, (cr.kind === 'extrapolated' ? 'Est. ' : '≈ ') + fmtN(cr.x), c, obs, b, multi ? 3 : 4);
              F.addTarget({ x: sx, y: sy, pri: sel ? -8 : -2, sel: { dataset: key }, tip: function () {
                return tipHTML({ title: (s.short || s.label) + ' · crossover (' + mlab + ')', color: c, rows: [['parity reached at', '<b>≈ ' + fmtInt(cr.x) + '</b> interactions (' + fmtN(cr.x) + ')'], ['kind', cr.kind === 'extrapolated' ? 'extrapolated past the last point' : 'interpolated (log x)']] });
              } });
            }
          });
          if (G.mean && !individual) {
            var mc = G.mean.curve.map(function (p) { var q = xy(p); return [X(q[0]), Y(q[1])]; }), fc = C.col(G.color), km = cur === 'all' || cur === G.key ? 1 : 0.25, gm = S('g', null, gM), mcr = G.mean.crossover, ml = xy(G.mean.curve[G.mean.curve.length - 1]);
            obs.push(mc);
            line(C, gm, mc, { c: fc, lw: 3.6, a: 0.95 * km, clip: clip });
            if (mcr && mcr.kind === 'extrapolated') line(C, gm, [[X(ml[0]), Y(ml[1])], [X(mcr.x), Y(mcr.y)]], { c: fc, lw: 3.6, a: 0.85 * km, dash: '--', clip: clip });
            F.anim(gm, 3, 'reveal', { x0: b.x - 6, x1: X(mcr ? Math.max(mcr.x, ml[0]) : ml[0]) + 8, t0: gi * 0.1, t1: 0.8 + gi * 0.1 });
            F.addTarget({ curve: mc, pri: km < 1 ? 9 : 2, sel: { dataset: G.key }, tip: function (t) {
              var cv = G.mean.curve.map(xy), xv = clamp(X.inv(t.cx), cv[0][0], cv[cv.length - 1][0]);
              return tipHTML({ title: G.label + ' average · ' + mlab, color: fc, rows: [['train interactions', '≈ ' + fmtN(xv)], ['win-rate', '<b>' + fmtV(interpLog(cv, xv)) + '</b>']], note: 'Mean of the domain’s ' + G.datasets.length + ' dataset curves (log-x interpolation).' });
            } });
            if (crossings && !mcr && !allBelow) endpoint(X(ml[0]), Y(ml[1]), fc);
            if (mcr) {
              var bx = X(mcr.x), by = Y(mcr.y), gs2 = S('g', null, km < 1 ? gM : gL);
              star(C, gs2, bx, by, { s: 420, c: fc, a: km < 1 ? 0.3 : 1, ew: 1.6 });
              F.anim(gs2, 4, 'pop', { cx: bx, cy: by, t0: 0.3 + gi * 0.1, t1: 0.8 + gi * 0.1 });
              if (crossings) crossing(bx, mcr, fc);
              else if (cur === G.key || (mode.domain === G.key && cur === 'all')) self_label(C, F, gL, bx, by, (mcr.kind === 'extrapolated' ? 'Est. ' : '≈ ') + fmtN(mcr.x), fc, obs, b, 4);
              F.addTarget({ x: bx, y: by, pri: -7, sel: { dataset: G.key }, tip: function () {
                return tipHTML({ title: G.label + ' average · crossover (' + mlab + ')', color: fc, rows: [['parity reached at', '<b>≈ ' + fmtInt(mcr.x) + '</b> interactions (' + fmtN(mcr.x) + ')'], ['kind', mcr.kind || '']] });
              } });
            }
          }
        });
        if (crossings) labelCrossings(F, C, gL, b, py, marks, allBelow, first);
        root.appendChild(gL);
        if (first && !multi && F.o.controls !== false) winLegend(F, C, b, mode);
        if (first && (multi || F.o.controls === false)) {
          var g = '#808080', ents;
          if (multi) {
            ents = groups.map(function (G) { var c = C.col(G.color); return { label: G.label, draw: function (p, x, y, l) { S('line', { x1: x, x2: x + l, y1: y, y2: y, stroke: c, 'stroke-width': C.lw(2.6) }, p); S('circle', { cx: x + l / 2, cy: y, r: C.pt(3), fill: c, stroke: C.edge, 'stroke-width': C.lw(1) }, p); } }; });
          } else {
            ents = groups.map(function (G) { var c = C.col(G.color); return { label: G.label, draw: function (p, x, y, l) { S('line', { x1: x, x2: x + l, y1: y, y2: y, stroke: c, 'stroke-width': C.lw(3.0) }, p); } }; });
            ents.push({ label: 'per-dataset', draw: function (p, x, y, l) { S('line', { x1: x, x2: x + l, y1: y, y2: y, stroke: g, 'stroke-opacity': 0.55, 'stroke-width': C.lw(1.2) }, p); } });
          }
          ents.push({ label: 'Crossover', draw: function (p, x, y, l) { S('path', { d: starPath(x + l / 2, y, C.pt(15)), fill: g, stroke: C.edge, 'stroke-width': C.lw(0.8) }, p); } });
          var lfs = C.fs(multi ? 11 : 16), lg = legend(root, ents, { ctx: C, fs: lfs, maxW: b.w * 1.08, ncol: 2, frame: false, hl: multi ? 1.2 : 0.9, hp: multi ? 0.4 : 0.3, cs: multi ? 0.7 : 0.4, ls: multi ? 0.3 : 0.4, bp: 0.3 });
          if (lg.nc < 2 || lg.h > b.h * 0.6) { root.removeChild(lg); F._lgOut = ents; return; } // too small: the legend goes below
          lg.setAttribute('transform', 'translate(' + r2(multi ? b.x + 2 : b.x + (b.w - lg.w) / 2) + ' ' + r2(b.y + 2) + ')');
          F.anim(lg, 1, 'fade', { t0: 0.3, t1: 1 });
        }
      },
      preview: true,
      hint: function (F, coarse) {
        if (multi) return (coarse ? 'Tap' : 'Hover') + ' a line for its LLM';
        if (F.state.hl && F.state.hl.crossovers) return (F.state.hl.datasets ? 'Per dataset' : 'Domain averages') + ' · ○ No crossover in range';
        return coarse ? 'Tap a legend entry or a line' : 'Click the legend or hover a line';
      },
      series: function (F) {
        var P0 = F.data.panels[0], out = [{ pv: { dataset: 'all' } }];
        if (multi) P0.series.forEach(function (s) { out.push({ pv: { dataset: s.llm } }); });
        else P0.domains.forEach(function (d) {
          var mode = F.state.hl || {};
          if (mode.domain && mode.domain !== d.domain) return;
          if (!mode.datasets) out.push({ pv: { dataset: d.domain } });
          d.datasets.forEach(function (s) { out.push({ pv: { dataset: s.key } }); });
        });
        return out;
      },
      click: function (F, t) {
        var cur = F.state.sel['*'] || 'all';
        if (t && t.sel) F.select({ dataset: cur === t.sel.dataset ? 'all' : t.sel.dataset });
        else if (cur !== 'all') F.select({ dataset: 'all' });
        else if (F.state.hl) F._clear();
      }
    };
  }
  RENDER.fig4 = winrate(false);
  RENDER.figS_multillm = winrate(true);

  /* =====================================================================
   * Fig. 5 and cold/warm: bar panels (seaborn barplot look)
   * ===================================================================== */
  function bars(cw) {
    return {
      steps: 5, dur: [640, 640, 640, 640, 700],
      metric: function (F) { var m = F.data.metrics; return m && m[F.state.metric] ? F.state.metric : (F.data.default_metric || 'ndcg10'); },
      model: function (F) { // -> {series, units, ylimOf(unit), ...}
        var D = F.data, base = !cw && F.state.layout && /base/.test(F.state.view || ''), M = cw ? D.metrics[this.metric(F)] : D;
        var series = F.state.view === 'base' && D.base_models ? D.base_models : D.series, panels = M.panels;
        if (!cw && F.state.view === 'base' && D.base_models_panels) panels = D.panels.map(function (p) { var bp = D.base_models_panels.filter(function (q) { return q.key === p.key; })[0]; return Object.assign({}, p, { bars: bp ? bp.bars : [] }); });
        return { series: series, panels: panels, M: M };
      },
      controls: function (F) {
        var D = F.data, gs = [], hl = F.state.hl, self = this, md = this.model(F);
        if (cw) { var me = this.metric(F); gs.push({ label: 'Metric', tab: true, items: (D.metric_order || Object.keys(D.metrics)).map(function (m) { return { label: D.metrics[m].label, value: m, on: m === me }; }), onpick: function (v) { F.setMetric(v); } }); }
        else {
          if (D.base_models) gs.push({ label: 'Models', tab: true, items: [{ label: 'Ensembles', value: 'ens', on: F.state.view !== 'base' }, { label: 'Base models', value: 'base', on: F.state.view === 'base' }], onpick: function (v) { F.select({ view: v, highlight: null }); } });
        }
        return { groups: gs };
      },
      draw: function (F, C, svg) {
        var D = F.data, md = this.model(F), W_ = C.W, narrow = W_ < 560, lay = narrow ? 'stacked' : (F.state.layout || 'grouped'), self = this;
        var stacked = lay === 'stacked', ps = md.panels, sk = {}; md.series.forEach(function (s, i) { sk[s.key] = i; });
        // units (one axes each)
        var units = [];
        ps.forEach(function (P, pi) {
          (P.windows || [{ bars: P.bars }]).forEach(function (w, wi) { units.push({ P: P, pi: pi, wi: wi, w: w, bars: w.bars }); });
        });
        var perRow = cw ? (narrow ? 2 : 6) * 2 : stacked ? 3 : 6, nW = cw ? 2 : 1;
        C.setScale(clamp(W_ / (cw ? (narrow ? 420 : 770) : stacked ? (narrow ? 400 : 430) : 690), 0.3, stacked && !narrow ? 1.7 : 1.25), 9.5);
        var fsT = C.fs(11), fsL = C.fs(12), fsTi = C.fs(10), pad = C.pt(4);
        var ylimOf = function (P) {
          if (cw) return { lim: md.M.ylim, ticks: md.M.yticks, tl: md.M.ytick_labels };
          var lim = D.ylim[P.domain].slice(), ticks = D.yticks[P.domain], tl = D.ytick_labels && D.ytick_labels[P.domain];
          if (F.state.view === 'base') { // widen to fit the base models
            var lo = Math.min.apply(0, md.panels.filter(function (q) { return q.domain === P.domain; }).map(function (q) { return Math.min.apply(0, q.bars.map(function (b) { return b.lo == null ? b.y : b.lo; })); }));
            if (lo < lim[0] + 0.02) { lim[0] = Math.floor((lo - 0.03) * 10) / 10; ticks = []; for (var v = lim[0]; v <= lim[1] + 1e-9; v += 0.1) ticks.push(Math.round(v * 10) / 10); tl = null; }
          }
          return { lim: lim, ticks: ticks, tl: tl };
        };
        var ytw = ytickW(C, ylimOf(ps[0]).ticks, ylimOf(ps[0]).tl, fsT, C.pt(7.5));
        var left = fsL * 1.3 + C.pt(3) + ytw, right = 2;
        // rows of units
        var rows = [];
        for (var i = 0; i < units.length; i += perRow) rows.push(units.slice(i, i + perRow));
        var rowL = rows.map(function (row) {
          return rowLayout(W_ - left - right, row.map(function (u, j) {
            if (!j) return {};
            var prev = row[j - 1], newDom = u.P.domain !== prev.P.domain, newDs = u.pi !== prev.pi;
            if (cw) return { gap: !newDs ? 0.047 : newDom && !narrow ? 0.475 : 0.19 };
            return stacked ? { gap: 0.06 } : { gap: newDom ? Math.max(0.405, (ytw + C.pt(4)) / ((W_ - left) / 7)) : 0.045 };
          }));
        });
        var pw = rowL[0].pw, ph = pw / (cw ? 0.646 : stacked ? 1.08 : 1.042);
        var titleH = (cw ? fsTi * 1.25 + C.fs(8) * 1.3 : fsTi * 1.2) + C.pt(5), rowGap = C.pt(cw ? 8 : stacked ? 10 : 4);
        var root = S('g', null, svg), y = 0, ab = [];
        rows.forEach(function (row, ri) {
          var top = y + titleH, L = rowL[ri];
          row.forEach(function (u, j) {
            var b = { x: left + L.xs[j], y: top, w: pw, h: ph }, yl = ylimOf(u.P);
            var showY = j === 0 || (!cw && !stacked && u.P.domain !== row[j - 1].P.domain);
            if (showY && j) b.x += 0; // gap already includes room
            self.unit(F, C, root, u, b, yl, showY, md, sk);
            ab.push(b);
            if (cw && u.wi === 0) T(root, b.x + pw + 0.0235 * pw, top - C.fs(8) * 1.3 - C.pt(3), u.P.short || u.P.label, { fs: fsTi, bold: 1, anchor: 'middle', cls: 'pf-ink' });
          });
          // y label at the row's first unit
          if (ri === 0 || stacked || cw) T(root, fsL * 0.8, top + ph / 2, (cw ? md.M.y_label : D.y_label) || 'Test NDCG@10', { fs: fsL, anchor: 'middle', rot: -90, cls: 'pf-ink' });
          y = top + ph + rowGap;
        });
        // legend below (palette colours, edge .3), centred like fig.legend
        var ents = md.series.map(function (s) { return { label: s.label, draw: patchH(C, C.col(s.palette_color || s.color), s.edgecolor) }; });
        var lg = legend(root, ents, { ctx: C, fs: C.fs(11), maxW: W_ - 4, ncol: stacked ? 3 : md.series.length, hl: 2, hp: 0.8, cs: stacked ? 2 : 2, bp: 0.4 });
        var cx = (left + W_) / 2 - (stacked ? 0 : left * 0.15), lx = clamp(cx - lg.w / 2, 2, W_ - lg.w - 2), ly = y + C.pt(cw ? 4 : 6);
        lg.setAttribute('transform', 'translate(' + r2(lx) + ' ' + r2(ly) + ')');
        // legend entries highlight their series too (hover/tap), like the bars
        (lg.items || []).forEach(function (it, i) {
          var s = md.series[i];
          F.addTarget({ a: null, rx0: lx + it.x - 4, rx1: lx + it.x + it.w + 4, ry0: ly + it.y, ry1: ly + it.y + it.h, x: lx + it.x + it.w / 2, y: ly + it.y,
            sel: { highlight: F.state.hl === s.key ? null : s.key }, pv: { highlight: s.key },
            tip: function () { return tipHTML({ title: s.label_full || s.label, color: C.col(s.palette_color || s.color), rows: [] }); } });
        });
        return { h: ly + lg.h + 3 };
      },
      unit: function (F, C, root, u, b, yl, showY, md, sk) {
        var D = F.data, Y = scale(false, yl.lim, b.y + b.h, b.y), n = md.series.length, step = b.w / n, pv = F.state.pv, hl = pv && 'highlight' in pv ? pv.highlight : F.state.hl, ci = ciNote(D);
        var ax = axes(C, root, { b: b, Y: Y, ylim: yl.lim, yticks: yl.ticks, ytl: yl.tl, ylabels: showY, gy: 'dash', gyOp: 0.4 * 1.2, title: cw ? null : (u.P.short || u.P.label), titleFs: C.fs(10), tfs: C.fs(11), pad: C.pt(7.5) });
        // ytick labels in the bar figures sit closer (tick_params pad=1.5)
        if (cw && u.w.title) { var wt = u.w.title; if (tw(wt, C.fs(8), false, C.fam) > b.w * 1.02) wt = wt.replace(/\s*\(.*\)/, ''); T(ax, b.x + b.w / 2, b.y - C.pt(4), wt, { fs: C.fs(8), anchor: 'middle', cls: 'pf-ink' }); }
        var base = b.y + b.h, mlab = cw ? md.M.label : (D.metric_label || 'NDCG@10');
        u.bars.forEach(function (bar) {
          var si = sk[bar.series], s = md.series[si]; if (s == null) return;
          var cx = b.x + step * (si + 0.5), bw = step * 0.8, yv = Y(Math.max(bar.y, yl.lim[0])), dim = hl && hl !== s.key, c = C.col(s.color);
          var g = S('g', null, root), cl = S('clipPath', { id: C.id + 'b' + F.anims.length }, F.defs);
          S('rect', { x: b.x, y: b.y - 50, width: b.w, height: b.h + 50 }, cl);
          var rr = S('rect', { x: r2(cx - bw / 2), y: r2(Math.min(yv, base)), width: r2(bw), height: r2(Math.abs(base - yv)), fill: c, 'fill-opacity': (s.alpha || 0.9) * (dim ? 0.28 : 1), stroke: C.col(s.edgecolor || '#4c4c4c'), 'stroke-opacity': dim ? 0.35 : 1, 'stroke-width': r2(C.lw(0.8, 0.5)) }, g);
          var ga = F.anims.length;
          F.anim(rr, si + 1, 'grow', { base: base, t0: (u.pi * 0.04), t1: 0.7 + u.pi * 0.04 });
          if (bar.lo != null) {
            var wk = whisker(C, g, cx, Y(bar.lo), Y(bar.hi), { c: C.dark ? '#d0d0d0' : '#333333', lw: 1.5, cap: step * 0.1, a: dim ? 0.3 : 1 });
            F.anim(wk, si + 1, 'fade', { t0: 0.7, t1: 1 });
          }
          if (hl === s.key) { var vw = tw(fmtV(bar.y), C.fs(8.5), true, C.fam) / 2 + 2, vt = T(g, clamp(cx, vw, C.W - vw), Y(bar.hi != null ? bar.hi : bar.y) - C.pt(3), fmtV(bar.y), { fs: C.fs(8.5), anchor: 'middle', bold: 1, fill: C.col(s.palette_color || s.color) }); vt.setAttribute('style', 'paint-order:stroke;stroke:var(--pf-bg);stroke-width:3px'); F.anim(vt, si + 1, 'fade', { t0: 0.8 }); }
          F.addTarget({ a: F.anims[ga], rx0: cx - step / 2, rx1: cx + step / 2, ry0: Math.min(yv, base, bar.hi != null ? Y(bar.hi) : 1e9) - 6, ry1: b.y + b.h, x: cx, y: Math.min(yv, base), sel: { highlight: F.state.hl === s.key ? null : s.key }, pv: { highlight: s.key },
            fx: function (h) { S('rect', { x: r2(cx - bw / 2), y: r2(Math.min(yv, base)), width: r2(bw), height: r2(Math.abs(base - yv)), fill: 'none', stroke: 'var(--pf-ink)', 'stroke-width': C.lw(1.5, 1.2) }, h); },
            tip: function () {
              return tipHTML({ title: s.label_full || s.label, color: C.col(s.palette_color || s.color), rows: [['dataset', esc(u.P.label || u.P.short) + (u.w.title ? ' · ' + esc(u.w.title) : '')], [mlab, '<b>' + fmtV(bar.y) + '</b>'],
                ['95% CI', ciStr(bar.lo, bar.hi) && ciStr(bar.lo, bar.hi) + ''], ['test users', bar.n_users != null ? fmtInt(bar.n_users) : null]] });
            } });
        });
        ax.frame(root);
      },
      click: function (F, t) { if (t && t.sel) F.select(t.sel); else if (F.state.hl) F._clear(); },
      preview: true,
      hint: function (F, coarse) { return (coarse ? 'Tap' : 'Hover') + ' a bar to highlight its series'; },
      series: function (F) { return this.model(F).series.map(function (s) { return { pv: { highlight: s.key } }; }); }
    };
  }
  RENDER.fig5 = bars(false);
  RENDER.figS_coldwarm = bars(true);

  /* =====================================================================
   * Profile length: moving average of NDCG@10 by profile size (6 panels)
   * ===================================================================== */
  RENDER.figS_profilelen = {
    steps: 3, dur: [800, 900, 1100],
    draw: function (F, C, svg) {
      var D = F.data, W_ = C.W, narrow = W_ < 560, ps = D.panels, cols = narrow ? 2 : ps.length, self = this;
      C.setScale(clamp(W_ / (narrow ? 400 : 960), 0.3, 1.25), 9.5);
      var fsL = C.fs(12), fsT = C.fs(11), pad = C.pt(3.5);
      var left = fsL * 1.3 + C.pt(4) + ytickW(C, D.yticks, D.ytick_labels, fsT, C.pt(8)), right = C.pt(8);
      var L = rowLayout(W_ - left - right, Array.apply(null, Array(cols)).map(function () { return { gap: 0.07 }; })), pw = L.pw, ph = pw / (narrow ? 1.0 : 1.22);
      var titleH = C.fs(12) * 1.25 + C.pt(4), botH = C.pt(8) + fsT * 1.1 + C.pt(3) + fsL * 1.2, root = S('g', null, svg), y = 0;
      ps.forEach(function (P, i) {
        var c = i % cols; if (c === 0 && i) y += titleH + ph + botH + C.pt(6);
        var b = { x: left + L.xs[c], y: y + titleH, w: pw, h: ph };
        self.panel(F, C, root, P, b, c === 0, i === 0);
        if (c === 0) T(root, fsL * 0.8, b.y + ph / 2, D.y_label || 'Test NDCG@10', { fs: fsL, anchor: 'middle', rot: -90, cls: 'pf-ink' });
      });
      return { h: y + titleH + ph + botH + 4 };
    },
    panel: function (F, C, root, P, b, showY, first) {
      var D = F.data, X = scale(false, D.x.xlim, b.x, b.x + b.w), Y = scale(false, D.ylim, b.y + b.h, b.y), sty = {};
      D.series.forEach(function (s) { sty[s.key] = s; });
      var ax = axes(C, root, { b: b, X: X, Y: Y, xlim: D.x.xlim, ylim: D.ylim, xticks: D.x.xticks, xtl: D.x.xticks.map(function (v) { return String(Math.round(v)); }), yticks: D.yticks, ytl: D.ytick_labels, ylabels: showY, gx: { major: 'nb', dash: 1 }, gy: 'dash', gyOp: 0.7, title: P.short || P.label, titleBold: false, titleFs: C.fs(12), tfs: C.fs(11), pad: C.pt(8) });
      // tighten tick label pads (notebook context): re-place by shifting group is overkill; axes() uses talk pads, acceptable
      T(ax, b.x + b.w / 2, b.y + b.h + C.pt(8) + C.fs(11) * 1.1 + C.pt(3) + C.fs(12) * 0.85, (D.x && D.x.label) || 'Profile interactions', { fs: C.fs(12), anchor: 'middle', cls: 'pf-ink' });
      var clipId = C.id + 'pl' + P.key; S('rect', { x: b.x, y: b.y, width: b.w, height: b.h }, S('clipPath', { id: clipId }, F.defs));
      var clip = 'url(#' + clipId + ')', cv = {};
      P.series.forEach(function (s) { cv[s.series] = s.curve; });
      var sh = D.shade;
      if (sh && cv[sh.between[0]] && cv[sh.between[1]]) {
        var A = cv[sh.between[0]], B = cv[sh.between[1]], bx = {}; B.forEach(function (p) { bx[p.x] = p.y; });
        var com = A.filter(function (p) { return bx[p.x] != null; });
        var poly = com.map(function (p) { return [X(p.x), Y(p.y)]; }).concat(com.slice().reverse().map(function (p) { return [X(p.x), Y(bx[p.x])]; }));
        var gsh = S('g', null, root); band(C, gsh, poly, { c: C.dark ? '#7a3b44' : sh.color, a: sh.alpha, clip: clip });
        F.anim(gsh, 3, 'reveal', { x0: b.x, x1: b.x + b.w + 2, t0: 0.2, t1: 1 });
      }
      var a0 = F.anims.length, order = D.draw_order || D.series.map(function (s) { return s.key; }), stepOf = { popularity: 1, categorical: 2, text: 3 };
      order.forEach(function (k) {
        var s = sty[k], c = cv[k]; if (!s || !c) return;
        var g = S('g', null, root), col = C.col(s.color);
        line(C, g, c.map(function (p) { return [X(p.x), Y(p.y)]; }), { c: col, lw: s.linewidth || 2, a: s.alpha || 0.8, dash: s.linestyle === '--' ? '--' : s.linestyle === ':' ? ':' : null, clip: clip });
        if (s.linestyle === ':' || s.linestyle === '--') g.firstChild.setAttribute('stroke-linecap', s.linestyle === ':' ? 'round' : 'butt');
        F.anim(g, stepOf[k] || 3, 'reveal', { x0: b.x - 2, x1: b.x + b.w + 2, t0: 0, t1: 0.9 });
      });
      ax.frame(root);
      var allx = (cv[order[0]] || P.series[0].curve).map(function (p) { return p.x; });
      F.addTarget({ a: F.anims[a0], rx0: b.x, rx1: b.x + b.w, ry0: b.y, ry1: b.y + b.h, x: b.x + b.w / 2, y: b.y + b.h / 2, follow: 1,
        fx: function (h, t) {
          var kx = nearestK(t), xx = X(kx); S('line', { x1: xx, x2: xx, y1: b.y, y2: b.y + b.h, stroke: 'var(--pf-ink)', 'stroke-opacity': 0.35, 'stroke-width': 1 }, h);
          order.forEach(function (k) { var p = (cv[k] || []).filter(function (q) { return q.x === kx; })[0]; if (p) S('circle', { cx: xx, cy: Y(p.y), r: C.pt(3.5), fill: C.col(sty[k].color), stroke: C.edge, 'stroke-width': 1 }, h); });
        },
        tip: function (t) {
          var kx = nearestK(t), rows = [['profile length k', '<b>' + kx + '</b> (users with k ± ' + ((D.window || {}).half_width || 10) + ')']];
          D.series.forEach(function (s) { var p = (cv[s.key] || []).filter(function (q) { return q.x === kx; })[0]; if (p) rows.push([s.label, '<b>' + fmtV(p.y) + '</b>' + (p.n_users != null ? ' <span style="opacity:.7">n=' + fmtInt(p.n_users) + '</span>' : '')]); });
          return tipHTML({ title: P.label || P.short, rows: rows, note: 'Moving average over a window of ' + ((D.window || {}).size || 20) + ' profile sizes; no CI in the paper.' });
        } });
      function nearestK(t) { var px = t.mx != null ? t.mx : b.x + b.w / 2, v = X.inv(px), best = allx[0]; allx.forEach(function (x) { if (Math.abs(x - v) < Math.abs(best - v)) best = x; }); return best; }
      if (first && D.legend) {
        var ents = (D.legend.items || []).map(function (lab) {
          var s = D.series.filter(function (q) { return q.label === lab; })[0];
          return { label: lab, draw: function (p, x, y, l) { var w = C.lw(s.linewidth || 2); S('line', { x1: x, x2: x + l, y1: y, y2: y, stroke: C.col(s.color), 'stroke-opacity': s.alpha || 0.8, 'stroke-width': w, 'stroke-dasharray': s.linestyle === '--' ? dashes(C, w) : s.linestyle === ':' ? dashes(C, w, ':') : null, 'stroke-linecap': s.linestyle === ':' ? 'round' : 'butt' }, p); } };
        });
        var lg = legend(root, ents, { ctx: C, fs: C.fs(11), maxW: b.w - 6, ncol: 1, hl: 2, hp: 0.8, bp: 0.4 });
        lg.setAttribute('transform', 'translate(' + r2(b.x + b.w - lg.w - C.pt(4)) + ' ' + r2(b.y + b.h - lg.h - C.pt(4)) + ')');
        F.anim(lg, 1, 'fade', { t0: 0.4 });
      }
    }
  };

  /* =====================================================================
   * Table 1: base models (HTML table, booktabs look, bold = best and ties)
   * ===================================================================== */
  /* =====================================================================
   * Fig. 2: three parallel representations (the paper's own vector diagram)
   * ===================================================================== */
  // the colour behind an element: the first ancestor with a non-transparent background; dark when its luminance is low
  function groundIsDark(el, fallback) {
    for (var n = el; n && n.nodeType === 1; n = n.parentNode) {
      var c = W.getComputedStyle(n).backgroundColor, m = c && c.match(/rgba?\(([^)]+)\)/);
      if (!m) continue;
      var v = m[1].split(',').map(parseFloat);
      if (v.length > 3 && v[3] < 0.5) continue;
      var lum = (0.2126 * v[0] + 0.7152 * v[1] + 0.0722 * v[2]) / 255;
      return lum < 0.45;
    }
    return !!fallback;
  }
  // Portrait Fig. 2. Keep the paper's artwork, but lay out each complete transformation
  // on one line. The original source groups also supply the step and highlight metadata.
  function portraitDiagram(F, root, shapes) {
    var data = F.data, boxes = {}, teal = '#2F8C8C', red = '#AA4A44', amber = '#E08E00';
    root.replaceChildren();
    function part(name, start, end) {
      var meta = data.groups[name], wrap = S('g', { 'class': 'pf2-w', 'data-part': name }, root);
      wrap._fl = meta.flows;
      F._f2.wraps.push(wrap);
      return F.anim(S('g', null, wrap), meta.step, 'fade', { t0: start, t1: end });
    }
    function box(parent, x, y, width, height, fill, stroke, radius) {
      S('rect', { x: x, y: y, width: width, height: height, rx: radius, fill: fill, stroke: stroke }, parent);
    }
    function label(parent, x, y, text, size, bold, color, anchor) {
      T(parent, x, y, text, { fs: size, bold: bold, fill: color || '#373E43', anchor: anchor || 'start' });
    }
    // Slice a named group in the original paint order, excluding its desktop labels and arrows.
    function artwork(parent, name, first, count, left, top, scale, x, y) {
      var g = S('g', { transform: 'translate(' + x + ' ' + y + ') scale(' + scale + ') translate(' + (-left) + ' ' + (-top) + ')' }, parent);
      data.groups[name].elements.slice(first, first + count).forEach(function (i) { g.appendChild(shapes[i]); });
    }
    function arrow(parent, color, path, x, y, step, start, end) {
      var line = S('path', { d: path + ' H' + (x - 5), stroke: color, 'stroke-width': 2.3, fill: 'none' }, parent);
      var head = S('path', { d: 'M' + x + ' ' + y + 'l-8 -4v8Z', fill: color }, parent);
      F.anim(line, step, 'draw', { t0: start, t1: end });
      F.anim(head, step, 'fade', { t0: end - 0.06, t1: end });
    }
    function source(key, name, title, x, iconX, iconY, count, fill, color) {
      var g = part(name, 0.15, 0.85);
      box(g, x, 32, 108, 57, fill, color, 8);
      artwork(g, name, 1, count, iconX, iconY, 0.45, x + 41, 38);
      label(g, x + 54, 81, title, 13.5, true, color, 'middle');
      boxes[key] = [x, 32, x + 108, 89];
    }
    function lane(key, name, title, y, height, fill, color) {
      var g = part(name, 0.12, 0.48);
      box(g, 38, y, 317, height, fill, null, 12);
      label(g, 52, y + 25, title, 18, true, color);
      boxes[key] = [38, y, 355, y + height];
      return g;
    }

    var dataset = part('ds', 0, 0.5);
    box(dataset, 1, 1, 354, 96, '#fff', '#888', 16);
    label(dataset, 178, 23, 'Dataset', 17, true, null, 'middle');
    // Place longer routes on the outside so the inputs remain traceable.
    source('src_synopses', 'ds_syn', 'Item synopses', 9, 45.4, 339.5, 4, '#F7E6C0', '#8A5100');
    source('src_reviews', 'ds_rev', 'User reviews', 124, 45.4, 247.3, 5, '#F2D7D7', red);
    source('src_interactions', 'ds_int', 'Interactions', 239, 45, 97.6, 2, '#CDE6E6', '#176B6B');

    arrow(part('int', 0, 0.1), teal, 'M293 89 V116 Q293 124 285 124 H33 Q25 124 25 132 V187 Q25 195 33 195', 38, 195, 2, 0, 0.36);
    var interactions = lane('lane_i', 'int_band', 'Interactions', 135, 127, '#E0F0F0', '#176B6B');
    label(interactions, 52, 181, 'Collaborative filtering uses this matrix.', 14);
    var matrix = part('int', 0.25, 0.62);
    artwork(matrix, 'int', 3, 9, 841, 34, 0.49, 55, 190);
    box(matrix, 55, 217.9, 102.4, 9.4, 'none', '#175957', 0);
    label(matrix, 106, 252, 'User–item matrix', 13, true, null, 'middle');
    arrow(matrix, teal, 'M166 222.5', 197, 222.5, 2, 0.46, 0.72);
    var row = part('int', 0.66, 1);
    // Expand the highlighted fourth row of the matrix, with the same two positive items.
    for (var col = 0; col < 8; col++) {
      box(row, 205 + col * 16, 214, 16, 17, col === 1 || col === 4 ? teal : '#fff', teal, 0);
    }
    label(row, 269, 252, 'One user’s row', 13, true, null, 'middle');

    var shared = part('uc', 0, 0.1);
    arrow(shared, amber, 'M63 89 V98 Q63 106 55 106 H13 Q5 106 5 114 V299 Q5 307 13 307', 38, 307, 3, 0, 0.35);
    arrow(shared, red, 'M178 89 V107 Q178 115 170 115 H23 Q15 115 15 123 V287 Q15 295 23 295', 38, 295, 3, 0, 0.35);
    var text = lane('lane_t', 'txt_band', 'Text profile', 274, 141, '#FAE9E9', red);
    label(text, 52, 320, 'An LLM reads a user’s reviews and the', 14.5);
    label(text, 52, 338, 'corresponding item descriptions.', 14.5);
    var context = part('txt', 0.28, 0.62);
    artwork(context, 'uc', 4, 19, 531, 186, 0.39, 52, 361);
    arrow(context, red, 'M100 378', 120, 378, 3, 0.4, 0.6);
    artwork(context, 'llm', 2, 11, 757, 161, 0.42, 124, 352);
    arrow(context, red, 'M163 378', 183, 378, 3, 0.55, 0.77);
    var profile = part('txt', 0.62, 1);
    box(profile, 187, 348, 155, 57, '#F7DCDC', red, 5);
    label(profile, 264, 365, '“Prefers deep, dark', 14, false, null, 'middle');
    label(profile, 264, 381, 'fantasy worlds and', 14, false, null, 'middle');
    label(profile, 264, 397, 'anti-heroes …”', 14, false, null, 'middle');

    var inputs = part('ic', 0, 0.08);
    arrow(inputs, amber, 'M5 299 V546 Q5 554 13 554', 38, 554, 4, 0, 0.34);
    arrow(inputs, red, 'M15 287 V534 Q15 542 23 542', 38, 542, 4, 0, 0.34);
    var tags = lane('lane_c', 'cat_band', 'Categorical tags', 427, 221, '#FCF3DF', '#905600');
    label(tags, 52, 473, 'The same LLM writes tags for each user.', 14.5);
    label(tags, 52, 491, 'Together they form a shared vocabulary.', 14.5);
    var user = part('ufv', 0.3, 0.64);
    label(user, 52, 519, 'dark, epic, thriller …', 13, true, '#805000');
    arrow(user, amber, 'M188 514', 215, 514, 4, 0.35, 0.54);
    artwork(user, 'ufv', 2, 7, 1448, 341, 0.53, 222, 505);
    label(user, 280, 540, 'User tags', 13, true, null, 'middle');
    label(tags, 52, 564, 'We embed each item’s synopsis and', 14.5);
    label(tags, 52, 582, 'reviews to find its 5 nearest tags.', 14.5);
    var item = part('ic', 0.43, 0.78);
    artwork(item, 'ic', 4, 18, 497, 340, 0.36, 54, 592);
    arrow(item, amber, 'M100 610', 122, 610, 4, 0.5, 0.68);
    artwork(item, 'ont', 4, 14, 953, 355, 0.34, 127, 593);
    artwork(item, 'pt', 2, 1, 953, 355, 0.34, 127, 593);
    arrow(item, amber, 'M204 610', 222, 610, 4, 0.68, 0.86);
    var vector = part('ifv', 0.75, 1);
    [true, false, true, true, true, false, true].forEach(function (present, i) {
      box(vector, 222 + i * 16.5, 601, 16.5, 17, present ? amber : '#fff', amber, 0);
    });
    label(vector, 280, 636, 'Item tags', 13, true, null, 'middle');
    return data.regions.map(function (r) {
      return Object.assign({}, r, { box: boxes[r.key] });
    }).sort(function (a, b) { return a.box[1] - b.box[1] || a.box[0] - b.box[0]; });
  }

  RENDER.fig2 = {
    buildFactor: 1.8,         // the diagram builds slower than the charts: ~3.5 s with the default build scale 1.3 (each lane ~0.9 s)
    replayScale: 1,           // its Replay takes the same ~3.5 s
    steps: 4, dur: [800, 1100, 1100, 1200],
    draw: function (F, C, svg) {
      // opts.ground 'none' (data-ground="none"): no white backdrop and no panel of its own; it sits on the page's ground
      var bare = F.root.classList.contains('pf-ground-none'), gd = bare && groundIsDark(F.root.parentNode, C.dark);
      F.root.classList.toggle('pf-ground-dark', !!gd);
      var D = F.data, portrait = C.W < 700, pre = C.id + 'd';
      var vb = portrait ? [0, 0, 356, 650] : D.viewBox;
      var m = C.dark && !bare ? 12 : 0;
      var VB = [vb[0] - m, vb[1] - m, vb[2] + 2 * m, vb[3] + 2 * m];
      var w = portrait ? Math.min(C.W, 440) : C.W, h = w * VB[3] / VB[2];
      if (portrait) {
        svg.style.cssText = 'display:block;width:100%;max-width:440px;height:auto;margin:0 auto';
      }
      svg.setAttribute('role', 'group');
      F.stage.setAttribute('aria-label', D.title + '. Tab to an input or representation. Enter highlights it. Escape clears it.');
      if (C.dark && !bare) S('rect', { x: VB[0], y: VB[1], width: VB[2], height: VB[3], rx: 10, fill: '#ffffff' }, svg); // light card
      var g = S('g', null, svg);
      g.innerHTML = D.svg.replace(/id="/g, 'id="' + pre).replace(/url\(#/g, 'url(#' + pre).replace(/href="#/g, 'href="#' + pre);
      var rootG = g.querySelector('.pf2-root'), kids = [].slice.call(rootG.children), els = D.elements;
      F._f2 = { wraps: [], VB: VB, w: w, h: h, svg: svg };
      var regions = F._f2.regions = portrait ? portraitDiagram(F, rootG, kids) : D.regions;
      if (!portrait) kids.forEach(function (el, i) {
        var e = els[i] || [1, 0, 1, '', 'f'], wr = S('g', { 'class': 'pf2-w' });
        rootG.insertBefore(wr, el); wr.appendChild(el);
        wr._fl = e[3];
        if (e[5]) wr.setAttribute('data-part', e[5]);
        if (bare && e[5] === 'bg') wr.style.display = 'none';
        F._f2.wraps.push(wr);
        F.anim(el, e[0], e[4] === 's' ? 'draw' : 'fade', { t0: e[1], t1: e[2] });
      });
      // focusable regions (lanes and source boxes): keyboard, screen readers, focus ring
      var hit = S('g', { 'class': 'pf2-hits' }, svg);
      regions.forEach(function (r) {
        var b = r.box, rr = S('rect', { x: b[0], y: Math.max(b[1], VB[1]), width: b[2] - b[0], height: Math.min(b[3], VB[1] + VB[3]) - Math.max(b[1], VB[1]), rx: 8,
          'class': 'pf2-hit', tabindex: 0, role: 'button', 'aria-label': r.label + '. ' + r.line, 'aria-pressed': F.state.f2pin === r.key ? 'true' : 'false' }, hit);
        rr.addEventListener('focus', function () { RENDER.fig2.show(F, r, null); });
        rr.addEventListener('blur', function () { if (F.state.f2pin !== r.key) RENDER.fig2.show(F, null); });
        rr.addEventListener('keydown', function (e) {
          if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); RENDER.fig2.pin(F, r); }
          else if (e.key === 'Escape') { F.state.f2pin = null; RENDER.fig2.show(F, null); }
        });
      });
      this.mark(F);
      return { h: h, w: w, viewBox: VB.join(' ') };
    },
    region: function (F, e) {
      var f = F._f2, r = f.svg.getBoundingClientRect(), x = f.VB[0] + (e.clientX - r.left) / r.width * f.VB[2], y = f.VB[1] + (e.clientY - r.top) / r.height * f.VB[3];
      var regs = f.regions;
      for (var i = 0; i < regs.length; i++) { var b = regs[i].box; if (x >= b[0] && x <= b[2] && y >= b[1] && y <= b[3]) return regs[i]; }
      return null;
    },
    mark: function (F) { // dim everything outside the highlighted flow(s)
      var reg = F.state.f2, fl = reg ? reg.flows : null;
      (F._f2 ? F._f2.wraps : []).forEach(function (wr) {
        var on = !fl || fl.split('').some(function (c) { return wr._fl.indexOf(c) >= 0; });
        wr.classList.toggle('pf2-dim', !on);
      });
      [].forEach.call(F.stage.querySelectorAll('.pf2-hit'), function (h, i) { h.setAttribute('aria-pressed', F.state.f2pin === F._f2.regions[i].key ? 'true' : 'false'); });
    },
    show: function (F, r, e) {
      var cur = F.state.f2;
      if (F.state.f2pin && (!r || r.key !== F.state.f2pin)) { r = F._f2.regions.filter(function (q) { return q.key === F.state.f2pin; })[0]; e = null; }
      F.state.f2 = r;
      if (cur !== r) this.mark(F);
      if (!r) { hideTip(); return; }
      var x, y;
      if (e && e.clientX != null) { x = e.clientX; y = e.clientY; }
      else { var f = F._f2, br = f.svg.getBoundingClientRect(), b = r.box; x = br.left + ((b[0] + b[2]) / 2 - f.VB[0]) / f.VB[2] * br.width; y = br.top + (Math.max(b[1], 0) - f.VB[1]) / f.VB[3] * br.height + 8; }
      showTip('<div class="pf-tip1">' + esc(r.line) + '</div>', x, y, false);
    },
    pin: function (F, r) {
      F.state.f2pin = r && F.state.f2pin !== r.key ? r.key : null;
      F.state.f2 = null;
      this.show(F, F.state.f2pin ? r : null, null);
      F._emit();
    },
    hover: function (F, e, click) {
      var r = this.region(F, e);
      if (click) { if (!r || F.state.f2pin === r.key) { F.state.f2pin = null; this.show(F, null); F._emit(); } else { this.pin(F, r); this.show(F, r, e); } return; }
      if (F.state.f2pin) return;
      this.show(F, r, e);
    },
    unhover: function (F) { if (!F.state.f2pin) this.show(F, null); },
    key: function (F, e) { if (e.key === 'Escape') { F.state.f2pin = null; this.show(F, null); } }
  };

  /* =====================================================================
   * fig1mini: the headline of Fig. 1 at a glance (hero panel). Representation colours, direct labels, no key:
   * "text" (red dashed, zero-shot LLM) and "clicks" (teal, CF mean) meet at the crossover star (the main point);
   * after a pause, "text + tags from text" (the Text + Categorical ensemble, appendix table) sweeps in red to amber,
   * with a thin bracket grouping the two text-derived lines. Metric tabs (CSS puts them below) replay it quickly.
   * ===================================================================== */
  RENDER.fig1mini = {
    dataId: 'fig1', mini: true, dur: [450, 600, 380, 900],
    steps: function (F) { return F.o.ensemble === false ? 3 : 4; },   // opts.ensemble false: no text + tags line
    quick: [450, 600, 380, 900],   // timed build on view: ~2.3 s, the last step starts with a ~450 ms pause
    metric: function (F) { var m = F.data.metrics; return m[F.state.metric] ? F.state.metric : (F.data.default_metric || 'ndcg10'); },
    controls: function (F) {
      var ms = Object.keys(F.data.metrics), cur = this.metric(F);
      return { groups: ms.length > 1 ? [{ label: 'Metric', tab: true, items: ms.map(function (m) { return { label: F.data.metrics[m].label || m, value: m, on: m === cur }; }), onpick: function (v) { F.setMetric(v); F.replay({ scale: 0.52 }); } }] : [] };
    },
    draw: function (F, C, svg) {
      var D = F.data, mk = this.metric(F), M = D.metrics[mk], panels = M.panels, W_ = C.W;
      C.setScale(1, 9);
      var INT = C.col('#2F8C8C'), TXT = C.col('#AA4A44'), CAT = C.col('#E08E00'), DD = '6 2.5 1.6 2.5';
      var fsT = clamp(W_ / 38, 9.5, 13), fsH = clamp(W_ / 33, 10.5, 15), fsL = clamp(W_ / 32, 10.5, 15), gap = tw('0.6', fsT, false, C.fam) + 16, left = fsT * 2.2 + 4, right = 10;
      var pw = (W_ - left - right - gap) / 2, ph = clamp(pw * 0.76, Math.min(pw * 0.9, 130), 220), top = fsH + 8, root = S('g', null, svg);
      F.stage.style.cursor = F.o.href === null || F.o.href === '' ? '' : 'pointer';
      // Text + tags level per domain and metric: the appendix table's Text + Categorical row (PAPERFIGS_DATA.ensembles)
      var EN = (W.PAPERFIGS_DATA || {}).ensembles, ens = {};
      var note = RENDER.fig1mini.note(F), bt = EN && EN.below_text_tags && EN.below_text_tags[mk];
      F._ensOn = false;
      if (EN && F.o.ensemble !== false && (EN.excluded_metrics || []).indexOf(mk) < 0) panels.forEach(function (P) {
        var v = ((EN.domain_means || {}).text_categorical || {})[P.domain];
        ens[P.domain] = v && v[mk] != null ? v[mk] : null;
      });
      var F5 = (W.PAPERFIGS_DATA || {}).fig5;   // consistency (dev): for NDCG@10 the table equals Fig. 5's bars
      if (F5 && F5.panels && mk === 'ndcg10') panels.forEach(function (P) {
        var v = F5.panels.filter(function (q) { return q.domain === P.domain; }).map(function (q) { return (q.bars.filter(function (z) { return z.series === 'text_categorical'; })[0] || {}).y; });
        var m5 = v.reduce(function (a, c) { return a + c; }, 0) / v.length;
        if (ens[P.domain] != null && Math.abs(m5 - ens[P.domain]) > 1e-3 && W.console) console.warn('PaperFigs fig1mini: Text + Categ. ' + P.domain + ' table ' + ens[P.domain] + ' != Fig. 5 ' + m5.toFixed(4));
      });
      var halo = function (t, w) { t.setAttribute('style', 'paint-order:stroke;stroke:var(--pf-bg);stroke-width:' + (w || 4) + 'px;stroke-linejoin:round'); return t; };
      var grad = function (id, user, x0, x1) { // text red at the left -> tags amber at the right
        var g = S('linearGradient', user ? { id: id, gradientUnits: 'userSpaceOnUse', x1: x0, x2: x1, y1: 0, y2: 0 } : { id: id, x1: 0, x2: 1, y1: 0, y2: 0 }, F.defs);
        S('stop', { offset: '16%', 'stop-color': TXT }, g); S('stop', { offset: '50%', 'stop-color': CAT }, g);
        return 'url(#' + id + ')';
      };
      var bottom = 0;
      panels.forEach(function (P, i) {
        var b = { x: left + i * (pw + gap), y: top, w: pw, h: ph }, yl = P.ylim.slice(), e0 = ens[P.domain];
        if (e0 != null && e0 > yl[1] - 0.04 * (yl[1] - yl[0])) yl[1] = Math.min(1, e0 + 0.08 * (yl[1] - yl[0]));
        if (e0 != null && e0 < yl[0]) yl[0] = e0 - 0.05 * (yl[1] - yl[0]);
        if (e0 != null) for (var it = 0; it < 40 && scale(false, yl, b.y + b.h, b.y)(e0) - b.y < fsL + 7; it++) yl[1] += 0.01;
        var X = scale(true, P.xlim, b.x, b.x + b.w), Y = scale(false, yl, b.y + b.h, b.y), G = S('g', null, root);
        // frame, light decade grid, ticks (static: step 0)
        P.xticks.forEach(function (v) { var x = X(v); if (x > b.x && x < b.x + b.w) S('line', { x1: r2(x), x2: r2(x), y1: b.y, y2: b.y + b.h, stroke: C.dark ? '#3f444a' : '#dddddd', 'stroke-width': 0.7 }, G); });
        S('rect', { x: b.x, y: b.y, width: b.w, height: b.h, 'class': 'pf-frame', 'stroke-width': 1.2 }, G);
        T(G, b.x + b.w / 2, b.y - 6, P.domain, { fs: fsH, bold: 1, anchor: 'middle', cls: 'pf-ink' });
        [[1e3, '1K'], [1e5, '100K'], [1e6, '1M'], [1e7, '10M']].forEach(function (t) {
          if (t[0] < P.xlim[0] || t[0] > P.xlim[1]) return;
          T(G, clamp(X(t[0]), b.x + 8, b.x + b.w - 8), b.y + b.h + fsT + 3, t[1], { fs: fsT, anchor: 'middle', bold: t[0] === 1e6, cls: t[0] === 1e6 ? 'pf-ink' : 'pf-mute' });
        });
        [0.2, 0.4, 0.6, 0.8, 1.0].filter(function (v) { return v >= yl[0] && v <= yl[1]; }).forEach(function (v) {
          T(G, b.x - 4, Y(v), v.toFixed(1), { fs: fsT, anchor: 'end', base: 'central', cls: 'pf-mute' });
        });
        bottom = b.y + b.h + fsT + 6;
        var cid = C.id + 'm' + i; S('rect', { x: b.x, y: b.y, width: b.w, height: b.h }, S('clipPath', { id: cid }, F.defs));
        var clip = 'url(#' + cid + ')', my = Y(P.mean.text.y), ey = e0, eY = ey != null && ey > yl[0] && ey < yl[1] ? Y(ey) : null;
        // 1. "text": the zero-shot LLM line (red dashed), label below its left end
        var g1 = S('g', null, root);
        S('line', { x1: b.x, x2: b.x + b.w, y1: r2(my), y2: r2(my), stroke: TXT, 'stroke-width': 1.8, 'stroke-dasharray': dashes(C, 1.8) }, g1);
        F.anim(g1, 1, 'reveal', { x0: b.x - 2, x1: b.x + b.w + 2, t0: i * 0.06, t1: 0.8 + i * 0.06 });
        var t1 = halo(T(root, b.x + 3, my + fsL + 2, 'text', { fs: fsL, bold: 1, fill: TXT }), 3);
        F.anim(t1, 1, 'fade', { t0: 0.5, t1: 1 });
        // 2. "clicks": the CF mean curve rises from the left, label just below its lower-middle part
        var mc = P.mean.cf.map(function (p) { var q = xy(p); return [X(q[0]), Y(q[1])]; }), mcr = P.mean.crossover, g2 = S('g', null, root);
        S('polyline', { points: pts(mc), fill: 'none', stroke: INT, 'stroke-width': 2.8, 'stroke-linejoin': 'round', 'stroke-linecap': 'round', 'clip-path': clip }, g2);
        if (mcr && mcr.kind === 'extrapolated') { var ef = mcr.extrap_from || xy(P.mean.cf[P.mean.cf.length - 1]); S('line', { x1: r2(X(ef[0])), y1: r2(Y(ef[1])), x2: r2(X(mcr.x)), y2: r2(Y(mcr.y)), stroke: INT, 'stroke-width': 2.4, 'stroke-dasharray': dashes(C, 2.4), 'clip-path': clip }, g2); }
        F.anim(g2, 2, 'reveal', { x0: b.x - 2, x1: X(mcr ? Math.max(mcr.x, xy(P.mean.cf[P.mean.cf.length - 1])[0]) : P.xlim[1]) + 4, t0: i * 0.06, t1: 0.85 + i * 0.06 });
        var ci = Math.round(mc.length * 0.45), cp = mc[clamp(ci, 0, mc.length - 1)], cw = tw('clicks', fsL, true, C.fam);
        // just below the curve; when the curve runs along the bottom of the panel, just above it instead
        var below = cp[1] + fsL + 4 <= b.y + b.h - 3;
        var cly = below ? cp[1] + fsL + 4 : cp[1] - 6, clx = clamp(below ? cp[0] - cw * 0.1 : cp[0] - cw - 2, b.x + 3, b.x + b.w - cw - 3);
        var t2 = halo(T(root, clx, cly, 'clicks', { fs: fsL, bold: 1, fill: INT }), 3);
        F.anim(t2, 2, 'fade', { t0: 0.55, t1: 1 });
        // 3. the crossover star and its ≈ label (lower right of the star, below the red line): the main point
        if (mcr) {
          var sx = X(mcr.x), sy = Y(mcr.y), g3 = S('g', null, root);
          S('path', { d: starPath(sx, sy, 17), fill: INT, stroke: C.edge, 'stroke-width': 1.3 }, g3);
          var lab = '≈ ' + fmtN(mcr.x), lw = tw(lab, fsH, true, C.fam), lx = Math.max(b.x + 2, Math.min(sx + 6, b.x + b.w - lw - 3));
          halo(T(g3, lx, sy + fsH + (lx < sx ? fsH * 1.9 : 3), lab, { fs: fsH, bold: 1, fill: INT }));
          F.anim(g3, 3, 'pop', { cx: sx, cy: sy, t0: i * 0.1, t1: 0.75 + i * 0.1 });
        }
        // 4. after a pause: "text + tags from text" sweeps in (red -> amber), with a thin bracket grouping the text lines
        if (eY != null) {
          F._ensOn = true;
          var g4 = S('g', null, root);
          S('line', { x1: b.x, x2: b.x + b.w, y1: r2(eY), y2: r2(eY), stroke: grad(C.id + 'g' + i, true, b.x, b.x + b.w), 'stroke-width': 2.1, 'stroke-dasharray': DD }, g4);
          F.anim(g4, 4, 'reveal', { x0: b.x - 2, x1: b.x + b.w + 2, t0: 0.5 + i * 0.04, t1: 0.95 + i * 0.04 });
          var ensembleLabel = 'text + tags from text';
          if (tw(ensembleLabel, fsL, true, C.fam) > b.w - 8) ensembleLabel = 'text + tags';
          var t4 = halo(T(root, b.x + 3, eY - 4, ensembleLabel, { fs: fsL, bold: 1, fill: grad(C.id + 'l' + i) }), 3);
          F.anim(t4, 4, 'fade', { t0: 0.7, t1: 1 });
          var bx = b.x + b.w + 2.5, gb = S('path', { d: 'M' + r2(bx) + ' ' + r2(eY) + 'h2.5V' + r2(my) + 'h-2.5', stroke: TXT, 'stroke-opacity': 0.6, fill: 'none', 'stroke-width': 1, 'stroke-linecap': 'round', 'stroke-linejoin': 'round' }, root);
          gb.appendChild(S('title')).textContent = 'from text';
          F.anim(gb, 4, 'fade', { t0: 0.75, t1: 1 });
          F.addTarget({ hx0: b.x, hx1: b.x + b.w, y: eY, tip: function () { return tipHTML({ title: P.domain + ' · text + tags (ensemble)', color: CAT, rows: [[(M.label || mk) + ', mean of 3', '<b>' + fmtV(ey) + '</b>']] }); } });
        }
      });
      // Update the caption for the selected metric.
      if (note) {
        if (!bt) F._ensOn = false;
        [].forEach.call(note.querySelectorAll('[data-pf-count]'), function (c) { if (bt) c.textContent = bt.below === bt.total ? 'all ' + bt.total : bt.below + ' of ' + bt.total; });
      }
      return { h: bottom + 2 };
    },
    // opts.note: a selector or element (data-note="#id"); by default the nearest [data-pf-note="ensemble"] around the mount
    // (searched in its parent, then up to two more levels). false or "" for none. It gets class pf-note, and is-on while
    // the text + tags line is shown (from the moment it starts to sweep in); it stays off with ensemble: false.
    note: function (F) {
      if (F._note !== undefined) return F._note;
      var o = F.o.note, n = null;
      if (o && typeof o === 'string') n = DOC.querySelector(o);
      else if (o && o.nodeType === 1) n = o;
      else if (o !== false && o !== '') for (var p = F.el.parentNode, k = 0; p && p.nodeType === 1 && k < 3 && !n; p = p.parentNode, k++) n = p.querySelector('[data-pf-note="ensemble"]');
      if (n) n.classList.add('pf-note');
      return (F._note = n);
    },
    applied: function (F, P) {
      var n = F._note;
      if (n) n.classList.toggle('is-on', !!F._ensOn && P >= 3.5 - 1e-6);   // step 4 starts with a pause; the line sweeps in from 3.5
    },
    click: function (F) { RENDER.fig1mini.go(F); },
    key: function (F, e) { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); RENDER.fig1mini.go(F); } },
    go: function (F) {
      var href = F.o.href === undefined ? '#fig1' : F.o.href;
      if (!href) return;
      if (href.charAt(0) === '#') { var t = DOC.getElementById(href.slice(1)); if (t) { t.scrollIntoView({ behavior: RM.matches ? 'auto' : 'smooth', block: 'start' }); if (W.history && history.replaceState) history.replaceState(null, '', href); return; } }
      W.location.href = href;
    }
  };

  /* =====================================================================
   * ladder: every model and ensemble on six datasets (one track per dataset, one dot per model).
   * Singles in the representation colours; pairs split in two halves; the three-way ensemble larger, in three
   * wedges with an ink ring and its value. Build: singles slide out, pairs form from their parents' halves,
   * then the three wedges converge. Data: data/ladder.json (tools/make_ladder.py).
   * ===================================================================== */
  function ladWedge(cx, cy, r, a0, a1) {
    var x0 = cx + r * Math.sin(a0), y0 = cy - r * Math.cos(a0), x1 = cx + r * Math.sin(a1), y1 = cy - r * Math.cos(a1);
    return 'M' + r2(cx) + ' ' + r2(cy) + 'L' + r2(x0) + ' ' + r2(y0) + 'A' + r2(r) + ' ' + r2(r) + ' 0 ' + (a1 - a0 > Math.PI ? 1 : 0) + ' 1 ' + r2(x1) + ' ' + r2(y1) + 'Z';
  }
  // the pieces of a mark: [{part, d}] (a full circle for single models)
  function ladPieces(parts, cx, cy, r) {
    var n = parts.length;
    if (n === 1) return [{ part: parts[0], circle: true }];
    return parts.map(function (p, k) {
      var off = n === 2 ? Math.PI : 0;
      return { part: p, d: ladWedge(cx, cy, r, off + 2 * Math.PI * k / n, off + 2 * Math.PI * (k + 1) / n) };
    });
  }
  function ladMarkSVG(m, col, size, ring) { // small inline SVG for keys and tooltips
    var r = size / 2 - (ring ? 2 : 1), c = size / 2, s = '<svg width="' + size + '" height="' + size + '" viewBox="0 0 ' + size + ' ' + size + '" aria-hidden="true" style="vertical-align:-2px;flex:none">';
    ladPieces(m.parts, c, c, r).forEach(function (pc) {
      s += pc.circle ? '<circle cx="' + c + '" cy="' + c + '" r="' + r + '" fill="' + col[pc.part] + '"/>' : '<path d="' + pc.d + '" fill="' + col[pc.part] + '"/>';
    });
    if (ring) s += '<circle cx="' + c + '" cy="' + c + '" r="' + (r + 1.2) + '" fill="none" stroke="currentColor" stroke-width="1"/>';
    return s + '</svg>';
  }
  RENDER.ladder = {
    steps: 3, dur: [900, 900, 1000],
    quick: [780, 720, 860],          // x build scale 1.3: ~3 s; the last step starts with a short pause
    metric: function (F) { var ms = F.data.metrics.map(function (m) { return m.key; }); return ms.indexOf(F.state.metric) >= 0 ? F.state.metric : (F.data.default_metric || ms[0]); },
    controls: function (F) {
      var cur = this.metric(F);
      return { groups: [{ label: 'Metric', tab: true, items: F.data.metrics.map(function (m) { return { label: m.label, value: m.key, on: m.key === cur }; }), onpick: function (v) { F.setMetric(v); F.replay({ scale: 0.55 }); } }] };
    },
    draw: function (F, C, svg) {
      var D = F.data, mk = this.metric(F), V = D.values[mk], W_ = C.W, narrow = W_ <= 480, self = this;
      var mlab = (D.metrics.filter(function (m) { return m.key === mk; })[0] || {}).label || mk;
      var col = { i: C.col(D.colors.i), c: C.col(D.colors.c), t: C.col(D.colors.t) }, mby = {}, NL = this.names(F);
      var models = D.models.map(function (m) { return Object.assign({}, m, { label: NL ? m.parts.map(function (p) { return NL[p]; }).join(' + ') : m.label }); });
      models.forEach(function (m) { mby[m.key] = m; });
      var fsD = narrow ? 12 : 13, fsT = 11, fsV = narrow ? 11.5 : 12.5, r1 = narrow ? 6 : 7, r3 = r1 * 1.4;
      var dsName = function (d) { return (d.short || d.label).replace(/^(AZ|GR)\s+/, '').replace(/\s*&\s*/g, ' & '); };
      var L = narrow ? 4 : Math.max.apply(0, D.datasets.map(function (d) { return tw(dsName(d), fsD, false, C.fam); })) + 22;
      var Rm = r3 + 8 + tw('0.000', fsV, true, C.fam) + 4;
      // x range for this metric: a few round ticks
      var all = []; D.datasets.forEach(function (d) { models.forEach(function (m) { all.push(V[d.key][m.key].v); }); });
      var vmin = Math.min.apply(0, all), vmax = Math.max.apply(0, all), stp = vmax - vmin > 0.3 ? 0.1 : 0.05;
      var lo = Math.floor((vmin - 0.01) / stp) * stp, hi = Math.ceil((vmax + 0.005) / stp) * stp, X = scale(false, [lo, hi], L, W_ - Rm);
      var ticks = []; for (var tv = lo; tv <= hi + 1e-9; tv += stp) ticks.push(Math.round(tv * 1000) / 1000);
      // vertical layout: domain label, then its tracks
      var rowH = narrow ? 50 : 40, y = 4, rows = [], lastDom = null;
      D.datasets.forEach(function (d) {
        if (d.domain !== lastDom) { y += lastDom ? 10 : 0; rows.push({ dom: d.domain, y: y + 12 }); y += 20; lastDom = d.domain; }
        var cy = y + (narrow ? 32 : rowH / 2);
        rows.push({ d: d, cy: cy, y0: y, y1: y + rowH });
        y += rowH;
      });
      var tracks = rows.filter(function (r) { return r.d; }), gTop = tracks[0].y0 + 4, gBot = tracks[tracks.length - 1].y1 - 4;
      var axY = gBot + fsT + 8, H = axY + fsT + 10;
      var an = NL || { i: 'interactions', c: 'categorical tags', t: 'text' }, three = 'the three-way ensemble of ' + an.t + ', ' + (NL ? an.c : 'tags') + ' and ' + an.i;
      svg.setAttribute('aria-label', 'On every dataset, ' + three + (D.findings[mk].tic_highest_everywhere ? ' scores highest (' : ' is best or tied for best (') + mlab + '), ahead of ' + an.i + ', ' + an.c + ', ' + an.t + ' and every pair.');
      var root = S('g', null, svg), grid = S('g', null, root);
      ticks.forEach(function (tv) {
        var x = X(tv);
        S('line', { x1: r2(x), x2: r2(x), y1: gTop, y2: gBot, stroke: C.dark ? '#3a3e44' : '#e3e3e3', 'stroke-width': 1 }, grid);
        var tl_ = tv.toFixed(stp < 0.1 ? 2 : 1), hw = tw(tl_, fsT, false, C.fam) / 2 + 1;
        T(grid, clamp(x, hw, W_ - hw), axY, tl_, { fs: fsT, anchor: 'middle', cls: 'pf-mute' });
      });
      T(grid, W_ - Rm, axY + fsT + 6, mlab, { fs: fsT, anchor: 'end', cls: 'pf-mute' });
      F.anim(grid, 1, 'fade', { t0: 0, t1: 0.25 });
      rows.forEach(function (r) { if (r.dom) T(root, narrow ? L : 0, r.y, r.dom, { fs: 10.5, bold: 1, cls: 'pf-mute' }).setAttribute('letter-spacing', '0.06em'); });
      F._lmarks = []; F._lvals = [];
      var halo = function (t) { t.setAttribute('style', 'paint-order:stroke;stroke:var(--pf-bg);stroke-width:3px;stroke-linejoin:round;font-variant-numeric:tabular-nums'); return t; };
      tracks.forEach(function (row, ri) {
        var d = row.d, cy = row.cy, vals = V[d.key];
        if (narrow) T(root, L, cy - 17, dsName(d), { fs: fsD, cls: 'pf-ink' });
        else T(root, L - 14, cy, dsName(d), { fs: fsD, anchor: 'end', base: 'central', cls: 'pf-ink' });
        var tl = S('line', { x1: L, x2: W_ - Rm, y1: r2(cy), y2: r2(cy), stroke: C.dark ? '#3a3e44' : '#dcdcdc', 'stroke-width': 1 }, root);
        F.anim(tl, 1, 'reveal', { x0: L - 2, x1: W_ - Rm + 2, t0: 0.02 * ri, t1: 0.3 + 0.02 * ri });
        // positions, three-way fixed on the track, others dodged vertically when they overlap by more than ~half a dot
        var pos = {}, placed = [], o = r1 * 1.15, offs = narrow ? [0, o, -o, 2 * o, -2 * o] : [0, -o, o, -2 * o, 2 * o];
        var put = function (m) {
          var r = m.key === 'tic' ? r3 : r1, x = X(vals[m.key].v), dy = 0;
          for (var k = 0; k < offs.length; k++) {
            dy = offs[k];
            if (!placed.some(function (p) { var dist = Math.hypot(p.x - x, p.dy - dy); return (p.r + r) - dist > r1 * 0.9; })) break;
          }
          pos[m.key] = { x: x, dy: m.key === 'tic' ? 0 : dy, r: r };
          placed.push({ x: x, dy: pos[m.key].dy, r: r });
        };
        put(mby.tic);
        models.filter(function (m) { return m.key !== 'tic'; }).slice().sort(function (a, b) { return vals[a.key].v - vals[b.key].v; }).forEach(put);
        // draw: singles, pairs, then the three-way on top
        var order = models.filter(function (m) { return m.parts.length === 1; }).concat(models.filter(function (m) { return m.parts.length === 2; }), [mby.tic]);
        order.forEach(function (m, oi) {
          var p = pos[m.key], cx = p.x, yy = cy + p.dy, n = m.parts.length, outer = S('g', { 'data-m': m.key }, root);
          F._lmarks.push({ g: outer, m: m });
          var pcs = ladPieces(m.parts, cx, yy, p.r);
          pcs.forEach(function (pc, k) {
            var g = S('g', null, outer);
            if (pc.circle) S('circle', { cx: r2(cx), cy: r2(yy), r: r2(p.r), fill: col[pc.part] }, g);
            else S('path', { d: pc.d, fill: col[pc.part] }, g);
            if (n === 1) F.anim(g, 1, 'move', { dx: L - cx, dy: 0, t0: 0.2 + 0.03 * ri + 0.03 * oi, t1: 0.75 + 0.03 * ri + 0.03 * oi });
            else {
              // the piece leaves its parent single model and travels to the ensemble's place
              var par = models.filter(function (q) { return q.parts.length === 1 && q.parts[0] === pc.part; })[0], pp = pos[par.key];
              var st = n === 2 ? 2 : 3, base = n === 2 ? 0.06 + 0.12 * (oi - 3) : 0.36;
              F.anim(g, st, 'move', { dx: pp.x - cx, dy: (cy + pp.dy) - yy, t0: base + 0.03 * ri, t1: Math.min(1, base + 0.5 + 0.03 * ri) });
            }
          });
          var ol = S('circle', { cx: r2(cx), cy: r2(yy), r: r2(p.r), fill: 'none', stroke: 'var(--pf-bg)', 'stroke-width': 1.3 }, outer);
          if (n === 3) {
            var ring = S('circle', { cx: r2(cx), cy: r2(yy), r: r2(p.r + 2.4), fill: 'none', 'class': 'pf-ladring', stroke: 'var(--pf-ink)', 'stroke-width': 1.1 }, outer);
            F.anim(ring, 3, 'fade', { t0: 0.8, t1: 1 });
          }
          F.anim(ol, n === 1 ? 1 : n === 2 ? 2 : 3, 'fade', { t0: n === 3 ? 0.78 : n === 2 ? 0.55 : 0.6, t1: 1 });
          // Use the displayed centre after vertical separation, including for taps and keyboard focus.
          F.addTarget({
            x: cx, y: yy,
            fx: function (g) {
              // Cover neighbouring wedges behind the focused dot in tightly spaced rows.
              S('circle', { cx: cx, cy: yy, r: p.r + 2.5,
                fill: 'var(--pf-bg)', stroke: 'var(--pf-ink)', 'stroke-width': 1.6 }, g);
              var mark = outer.cloneNode(true);
              mark.removeAttribute('data-m');
              mark.removeAttribute('opacity');
              g.appendChild(mark);
            },
            tip: function () {
              var cell = vals[m.key];
              var ci = cell.lo == null ? '' : '<span class="pf-lad-ci">95% CI ' + fmtV(cell.lo) + '–' + fmtV(cell.hi) + '</span>';
              return '<div class="pf-th">' + ladMarkSVG(m, col, 15, n === 3) + esc(m.label) + '</div>' +
                '<div>' + esc(d.label) + '</div>' +
                '<div class="pf-lad-score">' + esc(mlab) + ' <b>' + fmtV(cell.v) + '</b>' + ci + '</div>';
            }
          });
        });
        // the three-way's value: right of it; left or above when another dot is in the way
        var tp = pos.tic, txt = fmtV(vals.tic.v), vw = tw(txt, fsV, true, C.fam);
        var blocked = function (x0, x1, yc) { return Object.keys(pos).some(function (k) { var q = pos[k]; return k !== 'tic' && q.x + q.r > x0 - 2 && q.x - q.r < x1 + 2 && Math.abs(cy + q.dy - yc) < q.r + fsV * 0.5; }); };
        var vx = tp.x + tp.r + 6, va = 'start', vy = cy;
        if (blocked(vx, vx + vw, cy)) {
          if (!blocked(tp.x - tp.r - 6 - vw, tp.x - tp.r - 6, cy) && tp.x - tp.r - 6 - vw > L) { vx = tp.x - tp.r - 6; va = 'end'; }
          else { vx = tp.x; va = 'middle'; vy = cy - tp.r - 4 - fsV * 0.45; }
        }
        var vt = halo(T(root, vx, vy, txt, { fs: fsV, bold: 1, anchor: va, base: 'central', cls: 'pf-ink' }));
        F._lvals.push(vt);
        F.anim(vt, 3, 'fade', { t0: 0.82, t1: 1 });
      });
      this.keyline(F, col, models);
      self.hl(F, F.state.lk || null);
      return { h: H };
    },
    // the key: one quiet line with the actual marks; hover/focus highlights a model (or all pairs) in every row
    // host names for the three representations (opts.labels / data-labels: interactions, categorical, text)
    names: function (F) { var l = F.o.labels; if (typeof l === 'string') l = l.split(','); return l && l.length === 3 ? { i: String(l[0]).trim(), c: String(l[1]).trim(), t: String(l[2]).trim() } : null; },
    keyline: function (F, col, models) {
      var self = this, el = F._keyEl;
      if (!el) { el = F._keyEl = H('div', 'pf-ladkey'); F.root.insertBefore(el, F.stage); }
      el.innerHTML = '';
      var mby = {}; models.forEach(function (m) { mby[m.key] = m; });
      var ents = [['int', mby.int.label, mby.int], ['cat', mby.cat.label, mby.cat], ['txt', mby.txt.label, mby.txt], ['pair', 'two combined', mby.tc], ['tic', 'all three', mby.tic]];
      ents.forEach(function (e) {
        var s = H('span', 'pf-lk', el);
        s.tabIndex = 0; s.setAttribute('role', 'button'); s.setAttribute('aria-pressed', F.state.lkpin === e[0] ? 'true' : 'false');
        s.setAttribute('aria-label', 'Highlight ' + (e[0] === 'pair' ? 'the three pairs' : e[0] === 'tic' ? 'the three-way ensemble' : e[1]));
        s.innerHTML = ladMarkSVG(e[2], col, e[0] === 'tic' ? 15 : 12, e[0] === 'tic') + '<span>' + esc(e[1]) + '</span>';
        var on = function () { F._finishNow(); self.hl(F, e[0]); }, off = function () { self.hl(F, F.state.lkpin || null); };
        s.addEventListener('mouseenter', on); s.addEventListener('focus', on);
        s.addEventListener('mouseleave', off); s.addEventListener('blur', off);
        var pin = function () { F._finishNow(); F.state.lkpin = F.state.lkpin === e[0] ? null : e[0]; [].forEach.call(el.children, function (c) { c.setAttribute('aria-pressed', 'false'); }); if (F.state.lkpin) s.setAttribute('aria-pressed', 'true'); self.hl(F, F.state.lkpin); };
        s.addEventListener('click', pin);
        s.addEventListener('keydown', function (ev) { if (ev.key === 'Enter' || ev.key === ' ') { ev.preventDefault(); pin(); } else if (ev.key === 'Escape') { F.state.lkpin = null; self.hl(F, null); } });
      });
    },
    hl: function (F, k) {
      F.state.lk = k;
      (F._lmarks || []).forEach(function (o) {
        var n = o.m.parts.length, on = !k || (k === 'pair' ? n === 2 : o.m.key === k);
        o.g.setAttribute('opacity', on ? 1 : 0.14);
      });
      (F._lvals || []).forEach(function (t) { t.setAttribute('opacity', !k || k === 'tic' ? 1 : 0.25); });
      if (F._keyEl) [].forEach.call(F._keyEl.children, function (c, i) { c.classList.toggle('pf-on', !!k && ['int', 'cat', 'txt', 'pair', 'tic'][i] === k); });
    }
  };

  /* =====================================================================
   * fig1tt: Interactions against Text + Tags (the Text + Categorical ensemble), coloured by input:
   * interactions teal, text red, text + tags an amber-to-red gradient with the hero's dash-dot stroke.
   * Data: data/fig1tt.json, data/fig4tt.json (tools/make_texttags.py). Crossovers with Text + Tags are drawn only
   * where crossover_text_tags_info.reached_within_available_sizes is true.
   * ===================================================================== */
  var TT = {
    cols: function (C) { return { i: C.col('#2F8C8C'), t: C.col('#AA4A44'), c: C.col('#E08E00') }; },
    grad: function (F, id, col, x0, x1) { // amber at the left -> red at the right
      var g = S('linearGradient', x0 != null ? { id: id, gradientUnits: 'userSpaceOnUse', x1: r2(x0), x2: r2(x1), y1: 0, y2: 0 } : { id: id, x1: 0, x2: 1, y1: 0, y2: 0 }, F.defs);
      S('stop', { offset: '0', 'stop-color': col.c }, g); S('stop', { offset: '1', 'stop-color': col.t }, g);
      return 'url(#' + id + ')';
    },
    dd: function (C, lw) { var w = C.lw(lw); return [6, 2.5, 1.6, 2.5].map(function (v) { return r2(v * w / 1.9); }).join(' '); },
    reached: function (info) { return !!(info && info.reached_within_available_sizes); },
    halo: function (t, w) { t.setAttribute('style', 'paint-order:stroke;stroke:var(--pf-bg);stroke-width:' + (w || 3) + 'px;stroke-linejoin:round'); return t; }
  };

  RENDER.fig1tt = Object.assign(Object.create(RENDER.fig1), {
    optional: true, legend: false, steps: 4, dur: [700, 1100, 600, 1100],
    quick: [480, 760, 360, 900],   // x build scale 1.3: ~3.2 s; the last step starts with a pause
    panel: function (F, C, root, P, b, ylab, xlab, pi) {
      var D = F.data, mk = this.metric(F), X = scale(true, P.xlim, b.x, b.x + b.w), Y = scale(false, P.ylim, b.y + b.h, b.y), col = TT.cols(C);
      var pv = F.state.pv, focus = pv && pv.panel === P.domain && pv.dataset ? pv.dataset : (F.state.sel[P.domain] || F.state.sel['*'] || 'avg'), isAvg = focus === 'avg', km = isAvg ? 1 : 0.3;
      var ax = axes(C, root, { b: b, X: X, Y: Y, xlim: P.xlim, ylim: P.ylim, xlog: true, xticks: P.xticks, xtl: P.xtick_labels, bold: P.bold_tick, yticks: P.yticks, gx: { major: 1, minor: 1 }, title: P.domain });
      var fsL = C.fs(18), fsT = C.fs(16.5), pad = C.pt(12.5), fsD = C.fs(12.5), mlab = (D.metrics[mk] || {}).label || mk;
      var xfs = fsL; while (tw(xlab, xfs, false, C.fam) > b.w + C.pt(40) && xfs > 9) xfs -= 0.5;
      T(ax, b.x + b.w / 2, b.y + b.h + pad + fsT * 1.05 + C.pt(4) + xfs * 0.9, xlab, { fs: xfs, anchor: 'middle', cls: 'pf-ink' });
      if (ylab) T(ax, b.x - ytickW(C, P.yticks) - C.pt(4) - fsL * 0.25, b.y + b.h / 2, ylab, { fs: fsL, anchor: 'middle', rot: -90, cls: 'pf-ink' });
      ax.frame();
      var clipId = C.id + 'tp' + pi; S('rect', { x: b.x, y: b.y, width: b.w, height: b.h }, S('clipPath', { id: clipId }, F.defs));
      var clip = 'url(#' + clipId + ')', x0r = b.x - 4, gU = TT.grad(F, C.id + 'tg' + pi, col, b.x, b.x + b.w), ci = ciNote(D);
      var gBack = S('g', null, root), gMean = S('g', null, root), gFront = S('g', null, root), gLab = S('g', null, root);
      var hline = function (g, y, o) { var l = S('line', { x1: b.x, x2: b.x + b.w, y1: r2(y), y2: r2(y), stroke: o.c, 'stroke-width': r2(C.lw(o.lw)), 'stroke-opacity': o.a, 'stroke-dasharray': o.dd ? TT.dd(C, o.lw) : dashes(C, C.lw(o.lw)) }, g); return l; };
      var ciRow = function (o) { return ['95% CI', ciStr(o.lo, o.hi)]; };
      // 1. the Text level (domain mean): a thin red dashed reference
      var mt = P.mean.text, my = Y(mt.y), g1 = S('g', null, gMean);
      hline(g1, my, { c: col.t, lw: 1.4, a: 0.8 * km });
      F.anim(g1, 1, 'reveal', { x0: x0r, x1: b.x + b.w + 4, t0: 0, t1: 0.75 });
      var tl = TT.halo(T(gLab, b.x + 0.012 * b.w, my + fsD + 2, 'Text', { fs: fsD, bold: 1, fill: col.t, op: isAvg ? 1 : 0.35 }));
      F.anim(tl, 1, 'fade', { t0: 0.5, t1: 1 });
      F.addTarget({ hx0: b.x, hx1: b.x + b.w, y: my, pri: isAvg ? 2 : 8, sel: { panel: P.domain, dataset: 'avg' }, tip: function () {
        return tipHTML({ title: P.domain + ' average · Text (zero-shot LLM)', color: col.t, rows: [[mlab, '<b>' + fmtV(mt.y) + '</b>'], ciRow(mt)] });
      } });
      // per dataset: thin teal CF curve, thin Text + Tags level, its crossover with Text + Tags where it is reached
      var obstacles = [];
      P.datasets.forEach(function (d, di) {
        var sel = focus === d.key, dim = !isAvg && !sel, k = dim ? 0.3 : 1, g = sel ? gFront : gBack;
        var cf = d.cf.map(function (p) { return [X(p.x), Y(p.y)]; }), tt = d.text_tags, tty = Y(tt.y), info = d.crossover_text_tags_info, cr = d.crossover_text_tags;
        var last = d.cf[d.cf.length - 1];
        obstacles.push(cf);
        var gt = S('g', null, g);
        if (sel && tt.lo != null) S('rect', { x: b.x, width: b.w, y: r2(Y(tt.hi)), height: r2(Math.max(1, Y(tt.lo) - Y(tt.hi))), fill: gU, 'fill-opacity': 0.14 }, gt);
        hline(gt, tty, { c: gU, lw: sel ? 2 : 1.1, a: C.fa(sel ? 0.95 : 0.5) * k, dd: 1 });
        F.anim(gt, 4, 'reveal', { x0: x0r, x1: b.x + b.w + 4, t0: 0.42 + 0.05 * di, t1: 0.9 + 0.03 * di });
        F.addTarget({ hx0: b.x, hx1: b.x + b.w, y: tty, pri: sel ? -4 : dim ? 6 : 2, sel: { panel: P.domain, dataset: d.key }, tip: function () {
          return tipHTML({ title: d.label + ' · Text + Tags', color: col.c, rows: [[mlab, '<b>' + fmtV(tt.y) + '</b>'], ciRow(tt), ['test users', tt.n_users != null ? fmtInt(tt.n_users) : null],
            ['Interactions reach it', TT.reached(info) && cr ? '≈ ' + fmtN(cr.x) + ' interactions' : 'no, up to ' + fmtN(last.x)]] });
        } });
        if (sel) { // its own Text level, thin, for reference
          var gtx = S('g', null, g);
          hline(gtx, Y(d.text.y), { c: col.t, lw: 1.1, a: 0.7 });
          F.anim(gtx, 1, 'reveal', { x0: x0r, x1: b.x + b.w + 4 });
        }
        var gc = S('g', null, g);
        if (sel && d.cf[0].lo != null) band(C, gc, d.cf.map(function (p) { return [X(p.x), Y(p.hi)]; }).concat(d.cf.slice().reverse().map(function (p) { return [X(p.x), Y(p.lo)]; })), { c: col.i, a: 0.16, clip: clip });
        line(C, gc, cf, { c: col.i, lw: sel ? 2.4 : 1.3, a: C.fa(sel ? 0.95 : 0.4) * k, clip: clip });
        dots(C, gc, cf, { s: sel ? 36 : 20, c: col.i, a: C.fa(sel ? 1 : 0.5) * k, ew: sel ? 0.9 : 0.5 });
        F.anim(gc, 2, 'reveal', { x0: x0r, x1: X(last.x) + 12, t0: di * 0.1, t1: 0.65 + di * 0.1 });
        F.addTarget({ curve: cf, pri: sel ? -3 : 1, sel: { panel: P.domain, dataset: d.key }, tip: function () {
          return tipHTML({ title: d.label, color: col.i, rows: [['Text + Tags', fmtV(tt.y)], ['Interactions reach it', TT.reached(info) && cr ? '<b>≈ ' + fmtN(cr.x) + '</b> interactions' : 'no, up to ' + fmtN(last.x)]] });
        } });
        d.cf.forEach(function (p) {
          F.addTarget({ x: X(p.x), y: Y(p.y), pri: sel ? -6 : dim ? 4 : 0, sel: { panel: P.domain, dataset: d.key },
            fx: function (h) { if (p.lo != null) whisker(C, h, X(p.x), Y(p.lo), Y(p.hi), { c: col.i, lw: 1.6, cap: C.pt(4) }); S('circle', { cx: X(p.x), cy: Y(p.y), r: C.pt(5), fill: col.i, stroke: C.edge, 'stroke-width': C.lw(1.2) }, h); },
            tip: function () {
              return tipHTML({ title: d.label + ' · Interactions', color: col.i, rows: [['train interactions', '<b>' + fmtInt(p.x) + '</b> (' + fmtN(p.x) + ')'], [mlab, '<b>' + fmtV(p.y) + '</b>'], ciRow(p),
                ['test users', p.n_users != null ? fmtInt(p.n_users) : null], ['CF config', cfgStr(p.config)]] });
            } });
        });
        if (TT.reached(info) && cr) {
          var sx = X(cr.x), sy = Y(cr.y), gs = S('g', null, sel ? gLab : g);
          star(C, gs, sx, sy, { s: sel ? 260 : 130, c: col.i, a: (sel ? 1 : 0.8) * k, ew: sel ? 1.4 : 0.8 });
          if (sel) TT.halo(T(gs, Math.min(sx + 7, b.x + b.w - tw('≈ ' + fmtN(cr.x), fsD, true, C.fam) - 3), sy - 7, '≈ ' + fmtN(cr.x), { fs: fsD, bold: 1, fill: col.i }));
          F.anim(gs, 4, 'pop', { cx: sx, cy: sy, t0: 0.85, t1: 1 });
          F.addTarget({ x: sx, y: sy, pri: -7, sel: { panel: P.domain, dataset: d.key }, tip: function () {
            return tipHTML({ title: d.label + ' · Interactions reach Text + Tags', color: col.i, rows: [['at', '<b>≈ ' + fmtInt(cr.x) + '</b> interactions (' + fmtN(cr.x) + ')'], [mlab, fmtV(cr.y)]] });
          } });
        }
      });
      // 2. the mean CF curve (thick teal), with its direct label
      var mcv = P.mean.cf.map(xy), mc = mcv.map(function (q) { return [X(q[0]), Y(q[1])]; }), mlast = mcv[mcv.length - 1], gm = S('g', null, gMean);
      line(C, gm, mc, { c: col.i, lw: 3.6, a: 0.95 * km, clip: clip });
      F.anim(gm, 2, 'reveal', { x0: x0r, x1: X(mlast[0]) + 6, t0: 0.2, t1: 1 });
      obstacles.push(mc);
      F.addTarget({ curve: mc, pri: isAvg ? 2 : 9, sel: { panel: P.domain, dataset: 'avg' }, tip: function (t) {
        var xv = clamp(X.inv(t.cx), mcv[0][0], mlast[0]);
        return tipHTML({ title: P.domain + ' average · Interactions', color: col.i, rows: [['train interactions', '≈ ' + fmtN(xv)], [mlab, '<b>' + fmtV(interpLog(mcv, xv)) + '</b>']] });
      } });
      var frac = /amazon/i.test(P.domain) ? 0.64 : 0.5, lx = mcv.map(function (q) { return Math.log10(q[0]); }), tgt = lx[0] + frac * (lx[lx.length - 1] - lx[0]), ii = 1;
      while (ii < lx.length - 2 && lx[ii] < tgt) ii++;
      var a0 = mc[ii - 1], a1 = mc[ii + 1], ang = Math.atan2(-(a1[1] - a0[1]), a1[0] - a0[0]), dd = C.pt(9);
      var il = TT.halo(T(gLab, mc[ii][0] + dd * Math.sin(ang), mc[ii][1] + dd * Math.cos(ang) + fsD * 0.2, 'Interactions', { fs: fsD, bold: 1, fill: col.i, anchor: 'middle', base: 'central', rot: -ang * 180 / Math.PI, op: isAvg ? 1 : 0.35 }));
      F.anim(il, 2, 'fade', { t0: 0.75, t1: 1 });
      // 3. where Interactions reach Text (the paper's crossover), kept as a small reference
      // (only where it is reached within the available sizes: a projected crossover is never drawn)
      var mcr = P.mean.crossover;
      if (mcr && mcr.kind !== 'extrapolated' && mcr.x <= mlast[0] * 1.0001) {
        var g3 = S('g', null, gMean), bx = X(mcr.x), by = Y(mcr.y);
        star(C, g3, bx, by, { s: 170, c: col.i, a: 0.75 * km, ew: 1 });
        var lab3 = '≈ ' + fmtN(mcr.x), lw3 = tw(lab3, C.fs(11.5), true, C.fam);
        TT.halo(T(g3, Math.max(b.x + 2, Math.min(bx + 6, b.x + b.w - lw3 - 3)), by + C.fs(11.5) + 4, lab3, { fs: C.fs(11.5), bold: 1, fill: col.i, op: 0.85 * km }));
        F.anim(g3, 3, 'pop', { cx: bx, cy: by, t0: 0, t1: 0.8 });
        F.addTarget({ x: bx, y: by, pri: -2, sel: { panel: P.domain, dataset: 'avg' }, tip: function () {
          return tipHTML({ title: P.domain + ' average · Interactions reach Text', color: col.i, rows: [['at', '<b>≈ ' + fmtInt(mcr.x) + '</b> interactions (' + fmtN(mcr.x) + ')']] });
        } });
      }
      // 4. after a pause: the Text + Tags level (domain mean), thick gradient dash-dot, with its label
      var mtt = P.mean.text_tags, mty = Y(mtt.y), g4 = S('g', null, gMean);
      hline(g4, mty, { c: gU, lw: 2.8, a: 0.95 * km, dd: 1 });
      F.anim(g4, 4, 'reveal', { x0: x0r, x1: b.x + b.w + 4, t0: 0.38, t1: 0.9 });
      var t4 = TT.halo(T(gLab, b.x + 0.012 * b.w, mty - 6, 'Text + Tags', { fs: fsD, bold: 1, fill: TT.grad(F, C.id + 'tl' + pi, col), op: isAvg ? 1 : 0.35 }));
      F.anim(t4, 4, 'fade', { t0: 0.7, t1: 1 });
      var minfo = P.mean.crossover_text_tags_info;
      F.addTarget({ hx0: b.x, hx1: b.x + b.w, y: mty, pri: isAvg ? 1 : 8, sel: { panel: P.domain, dataset: 'avg' }, tip: function () {
        return tipHTML({ title: P.domain + ' average · Text + Tags', color: col.c, rows: [[mlab, '<b>' + fmtV(mtt.y) + '</b>'], ciRow(mtt),
          ['Interactions reach it', TT.reached(minfo) && P.mean.crossover_text_tags ? '≈ ' + fmtN(P.mean.crossover_text_tags.x) : 'no, up to ' + fmtN(mlast[0])]] });
      } });
      root.appendChild(gLab);
      if (pi === 0) {
        var sm = (D.summary_text_tags || {})[mk];
        if (sm) F.svg.setAttribute('aria-label', 'On ' + mlab + ', collaborative filtering stays below the Text + Tags ensemble at every available training size on ' +
          (sm.below === sm.total ? 'all ' + sm.total : sm.below + ' of ' + sm.total) + ' datasets and on both domain averages.');
      }
    }
  });

  // Use Fig. 4's axes, dataset colours and legend for the paired comparison.
  RENDER.fig4tt = Object.assign(Object.create(RENDER.fig4), {
    compare: function (P) {
      var domains = P.domains.map(function (domain) {
        var datasets = domain.datasets.map(function (s) {
          return Object.assign({}, s, {
            points: s.points_text_tags,
            crossover: TT.reached(s.crossover_text_tags_info) ? s.crossover_text_tags : null
          });
        });
        var mean = domain.mean_text_tags;
        return Object.assign({}, domain, { datasets: datasets, mean: {
          curve: mean.curve, crossover: TT.reached(mean.crossover_info) ? mean.crossover : null
        } });
      });
      return Object.assign({}, P, { domains: domains });
    }
  });

  RENDER.table1 = {
    steps: 1, dur: [900],
    controls: function (F) {
      var D = F.data, cur = F.state.metric || 'all';
      return { groups: [{ label: 'Metric', tab: true, items: [{ label: 'All', value: 'all', on: cur === 'all' }].concat(D.metrics.map(function (m) { return { label: m.short, title: m.label, value: m.key, on: cur === m.key }; })), onpick: function (v) { F.setMetric(v); } }] };
    },
    draw: function (F, C) {
      var D = F.data, cur = F.state.metric || 'all', ms = D.metrics.filter(function (m) { return cur === 'all' || m.key === cur; }), ds = {};
      D.datasets.forEach(function (d) { ds[d.key] = d; });
      var rows = {}; D.rows.forEach(function (r) { rows[r.key] = r; });
      var wrap = H('div', 'pf-tablewrap', F.stage), t = H('table', 'pf-table', wrap), html = '';
      t.setAttribute('aria-label', (D.paper_ref || 'Table 1') + ': ' + (D.title || ''));
      D.layout.blocks.forEach(function (blk, bi) {
        html += '<thead><tr class="' + (bi ? 'pf-rule-mid' : 'pf-rule-top') + '"><th class="pf-l" colspan="2" rowspan="2" style="vertical-align:middle;font-weight:400">' + esc(D.layout.header_left || '') + '</th>';
        blk.forEach(function (k) { html += '<th colspan="' + ms.length + '" class="pf-cmid">' + esc(ds[k].short || ds[k].label) + '</th>'; });
        html += '</tr><tr>';
        blk.forEach(function () { ms.forEach(function (m) { html += '<th style="font-weight:400">' + esc(m.short) + '</th>'; }); });
        html += '</tr></thead><tbody>';
        D.row_groups.forEach(function (g, gi) {
          g.rows.forEach(function (rk, ri) {
            var r = rows[rk];
            html += '<tr class="' + (ri === 0 ? (gi === 0 ? 'pf-rule-mid' : 'pf-gap') : '') + '" data-row="' + rk + '"><td class="pf-l">' + (ri === 0 ? esc(g.label) : '') + '</td><td class="pf-l"><i>' + esc(r.variant || '') + '</i></td>';
            blk.forEach(function (k) {
              ms.forEach(function (m) {
                var c = ((r.cells || {})[k] || {})[m.key] || {};
                html += '<td class="' + (c.bold ? 'pf-b ' : '') + (c.underline ? 'pf-u' : '') + '" data-ds="' + k + '" data-m="' + m.key + '" tabindex="-1">' + (c.v == null ? '–' : (+c.v).toFixed(D.layout.decimals || 3)) + '</td>';
              });
            });
            html += '</tr>';
          });
        });
        html += '</tbody>';
      });
      t.innerHTML = html;
      t.querySelector('tbody:last-of-type tr:last-child').classList.add('pf-rule-bot');
      [].forEach.call(t.querySelectorAll('tr.pf-gap td'), function (td) { td.style.paddingTop = '7px'; });
      // fade-in build
      F.anim(t, 1, 'fade');
      // hover: cell tooltip
      var self = F;
      t.onmouseover = function (e) {
        var td = e.target.closest('td[data-ds]'); if (!td) { hideTip(); return; }
        var r = rows[td.parentNode.getAttribute('data-row')], m = D.metrics.filter(function (q) { return q.key === td.getAttribute('data-m'); })[0], d = ds[td.getAttribute('data-ds')], c = r.cells[d.key][m.key];
        var col = [].filter.call(t.querySelectorAll('td[data-ds="' + d.key + '"][data-m="' + m.key + '"]'), function () { return true; });
        [].forEach.call(t.querySelectorAll('td.pf-hl'), function (x) { x.classList.remove('pf-hl'); });
        col.forEach(function (x) { x.classList.add('pf-hl'); });
        var bb = td.getBoundingClientRect();
        showTip(tipHTML({ title: d.label + ' · ' + m.label, rows: [['model', esc(r.group + (r.variant ? ', ' + r.variant : ''))], ['test mean', '<b>' + fmtV(c.v) + '</b>'], ['best or tied', c.bold ? 'yes (bold)' : 'no']], note: 'Bold: best per dataset and metric, plus models tied with it (paired Wilcoxon, p > 0.05).' }), bb.left + bb.width / 2, bb.top, C.dark);
      };
      t.onmouseleave = function () { hideTip(); [].forEach.call(t.querySelectorAll('td.pf-hl'), function (x) { x.classList.remove('pf-hl'); }); };
      return { h: 0, html: true };
    }
  };

  /* =====================================================================
   * leaderboard: TextPrefBench at a glance. One bar per LLM in its maker's colour, striped grey bars for baselines,
   * 95% whiskers, the score on top, logo and name below. opts.compact (data-compact): a shorter version.
   * ===================================================================== */
  function lbDate(iso) { var d = iso.split('-'); return +d[2] + ' ' + 'Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec'.split(' ')[d[1] - 1] + ' ' + d[0]; }
  function lbPm(s) { return s && s.ci95 ? ' ± ' + fmtV((s.ci95[1] - s.ci95[0]) / 2) : ''; }
  function usd(v) { return v == null ? '–' : '$' + (v >= 100 ? fmtInt(v) : v >= 0.1 || v === 0 ? v.toFixed(2) : String(+v.toPrecision(2))); }
  function lbTone(h) { // maker colours on a dark ground: a little lighter, the same hue
    return rgb2hex(hex2rgb(h).map(function (v) { return v + (1 - v) * 0.2; }));
  }
  function lbIcon(m, dark) { return W.ModelLogos ? W.ModelLogos.icon(m, dark ? lbTone : null) : ''; }
  function lbSplit(name, max, fs, C) { // wrap a name into lines no wider than max; null when a word does not fit
    var lines = [], cur = '';
    name.split(' ').forEach(function (w) {
      var next = cur ? cur + ' ' + w : w;
      if (cur && tw(next, fs, false, C.fam) > max) { lines.push(cur); cur = w; } else cur = next;
    });
    lines.push(cur);
    return lines.length < 4 && lines.every(function (l) { return tw(l, fs, false, C.fam) <= max; }) ? lines : null;
  }
  RENDER.leaderboard = {
    steps: 1, dur: [1000], quick: [1000], replayScale: 2.2,
    // a method's hover card; also used by the table on benchmark.html
    card: function (D, m) { // the tooltip is always dark; a missing field gets no line
      var size = m.params_b && [m.params_b + 'B', m.active_b && m.active_b + 'B active'].filter(Boolean).join(', ');
      var rows = [['Released', m.released && lbDate(m.released)], ['Parameters', size], ['Precision', m.precision], ['Reasoning', m.reasoning]]
        .map(function (r) { return [r[0], r[1] && esc(r[1])]; });
      rows = rows.concat(D.metrics.map(function (k) { var s = m.scores[k.key].overall; return [k.label, '<b>' + fmtV(s.mean) + '</b>' + lbPm(s)]; }));
      if (m.cost) rows.push(['Cost', usd(m.cost.per_thousand_usd) + ' per 1,000 recommendations']);
      return '<div class="pf-lbcard">' + (m.hf_id ? '<div class="pf-hf">' + esc(m.hf_id) + '</div>' : '') +
        '<div class="pf-th"><svg viewBox="0 0 24 24" aria-hidden="true">' + lbIcon(m, true) + '</svg><span>' + esc(m.name) +
        (m.kind === 'llm' && W.ModelLogos ? ' <small>' + esc(W.ModelLogos.maker(m.maker).name) + '</small>' : '') + '</span></div>' +
        (m.description ? '<p>' + esc(m.description) + '</p>' : '') +
        tipHTML({ rows: rows, note: m.subsample && 'Evaluated on a ' + Math.round(m.subsample * 100) + '% random subsample of users.' }) + '</div>';
    },
    draw: function (F, C, svg) {
      var D = F.data, cp = !!F.o.compact, W_ = C.W, key = 'ndcg10', narrow = W_ < 620;
      var L = D.methods.slice().sort(function (a, b) { return b.scores[key].overall.mean - a.scores[key].overall.mean; });
      C.setScale(1, 9);
      var n = L.length, step = Math.min(W_ / n, cp ? 112 : 138), bw = Math.min(step * 0.6, cp ? 54 : 66), left = (W_ - step * n) / 2;
      var fsV = clamp(bw * 0.3, 9, cp ? 14.5 : 17), fsN = clamp(step * 0.12, 11, cp ? 12.5 : 13.5), ic = clamp(bw * 0.5, 14, cp ? 22 : 26);
      var labs = L.map(function (m) { return lbSplit(m.name, step - 6, fsN, C); }), slant = labs.some(function (l) { return !l; });
      if (slant) { // many bars: steep names, with room at the left for the first ones
        fsN = 11.5;
        var cut = Math.max.apply(0, L.map(function (m, i) { return tw(m.name, fsN, false, C.fam) * 0.5 + 6 - step * (i + 0.5); }));
        if (cut > 0) { step = (W_ - cut) / n; left = cut; bw = step * 0.66; ic = clamp(step - 5, 12, 26); }
      }
      while (fsV > 10 && tw('0.000', fsV, true, C.fam) > step - 2) fsV -= 0.5;
      var stand = tw('0.000', fsV, true, C.fam) > step - 2, vh = stand ? tw('0.000', fsV, true, C.fam) : fsV;   // scores stand upright when they do not fit
      var top = vh + 12, h = cp ? 120 : narrow ? 130 : 160, base = top + h;
      var ymax = Math.max.apply(0, L.map(function (m) { var s = m.scores[key].overall; return s.ci95 ? s.ci95[1] : s.mean; }));
      var Y = scale(false, [0, ymax], base, top), root = S('g', null, svg);
      var nameH = slant ? Math.max.apply(0, L.map(function (m) { return tw(m.name, fsN, false, C.fam); })) * 0.87 + fsN : Math.max.apply(0, labs.map(function (l) { return l.length; })) * fsN * 1.25;
      var bottom = base + 12 + ic + 8 + nameH + 4;
      // baselines: grey with stripes, so they differ from the models without colour
      var pid = C.id + 'stripe', pat = S('pattern', { id: pid, width: 7, height: 7, patternUnits: 'userSpaceOnUse', patternTransform: 'rotate(45)' }, F.defs);
      S('rect', { width: 7, height: 7, fill: C.dark ? '#2b3641' : '#d6d6ce' }, pat);
      S('rect', { width: 2.6, height: 7, fill: C.dark ? '#4b5965' : '#b3b4ae' }, pat);
      S('line', { x1: r2(left), x2: r2(left + step * n), y1: r2(base), y2: r2(base), stroke: 'var(--pf-frame)', 'stroke-width': 1 }, root);
      L.forEach(function (m, i) {
        var s = m.scores[key].overall, cx = left + step * (i + 0.5), x = cx - bw / 2, y = Y(s.mean), llm = m.kind === 'llm';
        var mk = llm && W.ModelLogos ? W.ModelLogos.maker(m.maker) : null, col = mk ? mk.color : '#6B5B95', fill = llm ? (C.dark ? lbTone(col) : col) : 'url(#' + pid + ')';
        var t0 = n > 1 ? 0.4 * i / (n - 1) : 0, rr = Math.min(4, bw / 5), bar = 'M' + r2(x) + ' ' + r2(base) + 'V' + r2(y + rr) + 'q0 ' + -rr + ' ' + rr + ' ' + -rr + 'H' + r2(x + bw - rr) + 'q' + rr + ' 0 ' + rr + ' ' + rr + 'V' + r2(base) + 'Z';
        F.anim(S('path', { d: bar, fill: fill }, root), 1, 'grow', { base: base, t0: t0, t1: t0 + 0.5 });
        var ga = F.anims.length - 1, hi = s.ci95 ? Y(s.ci95[1]) : y, over = S('g', null, root);
        if (s.ci95) {
          whisker(C, over, cx, hi, Y(s.ci95[0]), { c: 'var(--pf-bg)', lw: 4, cap: Math.min(6, bw * 0.16) });
          whisker(C, over, cx, hi, Y(s.ci95[0]), { c: 'var(--pf-ink)', lw: 1.5, cap: Math.min(6, bw * 0.16) });
        }
        var vt = stand ? T(over, cx + fsV * 0.36, hi - 6, fmtV(s.mean), { fs: fsV, bold: 1, rot: -90, cls: llm ? 'pf-ink' : 'pf-mute' })
          : T(over, cx, hi - 7, fmtV(s.mean), { fs: fsV, bold: 1, anchor: 'middle', cls: llm ? 'pf-ink' : 'pf-mute' });
        F.anim(over, 1, 'fade', { t0: t0 + 0.4, t1: t0 + 0.6 });
        vt.setAttribute('style', 'font-variant-numeric:tabular-nums');
        // logo and name
        var il = mk && mk.wide ? Math.max(ic, Math.min(ic * 1.7, step - 8)) : ic;
        var g = S('g', { 'class': llm ? 'pf-ink' : 'pf-mute', transform: 'translate(' + r2(cx - il / 2) + ' ' + r2(base + 12 + (ic - il) / 2) + ') scale(' + r2(il / 24) + ')', style: 'color:var(' + (llm ? '--pf-ink' : '--pf-mute') + ')' }, root);
        g.innerHTML = lbIcon(m, C.dark);
        var ny = base + 12 + ic + 8 + fsN * 0.8;
        if (slant) T(root, cx + 4, ny - 2, m.name, { fs: fsN, anchor: 'end', rot: -60, cls: llm ? 'pf-ink' : 'pf-mute' });
        else labs[i].forEach(function (l, k) { T(root, cx, ny + k * fsN * 1.25, l, { fs: fsN, anchor: 'middle', cls: llm ? 'pf-ink' : 'pf-mute' }); });
        F.addTarget({ a: F.anims[ga], rx0: cx - step / 2, rx1: cx + step / 2, ry0: hi - vh - 8, ry1: bottom, x: cx, y: hi - vh - 4, below: bottom,
          fx: function (o) { S('path', { d: bar, fill: 'none', stroke: 'var(--pf-ink)', 'stroke-width': 1.5 }, o); },
          tip: function () { return RENDER.leaderboard.card(D, m); } });
      });
      F.stage.setAttribute('aria-label', 'Bar chart of mean NDCG@10 over six datasets. ' + L.map(function (m) { var by = W.ModelLogos && W.ModelLogos.label(m); return m.name + (by ? ' by ' + by : '') + ' ' + fmtV(m.scores[key].overall.mean); }).join(', ') + '. Use the arrow keys for details.');
      return { h: bottom };
    }
  };

  /* ---------- public API ---------- */
  function render(el, id, opts) {
    if (typeof el === 'string') el = DOC.querySelector(el);
    if (el.__pf) el.__pf.destroy();
    // figures whose data ships in a separate pack (fig1tt: data/paperfigs-data-tt.js) fail quietly without it:
    // no error, the mount keeps its fallback content and gets data-paperfig-error="no data"
    var R = RENDER[id];
    if (R && R.optional && !(opts && opts.data) && !(W.PAPERFIGS_DATA || {})[R.dataId || id]) { el.setAttribute('data-paperfig-error', 'no data'); return null; }
    var f = new Fig(el, id, opts);
    el.__pf = f;
    return f;
  }
  function autoMount(scope) {
    var out = [];
    (scope || DOC).querySelectorAll('[data-paperfig]').forEach(function (el) {
      if (el.__pf) return;
      var d = el.dataset, o = {};
      if (d.animate) o.animate = d.animate;
      if (d.controls) o.controls = d.controls !== 'false';
      if (d.metric) o.metric = d.metric;
      if (d.layout) o.layout = d.layout;
      if (d.panel || d.dataset) o.select = { panel: d.panel, dataset: d.dataset };
      if (d.highlight) o.select = Object.assign(o.select || {}, { highlight: d.highlight });
      if ('dataLink' in d) o.dataLink = d.dataLink === 'null' || d.dataLink === '' ? null : d.dataLink;
      if (d.caption === 'false') o.caption = false;
      if ('href' in d) o.href = d.href || null;
      if (d.ensemble === 'false') o.ensemble = false;
      if (d.ground) o.ground = d.ground;
      if ('compact' in d) o.compact = d.compact !== 'false';
      if (d.note != null) o.note = d.note === 'false' ? false : d.note;
      if (d.footer === 'false') o.footer = false;
      if (d.labels) o.labels = d.labels.split(',').map(function (x) { return x.trim(); });
      try { var f = render(el, d.paperfig, o); if (f) out.push(f); } catch (e) { if (W.console) console.warn(e); }
    });
    return out;
  }
  function redrawAll() { all.forEach(function (f) { f.draw(); }); }
  if (W.MutationObserver) new MutationObserver(redrawAll).observe(DOC.documentElement, { attributes: true, attributeFilter: ['data-theme', 'data-pf-theme'], subtree: false });
  if (CS.addEventListener) CS.addEventListener('change', redrawAll);
  if (DOC.fonts && DOC.fonts.ready) DOC.fonts.ready.then(redrawAll);
  if (DOC.fonts && DOC.fonts.addEventListener) DOC.fonts.addEventListener('loadingdone', redrawAll);

  function config(o) {
    if (o && o.theme) { CFG.theme = o.theme === 'auto' ? 'auto' : 'light'; redrawAll(); }
    if (o && o.buildScale > 0) CFG.build = +o.buildScale;
    return { theme: CFG.theme, buildScale: CFG.build };
  }
  W.PaperFigs = { render: render, autoMount: autoMount, redrawAll: redrawAll, config: config, figures: function () { return Object.keys(RENDER); },
    version: '0.9.0', _util: { esc: esc, fmtN: fmtN, lift: lift, tickFmt: tickFmt, fmtV: fmtV, usd: usd, tone: lbTone, showTip: showTip, hideTip: hideTip }, _R: RENDER };
})(window);
