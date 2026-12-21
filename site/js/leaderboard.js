/* TextPrefBench table (benchmark.html): built from data/leaderboard.json, like the chart above it. */
(function () {
  'use strict';
  var D = document, box = D.querySelector('[data-leaderboard]'), PF = window.PaperFigs, data = (window.PAPERFIGS_DATA || {}).leaderboard;
  if (!box || !PF || !data) return;
  var U = PF._util, card = PF._R.leaderboard.card, HEAD = 'ndcg10', TOP = 10; // how many ranked models are listed before the button below the table
  var state = { view: 'overall', metric: HEAD, sort: 'ndcg10', desc: true, all: false };
  function open(m) { return !!m.hf_id; } // only open-weight models are ranked; proprietary ones and baselines are listed without a rank
  var models = data.methods.filter(open).sort(by(HEAD, true));

  function el(tag, cls, parent, text) {
    var e = D.createElement(tag);
    if (cls) e.className = cls;
    if (text != null) e.textContent = text;
    if (parent) parent.appendChild(e);
    return e;
  }
  function value(m, col) { // a column is a metric, a dataset or the cost
    if (col === 'cost') return m.cost ? m.cost.per_thousand_usd : null;
    if (state.view === 'datasets') return m.scores[state.metric].datasets[col].mean;
    return m.scores[col].overall.mean;
  }
  function by(col, desc) { // methods without a value go last in both directions
    return function (a, b) {
      var x = value(a, col), y = value(b, col);
      if (x == null || y == null) return (x == null) - (y == null);
      return desc ? y - x : x - y;
    };
  }
  function score(td, s) {
    el('b', '', td, U.fmtV(s.mean));
    if (s.ci95) el('span', 'pm', td, ' ± ' + U.fmtV((s.ci95[1] - s.ci95[0]) / 2));
  }
  function tipOn(e, html) { // hover, keyboard focus and tap
    function show() { var r = e.getBoundingClientRect(); U.showTip(html(), r.left + Math.min(r.width, 60), r.top, true, r.bottom); }
    e.addEventListener('pointerenter', function (ev) { if (ev.pointerType !== 'touch') show(); });
    e.addEventListener('pointerleave', U.hideTip);
    e.addEventListener('focus', show);
    e.addEventListener('blur', U.hideTip);
    e.addEventListener('click', show);
    e.addEventListener('keydown', function (ev) { if (ev.key === 'Escape') U.hideTip(); });
  }
  function costTip(m) {
    var c = m.cost, note = U.esc(m.cost_note || '');
    if (!c) return note;
    return '<b>' + U.usd(c.per_thousand_usd) + '</b> per 1,000 recommendations' +
      (c.off_peak_per_thousand_usd ? '<br><b>' + U.usd(c.off_peak_per_thousand_usd) + '</b> off-peak' : '') +
      '<br><b>' + U.usd(c.benchmark_usd) + '</b> for the full benchmark' + (m.subsample ? ' (extrapolated)' : '') +
      '<div class="pf-note">' + note + ' Retries and reasoning count. No discount for cached input.</div>';
  }

  function tabs(label, items, pick) {
    var list = el('div', 'qtabs'), buttons = items.map(function (it) {
      var b = el('button', '', list, it.label);
      b.type = 'button';
      b.addEventListener('click', function () { pick(it.key); });
      return b;
    });
    list.setAttribute('role', 'group');
    list.setAttribute('aria-label', label);
    list.mark = function (key) { items.forEach(function (it, i) { buttons[i].setAttribute('aria-pressed', it.key === key ? 'true' : 'false'); }); };
    return list;
  }

  function columns() {
    if (state.view === 'datasets') return data.datasets.map(function (d) { return { key: d.key, label: d.label }; });
    return data.metrics.map(function (m) { return { key: m.key, label: m.label }; }).concat({ key: 'cost', label: 'Cost', unit: 'per 1,000' });
  }
  function head() {
    thead.textContent = '';
    var tr = el('tr', '', thead), r = el('th', 'lb-rank', tr);
    r.scope = 'col';
    el('span', 'sr', r, 'Rank among open-weight models by overall NDCG@10');
    el('th', 'lb-m', tr, 'Model').scope = 'col';
    columns().forEach(function (c) {
      var th = el('th', 'lb-' + c.key, tr), b = el('button', 'sort', th);
      th.scope = 'col'; th.dataset.col = c.key;
      b.type = 'button';
      var lab = el('span', '', b, c.label);
      if (c.unit) el('small', '', lab, c.unit);
      el('span', 'arrow', b).setAttribute('aria-hidden', 'true');
      b.addEventListener('click', function () {
        state.desc = state.sort === c.key ? !state.desc : c.key !== 'cost';
        state.sort = c.key;
        body();
      });
      if (c.key === 'cost') tipOn(b, function () {
        return 'Estimated cost of 1,000 recommendations<div class="pf-note">One recommendation is one scored user–item pair. The full benchmark has ' + data.n_pairs.toLocaleString('en') + '.</div>';
      });
    });
  }
  function body() {
    tbody.textContent = '';
    thead.querySelectorAll('[data-col]').forEach(function (th) {
      var on = th.dataset.col === state.sort;
      if (on) th.setAttribute('aria-sort', state.desc ? 'descending' : 'ascending'); else th.removeAttribute('aria-sort');
      th.querySelector('.arrow').textContent = on ? (state.desc ? '↓' : '↑') : '↕';
    });
    var all = state.view === 'datasets';
    data.methods.filter(function (m) { return state.all || models.indexOf(m) < TOP; }).sort(by(state.sort, state.desc)) // -1: not ranked
      .forEach(function (m) {
      var tr = el('tr', m.kind === 'llm' ? 'is-llm' : 'is-base', tbody), rank = models.indexOf(m);
      el('td', 'lb-rank', tr, rank < 0 ? '' : rank + 1);
      var th = el('th', 'lb-m', tr), b = el('button', 'lb-name', th);
      th.scope = 'row'; b.type = 'button';
      var maker = window.ModelLogos.label(m);
      var wide = m.kind === 'llm' && window.ModelLogos.maker(m.maker).wide;
      b.innerHTML = '<svg ' + (wide ? 'class="wide" viewBox="0 7 24 10" ' : 'viewBox="0 0 24 24" ') + (maker ? 'role="img" aria-label="' + U.esc(maker) + '"' : 'aria-hidden="true"') + '>' + window.ModelLogos.icon(m, dark() ? U.tone : null) + '</svg>';
      var name = el('span', '', b, m.name);
      if (m.params_b) el('small', '', name, ' ' + m.params_b + 'B');
      else if (m.kind === 'llm' && !open(m)) el('small', '', name, ' proprietary');
      tipOn(b, function () { return card(data, m); });
      columns().forEach(function (c) {
        var td = el('td', 'lb-' + c.key, tr);
        if (c.key === 'cost') {
          if (!m.cost && !m.cost_note) { td.textContent = m.kind === 'llm' ? '–' : ''; return; }
          var cb = el('button', 'lb-cost-b', td, m.cost ? U.usd(m.cost.per_thousand_usd) : '–');
          cb.type = 'button';
          cb.setAttribute('aria-label', costTip(m).replace(/<br>|<div[^>]*>/g, '. ').replace(/<[^>]+>/g, ''));
          tipOn(cb, function () { return costTip(m); });
          return;
        }
        var s = all ? m.scores[state.metric].datasets[c.key] : m.scores[c.key].overall;
        score(td, s);
      });
    });
  }
  function dark() { return D.documentElement.getAttribute('data-theme') === 'dark'; }
  function draw() {
    table.className = 'ref lb-table lb-' + state.view;
    caption.textContent = state.view === 'overall' ? 'Mean scores over six datasets' : data.metrics.filter(function (m) { return m.key === state.metric; })[0].label + ' on each dataset';
    metricTabs.hidden = state.view === 'overall';
    scope.hidden = state.view !== 'overall';
    viewTabs.mark(state.view); metricTabs.mark(state.metric);
    head(); body();
  }
  function setView(v) {
    if (v === state.view) return;
    state.view = v; state.desc = true;
    state.sort = v === 'overall' ? HEAD : data.datasets[0].key;
    draw();
  }

  box.textContent = '';
  var bar = el('div', 'lb-tabs', box);
  var scope = el('p', 'lb-scope', bar, 'Ranking state-of-the-art open-weight models above 90B');
  var viewTabs = bar.appendChild(tabs('View', [{ key: 'overall', label: 'Overall' }, { key: 'datasets', label: 'By dataset' }], setView));
  var metricTabs = bar.appendChild(tabs('Metric', data.metrics, function (k) { state.metric = k; draw(); }));
  var wrap = el('div', 'tablewrap', box), table = el('table', '', wrap), caption = el('caption', 'sr', table), thead = el('thead', '', table), tbody = el('tbody', '', table);
  draw();
  if (models.length > TOP) {
    var more = el('button', 'lb-more', box), label = function () {
      more.textContent = state.all ? 'Show only the top ' + TOP : 'Show ' + (models.length - TOP) + ' more model' + (models.length > TOP + 1 ? 's' : '');
      more.setAttribute('aria-expanded', state.all);
    };
    more.type = 'button';
    more.addEventListener('click', function () { state.all = !state.all; label(); body(); });
    label();
  }
  var notes = [];
  data.methods.forEach(function (m) { var note = m.footnote; if (note && notes.indexOf(note) < 0) notes.push(note); });
  var run = D.querySelector('[data-run-notes]');
  if (run) run.textContent = notes.join(' ');

  // how similarly the datasets order the language models; updates as models are added
  var agree = D.querySelector('[data-agreement]');
  if (agree) {
    var pairs = data.agreement_llms.within.concat(data.agreement_llms.across);
    agree.textContent = 'Rank correlation of the language models between datasets: ' + Math.min.apply(0, pairs).toFixed(2) + ' to ' + Math.max.apply(0, pairs).toFixed(2) + '.';
  }

  // the dataset card links to #reference: the per-dataset scores
  function hash() { if (location.hash === '#reference') setView('datasets'); }
  window.addEventListener('hashchange', hash);
  hash();
  new MutationObserver(draw).observe(D.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
})();
