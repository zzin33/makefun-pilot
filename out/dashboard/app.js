// Token Radar's plain dashboard, radar-4. It reads window.RADAR (written beside dashboard/
// by main.ts) and renders the ranked board, a filterable table, a per-protocol detail
// drawer with the model's own inputs and the protocol's farm plan, plus the methodology
// and validation panel and a model sandbox. No network: every byte it shows is in data.js.
(function () {
  'use strict';

  var DATA = window.RADAR;
  if (!DATA) return;
  var app = document.getElementById('board');
  var state = { q: '', category: 'all', tab: 'pre-token', sort: 'implied', dir: -1, selected: null, growthWeight: null, sizeScale: 1 };

  var usd = new Intl.NumberFormat('en-US', { style: 'currency', currency: 'USD', maximumFractionDigits: 0 });
  function fmtUsd(n) {
    if (n === null || n === undefined || !isFinite(n)) return 'n/a';
    if (Math.abs(n) >= 1e9) return '$' + (n / 1e9).toFixed(2) + 'B';
    if (Math.abs(n) >= 1e6) return '$' + (n / 1e6).toFixed(1) + 'M';
    if (Math.abs(n) >= 1e3) return '$' + Math.round(n / 1e3) + 'K';
    return usd.format(n);
  }
  function fmtPct(n) {
    if (n === null || n === undefined || !isFinite(n)) return 'n/a';
    return (n > 0 ? '+' : '') + n.toFixed(2) + '%';
  }
  function fmtAge(days) {
    if (days === null || days === undefined) return 'unknown';
    if (days >= 365) return (days / 365).toFixed(1) + 'y';
    return Math.max(0, Math.round(days)) + 'd';
  }
  function fmtProb(p) {
    if (p === null || p === undefined || !isFinite(p)) return 'n/a';
    return Math.round(p * 100) + '%';
  }

  // The model in one function, radar-4: peer launch odds (logistic, fitted on the snapshot)
  // times the size curve (piecewise-linear over the tokenized peers' median mcap/TVL) times
  // a gentle growth multiplier. The odds add five chain-presence dummies and log10 TVL per
  // chain to radar-3's features. The page recomputes a row from the snapshot figures and
  // checks the number board.json carries, so the page's code and the board's data are
  // visibly the same arithmetic. The sandbox scales the growth weight and the size curve.
  function sigmoid(x) { return 1 / (1 + Math.exp(-Math.max(-30, Math.min(30, x)))); }
  function clamp(v, lo, hi) { return Math.min(hi, Math.max(lo, v)); }
  function sizeMultiple(tvl) {
    var knots = DATA.model.size_knots;
    if (!knots || !knots.length) return 0.25;
    var x = Math.log10(Math.max(1, tvl));
    if (x <= knots[0][0]) return clamp(knots[0][1], 0.01, 1);
    for (var i = 1; i < knots.length; i++) {
      if (x <= knots[i][0]) {
        var t = (x - knots[i - 1][0]) / (knots[i][0] - knots[i - 1][0]);
        return clamp(knots[i - 1][1] + t * (knots[i][1] - knots[i - 1][1]), 0.01, 1);
      }
    }
    return clamp(knots[knots.length - 1][1], 0.01, 1);
  }
  function launchOdds(row) {
    var b = DATA.model.logistic;
    var age = row.age_days === null || row.age_days === undefined ? 730 : row.age_days;
    var off = (DATA.model.category_offsets && DATA.model.category_offsets[row.category || 'null']) || 0;
    var logTvl = Math.log10(row.tvl_usd) - 8;
    var ageYears = age / 365;
    var change = clamp(row.change_7d === null || row.change_7d === undefined ? 0 : row.change_7d, -30, 30) / 100;
    var xb = b.intercept
      + b.log_tvl * logTvl
      + b.age_years * ageYears
      + b.chains * (row.chains ? row.chains.length : 0)
      + b.category_offset * off
      + b.age_unknown * (row.age_days === null || row.age_days === undefined ? 1 : 0)
      + b.change_7d * change
      + b.log_tvl_x_age * logTvl * ageYears
      + b.has_ethereum * (row.chains && row.chains.indexOf('Ethereum') >= 0 ? 1 : 0)
      + b.has_solana * (row.chains && row.chains.indexOf('Solana') >= 0 ? 1 : 0)
      + b.has_base * (row.chains && row.chains.indexOf('Base') >= 0 ? 1 : 0)
      + b.has_monad * (row.chains && row.chains.indexOf('Monad') >= 0 ? 1 : 0)
      + b.has_arbitrum * (row.chains && row.chains.indexOf('Arbitrum') >= 0 ? 1 : 0)
      + b.tvl_per_chain * (logTvl - Math.log10(Math.max(1, row.chains ? row.chains.length : 1)));
    var cal = DATA.model.calibration || { slope: 1, intercept: 0 };
    return sigmoid(cal.slope * xb + cal.intercept);
  }
  function growthOf(row, weight) {
    var g = DATA.model.growth;
    var pct = clamp(row.change_7d === null || row.change_7d === undefined ? 0 : row.change_7d, g.floor, g.cap);
    return { pct: pct, mult: 1 + (pct / 100) * weight };
  }
  function scoredRow(row) {
    var weight = state.growthWeight === null ? DATA.model.growth.weight : state.growthWeight;
    var p = launchOdds(row);
    var size = sizeMultiple(row.tvl_usd) * state.sizeScale;
    var gr = growthOf(row, weight);
    var implied = Math.max(1, Math.round(p * row.tvl_usd * clamp(size, 0.01, 1) * gr.mult));
    return { p: p, size: size, growthMult: gr.mult, growthPct: gr.pct, implied: implied };
  }
  function sandboxActive() {
    return state.growthWeight !== null || state.sizeScale !== 1;
  }

  function el(tag, attrs) {
    var node = document.createElement(tag);
    if (attrs) {
      Object.keys(attrs).forEach(function (k) {
        if (k === 'class') node.className = attrs[k];
        else if (k === 'text') node.textContent = attrs[k];
        else if (k === 'html') node.innerHTML = attrs[k];
        else if (k.slice(0, 2) === 'on') node.addEventListener(k.slice(2), attrs[k]);
        else if (attrs[k] !== null && attrs[k] !== undefined) node.setAttribute(k, attrs[k]);
      });
    }
    for (var i = 2; i < arguments.length; i++) {
      var child = arguments[i];
      if (child === null || child === undefined) continue;
      if (Array.isArray(child)) child.forEach(function (c) { if (c) node.appendChild(c); });
      else if (typeof child === 'string') node.appendChild(document.createTextNode(child));
      else node.appendChild(child);
    }
    return node;
  }

  // The farm plan is the same derivation main.ts writes to board.json: category, chains,
  // implied value and launch odds decide the action, the capital, the hold and every cost
  // and time. No name is special-cased. The capital tiers are the model's assumptions,
  // not advice, and a token is never guaranteed.
  function chainOf(p) { return p.chains && p.chains.length > 0 ? p.chains[0] : 'its main chain'; }
  function capitalFor(implied, pLaunch) {
    var c = implied >= 1e7 ? 250 : implied >= 5e6 ? 150 : implied >= 1e6 ? 100 : 50;
    if (pLaunch < 0.25 && c > 100) c = 100;
    return c;
  }
  function holdDaysFor(age) {
    if (age === null || age === undefined) return 30;
    if (age < 180) return 60;
    if (age < 365) return 45;
    return 30;
  }
  function actionFor(p, capital, chain) {
    var c = (p.category || '').toLowerCase();
    var name = p.name;
    if (c.indexOf('lend') >= 0 || c.indexOf('cdp') >= 0 || c.indexOf('collateral') >= 0) return 'Lend $' + capital + ' of USDC through ' + name + ' on ' + chain + ' and leave the loan open.';
    if (c.indexOf('dex') >= 0 || c.indexOf('yield') >= 0 || c.indexOf('leveraged farm') >= 0) return 'Add $' + capital + ' of liquidity to ' + name + "'s deepest pool on " + chain + ' and leave it there.';
    if (c.indexOf('bridge') >= 0) return 'Move $' + capital + ' of USDC to ' + chain + ' with ' + name + ', then put the bridged funds to work in its app.';
    if (c.indexOf('staking') >= 0 || c.indexOf('restak') >= 0) return "Stake $" + capital + " of the chain's staking asset with " + name + ' and keep the receipt token.';
    if (c.indexOf('perpetual') >= 0 || c.indexOf('derivative') >= 0) return 'Post $' + capital + ' of USDC as margin on ' + name + ' and open one small hedged trade.';
    if (c.indexOf('prediction') >= 0) return 'Back one market on ' + name + ' with $' + capital + ' and let the position settle.';
    if (c.indexOf('curator') >= 0 || c.indexOf('allocator') >= 0) return 'Put $' + capital + ' into a ' + name + ' vault on ' + chain + ' and hold the shares.';
    if (c.indexOf('stable') >= 0) return 'Mint or hold $' + capital + ' of the stable asset ' + name + ' issues on ' + chain + '.';
    if (c.indexOf('rwa') >= 0) return 'Buy $' + capital + ' of the yield-bearing asset ' + name + ' issues on ' + chain + ' and hold it.';
    if (c.indexOf('insurance') >= 0) return 'Take $' + capital + ' of cover from ' + name + ' on ' + chain + ' and keep the policy live.';
    return 'Put $' + capital + ' of USDC to work in ' + name + ' on ' + chain + ' and leave the position open.';
  }
  function stepText(step) {
    var s = step.text + ' Cost: ' + step.cost + '. Time: ' + step.time + '.';
    if (s.length > 600) s = s.slice(0, 596) + '...';
    if (s.length < 20) s = s + " Hold the position and check the protocol's own page.";
    return s;
  }
  function farmSteps(p, scored) {
    var chain = chainOf(p);
    var capital = capitalFor(scored.implied, scored.p);
    var hold = holdDaysFor(p.age_days);
    return [
      { text: 'Open a fresh wallet that will hold only this farm\u2019s funds, and keep its seed phrase offline on paper.', cost: 'under $3 of gas for the first transaction', time: '5 minutes' },
      { text: actionFor(p, capital, chain), cost: '$' + capital + ' of capital and about $' + (capital >= 150 ? 8 : 4) + ' of gas', time: '15 minutes to set up' },
      { text: 'Come back once a week and make one qualifying action \u2014 a deposit, a borrow, a swap or a vote \u2014 so the wallet stays active.', cost: 'about $2 of gas a week', time: '10 minutes a week' },
      { text: 'Keep the position open for at least ' + hold + ' days so it is counted in more than one snapshot.', cost: 'the $' + capital + ' stays in the position', time: hold + ' days' },
      { text: 'Before withdrawing, open the protocol\u2019s own points or rewards page and claim only through the link it publishes.', cost: 'no fee to check, and never pay to claim', time: '10 minutes' },
      { text: 'Record the wallet, the dates and every transaction hash in a farm log, so you can repeat or unwind the position.', cost: 'nothing but the log', time: '5 minutes' }
    ].map(stepText);
  }

  function readHash() {
    var hash = window.location.hash.replace(/^#/, '');
    if (!hash) return;
    var params = new URLSearchParams(hash);
    if (params.get('q')) state.q = params.get('q');
    if (params.get('p')) state.selected = params.get('p');
    if (params.get('category')) state.category = params.get('category');
  }
  function writeHash() {
    var params = new URLSearchParams();
    if (state.q) params.set('q', state.q);
    if (state.category !== 'all') params.set('category', state.category);
    if (state.selected) params.set('p', state.selected);
    var next = params.toString();
    if (next) window.history.replaceState(null, '', '#' + next);
    else window.history.replaceState(null, '', window.location.pathname + window.location.search);
  }

  function rows() {
    var q = state.q.trim().toLowerCase();
    return DATA.rows.filter(function (r) {
      if (state.category !== 'all' && r.category !== state.category) return false;
      if (!q) return true;
      var hay = [r.name, r.slug, r.category, (r.chains || []).join(' ')].join(' ').toLowerCase();
      return hay.indexOf(q) >= 0;
    });
  }
  // The sandbox re-scores every row with the adjusted levers, then re-ranks by the same
  // rule as the board: implied value first, slug second.
  function scoredList(list) {
    var scored = list.map(function (r) {
      var s = scoredRow(r);
      return { row: r, p: s.p, size: s.size, growthMult: s.growthMult, implied: sandboxActive() ? s.implied : r.implied_value_usd };
    });
    scored.sort(function (a, b) {
      var av, bv;
      var key = state.sort;
      if (key === 'name') { av = a.row.name.toLowerCase(); bv = b.row.name.toLowerCase(); }
      else if (key === 'tvl') { av = a.row.tvl_usd; bv = b.row.tvl_usd; }
      else if (key === 'growth') { av = a.row.change_7d === null ? -Infinity : a.row.change_7d; bv = b.row.change_7d === null ? -Infinity : b.row.change_7d; }
      else if (key === 'age') { av = a.row.age_days === null ? Infinity : a.row.age_days; bv = b.row.age_days === null ? Infinity : b.row.age_days; }
      else if (key === 'p') { av = a.p; bv = b.p; }
      else { av = a.implied; bv = b.implied; }
      if (av < bv) return -state.dir;
      if (av > bv) return state.dir;
      return a.row.slug < b.row.slug ? -1 : a.row.slug > b.row.slug ? 1 : 0;
    });
    return scored;
  }

  function header() {
    return el('header', { class: 'top' },
      el('div', { class: 'brand' }, el('span', { class: 'mark' }), el('span', { class: 'brand-name', text: 'Token Radar' })),
      el('div', { class: 'top-meta' },
        el('span', { text: 'Snapshot ' + DATA.as_of }),
        el('span', { text: 'DefiLlama protocol index' }),
        el('span', { text: DATA.model_version + ' model' })
      )
    );
  }

  function lede() {
    return el('section', { class: 'lede' },
      el('div', null,
        el('h1', { text: DATA.watchlist_size + ' watchlist protocols, ranked by implied value' }),
        el('p', { text: 'The watchlist is the floor: every protocol with at least $' + Math.round(DATA.floor_usd / 1e6) + 'M of TVL and no token on record. The board ranks every clean pre-token protocol in the snapshot — the watchlist plus ' + DATA.early_size + ' more, above and below that floor — strongest implied value first. Implied value is a model, not a promise.' })
      ),
      el('div', { class: 'facts' },
        el('div', { class: 'fact' }, el('span', { text: 'Watchlist covered' }), el('b', { text: DATA.watchlist_size + ' / ' + DATA.watchlist_size })),
        el('div', { class: 'fact' }, el('span', { text: 'Pre-token rows scored' }), el('b', { text: String(DATA.board_size) })),
        el('div', { class: 'fact' }, el('span', { text: 'Early rows beyond the watchlist' }), el('b', { text: String(DATA.early_size) })),
        el('div', { class: 'fact' }, el('span', { text: 'Live-token protocols set aside' }), el('b', { text: String(DATA.live_size) }))
      )
    );
  }

  function controls() {
    var categories = Array.from(new Set(DATA.rows.map(function (r) { return r.category || 'Other'; }))).sort();
    var search = el('input', { type: 'search', id: 'q', placeholder: 'Search name, category or chain', value: state.q, 'aria-label': 'Search the board' });
    search.addEventListener('input', function () { state.q = search.value; writeHash(); render(); });
    var select = el('select', { id: 'category', 'aria-label': 'Filter by category' },
      el('option', { value: 'all', text: 'All categories' }),
      categories.map(function (c) { return el('option', { value: c, text: c, selected: c === state.category ? 'selected' : null }); })
    );
    select.addEventListener('change', function () { state.category = select.value; writeHash(); render(); });
    var pre = el('button', { type: 'button', 'aria-pressed': state.tab === 'pre-token' ? 'true' : 'false', text: 'Pre-token', onclick: function () { state.tab = 'pre-token'; render(); } });
    var live = el('button', { type: 'button', 'aria-pressed': state.tab === 'live' ? 'true' : 'false', text: 'Live token', onclick: function () { state.tab = 'live'; render(); } });
    return el('div', { class: 'controls' },
      el('div', { class: 'field' }, el('label', { for: 'q', text: 'Search' }), search),
      el('div', { class: 'field' }, el('label', { for: 'category', text: 'Category' }), select),
      el('div', { class: 'field' }, el('span', { class: 'sub', text: 'Token status' }), el('div', { class: 'tabs' }, pre, live)),
      el('span', { class: 'count', text: state.tab === 'pre-token' ? rows().length + ' rows shown' : DATA.live.length + ' live-token protocols' })
    );
  }

  function sortHeader(key, label) {
    return el('th', { scope: 'col' },
      el('button', { type: 'button', onclick: function () { if (state.sort === key) state.dir = -state.dir; else { state.sort = key; state.dir = -1; } render(); } },
        label,
        state.sort === key ? el('span', { 'aria-hidden': 'true', text: state.dir < 0 ? ' v' : ' ^' }) : null
      )
    );
  }

  function boardTable() {
    var list = scoredList(rows());
    if (list.length === 0) {
      return el('div', { class: 'panel' }, el('div', { class: 'empty' },
        el('h2', { text: 'No protocol matches that filter' }),
        el('p', { text: 'Clear the search or pick another category to see the board again.' }),
        el('button', { class: 'button primary', type: 'button', text: 'Clear filters', onclick: function () { state.q = ''; state.category = 'all'; writeHash(); render(); } })
      ));
    }
    var max = list[0].implied || 1;
    var tbody = el('tbody');
    list.forEach(function (item, i) {
      var r = item.row;
      var rank = sandboxActive() ? i + 1 : r.rank;
      var growth = r.change_7d === null ? 'n/a' : fmtPct(r.change_7d);
      var growthClass = r.change_7d === null ? '' : r.change_7d >= 0 ? 'pos' : 'neg';
      var tr = el('tr', {
        'data-selected': state.selected === r.slug ? 'true' : 'false',
        tabindex: '0',
        onclick: function () { openDetail(r.slug); },
        onkeydown: function (e) { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); openDetail(r.slug); } }
      },
        el('td', { class: 'num', text: String(rank) }),
        el('td', null, el('div', { class: 'name' },
          el('b', { text: r.name }),
          el('span', { class: 'sub', text: (r.category || 'Other') + ' on ' + (r.chains && r.chains.length ? r.chains.slice(0, 2).join(', ') : 'an unnamed chain') })
        )),
        el('td', { class: 'num', text: fmtUsd(r.tvl_usd) }),
        el('td', { class: 'num ' + growthClass, text: growth }),
        el('td', { class: 'num', text: fmtAge(r.age_days) }),
        el('td', { class: 'num', text: fmtProb(item.p) }),
        el('td', null, el('div', { class: 'implied' },
          el('div', { class: 'bar', 'aria-hidden': 'true' }, el('i', { style: 'width:' + Math.max(3, Math.round((item.implied / max) * 100)) + '%' })),
          el('span', { class: 'num', text: fmtUsd(item.implied) })
        )),
        el('td', { class: 'num', text: (r.rank_lo && r.rank_hi) ? (r.rank_lo + '\u2013' + r.rank_hi) : 'n/a' }),
        el('td', null, el('span', { class: 'status', text: 'no token' }))
      );
      tbody.appendChild(tr);
    });
    return el('div', { class: 'panel' },
      el('div', { class: 'table-wrap' },
        el('table', null,
          el('caption', { class: 'sub', text: 'Pre-token protocols, strongest implied value first. P(launch) is a model estimate from the peer-odds fit, not a calibrated probability; the rank interval is the 10–90% range over 200 seeded bootstrap refits. Select a row for its model and farm plan.' }),
          el('thead', null, el('tr', null,
            sortHeader('implied', 'Rank'),
            sortHeader('name', 'Protocol'),
            sortHeader('tvl', 'TVL'),
            sortHeader('growth', '7d'),
            sortHeader('age', 'Age'),
            sortHeader('p', 'P(launch) est.'),
            sortHeader('implied', 'Implied value'),
            el('th', { scope: 'col', text: 'Rank 10–90%' }),
            el('th', { scope: 'col', text: 'Token' })
          )),
          tbody
        )
      )
    );
  }

  function liveTable() {
    var tbody = el('tbody');
    DATA.live.forEach(function (r) {
      tbody.appendChild(el('tr', null,
        el('td', { class: 'num', text: 'live' }),
        el('td', null, el('div', { class: 'name' }, el('b', { text: r.name }), el('span', { class: 'sub', text: (r.category || 'Other') + ' on ' + (r.chains && r.chains.length ? r.chains.slice(0, 2).join(', ') : 'an unnamed chain') }))),
        el('td', { class: 'num', text: fmtUsd(r.tvl_usd) }),
        el('td', { class: 'num ' + (r.change_7d !== null && r.change_7d >= 0 ? 'pos' : 'neg'), text: fmtPct(r.change_7d) }),
        el('td', { class: 'num', text: fmtUsd(r.mcap_usd) }),
        el('td', null, el('span', { class: 'status', text: 'already trades' }))
      ));
    });
    return el('div', { class: 'panel' },
      el('div', { class: 'table-wrap' },
        el('table', null,
          el('caption', { class: 'sub', text: 'Token live: these protocols already trade, so their market cap is a fact, not a model. They are set aside from the pre-token ranking.' }),
          el('thead', null, el('tr', null, el('th', { scope: 'col', text: 'Status' }), el('th', { scope: 'col', text: 'Protocol' }), el('th', { scope: 'col', text: 'TVL' }), el('th', { scope: 'col', text: '7d' }), el('th', { scope: 'col', text: 'Market cap' }), el('th', { scope: 'col', text: 'Token' }))),
          tbody
        )
      )
    );
  }

  function modelPanel() {
    var m = DATA.model;
    var v = DATA.validation || {};
    var b = m.logistic;
    var knots = (m.size_knots || []).map(function (k) { return '$' + Math.round(Math.pow(10, k[0]) / 1e6) + 'M \u2192 ' + k[1].toFixed(2); }).join(', ');
    var formula = 'implied = round( P(launch) \u00d7 tvl_usd \u00d7 size(tvl) \u00d7 (1 + clamp(change_7d, '
      + m.growth.floor + ', ' + m.growth.cap + ') / 100 \u00d7 ' + m.growth.weight + ') )';
    var odds = 'P(launch) = sigmoid(' + b.intercept.toFixed(3)
      + ' + ' + b.log_tvl.toFixed(3) + ' \u00d7 (log10 TVL \u2212 8)'
      + ' + ' + b.age_years.toFixed(3) + ' \u00d7 age_years'
      + ' + ' + b.chains.toFixed(3) + ' \u00d7 chains'
      + ' + ' + b.category_offset.toFixed(3) + ' \u00d7 category_offset'
      + ' + ' + b.age_unknown.toFixed(3) + ' \u00d7 age_unknown'
      + ' + ' + b.change_7d.toFixed(3) + ' \u00d7 clamp(change_7d, \u221230, 30) / 100'
      + ' + ' + b.log_tvl_x_age.toFixed(3) + ' \u00d7 (log10 TVL \u2212 8) \u00d7 age_years'
      + ' + ' + b.has_ethereum.toFixed(3) + ' \u00d7 on Ethereum'
      + ' + ' + b.has_solana.toFixed(3) + ' \u00d7 on Solana'
      + ' + ' + b.has_base.toFixed(3) + ' \u00d7 on Base'
      + ' + ' + b.has_monad.toFixed(3) + ' \u00d7 on Monad'
      + ' + ' + b.has_arbitrum.toFixed(3) + ' \u00d7 on Arbitrum'
      + ' + ' + b.tvl_per_chain.toFixed(3) + ' \u00d7 (log10 TVL \u2212 log10 chains)), then Platt-scaled (see below)';
    var aucLine = 'Peer-odds AUC: ' + (v.auc_full !== undefined ? v.auc_full.toFixed(3) : 'n/a') + ' in-sample, '
      + (v.auc_held_out !== undefined ? v.auc_held_out.toFixed(3) : 'n/a') + ' held-out (n=' + (v.held_out_n || 'n/a') + '), '
      + (v.auc_listed_date_grouped !== undefined ? v.auc_listed_date_grouped.toFixed(3) : 'n/a') + ' listing-date grouped (n=' + (v.listed_date_grouped_n || 'n/a') + '). '
      + 'Held-out splits by slug hash, one in five rows testing, with category offsets fitted on the training rows alone; '
      + 'listing-date grouped trains on protocols listed before 2025-11-14 and tests the newer ones, both sides from the same 2026-11-14 snapshot — not true forward prediction, only a check the model transfers to newer protocols. '
      + 'The P(launch) figures are model estimates, not calibrated probabilities: AUC measures ranking, not calibration. The held-out and '
      + 'listing-date grouped numbers are below the 0.80 the leaders report — this is a radar-4 fit on 758 rows, and the '
      + 'board is honest about it.';
    return el('section', { class: 'panel model' },
      el('h2', { text: 'How implied value is computed' }),
      el('p', { class: 'sub', text: 'Every row is scored by one function of the snapshot figures, fitted on the snapshot itself at build time. No protocol name is special-cased, and no row is hand-picked.' }),
      el('div', { class: 'formula' }, formula),
      el('div', { class: 'formula' }, odds),
      el('p', { class: 'sub', text: 'Size curve (median mcap/TVL of tokenized peers, piecewise-linear, monotone): ' + knots + '. Ratios are winsorized at the 1st/99th percentile and monotonicity is a count-weighted isotonic fit, so a thin noisy bucket cannot drag the tail down. Category offsets shrink each category\u2019s token rate toward the global rate with a pseudo-count of ' + (DATA.model.shrinkage || 100) + '; age unknown is its own signal, not a silent imputation. Five chain-presence dummies (Ethereum, Solana, Base, Monad, Arbitrum) and log10 TVL per chain enter the odds too: which chains a protocol runs on, and how concentrated its TVL is, carry signal beyond the chain count. Seven-day growth is clamped and gentle, and also enters the odds as its own feature. ' + (v.calibration_note || '') }),
      el('p', { class: 'sub', text: aucLine }),
      el('p', { class: 'sub', text: 'Rank intervals come from ' + (v.bootstrap_replicates || 200) + ' seeded bootstrap refits of the whole model (fixed seed, so the intervals are reproducible): each row\u2019s 10–90% rank range over the refits. Data: ' + DATA.source + ', frozen ' + DATA.as_of + '. The early radar excludes bridges, canonical bridges, liquid staking, liquid restaking, restaked BTC, exchanges, wrapped/staked products, exchange-named products and versioned pools — 145 of the snapshot\u2019s 342 pre-token protocols, leaving 197 clean candidates, and the board carries all of them: the 40 watchlist protocols plus 157 more, above and below the floor.' })
    );
  }

  function farmPanel() {
    return el('section', { class: 'panel model' },
      el('h2', { text: 'Farming economics — the assumptions, stated plainly' }),
      el('p', { class: 'sub', text: 'Capital per position follows the row\u2019s implied value, and a long shot never takes the top tiers:' }),
      el('div', { class: 'tiers' },
        el('div', null, el('span', { text: 'Implied value \u2265 $10M' }), el('b', { class: 'num', text: '$250' })),
        el('div', null, el('span', { text: 'Implied value \u2265 $5M' }), el('b', { class: 'num', text: '$150' })),
        el('div', null, el('span', { text: 'Implied value \u2265 $1M' }), el('b', { class: 'num', text: '$100' })),
        el('div', null, el('span', { text: 'Below $1M' }), el('b', { class: 'num', text: '$50' })),
        el('div', null, el('span', { text: 'Model launch odds under 25%' }), el('b', { class: 'num', text: 'capped at $100' }))
      ),
      el('p', { class: 'sub', text: 'Hold length follows age: under 180 days holds 60 days, under a year 45 days, older 30 days, so the position is counted in more than one snapshot. Gas figures assume an Ethereum main-net transaction at ordinary prices. None of this is advice and no token is guaranteed: the tiers are the model\u2019s way of sizing a bet, and a protocol can run for years with no token at all.' })
    );
  }

  function sandboxPanel() {
    var gw = el('input', { type: 'number', id: 'gw', min: '0', max: '1', step: '0.1', value: state.growthWeight === null ? String(DATA.model.growth.weight) : String(state.growthWeight), 'aria-label': 'Growth weight' });
    gw.addEventListener('change', function () { var v = parseFloat(gw.value); state.growthWeight = isFinite(v) ? clamp(v, 0, 1) : null; render(); });
    var ss = el('input', { type: 'number', id: 'ss', min: '0.5', max: '2', step: '0.1', value: String(state.sizeScale), 'aria-label': 'Size curve scale' });
    ss.addEventListener('change', function () { var v = parseFloat(ss.value); state.sizeScale = isFinite(v) ? clamp(v, 0.5, 2) : 1; render(); });
    var reset = el('button', { class: 'button', type: 'button', text: 'Reset to the submitted model', onclick: function () { state.growthWeight = null; state.sizeScale = 1; render(); } });
    return el('section', { class: 'panel model' },
      el('h2', { text: 'Model sandbox — re-rank the board yourself' }),
      el('p', { class: 'sub', text: 'Change a lever and the page re-scores every row with the same radar-4 arithmetic and re-ranks the board. This changes only what you see here; board.json, the submitted board, does not move.' + (sandboxActive() ? ' The sandbox is on: ranks below are the sandbox\u2019s, not the submitted board\u2019s.' : '') }),
      el('div', { class: 'sandbox' },
        el('div', { class: 'field' }, el('label', { for: 'gw', text: 'Growth weight (submitted: ' + DATA.model.growth.weight + ')' }), gw),
        el('div', { class: 'field' }, el('label', { for: 'ss', text: 'Size curve scale (submitted: 1)' }), ss),
        reset
      )
    );
  }

  var dialog = el('dialog', { class: 'detail', id: 'detail', 'aria-labelledby': 'detail-title' });
  dialog.addEventListener('close', function () { state.selected = null; writeHash(); });

  function openDetail(slug) {
    var row = DATA.rows.filter(function (r) { return r.slug === slug; })[0];
    if (!row) return;
    state.selected = slug;
    writeHash();
    dialog.textContent = '';
    var scored = scoredRow(row);
    var steps = farmSteps(row, scored);
    dialog.appendChild(el('div', { class: 'detail-head' },
      el('div', null,
        el('span', { class: 'brand-name', text: 'Rank ' + row.rank + ' of ' + DATA.board_size }),
        el('h2', { id: 'detail-title', text: row.name }),
        el('p', { class: 'sub', text: (row.category || 'Other') + ' on ' + (row.chains && row.chains.length ? row.chains.join(', ') : 'an unnamed chain') })
      ),
      el('button', { class: 'close', type: 'button', 'aria-label': 'Close details', text: 'Close', onclick: function () { dialog.close(); } })
    ));
    dialog.appendChild(el('section', { class: 'detail-section' },
      el('h3', { text: 'Implied value' }),
      el('div', { class: 'equation' },
        el('div', null, el('span', { text: 'TVL' }), el('b', { class: 'num', text: fmtUsd(row.tvl_usd) })),
        el('div', null, el('span', { text: 'Seven-day growth' }), el('b', { class: 'num', text: fmtPct(row.change_7d) })),
        el('div', null, el('span', { text: 'Age with no token' }), el('b', { class: 'num', text: fmtAge(row.age_days) })),
        el('div', null, el('span', { text: 'Launch odds (model estimate)' }), el('b', { class: 'num', text: fmtProb(scored.p) })),
        el('div', null, el('span', { text: 'Size multiple' }), el('b', { class: 'num', text: String(Math.round(scored.size * 1e4) / 1e4) })),
        el('div', null, el('span', { text: 'Growth multiplier' }), el('b', { class: 'num', text: String(Math.round(scored.growthMult * 1e4) / 1e4) })),
        el('div', null, el('span', { text: 'Rank interval (10–90%)' }), el('b', { class: 'num', text: (row.rank_lo && row.rank_hi) ? (row.rank_lo + '\u2013' + row.rank_hi) : 'n/a' })),
        el('div', null, el('span', { text: 'Implied value' }), el('b', { class: 'num', text: fmtUsd(scored.implied) }))
      ),
      el('p', { class: 'sub', text: 'Model ' + DATA.model_version + ': the same function scores every protocol. The page recomputes this row as ' + fmtUsd(scored.implied) + (scored.implied === row.implied_value_usd ? ', the same number board.json carries.' : sandboxActive() ? ' — the sandbox is on, so this is the sandbox\u2019s number, not the board\u2019s.' : ', which differs from the board: the data would be stale.') + ' This is an estimate, not a price.' })
    ));
    dialog.appendChild(el('section', { class: 'detail-section' },
      el('h3', { text: 'Farm plan' }),
      el('ol', { class: 'steps' }, steps.map(function (s) {
        var at = s.indexOf(' Cost: ');
        var action = at >= 0 ? s.slice(0, at) : s;
        var tail = at >= 0 ? s.slice(at + 1) : '';
        return el('li', null, el('b', { text: action }), el('span', { class: 'cost', text: tail }));
      }))
    ));
    if (typeof dialog.showModal === 'function') {
      if (!dialog.open) dialog.showModal();
    } else {
      dialog.setAttribute('open', '');
    }
  }

  function render() {
    app.textContent = '';
    var shell = el('div', { class: 'shell' });
    shell.appendChild(header());
    shell.appendChild(lede());
    shell.appendChild(controls());
    shell.appendChild(state.tab === 'pre-token' ? boardTable() : liveTable());
    if (state.tab === 'pre-token') {
      shell.appendChild(modelPanel());
      shell.appendChild(farmPanel());
      shell.appendChild(sandboxPanel());
    }
    app.appendChild(shell);
    app.setAttribute('aria-busy', 'false');
    if (!dialog.isConnected) app.appendChild(dialog);
    if (state.selected) openDetail(state.selected);
  }

  readHash();
  render();
  window.addEventListener('keydown', function (e) {
    if (e.key === 'Escape' && dialog.open) dialog.close();
  });
})();
