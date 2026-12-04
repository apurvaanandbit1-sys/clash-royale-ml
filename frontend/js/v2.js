/**
 * Royale Matchup AI v2 — Player Dashboard, Live Calibration & JWT Auth / Saved Decks
 * Uses safe DOM construction (createElement + textContent) with zero innerHTML interpolation.
 */

document.addEventListener('DOMContentLoaded', () => {
  const TOKEN_KEY = 'royale_jwt_token';

  const v2State = {
    token: localStorage.getItem(TOKEN_KEY) || null,
    user: null,
    savedDecks: [],
    authMode: 'login', // 'login' | 'register' | 'tag'
    pendingRetry: null,
    isDemoMode: false,
    demoDismissed: false,
    playerAbortCtrl: null
  };

  const els = {
    tabSimBtn: document.getElementById('tab-btn-simulator'),
    tabDashBtn: document.getElementById('tab-btn-dashboard'),
    panelSim: document.getElementById('panel-simulator'),
    panelDash: document.getElementById('panel-dashboard'),

    demoBanner: document.getElementById('demo-banner'),
    demoDismiss: document.getElementById('demo-banner-dismiss'),

    authOpenBtn: document.getElementById('auth-open-btn'),
    authUserBar: document.getElementById('auth-user-bar'),
    authUserEmail: document.getElementById('auth-user-email'),
    authLinkTagBtn: document.getElementById('auth-link-tag-btn'),
    authLogoutBtn: document.getElementById('auth-logout-btn'),

    authModal: document.getElementById('auth-modal'),
    authModalTitle: document.getElementById('auth-modal-title'),
    authCloseBtn: document.getElementById('auth-close-btn'),
    authModeTabs: document.getElementById('auth-mode-tabs'),
    authTabLogin: document.getElementById('auth-tab-login'),
    authTabRegister: document.getElementById('auth-tab-register'),
    authErrorBox: document.getElementById('auth-error-box'),
    authForm: document.getElementById('auth-form'),
    authEmailInput: document.getElementById('auth-email-input'),
    authPasswordInput: document.getElementById('auth-password-input'),
    authTagInput: document.getElementById('auth-tag-input'),
    authSubmitBtn: document.getElementById('auth-submit-btn'),

    playerSavedControls: document.getElementById('player-saved-controls'),
    playerSavedSelect: document.getElementById('player-saved-select'),
    playerSaveBtn: document.getElementById('player-save-btn'),
    opponentSavedControls: document.getElementById('opponent-saved-controls'),
    opponentSavedSelect: document.getElementById('opponent-saved-select'),
    opponentSaveBtn: document.getElementById('opponent-save-btn'),

    playerSearchForm: document.getElementById('player-search-form'),
    playerTagInput: document.getElementById('player-tag-input'),
    playerSearchBtn: document.getElementById('player-search-btn'),
    loadSampleProBtn: document.getElementById('load-sample-pro-btn'),
    playerErrorBox: document.getElementById('player-error-box'),
    playerResultsArea: document.getElementById('player-results-area'),

    dashPlayerName: document.getElementById('dash-player-name'),
    dashPlayerTag: document.getElementById('dash-player-tag'),
    dashPlayerClan: document.getElementById('dash-player-clan'),
    dashProfileSource: document.getElementById('dash-profile-source'),
    dashTrophies: document.getElementById('dash-trophies'),
    dashBestTrophies: document.getElementById('dash-best-trophies'),
    dashWl: document.getElementById('dash-wl'),
    dashCurrentDeck: document.getElementById('dash-current-deck'),

    dashBattlesSource: document.getElementById('dash-battles-source'),
    dashActualWr: document.getElementById('dash-actual-wr'),
    dashExpectedWr: document.getElementById('dash-expected-wr'),
    dashUpsets: document.getElementById('dash-upsets'),
    dashToughLosses: document.getElementById('dash-tough-losses'),
    dashAssumptionNote: document.getElementById('dash-assumption-note'),
    dashMatchesCount: document.getElementById('dash-matches-count'),
    dashBattlesList: document.getElementById('dash-battles-list'),

    calToggle: document.getElementById('cal-level-matched-toggle'),
    calSummary: document.getElementById('cal-summary'),
    calEmptyState: document.getElementById('cal-empty-state'),
    calBinsList: document.getElementById('cal-bins-list')
  };

  function clearEl(node) {
    while (node.firstChild) node.removeChild(node.firstChild);
  }

  function showDemoBanner(isSample) {
    v2State.isDemoMode = Boolean(isSample);
    if (v2State.isDemoMode && !v2State.demoDismissed) {
      els.demoBanner.classList.remove('hidden');
    } else if (!v2State.isDemoMode) {
      els.demoBanner.classList.add('hidden');
    }
  }

  els.demoDismiss.addEventListener('click', () => {
    v2State.demoDismissed = true;
    els.demoBanner.classList.add('hidden');
  });

  function formatSourceBadge(source, ageSeconds) {
    if (source === 'live') return 'Live';
    if (source === 'cached') return `Cached ${Math.round(ageSeconds || 0)}s ago`;
    return 'Demo Sample';
  }

  function parseBattleTime(raw) {
    // Parses Supercell format YYYYMMDDTHHMMSS.000Z safely
    const m = /^(\d{4})(\d{2})(\d{2})T(\d{2})(\d{2})(\d{2})/.exec(String(raw || ''));
    if (!m) return String(raw || 'Unknown');
    return `${m[1]}-${m[2]}-${m[3]} ${m[4]}:${m[5]} UTC`;
  }

  async function apiFetch(url, options = {}, { retryOn401 = true } = {}) {
    const headers = { ...(options.headers || {}) };
    if (v2State.token) {
      headers.Authorization = `Bearer ${v2State.token}`;
    }
    const res = await fetch(url, { ...options, headers });

    if (res.status === 429) {
      const retryAfter = res.headers.get('Retry-After');
      const waitMsg = retryAfter ? ` Please wait ${retryAfter}s and try again.` : ' Please wait a moment and try again.';
      throw new Error(`Rate limit reached (429).${waitMsg}`);
    }

    if (res.status === 401 && retryOn401) {
      clearSession();
      return new Promise((resolve, reject) => {
        v2State.pendingRetry = async () => {
          try {
            resolve(await apiFetch(url, options, { retryOn401: false }));
          } catch (err) {
            reject(err);
          }
        };
        openAuthModal('login', 'Session expired. Please log in to continue.');
      });
    }

    if (!res.ok) {
      let detail = `Request failed (${res.status})`;
      try {
        const body = await res.json();
        if (body && body.detail) detail = typeof body.detail === 'string' ? body.detail : JSON.stringify(body.detail);
      } catch (_) {}
      throw new Error(detail);
    }

    return res.json();
  }

  // ========================
  // TABS
  // ========================
  function switchTab(tab) {
    if (tab === 'dashboard') {
      els.panelSim.classList.add('hidden');
      els.panelDash.classList.remove('hidden');
      els.panelDash.classList.add('flex');
      els.tabDashBtn.className = 'font-royale text-xs sm:text-sm px-3.5 py-1.5 rounded-xl bg-slate-800 text-white shadow-sm transition-all cursor-pointer';
      els.tabSimBtn.className = 'font-royale text-xs sm:text-sm px-3.5 py-1.5 rounded-xl bg-slate-100 hover:bg-slate-200 text-slate-700 transition-all cursor-pointer';
      loadCalibration();
    } else {
      els.panelDash.classList.add('hidden');
      els.panelDash.classList.remove('flex');
      els.panelSim.classList.remove('hidden');
      els.tabSimBtn.className = 'font-royale text-xs sm:text-sm px-3.5 py-1.5 rounded-xl bg-slate-800 text-white shadow-sm transition-all cursor-pointer';
      els.tabDashBtn.className = 'font-royale text-xs sm:text-sm px-3.5 py-1.5 rounded-xl bg-slate-100 hover:bg-slate-200 text-slate-700 transition-all cursor-pointer';
    }
  }

  els.tabSimBtn.addEventListener('click', () => switchTab('simulator'));
  els.tabDashBtn.addEventListener('click', () => switchTab('dashboard'));

  // ========================
  // AUTH & SAVED DECKS
  // ========================
  function clearSession() {
    v2State.token = null;
    v2State.user = null;
    v2State.savedDecks = [];
    localStorage.removeItem(TOKEN_KEY);
    renderAuthUI();
  }

  function renderAuthUI() {
    if (v2State.user) {
      els.authOpenBtn.classList.add('hidden');
      els.authUserBar.classList.remove('hidden');
      els.authUserBar.classList.add('flex');
      els.authUserEmail.textContent = v2State.user.email;
      els.playerSavedControls.classList.remove('hidden');
      els.playerSavedControls.classList.add('flex');
      els.opponentSavedControls.classList.remove('hidden');
      els.opponentSavedControls.classList.add('flex');
      if (v2State.user.cr_player_tag && !els.playerTagInput.value.trim()) {
        els.playerTagInput.value = v2State.user.cr_player_tag;
      }
      renderSavedDecksDropdowns();
    } else {
      els.authOpenBtn.classList.remove('hidden');
      els.authUserBar.classList.add('hidden');
      els.authUserBar.classList.remove('flex');
      els.playerSavedControls.classList.add('hidden');
      els.playerSavedControls.classList.remove('flex');
      els.opponentSavedControls.classList.add('hidden');
      els.opponentSavedControls.classList.remove('flex');
    }
  }

  function renderSavedDecksDropdowns() {
    [els.playerSavedSelect, els.opponentSavedSelect].forEach(sel => {
      clearEl(sel);
      const ph = document.createElement('option');
      ph.value = '';
      ph.disabled = true;
      ph.selected = true;
      ph.textContent = `💾 Saved (${v2State.savedDecks.length})...`;
      sel.appendChild(ph);
      v2State.savedDecks.forEach(d => {
        const opt = document.createElement('option');
        opt.value = String(d.id);
        opt.textContent = d.name;
        sel.appendChild(opt);
      });
    });
  }

  function setAuthMode(mode) {
    v2State.authMode = mode;
    els.authErrorBox.classList.add('hidden');
    if (mode === 'tag') {
      els.authModalTitle.textContent = 'Link Clash Royale Tag';
      els.authModeTabs.classList.add('hidden');
      els.authEmailInput.classList.add('hidden');
      els.authEmailInput.required = false;
      els.authPasswordInput.classList.add('hidden');
      els.authPasswordInput.required = false;
      els.authTagInput.classList.remove('hidden');
      els.authTagInput.required = true;
      els.authTagInput.value = v2State.user?.cr_player_tag || '';
      els.authSubmitBtn.textContent = 'Save Tag';
    } else {
      els.authModeTabs.classList.remove('hidden');
      els.authEmailInput.classList.remove('hidden');
      els.authEmailInput.required = true;
      els.authPasswordInput.classList.remove('hidden');
      els.authPasswordInput.required = true;
      els.authTagInput.required = false;
      if (mode === 'register') {
        els.authModalTitle.textContent = 'Register';
        els.authTabRegister.className = 'flex-1 font-royale text-xs py-1.5 rounded-lg bg-slate-800 text-white cursor-pointer';
        els.authTabLogin.className = 'flex-1 font-royale text-xs py-1.5 rounded-lg bg-slate-100 text-slate-700 cursor-pointer';
        els.authTagInput.classList.remove('hidden');
        els.authSubmitBtn.textContent = 'Register';
      } else {
        els.authModalTitle.textContent = 'Log in';
        els.authTabLogin.className = 'flex-1 font-royale text-xs py-1.5 rounded-lg bg-slate-800 text-white cursor-pointer';
        els.authTabRegister.className = 'flex-1 font-royale text-xs py-1.5 rounded-lg bg-slate-100 text-slate-700 cursor-pointer';
        els.authTagInput.classList.add('hidden');
        els.authSubmitBtn.textContent = 'Log in';
      }
    }
  }

  function openAuthModal(mode = 'login', message = '') {
    setAuthMode(mode);
    if (message) {
      els.authErrorBox.textContent = message;
      els.authErrorBox.classList.remove('hidden');
    }
    els.authModal.classList.remove('hidden');
    els.authModal.classList.add('flex');
  }

  function closeAuthModal() {
    els.authModal.classList.add('hidden');
    els.authModal.classList.remove('flex');
  }

  els.authOpenBtn.addEventListener('click', () => openAuthModal('login'));
  els.authLinkTagBtn.addEventListener('click', () => openAuthModal('tag'));
  els.authLogoutBtn.addEventListener('click', () => clearSession());
  els.authCloseBtn.addEventListener('click', closeAuthModal);
  els.authTabLogin.addEventListener('click', () => setAuthMode('login'));
  els.authTabRegister.addEventListener('click', () => setAuthMode('register'));

  els.authForm.addEventListener('submit', async (e) => {
    e.preventDefault();
    els.authErrorBox.classList.add('hidden');
    els.authSubmitBtn.disabled = true;
    try {
      if (v2State.authMode === 'tag') {
        const updated = await apiFetch('/api/auth/tag', {
          method: 'PATCH',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ cr_player_tag: els.authTagInput.value })
        });
        v2State.user = updated;
        els.playerTagInput.value = updated.cr_player_tag || '';
        renderAuthUI();
        closeAuthModal();
      } else {
        const endpoint = v2State.authMode === 'register' ? '/api/auth/register' : '/api/auth/login';
        const payload = {
          email: els.authEmailInput.value,
          password: els.authPasswordInput.value
        };
        if (v2State.authMode === 'register' && els.authTagInput.value.trim()) {
          payload.cr_player_tag = els.authTagInput.value.trim();
        }
        const data = await apiFetch(endpoint, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(payload)
        }, { retryOn401: false });
        v2State.token = data.access_token;
        localStorage.setItem(TOKEN_KEY, data.access_token);
        await refreshMe();
        closeAuthModal();
        if (v2State.pendingRetry) {
          const fn = v2State.pendingRetry;
          v2State.pendingRetry = null;
          await fn();
        }
      }
    } catch (err) {
      els.authErrorBox.textContent = err.message;
      els.authErrorBox.classList.remove('hidden');
    } finally {
      els.authSubmitBtn.disabled = false;
    }
  });

  async function refreshMe() {
    if (!v2State.token) return;
    try {
      const data = await apiFetch('/api/auth/me', {}, { retryOn401: false });
      v2State.user = data.user;
      v2State.savedDecks = data.saved_decks || [];
      renderAuthUI();
    } catch (_) {
      clearSession();
    }
  }

  async function handleSaveDeck(side, btn) {
    const { card_ids, evo_ids } = window.RoyaleSimulator.getDeckPayload(side);
    if (card_ids.length !== 8) {
      alert('Equip 8 cards before saving a deck.');
      return;
    }
    const name = prompt('Enter a name for this deck:', side === 'player' ? 'My Ladder Deck' : 'Counter Target');
    if (!name || !name.trim()) return;
    btn.disabled = true;
    try {
      await apiFetch('/api/auth/decks', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ name: name.trim(), card_ids, evo_ids })
      });
      await refreshMe();
    } catch (err) {
      alert(err.message);
    } finally {
      btn.disabled = false;
    }
  }

  els.playerSaveBtn.addEventListener('click', () => handleSaveDeck('player', els.playerSaveBtn));
  els.opponentSaveBtn.addEventListener('click', () => handleSaveDeck('opponent', els.opponentSaveBtn));

  [
    [els.playerSavedSelect, 'player'],
    [els.opponentSavedSelect, 'opponent']
  ].forEach(([sel, side]) => {
    sel.addEventListener('change', (e) => {
      const d = v2State.savedDecks.find(x => String(x.id) === e.target.value);
      if (d) window.RoyaleSimulator.loadSingleDeck(side, d.card_ids, d.evo_ids);
      e.target.selectedIndex = 0;
    });
  });

  // ========================
  // PLAYER DASHBOARD
  // ========================
  async function auditPlayer(rawTag) {
    if (v2State.playerAbortCtrl) {
      v2State.playerAbortCtrl.abort();
    }
    const ctrl = new AbortController();
    v2State.playerAbortCtrl = ctrl;

    els.playerErrorBox.classList.add('hidden');
    els.playerSearchBtn.disabled = true;
    els.loadSampleProBtn.disabled = true;

    try {
      const encoded = encodeURIComponent(rawTag.trim());
      const [profile, battles] = await Promise.all([
        apiFetch(`/api/player/${encoded}`, { signal: ctrl.signal }, { retryOn401: false }),
        apiFetch(`/api/player/${encoded}/battles`, { signal: ctrl.signal }, { retryOn401: false })
      ]);
      if (ctrl.signal.aborted) return;

      const isSample = profile.source === 'sample' || battles.source === 'sample';
      if (isSample) v2State.demoDismissed = false;
      showDemoBanner(isSample);

      renderPlayerSummary(profile);
      renderBattlesAudit(battles);
      els.playerResultsArea.classList.remove('hidden');
      els.playerResultsArea.classList.add('flex');
      loadCalibration();
    } catch (err) {
      if (err.name === 'AbortError') return;
      els.playerErrorBox.textContent = err.message;
      els.playerErrorBox.classList.remove('hidden');
    } finally {
      els.playerSearchBtn.disabled = false;
      els.loadSampleProBtn.disabled = false;
    }
  }

  function renderPlayerSummary(profile) {
    els.dashPlayerName.textContent = profile.name || 'Unknown';
    els.dashPlayerTag.textContent = profile.tag || '';
    els.dashPlayerClan.textContent = profile.clan?.name || 'No Clan';
    els.dashProfileSource.textContent = formatSourceBadge(profile.source, profile.age_seconds);
    els.dashTrophies.textContent = String(profile.trophies ?? 0);
    els.dashBestTrophies.textContent = String(profile.bestTrophies ?? 0);
    els.dashWl.textContent = `${profile.wins ?? 0} / ${profile.losses ?? 0}`;

    clearEl(els.dashCurrentDeck);
    (profile.currentDeck || []).forEach(c => {
      const slot = document.createElement('div');
      slot.className = `relative rounded-lg border p-0.5 bg-slate-50 ${c.is_evo ? 'border-crEvo ring-1 ring-crEvo' : 'border-slate-200'}`;
      if (c.icon) {
        const img = document.createElement('img');
        img.src = c.icon;
        img.alt = c.name || '';
        img.className = 'w-full h-auto rounded';
        slot.appendChild(img);
      } else {
        const lbl = document.createElement('span');
        lbl.className = 'text-[9px] font-bold block text-center truncate';
        lbl.textContent = c.name || String(c.id);
        slot.appendChild(lbl);
      }
      if (c.is_evo) {
        const badge = document.createElement('span');
        badge.className = 'absolute -top-1 -right-1 bg-crEvo text-white text-[8px] font-black px-1 rounded';
        badge.textContent = 'EVO';
        slot.appendChild(badge);
      }
      els.dashCurrentDeck.appendChild(slot);
    });
  }

  function renderBattlesAudit(data) {
    els.dashBattlesSource.textContent = formatSourceBadge(data.source, data.age_seconds);
    els.dashActualWr.textContent = `${(data.actual_win_rate * 100).toFixed(1)}%`;
    els.dashExpectedWr.textContent = `${(data.expected_win_rate * 100).toFixed(1)}%`;
    els.dashUpsets.textContent = String(data.upset_wins);
    els.dashToughLosses.textContent = String(data.tough_losses);
    els.dashAssumptionNote.textContent = data.assumption_note || '';
    els.dashMatchesCount.textContent = `${data.matches_analyzed} 1v1 matches`;

    clearEl(els.dashBattlesList);
    if (!data.battles || data.battles.length === 0) {
      const empty = document.createElement('div');
      empty.className = 'text-xs text-slate-500 font-semibold py-2';
      empty.textContent = 'No competitive 1v1 battles found in recent battlelog.';
      els.dashBattlesList.appendChild(empty);
      return;
    }

    data.battles.forEach(b => {
      const row = document.createElement('div');
      row.className = 'border border-slate-200 rounded-xl p-2.5 flex items-center justify-between gap-2 flex-wrap bg-slate-50/60 text-xs';

      const left = document.createElement('div');
      left.className = 'flex items-center gap-2 min-w-0';

      const resBadge = document.createElement('span');
      resBadge.className = `font-royale px-2 py-0.5 rounded-lg text-[11px] ${b.result === 'win' ? 'bg-emerald-100 text-emerald-800' : 'bg-rose-100 text-rose-800'}`;
      resBadge.textContent = b.result === 'win' ? 'WIN' : (b.result === 'loss' ? 'LOSS' : 'DRAW');
      left.appendChild(resBadge);

      const meta = document.createElement('div');
      meta.className = 'min-w-0';
      const title = document.createElement('div');
      title.className = 'font-bold text-slate-800';
      title.textContent = `${b.game_mode} (${b.player_crowns}-${b.opponent_crowns}) · Pred ${(b.predicted_win_prob * 100).toFixed(1)}%`;
      const sub = document.createElement('div');
      sub.className = 'text-[11px] text-slate-500 truncate max-w-[340px]';
      sub.textContent = `${parseBattleTime(b.battle_time)} · ${b.top_insight || b.categorical_band}`;
      meta.appendChild(title);
      meta.appendChild(sub);
      left.appendChild(meta);

      const right = document.createElement('div');
      right.className = 'flex items-center gap-2';

      const verdictLabel = document.createElement('span');
      if (b.result === 'win' && b.predicted_win_prob < 0.42) {
        verdictLabel.className = 'font-bold text-[11px] px-2 py-0.5 rounded-full bg-amber-100 text-amber-900 border border-amber-300';
        verdictLabel.textContent = 'Upset Win';
      } else if (b.result === 'loss' && b.predicted_win_prob > 0.58) {
        verdictLabel.className = 'font-bold text-[11px] px-2 py-0.5 rounded-full bg-rose-100 text-rose-900 border border-rose-300';
        verdictLabel.textContent = 'Tough Loss';
      } else {
        verdictLabel.className = 'font-bold text-[11px] px-2 py-0.5 rounded-full bg-slate-100 text-slate-700 border border-slate-200';
        verdictLabel.textContent = 'Expected';
      }
      right.appendChild(verdictLabel);

      const allKnown = [...b.player_deck, ...b.opponent_deck].every(id => window.RoyaleSimulator.hasCard(id));
      const simBtn = document.createElement('button');
      simBtn.type = 'button';
      if (allKnown) {
        simBtn.className = 'font-royale text-[11px] bg-crBlue hover:bg-blue-700 text-white px-2.5 py-1 rounded-lg cursor-pointer';
        simBtn.textContent = '⚔️ Simulate';
        simBtn.addEventListener('click', () => {
          if (data.source === 'sample') showDemoBanner(true);
          switchTab('simulator');
          window.RoyaleSimulator.loadMatchupAndPredict(b.player_deck, b.player_evos, b.opponent_deck, b.opponent_evos);
        });
      } else {
        simBtn.disabled = true;
        simBtn.className = 'font-bold text-[11px] bg-slate-200 text-slate-500 px-2.5 py-1 rounded-lg cursor-not-allowed';
        simBtn.textContent = 'New card outside model vocabulary';
      }
      right.appendChild(simBtn);

      row.appendChild(left);
      row.appendChild(right);
      els.dashBattlesList.appendChild(row);
    });
  }

  els.playerSearchForm.addEventListener('submit', (e) => {
    e.preventDefault();
    if (!els.playerTagInput.value.trim()) return;
    auditPlayer(els.playerTagInput.value);
  });

  els.loadSampleProBtn.addEventListener('click', () => {
    els.playerTagInput.value = '#2PP0U89';
    auditPlayer('#2PP0U89');
  });

  // ========================
  // LIVE CALIBRATION PANEL
  // ========================
  async function loadCalibration() {
    try {
      const lvlOnly = els.calToggle.checked ? 'true' : 'false';
      const data = await apiFetch(`/api/calibration?level_matched_only=${lvlOnly}`, {}, { retryOn401: false });
      const total = data.total_audited_battles || 0;

      if (total < 20) {
        els.calSummary.textContent = `Battles tracked: ${total}`;
        els.calEmptyState.textContent = `Search a few player tags to track at least 20 live 1v1 battles and see how often our odds hit the mark! (Currently ${total}/20)`;
        els.calEmptyState.classList.remove('hidden');
      } else {
        els.calEmptyState.classList.add('hidden');
        els.calSummary.textContent = `Battles tracked: ${total} · Accuracy: ${(data.overall_accuracy * 100).toFixed(1)}%`;
      }

      const binLabelsMap = {
        '[0.3-0.4]': '30%–40% Win Odds',
        '[0.4-0.5]': '40%–50% Win Odds',
        '[0.5-0.6]': '50%–60% Win Odds',
        '[0.6-0.7]': '60%–70% Win Odds',
        '[0.7-0.8]': '70%–80% Win Odds'
      };

      clearEl(els.calBinsList);
      (data.bins || []).forEach(bin => {
        const row = document.createElement('div');
        const lowN = bin.count < 20;
        row.className = `flex items-center justify-between text-xs px-3 py-1.5 rounded-lg border ${lowN ? 'bg-slate-50 border-slate-100 text-slate-400' : 'bg-white border-slate-200 text-slate-800'}`;

        const left = document.createElement('span');
        left.className = 'font-bold';
        left.textContent = binLabelsMap[bin.bin_label] || bin.bin_label;

        const right = document.createElement('span');
        right.className = 'font-semibold';
        if (bin.count > 0) {
          right.textContent = `Actual ${(bin.empirical_win_rate * 100).toFixed(1)}% (${bin.count} games)`;
        } else {
          right.textContent = 'No games yet';
        }

        row.appendChild(left);
        row.appendChild(right);
        els.calBinsList.appendChild(row);
      });
    } catch (_) {}
  }

  els.calToggle.addEventListener('change', loadCalibration);

  // Initialize auth state on load
  refreshMe();
});
