/**
 * Clash Royale Matchup Predictor — Application Logic
 * Authentically styled with King Blue, Enemy Red, Trophy Gold, and Elixir Magenta
 * Features: Famous Meta Decks Dropdown, Quick Rivalry Battles, Compact Layout,
 *           Dockable Card Picker, Click-to-Unequip, Evolution Slots 1 & 2
 */

document.addEventListener('DOMContentLoaded', () => {
  // App State
  const state = {
    allCards: [],
    famousDecks: [],      // Array of famous meta decks from /api/famous-decks
    playerDeck: [],       // Array of card objects (max 8)
    opponentDeck: [],     // Array of card objects (max 8)
    p1Evos: new Set(),    // Set of card IDs with active evolution
    p2Evos: new Set(),    // Set of card IDs with active evolution
    activeSide: 'player', // 'player' | 'opponent'
    activeRarity: 'all',  // 'all' | 'common' | 'rare' | 'epic' | 'legendary' | 'champion'
    searchQuery: '',
    isPredicting: false
  };

  // DOM Elements Cache
  const elements = {
    loadingOverlay: document.getElementById('loading-overlay'),
    
    playerDeckCard: document.getElementById('player-deck-card'),
    opponentDeckCard: document.getElementById('opponent-deck-card'),
    playerStatusBadge: document.getElementById('player-status-badge'),
    opponentStatusBadge: document.getElementById('opponent-status-badge'),
    
    playerPresetSelect: document.getElementById('player-preset-select'),
    opponentPresetSelect: document.getElementById('opponent-preset-select'),
    quickRivalriesBar: document.getElementById('quick-rivalries-bar'),

    openCoachBtn: document.getElementById('open-coach-btn'),
    closeCoachBtn: document.getElementById('close-coach-btn'),
    coachModal: document.getElementById('coach-modal'),
    coachDeckPreview: document.getElementById('coach-deck-preview'),
    coachElixirVal: document.getElementById('coach-elixir-val'),
    coachChatHistory: document.getElementById('coach-chat-history'),
    coachChipsContainer: document.getElementById('coach-chips-container'),
    coachForm: document.getElementById('coach-form'),
    coachInput: document.getElementById('coach-input'),
    coachSendBtn: document.getElementById('coach-send-btn'),

    playerPickerDock: document.getElementById('player-picker-dock'),
    opponentPickerDock: document.getElementById('opponent-picker-dock'),
    cardPickerSection: document.getElementById('card-picker-section'),
    pickerTargetTitle: document.getElementById('picker-target-title'),
    pickerDot: document.getElementById('picker-dot'),
    
    playerSlotsRow: document.getElementById('player-slots-row'),
    opponentSlotsRow: document.getElementById('opponent-slots-row'),
    playerElixirVal: document.getElementById('player-elixir-val'),
    opponentElixirVal: document.getElementById('opponent-elixir-val'),
    playerClearBtn: document.getElementById('player-clear-btn'),
    opponentClearBtn: document.getElementById('opponent-clear-btn'),
    
    battleBtn: document.getElementById('battle-btn'),
    
    predictionSection: document.getElementById('prediction-section'),
    resultVerdict: document.getElementById('result-verdict'),
    meterP1Text: document.getElementById('meter-p1-text'),
    meterP2Text: document.getElementById('meter-p2-text'),
    meterP1Fill: document.getElementById('meter-p1-fill'),
    meterP2Fill: document.getElementById('meter-p2-fill'),
    commentaryEmote: document.getElementById('commentary-emote'),
    commentaryMessage: document.getElementById('commentary-message'),
    
    searchInput: document.getElementById('search-input'),
    rarityPills: document.getElementById('rarity-pills'),
    libraryGrid: document.getElementById('library-grid')
  };

  // Clash Royale Memes & Emote Responses
  const EMOTE_REACTIONS = [
    { min: 0.70, emote: '👑', verdict: 'Decisively Favored', class: 'verdict-strongly-favored', msg: "HE HE HE HAW! 👑 Absolute hard-counter! Opponent has virtually zero chance." },
    { min: 0.58, emote: '⚔️', verdict: 'Strongly Favored', class: 'verdict-strongly-favored', msg: "GOOD LUCK! 🍀 High tactical advantage across win conditions and counters." },
    { min: 0.52, emote: '👍', verdict: 'Slightly Favored', class: 'verdict-slightly-favored', msg: "WELL PLAYED! ⚔️ Small edge. Stick to your defensive cycle." },
    { min: 0.48, emote: '🎲', verdict: 'Even Matchup', class: 'verdict-even', msg: "IT'S ANYONE'S GAME! 🎲 50/50 toss-up. Placement and elixir trades decide this." },
    { min: 0.42, emote: '😬', verdict: 'Slightly Unfavored', class: 'verdict-slightly-unfavored', msg: "GRRR! 😤 Harder matchup. Punish their elixir over-commitments!" },
    { min: 0.30, emote: '💀', verdict: 'Strongly Unfavored', class: 'verdict-strongly-unfavored', msg: "YIKES! 💀 Heavy disadvantage. Turtle up and rely on double elixir defense!" },
    { min: 0.00, emote: '😭', verdict: 'Decisively Unfavored', class: 'verdict-strongly-unfavored', msg: "UH OH! 😭 Unviable deck structure or total counter. Good luck surviving!" }
  ];

  function getVerdictData(prob) {
    for (const r of EMOTE_REACTIONS) {
      if (prob >= r.min) return r;
    }
    return EMOTE_REACTIONS[EMOTE_REACTIONS.length - 1];
  }

  // Initialize
  init();

  async function init() {
    setupEventListeners();
    await loadCards();
    await loadFamousDecks();
    renderLibraryGrid();
    dockPickerUnderActiveDeck();
    updateUI();
  }

  // Setup Event Listeners
  function setupEventListeners() {
    // Switch active deck to Player
    elements.playerDeckCard.addEventListener('click', (e) => {
      if (e.target.closest('#player-clear-btn') || e.target.closest('#player-preset-select') || e.target.closest('.card-slot.filled-slot') || e.target.closest('.evo-toggle-btn')) return;
      setActiveSide('player');
    });

    // Switch active deck to Opponent
    elements.opponentDeckCard.addEventListener('click', (e) => {
      if (e.target.closest('#opponent-clear-btn') || e.target.closest('#opponent-preset-select') || e.target.closest('.card-slot.filled-slot') || e.target.closest('.evo-toggle-btn')) return;
      setActiveSide('opponent');
    });

    // Preset dropdown for Player
    if (elements.playerPresetSelect) {
      elements.playerPresetSelect.addEventListener('change', (e) => {
        const deckId = e.target.value;
        if (deckId) {
          applyPresetDeck('player', deckId);
          e.target.value = ''; // Reset dropdown display
        }
      });
    }

    // Preset dropdown for Opponent
    if (elements.opponentPresetSelect) {
      elements.opponentPresetSelect.addEventListener('change', (e) => {
        const deckId = e.target.value;
        if (deckId) {
          applyPresetDeck('opponent', deckId);
          e.target.value = ''; // Reset dropdown display
        }
      });
    }

    // Quick rivalries buttons
    if (elements.quickRivalriesBar) {
      elements.quickRivalriesBar.addEventListener('click', (e) => {
        const btn = e.target.closest('.quick-rivalry-btn');
        if (!btn) return;
        const p1 = btn.dataset.p1;
        const p2 = btn.dataset.p2;
        if (p1 && p2) {
          applyPresetDeck('player', p1);
          applyPresetDeck('opponent', p2);
        }
      });
    }

    // Clear Player Deck
    elements.playerClearBtn.addEventListener('click', (e) => {
      e.stopPropagation();
      state.playerDeck = [];
      state.p1Evos.clear();
      updateUI();
      hidePrediction();
    });

    // Clear Opponent Deck
    elements.opponentClearBtn.addEventListener('click', (e) => {
      e.stopPropagation();
      state.opponentDeck = [];
      state.p2Evos.clear();
      updateUI();
      hidePrediction();
    });

    // Search input
    elements.searchInput.addEventListener('input', (e) => {
      state.searchQuery = e.target.value.toLowerCase().trim();
      filterLibrary();
    });

    // Rarity filter pills
    elements.rarityPills.addEventListener('click', (e) => {
      const pill = e.target.closest('.rarity-pill');
      if (!pill) return;
      
      elements.rarityPills.querySelectorAll('.rarity-pill').forEach(p => {
        p.classList.remove('active', 'ring-2', 'ring-offset-1');
      });
      pill.classList.add('active', 'ring-2', 'ring-offset-1');
      state.activeRarity = pill.dataset.rarity;
      filterLibrary();
    });

    // Battle prediction trigger
    elements.battleBtn.addEventListener('click', runPrediction);

    // Coach Royale Modal Triggers
    if (elements.openCoachBtn) {
      elements.openCoachBtn.addEventListener('click', openCoach);
    }
    if (elements.closeCoachBtn) {
      elements.closeCoachBtn.addEventListener('click', closeCoach);
    }
    if (elements.coachModal) {
      elements.coachModal.addEventListener('click', (e) => {
        if (e.target === elements.coachModal) closeCoach();
      });
    }
    if (elements.coachForm) {
      elements.coachForm.addEventListener('submit', (e) => {
        e.preventDefault();
        handleCoachSubmit();
      });
    }
    if (elements.coachChipsContainer) {
      elements.coachChipsContainer.addEventListener('click', (e) => {
        const chip = e.target.closest('.coach-chip');
        if (chip && chip.dataset.query) {
          sendCoachQuery(chip.dataset.query);
        }
      });
    }
  }

  // Load cards from backend API
  async function loadCards() {
    try {
      showLoading(true);
      const res = await fetch('/api/cards');
      if (!res.ok) throw new Error('API request failed');
      const data = await res.json();
      
      state.allCards = Object.values(data);
      
      // Sort by elixir cost ascending, then by alphabetical name
      state.allCards.sort((a, b) => {
        const elA = (typeof a.elixir === 'number') ? a.elixir : 99;
        const elB = (typeof b.elixir === 'number') ? b.elixir : 99;
        if (elA !== elB) return elA - elB;
        return a.name.localeCompare(b.name);
      });
    } catch (err) {
      console.error('Failed to load card library:', err);
      elements.libraryGrid.innerHTML = `
        <div style="grid-column: 1/-1; text-align: center; color: #dc2626; padding: 1.5rem; font-weight: bold;">
          Failed to load Clash Royale cards. Ensure the backend server is running.
        </div>
      `;
    } finally {
      showLoading(false);
    }
  }

  // Load famous meta decks from backend API
  async function loadFamousDecks() {
    try {
      const res = await fetch('/api/famous-decks');
      if (!res.ok) throw new Error('Failed to load famous decks');
      state.famousDecks = await res.json();
      populatePresetDropdowns();
    } catch (err) {
      console.warn('Could not load famous decks:', err);
    }
  }

  // Populate preset dropdowns with grouped categories
  function populatePresetDropdowns() {
    if (!state.famousDecks || state.famousDecks.length === 0) return;

    const categories = {
      'Cycle': '⚡ Fast Cycle Decks',
      'Bait': '🛡️ Spell Bait Decks',
      'Bridge Spam': '⚔️ Bridge Spam Decks',
      'Beatdown': '💥 Heavy Beatdown Decks',
      'Control': '🎯 Control Decks',
      'Siege': '🏰 Siege Decks'
    };

    const buildOptions = (placeholder) => {
      let html = `<option value="" disabled selected>${placeholder}</option>`;
      for (const [catKey, catLabel] of Object.entries(categories)) {
        const inCat = state.famousDecks.filter(d => d.category === catKey);
        if (inCat.length > 0) {
          html += `<optgroup label="${catLabel}">`;
          for (const d of inCat) {
            html += `<option value="${d.id}">${d.name} (${d.avg_elixir}💧)</option>`;
          }
          html += `</optgroup>`;
        }
      }
      return html;
    };

    if (elements.playerPresetSelect) {
      elements.playerPresetSelect.innerHTML = buildOptions('⚡ Famous Decks...');
    }
    if (elements.opponentPresetSelect) {
      elements.opponentPresetSelect.innerHTML = buildOptions('⚡ Famous Decks...');
    }
  }

  // Apply a Famous Deck to Player or Opponent
  function applyPresetDeck(side, deckId) {
    const preset = state.famousDecks.find(d => d.id === deckId);
    if (!preset) return;

    const cardsMap = new Map(state.allCards.map(c => [c.id, c]));
    const deckCards = preset.card_ids.map(cid => cardsMap.get(cid)).filter(Boolean);

    if (deckCards.length !== 8) {
      console.error('Preset card count mismatch:', preset.name);
      return;
    }

    if (side === 'player') {
      state.playerDeck = [...deckCards];
      state.p1Evos = new Set(preset.evo_ids || []);
      setActiveSide('opponent'); // Move to opponent so user can build next
    } else {
      state.opponentDeck = [...deckCards];
      state.p2Evos = new Set(preset.evo_ids || []);
      setActiveSide('player');
    }

    updateUI();
    hidePrediction();
  }

  // Dock Card Picker directly under whichever deck is currently active
  function dockPickerUnderActiveDeck() {
    if (state.activeSide === 'player') {
      elements.playerPickerDock.appendChild(elements.cardPickerSection);
      elements.pickerTargetTitle.textContent = 'ADDING CARDS TO: YOUR DECK (BLUE KING)';
      elements.pickerTargetTitle.className = 'font-royale text-sm uppercase tracking-wide text-crBlue';
      if (elements.pickerDot) elements.pickerDot.className = 'w-2.5 h-2.5 rounded-full bg-crBlue animate-pulse';
    } else {
      elements.opponentPickerDock.appendChild(elements.cardPickerSection);
      elements.pickerTargetTitle.textContent = 'ADDING CARDS TO: OPPONENT DECK (RED KING)';
      elements.pickerTargetTitle.className = 'font-royale text-sm uppercase tracking-wide text-crRed';
      if (elements.pickerDot) elements.pickerDot.className = 'w-2.5 h-2.5 rounded-full bg-crRed animate-pulse';
    }
  }

  // Change editing side
  function setActiveSide(side) {
    if (state.activeSide === side) return;
    state.activeSide = side;

    if (side === 'player') {
      elements.playerDeckCard.classList.add('player-active');
      elements.playerDeckCard.classList.remove('border-slate-200');
      elements.playerDeckCard.classList.add('border-crBlue');

      elements.opponentDeckCard.classList.remove('opponent-active');
      elements.opponentDeckCard.classList.add('border-slate-200');
      elements.opponentDeckCard.classList.remove('border-crRed');

      elements.playerStatusBadge.textContent = 'CURRENTLY EDITING';
      elements.playerStatusBadge.className = 'font-royale text-[11px] bg-blue-100 text-blue-800 border border-blue-200 px-2.5 py-0.5 rounded-full transition-all';

      elements.opponentStatusBadge.textContent = 'CLICK TO EDIT';
      elements.opponentStatusBadge.className = 'font-royale text-[11px] bg-slate-100 text-slate-600 border border-slate-200 px-2.5 py-0.5 rounded-full transition-all';
    } else {
      elements.opponentDeckCard.classList.add('opponent-active');
      elements.opponentDeckCard.classList.remove('border-slate-200');
      elements.opponentDeckCard.classList.add('border-crRed');

      elements.playerDeckCard.classList.remove('player-active');
      elements.playerDeckCard.classList.add('border-slate-200');
      elements.playerDeckCard.classList.remove('border-crBlue');

      elements.opponentStatusBadge.textContent = 'CURRENTLY EDITING';
      elements.opponentStatusBadge.className = 'font-royale text-[11px] bg-red-100 text-red-800 border border-red-200 px-2.5 py-0.5 rounded-full transition-all';

      elements.playerStatusBadge.textContent = 'CLICK TO EDIT';
      elements.playerStatusBadge.className = 'font-royale text-[11px] bg-slate-100 text-slate-600 border border-slate-200 px-2.5 py-0.5 rounded-full transition-all';
    }

    // Move picker right under the active deck
    dockPickerUnderActiveDeck();

    // Crucial: Update card checkmarks based on the newly active deck!
    updateLibraryDimmedStates();
  }

  // Render the 122 card tiles in the library
  function renderLibraryGrid() {
    elements.libraryGrid.innerHTML = '';
    
    state.allCards.forEach(card => {
      const cardEl = document.createElement('div');
      cardEl.className = 'library-card';
      cardEl.dataset.cardId = card.id;
      cardEl.dataset.rarity = (card.rarity || 'common').toLowerCase();
      cardEl.dataset.name = card.name.toLowerCase();
      
      const hasEvo = Boolean(card.evolution_icon_url);
      const evoText = hasEvo ? ' · ⚡ Evolution Available' : '';
      cardEl.title = `${card.name} (${card.elixir ?? '?'} Elixir · ${card.rarity}${evoText})`;

      const elixirDisplay = card.elixir !== null && card.elixir !== undefined ? card.elixir : '?';
      const evoBadgeHtml = hasEvo ? `<div class="evo-badge-indicator" title="Evolution Available"></div>` : '';

      cardEl.innerHTML = `
        <img src="${card.icon_url}" alt="${card.name}" loading="lazy" onerror="this.style.opacity='0.2'">
        <div class="card-elixir-badge">${elixirDisplay}</div>
        ${evoBadgeHtml}
      `;

      cardEl.addEventListener('click', () => handleLibraryCardClick(card));
      elements.libraryGrid.appendChild(cardEl);
    });
  }

  // Handle clicking a card in the library
  // FEATURE: Clicking a card already in the active deck UNEQUIPS it immediately!
  function handleLibraryCardClick(card) {
    const currentDeck = state.activeSide === 'player' ? state.playerDeck : state.opponentDeck;
    const currentEvos = state.activeSide === 'player' ? state.p1Evos : state.p2Evos;
    
    // Check if card is ALREADY in the active deck -> UNEQUIP IT!
    const existingIndex = currentDeck.findIndex(c => c.id === card.id);
    if (existingIndex !== -1) {
      removeCard(state.activeSide, existingIndex);
      return;
    }

    // Check if current deck is already full (max 8)
    if (currentDeck.length >= 8) {
      // If player deck is full and opponent deck has room, auto-switch to opponent
      if (state.activeSide === 'player' && state.opponentDeck.length < 8) {
        setActiveSide('opponent');
        handleLibraryCardClick(card);
      }
      return;
    }

    // Target slot index
    const targetSlotIndex = currentDeck.length;

    // Add card to active deck
    currentDeck.push(card);

    // If placed in slot 0 or 1, and the card has an evolution, default to EVO ON
    if (targetSlotIndex < 2 && card.evolution_icon_url) {
      currentEvos.add(card.id);
    }

    // Auto-switch to other deck when reaching 8 cards
    if (currentDeck.length === 8) {
      const otherDeck = state.activeSide === 'player' ? state.opponentDeck : state.playerDeck;
      if (otherDeck.length < 8) {
        setActiveSide(state.activeSide === 'player' ? 'opponent' : 'player');
      }
    }

    updateUI();
    hidePrediction();
  }

  // Toggle Evolution state on slot 0 or 1
  function toggleEvo(side, index) {
    const deck = side === 'player' ? state.playerDeck : state.opponentDeck;
    const evos = side === 'player' ? state.p1Evos : state.p2Evos;
    const card = deck[index];
    
    if (!card || !card.evolution_icon_url) return;

    if (evos.has(card.id)) {
      evos.delete(card.id);
    } else {
      evos.add(card.id);
    }

    updateUI();
    hidePrediction();
  }

  // Remove / Unequip card from deck
  function removeCard(side, index) {
    const deck = side === 'player' ? state.playerDeck : state.opponentDeck;
    const evos = side === 'player' ? state.p1Evos : state.p2Evos;

    if (index >= 0 && index < deck.length) {
      const removedCard = deck[index];
      if (removedCard) {
        evos.delete(removedCard.id);
      }
      deck.splice(index, 1);
      
      // Any card pushed past slot 1 cannot remain evolved
      const validEvoCardIds = new Set(deck.slice(0, 2).map(c => c.id));
      for (const eid of Array.from(evos)) {
        if (!validEvoCardIds.has(eid)) {
          evos.delete(eid);
        }
      }

      setActiveSide(side);
      updateUI();
      hidePrediction();
    }
  }

  // Update card dimmed / active state: Mark cards in the CURRENT active deck with a checkmark
  function updateLibraryDimmedStates() {
    const currentDeck = state.activeSide === 'player' ? state.playerDeck : state.opponentDeck;
    const currentDeckCardIds = new Set(currentDeck.map(c => c.id));

    elements.libraryGrid.querySelectorAll('.library-card').forEach(tile => {
      const cardId = parseInt(tile.dataset.cardId, 10);
      if (currentDeckCardIds.has(cardId)) {
        tile.classList.add('in-active-deck');
        tile.title = `${tile.dataset.name} · Click to unequip`;
      } else {
        tile.classList.remove('in-active-deck');
        tile.title = `${tile.dataset.name} · Click to add`;
      }
    });
  }

  // Filter library by rarity tab and search query
  function filterLibrary() {
    const tiles = elements.libraryGrid.querySelectorAll('.library-card');
    
    tiles.forEach(tile => {
      const matchesRarity = state.activeRarity === 'all' || tile.dataset.rarity === state.activeRarity;
      const matchesSearch = !state.searchQuery || tile.dataset.name.includes(state.searchQuery);
      
      tile.style.display = (matchesRarity && matchesSearch) ? 'block' : 'none';
    });
  }

  // Update all UI components
  function updateUI() {
    renderDeckRow('player', state.playerDeck, state.p1Evos, elements.playerSlotsRow);
    renderDeckRow('opponent', state.opponentDeck, state.p2Evos, elements.opponentSlotsRow);

    updateElixirAverage('player');
    updateElixirAverage('opponent');

    updateLibraryDimmedStates();

    // Battle button state
    const ready = state.playerDeck.length === 8 && state.opponentDeck.length === 8;
    elements.battleBtn.disabled = !ready;
  }

  // Render horizontal 8-slot row with evolution slots 1 & 2
  function renderDeckRow(side, deck, evos, container) {
    const slotElements = container.querySelectorAll('.card-slot');
    
    for (let i = 0; i < 8; i++) {
      const slot = slotElements[i];
      const card = deck[i];
      const isEvoSlot = (i < 2);

      let slotClasses = isEvoSlot ? 'card-slot evo-slot' : 'card-slot';

      if (card) {
        const hasEvoOption = isEvoSlot && Boolean(card.evolution_icon_url);
        const isEvolved = hasEvoOption && evos.has(card.id);

        slotClasses += ' filled-slot';
        if (isEvolved) {
          slotClasses += ' is-evolved';
        }

        slot.className = slotClasses;
        slot.dataset.rarity = (card.rarity || 'common').toLowerCase();
        
        const displayImage = (isEvolved && card.evolution_icon_url) ? card.evolution_icon_url : card.icon_url;
        const elixirDisplay = card.elixir !== null && card.elixir !== undefined ? card.elixir : '?';

        let evoToggleHtml = '';
        if (hasEvoOption) {
          const evoStatusClass = isEvolved ? '' : 'evo-off';
          const evoStatusLabel = isEvolved ? '⚡ EVO' : 'EVO OFF';
          evoToggleHtml = `
            <div class="evo-toggle-btn ${evoStatusClass}" data-side="${side}" data-index="${i}" title="Toggle Evolution">
              ${evoStatusLabel}
            </div>
          `;
        }

        slot.innerHTML = `
          <img src="${displayImage}" alt="${card.name}">
          <div class="card-elixir-badge">${elixirDisplay}</div>
          <div class="remove-hint">✕</div>
          ${evoToggleHtml}
        `;

        // Click slot to unequip / remove
        slot.onclick = (e) => {
          if (e.target.closest('.evo-toggle-btn')) {
            e.stopPropagation();
            toggleEvo(side, i);
            return;
          }
          removeCard(side, i);
        };
        slot.title = `Click to unequip ${card.name}`;
      } else {
        slotClasses += ' empty-slot';
        slot.className = slotClasses;
        slot.removeAttribute('data-rarity');
        slot.innerHTML = `<span class="slot-placeholder">+</span>`;
        slot.onclick = () => setActiveSide(side);
        slot.title = `Empty slot — click to edit ${side === 'player' ? 'Your Deck' : 'Opponent Deck'}`;
      }
    }
  }

  // Calculate average elixir
  function updateElixirAverage(side) {
    const deck = side === 'player' ? state.playerDeck : state.opponentDeck;
    const target = side === 'player' ? elements.playerElixirVal : elements.opponentElixirVal;

    if (deck.length === 0) {
      target.textContent = '0.0';
      return;
    }

    const validElixirs = deck
      .filter(c => typeof c.elixir === 'number')
      .map(c => c.elixir);

    if (validElixirs.length === 0) {
      target.textContent = '0.0';
      return;
    }

    const sum = validElixirs.reduce((acc, el) => acc + el, 0);
    const avg = (sum / deck.length).toFixed(1);
    target.textContent = avg;
  }

  // Execute Neural Network + Deck Composition Matchup Prediction
  async function runPrediction() {
    if (state.playerDeck.length !== 8 || state.opponentDeck.length !== 8) return;

    try {
      showLoading(true);
      
      const payload = {
        p1_deck: state.playerDeck.map(c => c.id),
        p2_deck: state.opponentDeck.map(c => c.id),
        p1_evos: Array.from(state.p1Evos),
        p2_evos: Array.from(state.p2Evos),
        trophy_diff: 0.0 // Pure intrinsic deck matchup
      };

      const res = await fetch('/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
      });

      if (!res.ok) throw new Error('Prediction API error');
      
      const data = await res.json();
      displayPrediction(data);
    } catch (err) {
      console.error('Matchup prediction failed:', err);
      alert('Prediction request failed. Check server status.');
    } finally {
      showLoading(false);
    }
  }

  // Display Result with Dual-Bar Animation, Insights, and Emote
  function displayPrediction(data) {
    const p1Prob = data.win_probability;
    const p2Prob = 1.0 - p1Prob;

    const p1Pct = (p1Prob * 100).toFixed(1);
    const p2Pct = (p2Prob * 100).toFixed(1);

    const verdictData = getVerdictData(p1Prob);

    // Show section
    elements.predictionSection.classList.add('visible');
    elements.predictionSection.scrollIntoView({ behavior: 'smooth', block: 'nearest' });

    // Verdict Badge
    elements.resultVerdict.className = `font-royale text-xs px-3.5 py-1 rounded-full text-white shadow-sm ${verdictData.class}`;
    elements.resultVerdict.textContent = verdictData.verdict;

    // Meter Text
    elements.meterP1Text.textContent = `YOUR WIN CHANCE: ${p1Pct}%`;
    elements.meterP2Text.textContent = `OPPONENT: ${p2Pct}%`;

    // Meter Width Animation
    elements.meterP1Fill.style.width = `${p1Pct}%`;
    elements.meterP1Fill.textContent = `${p1Pct}%`;
    elements.meterP2Fill.style.width = `${p2Pct}%`;
    elements.meterP2Fill.textContent = `${p2Pct}%`;

    // Emote & Commentary Box with Insights
    elements.commentaryEmote.textContent = verdictData.emote;
    
    let messageText = `<div class="font-royale text-sm md:text-base text-slate-800 mb-1">${verdictData.msg}</div>`;
    if (data.insights && data.insights.length > 0) {
      messageText += `<div class="text-xs text-slate-600 font-semibold space-y-0.5 mt-2 pt-2 border-t border-slate-200">`;
      data.insights.forEach(ins => {
        messageText += `<div>💡 ${ins}</div>`;
      });
      messageText += `</div>`;
    }
    elements.commentaryMessage.innerHTML = messageText;
  }

  function hidePrediction() {
    elements.predictionSection.classList.remove('visible');
  }

  function showLoading(show) {
    if (show) {
      elements.loadingOverlay.classList.add('visible');
    } else {
      elements.loadingOverlay.classList.remove('visible');
    }
  }

  // =========================================================================
  // COACH ROYALE CHATBOT CONTROLLER
  // =========================================================================
  function openCoach() {
    if (!elements.coachModal) return;
    elements.coachModal.classList.remove('hidden');
    elements.coachModal.classList.add('flex');
    renderCoachDeckPreview();
    
    // If chat is empty, show welcoming intro
    if (elements.coachChatHistory.children.length === 0) {
      appendCoachMessage(
        "### 👑 Greetings, Challenger! I am Coach Royale.\n\n" +
        "I am actively monitoring **Your Deck** (" + state.playerDeck.length + "/8 cards equipped).\n\n" +
        "Ask me about card feasibility (e.g. *'Is using Arrows feasible in this deck?'*), " +
        "counter strategies (e.g. *'How do I defend Mega Knight?'*), or deck balance!",
        [
          "Is using Arrows feasible in this deck?",
          "How do I defend Mega Knight?",
          "What is my deck's biggest weakness?",
          "Can I swap a card for better defense?"
        ]
      );
    }
    
    if (elements.coachInput) {
      setTimeout(() => elements.coachInput.focus(), 100);
    }
  }

  function closeCoach() {
    if (!elements.coachModal) return;
    elements.coachModal.classList.add('hidden');
    elements.coachModal.classList.remove('flex');
  }

  function renderCoachDeckPreview() {
    if (!elements.coachDeckPreview) return;
    elements.coachDeckPreview.innerHTML = '';
    
    if (state.playerDeck.length === 0) {
      elements.coachDeckPreview.innerHTML = '<span class="text-[11px] text-slate-400 italic">No cards equipped yet</span>';
      elements.coachElixirVal.textContent = '0.0';
      return;
    }

    state.playerDeck.forEach((card, idx) => {
      const isEvo = idx < 2 && state.p1Evos.has(card.id);
      const chip = document.createElement('div');
      chip.className = 'w-6 h-7 rounded border border-slate-300 relative overflow-hidden bg-white shadow-xs';
      chip.title = `${card.name} (${card.elixir ?? '?'}💧)`;
      
      const imgUrl = (isEvo && card.evolution_icon_url) ? card.evolution_icon_url : card.icon_url;
      chip.innerHTML = `<img src="${imgUrl}" alt="${card.name}" class="w-full h-full object-cover">`;
      elements.coachDeckPreview.appendChild(chip);
    });

    const elixirs = state.playerDeck.filter(c => typeof c.elixir === 'number').map(c => c.elixir);
    const avg = elixirs.length > 0 ? (elixirs.reduce((a, b) => a + b, 0) / state.playerDeck.length).toFixed(1) : '0.0';
    elements.coachElixirVal.textContent = avg;
  }

  function handleCoachSubmit() {
    const text = elements.coachInput.value.trim();
    if (!text) return;
    elements.coachInput.value = '';
    sendCoachQuery(text);
  }

  async function sendCoachQuery(query) {
    appendUserMessage(query);
    
    // Add loading indicator
    const loadingId = 'coach-loading-' + Date.now();
    const loadingEl = document.createElement('div');
    loadingEl.id = loadingId;
    loadingEl.className = 'flex items-start gap-2 max-w-[85%]';
    loadingEl.innerHTML = `
      <div class="w-7 h-7 bg-amber-400 text-amber-950 font-black rounded-lg flex items-center justify-center text-sm shrink-0 shadow-sm">👑</div>
      <div class="bg-white border border-slate-200 text-slate-600 rounded-2xl rounded-tl-sm p-3 shadow-sm text-xs flex items-center gap-2">
        <span class="w-2 h-2 rounded-full bg-amber-500 animate-ping"></span>
        <span>Coach Royale is analyzing the arena...</span>
      </div>
    `;
    elements.coachChatHistory.appendChild(loadingEl);
    elements.coachChatHistory.scrollTop = elements.coachChatHistory.scrollHeight;

    try {
      const payload = {
        message: query,
        deck: state.playerDeck.map(c => c.id),
        evos: Array.from(state.p1Evos)
      };

      const res = await fetch('/api/coach/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
      });

      if (!res.ok) throw new Error('Coach API response error');
      const data = await res.json();
      
      const loader = document.getElementById(loadingId);
      if (loader) loader.remove();

      appendCoachMessage(data.response, data.quick_suggestions);
    } catch (err) {
      console.error('Coach request failed:', err);
      const loader = document.getElementById(loadingId);
      if (loader) loader.remove();
      appendCoachMessage("⚠️ *Unable to reach Coach Royale. Please check server connectivity.*", [
        "Is using Arrows feasible in this deck?",
        "Diagnose my current deck"
      ]);
    }
  }

  function appendUserMessage(text) {
    const msgEl = document.createElement('div');
    msgEl.className = 'flex items-start justify-end gap-2 self-end ml-auto max-w-[85%]';
    msgEl.innerHTML = `
      <div class="bg-blue-600 text-white rounded-2xl rounded-tr-sm p-3 shadow-sm text-xs font-medium leading-relaxed">
        ${escapeHtml(text)}
      </div>
      <div class="w-7 h-7 bg-blue-100 text-blue-800 font-black rounded-lg flex items-center justify-center text-xs shrink-0 border border-blue-200">YOU</div>
    `;
    elements.coachChatHistory.appendChild(msgEl);
    elements.coachChatHistory.scrollTop = elements.coachChatHistory.scrollHeight;
  }

  function appendCoachMessage(markdownText, suggestions) {
    const msgEl = document.createElement('div');
    msgEl.className = 'flex items-start gap-2 max-w-[90%] mr-auto';
    msgEl.innerHTML = `
      <div class="w-7 h-7 bg-gradient-to-b from-amber-300 to-amber-500 text-amber-950 font-black rounded-lg flex items-center justify-center text-sm shrink-0 shadow-sm border border-amber-300">👑</div>
      <div class="bg-white border border-slate-200 text-slate-800 rounded-2xl rounded-tl-sm p-3.5 shadow-sm text-xs leading-relaxed space-y-1">
        ${formatMarkdown(markdownText)}
      </div>
    `;
    elements.coachChatHistory.appendChild(msgEl);
    elements.coachChatHistory.scrollTop = elements.coachChatHistory.scrollHeight;

    // Render suggestion chips
    renderCoachChips(suggestions || []);
  }

  function renderCoachChips(suggestions) {
    if (!elements.coachChipsContainer) return;
    elements.coachChipsContainer.innerHTML = '';
    
    if (suggestions.length === 0) return;

    suggestions.forEach(s => {
      const chip = document.createElement('button');
      chip.type = 'button';
      chip.className = 'coach-chip font-bold text-[11px] bg-white hover:bg-amber-50 text-slate-700 hover:text-amber-950 border border-slate-200 hover:border-amber-300 px-2.5 py-1 rounded-full shadow-2xs transition-all cursor-pointer';
      chip.dataset.query = s;
      chip.textContent = `💡 ${s}`;
      elements.coachChipsContainer.appendChild(chip);
    });
  }

  function escapeHtml(str) {
    return str
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;');
  }

  function formatMarkdown(text) {
    return text
      .replace(/^### (.*$)/gim, '<h4 class="font-royale text-sm text-amber-950 mt-1 mb-0.5">$1</h4>')
      .replace(/^#### (.*$)/gim, '<h5 class="font-bold text-xs text-slate-800 mt-1 mb-0.5">$1</h5>')
      .replace(/\*\*(.*?)\*\*/g, '<strong class="font-bold text-slate-900">$1</strong>')
      .replace(/\*(.*?)\*/g, '<em class="italic text-slate-700">$1</em>')
      .replace(/`([^`]+)`/g, '<code class="bg-amber-100 text-amber-950 px-1 py-0.5 rounded text-[11px] font-mono border border-amber-200">$1</code>')
      .replace(/^- (.*$)/gim, '<div class="flex items-start gap-1.5 ml-1 my-0.5 text-slate-700"><span class="text-amber-500">•</span><span>$1</span></div>')
      .replace(/\n\n/g, '<div class="h-1.5"></div>')
      .replace(/\n/g, '<br>');
  }

  // Public bridge for v2 Dashboard & Saved Decks
  window.RoyaleSimulator = {
    hasCard: (cid) => state.allCards.some(c => Number(c.id) === Number(cid)),
    getCard: (cid) => state.allCards.find(c => Number(c.id) === Number(cid)) || null,
    getDeckPayload: (side) => {
      const deck = side === 'player' ? state.playerDeck : state.opponentDeck;
      const evos = side === 'player' ? state.p1Evos : state.p2Evos;
      return {
        card_ids: deck.map(c => Number(c.id)),
        evo_ids: Array.from(evos).map(Number)
      };
    },
    loadSingleDeck: (side, cardIds, evoIds = []) => {
      const cards = cardIds.map(id => state.allCards.find(c => Number(c.id) === Number(id))).filter(Boolean);
      if (cards.length !== 8) return false;
      if (side === 'player') {
        state.playerDeck = cards;
        state.p1Evos = new Set(evoIds.map(Number));
        renderDeck('player');
      } else {
        state.opponentDeck = cards;
        state.p2Evos = new Set(evoIds.map(Number));
        renderDeck('opponent');
      }
      updateBattleButtonState();
      return true;
    },
    loadMatchupAndPredict: (p1Ids, p1Evos, p2Ids, p2Evos) => {
      const ok1 = window.RoyaleSimulator.loadSingleDeck('player', p1Ids, p1Evos);
      const ok2 = window.RoyaleSimulator.loadSingleDeck('opponent', p2Ids, p2Evos);
      if (ok1 && ok2) runPrediction();
    }
  };
});
