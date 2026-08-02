# Frontend Components Status

This document monitors implementation requirements and status for each visual component.

---

## Component Status Table

| Component | Purpose | Dependencies | Status | Priority | Definition of Done (DoD) | Test Status |
|---|---|---|---|---|---|---|
| **DeckBuilderSlot** | Renders single card space out of 8 | Image element | Todo | High | Render empty/filled states, support hover clean icon | Untested |
| **CardGridPicker** | Modal selectors overlay for card deck | Card library | Todo | High | Trap keyboard focus, filter grid using search query, close on Escape key | Untested |
| **DeckLibraryCard** | Render preset meta decks | Card library | Todo | Medium | Load card names, support hover Copy action | Untested |
| **DeckActionGroup** | Actions bar (Build, Copy, Paste) | clipboard API | Todo | High | Validate clipboard deck IDs, error toast triggers | Untested |
| **PredictionPanel** | Renders matchup predictions dashboard | Win percentage | Todo | High | Animate roll-up number, render green/red color variants | Untested |
| **DeckFeaturesTable** | Render comparative metrics table | Feature engine | Todo | Medium | Delta calculation overlays, expand/collapse toggles | Untested |

---

## Design System Reference
For UI wireframes, states, and responsive specifications, see the canonical [Component Specification](../design/04_component_spec.md).
