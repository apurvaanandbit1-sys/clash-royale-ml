# Coding Standards & Guidelines

This document outlines the coding standards, patterns, and conventions governing this repository.

---

## 1. Naming Conventions

### File & Folder Naming
- **React Components**: PascalCase (e.g. `DeckBuilderSlot.jsx`)
- **JavaScript Helpers/Services**: camelCase (e.g. `clipboard.js`)
- **CSS Modules/Stylesheets**: camelCase or kebab-case (e.g. `deckBuilder.module.css`)
- **Python Code**: snake_case (e.g. `train_matchup_test.py`)
- **YAML Configs**: snake_case (e.g. `dataset_config.yaml`)

### Code Symbols
- **JavaScript/TypeScript Variables & Functions**: camelCase (e.g. `const winProbability = 0.58;`)
- **React Component Classes/Functions**: PascalCase (e.g. `function PredictionPanel() {}`)
- **Python Variables & Functions**: snake_case (e.g. `def val_epoch(self):`)
- **Constants (JS/Python)**: UPPER_SNAKE_CASE (e.g. `const MAX_CARDS = 8;`)

---

## 2. React (Frontend) Conventions
- **Functional Components**: Always write functional components with hooks. Avoid class components.
- **Strict Prop Validation**: Define TypeScript interfaces or run PropType validations for every input.
- **CSS Modules**: Use CSS Modules or scoped CSS variable styles rather than global style sheets to prevent rule leakage.
- **Side Effects**: Limit side effects inside rendering routines. Keep effects localized to `useEffect` or state actions.
- **De-duplication**: Reuse components like `DeckSlotGrid` for both player and opponent columns rather than replicating markup.

---

## 3. FastAPI & Python Conventions
- **PEP 8 Compliance**: Follow PEP 8 style standards for formatting.
- **Explicit Typing**: Enforce type hints on all function parameters and return targets (e.g. `def get_card_name(card_id: int) -> str:`).
- **Pydantic Validation**: Use Pydantic schemas (`PredictRequest`, `PredictResponse`) for request/response serialization.
- **Error Handling**: Raise `HTTPException` with specific HTTP status codes and detail descriptors rather than return empty/none values.
- **Docstrings**: Document classes and public helper functions using clean Sphinx or Google style docstrings.

---

## 4. Accessibility (a11y) Conventions
- **Semantic HTML**: Use proper HTML5 elements (`<article>`, `<section>`, `<nav>`, `<button>`) instead of generic `<div>` containers for actions.
- **Keyboard Navigation**: Ensure modal picker (`CardGridPicker`) traps focus when active, and allows closing with the `Escape` key.
- **ARIA Labels**: Set unique `aria-label` tags for icon buttons (like the clear 'x' button inside `DeckBuilderSlot`).
- **Contrast**: Follow WCAG AA contrast ratios (minimum 4.5:1 for normal text) for card details and probability meters.

---

## 5. Testing & Documentation
- **Tests**: Keep test scripts matching folder names: unit tests in `tests/backend/` or `tests/frontend/`. Run validation checks on datasets.
- **Documentation**: All new documentation must reside in `docs/` and be linked clearly in `README.md` or `ARCHITECTURE.md`. Do not duplicate canonical spec items.
