# Visual Design Tokens

These tokens consolidate the visual standards of the Clash Royale Analytics Platform, derived from the canonical [Design System Spec](../../docs/design/02_design_system.md).

---

## 1. Color Palette (Sleek Dark Mode)

| Category | Token | Hex Code | Purpose |
|---|---|---|---|
| **Background** | `color-bg-base` | `#0A0B10` | Main application backdrop |
| **Surface** | `color-surface-panel` | `#12131A` | Deck containers, library panels |
| **Border** | `color-border-subtle` | `#1F212D` | Grid outlines, component separators |
| **Primary** | `color-brand-primary` | `#6C5CE7` | Highlight actions, buttons, active borders |
| **Accent** | `color-brand-accent` | `#A8A2FF` | Selection rings, interactive states |
| **Success** | `color-state-success` | `#00B894` | Favored deck percentage indicator |
| **Danger** | `color-state-danger` | `#D63031` | Unfavored deck percentage indicator |
| **Text Primary** | `color-text-primary` | `#F5F6FA` | High-contrast body, titles |
| **Text Secondary**| `color-text-muted` | `#7F8C8D` | Labels, card costs, descriptions |

---

## 2. Typography (Fonts & Sizes)

- **Primary Font Family**: `Inter`, sans-serif
- **Heading Font Family**: `Outfit`, sans-serif

| Size Token | Value | Line-Height | Purpose |
|---|---|---|---|
| `font-size-xs` | `12px` | `16px` | Card cost label, badges |
| `font-size-sm` | `14px` | `20px` | Table details, button text |
| `font-size-base` | `16px` | `24px` | Standard body text |
| `font-size-md` | `18px` | `26px` | Component subtitles, labels |
| `font-size-lg` | `24px` | `32px` | Panel titles, win percent number |
| `font-size-xl` | `36px` | `44px` | Hero headings, main headers |

---

## 3. Spacing & Container Widths

- **Spacing Grid**: `4px` base increment

| Token | Value | Purpose |
|---|---|---|
| `spacing-1` | `4px` | Small padding, card image labels |
| `spacing-2` | `8px` | Inner gap between deck builder slots |
| `spacing-3` | `12px` | Card list grid padding |
| `spacing-4` | `16px` | Inner padding of deck container panels |
| `spacing-6` | `24px` | Outer padding of MainCompareArea columns |
| `spacing-8` | `32px` | Margin between major sections |

### Container Breakpoints:
- **Small (sm)**: `640px`
- **Medium (md)**: `768px`
- **Large (lg)**: `1024px` (Recommended desktop grid layout)
- **Extra Large (xl)**: `1280px`

---

## 4. UI Properties (Radius & Animations)

### Border Radius:
- `radius-sm`: `4px` (Card sub-elements, labels)
- `radius-md`: `8px` (Standard card outlines, buttons)
- `radius-lg`: `12px` (Modal panel overlays, container base)
- `radius-full`: `9999px` (Pills, circular sliders)

### Animations:
- `transition-fast`: `150ms ease-in-out` (Hover states, button transformations)
- `transition-normal`: `300ms cubic-bezier(0.4, 0, 0.2, 1)` (Modal fades, slide-outs)
- `transition-slow`: `500ms ease` (Prediction Panel roll-up score display)
