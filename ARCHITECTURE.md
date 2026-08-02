# Clash Royale Analytics Platform: Technical Architecture

This document describes the architectural layout, modules, and design principles governing this repository.

## 1. High-Level Modular Design

The repository is organized into independent, decoupled layers to support scaling:
- **Client (Frontend)**: User Interface built with React, following the premium aesthetic of Deck AI.
- **Backend**: FastAPI web server providing prediction and query API endpoints.
- **ML & Training**: Siamese Neural Network prediction model, training pipelines, and evaluation metrics.
- **Feature Engineering**: Modular components transforming raw game battle records into deck features.
- **Data & Database**: Storage layer for raw battle logs and engineered features.
- **Collector**: Pipeline for scraping, fetching, and storing match statistics from game APIs.

## 2. Directory Map and Responsibilities

- `client/`: React UI codebase (components, pages, store, hooks, types).
- `backend/`: FastAPI application containing endpoint routes, database clients, prediction handlers, and middleware.
- `ml/`: Model training codebase containing dataset loader, trainers, coordinate search sweeps, evaluations, and saved weights.
- `shared/`: Utilities and data constants shared between backend, client, and ML modules.
- `design/`: Branding guidelines, UI mockups, screenshots, wireframes, and inspiration.
- `docs/`: Centralized markdown documentation (ADRs, tasks, deployment guides).
- `tests/`: Automated unit and integration tests grouped by component.
