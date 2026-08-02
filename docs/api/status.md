# Backend API Endpoints Status

This document lists all backend endpoints defined in the project technical architecture.

---

## API Status Table

| Endpoint | Method | Purpose | Status | Priority | Dependencies | Test Status |
|---|---|---|---|---|---|---|
| `/predict` | `POST` | Matches win probabilities for user decks A and B | Ready | High | ONNX Matchup model session, card library | Verified |
| `/embeddings` | `GET` | Computes t-SNE 2D projections of card embeddings | Ready | Medium | Model checkpoint weight matrices | Verified |
| `/health` | `GET` | Returns web-service uptime validation | Ready | High | ONNX loading verification | Verified |

---

## Configuration Reference
All REST routes are defined in the FastAPI application entry file [app.py](../../api/app.py). Refer to the canonical [Technical Architecture Spec](../design/05_technical_architecture.md#5-backend-api-contracts) for complete contract definitions (JSON inputs/outputs).
