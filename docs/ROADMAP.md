# Clash Royale Analytics Platform: Product & Technical Roadmap

This roadmap outlines the milestones for building and deploying the Clash Royale Matchup Predictor platform.

## Phase 1: Repository Organization & Foundation (Current)
- [x] Standardize directory structure (frontend, backend, ML, docs, design, tests, deployment).
- [x] Establish tasks dashboard and template workspaces.
- [x] Integrate Jupyter research notebooks.

## Phase 2: React Frontend UI & Design system
- [ ] Define UI/UX aesthetics inspired by Deck AI.
- [ ] Build key components: Deck builder, Matchup odds comparison, Card details dashboard.
- [ ] Set up state management and API services.

## Phase 3: FastAPI Backend Services
- [ ] Implement prediction router loading ONNX model.
- [ ] Create deck details and metadata API query endpoints.
- [ ] Integrate user auth, caching, and rate limiting.

## Phase 4: Production ML Enhancements
- [ ] Implement self-attention deck encoder.
- [ ] Retrain Siamese matchups on larger datasets (100k+ battles).
- [ ] Integrate robust model calibration (Platt scaling/temperature scaling).

## Phase 5: Deployment & Integration
- [ ] Set up Docker containers.
- [ ] Deploy client to Vercel and backend to Render/AWS.
- [ ] Integrate CI/CD Github Actions pipelines.
