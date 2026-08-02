# Backend Workspace

This directory contains the FastAPI backend services.

## Layout Structure
- `app/api/`: Router handlers and endpoint controllers.
- `app/services/`: Application business logic.
- `app/prediction/`: Model loading and ONNX prediction handlers.
- `app/feature_engineering/`: Feature pipeline logic.
- `app/models/`: Database entities and model definitions.
- `app/schemas/`: Pydantic request/response schemas.
- `app/database/`: SQLite/Postgres clients and migrations.
- `app/middleware/`: CORS, authentication, logging middleware.
- `app/config/`: App settings and environment configs.
- `app/utils/`: Backend helpers and logging setup.
