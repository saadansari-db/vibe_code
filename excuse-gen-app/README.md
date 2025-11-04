## Excuse Email Draft Tool

Single-page React + FastAPI app that generates polished excuse emails using a Databricks Model Serving LLM. Works locally and deploys to Databricks Apps.

### Project Structure
- `app.yaml`: Databricks Apps configuration (port 8000, proper envs, array command).
- `requirements.txt`: Python dependencies.
- `src/app.py`: FastAPI backend with CORS, logging, health, metrics, debug, and LLM integration.
- `public/index.html`: Single-file React + Tailwind SPA (no build).
- `.env.example`: Local development env template.
- `.gitignore`: Common ignores.

### Local Development

1) Create and activate a virtual env (optional)
```bash
python3 -m venv .venv && source .venv/bin/activate
```

2) Install dependencies
```bash
pip install -r requirements.txt
```

3) Configure environment
```bash
cp .env.example .env
# Edit .env to set DATABRICKS_API_TOKEN and DATABRICKS_ENDPOINT_URL
```

4) Run locally
```bash
python -m uvicorn src.app:app --host 0.0.0.0 --port 8000 --reload
# Open http://localhost:8000
```

### Databricks Apps Deployment

Prerequisites:
- Workspace has Databricks Apps enabled.
- App secret configured with key `databricks_token` containing a PAT with access to the serving endpoint.
- Serving endpoint accessible from the workspace.

Deploy:
```bash
databricks apps deploy excuse-gen-app --source-code-path /path/to/excuse-gen-app
```

`app.yaml` is configured to:
- Bind to `0.0.0.0:8000` (Databricks Apps requirement).
- Read the PAT via `valueFrom: databricks_token`.
- Use `DATABRICKS_ENDPOINT_URL` provided in `app.yaml` (override as needed).

### API

- POST `/api/generate-excuse`
  - Request JSON:
    ```json
    {
      "category": "Running Late",
      "tone": "Playful",
      "seriousness": 3,
      "recipient_name": "Alex",
      "sender_name": "Mona",
      "eta_when": "15 minutes"
    }
    ```
  - Response JSON:
    ```json
    {
      "subject": "Running Late - ETA 15 minutes",
      "body": "Dear Alex...\n\nBest regards,\nMona",
      "success": true,
      "error": null
    }
    ```

- Health: `/health`, `/healthz`, `/ready`, `/ping`
- Metrics (Prometheus): `/metrics`
- Debug: `/debug`
- Frontend: `/` (serves `public/index.html`)

### Notes

- Robust LLM parsing supports OpenAI-style and Databricks-style response shapes, with graceful text fallbacks.
- Request logging middleware helps debug routing within Databricks Apps.
- SPA served from `public/index.html` with multiple path resolution strategies.
- CORS allows all origins for simplicity; tighten for production if needed.

