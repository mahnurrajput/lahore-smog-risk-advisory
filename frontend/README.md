# Demo frontend (Next.js)

One page: pick a station, see the three risk windows, the advisory and the model version.
It calls the existing Flask API from the Next.js server, so the API is unchanged.

The values come from `data/stations.json`, a snapshot of each station's latest feature row.
It is **not live**; the page shows the date of each reading.

## Run

Start the API from the repo root (`docker compose up -d api`), then:

```bash
cd frontend
npm install
npm run dev          # http://localhost:3001 with: npm run dev -- -p 3001
```

Without Node installed (Git Bash, from the repo root):

```bash
MSYS_NO_PATHCONV=1 docker run --rm -p 3001:3000 -e API_URL=http://host.docker.internal:5000 \
  -v "$(pwd -W)/frontend:/app" -w /app node:22-alpine sh -c "npm ci && npm run build && npm start"
```

Set `API_URL` to use another API (for example the ECS public IP). Grafana already uses port 3000.

To refresh the snapshot: `python frontend/export_snapshot.py` (repo root).
