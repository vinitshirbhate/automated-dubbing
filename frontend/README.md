# Dubbing Studio

A small React frontend for the local video dubbing API. Use Node 22.22 or newer and pnpm.

If this workspace has a Node executable under `.tmp/node-22`, you can use it for the current PowerShell session. Run this from the repository root before starting Vite.

```powershell
$env:Path = "$(Resolve-Path .tmp/node-22);$env:Path"
```

Start FastAPI from the repository root.

```powershell
.\.venv\Scripts\python.exe -m uvicorn dubbing.api:app --host 127.0.0.1 --port 8000
```

From the repository root, run the frontend in another terminal.

```powershell
Set-Location frontend
pnpm install --frozen-lockfile
pnpm dev
```

Open [http://localhost:5173](http://localhost:5173). Paste a YouTube link, start the job, and download the English dub when the export is ready.

Vite proxies `/api` to `http://127.0.0.1:8000` in development and local preview. Set `DUB_API_TARGET` before launching Vite to use a different backend. When deploying the static files elsewhere, route `/api/*` to FastAPI and remove the `/api` prefix when forwarding requests.

```powershell
pnpm typecheck
pnpm build
pnpm start
```
