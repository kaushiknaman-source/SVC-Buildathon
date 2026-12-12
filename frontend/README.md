# Incremental frontend

React + TypeScript (Vite), Tailwind CSS v4, Recharts, lucide-react.

```powershell
npm install
npm run dev     # http://localhost:5173, proxies /api to http://127.0.0.1:8000
npm run build   # type-check and production build into dist/
```

Pages: `src/pages/Planner.tsx` (campaign planner), `Overview.tsx` (experiment data), `ModelLab.tsx` (evaluation), `Method.tsx` (method, data, limitations). API client and types: `src/api.ts`.
