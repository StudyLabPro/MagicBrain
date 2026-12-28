# MAGIC Neurointerface

Machine Artificial General Intelligence Core Neurointerface

Нейронный интерфейс ядра искусственного общего интеллекта

The two builds share the exact same three-dimensional brain and experiments.
Both are browser simulations. Neither reads physical sensors or sends commands
to hardware. See [the model guide](src/interface/README.md) for parameters,
assumptions and controls.

## Research platform

The normal Vite application retains MagicBrain's operator panel under **API**.
The browser queries the registry only when you open that panel. For local
development, run the backend first, then:

    npm ci --ignore-scripts
    npm run dev

The Vite proxy forwards /api/ to http://127.0.0.1:8000 by default.
MAGICBRAIN_BACKEND overrides that address. VITE_API_BASE_URL can still select
a separate API origin. In the Compose build nginx proxies /api/ to the backend.
Keep the research application behind the operator access boundary.

## Standalone site

For a public, static build run:

    npm ci --ignore-scripts
    npm run build:public

Use Node 22.12 or later and tar. Serve dist/ over HTTP. Assets are relative.
The application entry point is src/interface/main.tsx. It imports neither the
operator panel nor the Vite development proxy. The source archive, AGPL text,
font and component notices are included in the static output. The link back
to the research portal uses /magicbrain/ or /en/magicbrain/ on the same host.

## Verification

Node 22.18+ supports the model tests with type stripping enabled by default.
The browser test requires an existing Playwright installation and Chromium.
Pass the optional operator URL to verify the registry endpoints by reading them.

    node --test tests/interface.mjs
    node tests/browser.mjs http://127.0.0.1:3000/ http://127.0.0.1:3010/
