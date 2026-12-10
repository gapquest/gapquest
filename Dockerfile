# GapQuest in one container: the API, plus the web app it serves at "/".
# Build:  docker build -t gapquest .        (fly deploy builds it for you)
# Run:    docker run -p 8080:8080 gapquest  (serves data/sample without DATABASE_URL)

# --- 1. The web app -------------------------------------------------------------------
FROM node:22-slim AS web
WORKDIR /web
COPY apps/mobile/package.json apps/mobile/package-lock.json ./
COPY apps/mobile/scripts ./scripts
RUN npm ci
COPY apps/mobile/ ./
# Public values only: Expo writes EXPO_PUBLIC_* into the bundle. The API is on the
# same address as the app, so its URL is empty (requests go to "/v1/...").
ARG EXPO_PUBLIC_SUPABASE_URL=""
ARG EXPO_PUBLIC_SUPABASE_PUBLISHABLE_KEY=""
ARG EXPO_PUBLIC_INATURALIST_CLIENT_ID=""
ENV EXPO_PUBLIC_API_URL="" \
    EXPO_PUBLIC_SUPABASE_URL=$EXPO_PUBLIC_SUPABASE_URL \
    EXPO_PUBLIC_SUPABASE_PUBLISHABLE_KEY=$EXPO_PUBLIC_SUPABASE_PUBLISHABLE_KEY \
    EXPO_PUBLIC_INATURALIST_CLIENT_ID=$EXPO_PUBLIC_INATURALIST_CLIENT_ID
RUN npx expo export --platform web --output-dir dist

# --- 2. The API -----------------------------------------------------------------------
FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.13 /uv /bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
WORKDIR /app

# Dependencies first, so code changes do not reinstall them.
COPY pyproject.toml uv.lock ./
COPY jobs/pyproject.toml jobs/
COPY ml/pyproject.toml ml/
COPY services/api/pyproject.toml services/api/
RUN uv sync --locked --no-dev --package gapquest-api --no-install-workspace

COPY ml/ ml/
COPY services/api/ services/api/
RUN uv sync --locked --no-dev --package gapquest-api

# The committed sample: what the API serves when DATABASE_URL is not set.
COPY data/sample/ data/sample/
COPY --from=web /web/dist /app/web

RUN useradd --create-home gapquest && mkdir -p data/reports && chown gapquest data/reports
USER gapquest
ENV PATH="/app/.venv/bin:$PATH" \
    GAPQUEST_WEB_DIR=/app/web \
    PORT=8080
EXPOSE 8080
# No access log: request addresses carry the person's position (lat, lon), and
# the privacy page promises it is not stored.
CMD ["sh", "-c", "uvicorn gapquest_api.main:app --host 0.0.0.0 --port $PORT --proxy-headers --forwarded-allow-ips='*' --no-access-log"]
