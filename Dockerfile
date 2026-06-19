# FROM python:3.11-slim

# WORKDIR /app

# # System deps kept minimal on purpose -- see decisions.md.
# COPY requirements.txt .
# RUN pip install --no-cache-dir -r requirements.txt

# COPY src ./src
# COPY tasks ./tasks
# COPY README.md decisions.md ./

# # .env is injected at `docker run` time via --env-file, never baked into the
# # image. See .env.example and the README "API keys" section.



FROM python:3.11-slim

WORKDIR /app

COPY pyproject.toml uv.lock ./

RUN pip install uv
RUN uv sync --frozen

COPY src ./src
COPY tasks ./tasks

CMD ["uv", "run", "python", "-m", "tasks.test_safety_guards","tasks.test_tasks"]