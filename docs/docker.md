# Docker Deployment Guide

Replace all `<placeholders>` with your actual values before running.

---

## Step 1 — Build the image

```bash
docker build -t <your-image-name> .
```

Example:
```bash
docker build -t rag-paper-app .
```

The image installs dependencies with `uv sync --locked` from `uv.lock`, so it
gets exactly the versions resolved on your machine. If `uv.lock` and
`pyproject.toml` have drifted, the build **fails** rather than silently
installing something different — run `uv lock` and rebuild.

`requirements.txt` is no longer used by Docker. It is kept only for platforms
that require it, such as Streamlit Community Cloud; regenerate it after any
dependency change with:

```bash
uv export --no-hashes --no-emit-project --format requirements-txt -o requirements.txt
```

---

## Step 2 — Log in to Docker Hub

```bash
docker login
```

Enter your Docker Hub username and password when prompted.

---

## Step 3 — Tag the image for Docker Hub

```bash
docker tag <your-image-name> <your-dockerhub-username>/<your-image-name>:<tag>
```

Example:
```bash
docker tag rag-paper-app john/rag-paper-app:latest
```

---

## Step 4 — Push to Docker Hub

```bash
docker push <your-dockerhub-username>/<your-image-name>:<tag>
```

Example:
```bash
docker push john/rag-paper-app:latest
```

---

## Step 5 — On EC2: Pull and run the container

SSH into your EC2 instance, then:

```bash
# Pull the image
docker pull <your-dockerhub-username>/<your-image-name>:<tag>

# Run the container
docker run -d \
  -p 8501:8501 \
  -e GOOGLE_API_KEY=<your-gemini-api-key> \
  -e TAVILY_API_KEY=<your-tavily-api-key> \
  -e QDRANT_URL=<your-qdrant-url> \
  -e QDRANT_API_KEY=<your-qdrant-api-key> \
  --name rag-paper-app \
  <your-dockerhub-username>/<your-image-name>:<tag>
```

The `-d` flag runs the container in the background.

### Persisting sessions between restarts

The command above keeps nothing. Chat history (`checkpoints.db`), the session
list (`sessions.json`), and the embedding cache all live in the container's
filesystem and vanish when it is replaced — every conversation disappears on
redeploy. Uploaded papers survive regardless, because they live in Qdrant Cloud.

Mount a volume and redirect the three state paths onto it. Do **not** mount over
`/app` itself — that would hide the image's own code:

```bash
docker run -d \
  -p 8501:8501 \
  --env-file .env \
  -v papeer_state:/app/state \
  -e PAPEER_SESSIONS_FILE=/app/state/sessions.json \
  -e PAPEER_CHECKPOINT_DB=/app/state/checkpoints.db \
  -e PAPEER_EMBEDDING_CACHE_DIR=/app/state/embedding_cache/ \
  --name rag-paper-app \
  <your-dockerhub-username>/<your-image-name>:<tag>
```

`--env-file .env` also beats passing each key as its own `-e` flag — the values
stay out of your shell history and out of `docker inspect`. It reads the file
from the **host** the command runs on, so copy your `.env` to the EC2 box first
(`scp .env ubuntu@<host>:~/`) — it is deliberately not baked into the image.

---

## Accessing the app

Open your browser and go to:

```
http://<your-ec2-public-ip>:8501
```

> Make sure port **8501** is open in your EC2 security group inbound rules.

---

## Useful commands

```bash
# View running containers
docker ps

# View container logs
docker logs rag-paper-app

# Stop the container
docker stop rag-paper-app

# Remove the container
docker rm rag-paper-app
```
