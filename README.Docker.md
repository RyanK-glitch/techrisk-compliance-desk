# Running with Docker

The image contains the app, its Python packages, the two open-source models
(`BAAI/bge-large-en-v1.5`, `cross-encoder/ms-marco-MiniLM-L6-v2`) and the search index
built from the MAS documents. Because the index contains MAS text, **push the image to a
private repository only**. A private image still serves a public website: the repository
setting only controls who can download the image.

## Run locally

1. Build the search index once (see the main README for downloading the PDFs):

   ```bash
   python -m ingest.build_chunks
   python -m retrieval.build_index
   ```

2. Put your settings in `.env` (copy `.env.example`), for example `GEMINI_API_KEY=...`.
   To use a local Ollama model instead, start with `LLM_PROVIDER=ollama docker compose up --build`.

3. Start it:

   ```bash
   docker compose up --build
   ```

   Open http://localhost:8000. `docker compose ps` shows `healthy` when it is ready.

## Memory

The embedding model and re-ranker together peak at about 1.8 GB, so give the container
at least 2–3 GB (compose sets `mem_limit: 3g`).

## Deploy to Azure Container Apps

Azure runs `linux/amd64`, so on an Apple Silicon Mac build for that platform. Create the
Docker Hub repository as **Private** first.

```bash
docker buildx build --platform linux/amd64 -t <dockerhub-user>/techrisk-compliance-desk:1.0 --push .

az login
az extension add --name containerapp --upgrade
az group create --name techrisk-rg --location southeastasia
az containerapp env create --name techrisk-env --resource-group techrisk-rg --location southeastasia

set -a; source .env; set +a      # GEMINI_API_KEY
read -s DOCKERHUB_TOKEN          # a Docker Hub access token with "Read-only" scope

az containerapp create \
  --name techrisk-desk --resource-group techrisk-rg --environment techrisk-env \
  --image docker.io/<dockerhub-user>/techrisk-compliance-desk:1.0 \
  --registry-server docker.io --registry-username <dockerhub-user> --registry-password "$DOCKERHUB_TOKEN" \
  --target-port 8000 --ingress external --cpu 1.5 --memory 3.0Gi \
  --min-replicas 0 --max-replicas 1 \
  --secrets gemini-key="$GEMINI_API_KEY" \
  --env-vars GEMINI_API_KEY=secretref:gemini-key LLM_PROVIDER=gemini

az containerapp show --name techrisk-desk --resource-group techrisk-rg \
  --query properties.configuration.ingress.fqdn -o tsv
```
