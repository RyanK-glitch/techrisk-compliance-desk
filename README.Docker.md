# Running with Docker

The image contains the app, its Python packages and the two open-source models
(`BAAI/bge-large-en-v1.5`, `cross-encoder/ms-marco-MiniLM-L6-v2`). It does **not**
contain the MAS documents or the index built from them, so it is safe to publish.
The `data/` folder is mounted into the container at run time.

## Run locally

1. Build the data once on your machine (see the main README for downloading the PDFs):

   ```bash
   python -m ingest.build_chunks
   python -m retrieval.build_index
   ```

2. Put your settings in `.env` (copy `.env.example`), for example `GEMINI_API_KEY=...`.
   To use a local Ollama model instead, set `LLM_PROVIDER=ollama`.

3. Start it:

   ```bash
   docker compose up --build
   ```

   Open http://localhost:8000. The first start takes a minute while the models load;
   `docker compose ps` shows `healthy` when it is ready.

## Memory

The embedding model and re-ranker together peak at about 1.8 GB, so give the container
at least 2–3 GB (compose sets `mem_limit: 3g`).

## Build for the cloud

Cloud hosts usually run x86-64, so on an Apple Silicon Mac build for that platform:

```bash
docker build --platform=linux/amd64 -t <your-dockerhub-user>/techrisk-compliance-desk:latest .
docker push <your-dockerhub-user>/techrisk-compliance-desk:latest
```
