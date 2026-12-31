# Local models

A small web catalog for Hugging Face repositories stored in an S3-compatible bucket. It lists what is already there, renders each `README.md`, and can download more repositories into the same layout. The site has no login. Run it only on a network you trust.

Objects are stored at `{org}/{repo}/{file}`, for example `Qwen/Qwen2.5-VL-7B-Instruct/README.md`.

## Run

```bash
cp .env.example .env
# fill in AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY, AWS_ENDPOINT_URL,
# S3_BUCKET_NAME, and HF_TOKEN

docker compose up --build
```

Open `http://localhost:8000`.

`HF_TOKEN` is optional. Public models download without it. Gated models, such as `meta-llama/Llama-Guard-3-1B-INT4`, need a token that has been granted access on Hugging Face. You can also save a token from the Token page. That value is written to `DATA_DIR/hf_token` inside the container (`./data` when using Compose) and is not committed.

The S3 client uses path-style addressing so it works with custom endpoints.

## What the model page shows

The model page also shows the full S3 URL for that repository (`{endpoint}/{bucket}/{org}/{name}`) with a copy button.

The feature panel is filled from two places:

- YAML front matter in `README.md`: pipeline, library, license, tags, languages, and base model
- `config.json`: `model_type`, `architectures`, dtype, and `quantization_config.quant_method` when present

Relative images in the README are loaded from the bucket. Weight files are linked with presigned URLs.

## Image

Build and push a multi-arch image from a machine that is logged in to Docker Hub as `aksiio`:

```bash
docker buildx build \
  --platform linux/amd64,linux/arm64 \
  -t aksiio/local-model:latest \
  -t aksiio/local-model:$(git rev-parse HEAD) \
  --push \
  .
```

Pushes to `main` also build `linux/amd64` and `linux/arm64` in GitHub Actions and push:

- `aksiio/local-model:latest`
- `aksiio/local-model:<git sha>`

The workflow logs in with the repository secret `DOCKERHUB_TOKEN` (a Docker Hub access token for `aksiio` with read and write access). No cloud or Hugging Face credentials belong in the repository or the image.

## Develop without Docker

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
set -a && source .env && set +a
uvicorn app.main:app --host 0.0.0.0 --port 8000
```
