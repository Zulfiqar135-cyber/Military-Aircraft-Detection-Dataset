# Aero Intel

A Streamlit dashboard for exploring aircraft detection annotations in `labels_with_split.csv`.

## Run locally

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run Military.py
```

## Aircraft images

Place images in an `images` folder beside `Military.py`. Each image filename must match the CSV `filename` value, with a `.jpg`, `.jpeg`, `.png`, or `.webp` extension. Alternatively, upload a matching image in Image lab.

Set `AIRCRAFT_IMAGES_DIR` if the image folder is elsewhere. The app does not download or fabricate the dataset's images.

## AI assistant

The Local mode works without credentials and answers supported questions from the filtered CSV. OpenAI and Auto modes use OpenAI when `OPENAI_API_KEY` is configured; Auto falls back to local answers when it is unavailable.

For local use, create `.streamlit/secrets.toml` (this file is git-ignored) with:

```toml
OPENAI_API_KEY = "your-key"
OPENAI_MODEL = "gpt-4o-mini"
```

On Streamlit Community Cloud, add the same values in the app's **Settings → Secrets**. OpenAI receives the question and aggregate statistics for the currently filtered dataset. It does not receive uploaded image files or the CSV itself.

## Optional aircraft detector

Automatic predictions require both:

1. A compatible trained Ultralytics `.pt` model whose class names match the model you want to use.
2. The optional detector packages: `pip install -r requirements-detection.txt`.

Put weights at `models/aircraft.pt`, or set `AIRCRAFT_MODEL_PATH` to another local path. For Docker, mount the model directory at `/app/models`. No model weights are bundled: this project does not have the original aircraft images or a trained checkpoint, so it cannot produce reliable aircraft predictions until you provide one.

## Deployment

### Streamlit Community Cloud

Create an app from this repository, select `Military.py` as the entry point, and configure `OPENAI_API_KEY` under app secrets if using OpenAI. Cloud deployments can use uploaded images; include image files in the repository only if you have the right to distribute them. Large model weights are not included.

### Docker

```powershell
docker build -t aero-intel .
docker run --rm -p 8501:8501 `
  -v "${PWD}\images:/app/images:ro" `
  -v "${PWD}\models:/app/models:ro" `
  aero-intel
```

Set `OPENAI_API_KEY` in the container environment or provide a secrets file securely; do not bake credentials into the image. Omit either volume mount if that resource is not available. The same app can also run locally using the commands above.

## Tests

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest
```
