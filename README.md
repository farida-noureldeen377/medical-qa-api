# Medical Q&A API

A REST API that answers medical questions using a **fine-tuned language model**. You ask a health-related question, and the API returns a generated answer from a model that has been specifically tuned on medical Q&A data — making its responses more relevant and domain-aware than a general-purpose model.

> ⚠️ **Disclaimer:** This project is for educational and portfolio purposes only. It is **not** a substitute for professional medical advice, diagnosis, or treatment. Always consult a qualified healthcare provider.

## What this project does

1. **Fine-tuning** — A base open-source language model is fine-tuned on a medical question-answer dataset using parameter-efficient techniques (LoRA via the `peft` library). This teaches the model to respond in a medical Q&A style without the cost of full fine-tuning. See [`notebooks/finetune.ipynb`](notebooks/finetune.ipynb).
2. **Serving** — The fine-tuned model is loaded and exposed through a [FastAPI](https://fastapi.tiangolo.com/) web service, so any client can send a question over HTTP and receive an answer.

## Project structure

```
medical-qa-api/
├── notebooks/
│   └── finetune.ipynb   # Fine-tuning workflow
├── src/
│   ├── api.py           # FastAPI app & HTTP endpoints
│   ├── model.py         # Model loading & inference
│   └── config.py        # Configuration & environment loading
├── requirements.txt     # Python dependencies
├── README.md
└── .env.example         # Template for environment variables
```

## Setup

1. **Clone the repo and enter the project**

   ```bash
   cd projects/medical-qa-api
   ```

2. **Create a virtual environment and install dependencies**

   ```bash
   python -m venv .venv
   source .venv/bin/activate        # On Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```

3. **Configure environment variables**

   Copy the example file and fill in your own values:

   ```bash
   cp .env.example .env
   ```

   | Variable     | Description                                              |
   | ------------ | -------------------------------------------------------- |
   | `HF_TOKEN`   | Your Hugging Face access token (for downloading models). |
   | `MODEL_NAME` | The name/path of your fine-tuned model.                  |
   | `PORT`       | Port the API server listens on (default `8000`).         |

## Running the API

Once dependencies are installed and `.env` is configured, start the server:

```bash
uvicorn src.api:app --reload --port 8000
```

The API will be available at `http://localhost:8000`, with interactive docs at `http://localhost:8000/docs`.

## Tech stack

- **transformers / datasets** — model and dataset handling
- **peft / accelerate** — efficient fine-tuning
- **torch** — deep learning backend
- **fastapi / uvicorn** — API framework and server
- **huggingface_hub / python-dotenv** — model hosting and config management
