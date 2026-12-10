# CodebookExtractor

Demo for reading legacy and native multilingual codebooks and extracting structured metadata with local models.

# Workflow
1. **Document Profile** each PDF: page count, SHA-256, PDF metadata, per-page text statistics, Apache Tika character counts, per-page language detection.
2. **Routes each page** to native text, OCR or vision, using several signals with a stated reason for every decision. Reviewers can override a route.
3. **Reads the pages** with PyMuPDF (native), an OCR engine, or a vision model.
4. **Checks reading quality** (broken characters, unexpected language, loops, truncated output) and queues failing pages for review.
5. **Extracts metadata** from page text with a local LLM under a JSON schema: questions, variables, categories, routing, universe, study-level fields, with evidence quotes. The prompt, the input and the output are shown side by side.
6. **Exports** diagnostics, text and metadata as JSON/TXT.


## Limitations

- PDF only (DOCX and TXT are in progress).
- Currently Metadata is extracted page by page.
- OCR and LLM output quality depends on the model selection
## Requirements

- Python 3.10 or newer
- [Ollama](https://ollama.com) running locally
- Java 11 or newer (for Apache Tika)
- Local machine which can run models using ollama, tested on Apple Silicon and Windows.

## Installation

```bash
git clone <repository-url>
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

ollama pull glm-ocr              # OCR
ollama pull deepseek-ocr         # OCR (alternative)
ollama pull qwen3-vl:8b-instruct # vision fallback
ollama pull qwen2.5:7b           # metadata LLM (any instruction model works)
```

## Run

```bash
python demo.py
```

Open http://localhost:8080, then check **Model settings → Check engines**. 


## Data privacy

All processing is local; no cloud API is called. Uploaded files are stored in the system temp folder.

## What to expect next:

- DOCX and TXT ingestion
- Validation: cross-page stitching, evaluation on an annotated gold set
- Structural index (rule-based parsing of questions, variables and categories)
- Docker image

## License, citation, contact:
- AI4Social+
