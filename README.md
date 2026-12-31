# AI Document Intelligence

A FastAPI service that pulls structured, validated data out of **invoices, receipts, purchase
orders and contracts** (PDF, PNG or JPEG) using large language models.

Every value comes with a status (`extracted`, `uncertain` or `missing`), a confidence score
and the verbatim text it was read from, including the page number. Business rules check the
result, and anything the service is unsure about is flagged for human review. The model is
never allowed to fill a gap with a guess.

![Python](https://img.shields.io/badge/python-3.12%2B-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-async-009688)
![Tests](https://img.shields.io/badge/tests-361%20passing-brightgreen)
![License](https://img.shields.io/badge/license-MIT-lightgrey)

---

## Contents

- [Features](#features)
- [How it works](#how-it-works)
- [Example result](#example-result)
- [Quick start (Docker)](#quick-start-docker)
- [Local development](#local-development)
- [API](#api)
- [Configuration](#configuration)
- [Avoiding hallucinated data](#avoiding-hallucinated-data)
- [Validation, confidence and review](#validation-confidence-and-review)
- [Testing](#testing)
- [Project structure](#project-structure)
- [Design decisions and limitations](#design-decisions-and-limitations)
- [Security](#security)
- [License](#license)

## Features

- **Four document types**, each with its own typed schema: invoice, receipt, purchase order
  and contract. Anything else is classified as `unknown` and is not extracted.
- **Structured LLM output.** OpenAI structured outputs are parsed straight into Pydantic
  models, so the API never scrapes JSON out of free text.
- **Scanned documents.** The PDF text layer is used where it exists. Pages without one go to
  Tesseract OCR (optional) or are sent as images to a vision-capable model.
- **Source citations.** Each field reports the page and the text snippet it came from.
- **Rule-based validation.** Totals, line items, date order, required fields and currency are
  checked, and every issue is reported with a severity level.
- **Review flag.** Combines the confidence score with the validation issues so people only
  look at documents that need it.
- **Asynchronous processing.** An upload returns `202 Accepted` and can be polled for the
  result. `?wait=true` processes the document in the same request instead.
- **Production basics.** Optional API key auth, request IDs, a consistent error format,
  upload limits, file type detection from the content itself, OpenAPI docs, a non-root
  Docker image and a health check.
- **Tests that need no API key.** All LLM calls are replaced by a fake client in the tests.

## How it works

```mermaid
flowchart LR
    U[Upload] --> V[File validation<br/>size, magic bytes,<br/>integrity, page limit]
    V --> T[Text extraction<br/>PDF text layer]
    T -->|page without text| O{OCR enabled?}
    O -->|yes| OCR[Tesseract OCR]
    O -->|no| IMG[Page image for<br/>vision model]
    T --> C
    OCR --> C
    IMG --> C
    C[Classification<br/>LLM, first pages] -->|known type| X[Structured extraction<br/>LLM to typed schema]
    C -->|unknown| R
    X --> P[Pydantic validation<br/>and anti-hallucination rules]
    P --> B[Business rules<br/>totals, dates, required fields]
    B --> R[Result<br/>confidence + needs_review]
```

1. **Validate.** The file is checked for size, emptiness, encryption, page count and
   integrity. Its type is detected from magic bytes; the filename and `Content-Type` are not
   trusted.
2. **Extract text.** Text is read page by page with PyMuPDF. A page that has too little text
   (`MIN_TEXT_CHARS_PER_PAGE`) is OCR'd when OCR is enabled. Otherwise it is rendered as an
   image for the model to read.
3. **Classify.** Only the first pages are sent (`CLASSIFICATION_MAX_PAGES` and
   `CLASSIFICATION_MAX_CHARS`), because that is enough to identify the type and keeps token
   use down. A low confidence produces a warning but extraction still runs. `unknown`
   documents are not extracted.
4. **Extract.** The model fills in a schema specific to the document type. For every field it
   must give the evidence text and the page number before the value.
5. **Validate the output.** The model's answer is converted into strict Pydantic models
   (dates, `Decimal` amounts, ISO currency codes). Values that are invented, unparseable or
   cite a page that doesn't exist are downgraded or dropped.
6. **Assess.** Business rules produce `validation_issues`, then an overall `confidence` and
   a `needs_review` flag are calculated.

## Example result

`GET /api/v1/documents/{id}` (shortened):

```json
{
  "document_id": "0b6f3c1e-8a4d-4f2b-9c57-2e1d6a9f4b10",
  "status": "completed",
  "metadata": {
    "filename": "invoice-2024-0042.pdf",
    "content_type": "application/pdf",
    "size_bytes": 48213,
    "page_count": 1,
    "text_extraction_method": "native"
  },
  "classification": {
    "document_type": "invoice",
    "confidence": 0.97,
    "rationale": "Titled 'INVOICE' with an invoice number, due date and amount payable."
  },
  "extraction": {
    "document_type": "invoice",
    "invoice_number": {
      "value": "INV-2024-0042",
      "status": "extracted",
      "confidence": 0.99,
      "source": { "page": 1, "text_snippet": "Invoice No.: INV-2024-0042", "bbox": null },
      "note": null
    },
    "purchase_order_number": {
      "value": null,
      "status": "missing",
      "confidence": null,
      "source": null,
      "note": null
    },
    "total_amount": {
      "value": "1190.00",
      "status": "extracted",
      "confidence": 0.98,
      "source": { "page": 1, "text_snippet": "Total: 1.190,00 EUR", "bbox": null },
      "note": null
    },
    "payment_terms": {
      "value": "Net 30",
      "status": "uncertain",
      "confidence": 0.5,
      "source": { "page": 1, "text_snippet": "Payment: Net 3? days", "bbox": null },
      "note": "Partly covered by a stamp; the last digit is unclear."
    },
    "line_items": [ "..." ]
  },
  "validation_issues": [
    {
      "field": "payment_terms",
      "code": "uncertain_field",
      "severity": "warning",
      "message": "Partly covered by a stamp; the last digit is unclear."
    }
  ],
  "confidence": 0.9387,
  "needs_review": true,
  "error": null,
  "created_at": "2024-03-18T09:30:00Z",
  "completed_at": "2024-03-18T09:30:06Z"
}
```

Amounts are serialised as strings (`"1190.00"`) so that no precision is lost to floating
point.

## Quick start (Docker)

Requirements: Docker with Compose v2, and an OpenAI API key.

```bash
git clone https://github.com/taukirsheikh9/ai-document-intelligence.git
cd ai-document-intelligence
cp .env.example .env          # then set OPENAI_API_KEY (and ideally API_KEY)
docker compose up --build -d
```

- Swagger UI: <http://localhost:8000/docs> (not served when `ENVIRONMENT=production`)
- Health check: <http://localhost:8000/api/v1/health>

To enable OCR for scanned documents, set these values in `.env` and rebuild:

```dotenv
INSTALL_TESSERACT=true
TESSERACT_LANGS=eng deu
OCR_ENABLED=true
OCR_PROVIDER=tesseract
OCR_LANGUAGE=eng+deu
```

The image is a multi-stage build on `python:3.12-slim` and runs as a non-root user. Compose
starts the container with a read-only root filesystem, a `tmpfs` at `/tmp` for upload
spooling, every Linux capability dropped and `no-new-privileges` set.

## Local development

Requirements: Python 3.12+. Tesseract is optional and only needed for OCR.

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
cp .env.example .env                 # Windows: copy .env.example .env
uvicorn app.main:app --reload
```

Lint and test:

```bash
ruff check .
pytest --cov=app
```

## API

All routes live under `API_PREFIX` (default `/api/v1`). When `API_KEY` is set, every route
except `/health` needs the `X-API-Key` header.

| Method   | Path                    | Description                                                             |
| -------- | ----------------------- | ----------------------------------------------------------------------- |
| `GET`    | `/health`               | Liveness, version, and whether the LLM and OCR are configured           |
| `POST`   | `/documents`            | Upload a document (`202` + `Location`; with `?wait=true`, `200` + result) |
| `GET`    | `/documents`            | List results: `status`, `document_type`, `needs_review`, `limit`, `offset` |
| `GET`    | `/documents/{id}`       | Status and result of one document                                       |
| `DELETE` | `/documents/{id}`       | Delete a result (`409` while it is still being processed)               |
| `GET`    | `/document-types`       | Supported document types and their required fields                     |

### Examples

```bash
# Upload and wait for the result
curl -X POST "http://localhost:8000/api/v1/documents?wait=true" \
  -H "X-API-Key: $API_KEY" \
  -F "file=@invoice.pdf"

# Upload in the background, then poll
curl -i -X POST "http://localhost:8000/api/v1/documents" \
  -H "X-API-Key: $API_KEY" -F "file=@receipt.jpg"
# -> 202 Accepted, Location: /api/v1/documents/<id>
curl "http://localhost:8000/api/v1/documents/<id>" -H "X-API-Key: $API_KEY"

# Documents that need a human to look at them
curl "http://localhost:8000/api/v1/documents?needs_review=true&status=completed" \
  -H "X-API-Key: $API_KEY"
```

### Errors

Every error uses the same envelope. The `X-Request-ID` response header has the same value as
`request_id`:

```json
{
  "error": {
    "code": "unsupported_file_type",
    "message": "Unsupported file type.",
    "details": {
      "supported_content_types": ["application/pdf", "image/png", "image/jpeg"]
    },
    "request_id": "6f1c2b0e9d4a4c3f8e7a5b2d1c0f9e8a"
  }
}
```

Error codes include `file_too_large`, `unsupported_file_type`, `malformed_file`,
`encrypted_document`, `too_many_pages`, `document_not_found`, `document_in_progress`,
`unauthorized` and `validation_error`. A failed document carries `llm_not_configured`,
`llm_unavailable`, `llm_invalid_response` or `processing_failed` in its `error` field.

## Configuration

All settings come from environment variables or `.env`. See [.env.example](.env.example).
Invalid values stop the app at startup with a clear message.

| Variable                        | Default        | Description                                                            |
| ------------------------------- | -------------- | ---------------------------------------------------------------------- |
| `ENVIRONMENT`                   | `development`  | `development`, `test` or `production` (production hides the docs UI) |
| `LOG_LEVEL`                     | `INFO`         | Python log level                                                       |
| `API_PREFIX`                    | `/api/v1`      | Prefix for all routes                                                  |
| `API_KEY`                       | -              | Enables `X-API-Key` auth (16 characters minimum)                       |
| `MAX_UPLOAD_SIZE_MB`            | `10`           | Upload size limit (max. 100)                                           |
| `MAX_PAGES`                     | `50`           | Page limit per document                                                |
| `DOCUMENT_STORE_MAX_ITEMS`      | `1000`         | Results kept in memory; the oldest are removed first                   |
| `MIN_TEXT_CHARS_PER_PAGE`       | `20`           | Below this, a page counts as scanned                                   |
| `PAGE_IMAGE_DPI`                | `150`          | Render resolution for pages sent to the vision model                  |
| `PAGE_IMAGE_MAX_PX`             | `2048`         | Longest side of a rendered page image                                  |
| `OPENAI_API_KEY`                | -              | Required for processing                                                |
| `OPENAI_MODEL`                  | `gpt-4o-mini`  | Must support structured outputs (and vision, for scanned pages)        |
| `OPENAI_TIMEOUT_SECONDS`        | `60`           | Timeout per request                                                    |
| `OPENAI_MAX_RETRIES`            | `2`            | Retries for transient errors                                           |
| `OPENAI_TEMPERATURE`            | model default  | `0` for deterministic output; leave empty for models that reject it   |
| `CLASSIFICATION_MAX_PAGES`      | `3`            | Pages sent for classification                                          |
| `CLASSIFICATION_MAX_CHARS`      | `8000`         | Characters sent for classification                                     |
| `EXTRACTION_MAX_CHARS`          | `60000`        | Longer documents are truncated, with a warning                         |
| `OCR_ENABLED`                   | `false`        | Use OCR for pages without text                                         |
| `OCR_PROVIDER`                  | `none`         | `none` or `tesseract`                                                  |
| `OCR_LANGUAGE`                  | `eng`          | Tesseract languages, e.g. `eng+deu`                                    |
| `OCR_DPI`                       | `300`          | Render resolution for OCR                                              |
| `TESSDATA_DIR`                  | auto-detected  | Path to the Tesseract `tessdata` directory                             |
| `CLASSIFICATION_MIN_CONFIDENCE` | `0.6`          | Below this, a classification produces a warning                        |
| `EXTRACTION_MIN_CONFIDENCE`     | `0.7`          | Below this, a field or document is flagged for review                  |

**Without `OPENAI_API_KEY`:** the API still starts and `/health` reports
`"llm_configured": false`. Uploads are still accepted and validated, but processing ends
with `status: "failed"` and the error code `llm_not_configured`. No data is ever made up.

## Avoiding hallucinated data

The model is told to report only what is in the document, and the code enforces it:

| Safeguard              | How                                                                                          |
| ---------------------- | -------------------------------------------------------------------------------------------- |
| Evidence first         | The output schema puts `evidence` (verbatim text) and `page` before `value`, so the model has to find the source before it answers |
| Explicit status        | Every field is `extracted`, `uncertain` or `missing`. Missing values stay `null` and are never inferred |
| `missing` drops values | Any value the model returns with `status: missing` is thrown away                           |
| Page check             | A cited page that doesn't exist in the document turns the field into `uncertain`           |
| Strict types           | Dates, `Decimal` amounts and ISO 4217 currencies are parsed strictly. A value that won't parse becomes `uncertain` with a note rather than being "fixed" |
| Consistency rules      | Totals and line items are recalculated and date order is checked; contradictions are reported as issues |
| Prompt injection       | Document content is wrapped as untrusted data, and the model is told to ignore instructions inside it |
| Unknown documents      | Documents that don't match a supported type are not extracted                               |

## Validation, confidence and review

`validation_issues` use three severity levels:

- **error**: the data contradicts itself, e.g. `total_mismatch` (subtotal + tax (+ tip) ≠
  total) or `invalid_date_order` (due date before invoice date).
- **warning**: the data is incomplete or unreliable, e.g. `missing_required_field`,
  `uncertain_field`, `low_field_confidence`, `missing_currency`,
  `line_item_amount_mismatch`, `line_items_total_mismatch`, `content_truncated`,
  `low_classification_confidence`, `unsupported_document_type`.
- **info**: for information only. Does not trigger a review.

The overall **`confidence`** is

$$
\text{confidence} = \min\big(\text{classification confidence},\ \text{mean confidence of fields that have a value}\big)
$$

It is `null` when nothing was extracted. **`needs_review`** is `true` when the confidence is
below `EXTRACTION_MIN_CONFIDENCE`, when there is any warning or error, or when nothing could
be extracted.

## Testing

```bash
pytest                 # 361 tests
pytest --cov=app
```

The tests never call OpenAI and don't need an API key. The LLM sits behind a small
`LLMClient` protocol, and the tests inject a fake client
([tests/fakes.py](tests/fakes.py)) that returns scripted structured answers. The suite
covers:

- Schemas, config validation and the error envelope
- File validation using real PDF and image bytes built in memory
- Text extraction, OCR fallback and vision fallback
- The classifier, the extractor and the anti-hallucination conversion
- Business rules and assessment
- The API: upload, polling, listing, deleting, auth and the OpenAPI examples
- End-to-end pipeline runs

OCR tests are skipped automatically when Tesseract isn't installed.

## Project structure

```text
app/
├── main.py                 # App factory: wiring, middleware, exception handlers
├── api/
│   ├── router.py           # Route registration and auth dependencies
│   ├── dependencies.py     # Settings/service providers, API key check
│   ├── examples.py         # OpenAPI response examples
│   └── routes/             # health, documents, document_types
├── core/                   # config, errors, logging, request-ID middleware
├── validation/
│   ├── file_validation.py      # Size, magic bytes, filename sanitising
│   └── document_validation.py  # Business rules, confidence, needs_review
├── extraction/
│   ├── text_extraction.py  # PDF/image text layer, OCR and vision fallback
│   ├── ocr.py              # OCR engine abstraction (Tesseract)
│   ├── llm_schemas.py      # LLM output schemas + anti-hallucination conversion
│   └── data_extractor.py   # Structured field extraction
├── classification/
│   └── classifier.py       # Document type classification
├── llm/                    # LLMClient protocol, OpenAI implementation, input building
├── models/                 # Internal domain models (uploaded document, page content)
├── schemas/                # Public API schemas (per-document-type data, results, errors)
└── services/
    ├── document_processor.py  # Pipeline orchestration
    └── document_store.py      # Result storage (in-memory implementation)
tests/                      # pytest suite with a fake LLM client
```

## Design decisions and limitations

- **Results are stored in memory.** `InMemoryDocumentStore` is limited in size and is lost on
  restart. For the same reason the service runs a **single worker**: results are not shared
  between processes. A Redis or Postgres store only needs to implement the `DocumentStore`
  protocol.
- **Background work uses FastAPI `BackgroundTasks`**, which is enough for a single instance.
  For more throughput, a task queue (Celery, RQ or Arq) would be the next step.
- **Uploaded files are never written to disk.** Only the extracted results are kept.
- **Cost and size limits.** Classification reads only the first pages. Very long documents
  are cut at `EXTRACTION_MAX_CHARS`, which adds a warning and sets the review flag.
- **Coordinates.** `source.bbox` exists in the schema but is not filled in yet. Citations are
  page number plus text snippet.
- **LLM provider.** OpenAI is the implementation included here. Other providers only need to
  implement the `LLMClient` protocol.

## Security

- Optional API key, compared in constant time. A warning is logged if the app runs in
  production without one.
- Upload size is enforced while the file is being read. File types are detected from
  content, and encrypted or malformed files are rejected. Client filenames are cleaned and
  used for display only.
- Document text is treated as untrusted input in every prompt.
- Error responses never include stack traces or internal details. Server-side logs use
  request IDs to correlate entries.
- The container runs as non-root on a read-only filesystem with no Linux capabilities.
- Run it behind a TLS-terminating reverse proxy. Uvicorn only trusts `X-Forwarded-*`
  headers from the addresses listed in `FORWARDED_ALLOW_IPS`.

## License

[MIT](LICENSE) © 2026 Taukir Sheikh

This project depends on [PyMuPDF](https://pymupdf.readthedocs.io/), which is licensed under
**AGPL-3.0** (a commercial licence is available from Artifex). If you distribute this
software, or offer it as a network service, check that you comply with AGPL-3.0 or obtain a
commercial PyMuPDF licence.
