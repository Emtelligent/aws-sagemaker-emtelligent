# emtelligent OCR API on Amazon SageMaker — usage guide

The emtelligent OCR API reads documents — scanned or digital PDFs, TIFF,
PNG and JPEG — and returns, for each page, its layout blocks (titles,
paragraphs, tables, headers and footers, figures, ...) with their position on
the page and their text. It can also return just the text of each page.

On AWS Marketplace it runs entirely inside your own AWS account. The model
runs with network isolation: your documents never leave your account and are
never sent to emtelligent.

Full documentation of the emtelligent OCR API is at
[docs.emtelligent.com](https://docs.emtelligent.com/ocr/overview). This guide covers what is specific to
running it on SageMaker.

Three files come with this guide: `getting-started.ipynb`, a Jupyter notebook
that deploys the API and sends it a sample document through a real-time
endpoint, an asynchronous endpoint and a batch transform job;
`ocr-sagemaker.openapi.json`, the formal description of the requests the
endpoint accepts and the responses it returns (OpenAPI 3.1); and `FAQ.txt`,
answers about the model's inputs and outputs, with sample requests and
results.

## Choosing an instance

The container sizes itself to the instance it runs on; there is nothing to
configure.

### Supported instances

The model package runs only on these instance types; SageMaker refuses any
other. Endpoints are real-time and asynchronous endpoints.

| Instance types | Hardware | Endpoints | Batch transform |
|---|---|:-:|:-:|
| `ml.g6e.4xlarge` | 1 × L40S 48 GB, 16 vCPUs | ✓ | |
| `ml.g6e.8xlarge` | 1 × L40S 48 GB, 32 vCPUs | ✓ | |
| `ml.g6e.16xlarge` | 1 × L40S 48 GB, 64 vCPUs | ✓ | |
| `ml.g5.8xlarge` | 1 × A10G 24 GB, 32 vCPUs | ✓ | |
| `ml.g5.16xlarge` | 1 × A10G 24 GB, 64 vCPUs | ✓ | ✓ |
| `ml.g6.8xlarge` | 1 × L4 24 GB, 32 vCPUs | ✓ | |
| `ml.g6.16xlarge` | 1 × L4 24 GB, 64 vCPUs | ✓ | ✓ |
| `ml.g5.12xlarge` | 4 × A10G 24 GB, 48 vCPUs (one GPU is used) | | ✓ |

### Throughput

Use one GPU instance with many vCPUs: the work grows with the number of pages
and of blocks on them, and both the GPU and the CPUs matter.

| Instance | GPU | vCPUs | Pages per hour | Notes |
| --- | --- | --- | --- | --- |
| **`ml.g6e.16xlarge`** | 1 × L40S 48 GB | 64 | **~12,300** | recommended |
| `ml.g6e.8xlarge` | 1 × L40S 48 GB | 32 | ~12,400 | the same with half the vCPUs (measured on the same EC2 instance type) |
| `ml.g5.16xlarge` | 1 × A10G 24 GB | 64 | ~7,000 | where `ml.g6e` has no capacity |
| `ml.g5.8xlarge` | 1 × A10G 24 GB | 32 | ~7,000 (expected) | |
| `ml.g6.16xlarge` | 1 × L4 24 GB | 64 | ~5,400 (expected) | where neither has capacity |
| batch transform, `ml.g5.12xlarge` | 1 of 4 × A10G | 48 | ~5,200 (expected) | |

Instances with fewer than 32 vCPUs (`ml.g6e.4xlarge`) are slower: page
rendering needs the CPUs. Instances not in this table were not measured.

Measured on 50 mixed clinical charts (2,371 pages; about 11 blocks a page),
many documents in flight at once; "expected" sizes are scaled from earlier
measurements on the same instances. Text and tables match emtelligent's hosted
OCR service. Documents with fewer blocks per page go faster. Instances with
more than one GPU use only one: choose single-GPU instances.

GPU capacity can be scarce. Use **instance pools** (see "Deploying") to list
several types at once.

## Quick start: a real-time endpoint

The quickest way to try the API: launch a real-time endpoint, send it a
document, read the result, and delete the endpoint. A real-time endpoint
answers each request directly, with no S3 bucket involved, but it allows each
request at most 6 MB and 60 seconds: single pages and short documents. For
longer documents and production use, use an asynchronous endpoint (see
"Deploying").

You need:

- **The AWS CLI, version 2.34.40 or later** (older versions refuse
  `InstancePools`), with credentials that can create SageMaker
  models, endpoint configurations and endpoints, and pass the execution role.
- **A subscription to the listing.** After subscribing on AWS Marketplace,
  choose *Continue to configuration* and select your region: the page shows
  the model package ARN for that region. The ARN differs from region to
  region, so use the one for the region you deploy in.
- **A SageMaker execution role**, the IAM role SageMaker runs the model
  with: one with the `AmazonSageMakerFullAccess` managed policy will do. For
  asynchronous endpoints and batch transform it also needs to read and write
  the S3 bucket that holds your documents and results.
- **Service quota** for the instance types you use (Service Quotas, Amazon
  SageMaker).

Set these once in your shell:

```bash
REGION=us-east-1                                   # the region you subscribed in
MODEL_PACKAGE="<model package ARN from your subscription>"
ROLE="<your SageMaker execution role ARN>"
NAME=ocr-api-rt                                    # name for the model, endpoint config and endpoint
```

### 1. Launch the endpoint

```bash
aws sagemaker create-model --region $REGION --model-name $NAME \
  --primary-container ModelPackageName=$MODEL_PACKAGE \
  --execution-role-arn $ROLE --enable-network-isolation

aws sagemaker create-endpoint-config --region $REGION --endpoint-config-name $NAME \
  --production-variants '[{"VariantName": "AllTraffic", "ModelName": "'$NAME'",
      "InstancePools": [{"InstanceType": "ml.g6e.16xlarge", "Priority": 1},
                        {"InstanceType": "ml.g5.16xlarge", "Priority": 2},
                        {"InstanceType": "ml.g6.16xlarge", "Priority": 3}],
      "InitialInstanceCount": 1,
      "InferenceAmiVersion": "al2023-ami-sagemaker-inference-gpu-4-1",
      "ContainerStartupHealthCheckTimeoutInSeconds": 1200}]'
# no --async-inference-config: that is what makes the endpoint real-time

aws sagemaker create-endpoint --region $REGION --endpoint-name $NAME --endpoint-config-name $NAME
aws sagemaker wait endpoint-in-service --region $REGION --endpoint-name $NAME
```

SageMaker uses the first type in `InstancePools` it has capacity for. The
endpoint is in service about 7–8 minutes after it is created. If no listed
type has capacity, creation fails after about 30 minutes with
`InsufficientInstanceCapacity`; delete the endpoint (step 4) before trying
again later.

### 2. Send a document

Send one document per request, as itself, with its content type
(`application/pdf`, `image/tiff`, `image/png` or `image/jpeg`). `output=text`
asks for each page's text:

```bash
aws sagemaker-runtime invoke-endpoint --region $REGION --endpoint-name $NAME \
  --content-type application/pdf \
  --custom-attributes "output=text" \
  --body fileb://report.pdf out.json
```

`fileb://` sends the file as it is. With `file://`, AWS CLI version 2 expects
the body in base64. The command prints the response's content
type and writes the result to `out.json`. A page takes about 5–11 seconds; a
17-page document about 20 seconds. If the request is refused, the command
fails with a `ModelError` that gives the status and the container's message
(see "Results and errors"), and writes no result.

### 3. View the result

With [jq](https://jqlang.org/), print each page's text:

```bash
jq -r '.pages[] | "--- page \(.page_number)\n\(.text)"' out.json
```

Without `--custom-attributes`, the answer is the full result with each
page's layout blocks (see "Result reference"). To list each block's label and
the start of its text:

```bash
jq -r '.pages[] | .page_number as $p | .text_layout[]
  | [$p, .label, (.text // "" | gsub("\n"; " ") | .[0:60])] | @tsv' out.json
```

### 4. Delete the endpoint

A running endpoint is billed by the hour until you delete it, whether or not
it receives requests. Delete the endpoint, its configuration and the model:

```bash
aws sagemaker delete-endpoint --region $REGION --endpoint-name $NAME
aws sagemaker delete-endpoint-config --region $REGION --endpoint-config-name $NAME
aws sagemaker delete-model --region $REGION --model-name $NAME
```

The same three commands delete an asynchronous endpoint. After a failed
creation, run them too, before creating an endpoint with the same name again.

## Deploying

Subscribe to the listing, then create a model from the model package and
deploy it. Always set **network isolation** on the model (the listing requires
it), and set the host image that carries a current GPU driver:

- endpoints: `InferenceAmiVersion` = `al2023-ami-sagemaker-inference-gpu-4-1`
- batch transform: `TransformAmiVersion` = `al2-ami-sagemaker-batch-gpu-535`

Without it, instances whose default driver is too old (`ml.g5` among them)
stop at start-up with a message in the log naming this setting.

Which way to deploy:

| | Asynchronous endpoint (recommended) | Real-time endpoint | Batch transform |
| --- | --- | --- | --- |
| Use for | long documents (up to an hour each), steady or bursty traffic | single pages and short documents needing an answer in the same call | large sets of files already in S3 |
| Document size | up to 500 MB | up to 6 MB | up to 12 MB |
| Time per request | up to 60 minutes | up to 60 seconds | up to 60 minutes (set `InvocationsTimeoutInSeconds`) |

Settings to use:

| Setting | Value | Why |
|---|---|---|
| `InferenceAmiVersion` | `al2023-ami-sagemaker-inference-gpu-4-1` | the GPU driver the container needs |
| `ContainerStartupHealthCheckTimeoutInSeconds` | `1200` or more | the model is ready about 7–8 minutes after the endpoint is created |
| `InstancePools` | up to five instance types, with priorities | SageMaker uses the first type it has capacity for. Needs AWS CLI 2.34.40 or later, or boto3 1.43.1 or later |
| `MaxConcurrentInvocationsPerInstance` (asynchronous) | `8` or more | documents are processed together, so several in flight keep the instance busy |

This example creates an asynchronous endpoint. It uses `REGION`,
`MODEL_PACKAGE` and `ROLE` as set in the quick start, plus your S3 bucket:

```bash
NAME=ocr-api
BUCKET=<your S3 bucket>

aws sagemaker create-model --region $REGION --model-name $NAME \
  --primary-container ModelPackageName=$MODEL_PACKAGE \
  --execution-role-arn $ROLE --enable-network-isolation

aws sagemaker create-endpoint-config --region $REGION --endpoint-config-name $NAME \
  --production-variants '[{"VariantName": "AllTraffic", "ModelName": "'$NAME'",
      "InstancePools": [{"InstanceType": "ml.g6e.16xlarge", "Priority": 1},
                        {"InstanceType": "ml.g5.16xlarge", "Priority": 2},
                        {"InstanceType": "ml.g6.16xlarge", "Priority": 3}],
      "InitialInstanceCount": 1,
      "InferenceAmiVersion": "al2023-ami-sagemaker-inference-gpu-4-1",
      "ContainerStartupHealthCheckTimeoutInSeconds": 1200}]' \
  --async-inference-config '{"ClientConfig": {"MaxConcurrentInvocationsPerInstance": 8},
      "OutputConfig": {"S3OutputPath": "s3://'$BUCKET'/ocr-api/output/",
                       "S3FailurePath": "s3://'$BUCKET'/ocr-api/failure/"}}'

aws sagemaker create-endpoint --region $REGION --endpoint-name $NAME --endpoint-config-name $NAME
aws sagemaker wait endpoint-in-service --region $REGION --endpoint-name $NAME
```

If no listed type has capacity, endpoint creation fails after about 30 minutes
with `InsufficientInstanceCapacity`. Delete the failed endpoint (see "Delete
the endpoint" in the quick start), then try again later or with other types.
When you no longer need the endpoint, delete it the same way: it is billed
until you do.

## Sending documents

Send one document per request, as itself, with its content type:
`application/pdf`, `image/tiff`, `image/png` or `image/jpeg`. The container
checks the file's first bytes, not the content type, so a file that is not
one of these four is refused with HTTP 415.

To send a document to an asynchronous endpoint, upload it to S3 and invoke the
endpoint with its location:

```bash
aws s3 cp report.pdf s3://$BUCKET/ocr-api/input/report.pdf
aws sagemaker-runtime invoke-endpoint-async --region $REGION --endpoint-name $NAME \
  --input-location s3://$BUCKET/ocr-api/input/report.pdf \
  --content-type application/pdf \
  --invocation-timeout-seconds 3600
```

The command returns at once with two S3 locations, `OutputLocation` and
`FailureLocation`. When processing finishes, the result appears at
`OutputLocation`. If the request fails, the error (`{"error": "<message>"}`,
see "Results and errors") appears at `FailureLocation` instead. Look for
either one, then copy the result:

```bash
aws s3 ls <OutputLocation>       # nothing listed: not finished yet, or failed
aws s3 cp <OutputLocation> out.json
```

Each request is processed independently, so send many at once: up to
`MaxConcurrentInvocationsPerInstance` per instance are processed together, and
the rest wait in the endpoint's queue. A request may take up to one hour.

On a real-time endpoint, send the document in the request itself with
`invoke-endpoint` (see "Send a document" in the quick start).

### Output format

Choose the output with the custom attributes header
(`--custom-attributes "output=text"` in the AWS CLI, `CustomAttributes="output=text"` in boto3):

| `output=` | Answer |
| --- | --- |
| `json` (default) | the full result: pages and their layout blocks (see "Result reference") |
| `text` | `{"pages": [{"page_number", "text"}], "text", "failed_pages"}`: each page's text, every block with text in `text_layout` order (text printed in images and charts included); `text` is all pages joined. Tables are column-aligned text |
| `markdown` | the same, with tables in Markdown |

Batch transform cannot send custom attributes, so batch results are always the
full result (`output=json`); each page's `text` field holds its text.

### Batch transform

For documents already in S3, point a batch transform job at their S3 prefix,
with `ContentType` set to the documents' type and `SplitType` `None`: each
file is one request. Each document's result is written to the output prefix
under its name with `.out` added (`report.pdf` gives `report.pdf.out`).

The job asks the model for its settings and sends 8 documents at once, each up
to 12 MB (SageMaker limits the two together); use an asynchronous endpoint for
larger documents. SageMaker's default time limit for a batch request is 10
minutes: set `InvocationsTimeoutInSeconds` to `3600` in the job's
`ModelClientConfig` for long documents.

This example runs a job over every PDF under an S3 prefix. It uses a model
created with `create-model` as in "Deploying"; a batch job needs only the
model, and no endpoint has to be running:

```bash
aws s3 cp report.pdf s3://$BUCKET/ocr-api/batch-input/report.pdf

JOB=ocr-api-batch-1                    # job names must be unique in your account
aws sagemaker create-transform-job --region $REGION --transform-job-name $JOB \
  --model-name $NAME \
  --transform-input '{"DataSource": {"S3DataSource": {"S3DataType": "S3Prefix",
                          "S3Uri": "s3://'$BUCKET'/ocr-api/batch-input/"}},
                      "ContentType": "application/pdf", "SplitType": "None"}' \
  --transform-output '{"S3OutputPath": "s3://'$BUCKET'/ocr-api/batch-output/"}' \
  --transform-resources '{"InstanceType": "ml.g5.12xlarge", "InstanceCount": 1,
                          "TransformAmiVersion": "al2-ami-sagemaker-batch-gpu-535"}' \
  --model-client-config '{"InvocationsTimeoutInSeconds": 3600, "InvocationsMaxRetries": 1}'
aws sagemaker wait transform-job-completed-or-stopped --region $REGION --transform-job-name $JOB
aws sagemaker describe-transform-job --region $REGION --transform-job-name $JOB \
  --query '[TransformJobStatus, FailureReason]'
```

One job reads files of one content type: put PDFs and images under separate
prefixes. A job over 11 documents (179 pages) took about 8 minutes, most of it
starting the instance. When you no longer need the model, delete it with
`aws sagemaker delete-model`.

## Result reference

The default answer (`output=json`) is one JSON object for the document:

```json
{
  "job_id": "296ccf81-0b39-42b9-baac-a1e485c3b72b",
  "filename": "document",
  "total_pages": 17,
  "failed_pages": [],
  "pages": [
    {
      "page_number": 3,
      "text": "X-RAY REPORT SOUTHWESTERN IMAGING CENTER\nSUITE 201, ...",
      "text_layout": [
        {"label": "doc_title", "type": "text", "bbox": {"coord": [0.121, 0.052, 0.612, 0.031]},
         "text": "X-RAY REPORT SOUTHWESTERN IMAGING CENTER", "markdown": null, "html": null,
         "plaintext": null, "alignedtext": null,
         "lines": [], "words": [], "cell_boxes": [], "page_reading_order": null, "doc_reading_order": null},
        {"label": "text", "type": "text", "bbox": {"coord": [0.121, 0.182, 0.338, 0.092]},
         "text": "Requesting Physician: Dr. Ulick Martin Patient Name: ...", "...": "..."}
      ],
      "text_lines": [],
      "text_words": [],
      "vlm_failed_blocks": [],
      "error": null,
      "error_type": null
    }
  ]
}
```

### The document

| Field | Type | Meaning |
| --- | --- | --- |
| `job_id` | string | an identifier for the request, also in the logs |
| `filename` | string | always `"document"` |
| `total_pages` | integer | pages in the document |
| `failed_pages` | list of integers | page numbers (from 1) that could not be read; empty when every page was read |
| `pages` | list | one entry per page, in page order |

### A page

| Field | Type | Meaning |
| --- | --- | --- |
| `page_number` | integer | from 1 |
| `text` | string | the page's text: the blocks' text in `text_layout` order, joined by line breaks |
| `text_layout` | list | the page's blocks, mostly top to bottom; blocks side by side (columns, a label beside its value) may come in either order -- use `bbox` where the arrangement matters (see "Blocks") |
| `error`, `error_type` | string or `null` | why the page failed, for a page in `failed_pages`; otherwise `null` |
| `text_lines`, `text_words`, `vlm_failed_blocks` | list | reserved; currently always empty |

### Blocks

| Field | Type | Meaning |
| --- | --- | --- |
| `label` | string | what the block is (below) |
| `bbox.coord` | 4 numbers | the block's box: `[left, top, width, height]`, each a fraction (0-1) of the page's width or height, measured from the top-left corner |
| `text` | string | the block's text. Lines within a block are separated by `\n`; a table's text is column-aligned, one row per line |
| `type` | string | `"table"` for a table, `"text"` for every other block |
| `markdown`, `html`, `plaintext`, `alignedtext` | string or `null` | for a table, the table in Markdown, in HTML, as tab-separated text and as column-aligned text (the same as `text`); `null` for other blocks |
| `lines`, `words`, `cell_boxes`, `page_reading_order`, `doc_reading_order` | | reserved; currently empty or `null` |

Formatting applied to block text:

- Header and footer blocks are plain text (labels `header` and `footer`).
- Section titles (`paragraph_title`) are in capitals with a trailing colon: `TECHNIQUE:`.

### Block labels

| `label` | What it is |
| --- | --- |
| `doc_title` | the document's title |
| `paragraph_title` | a section heading |
| `text`, `content` | body text |
| `abstract` | an abstract or summary paragraph |
| `table` | a table (its text is column-aligned, one row per line) |
| `header`, `footer` | page header and footer |
| `number` | a page number |
| `footnote`, `vision_footnote` | a footnote |
| `aside_text` | text beside the main flow (margin notes, side bars) |
| `reference`, `reference_content` | references and citations |
| `formula`, `formula_number` | an equation and its number |
| `algorithm` | pseudo-code or a procedure |
| `image`, `chart` | a picture or chart; any printed text in it is read (ECG report pages, for example, are often a `chart` holding all their values) |
| `figure_title` | a figure's caption |
| `seal` | a stamp or seal |

## Results and errors

An error's body is `{"error": "<message>"}`. On a real-time endpoint the AWS
CLI reports it as a `ModelError` that gives the status and this message.

| Answer | Meaning |
| --- | --- |
| 200 with `failed_pages` empty | every page read |
| 200 with page numbers in `failed_pages` | the document was read except those pages (each failed page carries an `error`) |
| 400 | an unknown `output=` value, or a document the OCR API rejected (an empty file, for example) |
| 413 | the document is larger than the upload limit (500 MB) |
| 415 | not a PDF, TIFF, PNG or JPEG |
| 422 | the request could not be processed as sent |
| 500 | the document could not be processed (`error` says why) |
| 503 | the endpoint is not ready or is overloaded; retry |
| 504 | not finished in time (real-time: send long documents to an asynchronous endpoint) |
| `ModelError` ("could not get a response") on a real-time endpoint | the document is over the 6 MB real-time limit: send it to an asynchronous endpoint |

## Logs and privacy

The container writes its logs to Amazon CloudWatch in your account. Document
text is never written to them; they show request sizes, page counts and
timings. Documents, page images and results are deleted from the
instance when each request is answered.

## Support

Contact emtelligent support with the endpoint or transform job name and the
time of the request: support@emtelligent.com for technical support,
info@emtelligent.com for commercial questions.
