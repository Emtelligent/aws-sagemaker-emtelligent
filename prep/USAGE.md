# emtelligent Prep API on Amazon SageMaker — usage guide

The emtelligent Prep API takes a bundle of clinical documents — one PDF or TIFF
holding several documents one after another (reports, notes, letters) — and
splits it into its documents. For each one it decides the document type,
reads its text, and extracts its metadata: date, institution, author, patient,
a summary. The answer is ready to send to the emtelligent NLP API: one record
per document, as JSON Lines.

On AWS Marketplace it runs entirely inside your own AWS account. The model
runs with network isolation: your documents never leave your account and are
never sent to emtelligent.

Full documentation of the emtelligent Prep API is at
[docs.emtelligent.com](https://docs.emtelligent.com/prep/overview). This guide covers what is specific to
running it on SageMaker.

Three files come with this guide: `getting-started.ipynb`, a Jupyter notebook
that deploys the API and sends it a sample bundle through an asynchronous
endpoint and a batch transform job; `prep-sagemaker.openapi.json`, the formal
description of the requests the endpoint accepts and the responses it returns
(OpenAPI 3.1); and `FAQ.txt`, answers about the model's inputs and outputs,
with sample requests and results.

## Choosing an instance

The service chooses its GPU settings from the GPUs it finds; there is nothing
to configure. It needs GPUs with **80 GB of memory or more in all, and at
least 48 GB each**.

### Supported instances

The model package runs only on these instance types; SageMaker refuses any
other. Use them with an asynchronous endpoint (a bundle takes minutes, longer
than a real-time endpoint allows) or batch transform.

| Instance type | Hardware | Asynchronous endpoint | Batch transform |
|---|---|:-:|:-:|
| `ml.g6e.12xlarge` | 4 × L40S 48 GB, 48 vCPUs | ✓ | ✓ |
| `ml.g6e.24xlarge` | 4 × L40S 48 GB, 96 vCPUs | ✓ | ✓ |
| `ml.g6e.48xlarge` | 8 × L40S 48 GB, 192 vCPUs | ✓ | ✓ |
| `ml.p5.4xlarge` | 1 × H100 80 GB, 16 vCPUs | ✓ | |

Instances with smaller GPUs are not supported: the endpoint does not become
healthy, and its log in Amazon CloudWatch says why.

### Throughput

| Instance | GPUs | vCPUs | Pages per hour |
| --- | --- | --- | --- |
| **`ml.g6e.24xlarge`** | 4 × L40S 48 GB | 96 | **~4,100** (measured on the same instance type in EC2) |
| `ml.g6e.12xlarge` | 4 × L40S 48 GB | 48 | **~4,100** (measured on the same instance type in EC2) |
| `ml.g6e.48xlarge` | 8 × L40S 48 GB | 192 | **~10,300** (measured) |

The service spreads its work over the GPUs it finds, so eight GPUs process
about two and a half times as many pages an hour as four. `ml.p5.4xlarge` (one
H100) is supported but not yet measured: expect well under half the four-GPU
rate.

Measured on 50 scanned clinical charts (2,180–2,371 pages; 26–62 pages per
chart), 12 at a time, with the default operation. GPU capacity can be scarce: use
**instance pools** to list several types (`InstancePools` in the endpoint
configuration, in order of preference; see the quick start).

**Bundle size.** A request may take at most 60 minutes. A chart is processed at
about 1.7 seconds a page on its own (about 2.6 with one GPU, measured on one
A100 80 GB), so send charts of up to about **1,500 pages** per request (about
1,200 on `ml.p5.4xlarge`), and split larger files.

## Quick start: an asynchronous endpoint

The quickest way to try the API: launch an asynchronous endpoint, send it a
bundle, read the records, and delete the endpoint. Bundles go to the endpoint
through Amazon S3, and results come back there.

You need:

- **The AWS CLI, version 2.34.40 or later** (older versions refuse
  `InstancePools`), with credentials that can create SageMaker
  models, endpoint configurations and endpoints, pass the execution role, and
  read and write your S3 bucket.
- **A subscription to the listing.** After subscribing on AWS Marketplace,
  choose *Continue to configuration* and select your region: the page shows
  the model package ARN for that region. The ARN differs from region to
  region, so use the one for the region you deploy in.
- **A SageMaker execution role**, the IAM role SageMaker runs the model
  with: one with the `AmazonSageMakerFullAccess` managed policy will do. It
  also needs to read and write the S3 bucket that holds your bundles and
  results.
- **Service quota** for the instance types you use (Service Quotas, Amazon
  SageMaker).

Set these once in your shell:

```bash
REGION=us-east-1                                   # the region you subscribed in
MODEL_PACKAGE="<model package ARN from your subscription>"
ROLE="<your SageMaker execution role ARN>"
BUCKET=<your S3 bucket>
NAME=prep-api                                      # name for the model, endpoint config and endpoint
```

### 1. Launch the endpoint

```bash
aws sagemaker create-model --region $REGION --model-name $NAME \
  --primary-container ModelPackageName=$MODEL_PACKAGE \
  --execution-role-arn $ROLE --enable-network-isolation

aws sagemaker create-endpoint-config --region $REGION --endpoint-config-name $NAME \
  --production-variants '[{"VariantName": "AllTraffic", "ModelName": "'$NAME'",
      "InstancePools": [{"InstanceType": "ml.g6e.12xlarge", "Priority": 1},
                        {"InstanceType": "ml.g6e.24xlarge", "Priority": 2},
                        {"InstanceType": "ml.g6e.48xlarge", "Priority": 3}],
      "InitialInstanceCount": 1,
      "InferenceAmiVersion": "al2023-ami-sagemaker-inference-gpu-4-1",
      "ContainerStartupHealthCheckTimeoutInSeconds": 3600}]' \
  --async-inference-config '{"ClientConfig": {"MaxConcurrentInvocationsPerInstance": 12},
      "OutputConfig": {"S3OutputPath": "s3://'$BUCKET'/prep-api/output/",
                       "S3FailurePath": "s3://'$BUCKET'/prep-api/failure/"}}'

aws sagemaker create-endpoint --region $REGION --endpoint-name $NAME --endpoint-config-name $NAME
aws sagemaker wait endpoint-in-service --region $REGION --endpoint-name $NAME
```

SageMaker uses the first type in `InstancePools` it has capacity for. The
model is ready about 20 minutes after the endpoint is created. If no listed
type has capacity, creation fails after about 30 minutes with
`InsufficientInstanceCapacity`; delete the endpoint (step 4) before trying
again later. The `wait` command gives up after an hour. If it does, run it
again, or check the status with
`aws sagemaker describe-endpoint --region $REGION --endpoint-name $NAME --query EndpointStatus`.

### 2. Send a bundle

Upload the bundle to S3 and invoke the endpoint with its location, as
`application/pdf` or `image/tiff`:

```bash
aws s3 cp bundle.pdf s3://$BUCKET/prep-api/input/bundle.pdf
aws sagemaker-runtime invoke-endpoint-async --region $REGION --endpoint-name $NAME \
  --input-location s3://$BUCKET/prep-api/input/bundle.pdf \
  --content-type application/pdf \
  --invocation-timeout-seconds 3600
```

The command returns at once with two S3 locations, `OutputLocation` and
`FailureLocation`. When processing finishes, the records appear at
`OutputLocation`. If the request fails, the error (`{"error": "<message>"}`,
see "Results and errors") appears at `FailureLocation` instead. A bundle takes about 1.7
seconds a page when it is processed on its own (see "Bundle size").

### 3. View the records

Look for the result, then copy it:

```bash
aws s3 ls <OutputLocation>       # nothing listed: not finished yet, or failed
aws s3 cp <OutputLocation> records.jsonl
```

The answer is JSON Lines: one record per document found, in bundle order (see
"Results and errors"). With [jq](https://jqlang.org/), list each document's position,
type, title and date:

```bash
jq -r '[.source_document_id_2, .category, .subcategory, .description, .chartdate] | @tsv' records.jsonl
```

which prints lines such as

```
0001	Cardiology	ECG	ECG Report	2022-03-04
```

### 4. Delete the endpoint

A running endpoint is billed by the hour until you delete it, whether or not
it receives requests. Delete the endpoint, its configuration and the model:

```bash
aws sagemaker delete-endpoint --region $REGION --endpoint-name $NAME
aws sagemaker delete-endpoint-config --region $REGION --endpoint-config-name $NAME
aws sagemaker delete-model --region $REGION --model-name $NAME
```

After a failed creation, run them too, before creating an endpoint with the
same name again.

## Deploying

Subscribe to the listing, create a model from the model package, and deploy
it to an **asynchronous endpoint**, as in the quick start: bundles take
minutes, longer than a real-time endpoint allows. Always set network isolation
on the model (the listing requires it).

Which way to deploy:

| | Asynchronous endpoint (recommended) | Batch transform |
| --- | --- | --- |
| Use for | bundles sent as they arrive | large sets of bundles already in S3 |
| Bundle size | up to 1 GB | up to 25 MB per request (a JSON body's base64 makes a bundle a third larger, so about 18 MB) |
| Time per request | up to 60 minutes | up to 60 minutes (set `InvocationsTimeoutInSeconds`) |

A real-time endpoint allows at most 60 seconds a request, too short for a bundle.

Settings to use:

| Setting | Value | Why |
|---|---|---|
| `InferenceAmiVersion` | `al2023-ami-sagemaker-inference-gpu-4-1` | a current GPU driver, which the container needs |
| `ContainerStartupHealthCheckTimeoutInSeconds` | `3600` | the model is ready about 20 minutes after the endpoint is created |
| `InstancePools` | up to five instance types, with priorities | SageMaker uses the first type it has capacity for. Needs AWS CLI 2.34.40 or later, or boto3 1.43.1 or later |
| `MaxConcurrentInvocationsPerInstance` | `12` | bundles are processed together, so several in flight keep the instance busy |
| `InvocationTimeoutSeconds` (each request) | `3600` | a large bundle takes many minutes |

When you no longer need the endpoint, delete it (step 4 of the quick start):
it is billed until you do.

## Sending bundles

Send one bundle per request, as itself, as `application/pdf` or `image/tiff`;
or as `application/json` with the bundle base64-encoded and options in the
body (see "Options"). Each request is processed independently, so send many
at once: up to `MaxConcurrentInvocationsPerInstance` per instance are
processed together, and the rest wait in the endpoint's queue.

In Python, with boto3:

```python
import boto3

runtime = boto3.client("sagemaker-runtime")
response = runtime.invoke_endpoint_async(
    EndpointName="my-prep-endpoint",
    InputLocation="s3://my-bucket/in/bundle.pdf",
    ContentType="application/pdf",
    InvocationTimeoutSeconds=3600,
)
print(response["OutputLocation"])   # the result appears here
```

### Options

Options go in the custom attributes header, as `key=value` pairs separated by
`;` — for example `CustomAttributes="operation=split-ocr;nosplit=all"`.
Options that take a structure (`ep_rollup`) need the JSON form instead: send
`application/json` with the bundle base64-encoded:

```json
{"document": "<the bundle, base64>",
 "operation": "split-ocr-ep",
 "params": {"ep_rollup": {"subject_dob": "1966-08-01", "subject_gender": "male"}}}
```

| Option | Values | Default | Effect |
| --- | --- | --- | --- |
| `operation` | `split-ocr-ep`, `split-ocr`, `split`, `ocr` | `split-ocr-ep` | the steps: split the bundle into documents, read their text, build the records for the emtelligent NLP API. `ocr` reads the file as one document without splitting |
| `nosplit` | `all`, `fast` | not set | don't split: treat the whole file as one document, typed and described from all its pages (`all`) or from its first five (`fast`, quicker) |
| `sections` | `true`, `false` | `false` | also split documents into their sections |
| `splitter_version` | `v1`, `v2`, `v3` | the current default | the splitting method |
| `ep_rollup` | an object of field → value | — | values to set on every record of the bundle (e.g. `subject_id`, `subject_dob`, `subject_gender`), in place of what is found in the documents; `text`, `pdf`, `id` and `document_summary` cannot be set |
| `include_pdfs` | `true`, `false` | `false` | include each document's PDF in the JSON summary. JSON Lines records always carry their PDF |
| `output` | `jsonl`, `json` | `jsonl` | the answer's form (see "Results and errors") |

The `Accept` header can also ask for the JSON summary: `Accept:
application/json` (`--accept application/json` in the AWS CLI). It is the only
way to choose the summary in batch transform besides a JSON body.

### Batch transform

For bundles already in S3, point a batch transform job at their S3 prefix,
with `ContentType` set to the bundles' type and `SplitType` `None`: each file
is one request. Each bundle's result is written to the output prefix under its
name with `.out` added (`bundle.pdf` gives `bundle.pdf.out`).

- Batch transform cannot send custom attributes. A PDF or TIFF sent as itself
  is processed with the defaults (`operation=split-ocr-ep`, JSON Lines). To set
  options, send `application/json` bodies (the bundle base64-encoded, as
  above); base64 makes a file a third larger, so a bundle in a JSON body can be
  about 18 MB. `TransformOutput`'s `Accept`
  chooses the JSON summary.
- The job asks the model for its settings and sends 4 bundles at once, each up
  to **25 MB** (SageMaker limits the two together). Send larger bundles to an
  asynchronous endpoint.
- SageMaker's default time limit for a batch request is 10 minutes: set
  `InvocationsTimeoutInSeconds` to `3600` in the job's `ModelClientConfig`.
- Set `TransformAmiVersion` to `al2-ami-sagemaker-batch-gpu-535`.

This example runs a job over every PDF under an S3 prefix. It uses the model
created in the quick start; a batch job needs only the model, and no endpoint
has to be running:

```bash
aws s3 cp bundle.pdf s3://$BUCKET/prep-api/batch-input/bundle.pdf

JOB=prep-api-batch-1                   # job names must be unique in your account
aws sagemaker create-transform-job --region $REGION --transform-job-name $JOB \
  --model-name $NAME \
  --transform-input '{"DataSource": {"S3DataSource": {"S3DataType": "S3Prefix",
                          "S3Uri": "s3://'$BUCKET'/prep-api/batch-input/"}},
                      "ContentType": "application/pdf", "SplitType": "None"}' \
  --transform-output '{"S3OutputPath": "s3://'$BUCKET'/prep-api/batch-output/"}' \
  --transform-resources '{"InstanceType": "ml.g6e.12xlarge", "InstanceCount": 1,
                          "TransformAmiVersion": "al2-ami-sagemaker-batch-gpu-535"}' \
  --model-client-config '{"InvocationsTimeoutInSeconds": 3600, "InvocationsMaxRetries": 1}'
aws sagemaker wait transform-job-completed-or-stopped --region $REGION --transform-job-name $JOB
aws sagemaker describe-transform-job --region $REGION --transform-job-name $JOB \
  --query '[TransformJobStatus, FailureReason]'
```

Before the first bundle, the job's instance starts and loads the model, as an
endpoint's does (about 20 minutes), so expect even a small job to take that
long. When you no longer need the model, delete it with
`aws sagemaker delete-model`.

## Results and errors

### JSON Lines (default for operations that build records)

One line per document, in bundle order:

```json
{"id": "7f970dde21404de98b1e03f23c81a86d-0001", "source_document_id_2": "0001",
 "category": "Cardiology", "subcategory": "ECG", "original_category": "Cardiology",
 "description": "ECG Report", "chartdate": "2022-03-04", "institution": "City Hospital",
 "author_name": "Obi Okonkwo", "requestor": "Valeria Perrin",
 "subject_name": "Shui Chan", "subject_id": "11110001", "source_document_id": "1000001",
 "document_summary": "...", "text": "City Hospital ECG Report ...", "pdf": "<base64>"}
```

| Field | Meaning |
| --- | --- |
| `id` | `<request id>-<NNNN>`, unique per document |
| `source_document_id_2` | the document's position in the bundle (`0001`, `0002`, ...) |
| `category`, `subcategory` | the document type, e.g. `Radiology` / `CT`, `Clinical` / `Discharge Summary`, `Pathology` / `Surgical Pathology` |
| `original_category` | the broad category as first assigned |
| `description` | a short title, e.g. `Right Wrist MRI` |
| `chartdate` | the document's date (`YYYY-MM-DD`) |
| `institution` | the hospital, clinic or laboratory |
| `author_name` | who wrote or signed the document |
| `requestor` | who requested it (ordering clinician) |
| `subject_name`, `subject_id` | the patient's name and identifier as written in the document |
| `source_document_id` | the document's own identifier (report, accession or similar number) |
| `document_summary` | a short summary |
| `text` | the document's text |
| `pdf` | the document's pages as a PDF, base64-encoded (always present in JSON Lines) |
| others | any fields set with `ep_rollup` |

A field the document does not show is empty or `n/a`.

Each line is a document in the emtelligent NLP API's input format: send the
lines to it to analyse the documents.

### JSON summary (`output=json`, and operations without records)

```json
{"job_id": "...", "status": "done", "operation": "split-ocr",
 "documents": [{"id": "bundle/0001", "pages": [1], "metadata": {"category": "Cardiology", "...": "..."},
                "text": "...", "emtellipro": {"...": "the record, when built"}}]}
```

`pages` are the bundle's page numbers in each document; `metadata` holds the
fields above, with the short title as `document_heading` and a one-sentence
description as `document_description`; `emtellipro` is the document's record,
when built, and `emtellipro_jsonl` all the records as JSON Lines. The summary
leaves out the PDFs unless the request sets `include_pdfs=true`.

### Errors

An error's body is `{"error": "<message>"}`. On an asynchronous endpoint it
appears at the request's `FailureLocation` instead of `OutputLocation`.

| Answer | Meaning |
| --- | --- |
| a result | the bundle was processed; a job that partly failed still answers with what it produced, and the JSON summary then lists `errors` |
| 400 | a request the endpoint cannot use: a document that is not a PDF or TIFF, a JSON body without a base64 `document`, or an unknown option or value (the message says which) |
| 413 | the upload is larger than the container's limit (2,048 MB; an asynchronous request is held to SageMaker's 1 GB before that) |
| 415 | not `application/pdf`, `image/tiff` or `application/json` |
| 500 with `errors` | processing failed and produced no documents; the JSON summary lists what failed |
| 504 | not finished within the time limit; the work was cancelled. Split very large files |

## Logs and privacy

The container writes its logs to Amazon CloudWatch in your account. Document
text and patient details are never written to them; they show request sizes,
document counts and timings. Bundles, documents and results are
deleted from the instance after each answer.

## Support

Contact emtelligent support with the endpoint name and the time of the
request: support@emtelligent.com for technical support, info@emtelligent.com
for commercial questions.
