# emtelligent NLP API on Amazon SageMaker — usage guide

The emtelligent NLP API reads clinical text and returns the medical terms it
finds — diagnoses, findings, procedures, medications, anatomy — mapped to
SNOMED CT, RxNorm and ICD-10-CM,
with attributes such as negation and uncertainty, and relations such as
medication dosage and follow-up recommendations.

On AWS Marketplace it runs entirely inside your own AWS account. The model
runs with network isolation: your documents never leave your account and are
never sent to emtelligent.

Full documentation of the processing features and the result format is at
[docs.emtelligent.com](https://docs.emtelligent.com/nlp/overview). This guide
covers what is specific to running it on SageMaker.

Three files come with this guide: `getting-started.ipynb`, a Jupyter notebook
that deploys the API and sends it documents through a real-time endpoint, an
asynchronous endpoint and a batch transform job;
`nlp-sagemaker.openapi.json`, the formal description of the requests the
endpoint accepts and the responses it returns (OpenAPI 3.1); and `FAQ.txt`,
answers about the model's inputs and outputs, with sample requests and
results.

## Three listings

| Listing | What it does | Instances |
|---|---|---|
| **emtelligent NLP API** (Core) | clinical entities linked to SNOMED CT, RxNorm and ICD-10-CM, with negation, uncertainty and other attributes, and follow-up, medication and reported-event relations | CPU |
| **emtelligent NLP API — Extended** | everything in Core, plus concept-link confidence, measurement units and the clinical relations (experiencer, measurement, image link, qualifier, temporality, anatomic site) | one GPU |
| **emtelligent NLP API — Clinical context** | everything in Extended, plus language-model features: who a finding belongs to (`entity-experiencer`), whether it is factual, hypothetical or generic (`entity-factuality`), validation of concept links and negation against the wider context (`entity-contextual-validity`), and document structure inference | GPU instances with 48 GB or more of GPU memory, or four or more 24 GB GPUs |

All three return the same [JSON result format](https://docs.emtelligent.com/nlp/reference/result-format).

### Features by listing

Name features in the `features` setting (see "Sending documents"). A feature
outside your listing is refused with HTTP 403, and the message names it.

| `features` value | Core | Extended | Clinical context |
|---|:-:|:-:|:-:|
| `snomed-ontology`, `rxnorm-ontology`, `snomedicd10cm-ontology` | ✓ | ✓ | ✓ |
| `entity-polarity`, `entity-uncertainty`, `entity-question-status`, `entity-guidance`, `entity-known-ambiguity` | ✓ | ✓ | ✓ |
| `followup-relations`, `medication-relations`, `reportedevent-relations` | ✓ | ✓ | ✓ |
| `text` | ✓ | ✓ | ✓ |
| `entity-concept-link-confidence`, `entity-measurement-unit` | | ✓ | ✓ |
| `experiencer-relations`, `measurement-relations`, `imagelink-relations`, `qualifier-relations`, `temporality-relations`, `anatomicsite-relations` | | ✓ | ✓ |
| `entity-experiencer`, `entity-factuality`, `entity-contextual-validity`, `document-infer-structure` | | | ✓ |

## Choosing an instance

The container sizes itself to the instance it runs on; there is nothing to
configure.

### Supported instances

Each listing runs only on these instance types; SageMaker refuses any other.
Endpoints are real-time and asynchronous endpoints.

| Listing | Instance types | Hardware | Endpoints | Batch transform |
|---|---|---|:-:|:-:|
| **Core** | `ml.m7i.2xlarge` | CPU, 8 vCPUs | ✓ | |
| **Core** | `ml.m5.2xlarge`, `ml.m5.4xlarge` | CPU, 8 or 16 vCPUs | | ✓ |
| **Extended** | `ml.g6e.xlarge`, `2xlarge`, `4xlarge` | one 48 GB GPU (L40S) | ✓ | ✓ |
| **Extended** | `ml.g6.xlarge`, `2xlarge`, `4xlarge` | one 24 GB GPU (L4) | ✓ | ✓ |
| **Extended** | `ml.g5.xlarge`, `2xlarge`, `4xlarge` | one 24 GB GPU (A10G) | ✓ | ✓ |
| **Clinical context** | `ml.g7e.2xlarge`, `4xlarge`, `8xlarge` | one 96 GB GPU (RTX PRO 6000) | ✓ | |
| **Clinical context** | `ml.g7e.12xlarge` | two 96 GB GPUs (RTX PRO 6000) | ✓ | |
| **Clinical context** | `ml.g6e.xlarge`, `2xlarge`, `4xlarge`, `8xlarge`, `16xlarge` | one 48 GB GPU (L40S) | ✓ | ✓ |
| **Clinical context** | `ml.g6e.12xlarge`, `24xlarge` | four 48 GB GPUs (L40S) | ✓ | ✓ |
| **Clinical context** | `ml.g6e.48xlarge` | eight 48 GB GPUs (L40S) | ✓ | ✓ |
| **Clinical context** | `ml.g5.12xlarge`, `ml.g5.24xlarge` | four 24 GB GPUs (A10G) | ✓ | ✓ |
| **Clinical context** | `ml.g6.12xlarge`, `ml.g6.24xlarge` | four 24 GB GPUs (L4) | ✓ | ✓ |
| **Clinical context** | `ml.g5.48xlarge`, `ml.g6.48xlarge` | eight 24 GB GPUs (A10G, L4) | | ✓ |

### Throughput

Throughput is given in millions of characters of text per hour
(1 million characters is roughly 100 discharge summaries or 700 radiology
reports), measured with every feature of the listing requested. Endpoints and
batch transform jobs process at the same rate once running; a batch job also
spends a few minutes starting (about 6 for Core and Extended, about 11 for
Clinical context).

| Listing | Instance | Hardware | Millions of characters per hour |
|---|---|---|---|
| **Core** | `ml.m7i.2xlarge` | CPU, 8 vCPUs | ~50 |
| **Core** | `ml.m5.2xlarge` | CPU, 8 vCPUs | ~35 |
| **Core** | `ml.m5.4xlarge` | CPU, 16 vCPUs | ~80 |
| **Extended** | `ml.g6e.xlarge` / `2xlarge` / `4xlarge` | one 48 GB GPU (L40S) | ~24 / ~48 / ~71 |
| **Extended** | `ml.g6.xlarge` / `2xlarge` / `4xlarge` | one 24 GB GPU (L4) | ~23 / ~35 / ~37 |
| **Extended** | `ml.g5.xlarge` / `2xlarge` / `4xlarge` | one 24 GB GPU (A10G) | ~20 / ~31 / ~33 |
| **Clinical context** | `ml.g7e.2xlarge`, `4xlarge`, `8xlarge` | one 96 GB GPU | ~5.0 |
| **Clinical context** | `ml.g7e.12xlarge` | two 96 GB GPUs | ~10 |
| **Clinical context** | `ml.g6e.xlarge` to `16xlarge` | one 48 GB GPU | ~2.0 |
| **Clinical context** | `ml.g6e.12xlarge`, `ml.g6e.24xlarge` | four 48 GB GPUs | ~8.1 |
| **Clinical context** | `ml.g6e.48xlarge` | eight 48 GB GPUs | ~16 |
| **Clinical context** | `ml.g5.12xlarge`, `ml.g5.24xlarge` | four 24 GB GPUs (A10G) | ~1.4 |
| **Clinical context** | `ml.g6.12xlarge`, `ml.g6.24xlarge` | four 24 GB GPUs (L4) | ~1.5 |
| **Clinical context** | `ml.g5.48xlarge`, `ml.g6.48xlarge` | eight 24 GB GPUs | ~3.0 |

For Clinical context, the GPUs set the rate: larger instances of the same GPU
add nothing, and more GPUs add proportionally.

For higher Core throughput on a single endpoint, larger instances are
available through a private offer: contact emtelligent.

Measured on a mix of discharge summaries, CT and X-ray reports. Clinical notes
such as discharge summaries process somewhat more slowly per character than
radiology reports; shorter or less dense documents process faster.

**Keep enough requests in flight.** Throughput is reached with many requests
processing at once — set `MaxConcurrentInvocationsPerInstance` to 16–32 on an
asynchronous endpoint (see "Deploying"); on the multi-GPU Clinical context
instances, 64. Batch transform jobs set this themselves. Sending several
documents per request is allowed but gains little once enough requests are in
flight.

GPU capacity for the larger types can be scarce. Use **instance pools** (below)
to list several types at once.

### Accuracy of the language-model features

Measured against our reference model on 25 discharge summaries (about 5,700
experiencer and 5,700 factuality labels), Clinical context's language-model
features agree 98.5% on experiencer and 98.5% on factuality. Most differences
are borderline cases; one is systematic: it **attributes to the patient some
findings the reference model attributes to the care provider** (66 of about
5,700 labels, against 5 the other way).

## Quick start: a real-time endpoint

The quickest way to try the API: launch a real-time endpoint, send a few
documents, read the result, and delete the endpoint. A real-time endpoint
answers each request directly, with no S3 bucket involved, but it allows each
request at most 6 MB and 60 seconds. That suits Core and Extended with short
documents. For production use, and for Clinical context, use an asynchronous
endpoint (see "Deploying").

You need:

- **The AWS CLI, version 2.34.40 or later** (older versions refuse
  `InstancePools`), with credentials that can create SageMaker
  models, endpoint configurations and endpoints, and pass the execution role.
- **A subscription to one of the listings.** After subscribing on AWS
  Marketplace, choose *Continue to configuration* and select your region: the
  page shows the model package ARN for that region. The ARN differs from
  region to region, so use the one for the region you deploy in.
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
NAME=nlp-api-rt                                    # name for the model, endpoint config and endpoint
```

### 1. Launch the endpoint

```bash
aws sagemaker create-model --region $REGION --model-name $NAME \
  --primary-container ModelPackageName=$MODEL_PACKAGE \
  --execution-role-arn $ROLE --enable-network-isolation

aws sagemaker create-endpoint-config --region $REGION --endpoint-config-name $NAME \
  --production-variants '[{"VariantName": "AllTraffic", "ModelName": "'$NAME'",
      "InstanceType": "ml.m7i.2xlarge",
      "InitialInstanceCount": 1,
      "ContainerStartupHealthCheckTimeoutInSeconds": 3600}]'
# no --async-inference-config: that is what makes the endpoint real-time

aws sagemaker create-endpoint --region $REGION --endpoint-name $NAME --endpoint-config-name $NAME
aws sagemaker wait endpoint-in-service --region $REGION --endpoint-name $NAME
```

The example uses `ml.m7i.2xlarge` (Core). For Extended, use one of its GPU
instances (see "Choosing an instance"), and add
`"InferenceAmiVersion": "al2023-ami-sagemaker-inference-gpu-4-1"` to the
production variant: without it, the container cannot start on a GPU instance.
A Core endpoint is in service in about 7 minutes. GPU listings take
longer, because their images are larger. If no instance of the type is
available, creation fails after about 30 minutes with
`InsufficientInstanceCapacity`; delete the endpoint (step 4) before trying
again with another type, or list several types in `InstancePools` (see
"Deploying").

### 2. Send documents

Put the documents in a JSON file, giving each one's category and
subcategory (see "Document category"):

```bash
cat > documents.json <<'EOF'
[
  {"id": "ct-1", "category": "radiology", "subcategory": "ct",
   "text": "FINDINGS: There is a 7 mm solid nodule in the right upper lobe. No pleural effusion."},
  {"id": "dc-1", "category": "clinical", "subcategory": "discharge summary",
   "text": "A 68-year-old man with hypertension presented with chest pain. He denies shortness of breath."}
]
EOF

aws sagemaker-runtime invoke-endpoint --region $REGION --endpoint-name $NAME \
  --content-type application/json \
  --custom-attributes "features=snomed-ontology,entity-polarity" \
  --body fileb://documents.json out.json
```

`fileb://` sends the file as it is. With `file://`, AWS CLI version 2 expects
the body in base64. The command prints the response's content type and
writes the result to `out.json`. If the request is refused, the command
fails with a `ModelError` that gives the status and the container's message
(see "Results and errors"), and writes no result.

### 3. View the result

The result is the [JSON result format](https://docs.emtelligent.com/nlp/reference/result-format).
To get an overview with [jq](https://jqlang.org/), list each document's
status and number of entities:

```bash
jq -c '.documents[] | {id, status: .processing_status, entities: (.entities.found | length)}' out.json
```

To list each entity's polarity and its linked concepts:

```bash
jq -r '.documents[] | .id as $id
  | ([.concepts[][]] | map({(.label): "\(.concept_id) \(.description)"}) | add) as $c
  | .entities.found[] | [$id, .attributes.polarity, (.concept_links | map($c[.]) | join("; "))]
  | @tsv' out.json
```

which prints lines such as

```
ct-1	asserted	27925004 Nodule (morphologic abnormality)
ct-1	negated	60046008 Pleural effusion (disorder)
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

After subscribing, create a SageMaker model from the model package, then an
endpoint. For production use, use an **asynchronous endpoint**: it accepts
requests up to 1 GB and up to one hour each, which covers every document size.
A real-time endpoint allows each request at most 6 MB and 60 seconds. It
suits Core and Extended with short documents (see "Quick start: a real-time
endpoint"). It is created in the same way, without `--async-inference-config`.

Settings to use:

| Setting | Value | Why |
|---|---|---|
| `ContainerStartupHealthCheckTimeoutInSeconds` | `3600` | the Clinical context image is large; the first start includes downloading it (~20 minutes) |
| `InferenceAmiVersion` (GPU instances) | `al2023-ami-sagemaker-inference-gpu-4-1` | the GPU driver the container needs; without it, GPU instances such as `ml.g5` run an older driver and the container cannot start |
| `InstancePools` | up to five instance types, with priorities | SageMaker uses the first type it has capacity for. Needs AWS CLI 2.34.40 or later, or boto3 1.43.1 or later |
| `MaxConcurrentInvocationsPerInstance` (asynchronous) | `16` to `32` | keeps enough requests processing at once for full throughput |

This example creates an asynchronous endpoint for Extended or Clinical
context, on the first `ml.g6e` size with capacity. It uses `REGION`,
`MODEL_PACKAGE` and `ROLE` as set in the quick start, plus your S3 bucket:

```bash
NAME=nlp-api
BUCKET=<your S3 bucket>

aws sagemaker create-model --region $REGION --model-name $NAME \
  --primary-container ModelPackageName=$MODEL_PACKAGE \
  --execution-role-arn $ROLE --enable-network-isolation

aws sagemaker create-endpoint-config --region $REGION --endpoint-config-name $NAME \
  --production-variants '[{"VariantName": "AllTraffic", "ModelName": "'$NAME'",
      "InstancePools": [{"InstanceType": "ml.g6e.xlarge", "Priority": 1},
                        {"InstanceType": "ml.g6e.2xlarge", "Priority": 2},
                        {"InstanceType": "ml.g6e.4xlarge", "Priority": 3}],
      "InitialInstanceCount": 1,
      "InferenceAmiVersion": "al2023-ami-sagemaker-inference-gpu-4-1",
      "ContainerStartupHealthCheckTimeoutInSeconds": 3600}]' \
  --async-inference-config '{"ClientConfig": {"MaxConcurrentInvocationsPerInstance": 16},
      "OutputConfig": {"S3OutputPath": "s3://'$BUCKET'/nlp-api/output/",
                       "S3FailurePath": "s3://'$BUCKET'/nlp-api/failure/"}}'

aws sagemaker create-endpoint --region $REGION --endpoint-name $NAME --endpoint-config-name $NAME
aws sagemaker wait endpoint-in-service --region $REGION --endpoint-name $NAME
```

For Core, replace `InstancePools` and `InferenceAmiVersion` with
`"InstanceType": "ml.m7i.2xlarge"`. For Clinical context, list the types you
want in order of preference (see "Throughput"), and set
`MaxConcurrentInvocationsPerInstance` to 64 on the multi-GPU instances. The
`wait` command gives up after an hour. If it
does, run it again, or check the status with
`aws sagemaker describe-endpoint --region $REGION --endpoint-name $NAME --query EndpointStatus`.

If no listed type has capacity, endpoint creation fails after about 30 minutes
with `InsufficientInstanceCapacity`. Delete the failed endpoint (see "Delete
the endpoint" in the quick start), then try again later or with other types.
When you no longer need the endpoint, delete it the same way: it is billed
until you do.

## Sending documents

| Content type | Body |
|---|---|
| `application/json` | a list of documents, `[{"id": "...", "text": "..."}]` — see [JSON input format](https://docs.emtelligent.com/nlp/reference/input-format) |
| `text/plain` | one document, as UTF-8 text |
| `application/pdf` | one document |

`text/plain` and `application/pdf` requests are accepted on every listing,
Core and Extended included. They carry only the document, so they cannot give
a category or subcategory (see "Document category"). On Core and Extended,
where these are required for accurate results, send documents whose type you
know as `application/json` with their category and subcategory.

Give each JSON document an `id` that is unique within the request: the result
for each document carries its `id`, so you can match results to inputs. Use an
identifier that is not itself patient information, such as a database key.

Name the [processing features](https://docs.emtelligent.com/nlp/guides/submitting-documents)
in the custom-attributes header. Without the header, your listing's default
features apply (below). If you do name features, include at least one ontology
feature (such as `snomed-ontology`) — otherwise there is no output.

**Default features.** A request that names no features gets these, and so
does each JSON Lines batch line that is a single document:

| Default feature | Core | Extended | Clinical context |
|---|:-:|:-:|:-:|
| `snomed-ontology`, `rxnorm-ontology`, `snomedicd10cm-ontology` | ✓ | ✓ | ✓ |
| `entity-polarity`, `entity-uncertainty` | ✓ | ✓ | ✓ |
| `medication-relations` | ✓ | ✓ | ✓ |
| `text` | ✓ | ✓ | ✓ |
| `entity-measurement-unit` | | ✓ | ✓ |
| `anatomicsite-relations`, `experiencer-relations`, `measurement-relations`, `qualifier-relations`, `temporality-relations` | | ✓ | ✓ |
| `entity-experiencer`, `entity-factuality`, `entity-contextual-validity`, `document-infer-structure` | | | ✓ |

To skip the language-model features on Clinical context (they take most of the
processing time), name the features you want instead.

**Ontologies.** On AWS the emtelligent NLP API links to three ontologies:
`snomed-ontology` (SNOMED CT), `rxnorm-ontology` (RxNorm) and
`snomedicd10cm-ontology` (ICD-10-CM, through SNOMED CT's map — every
candidate code the map gives, so one term may carry several; choosing the
final code is up to you). A request naming
any other ontology feature is refused with HTTP 403, and the message names the
feature. Which attribute and relation features you can use depends on your
listing (see "Features by listing").

To send documents to an asynchronous endpoint, put them in a JSON file in the
format above (for example, the `documents.json` that "Send documents" in the
quick start creates), upload it to S3, and invoke the endpoint with its
location:

```bash
aws s3 cp documents.json s3://$BUCKET/nlp-api/input/documents.json
aws sagemaker-runtime invoke-endpoint-async --region $REGION --endpoint-name $NAME \
  --input-location s3://$BUCKET/nlp-api/input/documents.json \
  --content-type application/json \
  --custom-attributes "features=snomed-ontology,entity-polarity,entity-experiencer"
# (entity-experiencer is a Clinical context feature: on Core or Extended, leave it out)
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

On a real-time endpoint, send the documents in the request itself with
`invoke-endpoint` (see "Send documents" in the quick start).

### Document category

Each document carries its `category` and `subcategory` (see
[JSON input format](https://docs.emtelligent.com/nlp/reference/input-format)),
for example `{"id": "1", "text": "...", "category": "radiology", "subcategory": "ct"}`.
On Core and Extended they are **required for accurate results**. On Clinical
context they are inferred if not available. `text/plain` and `application/pdf`
requests, which have no fields, are accepted on every listing without them.

| Category | Subcategories |
|---|---|
| `clinical` | `admission note`, `ccd`, `consult request`, `discharge summary`, `er visit`, `history & physical`, `lab results`, `nutrition assessment`, `office visit`, `pre-op`, `soap note`, `generic` |
| `radiology` | `cr`, `ct`, `mg`, `mr`, `nm`, `pt`, `rf`, `us`, `xa`, `generic` |
| `cardiology` | `angiogram`, `ecg`, `echocardiogram`, `ep study`, `ett`, `holter`, `generic` |
| `pathology` | `cytopathology`, `dermatopathology`, `hematopathology`, `molecular pathology`, `surgical pathology`, `generic` |
| `surgical` | `clinic note`, `operative note`, `generic` |
| `gastroenterology` | `endoscopic ultrasound`, `endoscopy`, `ercp`, `ostomy exam`, `pouch exam`, `vce`, `generic` |
| `orthopedic` | `consult note`, `generic` |
| `molecular` | `generic` |

If you know only the category, give `generic` as the subcategory.

### Batch transform

Batch transform jobs have no custom-attributes header, so put the features in
the body:

```json
{"features": "snomed-ontology,entity-polarity",
 "documents": [{"id": "1", "category": "radiology", "subcategory": "ct", "text": "..."}]}
```

Or give one document per line (JSON Lines) with `SplitType=Line` and
`AssembleWith=Line`, for one result per line, in input order. A line may be a
single document, which uses the default features, or a whole request like the
one above (`features` and `documents`), to choose the features. Each request
in a batch job may take up to one hour.

This example runs a Core job over every file under an S3 prefix. It uses a
model created with `create-model` as in "Deploying", from your Core
subscription's model package; a batch job needs only the model, and no
endpoint has to be running. The input here is the quick start's
`documents.json`, rewritten as one document per line:

```bash
jq -c '.[]' documents.json > documents.jsonl
aws s3 cp documents.jsonl s3://$BUCKET/nlp-api/batch-input/documents.jsonl

JOB=nlp-api-batch-1                    # job names must be unique in your account
aws sagemaker create-transform-job --region $REGION --transform-job-name $JOB \
  --model-name $NAME \
  --transform-input '{"DataSource": {"S3DataSource": {"S3DataType": "S3Prefix",
                          "S3Uri": "s3://'$BUCKET'/nlp-api/batch-input/"}},
                      "ContentType": "application/json", "SplitType": "Line"}' \
  --transform-output '{"S3OutputPath": "s3://'$BUCKET'/nlp-api/batch-output/", "AssembleWith": "Line"}' \
  --transform-resources '{"InstanceType": "ml.m5.2xlarge", "InstanceCount": 1}'
aws sagemaker wait transform-job-completed-or-stopped --region $REGION --transform-job-name $JOB
aws sagemaker describe-transform-job --region $REGION --transform-job-name $JOB \
  --query '[TransformJobStatus, FailureReason]'
```

Each input file's results are written to the output prefix under the same
name with `.out` added (`documents.jsonl` gives `documents.jsonl.out`).
When you no longer need the model, delete it with `aws sagemaker delete-model`.

**On GPU instances, set the host image for batch jobs too:** in
`TransformResources`, add `"TransformAmiVersion": "al2-ami-sagemaker-batch-gpu-535"`.
Without it, `ml.g5` batch jobs run an older GPU driver and the
container cannot start. (`ml.g6` and `ml.g6e` use this driver by default.)
Batch transform runs on its own instance types, which differ from the
endpoints' for Core and Clinical context (see "Choosing an instance").
The container tells the job how many documents to process at once.

A small Core batch job takes about 9 minutes, most of it starting the instance;
processing time then grows with the amount of text.

## Results and errors

The result is the [JSON result format](https://docs.emtelligent.com/nlp/reference/result-format);
[Understanding the NLP API output](https://docs.emtelligent.com/nlp/guides/understanding-output)
walks through it. "View the result" in the quick start shows how to get an
overview of it with jq.

The result holds one entry per input document, in `documents`. Each entry
gives:

| Field | What it holds |
|---|---|
| `id`, `processing_status` | the document's `id` as you sent it, and `success` or `error` |
| `attributes` | the document's category and subcategory, each with `method`: `manual` if you gave it, `automatic` if detected |
| `entities.found` | the medical terms found, each with its character spans in the text, its section, its attributes (such as polarity, and on Clinical context experiencer and factuality), its links to concepts, and its type |
| `entities.assumed` | entities implied by context rather than written in the text (the patient or family), which relations refer to |
| `concepts` | the linked concepts by ontology, each with its code (`concept_id`) and description |
| `relations` | the relations requested, such as medications with their dosage, and follow-up recommendations |
| `locations` | the document's sections, sentences and headings, which entities refer to |
| `ontology_versions` | the release of each ontology used |

Which attributes and relations appear depends on the features requested.

An error's body is `{"error": "<message>"}`. On a real-time endpoint the AWS
CLI reports it as a `ModelError` that gives the status and this message.

| Status | Meaning |
|---|---|
| 200 | the result |
| 400 | the body could not be read as the content type given |
| 403 | a feature that does not exist or is not part of this listing (the message names it) |
| 413 | the request is too large |
| 415 | unsupported content type |
| 422 | the documents were processed but the task failed |
| 504 | processing did not finish within the request time limit |
| 502, 503 | an internal error; retry, and contact support if it persists |

## Logs and privacy

The container writes its logs to Amazon CloudWatch in your account. It never logs
document text, and replaces the document identifiers you submit with a short
code that changes at every start, so one document can be followed through a
log without revealing its identifier.

## Support

Contact emtelligent support with the endpoint or transform job name and the
time of the request: support@emtelligent.com for technical support,
info@emtelligent.com for commercial questions.
