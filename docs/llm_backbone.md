# LLM backbone

A backend-agnostic layer in front of every remote or local language model the pipeline
talks to. It lives in its own repository,
[idra-lab/llm_interface](https://github.com/idra-lab/llm_interface), included here as the
[llm_interface/](../llm_interface/) submodule; its own README covers the layer in general.
This page covers how PLANTORV uses it. Two callers use it:

- `GPTAnnotator`, which tags and describes each object (see
  [scene_understanding/](../scene_understanding/README.md));
- `ConceptInventory`, which names the concepts SAM 3 and VLM1 segment (see
  [segmentation/](../segmentation/README.md)).

The local `DAMAnnotator` loads DAM directly and does not use this layer.

In short: a YAML file in [llm_interface/conf/](../llm_interface/conf/) picks the provider, the model and the credentials,
and every caller takes that file through `--llm-config` or `LLM_CONFIG_FILE`:

```bash
python3 -m pipeline.annotate --llm-config llm_interface/conf/gemini_2-0_flash.yaml
```

- [Package layout](#package-layout)
- [Which backends accept images](#which-backends-accept-images)
- [Configuration files](#configuration-files)
- [Credentials](#credentials)

## Package layout

- [`llm_interface/llm_base.py`](../llm_interface/llm_base.py) — `BaseLLM`, the interface every backend implements.
  The public surface is `from_config`, `query(message, images=...)` and `prepare`; a
  backend fills in how to build its client, send messages and read the reply. Backends that
  accept images set `SUPPORTS_IMAGES = True`, which both the annotator and `ConceptInventory`
  require and check at construction — see [Which backends accept
  images](#which-backends-accept-images). `configure_env(path, load=...)` in `llm_base` — chooses
  the environment file the whole layer reads. Every stage script calls it so `--env-file`
  and `--no-env-file` reach the backends;
  see [Configure the `.env` file](../README.md#configure-the-env-file).
- [`llm_interface/llm_factory.py`](../llm_interface/llm_factory.py) — `create_llm(config_file)`, which picks the
  class. An explicit `PROVIDER` key wins; otherwise the provider is inferred from the
  config.
- `llm_interface/LLM<Provider>/` — one package per backend: Azure OpenAI, OpenAI, Anthropic,
  Gemini, GLM, Hugging Face, and vLLM.
- [`llm_interface/conf/`](../llm_interface/conf/) — one YAML file per model, containing all the necessary configuration.

## Which backends accept images

The annotator and the concept inventory both need an image-capable backend and check for
one at construction, so this decides which configurations can be used for either.

| backend | images | how the image travels |
| --- | --- | --- |
| Azure OpenAI, OpenAI, Anthropic, Gemini, GLM | yes | base64 in the request |
| Hugging Face | **per model** | the model's `AutoProcessor` renders it into the prompt |
| vLLM | no | the in-process engine is fed one flattened prompt string |

The Hugging Face backend is the only one whose answer depends on the checkpoint, since
the same class serves `LlamaForCausalLM` and `Qwen3_5MoeForConditionalGeneration` alike.
It reads the model configuration in `_setup` — a small file, not the weights, because the
annotators ask the question before anything is loaded — and treats a vision tower or an
image-text-to-text architecture as the answer. Put `SUPPORTS_IMAGES` in the YAML to settle
it by hand when the configuration cannot be reached, for instance offline.

A model that takes images is loaded through `AutoModelForImageTextToText` with its
`AutoProcessor`, and messages carrying an image go to `processor.apply_chat_template`
rather than being flattened to a string. Text-only exchanges keep the old path, whatever
the model.

The vLLM backend flattens every exchange into a single prompt string for the in-process
engine, so an image cannot survive the trip. To run a local multimodal model through vLLM,
serve it with vLLM's OpenAI-compatible server and point the OpenAI backend at it with
`BASE_URL`: that backend already carries images.

## Configuration files

**The YAML file carries everything the model needs**, including which environment variables
hold the credentials, through its `ENDPOINT_ENV` and `API_KEY_NAME` keys — see
[llm_interface/conf/azure_gpt52.yaml](../llm_interface/conf/azure_gpt52.yaml):

```yaml
LLM_VERSION : "gpt-5.2-chat"           # the deployment name
API_KEY_NAME : "AZURE_OPENAI_API_KEY"  # which env var holds the key
ENDPOINT_ENV : "AZURE_OPENAI_ENDPOINT" # which env var holds the endpoint
API_VERSION : "2024-12-01-preview"

# The gpt-5 family rejects temperature/top_p and renamed the token cap.
LLM_CONFIG:
  max_completion_tokens: 16384
  seed: 42
```

Whatever sits under `LLM_CONFIG` is forwarded to the provider request as-is, which is why a
model wanting `max_completion_tokens` and one wanting `max_tokens` differ only by their
config file rather than by a flag in the code.

So the deployment name, the API version, the credentials and the request parameters all
live in configuration, and switching model or provider is a matter of pointing
`--llm-config` somewhere else:

```bash
python3 -m pipeline.annotate --llm-config llm_interface/conf/gemini_2-0_flash.yaml
```

## Credentials

Credentials are environment variables, read from the project root's `.env` (copied from
[.env.example](../.env.example); see [Configure the `.env` file](../README.md#configure-the-env-file)).
No variable name is hardcoded: each YAML file says which ones to read, so a different
provider means different variables. The bundled Azure files read:

| Variable | Description |
| --- | --- |
| `AZURE_OPENAI_ENDPOINT` | Base URL of your Azure OpenAI resource |
| `AZURE_OPENAI_API_KEY` | API key for that resource |

`configure_env` in [llm_base.py](../llm_interface/llm_base.py) chooses the file the whole layer reads, and
every stage script calls it, so the stage flags reach the backends too:

| flag | effect |
| ------ | -------- |
| *(none)* | the project root's `.env` is used |
| `--env-file other.env` | `other.env` is read instead by the pipeline and any LLM backend |
| `--no-env-file` | no file is read at all; only the shell environment is used |

Outside the stage scripts, for example in a notebook or a one-off script, nothing has called
`configure_env`, and the layer then looks for a `.env` next to its own module, inside
`llm_interface/`, not in the project root. Call it yourself first:

```python
from llm_interface.llm_base import configure_env

configure_env(".env")  # the project root's .env, as the stage scripts do
```
