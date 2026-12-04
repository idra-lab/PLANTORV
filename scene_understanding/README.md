# Scene understanding

Second stage of the pipeline: gives every segmented object a `tag` and a `description`.
`pipeline/annotate.py` reads the segmentation output and runs one of two annotators:

| annotator | flag | runs | needs |
|-----------|------|------|-------|
| [`GPTAnnotator`](#remote-vision-llm) | `--annotator gpt` (default) | any image-capable backend of the [LLM backbone](../docs/llm_backbone.md), chosen with `--llm-config` | that backend's credentials |
| [`DAMAnnotator`](#local-describe-anything) | `--annotator dam` | NVIDIA DAM-3B, locally | the DAM-3B checkpoint and a CUDA GPU |

```bash
python3 -m pipeline.annotate --input-dir output/output_segmentation --output-dir output
```

The package also holds [`ConceptInventory`](#concept-inventory), the VLM prompt the SAM 3
and VLM1 segmenters use to name the objects before segmenting them.

- [Remote vision LLM](#remote-vision-llm)
- [Local Describe Anything](#local-describe-anything)
- [Concept inventory](#concept-inventory)

Both annotators implement
[`Annotator.annotate`](annotator.py), return the same JSON-compatible
dictionary, and accept both crops and masks. This lets the surrounding segmentation and
depth stages keep the same interface.

## Remote vision LLM

[`GPTAnnotator`](gpt_annotator.py) turns the crops from segmentation
into text. For each object it sends **two images** — the full scene and the crop — so the
model can describe the object using the rest of the workspace as context, and place it
relative to its neighbours:

```python
from scene_understanding.gpt_annotator import GPTAnnotator

gpt = GPTAnnotator.from_config("llm_interface/conf/azure_gpt52.yaml")
image_dict = gpt.annotate(image, rgb_masks, bboxes, masks=sam.last_masks)
```

The result is one entry per mask, keyed `mask_0`, `mask_1`, …:

```json
{
  "mask_0": {
    "tag": "Metallic Wrench",
    "description": "a wrench lying to the left of the red box",
    "bbox": [829, 431, 129, 210]
  }
}
```

Two prompts live at the top of the module and are chosen by the `prompt` argument:

| prompt | behaviour |
|--------|-----------|
| `ANNOTATION_PROMPT` (default) | `tag` must come from a fixed list of workspace objects, with `"Unknown object"` as the fallback |
| `FREEFORM_ANNOTATION_PROMPT` | no fixed list; the tag is free text and asked to be ultra-specific |

A malformed or missing reply is logged and becomes a placeholder entry rather than raising,
so one bad answer costs one object rather than the whole run. The backend is whatever
`--llm-config` selects, and it must support images.

Run this path with:

```bash
python3 -m pipeline.annotate --input-dir output/output_segmentation --output-dir output
```

## Local Describe Anything

[`DAMAnnotator`](dam_annotator.py) runs NVIDIA DAM-3B locally and
describes each binary mask in the context of the full image. It does not require an Azure
or other remote LLM account. Download the model and the memory-conscious MobileSAM default,
then annotate a segmentation run with it:

```bash
python3 scripts/install_models.py mobile_sam dam_3b
python3 -m pipeline.segment --segmenter-config segmentation/conf/mobile-sam.yaml --output-dir output
python3 -m pipeline.annotate --annotator dam --input-dir output/output_segmentation --output-dir output
```

DAM-3B occupies about 7.1 GB on disk and its generation path requires CUDA. Segmenting with
MobileSAM keeps both models within a 12 GB GPU when the two stages run back to back; run
them separately, or point `--segmenter-config` at a larger checkpoint, when there is more
VRAM to spare.
`--dam-model` accepts either a local directory or a Hugging Face repository ID, and the
generation settings are exposed through `--dam-query`, `--dam-temperature`, `--dam-top-p`,
and `--dam-max-new-tokens`. Note that NVIDIA distributes the DAM-3B weights under its
noncommercial model license.

## Concept inventory

[`ConceptInventory`](inventory.py) is not an annotator: it runs during segmentation, for the
concept backends (`SAM3Model` and `VLM1Model`). It shows the whole frame to a VLM of the
[LLM backbone](../docs/llm_backbone.md) and asks for the things in it, as short noun phrases those
models can ground. With a task configured (`TASK` in the segmentation YAML), it also reports
which phrases the task needs.

```python
from llm_interface.llm_factory import create_llm
from scene_understanding.inventory import ConceptInventory

inventory = ConceptInventory(
    create_llm("llm_interface/conf/azure_gpt52.yaml"), task="pick up the wrench"
)
concepts, task_relevant = inventory.concepts_for(image)
```

The prompt lives in [inventory.py](inventory.py), and the good/bad phrasing examples it
injects are in [conf/concept_prompts.yaml](conf/concept_prompts.yaml). How the phrasing
affects the masks is explained under [SAM 3](../segmentation/README.md#sam-3).
