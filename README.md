| Pack nodes | Perks |
|---|---|
| `Input` | One text box that turns into a number, true/false or text, so you don't need a separate node for each type. |
| `Any` | Works with any type. |
| `Switch` | Error-free lazy switch: the branch you switch off never runs, so it can't fail the run. |
| `LoadImages`, `LoadImagesBlaze` | Loads a whole folder from anywhere on disk as a list, so you can batch-run every image through the same workflow. Blaze loads images in parallel for much faster loading of large folders. |
| `LoadImageNewest` | Loads the newest images in a folder; point it at your output folder and each run's result feeds the next without re-uploading. |
| `LoadImageFull` | Also outputs the filename, caption and metadata. |
| `SaveImages` | Also saves jpg and bmp, with your own metadata text. |
| `Concatenate` | Builds one prompt from up to 9 parts, so you can toggle pieces on and off without leftover commas. |
| `StringToList` | Turns multiline text into multiple prompts, so one text box batch-runs a prompt per line. |
| `ListDisplay` | Turns any folder into a file dropdown, so you can pick files kept outside ComfyUI. |
| `FloatExact`, `FloatNormalized`, `Float10` | Ready-made 0–1 and ±10 ranges with a 0.01 step. |
| `ImageResolutionCap` | Shrinks only images that are too big, so one workflow handles any input size without upscaling small ones. |
| `ImageAspectRatioCrop` | Crops to the closest size from your list, so any input lands on a resolution your model likes. |
| `MaskAspectRatioBBox` | Grows a mask's area to the closest size from your list, so inpainting crops come out model-friendly. |
| `UncropImage`, `UncropMask` | Puts an edited crop back where it came from, so you can fix a small area at full detail. |
| `BorderMaskDetector` | Finds plain borders and crops them off, so letterboxed images are ready to edit. |
| `MaskOpacity` | One 0–1 slider for mask strength. |
| `ConditioningMerge`, `ConditioningMergeMulti`, `ConditioningMergeList` | Blends several prompts into one, so you can mix subjects or styles in a single generation. |
| `RebalanceCFG` | Shifts weight between two prompts over the generation, so one shapes the layout and the other the finish. |
| `StepRebalance` | Switches prompts partway through, so composition and details can come from different prompts. |
| `SigmasRebalance` | Splits sampling into two stages, so a second model or refiner can take over cleanly. |
| `SamplerRebalance` | Adds fine detail inside one sampler, without a second pass. |
| `LoraLoaderBlock`, `Krea2LoraLoaderBlock`, `MOSSImageLoraLoaderBlock`, `MiniMaxH3LoraLoaderBlock`, `MiniMaxH3ImageLoraLoaderBlock` | Weights each part of the model a LoRA touches separately, so you keep what you want from a LoRA without it taking over the image. |
| `LoraFolderBulkBlocks`, `LoraFolderBulkBlocksMossImage`, `LoraFolderBulkBlocksH3`, `LoraFolderBulkBlocksH3Image` | Loads a whole LoRA folder at once, with each part of the model weighted across the set, so big collections stack without frying the image. |
| `RebalanceGuider`, `RebalanceGuiderB`, `QwenVLListEncodeRebalance`, `QwenVLImageEmbedsEncode`, `QwenVLImageEmbedsMerge`, `ConditioningKrea2Rebalance`, `ConditioningIdeogram4Rebalance`, `Krea2EncodeRebalance`, `Ideogram4EncodeRebalance`, `Krea2EditRebalance`, `Krea2EditRebalanceSteering`, `Ideogram4EditRebalance` | Specific tools: guiders for negative prompting on models without CFG, plus Krea 2, Ideogram 4 and Qwen-VL nodes to pose with multiple references, edit images in one node and capture a style from a whole folder. |

## Nodes that made their way to the official ComfyUI

| Pack nodes | Core node | Notes |
|---|---|---|
| `ConditioningFreeze`, `ConditioningUnfreeze` | `SaveConditioning`, `ConditioningLoader` | Old `.pt` freezes don't load in core; re-save first. Core saves single-entry conditioning only. |
| `StringInline`, `StringInline5` | `StringFormat` | `{{text_a}}` → `{a}`; literal braces must be doubled. |
| `ListStringIndex` | `GetItemFromList` | Returns the item's own type, not str. |
| `SolidColorImage` | `EmptyImage` | Core color is an RGB int; no alpha or color names. |

<sub>*The nodes above may be retired over time in favor of their new core counterparts.</sub>


# 24/11 Latest Update
* New sampling nodes
* Block-weighted LoRA loaders for MOSS-Image and MiniMax H3 / H3 Image
* Omni Node moved to another repository. [OmniNode](https://github.com/nova452/OmniNode)
* New sampler solution for Moss Image's blur issue:
<img width="2060" height="1096" alt="moss_rebalance_comparison" src="https://github.com/user-attachments/assets/7fadb9aa-39ee-4d3f-b7e2-825b233fec67" />

[workflow.json](https://github.com/nova452/Rebalance-Pack/blob/main/workflows/moss_image_rebalance_sigmas.json)

# 10/08
* New core utility nodes
* The Omni Node family now lives in its own pack, ComfyUI-Omni-Node

# 12/07
* Supports multi character references for stronger in-context posing
* New utility nodes added

<img width="2838" height="1387" alt="Screenshot (586)" src="https://github.com/user-attachments/assets/fbc29244-021b-4c7e-90f0-f0138342e15d" />

[workflow.json](https://github.com/nova452/Rebalance-Pack/blob/main/workflows/Krea%202%20Edit%20(Full%20Context).json)

# 29/06
* Clear logic allowing for more complex edits
* Now supports negative prompting for stripping undesired effects

<img width="1623" height="1227" alt="Screenshot (563)" src="https://github.com/user-attachments/assets/35ad346b-b4f7-4a83-8181-2891357d5dd0" />

[workflow.json](https://github.com/nova452/Rebalance-Pack/blob/main/workflows/krea2_image_edit_workflow%20(3).json)

# Image Editing with Krea 2 and Ideogram 4 Models
<img width="2616" height="2463" alt="showcase (1)" src="https://github.com/user-attachments/assets/aae61b58-a0b2-49c3-8718-ec32b0ec180e" />

# Rebalance Pack
A set of evolving nodes that streamline the best use practices in ComfyUI.


foundational: Input, Any, Switch, Load Images, Load Images (Blaze), Load Image Newest, Load Image Full, Save Images, Color Image, Concatenate, String (Inline), String (Inline 5), String to List, List String Index, List Display, Float Exact, Float 1.00, Float 10.00

utility: Image Resolution Cap, Image Aspect Ratio Crop, Mask Aspect Ratio BBox, Uncrop Image, Uncrop Mask, Border Mask & Crop Detector, Mask Opacity

conditioning: Conditioning Merge, Conditioning Merge (Multi), Conditioning Merge (List), Conditioning Freeze, Conditioning Unfreeze, Qwen VL List Encode Rebalance, Qwen VL Image Embeds Encode, Qwen VL Image Embeds Merge

sampling: Rebalance Guider, Rebalance Guider B, Rebalance CFG Custom, Step Rebalance, Sigmas Rebalance, Sampler Rebalance

lora: Load LoRA (Block), Load LoRA Krea2 (Block), Load LoRA Moss Image (Block), Load LoRA H3 (Block), Load LoRA H3 Image (Block), Load LoRA Folder (Block), Load LoRA Folder Moss Image (Block), Load LoRA Folder H3 (Block), Load LoRA Folder H3 Image (Block)

model specific: Conditioning Krea2 Rebalance, Krea 2 Image Edit Rebalance, Krea 2 Image Edit Rebalance Steering, Krea 2 Encode Rebalance, Conditioning Ideogram4 Rebalance, Ideogram 4 Image Edit Rebalance, Ideogram 4 Encode Rebalance

```bash
git clone https://github.com/nova452/Rebalance-Pack.git
```
