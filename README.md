## ComfyUI Setup

This project uses [ComfyUI](https://github.com/Comfy-Org/ComfyUI) as the backend for AI video generation. ComfyUI is a separate open-source project and is **not included in this repository**.

The pipeline uses **LTX-2.3** for generating video segments from lecture images and narration audio.

### 1. Install ComfyUI

ComfyUI must be installed separately from this repository.

Clone the official ComfyUI repository:

```bash
git clone https://github.com/Comfy-Org/ComfyUI.git
cd ComfyUI
```

Create and activate a Python virtual environment:

```bash
python3 -m venv venv
source venv/bin/activate
```

Install the ComfyUI dependencies:

```bash
pip install -r requirements.txt
```

For NVIDIA GPUs, make sure that a compatible CUDA-enabled version of PyTorch is installed.

For more information, see the official ComfyUI repository:

https://github.com/Comfy-Org/ComfyUI

---

### 2. Install LTXVideo Custom Nodes

The pipeline uses the LTXVideo custom nodes for LTX-2.3 generation.

From the ComfyUI directory:

```bash
cd custom_nodes
git clone https://github.com/Lightricks/ComfyUI-LTXVideo.git
```

Install the custom-node dependencies:

```bash
cd ComfyUI-LTXVideo
pip install -r requirements.txt
```

Then return to the ComfyUI directory:

```bash
cd ../..
```

---

### 3. Download the Required Models

The pipeline requires the following LTX-2.3 models:

| Model                    | Filename                                      | ComfyUI Directory               |
| ------------------------ | --------------------------------------------- | ------------------------------- |
| LTX-2.3 checkpoint       | `ltx-2.3-22b-dev-fp8.safetensors`             | `models/checkpoints/`           |
| Distilled LoRA           | `ltx-2.3-22b-distilled-lora-384.safetensors`  | `models/loras/`                 |
| Gemma 3 12B text encoder | `gemma_3_12B_it_fp4_mixed.safetensors`        | `models/text_encoders/`         |
| LTX-2.3 spatial upscaler | `ltx-2.3-spatial-upscaler-x2-1.1.safetensors` | `models/latent_upscale_models/` |

#### LTX-2.3 Checkpoint

Download:

```text
ltx-2.3-22b-dev-fp8.safetensors
```

Place it in:

```text
ComfyUI/models/checkpoints/
```

#### Distilled LoRA

Download:

```text
ltx-2.3-22b-distilled-lora-384.safetensors
```

Place it in:

```text
ComfyUI/models/loras/
```

#### Gemma 3 12B Text Encoder

Download:

```text
gemma_3_12B_it_fp4_mixed.safetensors
```

Place it in:

```text
ComfyUI/models/text_encoders/
```

#### LTX-2.3 Spatial Upscaler

Download:

```text
ltx-2.3-spatial-upscaler-x2-1.1.safetensors
```

Place it in:

```text
ComfyUI/models/latent_upscale_models/
```

Official model and workflow information can be found in the [LTX-2.3 ComfyUI documentation](https://docs.comfy.org/tutorials/video/ltx/ltx-2-3).

---

### 4. Required ComfyUI Directory Structure

After installing ComfyUI and downloading the models, the relevant directories should look like:

```text
ComfyUI/
├── custom_nodes/
│   └── ComfyUI-LTXVideo/
│
└── models/
    ├── checkpoints/
    │   └── ltx-2.3-22b-dev-fp8.safetensors
    │
    ├── loras/
    │   └── ltx-2.3-22b-distilled-lora-384.safetensors
    │
    ├── text_encoders/
    │   └── gemma_3_12B_it_fp4_mixed.safetensors
    │
    └── latent_upscale_models/
        └── ltx-2.3-spatial-upscaler-x2-1.1.safetensors
```

---

### 5. Start ComfyUI

Activate the ComfyUI environment:

```bash
cd /path/to/ComfyUI
source venv/bin/activate
```

Start the ComfyUI server:

```bash
python main.py
```

By default, the ComfyUI server runs at:

```text
http://127.0.0.1:8188
```

Keep the ComfyUI server running while using the lecture video pipeline.

---

### 6. Run the Lecture Video Pipeline

Once ComfyUI is running, open a second terminal and activate the pipeline environment.

For example:

```bash
cd /path/to/mainscripts
source scripts/pipeline_venv/bin/activate
```

Then run the pipeline using the provided script:

```bash
./scripts/run_lecture.sh
```

The pipeline communicates with the ComfyUI server through:

```text
http://127.0.0.1:8188
```

The ComfyUI URL can also be specified directly when running `run_pipeline.py`:

```bash
python run_pipeline.py \
    --run-name MyLecture \
    --image1 "../inputs/img1.png" \
    --image2 "../inputs/img2.png" \
    --narration "../inputs/lecture.mp3" \
    --comfyui-url "http://127.0.0.1:8188"
```

#### Speaker-aware animation for any lecture

BCI is the validation recording, not a pipeline-specific input. To run speaker
verification as part of a lecture job, provide a manually selected,
professor-only reference interval from the pause-removed narration. The
pipeline first removes long pauses from the narration and synchronously cuts the
reference video, then runs speaker verification on that cleaned narration
(synchronized with the cut reference video), and only then starts animation
generation. The reference video produced by audio processing is silent, so
voice verification uses its corresponding cleaned narration audio. Reference
timestamps must be measured on this pause-removed timeline.

The shared cutlist is built from narration timestamps and applied to the
reference video at the same timestamps. By default, narration time zero is
assumed to match video time zero. If the video begins earlier than the
narration, set `--video-offset` to the video timestamp that corresponds to
narration time zero. The pipeline rejects inputs where the video cannot cover
the full narration timeline; it does not silently clamp cuts or shorten the
final lecture. Even with `--skip-audio-cleanup`, the reference video is aligned
and trimmed to the narration duration.

```powershell
python .\scripts\run_pipeline.py `
    --run-name <lecture> `
    --image1 "..\inputs\<lecture-first-image>.png" `
    --image2 "..\inputs\<lecture-second-image>.png" `
    --narration "..\inputs\<lecture>.mp3" `
    --reference-video "..\inputs\<lecture>.mp4" `
    --video-offset <video-time-at-narration-start-seconds> `
    --comfy-output-dir "..\ComfyUI\output" `
    --base-dir "." `
    --speaker-reference-start <professor-start-seconds> `
    --speaker-reference-end <professor-end-seconds> `
    --professor-threshold 0.70 `
    --uncertain-threshold 0.60 `
    --crop-video no
```

Omit `--video-offset` when both recordings start together; its default is
`0`. The final composition verifies that the talking-head video, slide/demo
timeline, and narration durations agree before muxing, then checks the
completed file before replacing the output.

Use `--crop-video yes` to crop a fixed participant strip from the right edge of
the pause-removed reference video before slide detection and frame extraction.
The default is `no`. Set `--video-crop-right-px` to the strip width in pixels;
the default is 250. This crop affects the reference video used for slide/demo
analysis, not the presenter image inputs or the generated talking-head video.

Alternatively, supply an already-created source-audio timeline with
`--speaker-timeline`; it is loaded after pause removal and mapped through the
current run's cutlist. Do not pass both a timeline and reference timestamps.
Without either form of speaker input, speaker labels are skipped for
compatibility with existing runs.

Speaker similarity is not a calibrated probability. The default thresholds are
starting points; calibrate them for the lecturer and recording. The BCI-tested
0.50 threshold is not automatically suitable for every lecture. The speaker
recognition environment at `voice_processing/.venv` must be installed before
using `--speaker-reference-start` / `--speaker-reference-end`.

The maximum animation audio segment is 20 seconds for every lecture. Same-mode
intervals are combined; longer runs split at 20 seconds or less, with a shorter
final remainder when needed. An other/uncertain interval of at most 5 seconds
is assigned to the preceding professor-speaking animation when that is the
neighboring mode; otherwise it uses listening behavior. Speaker labels and
source/processed timestamps are preserved in the generated segment-plan JSON.

Professor intervals retain the existing professor-speaking prompt. Other,
uncertain, and no-speech intervals use a listening prompt and silent conditioning
audio so they cannot drive lip-sync. The complete cleaned narration is attached
after animation composition, so other-speaker speech is still present in the
final audio. Without `--speaker-timeline`, the segmenter still applies the
20-second maximum but cannot distinguish speaking and listening intervals.

Generated LTX clips can be shorter than their requested audio intervals because
the video model constrains its output to specific frame counts. After stitching,
the pipeline now creates `outputs/<run-name>/final_aligned.mp4` by extending
short clips with their final frame to match the planned timeline at 24 fps. The
original stitched `final.mp4` is retained for comparison; composition uses the
aligned version and attaches the cleaned narration. For an existing segment
plan and generated clips, the alignment can be rerun without contacting ComfyUI:

```powershell
python .\scripts\align_animation.py `
    --segment-plan .\work_ltx\<run-name>\segment_plan_<hash>.json `
    --segments-dir .\work_ltx\<run-name>\segments_<hash> `
    --output .\outputs\<run-name>\final_aligned.mp4
```

#### BCI validation example

The BCI recording has already been processed using the reviewed 0.50 timeline.
Before starting ComfyUI or generating video, a plan-only validation can use the
existing BCI cutlist and timeline:

```powershell
python .\scripts\ltx_pipeline.py `
    --run-name BCI `
    --audio .\work\BCI\audio_process\narration_clean.wav `
    --speaker-timeline ..\voice_processing\output\BCI_speaker_timeline_threshold_050.json `
    --speaker-cutlist .\work\BCI\audio_process\cutlist.json `
    --source-audio .\inputs\BCI.mp3 `
    --work-dir .\work_ltx `
    --output-dir .\outputs `
    --segment-secs 20 `
    --plan-only `
    --plan-output .\work\BCI\results\speaker_segment_plan.json
```

This BCI dry run produces 266 adaptive segments (199 speaking, 67 listening);
every segment is at most 20 seconds, and no animation is generated in plan-only
mode.
---

### 7. GPU Requirements

LTX-2.3 is a large video-generation model and requires a GPU with sufficient VRAM.

The development and testing environment for this project used:

* **GPU:** NVIDIA A100-SXM4 40 GB
* **CUDA:** 12.8
* **Python:** 3.10
* **PyTorch:** 2.11.0 + CUDA 12.8

Other NVIDIA GPUs may work, but generation speed and VRAM requirements may vary.

---

### 8. Important Notes

* ComfyUI is **not included** in this repository.
* ComfyUI is a third-party open-source project and remains under its own license.
* The LTX-2.3 model weights are also third-party assets and are not included in this repository.
* Make sure ComfyUI is running before starting the lecture video pipeline.
* If models are added while ComfyUI is running, restart ComfyUI if they do not appear in the model selection menus.

### References

* [ComfyUI](https://github.com/Comfy-Org/ComfyUI)
* [ComfyUI-LTXVideo](https://github.com/Lightricks/ComfyUI-LTXVideo)
* [LTX-2.3 ComfyUI Documentation](https://docs.comfy.org/tutorials/video/ltx/ltx-2-3)
* [LTX-2 Documentation](https://docs.ltx.io/)
