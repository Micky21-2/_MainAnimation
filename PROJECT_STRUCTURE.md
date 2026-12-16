# Project Structure and Pipeline Summary

## What this project does

`_MainAnimation` is a Python command-line pipeline for turning a lecture
recording, narration, and two presenter images into a composed lecture video.
It cleans and synchronizes the narration and reference recording, generates a
talking-head animation through a local ComfyUI server running LTX-2.3, detects
slide changes (and optionally screen-demo sections), and combines the pieces
into a final video. Optional stages add a transcript/subtitles and vary the
presenter/slide layout.

The pipeline project and ComfyUI are separate directories. In this workspace,
ComfyUI is checked out beside `_MainAnimation` at `..\ComfyUI`. The pipeline
connects to its HTTP API, normally at `http://127.0.0.1:8188`; it does not
embed or start the ComfyUI server itself.

## Workspace layout

```text
animation/
├── _MainAnimation/             # Lecture-video pipeline and its assets
│   ├── inputs/                 # Source narration, reference videos, images
│   ├── outputs/                # Rendered video results, grouped by run
│   ├── pipeline_venv/          # Python environment for the pipeline
│   ├── scripts/                # Pipeline stages, helpers, and launchers
│   ├── work/                   # Slide-analysis artifacts and timelines
│   ├── work_ltx/               # LTX audio chunks and generation intermediates
│   ├── README.md               # Setup and run instructions
│   ├── PROJECT_STRUCTURE.md    # This project map
│   └── requirements.txt        # Python dependencies for the pipeline
└── ComfyUI/                    # Separate ComfyUI backend installation
    ├── api_server/             # ComfyUI HTTP/API server routes and services
    ├── app/                    # Application-side assets and database
    ├── comfy/                  # Model loading, sampling, memory, and utilities
    ├── comfy_api/              # ComfyUI API support and implementations
    ├── comfy_api_nodes/        # API-related node implementations
    ├── comfy_execution/        # Workflow graph execution
    ├── comfy_extras/           # Additional built-in nodes and integrations
    ├── custom_nodes/
    │   ├── ComfyUI-LTXVideo/   # LTX video workflow nodes used by this pipeline
    │   └── ComfyUI-Manager/    # ComfyUI node/package management extension
    ├── input/                  # Files uploaded to ComfyUI
    ├── models/                 # Model weights, organized by model type
    ├── output/                 # Generated ComfyUI media
    ├── user/                   # Local user settings and workflow data
    ├── main.py                 # ComfyUI process entry point
    ├── nodes.py                # Built-in node definitions
    ├── execution.py            # Workflow execution logic
    ├── server.py               # Web/API server
    ├── folder_paths.py         # Model and data directory management
    └── requirements.txt        # ComfyUI dependencies
```

The ComfyUI folders above are grouped by their primary role; they are not an
exhaustive listing of every upstream ComfyUI directory.

## `_MainAnimation` in detail

### Input assets

`inputs/` contains the source media supplied to a run. The current directory
includes lecture recordings and narration files for BCI, Desktop GUI,
MultiExecutableSoftwareSystems, ProgrammingMultiModule, and Visualization,
along with presenter images such as `Dr.Pisut_img_1.png` and
`Dr.Pisut_img_2.png`. A run generally needs:

1. `--image1` and `--image2`: the first and last presenter images used to
   condition the LTX animation.
2. `--narration`: the audio that drives the animation and final lecture.
3. `--reference-video`: the recording from which slide/demo timing is
   analyzed.

The selected images, narration, and reference video should correspond to the
same lecture. The audio-cleanup phase makes all downstream timestamps refer to
one synchronized audio/video timeline. By default, narration time zero is
assumed to match video time zero; set `--video-offset` when narration time zero
matches a later point in the reference video. The pipeline checks that the
reference covers the narration and rejects out-of-range cuts rather than
silently shortening media.

### `scripts/` — pipeline stages

| File | Role |
| --- | --- |
| `run_pipeline.py` | Main orchestrator. Parses run settings, creates working/output paths, runs the stages in order, and reports step timings. |
| `00_process_audio.py` | Phase 0. Filters/denoises and normalizes narration, detects long silences, and applies the same offset-adjusted cuts to the reference video to preserve sync. |
| `crop_reference_video.py` | Optionally crops a fixed-width strip from the right edge of the cleaned reference video before slide/demo analysis. |
| `speaker_segments.py` | Shared helpers for validating and mapping speaker segments onto the pause-removed timeline. |
| `ltx_pipeline.py` | Splits narration into audio chunks, submits LTX-2.3 workflows to ComfyUI, waits for generated segments, and stitches the segments. |
| `align_animation.py` | Pads or trims each generated clip to the frame count allocated by its segment plan, preventing cumulative duration drift before composition. |
| `generate_transcript.py` | Uses faster-whisper to transcribe audio and write an SRT subtitle file with speech-timed cues. Used when subtitles are enabled. |
| `01_extract_frames.py` | Samples the reference video at a configured interval for slide-change analysis. |
| `02_generate_histograms.py` | Produces a signature for each sampled frame. Supports color histograms and a downsized grayscale `layout` signature; the latter is the launcher’s configured method. |
| `03_compare_histograms.py` | Compares consecutive frame signatures and writes similarity scores to CSV. Abrupt similarity drops indicate likely changes. |
| `04_plot_similarity.py` | Diagnostic helper that plots the similarity CSV so detection behavior can be inspected. |
| `05_detect_segments.py` | Diagnostic helper that prints transitions under a manually supplied similarity threshold. |
| `06_generate_segments.py` | Detects segment boundaries from similarity scores and writes segment timing data; supports automatic, manual-threshold, and expected-slide-count modes. |
| `classify_segments.py` | Optionally classifies detected segments as static slides or moving demos, with flags to override individual classifications. |
| `build_slide_timeline.py` | Extracts representative slide frames and demo clips, then creates the JSON timeline consumed by the compositor. |
| `preview_detection.py` | Creates a labeled preview video for visually checking segment boundaries and classifications. |
| `vary_layout.py` | Adds presenter-side changes, full-screen presenter/slide anchors, and crossfade transitions to a timeline. |
| `compose_lecture.py` | Combines the talking-head video, slide/demo timeline, transitions, narration, and optional subtitles into the final lecture. |
| `run_lecture.ps1`, `run_lecture.bat`, `run_lecture.sh` | Convenience launchers with example/default assets and layout options for their respective shells. |

Split-screen slide images are fitted without stretching and use white for any
unused space in the slide panel. The slide artwork itself is not recolored.
Full-screen slides retain their detected matching background. When subtitles
are enabled, the separate bottom subtitle band remains black by default.

### Main execution flow

`run_pipeline.py` is the canonical entry point. Its normal sequence is:

1. **Clean and sync** — create a cleaned narration and a reference video with
   matching silence cuts. `--video-offset` maps narration time zero to the
   corresponding point in the reference. With `--skip-audio-cleanup`, the
   original narration is retained while the reference is still aligned and
   trimmed to its duration.
2. **Verify speakers (optional)** — after cleanup, run speaker recognition on
   the pause-removed narration using professor reference timestamps from that
   processed timeline, or load a precomputed source-audio timeline. The latter
   is mapped through the cutlist onto the processed animation timeline. The
   synchronized reference video is silent; its cleaned narration audio is used
   for voice verification.
3. **Crop participant panel (optional)** — with `--crop-video yes`, remove the
   configured number of pixels from the right of the cleaned reference video
   before slide and demo frame analysis.
4. **Generate and align presenter animation** — invoke `ltx_pipeline.py`,
   which sends image/audio-conditioned segments to ComfyUI, stitches them into
   `final.mp4`, then creates `final_aligned.mp4` with clip durations matching
   the planned timeline.
5. **Transcribe (optional)** — with `--subtitles`, create
   `transcript.srt` using the selected Whisper model.
6. **Detect slides** — sample frames, compute and compare signatures, detect
   boundaries, and optionally classify sections as slide or demo.
7. **Build timeline** — extract slide stills/demo clips and serialize their
   time ranges to JSON.
8. **Vary layout (optional)** — with `--vary-layout`, produce a second timeline
   with presenter/slide position changes and transitions.
9. **Compose final lecture** — verify that animation, timeline, and narration
   durations agree, combine the aligned animation and timeline, add narration
   and optional subtitles, then verify the completed `lecture_final.mp4`.

The default ComfyUI URL is `http://127.0.0.1:8188`; the ComfyUI server must
already be running. LTX model selection, segmentation length, video dimensions,
slide-detection sensitivity, subtitle settings, and layout transitions can be
controlled with the CLI options in `run_pipeline.py`.

### Generated data

The orchestrator groups generated files by `--run-name` (the launchers derive
this from the narration filename):

```text
work/<run-name>/
├── audio_process/             # Clean narration and synchronized reference
├── frames/                    # Sampled video frames
├── histograms/                # Per-frame .npy signatures
├── results/
│   ├── similarity.csv         # Frame-to-frame similarity
│   ├── segments.csv           # Detected segment boundaries
│   └── segments_classified.csv# Optional slide/demo labels
├── slides/                    # Extracted slide stills
├── demo_clips/                # Extracted screen-demo clips
├── transcript.srt             # Created when subtitles are enabled
├── timeline.json              # Base composition timeline
└── timeline_varied.json       # Created when layout variation is enabled

work_ltx/<run-name>/
└── audio_chunks/              # Narration chunks submitted for LTX generation

outputs/<run-name>/
├── final.mp4                  # Stitched LTX talking-head animation
├── final_aligned.mp4          # Clip-aligned animation used for composition
└── lecture_final.mp4          # Composed lecture output
```

Additional analysis or verification files may be written under a run's
`work/` or `outputs/` directory. These are generated artifacts, not source
code, and may be large.

## ComfyUI and model dependencies

The ComfyUI installation is a separate application and has its own Python
environment and dependency manifest. The pipeline requires the LTXVideo custom
nodes in `ComfyUI/custom_nodes/ComfyUI-LTXVideo` and sends workflows to the
running server over HTTP.

The current ComfyUI `models/` tree contains the model files listed below, in
the expected directories:

| Model role | File | Directory |
| --- | --- | --- |
| LTX-2.3 checkpoint | `ltx-2.3-22b-dev-fp8.safetensors` | `models/checkpoints/` |
| Distilled LoRA | `ltx-2.3-22b-distilled-lora-384.safetensors` | `models/loras/` |
| Gemma 3 12B text encoder | `gemma_3_12B_it_fp4_mixed.safetensors` | `models/text_encoders/` |
| LTX-2.3 spatial upscaler | `ltx-2.3-spatial-upscaler-x2-1.1.safetensors` | `models/latent_upscale_models/` |

These are large third-party model assets and are separate from the Python
source. See `README.md` for the upstream setup references and model details.

## Dependencies and runtime tools

The pipeline's `requirements.txt` lists NumPy, pandas, SciPy, OpenCV, Matplotlib,
requests, and faster-whisper. The scripts also invoke **FFmpeg/FFprobe** for
media inspection, cutting, encoding, and composition. ComfyUI has its own
`requirements.txt`; its dependency set is not the same as the pipeline's.

For GPU video generation, a compatible PyTorch/CUDA setup and sufficient GPU
memory are required. The exact runtime needs depend on the installed ComfyUI
and model versions; the existing setup notes identify the tested configuration.

## Where to start

- Read [`README.md`](README.md) for setup, model, and run instructions.
- Use `scripts/run_pipeline.py` when specifying a complete run explicitly.
- Use a shell launcher in `scripts/` for the included example configuration.
- Inspect `work/<run-name>/results/` and the timeline JSON files when
  diagnosing slide boundaries or composition timing.
- Check the ComfyUI terminal/API server when LTX generation fails; the pipeline
  depends on that separate process and its custom nodes/models.
