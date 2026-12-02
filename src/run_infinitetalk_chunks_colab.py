"""Sequential ComfyUI API runner for audio-driven Wan/InfiniteTalk video.

Run this in Colab. The script prepares workflow dependencies and models on its
first run, then starts an existing ComfyUI installation headlessly if needed.
ComfyUI itself must already be installed in the runtime.
"""

import copy
import json
import math
import os
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen


# ---- Configuration ---------------------------------------------------------
COMFYUI_URL = os.environ.get("COMFYUI_URL", "http://127.0.0.1:8188").rstrip("/")
COMFYUI_DIR = Path(os.environ.get("COMFYUI_DIR", "/content/ComfyUI"))
COMFYUI_INPUT_DIR = Path(os.environ.get("COMFYUI_INPUT_DIR", "/content/ComfyUI/input"))
OUTPUT_DIR = Path(os.environ.get("OUTPUT_DIR", "/content/infinitetalk_chunks"))
AUTO_START_COMFYUI = True
HF_DOWNLOAD_DIR = Path("/tmp/hf_wan_dl")
SETUP_MARKER = COMFYUI_DIR / ".infinitetalk_dependencies_ready"

# Upload this API export to /content in Colab, or change this path.
API_WORKFLOW_PATH = "/content/wan2_1_infinitetalk_music_Voice_Video_L4_24GB_API.json"

CHUNK_SECONDS = 6.0
MIN_AUDIO_CHUNK_SECONDS = 1.0
FPS = 25
BASE_SEED = 12001
PROMPT_TIMEOUT_SECONDS = 6 * 60 * 60
POLL_INTERVAL_SECONDS = 2

# Node IDs from wan2_1_infinitetalk_music_Voice_Video_L4_24GB_API.json.
NODE_IDS = {
    "audio": "125",
    "image": "284",
    "audio_embeddings": "330:337",
    "text_prompt": "330:332",
    "sampler": "330:333",
    "save_video": "325",
}
MODEL_MANIFEST = [
    (
        "Comfy-Org/Wan_2.1_ComfyUI_repackaged",
        "split_files/diffusion_models/wan2.1_i2v_480p_14B_fp16.safetensors",
        "diffusion_models",
        "wan2.1_i2v_480p_14B_fp16.safetensors",
    ),
    (
        "Kijai/WanVideo_comfy",
        "InfiniteTalk/Wan2_1-InfiniteTalk-Multi_fp16.safetensors",
        "diffusion_models",
        "Wan2_1-InfiniteTalk-Multi_fp16.safetensors",
    ),
    (
        "Kijai/WanVideo_comfy",
        "Wan2_1_VAE_bf16.safetensors",
        "vae",
        "Wan2_1_VAE_bf16.safetensors",
    ),
    (
        "Kijai/WanVideo_comfy",
        "umt5-xxl-enc-bf16.safetensors",
        "text_encoders",
        "umt5-xxl-enc-bf16.safetensors",
    ),
    (
        "Comfy-Org/Wan_2.1_ComfyUI_repackaged",
        "split_files/clip_vision/clip_vision_h.safetensors",
        "clip_vision",
        "clip_vision_h.safetensors",
    ),
    (
        "Kijai/WanVideo_comfy",
        "Lightx2v/lightx2v_I2V_14B_480p_cfg_step_distill_rank64_bf16.safetensors",
        "loras",
        "lightx2v_I2V_14B_480p_cfg_step_distill_rank64_bf16.safetensors",
    ),
]
NODE_REPOSITORIES = [
    "https://github.com/kijai/ComfyUI-KJNodes.git",
    "https://github.com/kijai/ComfyUI-segment-anything-2.git",
    "https://github.com/kijai/ComfyUI-WanVideoWrapper.git",
    "https://github.com/christian-byrne/audio-separation-nodes-comfyui.git",
]
# ---------------------------------------------------------------------------

_COMFYUI_PROCESS = None
_COMFYUI_LOG = None


def run_command(args):
    result = subprocess.run(
        [str(arg) for arg in args],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if result.returncode:
        raise RuntimeError(
            "Command failed:\n{}\n{}".format(" ".join(map(str, args)), result.stderr)
        )
    return result.stdout.strip()


def ffprobe_duration(path):
    value = run_command(
        [
            "ffprobe", "-v", "error", "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1", path,
        ]
    )
    duration = float(value)
    if duration <= 0:
        raise ValueError("Audio duration must be greater than zero.")
    return duration


def load_api_workflow(path):
    with Path(path).open("r", encoding="utf-8-sig") as file:
        workflow = json.load(file)
    if not isinstance(workflow, dict) or not workflow:
        raise ValueError("The workflow JSON is empty or invalid.")
    if not all(
        isinstance(node, dict) and "class_type" in node and "inputs" in node
        for node in workflow.values()
    ):
        raise ValueError(
            "This is not a ComfyUI API-format prompt. Open the workflow in "
            "ComfyUI and use Workflow > Export Workflow (API)."
        )
    return workflow


def class_leaf(node):
    return str(node.get("class_type", "")).split(".")[-1]


def find_node(workflow, role, class_type, required=True):
    configured_id = NODE_IDS.get(role)
    if configured_id is not None:
        node = workflow.get(str(configured_id))
        if node is None:
            raise KeyError("Configured {} node ID {} was not found.".format(role, configured_id))
        if class_leaf(node) != class_type:
            raise TypeError(
                "Configured node {} is {}, expected {}.".format(
                    configured_id, class_leaf(node), class_type
                )
            )
        return str(configured_id), node

    matches = [
        (str(node_id), node)
        for node_id, node in workflow.items()
        if class_leaf(node) == class_type
    ]
    if not matches and not required:
        return None, None
    if len(matches) != 1:
        found = [node_id for node_id, _ in matches]
        raise ValueError(
            "Expected one {} node for role '{}', found {}. "
            "Set NODE_IDS['{}'] at the top of the script. Matching IDs: {}"
            .format(class_type, role, len(matches), role, found)
        )
    return matches[0]


def resolve_nodes(workflow):
    audio_id, audio_node = find_node(workflow, "audio", "LoadAudio")
    image_id, image_node = find_node(workflow, "image", "LoadImage")
    embeds_id, embeds_node = find_node(
        workflow, "audio_embeddings", "MultiTalkWav2VecEmbeds"
    )
    prompt_id, prompt_node = find_node(
        workflow, "text_prompt", "WanVideoTextEncodeCached"
    )
    sampler_id, sampler_node = find_node(
        workflow, "sampler", "WanVideoSampler", required=False
    )
    save_id, save_node = find_node(
        workflow, "save_video", "SaveVideo", required=False
    )

    audio_key = next(
        (key for key in ("audio", "audio_file", "filename") if key in audio_node["inputs"]),
        None,
    )
    image_key = next(
        (key for key in ("image", "filename") if key in image_node["inputs"]),
        None,
    )
    if audio_key is None or image_key is None:
        raise ValueError(
            "Could not identify the audio/image filename inputs. "
            "Inspect the API JSON and adjust resolve_nodes()."
        )
    if "num_frames" not in embeds_node["inputs"]:
        raise ValueError(
            "MultiTalkWav2VecEmbeds has no num_frames API input. "
            "Check the API export for this workflow version."
        )
    if "positive_prompt" not in prompt_node["inputs"]:
        raise ValueError(
            "WanVideoTextEncodeCached has no positive_prompt API input. "
            "Check the API export for this workflow version."
        )

    return {
        "audio": (audio_id, audio_node, audio_key),
        "image": (image_id, image_node, image_key),
        "audio_embeddings": (embeds_id, embeds_node, "num_frames"),
        "text_prompt": (prompt_id, prompt_node, "positive_prompt"),
        "sampler": (sampler_id, sampler_node, "seed"),
        "save_video": (save_id, save_node, "filename_prefix"),
    }


def nearest_valid_frame_count(duration, fps):
    # Wan video frame counts commonly follow 4n+1; round up to cover the audio.
    target = max(1, math.ceil(duration * fps))
    return max(1, math.ceil((target - 1) / 4) * 4 + 1)


def split_audio(audio_path, work_dir, chunk_seconds=CHUNK_SECONDS):
    duration = ffprobe_duration(audio_path)
    lengths = []
    remaining = duration
    while remaining > 0.001:
        length = min(chunk_seconds, remaining)
        lengths.append(length)
        remaining -= length

    index = len(lengths) - 1
    while index > 0:
        if lengths[index] < MIN_AUDIO_CHUNK_SECONDS:
            short_length = lengths.pop(index)
            lengths[index - 1] += short_length
            print(
                "Merged short {:.2f}s chunk into the preceding chunk "
                "({:.2f}s total).".format(short_length, lengths[index - 1])
            )
        index -= 1

    chunks = []
    start = 0.0
    for index, length in enumerate(lengths, start=1):
        chunk_path = work_dir / "audio_{:03d}.wav".format(index)
        run_command(
            [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-i", audio_path, "-ss", "{:.6f}".format(start),
                "-t", "{:.6f}".format(length), "-vn",
                "-acodec", "pcm_s16le", "-ar", "48000", chunk_path,
            ]
        )
        chunks.append((chunk_path, length, nearest_valid_frame_count(length, FPS)))
        print(
            "Prepared chunk {:03d}: {:.2f}s audio, {} frames".format(
                index, length, chunks[-1][2]
            )
        )
        start += length
    return duration, chunks


def copy_into_comfy_input(source, prefix):
    COMFYUI_INPUT_DIR.mkdir(parents=True, exist_ok=True)
    destination = COMFYUI_INPUT_DIR / "{}_{}{}".format(
        prefix, uuid.uuid4().hex[:10], Path(source).suffix.lower()
    )
    shutil.copy2(source, destination)
    return destination.name


def api_request(path, payload=None, timeout=60):
    url = COMFYUI_URL + path
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {} if data is None else {"Content-Type": "application/json"}
    request = Request(url, data=data, headers=headers)
    try:
        with urlopen(request, timeout=timeout) as response:
            return response.read()
    except Exception as exc:
        raise RuntimeError("ComfyUI API request failed: {} {}".format(url, exc)) from exc


def prepare_dependencies(progress_callback=None):
    def report(message, fraction):
        print(message)
        if progress_callback:
            progress_callback(message, fraction)

    main_file = COMFYUI_DIR / "main.py"
    if not main_file.is_file():
        raise FileNotFoundError(
            "ComfyUI was not found at {}. Install ComfyUI in this Colab "
            "runtime first; this setup installs workflow dependencies only."
            .format(main_file)
        )

    node_dir = COMFYUI_DIR / "custom_nodes"
    model_dir = COMFYUI_DIR / "models"
    required_model_paths = [
        model_dir / folder / filename
        for _, _, folder, filename in MODEL_MANIFEST
    ]
    required_node_dirs = [
        node_dir / url.rstrip("/").rsplit("/", 1)[-1].removesuffix(".git")
        for url in NODE_REPOSITORIES
    ]
    if (
        SETUP_MARKER.is_file()
        and all(
            path.is_file() and path.stat().st_size > 0
            for path in required_model_paths
        )
        and all(path.is_dir() for path in required_node_dirs)
    ):
        report("Dependencies and models already prepared; skipping setup.", 0.03)
        return

    try:
        api_request("/system_stats", timeout=3)
    except RuntimeError:
        pass
    else:
        raise RuntimeError(
            "ComfyUI is already running before dependency setup. Stop/restart "
            "the ComfyUI server, run setup before starting it, then retry."
        )

    report("Installing Hugging Face and model-runtime packages.", 0.02)
    run_command(
        [
            sys.executable, "-m", "pip", "install", "-q",
            "huggingface-hub>=0.30.0,<1.0",
            "hf_xet",
        ]
    )

    if shutil.which("git") is None:
        raise RuntimeError("Git is required to install the ComfyUI custom nodes.")
    node_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "sam2").mkdir(parents=True, exist_ok=True)

    for index, repo_url in enumerate(NODE_REPOSITORIES, start=1):
        repo_name = repo_url.rstrip("/").rsplit("/", 1)[-1].removesuffix(".git")
        destination = node_dir / repo_name
        report("Installing custom node pack {}/{}: {}.".format(
            index, len(NODE_REPOSITORIES), repo_name
        ), 0.04 + 0.08 * index / len(NODE_REPOSITORIES))
        if not destination.exists():
            subprocess.run(
                ["git", "clone", "--depth", "1", "-q", repo_url, str(destination)],
                check=True,
            )
        requirements = destination / "requirements.txt"
        if requirements.is_file():
            run_command(
                [sys.executable, "-m", "pip", "install", "-q", "-r", requirements]
            )

    report("Pinning Transformers and Diffusers to workflow-compatible versions.", 0.14)
    run_command(
        [
            sys.executable, "-m", "pip", "install", "-q",
            "huggingface-hub>=0.30.0,<1.0",
            "transformers>=4.51.0,<5",
            "diffusers>=0.32.0,<0.36.0",
            "hf_xet",
        ]
    )

    from huggingface_hub import hf_hub_download

    HF_DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)
    for index, (repo_id, repo_file, subfolder, filename) in enumerate(
        MODEL_MANIFEST, start=1
    ):
        destination_dir = model_dir / subfolder
        destination_dir.mkdir(parents=True, exist_ok=True)
        destination = destination_dir / filename
        if destination.is_file() and destination.stat().st_size > 0:
            report("Model {}/{} already exists: {}.".format(
                index, len(MODEL_MANIFEST), filename
            ), 0.16 + 0.14 * index / len(MODEL_MANIFEST))
            continue

        report("Downloading model {}/{}: {}.".format(
            index, len(MODEL_MANIFEST), filename
        ), 0.16 + 0.14 * (index - 1) / len(MODEL_MANIFEST))
        downloaded_path = Path(
            hf_hub_download(
                repo_id=repo_id,
                filename=repo_file,
                local_dir=str(HF_DOWNLOAD_DIR),
            )
        )
        shutil.move(str(downloaded_path), str(destination))

    if HF_DOWNLOAD_DIR.exists():
        shutil.rmtree(HF_DOWNLOAD_DIR)
    SETUP_MARKER.write_text("ready\n", encoding="utf-8")
    report(
        "Setup complete. Wav2Vec2 may download automatically on first run.",
        0.32,
    )


def ensure_comfyui_running():
    global _COMFYUI_PROCESS, _COMFYUI_LOG
    startup_error = None
    try:
        api_request("/system_stats", timeout=5)
        print("ComfyUI API is already available at {}".format(COMFYUI_URL))
        return
    except RuntimeError as exc:
        startup_error = exc
        if not AUTO_START_COMFYUI:
            raise

    if COMFYUI_URL not in {
        "http://127.0.0.1:8188",
        "http://localhost:8188",
        "http://[::1]:8188",
    }:
        raise RuntimeError(
            "ComfyUI is not reachable at {}. Auto-start only works for the "
            "local Colab server; start the remote server or correct COMFYUI_URL."
        .format(COMFYUI_URL)
        ) from startup_error

    main_file = COMFYUI_DIR / "main.py"
    if not main_file.is_file():
        raise RuntimeError(
            "ComfyUI is not reachable and {} was not found. The script can "
            "start an existing ComfyUI installation, but cannot install "
            "ComfyUI, its custom nodes, or model files automatically."
            .format(main_file)
        ) from startup_error

    log_path = OUTPUT_DIR / "comfyui-headless.log"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    _COMFYUI_LOG = log_path.open("a", encoding="utf-8")
    _COMFYUI_PROCESS = subprocess.Popen(
        [
            sys.executable,
            str(main_file),
            "--listen",
            "127.0.0.1",
            "--port",
            "8188",
        ],
        cwd=str(COMFYUI_DIR),
        stdout=_COMFYUI_LOG,
        stderr=subprocess.STDOUT,
    )
    print("Starting ComfyUI headlessly from {}.".format(COMFYUI_DIR))

    deadline = time.time() + 180
    while time.time() < deadline:
        if _COMFYUI_PROCESS.poll() is not None:
            _COMFYUI_LOG.flush()
            log_text = log_path.read_text(encoding="utf-8", errors="replace")
            raise RuntimeError(
                "ComfyUI exited during startup. Check {}.\n{}".format(
                    log_path, "\n".join(log_text.splitlines()[-40:])
                )
            )
        try:
            api_request("/system_stats", timeout=5)
            print("ComfyUI API is ready at {}".format(COMFYUI_URL))
            return
        except RuntimeError:
            time.sleep(2)

    raise TimeoutError(
        "ComfyUI did not become ready within 180 seconds. Check {}."
        .format(log_path)
    )


def wait_for_prompt(prompt_id):
    deadline = time.time() + PROMPT_TIMEOUT_SECONDS
    while time.time() < deadline:
        raw = api_request("/history/{}".format(prompt_id), timeout=30)
        history = json.loads(raw.decode("utf-8"))
        entry = history.get(prompt_id)
        if entry:
            status = entry.get("status", {})
            if status.get("status_str") == "error":
                raise RuntimeError(
                    "ComfyUI reported an error for prompt {}: {}".format(
                        prompt_id, status.get("messages", status)
                    )
                )
            if status.get("completed") or entry.get("outputs"):
                return entry
        time.sleep(POLL_INTERVAL_SECONDS)
    raise TimeoutError(
        "Timed out waiting for ComfyUI prompt {}.".format(prompt_id)
    )


def find_video_reference(outputs):
    references = []

    def visit(value):
        if isinstance(value, dict):
            filename = value.get("filename")
            if isinstance(filename, str) and Path(filename).suffix.lower() in {
                ".mp4", ".webm", ".mov", ".mkv"
            }:
                references.append(value)
            for child in value.values():
                visit(child)
        elif isinstance(value, list):
            for child in value:
                visit(child)

    visit(outputs)
    if not references:
        raise RuntimeError(
            "No video file was listed in ComfyUI history outputs. "
            "Confirm the workflow includes a SaveVideo node."
        )
    return references[0]


def download_video(reference, destination):
    params = {
        "filename": reference["filename"],
        "type": reference.get("type", "output"),
    }
    if reference.get("subfolder"):
        params["subfolder"] = reference["subfolder"]
    data = api_request("/view?{}".format(urlencode(params)), timeout=600)
    Path(destination).write_bytes(data)


def extract_last_frame(video_path, image_path):
    probe = json.loads(
        run_command(
            [
                "ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
                "-show_entries", "stream=nb_read_frames", "-of", "json", video_path,
            ]
        )
    )
    streams = probe.get("streams", [])
    if not streams or not streams[0].get("nb_read_frames"):
        raise RuntimeError("Could not determine frame count for {}".format(video_path))
    last_index = int(streams[0]["nb_read_frames"]) - 1
    run_command(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", video_path, "-vf", "select=eq(n\\,{})".format(last_index),
            "-frames:v", "1", image_path,
        ]
    )


def submit_chunk(
    workflow_template, nodes, audio_name, image_name, frame_count, prompt_text, index
):
    workflow = copy.deepcopy(workflow_template)
    audio_id, audio_node, audio_key = nodes["audio"]
    image_id, image_node, image_key = nodes["image"]
    _, embeds_node, frames_key = nodes["audio_embeddings"]

    workflow[audio_id]["inputs"][audio_key] = audio_name
    workflow[image_id]["inputs"][image_key] = image_name
    workflow[nodes["audio_embeddings"][0]]["inputs"][frames_key] = frame_count
    prompt_id, _, prompt_key = nodes["text_prompt"]
    workflow[prompt_id]["inputs"][prompt_key] = prompt_text

    sampler_id, _, seed_key = nodes["sampler"]
    if sampler_id is not None and seed_key in workflow[sampler_id]["inputs"]:
        workflow[sampler_id]["inputs"][seed_key] = BASE_SEED + index

    save_id, _, prefix_key = nodes["save_video"]
    if save_id is not None and prefix_key in workflow[save_id]["inputs"]:
        workflow[save_id]["inputs"][prefix_key] = "infinitetalk_chunks/chunk_{:03d}".format(index)

    client_id = str(uuid.uuid4())
    response = json.loads(
        api_request(
            "/prompt",
            {"prompt": workflow, "client_id": client_id},
            timeout=60,
        ).decode("utf-8")
    )
    if response.get("error"):
        raise RuntimeError("ComfyUI rejected chunk {}: {}".format(index, response["error"]))
    prompt_id = response.get("prompt_id")
    if not prompt_id:
        raise RuntimeError("ComfyUI did not return a prompt_id: {}".format(response))
    print("Queued chunk {:03d}, prompt {}".format(index, prompt_id))
    return wait_for_prompt(prompt_id)


def trim_video_to_chunk(source, destination, duration):
    run_command(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", source, "-t", "{:.6f}".format(duration), "-an",
            "-vf", "fps={}".format(FPS), "-c:v", "libx264",
            "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
            destination,
        ]
    )


def add_chunk_audio(video_path, audio_path, destination):
    run_command(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", video_path, "-i", audio_path,
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
            "-movflags", "+faststart", destination,
        ]
    )


def join_segments(segment_paths, original_audio, output_path, work_dir):
    concat_file = work_dir / "segments.txt"
    lines = [
        "file '{}'".format(str(Path(path).resolve()).replace("'", "'\\''"))
        for path in segment_paths
    ]
    concat_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    run_command(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "concat", "-safe", "0", "-i", concat_file,
            "-i", original_audio, "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
            "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k",
            "-shortest", "-movflags", "+faststart", output_path,
        ]
    )


def run_pipeline(
    audio_path,
    image_path,
    workflow_path=None,
    prompt_text="",
    chunk_seconds=CHUNK_SECONDS,
    progress_callback=None,
    segment_callback=None,
    output_dir=None,
):
    def report(message, fraction=None):
        print(message)
        if progress_callback:
            progress_callback(message, fraction)

    for executable in ("ffmpeg", "ffprobe"):
        if shutil.which(executable) is None:
            raise RuntimeError("{} is required; install it in the Colab runtime.".format(executable))

    files = {
        "audio": Path(audio_path),
        "image": Path(image_path),
        "workflow": Path(workflow_path or API_WORKFLOW_PATH),
    }
    for key, path in files.items():
        if not path.is_file():
            raise FileNotFoundError("{} file not found: {}".format(key, path))

    COMFYUI_INPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_root = Path(output_dir) if output_dir is not None else OUTPUT_DIR
    job_output_dir = output_root / "job_{}_{}".format(
        time.strftime("%Y%m%d_%H%M%S"), uuid.uuid4().hex[:6]
    )
    job_output_dir.mkdir(parents=True, exist_ok=True)
    workflow = load_api_workflow(files["workflow"])
    nodes = resolve_nodes(workflow)
    prompt_node_id = nodes["text_prompt"][0]
    workflow_prompt = workflow[prompt_node_id]["inputs"]["positive_prompt"]
    if not prompt_text.strip():
        prompt_text = workflow_prompt

    if chunk_seconds <= 0:
        raise ValueError("Chunk duration must be greater than zero.")
    duration, chunks = split_audio(files["audio"], job_output_dir, chunk_seconds)
    report("Audio: {:.2f}s, {} chunks.".format(duration, len(chunks)), 0.01)

    if os.environ.get("SKIP_DEPENDENCY_SETUP", "").lower() not in {
        "1", "true", "yes"
    }:
        prepare_dependencies(
            progress_callback=lambda message, fraction: report(message, fraction)
        )
    else:
        report("Skipping dependency setup; using the prebuilt worker image.", 0.32)

    # Start an installed ComfyUI server headlessly if its API is not already up.
    report("Starting ComfyUI API.", 0.33)
    ensure_comfyui_running()
    report("ComfyUI is ready.", 0.35)
    current_image = copy_into_comfy_input(files["image"], "initial_frame")
    trimmed_segments = []
    audio_segments = []

    for index, (chunk_path, chunk_duration, frame_count) in enumerate(chunks, start=1):
        report(
            "Rendering chunk {}/{} ({:.2f}s, {} frames).".format(
                index, len(chunks), chunk_duration, frame_count
            ),
            0.35 + 0.55 * (index - 1) / len(chunks),
        )
        audio_name = copy_into_comfy_input(chunk_path, "audio_chunk_{:03d}".format(index))
        history_entry = submit_chunk(
            workflow, nodes, audio_name, current_image, frame_count, prompt_text, index
        )
        video_ref = find_video_reference(history_entry.get("outputs", {}))
        raw_video = job_output_dir / "chunk_{:03d}_comfyui".format(index)
        raw_video = raw_video.with_suffix(Path(video_ref["filename"]).suffix.lower())
        download_video(video_ref, raw_video)

        video_only_segment = job_output_dir / "chunk_{:03d}_video_only.mp4".format(index)
        trim_video_to_chunk(raw_video, video_only_segment, chunk_duration)
        trimmed_segments.append(video_only_segment)

        segment_with_audio = job_output_dir / "chunk_{:03d}.mp4".format(index)
        add_chunk_audio(video_only_segment, chunk_path, segment_with_audio)
        audio_segments.append(segment_with_audio)
        if segment_callback:
            segment_callback(str(segment_with_audio))

        if index < len(chunks):
            next_image = job_output_dir / "last_frame_{:03d}.png".format(index)
            extract_last_frame(video_only_segment, next_image)
            current_image = copy_into_comfy_input(next_image, "continuity_frame_{:03d}".format(index))

        report(
            "Chunk {:03d}/{} complete.".format(index, len(chunks)),
            0.35 + 0.55 * index / len(chunks),
        )

    report("Joining chunks and restoring the original full audio.", 0.94)
    final_video = job_output_dir / "infinitetalk_final.mp4"
    join_segments(trimmed_segments, files["audio"], final_video, job_output_dir)
    report("Complete: {}".format(final_video), 1.0)
    return {
        "final_video": str(final_video),
        "segments": [str(path) for path in audio_segments],
        "output_dir": str(job_output_dir),
    }


def launch_ui():
    try:
        from google.colab import output as colab_output
    except ImportError:
        pass
    else:
        colab_output.enable_custom_widget_manager()

    try:
        import ipywidgets as widgets
        from IPython.display import FileLink, clear_output, display
    except ImportError as exc:
        raise RuntimeError(
            "ipywidgets is required for the Colab UI."
        ) from exc

    default_workflow = Path(API_WORKFLOW_PATH)
    if not default_workflow.is_file():
        default_workflow = None
    saved_prompt = ""
    if default_workflow:
        saved = load_api_workflow(default_workflow)
        prompt_node = saved.get(NODE_IDS["text_prompt"], {})
        saved_prompt = prompt_node.get("inputs", {}).get("positive_prompt", "")

    def selected_upload(widget):
        value = widget.value
        if not value:
            return None
        if isinstance(value, dict):
            name, item = next(iter(value.items()))
            content = item["content"]
        else:
            item = value[0]
            name = item["name"]
            content = item["content"]
        if not isinstance(content, bytes):
            content = content.tobytes()
        return name, content

    def save_upload(widget, destination_dir):
        uploaded = selected_upload(widget)
        if uploaded is None:
            return None
        name, content = uploaded
        destination_dir.mkdir(parents=True, exist_ok=True)
        path = destination_dir / Path(name).name
        path.write_bytes(content)
        return path

    audio_upload = widgets.FileUpload(
        accept=".mp3,.wav,.m4a,.flac,.ogg,.aac",
        multiple=False,
        description="Choose audio",
    )
    image_upload = widgets.FileUpload(
        accept=".png,.jpg,.jpeg,.webp,.bmp",
        multiple=False,
        description="Choose image",
    )
    workflow_upload = widgets.FileUpload(
        accept=".json",
        multiple=False,
        description="Choose API JSON",
    )
    prompt_input = widgets.Textarea(
        value=saved_prompt,
        description="Prompt",
        placeholder="Describe the desired appearance, actions, and camera movement.",
        layout=widgets.Layout(width="100%", height="130px"),
    )
    chunk_input = widgets.IntSlider(
        value=int(CHUNK_SECONDS),
        min=2,
        max=12,
        step=1,
        description="Chunk seconds",
        continuous_update=False,
    )
    run_button = widgets.Button(
        description="Generate video",
        button_style="primary",
        icon="play",
    )
    progress_bar = widgets.FloatProgress(
        value=0,
        min=0,
        max=1,
        description="Progress",
        bar_style="info",
        layout=widgets.Layout(width="100%"),
    )
    status_label = widgets.HTML(value="Upload inputs, set the prompt, then click Generate.")
    chunks_output = widgets.Output()
    final_output = widgets.Output()

    def on_segment_ready(path):
        with chunks_output:
            display(FileLink(path, result_html_prefix="Chunk ready: "))

    def on_run_clicked(_):
        run_button.disabled = True
        progress_bar.value = 0
        progress_bar.bar_style = "info"
        status_label.value = "Preparing inputs..."
        with chunks_output:
            clear_output()
        with final_output:
            clear_output()

        try:
            input_dir = OUTPUT_DIR / "ui_inputs"
            audio_path = save_upload(audio_upload, input_dir)
            image_path = save_upload(image_upload, input_dir)
            workflow_path = save_upload(workflow_upload, input_dir)
            if workflow_path is None:
                workflow_path = default_workflow
            if audio_path is None or image_path is None:
                raise ValueError("Choose both an audio file and an initial image.")
            if workflow_path is None:
                raise ValueError("Upload the exported ComfyUI API workflow JSON.")

            def update_progress(message, fraction):
                status_label.value = message
                if fraction is not None:
                    progress_bar.value = max(0, min(1, fraction))

            result = run_pipeline(
                audio_path=audio_path,
                image_path=image_path,
                workflow_path=workflow_path,
                prompt_text=prompt_input.value,
                chunk_seconds=chunk_input.value,
                progress_callback=update_progress,
                segment_callback=on_segment_ready,
            )
            progress_bar.value = 1
            progress_bar.bar_style = "success"
            status_label.value = "Finished. Output folder: {}".format(result["output_dir"])
            with final_output:
                display(FileLink(result["final_video"], result_html_prefix="Final video: "))
        except Exception as exc:
            progress_bar.bar_style = "danger"
            status_label.value = "Failed: {}".format(exc)
            with final_output:
                print("{}: {}".format(type(exc).__name__, exc))
        finally:
            run_button.disabled = False

    run_button.on_click(on_run_clicked)
    display(
        widgets.VBox(
            [
                widgets.HTML(
                    "<h2>Wan InfiniteTalk - chunked video</h2>"
                    "<p>Runs chunks sequentially, carries the last frame forward, "
                    "and restores the original audio in the final video. The "
                    "first Generate run installs required packages, custom nodes, "
                    "and missing models; later runs skip setup. ComfyUI itself "
                    "must already be installed in this runtime. If its API is "
                    "already running before initial setup, stop it and retry so "
                    "the new nodes load at startup.</p>"
                ),
                widgets.HBox([audio_upload, image_upload]),
                widgets.HBox([workflow_upload, chunk_input]),
                prompt_input,
                run_button,
                progress_bar,
                status_label,
                widgets.HTML("<b>Completed chunks</b>"),
                chunks_output,
                widgets.HTML("<b>Final video</b>"),
                final_output,
            ]
        )
    )


def main():
    launch_ui()


if __name__ == "__main__":
    main()
