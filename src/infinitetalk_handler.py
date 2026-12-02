"""Handle complete chunked InfiniteTalk jobs on the RunPod worker."""

import base64
import binascii
import json
import math
import os
import shutil
import sys
import tempfile
import traceback
import uuid
from pathlib import Path

from runpod.serverless.utils import rp_upload

os.environ.setdefault("COMFYUI_DIR", "/comfyui")
os.environ.setdefault("COMFYUI_INPUT_DIR", "/comfyui/input")
os.environ.setdefault("OUTPUT_DIR", "/tmp/infinitetalk_jobs")
os.environ.setdefault("SKIP_DEPENDENCY_SETUP", "true")
sys.path.insert(0, "/opt/infinitetalk")

import run_infinitetalk_chunks_colab as pipeline


WORKFLOW_PATH = Path("/comfyui/workflows/infinitetalk_api.json")
MAX_MEDIA_BYTES = 6 * 1024 * 1024
MAX_INLINE_VIDEO_BYTES = 7 * 1024 * 1024
ALLOWED_SUFFIXES = {
    "audio": {".mp3", ".wav", ".m4a", ".flac", ".ogg", ".aac"},
    "image": {".png", ".jpg", ".jpeg", ".webp", ".bmp"},
}


def _decode_media(media, kind, destination):
    if not isinstance(media, dict):
        raise ValueError(
            "input.{} must be an object with 'name' and base64 'data' fields."
            .format(kind)
        )

    name = media.get("name")
    encoded = media.get("data")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("input.{}.name is required.".format(kind))
    if not isinstance(encoded, str) or not encoded:
        raise ValueError("input.{}.data must contain base64 content.".format(kind))

    suffix = Path(name).suffix.lower()
    if suffix not in ALLOWED_SUFFIXES[kind]:
        raise ValueError(
            "Unsupported {} extension {!r}; allowed: {}.".format(
                kind, suffix, ", ".join(sorted(ALLOWED_SUFFIXES[kind]))
            )
        )

    if encoded.startswith("data:"):
        _, separator, encoded = encoded.partition(",")
        if not separator:
            raise ValueError("Invalid data URI for input.{}.".format(kind))
    try:
        content = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("input.{}.data is not valid base64.".format(kind)) from exc

    if not content:
        raise ValueError("input.{} decoded to an empty file.".format(kind))
    destination = destination / ("input_{}{}".format(kind, suffix))
    destination.write_bytes(content)
    return destination, len(content)


def handle_infinitetalk_job(job):
    job_input = job.get("input")
    if isinstance(job_input, str):
        try:
            job_input = json.loads(job_input)
        except json.JSONDecodeError as exc:
            return {"error": "Invalid JSON format in input: {}".format(exc)}
    if not isinstance(job_input, dict):
        return {"error": "Job input must be a JSON object."}

    temporary_input = None
    temporary_workflow = None
    try:
        if not WORKFLOW_PATH.is_file():
            raise FileNotFoundError(
                "Bundled API workflow is missing: {}".format(WORKFLOW_PATH)
            )

        workflow = job_input.get("workflow")
        workflow_path = WORKFLOW_PATH
        if workflow is not None:
            if not isinstance(workflow, dict):
                raise ValueError(
                    "input.workflow must be a ComfyUI API workflow object."
                )
            temporary_workflow = Path(
                tempfile.mkdtemp(prefix="infinitetalk_workflow_")
            )
            workflow_path = temporary_workflow / "workflow.json"
            workflow_path.write_text(json.dumps(workflow), encoding="utf-8")

        temporary_input = Path(tempfile.mkdtemp(prefix="infinitetalk_input_"))
        audio_path, audio_size = _decode_media(
            job_input.get("audio"), "audio", temporary_input
        )
        image_path, image_size = _decode_media(
            job_input.get("image"), "image", temporary_input
        )
        if audio_size + image_size > MAX_MEDIA_BYTES:
            raise ValueError(
                "Decoded audio and image exceed the {} MiB request media limit. "
                "Use compressed audio and resize/compress the still image."
                .format(MAX_MEDIA_BYTES // (1024 * 1024))
            )

        chunk_seconds = job_input.get("chunk_seconds", pipeline.CHUNK_SECONDS)
        if (
            isinstance(chunk_seconds, bool)
            or not isinstance(chunk_seconds, (int, float))
            or not math.isfinite(chunk_seconds)
            or chunk_seconds <= 0
        ):
            raise ValueError("input.chunk_seconds must be a positive number.")
        prompt = job_input.get("prompt", "")
        if not isinstance(prompt, str):
            raise ValueError("input.prompt must be a string.")

        result = pipeline.run_pipeline(
            audio_path=audio_path,
            image_path=image_path,
            workflow_path=workflow_path,
            prompt_text=prompt,
            chunk_seconds=float(chunk_seconds),
            output_dir=temporary_input / "outputs",
        )
        video_path = Path(result["final_video"])
        if not video_path.is_file() or video_path.stat().st_size == 0:
            raise RuntimeError("The pipeline completed without producing an MP4.")

        job_id = str(job.get("id") or uuid.uuid4().hex)
        if os.environ.get("BUCKET_ENDPOINT_URL"):
            video_data = rp_upload.upload_image(job_id, str(video_path))
            video_type = "s3_url"
        else:
            video_size = video_path.stat().st_size
            if video_size > MAX_INLINE_VIDEO_BYTES:
                raise RuntimeError(
                    "The MP4 is {:.2f} MiB, too large for inline serverless output. "
                    "Configure BUCKET_ENDPOINT_URL, BUCKET_ACCESS_KEY_ID, and "
                    "BUCKET_SECRET_ACCESS_KEY to upload the result to S3."
                    .format(video_size / (1024 * 1024))
                )
            video_data = base64.b64encode(video_path.read_bytes()).decode("ascii")
            video_type = "base64"

        return {
            "video": {
                "filename": video_path.name,
                "type": video_type,
                "data": video_data,
            },
            "duration_seconds": round(pipeline.ffprobe_duration(audio_path), 3),
            "chunk_count": len(result["segments"]),
        }
    except Exception as exc:
        print(
            "InfiniteTalk serverless job failed: {}: {}".format(
                type(exc).__name__, exc
            )
        )
        traceback.print_exc()
        return {"error": "{}: {}".format(type(exc).__name__, exc)}
    finally:
        if temporary_input and temporary_input.exists():
            shutil.rmtree(temporary_input, ignore_errors=True)
        if temporary_workflow and temporary_workflow.exists():
            shutil.rmtree(temporary_workflow, ignore_errors=True)
