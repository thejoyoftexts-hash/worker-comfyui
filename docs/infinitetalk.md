# InfiniteTalk audio-to-video jobs

This fork adds a single-job InfiniteTalk path alongside the stock image
workflow. Submit one audio file and one initial image; the worker splits the
audio into chunks, carries the last frame forward between chunks, and returns
the final MP4 with the original audio.

## Request

The worker uses the bundled API workflow unless `input.workflow` is supplied.
Audio and image data must be base64-encoded and include their filename:

```json
{
  "input": {
    "audio": {"name": "song.mp3", "data": "<base64>"},
    "image": {"name": "initial.png", "data": "<base64>"},
    "prompt": "Describe the desired performance and camera movement.",
    "chunk_seconds": 6
  }
}
```

`input.workflow` may optionally contain a ComfyUI API-format workflow object.
The bundled workflow is
[`test_resources/workflows/infinitetalk_api.json`](../test_resources/workflows/infinitetalk_api.json).
The handler accepts up to 6 MiB of decoded audio and image combined. Use
compressed audio and a reasonably sized still image.

Call the endpoint asynchronously using `/run` and poll `/status/{job_id}`. A
full video can take much longer than the default endpoint timeout; set the
execution timeout to cover the expected generation time plus cold startup and
queue time.

## Models

Attach a RunPod Network Volume. `src/extra_model_paths.yaml` maps these folders:

```text
/runpod-volume/models/unet/wan2.1_i2v_480p_14B_fp16.safetensors
/runpod-volume/models/unet/Wan2_1-InfiniteTalk-Multi_fp16.safetensors
/runpod-volume/models/vae/Wan2_1_VAE_bf16.safetensors
/runpod-volume/models/clip/umt5-xxl-enc-bf16.safetensors
/runpod-volume/models/clip_vision/clip_vision_h.safetensors
/runpod-volume/models/loras/lightx2v_I2V_14B_480p_cfg_step_distill_rank64_bf16.safetensors
```

The Wav2Vec2 loader may download its selected Tencent
`chinese-wav2vec2-base` model on first use; a newly started worker may need to
download it again unless it is cached on the attached volume.

## Output

The result contains `output.video` with `filename`, `type`, and `data`.
`type` is `s3_url` when `BUCKET_ENDPOINT_URL`, `BUCKET_ACCESS_KEY_ID`, and
`BUCKET_SECRET_ACCESS_KEY` are configured. Otherwise the worker returns base64
only when the MP4 is at most 7 MiB; larger videos require S3 output.

The client at [`scripts/infinitetalk_client.py`](../scripts/infinitetalk_client.py)
submits a job, polls for completion, and saves the MP4:

```bash
python scripts/infinitetalk_client.py \
  --endpoint-id YOUR_ENDPOINT_ID \
  --api-key YOUR_RUNPOD_API_KEY \
  --audio /path/to/song.mp3 \
  --image /path/to/initial.png \
  --output infinitetalk_final.mp4
```
