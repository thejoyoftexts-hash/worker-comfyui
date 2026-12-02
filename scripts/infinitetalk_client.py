"""Submit one complete audio/image InfiniteTalk job to a RunPod endpoint."""

import argparse
import base64
import json
import sys
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen


def request_json(url, api_key, payload=None):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    request = Request(
        url,
        data=data,
        headers={
            "Authorization": "Bearer " + api_key,
            "Content-Type": "application/json",
        },
        method="GET" if data is None else "POST",
    )
    try:
        with urlopen(request, timeout=120) as response:
            return json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError("RunPod HTTP {}: {}".format(exc.code, body)) from exc
    except URLError as exc:
        raise RuntimeError("Could not reach RunPod: {}".format(exc)) from exc


def encode_file(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError("Input file not found: {}".format(path))
    return {
        "name": path.name,
        "data": base64.b64encode(path.read_bytes()).decode("ascii"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint-id", required=True)
    parser.add_argument("--api-key", required=True)
    parser.add_argument("--audio", required=True, help="Local audio path (prefer MP3 for smaller uploads)")
    parser.add_argument("--image", required=True, help="Local initial still image")
    parser.add_argument("--prompt", default="")
    parser.add_argument("--chunk-seconds", type=float, default=6)
    parser.add_argument("--workflow", help="Optional API workflow JSON override")
    parser.add_argument("--output", default="infinitetalk_final.mp4")
    parser.add_argument("--poll-seconds", type=int, default=15)
    parser.add_argument("--timeout-seconds", type=int, default=4 * 60 * 60)
    args = parser.parse_args()

    endpoint = "https://api.runpod.ai/v2/{}".format(
        quote(args.endpoint_id, safe="")
    )
    job_input = {
        "audio": encode_file(args.audio),
        "image": encode_file(args.image),
        "prompt": args.prompt,
        "chunk_seconds": args.chunk_seconds,
    }
    if args.workflow:
        with Path(args.workflow).open("r", encoding="utf-8-sig") as file:
            job_input["workflow"] = json.load(file)

    job = request_json(
        endpoint + "/run",
        args.api_key,
        {"input": job_input},
    )
    job_id = job.get("id")
    if not job_id:
        raise RuntimeError("RunPod did not return a job ID: {}".format(job))
    print("Submitted RunPod job: {}".format(job_id))

    deadline = time.time() + args.timeout_seconds
    while time.time() < deadline:
        status = request_json(
            endpoint + "/status/" + quote(job_id, safe=""),
            args.api_key,
        )
        state = status.get("status")
        print("Job status: {}".format(state))
        if state == "COMPLETED":
            output = status.get("output") or {}
            if output.get("error"):
                raise RuntimeError(output["error"])
            video = output.get("video") or {}
            data = video.get("data")
            if not data:
                raise RuntimeError("Completed job has no video in output: {}".format(output))
            if video.get("type") == "s3_url":
                with urlopen(data, timeout=300) as response:
                    video_bytes = response.read()
            elif video.get("type") == "base64":
                video_bytes = base64.b64decode(data, validate=True)
            else:
                raise RuntimeError("Unsupported video output type: {}".format(video.get("type")))
            output_path = Path(args.output)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_bytes(video_bytes)
            print("Saved video to {}".format(output_path.resolve()))
            return
        if state in {"FAILED", "CANCELLED", "TIMED_OUT"}:
            raise RuntimeError("RunPod job {}: {}".format(state, status))
        time.sleep(max(1, args.poll_seconds))

    raise TimeoutError(
        "Stopped polling after {} seconds. Job {} may still be running; "
        "check it with the RunPod /status endpoint.".format(args.timeout_seconds, job_id)
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("{}: {}".format(type(exc).__name__, exc), file=sys.stderr)
        sys.exit(1)
