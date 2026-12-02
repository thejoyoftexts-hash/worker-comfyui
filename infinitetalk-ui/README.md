# InfiniteTalk local UI

This Next.js app submits audio/image jobs to the RunPod Serverless endpoint and
polls until the MP4 is ready. The RunPod API key stays in the server-side
environment and is never sent to browser JavaScript.

## Run locally

1. Copy `.env.example` to `.env.local`.
2. Set `RUNPOD_API_KEY` in `.env.local`. The endpoint ID is prefilled; update it
   if you use a different endpoint.
3. From this directory, run:

   ```powershell
   npm.cmd run dev
   ```

4. Open [http://localhost:3001](http://localhost:3001).
5. Upload an audio file and starting image, enter a prompt if desired, then
   submit. The combined decoded audio and image size must not exceed 6 MiB.

`RUNPOD_EXECUTION_TIMEOUT_MS` defaults to four hours and is sent as the job's
RunPod execution timeout. Configure the endpoint and its Network Volume as
described in `../docs/infinitetalk.md`.

The terminal running `npm.cmd run dev` logs when a job is submitted, accepted,
and polled. Use the job ID shown in the UI to find the worker's generation logs
in the RunPod endpoint's worker logs.

The development server binds to localhost by default. Do not expose it to a
public network without adding authentication and request protections.
