"use client";

import { ChangeEvent, FormEvent, useEffect, useRef, useState } from "react";
import styles from "./ui.module.css";

type JobStatus = {
  status?: string;
  output?: {
    error?: string;
    video?: {
      filename?: string;
      type?: "base64" | "s3_url";
      data?: string;
    };
  };
};

const MAX_MEDIA_BYTES = 6 * 1024 * 1024;
const POLL_INTERVAL_MS = 12_000;
const CLIENT_TIMEOUT_MS = 4 * 60 * 60 * 1000;

function formatBytes(bytes: number): string {
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(0)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function delay(milliseconds: number): Promise<void> {
  return new Promise((resolve) => window.setTimeout(resolve, milliseconds));
}

async function readJson<T>(response: Response): Promise<T> {
  const payload = (await response.json()) as T & { error?: string };
  if (!response.ok) {
    throw new Error(payload.error || `Request failed (${response.status}).`);
  }
  return payload;
}

function base64ToObjectUrl(encoded: string): string {
  const binary = window.atob(encoded);
  const bytes = new Uint8Array(binary.length);
  for (let index = 0; index < binary.length; index += 1) {
    bytes[index] = binary.charCodeAt(index);
  }
  return URL.createObjectURL(new Blob([bytes], { type: "video/mp4" }));
}

export default function Home() {
  const [audio, setAudio] = useState<File | null>(null);
  const [image, setImage] = useState<File | null>(null);
  const [prompt, setPrompt] = useState("");
  const [chunkSeconds, setChunkSeconds] = useState(6);
  const [jobId, setJobId] = useState("");
  const [jobStatus, setJobStatus] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [videoUrl, setVideoUrl] = useState("");
  const [videoName, setVideoName] = useState("");
  const [config, setConfig] = useState<{
    configured: boolean;
    endpointId: string | null;
  } | null>(null);
  const videoUrlRef = useRef("");

  const combinedSize = (audio?.size ?? 0) + (image?.size ?? 0);
  const isTooLarge = combinedSize > MAX_MEDIA_BYTES;

  useEffect(() => {
    void fetch("/api/config")
      .then((response) => response.json())
      .then((result) => setConfig(result))
      .catch(() => setConfig({ configured: false, endpointId: null }));

    return () => {
      if (videoUrlRef.current.startsWith("blob:")) {
        URL.revokeObjectURL(videoUrlRef.current);
      }
    };
  }, []);

  function updateFile(
    event: ChangeEvent<HTMLInputElement>,
    setter: (file: File | null) => void
  ) {
    setter(event.target.files?.[0] ?? null);
    setError("");
    if (videoUrlRef.current.startsWith("blob:")) {
      URL.revokeObjectURL(videoUrlRef.current);
      videoUrlRef.current = "";
    }
    setVideoUrl("");
    setVideoName("");
  }

  function showVideo(url: string, filename: string) {
    if (videoUrlRef.current.startsWith("blob:")) {
      URL.revokeObjectURL(videoUrlRef.current);
    }
    videoUrlRef.current = url;
    setVideoUrl(url);
    setVideoName(filename || "infinitetalk_final.mp4");
  }

  async function submitJob(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setError("");
    setVideoUrl("");
    setVideoName("");

    if (!audio || !image) {
      setError("Choose both an audio file and a starting image.");
      return;
    }
    if (isTooLarge) {
      setError("Audio and image must be 6 MiB or smaller combined.");
      return;
    }

    setBusy(true);
    setJobId("");
    setJobStatus("SUBMITTING");

    try {
      const formData = new FormData();
      formData.set("audio", audio);
      formData.set("image", image);
      formData.set("prompt", prompt);
      formData.set("chunkSeconds", String(chunkSeconds));

      const submitted = await readJson<{ jobId: string; status: string }>(
        await fetch("/api/jobs", { method: "POST", body: formData })
      );
      setJobId(submitted.jobId);
      setJobStatus(submitted.status);

      const deadline = Date.now() + CLIENT_TIMEOUT_MS;
      while (Date.now() < deadline) {
        await delay(POLL_INTERVAL_MS);
        const status = await readJson<JobStatus>(
          await fetch(`/api/jobs/${encodeURIComponent(submitted.jobId)}`, {
            cache: "no-store",
          })
        );
        const state = status.status ?? "UNKNOWN";
        setJobStatus(state);

        if (state === "COMPLETED") {
          if (status.output?.error) {
            throw new Error(status.output.error);
          }
          const video = status.output?.video;
          if (!video?.data || !video.type) {
            throw new Error("RunPod completed the job but returned no video.");
          }
          showVideo(
            video.type === "base64"
              ? base64ToObjectUrl(video.data)
              : video.data,
            video.filename ?? "infinitetalk_final.mp4"
          );
          return;
        }

        if (["FAILED", "CANCELLED", "TIMED_OUT"].includes(state)) {
          throw new Error(`RunPod job ${state.toLowerCase()}. Check worker logs.`);
        }
      }

      throw new Error(
        "Stopped polling after four hours. The job may still be running; check its status in RunPod."
      );
    } catch (submitError) {
      setError(
        submitError instanceof Error
          ? submitError.message
          : "The request failed unexpectedly."
      );
    } finally {
      setBusy(false);
    }
  }

  const statusLabel = jobStatus.replaceAll("_", " ").toLowerCase();
  const finished = jobStatus === "COMPLETED" && Boolean(videoUrl);
  const failed =
    Boolean(error) ||
    ["FAILED", "CANCELLED", "TIMED_OUT"].includes(jobStatus);

  return (
    <main className={styles.shell}>
      <header className={styles.topbar}>
        <div className={styles.brand}>
          <span className={styles.brandMark} aria-hidden="true">◉</span>
          <span>InfiniteTalk Studio</span>
        </div>
        <div className={styles.localBadge}>
          <span className={styles.dot} />
          Local interface
        </div>
      </header>

      <section className={styles.hero}>
        <div>
          <p className={styles.eyebrow}>Audio-driven video generation</p>
          <h1 className={styles.title}>
            Give your image
            <br />
            a <span>voice.</span>
          </h1>
          <p className={styles.subtitle}>
            InfiniteTalk turns a still image and audio into a continuous
            performance. Your RunPod worker renders sequential chunks and
            preserves frame continuity between them.
          </p>
        </div>
        <div className={styles.workerCard}>
          <p className={styles.workerLabel}>RunPod endpoint</p>
          <p className={styles.workerName}>
            {config?.endpointId ?? "Checking local configuration"}
          </p>
          <p className={styles.workerDetail}>
            {config?.configured
              ? "API key configured on this server"
              : "Add your API key in infinitetalk-ui/.env.local"}
          </p>
        </div>
      </section>

      <div className={styles.grid}>
        <form className={`${styles.panel} ${styles.formPanel}`} onSubmit={submitJob}>
          <div className={styles.panelHeading}>
            <div>
              <h2>Set up your generation</h2>
              <p>Upload a source image and the audio to perform.</p>
            </div>
            <span className={styles.chip}>ONE JOB · CHUNKED RENDER</span>
          </div>

          <div className={styles.uploadGrid}>
            <label className={styles.uploadBox}>
              <input
                className={styles.fileInput}
                type="file"
                accept=".mp3,.wav,.m4a,.flac,.ogg,.aac,audio/*"
                onChange={(event) => updateFile(event, setAudio)}
                disabled={busy}
                aria-label="Choose audio file"
              />
              <span className={styles.uploadIcon} aria-hidden="true">♪</span>
              <span className={styles.uploadTitle}>Performance audio</span>
              <span className={styles.uploadHint}>MP3, WAV, M4A · up to 6 MiB total</span>
              {audio && (
                <span className={styles.fileName}>
                  {audio.name} · {formatBytes(audio.size)}
                </span>
              )}
            </label>

            <label className={styles.uploadBox}>
              <input
                className={styles.fileInput}
                type="file"
                accept=".png,.jpg,.jpeg,.webp,.bmp,image/*"
                onChange={(event) => updateFile(event, setImage)}
                disabled={busy}
                aria-label="Choose initial image"
              />
              <span className={styles.uploadIcon} aria-hidden="true">▧</span>
              <span className={styles.uploadTitle}>Starting image</span>
              <span className={styles.uploadHint}>PNG, JPG, WEBP · subject clearly visible</span>
              {image && (
                <span className={styles.fileName}>
                  {image.name} · {formatBytes(image.size)}
                </span>
              )}
            </label>
          </div>

          <label className={styles.field}>
            <span className={styles.fieldLabel}>
              Creative direction <small>Optional</small>
            </span>
            <textarea
              className={styles.textarea}
              value={prompt}
              onChange={(event) => setPrompt(event.target.value)}
              placeholder="Describe the performance, expression, or camera movement..."
              maxLength={2000}
              disabled={busy}
            />
          </label>

          <div className={styles.settingsRow}>
            <label className={styles.field}>
              <span className={styles.fieldLabel}>
                Audio chunk length <small>Shorter chunks use more generations</small>
              </span>
              <span className={styles.rangeRow}>
                <input
                  className={styles.range}
                  type="range"
                  min="2"
                  max="12"
                  step="1"
                  value={chunkSeconds}
                  onChange={(event) => setChunkSeconds(Number(event.target.value))}
                  disabled={busy}
                />
                <span className={styles.rangeValue}>{chunkSeconds}s</span>
              </span>
            </label>
            <div className={styles.field}>
              <span className={styles.fieldLabel}>Upload budget</span>
              <div className={styles.textInput} aria-live="polite">
                {formatBytes(combinedSize)} / 6 MiB
                {isTooLarge ? " · too large" : ""}
              </div>
            </div>
          </div>

          <div className={styles.submitRow}>
            <button
              className={styles.submitButton}
              type="submit"
              disabled={busy || !audio || !image || isTooLarge}
            >
              {busy ? "Rendering on RunPod…" : "Generate video"}
              {!busy && <span aria-hidden="true">↗</span>}
            </button>
            <span className={styles.submitNote}>
              Long audio can take several minutes. This page will track the job.
            </span>
          </div>
        </form>

        <aside className={`${styles.panel} ${styles.sidePanel}`}>
          <h2>Behind the render</h2>
          <ol className={styles.steps}>
            <li className={styles.step}>
              <span className={styles.stepNumber}>01</span>
              <div>
                <strong>Prepare the audio</strong>
                <p>The worker splits the track into manageable chunks.</p>
              </div>
            </li>
            <li className={styles.step}>
              <span className={styles.stepNumber}>02</span>
              <div>
                <strong>Render in sequence</strong>
                <p>Each ComfyUI pass starts from the previous chunk&apos;s last frame.</p>
              </div>
            </li>
            <li className={styles.step}>
              <span className={styles.stepNumber}>03</span>
              <div>
                <strong>Join and return</strong>
                <p>The worker stitches the segments and restores the original audio.</p>
              </div>
            </li>
          </ol>
          <hr className={styles.divider} />
          <div className={styles.limits}>
            <div className={styles.limitRow}>
              <span>Maximum input size</span>
              <strong>6 MiB</strong>
            </div>
            <div className={styles.limitRow}>
              <span>Chunk range</span>
              <strong>2–12 sec</strong>
            </div>
            <div className={styles.limitRow}>
              <span>API key</span>
              <strong>Server-side only</strong>
            </div>
          </div>
        </aside>

        {(busy || jobStatus || error) && (
          <section className={`${styles.panel} ${styles.statusPanel}`} aria-live="polite">
            <div className={styles.statusHead}>
              <div>
                <p className={styles.statusText}>
                  <span
                    className={
                      failed
                        ? styles.statusIndicatorError
                        : finished
                          ? styles.statusIndicatorDone
                          : styles.statusIndicator
                    }
                  />
                  {error
                    ? "Generation needs attention"
                    : finished
                      ? "Your video is ready"
                      : busy
                        ? "Working on your video"
                        : statusLabel}
                </p>
                {jobId && (
                  <p className={styles.statusMeta}>
                    Job {jobId} · {statusLabel}
                  </p>
                )}
              </div>
              {jobStatus && !busy && (
                <span className={styles.chip}>{jobStatus}</span>
              )}
            </div>
            {error && <p className={styles.error}>{error}</p>}
          </section>
        )}

        {videoUrl && (
          <section className={`${styles.panel} ${styles.resultPanel}`}>
            <div className={styles.panelHeading}>
              <div>
                <h2>Final render</h2>
                <p>Preview the MP4 or save it to your device.</p>
              </div>
              <span className={styles.chip}>MP4</span>
            </div>
            <video className={styles.video} src={videoUrl} controls playsInline />
            <div className={styles.resultActions}>
              <span className={styles.resultName}>{videoName}</span>
              <a className={styles.downloadLink} href={videoUrl} download={videoName}>
                Download video ↓
              </a>
            </div>
          </section>
        )}
      </div>

      <footer className={styles.footer}>
        <span>InfiniteTalk Studio · Localhost UI for your RunPod worker</span>
        <span>
          API key stays on this machine <code>· localhost:3001</code>
        </span>
      </footer>
    </main>
  );
}
