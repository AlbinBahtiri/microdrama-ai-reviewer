
import { useEffect, useRef, useState } from "react";

const API_URL = (import.meta.env.VITE_API_URL || "").replace(/\/$/, "");

const tc = (s) =>
  `${Math.floor(s / 60)}:${(s % 60).toFixed(1).padStart(4, "0")}`;

export default function App() {
  const [id, setId] = useState(null);
  const [state, setState] = useState(null);
  const [active, setActive] = useState(null);
  const [error, setError] = useState("");
  const [uploading, setUploading] = useState(false);

  const video = useRef(null);

  async function upload(file) {
    if (!file) return;

    setError("");
    setId(null);
    setActive(null);
    setUploading(true);

    setState({
      status: "running",
      progress: 0,
      message: "Uploading video...",
      issues: [],
    });

    try {
      const fd = new FormData();
      fd.append("file", file);

      const response = await fetch(`${API_URL}/api/episodes`, {
        method: "POST",
        body: fd,
      });

      if (!response.ok) {
        throw new Error(
          `Upload failed (${response.status}). Please try another video.`
        );
      }

      const data = await response.json();

      if (!data.id) {
        throw new Error("Backend did not return an episode ID.");
      }

      setId(data.id);
    } catch (err) {
      setError(err.message || "Something went wrong during upload.");
      setState(null);
    } finally {
      setUploading(false);
    }
  }

  useEffect(() => {
    if (!id) return;

    let cancelled = false;
    let timer;

    async function checkStatus() {
      try {
        const response = await fetch(`${API_URL}/api/episodes/${id}`);

        if (!response.ok) {
          throw new Error("Could not retrieve episode status.");
        }

        const data = await response.json();

        if (cancelled) return;

        setState(data);

        if (data.status !== "running") {
          clearInterval(timer);
        }
      } catch (err) {
        if (!cancelled) {
          setError(err.message || "Failed to check review progress.");
          clearInterval(timer);
        }
      }
    }

    checkStatus();
    timer = setInterval(checkStatus, 2000);

    return () => {
      cancelled = true;
      clearInterval(timer);
    };
  }, [id]);

  const jump = (issue, index) => {
    setActive(index);

    if (video.current) {
      video.current.currentTime = issue.t;
      video.current.play().catch(() => {});
    }
  };

  const issues = state?.issues ?? [];

  const videoUrl = id
    ? `${API_URL}/api/episodes/${id}/video`
    : "";

  return (
    <main>
      <header>
        <h1>Episode Reviewer</h1>

        <label className="btn">
          {uploading ? "Uploading..." : "Upload Episode"}

          <input
            type="file"
            accept="video/mp4,video/*"
            hidden
            disabled={uploading}
            onChange={(e) => {
              const file = e.target.files?.[0];
              if (file) upload(file);
              e.target.value = "";
            }}
          />
        </label>
      </header>

      {error && <p className="err">{error}</p>}

      {!id && !state && (
        <p className="empty">
          Upload a vertical episode to get AI-powered,
          timecoded review notes.
        </p>
      )}

      {state?.status === "running" && (
        <div>
          <p>{state.message}</p>
          <progress
            value={state.progress || 0}
            max="1"
          />
          <span>
            {Math.round((state.progress || 0) * 100)}%
          </span>
        </div>
      )}

      {id && (
        <section className="grid">
          <video
            ref={video}
            src={videoUrl}
            controls
            playsInline
          />

          <div className="list">
            {state?.status === "done" && state.summary && (
              <div className="summary">
                <h2>Episode summary</h2>
                <p>{state.summary}</p>
              </div>
            )}

            {state?.status === "done" && (
              <p>
                {issues.length} issues found
                {state.stats?.seconds
                  ? ` · reviewed in ${Math.round(state.stats.seconds)} s`
                  : ""}
              </p>
            )}

            {state?.status === "error" && (
              <p className="err">
                Review failed: {state.message}
              </p>
            )}

            <ul>
              {issues.map((issue, index) => (
                <li
                  key={index}
                  className={`${issue.severity} ${
                    active === index ? "on" : ""
                  }`}
                  onClick={() => jump(issue, index)}
                >
                  <b>
                    {tc(issue.t)}
                    {issue.end > issue.t + 1 ? `–${tc(issue.end)}` : ""}
                  </b>{" "}
                  <span className="tag">
                    {issue.category}
                  </span>{" "}
                  <span className="sev">
                    {issue.severity}
                  </span>

                  <div>{issue.description}</div>
                </li>
              ))}
            </ul>
          </div>
        </section>
      )}
    </main>
  );
}