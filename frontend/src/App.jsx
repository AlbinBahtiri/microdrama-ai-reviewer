import { useEffect, useRef, useState } from "react";

const tc = (s) => `${Math.floor(s / 60)}:${(s % 60).toFixed(1).padStart(4, "0")}`;

export default function App() {
  const [id, setId] = useState(null);
  const [state, setState] = useState(null);
  const [active, setActive] = useState(null);
  const [error, setError] = useState("");
  const video = useRef(null);

  async function upload(file) {
    setError(""); setState({ status: "running", progress: 0, message: "Uploading", issues: [] });
    const fd = new FormData(); fd.append("file", file);
    const r = await fetch("/api/episodes", { method: "POST", body: fd });
    if (!r.ok) return setError("Upload failed. Try an MP4 file.");
    setId((await r.json()).id);
  }

  useEffect(() => {
    if (!id) return;
    const timer = setInterval(async () => {
      const s = await (await fetch(`/api/episodes/${id}`)).json();
      setState(s);
      if (s.status !== "running") clearInterval(timer);
    }, 1500);
    return () => clearInterval(timer);
  }, [id]);

  const jump = (i, k) => { setActive(k); video.current.currentTime = i.t; video.current.play(); };
  const issues = state?.issues ?? [];

  return (
    <main>
      <header><h1>Episode reviewer</h1>
        <label className="btn">Upload episode<input type="file" accept="video/*" hidden onChange={(e) => e.target.files[0] && upload(e.target.files[0])} /></label>
      </header>
      {error && <p className="err">{error}</p>}
      {!id && <p className="empty">Upload a vertical episode to get timecoded review notes.</p>}
      {id && (
        <section className="grid">
          <video ref={video} src={`/api/episodes/${id}/video`} controls playsInline />
          <div className="list">
            {state?.status === "running" && (<div><p>{state.message}</p><progress value={state.progress} max="1" /></div>)}
            {state?.status === "error" && <p className="err">Review failed: {state.message}</p>}
            {state?.status === "done" && <p>{issues.length} issues found</p>}
            <ul>
              {issues.map((i, k) => (
                <li key={k} className={`${i.severity} ${active === k ? "on" : ""}`} onClick={() => jump(i, k)}>
                  <b>{tc(i.t)}</b> <span className="tag">{i.category}</span> <span className="sev">{i.severity}</span>
                  <div>{i.description}</div>
                </li>
              ))}
            </ul>
          </div>
        </section>
      )}
    </main>
  );
}
