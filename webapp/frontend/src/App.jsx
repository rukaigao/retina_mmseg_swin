import React, { useMemo, useState } from "react";
import { uploadCases, updateThreshold } from "./api.js";

function DiceRow({ dice }) {
  const keys = ["AVA", "PNV", "ONH", "edges", "retina"];
  return (
    <div className="dice">
      {keys.map((k) => (
        <div key={k} className="diceItem">
          <div className="diceKey">{k}</div>
          <div className="diceVal">
            {dice?.[k] === undefined ? "N/A" : dice[k].toFixed(4)}
          </div>
        </div>
      ))}
    </div>
  );
}

export default function App() {
  const [threshold, setThreshold] = useState(0.5);
  const [busy, setBusy] = useState(false);
  const [cases, setCases] = useState([]); // list of results objects
  const [err, setErr] = useState("");

  // Folder upload: input files include relative paths in .webkitRelativePath
  const onPickFolders = async (e) => {
    setErr("");
    const files = Array.from(e.target.files || []);
    if (!files.length) return;

    setBusy(true);
    try {
      const data = await uploadCases(files, threshold);
      setCases(data.results);
    } catch (ex) {
      setErr(String(ex));
    } finally {
      setBusy(false);
    }
  };

  const onThresholdChange = async (v) => {
    const t = Math.max(0.1, Math.min(1.0, v));
    setThreshold(t);

    // update every case without rerunning model
    if (!cases.length) return;

    setBusy(true);
    setErr("");
    try {
      const updated = [];
      for (const c of cases) {
        const res = await updateThreshold(c.case_id, t);
        updated.push({ ...c, ...res }); // merge
      }
      setCases(updated);
    } catch (ex) {
      setErr(String(ex));
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="page">
      <header className="header">
        <div>
          <h1>Retina Segmentation</h1>
          <p className="sub">
            Upload case folders (each folder contains raw.* + optional GT masks AVA/PNV/retina/edges/ONH).
          </p>
        </div>

        <div className="controls">
          <label className="fileBtn">
            Upload folders
            <input
              type="file"
              webkitdirectory="true"
              directory="true"
              multiple
              onChange={onPickFolders}
              style={{ display: "none" }}
            />
          </label>

          <div className="sliderWrap">
            <div className="sliderLabel">Threshold: {threshold.toFixed(2)}</div>
            <input
              type="range"
              min="0.1"
              max="1.0"
              step="0.01"
              value={threshold}
              onChange={(e) => onThresholdChange(parseFloat(e.target.value))}
            />
          </div>
        </div>
      </header>

      {err ? <div className="error">{err}</div> : null}
      {busy ? <div className="busy">Working…</div> : null}

      <div className="grid">
        {cases.map((c) => {
            const overlayUrl = c.overlay_url;
            const zipUrl = c.zip_url;

          return (
            <div key={c.case_id} className="card">
              <div className="cardHead">
                <div className="caseName">{c.case_name}</div>
                <div className="caseId">ID: {c.case_id}</div>
              </div>

              <img className="overlay" src={overlayUrl} alt="overlay" />

              <DiceRow dice={c.dice} />

              <div className="btnRow">
                <a className="btn" href={zipUrl} target="_blank" rel="noreferrer">
                  Download ZIP
                </a>

                {["AVA", "PNV", "ONH", "edges", "retina"].map((k) => (
                  <a
                    key={k}
                    className="btn ghost"
                    href={c.mask_urls[k]}
                    target="_blank"
                    rel="noreferrer"
                  >
                    {k}.png
                  </a>
                ))}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
