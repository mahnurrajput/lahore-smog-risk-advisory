"use client";

import { useEffect, useState } from "react";
import stations from "../data/stations.json";

const COLOURS = { Safe: "#2e8b57", Caution: "#c99700", Unhealthy: "#e0651a", Hazardous: "#a8201a" };

// All times are shown in Pakistan time, like the advisory text.
const pkt = (iso) =>
  new Date(iso).toLocaleString("en-GB", {
    timeZone: "Asia/Karachi",
    day: "numeric",
    month: "short",
    hour: "numeric",
    hour12: true,
  });

export default function Home() {
  const [stationId, setStationId] = useState(stations[0].station_id);
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const station = stations.find((s) => s.station_id === stationId);

  useEffect(() => {
    let current = true; // ignore the answer if another station was picked meanwhile
    setResult(null);
    setError("");
    fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ station_id: stationId }),
    })
      .then(async (response) => {
        const data = await response.json();
        if (!current) return;
        if (response.ok) setResult(data);
        else setError(data.error || "Request failed");
      })
      .catch(() => current && setError("Request failed"));
    return () => {
      current = false;
    };
  }, [stationId]);

  return (
    <main>
      <h1>Lahore Smog Risk Advisory</h1>
      <p className="muted">PM2.5 risk for the 15 hours after a station&apos;s latest stored reading.</p>

      <label htmlFor="station">Station</label>
      <select id="station" value={stationId} onChange={(e) => setStationId(Number(e.target.value))}>
        {stations.map((s) => (
          <option key={s.station_id} value={s.station_id}>
            {s.name}
          </option>
        ))}
      </select>

      <p className="asof">
        Data as of <strong>{pkt(station.timestamp)} (Pakistan time)</strong>, PM2.5{" "}
        {Math.round(station.features.pm25)} µg/m³. This is a stored snapshot, not a live reading.
      </p>

      {error && <p className="error">{error}</p>}
      {!result && !error && <p className="muted">Loading…</p>}

      {result && (
        <>
          <div className="cards">
            {result.forecasts.map((f) => (
              <section key={f.window} className="card" style={{ background: COLOURS[f.risk_category] }}>
                <span>{f.window}</span>
                <h2>{f.risk_category}</h2>
                <small>
                  {pkt(f.start)} to {pkt(f.end)}
                </small>
                <small>confidence {Math.round(f.confidence * 100)}%</small>
              </section>
            ))}
          </div>
          <p className="advisory">{result.advisory}</p>
          <p className="muted">
            Model version {result.model_version}, test macro-F1{" "}
            {result.model.metrics?.avg_macro_f1?.toFixed(3) ?? "n/a"}.
          </p>
        </>
      )}
      <p className="muted">Data: OpenAQ. Weather data by Open-Meteo.com (CC BY 4.0).</p>
    </main>
  );
}
