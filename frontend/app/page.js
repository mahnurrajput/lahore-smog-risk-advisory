"use client";

import { useEffect, useState } from "react";
import stations from "../data/stations.json";

// Same limits and wording as configs/risk_thresholds.yaml
const LEVELS = {
  Safe: { colour: "#2e8b57", icon: "😊", range: "0 – 35", text: "Fine for outdoor activity." },
  Caution: { colour: "#b58900", icon: "🙂", range: "36 – 55", text: "Sensitive people should reduce long outdoor activity." },
  Unhealthy: { colour: "#d9641e", icon: "😷", range: "56 – 125", text: "Limit time and exercise outdoors." },
  Hazardous: { colour: "#a8201a", icon: "🚨", range: "126 and above", text: "Stay indoors." },
};
const WINDOWS = ["Next 5 hours", "5 to 10 hours later", "10 to 15 hours later"];

// All times are shown in Pakistan time, like the advisory text.
const format = (iso, options) => new Date(iso).toLocaleString("en-GB", { timeZone: "Asia/Karachi", ...options });
const dateTime = (iso) => format(iso, { day: "numeric", month: "long", hour: "numeric", hour12: true });
const hour = (iso) => format(iso, { hour: "numeric", hour12: true });

function levelOf(pm25) {
  const value = Math.floor(pm25 * 10) / 10; // the same truncation as the labels
  if (value <= 35.4) return "Safe";
  if (value <= 55.4) return "Caution";
  if (value <= 125.4) return "Unhealthy";
  return "Hazardous";
}

export default function Home() {
  const [stationId, setStationId] = useState(stations[0].station_id);
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const station = stations.find((s) => s.station_id === stationId);
  const now = LEVELS[levelOf(station.features.pm25)];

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
    <>
      <header>
        <div className="wrap">
          <h1>🌫️ Lahore Smog Risk Advisory</h1>
          <p>
            How bad will the smog be near you? This app predicts the air pollution risk around Lahore
            monitoring stations for the <strong>next 15 hours</strong> and tells you, in plain words,
            whether it is a good time to be outside.
          </p>
        </div>
      </header>

      <main className="wrap">
        <section className="panel steps">
          <div>
            <b>1. Pick a place</b>
            <span>Choose the monitoring station nearest to you.</span>
          </div>
          <div>
            <b>2. See the forecast</b>
            <span>Three 5-hour blocks, each with a risk level.</span>
          </div>
          <div>
            <b>3. Plan your day</b>
            <span>Follow the advice, especially for children and older people.</span>
          </div>
        </section>

        <section className="panel">
          <label htmlFor="station">📍 Choose your area</label>
          <select id="station" value={stationId} onChange={(e) => setStationId(Number(e.target.value))}>
            {stations.map((s) => (
              <option key={s.station_id} value={s.station_id}>
                {s.name}
              </option>
            ))}
          </select>
          <div className="reading">
            <div className="value" style={{ color: now.colour }}>
              {Math.round(station.features.pm25)}
              <small> µg/m³ PM2.5</small>
            </div>
            <div>
              Last reading: <strong>{dateTime(station.timestamp)}</strong> (Pakistan time)
              <br />
              <span className="muted">A stored reading used for this demo, not the air right now.</span>
            </div>
          </div>
        </section>

        <h2>Forecast after that reading</h2>
        {error && <p className="error">{error}</p>}
        {!result && !error && <p className="muted">Calculating the forecast…</p>}

        {result && (
          <>
            <div className="cards">
              {result.forecasts.map((f, i) => {
                const level = LEVELS[f.risk_category];
                return (
                  <article key={f.window} className="card" style={{ background: level.colour }}>
                    <span className="when">{WINDOWS[i]}</span>
                    <span className="icon">{level.icon}</span>
                    <h3>{f.risk_category}</h3>
                    <p>{level.text}</p>
                    <small>
                      {hour(f.start)} – {hour(f.end)} · model certainty {Math.round(f.confidence * 100)}%
                    </small>
                  </article>
                );
              })}
            </div>
            <p className="advisory">💬 {result.advisory}</p>
          </>
        )}

        <h2>What do the levels mean?</h2>
        <section className="panel">
          <p className="muted">
            PM2.5 is very fine dust and smoke that can go deep into the lungs. The levels follow the US EPA
            limits, in µg/m³.
          </p>
          {Object.entries(LEVELS).map(([name, level]) => (
            <div className="legend" key={name}>
              <span className="dot" style={{ background: level.colour }} />
              <b>{name}</b>
              <span className="muted">{level.range}</span>
              <span>{level.text}</span>
            </div>
          ))}
        </section>

        <footer className="muted">
          {result && (
            <p>
              Prediction by model version {result.model_version} (test macro-F1{" "}
              {result.model.metrics?.avg_macro_f1?.toFixed(3) ?? "n/a"}). It can be wrong.
            </p>
          )}
          <p>A student MLOps project. Not medical advice.</p>
          <p>Data: OpenAQ. Weather data by Open-Meteo.com (CC BY 4.0).</p>
        </footer>
      </main>
    </>
  );
}
