// Server side only: the browser never calls the Flask API directly, so the API needs no CORS.
import stations from "../../../data/stations.json";

const API_URL = process.env.API_URL || "http://localhost:5000";

export async function POST(request) {
  const body = await request.json().catch(() => ({}));
  const station = stations.find((s) => s.station_id === body.station_id);
  if (!station) return Response.json({ error: "unknown station" }, { status: 400 });

  try {
    const [prediction, info] = await Promise.all([
      fetch(`${API_URL}/predict`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          station_id: station.station_id,
          timestamp: station.timestamp,
          features: station.features,
        }),
        cache: "no-store",
      }),
      fetch(`${API_URL}/model-info`, { cache: "no-store" }),
    ]);
    const data = await prediction.json();
    if (!prediction.ok) return Response.json(data, { status: prediction.status });
    return Response.json({ ...data, model: await info.json() });
  } catch {
    return Response.json({ error: "The prediction API is not reachable." }, { status: 502 });
  }
}
