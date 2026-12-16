"use client";

// Leaflet touches `window` on import, so this module is only loaded in the browser
// (see SensorMap.tsx). Markers are vector circles: they render even if map tiles fail.
import "leaflet/dist/leaflet.css";

import L from "leaflet";
import { useEffect, useRef, useState } from "react";

export interface MapPoint {
  id: string;
  lat: number;
  lon: number;
  color: string;
  label: string; // class or severity shown in the popup header
  speed: number | null;
  cls: string | null;
  severity: string | null;
  cluster: number | null;
  excluded: boolean;
}

const TILE_URL = "https://tile.openstreetmap.org/{z}/{x}/{y}.png";
const ATTRIBUTION =
  '&copy; <a href="https://www.openstreetmap.org/copyright" target="_blank" rel="noreferrer">OpenStreetMap</a> contributors';

function escapeHtml(s: string): string {
  return s.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]!);
}

function popupHtml(p: MapPoint): string {
  const speed = p.speed === null ? "no reading" : `${p.speed.toFixed(1)} mph`;
  return `
    <div style="min-width:180px;font:12px/1.5 ui-sans-serif,system-ui,sans-serif">
      <div style="font-weight:600;font-size:13px;font-family:ui-monospace,monospace">Sensor ${escapeHtml(p.id)}</div>
      <div>Speed: <b>${escapeHtml(speed)}</b></div>
      <div>Class: ${escapeHtml(p.cls ?? "no reading")}</div>
      <div>Severity: ${escapeHtml(p.severity ?? "—")}</div>
      <div>Cluster: ${p.cluster ?? "—"}</div>
      ${p.excluded ? '<div style="color:#92400e">Low-quality sensor</div>' : ""}
      <button type="button" data-sensor="${escapeHtml(p.id)}"
        style="margin-top:6px;color:#1d4ed8;font-weight:500;background:none;border:0;padding:0;cursor:pointer">
        Open sensor forecast &rarr;
      </button>
    </div>`;
}

export default function SensorMapLeaflet({
  points,
  onOpenSensor,
}: {
  points: MapPoint[];
  onOpenSensor: (id: string) => void;
}) {
  const containerRef = useRef<HTMLDivElement>(null);
  const mapRef = useRef<L.Map | null>(null);
  const layerRef = useRef<L.LayerGroup | null>(null);
  const openRef = useRef(onOpenSensor);
  const [tilesFailed, setTilesFailed] = useState(false);

  useEffect(() => {
    openRef.current = onOpenSensor;
  }, [onOpenSensor]);

  // Create the map once per mount.
  useEffect(() => {
    if (!containerRef.current) return;
    const map = L.map(containerRef.current, {
      zoomControl: true,
      attributionControl: true,
      preferCanvas: false, // SVG markers: accessible and testable (207 points)
    }).setView([34.13, -118.36], 11);
    const tiles = L.tileLayer(TILE_URL, { maxZoom: 18, attribution: ATTRIBUTION });
    tiles.on("tileerror", () => setTilesFailed(true));
    tiles.addTo(map);
    layerRef.current = L.layerGroup().addTo(map);
    map.on("popupopen", (e: L.PopupEvent) => {
      const btn = e.popup.getElement()?.querySelector<HTMLButtonElement>("button[data-sensor]");
      btn?.addEventListener("click", () => openRef.current(btn.dataset.sensor!), { once: true });
    });
    mapRef.current = map;
    return () => {
      map.remove();
      mapRef.current = null;
      layerRef.current = null;
    };
  }, []);

  // Redraw markers when data or coloring changes.
  useEffect(() => {
    const map = mapRef.current;
    const layer = layerRef.current;
    if (!map || !layer) return;
    layer.clearLayers();
    for (const p of points) {
      L.circleMarker([p.lat, p.lon], {
        radius: 6,
        color: "#ffffff",
        weight: 1.5,
        fillColor: p.color,
        fillOpacity: 0.95,
        dashArray: p.excluded ? "2 2" : undefined,
      })
        .bindTooltip(`${p.id}: ${p.label}`, { direction: "top" })
        .bindPopup(popupHtml(p))
        .addTo(layer);
    }
    if (points.length && !map.getBounds().contains(L.latLngBounds(points.map((p) => [p.lat, p.lon])))) {
      map.fitBounds(L.latLngBounds(points.map((p) => [p.lat, p.lon])), { padding: [20, 20] });
    }
  }, [points]);

  return (
    <div className="relative">
      <div
        ref={containerRef}
        role="region"
        aria-label="Map of sensor locations colored by traffic state"
        className="h-[420px] w-full overflow-hidden rounded-lg border border-slate-200 bg-slate-100"
      />
      {tilesFailed && (
        <div
          role="status"
          className="pointer-events-none absolute right-3 top-3 z-[1000] max-w-[60%] rounded-md bg-white/95 px-3 py-1.5 text-xs text-slate-700 shadow"
        >
          Map tiles unavailable (offline?). Sensor positions are shown on a plain background.
        </div>
      )}
    </div>
  );
}
