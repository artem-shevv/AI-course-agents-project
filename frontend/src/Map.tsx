import { useEffect, useRef, useState } from "react";
import L from "leaflet";
import "leaflet/dist/leaflet.css";
import type { Place } from "./api";

const ROSTOV: L.LatLngTuple = [47.231, 39.711];

export function CityMap({ places, selected, onSelect }: {
  places: Place[]; selected: number | null; onSelect: (id: number) => void;
}) {
  const container = useRef<HTMLDivElement>(null);
  const map = useRef<L.Map | null>(null);
  const markers = useRef<L.LayerGroup | null>(null);
  const callback = useRef(onSelect);
  const positions = useRef("");
  const [tileError, setTileError] = useState(false);
  callback.current = onSelect;

  useEffect(() => {
    if (!container.current) return;
    const instance = L.map(container.current, { scrollWheelZoom: false, attributionControl: false }).setView(ROSTOV, 12);
    const tiles = L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", { maxZoom: 19 });
    tiles.on("tileerror", () => setTileError(true));
    tiles.on("tileload", () => setTileError(false));
    tiles.addTo(instance);
    map.current = instance;
    markers.current = L.layerGroup().addTo(instance);
    const observer = new ResizeObserver(() => instance.invalidateSize({ pan: false }));
    observer.observe(container.current);
    return () => { observer.disconnect(); instance.remove(); map.current = null; markers.current = null; positions.current = ""; };
  }, []);

  useEffect(() => {
    const instance = map.current;
    const group = markers.current;
    if (!instance || !group) return;
    group.clearLayers();
    const points = places.filter(place => Number.isFinite(place.lat) && Number.isFinite(place.lon));
    for (const [index, place] of points.entries()) {
      const title = place.name || place.brand || "Место без названия";
      const pin = L.marker([place.lat, place.lon], {
        title, alt: `Место ${index + 1}: ${title}`, zIndexOffset: selected === place.id ? 500 : 0,
        icon: L.divIcon({
          className: `map-pin ${selected === place.id ? "map-pin--selected" : ""}`,
          html: String(index + 1), iconSize: [29, 29], iconAnchor: [14, 14],
        }),
      });
      const tooltip = document.createElement("span");
      tooltip.textContent = title;
      pin.bindTooltip(tooltip, { direction: "top", offset: [0, -13] });
      pin.on("click", () => callback.current(place.id));
      group.addLayer(pin);
    }
    const ids = points.map(place => place.id).join(",");
    if (positions.current !== ids) {
      positions.current = ids;
      if (!points.length) instance.setView(ROSTOV, 12);
      else if (points.length === 1) instance.setView([points[0].lat, points[0].lon], 15);
      else instance.fitBounds(points.map(place => [place.lat, place.lon]), { padding: [32, 32], maxZoom: 15 });
    }
    const active = points.find(place => place.id === selected);
    if (active) instance.panInside([active.lat, active.lon], { padding: [30, 30] });
  }, [places, selected]);

  return <div className="map-frame">
    <div className="map" ref={container} aria-label="Интерактивная карта Ростова-на-Дону" />
    {tileError && <p className="map-offline">Подложка недоступна. Адреса и ссылки есть в карточках.</p>}
    <div className="map-credit">Карта: <a href="https://www.openstreetmap.org/copyright" target="_blank" rel="noreferrer">OpenStreetMap</a></div>
  </div>;
}
