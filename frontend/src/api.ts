export type PlaceMatch = "name" | "description" | "tags" | "cuisine" | "semantic";

export type Place = {
  id: number; osm_type: string; osm_id: number; kind: string; name: string | null; brand: string | null;
  street: string | null; housenumber: string | null; cuisine: string | null; description: string | null;
  opening_hours: string | null; lat: number; lon: number; distance_m?: number | null;
  match?: PlaceMatch; matches?: PlaceMatch[]; semantic?: boolean;
};
export type Step = { id: number; tool: string; label: string; status?: "ok" | "error"; detail?: string };
export type Turn = { id: string; question: string; answer: string; places: Place[]; steps: Step[] };
export type Conversation = { id: string; title: string };
export type CatalogStatus = { catalog: "indexing" | "ready" | "failed"; agent: boolean; indexed_count?: number };
export type AppEvent =
  | { type: "status"; data: { label: string } }
  | { type: "tool_start" | "tool_end"; data: Step }
  | { type: "places"; data: { places: Place[] } }
  | { type: "final"; data: { turn: Turn } }
  | { type: "error"; data: { message: string; code: string } };

export class HttpError extends Error {
  constructor(public readonly status: number, message: string) { super(message); }
}
async function checked(response: Response): Promise<Response> {
  if (response.ok) return response;
  const error = await response.json().catch(() => null);
  const message = typeof error?.detail === "string" ? error.detail : "Не удалось выполнить запрос.";
  throw new HttpError(response.status, message);
}
export async function api<T>(path: string, method = "GET", data?: object): Promise<T> {
  return (await checked(await fetch("/api" + path, {
    method,
    headers: data ? { "Content-Type": "application/json" } : undefined,
    body: data ? JSON.stringify(data) : undefined,
  }))).json();
}
export async function ask(
  conversation: string, question: string, selected: number | null, signal: AbortSignal,
  onEvent: (event: AppEvent) => void,
) {
  const response = await checked(await fetch(`/api/conversations/${conversation}/ask`, {
    method: "POST",
    headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
    body: JSON.stringify({ question, selected_place: selected }),
    signal,
  }));
  if (!response.body || !response.headers.get("content-type")?.includes("text/event-stream")) {
    throw new Error("Сервер не открыл поток событий.");
  }
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let terminal = false;
  let closed = false;

  function dispatch(frame: string) {
    let type = "";
    const data: string[] = [];
    for (const line of frame.split(/\r?\n/)) {
      if (line.startsWith("event:")) type = line.slice(6).trim();
      if (line.startsWith("data:")) data.push(line.slice(5).replace(/^ /, ""));
    }
    if (!type || !data.length) return;
    if (type === "final" || type === "error") terminal = true;
    onEvent({ type, data: JSON.parse(data.join("\n")) } as AppEvent);
  }

  try {
    for (;;) {
      const { value, done } = await reader.read();
      buffer += decoder.decode(value, { stream: !done });
      for (;;) {
        const separator = /\r?\n\r?\n/.exec(buffer);
        if (!separator) break;
        dispatch(buffer.slice(0, separator.index));
        buffer = buffer.slice(separator.index + separator[0].length);
      }
      if (done) {
        closed = true;
        break;
      }
    }
  } finally {
    if (!closed) await reader.cancel().catch(() => {});
    reader.releaseLock();
  }
  if (!terminal) throw new Error("Связь с агентом оборвалась. Откройте историю, чтобы проверить ответ.");
}

export function messageOf(error: unknown) {
  return error instanceof Error ? error.message : "Не удалось выполнить запрос.";
}
