import { useEffect, useRef, useState, type FormEvent, type KeyboardEvent } from "react";
import { ArrowUp, Check, ChevronDown, Compass, ExternalLink, History, LoaderCircle, LogOut, MapPin, MessageCircle, Plus, Search, Square, Trash2, Utensils } from "lucide-react";
import { api, ask, HttpError, messageOf, type AppEvent, type CatalogStatus, type Conversation, type Place, type PlaceMatch, type Step, type Turn } from "./api";
import { CityMap } from "./Map";

const EMPTY: Place[] = [];
const EXAMPLES = [
  { icon: Utensils, title: "Пельмени", question: "пельмени" },
  { icon: Search, title: "Хинкали и хачапури", question: "Где поискать хинкали и хачапури?" },
  { icon: MapPin, title: "Аптека рядом", question: "Какая аптека ближе всего к Белорусской, 44?" },
];
const KINDS: Record<string, string> = {
  restaurant: "Ресторан", cafe: "Кафе", fast_food: "Быстрое питание", pharmacy: "Аптека",
  supermarket: "Супермаркет", convenience: "Магазин", outpost: "Пункт выдачи", bank: "Банк",
  school: "Школа", kindergarten: "Детский сад", playground: "Площадка", park: "Парк", fuel: "АЗС",
};
const MATCH: Record<PlaceMatch, string> = {
  name: "По названию или бренду", description: "По описанию", cuisine: "По тегу кухни",
  semantic: "Векторное совпадение", tags: "Текстовое совпадение",
};
const placeTitle = (place: Place) => place.name || place.brand || KINDS[place.kind] || "Место без названия";

function Brand() {
  return <div className="brand"><span className="brand-icon"><Compass size={23} /></span>Донской компас</div>;
}

function Auth({ onLogin }: { onLogin: (username: string) => void }) {
  const [register, setRegister] = useState(false);
  const [error, setError] = useState("");
  const [pending, setPending] = useState<"form" | "demo" | null>(null);
  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const fields = new FormData(event.currentTarget);
    setPending("form");
    setError("");
    try {
      const user = await api<{ username: string }>(register ? "/register" : "/login", "POST", {
        username: fields.get("username"), password: fields.get("password"),
      });
      onLogin(user.username);
    } catch (reason) { setError(messageOf(reason)); }
    finally { setPending(null); }
  }
  async function quickLogin() {
    setPending("demo");
    setError("");
    try { onLogin((await api<{ username: string }>("/demo-login", "POST")).username); }
    catch (reason) { setError(messageOf(reason)); }
    finally { setPending(null); }
  }
  return <div className="auth-page">
    <header className="top"><Brand /><span className="top-city"><MapPin size={16} /> Ростов-на-Дону</span></header>
    <main className="auth-layout">
      <section className="auth-intro">
        <MapPin size={22} />
        <h1>Найдите своё место<br />в Ростове.</h1>
        <p>Помните блюдо, но не название заведения? Опишите, что ищете, и посмотрите варианты на карте.</p>
        <div className="auth-map"><CityMap places={EMPTY} selected={null} onSelect={() => {}} /></div>
      </section>
      <section className="auth-card">
        <h2>{register ? "Создать аккаунт" : "Войти в компас"}</h2>
        <p>Диалоги и найденные места сохраняются в вашем аккаунте.</p>
        <form onSubmit={submit}>
          <label>Логин<input name="username" autoComplete="username" required maxLength={32} placeholder="Ваш логин" /></label>
          <label>Пароль<input name="password" type="password" autoComplete={register ? "new-password" : "current-password"}
            required minLength={register ? 10 : undefined} maxLength={128}
            placeholder={register ? "Не менее 10 символов" : "Ваш пароль"} /></label>
          {error && <div className="notice" role="alert">{error}</div>}
          <button type="submit" className="primary" disabled={pending !== null}>{pending === "form" ? "Подождите…" : register ? "Создать аккаунт" : "Войти"}</button>
          {!register && <button type="button" className="quick-login" disabled={pending !== null}
            onClick={() => void quickLogin()}>{pending === "demo" ? "Открываем…" : "Быстрый вход"}</button>}
        </form>
        <button type="button" className="text-button" disabled={pending !== null} onClick={() => { setRegister(!register); setError(""); }}>
          {register ? "Уже есть аккаунт? Войти" : "Впервые здесь? Создать аккаунт"}
        </button>
      </section>
    </main>
  </div>;
}

function Steps({ steps, status, running }: { steps: Step[]; status?: string; running?: boolean }) {
  if (!steps.length && !status) return null;
  return <details className="trace" open={running || undefined} aria-label="Ход поиска">
    <summary><span><span className="trace-dot" />Ход поиска{steps.length ? ` · ${steps.length}` : ""}</span><ChevronDown size={16} /></summary>
    <div className="trace-body" aria-live="polite">
      {!steps.length && status && <div className="step"><LoaderCircle className="spin" size={15} />{status}</div>}
      {steps.map(step => <div className="step" key={step.id}>
        {step.status === "ok" ? <Check size={15} /> : step.status === "error" ? <span className="step-error">!</span> : <LoaderCircle className="spin" size={15} />}
        <span>{step.label}{step.detail && <small>{step.detail}</small>}</span>
      </div>)}
    </div>
  </details>;
}

function PlaceCard({ place, index, active, onSelect }: { place: Place; index: number; active: boolean; onSelect: () => void }) {
  const address = [place.street, place.housenumber].filter(Boolean).join(", ");
  const legacy: PlaceMatch[] = place.match ? [place.match] : [];
  if (place.semantic && place.match !== "semantic") legacy.push("semantic");
  const matches = place.matches ?? legacy;
  return <article className={`place-card ${active ? "active" : ""}`}>
    <button className="place-select" type="button" onClick={onSelect} aria-pressed={active}>
      <span className="place-number">{index + 1}</span>
      <span className="place-copy"><strong>{placeTitle(place)}</strong><small>{address || KINDS[place.kind] || "Адрес не указан"}
        {place.distance_m != null && ` · ${new Intl.NumberFormat("ru").format(place.distance_m)} м`}</small></span>
    </button>
    {(matches.length > 0 || place.cuisine || place.opening_hours) && <div className="place-evidence">
      {matches.map(match => <span className="match" key={match}>{MATCH[match]}</span>)}
      {place.cuisine && <span title="Кухня по данным OpenStreetMap">{place.cuisine}</span>}
      {place.opening_hours && <span title="Часы в снимке OpenStreetMap">{place.opening_hours}</span>}
    </div>}
    {matches.includes("description") && place.description && <p className="place-description">OSM: {place.description}</p>}
    <a className="osm-link" href={`https://www.openstreetmap.org/${place.osm_type}/${place.osm_id}`}
      target="_blank" rel="noreferrer" aria-label="Открыть объект в OpenStreetMap"><ExternalLink size={15} /></a>
  </article>;
}

type ActiveTurn = { question: string; steps: Step[]; status: string; places: Place[] };

function Workspace({ username, onLogout }: { username: string; onLogout: () => void }) {
  const [conversations, setConversations] = useState<Conversation[]>([]);
  const [active, setActive] = useState<string | null>(null);
  const [turns, setTurns] = useState<Turn[]>([]);
  const [live, setLive] = useState<ActiveTurn | null>(null);
  const [question, setQuestion] = useState("");
  const [feedback, setFeedback] = useState<{ message: string; role: "status" | "alert" } | null>(null);
  const [selected, setSelected] = useState<number | null>(null);
  const [historyOpen, setHistoryOpen] = useState(false);
  const [opening, setOpening] = useState(true);
  const [catalog, setCatalog] = useState<CatalogStatus | null>(null);
  const [mapAnswer, setMapAnswer] = useState<string | null>(null);
  const [deleteTarget, setDeleteTarget] = useState<Conversation | null>(null);
  const [deleting, setDeleting] = useState(false);
  const [deleteError, setDeleteError] = useState("");
  const input = useRef<HTMLTextAreaElement>(null);
  const bottom = useRef<HTMLDivElement>(null);
  const mapPanel = useRef<HTMLElement>(null);
  const deleteDialog = useRef<HTMLDialogElement>(null);
  const controller = useRef<AbortController | null>(null);
  const storageKey = `compass:last:${username}`;

  function handleError(reason: unknown) {
    if (reason instanceof HttpError && reason.status === 401) onLogout();
    else setFeedback({ message: messageOf(reason), role: "alert" });
  }

  useEffect(() => {
    let ignore = false;
    async function load() {
      try {
        const list = await api<Conversation[]>("/conversations");
        if (ignore) return;
        setConversations(list);
        const saved = list.find(item => item.id === localStorage.getItem(storageKey));
        if (saved) {
          const chat = await api<{ turns: Turn[] }>(`/conversations/${saved.id}`);
          if (ignore) return;
          setTurns(chat.turns);
          setActive(saved.id);
        }
      } catch (reason) { if (!ignore) handleError(reason); }
      finally { if (!ignore) setOpening(false); }
    }
    void load();
    return () => { ignore = true; controller.current?.abort(); };
  }, [storageKey]);

  useEffect(() => {
    let ignore = false;
    let timer: number | undefined;
    async function check() {
      try {
        const state = await api<CatalogStatus>("/status");
        if (ignore) return;
        setCatalog(state);
        if (state.catalog === "indexing") timer = window.setTimeout(check, 2500);
      } catch { if (!ignore) timer = window.setTimeout(check, 3500); }
    }
    void check();
    return () => { ignore = true; window.clearTimeout(timer); };
  }, []);

  useEffect(() => { bottom.current?.scrollIntoView({ block: "end", behavior: "instant" }); }, [turns.length, live?.question]);

  function showQuestion(text: string) { setQuestion(text); input.current?.focus(); }

  function newChat() {
    setActive(null); setTurns([]); setSelected(null); setMapAnswer(null); setFeedback(null); setQuestion(""); setHistoryOpen(false);
    localStorage.removeItem(storageKey);
    input.current?.focus();
  }

  async function selectConversation(id: string) {
    if (id === active) { setHistoryOpen(false); return; }
    setOpening(true); setFeedback(null);
    try {
      const chat = await api<{ turns: Turn[] }>(`/conversations/${id}`);
      setActive(id); setTurns(chat.turns); setQuestion(""); setSelected(null); setMapAnswer(null); setHistoryOpen(false);
      localStorage.setItem(storageKey, id);
    } catch (reason) { handleError(reason); }
    finally { setOpening(false); }
  }

  function confirmDeletion(chat: Conversation) {
    setDeleteTarget(chat);
    setDeleteError("");
    deleteDialog.current?.showModal();
  }

  async function deleteConversation() {
    if (!deleteTarget || deleting) return;
    const id = deleteTarget.id;
    setDeleting(true);
    setDeleteError("");
    try {
      await api(`/conversations/${id}`, "DELETE");
    } catch (reason) {
      if (!(reason instanceof HttpError && reason.status === 404)) {
        if (reason instanceof HttpError && reason.status === 401) onLogout();
        else setDeleteError(messageOf(reason));
        return;
      }
    } finally { setDeleting(false); }
    deleteDialog.current?.close();
    setConversations(list => list.filter(chat => chat.id !== id));
    if (localStorage.getItem(storageKey) === id) localStorage.removeItem(storageKey);
    if (active === id) newChat();
  }

  async function submit(event?: FormEvent) {
    event?.preventDefault();
    const text = question.trim();
    if (!text || live || opening || controller.current) return;
    const abort = new AbortController();
    controller.current = abort;
    setFeedback(null); setQuestion(""); setMapAnswer(null);
    setLive({ question: text, status: "Отправляю вопрос", steps: [], places: [] });
    let completed = false;
    let id = active;
    try {
      if (!id) {
        const chat = await api<Conversation>("/conversations", "POST");
        id = chat.id;
        setActive(id);
        setConversations(list => [chat, ...list]);
        localStorage.setItem(storageKey, id);
      }
      await ask(id, text, selectedPlace?.id ?? null, abort.signal, (event: AppEvent) => {
        switch (event.type) {
          case "status":
            setLive(turn => turn && { ...turn, status: event.data.label });
            break;
          case "tool_start":
            setLive(turn => turn && { ...turn, steps: [...turn.steps, event.data] });
            break;
          case "tool_end":
            setLive(turn => turn && { ...turn, steps: turn.steps.map(step => step.id === event.data.id ? event.data : step) });
            break;
          case "places":
            setLive(turn => turn && { ...turn, places: event.data.places });
            setSelected(null);
            break;
          case "final":
            completed = true;
            setTurns(list => [...list, event.data.turn]);
            break;
          case "error": {
            const unavailable = ["model_unconfigured", "model_unavailable", "catalog_unavailable"].includes(event.data.code);
            setFeedback({ message: event.data.message, role: unavailable ? "status" : "alert" });
            setQuestion(text);
            break;
          }
        }
      });
      if (completed) setConversations(await api<Conversation[]>("/conversations"));
    } catch (reason) {
      if (abort.signal.aborted) setFeedback({ message: "Запрос остановлен.", role: "status" });
      else handleError(reason);
      if (!completed) setQuestion(text);
    } finally { controller.current = null; setLive(null); }
  }

  function keydown(event: KeyboardEvent<HTMLTextAreaElement>) {
    if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
      event.preventDefault();
      void submit();
    }
  }

  async function logout() {
    try { await api("/logout", "POST"); onLogout(); }
    catch (reason) { handleError(reason); }
  }

  const latest = turns.at(-1);
  const mapped = mapAnswer ? turns.find(turn => turn.id === mapAnswer) : latest;
  const places = live ? live.places : mapped?.places ?? EMPTY;
  const selectedPlace = places.find(place => place.id === selected);
  let readiness = "";
  if (catalog?.catalog === "failed") readiness = "Не удалось подготовить индекс мест. Проверьте журнал приложения.";
  else if (catalog?.catalog === "indexing") readiness = "Подготавливаем индекс мест. При первом запуске это может занять несколько минут.";
  else if (catalog && !catalog.agent) readiness = "Модель чата не подключена. Поиск по точному адресу доступен.";
  else if (!catalog) readiness = "Проверяем готовность поиска…";

  return <div className="shell">
    <header className="top">
      <div className="top-left">
        <button className="icon-button mobile-history" onClick={() => setHistoryOpen(!historyOpen)}
          type="button" aria-expanded={historyOpen} aria-label="История диалогов"><History size={21} /></button>
        <Brand />
      </div>
      <div className="top-right"><span className="top-city"><MapPin size={16} />Ростов-на-Дону</span><span className="account">{/^demo_[0-9a-f]{32}$/.test(username) ? "Демо" : username}</span>
        <button className="icon-button" disabled={Boolean(live)} onClick={() => void logout()} type="button" aria-label="Выйти"><LogOut size={18} /></button></div>
    </header>
    <main className="layout">
      <aside className={`sidebar ${historyOpen ? "sidebar-open" : ""}`} aria-label="История диалогов">
        <button type="button" className="new-chat" disabled={Boolean(live) || opening} onClick={newChat}><Plus size={19} /> Новый диалог</button>
        <h2><History size={16} /> Диалоги</h2>
        {!conversations.length && <p className="sidebar-empty">Здесь появятся ваши диалоги.</p>}
        <div className="history-list">{conversations.map(chat => <div className="history-row" key={chat.id}>
          <button type="button" className={active === chat.id ? "history-chat current" : "history-chat"}
            disabled={Boolean(live) || opening} onClick={() => void selectConversation(chat.id)} title={chat.title}>
            <MessageCircle size={16} /><span>{chat.title}</span></button>
          <button type="button" className="history-delete" disabled={Boolean(live) || opening}
            onClick={() => confirmDeletion(chat)} title="Удалить диалог" aria-label={`Удалить диалог «${chat.title}»`}>
            <Trash2 size={16} aria-hidden="true" />
          </button>
        </div>)}</div>
      </aside>

      <section className="chat panel" aria-label="Диалог с агентом">
        <div className="chat-head"><span className="chat-mark"><Compass size={21} /></span><div><h2>Городской помощник</h2><p>Поиск по снимку карты</p></div></div>
        <div className="chat-scroll">
          {!turns.length && !live && !opening && <div className="welcome">
            <span className="welcome-icon"><Compass size={31} strokeWidth={1.6} /></span>
            <h1>Что ищем в Ростове?</h1>
            <p>Назовите блюдо, опишите место или спросите, что есть рядом с адресом.</p>
            <div className="examples">{EXAMPLES.map(({ icon: Icon, title, question }) =>
              <button type="button" key={title} onClick={() => showQuestion(question)}><Icon size={16} />{title}</button>)}</div>
          </div>}
          {opening && <p className="loading"><LoaderCircle className="spin" size={18} /> Загружаем диалог…</p>}
          {turns.map(turn => <div className="turn" key={turn.id}>
            <p className="question">{turn.question}</p><div className="reply"><Steps steps={turn.steps} /><p>{turn.answer}</p>
              {turn.places.length > 0 && <button className="text-button" type="button" disabled={Boolean(live)}
                onClick={() => { setMapAnswer(turn.id); setSelected(null); mapPanel.current?.scrollIntoView({ block: "nearest" }); }}><MapPin size={15} /> Показать места этого ответа</button>}
            </div></div>)}
          {live && <div className="turn"><p className="question">{live.question}</p>
            <div className="reply"><Steps steps={live.steps} status={live.status} running /></div></div>}
          <div ref={bottom} />
        </div>
        <div className="compose">
          {feedback ? <p className="notice" role={feedback.role}>{feedback.message}</p>
            : readiness && <p className="notice" role="status">{readiness}</p>}
          {selectedPlace && <p className="selection">Выбрано: {placeTitle(selectedPlace)}
            <button type="button" onClick={() => setSelected(null)} aria-label="Убрать выбранное место">×</button></p>}
          <form onSubmit={submit} className="composer">
            <textarea ref={input} value={question} onChange={event => setQuestion(event.target.value)} onKeyDown={keydown}
              rows={2} maxLength={1600} placeholder="Например, где найти пельмени?" aria-label="Ваш вопрос" />
            {live
              ? <button className="send" type="button" onClick={() => controller.current?.abort()} title="Остановить поиск" aria-label="Остановить поиск"><Square size={17} fill="currentColor" /></button>
              : <button className="send" type="submit" disabled={opening || !question.trim()} title="Отправить вопрос" aria-label="Отправить вопрос"><ArrowUp size={22} /></button>}
          </form>
          <p className="compose-note">Enter — отправить · Shift+Enter — новая строка</p>
        </div>
      </section>

      <section className="map-panel panel" ref={mapPanel} aria-label="Карта и результаты поиска">
        <div className="map-head"><div className="map-title"><MapPin size={20} /><h2>Карта Ростова</h2></div>
          {places.length > 0 && <span className="result-count">{places.length} на карте</span>}</div>
        <CityMap places={places} selected={selected} onSelect={setSelected} />
        <div className="results"><h2>Найденные места</h2>
          {places.length ? <>
            <p className="results-note">Выберите карточку, чтобы уточнить о месте в чате.</p>
            {places.map((place, index) => <PlaceCard key={place.id} place={place} index={index} active={selected === place.id} onSelect={() => setSelected(place.id)} />)}
            {places.some(place => place.match) && <p className="results-note">Меню не индексируется. Совпадение не подтверждает наличие блюда.</p>}
          </> : <p className="results-note">Задайте вопрос — здесь появятся места из ответа агента.</p>}
        </div>
      </section>
    </main>
    <dialog ref={deleteDialog} className="delete-dialog" aria-labelledby="delete-title" aria-describedby="delete-description"
      onClose={() => setDeleteTarget(null)} onCancel={event => { if (deleting) event.preventDefault(); }}>
      <h2 id="delete-title">Удалить диалог?</h2>
      <p id="delete-description">«{deleteTarget?.title}» и его сообщения будут удалены без возможности восстановления.</p>
      {deleteError && <p className="notice" role="alert">{deleteError}</p>}
      <div className="delete-actions">
        <button type="button" autoFocus disabled={deleting} onClick={() => deleteDialog.current?.close()}>Отмена</button>
        <button type="button" className="delete-confirm" disabled={deleting}
          onClick={() => void deleteConversation()}>{deleting ? "Удаляем…" : "Удалить"}</button>
      </div>
    </dialog>
  </div>;
}

export function App() {
  const [user, setUser] = useState<string | null | undefined>(undefined);
  const [error, setError] = useState("");
  async function restore() {
    setError("");
    try { setUser((await api<{ username: string }>("/me")).username); }
    catch (reason) {
      if (reason instanceof HttpError && reason.status === 401) setUser(null);
      else setError(messageOf(reason));
    }
  }
  useEffect(() => { void restore(); }, []);
  if (user === undefined) return <div className="boot"><Brand />
    {error ? <><div role="alert">{error}</div><button className="primary" type="button" onClick={() => void restore()}>Повторить</button></>
      : <p><LoaderCircle className="spin" size={18} /> Подключаемся…</p>}
  </div>;
  if (user === null) return <Auth onLogin={setUser} />;
  return <Workspace key={user} username={user} onLogout={() => setUser(null)} />;
}
