import React, { useEffect, useRef, useState } from 'react';
import { createRoot } from 'react-dom/client';
import { Bot, Bookmark, BookmarkCheck, ChevronLeft, ChevronRight, Home, MessageCircle, Send, Sparkles, Star, Users, X } from 'lucide-react';
import './styles.css';

const API = import.meta.env.VITE_API_URL || 'http://127.0.0.1:8000';
const FALLBACK_POSTER = 'https://placehold.co/500x750/17161d/f5eee8?text=CINEMALENS';

const normaliseMovie = (movie = {}) => ({
  ...movie,
  title: movie.title || 'Untitled film',
  genres: Array.isArray(movie.genres) ? movie.genres : [],
  explanations: Array.isArray(movie.explanations) ? movie.explanations : [],
});

const messageFor = (movie) => {
  const attribute = normaliseMovie(movie).explanations[0]?.attribute;
  return attribute ? `Strong match for ${attribute.replace('_', ' ')}.` : 'Selected from your taste profile.';
};

async function request(path, options) {
  const response = await fetch(`${API}${path}`, options);
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(data.detail || 'Something went wrong. Please try again.');
  return data;
}

function Poster({ movie, className = '' }) {
  const item = normaliseMovie(movie);
  return <img className={`poster ${className}`} src={item.poster_url || FALLBACK_POSTER} alt={`${item.title} poster`} onError={(event) => { event.currentTarget.src = FALLBACK_POSTER; }} />;
}

function MovieDetail({ movie, close }) {
  if (!movie) return null;
  const item = normaliseMovie(movie);
  const score = Number(item.recommendation_score);
  return <div className="modal" role="presentation" onMouseDown={close}>
    <section className="movie-detail" role="dialog" aria-modal="true" aria-label={item.title} onMouseDown={(event) => event.stopPropagation()}>
      <button className="icon-button close" onClick={close} aria-label="Close details"><X /></button>
      <Poster movie={item} />
      <div className="detail-copy">
        <p className="eyebrow">{item.year || 'Year unavailable'} · {item.language || 'Language unavailable'}</p>
        <h2>{item.title}</h2>
        <div className="tags">{item.genres.map((genre) => <span key={genre}>{genre}</span>)}</div>
        <p>{item.synopsis || 'No overview is available for this title.'}</p>
        {Number.isFinite(score) && <strong className="score">{Math.round(score * 100)}% compatibility</strong>}
        {item.imdb_rating && <strong className="score">IMDb {item.imdb_rating}</strong>}
        {item.recommendation_score !== undefined && <p className="muted">{messageFor(item)}</p>}
      </div>
    </section>
  </div>;
}

function CineBot({ open, close, sessionId, saveSession, updateMovies }) {
  const [messages, setMessages] = useState([{ role: 'bot', text: 'Hi, I’m CineBot. What are you in the mood for?' }]);
  const [text, setText] = useState('');
  const [busy, setBusy] = useState(false);
  const historyRef = useRef(null);

  useEffect(() => {
    if (open) historyRef.current?.scrollTo({ top: historyRef.current.scrollHeight, behavior: 'smooth' });
  }, [messages, busy, open]);

  async function send(event) {
    event.preventDefault();
    const question = text.trim();
    if (!question || busy) return;
    setMessages((current) => [...current, { role: 'user', text: question }]);
    setText('');
    setBusy(true);
    try {
      const data = await request('/api/chat', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ session_id: sessionId || null, message: question }),
      });
      saveSession(data.session_id);
      const recommendations = Array.isArray(data.recommendations) ? data.recommendations.map(normaliseMovie) : [];
      if (recommendations.length) updateMovies(recommendations, data.session_id);
      setMessages((current) => [...current, {
        role: 'bot', text: data.message || (recommendations.length ? 'Your discovery list has been updated.' : 'I’m here to help.'),
      }]);
    } catch (error) {
      setMessages((current) => [...current, { role: 'bot', text: error.message, error: true }]);
    } finally { setBusy(false); }
  }

  return <aside className={`chat ${open ? 'open' : ''}`} aria-hidden={!open}>
    <header><Bot /><b>CineBot</b><button className="icon-button" onClick={close} aria-label="Close CineBot"><X /></button></header>
    <div className="chat-history" ref={historyRef}>
      {messages.map((message, index) => <div key={`${message.role}-${index}`} className={`bubble ${message.role} ${message.error ? 'error' : ''}`}>{message.text}</div>)}
      {busy && <div className="bubble bot">Thinking…</div>}
    </div>
    <form onSubmit={send}>
      <input disabled={busy} value={text} onChange={(event) => setText(event.target.value)} placeholder="Ask CineBot…" aria-label="Message CineBot" />
      <button disabled={busy} aria-label="Send message"><Send size={16} /></button>
    </form>
  </aside>;
}

function RecommendationList({ movies, back, openDetail, sessionId, updateMovies }) {
  const [watched, setWatched] = useState({});
  const [ratings, setRatings] = useState({});
  const [notice, setNotice] = useState('');
  const [busy, setBusy] = useState(false);

  async function markWatched(movie) {
    setNotice('');
    try {
      await request('/api/watched', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ movie_id: movie.movie_id, session_id: sessionId }) });
      setWatched((current) => ({ ...current, [movie.movie_id]: true }));
    } catch (error) { setNotice(error.message); }
  }

  async function submitRatings() {
    const entries = Object.entries(ratings).map(([movie_id, rating]) => ({ movie_id: Number(movie_id), rating }));
    if (!entries.length) return;
    setBusy(true); setNotice('');
    try {
      const data = await request('/api/ratings/batch', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ session_id: sessionId, ratings: entries }) });
      updateMovies(data.recommendations || [], data.session_id);
      back();
    } catch (error) { setNotice(error.message); } finally { setBusy(false); }
  }

  return <main className="all">
    <button className="back" onClick={back}>← Back to Discover</button><h1>Your current five</h1>
    {notice && <p className="notice">{notice}</p>}
    {movies.map((movie) => <article key={movie.movie_id} className="recommendation-row">
      <button className="thumb" onClick={() => openDetail(movie)}><Poster movie={movie} /></button>
      <div><button className="title" onClick={() => openDetail(movie)}>{movie.title}</button><p>{movie.year} · {movie.language} · {movie.genres.join(', ')}</p><p>{messageFor(movie)}</p><strong className="score">{Math.round(Number(movie.recommendation_score || 0) * 100)}% compatibility</strong></div>
      <div className="feedback">
        {!watched[movie.movie_id] ? <button className="outline-button" onClick={() => markWatched(movie)}>Already Seen</button> : <>
          <span>Watched — rate it</span><div className="stars" aria-label={`Rate ${movie.title}`}>{[1, 2, 3, 4, 5].map((star) => <button className={ratings[movie.movie_id] >= star ? 'on' : ''} onClick={() => setRatings((current) => ({ ...current, [movie.movie_id]: star }))} key={star} aria-label={`${star} stars`}><Star fill="currentColor" /></button>)}</div><small>{ratings[movie.movie_id] ? `${ratings[movie.movie_id]} of 5 selected` : 'Choose 1–5 stars'}</small>
        </>}
      </div>
    </article>)}
    <button className="primary-button next" disabled={!Object.keys(ratings).length || busy} onClick={submitRatings}>{busy ? 'Saving ratings…' : 'Submit ratings & get next recommendations'} <ChevronRight /></button>
  </main>;
}

function ExploreShelf({ movies, loading, error, openDetail }) {
  return <section className="shelf"><div className="section-heading"><h2>Explore More</h2><span>Recent releases</span></div>
    {loading && <p className="state">Loading recent releases…</p>}{error && <p className="state error-state">{error}</p>}
    {!loading && !error && <div id="explore-shelf" className="shelf-row">{movies.map((movie) => <button key={movie.id || movie.movie_id} onClick={() => openDetail(movie)}><Poster movie={movie} /><b>{movie.title}</b><small>{movie.release_date || movie.year || 'Release date unavailable'}</small></button>)}</div>}
  </section>;
}

function inlineMarkdown(text) {
  const bits = text.split(/(\*\*[^*]+\*\*|\*[^*]+\*)/g);
  return bits.map((bit, index) => bit.startsWith('**') ? <strong key={index}>{bit.slice(2, -2)}</strong> : bit.startsWith('*') ? <em key={index}>{bit.slice(1, -1)}</em> : bit);
}

function MarkdownArticle({ content }) {
  const lines = String(content || '').split(/\r?\n/); const blocks = []; let list = [];
  const flushList = () => { if (list.length) { blocks.push(<ul key={`list-${blocks.length}`}>{list.map((item, index) => <li key={index}>{inlineMarkdown(item)}</li>)}</ul>); list = []; } };
  lines.forEach((line) => { const heading = line.match(/^(#{1,3})\s+(.+)$/); const bullet = line.match(/^[-*]\s+(.+)$/); if (heading) { flushList(); const Tag = `h${heading[1].length}`; blocks.push(<Tag key={`heading-${blocks.length}`}>{inlineMarkdown(heading[2])}</Tag>); } else if (bullet) list.push(bullet[1]); else if (line.trim()) { flushList(); blocks.push(<p key={`paragraph-${blocks.length}`}>{inlineMarkdown(line)}</p>); } else flushList(); }); flushList(); return <div className="article-content">{blocks}</div>;
}

function Journals({ entries, loading, error, openArticle }) {
  return <section className="journals"><div className="section-heading"><h2>New Journals</h2><span>Editorial</span></div>{loading && <p className="state">Loading journals…</p>}{error && <p className="state error-state">{error}</p>}<div className="journal-row">{entries.map((entry) => <button className="journal-card" key={entry.slug} onClick={() => openArticle(entry.slug)}><img src={entry.cover || FALLBACK_POSTER} alt="" onError={(event) => { event.currentTarget.src = FALLBACK_POSTER; }} /><div><small>{entry.category} · {entry.date}</small><b>{entry.title}</b><p>{entry.description}</p><span>{entry.author}</span><em>Read article →</em></div></button>)}</div></section>;
}

function JournalReader({ article, close }) {
  if (!article) return null;
  return <main className="reader"><button className="back" onClick={close}>← Back to Discover</button><article><img src={article.cover || FALLBACK_POSTER} alt="" onError={(event) => { event.currentTarget.src = FALLBACK_POSTER; }} /><p className="eyebrow">{article.category} · {article.date}</p><h1>{article.title}</h1><p className="intro">{article.description}</p><p className="byline">By {article.author}</p><MarkdownArticle content={article.content} /></article></main>;
}

function WatchlistView({ watchlist, openDetail, close }) {
  if (!watchlist.length) return <main className="watchlist"><button className="back" onClick={close}>← Back to Discover</button><h1>Your Watchlist</h1><p className="state">Your watchlist is empty. Add movies from Discover or Explore.</p></main>;
  return <main className="watchlist"><button className="back" onClick={close}>← Back to Discover</button><h1>Your Watchlist</h1><div className="watchlist-grid">{watchlist.map((movie) => <button className="watchlist-movie" key={movie.movie_id} onClick={() => openDetail(movie)}><Poster movie={movie} /><div><h2>{movie.title}</h2><p>{movie.year} · {movie.language}</p><div className="tags">{movie.genres.slice(0, 3).map((genre) => <span key={genre}>{genre}</span>)}</div><b>{Math.round(Number(movie.recommendation_score || 0) * 100)}% match</b></div></button>)}</div></main>;
}

function Surprise({ back, openDetail }) {
  const [movie, setMovie] = useState(null); const [loading, setLoading] = useState(true); const [error, setError] = useState('');
  async function load(excludeId) { setLoading(true); setError(''); setMovie(null); try { setMovie(await request(`/api/surprise${excludeId ? `?exclude_id=${encodeURIComponent(excludeId)}` : ''}`)); } catch (err) { setError(err.message); } finally { setLoading(false); } }
  useEffect(() => { load(); }, []);
  return <main className="surprise"><button className="back" onClick={back}>← Back to Discover</button>{loading && <p className="state">Finding an exceptional film…</p>}{error && <p className="state error-state">{error}</p>}{movie && !loading && <section><Poster movie={movie} /><div><p className="eyebrow">A global pick · {movie.language}</p><h1>{movie.title}</h1><strong className="imdb">IMDb {movie.imdb_rating}</strong><p>{movie.year} · {movie.runtime || 'Runtime unavailable'}</p><div className="tags">{movie.genres?.map((genre) => <span key={genre}>{genre}</span>)}</div><p className="synopsis">{movie.synopsis}</p><button className="primary-button" onClick={() => load(movie.id)}>Surprise Me Again <Sparkles size={16} /></button><button className="text-button" onClick={() => openDetail(movie)}>View details</button></div></section>}</main>;
}

function MovieCard({ movie, index, isFocus, openDetail, toggleWatchlist, inWatchlist }) {
  return <button className={`movie ${isFocus ? 'focus' : ''}`} key={movie.movie_id} onClick={() => openDetail(movie)}>
    <Poster movie={movie} />
    <button className={`watchlist-toggle ${inWatchlist ? 'active' : ''}`} onClick={(e) => { e.stopPropagation(); toggleWatchlist(movie); }} aria-label={inWatchlist ? `Remove ${movie.title} from watchlist` : `Add ${movie.title} to watchlist`}><BookmarkCheck size={20} /><Bookmark size={20} /></button>
    <div><h2>{movie.title}</h2><p>{movie.year} · {movie.language}</p><div className="tags">{movie.genres.slice(0, 2).map((genre) => <span key={genre}>{genre}</span>)}</div><b>{Math.round(Number(movie.recommendation_score || 0) * 100)}% match</b></div>
  </button>;
}

function App() {
  const [entered, setEntered] = useState(localStorage.getItem('cinemalens-welcome') === 'true');
  const [movies, setMovies] = useState([]); const [start, setStart] = useState(0); const [sessionId, setSessionId] = useState(localStorage.getItem('cinemalens-session') || '');
  const [explore, setExplore] = useState([]); const [exploreState, setExploreState] = useState({ loading: false, error: '' }); const [journals, setJournals] = useState([]); const [journalState, setJournalState] = useState({ loading: false, error: '' });
  const [view, setView] = useState('home'); const [chat, setChat] = useState(false); const [detail, setDetail] = useState(null); const [article, setArticle] = useState(null);
    const [watchlist, setWatchlist] = useState(() => {
      try { return JSON.parse(localStorage.getItem('cinemalens-watchlist') || '[]'); } catch { return []; }
    });

  const saveSession = (id) => { if (id) { setSessionId(id); localStorage.setItem('cinemalens-session', id); } };
  const updateMovies = (items, id) => { setMovies(Array.isArray(items) ? items.map(normaliseMovie) : []); setStart(0); saveSession(id); };

    const isInWatchlist = (movieId) => watchlist.some((m) => m.movie_id === movieId);

    const toggleWatchlist = (movie) => {
      setWatchlist((current) => {
        const exists = current.some((m) => m.movie_id === movie.movie_id);
        const next = exists ? current.filter((m) => m.movie_id !== movie.movie_id) : [...current, normaliseMovie(movie)];
        localStorage.setItem('cinemalens-watchlist', JSON.stringify(next));
        return next;
      });
    };
  useEffect(() => { if (!entered) return; request('/api/recommendations', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ session_id: sessionId || null }) }).then((data) => updateMovies(data.recommendations, data.session_id)).catch(() => updateMovies([], sessionId)); }, [entered]);
  useEffect(() => { if (!entered) return; setExploreState({ loading: true, error: '' }); request('/api/explore').then((data) => setExplore(data.movies || [])).catch((error) => setExploreState({ loading: false, error: error.message })).finally(() => setExploreState((state) => ({ ...state, loading: false }))); setJournalState({ loading: true, error: '' }); request('/api/journals').then((data) => setJournals(data.journals || [])).catch((error) => setJournalState({ loading: false, error: error.message })).finally(() => setJournalState((state) => ({ ...state, loading: false }))); }, [entered]);
  async function openArticle(slug) { try { setArticle(await request(`/api/journals/${encodeURIComponent(slug)}`)); setView('article'); } catch (error) { setJournalState({ loading: false, error: error.message }); } }
  function enter() { localStorage.setItem('cinemalens-welcome', 'true'); setEntered(true); }
  if (!entered) return <section className="welcome"><div><b>CINEMALENS</b><h1>Find movies that feel right.</h1><button className="primary-button" onClick={enter}>Enter CinemaLens</button></div></section>;
  const trio = movies.slice(start, start + 3);
  return <div className="app"><header className="top"><div className="brand"><b>● CINEMALENS</b><small>FIND MOVIES THAT FEEL RIGHT</small></div><nav><button className={view === 'home' ? 'active' : ''} onClick={() => setView('home')}><Home />Home</button><button className={view === 'surprise' ? 'active' : ''} onClick={() => setView('surprise')}><Sparkles />Surprise Me</button><button onClick={() => setChat(true)}><MessageCircle />CineBot</button><button onClick={() => {}}><Users />SquadWatch</button></nav>
<button className={`watchlist-button ${watchlist.length ? 'has-items' : ''}`} onClick={() => setView('watchlist')} aria-label={`Watchlist${watchlist.length ? ` (${watchlist.length} movies)` : ''}`}><Bookmark size={20} /><span className="watchlist-count">{watchlist.length}</span></button>
<button className="avatar" aria-label="Profile">Y</button></header>
    {view === 'all' && <RecommendationList movies={movies} back={() => setView('home')} openDetail={setDetail} sessionId={sessionId} updateMovies={updateMovies} />}
    {view === 'surprise' && <Surprise back={() => setView('home')} openDetail={setDetail} />}
    {view === 'article' && <JournalReader article={article} close={() => setView('home')} />}
    {view === 'home' && <><main className="carousel"><button disabled={start === 0} onClick={() => setStart((current) => current - 1)} aria-label="Previous films"><ChevronLeft /></button><div className="cards">{trio.map((movie, index) => <MovieCard movie={movie} index={index} isFocus={index === 1} openDetail={setDetail} toggleWatchlist={toggleWatchlist} inWatchlist={isInWatchlist(movie.movie_id)} />)}</div><button disabled={start + 3 >= movies.length} onClick={() => setStart((current) => current + 1)} aria-label="Next films"><ChevronRight /></button><small>{movies.length ? `${start + 1}–${Math.min(start + 3, movies.length)} of ${movies.length}` : 'Loading your recommendations…'}</small></main><button className="view" onClick={() => setView('all')}>View All <ChevronRight /></button><ExploreShelf movies={explore} loading={exploreState.loading} error={exploreState.error} openDetail={setDetail} /><Journals entries={journals} loading={journalState.loading} error={journalState.error} openArticle={openArticle} /></>}
    {view === 'watchlist' && <WatchlistView watchlist={watchlist} openDetail={setDetail} close={() => setView('home')} />}
    <button className="chat-launcher" onClick={() => setChat(true)}><Bot />Ask CineBot</button><CineBot open={chat} close={() => setChat(false)} sessionId={sessionId} saveSession={saveSession} updateMovies={updateMovies} /><MovieDetail movie={detail} close={() => setDetail(null)} />
  </div>;
}

createRoot(document.getElementById('root')).render(<App />);
