import {
  useCallback,
  useEffect,
  useEffectEvent,
  useRef,
  useState,
} from "react";
import { createRoot } from "react-dom/client";
import {
  Search,
  MapPin,
  BriefcaseBusiness,
  Sparkles,
  Bookmark,
  ArrowUpRight,
  SlidersHorizontal,
  Upload,
  ChevronDown,
  Check,
  LoaderCircle,
  BrainCircuit,
  FileText,
  Database,
  Target,
  Clock3,
  RefreshCw,
  X,
  ChartNoAxesCombined,
  ShieldCheck,
  LogOut,
  Trash2,
  MessageCircle,
  ChevronLeft,
  ChevronRight,
  ExternalLink,
  ThumbsUp,
  ThumbsDown,
} from "lucide-react";
import "./style.css";
const API = "/api";
async function apiFetch(path, options = {}) {
  const token = localStorage.getItem("careermatch-token");
  const headers = { ...(options.headers || {}) };
  if (token) headers.Authorization = `Bearer ${token}`;
  if (options.body && !(options.body instanceof FormData))
    headers["Content-Type"] = "application/json";
  return fetch(`${API}${path}`, { ...options, headers });
}
const initialProfile = {
  name: "Candidate",
  skills: [],
  experience: "Fresher",
  location: "",
  work_mode: "Any",
  employment_type: "Any",
  desired_role: "",
  resume_retention_opt_in: false,
};
function App() {
  const [profile, setProfile] = useState(initialProfile),
    [candidateId, setCandidateId] = useState(""),
    [query, setQuery] = useState(
      "Python backend internships involving AI agents",
    ),
    [jobs, setJobs] = useState([]),
    [savedJobs, setSavedJobs] = useState([]),
    [loading, setLoading] = useState(false),
    [notice, setNotice] = useState(""),
    [active, setActive] = useState("Discover"),
    [mode, setMode] = useState("All work modes"),
    [filterLocation, setFilterLocation] = useState(""),
    [employmentType, setEmploymentType] = useState(""),
    [fusion, setFusion] = useState("weighted"),
    [explanation, setExplanation] = useState(null),
    [uploading, setUploading] = useState(false),
    [showProfile, setShowProfile] = useState(false),
    [apiOnline, setApiOnline] = useState(false),
    [hasMore, setHasMore] = useState(false),
    [page, setPage] = useState(0),
    [selectedJob, setSelectedJob] = useState(null),
    [conversationId, setConversationId] = useState(
      localStorage.getItem("careermatch-conversation") || "",
    ),
    [chatMessages, setChatMessages] = useState([]),
    [authOpen, setAuthOpen] = useState(false),
    [authMode, setAuthMode] = useState("login"),
    [email, setEmail] = useState(""),
    [password, setPassword] = useState(""),
    [authName, setAuthName] = useState(""),
    [authBusy, setAuthBusy] = useState(false),
    [resumeText, setResumeText] = useState("");
  const refreshSaved = useCallback(async () => {
    try {
      const r = await apiFetch("/saved");
      if (r.ok) {
        const d = await r.json();
        setSavedJobs(d.jobs || []);
      }
    } catch {
      setSavedJobs([]);
    }
  }, []);
  const loadProfile = useCallback(async () => {
    try {
      const r = await apiFetch("/me/profile");
      if (r.ok) {
        const d = await r.json();
        setProfile((p) => ({ ...p, ...d.profile }));
        setApiOnline(true);
      }
    } catch {
      setApiOnline(false);
    }
  }, []);
  const searchRequest = useRef(null);
  const runSearch = useCallback(
    async (q = query, offset = 0, fusionOverride = fusion) => {
      searchRequest.current?.abort();
      const controller = new AbortController();
      searchRequest.current = controller;
      setLoading(true);
      setNotice("");
      try {
        const body = {
          query: q,
          limit: 10,
          offset,
          work_mode: mode === "All work modes" ? null : mode,
          location: filterLocation || null,
          employment_type: employmentType || null,
          fusion: fusionOverride,
        };
        const r = await apiFetch("/search", {
          method: "POST",
          body: JSON.stringify(body),
          signal: controller.signal,
        });
        if (r.status === 401) {
          setAuthOpen(true);
          throw Error("Please sign in to search.");
        }
        if (!r.ok) throw Error((await r.json()).detail || "Search failed");
        const d = await r.json();
        if (controller.signal.aborted) return;
        setJobs(d.results || []);
        setHasMore(Boolean(d.has_more));
        setPage(offset);
        setApiOnline(true);
      } catch (e) {
        if (controller.signal.aborted) return;
        setApiOnline(false);
        setNotice(
          e.message ||
            "Could not reach CareerMatch. Start the services and retry.",
        );
      } finally {
        if (searchRequest.current === controller) setLoading(false);
      }
    },
    [query, mode, filterLocation, employmentType, fusion],
  );
  const initialize = useEffectEvent(async () => {
    let token = localStorage.getItem("careermatch-token");
    if (token) {
      const r = await fetch(`${API}/auth/me`, {
        headers: { Authorization: `Bearer ${token}` },
      });
      if (!r.ok) {
        localStorage.removeItem("careermatch-token");
        token = "";
      } else {
        const d = await r.json();
        setCandidateId(d.candidate_id);
      }
    }
    if (!token) {
      try {
        const r = await fetch(`${API}/auth/demo`, { method: "POST" });
        if (r.ok) {
          const d = await r.json();
          localStorage.setItem("careermatch-token", d.access_token);
          token = d.access_token;
          setCandidateId(d.candidate_id);
        } else {
          setAuthOpen(true);
        }
      } catch {
        setNotice("Start the API to connect your workspace.");
      }
    }
    if (token) {
      await loadProfile();
      await refreshSaved();
      const cid = localStorage.getItem("careermatch-conversation");
      if (cid) {
        const h = await apiFetch(`/assistant/history/${cid}`);
        if (h.ok) setChatMessages((await h.json()).messages || []);
      }
      await runSearch();
    }
  });
  useEffect(() => {
    let active = true;
    queueMicrotask(async () => {
      if (!active) return;
      try {
        await initialize();
      } catch {
        if (active) setNotice("Could not connect to the API. Reload to retry.");
      }
    });
    return () => {
      active = false;
      searchRequest.current?.abort();
    };
  }, []);
  async function completeAuth(data) {
    localStorage.setItem("careermatch-token", data.access_token);
    setCandidateId(data.candidate_id);
    setAuthOpen(false);
    setPassword("");
    await loadProfile();
    await refreshSaved();
    await runSearch();
  }
  async function submitAuth(e) {
    e.preventDefault();
    setAuthBusy(true);
    try {
      const path = authMode === "register" ? "/auth/register" : "/auth/login";
      const body =
        authMode === "register"
          ? { email, password, display_name: authName }
          : { email, password };
      const r = await fetch(`${API}${path}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      const d = await r.json();
      if (!r.ok) throw Error(d.detail || "Authentication failed");
      await completeAuth(d);
    } catch (e) {
      setNotice(e.message);
    } finally {
      setAuthBusy(false);
    }
  }
  async function signOut() {
    searchRequest.current?.abort();
    localStorage.removeItem("careermatch-token");
    localStorage.removeItem("careermatch-conversation");
    setCandidateId("");
    setAuthOpen(true);
    setAuthMode("login");
    setConversationId("");
    setProfile(initialProfile);
    setResumeText("");
    setJobs([]);
    setSavedJobs([]);
    setSelectedJob(null);
    setExplanation(null);
    setPage(0);
    setHasMore(false);
    setChatMessages([]);
  }
  async function toggleSaved(jobId) {
    const currently = savedJobs.some((j) => j.id === jobId);
    try {
      const r = await apiFetch("/saved", {
        method: "POST",
        body: JSON.stringify({ job_id: jobId, saved: !currently }),
      });
      if (!r.ok) throw Error();
      await refreshSaved();
    } catch {
      setNotice("Could not update saved listing. Please retry.");
    }
  }
  async function saveProfile() {
    try {
      const payload = {
        ...profile,
        resume_text: profile.resume_retention_opt_in ? resumeText : "",
        resume_retention_opt_in: Boolean(profile.resume_retention_opt_in),
      };
      const r = await apiFetch("/me/profile", {
        method: "PUT",
        body: JSON.stringify(payload),
      });
      if (!r.ok)
        throw Error((await r.json()).detail || "Could not save profile");
      const d = await r.json();
      setProfile((p) => ({ ...p, ...d.profile }));
      if (!profile.resume_retention_opt_in) setResumeText("");
      setNotice(
        "Preferences saved. Resume retention is off unless you opted in.",
      );
      setShowProfile(false);
      await runSearch();
    } catch (e) {
      setNotice(e.message);
    }
  }
  async function uploadResume(e) {
    const file = e.target.files?.[0];
    if (!file) return;
    setUploading(true);
    const form = new FormData();
    form.append("file", file);
    try {
      const r = await apiFetch("/me/resume/parse", {
        method: "POST",
        body: form,
      });
      if (!r.ok)
        throw Error((await r.json()).detail || "Resume parsing failed");
      const d = await r.json();
      setResumeText(d.text);
      setProfile((p) => ({
        ...p,
        skills: Array.from(new Set([...(p.skills || []), ...d.skills])),
      }));
      setNotice(
        `Parsed ${d.skills.length} recognized skills. Review them before saving; resume text is not retained by default.`,
      );
      setShowProfile(true);
    } catch (e) {
      setNotice(e.message);
    } finally {
      setUploading(false);
      e.target.value = "";
    }
  }
  async function deleteResume() {
    try {
      await apiFetch("/me/resume", { method: "DELETE" });
      setResumeText("");
      setProfile((p) => ({ ...p, resume_retention_opt_in: false }));
      setNotice("Stored resume text was deleted.");
    } catch {
      setNotice("Could not delete resume data.");
    }
  }
  async function deleteAccount() {
    if (
      !window.confirm(
        "Delete your profile, saved jobs, conversations, and retained resume? This cannot be undone.",
      )
    )
      return;
    try {
      await apiFetch("/me", { method: "DELETE" });
      localStorage.removeItem("careermatch-token");
      localStorage.removeItem("careermatch-conversation");
      setShowProfile(false);
      setAuthOpen(true);
      setNotice("Account data deleted.");
    } catch {
      setNotice("Could not delete account data.");
    }
  }
  async function whyMatch(job) {
    setExplanation({ loading: true });
    try {
      const r = await apiFetch("/explain", {
        method: "POST",
        body: JSON.stringify({
          job_ids: [job.id],
          question: "Why is this job relevant to my profile?",
        }),
      });
      setExplanation(await r.json());
    } catch {
      setExplanation({
        answer: "Could not retrieve an evidence-backed explanation.",
      });
    }
  }
  async function askAgent(e) {
    e.preventDefault();
    const message = query.trim();
    if (!message) return;
    searchRequest.current?.abort();
    const controller = new AbortController();
    searchRequest.current = controller;
    setChatMessages((x) => [...x, { role: "user", content: message }]);
    setLoading(true);
    setNotice("");
    try {
      const r = await apiFetch("/assistant", {
        method: "POST",
        body: JSON.stringify({
          message,
          conversation_id: conversationId || null,
        }),
        signal: controller.signal,
      });
      if (!r.ok)
        throw Error((await r.json()).detail || "Assistant unavailable");
      const d = await r.json();
      if (controller.signal.aborted) return;
      setJobs(d.results || []);
      setHasMore(false);
      setPage(0);
      setExplanation(d);
      setActive("Discover");
      setChatMessages((x) => [
        ...x,
        {
          role: "assistant",
          content: d.answer || "I could not find a response.",
        },
      ]);
      if (d.conversation_id) {
        setConversationId(d.conversation_id);
        localStorage.setItem("careermatch-conversation", d.conversation_id);
      }
      await refreshSaved();
    } catch (e) {
      if (!controller.signal.aborted) setNotice(e.message);
    } finally {
      if (searchRequest.current === controller) setLoading(false);
    }
  }
  async function openJob(job) {
    try {
      const r = await apiFetch(`/jobs/${job.id}`);
      const d = await r.json();
      setSelectedJob(d.job || job);
    } catch {
      setSelectedJob(job);
    }
  }
  async function rateJob(job, relevance) {
    try {
      const r = await apiFetch("/feedback", {
        method: "POST",
        body: JSON.stringify({ job_id: job.id, query, relevance }),
      });
      if (!r.ok) throw Error();
      await runSearch(query, page);
      setNotice(
        "Feedback saved and will adjust future ranking for your account.",
      );
    } catch {
      setNotice("Could not save feedback.");
    }
  }
  const toggleSkill = (s) =>
    setProfile((p) => ({
      ...p,
      skills: p.skills.includes(s)
        ? p.skills.filter((x) => x !== s)
        : [...p.skills, s],
    }));
  return (
    <div className="app">
      <aside className="sidebar">
        <div className="brand">
          <div className="brandmark">
            <Sparkles size={20} />
          </div>
          <div>
            <b>
              career<span>match</span>
            </b>
            <small>AI CAREER COMPANION</small>
          </div>
        </div>
        <div className="workspace">
          <span className="mini-avatar">
            {(profile.name || "C").slice(0, 2).toUpperCase()}
          </span>
          <div>
            <b>{profile.name || "Your workspace"}</b>
            <small>Private candidate space</small>
          </div>
          <ChevronDown size={15} />
        </div>
        <div className="navlabel">WORKSPACE</div>
        <button
          className={`nav ${active === "Discover" ? "active" : ""}`}
          onClick={() => setActive("Discover")}
        >
          <Search size={17} /> Discover{" "}
          {active === "Discover" && <span className="navdot" />}
        </button>
        <button
          className={`nav ${active === "Saved" ? "active" : ""}`}
          onClick={() => setActive("Saved")}
        >
          <Bookmark size={17} /> Saved jobs{" "}
          <span className="count">{savedJobs.length}</span>
        </button>
        <button
          className={`nav ${active === "Evaluation" ? "active" : ""}`}
          onClick={() => setActive("Evaluation")}
        >
          <ChartNoAxesCombined size={17} /> Evaluation
        </button>
        <button className="nav" onClick={() => setShowProfile(true)}>
          <BriefcaseBusiness size={17} /> My profile
        </button>
        <div className="navlabel second">YOUR SEARCH</div>
        <div className="search-card">
          <div className="search-card-icon">
            <Target size={15} />
          </div>
          <div>
            <b>{profile.desired_role || "Role preferences"}</b>
            <small>
              {profile.location || "Any location"} · {profile.experience}
            </small>
          </div>
          <button onClick={() => setShowProfile(true)} className="tiny-edit">
            Edit
          </button>
        </div>
        <div className="sidebar-bottom">
          <div className="status">
            <span className={apiOnline ? "pulse" : "pulse off"} />
            {apiOnline ? "Search service connected" : "API unavailable"}
          </div>
          <button className="nav" onClick={signOut}>
            <LogOut size={17} /> Sign out
          </button>
          <div className="user-row">
            <div className="avatar">
              {(profile.name || "C").slice(0, 2).toUpperCase()}
            </div>
            <div>
              <b>{profile.name || "Candidate"}</b>
              <small>
                {candidateId === "demo"
                  ? "Local demo account"
                  : "Candidate account"}
              </small>
            </div>
            <button className="more" onClick={() => setShowProfile(true)}>
              •••
            </button>
          </div>
        </div>
      </aside>
      <main className="main">
        <header>
          <div className="breadcrumb">
            Workspace <span>/</span> <b>{active}</b>
          </div>
          <div className="header-right">
            <span className="powered">
              <span /> Private search workspace
            </span>
            <button
              className="icon-button"
              title="Refresh results"
              onClick={() => (active === "Evaluation" ? null : runSearch())}
            >
              <RefreshCw size={16} />
            </button>
            <div className="avatar small">
              {(profile.name || "C").slice(0, 2).toUpperCase()}
            </div>
          </div>
        </header>
        <div className="content">
          {active === "Evaluation" ? (
            <EvaluationPanel />
          ) : (
            <>
              <section className="welcome">
                <div>
                  <div className="eyebrow">
                    <span className="eyedot" /> YOUR NEXT CHAPTER STARTS HERE
                  </div>
                  <h1>
                    Find work that <em>fits you.</em>
                  </h1>
                  <p>
                    Describe the work you want. We'll find opportunities worth
                    your time.
                  </p>
                </div>
                <div className="welcome-mark">
                  <div className="orbit o1" />
                  <div className="orbit o2" />
                  <div className="spark-core">
                    <Sparkles size={27} />
                  </div>
                </div>
              </section>
              <section className="search-panel">
                <form
                  className="searchbar"
                  onSubmit={(event) => {
                    event.preventDefault();
                    if (query.trim()) runSearch(query.trim());
                  }}
                >
                  <Search size={20} className="searchicon" />
                  <input
                    value={query}
                    onChange={(e) => setQuery(e.target.value)}
                    placeholder="Try ‘Python backend internships with AI’"
                  />
                  <button
                    className="search-submit"
                    type="submit"
                    aria-label="Search jobs"
                  >
                    <Search size={15} /> Search jobs
                  </button>
                </form>
                <div className="search-meta">
                  <span>
                    <BrainCircuit size={14} /> Natural-language retrieval ·
                    explainable ranking
                  </span>
                  <button
                    className="search-submit"
                    type="button"
                    onClick={askAgent}
                    disabled={loading}
                  >
                    <Sparkles size={15} /> Ask CareerMatch
                  </button>
                  <div className="quick-filters">
                    <label>
                      <MapPin size={14} />
                      <select
                        value={filterLocation}
                        onChange={(e) => setFilterLocation(e.target.value)}
                      >
                        <option value="">Any location</option>
                        <option>Bengaluru</option>
                        <option>Remote</option>
                        <option>Patna</option>
                        <option>Delhi NCR</option>
                        <option>Mumbai</option>
                        <option>Hyderabad</option>
                        <option>Chennai</option>
                        <option>Pune</option>
                      </select>
                      <ChevronDown size={12} />
                    </label>
                    <label>
                      <BriefcaseBusiness size={14} />
                      <select
                        value={mode}
                        onChange={(e) => setMode(e.target.value)}
                      >
                        <option>All work modes</option>
                        <option>Remote</option>
                        <option>Hybrid</option>
                        <option>On-site</option>
                      </select>
                      <ChevronDown size={12} />
                    </label>
                    <label>
                      <SlidersHorizontal size={14} />
                      <select
                        aria-label="Employment type"
                        value={employmentType}
                        onChange={(e) => setEmploymentType(e.target.value)}
                      >
                        <option value="Any">Any type</option>
                        <option>Internship</option>
                        <option>Full-time</option>
                      </select>
                      <ChevronDown size={12} />
                    </label>
                  </div>
                </div>
              </section>
              {chatMessages.length > 0 && (
                <section className="conversation">
                  <div className="conversation-title">
                    <MessageCircle size={14} /> Recent conversation{" "}
                    <button
                      onClick={async () => {
                        if (conversationId)
                          await apiFetch(
                            `/assistant/history/${conversationId}`,
                            { method: "DELETE" },
                          );
                        setChatMessages([]);
                        setConversationId("");
                        localStorage.removeItem("careermatch-conversation");
                      }}
                    >
                      Delete conversation
                    </button>
                  </div>
                  {chatMessages.slice(-4).map((m, i) => (
                    <div
                      className={`chat-line ${m.role}`}
                      key={`${i}-${m.role}`}
                    >
                      <span>{m.role === "user" ? "You" : "CareerMatch"}</span>
                      <p>{m.content}</p>
                    </div>
                  ))}
                </section>
              )}
              <div className="results-head">
                <div>
                  <h2>
                    {active === "Saved"
                      ? "Saved opportunities"
                      : "Your best matches"}{" "}
                    <span className="result-count">
                      {active === "Saved" ? savedJobs.length : jobs.length}
                    </span>
                  </h2>
                  <p>
                    {active === "Saved"
                      ? "Saved privately to your candidate account"
                      : "Ranked for meaning, skills, experience and preferences"}
                  </p>
                </div>
                <div className="sort">
                  <span>Rank strategy</span>
                  <select
                    className="rank-select"
                    value={fusion}
                    onChange={(e) => {
                      setFusion(e.target.value);
                      runSearch(query, 0, e.target.value);
                    }}
                  >
                    <option value="weighted">Weighted fusion</option>
                    <option value="rrf">Reciprocal Rank Fusion</option>
                  </select>
                </div>
              </div>
              {notice && (
                <div className="notice">
                  <span>{notice}</span>
                  <button onClick={() => setNotice("")}>
                    <X size={15} />
                  </button>
                </div>
              )}
              {explanation && !explanation.loading && (
                <div className="answer-card">
                  <div className="answer-icon">
                    <Sparkles size={17} />
                  </div>
                  <div>
                    <b>
                      CareerMatch assistant{" "}
                      {explanation.abstained && (
                        <span className="abstain-tag">Evidence limited</span>
                      )}
                    </b>
                    {explanation.tools_used?.length > 0 && (
                      <div className="tool-chips">
                        {explanation.tools_used.map((tool, i) => (
                          <span key={`${tool}-${i}`}>
                            <Check size={9} />
                            {tool}
                          </span>
                        ))}
                      </div>
                    )}
                    <div className="answer-text">
                      {explanation.answer?.split("\n\n").map((x, i) => (
                        <p key={i}>{x}</p>
                      ))}
                    </div>
                    {explanation.citations?.length > 0 && (
                      <details>
                        <summary>
                          Sources and evidence ({explanation.citations.length})
                        </summary>
                        {explanation.citations.map((ev) => (
                          <p className="evidence" key={ev.evidence_id}>
                            <b>{ev.evidence_id}</b> ·{" "}
                            {ev.synthetic
                              ? "Synthetic demo listing"
                              : "Source listing"}
                            <br />
                            {ev.text}
                            <br />
                            <a
                              href={ev.source_ref}
                              target="_blank"
                              rel="noreferrer"
                            >
                              Source reference
                            </a>
                          </p>
                        ))}
                      </details>
                    )}
                  </div>
                  <button
                    className="close-answer"
                    onClick={() => setExplanation(null)}
                  >
                    <X size={16} />
                  </button>
                </div>
              )}
              {loading ? (
                <div className="loading">
                  <LoaderCircle className="spin" size={24} />
                  <span>Finding opportunities that fit…</span>
                </div>
              ) : (
                <div className="job-list">
                  {(active === "Saved" ? savedJobs : jobs).map((j, i) => (
                    <article className="job-card" key={j.id}>
                      <div
                        className="company-logo"
                        style={{ "--logo": logoColors[i % logoColors.length] }}
                      >
                        {j.company
                          .split(/\s/)
                          .map((s) => s[0])
                          .join("")
                          .slice(0, 2)}
                      </div>
                      <div className="job-info">
                        <div className="title-row">
                          <h3>{j.title}</h3>
                          {i === 0 && active !== "Saved" && (
                            <span className="top-match">
                              <Sparkles size={11} /> TOP MATCH
                            </span>
                          )}
                          {j.source_name === "synthetic-demo" && (
                            <span className="sample-tag">SYNTHETIC SAMPLE</span>
                          )}
                        </div>
                        <div className="company-line">
                          {j.company}
                          <span className="sep">·</span>
                          {j.location}
                        </div>
                        <div className="job-tags">
                          <span>
                            <BriefcaseBusiness size={12} />
                            {j.employment_type}
                          </span>
                          <span>
                            <MapPin size={12} />
                            {j.work_mode}
                          </span>
                          <span>
                            <Clock3 size={12} />
                            {j.experience}
                          </span>
                        </div>
                        <div className="skill-tags">
                          {(j.skills || []).slice(0, 5).map((s) => (
                            <span
                              key={s}
                              className={
                                profile.skills?.some(
                                  (x) => x.toLowerCase() === s.toLowerCase(),
                                )
                                  ? "skill matched"
                                  : ""
                              }
                            >
                              {s}
                              {profile.skills?.some(
                                (x) => x.toLowerCase() === s.toLowerCase(),
                              ) && <Check size={10} />}
                            </span>
                          ))}
                        </div>
                        <p className="description">{j.description}</p>
                        <div className="job-actions">
                          <button
                            className="why-link"
                            onClick={() => whyMatch(j)}
                          >
                            <Sparkles size={13} /> Why this match?
                          </button>
                          <button
                            className="why-link"
                            onClick={() => setSelectedJob(j)}
                          >
                            Ranking breakdown
                          </button>
                          <span className="feedback-buttons">
                            <button
                              title="Helpful result"
                              onClick={() => rateJob(j, 2)}
                            >
                              <ThumbsUp size={12} />
                            </button>
                            <button
                              title="Not relevant"
                              onClick={() => rateJob(j, 0)}
                            >
                              <ThumbsDown size={12} />
                            </button>
                          </span>
                        </div>
                      </div>
                      <div className="job-side">
                        <button
                          className={`save-btn ${savedJobs.some((x) => x.id === j.id) ? "saved" : ""}`}
                          onClick={() => toggleSaved(j.id)}
                          aria-label="Save job"
                        >
                          <Bookmark
                            size={17}
                            fill={
                              savedJobs.some((x) => x.id === j.id)
                                ? "currentColor"
                                : "none"
                            }
                          />
                        </button>
                        {j.score != null && (
                          <div className="matchscore">
                            <div
                              className="score-ring"
                              style={{
                                "--score": `${Math.max(8, Math.round(j.score * 100))}%`,
                              }}
                            >
                              <span>{Math.round(j.score * 100)}</span>
                            </div>
                            <small>first-stage score</small>
                          </div>
                        )}
                        <button className="apply" onClick={() => openJob(j)}>
                          Job details <ArrowUpRight size={14} />
                        </button>
                      </div>
                    </article>
                  ))}
                  {(active === "Saved" ? savedJobs : jobs).length === 0 &&
                    !notice && (
                      <div className="empty">
                        <Search size={25} />
                        <b>
                          {active === "Saved"
                            ? "No saved jobs yet"
                            : "No matches yet"}
                        </b>
                        <span>Try a broader query or adjust your filters.</span>
                      </div>
                    )}
                </div>
              )}
              {active !== "Saved" && (
                <div className="pagination">
                  <button
                    disabled={page === 0 || loading}
                    onClick={() => runSearch(query, Math.max(0, page - 10))}
                  >
                    <ChevronLeft size={15} /> Previous
                  </button>
                  <span>
                    Results {page + 1}–{page + jobs.length}
                  </span>
                  <button
                    disabled={!hasMore || loading}
                    onClick={() => runSearch(query, page + 10)}
                  >
                    Next <ChevronRight size={15} />
                  </button>
                </div>
              )}
              <div className="integrity">
                <ShieldIcon />{" "}
                <span>
                  Match scores are relative ranking signals, not probabilities.
                  Verify all listings before applying.
                </span>
              </div>
              <footer>
                CAREERMATCH AI <span>·</span> SYNTHETIC DEMO LISTINGS ARE
                LABELLED
              </footer>
            </>
          )}
        </div>
      </main>
      <aside className="rightbar">
        <section className="profile-card">
          <div className="panel-title">
            <div>
              <h3>Your profile</h3>
              <p>Personalize your matches</p>
            </div>
            <button onClick={() => setShowProfile(true)} className="edit-link">
              Edit
            </button>
          </div>
          <div className="profile-strength">
            <div className="strength-line">
              <span
                style={{
                  width: `${Math.min(100, 30 + (profile.skills?.length || 0) * 10)}%`,
                }}
              />
            </div>
            <small>
              PROFILE COMPLETENESS{" "}
              <b>{Math.min(100, 30 + (profile.skills?.length || 0) * 10)}%</b>
            </small>
          </div>
          <div className="profile-group">
            <label>SKILLS</label>
            <div className="profile-skills">
              {(profile.skills || []).slice(0, 5).map((s) => (
                <span key={s}>
                  {s}
                  <button onClick={() => toggleSkill(s)}>
                    <X size={10} />
                  </button>
                </span>
              ))}
              <button
                className="add-skill"
                onClick={() => setShowProfile(true)}
              >
                +
              </button>
            </div>
          </div>
          <div className="profile-group">
            <label>EXPERIENCE</label>
            <div className="profile-value">
              <BriefcaseBusiness size={14} />
              {profile.experience || "Fresher"}
            </div>
          </div>
          <div className="profile-group">
            <label>LOCATION PREFERENCE</label>
            <div className="profile-value">
              <MapPin size={14} />
              {profile.location || "Open to anywhere"}
            </div>
          </div>
          <div className="upload-box">
            <div className="upload-icon">
              <FileText size={17} />
            </div>
            <b>Import a resume</b>
            <p>Extract skills for your review. Retention is opt-in.</p>
            <label className="upload-btn">
              {uploading ? (
                <LoaderCircle className="spin" size={14} />
              ) : (
                <Upload size={14} />
              )}{" "}
              {uploading ? "Parsing…" : "Choose resume"}
              <input
                type="file"
                accept=".pdf,.docx,.txt,.md"
                onChange={uploadResume}
                hidden
              />
            </label>
            <small>PDF, DOCX or TXT · 5 MB maximum</small>
          </div>
        </section>
        <section className="how-card">
          <div className="how-head">
            <div className="how-icon">
              <BrainCircuit size={16} />
            </div>
            <div>
              <b>How matching works</b>
              <small>Transparent by design</small>
            </div>
          </div>
          <div className="how-step">
            <span className="stepno">01</span>
            <div>
              <b>Dense + exact retrieval</b>
              <small>Vector search with PostgreSQL full-text.</small>
            </div>
          </div>
          <div className="how-step">
            <span className="stepno">02</span>
            <div>
              <b>Fused ranking</b>
              <small>Skills, experience, preferences, RRF/weighted.</small>
            </div>
          </div>
          <div className="how-step">
            <span className="stepno">03</span>
            <div>
              <b>Evidence-first answers</b>
              <small>Claims link back to source passages.</small>
            </div>
          </div>
          <div className="privacy">
            <Database size={13} /> Account-scoped profile and saved listings.
          </div>
        </section>
        <div className="tip-card">
          <Sparkles size={16} />
          <div>
            <b>Pro tip</b>
            <p>
              Describe the type of work you want to do, not only a job title.
            </p>
          </div>
        </div>
      </aside>
      {showProfile && (
        <div className="modal-backdrop" onClick={() => setShowProfile(false)}>
          <div className="modal" onClick={(e) => e.stopPropagation()}>
            <div className="modal-head">
              <div>
                <div className="eyebrow">PRIVATE CANDIDATE PROFILE</div>
                <h2>Tell us what matters.</h2>
              </div>
              <button onClick={() => setShowProfile(false)}>
                <X size={18} />
              </button>
            </div>
            <label className="field-label">
              Name
              <input
                value={profile.name || ""}
                onChange={(e) =>
                  setProfile((p) => ({ ...p, name: e.target.value }))
                }
              />
            </label>
            <label className="field-label">
              Desired role
              <input
                value={profile.desired_role || ""}
                onChange={(e) =>
                  setProfile((p) => ({ ...p, desired_role: e.target.value }))
                }
                placeholder="e.g. Backend Engineer"
              />
            </label>
            <label className="field-label">
              Experience
              <select
                value={profile.experience || "Fresher"}
                onChange={(e) =>
                  setProfile((p) => ({ ...p, experience: e.target.value }))
                }
              >
                <option>Fresher</option>
                <option>Internship</option>
                <option>0-2 years</option>
                <option>1-3 years</option>
                <option>3+ years</option>
              </select>
            </label>
            <label className="field-label">
              Preferred location
              <input
                value={profile.location || ""}
                onChange={(e) =>
                  setProfile((p) => ({ ...p, location: e.target.value }))
                }
                placeholder="e.g. Remote, Bengaluru"
              />
            </label>
            <label className="field-label">
              Preferred work mode
              <select
                value={profile.work_mode || "Any"}
                onChange={(e) =>
                  setProfile((p) => ({ ...p, work_mode: e.target.value }))
                }
              >
                <option>Any</option>
                <option>Remote</option>
                <option>Hybrid</option>
                <option>On-site</option>
              </select>
            </label>
            <label className="field-label">
              Skills <small>comma separated</small>
              <input
                value={(profile.skills || []).join(", ")}
                onChange={(e) =>
                  setProfile((p) => ({
                    ...p,
                    skills: e.target.value
                      .split(",")
                      .map((x) => x.trim())
                      .filter(Boolean),
                  }))
                }
              />
            </label>
            {resumeText && (
              <label className="retention">
                <input
                  type="checkbox"
                  checked={Boolean(profile.resume_retention_opt_in)}
                  onChange={(e) =>
                    setProfile((p) => ({
                      ...p,
                      resume_retention_opt_in: e.target.checked,
                    }))
                  }
                />{" "}
                I explicitly opt in to retaining the parsed resume text in my
                account. It is off by default.
              </label>
            )}
            <div className="modal-actions">
              <button className="danger" onClick={deleteResume}>
                <Trash2 size={13} /> Delete stored resume
              </button>
              <button className="cancel" onClick={() => setShowProfile(false)}>
                Cancel
              </button>
              <button className="search-submit" onClick={saveProfile}>
                <Check size={15} /> Save preferences
              </button>
            </div>
            <button className="delete-account" onClick={deleteAccount}>
              Delete my account and stored data
            </button>
          </div>
        </div>
      )}
      {selectedJob && (
        <div className="modal-backdrop" onClick={() => setSelectedJob(null)}>
          <div
            className="modal job-detail-modal"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="modal-head">
              <div>
                <div className="eyebrow">
                  {selectedJob.source_name === "synthetic-demo"
                    ? "SYNTHETIC SAMPLE LISTING"
                    : "JOB SOURCE"}
                </div>
                <h2>{selectedJob.title}</h2>
                <p>
                  {selectedJob.company} · {selectedJob.location}
                </p>
              </div>
              <button onClick={() => setSelectedJob(null)}>
                <X size={18} />
              </button>
            </div>
            <div className="detail-tags">
              <span>{selectedJob.work_mode}</span>
              <span>{selectedJob.employment_type}</span>
              <span>{selectedJob.experience}</span>
            </div>
            {selectedJob.ranking_breakdown && (
              <div className="ranking-detail">
                <h3>
                  Why it ranked here · {selectedJob.ranking_breakdown.strategy}
                </h3>
                <p>Relative rank signal only; this is not a probability.</p>
                {selectedJob.ranking_provenance && (
                  <>
                    <div className="rank-row">
                      <span>Final rank</span>
                      <b>#{selectedJob.ranking_provenance.final_rank}</b>
                    </div>
                    <div className="rank-row">
                      <span>
                        First-stage score (
                        {selectedJob.ranking_provenance.first_stage})
                      </span>
                      <b>
                        {selectedJob.ranking_provenance.first_stage_score ==
                        null
                          ? "Not provided"
                          : Number(
                              selectedJob.ranking_provenance.first_stage_score,
                            ).toFixed(4)}
                      </b>
                    </div>
                    <div className="rank-row">
                      <span>Reranker</span>
                      <b>
                        {selectedJob.ranking_provenance.reranker_applied
                          ? selectedJob.ranking_provenance.reranker_model
                          : "Not applied"}
                      </b>
                    </div>
                    {selectedJob.ranking_provenance.reranker_applied && (
                      <div className="rank-row">
                        <span>Cross-Encoder raw output (not probability)</span>
                        <b>
                          {Number(
                            selectedJob.ranking_provenance.reranker_score,
                          ).toFixed(4)}
                        </b>
                      </div>
                    )}
                  </>
                )}
                {Object.entries(
                  selectedJob.ranking_breakdown.components || {},
                ).map(([k, v]) => (
                  <div className="rank-row" key={k}>
                    <span>{k}</span>
                    <b>{v == null ? "Not provided" : Number(v).toFixed(3)}</b>
                  </div>
                ))}
              </div>
            )}
            <h3>Skills on the listing</h3>
            <div className="skill-gap">
              {(selectedJob.skills || []).filter(
                (s) =>
                  !profile.skills?.some(
                    (x) => x.toLowerCase() === s.toLowerCase(),
                  ),
              ).length
                ? `Review these listed skills: ${(selectedJob.skills || []).filter((s) => !profile.skills?.some((x) => x.toLowerCase() === s.toLowerCase())).join(", ")}`
                : "Your saved skills overlap with the listing skills."}
            </div>
            <div className="skill-tags">
              {(selectedJob.skills || []).map((s) => (
                <span key={s} className="skill">
                  {s}
                </span>
              ))}
            </div>
            <h3>Job description</h3>
            <p className="detail-description">{selectedJob.description}</p>
            {selectedJob.source_name === "synthetic-demo" ? (
              <div className="notice">
                This is fictional sample data. It is not a live vacancy and has
                no application link.
              </div>
            ) : (
              <a
                href={selectedJob.source_url}
                target="_blank"
                rel="noreferrer"
                className="apply"
              >
                Open source listing <ExternalLink size={14} />
              </a>
            )}
            <button
              className="why-link"
              onClick={() => {
                setSelectedJob(null);
                whyMatch(selectedJob);
              }}
            >
              <Sparkles size={13} /> Explain fit with cited evidence
            </button>
          </div>
        </div>
      )}
      {authOpen && (
        <AuthPanel
          mode={authMode}
          setMode={setAuthMode}
          email={email}
          setEmail={setEmail}
          password={password}
          setPassword={setPassword}
          name={authName}
          setName={setAuthName}
          busy={authBusy}
          onSubmit={submitAuth}
          onDemo={async () => {
            try {
              const r = await fetch(`${API}/auth/demo`, { method: "POST" });
              if (!r.ok) throw Error();
              await completeAuth(await r.json());
            } catch {
              setNotice(
                "Demo login is only available when the API runs in development mode.",
              );
            }
          }}
        />
      )}
    </div>
  );
}
function AuthPanel({
  mode,
  setMode,
  email,
  setEmail,
  password,
  setPassword,
  name,
  setName,
  busy,
  onSubmit,
  onDemo,
}) {
  return (
    <div className="modal-backdrop">
      <form className="modal auth-modal" onSubmit={onSubmit}>
        <div className="auth-mark">
          <Sparkles size={18} />
        </div>
        <div className="eyebrow">CAREERMATCH AI</div>
        <h2>
          {mode === "register"
            ? "Create your candidate account"
            : "Welcome back"}
        </h2>
        <p>
          Candidate searches, preferences, and saved jobs are scoped to your
          account.
        </p>
        {mode === "register" && (
          <label className="field-label">
            Name
            <input
              required
              value={name}
              onChange={(e) => setName(e.target.value)}
            />
          </label>
        )}
        <label className="field-label">
          Email
          <input
            type="email"
            required
            autoComplete="email"
            value={email}
            onChange={(e) => setEmail(e.target.value)}
          />
        </label>
        <label className="field-label">
          Password
          <input
            type="password"
            required
            minLength={mode === "register" ? 10 : 1}
            autoComplete={
              mode === "register" ? "new-password" : "current-password"
            }
            value={password}
            onChange={(e) => setPassword(e.target.value)}
          />
        </label>
        <button className="search-submit auth-submit" disabled={busy}>
          {busy ? (
            <LoaderCircle className="spin" size={15} />
          ) : (
            <ShieldCheck size={15} />
          )}{" "}
          {mode === "register" ? "Create account" : "Sign in"}
        </button>
        <button
          type="button"
          className="auth-switch"
          onClick={() => setMode(mode === "register" ? "login" : "register")}
        >
          {mode === "register"
            ? "Already registered? Sign in"
            : "New here? Create an account"}
        </button>
        <button type="button" className="auth-demo" onClick={onDemo}>
          Use local demo account
        </button>
        <small className="auth-caution">
          Prototype password auth for local demonstration; use an OIDC provider
          before production.
        </small>
      </form>
    </div>
  );
}
function EvaluationPanel() {
  const [data, setData] = useState(null),
    [busy, setBusy] = useState(true),
    [error, setError] = useState("");
  useEffect(() => {
    apiFetch("/evaluations/runs?limit=5")
      .then(async (r) => {
        if (!r.ok) throw Error("Evaluation report API unavailable");
        setData(await r.json());
      })
      .catch((e) => setError(e.message))
      .finally(() => setBusy(false));
  }, []);
  const latest = data?.runs?.[0];
  const retrieval = latest?.results?.retrieval_metrics;
  const rag = latest?.results?.rag?.metrics;
  return (
    <section className="evaluation-page">
      <div className="eyebrow">
        <span className="eyedot" /> MEASURED SEARCH QUALITY
      </div>
      <h1>
        Evaluation <em>lab.</em>
      </h1>
      <p className="eval-intro">
        Only persisted benchmark runs appear here. No demo or placeholder charts
        are fabricated.
      </p>
      {busy ? (
        <div className="loading">
          <LoaderCircle className="spin" />
          Loading stored runs…
        </div>
      ) : error ? (
        <div className="notice">{error}</div>
      ) : !latest ? (
        <div className="empty eval-empty">
          <ChartNoAxesCombined size={26} />
          <b>No evaluation runs yet</b>
          <span>
            From the backend folder, run <code>python evaluate.py</code> with
            Sentence Transformers active.
          </span>
        </div>
      ) : (
        <>
          <div className="eval-run-meta">
            <span>Run {latest.id.slice(0, 8)}</span>
            <span>{new Date(latest.created_at).toLocaleString()}</span>
            <span>{latest.dataset_version}</span>
            <span>{latest.embedding_model}</span>
          </div>
          <div className="metric-grid">
            {[
              "keyword_only",
              "dense_vector",
              "hybrid_weighted",
              "hybrid_rrf",
              "hybrid_cross_encoder",
            ].map((key) => {
              const m = retrieval?.[key];
              return (
                <article className="metric-card" key={key}>
                  <span>{key.replaceAll("_", " ")}</span>
                  {m?.status ? (
                    <b className="metric-na">{m.status}</b>
                  ) : m ? (
                    <>
                      <b>{Number(m["nDCG@10"]).toFixed(3)}</b>
                      <small>
                        nDCG@10 · R@10 {Number(m["Recall@10"]).toFixed(3)}
                      </small>
                    </>
                  ) : (
                    <b className="metric-na">not reported</b>
                  )}
                </article>
              );
            })}
          </div>
          <div className="eval-table-wrap">
            <h2>Retriever comparison</h2>
            <table>
              <thead>
                <tr>
                  <th>Variant</th>
                  <th>R@5</th>
                  <th>R@10</th>
                  <th>P@10</th>
                  <th>MRR@10</th>
                  <th>nDCG@10</th>
                  <th>p50 / p95 ms</th>
                </tr>
              </thead>
              <tbody>
                {Object.entries(retrieval || {}).map(([name, m]) => (
                  <tr key={name}>
                    <td>{name.replaceAll("_", " ")}</td>
                    {m.status ? (
                      <td colSpan="6">
                        {m.status}: {m.reason || m.error || "not run"}
                      </td>
                    ) : (
                      <>
                        <td>{m["Recall@5"]}</td>
                        <td>{m["Recall@10"]}</td>
                        <td>{m["Precision@10"]}</td>
                        <td>{m["MRR@10"]}</td>
                        <td>{m["nDCG@10"]}</td>
                        <td>
                          {(m.latency_ms || m.end_to_end_latency_ms)?.p50} /{" "}
                          {(m.latency_ms || m.end_to_end_latency_ms)?.p95}
                        </td>
                      </>
                    )}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          {rag && (
            <div className="rag-eval">
              <h2>RAG checks</h2>
              <div className="rag-metrics">
                {[
                  [
                    "Citation reference validity",
                    rag.citation_reference_validity,
                  ],
                  ["Evidence support rate", rag.evidence_support_rate],
                  ["Unsupported claim rate", rag.unsupported_claim_rate],
                  ["Answer term coverage", rag.answer_relevance_term_coverage],
                  ["Abstention accuracy", rag.abstention_accuracy],
                ].map(([n, v]) => (
                  <div key={n}>
                    <span>{n}</span>
                    <b>{Number(v).toFixed(3)}</b>
                  </div>
                ))}
              </div>
            </div>
          )}
          <details className="eval-limits">
            <summary>Dataset and limitations</summary>
            <p>{latest.results.dataset?.limitations}</p>
            <p>
              Embedding:{" "}
              {latest.results.embedding?.model ||
                latest.results.embedding?.backend}{" "}
              · neural: {String(latest.results.embedding?.is_neural_model)} ·
              revision: {latest.results.embedding?.revision || "n/a"}
            </p>
            <p>
              Retrieval latency includes local in-process operations; this is
              not a production load test. Cross-encoder latency is reported
              separately in the JSON report.
            </p>
          </details>
          <a
            className="download-report"
            href="/api/evaluations/latest.json"
            target="_blank"
          >
            Open machine-readable evaluation result <ArrowUpRight size={14} />
          </a>
        </>
      )}
    </section>
  );
}
const logoColors = [
  "#e9eefc",
  "#eaf6ee",
  "#fff1e6",
  "#f5ebfb",
  "#e5f4f3",
  "#fff0f0",
];
function ShieldIcon() {
  return <span className="shield">✓</span>;
}
createRoot(document.getElementById("root")).render(<App />);
