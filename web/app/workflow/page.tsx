"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { ReactNode } from "react";
import styles from "./page.module.css";

const API = process.env.NEXT_PUBLIC_API_BASE || "";

const STEP_KEYS = ["topic", "script", "materials", "storyboard", "render", "package"] as const;
type StepKey = (typeof STEP_KEYS)[number];
const STEP_NAMES: Record<StepKey, string> = {
  topic: "选题与调研",
  script: "脚本与开头钩子",
  materials: "素材准备",
  storyboard: "分镜与白板编排",
  render: "渲染与质检",
  package: "包装与发布",
};
const STATUS_LABEL: Record<string, string> = {
  pending: "待开始",
  running: "执行中",
  waiting: "等待确认",
  done: "已完成",
  error: "出错",
};

type StepStatus = "pending" | "running" | "waiting" | "done" | "error";
type Step = { status: StepStatus; message: string; log: string[]; updated_at?: number };
type Topic = { title: string; hook: string; summary_zh: string; search_keyword: string; risk: string };
type Para = { text: string; whiteboard: string; material: string };
type Script = { hooks: string[]; paragraphs: Para[]; sources: string[]; title: string };
type Material = {
  id: string; para: number; need: string; query?: string; file: string; title: string;
  source_url: string; license: string; artist: string; selected: boolean; origin: string;
};
type Packaging = {
  titles: string[]; description: string; tags: string[]; thumbnail_text: string[];
  pinned_comment: string; chapters: { paragraph: number; label: string; time: string }[];
};
type ReferenceResult = {
  url?: string; status: string; message: string; log: string[];
  meta?: { title?: string; channel?: string; duration?: number; description?: string };
  verdict?: string; shots?: number; avg_shot_s?: number; duration?: number;
  digest?: string; shots_brief?: { index: number; start: number; duration: number; label: string }[];
  report?: string | null; storyboard?: string | null;
};
type PublishResult = {
  status: "uploading" | "done" | "error"; message: string; title?: string; video_id?: string;
  url?: string; privacy?: string; publish_at?: string | null; updated_at?: number;
};
type AutoReview = { status: string; passed: boolean | null; checks: unknown[]; note: string };
type Workflow = {
  id: string; seed: string; title: string; mode: "manual" | "auto";
  created_at: number; updated_at: number;
  steps: Record<StepKey, Step>;
  topics: Topic[]; topic: Topic | null; topic_index: number | null;
  script: Script | null; script_text: string; script_approved: boolean;
  materials: Material[]; materials_searched: boolean; materials_approved: boolean;
  job: { id: string; status: string; stage: string; progress: number } | null;
  cs_job_id: string | null;
  gallery: { name: string; page: number; url: string }[];
  final_video: string | null; qc_sheet: string | null;
  para_starts: number[]; duration: number; overlays_applied: number;
  packaging: Packaging | null; done: boolean;
  reference: ReferenceResult | null; publish: PublishResult | null; auto_review: AutoReview | null;
};
type Summary = {
  id: string; title: string; seed: string; mode: string; created_at: number; updated_at: number;
  done: boolean; steps: Record<StepKey, StepStatus>;
};

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API}${path}`, { cache: "no-store", ...init });
  const text = await res.text();
  let data: any = null;
  try { data = text ? JSON.parse(text) : null; } catch { data = null; }
  if (!res.ok) throw new Error(data?.detail || `请求失败（${res.status}）`);
  return data as T;
}

function Pill({ status }: { status: string }) {
  return <span className={`${styles.pill} ${styles["pill_" + status] || ""}`}>{STATUS_LABEL[status] || status}</span>;
}

function StepCard({ no, title, step, children }: { no: string; title: string; step: Step | undefined; children: ReactNode }) {
  const status = step?.status || "pending";
  const log = step?.log || [];
  return (
    <section id={`step-${no}`} className={`${styles.stepCard} ${styles["step" + status.charAt(0).toUpperCase() + status.slice(1)] || ""}`}>
      <header className={styles.stepHead}>
        <div className={styles.stepNo}>{no}</div>
        <div className={styles.stepTitle}>
          <h2>{title}</h2>
          {step?.message && <p>{step.message}</p>}
        </div>
        <Pill status={status} />
      </header>
      <div className={styles.stepBody}>{children}</div>
      {log.length > 0 && (
        <details className={styles.logBox}>
          <summary>执行记录（{log.length}）</summary>
          <ul>{log.slice(-14).map((line, i) => <li key={i}>{line}</li>)}</ul>
        </details>
      )}
    </section>
  );
}

function CopyButton({ text, label = "复制" }: { text: string; label?: string }) {
  const [ok, setOk] = useState(false);
  return (
    <button
      type="button"
      className={styles.copyBtn}
      onClick={() => {
        navigator.clipboard?.writeText(text).then(() => {
          setOk(true);
          setTimeout(() => setOk(false), 1500);
        }).catch(() => {});
      }}
    >
      {ok ? "已复制" : label}
    </button>
  );
}

export default function WorkflowPage() {
  const [list, setList] = useState<Summary[]>([]);
  const [wf, setWf] = useState<Workflow | null>(null);
  const currentIdRef = useRef<string | null>(null);
  const [seed, setSeed] = useState("");
  const [newMode, setNewMode] = useState<"manual" | "auto">("manual");
  const [action, setAction] = useState("");
  const [error, setError] = useState("");
  const [customTitle, setCustomTitle] = useState("");
  const [customHook, setCustomHook] = useState("");
  const [scriptDraft, setScriptDraft] = useState("");
  const [picked, setPicked] = useState<Set<string>>(new Set());
  const [lightbox, setLightbox] = useState<string | null>(null);
  const fileRef = useRef<HTMLInputElement | null>(null);
  const [uploadFile, setUploadFile] = useState<File | null>(null);
  const [uploadPara, setUploadPara] = useState(0);
  const [uploadLabel, setUploadLabel] = useState("");
  const [refUrl, setRefUrl] = useState("");
  const [refUploadFile, setRefUploadFile] = useState<File | null>(null);
  const refFileRef = useRef<HTMLInputElement | null>(null);
  const [ytStatus, setYtStatus] = useState<{ connected: boolean; channel_title?: string; channel_id?: string; message?: string } | null>(null);
  const [ytAuthUrl, setYtAuthUrl] = useState("");
  const [ytRedirect, setYtRedirect] = useState("");
  const [ytBusy, setYtBusy] = useState(false);
  const [pubTitle, setPubTitle] = useState("");
  const [pubDesc, setPubDesc] = useState("");
  const [pubTags, setPubTags] = useState("");
  const [pubPrivacy, setPubPrivacy] = useState("public");
  const [pubAt, setPubAt] = useState("");

  const reloadList = useCallback(async () => {
    try {
      const data = await request<{ items: Summary[] }>("/api/workflow");
      setList(data.items || []);
    } catch {
      /* 后端未启动时保持现状 */
    }
  }, []);

  const refresh = useCallback(async (id: string) => {
    try {
      const data = await request<Workflow>(`/api/workflow/${id}`);
      if (currentIdRef.current === id) setWf(data);
    } catch {
      /* ignore transient errors */
    }
  }, []);

  const selectWf = useCallback(async (id: string) => {
    currentIdRef.current = id;
    setError("");
    setCustomTitle("");
    try {
      const data = await request<Workflow>(`/api/workflow/${id}`);
      setWf(data);
      const url = new URL(window.location.href);
      url.searchParams.set("id", id);
      window.history.replaceState(null, "", url.toString());
    } catch (err) {
      setError(err instanceof Error ? err.message : "加载工作流失败");
    }
  }, []);

  useEffect(() => {
    void (async () => {
      await reloadList();
      const id = new URLSearchParams(window.location.search).get("id");
      if (id) void selectWf(id);
    })();
  }, [reloadList, selectWf]);

  useEffect(() => {
    if (!wf) return;
    setPicked(new Set((wf.materials || []).filter((m) => m.selected).map((m) => m.id)));
  }, [wf?.id, wf?.materials, wf?.materials_approved]);

  const loadYtStatus = useCallback(async () => {
    try {
      const data = await request<{ connected: boolean; channel_title?: string; channel_id?: string; message?: string }>("/api/workflow/youtube/status");
      setYtStatus(data);
    } catch {
      /* ignore */
    }
  }, []);

  useEffect(() => {
    void loadYtStatus();
  }, [loadYtStatus]);

  useEffect(() => {
    setPubTitle("");
    setPubDesc("");
    setPubTags("");
    setPubAt("");
    setPubPrivacy("public");
    setRefUrl("");
  }, [wf?.id]);

  useEffect(() => {
    const p = wf?.packaging;
    if (!p) return;
    setPubTitle((prev) => prev || (p.titles?.[0] || wf?.title || ""));
    setPubDesc((prev) => prev || p.description || "");
    setPubTags((prev) => prev || (p.tags || []).join(", "));
  }, [wf?.packaging, wf?.title]);

  useEffect(() => {
    if (!wf) return;
    setScriptDraft(wf.script_text || "");
  }, [wf?.id, wf?.script_text]);

  const isLive = useMemo(() => {
    if (!wf) return false;
    const runningStep = STEP_KEYS.some((k) => wf.steps[k]?.status === "running");
    const jobLive = !!wf.job && ["queued", "running"].includes(wf.job.status);
    const refLive = !!wf.reference && ["starting", "downloading", "running"].includes(wf.reference.status);
    const pubLive = !!wf.publish && wf.publish.status === "uploading";
    return runningStep || jobLive || refLive || pubLive;
  }, [wf]);

  useEffect(() => {
    if (!wf || !isLive) return;
    const id = wf.id;
    const timer = setInterval(() => {
      void refresh(id);
      void reloadList();
    }, 2500);
    return () => clearInterval(timer);
  }, [wf, isLive, refresh, reloadList]);

  const createWorkflow = async () => {
    if (!seed.trim()) {
      setError("先写一个方向或选题");
      return;
    }
    setAction("create");
    setError("");
    try {
      const data = await request<Workflow>("/api/workflow", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ seed: seed.trim(), mode: newMode }),
      });
      currentIdRef.current = data.id;
      setWf(data);
      setSeed("");
      const url = new URL(window.location.href);
      url.searchParams.set("id", data.id);
      window.history.replaceState(null, "", url.toString());
      await reloadList();
    } catch (err) {
      setError(err instanceof Error ? err.message : "新建工作流失败");
    } finally {
      setAction("");
    }
  };

  const postAction = async (path: string, body?: unknown) => {
    setAction(path);
    setError("");
    try {
      const data = await request<Workflow>(path, {
        method: "POST",
        headers: body !== undefined ? { "Content-Type": "application/json" } : undefined,
        body: body !== undefined ? JSON.stringify(body) : undefined,
      });
      if (data?.id) setWf(data);
      await reloadList();
    } catch (err) {
      setError(err instanceof Error ? err.message : "操作失败");
    } finally {
      setAction("");
    }
  };

  const deleteWorkflow = async () => {
    if (!wf) return;
    if (!window.confirm(`确定删除工作流「${wf.title}」吗？已生成的图片和视频文件也会一起删除。`)) return;
    setAction("delete");
    try {
      await request(`/api/workflow/${wf.id}`, { method: "DELETE" });
      currentIdRef.current = null;
      setWf(null);
      const url = new URL(window.location.href);
      url.searchParams.delete("id");
      window.history.replaceState(null, "", url.toString());
      await reloadList();
    } catch (err) {
      setError(err instanceof Error ? err.message : "删除失败");
    } finally {
      setAction("");
    }
  };

  const uploadMaterial = async () => {
    if (!wf || !uploadFile) return;
    setAction("upload");
    setError("");
    const fd = new FormData();
    fd.append("file", uploadFile);
    fd.append("para", String(uploadPara));
    fd.append("label", uploadLabel);
    try {
      const data = await request<Workflow>(`/api/workflow/${wf.id}/upload-material`, { method: "POST", body: fd });
      setWf(data);
      setUploadFile(null);
      setUploadLabel("");
      if (fileRef.current) fileRef.current.value = "";
    } catch (err) {
      setError(err instanceof Error ? err.message : "上传素材失败");
    } finally {
      setAction("");
    }
  };

  const runReference = async () => {
    if (!wf || !refUrl.trim()) return;
    setAction("reference");
    setError("");
    try {
      const data = await request<Workflow>(`/api/workflow/${wf.id}/reference`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ url: refUrl.trim() }),
      });
      setWf(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : "启动参考视频拆解失败");
    } finally {
      setAction("");
    }
  };

  const uploadReference = async () => {
    if (!wf || !refUploadFile) return;
    setAction("reference");
    setError("");
    const fd = new FormData();
    fd.append("file", refUploadFile);
    try {
      const data = await request<Workflow>(`/api/workflow/${wf.id}/reference/upload`, { method: "POST", body: fd });
      setWf(data);
      setRefUploadFile(null);
      if (refFileRef.current) refFileRef.current.value = "";
    } catch (err) {
      setError(err instanceof Error ? err.message : "上传参考视频失败");
    } finally {
      setAction("");
    }
  };

  const startYtAuth = async () => {
    setYtBusy(true);
    setError("");
    try {
      const data = await request<{ url: string }>("/api/workflow/youtube/auth-url", { method: "POST" });
      setYtAuthUrl(data.url);
      window.open(data.url, "_blank", "noopener");
    } catch (err) {
      setError(err instanceof Error ? err.message : "生成授权链接失败");
    } finally {
      setYtBusy(false);
    }
  };

  const exchangeYt = async () => {
    if (!ytRedirect.trim()) return;
    setYtBusy(true);
    setError("");
    try {
      const data = await request<{ connected: boolean; channel_title?: string; channel_id?: string; message?: string }>("/api/workflow/youtube/exchange", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ redirect_url: ytRedirect.trim() }),
      });
      setYtStatus(data);
      if (data.connected) {
        setYtAuthUrl("");
        setYtRedirect("");
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "完成授权失败");
    } finally {
      setYtBusy(false);
    }
  };

  const publishNow = async () => {
    if (!wf) return;
    await postAction(`/api/workflow/${wf.id}/publish`, {
      title: pubTitle.trim(),
      description: pubDesc,
      tags: pubTags.split(",").map((s) => s.trim()).filter(Boolean),
      privacy: pubPrivacy,
      publish_at: pubAt,
    });
  };

  const step = (key: StepKey) => wf?.steps?.[key];
  const busy = action !== "";

  return (
    <main className={styles.page}>
      <header className={styles.topbar}>
        <div>
          <p className={styles.eyebrow}>POCKET TAKE · ENGLISH WHITEBOARD WORKFLOW</p>
          <h1>Pocket Take · 英文时政视频工作流</h1>
        </div>
        <a className={styles.brandLink} href="/">← 返回白板工坊</a>
      </header>

      <div className={styles.layout}>
        <aside className={styles.sidebar}>
          <section className={styles.newCard}>
            <h2>新建工作流</h2>
            <textarea
              placeholder="输入一个方向或选题，例如：为什么霍尔木兹海峡影响全球油价 / 美国中期选举后的贸易政策走向"
              value={seed}
              onChange={(e) => setSeed(e.target.value)}
            />
            <div className={styles.modeRow}>
              <button type="button" className={`${styles.modeBtn} ${newMode === "manual" ? styles.modeBtnOn : ""}`} onClick={() => setNewMode("manual")}>
                手动执行
              </button>
              <button type="button" className={`${styles.modeBtn} ${newMode === "auto" ? styles.modeBtnOn : ""}`} onClick={() => setNewMode("auto")}>
                自动执行
              </button>
            </div>
            <button type="button" className={`${styles.primary} ${styles.small}`} onClick={createWorkflow} disabled={busy}>
              {action === "create" ? "创建中…" : "新建工作流"}
            </button>
            <p className={styles.hint} style={{ marginTop: 8 }}>
              自动执行会一路推进到下一个需要你确认的关口（选题、脚本、素材、质检、包装）。
            </p>
          </section>

          <section className={styles.listCard}>
            <h2>工作流列表</h2>
            {list.length === 0 && <p className={styles.listEmpty}>还没有工作流。</p>}
            {list.map((item) => (
              <button
                key={item.id}
                type="button"
                className={`${styles.listItem} ${wf?.id === item.id ? styles.listItemOn : ""}`}
                onClick={() => void selectWf(item.id)}
              >
                <strong>{item.title}</strong>
                <div className={styles.listMeta}>
                  <span>{item.mode === "auto" ? "自动" : "手动"}</span>
                  <span>{item.done ? "已完成" : new Date((item.updated_at || 0) * 1000).toLocaleString("zh-CN", { month: "numeric", day: "numeric", hour: "2-digit", minute: "2-digit" })}</span>
                </div>
                <div className={styles.dots}>
                  {STEP_KEYS.map((k) => {
                    const st = item.steps?.[k] || "pending";
                    const cls = st === "done" ? styles.dotDone : st === "waiting" ? styles.dotWaiting : st === "running" ? styles.dotRunning : st === "error" ? styles.dotError : styles.dot;
                    return <span key={k} className={cls} title={STEP_NAMES[k] + "：" + (STATUS_LABEL[st] || st)} />;
                  })}
                </div>
              </button>
            ))}
          </section>
        </aside>

        <section className={styles.mainCol}>
          {error && <div className={styles.errorBar}>{error}</div>}

          {!wf && (
            <div className={styles.emptyMain}>
              左侧新建一个工作流，或在列表里选一个已有的。<br />
              流程：选题与调研 → 脚本与开头钩子 → 素材准备 → 分镜与白板编排 → 渲染与质检 → 包装与发布。
            </div>
          )}

          {wf && (
            <>
              <div className={styles.wfHead}>
                <div style={{ minWidth: 0 }}>
                  <p className={styles.eyebrow}>WORKFLOW · {wf.id}</p>
                  <h2>{wf.title}</h2>
                  <p className={styles.seedLine}>方向：{wf.seed || "（未填写，由模型自选）"}</p>
                </div>
                <div className={styles.modeSwitch}>
                  <button type="button" className={`${styles.modeBtn} ${wf.mode === "manual" ? styles.modeBtnOn : ""}`} onClick={() => postAction(`/api/workflow/${wf.id}/mode`, { mode: "manual" })} disabled={busy}>
                    手动
                  </button>
                  <button type="button" className={`${styles.modeBtn} ${wf.mode === "auto" ? styles.modeBtnOn : ""}`} onClick={() => postAction(`/api/workflow/${wf.id}/mode`, { mode: "auto" })} disabled={busy}>
                    自动执行
                  </button>
                  <button type="button" className={styles.delBtn} onClick={deleteWorkflow} disabled={busy}>
                    删除
                  </button>
                </div>
              </div>

              <nav className={styles.rail}>
                {STEP_KEYS.map((k, i) => {
                  const st = step(k)?.status || "pending";
                  const cls = st === "done" ? styles.chipDone : st === "waiting" ? styles.chipWaiting : st === "running" ? styles.chipRunning : st === "error" ? styles.chipError : "";
                  return (
                    <a key={k} href={`#step-${i + 1}`} className={`${styles.chip} ${cls}`}>
                      {i + 1}. {STEP_NAMES[k]}
                    </a>
                  );
                })}
              </nav>

              {/* ---------- step 1 ---------- */}
              <StepCard no="1" title="选题与调研" step={step("topic")}>
                <p className={styles.hint}>当前方向：{wf.seed || "（未填写）"}</p>
                {wf.topics.length === 0 && (
                  <div className={styles.btnRow}>
                    <button type="button" className={styles.primary} onClick={() => postAction(`/api/workflow/${wf.id}/run`, { step: "topic" })} disabled={busy || step("topic")?.status === "running"}>
                      生成 4 个选题候选
                    </button>
                    {step("topic")?.status === "running" && <span className={styles.hint}>正在生成，请稍候…</span>}
                  </div>
                )}
                {wf.topics.length > 0 && (
                  <>
                    <div className={styles.topicList}>
                      {wf.topics.map((t, i) => (
                        <article key={i} className={`${styles.topicCard} ${wf.topic_index === i ? styles.topicChosen : ""}`}>
                          <div className={styles.topicTop}>
                            <span className={styles.topicIdx}>#{i + 1}</span>
                            <h3>{t.title}</h3>
                          </div>
                          <p className={styles.hook}>“{t.hook}”</p>
                          <p>{t.summary_zh}</p>
                          <div className={styles.metaRow}>
                            <span>搜索词：{t.search_keyword || "—"}</span>
                            <span>风险：{t.risk || "低"}</span>
                          </div>
                          <button
                            type="button"
                            className={`${wf.topic_index === i ? styles.primary : styles.ghost} ${styles.small}`}
                            onClick={() => postAction(`/api/workflow/${wf.id}/select-topic`, { index: i })}
                            disabled={busy || wf.topic_index === i}
                          >
                            {wf.topic_index === i ? "已选中" : "选这个选题"}
                          </button>
                        </article>
                      ))}
                    </div>
                    <div className={styles.btnRow}>
                      <button type="button" className={`${styles.ghost} ${styles.small}`} onClick={() => postAction(`/api/workflow/${wf.id}/run`, { step: "topic" })} disabled={busy || step("topic")?.status === "running"}>
                        重新生成选题候选
                      </button>
                    </div>
                  </>
                )}
                <div className={styles.customTopic}>
                  <input placeholder="或者直接输入自己的选题标题（英文）" value={customTitle} onChange={(e) => setCustomTitle(e.target.value)} />
                  <input placeholder="可选：自己的开头钩子" value={customHook} onChange={(e) => setCustomHook(e.target.value)} style={{ flex: 2 }} />
                  <button
                    type="button"
                    className={`${styles.ghost} ${styles.small}`}
                    onClick={() => postAction(`/api/workflow/${wf.id}/set-topic`, { title: customTitle.trim(), hook: customHook.trim() })}
                    disabled={busy || !customTitle.trim()}
                  >
                    用自己的选题
                  </button>
                </div>

                <div className={styles.refBox}>
                  <h3>参考视频拆解（rea-video）— 可选</h3>
                  <p className={styles.hint}>
                    默认由 AI 自己找可讨论的选题；也可以给一条参考视频，让 rea-video 拆解镜头 / 运镜 / 制作方式，结果和拆解记录留在页面上，并按它生成原创选题。
                  </p>
                  <div className={styles.customTopic}>
                    <input placeholder="粘贴 YouTube 参考视频链接" value={refUrl} onChange={(e) => setRefUrl(e.target.value)} />
                    <button type="button" className={`${styles.ghost} ${styles.small}`} onClick={runReference} disabled={busy || !refUrl.trim()}>
                      用 rea-video 拆解
                    </button>
                  </div>
                  <div className={styles.uploadRow}>
                    <span>或上传本地参考视频：</span>
                    <input ref={refFileRef} type="file" accept="video/*" onChange={(e) => setRefUploadFile(e.target.files?.[0] || null)} />
                    <button type="button" className={`${styles.ghost} ${styles.small}`} onClick={uploadReference} disabled={busy || !refUploadFile}>
                      上传并拆解
                    </button>
                  </div>
                  {wf.reference && (
                    <div className={styles.refResult}>
                      <p>
                        <strong>
                          {wf.reference.status === "done" ? "拆解完成" : wf.reference.status === "error" ? "拆解失败" : "拆解中…"}
                        </strong>{" "}
                        {wf.reference.message}
                      </p>
                      {wf.reference.meta?.title && (
                        <p className={styles.hint}>
                          {wf.reference.meta.title}{wf.reference.meta.channel ? ` · ${wf.reference.meta.channel}` : ""}
                        </p>
                      )}
                      {wf.reference.verdict && <p className={styles.hint}>{wf.reference.verdict}</p>}
                      {wf.reference.storyboard && (
                        <img
                          className={styles.refStoryboard}
                          src={`${API}/api/workflow/${wf.id}/file/${wf.reference.storyboard}?v=${Math.round(wf.updated_at || 0)}`}
                          alt="参考视频分镜总览"
                          onClick={() => setLightbox(`${API}/api/workflow/${wf.id}/file/${wf.reference?.storyboard}`)}
                        />
                      )}
                      <div className={styles.btnRow}>
                        {wf.reference.report && (
                          <a className={styles.copyBtn} href={`${API}/api/workflow/${wf.id}/file/${wf.reference.report}`} target="_blank" rel="noreferrer">
                            打开完整拆解报告
                          </a>
                        )}
                      </div>
                      {wf.reference.digest && (
                        <details className={styles.scriptToggle}>
                          <summary>拆解摘要（{wf.reference.shots} 个镜头）</summary>
                          <pre className={styles.refDigest}>{wf.reference.digest}</pre>
                        </details>
                      )}
                      {wf.reference.log?.length > 0 && (
                        <details className={styles.logBox}>
                          <summary>拆解记录（{wf.reference.log.length}）</summary>
                          <ul>{wf.reference.log.slice(-10).map((line, i) => <li key={i}>{line}</li>)}</ul>
                        </details>
                      )}
                      {wf.reference.status === "done" && (
                        <p className={styles.hint}>拆解已就绪：现在重新生成选题候选，会带上这份拆解摘要。</p>
                      )}
                    </div>
                  )}
                </div>
              </StepCard>

              {/* ---------- step 2 ---------- */}
              <StepCard no="2" title="脚本与开头钩子" step={step("script")}>
                {!wf.topic && <p className={styles.hint}>请先在第一步选择一个选题。</p>}
                {wf.topic && !wf.script && (
                  <div className={styles.btnRow}>
                    <button type="button" className={styles.primary} onClick={() => postAction(`/api/workflow/${wf.id}/run`, { step: "script" })} disabled={busy || step("script")?.status === "running"}>
                      生成脚本
                    </button>
                    {step("script")?.status === "running" && <span className={styles.hint}>正在写脚本，通常需要 1–3 分钟…</span>}
                  </div>
                )}
                {wf.script && (
                  <>
                    {wf.script.hooks?.length > 0 && (
                      <div className={styles.hooksBox}>
                        <h3>开头钩子候选</h3>
                        <ol>
                          {wf.script.hooks.map((h, i) => <li key={i}>{h}</li>)}
                        </ol>
                      </div>
                    )}
                    <div className={styles.paraList}>
                      {wf.script.paragraphs.map((p, i) => (
                        <article key={i} className={styles.paraCard}>
                          <div className={styles.paraLabel}>PARAGRAPH {i + 1}</div>
                          <p className={styles.paraText}>{p.text}</p>
                          <div className={styles.noteRow}>
                            {p.whiteboard && <span className={styles.noteTag}>白板：{p.whiteboard}</span>}
                            {p.material && <span className={`${styles.noteTag} ${styles.noteTagMaterial}`}>真实素材：{p.material}</span>}
                          </div>
                        </article>
                      ))}
                    </div>
                    {wf.script.sources?.length > 0 && (
                      <p className={styles.sourceLine}>来源 / 核查线索：{wf.script.sources.join("；")}</p>
                    )}
                    <details className={styles.scriptToggle}>
                      <summary>查看 / 编辑全文脚本（{wf.script_text.split(/\s+/).filter(Boolean).length} 词）</summary>
                      <textarea className={styles.scriptArea} value={scriptDraft} onChange={(e) => setScriptDraft(e.target.value)} style={{ marginTop: 8 }} />
                      <div className={styles.btnRow} style={{ marginTop: 8 }}>
                        <button type="button" className={`${styles.ghost} ${styles.small}`} onClick={() => postAction(`/api/workflow/${wf.id}/save-script`, { text: scriptDraft })} disabled={busy || scriptDraft === wf.script_text}>
                          保存修改
                        </button>
                        <span className={styles.hint}>段落之间用空行分隔。</span>
                      </div>
                    </details>
                    <div className={styles.btnRow}>
                      <button
                        type="button"
                        className={styles.primary}
                        onClick={() => postAction(`/api/workflow/${wf.id}/approve-script`)}
                        disabled={busy || wf.script_approved}
                      >
                        {wf.script_approved ? "脚本已确认" : "确认脚本，进入素材准备"}
                      </button>
                      <button type="button" className={`${styles.ghost} ${styles.small}`} onClick={() => postAction(`/api/workflow/${wf.id}/run`, { step: "script" })} disabled={busy || step("script")?.status === "running"}>
                        重新生成脚本
                      </button>
                    </div>
                  </>
                )}
              </StepCard>

              {/* ---------- step 3 ---------- */}
              <StepCard no="3" title="素材准备" step={step("materials")}>
                {!wf.script && <p className={styles.hint}>先生成脚本。</p>}
                {wf.script && (
                  <>
                    <div className={styles.btnRow}>
                      <button type="button" className={styles.primary} onClick={() => postAction(`/api/workflow/${wf.id}/run`, { step: "materials" })} disabled={busy || step("materials")?.status === "running"}>
                        {wf.materials_searched ? "重新查找素材候选" : "查找素材候选"}
                      </button>
                      <span className={styles.hint}>按脚本里标了「真实素材」的段落搜索（Openverse / Wikimedia），勾选后会在成片对应段落叠加显示。</span>
                    </div>
                    {wf.materials.length > 0 && (
                      <div className={styles.materialsGrid}>
                        {wf.materials.map((m) => {
                          const on = picked.has(m.id);
                          return (
                            <div
                              key={m.id}
                              className={`${styles.matCard} ${on ? styles.matSelected : ""}`}
                              onClick={() => {
                                setPicked((prev) => {
                                  const next = new Set(prev);
                                  if (next.has(m.id)) next.delete(m.id);
                                  else next.add(m.id);
                                  return next;
                                });
                              }}
                            >
                              <img className={styles.matThumb} src={`${API}/api/workflow/${wf.id}/file/${m.file}`} alt={m.title || m.need} />
                              <div className={styles.matBody}>
                                <span className={styles.matNeed}>第 {m.para + 1} 段 · {m.need}</span>
                                <span className={styles.matTitle}>{m.title || "（无标题）"}</span>
                                <span className={styles.matMeta}>{m.license || "许可未知"}{m.artist ? ` · ${m.artist}` : ""}</span>
                                <label className={styles.matCheck} onClick={(e) => e.stopPropagation()}>
                                  <input
                                    type="checkbox"
                                    checked={on}
                                    onChange={() => {
                                      setPicked((prev) => {
                                        const next = new Set(prev);
                                        if (next.has(m.id)) next.delete(m.id);
                                        else next.add(m.id);
                                        return next;
                                      });
                                    }}
                                  />
                                  用这张
                                </label>
                              </div>
                            </div>
                          );
                        })}
                      </div>
                    )}
                    {wf.materials_searched && wf.materials.length === 0 && (
                      <p className={styles.hint}>没有找到候选素材，可以上传自己的图片，或直接确认空素材跳过。</p>
                    )}
                    <div className={styles.uploadRow}>
                      <span>上传自己的图片（照片 / 表情包）：</span>
                      <input
                        ref={fileRef}
                        type="file"
                        accept="image/png,image/jpeg,image/webp,image/gif"
                        onChange={(e) => setUploadFile(e.target.files?.[0] || null)}
                      />
                      <select value={uploadPara} onChange={(e) => setUploadPara(Number(e.target.value))}>
                        {(wf.script.paragraphs || []).map((p, i) => (
                          <option key={i} value={i}>第 {i + 1} 段：{(p.text || "").slice(0, 24)}…</option>
                        ))}
                      </select>
                      <input type="text" placeholder="备注（如：表情包-震惊）" value={uploadLabel} onChange={(e) => setUploadLabel(e.target.value)} />
                      <button type="button" className={`${styles.ghost} ${styles.small}`} onClick={uploadMaterial} disabled={busy || !uploadFile}>
                        {action === "upload" ? "上传中…" : "上传素材"}
                      </button>
                    </div>
                    <div className={styles.btnRow}>
                      <button
                        type="button"
                        className={styles.primary}
                        onClick={() => postAction(`/api/workflow/${wf.id}/select-materials`, { ids: Array.from(picked) })}
                        disabled={busy}
                      >
                        确认素材（已选 {picked.size} 张），继续
                      </button>
                    </div>
                  </>
                )}
              </StepCard>

              {/* ---------- step 4 ---------- */}
              <StepCard no="4" title="分镜与白板编排" step={step("storyboard")}>
                {!wf.script_approved && <p className={styles.hint}>请先在第二步确认脚本。</p>}
                {wf.script_approved && (
                  <>
                    <div className={styles.btnRow}>
                      <button type="button" className={styles.primary} onClick={() => postAction(`/api/workflow/${wf.id}/run`, { step: "storyboard" })} disabled={busy || step("storyboard")?.status === "running" || !!wf.job && ["queued", "running"].includes(wf.job.status)}>
                        开始制作（配音 → 分镜 → 元素插画 → 渲染）
                      </button>
                      <span className={styles.hint}>提交给白板引擎后自动执行，进度会实时显示。</span>
                    </div>
                    {wf.job && (
                      <div className={styles.progress}>
                        <i style={{ width: `${wf.job.progress || 0}%` }} />
                        <span>{wf.job.stage || wf.job.status} · {wf.job.progress || 0}%</span>
                      </div>
                    )}
                    {wf.gallery.length > 0 && (
                      <>
                        <p className={styles.hint}>已生成 {wf.gallery.length} 张元素插画（点击放大）：</p>
                        <div className={styles.gallery}>
                          {wf.gallery.map((g) => (
                            <button key={g.name} type="button" className={styles.galleryItem} onClick={() => setLightbox(`${API}${g.url}`)}>
                              <img src={`${API}${g.url}`} alt={`元素图 ${g.name}`} loading="lazy" />
                              <span>#{g.page}</span>
                            </button>
                          ))}
                        </div>
                      </>
                    )}
                  </>
                )}
              </StepCard>

              {/* ---------- step 5 ---------- */}
              <StepCard no="5" title="渲染与质检" step={step("render")}>
                {!wf.final_video && <p className={styles.hint}>成片生成后会显示在这里。</p>}
                {wf.final_video && (
                  <>
                    <video className={styles.videoBox} controls src={`${API}/api/workflow/${wf.id}/file/${wf.final_video}?v=${Math.round(wf.updated_at || 0)}`} />
                    <div className={styles.btnRow}>
                      <span className={styles.hint}>
                        时长 {Number(wf.duration || 0).toFixed(1)} 秒{wf.overlays_applied ? ` · 已叠加 ${wf.overlays_applied} 张素材` : " · 未叠加素材"}
                      </span>
                      <a className={styles.copyBtn} href={`${API}/api/workflow/${wf.id}/file/${wf.final_video}`} download>
                        下载成片
                      </a>
                    </div>
                    {wf.qc_sheet && (
                      <div>
                        <p className={styles.hint}>质检抽帧（均匀 12 帧，点击放大）：</p>
                        <img className={styles.qcImg} src={`${API}/api/workflow/${wf.id}/file/${wf.qc_sheet}?v=${Math.round(wf.updated_at || 0)}`} alt="质检抽帧" onClick={() => setLightbox(`${API}/api/workflow/${wf.id}/file/${wf.qc_sheet}?v=${Math.round(wf.updated_at || 0)}`)} />
                      </div>
                    )}
                    <div className={styles.btnRow}>
                      <button type="button" className={styles.primary} onClick={() => postAction(`/api/workflow/${wf.id}/approve-qc`)} disabled={busy || step("render")?.status === "done"}>
                        {step("render")?.status === "done" ? "质检已通过" : "质检通过，进入包装"}
                      </button>
                    </div>
                    <div className={styles.autoReview}>
                      <strong>自动审核（占位 · 待接入）</strong>
                      <p className={styles.hint}>
                        {wf.auto_review?.note || "自动审核占位：后续接入；满足质量要求才允许发布，不满足不发布。当前以人工质检通过为准。"}
                      </p>
                    </div>
                  </>
                )}
              </StepCard>

              {/* ---------- step 6 ---------- */}
              <StepCard no="6" title="包装与发布" step={step("package")}>
                {step("render")?.status !== "done" && <p className={styles.hint}>先完成上一步质检。</p>}
                {step("render")?.status === "done" && (
                  <>
                    {!wf.packaging && (
                      <button type="button" className={styles.primary} onClick={() => postAction(`/api/workflow/${wf.id}/run`, { step: "package" })} disabled={busy || step("package")?.status === "running"}>
                        生成包装信息（标题 / 简介 / 标签 / 封面字 / 章节）
                      </button>
                    )}
                    {wf.packaging && (
                      <>
                        <div className={styles.packBlock}>
                          <h3>标题候选</h3>
                          {wf.packaging.titles?.length ? (
                            <ol className={styles.packTitles}>
                              {wf.packaging.titles.map((t, i) => <li key={i}>{t}</li>)}
                            </ol>
                          ) : <p>（模型没有给出标题）</p>}
                        </div>
                        <div className={styles.packBlock}>
                          <h3>简介 <CopyButton text={wf.packaging.description || ""} /></h3>
                          <pre>{wf.packaging.description || "—"}</pre>
                        </div>
                        {wf.packaging.chapters?.length > 0 && (
                          <div className={styles.packBlock}>
                            <h3>章节</h3>
                            <pre>{wf.packaging.chapters.map((c) => `${c.time || "0:00"} ${c.label}`).join("\n")}</pre>
                          </div>
                        )}
                        <div className={styles.packBlock}>
                          <h3>封面文字</h3>
                          <p>{(wf.packaging.thumbnail_text || []).join(" ｜ ")}</p>
                          <h3 style={{ marginTop: 8 }}>标签</h3>
                          <div className={styles.tagList}>
                            {(wf.packaging.tags || []).map((t) => <span key={t} className={styles.tag}>{t}</span>)}
                          </div>
                          {wf.packaging.pinned_comment && (
                            <>
                              <h3 style={{ marginTop: 8 }}>置顶评论</h3>
                              <p>{wf.packaging.pinned_comment}</p>
                            </>
                          )}
                        </div>
                        <div className={styles.btnRow}>
                          <button type="button" className={styles.primary} onClick={() => postAction(`/api/workflow/${wf.id}/finish`)} disabled={busy || wf.done}>
                            {wf.done ? "已完成" : "确认完成"}
                          </button>
                          <button type="button" className={`${styles.ghost} ${styles.small}`} onClick={() => postAction(`/api/workflow/${wf.id}/run`, { step: "package" })} disabled={busy || step("package")?.status === "running"}>
                            重新生成包装信息
                          </button>
                        </div>
                      </>
                    )}

                    <div className={styles.publishBox}>
                      <h3>发布到 YouTube</h3>
                      {ytStatus?.connected ? (
                        <p className={styles.ytOk}>已连接频道：{ytStatus.channel_title}（{ytStatus.channel_id}）</p>
                      ) : (
                        <div className={styles.authBox}>
                          <p className={styles.hint}>YouTube 未授权：{ytStatus?.message || "尚未连接频道"}</p>
                          <div className={styles.btnRow}>
                            <button type="button" className={`${styles.ghost} ${styles.small}`} onClick={startYtAuth} disabled={ytBusy}>
                              获取授权链接
                            </button>
                            {ytAuthUrl && (
                              <a className={styles.copyBtn} href={ytAuthUrl} target="_blank" rel="noreferrer">
                                打开授权页
                              </a>
                            )}
                          </div>
                          {ytAuthUrl && (
                            <div className={styles.authPaste}>
                              <p className={styles.hint}>
                                在打开的页面里选频道并允许后，浏览器会跳到打不开的 localhost 页面——把地址栏完整链接粘贴到这里：
                              </p>
                              <textarea value={ytRedirect} onChange={(e) => setYtRedirect(e.target.value)} placeholder="http://localhost:8765/?state=...&code=...&scope=..." />
                              <div className={styles.btnRow}>
                                <button type="button" className={`${styles.primary} ${styles.small}`} onClick={exchangeYt} disabled={ytBusy || !ytRedirect.trim()}>
                                  {ytBusy ? "处理中…" : "完成授权"}
                                </button>
                              </div>
                            </div>
                          )}
                        </div>
                      )}
                      <div className={styles.pubGrid}>
                        <label>
                          标题
                          <input value={pubTitle} onChange={(e) => setPubTitle(e.target.value)} maxLength={100} />
                        </label>
                        <label>
                          简介
                          <textarea value={pubDesc} onChange={(e) => setPubDesc(e.target.value)} />
                        </label>
                        <label>
                          标签（逗号分隔）
                          <input value={pubTags} onChange={(e) => setPubTags(e.target.value)} />
                        </label>
                        <div className={styles.pubRow}>
                          <label>
                            可见性
                            <select value={pubPrivacy} onChange={(e) => setPubPrivacy(e.target.value)}>
                              <option value="public">公开</option>
                              <option value="unlisted">不公开</option>
                              <option value="private">私享</option>
                            </select>
                          </label>
                          <label>
                            定时发布（可选，本地时间；留空 = 立即发布）
                            <input type="datetime-local" value={pubAt} onChange={(e) => setPubAt(e.target.value)} />
                          </label>
                        </div>
                      </div>
                      <div className={styles.btnRow}>
                        <button type="button" className={styles.primary} onClick={publishNow} disabled={busy || !ytStatus?.connected || !pubTitle.trim() || wf.publish?.status === "uploading"}>
                          {wf.publish?.status === "uploading" ? "上传中…" : pubAt ? "定时发布到 YouTube" : pubPrivacy === "public" ? "立即公开发布到 YouTube" : "上传到 YouTube"}
                        </button>
                        <span className={styles.hint}>发布前需通过第 5 步质检；自动审核接入后，不通过会拦下发布。</span>
                      </div>
                      {wf.publish && (
                        <div className={styles.pubResult}>
                          <strong>{wf.publish.status === "done" ? "已发布" : wf.publish.status === "error" ? "失败" : "上传中"}</strong>：{wf.publish.message}
                          {wf.publish.url && (
                            <>
                              {" "}
                              <a href={wf.publish.url} target="_blank" rel="noreferrer">{wf.publish.url}</a>
                            </>
                          )}
                        </div>
                      )}
                    </div>
                  </>
                )}
              </StepCard>
            </>
          )}
        </section>
      </div>

      {lightbox && (
        <div className={styles.lightbox} onClick={() => setLightbox(null)}>
          <img src={lightbox} alt="预览" />
        </div>
      )}
    </main>
  );
}
