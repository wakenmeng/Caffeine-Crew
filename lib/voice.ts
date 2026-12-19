// Phone calls. The human calls the agent's Photon number; Photon hands the call to an ElevenLabs agent over
// SIP; ElevenLabs turns speech into text and text into speech, and asks us for every reply as an
// OpenAI-style "custom LLM" (app/api/voice/llm). Each spoken turn goes through the same pipeline as a text
// or an email (lib/inbound.ts): only the Avatar's own phone numbers are obeyed, every purchase needs a
// limit, and payments are approved in the app or by text, never by voice.
//
// What the agent does while the caller is silent (statuses, questions) is spoken on the next turn, and
// texted once the call is over (lib/conversations.ts).
import { createHmac, timingSafeEqual } from "node:crypto";
import { read, update, type ChatEvent, type Conversation } from "./store";
import { handleInbound, type InboundDeps } from "./inbound";
import { getConversation, relayText, sendToChannel } from "./conversations";
import { getOwner } from "./owner";

export const voiceConfig = () => ({
  apiKey: process.env.ELEVENLABS_API_KEY || process.env.ELEVEN_LABS_API_KEY || "",
  agentId: process.env.ELEVENLABS_AGENT_ID ?? "",
  /** The agent's phone number (a Photon line that can take calls). */
  number: process.env.PHOTON_VOICE_NUMBER ?? "",
  /** Shared secret ElevenLabs sends with every custom-LLM request (x-voice-secret header). */
  llmSecret: process.env.VOICE_LLM_SECRET ?? "",
  /** ElevenLabs post-call webhook signing secret. */
  webhookSecret: process.env.ELEVENLABS_WEBHOOK_SECRET ?? "",
  /** Dev only: treat a call with no caller ID (ElevenLabs' in-browser test) as the human's own phone. */
  allowBrowserTests: process.env.VOICE_ALLOW_BROWSER_TESTS === "1",
});

/** The ElevenLabs agent's prompt. Our endpoint reads the caller and the call id from it; nothing else. */
export const VOICE_PROMPT =
  "You are the user's personal agent on a phone call. Replies come from the app. [caller={{system__caller_id}}] [call={{system__conversation_id}}]";
export const VOICE_FIRST_MESSAGE = "Hi, it's your agent. What can I do for you?";
/** Words the speech-to-text should expect: the demo is paying the electric bill at Bay Bank. */
export const VOICE_KEYWORDS = ["electric bill", "electricity bill", "Bay Power & Light", "Bay Bank", "bill pay", "ParaBank", "Wallet"];

const safeEq = (a: string, b: string) => {
  const x = Buffer.from(a);
  const y = Buffer.from(b);
  return x.length === y.length && timingSafeEqual(x, y);
};

/** Is this custom-LLM request from our ElevenLabs agent? Header x-voice-secret, or Authorization: Bearer. */
export function voiceAuthorized(headers: Headers, secret = voiceConfig().llmSecret): boolean {
  if (!secret) return false;
  const got = headers.get("x-voice-secret") ?? headers.get("authorization")?.replace(/^Bearer\s+/i, "") ?? "";
  return safeEq(got, secret);
}

/** ElevenLabs webhook signature: header "t=<unix>,v0=<hex hmac-sha256 of `${t}.${body}`>". */
export function verifyElevenLabsSignature(secret: string, header: string | null, raw: string, toleranceSec = 1800): boolean {
  if (!secret || !header) return false;
  const parts = Object.fromEntries(header.split(",").map((p) => p.split("=", 2) as [string, string]));
  const t = Number(parts.t);
  if (!t || !parts.v0 || Math.abs(Date.now() / 1000 - t) > toleranceSec) return false;
  const want = createHmac("sha256", secret).update(`${t}.${raw}`).digest("hex");
  return safeEq(parts.v0, want);
}

type LlmMessage = { role: string; content?: string | Array<{ type?: string; text?: string }> | null };
const textOf = (c: LlmMessage["content"]) => (typeof c === "string" ? c : Array.isArray(c) ? c.map((p) => p.text ?? "").join(" ") : "");
const filled = (v?: string) => (v && !/^\{\{.*\}\}$/.test(v) && !/^(none|null|undefined|unknown)$/i.test(v) ? v : undefined);

/** heard: the agent's lines as ElevenLabs actually spoke them (cut short when the caller interrupted). */
export type VoiceTurn = { callId: string; caller?: string; text: string; turn: number; heard?: string[] };

/** One custom-LLM request -> the caller's newest utterance, who they are and which call it is. */
export function parseVoiceRequest(body: unknown): VoiceTurn | undefined {
  const b = body as { messages?: LlmMessage[]; user_id?: string; elevenlabs_extra_body?: Record<string, unknown> } | undefined;
  const msgs = Array.isArray(b?.messages) ? b!.messages : [];
  const system = msgs.filter((m) => m.role === "system").map((m) => textOf(m.content)).join("\n");
  const users = msgs.filter((m) => m.role === "user");
  const last = msgs.at(-1);
  if (!last || last.role !== "user") return undefined;
  const caller = filled(system.match(/\[caller=([^\]]*)\]/)?.[1]?.trim());
  const callId =
    filled(system.match(/\[call=([^\]]*)\]/)?.[1]?.trim()) ??
    filled(String(b?.elevenlabs_extra_body?.conversation_id ?? "")) ??
    filled(b?.user_id) ??
    `call-${createHmac("sha256", "voice").update(system + textOf(users[0]?.content)).digest("hex").slice(0, 12)}`;
  const heard = msgs.filter((m) => m.role === "assistant").map((m) => textOf(m.content)).filter(Boolean);
  return { callId, caller, text: textOf(last.content).trim(), turn: users.length, heard };
}

// --- Speech in: "fifty dollars" -> "50 dollars", "what's the status?" -> "status" ----------------

const ONES: Record<string, number> = {
  zero: 0, one: 1, a: 1, two: 2, three: 3, four: 4, five: 5, six: 6, seven: 7, eight: 8, nine: 9, ten: 10,
  eleven: 11, twelve: 12, thirteen: 13, fourteen: 14, fifteen: 15, sixteen: 16, seventeen: 17, eighteen: 18, nineteen: 19,
};
const TENS: Record<string, number> = { twenty: 20, thirty: 30, forty: 40, fifty: 50, sixty: 60, seventy: 70, eighty: 80, ninety: 90 };
const NUM_WORD = new RegExp(`\\b(?:(?:${[...Object.keys(ONES), ...Object.keys(TENS), "hundred", "thousand"].join("|")})(?:[\\s-]+(?:and[\\s-]+)?)?)+\\b`, "gi");

function wordsToNumber(phrase: string): number | undefined {
  const words = phrase.toLowerCase().split(/[\s-]+/).filter((w) => w && w !== "and");
  if (!words.length || words.every((w) => w === "a")) return undefined;
  let total = 0;
  let cur = 0;
  for (const w of words) {
    if (w in ONES) cur += ONES[w];
    else if (w in TENS) cur += TENS[w];
    else if (w === "hundred") cur = (cur || 1) * 100;
    else if (w === "thousand") {
      total += (cur || 1) * 1000;
      cur = 0;
    } else return undefined;
  }
  return total + cur;
}

/** Normalize a speech-to-text utterance so the text parsers (limits, stop, status) understand it. */
export function normalizeSpeech(text: string): string {
  let t = text.replace(/\s+/g, " ").trim();
  // "fifty dollars" -> "50 dollars". Only number words next to a money word, so "a" in prose stays.
  t = t.replace(new RegExp(`(${NUM_WORD.source})(?=\\s*(?:dollars?|bucks|usd)\\b)`, "gi"), (m) => {
    const n = wordsToNumber(m.trim());
    return n === undefined ? m : `${n} `;
  });
  t = t.replace(/\b(\d+)\s*(?:dollars?|bucks|usd)\b/gi, "$$$1").replace(/\$\s+/g, "$");
  if (/^(?:what'?s|what is|how'?s|how is)\s+(?:the\s+)?(?:status|it going|progress)\b|^(?:any\s+)?(?:update|news)s?\b|^is it done\b/i.test(t)) return "status";
  // A bare amount answer: "$50." -> "$50"
  return t.replace(/^(\$\d+(?:\.\d{1,2})?)[.!]?$/, "$1");
}

// --- Speech out ------------------------------------------------------------------------------------

/** What an agent event sounds like on the phone. Links and codes stay in the app and in texts. */
export function speakable(ev: ChatEvent): string | undefined {
  if (ev.role === "user") return undefined;
  if (ev.kind === "text" && ev.runId && !ev.purchaseId) return undefined;
  const clean = (s: string) => s.replace(/https?:\/\/\S+/g, "").replace(/[*_`#>]/g, "").replace(/\s+/g, " ").trim();
  if (ev.purchaseId && ev.kind === "text") {
    const p = read().purchases.find((x) => x.id === ev.purchaseId);
    if (p?.status === "needs_limit") return `${clean(ev.text)} Just say an amount, like fifty dollars.`;
    if (p?.status === "needs_payment_method") return `${clean(ev.text)} Add one in your Wallet in the app, then say done.`;
    return clean(ev.text);
  }
  switch (ev.kind) {
    case "text":
    case "status":
      return clean(ev.text);
    case "ask":
      return `${clean(ev.text)}. That's something only you can give me, so I've put the question in the app. Passwords never go over the phone.`;
    case "handoff":
      return `${clean(ev.text)}. Please do that step in the live browser in the app, then tap I'm done.`;
    case "approval": {
      const a = read().approvals.find((x) => x.id === ev.approvalId);
      if (!a || a.status !== "pending") return undefined;
      return `The payment needs your OK: $${a.amountUsd.toFixed(2)} to ${a.payee}. Approve it in the app, or reply yes to the text I just sent you.`;
    }
    default:
      return undefined;
  }
}

/** Agent events in this conversation after the last one the caller is known to have heard. */
function unheard(db: { chat: ChatEvent[] }, c: Conversation): ChatEvent[] {
  const evs = db.chat.filter((e) => e.conversationId === c.id);
  const from = c.spokenEventId ? evs.findIndex((e) => e.id === c.spokenEventId) + 1 : 0;
  return evs.slice(from).filter((e) => e.role !== "user");
}

function markHeard(conversationId: string, eventId: string) {
  update((db) => {
    const c = db.conversations.find((x) => x.id === conversationId);
    if (c) c.spokenEventId = eventId;
  });
}

const g = globalThis as typeof globalThis & {
  __voiceLast?: Map<string, string>;
  __voiceFlights?: Map<string, Promise<string>>;
  __voicePending?: Map<string, { conversationId: string; upTo: string; text: string }>;
};
const lastSaid = () => (g.__voiceLast ??= new Map());
const flights = () => (g.__voiceFlights ??= new Map());
/** The last answer given per call, until ElevenLabs' history shows it was actually spoken. */
const pending = () => (g.__voicePending ??= new Map());

const core = (s: string) => s.replace(/^\s*one moment\.\.\.\s*/i, "").replace(/\.\.\.\s*$/, "").trim().toLowerCase();

/**
 * ElevenLabs sends the dialogue as it was spoken: an answer cut short by the caller is there only in part,
 * and one it dropped (the caller spoke over the filler) isn't there at all. What wasn't heard is said again.
 */
function confirmHeard(t: VoiceTurn) {
  const p = pending().get(t.callId);
  if (!p || !t.heard?.length) return;
  const want = core(p.text);
  const heard = t.heard.some((h) => {
    const x = core(h);
    return x.length >= 8 && (want.startsWith(x.slice(0, 40)) || x.startsWith(want.slice(0, 40)));
  });
  if (heard) {
    markHeard(p.conversationId, p.upTo);
    pending().delete(t.callId);
  }
}

/** A turn with nothing to say. Not "": ElevenLabs ends the call on an empty answer. */
export const QUIET = "...";

const hash = (s: string) => createHmac("sha256", "voice").update(s).digest("hex").slice(0, 10);

/**
 * One spoken turn: the caller said `text`; returns what the agent says back.
 * ElevenLabs may ask twice for the same words (a retry, or before the first answer is ready); both get
 * the one answer, done once. New words in the same turn are a new request.
 */
export function voiceTurn(t: VoiceTurn, deps: InboundDeps = {}): Promise<string> {
  const key = `${t.callId}:${t.turn}:${hash(normalizeSpeech(t.text))}`;
  const running = flights().get(key);
  if (running) return running;
  const p = runTurn(t, deps);
  flights().set(key, p);
  void p.finally(() => setTimeout(() => flights().delete(key), 120_000));
  return p;
}

/** Said on the phone: run progress, questions, approvals and this turn's answer; not old replies. */
const worthSaying = (e: ChatEvent, fresh: Set<string>) =>
  fresh.has(e.id) || Boolean(e.runId || e.purchaseId) || e.kind === "ask" || e.kind === "handoff" || e.kind === "approval";

async function runTurn(t: VoiceTurn, deps: InboundDeps): Promise<string> {
  const cfg = voiceConfig();
  confirmHeard(t);
  const from = t.caller ?? (cfg.allowBrowserTests ? getOwner(deps.userId).contacts.phones[0] : undefined);
  const text = normalizeSpeech(t.text);
  // This turn's own events are the ones logged after this one (by order: timestamps can tie).
  const mark = read().chat.at(-1)?.id;
  let conversationId: string | undefined;
  let reply: string | undefined;
  if (!/[\p{L}\p{N}]/u.test(text)) {
    // Silence or noise ("..."; ElevenLabs sends one after each quiet spell): say what happened meanwhile,
    // or nothing at all. "Sorry, I didn't catch that" every few seconds is worse than quiet.
    conversationId = read().conversations.find((c) => c.channel === "voice" && c.spaceId === t.callId)?.id;
    if (!conversationId) return QUIET;
  } else {
    const r = await handleInbound({ channel: "voice", text, from, spaceId: t.callId, eventId: `voice:${t.callId}:${t.turn}:${hash(text)}` }, deps);
    if (r.ignored === "untrusted")
      return from ? "Sorry, I only take calls from the person I work for. Goodbye." : "Sorry, I can't see your number, so I can't help on this call. Goodbye.";
    if (r.ignored === "duplicate") return lastSaid().get(t.callId) ?? "One moment.";
    conversationId = r.conversationId;
    reply = r.reply;
  }
  if (!conversationId) return reply ?? "Okay.";
  const evs = unheard(read(), getConversation(conversationId)!);
  const chat = read().chat;
  const fresh = new Set(chat.slice(mark ? chat.findIndex((e) => e.id === mark) + 1 : 0).map((e) => e.id));
  const lines = evs.filter((e) => worthSaying(e, fresh)).map(speakable).filter((s): s is string => Boolean(s));
  if (reply && !lines.some((l) => l.includes(reply!))) lines.push(reply === "On it." ? "On it. I'll tell you how it goes, and text you if I need your OK." : reply);
  const said = lines.join(" ").slice(0, 900) || (reply ? "Okay." : QUIET);
  const last = read().chat.filter((e) => e.conversationId === conversationId).at(-1);
  if (last && said !== QUIET) pending().set(t.callId, { conversationId, upTo: last.id, text: said });
  lastSaid().set(t.callId, said);
  return said;
}

/** The ElevenLabs post-call webhook: the call is over. What the caller didn't hear goes by text. */
export async function endCall(callId: string): Promise<Conversation | undefined> {
  const found = read().conversations.find((x) => x.channel === "voice" && x.spaceId === callId);
  if (!found || found.callEndedAt) return found;
  const unsaid = update((db) => {
    const c = db.conversations.find((y) => y.id === found.id)!;
    c.callEndedAt = new Date().toISOString();
    // Approvals were texted when they happened (lib/conversations.ts relayEvent).
    const evs = unheard(db, c);
    if (evs.length) c.spokenEventId = evs.at(-1)!.id;
    return evs.filter((e) => e.kind !== "approval" && !(e.kind === "text" && e.runId && !e.purchaseId));
  });
  const c = getConversation(found.id)!;
  const text = unsaid.map((e) => relayText(e, c)).filter(Boolean).join("\n");
  if (text) await sendToChannel(c, text).catch((e) => console.error("[voice] follow-up", e instanceof Error ? e.message : e));
  return c;
}
