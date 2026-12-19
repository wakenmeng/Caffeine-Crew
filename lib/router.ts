// What does a new request ask for? Known chores (pay the electric bill, sign in at the bank) take a fast,
// rule-based path so the demo stays deterministic. Anything else, on any website, goes to the model once
// to turn the request into a start URL, plain-English steps and, for a purchase, the merchant and amount.
import { generateText, tool } from "ai";
import { z } from "zod";
import { model } from "./llm";
import { taskForText, type ChatTaskId, type Target } from "./react-agent/tasks";
import { read } from "./store";

export type Intent =
  | { kind: "builtin"; id: ChatTaskId; target: Target }
  | { kind: "web"; title: string; startUrl: string; instructions: string; purchase?: { merchant: string; expectedUsd?: number } }
  | { kind: "help"; reply?: string };

export const planSchema = z.object({
  kind: z.enum(["web_task", "help"]).describe("web_task = something to do on a website; help = small talk, unclear, or not a web task."),
  title: z.string().max(60).describe("Short title, e.g. 'Buy AA batteries on example.com'."),
  startUrl: z.string().describe("Full https URL where the task starts. Use the site the human named; if none, the obvious official site."),
  instructions: z.string().max(1200).describe("Plain-English steps for a browser agent. Include every detail the human gave (item, size, quantity, amounts, names)."),
  isPurchase: z.boolean().describe("True if the task spends money (buy, order, pay, book, subscribe, donate)."),
  merchant: z.string().max(80).optional().describe("Who gets paid, if a purchase."),
  amountUsd: z.number().optional().describe("Amount in USD only if the human said it."),
  reply: z.string().max(300).optional().describe("For help: one or two sentences back to the human."),
});
export type Plan = z.infer<typeof planSchema>;

const SYSTEM = `You turn a person's message to their personal agent into a task for a browser agent.
The agent can use any website in a real browser, with the person's saved logins and payment methods.
Only plan what the person asked. Never invent amounts. If the message is a greeting, a question about you,
or too vague to act on, answer with kind=help and a short reply that says what you can do.
Messages may come from a phone call's speech-to-text, so read misheard words generously ("the electric build" is
"the electric bill", "Bay Power and Lite" is Bay Power & Light). The electric bill is paid at Bay Bank, the
person's bank in this demo.`;

export type Planner = (text: string) => Promise<Plan>;

export const llmPlanner: Planner = async (text) => {
  const logins = read().wallet.logins.map((l) => l.host);
  const r = await generateText({
    model: model(),
    system: SYSTEM,
    prompt: `Saved logins: ${logins.join(", ") || "none"}.\n\nMessage:\n${text}`,
    tools: { plan: tool({ description: "The task plan.", inputSchema: planSchema }) },
    toolChoice: "required",
    abortSignal: AbortSignal.timeout(25_000),
  });
  const call = r.toolCalls[0];
  if (!call) throw new Error("No plan.");
  return planSchema.parse(call.input);
};

const HELP = 'I can pay a bill or do a task on any website, e.g. "pay my electric bill, up to $50" or "order AA batteries on example.com, up to $20". Say "stop" any time.';

export function planToIntent(p: Plan): Intent {
  if (p.kind === "help") return { kind: "help", reply: p.reply || HELP };
  let url: URL;
  try {
    url = new URL(/^https?:\/\//i.test(p.startUrl) ? p.startUrl : `https://${p.startUrl}`);
  } catch {
    return { kind: "help", reply: "Which website should I use? Tell me its address." };
  }
  if (url.protocol !== "https:" && url.protocol !== "http:") return { kind: "help", reply: HELP };
  return {
    kind: "web",
    title: p.title || `Task on ${url.hostname}`,
    startUrl: url.toString(),
    instructions: p.instructions,
    ...(p.isPurchase ? { purchase: { merchant: p.merchant || url.hostname, ...(p.amountUsd !== undefined && p.amountUsd > 0 ? { expectedUsd: p.amountUsd } : {}) } } : {}),
  };
}

/** Classify a new request. The model is only asked when no known chore matches. */
export async function classify(text: string, planner: Planner | undefined = llmPlanner): Promise<Intent> {
  const known = taskForText(text);
  const t = text.toLowerCase();
  // Another site named ("... on example.com") is never the demo bank's chore.
  const otherSite = /\b[a-z0-9-]+\.(com|net|org|io|co|us|app|shop|store|dev)\b/.test(t.replace(/parabank\.parasoft\.com/g, ""));
  const builtin =
    known &&
    !otherSite &&
    (known.id === "pay-bill" ? /\b(electric|electricity|power|bay power)\b/.test(t) : known.id === "add-offers" ? true : /\b(bank|parabank)\b/.test(t) || /^\s*(register|sign ?(me )?(up|in)|log ?(me )?in)\b/.test(t));
  if (builtin) return { kind: "builtin", ...known };
  if (!planner) return known ? { kind: "builtin", ...known } : { kind: "help", reply: HELP };
  try {
    return planToIntent(await planner(text));
  } catch (e) {
    console.error("[router]", e instanceof Error ? e.message : e);
    return { kind: "help", reply: HELP };
  }
}
