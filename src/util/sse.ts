/**
 * Helpers for HTTP provider targets that answer with Server-Sent Events
 * (`Content-Type: text/event-stream`), e.g. OpenAI-compatible endpoints called with
 * `"stream": true`.
 *
 * The HTTP provider buffers the whole response body before parsing it, so these
 * helpers work on the complete SSE text rather than on a live stream.
 */

interface SseEvent {
  event?: string;
  data: string;
}

type ChatCompletionToolCall = {
  index?: number;
  id?: string;
  type?: string;
  function?: { name?: string; arguments?: string };
};

type AggregatedChoice = {
  index: number;
  message: {
    role: string;
    content: string | null;
    reasoning_content?: string;
    reasoning?: string;
    tool_calls?: ChatCompletionToolCall[];
  };
  text?: string;
  finish_reason: string | null;
};

const SSE_FIELD_LINE = /^(data|event|id|retry):/;

function isRecord(value: unknown): value is Record<string, any> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function getHeader(headers: Record<string, string> | undefined, name: string): string | undefined {
  if (!headers) {
    return undefined;
  }
  const key = Object.keys(headers).find((k) => k.toLowerCase() === name);
  return key ? headers[key] : undefined;
}

/**
 * Returns true when the response is an SSE stream, judged by its Content-Type header or,
 * when the header is missing (e.g. some cached responses), by the shape of the body.
 */
export function isSseResponse(headers: Record<string, string> | undefined, text: string): boolean {
  const contentType = getHeader(headers, 'content-type');
  if (contentType?.toLowerCase().includes('text/event-stream')) {
    return true;
  }
  if (typeof text !== 'string') {
    return false;
  }
  const firstLine = text
    .replace(/^﻿/, '')
    .split(/\r?\n/)
    .find((line) => line.trim() !== '' && !line.startsWith(':'));
  return firstLine !== undefined && SSE_FIELD_LINE.test(firstLine);
}

/**
 * Splits a buffered SSE body into events, following the WHATWG event-stream rules:
 * events are separated by blank lines, multi-line `data:` fields are joined with `\n`,
 * and comment lines (starting with `:`) are ignored.
 */
export function parseSseEvents(text: string): SseEvent[] {
  const events: SseEvent[] = [];
  let dataLines: string[] = [];
  let eventName: string | undefined;

  const flush = () => {
    if (dataLines.length > 0) {
      events.push({ ...(eventName ? { event: eventName } : {}), data: dataLines.join('\n') });
    }
    dataLines = [];
    eventName = undefined;
  };

  for (const line of text.replace(/^﻿/, '').split(/\r\n|\r|\n/)) {
    if (line === '') {
      flush();
      continue;
    }
    if (line.startsWith(':')) {
      continue;
    }
    const colon = line.indexOf(':');
    const field = colon === -1 ? line : line.slice(0, colon);
    let value = colon === -1 ? '' : line.slice(colon + 1);
    if (value.startsWith(' ')) {
      value = value.slice(1);
    }
    if (field === 'data') {
      dataLines.push(value);
    } else if (field === 'event') {
      eventName = value;
    }
  }
  flush();
  return events;
}

function isChatCompletionChunk(payload: Record<string, any>): boolean {
  if (payload.object === 'chat.completion.chunk' || payload.object === 'text_completion') {
    return true;
  }
  return (
    Array.isArray(payload.choices) &&
    payload.choices.some(
      (choice: unknown) => isRecord(choice) && ('delta' in choice || 'text' in choice),
    )
  );
}

function mergeToolCallDeltas(
  existing: ChatCompletionToolCall[],
  deltas: ChatCompletionToolCall[],
): void {
  for (const delta of deltas) {
    if (!isRecord(delta)) {
      continue;
    }
    const position = typeof delta.index === 'number' ? delta.index : existing.length;
    const current = (existing[position] ??= { function: { name: '', arguments: '' } });
    if (delta.id) {
      current.id = delta.id;
    }
    if (delta.type) {
      current.type = delta.type;
    }
    if (delta.function?.name) {
      current.function!.name = (current.function!.name ?? '') + delta.function.name;
    }
    if (typeof delta.function?.arguments === 'string') {
      current.function!.arguments = (current.function!.arguments ?? '') + delta.function.arguments;
    }
  }
}

function appendString(current: string | null | undefined, next: unknown): string | undefined {
  return typeof next === 'string' ? (current ?? '') + next : undefined;
}

/** Applies one streamed choice (its `delta`, or legacy `text`) to the aggregated choice. */
function applyChoiceChunk(aggregated: AggregatedChoice, choice: Record<string, any>): void {
  const message = aggregated.message;
  const delta = isRecord(choice.delta) ? choice.delta : {};

  if (typeof delta.role === 'string' && delta.role) {
    message.role = delta.role;
  }
  message.content = appendString(message.content, delta.content) ?? message.content;
  message.reasoning_content =
    appendString(message.reasoning_content, delta.reasoning_content) ?? message.reasoning_content;
  message.reasoning = appendString(message.reasoning, delta.reasoning) ?? message.reasoning;
  if (Array.isArray(delta.tool_calls)) {
    mergeToolCallDeltas((message.tool_calls ??= []), delta.tool_calls);
  }
  // Legacy /v1/completions streams put text directly on the choice.
  if (typeof choice.text === 'string') {
    aggregated.text = (aggregated.text ?? '') + choice.text;
    message.content = (message.content ?? '') + choice.text;
  }
  if (choice.finish_reason) {
    aggregated.finish_reason = choice.finish_reason;
  }
}

/** Drops `undefined` optional fields so the result matches a real non-streaming response. */
function finalizeChoice(choice: AggregatedChoice): AggregatedChoice {
  const message = choice.message;
  for (const key of ['reasoning_content', 'reasoning'] as const) {
    if (message[key] === undefined) {
      delete message[key];
    }
  }
  if (message.tool_calls) {
    message.tool_calls = message.tool_calls.filter(Boolean);
  }
  if (choice.text === undefined) {
    delete choice.text;
  }
  return choice;
}

const TOP_LEVEL_FIELDS = ['id', 'model', 'created', 'system_fingerprint', 'service_tier'];

/**
 * Combines OpenAI-compatible streaming chunks (`chat.completion.chunk`) into the shape of a
 * single non-streaming `chat.completion` response, so existing response transforms such as
 * `json.choices[0].message.content` keep working when the target streams.
 */
function aggregateChatCompletionChunks(chunks: Record<string, any>[]): Record<string, any> {
  const choices = new Map<number, AggregatedChoice>();
  const result: Record<string, any> = { object: 'chat.completion' };

  for (const chunk of chunks) {
    for (const key of TOP_LEVEL_FIELDS) {
      result[key] ??= chunk[key] ?? undefined;
    }
    if (isRecord(chunk.usage)) {
      result.usage = chunk.usage;
    }
    const chunkChoices: unknown[] = Array.isArray(chunk.choices) ? chunk.choices : [];
    for (const choice of chunkChoices.filter(isRecord)) {
      const index = typeof choice.index === 'number' ? choice.index : 0;
      if (!choices.has(index)) {
        choices.set(index, {
          index,
          message: { role: 'assistant', content: null },
          finish_reason: null,
        });
      }
      applyChoiceChunk(choices.get(index)!, choice);
    }
  }

  for (const key of TOP_LEVEL_FIELDS) {
    if (result[key] === undefined) {
      delete result[key];
    }
  }
  result.choices = [...choices.values()].sort((a, b) => a.index - b.index).map(finalizeChoice);
  return result;
}

/**
 * Converts a buffered SSE response body into a JSON value for the response transform.
 *
 * - OpenAI-compatible chat/completions chunks are merged into one completion object.
 * - An `error` payload anywhere in the stream is returned as-is, so transforms and
 *   guardrail checks can see it.
 * - Anything else returns `undefined`, leaving `json` null as before; custom transforms
 *   can still parse the raw `text`.
 */
export function parseSseResponseBody(text: string): Record<string, any> | undefined {
  const payloads: Record<string, any>[] = [];
  for (const { data } of parseSseEvents(text)) {
    const trimmed = data.trim();
    if (!trimmed || trimmed === '[DONE]') {
      continue;
    }
    try {
      const parsed = JSON.parse(trimmed);
      if (isRecord(parsed)) {
        payloads.push(parsed);
      }
    } catch {
      // Non-JSON event data; ignore it for aggregation purposes.
    }
  }

  const errorPayload = payloads.find((payload) => payload.error && !Array.isArray(payload.choices));
  if (errorPayload) {
    return errorPayload;
  }

  const chunks = payloads.filter(isChatCompletionChunk);
  if (chunks.length === 0) {
    return undefined;
  }
  return aggregateChatCompletionChunks(chunks);
}
