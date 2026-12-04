import { describe, expect, it } from 'vitest';
import { isSseResponse, parseSseEvents, parseSseResponseBody } from '../../src/util/sse';

const sse = (...payloads: Array<Record<string, unknown> | string>) =>
  payloads
    .map((p) => `data: ${typeof p === 'string' ? p : JSON.stringify(p)}`)
    .join('\n\n')
    .concat('\n\n');

const chunk = (delta: Record<string, unknown>, extra: Record<string, unknown> = {}) => ({
  id: 'chatcmpl-1',
  object: 'chat.completion.chunk',
  created: 1732400000,
  model: 'minimaxai/minimax-m3.1-flash',
  choices: [{ index: 0, delta, finish_reason: null }],
  ...extra,
});

describe('isSseResponse', () => {
  it('detects SSE from the content-type header, case-insensitively', () => {
    expect(isSseResponse({ 'Content-Type': 'text/event-stream; charset=utf-8' }, '')).toBe(true);
    expect(isSseResponse({ 'content-type': 'text/event-stream' }, '')).toBe(true);
  });

  it('detects SSE from the body when the header is missing', () => {
    expect(isSseResponse(undefined, 'data: {"a":1}\n\n')).toBe(true);
    expect(isSseResponse({}, ': keep-alive\n\nevent: message\ndata: x\n\n')).toBe(true);
  });

  it('does not treat JSON or plain text as SSE', () => {
    expect(isSseResponse({ 'content-type': 'application/json' }, '{"data": 1}')).toBe(false);
    expect(isSseResponse(undefined, 'hello world')).toBe(false);
    expect(isSseResponse(undefined, '')).toBe(false);
  });
});

describe('parseSseEvents', () => {
  it('splits events, joins multi-line data, and skips comments', () => {
    const text = ': comment\r\nevent: delta\r\ndata: line1\r\ndata: line2\r\n\r\ndata:no-space\n\n';
    expect(parseSseEvents(text)).toEqual([
      { event: 'delta', data: 'line1\nline2' },
      { data: 'no-space' },
    ]);
  });

  it('keeps a final event that has no trailing blank line', () => {
    expect(parseSseEvents('data: last')).toEqual([{ data: 'last' }]);
  });
});

describe('parseSseResponseBody', () => {
  it('merges chat.completion.chunk deltas into a chat.completion object', () => {
    const text = sse(
      chunk({ role: 'assistant', content: '' }),
      chunk({ reasoning_content: 'Thinking ' }),
      chunk({ reasoning_content: 'hard.' }),
      chunk({ content: 'Hello' }),
      chunk({ content: ', world!' }),
      {
        ...chunk({}),
        choices: [{ index: 0, delta: {}, finish_reason: 'stop' }],
      },
      {
        ...chunk({}),
        choices: [],
        usage: { prompt_tokens: 5, completion_tokens: 4, total_tokens: 9 },
      },
      '[DONE]',
    );

    expect(parseSseResponseBody(text)).toEqual({
      object: 'chat.completion',
      id: 'chatcmpl-1',
      created: 1732400000,
      model: 'minimaxai/minimax-m3.1-flash',
      usage: { prompt_tokens: 5, completion_tokens: 4, total_tokens: 9 },
      choices: [
        {
          index: 0,
          message: {
            role: 'assistant',
            content: 'Hello, world!',
            reasoning_content: 'Thinking hard.',
          },
          finish_reason: 'stop',
        },
      ],
    });
  });

  it('leaves content null when the stream only has tool calls, and merges tool call deltas', () => {
    const text = sse(
      chunk({
        role: 'assistant',
        tool_calls: [
          {
            index: 0,
            id: 'call_1',
            type: 'function',
            function: { name: 'get_weather', arguments: '' },
          },
        ],
      }),
      chunk({ tool_calls: [{ index: 0, function: { arguments: '{"city":' } }] }),
      chunk({ tool_calls: [{ index: 0, function: { arguments: '"Paris"}' } }] }),
    );

    const message = parseSseResponseBody(text)?.choices[0].message;
    expect(message.content).toBeNull();
    expect(message.tool_calls).toEqual([
      {
        id: 'call_1',
        type: 'function',
        function: { name: 'get_weather', arguments: '{"city":"Paris"}' },
      },
    ]);
  });

  it('keeps multiple choices separate and ordered by index', () => {
    const text = sse(
      { object: 'chat.completion.chunk', choices: [{ index: 1, delta: { content: 'B' } }] },
      { object: 'chat.completion.chunk', choices: [{ index: 0, delta: { content: 'A' } }] },
    );
    const choices = parseSseResponseBody(text)?.choices;
    expect(choices.map((c: any) => c.message.content)).toEqual(['A', 'B']);
  });

  it('supports legacy completions streams with choices[].text', () => {
    const text = sse(
      { object: 'text_completion', choices: [{ index: 0, text: 'Hel' }] },
      { object: 'text_completion', choices: [{ index: 0, text: 'lo', finish_reason: 'length' }] },
    );
    const choice = parseSseResponseBody(text)?.choices[0];
    expect(choice.text).toBe('Hello');
    expect(choice.message.content).toBe('Hello');
    expect(choice.finish_reason).toBe('length');
  });

  it('returns an error payload from the stream as-is', () => {
    const text = sse(chunk({ content: 'partial' }), { error: { message: 'Rate limit exceeded' } });
    expect(parseSseResponseBody(text)).toEqual({ error: { message: 'Rate limit exceeded' } });
  });

  it('returns undefined for streams that are not OpenAI-compatible', () => {
    expect(
      parseSseResponseBody(sse({ type: 'content_block_delta', delta: { text: 'hi' } })),
    ).toBeUndefined();
    expect(parseSseResponseBody('data: not json\n\n')).toBeUndefined();
    expect(parseSseResponseBody('')).toBeUndefined();
  });
});
