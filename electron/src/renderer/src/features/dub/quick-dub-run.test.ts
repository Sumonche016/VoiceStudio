import { beforeEach, expect, test, vi } from 'vitest';

const state = vi.hoisted(() => ({
  current: {
    segments: [] as Array<Record<string, unknown>>,
    tracks: [] as string[],
  },
}));
const calls = vi.hoisted(() => [] as string[]);

vi.mock('./dub-session', () => ({
  dubSession: {
    get state() {
      return state.current;
    },
  },
  setDubTarget: vi.fn((lang: string, code: string) => calls.push(`target:${lang}:${code}`)),
  setDubMultiTargets: vi.fn(() => calls.push('multi:[]')),
  setDubProduction: vi.fn((value: { numSpeakers?: number }) =>
    calls.push(`speakers:${value.numSpeakers ?? 'auto'}`),
  ),
  uploadDub: vi.fn(
    async (
      _file: File,
      _subs: unknown,
      _profile: unknown,
      options: { separateBackground: boolean },
    ) => {
      calls.push(`upload:bg=${options.separateBackground}`);
      state.current.segments = [{ id: 'a', text: 'Bonjour', text_original: 'Bonjour' }];
      return true;
    },
  ),
  generateDubBatch: vi.fn(async (targets: Array<{ code: string }>, provider: string) => {
    calls.push(`batch:${targets.map((target) => target.code).join(',')}:${provider}`);
    state.current.segments = state.current.segments.map((segment) => ({
      ...segment,
      translations: { en: 'Hello' },
    }));
    state.current.tracks = ['en'];
    return [];
  }),
}));

import { generateDubBatch, uploadDub } from './dub-session';
import { finishQuickDub, quickDubStage, runQuickDub } from './quick-dub-run';

const file = new File(['x'], 'clip.mp4', { type: 'video/mp4' });

beforeEach(() => {
  calls.length = 0;
  state.current = { segments: [], tracks: [] };
  vi.mocked(uploadDub).mockClear();
  vi.mocked(generateDubBatch).mockClear();
});

test('sets every choice before uploading, then translates and generates in one step', async () => {
  const outcome = await runQuickDub(file, {
    target: { lang: 'English', code: 'en' },
    speakers: 1,
    keepBackground: false,
    provider: 'nllb',
  });
  expect(outcome).toBe('done');
  expect(calls).toEqual([
    'target:English:en',
    'multi:[]',
    'speakers:1',
    'upload:bg=false',
    'batch:en:nllb',
  ]);
});

test('"3+" speakers leaves the count to automatic detection', async () => {
  await runQuickDub(file, {
    target: { lang: 'English', code: 'en' },
    keepBackground: true,
    provider: 'nllb',
  });
  expect(calls).toContain('speakers:auto');
  expect(calls).toContain('upload:bg=true');
});

test('a failed upload stops before translation or generation', async () => {
  vi.mocked(uploadDub).mockResolvedValueOnce(false);
  const outcome = await runQuickDub(file, {
    target: { lang: 'English', code: 'en' },
    speakers: 1,
    keepBackground: true,
    provider: 'nllb',
  });
  expect(outcome).toBe('upload_failed');
  expect(generateDubBatch).not.toHaveBeenCalled();
});

test('lines left untranslated are reported, never passed off as a finished dub', async () => {
  state.current.segments = [{ id: 'a', text: 'Bonjour', text_original: 'Bonjour' }];
  vi.mocked(generateDubBatch).mockResolvedValueOnce(['English']);
  expect(await finishQuickDub({ lang: 'English', code: 'en' }, 'nllb')).toBe('untranslated');
});

test('a translated dub with no audio track is a generation failure', async () => {
  state.current.segments = [
    { id: 'a', text: 'Hello', text_original: 'Bonjour', translations: { en: 'Hello' } },
  ];
  vi.mocked(generateDubBatch).mockResolvedValueOnce([]);
  expect(await finishQuickDub({ lang: 'English', code: 'en' }, 'nllb')).toBe('generation_failed');
});

test('a video without speech is reported before any work starts', async () => {
  state.current.segments = [{ id: 'a', text: ' ', text_original: '' }];
  expect(await finishQuickDub({ lang: 'English', code: 'en' }, 'nllb')).toBe('no_speech');
  expect(generateDubBatch).not.toHaveBeenCalled();
});

test('maps session phases onto the four visible steps', () => {
  expect(quickDubStage('preparing')).toBe('prepare');
  expect(quickDubStage('cleaning')).toBe('prepare');
  expect(quickDubStage('transcribing')).toBe('transcribe');
  expect(quickDubStage('translating')).toBe('translate');
  expect(quickDubStage('generating')).toBe('generate');
  expect(quickDubStage('done')).toBe('done');
  expect(quickDubStage('editing')).toBe('idle');
});
