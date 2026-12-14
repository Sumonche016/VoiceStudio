import { hasCompleteTranslation } from '@shared/utils/multiLang';
import {
  dubSession,
  generateDubBatch,
  setDubMultiTargets,
  setDubProduction,
  setDubTarget,
  uploadDub,
} from './dub-session';

export interface QuickDubTarget {
  lang: string;
  code: string;
}

export interface QuickDubOptions {
  target: QuickDubTarget;
  /** People speaking; undefined lets the app detect them. */
  speakers?: number;
  keepBackground: boolean;
  /** Active translation engine id. */
  provider: string;
}

/** Why a Quick Dub run stopped short of a finished dub. */
export type QuickDubOutcome =
  | 'done'
  | 'upload_failed'
  | 'no_speech'
  | 'untranslated'
  | 'generation_failed';

/** The one stage Quick Dub is in, for its progress line. */
export type QuickDubStage = 'prepare' | 'transcribe' | 'translate' | 'generate' | 'done' | 'idle';

export function quickDubStage(phase: string): QuickDubStage {
  if (['preparing', 'importing', 'cleaning', 'mirroring'].includes(phase)) return 'prepare';
  if (phase === 'transcribing') return 'transcribe';
  if (phase === 'translating') return 'translate';
  if (phase === 'generating') return 'generate';
  if (phase === 'done') return 'done';
  return 'idle';
}

/** Translate (only what is missing), then generate, in that fixed order. Audio is
 *  never generated from untranslated lines: that read the source text aloud. */
export async function finishQuickDub(
  target: QuickDubTarget,
  provider: string,
): Promise<QuickDubOutcome> {
  const { segments } = dubSession.state;
  if (!segments.some((segment) => (segment.text_original ?? segment.text).trim()))
    return 'no_speech';
  const skipped = await generateDubBatch([target], provider);
  if (!hasCompleteTranslation(dubSession.state.segments, target.code)) return 'untranslated';
  if (skipped.length || !dubSession.state.tracks.length) return 'generation_failed';
  return 'done';
}

/** Upload → transcribe → translate → generate, with the choices made up front. */
export async function runQuickDub(file: File, options: QuickDubOptions): Promise<QuickDubOutcome> {
  setDubTarget(options.target.lang, options.target.code);
  setDubMultiTargets([]);
  setDubProduction({ numSpeakers: options.speakers });
  const uploaded = await uploadDub(file, undefined, undefined, {
    separateBackground: options.keepBackground,
  });
  if (!uploaded) return 'upload_failed';
  return finishQuickDub(options.target, options.provider);
}
