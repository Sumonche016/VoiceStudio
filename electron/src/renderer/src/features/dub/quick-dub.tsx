import { useRef, useState, type ReactNode } from 'react';
import { useTranslation } from 'react-i18next';
import { Link } from '@tanstack/react-router';
import {
  CheckIcon,
  DownloadIcon,
  FilmIcon,
  LoaderCircleIcon,
  PencilIcon,
  RotateCcwIcon,
  TriangleAlertIcon,
  UploadIcon,
} from 'lucide-react';
import { cn } from 'cn';
import { Button } from '@/components/ui/button';
import { Switch } from '@/components/ui/switch';
import { LanguagePicker } from '@/features/clone/language-picker';
import { useTranslationEngines } from '@/features/settings/translation-settings';
import { apiPath, describeError } from '@/lib/api/client';
import { saveExport } from '@/lib/export-history';
import { TRANSLATION_TARGET_LABELS, translationTargetCode } from '@/lib/translation-targets';
import { dubExportRequest } from './dub-export';
import { cancelDub, resetDubSession, setDubTarget, useDubSession } from './dub-session';
import {
  finishQuickDub,
  quickDubStage,
  runQuickDub,
  type QuickDubOutcome,
  type QuickDubStage,
} from './quick-dub-run';

const STEPS: Exclude<QuickDubStage, 'idle' | 'done'>[] = [
  'prepare',
  'transcribe',
  'translate',
  'generate',
];
/** "3+" lets the app count the people itself. */
const SPEAKER_CHOICES = [1, 2, undefined] as const;

export interface QuickDubProps {
  /** The dub preview player (original ⇄ dubbed), shown once a dub exists. */
  preview: ReactNode;
  onAdvanced: () => void;
}

export function QuickDub({ preview, onAdvanced }: QuickDubProps) {
  const { t } = useTranslation();
  const session = useDubSession();
  const engines = useTranslationEngines();
  const fileInput = useRef<HTMLInputElement>(null);
  const [file, setFile] = useState<File | null>(null);
  const [speakers, setSpeakers] = useState<number | undefined>(1);
  const [keepBackground, setKeepBackground] = useState(true);
  const [outcome, setOutcome] = useState<QuickDubOutcome | null>(null);
  const [saving, setSaving] = useState(false);
  const [saveError, setSaveError] = useState<string | null>(null);

  const target = session.target;
  const code = translationTargetCode(target);
  const provider = engines.data?.engines.find((item) => item.id === engines.data?.active);
  const translationReady = Boolean(provider && (provider.ready ?? provider.installed));
  const stage = quickDubStage(session.phase);
  const running = stage !== 'idle' && stage !== 'done';
  const hasDub = Boolean(session.jobId && code && session.tracks.some((track) => track === code));
  const failure =
    session.error ??
    (session.inputIssue ? t('quickDub.input_issue') : null) ??
    (session.asrModelMissing ? t('quickDub.asr_missing') : null);

  const start = async () => {
    if (!file || !code || !provider || running) return;
    setOutcome(null);
    setSaveError(null);
    setOutcome(
      await runQuickDub(file, {
        target: { lang: target, code },
        speakers,
        keepBackground,
        provider: provider.id,
      }),
    );
  };
  const resume = async () => {
    if (!code || !provider || running) return;
    setOutcome(null);
    setOutcome(await finishQuickDub({ lang: target, code }, provider.id));
  };
  const download = async () => {
    if (!session.jobId || !code || saving) return;
    setSaving(true);
    setSaveError(null);
    try {
      const request = dubExportRequest({
        jobId: session.jobId,
        format: 'mp4',
        track: code,
        tracks: [code],
        preserveBg: session.exportOptions?.preserveBg ?? session.separateBackground !== false,
        burn: false,
        dual: false,
        karaoke: false,
        bitrate: '192',
      });
      await saveExport(apiPath(request.path), request.name);
    } catch (error) {
      setSaveError(describeError(error));
    } finally {
      setSaving(false);
    }
  };
  const startOver = () => {
    if (resetDubSession()) {
      setFile(null);
      setOutcome(null);
      setSaveError(null);
    }
  };

  const advancedLink = (
    <Button variant="ghost" size="sm" onClick={onAdvanced}>
      <PencilIcon />
      {t('quickDub.advanced')}
    </Button>
  );

  // ── Result ────────────────────────────────────────────────────────────────
  if (hasDub && !running) {
    return (
      <QuickDubFrame>
        <div className="flex items-center gap-2 text-sm font-medium">
          <CheckIcon className="size-4 text-primary" />
          {t('quickDub.ready', { language: target })}
        </div>
        <div className="overflow-hidden rounded-xl border border-border/60 bg-black/40">
          {preview}
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <Button onClick={download} disabled={saving}>
            {saving ? <LoaderCircleIcon className="animate-spin" /> : <DownloadIcon />}
            {t('quickDub.download')}
          </Button>
          <Button variant="outline" onClick={onAdvanced}>
            <PencilIcon />
            {t('quickDub.fix_lines')}
          </Button>
          <Button variant="ghost" onClick={startOver}>
            <RotateCcwIcon />
            {t('quickDub.another')}
          </Button>
        </div>
        {saveError && <QuickDubError message={saveError} />}
      </QuickDubFrame>
    );
  }

  // ── Running ───────────────────────────────────────────────────────────────
  if (running) {
    const current = STEPS.indexOf(stage as (typeof STEPS)[number]);
    return (
      <QuickDubFrame>
        <p className="text-sm font-medium">
          {t('quickDub.working', { name: session.filename || file?.name || '' })}
        </p>
        <ol className="space-y-2">
          {STEPS.map((step, index) => (
            <li key={step} className="flex items-center gap-2 text-sm">
              {index < current ? (
                <CheckIcon className="size-4 text-primary" />
              ) : index === current ? (
                <LoaderCircleIcon className="size-4 animate-spin text-primary" />
              ) : (
                <span className="size-4 rounded-full border border-border" />
              )}
              <span className={cn(index > current && 'text-muted-foreground')}>
                {t(`quickDub.step_${step}`)}
              </span>
            </li>
          ))}
        </ol>
        <p className="text-xs text-muted-foreground">{t('quickDub.working_hint')}</p>
        <div>
          <Button variant="outline" size="sm" onClick={() => void cancelDub()}>
            {t('quickDub.cancel')}
          </Button>
        </div>
      </QuickDubFrame>
    );
  }

  // ── Stopped part-way (a failure, or an opened project without audio) ────
  if (session.jobId) {
    const message =
      failure ??
      (outcome && outcome !== 'done' ? t(`quickDub.outcome_${outcome}`) : t('quickDub.unfinished'));
    return (
      <QuickDubFrame>
        <QuickDubError message={message} />
        <div className="flex flex-wrap items-center gap-2">
          {session.segments.length > 0 && translationReady && (
            <Button onClick={resume}>{t('quickDub.continue')}</Button>
          )}
          {advancedLink}
          <Button variant="ghost" onClick={startOver}>
            <RotateCcwIcon />
            {t('quickDub.another')}
          </Button>
        </div>
      </QuickDubFrame>
    );
  }

  // ── Start ─────────────────────────────────────────────────────────────────
  const pick = (picked: File | undefined | null) => {
    if (picked) setFile(picked);
  };
  return (
    <QuickDubFrame>
      <div>
        <h2 className="text-base font-semibold">{t('quickDub.title')}</h2>
        <p className="text-sm text-muted-foreground">{t('quickDub.subtitle')}</p>
      </div>

      <button
        type="button"
        onClick={() => fileInput.current?.click()}
        onDragOver={(event) => event.preventDefault()}
        onDrop={(event) => {
          event.preventDefault();
          pick(event.dataTransfer.files?.[0]);
        }}
        className="flex w-full flex-col items-center gap-2 rounded-xl border border-dashed border-border bg-muted/20 p-6 text-sm hover:border-primary/60 hover:bg-primary/5"
      >
        {file ? <FilmIcon className="size-6 text-primary" /> : <UploadIcon className="size-6" />}
        <span className="font-medium">{file ? file.name : t('quickDub.drop')}</span>
        {file && <span className="text-xs text-muted-foreground">{t('quickDub.change_file')}</span>}
      </button>
      <input
        ref={fileInput}
        type="file"
        accept="video/*,audio/*"
        className="hidden"
        aria-label={t('quickDub.drop')}
        onChange={(event) => pick(event.target.files?.[0])}
      />

      <div className="space-y-3">
        <QuickDubRow label={t('quickDub.language')}>
          <LanguagePicker
            ariaLabel={t('quickDub.language')}
            value={target}
            options={TRANSLATION_TARGET_LABELS}
            onValueChange={(language) => setDubTarget(language, translationTargetCode(language))}
            className="min-w-48 border border-border/50 bg-background/40"
          />
        </QuickDubRow>
        <QuickDubRow label={t('quickDub.speakers')} hint={t('quickDub.speakers_hint')}>
          <div role="radiogroup" aria-label={t('quickDub.speakers')} className="flex gap-1">
            {SPEAKER_CHOICES.map((choice) => (
              <Button
                key={String(choice)}
                role="radio"
                aria-checked={speakers === choice}
                size="sm"
                variant={speakers === choice ? 'default' : 'outline'}
                onClick={() => setSpeakers(choice)}
              >
                {choice ?? t('quickDub.speakers_many')}
              </Button>
            ))}
          </div>
        </QuickDubRow>
        <QuickDubRow
          label={t('quickDub.keep_background')}
          hint={t('quickDub.keep_background_hint')}
        >
          <Switch
            aria-label={t('quickDub.keep_background')}
            checked={keepBackground}
            onCheckedChange={setKeepBackground}
          />
        </QuickDubRow>
      </div>

      {!engines.isPending && !translationReady && (
        <QuickDubError
          message={t('quickDub.translation_not_ready')}
          action={
            <Link to="/settings/models" className="text-xs underline">
              {t('quickDub.open_settings')}
            </Link>
          }
        />
      )}
      {!code && <QuickDubError message={t('quickDub.language_required')} />}

      <div className="flex flex-wrap items-center gap-2">
        <Button size="lg" onClick={start} disabled={!file || !code || !translationReady}>
          {t('quickDub.start')}
        </Button>
        {advancedLink}
      </div>
    </QuickDubFrame>
  );
}

function QuickDubFrame({ children }: { children: ReactNode }) {
  return (
    <div className="studio-scrollbar flex min-h-0 flex-1 justify-center overflow-y-auto p-4 sm:p-8">
      <section
        data-slot="quick-dub"
        className="flex w-full max-w-2xl flex-col gap-5 self-start rounded-2xl border border-border/60 bg-card/40 p-5 sm:p-7"
      >
        {children}
      </section>
    </div>
  );
}

function QuickDubRow({
  label,
  hint,
  children,
}: {
  label: string;
  hint?: string;
  children: ReactNode;
}) {
  return (
    <div className="flex flex-wrap items-center justify-between gap-3">
      <div className="min-w-0">
        <div className="text-sm font-medium">{label}</div>
        {hint && <div className="text-xs text-muted-foreground">{hint}</div>}
      </div>
      {children}
    </div>
  );
}

function QuickDubError({ message, action }: { message: string; action?: ReactNode }) {
  return (
    <div
      role="alert"
      className="flex items-start gap-2 rounded-lg border border-destructive/40 bg-destructive/10 p-3 text-sm"
    >
      <TriangleAlertIcon className="mt-0.5 size-4 shrink-0 text-destructive" />
      <div className="min-w-0 flex-1 space-y-1">
        <p>{message}</p>
        {action}
      </div>
    </div>
  );
}
