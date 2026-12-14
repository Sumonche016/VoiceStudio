import { Store } from '@tanstack/store';
import { useStore } from '@tanstack/react-store';

const KEY = 'voicestudio.dub.quickMode';

function readSaved(): boolean {
  try {
    return globalThis.localStorage?.getItem(KEY) !== 'false';
  } catch {
    return true;
  }
}

/** Quick Dub (one screen) is the default; the full editor is one click away. */
export const quickDubMode = new Store<boolean>(readSaved());

export function setQuickDubMode(quick: boolean) {
  quickDubMode.setState(() => quick);
  try {
    globalThis.localStorage?.setItem(KEY, String(quick));
  } catch {
    // Storage can be unavailable (private mode); the choice then lasts this session.
  }
}

export const useQuickDubMode = () => useStore(quickDubMode);
