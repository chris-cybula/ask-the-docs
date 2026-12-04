export function isTyping(target: EventTarget | null): boolean {
  return target instanceof HTMLElement && target.closest("[data-typing]") !== null;
}

export function isShortcut(event: KeyboardEvent, key: string): boolean {
  return (
    !event.ctrlKey &&
    !event.metaKey &&
    !event.altKey &&
    event.key.toLowerCase() === key &&
    !isTyping(event.target)
  );
}
