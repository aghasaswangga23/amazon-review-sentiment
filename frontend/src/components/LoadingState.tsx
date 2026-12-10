export function LoadingState({ label = "Loading" }: { label?: string }) {
  return (
    <div className="flex items-center gap-3 py-16 text-sub" role="status">
      <span className="h-2 w-2 animate-pulse rounded-full bg-pos" />
      <span className="text-sm font-medium">{label}…</span>
    </div>
  );
}
