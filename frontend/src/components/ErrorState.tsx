export function ErrorState({ message }: { message: string }) {
  return (
    <div role="alert" className="rounded-xl border border-neg/30 bg-neg-tint px-4 py-3 text-sm font-medium text-neg-deep">
      {message}
    </div>
  );
}
