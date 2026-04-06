import { FormEvent } from "react";

type ChatInputProps = {
  query: string;
  loading: boolean;
  onChange: (value: string) => void;
  onSubmit: (event: FormEvent) => void;
};

export function ChatInput({ query, loading, onChange, onSubmit }: ChatInputProps) {
  return (
    <form className="chat-form" onSubmit={onSubmit}>
      <label htmlFor="query">Ask a GATE OS question</label>
      <textarea
        id="query"
        placeholder="Example: Explain the four necessary conditions of deadlock with one practical example."
        value={query}
        onChange={(event) => onChange(event.target.value)}
      />
      <button type="submit" disabled={loading || !query.trim()}>
        {loading ? "Working..." : "Ask Professor"}
      </button>
    </form>
  );
}

