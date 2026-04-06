"use client";

import { FormEvent, useState } from "react";

import { AnswerView } from "@/components/AnswerView";
import { ChatInput } from "@/components/ChatInput";
import { askProfessor, AskResponse, DifficultyLevel } from "@/lib/api";

export default function HomePage() {
  const [query, setQuery] = useState("");
  const [answer, setAnswer] = useState<AskResponse | null>(null);
  const [lastQuestion, setLastQuestion] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [level, setLevel] = useState<DifficultyLevel>("gate");
  const [userId, setUserId] = useState("student_local");

  const onSubmit = async (event: FormEvent) => {
    event.preventDefault();
    if (!query.trim() || loading) {
      return;
    }

    const finalUserId = userId.trim() || "student_local";

    setLoading(true);
    setError("");
    setAnswer(null);
    setLastQuestion(query.trim());

    try {
      const result = await askProfessor(query.trim(), level, finalUserId);
      setAnswer(result);
      setQuery("");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to fetch answer.");
    } finally {
      setLoading(false);
    }
  };

  return (
    <main className="page-shell">
      <section className="hero">
        <p className="hero-eyebrow">AI Professor</p>
        <h1>Operating Systems</h1>
        <p className="hero-subtitle">
          Ask any GATE OS question. The assistant answers using only your indexed study material.
        </p>
      </section>

      <section className="session-controls">
        <label htmlFor="level">Difficulty</label>
        <select id="level" value={level} onChange={(event) => setLevel(event.target.value as DifficultyLevel)}>
          <option value="beginner">Beginner</option>
          <option value="gate">GATE</option>
          <option value="advanced">Advanced</option>
        </select>

        <label htmlFor="user-id">User ID</label>
        <input
          id="user-id"
          value={userId}
          onChange={(event) => setUserId(event.target.value)}
          placeholder="student_local"
        />
      </section>

      <ChatInput query={query} loading={loading} onChange={setQuery} onSubmit={onSubmit} />

      {error ? <p className="status-error">{error}</p> : null}
      {loading ? <p className="status-loading">Thinking through your question...</p> : null}

      {lastQuestion ? (
        <section className="question-block">
          <h2>Your Question</h2>
          <p>{lastQuestion}</p>
        </section>
      ) : null}

      {answer ? <AnswerView answer={answer} /> : null}
    </main>
  );
}
