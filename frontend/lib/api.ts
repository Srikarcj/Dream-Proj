const API_BASE_URL = process.env.NEXT_PUBLIC_API_BASE_URL || "http://localhost:8000";

export type DifficultyLevel = "beginner" | "gate" | "advanced";

export type MCQItem = {
  question: string;
  options: string[];
  answer: string;
  explanation: string;
  difficulty: "easy" | "medium" | "hard";
};

export type PYQItem = {
  year: string;
  question: string;
  solution: string;
  topic: string;
};

export type AskResponse = {
  simple_explanation: string;
  technical_definition: string;
  analogy: string;
  diagram_explanation: string;
  mcqs: MCQItem[];
  common_mistakes: string[];
  pyqs: PYQItem[];
  related_concepts: string[];
  follow_up: string[];
};

function parseErrorDetail(raw: string): string {
  if (!raw) {
    return "Backend request failed.";
  }

  try {
    const parsed = JSON.parse(raw) as { detail?: unknown };
    if (typeof parsed.detail === "string") {
      return parsed.detail;
    }
    if (Array.isArray(parsed.detail)) {
      return parsed.detail
        .map((item) => {
          if (typeof item === "string") {
            return item;
          }
          if (item && typeof item === "object" && "msg" in item) {
            return String((item as { msg: unknown }).msg);
          }
          return JSON.stringify(item);
        })
        .join(" | ");
    }
  } catch {
    return raw;
  }

  return raw;
}

export async function askProfessor(
  question: string,
  level: DifficultyLevel,
  userId: string
): Promise<AskResponse> {
  const response = await fetch(`${API_BASE_URL}/ask`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json"
    },
    body: JSON.stringify({
      question,
      level,
      user_id: userId
    })
  });

  if (!response.ok) {
    const raw = await response.text();
    throw new Error(parseErrorDetail(raw));
  }

  return (await response.json()) as AskResponse;
}
