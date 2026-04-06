export type MCQ = {
  question: string;
  options: string[];
  answer: string;
  reason?: string;
};

export type ParsedAnswer = {
  raw: string;
  notInMaterial: boolean;
  explanationSteps: string[];
  example: string;
  mcqs: MCQ[];
  fallbackText: string;
};

export function parseAnswer(rawAnswer: string): ParsedAnswer {
  const raw = rawAnswer.trim();
  const normalized = raw.toLowerCase();
  if (normalized === "not in provided material") {
    return {
      raw: "Not in provided material",
      notInMaterial: true,
      explanationSteps: [],
      example: "",
      mcqs: [],
      fallbackText: ""
    };
  }

  const explanation = extractSection(raw, "EXPLANATION", ["EXAMPLE", "MCQS"]);
  const example = extractSection(raw, "EXAMPLE", ["MCQS"]);
  const mcqText = extractSection(raw, "MCQS", []);

  const explanationSteps = explanation
    .split("\n")
    .map((line) => line.replace(/^\d+[\).\s-]*/, "").trim())
    .filter(Boolean);

  const mcqs = parseMcqs(mcqText);
  const fallbackText =
    !explanationSteps.length && !example.trim() && !mcqs.length ? raw : "";

  return {
    raw,
    notInMaterial: false,
    explanationSteps,
    example: example.trim(),
    mcqs,
    fallbackText
  };
}

function extractSection(text: string, section: string, nextSections: string[]): string {
  const nextPattern = nextSections.length
    ? `(?:\\n\\s*(?:${nextSections.join("|")})\\s*:)|$`
    : "$";
  const pattern = new RegExp(`${section}\\s*:\\s*([\\s\\S]*?)${nextPattern}`, "i");
  const match = text.match(pattern);
  return (match?.[1] || "").trim();
}

function parseMcqs(mcqSection: string): MCQ[] {
  if (!mcqSection.trim()) {
    return [];
  }

  const lines = mcqSection
    .split("\n")
    .map((line) => cleanLine(line))
    .filter(Boolean);

  const blocks: string[][] = [];
  let currentBlock: string[] = [];

  for (const line of lines) {
    if (isQuestionLine(line) && currentBlock.length > 0) {
      blocks.push(currentBlock);
      currentBlock = [line];
      continue;
    }
    currentBlock.push(line);
  }

  if (currentBlock.length > 0) {
    blocks.push(currentBlock);
  }

  const parsed: Array<MCQ | null> = blocks.map((block): MCQ | null => {
    if (!block.length) {
      return null;
    }

    const questionLine =
      block.find(
        (line) => !isOptionLine(line) && !isAnswerLine(line) && !isReasonLine(line)
      ) || block[0];
    const question = questionLine.replace(/^(?:Q\s*)?\d+[\)\.\:\-\s]*/i, "").trim();

    const options = block.filter((line) => isOptionLine(line)).map((line) => normalizeOption(line));

    const answerLine = block.find((line) => isAnswerLine(line));
    const answer = extractAnswer(answerLine || "");
    const reasonLine = block.find((line) => isReasonLine(line));
    const reason = (reasonLine || "").replace(/^reason\s*[:\-]\s*/i, "").trim();

    if (!question) {
      return null;
    }

    const result: MCQ = { question, options, answer };
    if (reason) {
      result.reason = reason;
    }
    return result;
  });

  return parsed.filter((item): item is MCQ => item !== null);
}

function cleanLine(line: string): string {
  return line
    .trim()
    .replace(/^(?:[-*]|\u2022)\s+/, "")
    .replace(/\*\*/g, "")
    .replace(/`/g, "")
    .trim();
}

function isQuestionLine(line: string): boolean {
  if (!/^(?:Q\s*)?\d+[\)\.\:\-\s]+/i.test(line)) {
    return false;
  }
  const remainder = line.replace(/^(?:Q\s*)?\d+[\)\.\:\-\s]*/i, "").trim().toLowerCase();
  return remainder.length > 0 && !remainder.startsWith("answer") && !remainder.startsWith("reason");
}

function isOptionLine(line: string): boolean {
  return /^[A-D][\)\.\:\-\s]+/i.test(line);
}

function normalizeOption(line: string): string {
  const match = line.match(/^([A-D])[\)\.\:\-\s]+(.*)$/i);
  if (!match) {
    return line;
  }
  return `${match[1].toUpperCase()}) ${match[2].trim()}`;
}

function isAnswerLine(line: string): boolean {
  return /^answer\s*[:\-]/i.test(line);
}

function isReasonLine(line: string): boolean {
  return /^reason\s*[:\-]/i.test(line);
}

function extractAnswer(answerLine: string): string {
  const normalized = answerLine.replace(/^answer\s*[:\-]\s*/i, "").trim();
  if (!normalized) {
    return "";
  }

  const directLetter = normalized.match(/\b([A-D])\b/i);
  if (directLetter?.[1]) {
    return directLetter[1].toUpperCase();
  }

  return normalized;
}
