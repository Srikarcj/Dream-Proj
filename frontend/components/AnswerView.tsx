import { AskResponse } from "@/lib/api";

type AnswerViewProps = {
  answer: AskResponse;
};

export function AnswerView({ answer }: AnswerViewProps) {
  return (
    <section className="answer-shell">
      <h2>Professor Response</h2>
      <div className="answer-grid">
        <article className="answer-card">
          <h3>Simple Explanation</h3>
          <p>{answer.simple_explanation}</p>
        </article>

        <article className="answer-card">
          <h3>Technical Definition</h3>
          <p>{answer.technical_definition}</p>
        </article>

        <article className="answer-card">
          <h3>Analogy</h3>
          <p>{answer.analogy}</p>
        </article>

        <article className="answer-card">
          <h3>Diagram Explanation</h3>
          <p>{answer.diagram_explanation}</p>
        </article>

        <article className="answer-card">
          <h3>MCQs</h3>
          <div className="mcq-list">
            {answer.mcqs.map((mcq, index) => (
              <div className="mcq-item" key={`${mcq.question}-${index}`}>
                <p>
                  <strong>Q{index + 1}.</strong> {mcq.question}
                </p>
                <ul className="mcq-options">
                  {mcq.options.map((option, optionIndex) => (
                    <li key={`${option}-${optionIndex}`}>{option}</li>
                  ))}
                </ul>
                <span className="mcq-answer">Answer: {mcq.answer}</span>
                <p className="mcq-reason">Explanation: {mcq.explanation}</p>
                <p className="mcq-meta">Difficulty: {mcq.difficulty}</p>
              </div>
            ))}
          </div>
        </article>

        <article className="answer-card">
          <h3>Common Mistakes</h3>
          <ul>
            {answer.common_mistakes.map((mistake, index) => (
              <li key={`${mistake}-${index}`}>{mistake}</li>
            ))}
          </ul>
        </article>

        <article className="answer-card">
          <h3>Related Concepts</h3>
          <ul>
            {answer.related_concepts.map((concept, index) => (
              <li key={`${concept}-${index}`}>{concept}</li>
            ))}
          </ul>
        </article>

        <article className="answer-card">
          <h3>PYQs</h3>
          {answer.pyqs.length === 0 ? (
            <p>No relevant PYQs found for this question.</p>
          ) : (
            <div className="pyq-list">
              {answer.pyqs.map((pyq, index) => (
                <div className="pyq-item" key={`${pyq.year}-${index}`}>
                  <p>
                    <strong>{pyq.year}</strong> | {pyq.topic}
                  </p>
                  <p>
                    <strong>Question:</strong> {pyq.question}
                  </p>
                  <p>
                    <strong>Solution:</strong> {pyq.solution}
                  </p>
                </div>
              ))}
            </div>
          )}
        </article>

        <article className="answer-card">
          <h3>Do You Want</h3>
          <ul>
            {answer.follow_up.map((item, index) => (
              <li key={`${item}-${index}`}>{item}</li>
            ))}
          </ul>
        </article>
      </div>
    </section>
  );
}
