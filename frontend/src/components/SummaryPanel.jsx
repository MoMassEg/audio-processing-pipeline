import { useState } from "react";

const SummaryPanel = ({ transcriptionId, summary, onSummarize, loading }) => {
  const [length, setLength] = useState("medium");

  const runSummary = async () => {
    await onSummarize(length);
  };

  return (
    <section className="panel summary-panel">
      <header className="panel-header compact">
        <h2>Summarization Module</h2>
      </header>

      <div className="summary-controls">
        <select value={length} onChange={(event) => setLength(event.target.value)}>
          <option value="short">Short</option>
          <option value="medium">Medium</option>
          <option value="long">Long</option>
        </select>

        <button
          className="btn btn-secondary"
          type="button"
          disabled={!transcriptionId || loading}
          onClick={runSummary}
        >
          {loading ? "Generating..." : "Generate Summary"}
        </button>
      </div>

      <div className="summary-output">
        {summary || "Select transcript length and generate a summary."}
      </div>
    </section>
  );
};

export default SummaryPanel;
