const KeywordsPanel = ({ transcriptionId, keywordBundle, onFetch, loading }) => {
  return (
    <section className="panel keywords-panel">
      <header className="panel-header compact">
        <h2>Keyword Spotting Module</h2>
      </header>

      <button
        className="btn btn-secondary"
        type="button"
        disabled={!transcriptionId || loading}
        onClick={onFetch}
      >
        {loading ? "Extracting..." : "Extract Keywords / Entities"}
      </button>

      <div className="keyword-sections">
        <div>
          <h4>Keywords</h4>
          <div className="chip-list">
            {(keywordBundle?.keywords || []).map((item) => (
              <span key={item} className="chip">
                {item}
              </span>
            ))}
          </div>
        </div>

        <div>
          <h4>Entities</h4>
          <div className="chip-list">
            {(keywordBundle?.entities || []).map((item) => (
              <span key={item} className="chip alt">
                {item}
              </span>
            ))}
          </div>
        </div>

        <div>
          <h4>Topics</h4>
          <div className="chip-list">
            {(keywordBundle?.topics || []).map((item) => (
              <span key={item} className="chip topic">
                {item}
              </span>
            ))}
          </div>
        </div>
      </div>
    </section>
  );
};

export default KeywordsPanel;
