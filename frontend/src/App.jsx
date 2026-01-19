import { useState } from "react";
import "./App.css";

const API_URL = "http://localhost:8000";

function App() {
  const [text, setText] = useState("");
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  const analyzeEmotion = async () => {
    if (!text.trim()) return;

    setLoading(true);
    setError(null);

    try {
      const response = await fetch(`${API_URL}/predict`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          text: text,
          top_k: 5,
          include_attention: true,
        }),
      });

      if (!response.ok) throw new Error("Failed to analyze");

      const data = await response.json();
      setResult(data);
    } catch (err) {
      setError(
        "Could not connect to API. Make sure the backend is running on port 8000.",
      );
    } finally {
      setLoading(false);
    }
  };

  const handleKeyPress = (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      analyzeEmotion();
    }
  };

  // Get color based on weight - green = high importance, gray = low
  const getImportanceColor = (weight, maxWeight) => {
    const normalized = Math.min(weight / Math.max(maxWeight, 0.01), 1);
    if (normalized > 0.7)
      return { bg: "rgba(34, 197, 94, 0.9)", text: "white", level: "high" };
    if (normalized > 0.4)
      return { bg: "rgba(234, 179, 8, 0.8)", text: "black", level: "medium" };
    if (normalized > 0.2)
      return { bg: "rgba(59, 130, 246, 0.6)", text: "white", level: "low" };
    return {
      bg: "rgba(100, 116, 139, 0.3)",
      text: "#94a3b8",
      level: "minimal",
    };
  };

  // Process attention data
  const processAttention = (attention) => {
    if (!attention) return [];

    const skipTokens = ["[CLS]", "[SEP]", "[PAD]", "[UNK]"];
    const tokens = [];
    const weights = [];

    attention.tokens.forEach((token, idx) => {
      if (!skipTokens.includes(token)) {
        // Merge ## tokens with previous
        if (token.startsWith("##") && tokens.length > 0) {
          tokens[tokens.length - 1] += token.replace("##", "");
          weights[weights.length - 1] = Math.max(
            weights[weights.length - 1],
            attention.weights[idx] || 0,
          );
        } else {
          tokens.push(token);
          weights.push(attention.weights[idx] || 0);
        }
      }
    });

    const maxWeight = Math.max(...weights);
    return tokens.map((token, idx) => ({
      token,
      weight: weights[idx],
      percentage: Math.round((weights[idx] / maxWeight) * 100),
      ...getImportanceColor(weights[idx], maxWeight),
    }));
  };

  return (
    <div className="app">
      <header>
        <h1>🎭 Emotion Detector</h1>
        <p>Analyze the emotion behind any text</p>
      </header>

      <main>
        <div className="input-section">
          <textarea
            value={text}
            onChange={(e) => setText(e.target.value)}
            onKeyPress={handleKeyPress}
            placeholder="Enter text to analyze... (Press Enter to submit)"
            rows={3}
          />
          <button onClick={analyzeEmotion} disabled={loading || !text.trim()}>
            {loading ? "Analyzing..." : "Analyze"}
          </button>
        </div>

        {error && <div className="error">{error}</div>}

        {result && (
          <div className="result">
            <div className="primary-emotion">
              <span className="emotion-name">{result.primary_emotion}</span>
              <span className="confidence">
                {(result.primary_confidence * 100).toFixed(1)}%
              </span>
            </div>

            <div className="top-emotions">
              <h3>All Emotions</h3>
              {result.top_emotions.map((emotion, idx) => (
                <div key={idx} className="emotion-bar">
                  <span className="label">{emotion.emotion}</span>
                  <div className="bar-container">
                    <div
                      className="bar-fill"
                      style={{ width: `${emotion.confidence * 100}%` }}
                    />
                  </div>
                  <span className="value">
                    {(emotion.confidence * 100).toFixed(1)}%
                  </span>
                </div>
              ))}
            </div>

            {result.attention && (
              <div className="attention">
                <div className="attention-header">
                  <h3>Word Importance</h3>
                  <div className="legend">
                    <span className="legend-item">
                      <span className="dot high"></span>High
                    </span>
                    <span className="legend-item">
                      <span className="dot medium"></span>Medium
                    </span>
                    <span className="legend-item">
                      <span className="dot low"></span>Low
                    </span>
                  </div>
                </div>

                <div className="tokens-grid">
                  {processAttention(result.attention).map((item, idx) => (
                    <div
                      key={idx}
                      className="token-card"
                      style={{ backgroundColor: item.bg }}
                      title={`Weight: ${item.percentage}%`}
                    >
                      <span className="token-text" style={{ color: item.text }}>
                        {item.token}
                      </span>
                      <div className="token-bar-container">
                        <div
                          className="token-bar"
                          style={{ width: `${item.percentage}%` }}
                        />
                      </div>
                      <span
                        className="token-percent"
                        style={{ color: item.text }}
                      >
                        {item.percentage}%
                      </span>
                    </div>
                  ))}
                </div>
              </div>
            )}

            <div className="processed">
              <small>Processed: {result.processed_text}</small>
            </div>
          </div>
        )}
      </main>

      <footer>
        <p>Built with BERT • React • FastAPI</p>
      </footer>
    </div>
  );
}

export default App;
