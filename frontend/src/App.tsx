import { useState } from "react";
import "./App.css";

type SuspiciousFrame = {
  frame_index: number;
  fake_score: number;
  frame_url: string;
};

type PredictResult = {
  task_id: string;
  filename: string;
  label: string;
  fake_probability: number;
  real_probability: number;
  frames_analyzed: number;
  suspicious_frames: SuspiciousFrame[];
  explanation: {
    summary: string;
    main_reasons: string[];
  };
};

const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:8000";
function App() {
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [result, setResult] = useState<PredictResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [errorMessage, setErrorMessage] = useState("");

  const handlePredict = async () => {
    if (!selectedFile) {
      setErrorMessage("请先选择一个视频文件。");
      return;
    }

    setLoading(true);
    setErrorMessage("");
    setResult(null);

    try {
      const formData = new FormData();
      formData.append("file", selectedFile);

      const response = await fetch(`${API_BASE_URL}/predict`, {
        method: "POST",
        body: formData,
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.detail || "检测失败");
      }

      setResult(data);
    } catch (error) {
      if (error instanceof Error) {
        setErrorMessage(error.message);
      } else {
        setErrorMessage("发生未知错误");
      }
    } finally {
      setLoading(false);
    }
  };

  const riskText =
    result && result.fake_probability >= 0.8
      ? "高风险"
      : result && result.fake_probability >= 0.5
      ? "中风险"
      : "低风险";

  return (
    <div className="page">
      <main className="container">
        <section className="hero">
          <p className="eyebrow">Deepfake Detection WebApp</p>
          <h1>AI 视频伪造检测平台</h1>
          <p className="subtitle">
            上传视频后，系统会抽取关键帧并返回伪造概率、可疑帧和解释说明。
          </p>
        </section>

        <section className="card">
          <h2>上传视频</h2>
          <p className="hint">支持 mp4、mov、avi、mkv。</p>

          <input
            className="file-input"
            type="file"
            accept=".mp4,.mov,.avi,.mkv"
            onChange={(event) => {
              setSelectedFile(event.target.files?.[0] || null);
              setResult(null);
              setErrorMessage("");
            }}
          />

          {selectedFile && (
            <p className="selected-file">已选择：{selectedFile.name}</p>
          )}

          <button
            className="primary-button"
            onClick={handlePredict}
            disabled={loading}
          >
            {loading ? "检测中..." : "开始检测"}
          </button>

          {errorMessage && <p className="error">{errorMessage}</p>}
        </section>

        {result && (
          <section className="card result-card">
            <h2>检测结果</h2>

            <div className="result-grid">
              <div>
                <p className="label">判断结果</p>
                <p className={result.label === "fake" ? "fake" : "real"}>
                  {result.label === "fake" ? "疑似 Deepfake" : "疑似真实视频"}
                </p>
              </div>

              <div>
                <p className="label">伪造概率</p>
                <p className="score">
                  {(result.fake_probability * 100).toFixed(2)}%
                </p>
              </div>

              <div>
                <p className="label">风险等级</p>
                <p className="score">{riskText}</p>
              </div>

              <div>
                <p className="label">分析帧数</p>
                <p className="score">{result.frames_analyzed}</p>
              </div>
            </div>

            <div className="explanation">
              <h3>解释说明</h3>
              <p>{result.explanation.summary}</p>
              <ul>
                {result.explanation.main_reasons.map((reason, index) => (
                  <li key={index}>{reason}</li>
                ))}
              </ul>
            </div>

            <div className="frames">
              <h3>最可疑帧</h3>
              <div className="frame-grid">
                {result.suspicious_frames.map((frame) => (
                  <div className="frame-card" key={frame.frame_index}>
                    <img
                      src={`${API_BASE_URL}${frame.frame_url}`}
                      alt={`frame ${frame.frame_index}`}
                    />
                    <p>Frame {frame.frame_index}</p>
                    <p>风险分数：{(frame.fake_score * 100).toFixed(2)}%</p>
                  </div>
                ))}
              </div>
            </div>
          </section>
        )}
      </main>
    </div>
  );
}

export default App;