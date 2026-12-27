
import { useState } from "react";
import {
  BrainCircuit,
  ShieldCheck,
  AlertTriangle,
  Activity,
  Search,
  RotateCcw
} from "lucide-react";
import { motion } from "framer-motion";
import "./Prediction.css";

function Prediction() {
  const [form, setForm] = useState({
    failedLogins: "",
    packetCount: "",
    portAccess: "",
    protocol: "TCP",
    duration: ""
  });

  const [result, setResult] = useState(null);

  const handleChange = (e) => {
    setForm({
      ...form,
      [e.target.name]: e.target.value
    });
  };

  const handlePredict = (e) => {
    e.preventDefault();

    const failed = Number(form.failedLogins);
    const packets = Number(form.packetCount);
    const ports = Number(form.portAccess);
    const duration = Number(form.duration);

    if (
      !form.failedLogins.trim() ||
      !form.packetCount.trim() ||
      !form.portAccess.trim() ||
      !form.duration.trim() ||
      [failed, packets, ports, duration].some(
        value => !Number.isFinite(value) || value < 0
      )
    ) {
      alert("Please enter valid non-negative values in all fields.");
      return;
    }

    // Demo-only rule-based result.
    // Replace this with the trained ML model API later.
    const riskScore = Math.min(
      100,
      failed * 8 +
      ports * 4 +
      (packets > 1000 ? 25 : packets > 500 ? 12 : 0) +
      (duration < 5 ? 15 : 0) +
      (form.protocol === "ICMP" ? 10 : 0)
    );

    const malicious = riskScore >= 35;

    setResult({
      status: malicious ? "Malicious Activity" : "Normal Activity",
      risk: malicious ? "High" : riskScore >= 15 ? "Medium" : "Low",
      score: riskScore,
      message: malicious
        ? "Suspicious network behaviour detected. Further investigation is recommended."
        : "No major suspicious pattern detected in the entered sample."
    });
  };

  const resetForm = () => {
    setForm({
      failedLogins: "",
      packetCount: "",
      portAccess: "",
      protocol: "TCP",
      duration: ""
    });
    setResult(null);
  };

  return (
    <div className="content prediction-page">

      <section className="welcome">
        <div>
          <p className="eyebrow">AI SECURITY ENGINE</p>
          <h2>Threat Prediction<span>.</span></h2>
          <p className="muted">
            Analyze network activity and estimate potential security risks.
          </p>
        </div>

        <div className="live-badge">
          <BrainCircuit size={16} />
          PREDICTION ENGINE
        </div>
      </section>

      <div className="prediction-layout">

        <motion.div
          className="panel prediction-form-panel"
          initial={{ opacity: 0, y: 15 }}
          animate={{ opacity: 1, y: 0 }}
        >
          <div className="panel-heading">
            <div>
              <h3>Network Activity Details</h3>
              <p>Enter the activity details for demo analysis.</p>
            </div>
            <Activity className="green-icon" size={21} />
          </div>

          <form onSubmit={handlePredict}>

            <div className="prediction-fields">

              <div className="prediction-field">
                <label>Failed Login Attempts</label>
                <input
                  type="number"
                  min="0"
                  name="failedLogins"
                  value={form.failedLogins}
                  onChange={handleChange}
                  placeholder="e.g. 5"
                  required
                />
              </div>

              <div className="prediction-field">
                <label>Network Packet Count</label>
                <input
                  type="number"
                  min="0"
                  name="packetCount"
                  value={form.packetCount}
                  onChange={handleChange}
                  placeholder="e.g. 850"
                  required
                />
              </div>

              <div className="prediction-field">
                <label>Port Access Count</label>
                <input
                  type="number"
                  min="0"
                  name="portAccess"
                  value={form.portAccess}
                  onChange={handleChange}
                  placeholder="e.g. 12"
                  required
                />
              </div>

              <div className="prediction-field">
                <label>Network Protocol</label>
                <select
                  name="protocol"
                  value={form.protocol}
                  onChange={handleChange}
                >
                  <option value="TCP">TCP</option>
                  <option value="UDP">UDP</option>
                  <option value="ICMP">ICMP</option>
                </select>
              </div>

              <div className="prediction-field full-width">
                <label>Connection Duration (seconds)</label>
                <input
                  type="number"
                  min="0"
                  step="any"
                  name="duration"
                  value={form.duration}
                  onChange={handleChange}
                  placeholder="e.g. 30"
                  required
                />
              </div>

            </div>

            <div className="prediction-actions">
              <button type="submit" className="predict-btn">
                <Search size={17} />
                Analyze Activity
              </button>

              <button
                type="button"
                className="reset-btn"
                onClick={resetForm}
              >
                <RotateCcw size={16} />
                Reset
              </button>
            </div>

          </form>
        </motion.div>

        <motion.div
          className="panel prediction-result-panel"
          initial={{ opacity: 0, y: 15 }}
          animate={{ opacity: 1, y: 0 }}
        >
          <div className="panel-heading">
            <div>
              <h3>Prediction Result</h3>
              <p>Analysis output</p>
            </div>
            <BrainCircuit className="green-icon" size={21} />
          </div>

          {!result ? (
            <div className="prediction-empty">
              <div className="prediction-empty-icon">
                <BrainCircuit size={35} />
              </div>
              <h3>Awaiting Analysis</h3>
              <p>
                Enter network activity details and click Analyze Activity
                to view the demo result.
              </p>
            </div>
          ) : (
            <div className="prediction-output">

              <div className={`prediction-status ${result.risk.toLowerCase()}`}>
                {result.risk === "High" ? (
                  <AlertTriangle size={25} />
                ) : (
                  <ShieldCheck size={25} />
                )}
                <div>
                  <small>PREDICTED CLASS</small>
                  <h3>{result.status}</h3>
                </div>
              </div>

              <div className="prediction-score">
                <div>
                  <span>Demo Risk Score</span>
                  <strong>{result.score}%</strong>
                </div>
                <div className="prediction-score-track">
                  <div style={{ width: `${result.score}%` }} />
                </div>
              </div>

              <div className={`risk-label ${result.risk.toLowerCase()}`}>
                Risk Level: {result.risk}
              </div>

              <p className="prediction-message">
                {result.message}
              </p>

            </div>
          )}
        </motion.div>

      </div>

      <div className="prediction-disclaimer">
        <AlertTriangle size={16} />
        <span>
          Demo-only rule-based analysis. This is not a trained ML prediction.
          Actual model integration will be added through the backend.
        </span>
      </div>

    </div>
  );
}

export default Prediction;
